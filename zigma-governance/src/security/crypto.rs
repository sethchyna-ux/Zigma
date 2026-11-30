use aes_gcm::{
    aead::{Aead, KeyInit, Payload},
    Aes256Gcm, Key, Nonce,
};
use hmac::{Hmac, Mac};
use rand::{rngs::SysRng, TryRng};
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use std::collections::HashMap;
use std::sync::RwLock;
use thiserror::Error;
use zeroize::{Zeroize, Zeroizing};

use crate::security::tenant::{EphemeralScratchVector, TenantId, ZeroizingBuffer};

pub type HmacSha256 = Hmac<Sha256>;

pub const KEY_SIZE_BYTES: usize = 32;
pub const NONCE_SIZE_BYTES: usize = 12;

#[derive(Debug, Error)]
pub enum CryptoError {
    #[error("AEAD cryptographic error: {0}")]
    AeadError(String),

    #[error("Invalid key size: expected {expected} bytes, got {actual} bytes")]
    InvalidKeyLength { expected: usize, actual: usize },

    #[error("Root Key Encryption Key (KEK) not found for key ID: '{0}'")]
    UnknownKekId(String),

    #[error("Decryption failed: {0}")]
    DecryptionFailed(String),

    #[error("Cryptographic signature mismatch: audit log frame has been tampered with")]
    SignatureMismatch,

    #[error("Invalid signature format: {0}")]
    InvalidSignatureFormat(String),

    #[error("Corrupted envelope metadata: {0}")]
    CorruptedEnvelope(String),

    #[error("I/O error during context persistence: {0}")]
    IoError(#[from] std::io::Error),

    #[error("JSON serialization error: {0}")]
    SerializationError(#[from] serde_json::Error),
}

/// Root Key Encryption Key (KEK) used to wrap and unwrap tenant Data Encryption Keys (DEKs).
/// Memory material is wrapped in `Zeroizing` to guarantee scrubbing upon drop.
#[derive(Clone)]
pub struct RootKeyEncryptionKey {
    pub key_id: String,
    pub key_material: Zeroizing<[u8; KEY_SIZE_BYTES]>,
}

impl RootKeyEncryptionKey {
    /// Generates a new cryptographically secure Root KEK using OsRng.
    pub fn generate(key_id: impl Into<String>) -> Self {
        let mut key = [0u8; KEY_SIZE_BYTES];
        SysRng
            .try_fill_bytes(&mut key)
            .expect("operating-system random source unavailable");
        Self {
            key_id: key_id.into(),
            key_material: Zeroizing::new(key),
        }
    }

    /// Constructs a Root KEK from raw 256-bit key bytes.
    pub fn from_bytes(key_id: impl Into<String>, bytes: &[u8]) -> Result<Self, CryptoError> {
        if bytes.len() != KEY_SIZE_BYTES {
            return Err(CryptoError::InvalidKeyLength {
                expected: KEY_SIZE_BYTES,
                actual: bytes.len(),
            });
        }
        let mut key = [0u8; KEY_SIZE_BYTES];
        key.copy_from_slice(bytes);
        Ok(Self {
            key_id: key_id.into(),
            key_material: Zeroizing::new(key),
        })
    }
}

impl std::fmt::Debug for RootKeyEncryptionKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RootKeyEncryptionKey")
            .field("key_id", &self.key_id)
            .field("key_material", &"[REDACTED_ZEROIZING_KEY]")
            .finish()
    }
}

/// Per-tenant Data Encryption Key (DEK) used to encrypt and decrypt sensitive payload data.
#[derive(Clone)]
pub struct TenantDataEncryptionKey {
    pub tenant_id: TenantId,
    pub key_material: Zeroizing<[u8; KEY_SIZE_BYTES]>,
}

impl TenantDataEncryptionKey {
    /// Generates a new cryptographically secure tenant DEK.
    pub fn generate(tenant_id: TenantId) -> Self {
        let mut key = [0u8; KEY_SIZE_BYTES];
        SysRng
            .try_fill_bytes(&mut key)
            .expect("operating-system random source unavailable");
        Self {
            tenant_id,
            key_material: Zeroizing::new(key),
        }
    }

    pub fn from_bytes(tenant_id: TenantId, bytes: &[u8]) -> Result<Self, CryptoError> {
        if bytes.len() != KEY_SIZE_BYTES {
            return Err(CryptoError::InvalidKeyLength {
                expected: KEY_SIZE_BYTES,
                actual: bytes.len(),
            });
        }
        let mut key = [0u8; KEY_SIZE_BYTES];
        key.copy_from_slice(bytes);
        Ok(Self {
            tenant_id,
            key_material: Zeroizing::new(key),
        })
    }
}

impl std::fmt::Debug for TenantDataEncryptionKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TenantDataEncryptionKey")
            .field("tenant_id", &self.tenant_id)
            .field("key_material", &"[REDACTED_ZEROIZING_KEY]")
            .finish()
    }
}

/// Cryptographically sealed envelope encapsulating wrapped DEKs and AEAD ciphertext.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncryptedEnvelope {
    pub version: u32,
    pub tenant_id: String,
    pub kek_id: String,
    /// DEK encrypted by the Root KEK via AES-256-GCM
    pub wrapped_dek: Vec<u8>,
    /// 12-byte initialization vector / nonce used to wrap the DEK
    pub dek_nonce: [u8; NONCE_SIZE_BYTES],
    /// 12-byte initialization vector / nonce used to encrypt the payload
    pub payload_nonce: [u8; NONCE_SIZE_BYTES],
    /// AEAD ciphertext of payload with 16-byte Polyval auth tag appended
    pub ciphertext: Vec<u8>,
    /// Optional associated authenticated data (AAD) checked during AEAD verification
    pub aad: Option<Vec<u8>>,
    /// ISO 8601 creation timestamp
    pub created_at_utc: String,
}

/// Cryptographic Envelope Encryptor supporting multi-tenant isolation,
/// DEK wrapping, transparent payload ciphering, and non-disruptive KEK rotation.
pub struct EnvelopeEncryptor {
    active_kek_id: RwLock<String>,
    keks: RwLock<HashMap<String, RootKeyEncryptionKey>>,
}

impl EnvelopeEncryptor {
    /// Creates an Envelope Encryptor with an initial primary Root KEK.
    pub fn new(root_kek: RootKeyEncryptionKey) -> Self {
        let active_kek_id = root_kek.key_id.clone();
        let mut keks = HashMap::new();
        keks.insert(active_kek_id.clone(), root_kek);
        Self {
            active_kek_id: RwLock::new(active_kek_id),
            keks: RwLock::new(keks),
        }
    }

    /// Registers an additional KEK (e.g. during migration or rotation).
    pub fn add_kek(&self, kek: RootKeyEncryptionKey) {
        let mut map = self.keks.write().unwrap_or_else(|e| e.into_inner());
        map.insert(kek.key_id.clone(), kek);
    }

    /// Rotates the active primary KEK to a new key.
    pub fn rotate_kek(&self, new_kek: RootKeyEncryptionKey) -> String {
        let id = new_kek.key_id.clone();
        let mut map = self.keks.write().unwrap_or_else(|e| e.into_inner());
        map.insert(id.clone(), new_kek);
        let mut active = self
            .active_kek_id
            .write()
            .unwrap_or_else(|e| e.into_inner());
        *active = id.clone();
        id
    }

    /// Gets the current active KEK ID.
    pub fn active_kek_id(&self) -> String {
        self.active_kek_id
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Generates a new tenant DEK and wraps it with the active Root KEK using AES-256-GCM.
    pub fn wrap_new_dek(
        &self,
        tenant_id: &TenantId,
    ) -> Result<
        (
            TenantDataEncryptionKey,
            Vec<u8>,
            [u8; NONCE_SIZE_BYTES],
            String,
        ),
        CryptoError,
    > {
        let active_id = self.active_kek_id();
        let keks_guard = self
            .keks
            .read()
            .map_err(|_| CryptoError::AeadError("key store lock poisoned".into()))?;
        let kek = keks_guard
            .get(&active_id)
            .ok_or_else(|| CryptoError::UnknownKekId(active_id.clone()))?;

        let dek = TenantDataEncryptionKey::generate(tenant_id.clone());

        let mut dek_nonce = [0u8; NONCE_SIZE_BYTES];
        SysRng
            .try_fill_bytes(&mut dek_nonce)
            .expect("operating-system random source unavailable");

        let kek_cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(kek.key_material.as_ref()));
        let nonce = Nonce::from_slice(&dek_nonce);

        let wrapped_dek = kek_cipher
            .encrypt(
                nonce,
                Payload {
                    msg: dek.key_material.as_ref(),
                    aad: tenant_id.as_str().as_bytes(),
                },
            )
            .map_err(|e| CryptoError::AeadError(format!("Failed to wrap DEK: {e}")))?;

        Ok((dek, wrapped_dek, dek_nonce, active_id))
    }

    /// Unwraps a wrapped DEK using the specified KEK ID.
    pub fn unwrap_dek(
        &self,
        kek_id: &str,
        tenant_id: &TenantId,
        wrapped_dek: &[u8],
        dek_nonce: &[u8; NONCE_SIZE_BYTES],
    ) -> Result<TenantDataEncryptionKey, CryptoError> {
        let keks_guard = self
            .keks
            .read()
            .map_err(|_| CryptoError::AeadError("key store lock poisoned".into()))?;
        let kek = keks_guard
            .get(kek_id)
            .ok_or_else(|| CryptoError::UnknownKekId(kek_id.to_string()))?;

        let kek_cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(kek.key_material.as_ref()));
        let nonce = Nonce::from_slice(dek_nonce);

        let mut unwrapped_bytes = kek_cipher
            .decrypt(
                nonce,
                Payload {
                    msg: wrapped_dek,
                    aad: tenant_id.as_str().as_bytes(),
                },
            )
            .map_err(|e| CryptoError::DecryptionFailed(format!("Failed to unwrap DEK: {e}")))?;

        if unwrapped_bytes.len() != KEY_SIZE_BYTES {
            unwrapped_bytes.zeroize();
            return Err(CryptoError::InvalidKeyLength {
                expected: KEY_SIZE_BYTES,
                actual: unwrapped_bytes.len(),
            });
        }

        let mut key_arr = [0u8; KEY_SIZE_BYTES];
        key_arr.copy_from_slice(&unwrapped_bytes);
        unwrapped_bytes.zeroize();

        Ok(TenantDataEncryptionKey {
            tenant_id: tenant_id.clone(),
            key_material: Zeroizing::new(key_arr),
        })
    }

    /// Encrypts an arbitrary payload under the tenant's envelope encryption scheme.
    /// Returns an `EncryptedEnvelope` containing the wrapped DEK and authenticated ciphertext.
    pub fn encrypt(
        &self,
        tenant_id: &TenantId,
        plaintext: &[u8],
        aad: Option<&[u8]>,
    ) -> Result<EncryptedEnvelope, CryptoError> {
        let (dek, wrapped_dek, dek_nonce, kek_id) = self.wrap_new_dek(tenant_id)?;

        let mut payload_nonce = [0u8; NONCE_SIZE_BYTES];
        SysRng
            .try_fill_bytes(&mut payload_nonce)
            .expect("operating-system random source unavailable");

        let dek_cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(dek.key_material.as_ref()));
        let nonce = Nonce::from_slice(&payload_nonce);

        let ciphertext = match aad {
            Some(assoc) => dek_cipher.encrypt(
                nonce,
                Payload {
                    msg: plaintext,
                    aad: assoc,
                },
            ),
            None => dek_cipher.encrypt(nonce, plaintext),
        }
        .map_err(|e| CryptoError::AeadError(format!("Payload encryption failed: {e}")))?;

        Ok(EncryptedEnvelope {
            version: 1,
            tenant_id: tenant_id.as_str().to_string(),
            kek_id,
            wrapped_dek,
            dek_nonce,
            payload_nonce,
            ciphertext,
            aad: aad.map(|a| a.to_vec()),
            created_at_utc: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
        })
    }

    /// Decrypts an `EncryptedEnvelope`, verifying authenticity and unwrapping the DEK.
    /// The returned plaintext is contained within a secure `ZeroizingBuffer`.
    pub fn decrypt(&self, envelope: &EncryptedEnvelope) -> Result<ZeroizingBuffer, CryptoError> {
        let tenant_id = TenantId::new(&envelope.tenant_id);
        let dek = self.unwrap_dek(
            &envelope.kek_id,
            &tenant_id,
            &envelope.wrapped_dek,
            &envelope.dek_nonce,
        )?;

        let dek_cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(dek.key_material.as_ref()));
        let nonce = Nonce::from_slice(&envelope.payload_nonce);

        let decrypted_bytes = match &envelope.aad {
            Some(assoc) => dek_cipher.decrypt(
                nonce,
                Payload {
                    msg: &envelope.ciphertext,
                    aad: assoc,
                },
            ),
            None => dek_cipher.decrypt(nonce, envelope.ciphertext.as_ref()),
        }
        .map_err(|e| CryptoError::DecryptionFailed(format!("Payload decryption failed: {e}")))?;

        Ok(ZeroizingBuffer::new(decrypted_bytes))
    }

    /// Re-wraps an envelope's DEK under a newly rotated KEK without requiring
    /// full plaintext decryption and re-encryption of the underlying payload.
    pub fn re_wrap_envelope(
        &self,
        envelope: &EncryptedEnvelope,
        target_kek_id: &str,
    ) -> Result<EncryptedEnvelope, CryptoError> {
        let tenant_id = TenantId::new(&envelope.tenant_id);
        let dek = self.unwrap_dek(
            &envelope.kek_id,
            &tenant_id,
            &envelope.wrapped_dek,
            &envelope.dek_nonce,
        )?;

        let keks_guard = self
            .keks
            .read()
            .map_err(|_| CryptoError::AeadError("key store lock poisoned".into()))?;
        let new_kek = keks_guard
            .get(target_kek_id)
            .ok_or_else(|| CryptoError::UnknownKekId(target_kek_id.to_string()))?;

        let mut new_dek_nonce = [0u8; NONCE_SIZE_BYTES];
        SysRng
            .try_fill_bytes(&mut new_dek_nonce)
            .expect("operating-system random source unavailable");

        let kek_cipher =
            Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(new_kek.key_material.as_ref()));
        let nonce = Nonce::from_slice(&new_dek_nonce);

        let new_wrapped_dek = kek_cipher
            .encrypt(
                nonce,
                Payload {
                    msg: dek.key_material.as_ref(),
                    aad: tenant_id.as_str().as_bytes(),
                },
            )
            .map_err(|e| CryptoError::AeadError(format!("Re-wrapping DEK failed: {e}")))?;

        let mut updated = envelope.clone();
        updated.kek_id = target_kek_id.to_string();
        updated.wrapped_dek = new_wrapped_dek;
        updated.dek_nonce = new_dek_nonce;

        Ok(updated)
    }
}

/// Cryptographic HMAC-SHA256 Signer for audit flight logs and tamper-evident event streams.
pub struct AuditSigner {
    key: Zeroizing<Vec<u8>>,
}

impl AuditSigner {
    pub fn new(secret_key: &[u8]) -> Self {
        Self {
            key: Zeroizing::new(secret_key.to_vec()),
        }
    }

    /// Generates a cryptographically strong random 256-bit HMAC signing key.
    pub fn generate_key_bytes() -> [u8; 32] {
        let mut key = [0u8; 32];
        SysRng
            .try_fill_bytes(&mut key)
            .expect("operating-system random source unavailable");
        key
    }

    /// Generates a cryptographically strong random signing key.
    pub fn generate() -> Self {
        let key = Self::generate_key_bytes();
        Self::new(&key)
    }

    /// Produces a hex-encoded HMAC-SHA256 signature for the given input slice.
    pub fn sign(&self, data: &[u8]) -> String {
        let mut mac = <HmacSha256 as KeyInit>::new_from_slice(&self.key)
            .expect("HMAC supports arbitrary key length");
        mac.update(data);
        let result = mac.finalize();
        format!("{:x}", result.into_bytes())
    }

    /// Verifies the HMAC-SHA256 signature against the provided data in constant time.
    pub fn verify(&self, data: &[u8], signature_hex: &str) -> Result<(), CryptoError> {
        let decoded = hex_decode(signature_hex)
            .map_err(|e| CryptoError::InvalidSignatureFormat(e.to_string()))?;

        let mut mac = <HmacSha256 as KeyInit>::new_from_slice(&self.key)
            .expect("HMAC supports arbitrary key length");
        mac.update(data);
        mac.verify_slice(&decoded)
            .map_err(|_| CryptoError::SignatureMismatch)
    }
}

/// Encrypted high-dimensional vector embedding storage.
/// Protects vector weights and representations at rest with per-tenant envelope encryption,
/// zeroizing all plaintext representations upon retrieval.
pub struct EncryptedEmbeddingStore {
    encryptor: EnvelopeEncryptor,
    envelopes: RwLock<HashMap<TenantId, HashMap<String, EncryptedEnvelope>>>,
}

impl EncryptedEmbeddingStore {
    pub fn new(encryptor: EnvelopeEncryptor) -> Self {
        Self {
            encryptor,
            envelopes: RwLock::new(HashMap::new()),
        }
    }

    /// Encrypts and persists a float embedding vector for a given tenant.
    pub fn put_embedding(
        &self,
        tenant_id: &TenantId,
        embedding_id: &str,
        vector: &[f32],
    ) -> Result<(), CryptoError> {
        // Serialize f32 slice to little-endian bytes
        let mut bytes = Vec::with_capacity(vector.len() * 4);
        for &val in vector {
            bytes.extend_from_slice(&val.to_le_bytes());
        }

        let envelope = self
            .encryptor
            .encrypt(tenant_id, &bytes, Some(embedding_id.as_bytes()))?;
        bytes.zeroize();

        let mut guard = self
            .envelopes
            .write()
            .map_err(|_| CryptoError::AeadError("Embedding store lock poisoned".into()))?;
        guard
            .entry(tenant_id.clone())
            .or_default()
            .insert(embedding_id.to_string(), envelope);

        Ok(())
    }

    /// Decrypts an embedding directly into an `EphemeralScratchVector` with guaranteed zeroization.
    pub fn get_embedding(
        &self,
        tenant_id: &TenantId,
        embedding_id: &str,
    ) -> Result<EphemeralScratchVector, CryptoError> {
        let guard = self
            .envelopes
            .read()
            .map_err(|_| CryptoError::AeadError("Embedding store lock poisoned".into()))?;
        let tenant_map = guard.get(tenant_id).ok_or_else(|| {
            CryptoError::DecryptionFailed(format!("No embeddings for tenant: '{tenant_id}'"))
        })?;

        let envelope = tenant_map.get(embedding_id).ok_or_else(|| {
            CryptoError::DecryptionFailed(format!("Embedding not found: '{embedding_id}'"))
        })?;

        let decrypted_buf = self.encryptor.decrypt(envelope)?;
        let bytes = decrypted_buf.as_bytes();

        if !bytes.len().is_multiple_of(4) {
            return Err(CryptoError::CorruptedEnvelope(
                "Decrypted embedding byte length is not a multiple of 4".into(),
            ));
        }

        let (chunks, _) = bytes.as_chunks::<4>();
        let mut floats = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            floats.push(f32::from_le_bytes(*chunk));
        }

        Ok(EphemeralScratchVector::new(floats))
    }
}

/// Helper for constant-time or simple hex decoding.
fn hex_decode(s: &str) -> Result<Vec<u8>, &'static str> {
    if !s.is_ascii() {
        return Err("Invalid hex character");
    }
    if !s.len().is_multiple_of(2) {
        return Err("Odd hex string length");
    }
    let mut bytes = Vec::with_capacity(s.len() / 2);
    for chunk in s.as_bytes().as_chunks::<2>().0 {
        let byte_str = std::str::from_utf8(chunk).map_err(|_| "Invalid hex character")?;
        let byte = u8::from_str_radix(byte_str, 16).map_err(|_| "Invalid hex character")?;
        bytes.push(byte);
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_envelope_encryption_and_decryption_roundtrip() {
        let kek = RootKeyEncryptionKey::generate("root-kek-v1");
        let encryptor = EnvelopeEncryptor::new(kek);
        let tenant = TenantId::new("tenant-acme");

        let plaintext = b"Strict confidential prompt payload for agent inference.";
        let aad = b"context-session-42";

        let envelope = encryptor
            .encrypt(&tenant, plaintext, Some(aad))
            .expect("Encryption should succeed");

        assert_eq!(envelope.tenant_id, "tenant-acme");
        assert_eq!(envelope.kek_id, "root-kek-v1");
        assert!(!envelope.ciphertext.is_empty());
        assert_ne!(envelope.ciphertext, plaintext);

        let decrypted = encryptor
            .decrypt(&envelope)
            .expect("Decryption should succeed");

        assert_eq!(decrypted.as_bytes(), plaintext);
    }

    #[test]
    fn test_tampered_ciphertext_fails_aead_verification() {
        let kek = RootKeyEncryptionKey::generate("root-kek-v1");
        let encryptor = EnvelopeEncryptor::new(kek);
        let tenant = TenantId::new("tenant-security");

        let plaintext = b"Sensitive tenant data.";
        let mut envelope = encryptor
            .encrypt(&tenant, plaintext, None)
            .expect("Encryption succeeds");

        // Tamper with ciphertext by flipping a single bit
        if let Some(byte) = envelope.ciphertext.first_mut() {
            *byte ^= 0x01;
        }

        let res = encryptor.decrypt(&envelope);
        assert!(res.is_err(), "Decryption must fail on corrupted ciphertext");
    }

    #[test]
    fn test_tampered_aad_fails_verification() {
        let kek = RootKeyEncryptionKey::generate("root-kek-v1");
        let encryptor = EnvelopeEncryptor::new(kek);
        let tenant = TenantId::new("tenant-security");

        let plaintext = b"Sensitive tenant data with AAD.";
        let mut envelope = encryptor
            .encrypt(&tenant, plaintext, Some(b"valid-aad"))
            .expect("Encryption succeeds");

        // Tamper with associated data
        envelope.aad = Some(b"corrupted-aad".to_vec());

        let res = encryptor.decrypt(&envelope);
        assert!(res.is_err(), "Decryption must fail on mismatched AAD");
    }

    #[test]
    fn test_kek_rotation_and_re_wrapping() {
        let kek1 = RootKeyEncryptionKey::generate("kek-2026-q1");
        let encryptor = EnvelopeEncryptor::new(kek1);
        let tenant = TenantId::new("tenant-fintech");

        let plaintext = b"Financial transaction log chunk.";
        let envelope1 = encryptor
            .encrypt(&tenant, plaintext, None)
            .expect("Encrypt with KEK1");
        assert_eq!(envelope1.kek_id, "kek-2026-q1");

        // Rotate to KEK2
        let kek2 = RootKeyEncryptionKey::generate("kek-2026-q2");
        let new_id = encryptor.rotate_kek(kek2);
        assert_eq!(new_id, "kek-2026-q2");
        assert_eq!(encryptor.active_kek_id(), "kek-2026-q2");

        // Re-wrap envelope1 under KEK2 without re-encrypting payload
        let rewrapped = encryptor
            .re_wrap_envelope(&envelope1, "kek-2026-q2")
            .expect("Re-wrap should succeed");

        assert_eq!(rewrapped.kek_id, "kek-2026-q2");
        assert_ne!(rewrapped.wrapped_dek, envelope1.wrapped_dek);
        assert_eq!(rewrapped.ciphertext, envelope1.ciphertext); // Payload ciphertext unchanged!

        // Decrypt with re-wrapped envelope
        let decrypted = encryptor
            .decrypt(&rewrapped)
            .expect("Decryption with new KEK succeeds");
        assert_eq!(decrypted.as_bytes(), plaintext);
    }

    #[test]
    fn test_audit_signer_hmac_verification_and_tamper_detection() {
        let signer = AuditSigner::generate();
        let payload = b"canonical-flight-recorder-frame-sha256-hash-value";

        let signature = signer.sign(payload);
        assert!(!signature.is_empty());

        // Verification succeeds with unaltered data
        let res = signer.verify(payload, &signature);
        assert!(res.is_ok(), "Signature must verify on clean data");

        // Verification fails when payload is altered
        let tampered_payload = b"canonical-flight-recorder-frame-tampered-data";
        let tampered_res = signer.verify(tampered_payload, &signature);
        assert!(
            tampered_res.is_err(),
            "Signature must fail on tampered payload"
        );
    }

    #[test]
    fn test_encrypted_embedding_store_roundtrip_and_zeroization() {
        let kek = RootKeyEncryptionKey::generate("root-kek-embed");
        let encryptor = EnvelopeEncryptor::new(kek);
        let store = EncryptedEmbeddingStore::new(encryptor);
        let tenant = TenantId::new("tenant-embeddings");

        let original_vector = vec![0.1234, -0.5678, 0.9999, 0.0001];
        store
            .put_embedding(&tenant, "embed-query-1", &original_vector)
            .expect("Put embedding");

        let mut retrieved = store
            .get_embedding(&tenant, "embed-query-1")
            .expect("Get embedding");

        assert_eq!(retrieved.as_slice(), original_vector.as_slice());

        // Zeroization test
        retrieved.zeroize();
        assert!(retrieved.is_zeroed());
        assert_eq!(retrieved.as_slice(), &[0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn test_hex_decode_rejects_multibyte_utf8_without_panic() {
        assert!(hex_decode("aéa").is_err());
        assert!(hex_decode("🔑").is_err());
        assert_eq!(
            hex_decode("deadbeef").expect("valid hex"),
            vec![0xde, 0xad, 0xbe, 0xef]
        );
    }

    #[test]
    fn test_encrypted_envelope_uses_current_utc_timestamp() {
        let kek = RootKeyEncryptionKey::generate("kek-ts");
        let encryptor = EnvelopeEncryptor::new(kek);
        let tenant = TenantId::new("tenant-ts");
        let envelope = encryptor
            .encrypt(&tenant, b"hello", None)
            .expect("Encryption succeeds");
        assert_ne!(envelope.created_at_utc, "2026-11-09T00:00:00Z");
        assert!(chrono::DateTime::parse_from_rfc3339(&envelope.created_at_utc).is_ok());
    }
}
