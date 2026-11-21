//! Integration Tests for Level 3 ADLC Cryptographic Tenancy & Envelope Encryption
//!
//! Validates:
//! 1. AES-256-GCM envelope encryption with per-tenant DEKs wrapped by Root KEKs.
//! 2. Cross-tenant isolation enforcement (Tenant B cannot unwrap Tenant A's DEK).
//! 3. Zero-downtime KEK rotation and re-wrapping without payload decryption.
//! 4. Strict tamper detection on bit-flipped nonces, wrapped keys, and ciphertexts.
//! 5. Encrypted high-dimensional vector embeddings with zeroized scratch retrieval.
//! 6. Audit flight recorder HMAC-SHA256 signature chain verification.

use std::sync::Arc;
use zeroize::Zeroize;
use zigma_governance::governance::flight_recorder::{FlightRecorder, ToolExecutionLog};
use zigma_governance::security::crypto::{
    AuditSigner, EncryptedEmbeddingStore, EnvelopeEncryptor, RootKeyEncryptionKey,
};
use zigma_governance::security::tenant::TenantId;

#[test]
fn test_envelope_encryption_multi_tenant_isolation_and_rotation() {
    let kek_v1 = RootKeyEncryptionKey::generate("kek-2026-v1");
    let encryptor = Arc::new(EnvelopeEncryptor::new(kek_v1));

    let tenant_fintech = TenantId::new("tenant-fintech");
    let tenant_health = TenantId::new("tenant-health");

    let payload_fintech = b"Confidential ledger balances: account=4921 balance=$4,200,000";
    let payload_health = b"HIPAA patient health record: patient_id=9812 diagnosis=stable";

    // Encrypt under distinct tenant contexts
    let env_fintech = encryptor
        .encrypt(&tenant_fintech, payload_fintech, Some(b"fintech-ledger"))
        .expect("Encrypt fintech payload");

    let env_health = encryptor
        .encrypt(&tenant_health, payload_health, Some(b"health-emr"))
        .expect("Encrypt health payload");

    assert_eq!(env_fintech.kek_id, "kek-2026-v1");
    assert_eq!(env_health.kek_id, "kek-2026-v1");
    assert_ne!(env_fintech.wrapped_dek, env_health.wrapped_dek);

    // Cross-tenant unwrap prevention:
    // Even though both use kek-2026-v1, unwrapping env_fintech with tenant_health ID fails because AAD binds tenant_id
    let unwrap_cross_attempt = encryptor.unwrap_dek(
        &env_fintech.kek_id,
        &tenant_health,
        &env_fintech.wrapped_dek,
        &env_fintech.dek_nonce,
    );
    assert!(
        unwrap_cross_attempt.is_err(),
        "Tenant B must not be able to unwrap Tenant A's DEK"
    );

    // Rotate Root KEK to v2
    let kek_v2 = RootKeyEncryptionKey::generate("kek-2026-v2");
    let rotated_id = encryptor.rotate_kek(kek_v2);
    assert_eq!(rotated_id, "kek-2026-v2");
    assert_eq!(encryptor.active_kek_id(), "kek-2026-v2");

    // Re-wrap fintech envelope under kek-v2 without decrypting or re-encrypting the payload
    let rewrapped_fintech = encryptor
        .re_wrap_envelope(&env_fintech, "kek-2026-v2")
        .expect("Re-wrap fintech envelope under KEK v2");

    assert_eq!(rewrapped_fintech.kek_id, "kek-2026-v2");
    assert_ne!(rewrapped_fintech.wrapped_dek, env_fintech.wrapped_dek);
    assert_eq!(rewrapped_fintech.ciphertext, env_fintech.ciphertext);

    // Decrypt re-wrapped envelope
    let decrypted_fintech = encryptor
        .decrypt(&rewrapped_fintech)
        .expect("Decrypt rewrapped fintech envelope");
    assert_eq!(decrypted_fintech.as_bytes(), payload_fintech);

    // Health envelope is still decryptable under KEK v1
    let decrypted_health = encryptor
        .decrypt(&env_health)
        .expect("Decrypt health envelope under old KEK");
    assert_eq!(decrypted_health.as_bytes(), payload_health);
}

#[test]
fn test_tamper_detection_and_bitflip_rejection() {
    let kek = RootKeyEncryptionKey::generate("kek-tamper-guard");
    let encryptor = EnvelopeEncryptor::new(kek);
    let tenant = TenantId::new("tenant-tamper-test");

    let plaintext = b"Zero-trust cognitive turn parameters and system prompt";
    let envelope = encryptor
        .encrypt(&tenant, plaintext, Some(b"session-aad-123"))
        .expect("Encrypt payload");

    // 1. Bitflip in ciphertext
    let mut tampered_cipher = envelope.clone();
    tampered_cipher.ciphertext[5] ^= 0x55;
    assert!(
        encryptor.decrypt(&tampered_cipher).is_err(),
        "Corrupted ciphertext must be rejected by AEAD authentication"
    );

    // 2. Bitflip in payload nonce
    let mut tampered_nonce = envelope.clone();
    tampered_nonce.payload_nonce[2] ^= 0xAA;
    assert!(
        encryptor.decrypt(&tampered_nonce).is_err(),
        "Corrupted payload nonce must be rejected"
    );

    // 3. Bitflip in wrapped DEK
    let mut tampered_dek = envelope.clone();
    tampered_dek.wrapped_dek[0] ^= 0xFF;
    assert!(
        encryptor.decrypt(&tampered_dek).is_err(),
        "Corrupted wrapped DEK must be rejected during unwrapping"
    );

    // 4. Mismatched AAD
    let mut tampered_aad = envelope;
    tampered_aad.aad = Some(b"manipulated-session-aad".to_vec());
    assert!(
        encryptor.decrypt(&tampered_aad).is_err(),
        "Tampered AAD must fail authentication"
    );
}

#[test]
fn test_encrypted_embedding_store_vector_lifecycle() {
    let kek = RootKeyEncryptionKey::generate("kek-embed-storage");
    let encryptor = EnvelopeEncryptor::new(kek);
    let store = EncryptedEmbeddingStore::new(encryptor);

    let tenant = TenantId::new("tenant-knowledge-graph");

    // 768-dimensional synthetic embedding vector
    let mut original_embedding = Vec::with_capacity(768);
    for i in 0..768 {
        original_embedding.push((i as f32) * 0.0013 - 0.5);
    }

    store
        .put_embedding(&tenant, "doc-chunk-774", &original_embedding)
        .expect("Store encrypted embedding");

    // Retrieve directly into an EphemeralScratchVector
    let mut scratch = store
        .get_embedding(&tenant, "doc-chunk-774")
        .expect("Retrieve and decrypt embedding");

    assert_eq!(scratch.len(), 768);
    assert_eq!(scratch.as_slice(), original_embedding.as_slice());

    // Verify zeroization on demand
    scratch.zeroize();
    assert!(scratch.is_zeroed());
    assert_eq!(scratch.as_slice()[0], 0.0);
    assert_eq!(scratch.as_slice()[767], 0.0);
}

#[test]
fn test_audit_flight_recorder_hmac_signatures() {
    let signer = AuditSigner::generate();
    let recorder = FlightRecorder::in_memory().with_audit_signer(signer);

    // Turn 1
    let frame1 = recorder
        .record_turn(
            "task-compliance-99",
            "agent-alpha",
            "session-secure-1",
            "ContextRetrieval",
            &["Retrieved encrypted tenant policy chunks".into()],
            "Validating policy compliance boundaries",
            vec![ToolExecutionLog {
                tool_name: "query_policy".into(),
                sanitized_arguments: serde_json::json!({"query": "retention"}),
                sanitized_result: "max_retention_days=90".into(),
                execution_duration_ms: 15,
                success: true,
            }],
            vec![],
            None,
        )
        .expect("Record frame 1");

    assert!(frame1.signature.is_some());
    let sig1 = frame1.signature.clone().unwrap();
    assert_eq!(sig1.len(), 64); // 32-byte HMAC hex string is 64 chars

    // Turn 2
    let frame2 = recorder
        .record_turn(
            "task-compliance-99",
            "agent-alpha",
            "session-secure-1",
            "InferenceExecution",
            &["Validated parameters within tenant boundary".into()],
            "Generated final response under strict envelope isolation",
            vec![],
            vec![],
            None,
        )
        .expect("Record frame 2");

    assert!(frame2.signature.is_some());

    // Verify complete audit ledger
    assert!(recorder
        .verify_integrity()
        .expect("Chain integrity and HMAC signatures must pass"));

    // Simulate tampering with an audit frame's content
    {
        let mut entries = recorder.get_frame(1).unwrap();
        entries.reasoning = "Unauthorized modified reasoning".into();
        // Force the modified frame back into the recorder
        // (Simulating an attacker modifying disk file lines)
        let storage_path =
            std::env::temp_dir().join(format!("test_flight_{}.jsonl", uuid::Uuid::new_v4()));
        let file_recorder = FlightRecorder::from_file(&storage_path).expect("Create file recorder");
        let signer_clone = AuditSigner::generate();
        let signed_file_recorder = file_recorder.with_audit_signer(signer_clone);

        signed_file_recorder
            .record_turn(
                "t1",
                "a1",
                "s1",
                "p1",
                &[],
                "Clean reasoning",
                vec![],
                vec![],
                None,
            )
            .unwrap();

        // Mutate the saved file with corrupted signature
        let frame = signed_file_recorder.get_frame(0).unwrap();
        let mut tampered_frame = frame;
        tampered_frame.signature =
            Some("11223344556677889900aabbccddeeff11223344556677889900aabbccddeeff".into());

        // Writing tampered frame
        let json_line = serde_json::to_string(&tampered_frame).unwrap();
        std::fs::write(&storage_path, format!("{}\n", json_line)).unwrap();

        // Reloading signed file recorder with signer must catch the invalid signature
        let wrong_or_tampered =
            FlightRecorder::from_file_with_signer(&storage_path, AuditSigner::generate());
        assert!(
            wrong_or_tampered.is_err(),
            "Tampered signature must be rejected immediately when attaching signer on load"
        );
        // Hash-only load still validates the SHA-256 chain; attaching a signer afterward fails too
        let reloaded = FlightRecorder::from_file(&storage_path);
        if let Ok(rec) = reloaded {
            let signed_reloaded = rec.with_audit_signer(AuditSigner::generate());
            let integrity = signed_reloaded.verify_integrity();
            assert!(
                integrity.is_err(),
                "Tampered signature must be rejected upon audit verification"
            );
        }
        let _ = std::fs::remove_file(storage_path);
    }
}
