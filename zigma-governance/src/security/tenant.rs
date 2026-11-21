use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};
use thiserror::Error;
use uuid::Uuid;
use zeroize::{Zeroize, ZeroizeOnDrop};

/// Security and isolation errors encountered during multi-tenant execution.
#[derive(Debug, Error, PartialEq, Eq, Clone, Serialize, Deserialize)]
pub enum TenantSecurityError {
    #[error(
        "Cross-tenant access violation: requesting tenant '{requesting_tenant}' attempted unauthorized access to resource '{resource_id}' owned by tenant '{resource_tenant}'"
    )]
    CrossTenantAccessViolation {
        requesting_tenant: String,
        resource_tenant: String,
        resource_id: String,
    },

    #[error("Invalid tenant lifecycle transition: cannot transition from {from:?} to {to:?}")]
    InvalidLifecycleTransition {
        from: TenantLifecycleState,
        to: TenantLifecycleState,
    },

    #[error("Tenant context terminated: session '{session_id}' for tenant '{tenant_id}' is permanently terminated")]
    TenantTerminated {
        tenant_id: String,
        session_id: String,
    },

    #[error("Tenant context inactive: session '{session_id}' for tenant '{tenant_id}' is in state {current_state:?}")]
    InactiveContext {
        tenant_id: String,
        session_id: String,
        current_state: TenantLifecycleState,
    },

    #[error("Session context mismatch: expected session '{expected}', but received '{actual}'")]
    SessionMismatch { expected: String, actual: String },

    #[error("Resource not found in tenant namespace '{tenant_id}': {resource_id}")]
    ResourceNotFound {
        tenant_id: String,
        resource_id: String,
    },

    #[error("Embedding dimension mismatch: expected {expected}, got {actual}")]
    EmbeddingDimensionMismatch { expected: usize, actual: usize },
}

/// Strongly typed tenant identifier providing cryptographic namespace boundaries.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TenantId(pub String);

impl TenantId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    pub fn random() -> Self {
        Self(Uuid::new_v4().to_string())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for TenantId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl From<&str> for TenantId {
    fn from(s: &str) -> Self {
        Self::new(s)
    }
}

impl From<String> for TenantId {
    fn from(s: String) -> Self {
        Self(s)
    }
}

/// Strongly typed session identifier bound to an active cognitive execution stream.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SessionId(pub String);

impl SessionId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    pub fn random() -> Self {
        Self(Uuid::new_v4().to_string())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for SessionId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl From<&str> for SessionId {
    fn from(s: &str) -> Self {
        Self::new(s)
    }
}

impl From<String> for SessionId {
    fn from(s: String) -> Self {
        Self(s)
    }
}

/// Boundary isolation levels enforcing privacy partitions across tenants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum IsolationBoundary {
    /// In-process memory isolation with strict namespace checks and zeroization.
    SharedProcessIsolatedMemory,
    /// Cryptographically partitioned context envelopes with per-tenant encryption.
    CryptographicBoundary,
    /// Hardware-enforced trusted execution environment (TEE).
    HardwareEnclave,
}

/// Lifecycle states of a tenant execution context.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TenantLifecycleState {
    /// Context is allocated and undergoing credential/policy handshake.
    Initializing,
    /// Fully active context authorized for inference and state modification.
    Active,
    /// Temporarily suspended context; read/write operations rejected.
    Suspended,
    /// Flushing in-flight state and performing zeroization of buffers.
    Flushing,
    /// Terminated context; permanently evicted and inaccessible.
    Terminated,
}

fn default_revoked_flag() -> Arc<AtomicBool> {
    Arc::new(AtomicBool::new(false))
}

/// Execution context tracking tenant identity, session isolation, and lifecycle state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TenantContext {
    pub tenant_id: TenantId,
    pub session_id: SessionId,
    pub boundary: IsolationBoundary,
    pub state: TenantLifecycleState,
    pub created_at_epoch_ms: u64,
    pub metadata: HashMap<String, String>,
    #[serde(skip, default = "default_revoked_flag")]
    revoked: Arc<AtomicBool>,
}

impl TenantContext {
    pub fn new(tenant_id: TenantId, session_id: SessionId, boundary: IsolationBoundary) -> Self {
        let epoch_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        Self {
            tenant_id,
            session_id,
            boundary,
            state: TenantLifecycleState::Active,
            created_at_epoch_ms: epoch_ms,
            metadata: HashMap::new(),
            revoked: default_revoked_flag(),
        }
    }

    /// Returns `true` if this context or any cloned handle sharing its session has been revoked.
    pub fn is_revoked(&self) -> bool {
        self.state == TenantLifecycleState::Terminated || self.revoked.load(Ordering::Acquire)
    }

    /// Returns the effective lifecycle state accounting for shared session revocation across clones.
    pub fn effective_state(&self) -> TenantLifecycleState {
        if self.is_revoked() {
            TenantLifecycleState::Terminated
        } else {
            self.state
        }
    }

    /// Enforce state transition rules across the tenant lifecycle.
    pub fn transition_to(&mut self, next: TenantLifecycleState) -> Result<(), TenantSecurityError> {
        let current = self.effective_state();
        if current == TenantLifecycleState::Terminated {
            self.state = TenantLifecycleState::Terminated;
            return Err(TenantSecurityError::InvalidLifecycleTransition {
                from: TenantLifecycleState::Terminated,
                to: next,
            });
        }
        match (current, next) {
            (cur, target) if cur == target => Ok(()),
            (TenantLifecycleState::Initializing, TenantLifecycleState::Active)
            | (TenantLifecycleState::Active, TenantLifecycleState::Suspended)
            | (TenantLifecycleState::Suspended, TenantLifecycleState::Active)
            | (TenantLifecycleState::Active, TenantLifecycleState::Flushing)
            | (TenantLifecycleState::Suspended, TenantLifecycleState::Flushing)
            | (TenantLifecycleState::Flushing, TenantLifecycleState::Terminated)
            | (TenantLifecycleState::Active, TenantLifecycleState::Terminated)
            | (TenantLifecycleState::Suspended, TenantLifecycleState::Terminated) => {
                self.state = next;
                if next == TenantLifecycleState::Terminated {
                    self.revoked.store(true, Ordering::Release);
                }
                Ok(())
            }
            (from, to) => Err(TenantSecurityError::InvalidLifecycleTransition { from, to }),
        }
    }

    /// Verifies that the tenant context is active.
    pub fn assert_active(&self) -> Result<(), TenantSecurityError> {
        let current = self.effective_state();
        if current != TenantLifecycleState::Active {
            if current == TenantLifecycleState::Terminated {
                return Err(TenantSecurityError::TenantTerminated {
                    tenant_id: self.tenant_id.0.clone(),
                    session_id: self.session_id.0.clone(),
                });
            }
            return Err(TenantSecurityError::InactiveContext {
                tenant_id: self.tenant_id.0.clone(),
                session_id: self.session_id.0.clone(),
                current_state: current,
            });
        }
        Ok(())
    }

    /// Verifies that the requesting context matches the owner tenant of a target resource.
    pub fn assert_same_tenant(
        &self,
        other_tenant: &TenantId,
        resource_id: &str,
    ) -> Result<(), TenantSecurityError> {
        if self.tenant_id != *other_tenant {
            return Err(TenantSecurityError::CrossTenantAccessViolation {
                requesting_tenant: self.tenant_id.0.clone(),
                resource_tenant: other_tenant.0.clone(),
                resource_id: resource_id.to_string(),
            });
        }
        Ok(())
    }
}

/// Secure byte buffer that zeroizes its contents upon drop or eviction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZeroizingBuffer {
    data: Vec<u8>,
}

impl ZeroizingBuffer {
    pub fn new(data: Vec<u8>) -> Self {
        Self { data }
    }

    pub fn from_slice(slice: &[u8]) -> Self {
        Self {
            data: slice.to_vec(),
        }
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Inspect whether all bytes in the buffer have been zeroed.
    pub fn is_zeroed(&self) -> bool {
        self.data.iter().all(|&b| b == 0)
    }

    pub fn into_inner(mut self) -> Vec<u8> {
        std::mem::take(&mut self.data)
    }
}

impl Zeroize for ZeroizingBuffer {
    fn zeroize(&mut self) {
        for byte in self.data.iter_mut() {
            unsafe {
                std::ptr::write_volatile(byte as *mut u8, 0u8);
            }
        }
    }
}

impl Drop for ZeroizingBuffer {
    fn drop(&mut self) {
        self.zeroize();
    }
}

impl ZeroizeOnDrop for ZeroizingBuffer {}

/// Ephemeral float vector for embeddings and scratch activations.
/// Enforces volatile memory zeroization on drop.
#[derive(Debug, Clone, PartialEq)]
pub struct EphemeralScratchVector {
    data: Vec<f32>,
}

impl EphemeralScratchVector {
    pub fn new(data: Vec<f32>) -> Self {
        Self { data }
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Inspect whether all floating-point elements are zeroed.
    pub fn is_zeroed(&self) -> bool {
        self.data.iter().all(|&v| v == 0.0)
    }
}

impl Zeroize for EphemeralScratchVector {
    fn zeroize(&mut self) {
        for val in self.data.iter_mut() {
            unsafe {
                std::ptr::write_volatile(val as *mut f32, 0.0f32);
            }
        }
    }
}

impl Drop for EphemeralScratchVector {
    fn drop(&mut self) {
        self.zeroize();
    }
}

impl ZeroizeOnDrop for EphemeralScratchVector {}

/// Temporary prompt assembly buffer bound to a specific tenant context.
/// Holds system instructions, retrieved context chunks, and user prompts,
/// zeroizing all contents upon completion or session drop.
#[derive(Debug)]
pub struct PromptAssemblyBuffer {
    tenant_id: TenantId,
    session_id: SessionId,
    system_prompt: String,
    retrieved_contexts: Vec<String>,
    user_query: String,
    scratchpad: String,
}

impl PromptAssemblyBuffer {
    pub fn new(ctx: &TenantContext) -> Result<Self, TenantSecurityError> {
        ctx.assert_active()?;
        Ok(Self {
            tenant_id: ctx.tenant_id.clone(),
            session_id: ctx.session_id.clone(),
            system_prompt: String::new(),
            retrieved_contexts: Vec::new(),
            user_query: String::new(),
            scratchpad: String::new(),
        })
    }

    pub fn set_system_prompt(
        &mut self,
        ctx: &TenantContext,
        prompt: impl Into<String>,
    ) -> Result<(), TenantSecurityError> {
        ctx.assert_active()?;
        ctx.assert_same_tenant(&self.tenant_id, "prompt_assembly::system_prompt")?;
        if ctx.session_id != self.session_id {
            return Err(TenantSecurityError::SessionMismatch {
                expected: self.session_id.0.clone(),
                actual: ctx.session_id.0.clone(),
            });
        }
        self.system_prompt = prompt.into();
        Ok(())
    }

    pub fn append_context(
        &mut self,
        ctx: &TenantContext,
        context_chunk: impl Into<String>,
    ) -> Result<(), TenantSecurityError> {
        ctx.assert_active()?;
        ctx.assert_same_tenant(&self.tenant_id, "prompt_assembly::retrieved_contexts")?;
        if ctx.session_id != self.session_id {
            return Err(TenantSecurityError::SessionMismatch {
                expected: self.session_id.0.clone(),
                actual: ctx.session_id.0.clone(),
            });
        }
        self.retrieved_contexts.push(context_chunk.into());
        Ok(())
    }

    pub fn set_user_query(
        &mut self,
        ctx: &TenantContext,
        query: impl Into<String>,
    ) -> Result<(), TenantSecurityError> {
        ctx.assert_active()?;
        ctx.assert_same_tenant(&self.tenant_id, "prompt_assembly::user_query")?;
        if ctx.session_id != self.session_id {
            return Err(TenantSecurityError::SessionMismatch {
                expected: self.session_id.0.clone(),
                actual: ctx.session_id.0.clone(),
            });
        }
        self.user_query = query.into();
        Ok(())
    }

    pub fn append_scratchpad(
        &mut self,
        ctx: &TenantContext,
        note: impl Into<String>,
    ) -> Result<(), TenantSecurityError> {
        ctx.assert_active()?;
        ctx.assert_same_tenant(&self.tenant_id, "prompt_assembly::scratchpad")?;
        if ctx.session_id != self.session_id {
            return Err(TenantSecurityError::SessionMismatch {
                expected: self.session_id.0.clone(),
                actual: ctx.session_id.0.clone(),
            });
        }
        self.scratchpad.push_str(&note.into());
        Ok(())
    }

    /// Assembles the complete prompt into an ephemeral zeroizing byte buffer.
    pub fn assemble_prompt(
        &self,
        ctx: &TenantContext,
    ) -> Result<ZeroizingBuffer, TenantSecurityError> {
        ctx.assert_active()?;
        ctx.assert_same_tenant(&self.tenant_id, "prompt_assembly::assemble")?;
        if ctx.session_id != self.session_id {
            return Err(TenantSecurityError::SessionMismatch {
                expected: self.session_id.0.clone(),
                actual: ctx.session_id.0.clone(),
            });
        }

        let mut assembled = String::with_capacity(
            self.system_prompt.len()
                + self.user_query.len()
                + self.scratchpad.len()
                + self
                    .retrieved_contexts
                    .iter()
                    .map(|c| c.len() + 10)
                    .sum::<usize>(),
        );

        if !self.system_prompt.is_empty() {
            assembled.push_str("### System Instructions:\n");
            assembled.push_str(&self.system_prompt);
            assembled.push_str("\n\n");
        }

        if !self.retrieved_contexts.is_empty() {
            assembled.push_str("### Retrieved Context:\n");
            for (idx, chunk) in self.retrieved_contexts.iter().enumerate() {
                assembled.push_str(&format!("[Context {}] {}\n", idx + 1, chunk));
            }
            assembled.push('\n');
        }

        if !self.user_query.is_empty() {
            assembled.push_str("### User Query:\n");
            assembled.push_str(&self.user_query);
            assembled.push('\n');
        }

        Ok(ZeroizingBuffer::new(assembled.into_bytes()))
    }

    /// Explicitly zeroize and clear all buffered text.
    pub fn clear_and_zeroize(&mut self) {
        self.zeroize();
    }
}

impl Zeroize for PromptAssemblyBuffer {
    fn zeroize(&mut self) {
        self.system_prompt.zeroize();
        for ctx in self.retrieved_contexts.iter_mut() {
            ctx.zeroize();
        }
        self.retrieved_contexts.clear();
        self.user_query.zeroize();
        self.scratchpad.zeroize();
    }
}

impl Drop for PromptAssemblyBuffer {
    fn drop(&mut self) {
        self.zeroize();
    }
}

impl ZeroizeOnDrop for PromptAssemblyBuffer {}

type TenantCacheEntries = HashMap<String, (SessionId, ZeroizingBuffer)>;

/// In-memory Key-Value cache with strict tenant namespace segregation.
/// Supports atomic eviction and automatic zeroization of cached data.
#[derive(Debug, Default)]
pub struct TenantKvCache {
    /// Maps TenantId -> (Key -> (SessionId, ZeroizingBuffer))
    store: RwLock<HashMap<TenantId, TenantCacheEntries>>,
}

impl TenantKvCache {
    pub fn new() -> Self {
        Self {
            store: RwLock::new(HashMap::new()),
        }
    }

    /// Inserts a key-value entry scoped strictly under the tenant's namespace.
    pub fn put(
        &self,
        ctx: &TenantContext,
        key: &str,
        value: Vec<u8>,
    ) -> Result<(), TenantSecurityError> {
        ctx.assert_active()?;

        let mut lock = self
            .store
            .write()
            .map_err(|_| TenantSecurityError::ResourceNotFound {
                tenant_id: ctx.tenant_id.0.clone(),
                resource_id: key.to_string(),
            })?;

        let tenant_map = lock.entry(ctx.tenant_id.clone()).or_default();
        tenant_map.insert(
            key.to_string(),
            (ctx.session_id.clone(), ZeroizingBuffer::new(value)),
        );
        Ok(())
    }

    /// Retrieves an entry within the requesting tenant's namespace.
    /// Returns None if the key does not exist for this tenant, even if it exists for another.
    pub fn get(
        &self,
        ctx: &TenantContext,
        key: &str,
    ) -> Result<Option<ZeroizingBuffer>, TenantSecurityError> {
        ctx.assert_active()?;

        let lock = self
            .store
            .read()
            .map_err(|_| TenantSecurityError::ResourceNotFound {
                tenant_id: ctx.tenant_id.0.clone(),
                resource_id: key.to_string(),
            })?;

        let res = lock
            .get(&ctx.tenant_id)
            .and_then(|tenant_map| tenant_map.get(key))
            .map(|(_, buf)| buf.clone());

        Ok(res)
    }

    /// Attempts to access a resource owned by `target_tenant`.
    /// Immediately returns a `CrossTenantAccessViolation` if target_tenant does not match context.
    pub fn get_or_deny(
        &self,
        ctx: &TenantContext,
        target_tenant: &TenantId,
        key: &str,
    ) -> Result<Option<ZeroizingBuffer>, TenantSecurityError> {
        ctx.assert_active()?;
        ctx.assert_same_tenant(target_tenant, key)?;
        self.get(ctx, key)
    }

    /// Removes an entry within the requesting tenant's namespace.
    pub fn remove(&self, ctx: &TenantContext, key: &str) -> Result<bool, TenantSecurityError> {
        ctx.assert_active()?;

        let mut lock = self
            .store
            .write()
            .map_err(|_| TenantSecurityError::ResourceNotFound {
                tenant_id: ctx.tenant_id.0.clone(),
                resource_id: key.to_string(),
            })?;

        if let Some(tenant_map) = lock.get_mut(&ctx.tenant_id) {
            Ok(tenant_map.remove(key).is_some())
        } else {
            Ok(false)
        }
    }

    /// Evicts all cached entries belonging to a given session within a tenant namespace.
    /// Dropping the `ZeroizingBuffer` instances triggers volatile zeroization in RAM.
    pub fn evict_session(&self, ctx: &TenantContext) -> Result<usize, TenantSecurityError> {
        let mut lock = self
            .store
            .write()
            .map_err(|_| TenantSecurityError::ResourceNotFound {
                tenant_id: ctx.tenant_id.0.clone(),
                resource_id: "session_evict".to_string(),
            })?;

        if let Some(tenant_map) = lock.get_mut(&ctx.tenant_id) {
            let before = tenant_map.len();
            tenant_map.retain(|_, (sess, _)| sess != &ctx.session_id);
            Ok(before - tenant_map.len())
        } else {
            Ok(0)
        }
    }

    /// Evicts all cached entries belonging to a tenant.
    pub fn evict_tenant(&self, tenant_id: &TenantId) -> usize {
        if let Ok(mut lock) = self.store.write() {
            if let Some(tenant_map) = lock.remove(tenant_id) {
                tenant_map.len()
            } else {
                0
            }
        } else {
            0
        }
    }

    /// Returns the number of active entries for a specific tenant.
    pub fn tenant_entry_count(&self, tenant_id: &TenantId) -> usize {
        self.store
            .read()
            .ok()
            .and_then(|lock| lock.get(tenant_id).map(|m| m.len()))
            .unwrap_or(0)
    }
}

/// Compute cosine similarity between two float vectors.
fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut norm_a = 0.0f32;
    let mut norm_b = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    if norm_a <= f32::EPSILON || norm_b <= f32::EPSILON {
        return 0.0;
    }
    (dot / (norm_a.sqrt() * norm_b.sqrt())).clamp(-1.0, 1.0)
}

/// In-memory embedding registry enforcing strict tenant segregation.
/// Search queries only scan embeddings within the caller's tenant boundary.
#[derive(Debug, Default)]
pub struct TenantEmbeddingRegistry {
    /// Maps TenantId -> (doc_id -> EphemeralScratchVector)
    registry: RwLock<HashMap<TenantId, HashMap<String, EphemeralScratchVector>>>,
}

impl TenantEmbeddingRegistry {
    pub fn new() -> Self {
        Self {
            registry: RwLock::new(HashMap::new()),
        }
    }

    /// Registers a document embedding vector within the tenant's private namespace.
    pub fn register(
        &self,
        ctx: &TenantContext,
        doc_id: &str,
        vector: Vec<f32>,
    ) -> Result<(), TenantSecurityError> {
        ctx.assert_active()?;

        let mut lock =
            self.registry
                .write()
                .map_err(|_| TenantSecurityError::ResourceNotFound {
                    tenant_id: ctx.tenant_id.0.clone(),
                    resource_id: doc_id.to_string(),
                })?;

        let tenant_map = lock.entry(ctx.tenant_id.clone()).or_default();
        tenant_map.insert(doc_id.to_string(), EphemeralScratchVector::new(vector));
        Ok(())
    }

    /// Retrieves an embedding vector strictly from the requesting tenant's namespace.
    pub fn get(
        &self,
        ctx: &TenantContext,
        doc_id: &str,
    ) -> Result<Option<EphemeralScratchVector>, TenantSecurityError> {
        ctx.assert_active()?;

        let lock = self
            .registry
            .read()
            .map_err(|_| TenantSecurityError::ResourceNotFound {
                tenant_id: ctx.tenant_id.0.clone(),
                resource_id: doc_id.to_string(),
            })?;

        let res = lock
            .get(&ctx.tenant_id)
            .and_then(|tenant_map| tenant_map.get(doc_id))
            .cloned();

        Ok(res)
    }

    /// Executes similarity search over the requesting tenant's vectors ONLY.
    /// Embeddings of other tenants are completely invisible to this query.
    pub fn search(
        &self,
        ctx: &TenantContext,
        query: &[f32],
        top_k: usize,
    ) -> Result<Vec<(String, f32)>, TenantSecurityError> {
        ctx.assert_active()?;

        let lock = self
            .registry
            .read()
            .map_err(|_| TenantSecurityError::ResourceNotFound {
                tenant_id: ctx.tenant_id.0.clone(),
                resource_id: "search".to_string(),
            })?;

        let tenant_map = match lock.get(&ctx.tenant_id) {
            Some(map) => map,
            None => return Ok(Vec::new()),
        };

        let mut scores = Vec::with_capacity(tenant_map.len());
        for (doc_id, vector) in tenant_map.iter() {
            if vector.len() != query.len() {
                return Err(TenantSecurityError::EmbeddingDimensionMismatch {
                    expected: query.len(),
                    actual: vector.len(),
                });
            }
            let sim = cosine_similarity(query, vector.as_slice());
            scores.push((doc_id.clone(), sim));
        }

        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scores.truncate(top_k);
        Ok(scores)
    }

    /// Evicts all embeddings belonging to a tenant, zeroizing vectors on drop.
    pub fn evict_tenant(&self, tenant_id: &TenantId) -> usize {
        if let Ok(mut lock) = self.registry.write() {
            if let Some(tenant_map) = lock.remove(tenant_id) {
                tenant_map.len()
            } else {
                0
            }
        } else {
            0
        }
    }

    /// Returns the number of registered embeddings for a tenant.
    pub fn tenant_embedding_count(&self, tenant_id: &TenantId) -> usize {
        self.registry
            .read()
            .ok()
            .and_then(|lock| lock.get(tenant_id).map(|m| m.len()))
            .unwrap_or(0)
    }
}

/// Orchestrator for tenant isolation, lifecycle management, and resource governance.
#[derive(Debug, Default)]
pub struct TenantIsolationManager {
    sessions: RwLock<HashMap<SessionId, TenantContext>>,
    kv_cache: Arc<TenantKvCache>,
    embedding_registry: Arc<TenantEmbeddingRegistry>,
}

impl TenantIsolationManager {
    pub fn new() -> Self {
        Self {
            sessions: RwLock::new(HashMap::new()),
            kv_cache: Arc::new(TenantKvCache::new()),
            embedding_registry: Arc::new(TenantEmbeddingRegistry::new()),
        }
    }

    /// Creates and registers an active session for a tenant.
    pub fn create_session(
        &self,
        tenant_id: TenantId,
        boundary: IsolationBoundary,
    ) -> Result<TenantContext, TenantSecurityError> {
        let session_id = SessionId::random();
        let ctx = TenantContext::new(tenant_id, session_id.clone(), boundary);

        let mut lock =
            self.sessions
                .write()
                .map_err(|_| TenantSecurityError::ResourceNotFound {
                    tenant_id: ctx.tenant_id.0.clone(),
                    resource_id: session_id.0.clone(),
                })?;

        lock.insert(session_id, ctx.clone());
        Ok(ctx)
    }

    /// Retrieves an active tenant context by session ID.
    pub fn get_session(&self, session_id: &SessionId) -> Option<TenantContext> {
        self.sessions
            .read()
            .ok()
            .and_then(|lock| lock.get(session_id).cloned())
    }

    /// Terminates a tenant session, evicts its cached KV entries, and marks state Terminated.
    pub fn terminate_session(
        &self,
        session_id: &SessionId,
    ) -> Result<TenantContext, TenantSecurityError> {
        let mut lock =
            self.sessions
                .write()
                .map_err(|_| TenantSecurityError::ResourceNotFound {
                    tenant_id: "unknown".to_string(),
                    resource_id: session_id.0.clone(),
                })?;

        let ctx =
            lock.get_mut(session_id)
                .ok_or_else(|| TenantSecurityError::ResourceNotFound {
                    tenant_id: "unknown".to_string(),
                    resource_id: session_id.0.clone(),
                })?;

        ctx.transition_to(TenantLifecycleState::Flushing)?;
        self.kv_cache.evict_session(ctx)?;
        ctx.transition_to(TenantLifecycleState::Terminated)?;

        Ok(ctx.clone())
    }

    pub fn kv_cache(&self) -> &TenantKvCache {
        &self.kv_cache
    }

    pub fn embedding_registry(&self) -> &TenantEmbeddingRegistry {
        &self.embedding_registry
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::thread;

    #[test]
    fn test_tenant_context_lifecycle_transitions() {
        let mut ctx = TenantContext::new(
            TenantId::new("tenant-alpha"),
            SessionId::new("session-1"),
            IsolationBoundary::SharedProcessIsolatedMemory,
        );

        assert_eq!(ctx.state, TenantLifecycleState::Active);
        assert!(ctx.assert_active().is_ok());

        // Suspend
        assert!(ctx.transition_to(TenantLifecycleState::Suspended).is_ok());
        assert_eq!(ctx.state, TenantLifecycleState::Suspended);
        assert!(ctx.assert_active().is_err());

        // Resume to Active
        assert!(ctx.transition_to(TenantLifecycleState::Active).is_ok());
        assert!(ctx.assert_active().is_ok());

        // Flush & Terminate
        assert!(ctx.transition_to(TenantLifecycleState::Flushing).is_ok());
        assert!(ctx.transition_to(TenantLifecycleState::Terminated).is_ok());

        // Transitioning from Terminated should fail
        assert!(ctx.transition_to(TenantLifecycleState::Active).is_err());
        assert_eq!(
            ctx.assert_active().unwrap_err(),
            TenantSecurityError::TenantTerminated {
                tenant_id: "tenant-alpha".into(),
                session_id: "session-1".into(),
            }
        );
    }

    #[test]
    fn test_zeroizing_buffer_and_scratch_vector_zeroization() {
        let mut buf = ZeroizingBuffer::new(vec![0xAA, 0xBB, 0xCC, 0xDD]);
        assert!(!buf.is_zeroed());
        assert_eq!(buf.len(), 4);

        buf.zeroize();
        assert!(buf.is_zeroed());
        assert_eq!(buf.as_bytes(), &[0, 0, 0, 0]);

        let mut scratch = EphemeralScratchVector::new(vec![1.5, -2.5, 4.25]);
        assert!(!scratch.is_zeroed());

        scratch.zeroize();
        assert!(scratch.is_zeroed());
        assert_eq!(scratch.as_slice(), &[0.0, 0.0, 0.0]);
    }

    #[test]
    fn test_prompt_assembly_buffer_isolation_and_zeroization() {
        let ctx_a = TenantContext::new(
            TenantId::new("tenant-a"),
            SessionId::new("session-a"),
            IsolationBoundary::SharedProcessIsolatedMemory,
        );

        let ctx_b = TenantContext::new(
            TenantId::new("tenant-b"),
            SessionId::new("session-b"),
            IsolationBoundary::SharedProcessIsolatedMemory,
        );

        let mut prompt_buf =
            PromptAssemblyBuffer::new(&ctx_a).expect("Buffer creation should succeed");

        prompt_buf
            .set_system_prompt(&ctx_a, "You are a secure systems agent.")
            .expect("Setting system prompt should succeed");
        prompt_buf
            .append_context(&ctx_a, "Secret proprietary context chunk 1")
            .expect("Appending context should succeed");
        prompt_buf
            .set_user_query(&ctx_a, "Analyze memory isolation")
            .expect("Setting query should succeed");

        // Tenant B trying to append or read from Tenant A's prompt buffer must be blocked
        let cross_access = prompt_buf.append_context(&ctx_b, "Malicious injected context");
        assert!(matches!(
            cross_access,
            Err(TenantSecurityError::CrossTenantAccessViolation { .. })
        ));

        let cross_assemble = prompt_buf.assemble_prompt(&ctx_b);
        assert!(matches!(
            cross_assemble,
            Err(TenantSecurityError::CrossTenantAccessViolation { .. })
        ));

        // Legitimate assembly by Tenant A
        let assembled = prompt_buf
            .assemble_prompt(&ctx_a)
            .expect("Assembly should succeed");
        let prompt_text = String::from_utf8(assembled.into_inner()).expect("UTF8 string");
        assert!(prompt_text.contains("Secret proprietary context chunk 1"));

        // Clear and zeroize
        prompt_buf.clear_and_zeroize();
        let assembled_after = prompt_buf
            .assemble_prompt(&ctx_a)
            .expect("Assembly succeeds but empty");
        let empty_prompt = String::from_utf8(assembled_after.into_inner()).expect("UTF8 string");
        assert!(!empty_prompt.contains("Secret proprietary context chunk 1"));
    }

    #[test]
    fn test_tenant_kv_cache_strict_segregation() {
        let cache = TenantKvCache::new();

        let ctx_1 = TenantContext::new(
            TenantId::new("tenant-1"),
            SessionId::new("sess-1"),
            IsolationBoundary::SharedProcessIsolatedMemory,
        );

        let ctx_2 = TenantContext::new(
            TenantId::new("tenant-2"),
            SessionId::new("sess-2"),
            IsolationBoundary::SharedProcessIsolatedMemory,
        );

        let shared_key = "user_profile_cache";

        // Tenant 1 stores data
        cache
            .put(&ctx_1, shared_key, b"TENANT_1_SENSITIVE_DATA".to_vec())
            .expect("Put should succeed");

        // Tenant 2 stores data under identical key
        cache
            .put(&ctx_2, shared_key, b"TENANT_2_DIFFERENT_DATA".to_vec())
            .expect("Put should succeed");

        // Tenant 1 retrieves its own data
        let res_1 = cache
            .get(&ctx_1, shared_key)
            .unwrap()
            .expect("Should find tenant 1 key");
        assert_eq!(res_1.as_bytes(), b"TENANT_1_SENSITIVE_DATA");

        // Tenant 2 retrieves its own data
        let res_2 = cache
            .get(&ctx_2, shared_key)
            .unwrap()
            .expect("Should find tenant 2 key");
        assert_eq!(res_2.as_bytes(), b"TENANT_2_DIFFERENT_DATA");

        // Explicit cross-tenant access denial
        let deny = cache.get_or_deny(&ctx_1, &ctx_2.tenant_id, shared_key);
        assert!(matches!(
            deny,
            Err(TenantSecurityError::CrossTenantAccessViolation { .. })
        ));

        // Evict Tenant 1
        assert_eq!(cache.evict_tenant(&ctx_1.tenant_id), 1);
        assert_eq!(cache.get(&ctx_1, shared_key).unwrap(), None);

        // Tenant 2 data remains untouched
        let res_2_after = cache
            .get(&ctx_2, shared_key)
            .unwrap()
            .expect("Tenant 2 still exists");
        assert_eq!(res_2_after.as_bytes(), b"TENANT_2_DIFFERENT_DATA");
    }

    #[test]
    fn test_tenant_embedding_registry_segregated_search() {
        let registry = TenantEmbeddingRegistry::new();

        let ctx_a = TenantContext::new(
            TenantId::new("tenant-fintech"),
            SessionId::new("sess-fin"),
            IsolationBoundary::SharedProcessIsolatedMemory,
        );

        let ctx_b = TenantContext::new(
            TenantId::new("tenant-healthcare"),
            SessionId::new("sess-health"),
            IsolationBoundary::SharedProcessIsolatedMemory,
        );

        // Vector dim = 3
        registry
            .register(&ctx_a, "fintech_doc_1", vec![1.0, 0.0, 0.0])
            .expect("Register doc 1");
        registry
            .register(&ctx_a, "fintech_doc_2", vec![0.8, 0.2, 0.0])
            .expect("Register doc 2");

        registry
            .register(&ctx_b, "health_doc_1", vec![1.0, 0.0, 0.0])
            .expect("Register health doc 1");

        // Search by fintech tenant: should ONLY find fintech docs
        let query = vec![0.9, 0.1, 0.0];
        let search_results = registry
            .search(&ctx_a, &query, 10)
            .expect("Search should succeed");

        assert_eq!(search_results.len(), 2);
        assert_eq!(search_results[0].0, "fintech_doc_1");
        assert_eq!(search_results[1].0, "fintech_doc_2");

        // Verify health_doc_1 was never returned to fintech tenant
        assert!(search_results.iter().all(|(id, _)| !id.contains("health")));

        // Search by healthcare tenant: should ONLY find health doc
        let health_results = registry
            .search(&ctx_b, &query, 10)
            .expect("Search should succeed");
        assert_eq!(health_results.len(), 1);
        assert_eq!(health_results[0].0, "health_doc_1");
    }

    #[test]
    fn test_concurrent_multi_tenant_isolation() {
        let manager = Arc::new(TenantIsolationManager::new());
        let num_tenants = 8;
        let ops_per_tenant = 100;
        let barrier = Arc::new(Barrier::new(num_tenants));

        let mut handles = Vec::new();

        for t in 0..num_tenants {
            let mgr = Arc::clone(&manager);
            let b = Arc::clone(&barrier);
            let tenant_name = format!("concurrent-tenant-{}", t);

            let handle = thread::spawn(move || {
                let tenant_id = TenantId::new(&tenant_name);
                let ctx = mgr
                    .create_session(
                        tenant_id.clone(),
                        IsolationBoundary::SharedProcessIsolatedMemory,
                    )
                    .expect("Create session");

                b.wait(); // Synchronize all threads to hammer cache concurrently

                for i in 0..ops_per_tenant {
                    let key = format!("cache_key_{}", i);
                    let payload = format!("PAYLOAD_{}_{}", tenant_name, i).into_bytes();

                    // Put
                    mgr.kv_cache()
                        .put(&ctx, &key, payload.clone())
                        .expect("Put concurrent");

                    // Get
                    let retrieved = mgr
                        .kv_cache()
                        .get(&ctx, &key)
                        .expect("Get concurrent")
                        .expect("Entry must exist");

                    assert_eq!(retrieved.as_bytes(), payload.as_slice());

                    // Register embedding
                    let vec_data = vec![t as f32, i as f32, (t + i) as f32];
                    mgr.embedding_registry()
                        .register(&ctx, &key, vec_data)
                        .expect("Register embedding");
                }

                // Verify count
                assert_eq!(
                    mgr.kv_cache().tenant_entry_count(&ctx.tenant_id),
                    ops_per_tenant
                );
                assert_eq!(
                    mgr.embedding_registry()
                        .tenant_embedding_count(&ctx.tenant_id),
                    ops_per_tenant
                );

                // Terminate session
                let term = mgr
                    .terminate_session(&ctx.session_id)
                    .expect("Terminate session");
                assert_eq!(term.state, TenantLifecycleState::Terminated);

                // Ensure session cache was evicted
                assert_eq!(mgr.kv_cache().tenant_entry_count(&ctx.tenant_id), 0);
            });

            handles.push(handle);
        }

        for handle in handles {
            handle.join().expect("Thread should not panic");
        }
    }

    #[test]
    fn cloned_contexts_observe_immediate_revocation_on_terminate_session() {
        let manager = TenantIsolationManager::new();
        let tenant = TenantId::new("tenant-cloned-revoke");
        let ctx_registered = manager
            .create_session(tenant, IsolationBoundary::CryptographicBoundary)
            .expect("create session");
        let mut stale_clone = ctx_registered.clone();

        let mut prompt_buf = PromptAssemblyBuffer::new(&stale_clone).expect("prompt buf");
        manager
            .kv_cache()
            .put(&stale_clone, "k", b"secret".to_vec())
            .expect("put before termination");
        manager
            .embedding_registry()
            .register(&stale_clone, "doc", vec![1.0, 2.0])
            .expect("register before termination");

        let terminated = manager
            .terminate_session(&ctx_registered.session_id)
            .expect("terminate session");
        assert_eq!(terminated.state, TenantLifecycleState::Terminated);
        assert!(stale_clone.is_revoked());
        assert_eq!(
            stale_clone.effective_state(),
            TenantLifecycleState::Terminated
        );

        assert!(matches!(
            stale_clone.assert_active(),
            Err(TenantSecurityError::TenantTerminated { .. })
        ));
        assert!(matches!(
            stale_clone.transition_to(TenantLifecycleState::Active),
            Err(TenantSecurityError::InvalidLifecycleTransition {
                from: TenantLifecycleState::Terminated,
                to: TenantLifecycleState::Active,
            })
        ));
        assert!(matches!(
            manager.kv_cache().put(&stale_clone, "k2", vec![1]),
            Err(TenantSecurityError::TenantTerminated { .. })
        ));
        assert!(matches!(
            manager.kv_cache().get(&stale_clone, "k"),
            Err(TenantSecurityError::TenantTerminated { .. })
        ));
        assert!(matches!(
            manager
                .embedding_registry()
                .search(&stale_clone, &[1.0, 2.0], 1),
            Err(TenantSecurityError::TenantTerminated { .. })
        ));
        assert!(matches!(
            prompt_buf.append_context(&stale_clone, "after terminate"),
            Err(TenantSecurityError::TenantTerminated { .. })
        ));
    }
}
