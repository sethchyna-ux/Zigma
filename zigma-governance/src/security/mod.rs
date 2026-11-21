pub mod crypto;
pub mod guardrail;
pub mod privacy;
pub mod tenant;

pub use crypto::{
    AuditSigner, CryptoError, EncryptedEmbeddingStore, EncryptedEnvelope, EnvelopeEncryptor,
    RootKeyEncryptionKey, TenantDataEncryptionKey,
};
pub use guardrail::{DetectedSecret, SecretGuardrail, SecretKind, SecurityViolation};
pub use privacy::{
    DetectedPii, MaskingStrategy, PiiKind, PrivacyBudget, PrivacyBudgetManager, PrivacyError,
    PrivacyFilter, SanitizationReport,
};
pub use tenant::{
    EphemeralScratchVector, IsolationBoundary, PromptAssemblyBuffer, SessionId, TenantContext,
    TenantEmbeddingRegistry, TenantId, TenantIsolationManager, TenantKvCache, TenantLifecycleState,
    TenantSecurityError, ZeroizingBuffer,
};
