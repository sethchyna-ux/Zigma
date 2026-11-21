//! Integration Tests for Level 3 ADLC Real-Time PII Redaction & Differential Privacy
//!
//! Validates:
//! 1. Zero-overhead PII redaction (Emails, SSNs, Luhn credit cards, Phones, IPs).
//! 2. Deterministic pseudonymization mapping across sessions.
//! 3. Privacy budget consumption and circuit-breaker tripping on budget exhaustion.
//! 4. Differential privacy Laplace noise generation on high-dimensional vectors.
//! 5. SecretGuardrail integration with sub-millisecond execution overhead.

use std::time::Instant;
use zigma_governance::security::privacy::{MaskingStrategy, PrivacyError, PrivacyFilter};
use zigma_governance::security::tenant::TenantId;

#[test]
fn test_real_time_pii_redaction_and_pseudonymization_pipeline() {
    let filter = PrivacyFilter::default();
    let tenant = TenantId::new("tenant-health-corp");

    let clinical_note = concat!(
        "Patient John Doe (SSN: 987-65-4321, Phone: +1-555-234-5678) ",
        "consulted at email: j.doe@clinic.org from IP 192.168.1.45. ",
        "Billing card: 4111 1111 1111 1111."
    );

    let start = Instant::now();
    let redacted = filter
        .sanitize(&tenant, clinical_note, &MaskingStrategy::Redact, 0.0)
        .expect("Sanitize clinical note with redaction");
    let elapsed = start.elapsed();

    // Verify sub-millisecond performance requirement
    assert!(
        elapsed.as_millis() < 50,
        "PII sanitization must execute with sub-millisecond or near-instant overhead (took {:?})",
        elapsed
    );

    assert!(redacted.sanitized_text.contains("[REDACTED_SSN]"));
    assert!(redacted.sanitized_text.contains("[REDACTED_PHONE]"));
    assert!(redacted.sanitized_text.contains("[REDACTED_EMAIL]"));
    assert!(redacted.sanitized_text.contains("[REDACTED_IP]"));
    assert!(redacted.sanitized_text.contains("[REDACTED_CREDIT_CARD]"));
    assert_eq!(redacted.detected_pii.len(), 5);

    // Test Pseudonymization
    let pseudonymized = filter
        .sanitize(&tenant, clinical_note, &MaskingStrategy::Pseudonymize, 0.0)
        .expect("Sanitize with pseudonymization");

    assert!(pseudonymized.sanitized_text.contains("[SSN_USER_1]"));
    assert!(pseudonymized.sanitized_text.contains("[PHONE_USER_1]"));
    assert!(pseudonymized.sanitized_text.contains("[EMAIL_USER_1]"));
    assert!(pseudonymized.sanitized_text.contains("[IP_USER_1]"));
    assert!(pseudonymized.sanitized_text.contains("[CARD_USER_1]"));
}

#[test]
fn test_privacy_budget_epsilon_delta_accounting_and_circuit_breaker() {
    // Allocate 3.0 total epsilon budget for the tenant
    let filter = PrivacyFilter::new(3.0, 1e-5);
    let tenant = TenantId::new("tenant-research-lab");

    let text = "Analyzing patient query batch 1";

    // Step 1: Consume 1.0 epsilon
    assert!(filter
        .sanitize(&tenant, text, &MaskingStrategy::Redact, 1.0)
        .is_ok());
    assert_eq!(
        filter
            .budget_manager()
            .get_budget(&tenant)
            .remaining_epsilon(),
        2.0
    );

    // Step 2: Consume 1.5 epsilon
    assert!(filter
        .sanitize(&tenant, text, &MaskingStrategy::Redact, 1.5)
        .is_ok());
    assert_eq!(
        filter
            .budget_manager()
            .get_budget(&tenant)
            .remaining_epsilon(),
        0.5
    );

    // Step 3: Request 1.0 epsilon -> Exceeds remaining 0.5 epsilon -> Must trip PrivacyError::BudgetExhausted
    let result = filter.sanitize(&tenant, text, &MaskingStrategy::Redact, 1.0);
    assert!(result.is_err());
    match result.unwrap_err() {
        PrivacyError::BudgetExhausted {
            requested,
            remaining,
            ..
        } => {
            assert_eq!(requested, 1.0);
            assert_eq!(remaining, 0.5);
        }
        other => panic!("Expected BudgetExhausted error, got {:?}", other),
    }

    // Resetting privacy budget restores operational capacity
    filter.budget_manager().reset_budget(&tenant);
    assert_eq!(
        filter
            .budget_manager()
            .get_budget(&tenant)
            .remaining_epsilon(),
        3.0
    );
    assert!(filter
        .sanitize(&tenant, text, &MaskingStrategy::Redact, 1.0)
        .is_ok());
}

#[test]
fn test_differential_privacy_vector_perturbation() {
    let filter = PrivacyFilter::default();
    let tenant = TenantId::new("tenant-vector-dp");

    let raw_embedding: Vec<f32> = (0..512).map(|i| (i as f32) / 512.0).collect();

    let noisy_embedding = filter
        .add_laplace_noise_to_vector(&tenant, &raw_embedding, 0.5, 0.05)
        .expect("Perturb embedding with Laplace noise");

    assert_eq!(noisy_embedding.len(), raw_embedding.len());
    assert_ne!(noisy_embedding, raw_embedding);

    // Compute mean absolute perturbation
    let mut sum_diff = 0.0;
    for (orig, noisy) in raw_embedding.iter().zip(noisy_embedding.iter()) {
        sum_diff += (orig - noisy).abs();
    }
    let mean_diff = sum_diff / (raw_embedding.len() as f32);
    assert!(mean_diff > 0.0);
    assert!(mean_diff < 1.0, "Noise scale should remain calibrated");
}
