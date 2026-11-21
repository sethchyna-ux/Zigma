//! Real-Time PII Redaction and Differential Privacy Filtering Pipeline
//!
//! Compliant with Level 3 ADLC Governance, GDPR, HIPAA, and NIST AI RMF.
//! Provides:
//! 1. High-throughput zero-copy heuristic regex pattern matching for PII (Emails, SSNs, Credit Cards, Phones, IPs).
//! 2. Shannon entropy scoring for high-entropy secret detection.
//! 3. Credit Card Luhn verification to eliminate false positives on numeric identifiers.
//! 4. Masking & Pseudonymization (deterministic, session-scoped token replacement).
//! 5. Differential Privacy Laplace noise generator for numeric embeddings and metrics.
//! 6. Per-tenant privacy budget tracking ($\epsilon, \delta$ accounting) preventing inference extraction.

use rand::{rngs::OsRng, rngs::StdRng, RngCore, SeedableRng};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::RwLock;
use thiserror::Error;

use crate::security::guardrail::{SecretGuardrail, SecretKind};
use crate::security::tenant::TenantId;

#[derive(Debug, Error)]
pub enum PrivacyError {
    #[error("Privacy budget exhausted for tenant '{tenant_id}': requested epsilon {requested:.4}, remaining {remaining:.4}")]
    BudgetExhausted {
        tenant_id: String,
        requested: f64,
        remaining: f64,
    },

    #[error("Invalid privacy configuration parameter: {0}")]
    InvalidParameter(String),

    #[error("I/O or processing error: {0}")]
    InternalError(String),
}

/// Recognized classes of Personally Identifiable Information (PII).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PiiKind {
    EmailAddress,
    SocialSecurityNumber,
    CreditCardNumber,
    PhoneNumber,
    IpAddress,
    HighEntropySecret,
    CredentialSecret(SecretKind),
}

impl std::fmt::Display for PiiKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmailAddress => write!(f, "Email Address"),
            Self::SocialSecurityNumber => write!(f, "US Social Security Number (SSN)"),
            Self::CreditCardNumber => write!(f, "Credit Card Number"),
            Self::PhoneNumber => write!(f, "Phone Number"),
            Self::IpAddress => write!(f, "IP Address"),
            Self::HighEntropySecret => write!(f, "High-Entropy Secret"),
            Self::CredentialSecret(kind) => write!(f, "Credential ({kind})"),
        }
    }
}

/// Metadata describing a detected PII instance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DetectedPii {
    pub kind: PiiKind,
    pub start: usize,
    pub end: usize,
    pub preview: String,
}

/// Strategy for sanitizing detected PII before model dispatch or persistence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MaskingStrategy {
    /// Replaces detected patterns with a standardized redaction tag (e.g. `[REDACTED_EMAIL]`).
    Redact,
    /// Replaces detected patterns with consistent, deterministic pseudonyms (e.g. `[EMAIL_REF_1]`).
    Pseudonymize,
}

/// Per-tenant Differential Privacy budget ($\epsilon, \delta$ accounting).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrivacyBudget {
    pub max_epsilon: f64,
    pub consumed_epsilon: f64,
    pub max_delta: f64,
    pub consumed_delta: f64,
}

impl PrivacyBudget {
    pub fn new(max_epsilon: f64, max_delta: f64) -> Self {
        Self {
            max_epsilon,
            consumed_epsilon: 0.0,
            max_delta,
            consumed_delta: 0.0,
        }
    }

    /// Remaining epsilon privacy budget.
    pub fn remaining_epsilon(&self) -> f64 {
        (self.max_epsilon - self.consumed_epsilon).max(0.0)
    }

    /// Remaining delta privacy budget.
    pub fn remaining_delta(&self) -> f64 {
        (self.max_delta - self.consumed_delta).max(0.0)
    }

    /// Attempts to consume $(\epsilon, \delta)$ budget. Returns an error if budget is exhausted.
    pub fn try_consume(
        &mut self,
        tenant_id: &TenantId,
        epsilon: f64,
        delta: f64,
    ) -> Result<(), PrivacyError> {
        if !epsilon.is_finite() || epsilon < 0.0 || !delta.is_finite() || delta < 0.0 {
            return Err(PrivacyError::InvalidParameter(
                "Privacy budget epsilon and delta must be finite and non-negative".into(),
            ));
        }
        if self.consumed_epsilon + epsilon > self.max_epsilon {
            return Err(PrivacyError::BudgetExhausted {
                tenant_id: tenant_id.as_str().to_string(),
                requested: epsilon,
                remaining: self.remaining_epsilon(),
            });
        }
        if self.consumed_delta + delta > self.max_delta {
            return Err(PrivacyError::BudgetExhausted {
                tenant_id: tenant_id.as_str().to_string(),
                requested: delta,
                remaining: self.remaining_delta(),
            });
        }

        self.consumed_epsilon += epsilon;
        self.consumed_delta += delta;
        Ok(())
    }
}

/// Thread-safe manager for tenant privacy budgets.
#[derive(Debug, Default)]
pub struct PrivacyBudgetManager {
    budgets: RwLock<HashMap<TenantId, PrivacyBudget>>,
    default_max_epsilon: f64,
    default_max_delta: f64,
}

impl PrivacyBudgetManager {
    pub fn new(default_max_epsilon: f64, default_max_delta: f64) -> Self {
        Self {
            budgets: RwLock::new(HashMap::new()),
            default_max_epsilon,
            default_max_delta,
        }
    }

    /// Retrieves or initializes the budget for a tenant.
    pub fn get_budget(&self, tenant_id: &TenantId) -> PrivacyBudget {
        let mut guard = self.budgets.write().unwrap_or_else(|e| e.into_inner());
        guard
            .entry(tenant_id.clone())
            .or_insert_with(|| PrivacyBudget::new(self.default_max_epsilon, self.default_max_delta))
            .clone()
    }

    /// Consumes privacy budget for a tenant.
    pub fn consume(
        &self,
        tenant_id: &TenantId,
        epsilon: f64,
        delta: f64,
    ) -> Result<(), PrivacyError> {
        let mut guard = self
            .budgets
            .write()
            .map_err(|_| PrivacyError::InternalError("Privacy budget lock poisoned".into()))?;
        let budget = guard.entry(tenant_id.clone()).or_insert_with(|| {
            PrivacyBudget::new(self.default_max_epsilon, self.default_max_delta)
        });
        budget.try_consume(tenant_id, epsilon, delta)
    }

    /// Restores persisted privacy budget counters for `tenant_id` (e.g., from SQLite).
    pub fn hydrate_budget(
        &self,
        tenant_id: &TenantId,
        max_epsilon: f64,
        consumed_epsilon: f64,
        max_delta: f64,
        consumed_delta: f64,
    ) {
        let mut guard = self.budgets.write().unwrap_or_else(|e| e.into_inner());
        guard.insert(
            tenant_id.clone(),
            PrivacyBudget {
                max_epsilon: max_epsilon.max(0.0),
                consumed_epsilon: consumed_epsilon.max(0.0),
                max_delta: max_delta.max(0.0),
                consumed_delta: consumed_delta.max(0.0),
            },
        );
    }

    /// Resets the budget for a tenant (e.g. at the start of a new billing/audit cycle).
    pub fn reset_budget(&self, tenant_id: &TenantId) {
        let mut guard = self.budgets.write().unwrap_or_else(|e| e.into_inner());
        guard.insert(
            tenant_id.clone(),
            PrivacyBudget::new(self.default_max_epsilon, self.default_max_delta),
        );
    }
}

/// Sanitization result report detailing detected entities and sanitized text.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SanitizationReport {
    pub sanitized_text: String,
    pub detected_pii: Vec<DetectedPii>,
    pub pseudonym_map: HashMap<String, String>,
}

/// Real-time PII redaction and differential privacy filtering pipeline.
pub struct PrivacyFilter {
    email_regex: Regex,
    ssn_regex: Regex,
    contextual_ssn_regex: Regex,
    credit_card_regex: Regex,
    phone_regex: Regex,
    ipv4_regex: Regex,
    ipv6_regex: Regex,
    guardrail: SecretGuardrail,
    budget_manager: PrivacyBudgetManager,
}

impl Default for PrivacyFilter {
    fn default() -> Self {
        Self::new(5.0, 1e-5)
    }
}

impl PrivacyFilter {
    pub fn new(default_max_epsilon: f64, default_max_delta: f64) -> Self {
        Self {
            email_regex: Regex::new(r"(?i)\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
                .expect("Valid regex"),
            ssn_regex: Regex::new(r"\b(\d{3})-(\d{2})-(\d{4})\b").expect("Valid regex"),
            contextual_ssn_regex: Regex::new(
                r"(?i)\b(?:ssn|social\s+security(?:\s+number)?)\s*[:=#-]?\s*(\d{9})\b",
            )
            .expect("Valid regex"),
            // Matches 13-19 digit credit card candidates (with optional hyphens or spaces)
            credit_card_regex: Regex::new(r"\b(?:\d[ -]*?){13,19}\b").expect("Valid regex"),
            phone_regex: Regex::new(
                r"(?:\+1[-. ]?(?:\([2-9][0-9]{2}\)|[2-9][0-9]{2})[-. ]?[0-9]{3}[-. ]?[0-9]{4}|\([2-9][0-9]{2}\)[-. ]?[0-9]{3}[-. ]?[0-9]{4}|(?:1[-. ])?[2-9][0-9]{2}[-. ][0-9]{3}[-. ][0-9]{4})\b",
            )
            .expect("Valid regex"),
            ipv4_regex: Regex::new(r"\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b").expect("Valid regex"),
            ipv6_regex: Regex::new(r"(?i)\b(?:[0-9a-f]{1,4}:){7}[0-9a-f]{1,4}\b")
                .expect("Valid regex"),
            guardrail: SecretGuardrail::new(),
            budget_manager: PrivacyBudgetManager::new(default_max_epsilon, default_max_delta),
        }
    }

    /// Access the underlying privacy budget manager.
    pub fn budget_manager(&self) -> &PrivacyBudgetManager {
        &self.budget_manager
    }

    /// Detects all PII entities and raw credentials present in the input text.
    pub fn scan(&self, text: &str) -> Vec<DetectedPii> {
        let mut detections = Vec::new();

        // 1. Secrets & Credentials (via SecretGuardrail)
        for secret in self.guardrail.detect_secrets(text) {
            detections.push(DetectedPii {
                kind: PiiKind::CredentialSecret(secret.kind),
                start: secret.start,
                end: secret.end,
                preview: secret.preview,
            });
        }

        // 2. Emails
        for m in self.email_regex.find_iter(text) {
            detections.push(DetectedPii {
                kind: PiiKind::EmailAddress,
                start: m.start(),
                end: m.end(),
                preview: redact_preview(m.as_str()),
            });
        }

        // 3. Social Security Numbers (dashed and explicitly contextualized undashed 9-digit forms)
        for caps in self.ssn_regex.captures_iter(text) {
            if let (Some(full), Some(area), Some(group), Some(serial)) =
                (caps.get(0), caps.get(1), caps.get(2), caps.get(3))
            {
                if is_valid_ssn_digits(area.as_str(), group.as_str(), serial.as_str()) {
                    detections.push(DetectedPii {
                        kind: PiiKind::SocialSecurityNumber,
                        start: full.start(),
                        end: full.end(),
                        preview: "[SSN_***-**-****]".into(),
                    });
                }
            }
        }
        for caps in self.contextual_ssn_regex.captures_iter(text) {
            if let Some(digits) = caps.get(1) {
                let raw = digits.as_str();
                if is_valid_ssn_digits(&raw[0..3], &raw[3..5], &raw[5..9]) {
                    detections.push(DetectedPii {
                        kind: PiiKind::SocialSecurityNumber,
                        start: digits.start(),
                        end: digits.end(),
                        preview: "[SSN_***-**-****]".into(),
                    });
                }
            }
        }

        // 4. Credit Cards (IIN prefix including 2-series Mastercard 2221-2720 + Luhn algorithm)
        for m in self.credit_card_regex.find_iter(text) {
            let candidate = m.as_str();
            let digits_only: String = candidate.chars().filter(|c| c.is_ascii_digit()).collect();
            if digits_only.len() >= 13
                && digits_only.len() <= 19
                && is_valid_card_iin(&digits_only)
                && is_valid_luhn(&digits_only)
            {
                detections.push(DetectedPii {
                    kind: PiiKind::CreditCardNumber,
                    start: m.start(),
                    end: m.end(),
                    preview: "[CREDIT_CARD_****]".into(),
                });
            }
        }

        // 5. Formatted Phone Numbers (skipping bare 10-digit numbers and spans inside credit cards)
        let text_bytes = text.as_bytes();
        for m in self.phone_regex.find_iter(text) {
            let prev_is_digit = m.start() > 0 && text_bytes[m.start() - 1].is_ascii_digit();
            let next_is_digit = m.end() < text_bytes.len() && text_bytes[m.end()].is_ascii_digit();
            let inside_card = detections.iter().any(|d| {
                matches!(d.kind, PiiKind::CreditCardNumber)
                    && m.start() >= d.start
                    && m.end() <= d.end
            });
            if !prev_is_digit && !next_is_digit && !inside_card {
                detections.push(DetectedPii {
                    kind: PiiKind::PhoneNumber,
                    start: m.start(),
                    end: m.end(),
                    preview: "[PHONE_***-***-****]".into(),
                });
            }
        }

        // 6. IPv4 Addresses
        for m in self.ipv4_regex.find_iter(text) {
            detections.push(DetectedPii {
                kind: PiiKind::IpAddress,
                start: m.start(),
                end: m.end(),
                preview: "[IP_REDACTED]".into(),
            });
        }

        // 7. IPv6 Addresses
        for m in self.ipv6_regex.find_iter(text) {
            detections.push(DetectedPii {
                kind: PiiKind::IpAddress,
                start: m.start(),
                end: m.end(),
                preview: "[IPV6_REDACTED]".into(),
            });
        }

        // 8. High-Entropy Tokens (tokens with length >= 16 and Shannon entropy >= 3.8)
        let base_ptr = text.as_ptr() as usize;
        for word in text.split_whitespace() {
            for seg in word.split(|c: char| {
                matches!(
                    c,
                    '=' | ',' | ';' | '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}'
                )
            }) {
                if let Some(trim_start) = seg.find(|c: char| c.is_alphanumeric()) {
                    let cleaned =
                        seg[trim_start..].trim_end_matches(|c: char| !c.is_alphanumeric());
                    if cleaned.len() >= 16 && shannon_entropy(cleaned) >= 3.8 {
                        let seg_start = (seg.as_ptr() as usize) - base_ptr;
                        let start = seg_start + trim_start;
                        let end = start + cleaned.len();
                        let already_detected =
                            detections.iter().any(|d| d.start <= start && d.end >= end);
                        if !already_detected {
                            detections.push(DetectedPii {
                                kind: PiiKind::HighEntropySecret,
                                start,
                                end,
                                preview: "[HIGH_ENTROPY_TOKEN]".into(),
                            });
                        }
                    }
                }
            }
        }

        // Sort detections by starting index ascending
        detections.sort_by_key(|d| d.start);
        detections
    }

    /// Deterministically redacts or pseudonymizes detected PII without claiming or charging
    /// differential-privacy noise. Use [`Self::add_laplace_noise_to_vector`] for DP perturbation.
    pub fn redact_text(&self, text: &str, strategy: &MaskingStrategy) -> SanitizationReport {
        let detections = self.scan(text);
        if detections.is_empty() {
            return SanitizationReport {
                sanitized_text: text.to_string(),
                detected_pii: Vec::new(),
                pseudonym_map: HashMap::new(),
            };
        }

        let mut output = String::with_capacity(text.len());
        let mut last_idx = 0;
        let mut pseudonym_map: HashMap<String, String> = HashMap::new();
        let mut counters: HashMap<String, usize> = HashMap::new();

        for d in &detections {
            if d.start < last_idx {
                // Skip overlapping detections
                continue;
            }

            // Append safe text preceding detection
            output.push_str(&text[last_idx..d.start]);

            let original_val = &text[d.start..d.end];
            let replacement = match strategy {
                MaskingStrategy::Redact => match d.kind {
                    PiiKind::EmailAddress => "[REDACTED_EMAIL]".to_string(),
                    PiiKind::SocialSecurityNumber => "[REDACTED_SSN]".to_string(),
                    PiiKind::CreditCardNumber => "[REDACTED_CREDIT_CARD]".to_string(),
                    PiiKind::PhoneNumber => "[REDACTED_PHONE]".to_string(),
                    PiiKind::IpAddress => "[REDACTED_IP]".to_string(),
                    PiiKind::HighEntropySecret => "[REDACTED_SECRET]".to_string(),
                    PiiKind::CredentialSecret(_) => "[REDACTED_CREDENTIAL]".to_string(),
                },
                MaskingStrategy::Pseudonymize => {
                    if let Some(existing) = pseudonym_map.get(original_val) {
                        existing.clone()
                    } else {
                        let kind_prefix = match d.kind {
                            PiiKind::EmailAddress => "EMAIL",
                            PiiKind::SocialSecurityNumber => "SSN",
                            PiiKind::CreditCardNumber => "CARD",
                            PiiKind::PhoneNumber => "PHONE",
                            PiiKind::IpAddress => "IP",
                            PiiKind::HighEntropySecret => "SECRET",
                            PiiKind::CredentialSecret(_) => "CRED",
                        };

                        let count = counters.entry(kind_prefix.to_string()).or_insert(0);
                        *count += 1;
                        let pseudo = format!("[{kind_prefix}_USER_{count}]");
                        pseudonym_map.insert(original_val.to_string(), pseudo.clone());
                        pseudo
                    }
                }
            };

            output.push_str(&replacement);
            last_idx = d.end;
        }

        // Append remainder of text
        if last_idx < text.len() {
            output.push_str(&text[last_idx..]);
        }

        SanitizationReport {
            sanitized_text: output,
            detected_pii: detections,
            pseudonym_map,
        }
    }

    /// Charges an optional tenant privacy budget and applies deterministic regex/Luhn redaction.
    /// Note: text masking is deterministic (no Laplace noise is added to strings; call
    /// [`Self::add_laplace_noise_to_vector`] for formal $(\epsilon, 0)$ differential privacy).
    pub fn sanitize(
        &self,
        tenant_id: &TenantId,
        text: &str,
        strategy: &MaskingStrategy,
        epsilon_cost: f64,
    ) -> Result<SanitizationReport, PrivacyError> {
        if !epsilon_cost.is_finite() || epsilon_cost < 0.0 {
            return Err(PrivacyError::InvalidParameter(
                "Privacy budget epsilon cost must be finite and non-negative".into(),
            ));
        }
        if epsilon_cost > 0.0 {
            self.budget_manager.consume(tenant_id, epsilon_cost, 0.0)?;
        }
        Ok(self.redact_text(text, strategy))
    }

    /// Adds calibrated Laplace differential privacy noise to a vector of float values (e.g. embeddings or metrics).
    /// Prevents reconstruction and membership inference attacks on private embeddings.
    pub fn add_laplace_noise_to_vector(
        &self,
        tenant_id: &TenantId,
        vector: &[f32],
        epsilon: f64,
        sensitivity: f64,
    ) -> Result<Vec<f32>, PrivacyError> {
        if !epsilon.is_finite() || epsilon <= 0.0 || !sensitivity.is_finite() || sensitivity < 0.0 {
            return Err(PrivacyError::InvalidParameter(
                "Epsilon must be finite/positive and sensitivity finite/non-negative".into(),
            ));
        }

        // Charge privacy budget
        self.budget_manager.consume(tenant_id, epsilon, 0.0)?;

        let scale = sensitivity / epsilon;
        let mut rng = StdRng::from_rng(OsRng).unwrap_or_else(|_| StdRng::from_entropy());
        let mut perturbed = Vec::with_capacity(vector.len());

        for &val in vector {
            let noise = sample_laplace(&mut rng, scale);
            perturbed.push(val + noise as f32);
        }

        Ok(perturbed)
    }
}

/// Calculates Shannon entropy of a given ASCII/UTF-8 string slice in bits per character.
pub fn shannon_entropy(s: &str) -> f64 {
    if s.is_empty() {
        return 0.0;
    }
    let mut counts = [0usize; 256];
    for &b in s.as_bytes() {
        counts[b as usize] += 1;
    }
    let len = s.len() as f64;
    let mut entropy = 0.0;
    for &count in &counts {
        if count > 0 {
            let p = (count as f64) / len;
            entropy -= p * p.log2();
        }
    }
    entropy
}

/// Validates digits against the standard Luhn checksum algorithm (Mod 10).
pub fn is_valid_luhn(digits_only: &str) -> bool {
    let digits: Vec<u32> = digits_only.chars().filter_map(|c| c.to_digit(10)).collect();
    if digits.len() < 13 || digits.len() > 19 {
        return false;
    }

    let mut sum = 0;
    let mut double = false;
    for &d in digits.iter().rev() {
        if double {
            let mut val = d * 2;
            if val > 9 {
                val -= 9;
            }
            sum += val;
        } else {
            sum += d;
        }
        double = !double;
    }

    sum.is_multiple_of(10)
}

/// Samples from Laplace distribution with mean 0 and parameter scale using inverse CDF.
fn sample_laplace(rng: &mut impl RngCore, scale: f64) -> f64 {
    // Generate uniform random float in (-0.5, 0.5)
    let mut buf = [0u8; 8];
    rng.fill_bytes(&mut buf);
    let u_bits = u64::from_le_bytes(buf);
    // Convert to float in (0.0, 1.0)
    let u = ((u_bits as f64) / (u64::MAX as f64)).clamp(1e-15, 1.0 - 1e-15) - 0.5;

    let sgn = if u < 0.0 { -1.0 } else { 1.0 };
    -scale * sgn * (1.0 - 2.0 * u.abs()).ln()
}

fn is_valid_card_iin(digits_only: &str) -> bool {
    if matches!(digits_only.chars().next(), Some('3' | '4' | '5' | '6')) {
        return true;
    }
    if digits_only.len() == 16 && digits_only.starts_with('2') {
        if let Ok(prefix) = digits_only[..4].parse::<u16>() {
            return (2221..=2720).contains(&prefix);
        }
    }
    false
}

fn is_valid_ssn_digits(area: &str, group: &str, serial: &str) -> bool {
    area != "000" && area != "666" && group != "00" && serial != "0000"
}

fn redact_preview(s: &str) -> String {
    if s.chars().count() <= 4 {
        "***".to_string()
    } else {
        format!("{}***", s.chars().take(3).collect::<String>())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_email_redaction_and_pseudonymization() {
        let filter = PrivacyFilter::default();
        let tenant = TenantId::new("tenant-privacy-1");

        let input = "Contact Alice at alice.smith@enterprise.com for the API key.";
        let redacted = filter
            .sanitize(&tenant, input, &MaskingStrategy::Redact, 0.0)
            .expect("Sanitize");

        assert_eq!(
            redacted.sanitized_text,
            "Contact Alice at [REDACTED_EMAIL] for the API key."
        );
        assert_eq!(redacted.detected_pii.len(), 1);
        assert_eq!(redacted.detected_pii[0].kind, PiiKind::EmailAddress);

        let pseudonymized = filter
            .sanitize(&tenant, input, &MaskingStrategy::Pseudonymize, 0.0)
            .expect("Sanitize");

        assert_eq!(
            pseudonymized.sanitized_text,
            "Contact Alice at [EMAIL_USER_1] for the API key."
        );
        assert_eq!(
            pseudonymized
                .pseudonym_map
                .get("alice.smith@enterprise.com"),
            Some(&"[EMAIL_USER_1]".to_string())
        );
    }

    #[test]
    fn test_ssn_and_phone_number_detection() {
        let filter = PrivacyFilter::default();
        let tenant = TenantId::new("tenant-privacy-2");

        let text = "Employee SSN: 123-45-6789, Phone: (555) 867-5309.";
        let report = filter
            .sanitize(&tenant, text, &MaskingStrategy::Redact, 0.0)
            .expect("Sanitize");

        assert_eq!(
            report.sanitized_text,
            "Employee SSN: [REDACTED_SSN], Phone: [REDACTED_PHONE]."
        );
        assert_eq!(report.detected_pii.len(), 2);
    }

    #[test]
    fn test_credit_card_luhn_validation_avoids_false_positives() {
        let filter = PrivacyFilter::default();
        let tenant = TenantId::new("tenant-privacy-3");

        // Non-Luhn valid sequence should NOT trigger credit card redaction
        let non_luhn = "Transaction order number: 4111 1111 1111 1112.";
        let report1 = filter
            .sanitize(&tenant, non_luhn, &MaskingStrategy::Redact, 0.0)
            .expect("Sanitize");
        assert_eq!(report1.sanitized_text, non_luhn);

        // Canonical Luhn-valid test Visa card number
        let valid_luhn = "Charging card 4111 1111 1111 1111 on file.";
        let report2 = filter
            .sanitize(&tenant, valid_luhn, &MaskingStrategy::Redact, 0.0)
            .expect("Sanitize");
        assert_eq!(
            report2.sanitized_text,
            "Charging card [REDACTED_CREDIT_CARD] on file."
        );
    }

    #[test]
    fn test_privacy_budget_depletion_trips_circuit_breaker() {
        let filter = PrivacyFilter::new(2.0, 1e-5);
        let tenant = TenantId::new("tenant-privacy-budget");

        let text = "Simple prompt without secrets.";

        // Consume 1.5 epsilon
        let r1 = filter.sanitize(&tenant, text, &MaskingStrategy::Redact, 1.5);
        assert!(r1.is_ok());

        let remaining = filter
            .budget_manager()
            .get_budget(&tenant)
            .remaining_epsilon();
        assert!((remaining - 0.5).abs() < 1e-6);

        // Attempting to consume 1.0 epsilon exceeds remaining 0.5 epsilon -> Trips PrivacyError::BudgetExhausted!
        let r2 = filter.sanitize(&tenant, text, &MaskingStrategy::Redact, 1.0);
        assert!(r2.is_err());
        match r2.unwrap_err() {
            PrivacyError::BudgetExhausted {
                requested,
                remaining,
                ..
            } => {
                assert_eq!(requested, 1.0);
                assert!((remaining - 0.5).abs() < 1e-6);
            }
            other => panic!("Expected BudgetExhausted, got {:?}", other),
        }

        // Resetting budget restores ability to sanitize
        filter.budget_manager().reset_budget(&tenant);
        let r3 = filter.sanitize(&tenant, text, &MaskingStrategy::Redact, 1.0);
        assert!(r3.is_ok());
    }

    #[test]
    fn test_differential_privacy_laplace_noise_addition() {
        let filter = PrivacyFilter::default();
        let tenant = TenantId::new("tenant-dp-noise");

        let vector = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let noisy = filter
            .add_laplace_noise_to_vector(&tenant, &vector, 1.0, 0.1)
            .expect("Add DP noise");

        assert_eq!(noisy.len(), vector.len());
        assert_ne!(noisy, vector); // Noise was added

        // The perturbed elements should be reasonably close to original given scale = 0.1 / 1.0 = 0.1
        for (orig, perturbed) in vector.iter().zip(noisy.iter()) {
            assert!((orig - perturbed).abs() < 5.0);
        }
    }

    #[test]
    fn test_shannon_entropy_calculation() {
        assert_eq!(shannon_entropy(""), 0.0);
        assert_eq!(shannon_entropy("aaaa"), 0.0); // 1 distinct symbol = 0 bits

        let random_looking = "a8F9z!q2L#k9P@x0";
        let entropy = shannon_entropy(random_looking);
        assert!(entropy >= 3.8);
    }

    #[test]
    fn test_redact_preview_handles_multibyte_utf8_without_panic() {
        assert_eq!(redact_preview("🔑aé🦊"), "***");
        assert_eq!(redact_preview("🔑日本語secret🦊"), "🔑日本***");
    }

    #[test]
    fn test_duplicate_high_entropy_tokens_all_redacted() {
        let filter = PrivacyFilter::default();
        let tenant = TenantId::new("tenant-dup");
        let secret = "a8F9z!q2L#k9P@x0Z";
        let input = format!("first={secret} middle second={secret} end");
        let report = filter
            .sanitize(&tenant, &input, &MaskingStrategy::Redact, 0.0)
            .expect("Sanitize duplicates");
        assert!(!report.sanitized_text.contains(secret));
        assert_eq!(report.detected_pii.len(), 2);
        assert_eq!(
            report.sanitized_text,
            "first=[REDACTED_SECRET] middle second=[REDACTED_SECRET] end"
        );
    }

    #[test]
    fn test_pseudonymize_is_deterministic_for_repeated_entities() {
        let filter = PrivacyFilter::default();
        let tenant = TenantId::new("tenant-pseudo");
        let input = "Email alice@example.com and cc alice@example.com or bob@example.com.";
        let report = filter
            .sanitize(&tenant, input, &MaskingStrategy::Pseudonymize, 0.0)
            .expect("Pseudonymize");
        assert_eq!(
            report.sanitized_text,
            "Email [EMAIL_USER_1] and cc [EMAIL_USER_1] or [EMAIL_USER_2]."
        );
    }

    #[test]
    fn test_privacy_budget_validates_delta_and_invalid_epsilon() {
        let mut budget = PrivacyBudget::new(5.0, 1e-5);
        let tenant = TenantId::new("tenant-delta");
        assert!(matches!(
            budget.try_consume(&tenant, -0.1, 0.0),
            Err(PrivacyError::InvalidParameter(_))
        ));
        assert!(matches!(
            budget.try_consume(&tenant, f64::NAN, 0.0),
            Err(PrivacyError::InvalidParameter(_))
        ));
        assert!(matches!(
            budget.try_consume(&tenant, 1.0, -1e-6),
            Err(PrivacyError::InvalidParameter(_))
        ));
        budget.try_consume(&tenant, 1.0, 0.8e-5).unwrap();
        assert!(matches!(
            budget.try_consume(&tenant, 1.0, 0.5e-5),
            Err(PrivacyError::BudgetExhausted { .. })
        ));
    }

    #[test]
    fn two_series_mastercard_and_contextual_ssn_hardening() {
        let filter = PrivacyFilter::default();

        // Luhn-valid 2-series Mastercards within BIN range 2221-2720 must be detected,
        // whereas 2100... outside BIN range or non-Luhn numbers must not.
        let text = "Card A: 2221 0000 0000 0009, Card B: 2720-0000-0000-0005, Bad BIN: 2100 0000 0000 0001.";
        let report = filter.redact_text(text, &MaskingStrategy::Redact);
        assert_eq!(
            report.sanitized_text,
            "Card A: [REDACTED_CREDIT_CARD], Card B: [REDACTED_CREDIT_CARD], Bad BIN: 2100 0000 0000 0001."
        );
        assert_eq!(report.detected_pii.len(), 2);
        assert!(report
            .detected_pii
            .iter()
            .all(|d| d.kind == PiiKind::CreditCardNumber));

        // Contextual undashed SSNs are redacted while bare 9-digit tokens and invalid SSN prefixes (000/666) are left alone.
        let ssn_text =
            "SSN: 123456789, invalid: 000-12-3456, area666: 666-12-3456, order 123456789.";
        let ssn_report = filter.redact_text(ssn_text, &MaskingStrategy::Redact);
        assert_eq!(
            ssn_report.sanitized_text,
            "SSN: [REDACTED_SSN], invalid: 000-12-3456, area666: 666-12-3456, order 123456789."
        );
        assert_eq!(ssn_report.detected_pii.len(), 1);
        assert_eq!(
            ssn_report.detected_pii[0].kind,
            PiiKind::SocialSecurityNumber
        );
    }

    #[test]
    fn tightened_phone_regex_ignores_bare_ten_digit_numbers() {
        let filter = PrivacyFilter::default();
        let text = "Epoch 1700000000 and ID 9876543210 stay intact; call (555) 867-5309 or +1-555-234-5678 or 555-234-5678.";
        let report = filter.redact_text(text, &MaskingStrategy::Redact);
        assert_eq!(
            report.sanitized_text,
            "Epoch 1700000000 and ID 9876543210 stay intact; call [REDACTED_PHONE] or [REDACTED_PHONE] or [REDACTED_PHONE]."
        );
        assert_eq!(report.detected_pii.len(), 3);
    }

    #[test]
    fn redact_text_does_not_mutate_privacy_budget() {
        let filter = PrivacyFilter::new(2.0, 1e-5);
        let tenant = TenantId::new("tenant-unbilled");
        let before = filter.budget_manager().get_budget(&tenant);
        let out = filter.redact_text("Contact a@b.com", &MaskingStrategy::Redact);
        let after = filter.budget_manager().get_budget(&tenant);
        assert_eq!(out.sanitized_text, "Contact [REDACTED_EMAIL]");
        assert_eq!(before.consumed_epsilon, 0.0);
        assert_eq!(after.consumed_epsilon, 0.0);
    }
}
