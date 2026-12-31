use regex::Regex;
use serde::{Deserialize, Serialize};
use std::fmt;
use thiserror::Error;

/// Recognized classes of raw credential tokens and secrets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SecretKind {
    AwsAccessKey,
    GitHubToken,
    OpenAiApiKey,
    AnthropicApiKey,
    HuggingFaceToken,
    SlackToken,
    PrivateKey,
    JsonWebToken,
    DatabaseUrlWithCredentials,
    GenericHighEntropySecret,
}

impl fmt::Display for SecretKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AwsAccessKey => write!(f, "AWS Access Key"),
            Self::GitHubToken => write!(f, "GitHub Personal Access Token"),
            Self::OpenAiApiKey => write!(f, "OpenAI API Key"),
            Self::AnthropicApiKey => write!(f, "Anthropic API Key"),
            Self::HuggingFaceToken => write!(f, "HuggingFace Token"),
            Self::SlackToken => write!(f, "Slack Token"),
            Self::PrivateKey => write!(f, "Private Cryptographic Key"),
            Self::JsonWebToken => write!(f, "JSON Web Token (JWT)"),
            Self::DatabaseUrlWithCredentials => write!(f, "Database Connection URI with Password"),
            Self::GenericHighEntropySecret => write!(f, "Generic High-Entropy Key / Secret"),
        }
    }
}

/// Detailed violation returned when a raw secret violates Day-Zero security policy.
#[derive(Debug, Clone, Error, PartialEq, Eq)]
pub enum SecurityViolation {
    #[error("Day-Zero Security Violation: Raw secret ({kind}) detected in prompt template. Mask: '{preview}'")]
    RawSecretDetectedInPrompt { kind: SecretKind, preview: String },

    #[error("Day-Zero Security Violation: Raw secret ({kind}) detected in context retrieval layer. Mask: '{preview}'")]
    RawSecretDetectedInContext { kind: SecretKind, preview: String },
}

/// Metadata describing a detected credential within a text stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetectedSecret {
    pub kind: SecretKind,
    pub start: usize,
    pub end: usize,
    pub preview: String,
}

struct SecretPattern {
    kind: SecretKind,
    regex: Regex,
    require_alnum_boundary: bool,
}

/// Day-Zero Security Guardrail enforcing zero raw secrets in prompt templates,
/// system instructions, and RAG/context retrieval streams.
pub struct SecretGuardrail {
    patterns: Vec<SecretPattern>,
}

impl Default for SecretGuardrail {
    fn default() -> Self {
        Self::new()
    }
}

impl SecretGuardrail {
    /// Construct a new instance with compiled detection patterns.
    pub fn new() -> Self {
        let patterns = vec![
            // AWS Access Keys (AKIA or ASIA prefix followed by 16 alphanumeric characters)
            SecretPattern {
                kind: SecretKind::AwsAccessKey,
                regex: Regex::new(r"(?:AKIA|ASIA)[0-9A-Z]{16}").expect("Valid regex"),
                require_alnum_boundary: true,
            },
            // GitHub tokens: classic (ghp_), fine-grained (github_pat_), OAuth (gho_, ghu_, ghs_, ghr_)
            SecretPattern {
                kind: SecretKind::GitHubToken,
                regex: Regex::new(r"\b(ghp_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{82}|gh[ousr]_[A-Za-z0-9]{36})\b")
                    .expect("Valid regex"),
                require_alnum_boundary: false,
            },
            // Anthropic API Keys (sk-ant-...) - placed before OpenAI to ensure precedence
            SecretPattern {
                kind: SecretKind::AnthropicApiKey,
                regex: Regex::new(r"\bsk-ant-[A-Za-z0-9_-]{20,160}\b").expect("Valid regex"),
                require_alnum_boundary: false,
            },
            // OpenAI API Keys (sk-..., sk-proj-..., sk-admin-...)
            SecretPattern {
                kind: SecretKind::OpenAiApiKey,
                regex: Regex::new(r"\bsk-(?:proj-[A-Za-z0-9_-]{20,160}|admin-[A-Za-z0-9_-]{20,160}|[A-Za-z0-9]{20,64})\b")
                    .expect("Valid regex"),
                require_alnum_boundary: false,
            },
            // HuggingFace Tokens (hf_...)
            SecretPattern {
                kind: SecretKind::HuggingFaceToken,
                regex: Regex::new(r"\bhf_[A-Za-z0-9]{34,64}\b").expect("Valid regex"),
                require_alnum_boundary: false,
            },
            // Slack Tokens (xoxb-, xoxp-, xoxa-, xoxr-, xoxs-, including multi-segment hyphenated tokens)
            SecretPattern {
                kind: SecretKind::SlackToken,
                regex: Regex::new(r"\bxox[baprs]-[0-9A-Za-z-]{10,80}\b").expect("Valid regex"),
                require_alnum_boundary: false,
            },
            // Private Keys (RSA, EC, DSA, OPENSSH, PGP): match full PEM block when END marker is present,
            // or the BEGIN header line if truncated.
            SecretPattern {
                kind: SecretKind::PrivateKey,
                regex: Regex::new(
                    r"-----BEGIN (?:RSA|EC|DSA|OPENSSH|PGP|ENCRYPTED)? ?PRIVATE KEY-----(?:[\s\S]*?-----END (?:RSA|EC|DSA|OPENSSH|PGP|ENCRYPTED)? ?PRIVATE KEY-----)?"
                )
                .expect("Valid regex"),
                require_alnum_boundary: false,
            },
            // JSON Web Tokens (JWT: eyJ... . eyJ... . ...)
            SecretPattern {
                kind: SecretKind::JsonWebToken,
                regex: Regex::new(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")
                    .expect("Valid regex"),
                require_alnum_boundary: false,
            },
            // Database Connection URIs containing embedded credentials (scheme + user + secret @ host)
            SecretPattern {
                kind: SecretKind::DatabaseUrlWithCredentials,
                regex: Regex::new(r"[a-zA-Z][a-zA-Z0-9+.-]*://[^:\s]+:[^@\s]+@[a-zA-Z0-9.-]+")
                    .expect("Valid regex"),
                require_alnum_boundary: false,
            },
            // Generic high-entropy assignment patterns (api_key = "...", secret_token = "...")
            SecretPattern {
                kind: SecretKind::GenericHighEntropySecret,
                regex: Regex::new(r#"(?i)\b(?:api_key|client_secret|auth_token|access_token|private_token)\s*[:=]\s*["']([A-Za-z0-9+/=_-]{24,})["']"#)
                    .expect("Valid regex"),
                require_alnum_boundary: false,
            },
        ];

        Self { patterns }
    }

    /// Identify all secret matches present in the provided input text.
    pub fn detect_secrets(&self, text: &str) -> Vec<DetectedSecret> {
        let mut detections: Vec<(usize, DetectedSecret)> = Vec::new();

        for (pattern_idx, pattern) in self.patterns.iter().enumerate() {
            for m in pattern.regex.find_iter(text) {
                if pattern.require_alnum_boundary {
                    let prev_is_alnum = text[..m.start()]
                        .chars()
                        .next_back()
                        .is_some_and(|c| c.is_ascii_alphanumeric());
                    let next_is_alnum = text[m.end()..]
                        .chars()
                        .next()
                        .is_some_and(|c| c.is_ascii_alphanumeric());
                    if prev_is_alnum || next_is_alnum {
                        continue;
                    }
                }
                let raw_match = m.as_str();
                let preview = Self::mask_preview(raw_match);

                detections.push((
                    pattern_idx,
                    DetectedSecret {
                        kind: pattern.kind,
                        start: m.start(),
                        end: m.end(),
                        preview,
                    },
                ));
            }
        }

        // Sort detections by position, preserving pattern precedence on ties
        detections.sort_by_key(|(idx, d)| (d.start, *idx));
        detections.into_iter().map(|(_, d)| d).collect()
    }

    /// Validate a prompt template or system instruction.
    /// Returns `Err(SecurityViolation::RawSecretDetectedInPrompt)` if any secret is discovered.
    pub fn validate_prompt_template(&self, prompt: &str) -> Result<(), SecurityViolation> {
        let detections = self.detect_secrets(prompt);
        if let Some(first) = detections.into_iter().next() {
            return Err(SecurityViolation::RawSecretDetectedInPrompt {
                kind: first.kind,
                preview: first.preview,
            });
        }
        Ok(())
    }

    /// Validate a context retrieval chunk (RAG document or vector memory).
    /// Returns `Err(SecurityViolation::RawSecretDetectedInContext)` if any secret is discovered.
    pub fn validate_context_chunk(&self, chunk: &str) -> Result<(), SecurityViolation> {
        let detections = self.detect_secrets(chunk);
        if let Some(first) = detections.into_iter().next() {
            return Err(SecurityViolation::RawSecretDetectedInContext {
                kind: first.kind,
                preview: first.preview,
            });
        }
        Ok(())
    }

    /// Redact detected credentials, returning a safe scrubbed string.
    pub fn redact_secrets(&self, text: &str) -> String {
        let detections = self.detect_secrets(text);
        if detections.is_empty() {
            return text.to_string();
        }

        let mut result = String::with_capacity(text.len());
        let mut last_idx = 0;

        for d in detections {
            if d.start < last_idx {
                continue;
            }
            result.push_str(&text[last_idx..d.start]);
            result.push_str(&format!("[REDACTED_{}]", Self::kind_tag(d.kind)));
            last_idx = d.end;
        }
        result.push_str(&text[last_idx..]);
        result
    }

    /// Generate a safe preview mask showing only minimal structural characters.
    fn mask_preview(secret: &str) -> String {
        let char_count = secret.chars().count();
        if char_count <= 8 {
            return "***".to_string();
        }
        let prefix: String = secret.chars().take(4).collect();
        let suffix: String = secret.chars().skip(char_count - 4).collect();
        format!("{}...{} (len: {})", prefix, suffix, secret.len())
    }

    fn kind_tag(kind: SecretKind) -> &'static str {
        match kind {
            SecretKind::AwsAccessKey => "AWS_ACCESS_KEY",
            SecretKind::GitHubToken => "GITHUB_TOKEN",
            SecretKind::OpenAiApiKey => "OPENAI_KEY",
            SecretKind::AnthropicApiKey => "ANTHROPIC_KEY",
            SecretKind::HuggingFaceToken => "HF_TOKEN",
            SecretKind::SlackToken => "SLACK_TOKEN",
            SecretKind::PrivateKey => "PRIVATE_KEY",
            SecretKind::JsonWebToken => "JWT",
            SecretKind::DatabaseUrlWithCredentials => "DATABASE_URI",
            SecretKind::GenericHighEntropySecret => "SECRET_TOKEN",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clean_prompt_validation() {
        let guardrail = SecretGuardrail::new();
        let prompt = "You are an assistant helping users write idiomatic Rust and Zig code.";
        assert!(guardrail.validate_prompt_template(prompt).is_ok());
    }

    #[test]
    fn test_clean_context_validation() {
        let guardrail = SecretGuardrail::new();
        let context = "The Zigma execution engine uses double-buffered DMA streams across PCIe.";
        assert!(guardrail.validate_context_chunk(context).is_ok());
    }

    #[test]
    fn test_detect_aws_access_key() {
        let guardrail = SecretGuardrail::new();
        let prompt = concat!(
            "Use key ",
            "AK",
            "IA1234567890ABCDEF",
            " to access S3 bucket"
        );
        let res = guardrail.validate_prompt_template(prompt);
        match res {
            Err(SecurityViolation::RawSecretDetectedInPrompt { kind, .. }) => {
                assert_eq!(kind, SecretKind::AwsAccessKey);
            }
            _ => panic!("Expected AWS Access Key detection"),
        }
    }

    #[test]
    fn test_detect_github_token() {
        let guardrail = SecretGuardrail::new();
        let prompt = concat!(
            "Clone repo using token ",
            "gh",
            "p_123456789012345678901234567890123456"
        );
        let res = guardrail.validate_prompt_template(prompt);
        match res {
            Err(SecurityViolation::RawSecretDetectedInPrompt { kind, .. }) => {
                assert_eq!(kind, SecretKind::GitHubToken);
            }
            _ => panic!("Expected GitHub token detection"),
        }
    }

    #[test]
    fn test_detect_openai_key() {
        let guardrail = SecretGuardrail::new();
        let context = concat!(
            "Retrieved doc with ",
            "sk-",
            "abcdefghijklmnopqrstuvwxyz123456"
        );
        let res = guardrail.validate_context_chunk(context);
        match res {
            Err(SecurityViolation::RawSecretDetectedInContext { kind, .. }) => {
                assert_eq!(kind, SecretKind::OpenAiApiKey);
            }
            _ => panic!("Expected OpenAI key detection"),
        }
    }

    #[test]
    fn test_detect_anthropic_key() {
        let guardrail = SecretGuardrail::new();
        let prompt = concat!(
            "Inference request with ",
            "sk-ant-",
            "api03-123456789012345678901234567890123456"
        );
        let res = guardrail.validate_prompt_template(prompt);
        match res {
            Err(SecurityViolation::RawSecretDetectedInPrompt { kind, .. }) => {
                assert_eq!(kind, SecretKind::AnthropicApiKey);
            }
            _ => panic!("Expected Anthropic API Key detection"),
        }
    }

    #[test]
    fn test_detect_huggingface_token() {
        let guardrail = SecretGuardrail::new();
        let prompt = concat!(
            "Download safetensors with ",
            "hf_",
            "abcdefghijklmnopqrstuvwxyz0123456789"
        );
        let res = guardrail.validate_prompt_template(prompt);
        match res {
            Err(SecurityViolation::RawSecretDetectedInPrompt { kind, .. }) => {
                assert_eq!(kind, SecretKind::HuggingFaceToken);
            }
            _ => panic!("Expected HuggingFace token detection"),
        }
    }

    #[test]
    fn test_detect_slack_token() {
        let guardrail = SecretGuardrail::new();
        let prompt = concat!(
            "Send webhook alert: ",
            "xoxb-",
            "123456789012-1234567890123-abcdefghijklmnopqrstuvwx"
        );
        let res = guardrail.validate_prompt_template(prompt);
        match res {
            Err(SecurityViolation::RawSecretDetectedInPrompt { kind, .. }) => {
                assert_eq!(kind, SecretKind::SlackToken);
            }
            _ => panic!("Expected Slack token detection"),
        }
    }

    #[test]
    fn test_detect_private_key() {
        let guardrail = SecretGuardrail::new();
        let prompt = concat!(
            "Here is my key: ",
            "-----BEGIN RSA",
            " PRIVATE KEY----- MIIEowIBAAKCAQEA..."
        );
        let res = guardrail.validate_prompt_template(prompt);
        match res {
            Err(SecurityViolation::RawSecretDetectedInPrompt { kind, .. }) => {
                assert_eq!(kind, SecretKind::PrivateKey);
            }
            _ => panic!("Expected private key detection"),
        }
    }

    #[test]
    fn test_detect_jwt() {
        let guardrail = SecretGuardrail::new();
        let context = concat!(
            "Session payload: ",
            "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.",
            "eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4gRG9lIn0.",
            "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
        );
        let res = guardrail.validate_context_chunk(context);
        match res {
            Err(SecurityViolation::RawSecretDetectedInContext { kind, .. }) => {
                assert_eq!(kind, SecretKind::JsonWebToken);
            }
            _ => panic!("Expected JSON Web Token detection"),
        }
    }

    #[test]
    fn test_detect_database_url_with_password() {
        let guardrail = SecretGuardrail::new();
        let prompt = concat!(
            "Connect to ",
            "postgres://zigma_admin:super_secret_password_123@",
            "prod-db.internal:5432/zigma"
        );
        let res = guardrail.validate_prompt_template(prompt);
        match res {
            Err(SecurityViolation::RawSecretDetectedInPrompt { kind, .. }) => {
                assert_eq!(kind, SecretKind::DatabaseUrlWithCredentials);
            }
            _ => panic!("Expected database URL credentials detection"),
        }
    }

    #[test]
    fn test_detect_generic_secret() {
        let guardrail = SecretGuardrail::new();
        let prompt = concat!(
            "Configuring token: ",
            "api_key = \"",
            "abcdefghijklmnopqrstuvwxyz1234567890\"",
            ""
        );
        let res = guardrail.validate_prompt_template(prompt);
        match res {
            Err(SecurityViolation::RawSecretDetectedInPrompt { kind, .. }) => {
                assert_eq!(kind, SecretKind::GenericHighEntropySecret);
            }
            _ => panic!("Expected Generic High Entropy Secret detection"),
        }
    }

    #[test]
    fn test_redaction_masks_secrets() {
        let guardrail = SecretGuardrail::new();
        let text = concat!(
            "Deploy using ",
            "AK",
            "IAIOSFODNN7EXAMPLE",
            " and ",
            "sk-ant-",
            "1234567890123456789012",
            " for inference"
        );
        let redacted = guardrail.redact_secrets(text);
        assert!(!redacted.contains(concat!("AK", "IAIOSFODNN7EXAMPLE")));
        assert!(!redacted.contains(concat!("sk-ant-", "1234567890123456789012")));
        assert!(redacted.contains("[REDACTED_AWS_ACCESS_KEY]"));
        assert!(redacted.contains("[REDACTED_ANTHROPIC_KEY]"));
    }

    #[test]
    fn test_mask_preview_handles_multibyte_utf8_without_panic() {
        let preview = SecretGuardrail::mask_preview("🔑日本語secret🦊");
        assert!(preview.contains("🔑日本語"));
        assert!(preview.contains("ret🦊"));
        assert_eq!(SecretGuardrail::mask_preview("🔑aé"), "***");
    }
}
