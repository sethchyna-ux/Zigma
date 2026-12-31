//! Security & consistency guards for the opt-in Streamable HTTP MCP transport (Slice B gate).
//!
//! Enforces localhost-first defaults, `Origin` allowlist checks, header/body consistency
//! validation (`Content-Type`, `Accept`, JSON-RPC `jsonrpc: "2.0"`), and auth header redaction.

use std::collections::BTreeMap;
use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum HttpGuardError {
    #[error("Streamable HTTP endpoint '{0}' is not a valid http(s) URL")]
    InvalidEndpoint(String),
    #[error("Remote Streamable HTTP endpoint '{0}' blocked; set allow_remote=true explicitly")]
    RemoteEndpointBlocked(String),
    #[error("Disallowed Origin header '{0}'")]
    OriginRejected(String),
    #[error("Invalid or missing Content-Type '{0}'; expected application/json")]
    InvalidContentType(String),
    #[error("Header/body consistency error: {0}")]
    HeaderBodyMismatch(String),
}

/// Extracts `(scheme, host)` from an `http://` or `https://` URL without pulling in a URL crate.
fn parse_scheme_host(url: &str) -> Option<(&str, &str)> {
    let trimmed = url.trim();
    let (scheme, rest) = if let Some(r) = trimmed.strip_prefix("http://") {
        ("http", r)
    } else {
        let r = trimmed.strip_prefix("https://")?;
        ("https", r)
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() {
        return None;
    }
    let host_port = authority
        .rsplit_once('@')
        .map(|(_, hp)| hp)
        .unwrap_or(authority);
    let host = if let Some(after_bracket) = host_port.strip_prefix('[') {
        after_bracket.split(']').next()?
    } else {
        host_port.split(':').next()?
    };
    if host.is_empty() {
        return None;
    }
    Some((scheme, host))
}

/// Returns `true` when the URL targets loopback (`127.0.0.0/8`, `localhost`, or `::1`).
pub fn is_loopback_endpoint(url: &str) -> bool {
    let Some((_scheme, host)) = parse_scheme_host(url) else {
        return false;
    };
    let lower = host.to_ascii_lowercase();
    if lower == "localhost" {
        return true;
    }
    if let Ok(ip) = lower.parse::<std::net::IpAddr>() {
        return ip.is_loopback();
    }
    false
}

/// Validates a Streamable HTTP endpoint against Zigma's localhost-first policy.
pub fn validate_streamable_http_endpoint(
    endpoint: &str,
    allow_remote: bool,
) -> Result<(), HttpGuardError> {
    let Some((scheme, _host)) = parse_scheme_host(endpoint) else {
        return Err(HttpGuardError::InvalidEndpoint(endpoint.to_string()));
    };
    let loopback = is_loopback_endpoint(endpoint);
    if !loopback && !allow_remote {
        return Err(HttpGuardError::RemoteEndpointBlocked(endpoint.to_string()));
    }
    if !loopback && scheme != "https" {
        return Err(HttpGuardError::RemoteEndpointBlocked(format!(
            "{endpoint} (remote endpoints must use https://)"
        )));
    }
    Ok(())
}

/// Validates an incoming HTTP `Origin` header against an explicit allowlist.
/// Absent `Origin` is accepted for non-browser CLI/daemon clients.
pub fn validate_origin(
    origin: Option<&str>,
    allowed_origins: &[String],
) -> Result<(), HttpGuardError> {
    let Some(raw) = origin.map(str::trim).filter(|o| !o.is_empty()) else {
        return Ok(());
    };
    // Explicitly reject opaque sandboxed "null" origins even if misconfigured in an allowlist.
    if raw.eq_ignore_ascii_case("null") {
        return Err(HttpGuardError::OriginRejected(raw.to_string()));
    }
    if allowed_origins.is_empty() {
        if is_loopback_endpoint(raw) {
            return Ok(());
        }
        return Err(HttpGuardError::OriginRejected(raw.to_string()));
    }
    if allowed_origins
        .iter()
        .any(|allowed| allowed.eq_ignore_ascii_case(raw))
    {
        return Ok(());
    }
    Err(HttpGuardError::OriginRejected(raw.to_string()))
}

/// Validates HTTP headers against a JSON-RPC 2.0 POST body for Streamable HTTP consistency.
///
/// Rejects:
/// - non-JSON `Content-Type`
/// - `Content-Length` mismatch when provided
/// - mismatched `MCP-Protocol-Version` header vs `_meta.protocolVersion` in body
/// - non-object or non-`2.0` JSON-RPC body
pub fn validate_http_request_consistency(
    content_type: Option<&str>,
    content_length_header: Option<&str>,
    protocol_version_header: Option<&str>,
    body: &[u8],
) -> Result<serde_json::Value, HttpGuardError> {
    let ct = content_type.unwrap_or("").trim();
    let media_type = ct
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if media_type != "application/json" {
        return Err(HttpGuardError::InvalidContentType(ct.to_string()));
    }
    if let Some(len_raw) = content_length_header
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let parsed = len_raw.parse::<usize>().map_err(|_| {
            HttpGuardError::HeaderBodyMismatch(format!("invalid Content-Length '{len_raw}'"))
        })?;
        if parsed != body.len() {
            return Err(HttpGuardError::HeaderBodyMismatch(format!(
                "Content-Length header ({parsed}) does not match body byte length ({})",
                body.len()
            )));
        }
    }
    let parsed: serde_json::Value = serde_json::from_slice(body).map_err(|e| {
        HttpGuardError::HeaderBodyMismatch(format!("body is not valid UTF-8 JSON: {e}"))
    })?;
    let obj = parsed.as_object().ok_or_else(|| {
        HttpGuardError::HeaderBodyMismatch("JSON-RPC body must be a JSON object".into())
    })?;
    if obj.get("jsonrpc").and_then(|v| v.as_str()) != Some("2.0") {
        return Err(HttpGuardError::HeaderBodyMismatch(
            "JSON-RPC body missing \"jsonrpc\": \"2.0\"".into(),
        ));
    }
    if let Some(hdr_ver) = protocol_version_header
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let body_ver = obj
            .get("params")
            .and_then(|p| p.get("_meta"))
            .and_then(|m| m.get("protocolVersion"))
            .and_then(|v| v.as_str());
        if let Some(bv) = body_ver {
            if bv != hdr_ver {
                return Err(HttpGuardError::HeaderBodyMismatch(format!(
                    "MCP-Protocol-Version header '{hdr_ver}' conflicts with body _meta.protocolVersion '{bv}'"
                )));
            }
        }
    }
    Ok(parsed)
}

/// Validates that an MCP protocol version string matches a supported era revision.
pub fn validate_supported_protocol_version(version: &str) -> Result<(), HttpGuardError> {
    let trimmed = version.trim();
    if trimmed == crate::mcp::protocol::MCP_PROTOCOL_VERSION_LEGACY
        || trimmed == crate::mcp::protocol::MCP_PROTOCOL_VERSION_STATELESS
    {
        Ok(())
    } else {
        Err(HttpGuardError::HeaderBodyMismatch(format!(
            "Unsupported MCP-Protocol-Version '{trimmed}'"
        )))
    }
}

/// Returns a copy of HTTP headers with sensitive auth/cookie values redacted for logs.
pub fn redact_http_headers(headers: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    headers
        .iter()
        .map(|(k, v)| {
            let lower = k.to_ascii_lowercase();
            let secret = matches!(
                lower.as_str(),
                "authorization" | "proxy-authorization" | "cookie" | "set-cookie" | "x-api-key"
            ) || lower.contains("token")
                || lower.contains("secret");
            if secret {
                (k.clone(), "[REDACTED]".to_string())
            } else {
                (k.clone(), v.clone())
            }
        })
        .collect()
}
