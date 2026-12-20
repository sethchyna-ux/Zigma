//! Shared Agent Skill Schema, Validation, Discovery & Progressive Disclosure.
//!
//! Used by `zigma-governance`, `zigma-core`, `zigma-cli`, and `zigma-ui`.
//! Only compact summaries (`id`, `name`, `trigger`, `risk_tier`, 1-line `description`)
//! are injected into the agent context by default; full instructions and MCP tool
//! bindings are loaded strictly on activation.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// Safety classification for a skill.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkillRiskTier {
    #[default]
    ReadOnly,
    Mutating,
    Privileged,
}

impl SkillRiskTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ReadOnly => "read_only",
            Self::Mutating => "mutating",
            Self::Privileged => "privileged",
        }
    }

    pub fn parse_loose(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "read_only" | "readonly" | "read" => Some(Self::ReadOnly),
            "mutating" | "write" | "bounded" => Some(Self::Mutating),
            "privileged" | "destructive" | "admin" => Some(Self::Privileged),
            _ => None,
        }
    }
}

impl std::fmt::Display for SkillRiskTier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Structured contract metadata declared in `SKILL.md` frontmatter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkillSchema {
    pub id: String,
    pub version: String,
    pub trigger: String,
    #[serde(default)]
    pub risk_tier: SkillRiskTier,
    #[serde(default)]
    pub allowed_tools: Vec<String>,
    #[serde(default)]
    pub allowed_mcp_servers: Vec<String>,
    #[serde(default = "default_input_schema")]
    pub input_schema: serde_json::Value,
    #[serde(default = "default_output_contract")]
    pub output_contract: String,
}

fn default_input_schema() -> serde_json::Value {
    serde_json::json!({ "type": "object", "properties": {} })
}

fn default_output_contract() -> String {
    "Concise markdown summary grounded in observed tool outputs.".to_string()
}

impl SkillSchema {
    pub fn default_for(id: &str) -> Self {
        Self {
            id: sanitize_skill_id(id),
            version: "1.0.0".to_string(),
            trigger: format!("Use when the user asks about {id}."),
            risk_tier: SkillRiskTier::ReadOnly,
            allowed_tools: Vec::new(),
            allowed_mcp_servers: Vec::new(),
            input_schema: default_input_schema(),
            output_contract: default_output_contract(),
        }
    }

    /// Validates required fields, identifier format, risk/tool sanity, and JSON schema shape.
    pub fn validate(&self) -> Vec<SkillDiagnostic> {
        let mut out = Vec::new();
        if self.id.trim().is_empty() {
            out.push(SkillDiagnostic::error(
                &self.id,
                "schema.id",
                "Skill id must not be empty",
            ));
        } else if !self
            .id
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_')
        {
            out.push(SkillDiagnostic::warning(
                &self.id,
                "schema.id",
                format!(
                    "Skill id '{}' should use lowercase ASCII letters, digits, '-' or '_'",
                    self.id
                ),
            ));
        }
        if self.version.trim().is_empty() {
            out.push(SkillDiagnostic::error(
                &self.id,
                "schema.version",
                "Skill version must not be empty",
            ));
        }
        if self.trigger.trim().is_empty() {
            out.push(SkillDiagnostic::error(
                &self.id,
                "schema.trigger",
                "Skill trigger description must not be empty",
            ));
        }
        if !self.input_schema.is_object() {
            out.push(SkillDiagnostic::error(
                &self.id,
                "schema.input_schema",
                "Skill input_schema must be a JSON object",
            ));
        }
        if self.output_contract.trim().is_empty() {
            out.push(SkillDiagnostic::warning(
                &self.id,
                "schema.output_contract",
                "Skill output_contract is empty",
            ));
        }
        if self.risk_tier == SkillRiskTier::ReadOnly
            && self
                .allowed_tools
                .iter()
                .any(|t| looks_mutating_tool_name(t))
        {
            out.push(SkillDiagnostic::warning(
                &self.id,
                "schema.risk_tier",
                "Skill is marked read_only but lists a potentially mutating tool in allowed_tools",
            ));
        }
        for tool in &self.allowed_tools {
            if tool.trim().is_empty() {
                out.push(SkillDiagnostic::error(
                    &self.id,
                    "schema.allowed_tools",
                    "allowed_tools contains an empty entry",
                ));
            }
        }
        for srv in &self.allowed_mcp_servers {
            if srv.trim().is_empty() {
                out.push(SkillDiagnostic::error(
                    &self.id,
                    "schema.allowed_mcp_servers",
                    "allowed_mcp_servers contains an empty entry",
                ));
            }
        }
        out
    }

    /// Checks whether a tool call (`tool_name`, optionally `mcp.<server>.<tool>`) is permitted
    /// under this skill's allowlist. Empty allowlists mean "no extra MCP/tool grants beyond default".
    pub fn permits_tool(&self, tool_name: &str) -> bool {
        if self.allowed_tools.is_empty() && self.allowed_mcp_servers.is_empty() {
            return true;
        }
        if self.allowed_tools.iter().any(|t| t == "*" || t == tool_name) {
            return true;
        }
        if let Some((server, _)) = crate::mcp::protocol::parse_namespaced_tool_id(tool_name) {
            if self
                .allowed_mcp_servers
                .iter()
                .any(|s| s == "*" || s == server)
            {
                return true;
            }
        }
        false
    }
}

fn looks_mutating_tool_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    ["write", "delete", "remove", "drop", "exec", "shell", "kill", "modify", "overwrite"]
        .iter()
        .any(|kw| lower.contains(kw))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticSeverity {
    Warning,
    Error,
}

/// Validation or hot-reload diagnostic for a skill.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillDiagnostic {
    pub severity: DiagnosticSeverity,
    pub skill_id: String,
    pub field: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<PathBuf>,
}

impl SkillDiagnostic {
    pub fn error(skill_id: impl Into<String>, field: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            severity: DiagnosticSeverity::Error,
            skill_id: skill_id.into(),
            field: field.into(),
            message: message.into(),
            path: None,
        }
    }

    pub fn warning(
        skill_id: impl Into<String>,
        field: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            severity: DiagnosticSeverity::Warning,
            skill_id: skill_id.into(),
            field: field.into(),
            message: message.into(),
            path: None,
        }
    }

    pub fn with_path(mut self, path: PathBuf) -> Self {
        self.path = Some(path);
        self
    }
}

/// Compact summary exposed to the Agent in Progressive Disclosure mode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkillSummary {
    pub schema: SkillSchema,
    pub name: String,
    pub description: String,
    pub skill_md_path: PathBuf,
    pub skill_dir: PathBuf,
    pub scripts: Vec<String>,
    pub source: String,
    pub enabled: bool,
    #[serde(default)]
    pub has_errors: bool,
}

/// Full loaded skill returned only upon explicit activation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActivatedSkill {
    pub summary: SkillSummary,
    pub body_markdown: String,
    pub prompt_block: String,
}

/// Parsed frontmatter bundle from `SKILL.md`.
#[derive(Debug, Clone)]
pub struct ParsedSkillDocument {
    pub schema: SkillSchema,
    pub name: String,
    pub description: String,
    pub body: String,
    pub diagnostics: Vec<SkillDiagnostic>,
}

/// Normalizes a raw skill name into a lowercase slug id.
pub fn sanitize_skill_id(raw: &str) -> String {
    raw.trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect::<String>()
        .trim_matches('-')
        .to_string()
}

/// Parses YAML frontmatter from a `SKILL.md` file into a full `SkillSchema`, display name,
/// 1-line description, markdown body, and non-fatal validation diagnostics.
pub fn parse_skill_document(raw: &str, fallback_name: &str) -> ParsedSkillDocument {
    let trimmed = raw.trim_start_matches('\u{feff}');
    let mut name = fallback_name.to_string();
    let mut description = String::new();
    let mut schema = SkillSchema::default_for(fallback_name);
    let mut trigger_explicit = false;
    let mut diagnostics = Vec::new();

    let (header_opt, body) = if let Some(rest) = trimmed
        .strip_prefix("---\n")
        .or_else(|| trimmed.strip_prefix("---\r\n"))
    {
        if let Some(end_idx) = rest.find("\n---") {
            let header = &rest[..end_idx];
            let after = &rest[end_idx + 4..];
            let body = after
                .strip_prefix("\r\n")
                .or_else(|| after.strip_prefix('\n'))
                .unwrap_or(after)
                .trim()
                .to_string();
            (Some(header), body)
        } else {
            diagnostics.push(SkillDiagnostic::warning(
                &schema.id,
                "frontmatter",
                "Unclosed YAML frontmatter delimiter '---'; treating file as plain markdown",
            ));
            (None, trimmed.trim().to_string())
        }
    } else {
        (None, trimmed.trim().to_string())
    };

    if let Some(header) = header_opt {
        let mut active_list_key: Option<&'static str> = None;
        for raw_line in header.lines() {
            let line = raw_line.trim_end();
            let stripped = line.trim();
            if stripped.is_empty() || stripped.starts_with('#') {
                continue;
            }
            if let Some(item) = stripped.strip_prefix("- ") {
                let val = strip_quotes(item.trim());
                if !val.is_empty() {
                    match active_list_key {
                        Some("allowed_tools") => schema.allowed_tools.push(val),
                        Some("allowed_mcp_servers") => schema.allowed_mcp_servers.push(val),
                        _ => {}
                    }
                }
                continue;
            }
            active_list_key = None;
            let Some((key, raw_val)) = stripped.split_once(':') else {
                continue;
            };
            let key = key.trim().to_ascii_lowercase();
            let val = raw_val.trim();
            match key.as_str() {
                "id" => {
                    let clean = strip_quotes(val);
                    if !clean.is_empty() {
                        schema.id = clean;
                    }
                }
                "name" => {
                    let clean = strip_quotes(val);
                    if !clean.is_empty() {
                        name = clean;
                    }
                }
                "version" => {
                    let clean = strip_quotes(val);
                    if !clean.is_empty() {
                        schema.version = clean;
                    }
                }
                "description" => {
                    let clean = strip_quotes(val);
                    if !clean.is_empty() {
                        description = clean;
                    }
                }
                "trigger" => {
                    let clean = strip_quotes(val);
                    if !clean.is_empty() {
                        schema.trigger = clean;
                        trigger_explicit = true;
                    }
                }
                "risk_tier" | "risk-tier" => {
                    let clean = strip_quotes(val);
                    if let Some(tier) = SkillRiskTier::parse_loose(&clean) {
                        schema.risk_tier = tier;
                    } else {
                        diagnostics.push(SkillDiagnostic::error(
                            &schema.id,
                            "schema.risk_tier",
                            format!(
                                "Unknown risk_tier '{clean}'; expected read_only, mutating, or privileged"
                            ),
                        ));
                    }
                }
                "allowed_tools" | "allowed-tools" => {
                    if val.is_empty() {
                        active_list_key = Some("allowed_tools");
                    } else {
                        schema.allowed_tools = parse_inline_string_list(val);
                    }
                }
                "allowed_mcp_servers" | "allowed-mcp-servers" => {
                    if val.is_empty() {
                        active_list_key = Some("allowed_mcp_servers");
                    } else {
                        schema.allowed_mcp_servers = parse_inline_string_list(val);
                    }
                }
                "input_schema" | "input-schema" => {
                    match serde_json::from_str::<serde_json::Value>(val) {
                        Ok(parsed) => schema.input_schema = parsed,
                        Err(e) => diagnostics.push(SkillDiagnostic::error(
                            &schema.id,
                            "schema.input_schema",
                            format!("Invalid inline JSON input_schema: {e}"),
                        )),
                    }
                }
                "output_contract" | "output-contract" => {
                    let clean = strip_quotes(val);
                    if !clean.is_empty() {
                        schema.output_contract = clean;
                    }
                }
                _ => {}
            }
        }
    }

    if description.is_empty() {
        description = first_prose_line(&body);
    }
    if !trigger_explicit {
        schema.trigger = description.clone();
    }
    if header_opt.is_some()
        && schema.id == sanitize_skill_id(fallback_name)
        && name != fallback_name
    {
        let slug = sanitize_skill_id(&name);
        if !slug.is_empty() {
            schema.id = slug;
        }
    }

    diagnostics.extend(schema.validate());
    ParsedSkillDocument {
        schema,
        name,
        description,
        body,
        diagnostics,
    }
}

fn strip_quotes(raw: &str) -> String {
    raw.trim()
        .trim_matches('"')
        .trim_matches('\'')
        .trim()
        .to_string()
}

fn parse_inline_string_list(raw: &str) -> Vec<String> {
    let trimmed = raw.trim();
    if let Ok(arr) = serde_json::from_str::<Vec<String>>(trimmed) {
        return arr.into_iter().map(|s| s.trim().to_string()).collect();
    }
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    if inner.trim().is_empty() {
        return Vec::new();
    }
    inner
        .split(',')
        .map(strip_quotes)
        .filter(|s| !s.is_empty())
        .collect()
}

fn first_prose_line(body: &str) -> String {
    body.lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with('#'))
        .unwrap_or("Reusable Zigma procedural skill")
        .chars()
        .take(140)
        .collect()
}

/// Discovered skill registry supporting validation diagnostics, hot-reload, and progressive disclosure.
#[derive(Debug, Clone, Default)]
pub struct SkillRegistry {
    pub skills: Vec<SkillSummary>,
    pub diagnostics: Vec<SkillDiagnostic>,
    enabled_overrides: HashMap<String, bool>,
}

impl SkillRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Discovers skills from workspace and user-global roots, preserving enabled toggles across reloads.
    ///
    /// Priority order (first wins on duplicate skill id):
    ///   1. `<workspace>/.zigma/skills/*/SKILL.md`
    ///   2. `<workspace>/.agents/skills/*/SKILL.md`
    ///   3. `~/.zigma/skills/*/SKILL.md`
    pub fn reload(&mut self, workspace: &Path) {
        let mut roots: Vec<(PathBuf, &str)> = vec![
            (workspace.join(".zigma/skills"), "workspace"),
            (workspace.join(".agents/skills"), "agents"),
        ];
        if let Ok(home) = std::env::var("HOME") {
            roots.push((PathBuf::from(home).join(".zigma/skills"), "global"));
        }
        self.reload_from_roots(&roots);
    }

    /// Discovers skills from explicit `(root_dir, source_label)` pairs (handy for tests & CLI).
    pub fn reload_from_roots(&mut self, roots: &[(PathBuf, &str)]) {
        let mut seen: HashSet<String> = HashSet::new();
        let mut found: Vec<SkillSummary> = Vec::new();
        let mut diagnostics: Vec<SkillDiagnostic> = Vec::new();

        for (root, source_label) in roots {
            let Ok(entries) = std::fs::read_dir(root) else {
                continue;
            };
            let mut dirs: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect();
            dirs.sort();

            for dir in dirs {
                let skill_md = dir.join("SKILL.md");
                if !skill_md.is_file() {
                    continue;
                }
                let raw = match std::fs::read_to_string(&skill_md) {
                    Ok(content) => content,
                    Err(err) => {
                        let fallback = dir
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("skill");
                        diagnostics.push(
                            SkillDiagnostic::error(
                                fallback,
                                "io",
                                format!("Failed reading SKILL.md: {err}"),
                            )
                            .with_path(skill_md),
                        );
                        continue;
                    }
                };
                let fallback = dir
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("skill");
                let parsed = parse_skill_document(&raw, fallback);
                let key = parsed.schema.id.to_ascii_lowercase();
                if !seen.insert(key.clone()) {
                    diagnostics.push(
                        SkillDiagnostic::warning(
                            &parsed.schema.id,
                            "duplicate",
                            format!(
                                "Shadowed duplicate skill '{}' from source '{source_label}'",
                                parsed.schema.id
                            ),
                        )
                        .with_path(skill_md),
                    );
                    continue;
                }

                let has_errors = parsed
                    .diagnostics
                    .iter()
                    .any(|d| d.severity == DiagnosticSeverity::Error);
                for d in parsed.diagnostics {
                    diagnostics.push(d.with_path(skill_md.clone()));
                }

                let mut scripts = Vec::new();
                let scripts_dir = dir.join("scripts");
                if let Ok(s_entries) = std::fs::read_dir(&scripts_dir) {
                    for se in s_entries.flatten() {
                        let sp = se.path();
                        if sp.is_file() {
                            if let Some(fname) = sp.file_name().and_then(|n| n.to_str()) {
                                scripts.push(fname.to_string());
                            }
                        }
                    }
                }
                scripts.sort();

                let enabled = self
                    .enabled_overrides
                    .get(&key)
                    .copied()
                    .unwrap_or(!has_errors);

                found.push(SkillSummary {
                    schema: parsed.schema,
                    name: parsed.name,
                    description: parsed.description,
                    skill_md_path: skill_md,
                    skill_dir: dir,
                    scripts,
                    source: (*source_label).to_string(),
                    enabled,
                    has_errors,
                });
            }
        }

        found.sort_by(|a, b| {
            a.schema
                .id
                .to_ascii_lowercase()
                .cmp(&b.schema.id.to_ascii_lowercase())
        });
        self.skills = found;
        self.diagnostics = diagnostics;
    }

    pub fn set_enabled(&mut self, id_or_name: &str, enabled: bool) -> bool {
        let needle = id_or_name.trim().to_ascii_lowercase();
        if let Some(skill) = self.skills.iter_mut().find(|s| {
            s.schema.id.to_ascii_lowercase() == needle || s.name.to_ascii_lowercase() == needle
        }) {
            skill.enabled = enabled;
            self.enabled_overrides
                .insert(skill.schema.id.to_ascii_lowercase(), enabled);
            return true;
        }
        false
    }

    pub fn find(&self, id_or_name: &str) -> Option<&SkillSummary> {
        let needle = id_or_name.trim().to_ascii_lowercase();
        self.skills.iter().find(|s| {
            s.schema.id.to_ascii_lowercase() == needle || s.name.to_ascii_lowercase() == needle
        })
    }

    pub fn error_count(&self) -> usize {
        self.diagnostics
            .iter()
            .filter(|d| d.severity == DiagnosticSeverity::Error)
            .count()
    }

    pub fn warning_count(&self) -> usize {
        self.diagnostics
            .iter()
            .filter(|d| d.severity == DiagnosticSeverity::Warning)
            .count()
    }

    /// Formats the compact Progressive Disclosure catalog injected into the agent prompt.
    /// Excludes full markdown bodies and JSON input schemas to keep context lean.
    pub fn compact_catalog(&self) -> String {
        format_progressive_disclosure_catalog(&self.skills)
    }

    /// Activates a skill on demand, returning its full instructions and resolved MCP bindings.
    pub fn activate(&self, id_or_name: &str) -> Result<ActivatedSkill, String> {
        let skill = self
            .find(id_or_name)
            .ok_or_else(|| format!("Skill '{id_or_name}' not found in registry"))?;
        if !skill.enabled {
            return Err(format!("Skill '{}' is currently disabled", skill.schema.id));
        }
        if skill.has_errors {
            return Err(format!(
                "Skill '{}' failed schema validation and cannot be activated",
                skill.schema.id
            ));
        }
        activate_skill_summary(skill)
    }
}

/// Loads full instructions and contract metadata for a validated skill summary.
pub fn activate_skill_summary(skill: &SkillSummary) -> Result<ActivatedSkill, String> {
    let raw = std::fs::read_to_string(&skill.skill_md_path)
        .map_err(|e| format!("Failed reading {}: {e}", skill.skill_md_path.display()))?;
    let parsed = parse_skill_document(&raw, &skill.name);
    let mut prompt = format!(
        "# Skill: {} (`{}` v{})\nRisk Tier: `{}`\nTrigger: {}\nOutput Contract: {}\n",
        parsed.name,
        parsed.schema.id,
        parsed.schema.version,
        parsed.schema.risk_tier,
        parsed.schema.trigger,
        parsed.schema.output_contract,
    );
    if !parsed.schema.allowed_tools.is_empty() {
        prompt.push_str(&format!(
            "Allowed Tools: {}\n",
            parsed.schema.allowed_tools.join(", ")
        ));
    }
    if !parsed.schema.allowed_mcp_servers.is_empty() {
        prompt.push_str(&format!(
            "Allowed MCP Servers: {}\n",
            parsed.schema.allowed_mcp_servers.join(", ")
        ));
    }
    prompt.push_str(&format!("\n{}\n", parsed.body));
    if !skill.scripts.is_empty() {
        prompt.push_str("\n## Bundled Scripts (invoke via `run_skill_script`)\n");
        for s in &skill.scripts {
            prompt.push_str(&format!("- {s}\n"));
        }
    }
    Ok(ActivatedSkill {
        summary: skill.clone(),
        body_markdown: parsed.body,
        prompt_block: prompt,
    })
}

/// Formats only compact skill ids/names, triggers, and risk tiers for Progressive Disclosure.
pub fn format_progressive_disclosure_catalog(skills: &[SkillSummary]) -> String {
    let enabled: Vec<&SkillSummary> = skills
        .iter()
        .filter(|s| s.enabled && !s.has_errors)
        .collect();
    if enabled.is_empty() {
        return String::new();
    }
    let mut out = String::from(
        "\n<available_skills>\n\
         Use progressive disclosure: when a user task matches one of these skills, call \
         `load_skill` with {\"name\": \"<skill-id>\"} BEFORE acting to load its full procedure and contract.\n",
    );
    for s in enabled {
        let scripts_note = if s.scripts.is_empty() {
            String::new()
        } else {
            format!(" [scripts: {}]", s.scripts.join(", "))
        };
        out.push_str(&format!(
            "- {} (v{}, {}): {}{}\n",
            s.schema.id, s.schema.version, s.schema.risk_tier, s.schema.trigger, scripts_note
        ));
    }
    out.push_str("</available_skills>\n");
    out
}
