//! UI wrapper over the shared Zigma skill schema and progressive disclosure registry
//! (`zigma_core::mcp::skills`).

use std::path::{Path, PathBuf};
pub use zigma_core::mcp::skills::{
    activate_skill_summary, format_progressive_disclosure_catalog, sanitize_skill_id,
    DiagnosticSeverity, SkillDiagnostic, SkillRegistry, SkillRiskTier,
    SkillSummary as AgentSkillSummary,
};
#[cfg(test)]
use zigma_core::mcp::skills::parse_skill_document;

/// Parses YAML frontmatter from a `SKILL.md` file and returns `(name, description, body)`.
#[cfg(test)]
pub fn parse_skill_frontmatter(raw: &str, fallback_name: &str) -> (String, String, String) {
    let parsed = parse_skill_document(raw, fallback_name);
    (parsed.name, parsed.description, parsed.body)
}

/// Discovers open-standard `SKILL.md` skills from workspace and user-global roots using the
/// shared schema registry.
pub fn discover_skills(workspace: &Path) -> Vec<AgentSkillSummary> {
    let mut reg = SkillRegistry::new();
    reg.reload(workspace);
    reg.skills
}

/// Discovers skills and returns validation/hot-reload diagnostics alongside them.
pub fn discover_skills_with_diagnostics(
    workspace: &Path,
) -> (Vec<AgentSkillSummary>, Vec<SkillDiagnostic>) {
    let mut reg = SkillRegistry::new();
    reg.reload(workspace);
    (reg.skills, reg.diagnostics)
}

/// Loads the full `SKILL.md` body, contract metadata, and bundled executable scripts.
pub fn load_skill_full(skill: &AgentSkillSummary) -> Result<String, String> {
    activate_skill_summary(skill).map(|a| a.prompt_block)
}

/// Scaffolds a new open-standard `.zigma/skills/<slug>/SKILL.md` file with the shared schema header.
pub fn scaffold_new_skill(
    workspace: &Path,
    raw_name: &str,
    description: &str,
) -> Result<PathBuf, String> {
    let slug = sanitize_skill_id(raw_name);
    if slug.is_empty() {
        return Err("Skill name must contain letters or digits.".into());
    }
    let dir = workspace.join(".zigma/skills").join(&slug);
    std::fs::create_dir_all(&dir)
        .map_err(|e| format!("Failed creating skill dir {}: {e}", dir.display()))?;
    let skill_md = dir.join("SKILL.md");
    if skill_md.is_file() {
        return Err(format!(
            "Skill '{}' already exists at {}",
            slug,
            skill_md.display()
        ));
    }
    let desc = if description.trim().is_empty() {
        format!("Reusable procedural workflow for {slug}")
    } else {
        description.trim().to_string()
    };
    let template = format!(
        "---\n\
         id: {slug}\n\
         name: {slug}\n\
         version: 1.0.0\n\
         description: {desc}\n\
         trigger: {desc}\n\
         risk_tier: read_only\n\
         allowed_tools: []\n\
         allowed_mcp_servers: []\n\
         input_schema: {{\"type\":\"object\",\"properties\":{{}}}}\n\
         output_contract: Concise markdown summary grounded in observed tool outputs.\n\
         ---\n\n\
         # {slug}\n\n\
         ## When to Use\n- Trigger when the user asks about {slug}.\n\n\
         ## Procedure\n1. Inspect relevant workspace state using Zigma tools.\n\
         2. Execute the workflow step-by-step and verify outputs.\n\
         3. Report concise results.\n"
    );
    std::fs::write(&skill_md, template)
        .map_err(|e| format!("Failed writing {}: {e}", skill_md.display()))?;
    Ok(skill_md)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_yaml_frontmatter_and_builds_compact_catalog() {
        let md = "---\nid: cluster-ops\nname: cluster-ops\nversion: 1.2.0\ndescription: Monitor 4-node Zigma cluster & training\nrisk_tier: read_only\n---\n\n# Cluster Ops\n1. Run probe_cluster_nodes.\n";
        let (name, desc, body) = parse_skill_frontmatter(md, "fallback");
        assert_eq!(name, "cluster-ops");
        assert_eq!(desc, "Monitor 4-node Zigma cluster & training");
        assert!(body.contains("probe_cluster_nodes"));

        let parsed = parse_skill_document(md, "fallback");
        assert_eq!(parsed.schema.version, "1.2.0");
        assert_eq!(parsed.schema.risk_tier, SkillRiskTier::ReadOnly);

        let catalog = format_progressive_disclosure_catalog(&[AgentSkillSummary {
            schema: parsed.schema,
            name,
            description: desc,
            skill_md_path: PathBuf::from(".zigma/skills/cluster-ops/SKILL.md"),
            skill_dir: PathBuf::from(".zigma/skills/cluster-ops"),
            scripts: vec!["check.sh".into()],
            source: "workspace".into(),
            enabled: true,
            has_errors: false,
        }]);
        assert!(catalog.contains("<available_skills>"));
        assert!(catalog.contains(
            "cluster-ops (v1.2.0, read_only): Monitor 4-node Zigma cluster & training [scripts: check.sh]"
        ));
        assert!(!catalog.contains("Run probe_cluster_nodes"));
    }
}
