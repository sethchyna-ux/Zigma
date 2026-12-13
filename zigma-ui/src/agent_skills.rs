use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// Compact metadata exposed to the Agent in Progressive Disclosure mode.
/// Full `SKILL.md` instructions are only loaded when `load_skill` is called
/// or when the user explicitly triggers `/skill <name>`.
#[derive(Debug, Clone)]
pub struct AgentSkillSummary {
    pub name: String,
    pub description: String,
    pub skill_md_path: PathBuf,
    pub skill_dir: PathBuf,
    pub scripts: Vec<String>,
    pub source: String,
    pub enabled: bool,
}

/// Parses optional YAML frontmatter (`---\nname: ...\ndescription: ...\n---`)
/// from a `SKILL.md` file and returns `(name, description, body)`.
pub fn parse_skill_frontmatter(raw: &str, fallback_name: &str) -> (String, String, String) {
    let trimmed = raw.trim_start_matches('\u{feff}');
    let mut name = fallback_name.to_string();
    let mut description = String::new();

    if let Some(rest) = trimmed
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

            for line in header.lines() {
                let line = line.trim();
                if let Some(val) = line.strip_prefix("name:") {
                    let clean = val.trim().trim_matches('"').trim_matches('\'').trim();
                    if !clean.is_empty() {
                        name = clean.to_string();
                    }
                } else if let Some(val) = line.strip_prefix("description:") {
                    let clean = val.trim().trim_matches('"').trim_matches('\'').trim();
                    if !clean.is_empty() {
                        description = clean.to_string();
                    }
                }
            }
            if description.is_empty() {
                description = first_prose_line(&body);
            }
            return (name, description, body);
        }
    }

    let body = trimmed.trim().to_string();
    description = first_prose_line(&body);
    (name, description, body)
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

/// Discovers open-standard `SKILL.md` skills from workspace and user-global roots.
/// Priority order (first wins on duplicate skill names):
///   1. `<workspace>/.zigma/skills/*/SKILL.md`
///   2. `<workspace>/.agents/skills/*/SKILL.md`
///   3. `~/.zigma/skills/*/SKILL.md`
pub fn discover_skills(workspace: &Path) -> Vec<AgentSkillSummary> {
    let mut roots: Vec<(PathBuf, &str)> = vec![
        (workspace.join(".zigma/skills"), "workspace"),
        (workspace.join(".agents/skills"), "agents"),
    ];
    if let Ok(home) = std::env::var("HOME") {
        roots.push((PathBuf::from(home).join(".zigma/skills"), "global"));
    }

    let mut seen: HashSet<String> = HashSet::new();
    let mut found: Vec<AgentSkillSummary> = Vec::new();

    for (root, source_label) in roots {
        let Ok(entries) = std::fs::read_dir(&root) else {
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
            let Ok(raw) = std::fs::read_to_string(&skill_md) else {
                continue;
            };
            let fallback = dir.file_name().and_then(|n| n.to_str()).unwrap_or("skill");
            let (name, description, _body) = parse_skill_frontmatter(&raw, fallback);
            let key = name.to_ascii_lowercase();
            if !seen.insert(key) {
                continue;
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

            found.push(AgentSkillSummary {
                name,
                description,
                skill_md_path: skill_md,
                skill_dir: dir,
                scripts,
                source: source_label.to_string(),
                enabled: true,
            });
        }
    }

    found.sort_by(|a, b| {
        a.name
            .to_ascii_lowercase()
            .cmp(&b.name.to_ascii_lowercase())
    });
    found
}

/// Loads the full `SKILL.md` body and lists any bundled executable scripts.
pub fn load_skill_full(skill: &AgentSkillSummary) -> Result<String, String> {
    let raw = std::fs::read_to_string(&skill.skill_md_path)
        .map_err(|e| format!("Failed reading {}: {e}", skill.skill_md_path.display()))?;
    let (name, description, body) = parse_skill_frontmatter(&raw, &skill.name);
    let mut out = format!("# Skill: {name}\nDescription: {description}\n\n{body}");
    if !skill.scripts.is_empty() {
        out.push_str("\n\n## Bundled Scripts (invoke via `run_skill_script`)\n");
        for s in &skill.scripts {
            out.push_str(&format!("- {s}\n"));
        }
    }
    Ok(out)
}

/// Formats the compact Progressive Disclosure catalog injected into the system prompt.
/// Only includes `name` and 1-line `description` to save context window tokens.
pub fn format_progressive_disclosure_catalog(skills: &[AgentSkillSummary]) -> String {
    let enabled: Vec<&AgentSkillSummary> = skills.iter().filter(|s| s.enabled).collect();
    if enabled.is_empty() {
        return String::new();
    }
    let mut out = String::from(
        "\n<available_skills>\n\
         Use progressive disclosure: when a user task matches one of these skills, call \
         `load_skill` with {\"name\": \"<skill-name>\"} BEFORE acting to load its full procedure.\n",
    );
    for s in enabled {
        let scripts_note = if s.scripts.is_empty() {
            String::new()
        } else {
            format!(" [scripts: {}]", s.scripts.join(", "))
        };
        out.push_str(&format!(
            "- {}: {}{}\n",
            s.name, s.description, scripts_note
        ));
    }
    out.push_str("</available_skills>\n");
    out
}

/// Scaffolds a new open-standard `.zigma/skills/<slug>/SKILL.md` file.
pub fn scaffold_new_skill(
    workspace: &Path,
    raw_name: &str,
    description: &str,
) -> Result<PathBuf, String> {
    let slug: String = raw_name
        .trim()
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
        .to_string();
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
        "---\nname: {slug}\ndescription: {desc}\n---\n\n# {slug}\n\n## When to Use\n- Trigger when the user asks about {slug}.\n\n## Procedure\n1. Inspect relevant workspace state using Zigma tools.\n2. Execute the workflow step-by-step and verify outputs.\n3. Report concise results.\n"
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
        let md = "---\nname: cluster-ops\ndescription: Monitor 4-node Zigma cluster & training\n---\n\n# Cluster Ops\n1. Run probe_cluster_nodes.\n";
        let (name, desc, body) = parse_skill_frontmatter(md, "fallback");
        assert_eq!(name, "cluster-ops");
        assert_eq!(desc, "Monitor 4-node Zigma cluster & training");
        assert!(body.contains("probe_cluster_nodes"));

        let catalog = format_progressive_disclosure_catalog(&[AgentSkillSummary {
            name,
            description: desc,
            skill_md_path: PathBuf::from(".zigma/skills/cluster-ops/SKILL.md"),
            skill_dir: PathBuf::from(".zigma/skills/cluster-ops"),
            scripts: vec!["check.sh".into()],
            source: "workspace".into(),
            enabled: true,
        }]);
        assert!(catalog.contains("<available_skills>"));
        assert!(catalog
            .contains("cluster-ops: Monitor 4-node Zigma cluster & training [scripts: check.sh]"));
        assert!(!catalog.contains("Run probe_cluster_nodes"));
    }
}
