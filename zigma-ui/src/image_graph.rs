use crate::state::{GraphEdge, GraphPort, PortType, StudioNode, StudioNodeKind};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use zigma_core::compute::auto_fit::{
    AutoFitEngine, DiffusionPipelineSpec, HostRamSpec, PipelineComponent, PipelineComponentType,
};
use zigma_core::compute::buffer_accounting::GpuDevice;

/// Declarative socket type alias over `PortType`.
pub type SocketType = PortType;

/// Execution mode for an Image Studio node.
/// - `Active`: executes normally.
/// - `Bypass`: skips transform and passes compatible upstream signals through.
/// - `Mute`: silences outputs completely (optional branches drop; required paths fail validation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum NodeExecMode {
    #[default]
    Active,
    Bypass,
    Mute,
}

/// Typed declarative parameter value attached to a node's `ParamSpec`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value")]
pub enum ParamValue {
    Float(f64),
    Int(i64),
    Bool(bool),
    Text(String),
    Choice {
        selected: String,
        #[serde(default)]
        options: Vec<String>,
    },
    Json(String),
    CodeWgsl(String),
}

impl Default for ParamValue {
    fn default() -> Self {
        Self::Float(0.0)
    }
}

impl ParamValue {
    pub fn socket_type(&self) -> SocketType {
        match self {
            ParamValue::Float(_) => PortType::Float,
            ParamValue::Int(_) => PortType::Int,
            ParamValue::Bool(_) => PortType::Bool,
            ParamValue::Text(_) | ParamValue::Choice { .. } | ParamValue::CodeWgsl(_) => {
                PortType::Text
            }
            ParamValue::Json(_) => PortType::Json,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            ParamValue::Float(v) => Some(*v),
            ParamValue::Int(v) => Some(*v as f64),
            ParamValue::Bool(v) => Some(if *v { 1.0 } else { 0.0 }),
            ParamValue::Text(s) | ParamValue::Choice { selected: s, .. } => {
                s.trim().parse::<f64>().ok()
            }
            ParamValue::Json(_) | ParamValue::CodeWgsl(_) => None,
        }
    }

    pub fn as_text(&self) -> Option<&str> {
        match self {
            ParamValue::Text(s)
            | ParamValue::Choice { selected: s, .. }
            | ParamValue::Json(s)
            | ParamValue::CodeWgsl(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

/// Optional numeric or choice constraints for a node parameter.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ParamConstraint {
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub step: Option<f64>,
    pub options: Vec<String>,
}

impl ParamConstraint {
    pub fn range(min: f64, max: f64, step: f64) -> Self {
        Self {
            min: Some(min),
            max: Some(max),
            step: Some(step),
            options: Vec::new(),
        }
    }

    pub fn clamp_f64(&self, mut value: f64) -> f64 {
        if let Some(lo) = self.min {
            value = value.max(lo);
        }
        if let Some(hi) = self.max {
            value = value.min(hi);
        }
        value
    }
}

/// Declarative parameter definition supporting widget-to-pin promotion and subgraph exposure.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ParamSpec {
    pub key: String,
    pub label: String,
    pub value: ParamValue,
    pub constraint: ParamConstraint,
    pub promoted_to_input: bool,
    pub exposed_on_parent: bool,
}

impl ParamSpec {
    pub fn float(key: &str, label: &str, value: f64, min: f64, max: f64, step: f64) -> Self {
        Self {
            key: key.into(),
            label: label.into(),
            value: ParamValue::Float(value),
            constraint: ParamConstraint::range(min, max, step),
            promoted_to_input: false,
            exposed_on_parent: false,
        }
    }

    pub fn int(key: &str, label: &str, value: i64, min: i64, max: i64, step: i64) -> Self {
        Self {
            key: key.into(),
            label: label.into(),
            value: ParamValue::Int(value),
            constraint: ParamConstraint::range(min as f64, max as f64, step as f64),
            promoted_to_input: false,
            exposed_on_parent: false,
        }
    }

    pub fn text(key: &str, label: &str, value: impl Into<String>) -> Self {
        Self {
            key: key.into(),
            label: label.into(),
            value: ParamValue::Text(value.into()),
            constraint: ParamConstraint::default(),
            promoted_to_input: false,
            exposed_on_parent: false,
        }
    }

    pub fn choice(key: &str, label: &str, selected: &str, options: &[&str]) -> Self {
        let opts: Vec<String> = options.iter().map(|s| (*s).into()).collect();
        Self {
            key: key.into(),
            label: label.into(),
            value: ParamValue::Choice {
                selected: selected.into(),
                options: opts.clone(),
            },
            constraint: ParamConstraint {
                min: None,
                max: None,
                step: None,
                options: opts,
            },
            promoted_to_input: false,
            exposed_on_parent: false,
        }
    }
}

/// Maps an outer socket on a `CompoundSubgraph` node to an inner node's port.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SubgraphBoundaryPort {
    pub outer_slot: usize,
    pub inner_node_id: usize,
    pub inner_port_idx: usize,
    pub port_type: PortType,
    pub name: String,
}

impl Default for SubgraphBoundaryPort {
    fn default() -> Self {
        Self {
            outer_slot: 0,
            inner_node_id: 0,
            inner_port_idx: 0,
            port_type: PortType::Float,
            name: String::new(),
        }
    }
}

/// Encapsulated subgraph payload stored on `StudioNodeKind::CompoundSubgraph`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CompoundSubgraphData {
    pub subgraph_id: String,
    pub schema_version: u32,
    pub inner_nodes: Vec<StudioNode>,
    pub inner_edges: Vec<GraphEdge>,
    pub input_mappings: Vec<SubgraphBoundaryPort>,
    pub output_mappings: Vec<SubgraphBoundaryPort>,
    /// `(outer_param_key, inner_node_id, inner_param_key)`
    pub exposed_params: Vec<(String, usize, String)>,
}

impl Default for CompoundSubgraphData {
    fn default() -> Self {
        Self {
            subgraph_id: "subgraph_v1".into(),
            schema_version: 1,
            inner_nodes: Vec::new(),
            inner_edges: Vec::new(),
            input_mappings: Vec::new(),
            output_mappings: Vec::new(),
            exposed_params: Vec::new(),
        }
    }
}

/// Encapsulates a multi-selected set of nodes into a single `StudioNodeKind::CompoundSubgraph`,
/// automatically mapping boundary edges to outer sockets and exposing `exposed_on_parent` params.
pub fn group_nodes_into_compound(
    nodes: &mut Vec<StudioNode>,
    edges: &mut Vec<GraphEdge>,
    selected_ids: &[usize],
    title: impl Into<String>,
) -> Result<usize, String> {
    let selected_set: HashSet<usize> = selected_ids.iter().copied().collect();
    if selected_set.len() < 2 {
        return Err("Select at least 2 nodes to group into a Compound Subgraph".into());
    }
    let inner_nodes: Vec<StudioNode> = nodes
        .iter()
        .filter(|n| selected_set.contains(&n.id))
        .cloned()
        .collect();
    if inner_nodes.len() < 2 {
        return Err("Selected nodes could not be found in the active graph".into());
    }

    let compound_id = nodes.iter().map(|n| n.id).max().unwrap_or(0) + 1;
    let avg_x = inner_nodes.iter().map(|n| n.pos[0]).sum::<f32>() / inner_nodes.len() as f32;
    let avg_y = inner_nodes.iter().map(|n| n.pos[1]).sum::<f32>() / inner_nodes.len() as f32;

    let mut inner_edges = Vec::new();
    let mut kept_outer_edges = Vec::new();
    let mut input_mappings: Vec<SubgraphBoundaryPort> = Vec::new();
    let mut output_mappings: Vec<SubgraphBoundaryPort> = Vec::new();
    let mut outer_inputs: Vec<GraphPort> = Vec::new();
    let mut outer_outputs: Vec<GraphPort> = Vec::new();

    for edge in edges.drain(..) {
        let from_in = selected_set.contains(&edge.from_node);
        let to_in = selected_set.contains(&edge.to_node);
        match (from_in, to_in) {
            (true, true) => inner_edges.push(edge),
            (false, false) => kept_outer_edges.push(edge),
            (false, true) => {
                let outer_slot = if let Some(existing) = input_mappings
                    .iter()
                    .find(|m| m.inner_node_id == edge.to_node && m.inner_port_idx == edge.to_input)
                {
                    existing.outer_slot
                } else {
                    let slot = outer_inputs.len();
                    let inner_name = inner_nodes
                        .iter()
                        .find(|n| n.id == edge.to_node)
                        .and_then(|n| n.inputs.get(edge.to_input))
                        .map(|p| p.name.clone())
                        .unwrap_or_else(|| format!("in_{slot}"));
                    outer_inputs.push(GraphPort::static_port(inner_name.clone(), edge.port_type));
                    input_mappings.push(SubgraphBoundaryPort {
                        outer_slot: slot,
                        inner_node_id: edge.to_node,
                        inner_port_idx: edge.to_input,
                        port_type: edge.port_type,
                        name: inner_name,
                    });
                    slot
                };
                kept_outer_edges.push(GraphEdge {
                    from_node: edge.from_node,
                    from_output: edge.from_output,
                    to_node: compound_id,
                    to_input: outer_slot,
                    port_type: edge.port_type,
                });
            }
            (true, false) => {
                let outer_slot = if let Some(existing) = output_mappings.iter().find(|m| {
                    m.inner_node_id == edge.from_node && m.inner_port_idx == edge.from_output
                }) {
                    existing.outer_slot
                } else {
                    let slot = outer_outputs.len();
                    let inner_name = inner_nodes
                        .iter()
                        .find(|n| n.id == edge.from_node)
                        .and_then(|n| n.outputs.get(edge.from_output))
                        .map(|p| p.name.clone())
                        .unwrap_or_else(|| format!("OUT_{slot}"));
                    outer_outputs.push(GraphPort::static_port(inner_name.clone(), edge.port_type));
                    output_mappings.push(SubgraphBoundaryPort {
                        outer_slot: slot,
                        inner_node_id: edge.from_node,
                        inner_port_idx: edge.from_output,
                        port_type: edge.port_type,
                        name: inner_name,
                    });
                    slot
                };
                kept_outer_edges.push(GraphEdge {
                    from_node: compound_id,
                    from_output: outer_slot,
                    to_node: edge.to_node,
                    to_input: edge.to_input,
                    port_type: edge.port_type,
                });
            }
        }
    }

    // Collect parameters marked `exposed_on_parent = true` onto the Compound node.
    let mut outer_params: Vec<ParamSpec> = Vec::new();
    let mut exposed_params: Vec<(String, usize, String)> = Vec::new();
    for inner in &inner_nodes {
        for p in &inner.params {
            if p.exposed_on_parent {
                let outer_key = format!("n{}_{}", inner.id, p.key);
                let mut exposed = p.clone();
                exposed.key = outer_key.clone();
                exposed.label = format!("{}: {}", inner.title, p.label);
                exposed.promoted_to_input = false;
                outer_params.push(exposed);
                exposed_params.push((outer_key, inner.id, p.key.clone()));
            }
        }
    }

    let title_str = title.into();
    let subgraph_id = format!(
        "compound_{}_{}",
        compound_id,
        title_str
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .take(12)
            .collect::<String>()
            .to_ascii_lowercase()
    );
    let mut compound = StudioNode {
        id: compound_id,
        title: title_str,
        kind: StudioNodeKind::CompoundSubgraph,
        pos: [avg_x, avg_y],
        size: [220.0, 112.0],
        placement_badge: format!("Subgraph ({} nodes)", inner_nodes.len()),
        inputs: outer_inputs,
        outputs: outer_outputs,
        last_ms: None,
        exec_mode: NodeExecMode::Active,
        custom_color: Some([56, 48, 108]),
        target_device: String::new(),
        params: outer_params,
        show_thumbnail: false,
        subgraph: Some(CompoundSubgraphData {
            subgraph_id,
            schema_version: 1,
            inner_nodes,
            inner_edges,
            input_mappings,
            output_mappings,
            exposed_params,
        }),
    };
    compound.size[1] = min_node_height_for_layout(&compound);

    nodes.retain(|n| !selected_set.contains(&n.id));
    nodes.push(compound);
    *edges = kept_outer_edges;
    Ok(compound_id)
}

/// Expands a `CompoundSubgraph` node back onto the parent canvas, restoring its inner nodes,
/// inner wires, exposed parameter edits, and boundary connections.
pub fn ungroup_compound_node(
    nodes: &mut Vec<StudioNode>,
    edges: &mut Vec<GraphEdge>,
    compound_id: usize,
) -> Result<Vec<usize>, String> {
    let pos = nodes
        .iter()
        .position(|n| n.id == compound_id && n.kind == StudioNodeKind::CompoundSubgraph)
        .ok_or_else(|| format!("CompoundSubgraph node #{compound_id} not found"))?;
    let compound = nodes.remove(pos);
    let mut sg = compound
        .subgraph
        .ok_or_else(|| format!("CompoundSubgraph #{compound_id} is missing subgraph payload"))?;

    // Sync any edits made on outer exposed params back onto inner nodes.
    for (outer_key, inner_nid, inner_key) in &sg.exposed_params {
        if let Some(outer_param) = compound.params.iter().find(|p| p.key == *outer_key) {
            if let Some(inner_node) = sg.inner_nodes.iter_mut().find(|n| n.id == *inner_nid) {
                if let Some(inner_param) =
                    inner_node.params.iter_mut().find(|p| p.key == *inner_key)
                {
                    inner_param.value = outer_param.value.clone();
                }
            }
        }
    }

    // Reassign inner node IDs if any collide with existing outer nodes.
    let existing_ids: HashSet<usize> = nodes.iter().map(|n| n.id).collect();
    let mut next_id = nodes
        .iter()
        .map(|n| n.id)
        .chain(sg.inner_nodes.iter().map(|n| n.id))
        .max()
        .unwrap_or(0)
        + 1;
    let mut id_remap: HashMap<usize, usize> = HashMap::new();
    for inner in &mut sg.inner_nodes {
        let old_id = inner.id;
        let new_id = if existing_ids.contains(&old_id) {
            let assigned = next_id;
            next_id += 1;
            assigned
        } else {
            old_id
        };
        inner.id = new_id;
        id_remap.insert(old_id, new_id);
    }
    let remap = |old: usize| -> usize { id_remap.get(&old).copied().unwrap_or(old) };

    let mut restored_edges: Vec<GraphEdge> = Vec::new();
    for edge in edges.drain(..) {
        if edge.to_node == compound_id {
            if let Some(map) = sg
                .input_mappings
                .iter()
                .find(|m| m.outer_slot == edge.to_input)
            {
                restored_edges.push(GraphEdge {
                    from_node: edge.from_node,
                    from_output: edge.from_output,
                    to_node: remap(map.inner_node_id),
                    to_input: map.inner_port_idx,
                    port_type: edge.port_type,
                });
            }
        } else if edge.from_node == compound_id {
            if let Some(map) = sg
                .output_mappings
                .iter()
                .find(|m| m.outer_slot == edge.from_output)
            {
                restored_edges.push(GraphEdge {
                    from_node: remap(map.inner_node_id),
                    from_output: map.inner_port_idx,
                    to_node: edge.to_node,
                    to_input: edge.to_input,
                    port_type: edge.port_type,
                });
            }
        } else {
            restored_edges.push(edge);
        }
    }
    for mut ie in sg.inner_edges {
        ie.from_node = remap(ie.from_node);
        ie.to_node = remap(ie.to_node);
        restored_edges.push(ie);
    }

    let restored_ids: Vec<usize> = sg.inner_nodes.iter().map(|n| n.id).collect();
    nodes.extend(sg.inner_nodes);
    *edges = restored_edges;
    Ok(restored_ids)
}

pub type FlattenedImageGraph = (Vec<StudioNode>, Vec<GraphEdge>, Vec<usize>);

/// Pre-execution DAG flattening pass that recursively expands nested `CompoundSubgraph` nodes into
/// primitive execution nodes while validating boundary wire types and propagating exposed params.
pub fn flatten_compound_subgraphs(
    nodes: &[StudioNode],
    edges: &[GraphEdge],
    bypassed: &[usize],
) -> Result<FlattenedImageGraph, String> {
    if !nodes
        .iter()
        .any(|n| n.kind == StudioNodeKind::CompoundSubgraph)
    {
        return Ok((nodes.to_vec(), edges.to_vec(), bypassed.to_vec()));
    }

    let mut cur_nodes = nodes.to_vec();
    let mut cur_edges = edges.to_vec();
    let mut cur_bypassed = bypassed.to_vec();

    // Each outer iteration expands all `CompoundSubgraph` nodes currently present at this depth
    // level, so flat graphs with many sibling subgraphs succeed while true nesting > 8 is rejected.
    for depth in 0..=8 {
        if !cur_nodes
            .iter()
            .any(|n| n.kind == StudioNodeKind::CompoundSubgraph)
        {
            return Ok((cur_nodes, cur_edges, cur_bypassed));
        }
        if depth == 8 {
            return Err("CompoundSubgraph nesting exceeded maximum depth (8)".into());
        }
        let level_ids: Vec<usize> = cur_nodes
            .iter()
            .filter(|n| n.kind == StudioNodeKind::CompoundSubgraph)
            .map(|n| n.id)
            .collect();
        for target_id in level_ids {
            let Some(compound_idx) = cur_nodes.iter().position(|n| n.id == target_id) else {
                continue;
            };
        let compound = cur_nodes.remove(compound_idx);
        let compound_id = compound.id;
        let compound_mode = {
            let bset: HashSet<usize> = cur_bypassed.iter().copied().collect();
            effective_exec_mode(&compound, &bset)
        };
        let mut sg = compound.subgraph.ok_or_else(|| {
            format!(
                "CompoundSubgraph '{}' (#{compound_id}) has no inner subgraph definition",
                compound.title
            )
        })?;

        // Validate boundary mappings before expanding.
        for m in &sg.input_mappings {
            let inner = sg
                .inner_nodes
                .iter()
                .find(|n| n.id == m.inner_node_id)
                .ok_or_else(|| {
                    format!(
                        "CompoundSubgraph '{}' input '{}' targets missing inner node #{}",
                        compound.title, m.name, m.inner_node_id
                    )
                })?;
            let in_port = inner.inputs.get(m.inner_port_idx).ok_or_else(|| {
                format!(
                    "CompoundSubgraph '{}' input '{}' targets missing inner port #{}",
                    compound.title, m.name, m.inner_port_idx
                )
            })?;
            if !m.port_type.is_compatible_with(in_port.port_type) {
                return Err(format!(
                    "CompoundSubgraph '{}' boundary input '{}' type mismatch: {:?} vs {:?}",
                    compound.title, m.name, m.port_type, in_port.port_type
                ));
            }
        }
        for m in &sg.output_mappings {
            let inner = sg
                .inner_nodes
                .iter()
                .find(|n| n.id == m.inner_node_id)
                .ok_or_else(|| {
                    format!(
                        "CompoundSubgraph '{}' output '{}' references missing inner node #{}",
                        compound.title, m.name, m.inner_node_id
                    )
                })?;
            let out_port = inner.outputs.get(m.inner_port_idx).ok_or_else(|| {
                format!(
                    "CompoundSubgraph '{}' output '{}' references missing inner port #{}",
                    compound.title, m.name, m.inner_port_idx
                )
            })?;
            if !out_port.port_type.is_compatible_with(m.port_type) {
                return Err(format!(
                    "CompoundSubgraph '{}' boundary output '{}' type mismatch: {:?} vs {:?}",
                    compound.title, m.name, out_port.port_type, m.port_type
                ));
            }
        }

        // Propagate outer exposed param values and outer Bypass/Mute mode to inner nodes.
        for (outer_key, inner_nid, inner_key) in &sg.exposed_params {
            if let Some(outer_param) = compound.params.iter().find(|p| p.key == *outer_key) {
                if let Some(inner_node) = sg.inner_nodes.iter_mut().find(|n| n.id == *inner_nid) {
                    if let Some(inner_param) =
                        inner_node.params.iter_mut().find(|p| p.key == *inner_key)
                    {
                        inner_param.value = outer_param.value.clone();
                    }
                }
            }
        }

        let mut next_id = cur_nodes
            .iter()
            .map(|n| n.id)
            .chain(sg.inner_nodes.iter().map(|n| n.id))
            .max()
            .unwrap_or(0)
            + 1;
        let existing_ids: HashSet<usize> = cur_nodes.iter().map(|n| n.id).collect();
        let mut id_remap: HashMap<usize, usize> = HashMap::new();
        for inner in &mut sg.inner_nodes {
            let old_id = inner.id;
            let new_id = if existing_ids.contains(&old_id) || old_id == compound_id {
                let assigned = next_id;
                next_id += 1;
                assigned
            } else {
                old_id
            };
            inner.id = new_id;
            if compound_mode != NodeExecMode::Active {
                inner.exec_mode = compound_mode;
            }
            if inner.target_device.trim().is_empty() && !compound.target_device.trim().is_empty() {
                inner.target_device = compound.target_device.clone();
            }
            id_remap.insert(old_id, new_id);
        }
        let remap = |old: usize| -> usize { id_remap.get(&old).copied().unwrap_or(old) };

        let mut next_edges: Vec<GraphEdge> = Vec::new();
        for edge in cur_edges.drain(..) {
            if edge.to_node == compound_id {
                if let Some(map) = sg
                    .input_mappings
                    .iter()
                    .find(|m| m.outer_slot == edge.to_input)
                {
                    next_edges.push(GraphEdge {
                        from_node: edge.from_node,
                        from_output: edge.from_output,
                        to_node: remap(map.inner_node_id),
                        to_input: map.inner_port_idx,
                        port_type: edge.port_type,
                    });
                }
            } else if edge.from_node == compound_id {
                if let Some(map) = sg
                    .output_mappings
                    .iter()
                    .find(|m| m.outer_slot == edge.from_output)
                {
                    next_edges.push(GraphEdge {
                        from_node: remap(map.inner_node_id),
                        from_output: map.inner_port_idx,
                        to_node: edge.to_node,
                        to_input: edge.to_input,
                        port_type: edge.port_type,
                    });
                }
            } else {
                next_edges.push(edge);
            }
        }
        for mut ie in sg.inner_edges {
            ie.from_node = remap(ie.from_node);
            ie.to_node = remap(ie.to_node);
            next_edges.push(ie);
        }

        cur_bypassed.retain(|&id| id != compound_id);
        cur_nodes.extend(sg.inner_nodes);
        cur_edges = next_edges;
        }
    }

    Ok((cur_nodes, cur_edges, cur_bypassed))
}

/// Default declarative parameters for each `StudioNodeKind`.
pub fn default_params_for_kind(kind: StudioNodeKind) -> Vec<ParamSpec> {
    match kind {
        StudioNodeKind::KSampler => vec![
            ParamSpec::int("steps", "Steps", 20, 1, 150, 1),
            ParamSpec::float("cfg_scale", "CFG Scale", 7.0, 1.0, 20.0, 0.5),
            ParamSpec::float("denoise", "Denoise", 1.0, 0.0, 1.0, 0.05),
            ParamSpec::int("seed", "Seed", 42, 0, i64::MAX, 1),
            ParamSpec::choice(
                "sampler",
                "Sampler",
                "dpmpp_2m",
                &[
                    "dpmpp_2m",
                    "dpmpp_2m_sde",
                    "dpmpp_sde",
                    "euler",
                    "euler_ancestral",
                    "heun",
                    "lcm",
                    "unipc",
                    "ddim",
                    "flow_match_euler",
                ],
            ),
            ParamSpec::choice(
                "scheduler",
                "Scheduler",
                "karras",
                &[
                    "karras",
                    "exponential",
                    "beta",
                    "sgm_uniform",
                    "normal",
                    "trailing",
                    "linspace",
                    "shifted",
                ],
            ),
        ],
        StudioNodeKind::EmptyLatentImage => vec![
            ParamSpec::int("width", "Width", 512, 256, 2048, 64),
            ParamSpec::int("height", "Height", 512, 256, 2048, 64),
        ],
        StudioNodeKind::LoraPatcher => {
            vec![ParamSpec::float(
                "lora_scale",
                "LoRA Weight",
                0.85,
                -2.0,
                2.0,
                0.05,
            )]
        }
        StudioNodeKind::ZigmaLlmExpander => {
            vec![ParamSpec::float(
                "temperature",
                "Temperature",
                0.70,
                0.0,
                2.0,
                0.05,
            )]
        }
        StudioNodeKind::ClipTextEncodePos => vec![ParamSpec::text("prompt", "Positive Prompt", "")],
        StudioNodeKind::ClipTextEncodeNeg => {
            vec![ParamSpec::text("negative_prompt", "Negative Prompt", "")]
        }
        StudioNodeKind::MotionModuleLoader => {
            vec![ParamSpec::float(
                "motion_scale",
                "Motion Scale",
                1.05,
                0.1,
                2.5,
                0.05,
            )]
        }
        StudioNodeKind::VideoCombineSave => vec![
            ParamSpec::int("num_frames", "Frames", 16, 2, 65, 1),
            ParamSpec::int("fps", "FPS", 12, 1, 60, 1),
        ],
        StudioNodeKind::FloatConstant => {
            vec![ParamSpec::float(
                "value",
                "Float Value",
                7.0,
                -10_000.0,
                10_000.0,
                0.1,
            )]
        }
        StudioNodeKind::IntConstant => {
            vec![ParamSpec::int(
                "value",
                "Int Value",
                24,
                -1_000_000,
                1_000_000,
                1,
            )]
        }
        StudioNodeKind::MathExpression => vec![
            ParamSpec::text("expr", "Expression", "a + b"),
            ParamSpec::float("a", "Default a", 1.0, -10_000.0, 10_000.0, 0.1),
            ParamSpec::float("b", "Default b", 0.0, -10_000.0, 10_000.0, 0.1),
        ],
        StudioNodeKind::CurveMapper => vec![
            ParamSpec::float("x", "Input x", 0.5, -10_000.0, 10_000.0, 0.05),
            ParamSpec::float("in_min", "In Min", 0.0, -10_000.0, 10_000.0, 0.1),
            ParamSpec::float("in_max", "In Max", 1.0, -10_000.0, 10_000.0, 0.1),
            ParamSpec::float("out_min", "Out Min", 1.0, -10_000.0, 10_000.0, 0.1),
            ParamSpec::float("out_max", "Out Max", 10.0, -10_000.0, 10_000.0, 0.1),
            ParamSpec::choice(
                "curve",
                "Curve",
                "ease_in_out",
                &["linear", "ease_in", "ease_out", "ease_in_out", "gamma"],
            ),
            ParamSpec::float("gamma", "Gamma", 1.0, 0.05, 10.0, 0.05),
        ],
        StudioNodeKind::XyParamSweep => vec![
            ParamSpec::text("x_values", "X Values", "5.0, 7.0, 9.0"),
            ParamSpec::text("y_values", "Y Values", "16, 24"),
            ParamSpec::text("x_label", "X Label", "CFG"),
            ParamSpec::text("y_label", "Y Label", "Steps"),
        ],
        StudioNodeKind::CustomWgsl => {
            let presets = zigma_core::compute::cubecl::wgsl::studio_wgsl_presets();
            let first = presets.first();
            let src = first.map(|p| p.source).unwrap_or("");
            let defs = first.map(|p| p.default_uniforms).unwrap_or([0.0; 8]);
            vec![
                ParamSpec::choice(
                    "preset",
                    "Shader Preset",
                    "film_grain_halation",
                    &[
                        "film_grain_halation",
                        "levels_rgb_curves",
                        "frequency_sharpen",
                        "chromatic_aberration_vignette",
                        "latent_noise_inject",
                        "custom",
                    ],
                ),
                ParamSpec::float("u0", "Uniform u0", f64::from(defs[0]), -100.0, 100.0, 0.01),
                ParamSpec::float("u1", "Uniform u1", f64::from(defs[1]), -100.0, 100.0, 0.01),
                ParamSpec::float("u2", "Uniform u2", f64::from(defs[2]), -100.0, 100.0, 0.01),
                ParamSpec::float("u3", "Uniform u3", f64::from(defs[3]), -100.0, 100.0, 0.01),
                ParamSpec::int("seed", "Shader Seed", 42, 0, i64::from(u32::MAX), 1),
                ParamSpec {
                    key: "wgsl_source".into(),
                    label: "WGSL Code".into(),
                    value: ParamValue::CodeWgsl(src.into()),
                    constraint: ParamConstraint::default(),
                    promoted_to_input: false,
                    exposed_on_parent: false,
                },
            ]
        }
        StudioNodeKind::LtxDitLoader => vec![
            ParamSpec::text("ltx_model_path", "LTX DiT Path", ""),
            ParamSpec::text("ltx_vae_path", "LTX 3D VAE Path", ""),
        ],
        StudioNodeKind::LtxI2vSampler => vec![
            ParamSpec::int("num_frames", "LTX Frames", 17, 9, 65, 8),
            ParamSpec::float("stg_scale", "STG Scale", 1.0, 0.0, 4.0, 0.1),
            ParamSpec::int("steps", "LTX Steps", 20, 4, 60, 1),
        ],
        StudioNodeKind::LtxVaeDecode => vec![ParamSpec::int("fps", "LTX FPS", 24, 8, 60, 1)],
        StudioNodeKind::StageToLoraDataset => vec![
            ParamSpec::text("dataset_dir", "LoRA Dataset Dir", "data/staged_lora"),
            ParamSpec::text("caption_prefix", "Caption Prefix", ""),
            ParamSpec {
                key: "hot_reload_lora".into(),
                label: "Hot-Reload Trained LoRA".into(),
                value: ParamValue::Bool(true),
                constraint: ParamConstraint::default(),
                promoted_to_input: false,
                exposed_on_parent: true,
            },
        ],
        StudioNodeKind::McpToolNode => vec![
            ParamSpec::text("mcp_tool_name", "MCP Tool Name", "prompt_enhancer"),
            ParamSpec::text("arguments_json", "Arguments JSON", "{}"),
            ParamSpec::int("max_tokens", "Token Budget", 2000, 100, 50_000, 100),
            ParamSpec::int("timeout_ms", "Timeout (ms)", 5000, 100, 60_000, 250),
            ParamSpec {
                key: "redact_pii".into(),
                label: "Redact Outbound PII".into(),
                value: ParamValue::Bool(true),
                constraint: ParamConstraint::default(),
                promoted_to_input: false,
                exposed_on_parent: true,
            },
        ],
        StudioNodeKind::CheckpointLoader
        | StudioNodeKind::LoadI2vImage
        | StudioNodeKind::VaeDecode
        | StudioNodeKind::SavePreviewImage
        | StudioNodeKind::CompoundSubgraph => Vec::new(),
    }
}

/// Ensures a node has its schema-defined default `ParamSpec`s without overwriting customized values.
pub fn ensure_default_params(node: &mut StudioNode) {
    let defaults = default_params_for_kind(node.kind);
    for spec in defaults {
        if !node.params.iter().any(|p| p.key == spec.key) {
            node.params.push(spec);
        }
    }
    sync_promoted_ports_on_node(node);
}

/// Computes minimum vertical height for a node so ports and an optional 128px inline thumbnail never clip.
pub fn min_node_height_for_layout(node: &StudioNode) -> f32 {
    let port_rows = node.inputs.len().max(node.outputs.len());
    let ports_h = 44.0 + (port_rows as f32 * 20.0) + 20.0;
    let thumb_h = if node.show_thumbnail && node.kind.supports_inline_thumbnail() {
        136.0
    } else {
        0.0
    };
    (ports_h + thumb_h).max(84.0)
}

/// Synchronizes promoted `ParamSpec` entries to left-side input `GraphPort`s on a single node.
pub fn sync_promoted_ports_on_node(node: &mut StudioNode) {
    for param in &node.params {
        if param.promoted_to_input
            && !node
                .inputs
                .iter()
                .any(|p| p.param_key.as_deref() == Some(param.key.as_str()))
        {
            node.inputs.push(GraphPort::promoted_param(
                &param.key,
                param.value.socket_type(),
            ));
        }
    }
    node.size[1] = node.size[1].max(min_node_height_for_layout(node));
}

/// Toggles widget-to-pin promotion for `param_key` on `node_id`, dynamically adding or removing
/// the left-side input socket and safely re-indexing downstream edge input slots.
pub fn set_param_promoted(
    nodes: &mut [StudioNode],
    edges: &mut Vec<GraphEdge>,
    node_id: usize,
    param_key: &str,
    promoted: bool,
) -> Result<bool, String> {
    let node = nodes
        .iter_mut()
        .find(|n| n.id == node_id)
        .ok_or_else(|| format!("Node #{node_id} not found"))?;
    ensure_default_params(node);

    let param = node
        .params
        .iter_mut()
        .find(|p| p.key == param_key)
        .ok_or_else(|| {
            format!(
                "Parameter '{param_key}' does not exist on node '{}' (#{node_id})",
                node.title
            )
        })?;
    let socket_type = param.value.socket_type();
    if param.promoted_to_input == promoted {
        sync_promoted_ports_on_node(node);
        return Ok(false);
    }
    param.promoted_to_input = promoted;

    if promoted {
        if !node
            .inputs
            .iter()
            .any(|p| p.param_key.as_deref() == Some(param_key))
        {
            node.inputs
                .push(GraphPort::promoted_param(param_key, socket_type));
        }
        node.size[1] = node.size[1].max(min_node_height_for_layout(node));
    } else if let Some(rm_idx) = node
        .inputs
        .iter()
        .position(|p| p.param_key.as_deref() == Some(param_key))
    {
        node.inputs.remove(rm_idx);
        edges.retain(|e| !(e.to_node == node_id && e.to_input == rm_idx));
        for e in edges.iter_mut() {
            if e.to_node == node_id && e.to_input > rm_idx {
                e.to_input -= 1;
            }
        }
    }
    Ok(true)
}

/// Validates a candidate wire between two node ports (type compatibility + acyclicity).
pub fn validate_edge_connection(
    nodes: &[StudioNode],
    edges: &[GraphEdge],
    from_node: usize,
    from_output: usize,
    to_node: usize,
    to_input: usize,
) -> Result<PortType, String> {
    if from_node == to_node {
        return Err("Cannot connect a node to itself".into());
    }
    let src = nodes
        .iter()
        .find(|n| n.id == from_node)
        .ok_or_else(|| format!("Source node #{from_node} not found"))?;
    let dst = nodes
        .iter()
        .find(|n| n.id == to_node)
        .ok_or_else(|| format!("Target node #{to_node} not found"))?;
    let out_port = src
        .outputs
        .get(from_output)
        .ok_or_else(|| format!("Source node '{}' has no output #{from_output}", src.title))?;
    let in_port = dst
        .inputs
        .get(to_input)
        .ok_or_else(|| format!("Target node '{}' has no input #{to_input}", dst.title))?;

    if !out_port.port_type.is_compatible_with(in_port.port_type) {
        return Err(format!(
            "Incompatible socket types: {:?} ('{}') cannot connect to {:?} ('{}')",
            out_port.port_type, out_port.name, in_port.port_type, in_port.name
        ));
    }

    // Cycle check: ensure `from_node` is not reachable from `to_node`.
    let mut stack = vec![to_node];
    let mut visited = HashSet::new();
    while let Some(cur) = stack.pop() {
        if cur == from_node {
            return Err("Connection would create a cycle in the image graph".into());
        }
        if visited.insert(cur) {
            for e in edges {
                if e.from_node == cur {
                    stack.push(e.to_node);
                }
            }
        }
    }

    Ok(out_port.port_type)
}

/// Resolved scalar / text parameter overrides for one execution run (or one XY sweep grid cell).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ResolvedParamOverride {
    pub label: Option<String>,
    pub steps: Option<usize>,
    pub cfg_scale: Option<f32>,
    pub denoise: Option<f32>,
    pub seed: Option<u64>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub lora_scale: Option<f32>,
    pub temperature: Option<f32>,
    pub motion_scale: Option<f32>,
    pub num_frames: Option<u32>,
    pub fps: Option<u32>,
    pub sampler: Option<String>,
    pub scheduler: Option<String>,
    pub prompt: Option<String>,
    pub negative_prompt: Option<String>,
}

/// Live execution lifecycle state of an Image Studio node streamed over the UI bridge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum NodeLifecycleState {
    #[default]
    Idle,
    Queued,
    Running,
    Cached,
    Bypassed,
    Muted,
    Error,
}

impl NodeLifecycleState {
    pub fn badge_label(self) -> &'static str {
        match self {
            NodeLifecycleState::Idle => "",
            NodeLifecycleState::Queued => "QUEUED",
            NodeLifecycleState::Running => "RUN",
            NodeLifecycleState::Cached => "CACHED",
            NodeLifecycleState::Bypassed => "BYPASS",
            NodeLifecycleState::Muted => "MUTE",
            NodeLifecycleState::Error => "ERR",
        }
    }
}

/// Global workflow parameters factored into deterministic per-node dirty hashes.
#[derive(Debug, Clone, Default)]
pub struct GraphDigestContext {
    pub schema_version: u32,
    pub workflow_mode: String,
    pub model_path: String,
    pub lora_path: String,
    pub lora_scale: String,
    pub extra_loras: Vec<(String, String)>,
    pub llm_checkpoint: String,
    pub prompt: String,
    pub negative_prompt: String,
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    pub cfg_scale: f32,
    pub denoise: f32,
    pub temperature: f32,
    pub sampler: String,
    pub scheduler: String,
    pub seed: u64,
    pub num_frames: u32,
    pub fps: u32,
    pub motion_module_path: String,
    pub motion_scale: f32,
    pub camera_motion: String,
    pub init_image_path: String,
    pub control_image_path: String,
    pub control_mode: String,
    pub control_strength: f32,
    pub inpaint_mask_hash: String,
}

fn compute_single_node_digest(
    node_id: usize,
    nodes: &[StudioNode],
    edges: &[GraphEdge],
    bypassed: &HashSet<usize>,
    ctx: &GraphDigestContext,
    memo: &mut HashMap<usize, String>,
    visiting: &mut HashSet<usize>,
) -> String {
    if let Some(existing) = memo.get(&node_id) {
        return existing.clone();
    }
    if !visiting.insert(node_id) {
        return format!("cycle:{node_id}");
    }
    let Some(node) = nodes.iter().find(|n| n.id == node_id) else {
        visiting.remove(&node_id);
        return format!("missing:{node_id}");
    };

    let mut hasher = Sha256::new();
    hasher.update(format!(
        "v{}|{:?}|{:?}|{}|",
        ctx.schema_version,
        node.kind,
        effective_exec_mode(node, bypassed),
        node.target_device.trim()
    ));

    // Include node-local declarative ParamSpec values.
    for param in &node.params {
        if let Ok(json) = serde_json::to_string(&param.value) {
            hasher.update(format!("p:{}={};", param.key, json));
        }
    }

    // Include upstream edge digests sorted by input slot for determinism.
    let mut incoming: Vec<&GraphEdge> = edges.iter().filter(|e| e.to_node == node_id).collect();
    incoming.sort_by_key(|e| (e.to_input, e.from_node, e.from_output));
    for edge in incoming {
        let up_hash =
            compute_single_node_digest(edge.from_node, nodes, edges, bypassed, ctx, memo, visiting);
        hasher.update(format!(
            "in:{}:{}:{};",
            edge.to_input, edge.from_output, up_hash
        ));
    }

    // Include stage-specific global workflow inputs so downstream edits never invalidate upstream stages.
    match node.kind {
        StudioNodeKind::CheckpointLoader => {
            hasher.update(format!(
                "ckpt:{}|mode:{}",
                ctx.model_path.trim(),
                ctx.workflow_mode
            ));
        }
        StudioNodeKind::LoraPatcher => {
            hasher.update(format!(
                "lora:{}|scale:{}|extra:{:?}",
                ctx.lora_path.trim(),
                ctx.lora_scale.trim(),
                ctx.extra_loras
            ));
        }
        StudioNodeKind::ZigmaLlmExpander => {
            hasher.update(format!(
                "llm:{}|model:{}|temp:{:.3}|prompt:{}",
                ctx.llm_checkpoint.trim(),
                ctx.model_path.trim(),
                ctx.temperature,
                ctx.prompt
            ));
        }
        StudioNodeKind::ClipTextEncodePos => {
            hasher.update(format!("pos:{}", ctx.prompt));
        }
        StudioNodeKind::ClipTextEncodeNeg => {
            hasher.update(format!("neg:{}", ctx.negative_prompt));
        }
        StudioNodeKind::EmptyLatentImage => {
            hasher.update(format!(
                "latent:{}x{}x{}|init:{}",
                ctx.width,
                ctx.height,
                ctx.num_frames,
                ctx.init_image_path.trim()
            ));
        }
        StudioNodeKind::LoadI2vImage => {
            hasher.update(format!(
                "i2v:{}|{}x{}x{}",
                ctx.init_image_path.trim(),
                ctx.width,
                ctx.height,
                ctx.num_frames
            ));
        }
        StudioNodeKind::MotionModuleLoader => {
            hasher.update(format!(
                "mm:{}|scale:{:.3}",
                ctx.motion_module_path.trim(),
                ctx.motion_scale
            ));
        }
        StudioNodeKind::KSampler => {
            hasher.update(format!(
                "ks:steps={}|cfg={:.3}|den={:.3}|samp={}|sched={}|seed={}|init={}|ctrl={}:{}:{:.3}|mask={}",
                ctx.steps,
                ctx.cfg_scale,
                ctx.denoise,
                ctx.sampler,
                ctx.scheduler,
                ctx.seed,
                ctx.init_image_path.trim(),
                ctx.control_image_path.trim(),
                ctx.control_mode,
                ctx.control_strength,
                ctx.inpaint_mask_hash
            ));
        }
        StudioNodeKind::VaeDecode => {
            hasher.update(format!("vae:{}x{}", ctx.width, ctx.height));
        }
        StudioNodeKind::SavePreviewImage => {
            hasher.update(format!(
                "save:mode={:?}",
                effective_exec_mode(node, bypassed)
            ));
        }
        StudioNodeKind::VideoCombineSave => {
            hasher.update(format!(
                "vidsave:fps={}|cam={}|frames={}",
                ctx.fps, ctx.camera_motion, ctx.num_frames
            ));
        }
        StudioNodeKind::FloatConstant
        | StudioNodeKind::IntConstant
        | StudioNodeKind::MathExpression
        | StudioNodeKind::CurveMapper
        | StudioNodeKind::XyParamSweep
        | StudioNodeKind::CustomWgsl
        | StudioNodeKind::StageToLoraDataset
        | StudioNodeKind::McpToolNode => {}
        StudioNodeKind::LtxDitLoader
        | StudioNodeKind::LtxI2vSampler
        | StudioNodeKind::LtxVaeDecode => {
            hasher.update(format!(
                "ltx:{}x{}x{}|fps={}|seed={}",
                ctx.width, ctx.height, ctx.num_frames, ctx.fps, ctx.seed
            ));
        }
        StudioNodeKind::CompoundSubgraph => {
            if let Some(ref sg) = node.subgraph {
                hasher.update(format!("sg:{}|v{}|", sg.subgraph_id, sg.schema_version));
                let inner_digests =
                    compute_graph_node_digests(&sg.inner_nodes, &sg.inner_edges, &[], ctx);
                let mut pairs: Vec<(usize, String)> = inner_digests.into_iter().collect();
                pairs.sort_by_key(|(id, _)| *id);
                for (id, h) in pairs {
                    hasher.update(format!("in_sg:{id}={h};"));
                }
            }
        }
    }

    let digest = hasher.finalize();
    let mut hex = String::with_capacity(16);
    for byte in digest.iter().take(8) {
        hex.push_str(&format!("{byte:02x}"));
    }
    visiting.remove(&node_id);
    memo.insert(node_id, hex.clone());
    hex
}

/// Computes deterministic per-node dirty hashes across the Image Studio DAG.
/// Editing a downstream node invalidates only that node and its downstream dependents.
pub fn compute_graph_node_digests(
    nodes: &[StudioNode],
    edges: &[GraphEdge],
    bypassed: &[usize],
    ctx: &GraphDigestContext,
) -> HashMap<usize, String> {
    // Flatten `CompoundSubgraph`s first (matching `compile_image_graph`) so returned
    // digest keys align with the flattened node IDs in `CompiledImageGraph`.
    let flattened = if nodes
        .iter()
        .any(|n| n.kind == StudioNodeKind::CompoundSubgraph)
    {
        flatten_compound_subgraphs(nodes, edges, bypassed).ok()
    } else {
        None
    };
    let (eff_nodes, eff_edges, eff_bypassed): (&[StudioNode], &[GraphEdge], &[usize]) =
        match flattened.as_ref() {
            Some((fnodes, fedges, fbypassed)) => (fnodes, fedges, fbypassed),
            None => (nodes, edges, bypassed),
        };
    let bypassed_set: HashSet<usize> = eff_bypassed.iter().copied().collect();
    let mut memo = HashMap::with_capacity(eff_nodes.len());
    for node in eff_nodes {
        let mut visiting = HashSet::new();
        compute_single_node_digest(
            node.id,
            eff_nodes,
            eff_edges,
            &bypassed_set,
            ctx,
            &mut memo,
            &mut visiting,
        );
    }
    memo
}

/// Per-node and aggregate VRAM estimation backed by `zigma_core::compute::auto_fit` and `buffer_accounting`.
#[derive(Debug, Clone, Default)]
pub struct GraphVramPlan {
    pub per_node_vram_mib: HashMap<usize, f64>,
    pub total_peak_vram_mib: f64,
    pub fits_local_vram: bool,
    pub warning: Option<String>,
}

/// Estimates per-node and peak VRAM requirements using `AutoFitEngine::plan_auto_fit` and `GpuDevice`.
pub fn estimate_graph_vram_plan(
    nodes: &[StudioNode],
    bypassed: &[usize],
    width: u32,
    height: u32,
    model_path: &str,
    local_vram_bytes: u64,
    host_ram_bytes: u64,
) -> GraphVramPlan {
    let bypassed_set: HashSet<usize> = bypassed.iter().copied().collect();
    let lower = model_path.to_ascii_lowercase();
    let is_flux = lower.contains("flux");
    let is_sdxl = lower.contains("sdxl") || lower.contains("xl") || lower.contains("lustify");
    let is_ltx = lower.contains("ltx");

    let mut pipeline = if is_flux {
        DiffusionPipelineSpec::flux_pipeline()
    } else if is_sdxl || is_ltx {
        DiffusionPipelineSpec::sdxl_pipeline()
    } else {
        // Lightweight SD 1.5 / custom checkpoint spec (~1.7 GiB UNet + 0.5 GiB CLIP + 0.32 GiB VAE)
        DiffusionPipelineSpec::new(
            "Stable-Diffusion-1.5",
            vec![
                PipelineComponent::new_diffusion(
                    "SD15-UNet-Denoiser",
                    16,
                    95 * 1024 * 1024,
                    180 * 1024 * 1024,
                    256 * 1024 * 1024,
                ),
                PipelineComponent::new_text_encoder(
                    "SD15-CLIP-L",
                    12,
                    36 * 1024 * 1024,
                    64 * 1024 * 1024,
                    128 * 1024 * 1024,
                ),
                PipelineComponent::new_vae("SD15-VAE", 320 * 1024 * 1024, 256 * 1024 * 1024),
            ],
        )
    };

    // Scale scratch buffers dynamically with spatial resolution relative to 512x512.
    let res_scale = ((width.max(256) as f64 * height.max(256) as f64) / (512.0 * 512.0)).max(0.5);
    for comp in &mut pipeline.components {
        comp.scratch_bytes = (comp.scratch_bytes as f64 * res_scale.sqrt()).round() as u64;
    }

    let eff_vram = local_vram_bytes.max(4 * 1024 * 1024 * 1024);
    let eff_ram = host_ram_bytes.max(8 * 1024 * 1024 * 1024);
    let devices = vec![GpuDevice::new(
        0,
        "Local Primary GPU",
        eff_vram,
        (eff_vram as f64 * 0.80) as u64,
    )];
    let host_ram = HostRamSpec::new(eff_ram, (eff_ram as f64 * 0.65) as u64);

    let (diff_mib, te_mib, vae_mib) = {
        let mut d = 0.0;
        let mut t = 0.0;
        let mut v = 0.0;
        for c in &pipeline.components {
            let mib = (c.total_bytes + c.scratch_bytes) as f64 / (1024.0 * 1024.0);
            match c.component_type {
                PipelineComponentType::Diffusion => d += mib,
                PipelineComponentType::TextEncoder => t += mib,
                PipelineComponentType::Vae => v += mib,
            }
        }
        (d, t, v)
    };

    let latent_mib = ((width as f64 / 8.0) * (height as f64 / 8.0) * 4.0 * 4.0) / (1024.0 * 1024.0);
    let mut per_node_vram_mib = HashMap::new();
    for node in nodes {
        if effective_exec_mode(node, &bypassed_set) != NodeExecMode::Active {
            per_node_vram_mib.insert(node.id, 0.0);
            continue;
        }
        let est = match node.kind {
            StudioNodeKind::CheckpointLoader => (diff_mib + te_mib + vae_mib) * 0.55,
            StudioNodeKind::LoraPatcher => 96.0,
            StudioNodeKind::ZigmaLlmExpander => 384.0,
            StudioNodeKind::ClipTextEncodePos | StudioNodeKind::ClipTextEncodeNeg => te_mib * 0.5,
            StudioNodeKind::EmptyLatentImage | StudioNodeKind::LoadI2vImage => latent_mib.max(8.0),
            StudioNodeKind::MotionModuleLoader => 1_650.0,
            StudioNodeKind::KSampler => diff_mib + latent_mib * 8.0,
            StudioNodeKind::VaeDecode => {
                vae_mib + (width as f64 * height as f64 * 16.0) / (1024.0 * 1024.0)
            }
            StudioNodeKind::SavePreviewImage
            | StudioNodeKind::VideoCombineSave
            | StudioNodeKind::CustomWgsl
            | StudioNodeKind::StageToLoraDataset => {
                (width as f64 * height as f64 * 16.0) / (1024.0 * 1024.0)
            }
            StudioNodeKind::LtxDitLoader | StudioNodeKind::LtxI2vSampler => diff_mib * 1.15,
            StudioNodeKind::LtxVaeDecode => vae_mib * 1.4,
            StudioNodeKind::FloatConstant
            | StudioNodeKind::IntConstant
            | StudioNodeKind::MathExpression
            | StudioNodeKind::CurveMapper
            | StudioNodeKind::XyParamSweep
            | StudioNodeKind::McpToolNode => 0.0,
            StudioNodeKind::CompoundSubgraph => {
                if let Some(ref sg) = node.subgraph {
                    estimate_graph_vram_plan(
                        &sg.inner_nodes,
                        &[],
                        width,
                        height,
                        model_path,
                        local_vram_bytes,
                        host_ram_bytes,
                    )
                    .per_node_vram_mib
                    .values()
                    .sum()
                } else {
                    0.0
                }
            }
        };
        per_node_vram_mib.insert(node.id, est);
    }

    let plan_result = AutoFitEngine::plan_auto_fit(&pipeline, &devices, &host_ram, None);
    let (fits_local_vram, warning) = match plan_result {
        Ok(plan) => {
            let fits =
                plan.disk_offload_allocation.is_none() && plan.diagnostic_warnings.is_empty();
            let warn = plan.diagnostic_warnings.first().cloned();
            (fits, warn)
        }
        Err(err) => (false, Some(format!("Auto-Fit VRAM check: {err}"))),
    };

    let total_peak_vram_mib = per_node_vram_mib
        .values()
        .copied()
        .fold(0.0_f64, f64::max)
        .max(diff_mib);

    GraphVramPlan {
        per_node_vram_mib,
        total_peak_vram_mib,
        fits_local_vram,
        warning,
    }
}

/// Validated custom WGSL compute shader stage compiled into `CompiledImageGraph`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CompiledWgslNode {
    pub node_id: usize,
    pub title: String,
    pub source: String,
    pub uniforms: [f32; 8],
    pub seed: u32,
}

impl Default for CompiledWgslNode {
    fn default() -> Self {
        Self {
            node_id: 0,
            title: String::new(),
            source: String::new(),
            uniforms: [0.0; 8],
            seed: 42,
        }
    }
}

/// Compiled Stage-to-LoRA Dataset sink metadata for closed-loop dataset curation.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CompiledStageLoraSink {
    pub node_id: usize,
    pub dataset_dir: String,
    pub caption_prefix: String,
    pub hot_reload_lora: bool,
}

/// Compiled native LTX Image-to-Video chain (supporting direct SD hero-frame handoff without disk I/O).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CompiledLtxChain {
    pub dit_loader_id: Option<usize>,
    pub sampler_id: usize,
    pub vae_decode_id: usize,
    pub hero_handoff_from_sd: bool,
    pub num_frames: u32,
    pub fps: u32,
    pub stg_scale: f64,
    pub steps: usize,
}

impl Default for CompiledLtxChain {
    fn default() -> Self {
        Self {
            dit_loader_id: None,
            sampler_id: 0,
            vae_decode_id: 0,
            hero_handoff_from_sd: false,
            num_frames: 17,
            fps: 24,
            stg_scale: 1.0,
            steps: 20,
        }
    }
}

/// Compiled governed MCP tool node metadata.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CompiledMcpNode {
    pub node_id: usize,
    pub title: String,
    pub tool_name: String,
    pub max_tokens: u64,
    pub timeout_ms: u64,
    pub redact_pii: bool,
}

/// Deterministic execution plan compiled from the Image Studio node/edge DAG.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompiledImageGraph {
    pub checkpoint_node_id: Option<usize>,
    pub lora_node_id: Option<usize>,
    #[serde(default)]
    pub lora_node_ids: Vec<usize>,
    pub motion_module_node_id: Option<usize>,
    pub llm_expander_node_id: Option<usize>,
    pub clip_pos_node_id: Option<usize>,
    pub clip_neg_node_id: Option<usize>,
    pub latent_node_id: usize,
    pub i2v_anchor_mode: bool,
    pub sampler_node_id: usize,
    pub vae_node_id: usize,
    pub output_node_id: usize,
    pub export_2d_camera_motion: bool,
    pub save_to_disk: bool,
    pub execution_order: Vec<usize>,
    #[serde(default)]
    pub bypassed_node_ids: Vec<usize>,
    #[serde(default)]
    pub muted_node_ids: Vec<usize>,
    #[serde(default)]
    pub resolved_runs: Vec<ResolvedParamOverride>,
    #[serde(default)]
    pub device_overrides: Vec<(usize, String)>,
    #[serde(default)]
    pub custom_wgsl_nodes: Vec<CompiledWgslNode>,
    #[serde(default)]
    pub stage_lora_sink: Option<CompiledStageLoraSink>,
    #[serde(default)]
    pub ltx_chain: Option<CompiledLtxChain>,
    #[serde(default)]
    pub mcp_tool_nodes: Vec<CompiledMcpNode>,
}

/// Returns the effective execution mode for a node, combining `node.exec_mode` with legacy `bypassed` IDs.
pub fn effective_exec_mode(node: &StudioNode, bypassed: &HashSet<usize>) -> NodeExecMode {
    match node.exec_mode {
        NodeExecMode::Active if bypassed.contains(&node.id) => NodeExecMode::Bypass,
        other => other,
    }
}

/// Parses comma/semicolon-separated sweep numbers or range specs (`start..=end:steps` / `start..end:steps`).
pub fn parse_sweep_axis_values(raw: &str) -> Vec<f64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if let Some((range_part, count_part)) = trimmed.split_once(':') {
        let count = count_part.trim().parse::<usize>().unwrap_or(0);
        if (2..=16).contains(&count) {
            let (inclusive, parts) = if let Some((a, b)) = range_part.split_once("..=") {
                (true, Some((a, b)))
            } else if let Some((a, b)) = range_part.split_once("..") {
                (false, Some((a, b)))
            } else {
                (false, None)
            };
            if let Some((lo_s, hi_s)) = parts {
                if let (Ok(lo), Ok(hi)) = (lo_s.trim().parse::<f64>(), hi_s.trim().parse::<f64>()) {
                    if lo.is_finite() && hi.is_finite() {
                        let denom = if inclusive {
                            (count - 1) as f64
                        } else {
                            count as f64
                        };
                        return (0..count)
                            .map(|i| lo + (hi - lo) * (i as f64 / denom))
                            .collect();
                    }
                }
            }
        }
    }
    trimmed
        .split([',', ';', '\n'])
        .filter_map(|tok| tok.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .collect()
}

/// Evaluates a `CurveMapper` remapping from `[in_min, in_max]` onto `[out_min, out_max]`.
pub fn eval_curve_mapper(
    x: f64,
    in_min: f64,
    in_max: f64,
    out_min: f64,
    out_max: f64,
    curve: &str,
    gamma: f64,
) -> f64 {
    let span = in_max - in_min;
    let u = if span.abs() < 1e-12 {
        0.0
    } else {
        ((x - in_min) / span).clamp(0.0, 1.0)
    };
    let curved = match curve {
        "ease_in" => u * u,
        "ease_out" => 1.0 - (1.0 - u) * (1.0 - u),
        "ease_in_out" => u * u * (3.0 - 2.0 * u),
        "gamma" => u.powf(gamma.clamp(0.05, 20.0)),
        _ => u,
    };
    out_min + curved * (out_max - out_min)
}

#[derive(Debug, Clone, PartialEq)]
enum MathToken {
    Number(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Caret,
    LParen,
    RParen,
    Comma,
}

fn tokenize_math(expr: &str) -> Result<Vec<MathToken>, String> {
    let mut tokens = Vec::new();
    let bytes = expr.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let ch = bytes[i] as char;
        if ch.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        match ch {
            '+' => {
                tokens.push(MathToken::Plus);
                i += 1;
            }
            '-' => {
                tokens.push(MathToken::Minus);
                i += 1;
            }
            '*' => {
                tokens.push(MathToken::Star);
                i += 1;
            }
            '/' => {
                tokens.push(MathToken::Slash);
                i += 1;
            }
            '%' => {
                tokens.push(MathToken::Percent);
                i += 1;
            }
            '^' => {
                tokens.push(MathToken::Caret);
                i += 1;
            }
            '(' => {
                tokens.push(MathToken::LParen);
                i += 1;
            }
            ')' => {
                tokens.push(MathToken::RParen);
                i += 1;
            }
            ',' => {
                tokens.push(MathToken::Comma);
                i += 1;
            }
            c if c.is_ascii_digit() || c == '.' => {
                let start = i;
                while i < bytes.len() && ((bytes[i] as char).is_ascii_digit() || bytes[i] == b'.') {
                    i += 1;
                }
                let slice = &expr[start..i];
                let val = slice
                    .parse::<f64>()
                    .map_err(|_| format!("Invalid number '{slice}' in MathExpression"))?;
                tokens.push(MathToken::Number(val));
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                let start = i;
                while i < bytes.len()
                    && ((bytes[i] as char).is_ascii_alphanumeric() || bytes[i] == b'_')
                {
                    i += 1;
                }
                tokens.push(MathToken::Ident(expr[start..i].to_ascii_lowercase()));
            }
            other => {
                return Err(format!(
                    "Unexpected character '{other}' in MathExpression '{expr}'"
                ));
            }
        }
    }
    Ok(tokens)
}

struct MathParser<'a> {
    tokens: &'a [MathToken],
    pos: usize,
    a: f64,
    b: f64,
    t: f64,
}

impl<'a> MathParser<'a> {
    fn peek(&self) -> Option<&MathToken> {
        self.tokens.get(self.pos)
    }

    fn next(&mut self) -> Option<&MathToken> {
        let tok = self.tokens.get(self.pos);
        if tok.is_some() {
            self.pos += 1;
        }
        tok
    }

    fn parse_add_sub(&mut self, depth: usize) -> Result<f64, String> {
        if depth > 64 {
            return Err("MathExpression exceeded maximum nesting depth".into());
        }
        let mut lhs = self.parse_mul_div(depth + 1)?;
        while let Some(tok) = self.peek() {
            match tok {
                MathToken::Plus => {
                    self.next();
                    lhs += self.parse_mul_div(depth + 1)?;
                }
                MathToken::Minus => {
                    self.next();
                    lhs -= self.parse_mul_div(depth + 1)?;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_mul_div(&mut self, depth: usize) -> Result<f64, String> {
        let mut lhs = self.parse_power(depth + 1)?;
        while let Some(tok) = self.peek() {
            match tok {
                MathToken::Star => {
                    self.next();
                    lhs *= self.parse_power(depth + 1)?;
                }
                MathToken::Slash => {
                    self.next();
                    let rhs = self.parse_power(depth + 1)?;
                    if rhs.abs() < 1e-12 {
                        return Err("Division by zero in MathExpression".into());
                    }
                    lhs /= rhs;
                }
                MathToken::Percent => {
                    self.next();
                    let rhs = self.parse_power(depth + 1)?;
                    if rhs.abs() < 1e-12 {
                        return Err("Modulo by zero in MathExpression".into());
                    }
                    lhs %= rhs;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_power(&mut self, depth: usize) -> Result<f64, String> {
        if depth > 64 {
            return Err("MathExpression exceeded maximum nesting depth".into());
        }
        let base = self.parse_unary(depth + 1)?;
        if matches!(self.peek(), Some(MathToken::Caret)) {
            self.next();
            let exp = self.parse_power(depth + 1)?;
            Ok(base.powf(exp))
        } else {
            Ok(base)
        }
    }

    fn parse_unary(&mut self, depth: usize) -> Result<f64, String> {
        if depth > 64 {
            return Err("MathExpression exceeded maximum nesting depth".into());
        }
        match self.peek() {
            Some(MathToken::Plus) => {
                self.next();
                self.parse_unary(depth + 1)
            }
            Some(MathToken::Minus) => {
                self.next();
                Ok(-self.parse_unary(depth + 1)?)
            }
            _ => self.parse_primary(depth + 1),
        }
    }

    fn parse_primary(&mut self, depth: usize) -> Result<f64, String> {
        match self.next().cloned() {
            Some(MathToken::Number(v)) => Ok(v),
            Some(MathToken::LParen) => {
                let inner = self.parse_add_sub(depth + 1)?;
                if !matches!(self.next(), Some(MathToken::RParen)) {
                    return Err("Missing closing ')' in MathExpression".into());
                }
                Ok(inner)
            }
            Some(MathToken::Ident(name)) => {
                if matches!(self.peek(), Some(MathToken::LParen)) {
                    self.next();
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Some(MathToken::RParen)) {
                        loop {
                            args.push(self.parse_add_sub(depth + 1)?);
                            if matches!(self.peek(), Some(MathToken::Comma)) {
                                self.next();
                            } else {
                                break;
                            }
                        }
                    }
                    if !matches!(self.next(), Some(MathToken::RParen)) {
                        return Err(format!("Missing ')' after function '{name}'"));
                    }
                    eval_math_builtin(&name, &args)
                } else {
                    match name.as_str() {
                        "a" => Ok(self.a),
                        "b" => Ok(self.b),
                        "t" => Ok(self.t),
                        "pi" => Ok(std::f64::consts::PI),
                        "e" => Ok(std::f64::consts::E),
                        _ => Err(format!("Unknown variable '{name}' in MathExpression")),
                    }
                }
            }
            other => Err(format!("Unexpected token {other:?} in MathExpression")),
        }
    }
}

fn eval_math_builtin(name: &str, args: &[f64]) -> Result<f64, String> {
    match (name, args) {
        ("abs", [x]) => Ok(x.abs()),
        ("floor", [x]) => Ok(x.floor()),
        ("ceil", [x]) => Ok(x.ceil()),
        ("round", [x]) => Ok(x.round()),
        ("sqrt", [x]) => {
            if *x < 0.0 {
                Err("sqrt() domain error: negative input".into())
            } else {
                Ok(x.sqrt())
            }
        }
        ("sin", [x]) => Ok(x.sin()),
        ("cos", [x]) => Ok(x.cos()),
        ("min", [x, y]) => Ok(x.min(*y)),
        ("max", [x, y]) => Ok(x.max(*y)),
        ("clamp", [x, lo, hi]) => Ok(x.clamp(lo.min(*hi), lo.max(*hi))),
        ("lerp", [a, b, t]) => Ok(a + (b - a) * t),
        _ => Err(format!(
            "Unsupported function or arity: {name}({} args)",
            args.len()
        )),
    }
}

/// Safe pure-Rust arithmetic expression evaluator for `StudioNodeKind::MathExpression`.
pub fn eval_math_expression(expr: &str, a: f64, b: f64, t: f64) -> Result<f64, String> {
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return Ok(a);
    }
    let tokens = tokenize_math(trimmed)?;
    if tokens.is_empty() {
        return Ok(a);
    }
    let mut parser = MathParser {
        tokens: &tokens,
        pos: 0,
        a,
        b,
        t,
    };
    let val = parser.parse_add_sub(0)?;
    if parser.pos != tokens.len() {
        return Err(format!(
            "Unexpected trailing token {:?} in MathExpression '{expr}'",
            tokens.get(parser.pos)
        ));
    }
    if !val.is_finite() {
        return Err(format!(
            "MathExpression '{expr}' evaluated to non-finite value"
        ));
    }
    Ok(val)
}

#[derive(Debug, Clone)]
enum ScalarEvalValue {
    Number(f64),
    Text(String),
}

fn node_param_f64(node: &StudioNode, key: &str, default: f64) -> f64 {
    node.params
        .iter()
        .find(|p| p.key == key)
        .and_then(|p| p.value.as_f64())
        .unwrap_or(default)
}

fn node_param_text<'a>(node: &'a StudioNode, key: &str, default: &'a str) -> &'a str {
    node.params
        .iter()
        .find(|p| p.key == key)
        .and_then(|p| p.value.as_text())
        .unwrap_or(default)
}

struct ScalarEvalContext<'a> {
    nodes: &'a [StudioNode],
    edges: &'a [GraphEdge],
    bypassed: &'a HashSet<usize>,
    sweep_cell: HashMap<usize, (f64, f64)>,
    used_utility_nodes: HashSet<usize>,
}

impl<'a> ScalarEvalContext<'a> {
    fn find_node(&self, id: usize) -> Result<&'a StudioNode, String> {
        self.nodes
            .iter()
            .find(|n| n.id == id)
            .ok_or_else(|| format!("Graph references missing node #{id}"))
    }

    fn incoming_any(&self, to_node: usize, to_input: usize) -> Option<&'a GraphEdge> {
        self.edges
            .iter()
            .rfind(|e| e.to_node == to_node && e.to_input == to_input)
    }

    fn eval_node_output(
        &mut self,
        node_id: usize,
        out_slot: usize,
        visiting: &mut HashSet<usize>,
    ) -> Result<Option<ScalarEvalValue>, String> {
        if !visiting.insert(node_id) {
            return Err("Cycle detected in scalar utility graph".into());
        }
        let node = self.find_node(node_id)?;
        let mode = effective_exec_mode(node, self.bypassed);
        if mode == NodeExecMode::Mute {
            visiting.remove(&node_id);
            return Ok(None);
        }

        let result = match node.kind {
            StudioNodeKind::FloatConstant | StudioNodeKind::IntConstant => {
                if mode == NodeExecMode::Bypass {
                    Ok(None)
                } else {
                    self.used_utility_nodes.insert(node_id);
                    Ok(Some(ScalarEvalValue::Number(node_param_f64(
                        node, "value", 0.0,
                    ))))
                }
            }
            StudioNodeKind::MathExpression => {
                let a_in = if let Some(edge) = self.incoming_any(node_id, 0) {
                    self.eval_node_output(edge.from_node, edge.from_output, visiting)?
                        .and_then(|v| match v {
                            ScalarEvalValue::Number(n) => Some(n),
                            ScalarEvalValue::Text(s) => s.trim().parse::<f64>().ok(),
                        })
                } else {
                    None
                };
                if mode == NodeExecMode::Bypass {
                    Ok(a_in.map(ScalarEvalValue::Number))
                } else {
                    let a_val = a_in.unwrap_or_else(|| node_param_f64(node, "a", 0.0));
                    let b_in = if let Some(edge) = self.incoming_any(node_id, 1) {
                        self.eval_node_output(edge.from_node, edge.from_output, visiting)?
                            .and_then(|v| match v {
                                ScalarEvalValue::Number(n) => Some(n),
                                ScalarEvalValue::Text(s) => s.trim().parse::<f64>().ok(),
                            })
                    } else {
                        None
                    };
                    let b_val = b_in.unwrap_or_else(|| node_param_f64(node, "b", 0.0));
                    let expr = node_param_text(node, "expr", "a + b");
                    let val = eval_math_expression(expr, a_val, b_val, 0.0)?;
                    self.used_utility_nodes.insert(node_id);
                    Ok(Some(ScalarEvalValue::Number(val)))
                }
            }
            StudioNodeKind::CurveMapper => {
                let x_in = if let Some(edge) = self.incoming_any(node_id, 0) {
                    self.eval_node_output(edge.from_node, edge.from_output, visiting)?
                        .and_then(|v| match v {
                            ScalarEvalValue::Number(n) => Some(n),
                            ScalarEvalValue::Text(s) => s.trim().parse::<f64>().ok(),
                        })
                } else {
                    None
                };
                if mode == NodeExecMode::Bypass {
                    Ok(x_in.map(ScalarEvalValue::Number))
                } else {
                    let x_val = x_in.unwrap_or_else(|| node_param_f64(node, "x", 0.5));
                    let in_min = node_param_f64(node, "in_min", 0.0);
                    let in_max = node_param_f64(node, "in_max", 1.0);
                    let out_min = node_param_f64(node, "out_min", 0.0);
                    let out_max = node_param_f64(node, "out_max", 1.0);
                    let curve = node_param_text(node, "curve", "ease_in_out");
                    let gamma = node_param_f64(node, "gamma", 1.0);
                    let mapped =
                        eval_curve_mapper(x_val, in_min, in_max, out_min, out_max, curve, gamma);
                    self.used_utility_nodes.insert(node_id);
                    Ok(Some(ScalarEvalValue::Number(mapped)))
                }
            }
            StudioNodeKind::XyParamSweep => {
                if mode == NodeExecMode::Bypass {
                    Ok(None)
                } else if let Some(&(x_val, y_val)) = self.sweep_cell.get(&node_id) {
                    self.used_utility_nodes.insert(node_id);
                    Ok(Some(ScalarEvalValue::Number(if out_slot == 0 {
                        x_val
                    } else {
                        y_val
                    })))
                } else {
                    let xs = parse_sweep_axis_values(node_param_text(node, "x_values", ""));
                    let ys = parse_sweep_axis_values(node_param_text(node, "y_values", ""));
                    let v = if out_slot == 0 {
                        xs.first().copied()
                    } else {
                        ys.first().copied()
                    };
                    if v.is_some() {
                        self.used_utility_nodes.insert(node_id);
                    }
                    Ok(v.map(ScalarEvalValue::Number))
                }
            }
            _ => {
                // Non-utility node feeding a text/param pin (if any).
                // Return via `result` so `visiting.remove(&node_id)` always executes below.
                let val = node.params.first().and_then(|p| {
                    if let Some(t) = p.value.as_text() {
                        Some(ScalarEvalValue::Text(t.to_string()))
                    } else {
                        p.value.as_f64().map(ScalarEvalValue::Number)
                    }
                });
                Ok(val)
            }
        };

        visiting.remove(&node_id);
        result
    }
}

/// Returns a concise live evaluation preview string for a utility node in the inspector.
pub fn preview_utility_node_output(
    nodes: &[StudioNode],
    edges: &[GraphEdge],
    bypassed: &[usize],
    node_id: usize,
) -> String {
    let bypassed_set: HashSet<usize> = bypassed.iter().copied().collect();
    let Some(node) = nodes.iter().find(|n| n.id == node_id) else {
        return "—".into();
    };
    let mode = effective_exec_mode(node, &bypassed_set);
    if mode == NodeExecMode::Mute {
        return "Muted (no output)".into();
    }
    if node.kind == StudioNodeKind::XyParamSweep {
        let xs = parse_sweep_axis_values(node_param_text(node, "x_values", ""));
        let ys = parse_sweep_axis_values(node_param_text(node, "y_values", ""));
        let nx = xs.len().max(1);
        let ny = ys.len().max(1);
        let total = nx * ny;
        if xs.is_empty() && ys.is_empty() {
            return "Empty sweep axes".into();
        }
        return format!("Grid: {}×{} = {} runs", xs.len(), ys.len(), total);
    }

    let mut ctx = ScalarEvalContext {
        nodes,
        edges,
        bypassed: &bypassed_set,
        sweep_cell: HashMap::new(),
        used_utility_nodes: HashSet::new(),
    };
    let mut visiting = HashSet::new();
    match ctx.eval_node_output(node_id, 0, &mut visiting) {
        Ok(Some(ScalarEvalValue::Number(v))) => format!("= {v:.3}"),
        Ok(Some(ScalarEvalValue::Text(t))) => format!("= \"{t}\""),
        Ok(None) => "Bypassed (passthrough empty)".into(),
        Err(err) => format!("Error: {err}"),
    }
}

fn collect_reachable_sweep_nodes(
    nodes: &[StudioNode],
    edges: &[GraphEdge],
    bypassed: &HashSet<usize>,
    start_node: usize,
    out: &mut Vec<usize>,
    visited: &mut HashSet<usize>,
) {
    if !visited.insert(start_node) {
        return;
    }
    let Some(node) = nodes.iter().find(|n| n.id == start_node) else {
        return;
    };
    let mode = effective_exec_mode(node, bypassed);
    if mode == NodeExecMode::Mute {
        return;
    }
    if node.kind == StudioNodeKind::XyParamSweep && mode == NodeExecMode::Active {
        if !out.contains(&start_node) {
            out.push(start_node);
        }
        return;
    }
    for edge in edges {
        if edge.to_node == start_node {
            collect_reachable_sweep_nodes(nodes, edges, bypassed, edge.from_node, out, visited);
        }
    }
}

fn evaluate_promoted_overrides(
    nodes: &[StudioNode],
    edges: &[GraphEdge],
    bypassed: &HashSet<usize>,
    active_core_ids: &[usize],
) -> Result<(Vec<ResolvedParamOverride>, Vec<usize>), String> {
    // 1. Collect all promoted input connections targeting active core nodes.
    let mut promoted_links: Vec<(usize, String, ParamConstraint, &GraphEdge)> = Vec::new();
    let mut sweep_node_ids: Vec<usize> = Vec::new();

    for &core_id in active_core_ids {
        let Some(node) = nodes.iter().find(|n| n.id == core_id) else {
            continue;
        };
        for (in_idx, port) in node.inputs.iter().enumerate() {
            let Some(param_key) = port.param_key.as_deref() else {
                continue;
            };
            if let Some(edge) = edges
                .iter()
                .rfind(|e| e.to_node == core_id && e.to_input == in_idx)
            {
                let src = nodes
                    .iter()
                    .find(|n| n.id == edge.from_node)
                    .ok_or_else(|| {
                        format!("Promoted wire references missing node #{}", edge.from_node)
                    })?;
                let out_port = src.outputs.get(edge.from_output).ok_or_else(|| {
                    format!(
                        "Promoted wire references missing output #{} on '{}'",
                        edge.from_output, src.title
                    )
                })?;
                if !out_port.port_type.is_compatible_with(port.port_type) {
                    return Err(format!(
                        "Promoted pin '{}.{}' expects {:?}, got {:?}",
                        node.title, port.name, port.port_type, out_port.port_type
                    ));
                }
                let constraint = node
                    .params
                    .iter()
                    .find(|p| p.key == param_key)
                    .map(|p| p.constraint.clone())
                    .unwrap_or_default();
                let mut vis = HashSet::new();
                collect_reachable_sweep_nodes(
                    nodes,
                    edges,
                    bypassed,
                    edge.from_node,
                    &mut sweep_node_ids,
                    &mut vis,
                );
                promoted_links.push((core_id, param_key.to_string(), constraint, edge));
            }
        }
    }

    if promoted_links.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }

    // 2. Build sweep grid combinations across all reachable active XyParamSweep nodes.
    type SweepGridState = (Option<String>, HashMap<usize, (f64, f64)>);
    let mut grid_states: Vec<SweepGridState> = vec![(None, HashMap::new())];
    for &sweep_id in &sweep_node_ids {
        let Some(sweep_node) = nodes.iter().find(|n| n.id == sweep_id) else {
            continue;
        };
        let xs = parse_sweep_axis_values(node_param_text(sweep_node, "x_values", ""));
        let ys = parse_sweep_axis_values(node_param_text(sweep_node, "y_values", ""));
        let x_label = node_param_text(sweep_node, "x_label", "X");
        let y_label = node_param_text(sweep_node, "y_label", "Y");
        let eff_xs = if xs.is_empty() { vec![0.0] } else { xs };
        let eff_ys = if ys.is_empty() { vec![0.0] } else { ys };

        let mut next_states = Vec::new();
        for (prev_label, prev_map) in &grid_states {
            for &x in &eff_xs {
                for &y in &eff_ys {
                    let mut map = prev_map.clone();
                    map.insert(sweep_id, (x, y));
                    let cell_tag = format!("{x_label}={x}, {y_label}={y}");
                    let merged_label = match prev_label {
                        Some(p) => Some(format!("{p} | {cell_tag}")),
                        None => Some(cell_tag),
                    };
                    next_states.push((merged_label, map));
                    if next_states.len() > 16 {
                        return Err(
                            "XY Parameter Grid Sweep exceeds maximum 16 cells per queue; reduce X/Y axis values."
                                .into(),
                        );
                    }
                }
            }
        }
        grid_states = next_states;
    }

    // 3. Evaluate all promoted links for each grid cell.
    let mut resolved_runs = Vec::with_capacity(grid_states.len());
    let mut all_used_utilities: HashSet<usize> = HashSet::new();

    for (label, sweep_cell) in grid_states {
        let mut ctx = ScalarEvalContext {
            nodes,
            edges,
            bypassed,
            sweep_cell,
            used_utility_nodes: HashSet::new(),
        };
        let mut ov = ResolvedParamOverride {
            label,
            ..Default::default()
        };

        for (core_id, param_key, constraint, edge) in &promoted_links {
            let mut visiting = HashSet::new();
            let Some(val) =
                ctx.eval_node_output(edge.from_node, edge.from_output, &mut visiting)?
            else {
                continue;
            };
            let Some(core_node) = nodes.iter().find(|n| n.id == *core_id) else {
                continue;
            };
            apply_resolved_override(&mut ov, core_node.kind, param_key, constraint, val);
        }

        all_used_utilities.extend(ctx.used_utility_nodes);
        resolved_runs.push(ov);
    }

    let mut utility_ids: Vec<usize> = all_used_utilities.into_iter().collect();
    utility_ids.sort_unstable();
    Ok((resolved_runs, utility_ids))
}

fn apply_resolved_override(
    ov: &mut ResolvedParamOverride,
    kind: StudioNodeKind,
    param_key: &str,
    constraint: &ParamConstraint,
    val: ScalarEvalValue,
) {
    match (kind, param_key, val) {
        (StudioNodeKind::KSampler, "steps", ScalarEvalValue::Number(n)) => {
            ov.steps = Some((constraint.clamp_f64(n).round() as usize).clamp(1, 150));
        }
        (StudioNodeKind::KSampler, "cfg_scale", ScalarEvalValue::Number(n)) => {
            ov.cfg_scale = Some(constraint.clamp_f64(n) as f32);
        }
        (StudioNodeKind::KSampler, "denoise", ScalarEvalValue::Number(n)) => {
            ov.denoise = Some((constraint.clamp_f64(n) as f32).clamp(0.0, 1.0));
        }
        (StudioNodeKind::KSampler, "seed", ScalarEvalValue::Number(n)) => {
            ov.seed = Some(constraint.clamp_f64(n).max(0.0).round() as u64);
        }
        (StudioNodeKind::KSampler, "sampler", ScalarEvalValue::Text(s)) => {
            if !s.trim().is_empty() {
                ov.sampler = Some(s);
            }
        }
        (StudioNodeKind::KSampler, "scheduler", ScalarEvalValue::Text(s)) => {
            if !s.trim().is_empty() {
                ov.scheduler = Some(s);
            }
        }
        (StudioNodeKind::EmptyLatentImage, "width", ScalarEvalValue::Number(n)) => {
            let clamped = (constraint.clamp_f64(n).round() as u32).clamp(256, 2048);
            ov.width = Some((clamped / 8).max(32) * 8);
        }
        (StudioNodeKind::EmptyLatentImage, "height", ScalarEvalValue::Number(n)) => {
            let clamped = (constraint.clamp_f64(n).round() as u32).clamp(256, 2048);
            ov.height = Some((clamped / 8).max(32) * 8);
        }
        (StudioNodeKind::LoraPatcher, "lora_scale", ScalarEvalValue::Number(n)) => {
            ov.lora_scale = Some((constraint.clamp_f64(n) as f32).clamp(-2.0, 2.0));
        }
        (StudioNodeKind::ZigmaLlmExpander, "temperature", ScalarEvalValue::Number(n)) => {
            ov.temperature = Some((constraint.clamp_f64(n) as f32).clamp(0.0, 2.0));
        }
        (StudioNodeKind::MotionModuleLoader, "motion_scale", ScalarEvalValue::Number(n)) => {
            ov.motion_scale = Some((constraint.clamp_f64(n) as f32).clamp(0.1, 2.5));
        }
        (StudioNodeKind::VideoCombineSave, "num_frames", ScalarEvalValue::Number(n)) => {
            ov.num_frames = Some((constraint.clamp_f64(n).round() as u32).clamp(2, 65));
        }
        (StudioNodeKind::VideoCombineSave, "fps", ScalarEvalValue::Number(n)) => {
            ov.fps = Some((constraint.clamp_f64(n).round() as u32).clamp(1, 60));
        }
        (StudioNodeKind::ClipTextEncodePos, "prompt", ScalarEvalValue::Text(s)) => {
            ov.prompt = Some(s);
        }
        (StudioNodeKind::ClipTextEncodeNeg, "negative_prompt", ScalarEvalValue::Text(s)) => {
            ov.negative_prompt = Some(s);
        }
        _ => {}
    }
}

/// Validates node connectivity, execution modes (`Active`/`Bypass`/`Mute`), nested
/// `CompoundSubgraph` expansion, and promoted scalar wires in the Image Studio graph and compiles
/// them into an executable plan.
pub fn compile_image_graph(
    nodes: &[StudioNode],
    edges: &[GraphEdge],
    bypassed: &[usize],
) -> Result<CompiledImageGraph, String> {
    let (flat_nodes, flat_edges, flat_bypassed) =
        flatten_compound_subgraphs(nodes, edges, bypassed)?;
    let nodes = flat_nodes.as_slice();
    let edges = flat_edges.as_slice();
    let bypassed = flat_bypassed.as_slice();
    let bypassed_set: HashSet<usize> = bypassed.iter().copied().collect();
    let mode_of = |node: &StudioNode| -> NodeExecMode { effective_exec_mode(node, &bypassed_set) };

    let mut bypassed_node_ids = Vec::new();
    let mut muted_node_ids = Vec::new();
    let mut device_overrides = Vec::new();
    for node in nodes {
        match mode_of(node) {
            NodeExecMode::Bypass => bypassed_node_ids.push(node.id),
            NodeExecMode::Mute => muted_node_ids.push(node.id),
            NodeExecMode::Active => {}
        }
        let dev = node.target_device.trim();
        if !dev.is_empty() && !dev.eq_ignore_ascii_case("auto") {
            device_overrides.push((node.id, dev.to_string()));
        }
    }

    let find_node = |id: usize| -> Result<&StudioNode, String> {
        nodes
            .iter()
            .find(|n| n.id == id)
            .ok_or_else(|| format!("Graph references missing node #{id}"))
    };

    let incoming_edge = |to_node: usize, to_input: usize, port: PortType| -> Option<&GraphEdge> {
        edges.iter().rfind(|e| {
            e.to_node == to_node && e.to_input == to_input && e.port_type.is_compatible_with(port)
        })
    };

    // Find active sink (SavePreviewImage or VideoCombineSave), preferring one wired to an Image edge.
    let sink = nodes
        .iter()
        .filter(|n| {
            matches!(
                n.kind,
                StudioNodeKind::SavePreviewImage | StudioNodeKind::VideoCombineSave
            )
        })
        .max_by_key(|n| {
            let has_image_edge = incoming_edge(n.id, 0, PortType::Image).is_some();
            (has_image_edge as u8, n.id)
        })
        .ok_or_else(|| {
            "Graph has no SavePreviewImage or VideoCombineSave output node".to_string()
        })?;

    let export_2d_camera_motion = matches!(sink.kind, StudioNodeKind::VideoCombineSave);
    let save_to_disk = mode_of(sink) == NodeExecMode::Active;

    // sink(0: images) <- optional CustomWgsl / StageToLoraDataset / LtxVaeDecode chain <- VaeDecode
    let mut custom_wgsl_nodes: Vec<CompiledWgslNode> = Vec::new();
    let mut stage_lora_sink: Option<CompiledStageLoraSink> = None;
    let mut ltx_chain: Option<CompiledLtxChain> = None;
    let img_edge = incoming_edge(sink.id, 0, PortType::Image)
        .or_else(|| incoming_edge(sink.id, 0, PortType::VideoFrames))
        .ok_or_else(|| format!("Output node '{}' has no connected IMAGE input", sink.title))?;
    let mut img_cursor = img_edge.from_node;
    let mut img_visited = HashSet::new();
    let vae_node = loop {
        if !img_visited.insert(img_cursor) {
            return Err("Cycle detected on IMAGE post-processing chain".into());
        }
        let cur = find_node(img_cursor)?;
        match cur.kind {
            StudioNodeKind::VaeDecode => break cur,
            StudioNodeKind::LtxVaeDecode => {
                if mode_of(cur) != NodeExecMode::Active {
                    return Err(format!("LtxVaeDecode '{}' is not active", cur.title));
                }
                let ltx_samples_edge =
                    incoming_edge(cur.id, 0, PortType::Latent).ok_or_else(|| {
                        format!("LtxVaeDecode '{}' has no connected LATENT input", cur.title)
                    })?;
                let ltx_sampler = find_node(ltx_samples_edge.from_node)?;
                if ltx_sampler.kind != StudioNodeKind::LtxI2vSampler {
                    return Err(format!(
                        "LtxVaeDecode expects LtxI2vSampler on samples input, got '{}'",
                        ltx_sampler.title
                    ));
                }
                let dit_loader_id = incoming_edge(ltx_sampler.id, 0, PortType::Model)
                    .and_then(|e| find_node(e.from_node).ok())
                    .filter(|n| n.kind == StudioNodeKind::LtxDitLoader)
                    .map(|n| n.id);
                let hero_edge =
                    incoming_edge(ltx_sampler.id, 3, PortType::Image).ok_or_else(|| {
                        format!(
                            "LtxI2vSampler '{}' expects a hero IMAGE input (e.g. from VAE Decode)",
                            ltx_sampler.title
                        )
                    })?;
                ltx_chain = Some(CompiledLtxChain {
                    dit_loader_id,
                    sampler_id: ltx_sampler.id,
                    vae_decode_id: cur.id,
                    hero_handoff_from_sd: true,
                    num_frames: (node_param_f64(ltx_sampler, "num_frames", 17.0).round() as u32)
                        .clamp(9, 65),
                    fps: (node_param_f64(cur, "fps", 24.0).round() as u32).clamp(8, 60),
                    stg_scale: node_param_f64(ltx_sampler, "stg_scale", 1.0).clamp(0.0, 4.0),
                    steps: (node_param_f64(ltx_sampler, "steps", 20.0).round() as usize)
                        .clamp(4, 60),
                });
                img_cursor = hero_edge.from_node;
            }
            StudioNodeKind::StageToLoraDataset => {
                let stage_mode = mode_of(cur);
                if stage_mode == NodeExecMode::Active {
                    let hot_reload = cur
                        .params
                        .iter()
                        .find(|p| p.key == "hot_reload_lora")
                        .and_then(|p| match p.value {
                            ParamValue::Bool(b) => Some(b),
                            _ => None,
                        })
                        .unwrap_or(true);
                    stage_lora_sink = Some(CompiledStageLoraSink {
                        node_id: cur.id,
                        dataset_dir: node_param_text(cur, "dataset_dir", "data/staged_lora")
                            .to_string(),
                        caption_prefix: node_param_text(cur, "caption_prefix", "").to_string(),
                        hot_reload_lora: hot_reload,
                    });
                }
                let prev = incoming_edge(cur.id, 0, PortType::Image).ok_or_else(|| {
                    format!(
                        "StageToLoraDataset node '{}' has no connected IMAGE input",
                        cur.title
                    )
                })?;
                img_cursor = prev.from_node;
            }
            StudioNodeKind::CustomWgsl => {
                let wgsl_mode = mode_of(cur);
                if wgsl_mode == NodeExecMode::Mute {
                    return Err(format!(
                        "CustomWgsl node '{}' is muted and blocks IMAGE output (use Bypass to pass through)",
                        cur.title
                    ));
                }
                if wgsl_mode == NodeExecMode::Active {
                    let src = node_param_text(cur, "wgsl_source", "").to_string();
                    zigma_core::compute::cubecl::wgsl::validate_raw_wgsl(&src).map_err(|diag| {
                        format!("CustomWgsl '{}' compile error ({diag})", cur.title)
                    })?;
                    let uniforms = [
                        node_param_f64(cur, "u0", 0.0) as f32,
                        node_param_f64(cur, "u1", 0.0) as f32,
                        node_param_f64(cur, "u2", 0.0) as f32,
                        node_param_f64(cur, "u3", 0.0) as f32,
                        node_param_f64(cur, "u4", 0.0) as f32,
                        node_param_f64(cur, "u5", 0.0) as f32,
                        node_param_f64(cur, "u6", 0.0) as f32,
                        node_param_f64(cur, "u7", 0.0) as f32,
                    ];
                    let seed = node_param_f64(cur, "seed", 42.0).max(0.0).round() as u32;
                    custom_wgsl_nodes.push(CompiledWgslNode {
                        node_id: cur.id,
                        title: cur.title.clone(),
                        source: src,
                        uniforms,
                        seed,
                    });
                }
                let prev = incoming_edge(cur.id, 0, PortType::Image).ok_or_else(|| {
                    format!(
                        "CustomWgsl node '{}' has no connected IMAGE input",
                        cur.title
                    )
                })?;
                img_cursor = prev.from_node;
            }
            _ => {
                return Err(format!(
                    "Output node '{}' expects VAE Decode (or CustomWgsl) on its IMAGE input, got '{}'",
                    sink.title, cur.title
                ));
            }
        }
    };
    custom_wgsl_nodes.reverse();
    match mode_of(vae_node) {
        NodeExecMode::Bypass => {
            return Err(format!(
                "Required VAE Decode node '{}' cannot be bypassed",
                vae_node.title
            ));
        }
        NodeExecMode::Mute => {
            return Err(format!(
                "Required VAE Decode node '{}' is muted",
                vae_node.title
            ));
        }
        NodeExecMode::Active => {}
    }

    // VaeDecode(0: samples) <- KSampler
    let samples_edge = incoming_edge(vae_node.id, 0, PortType::Latent)
        .ok_or_else(|| "VAE Decode has no connected LATENT samples input".to_string())?;
    let sampler_node = find_node(samples_edge.from_node)?;
    if sampler_node.kind != StudioNodeKind::KSampler {
        return Err(format!(
            "VAE Decode expects KSampler on its samples input, got '{}'",
            sampler_node.title
        ));
    }
    match mode_of(sampler_node) {
        NodeExecMode::Bypass => {
            return Err(format!(
                "Required KSampler node '{}' cannot be bypassed",
                sampler_node.title
            ));
        }
        NodeExecMode::Mute => {
            return Err(format!(
                "Required KSampler node '{}' is muted",
                sampler_node.title
            ));
        }
        NodeExecMode::Active => {}
    }

    // KSampler(3: latent_image) <- EmptyLatentImage | LoadI2vImage
    let latent_edge = incoming_edge(sampler_node.id, 3, PortType::Latent)
        .ok_or_else(|| "KSampler has no connected latent_image input".to_string())?;
    let latent_node = find_node(latent_edge.from_node)?;
    if !matches!(
        latent_node.kind,
        StudioNodeKind::EmptyLatentImage | StudioNodeKind::LoadI2vImage
    ) {
        return Err(format!(
            "KSampler latent_image must come from EmptyLatentImage or LoadI2vImage, got '{}'",
            latent_node.title
        ));
    }
    match mode_of(latent_node) {
        NodeExecMode::Bypass => {
            return Err(format!(
                "Required latent source node '{}' cannot be bypassed",
                latent_node.title
            ));
        }
        NodeExecMode::Mute => {
            return Err(format!(
                "Required latent source node '{}' is muted",
                latent_node.title
            ));
        }
        NodeExecMode::Active => {}
    }
    let i2v_anchor_mode = latent_node.kind == StudioNodeKind::LoadI2vImage;

    // Helper: trace MODEL or CLIP upstream through optional chained LoraPatcher(s) / MotionModuleLoader back to CheckpointLoader.
    let trace_ckpt_and_lora = |start_node_id: usize,
                               port: PortType|
     -> Result<(usize, Vec<usize>, Option<usize>), String> {
        let mut cursor = start_node_id;
        let mut active_loras: Vec<usize> = Vec::new();
        let mut active_motion_module = None;
        let mut visited = HashSet::new();
        loop {
            if !visited.insert(cursor) {
                return Err("Cycle detected in image workflow graph".into());
            }
            let node = find_node(cursor)?;
            let node_mode = mode_of(node);
            match node.kind {
                StudioNodeKind::CheckpointLoader => match node_mode {
                    NodeExecMode::Bypass => {
                        return Err(format!(
                            "CheckpointLoader '{}' cannot be bypassed",
                            node.title
                        ));
                    }
                    NodeExecMode::Mute => {
                        return Err(format!("CheckpointLoader '{}' is muted", node.title));
                    }
                    NodeExecMode::Active => {
                        active_loras.reverse();
                        return Ok((node.id, active_loras, active_motion_module));
                    }
                },
                StudioNodeKind::LoraPatcher => {
                    if node_mode == NodeExecMode::Mute {
                        return Err(format!(
                            "LoRA node '{}' is muted and blocks the {port:?} path (use Bypass to pass through)",
                            node.title
                        ));
                    }
                    if node_mode == NodeExecMode::Active {
                        active_loras.push(node.id);
                    }
                    let in_slot = if port == PortType::Clip { 1 } else { 0 };
                    let prev = incoming_edge(node.id, in_slot, port).ok_or_else(|| {
                        format!(
                            "LoRA node '{}' is missing upstream {port:?} connection",
                            node.title
                        )
                    })?;
                    cursor = prev.from_node;
                }
                StudioNodeKind::MotionModuleLoader => {
                    if node_mode == NodeExecMode::Mute {
                        return Err(format!(
                            "MotionModuleLoader '{}' is muted and blocks the MODEL path (use Bypass to pass through)",
                            node.title
                        ));
                    }
                    if node_mode == NodeExecMode::Active {
                        active_motion_module = Some(node.id);
                    }
                    let prev = incoming_edge(node.id, 0, PortType::Model).ok_or_else(|| {
                        "MotionModuleLoader has no upstream MODEL input".to_string()
                    })?;
                    cursor = prev.from_node;
                }
                other => {
                    return Err(format!(
                        "Unexpected node kind {other:?} ('{}') on {port:?} path",
                        node.title
                    ));
                }
            }
        }
    };

    if i2v_anchor_mode {
        // Optional neural I2V path when CheckpointLoader + active MotionModuleLoader are wired into KSampler(0: model).
        let (ckpt_id, lora_ids, motion_id) =
            if let Some(model_edge) = incoming_edge(sampler_node.id, 0, PortType::Model) {
                if let Ok((c, l, m)) = trace_ckpt_and_lora(model_edge.from_node, PortType::Model) {
                    (Some(c), l, m)
                } else {
                    (None, Vec::new(), None)
                }
            } else {
                (None, Vec::new(), None)
            };
        let mut core_ids = Vec::new();
        if let Some(c) = ckpt_id {
            core_ids.push(c);
        }
        core_ids.extend(&lora_ids);
        if let Some(m) = motion_id {
            core_ids.push(m);
        }
        core_ids.extend([latent_node.id, sampler_node.id, vae_node.id]);
        core_ids.extend(custom_wgsl_nodes.iter().map(|w| w.node_id));
        core_ids.push(sink.id);
        core_ids.dedup();
        let (resolved_runs, utility_ids) =
            evaluate_promoted_overrides(nodes, edges, &bypassed_set, &core_ids)?;
        let mut execution_order = utility_ids;
        execution_order.extend(core_ids);
        execution_order.dedup();
        return Ok(CompiledImageGraph {
            checkpoint_node_id: ckpt_id,
            lora_node_id: lora_ids.first().copied(),
            lora_node_ids: lora_ids,
            motion_module_node_id: motion_id,
            llm_expander_node_id: None,
            clip_pos_node_id: None,
            clip_neg_node_id: None,
            latent_node_id: latent_node.id,
            i2v_anchor_mode: true,
            sampler_node_id: sampler_node.id,
            vae_node_id: vae_node.id,
            output_node_id: sink.id,
            export_2d_camera_motion,
            save_to_disk,
            execution_order,
            bypassed_node_ids,
            muted_node_ids,
            resolved_runs,
            device_overrides,
            custom_wgsl_nodes,
            stage_lora_sink,
            ltx_chain,
            mcp_tool_nodes: Vec::new(),
        });
    }

    // VaeDecode(1: vae) <- CheckpointLoader
    let vae_edge = incoming_edge(vae_node.id, 1, PortType::Vae)
        .ok_or_else(|| "VAE Decode has no connected VAE input from CheckpointLoader".to_string())?;
    let vae_ckpt = find_node(vae_edge.from_node)?;
    if vae_ckpt.kind != StudioNodeKind::CheckpointLoader
        || mode_of(vae_ckpt) != NodeExecMode::Active
    {
        return Err("VAE Decode VAE input must connect to an active CheckpointLoader".into());
    }

    // KSampler(0: model) <- (optional MotionModuleLoader / chained LoraPatcher) <- CheckpointLoader
    let model_edge = incoming_edge(sampler_node.id, 0, PortType::Model)
        .ok_or_else(|| "KSampler has no connected MODEL input".to_string())?;
    let (model_ckpt_id, model_lora_ids, model_motion_id) =
        trace_ckpt_and_lora(model_edge.from_node, PortType::Model)?;
    if model_ckpt_id != vae_ckpt.id {
        return Err(
            "KSampler MODEL and VAE Decode VAE must come from the same CheckpointLoader".into(),
        );
    }

    // KSampler(1: positive) <- ClipTextEncodePos(0: clip) <- CheckpointLoader
    let pos_edge = incoming_edge(sampler_node.id, 1, PortType::Conditioning)
        .ok_or_else(|| "KSampler has no connected positive CONDITIONING input".to_string())?;
    let pos_node = find_node(pos_edge.from_node)?;
    if pos_node.kind != StudioNodeKind::ClipTextEncodePos
        || mode_of(pos_node) != NodeExecMode::Active
    {
        return Err(
            "KSampler positive conditioning must connect to an active CLIP Text Encode (+) node"
                .into(),
        );
    }
    let pos_clip_edge = incoming_edge(pos_node.id, 0, PortType::Clip)
        .ok_or_else(|| "CLIP Text Encode (+) has no connected CLIP input".to_string())?;
    let (pos_ckpt_id, _, _) = trace_ckpt_and_lora(pos_clip_edge.from_node, PortType::Clip)?;
    if pos_ckpt_id != model_ckpt_id {
        return Err("CLIP Text Encode (+) must share the active CheckpointLoader".into());
    }

    // Optional prompt expander edge: ClipTextEncodePos(1: text) <- ZigmaLlmExpander | McpToolNode
    let mut mcp_tool_nodes: Vec<CompiledMcpNode> = Vec::new();
    let llm_expander_node_id = if let Some(text_edge) =
        incoming_edge(pos_node.id, 1, PortType::PromptText)
    {
        let text_node = find_node(text_edge.from_node)?;
        match text_node.kind {
            StudioNodeKind::ZigmaLlmExpander => {
                (mode_of(text_node) == NodeExecMode::Active).then_some(text_node.id)
            }
            StudioNodeKind::McpToolNode => {
                if mode_of(text_node) == NodeExecMode::Active {
                    let redact_pii = text_node
                        .params
                        .iter()
                        .find(|p| p.key == "redact_pii")
                        .and_then(|p| match p.value {
                            ParamValue::Bool(b) => Some(b),
                            _ => None,
                        })
                        .unwrap_or(true);
                    mcp_tool_nodes.push(CompiledMcpNode {
                        node_id: text_node.id,
                        title: text_node.title.clone(),
                        tool_name: node_param_text(text_node, "mcp_tool_name", "mcp_tool")
                            .to_string(),
                        max_tokens: node_param_f64(text_node, "max_tokens", 2000.0)
                            .max(100.0)
                            .round() as u64,
                        timeout_ms: node_param_f64(text_node, "timeout_ms", 5000.0)
                            .max(100.0)
                            .round() as u64,
                        redact_pii,
                    });
                }
                None
            }
            _ => {
                return Err(format!(
                        "CLIP Text Encode (+) text input expects Zigma LLM Prompt Expander or MCP Tool Node, got '{}'",
                        text_node.title
                    ));
            }
        }
    } else {
        None
    };

    // Optional negative conditioning: KSampler(2: negative) <- ClipTextEncodeNeg
    let clip_neg_node_id = if let Some(neg_edge) =
        incoming_edge(sampler_node.id, 2, PortType::Conditioning)
    {
        let neg_node = find_node(neg_edge.from_node)?;
        if neg_node.kind != StudioNodeKind::ClipTextEncodeNeg {
            return Err(format!(
                "KSampler negative conditioning expects CLIP Text Encode (-), got '{}'",
                neg_node.title
            ));
        }
        if mode_of(neg_node) != NodeExecMode::Active {
            None
        } else {
            let neg_clip_edge = incoming_edge(neg_node.id, 0, PortType::Clip)
                .ok_or_else(|| "CLIP Text Encode (-) has no connected CLIP input".to_string())?;
            let (neg_ckpt_id, _, _) = trace_ckpt_and_lora(neg_clip_edge.from_node, PortType::Clip)?;
            if neg_ckpt_id != model_ckpt_id {
                return Err("CLIP Text Encode (-) must share the active CheckpointLoader".into());
            }
            Some(neg_node.id)
        }
    } else {
        None
    };

    let mut core_ids = vec![model_ckpt_id];
    core_ids.extend(&model_lora_ids);
    if let Some(motion_id) = model_motion_id {
        core_ids.push(motion_id);
    }
    if let Some(llm_id) = llm_expander_node_id {
        core_ids.push(llm_id);
    }
    for mcp_n in &mcp_tool_nodes {
        core_ids.push(mcp_n.node_id);
    }
    core_ids.push(pos_node.id);
    if let Some(neg_id) = clip_neg_node_id {
        core_ids.push(neg_id);
    }
    core_ids.push(latent_node.id);
    core_ids.push(sampler_node.id);
    core_ids.push(vae_node.id);
    core_ids.extend(custom_wgsl_nodes.iter().map(|w| w.node_id));
    core_ids.push(sink.id);

    let (resolved_runs, utility_ids) =
        evaluate_promoted_overrides(nodes, edges, &bypassed_set, &core_ids)?;

    let mut execution_order = utility_ids;
    execution_order.extend(core_ids);
    execution_order.dedup();

    Ok(CompiledImageGraph {
        checkpoint_node_id: Some(model_ckpt_id),
        lora_node_id: model_lora_ids.first().copied(),
        lora_node_ids: model_lora_ids,
        motion_module_node_id: model_motion_id,
        llm_expander_node_id,
        clip_pos_node_id: Some(pos_node.id),
        clip_neg_node_id,
        latent_node_id: latent_node.id,
        i2v_anchor_mode: false,
        sampler_node_id: sampler_node.id,
        vae_node_id: vae_node.id,
        output_node_id: sink.id,
        export_2d_camera_motion,
        save_to_disk,
        execution_order,
        bypassed_node_ids,
        muted_node_ids,
        resolved_runs,
        device_overrides,
        custom_wgsl_nodes,
        stage_lora_sink,
        ltx_chain,
        mcp_tool_nodes,
    })
}

/// Converts a discovered MCP `McpToolDefinition` JSON schema into a dynamic Image Studio node
/// with typed input sockets and governance controls (`max_tokens`, `timeout_ms`, `redact_pii`).
pub fn mcp_tool_definition_to_node(
    id: usize,
    def: &zigma_core::mcp::protocol::McpToolDefinition,
    pos: [f32; 2],
) -> StudioNode {
    let mut params = vec![
        ParamSpec::text("mcp_tool_name", "MCP Tool Name", def.name.clone()),
        ParamSpec::int("max_tokens", "Token Budget", 2000, 100, 50_000, 100),
        ParamSpec::int("timeout_ms", "Timeout (ms)", 5000, 100, 60_000, 250),
        ParamSpec {
            key: "redact_pii".into(),
            label: "Redact Outbound PII".into(),
            value: ParamValue::Bool(true),
            constraint: ParamConstraint::default(),
            promoted_to_input: false,
            exposed_on_parent: true,
        },
    ];
    let mut inputs = Vec::new();
    if let Some(props) = def
        .input_schema
        .get("properties")
        .and_then(|v| v.as_object())
    {
        let mut keys: Vec<&String> = props.keys().collect();
        keys.sort();
        for key in keys {
            let prop_ty = props
                .get(key)
                .and_then(|v| v.get("type"))
                .and_then(|t| t.as_str())
                .unwrap_or("string");
            let (value, port_type) = match prop_ty {
                "number" => (ParamValue::Float(0.0), PortType::Float),
                "integer" => (ParamValue::Int(0), PortType::Int),
                "boolean" => (ParamValue::Bool(false), PortType::Bool),
                "object" | "array" => (ParamValue::Json("{}".into()), PortType::Json),
                _ => (ParamValue::Text(String::new()), PortType::Text),
            };
            params.push(ParamSpec {
                key: key.clone(),
                label: key.clone(),
                value,
                constraint: ParamConstraint::default(),
                promoted_to_input: true,
                exposed_on_parent: false,
            });
            inputs.push(GraphPort::promoted_param(key, port_type));
        }
    }

    let mut node = StudioNode {
        id,
        title: format!("MCP: {}", def.name),
        kind: StudioNodeKind::McpToolNode,
        pos,
        size: [220.0, 112.0],
        placement_badge: format!("MCP Governed ({})", def.name),
        inputs,
        outputs: vec![
            GraphPort::static_port("TEXT", PortType::Text),
            GraphPort::static_port("JSON", PortType::Json),
        ],
        last_ms: None,
        exec_mode: NodeExecMode::Active,
        custom_color: Some([46, 72, 108]),
        target_device: String::new(),
        params,
        show_thumbnail: false,
        subgraph: None,
    };
    node.size[1] = min_node_height_for_layout(&node);
    node
}

/// Structured result from executing a governed MCP tool node inside an Image Studio workflow.
#[derive(Debug, Clone)]
pub struct McpNodeExecutionReport {
    pub output_text: String,
    pub pii_redactions: usize,
    pub elapsed_ms: u64,
    pub lifecycle_state: NodeLifecycleState,
}

/// Executes an `McpToolNode` through Zigma's full governance stack:
/// 1. Outbound PII redaction (`PrivacyFilter`)
/// 2. Budget & circuit-breaker gating (`DenialOfWalletCircuitBreaker`)
/// 3. Bounded timeout dispatch via `DecoupledMcpRuntime`
/// 4. Tamper-evident `FlightRecorder` audit chain entry
pub async fn execute_governed_mcp_node(
    runtime: &zigma_core::mcp::runtime::DecoupledMcpRuntime,
    node: &StudioNode,
    recorder: &zigma_core::governance::flight_recorder::FlightRecorder,
    breaker: &mut zigma_core::governance::circuit_breaker::DenialOfWalletCircuitBreaker,
) -> Result<McpNodeExecutionReport, String> {
    let started = std::time::Instant::now();
    let tool_name = node_param_text(node, "mcp_tool_name", "mcp_tool").to_string();
    let timeout_ms = node_param_f64(node, "timeout_ms", 5000.0).max(25.0).round() as u64;
    let redact_pii = node
        .params
        .iter()
        .find(|p| p.key == "redact_pii")
        .and_then(|p| match p.value {
            ParamValue::Bool(b) => Some(b),
            _ => None,
        })
        .unwrap_or(true);

    breaker
        .check_pre_execution(&format!("mcp_node_{}", node.id))
        .map_err(|e| format!("MCP node '{}' blocked by circuit breaker: {e}", node.title))?;
    breaker
        .record_iteration(&format!("mcp_node_{}", node.id))
        .map_err(|e| format!("MCP node '{}' iteration cap tripped: {e}", node.title))?;

    // Collect arguments and apply outbound PII redaction on all string fields.
    let privacy = zigma_core::security::privacy::PrivacyFilter::default();
    let mut arg_map = serde_json::Map::new();
    let mut pii_redactions = 0usize;
    for p in &node.params {
        if matches!(
            p.key.as_str(),
            "mcp_tool_name" | "arguments_json" | "max_tokens" | "timeout_ms" | "redact_pii"
        ) {
            continue;
        }
        match &p.value {
            ParamValue::Float(v) => {
                arg_map.insert(p.key.clone(), serde_json::json!(v));
            }
            ParamValue::Int(v) => {
                arg_map.insert(p.key.clone(), serde_json::json!(v));
            }
            ParamValue::Bool(b) => {
                arg_map.insert(p.key.clone(), serde_json::json!(b));
            }
            ParamValue::Text(s) | ParamValue::Choice { selected: s, .. } => {
                let clean = if redact_pii {
                    let rep = privacy
                        .redact_text(s, &zigma_core::security::privacy::MaskingStrategy::Redact);
                    pii_redactions += rep.detected_pii.len();
                    rep.sanitized_text
                } else {
                    s.clone()
                };
                arg_map.insert(p.key.clone(), serde_json::Value::String(clean));
            }
            ParamValue::Json(raw) | ParamValue::CodeWgsl(raw) => {
                let parsed = serde_json::from_str(raw)
                    .unwrap_or_else(|_| serde_json::Value::String(raw.clone()));
                arg_map.insert(p.key.clone(), parsed);
            }
        }
    }
    let args_val = serde_json::Value::Object(arg_map);
    let est_tokens = ((args_val.to_string().len() / 4).max(1)) as u64;
    breaker
        .record_tokens(est_tokens, 0, &format!("mcp_node_{}", node.id))
        .map_err(|e| format!("MCP node '{}' exceeded token budget: {e}", node.title))?;

    let call = zigma_core::mcp::protocol::McpToolCall {
        name: tool_name.clone(),
        arguments: args_val.clone(),
        meta: None,
    };
    let dispatch = tokio::time::timeout(
        std::time::Duration::from_millis(timeout_ms),
        runtime.dispatch_call(&call),
    )
    .await;
    let elapsed_ms = started.elapsed().as_millis() as u64;

    match dispatch {
        Ok(Ok(result)) if !result.is_error => {
            let output_text = result
                .content
                .iter()
                .filter_map(|c| c.as_text())
                .collect::<Vec<_>>()
                .join("\n");
            let out_tokens = ((output_text.len() / 4).max(1)) as u64;
            let _ = breaker.record_tokens(0, out_tokens, &format!("mcp_node_{}", node.id));
            let _ = recorder.record_turn(
                &format!("image-studio-mcp-{}", node.id),
                "image-studio",
                "studio-session",
                "mcp_node_exec",
                &[format!("tool={tool_name} pii_redactions={pii_redactions}")],
                "Governed MCP node execution succeeded",
                vec![zigma_core::governance::flight_recorder::ToolExecutionLog {
                    tool_name: tool_name.clone(),
                    sanitized_arguments: args_val,
                    sanitized_result: output_text.clone(),
                    execution_duration_ms: elapsed_ms,
                    success: true,
                }],
                Vec::new(),
                None,
            );
            Ok(McpNodeExecutionReport {
                output_text,
                pii_redactions,
                elapsed_ms,
                lifecycle_state: NodeLifecycleState::Idle,
            })
        }
        Ok(Ok(err_res)) => {
            let err_txt = err_res
                .content
                .iter()
                .filter_map(|c| c.as_text())
                .collect::<Vec<_>>()
                .join("; ");
            let _ = breaker.record_failure(&err_txt, &format!("mcp_node_{}", node.id));
            let _ = recorder.record_turn(
                &format!("image-studio-mcp-{}", node.id),
                "image-studio",
                "studio-session",
                "mcp_node_error",
                &[format!("tool={tool_name}")],
                &format!("MCP tool returned error: {err_txt}"),
                vec![zigma_core::governance::flight_recorder::ToolExecutionLog {
                    tool_name,
                    sanitized_arguments: args_val,
                    sanitized_result: err_txt.clone(),
                    execution_duration_ms: elapsed_ms,
                    success: false,
                }],
                Vec::new(),
                None,
            );
            Err(format!("MCP tool '{}' error: {err_txt}", node.title))
        }
        Ok(Err(rpc_err)) => {
            let msg = format!("{rpc_err:?}");
            let _ = breaker.record_failure(&msg, &format!("mcp_node_{}", node.id));
            let _ = recorder.record_turn(
                &format!("image-studio-mcp-{}", node.id),
                "image-studio",
                "studio-session",
                "mcp_node_error",
                &[format!("tool={tool_name}")],
                &format!("MCP dispatch failed: {msg}"),
                vec![zigma_core::governance::flight_recorder::ToolExecutionLog {
                    tool_name,
                    sanitized_arguments: args_val,
                    sanitized_result: msg.clone(),
                    execution_duration_ms: elapsed_ms,
                    success: false,
                }],
                Vec::new(),
                None,
            );
            Err(format!("MCP node '{}' dispatch failed: {msg}", node.title))
        }
        Err(_) => {
            let msg = format!("timed out after {timeout_ms}ms");
            let _ = breaker.record_failure(&msg, &format!("mcp_node_{}", node.id));
            let _ = recorder.record_turn(
                &format!("image-studio-mcp-{}", node.id),
                "image-studio",
                "studio-session",
                "mcp_node_timeout",
                &[format!("tool={tool_name}")],
                &format!("MCP node {msg}"),
                vec![zigma_core::governance::flight_recorder::ToolExecutionLog {
                    tool_name,
                    sanitized_arguments: args_val,
                    sanitized_result: msg.clone(),
                    execution_duration_ms: elapsed_ms,
                    success: false,
                }],
                Vec::new(),
                None,
            );
            Err(format!("MCP node '{}' {msg}", node.title))
        }
    }
}

/// Structured Image Studio graph mutation tools exposed to the Zigma Agent Graph Co-Pilot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "tool", content = "args")]
pub enum GraphMutationTool {
    #[serde(rename = "list_nodes")]
    ListNodes,
    #[serde(rename = "add_node")]
    AddNode {
        kind: StudioNodeKind,
        #[serde(default)]
        title: Option<String>,
        #[serde(default)]
        pos: Option<[f32; 2]>,
    },
    #[serde(rename = "connect_pins")]
    ConnectPins {
        from_node: usize,
        from_output: usize,
        to_node: usize,
        to_input: usize,
    },
    #[serde(rename = "set_param")]
    SetParam {
        node_id: usize,
        param_key: String,
        value: ParamValue,
        #[serde(default)]
        promote_to_input: Option<bool>,
    },
    #[serde(rename = "group_subgraph")]
    GroupSubgraph { node_ids: Vec<usize>, title: String },
}

/// Applies one structured `GraphMutationTool` operation onto `(nodes, edges)` with validation.
pub fn apply_graph_mutation_tool(
    nodes: &mut Vec<StudioNode>,
    edges: &mut Vec<GraphEdge>,
    tool: &GraphMutationTool,
) -> Result<String, String> {
    match tool {
        GraphMutationTool::ListNodes => {
            let summary = nodes
                .iter()
                .map(|n| format!("#{} {} ({:?})", n.id, n.title, n.kind))
                .collect::<Vec<_>>()
                .join(", ");
            Ok(format!("{} nodes: {summary}", nodes.len()))
        }
        GraphMutationTool::AddNode { kind, title, pos } => {
            let next_id = nodes.iter().map(|n| n.id).max().unwrap_or(0) + 1;
            let (def_title, inputs, outputs) = match kind {
                StudioNodeKind::CustomWgsl => (
                    "Custom WGSL Compute Shader",
                    vec![
                        GraphPort::static_port("image", PortType::Image),
                        GraphPort::static_port("mask", PortType::Mask),
                    ],
                    vec![GraphPort::static_port("IMAGE", PortType::Image)],
                ),
                StudioNodeKind::FloatConstant => (
                    "Float Constant",
                    vec![],
                    vec![GraphPort::static_port("FLOAT", PortType::Float)],
                ),
                StudioNodeKind::IntConstant => (
                    "Int Constant",
                    vec![],
                    vec![GraphPort::static_port("INT", PortType::Int)],
                ),
                StudioNodeKind::MathExpression => (
                    "Math Expression",
                    vec![
                        GraphPort::static_port("a", PortType::Float),
                        GraphPort::static_port("b", PortType::Float),
                    ],
                    vec![GraphPort::static_port("VALUE", PortType::Float)],
                ),
                StudioNodeKind::CurveMapper => (
                    "Curve Mapper",
                    vec![GraphPort::static_port("x", PortType::Float)],
                    vec![GraphPort::static_port("VALUE", PortType::Float)],
                ),
                StudioNodeKind::XyParamSweep => (
                    "XY Parameter Grid Sweep",
                    vec![],
                    vec![
                        GraphPort::static_port("X", PortType::Float),
                        GraphPort::static_port("Y", PortType::Float),
                    ],
                ),
                StudioNodeKind::StageToLoraDataset => (
                    "Stage to LoRA Dataset",
                    vec![GraphPort::static_port("images", PortType::Image)],
                    vec![GraphPort::static_port("IMAGE", PortType::Image)],
                ),
                StudioNodeKind::McpToolNode => (
                    "MCP Governed Tool",
                    vec![],
                    vec![
                        GraphPort::static_port("TEXT", PortType::Text),
                        GraphPort::static_port("JSON", PortType::Json),
                    ],
                ),
                _ => ("Studio Node", vec![], vec![]),
            };
            let spawn_pos = pos.unwrap_or([520.0 + (next_id as f32 * 18.0), 340.0]);
            let node_title = title.clone().unwrap_or_else(|| def_title.to_string());
            nodes.push(StudioNode {
                id: next_id,
                title: node_title.clone(),
                kind: *kind,
                pos: spawn_pos,
                size: [210.0, 108.0],
                placement_badge: format!("{kind:?}"),
                inputs,
                outputs,
                last_ms: None,
                exec_mode: NodeExecMode::Active,
                custom_color: None,
                target_device: String::new(),
                params: default_params_for_kind(*kind),
                show_thumbnail: false,
                subgraph: None,
            });
            Ok(format!("Added node #{next_id} '{node_title}' ({kind:?})"))
        }
        GraphMutationTool::ConnectPins {
            from_node,
            from_output,
            to_node,
            to_input,
        } => {
            let wire_type = validate_edge_connection(
                nodes,
                edges,
                *from_node,
                *from_output,
                *to_node,
                *to_input,
            )?;
            edges.retain(|e| !(e.to_node == *to_node && e.to_input == *to_input));
            edges.push(GraphEdge {
                from_node: *from_node,
                from_output: *from_output,
                to_node: *to_node,
                to_input: *to_input,
                port_type: wire_type,
            });
            Ok(format!(
                "Connected #{from_node}:{from_output} -> #{to_node}:{to_input} ({wire_type:?})"
            ))
        }
        GraphMutationTool::SetParam {
            node_id,
            param_key,
            value,
            promote_to_input,
        } => {
            let node = nodes
                .iter_mut()
                .find(|n| n.id == *node_id)
                .ok_or_else(|| format!("Node #{node_id} not found"))?;
            ensure_default_params(node);
            let param = node
                .params
                .iter_mut()
                .find(|p| p.key == *param_key)
                .ok_or_else(|| format!("Param '{param_key}' not found on node #{node_id}"))?;
            param.value = value.clone();
            if let Some(promote) = promote_to_input {
                let _ = set_param_promoted(nodes, edges, *node_id, param_key, *promote)?;
            }
            Ok(format!("Updated #{node_id}.{param_key}"))
        }
        GraphMutationTool::GroupSubgraph { node_ids, title } => {
            let cid = group_nodes_into_compound(nodes, edges, node_ids, title.clone())?;
            Ok(format!(
                "Grouped {} nodes into CompoundSubgraph #{cid} ('{title}')",
                node_ids.len()
            ))
        }
    }
}

/// Translates a plain-English Graph Co-Pilot request (or raw JSON `GraphMutationTool`) into
/// structured mutation operations against the current workflow graph.
pub fn plan_copilot_graph_mutations(
    instruction: &str,
    nodes: &[StudioNode],
) -> Vec<GraphMutationTool> {
    let trimmed = instruction.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if let Ok(single) = serde_json::from_str::<GraphMutationTool>(trimmed) {
        return vec![single];
    }
    if let Ok(list) = serde_json::from_str::<Vec<GraphMutationTool>>(trimmed) {
        return list;
    }

    let lower = trimmed.to_ascii_lowercase();
    let mut ops = Vec::new();

    if lower.contains("list node") {
        ops.push(GraphMutationTool::ListNodes);
    }

    if let Some(ks_id) = nodes
        .iter()
        .find(|n| n.kind == StudioNodeKind::KSampler)
        .map(|n| n.id)
    {
        if let Some(cfg_val) = extract_number_after(&lower, "cfg") {
            ops.push(GraphMutationTool::SetParam {
                node_id: ks_id,
                param_key: "cfg_scale".into(),
                value: ParamValue::Float(cfg_val.clamp(1.0, 20.0)),
                promote_to_input: lower.contains("promote").then_some(true),
            });
        } else if lower.contains("promote") && lower.contains("cfg") {
            ops.push(GraphMutationTool::SetParam {
                node_id: ks_id,
                param_key: "cfg_scale".into(),
                value: ParamValue::Float(7.0),
                promote_to_input: Some(true),
            });
        }

        if let Some(steps_val) = extract_number_after(&lower, "steps") {
            ops.push(GraphMutationTool::SetParam {
                node_id: ks_id,
                param_key: "steps".into(),
                value: ParamValue::Int((steps_val.round() as i64).clamp(1, 150)),
                promote_to_input: lower.contains("promote").then_some(true),
            });
        } else if lower.contains("promote") && lower.contains("step") {
            ops.push(GraphMutationTool::SetParam {
                node_id: ks_id,
                param_key: "steps".into(),
                value: ParamValue::Int(24),
                promote_to_input: Some(true),
            });
        }
    }

    if lower.contains("film grain") || lower.contains("halation") || lower.contains("wgsl") {
        ops.push(GraphMutationTool::AddNode {
            kind: StudioNodeKind::CustomWgsl,
            title: Some("Film Grain & Halation WGSL".into()),
            pos: None,
        });
    } else if lower.contains("sharpen") {
        ops.push(GraphMutationTool::AddNode {
            kind: StudioNodeKind::CustomWgsl,
            title: Some("Frequency Sharpen WGSL".into()),
            pos: None,
        });
    } else if lower.contains("chromatic") || lower.contains("vignette") {
        ops.push(GraphMutationTool::AddNode {
            kind: StudioNodeKind::CustomWgsl,
            title: Some("CA & Vignette WGSL".into()),
            pos: None,
        });
    }

    if lower.contains("xy sweep") || lower.contains("grid sweep") {
        ops.push(GraphMutationTool::AddNode {
            kind: StudioNodeKind::XyParamSweep,
            title: Some("XY Parameter Grid Sweep".into()),
            pos: None,
        });
    }

    if lower.contains("stage lora") || lower.contains("lora dataset") {
        ops.push(GraphMutationTool::AddNode {
            kind: StudioNodeKind::StageToLoraDataset,
            title: Some("Stage to LoRA Dataset".into()),
            pos: None,
        });
    }

    if lower.contains("mcp") {
        ops.push(GraphMutationTool::AddNode {
            kind: StudioNodeKind::McpToolNode,
            title: Some("MCP Governed Tool".into()),
            pos: None,
        });
    }

    if lower.contains("group") && lower.contains("clip") {
        let clip_ids: Vec<usize> = nodes
            .iter()
            .filter(|n| {
                matches!(
                    n.kind,
                    StudioNodeKind::ClipTextEncodePos | StudioNodeKind::ClipTextEncodeNeg
                )
            })
            .map(|n| n.id)
            .collect();
        if clip_ids.len() >= 2 {
            ops.push(GraphMutationTool::GroupSubgraph {
                node_ids: clip_ids,
                title: "CLIP Conditioning Block".into(),
            });
        }
    }

    ops
}

fn extract_number_after(text: &str, keyword: &str) -> Option<f64> {
    let idx = text.find(keyword)?;
    let rest = &text[idx + keyword.len()..];
    for tok in rest.split(|c: char| c.is_whitespace() || matches!(c, '=' | ':' | ',')) {
        if tok.is_empty() {
            continue;
        }
        if let Ok(v) = tok.parse::<f64>() {
            return Some(v);
        }
        if tok != "to" && tok != "at" {
            break;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{
        compile_image_graph, default_params_for_kind, eval_curve_mapper, eval_math_expression,
        parse_sweep_axis_values, set_param_promoted, validate_edge_connection, NodeExecMode,
        ParamValue, SocketType,
    };
    use crate::state::{
        default_comfy_graph_edges, default_comfy_graph_nodes, default_comfy_video_graph_edges,
        default_comfy_video_graph_nodes, GraphEdge, GraphPort, PortType, StudioNode,
        StudioNodeKind,
    };

    fn make_utility_node(id: usize, kind: StudioNodeKind) -> StudioNode {
        let (inputs, outputs) = match kind {
            StudioNodeKind::FloatConstant => (
                vec![],
                vec![GraphPort::static_port("FLOAT", PortType::Float)],
            ),
            StudioNodeKind::IntConstant => {
                (vec![], vec![GraphPort::static_port("INT", PortType::Int)])
            }
            StudioNodeKind::MathExpression => (
                vec![
                    GraphPort::static_port("a", PortType::Float),
                    GraphPort::static_port("b", PortType::Float),
                ],
                vec![GraphPort::static_port("VALUE", PortType::Float)],
            ),
            StudioNodeKind::CurveMapper => (
                vec![GraphPort::static_port("x", PortType::Float)],
                vec![GraphPort::static_port("VALUE", PortType::Float)],
            ),
            StudioNodeKind::XyParamSweep => (
                vec![],
                vec![
                    GraphPort::static_port("X", PortType::Float),
                    GraphPort::static_port("Y", PortType::Float),
                ],
            ),
            _ => (vec![], vec![]),
        };
        StudioNode {
            id,
            title: format!("{kind:?} #{id}"),
            kind,
            pos: [0.0, 0.0],
            size: [180.0, 96.0],
            placement_badge: String::new(),
            inputs,
            outputs,
            last_ms: None,
            exec_mode: NodeExecMode::Active,
            custom_color: None,
            target_device: String::new(),
            params: default_params_for_kind(kind),
            show_thumbnail: false,
            subgraph: None,
        }
    }

    #[test]
    fn compiles_default_t2i_and_video_graphs_and_tracks_rewiring_and_bypasses() {
        let nodes = default_comfy_graph_nodes();
        let edges = default_comfy_graph_edges();

        let compiled = compile_image_graph(&nodes, &edges, &[]).expect("default T2I compiles");
        assert_eq!(compiled.checkpoint_node_id, Some(0));
        assert_eq!(compiled.lora_node_id, Some(1));
        assert_eq!(compiled.llm_expander_node_id, Some(2));
        assert_eq!(compiled.clip_pos_node_id, Some(3));
        assert_eq!(compiled.clip_neg_node_id, Some(4));
        assert!(!compiled.i2v_anchor_mode);
        assert!(!compiled.export_2d_camera_motion);
        assert!(compiled.save_to_disk);

        // Bypassing LoRA (1), Negative CLIP (4), and Save (8) changes the compiled plan.
        let compiled_bypassed =
            compile_image_graph(&nodes, &edges, &[1, 4, 8]).expect("bypassed graph compiles");
        assert_eq!(compiled_bypassed.lora_node_id, None);
        assert_eq!(compiled_bypassed.clip_neg_node_id, None);
        assert!(!compiled_bypassed.save_to_disk);
        assert_eq!(compiled_bypassed.bypassed_node_ids, vec![1, 4, 8]);

        // Rewiring Checkpoint (0) directly to KSampler (6) and disconnecting LLM (2) suppresses LoRA & LLM.
        let mut direct_edges: Vec<GraphEdge> = edges
            .iter()
            .filter(|e| !(e.to_node == 6 && e.to_input == 0) && !(e.from_node == 2))
            .cloned()
            .collect();
        direct_edges.push(GraphEdge {
            from_node: 0,
            from_output: 0,
            to_node: 6,
            to_input: 0,
            port_type: PortType::Model,
        });
        let rewired =
            compile_image_graph(&nodes, &direct_edges, &[]).expect("direct Checkpoint->KSampler");
        assert_eq!(rewired.lora_node_id, None);
        assert_eq!(rewired.llm_expander_node_id, None);

        // Video (T2I + 2D motion) and I2V graphs compile without MotionModuleLoader.
        let t2v_nodes = default_comfy_video_graph_nodes(false);
        let t2v_edges = default_comfy_video_graph_edges();
        let t2v = compile_image_graph(&t2v_nodes, &t2v_edges, &[]).expect("t2v compiles");
        assert!(t2v.export_2d_camera_motion);
        assert!(!t2v.i2v_anchor_mode);

        let i2v_nodes = default_comfy_video_graph_nodes(true);
        let i2v = compile_image_graph(&i2v_nodes, &t2v_edges, &[]).expect("i2v compiles");
        assert!(i2v.export_2d_camera_motion);
        assert!(i2v.i2v_anchor_mode);
    }

    #[test]
    fn rejects_disconnected_required_edges_and_legacy_motion_module() {
        let nodes = default_comfy_graph_nodes();
        let edges = default_comfy_graph_edges();

        // Removing KSampler -> VaeDecode must fail instead of running silently.
        let broken_edges: Vec<GraphEdge> = edges
            .iter()
            .filter(|e| !(e.from_node == 6 && e.to_node == 7))
            .cloned()
            .collect();
        let err = compile_image_graph(&nodes, &broken_edges, &[]).unwrap_err();
        assert!(err.contains("VAE Decode"));

        // Active MotionModuleLoader wired between CheckpointLoader -> KSampler compiles cleanly.
        let mut mm_nodes = nodes;
        mm_nodes.push(StudioNode {
            id: 9,
            title: "Motion Module".into(),
            kind: StudioNodeKind::MotionModuleLoader,
            pos: [0.0, 0.0],
            size: [100.0, 100.0],
            placement_badge: String::new(),
            inputs: vec![],
            outputs: vec![],
            last_ms: None,
            exec_mode: NodeExecMode::Active,
            custom_color: None,
            target_device: String::new(),
            params: default_params_for_kind(StudioNodeKind::MotionModuleLoader),
            show_thumbnail: false,
            subgraph: None,
        });
        let mut mm_edges: Vec<GraphEdge> = edges
            .into_iter()
            .filter(|e| !(e.to_node == 6 && e.to_input == 0))
            .collect();
        mm_edges.push(GraphEdge {
            from_node: 1,
            from_output: 0,
            to_node: 9,
            to_input: 0,
            port_type: PortType::Model,
        });
        mm_edges.push(GraphEdge {
            from_node: 9,
            from_output: 0,
            to_node: 6,
            to_input: 0,
            port_type: PortType::Model,
        });
        let compiled_mm = compile_image_graph(&mm_nodes, &mm_edges, &[])
            .expect("active MotionModuleLoader must compile");
        assert_eq!(compiled_mm.motion_module_node_id, Some(9));
        let bypassed_mm = compile_image_graph(&mm_nodes, &mm_edges, &[9])
            .expect("bypassed MotionModuleLoader must compile");
        assert_eq!(bypassed_mm.motion_module_node_id, None);
    }

    #[test]
    fn distinguishes_bypass_and_mute_execution_modes() {
        let mut nodes = default_comfy_graph_nodes();
        let edges = default_comfy_graph_edges();

        // Bypassing LoraPatcher passes MODEL/CLIP through cleanly.
        nodes[1].exec_mode = NodeExecMode::Bypass;
        let bypassed = compile_image_graph(&nodes, &edges, &[]).expect("bypass Lora compiles");
        assert_eq!(bypassed.lora_node_id, None);
        assert_eq!(bypassed.bypassed_node_ids, vec![1]);

        // Muting LoraPatcher blocks the required MODEL/CLIP chain.
        nodes[1].exec_mode = NodeExecMode::Mute;
        let muted_err = compile_image_graph(&nodes, &edges, &[]).unwrap_err();
        assert!(muted_err.contains("muted"));

        // Restoring LoraPatcher and muting optional Neg CLIP + LLM Expander prunes them cleanly.
        nodes[1].exec_mode = NodeExecMode::Active;
        nodes[2].exec_mode = NodeExecMode::Mute;
        nodes[4].exec_mode = NodeExecMode::Mute;
        let pruned = compile_image_graph(&nodes, &edges, &[]).expect("muted optionals prune");
        assert_eq!(pruned.llm_expander_node_id, None);
        assert_eq!(pruned.clip_neg_node_id, None);
        assert_eq!(pruned.muted_node_ids, vec![2, 4]);

        // Muting KSampler fails explicitly.
        nodes[6].exec_mode = NodeExecMode::Mute;
        let sampler_err = compile_image_graph(&nodes, &edges, &[]).unwrap_err();
        assert!(sampler_err.contains("KSampler") && sampler_err.contains("muted"));
    }

    #[test]
    fn dynamic_pin_promotion_wiring_validation_and_reindexing() {
        let mut nodes = default_comfy_graph_nodes();
        let mut edges = default_comfy_graph_edges();

        // Promote cfg_scale (slot 4) and steps (slot 5) on KSampler (#6).
        assert!(set_param_promoted(&mut nodes, &mut edges, 6, "cfg_scale", true).unwrap());
        assert!(set_param_promoted(&mut nodes, &mut edges, 6, "steps", true).unwrap());
        let ksampler = nodes.iter().find(|n| n.id == 6).unwrap();
        assert_eq!(ksampler.inputs.len(), 6);
        assert_eq!(ksampler.inputs[4].port_type, SocketType::Float);
        assert_eq!(ksampler.inputs[5].port_type, SocketType::Int);

        // Add FloatConstant (#20) and IntConstant (#21).
        let mut float_node = make_utility_node(20, StudioNodeKind::FloatConstant);
        float_node.params[0].value = ParamValue::Float(8.5);
        let mut int_node = make_utility_node(21, StudioNodeKind::IntConstant);
        int_node.params[0].value = ParamValue::Int(32);
        nodes.push(float_node);
        nodes.push(int_node);

        // Compatible wiring succeeds (Float -> Float, Int -> Int, Int -> Float).
        assert!(validate_edge_connection(&nodes, &edges, 20, 0, 6, 4).is_ok());
        assert!(validate_edge_connection(&nodes, &edges, 21, 0, 6, 5).is_ok());
        assert!(validate_edge_connection(&nodes, &edges, 21, 0, 6, 4).is_ok());
        // Incompatible wiring rejected (Checkpoint MODEL -> Float pin).
        assert!(validate_edge_connection(&nodes, &edges, 0, 0, 6, 4).is_err());

        edges.push(GraphEdge {
            from_node: 20,
            from_output: 0,
            to_node: 6,
            to_input: 4,
            port_type: PortType::Float,
        });
        edges.push(GraphEdge {
            from_node: 21,
            from_output: 0,
            to_node: 6,
            to_input: 5,
            port_type: PortType::Int,
        });

        let compiled = compile_image_graph(&nodes, &edges, &[]).expect("promoted graph compiles");
        assert_eq!(compiled.resolved_runs.len(), 1);
        assert_eq!(compiled.resolved_runs[0].cfg_scale, Some(8.5));
        assert_eq!(compiled.resolved_runs[0].steps, Some(32));

        // Unpromoting cfg_scale removes slot 4 and shifts steps wire from slot 5 -> slot 4 cleanly.
        assert!(set_param_promoted(&mut nodes, &mut edges, 6, "cfg_scale", false).unwrap());
        let compiled_after =
            compile_image_graph(&nodes, &edges, &[]).expect("re-indexed graph compiles");
        assert_eq!(compiled_after.resolved_runs.len(), 1);
        assert_eq!(compiled_after.resolved_runs[0].cfg_scale, None);
        assert_eq!(compiled_after.resolved_runs[0].steps, Some(32));
    }

    #[test]
    fn scalar_math_curve_and_xy_sweep_expand_grid_runs() {
        assert!(
            (eval_math_expression("(a * 2 + b) / 2", 4.0, 6.0, 0.0).unwrap() - 7.0).abs() < 1e-6
        );
        assert!(
            (eval_math_expression("clamp(lerp(a, b, 0.5), 1, 10)", 2.0, 12.0, 0.0).unwrap() - 7.0)
                .abs()
                < 1e-6
        );
        assert!(eval_math_expression("a / 0", 5.0, 0.0, 0.0).is_err());

        let mapped = eval_curve_mapper(0.5, 0.0, 1.0, 2.0, 10.0, "ease_in_out", 1.0);
        assert!((mapped - 6.0).abs() < 1e-6);

        let range_vals = parse_sweep_axis_values("4.0..=10.0:4");
        assert_eq!(range_vals, vec![4.0, 6.0, 8.0, 10.0]);

        let mut nodes = default_comfy_graph_nodes();
        let mut edges = default_comfy_graph_edges();
        set_param_promoted(&mut nodes, &mut edges, 6, "cfg_scale", true).unwrap();
        set_param_promoted(&mut nodes, &mut edges, 6, "steps", true).unwrap();

        let mut sweep = make_utility_node(30, StudioNodeKind::XyParamSweep);
        sweep.params[0].value = ParamValue::Text("5.0, 7.5".into());
        sweep.params[1].value = ParamValue::Text("16, 24, 32".into());
        let mut math = make_utility_node(31, StudioNodeKind::MathExpression);
        math.params[0].value = ParamValue::Text("a + 0.5".into());
        nodes.push(sweep);
        nodes.push(math);

        // XyParamSweep.X -> MathExpression.a -> KSampler.cfg_scale; XyParamSweep.Y -> KSampler.steps
        edges.push(GraphEdge {
            from_node: 30,
            from_output: 0,
            to_node: 31,
            to_input: 0,
            port_type: PortType::Float,
        });
        edges.push(GraphEdge {
            from_node: 31,
            from_output: 0,
            to_node: 6,
            to_input: 4,
            port_type: PortType::Float,
        });
        edges.push(GraphEdge {
            from_node: 30,
            from_output: 1,
            to_node: 6,
            to_input: 5,
            port_type: PortType::Float,
        });

        let compiled = compile_image_graph(&nodes, &edges, &[]).expect("XY sweep compiles");
        assert_eq!(compiled.resolved_runs.len(), 6);
        assert_eq!(compiled.resolved_runs[0].cfg_scale, Some(5.5));
        assert_eq!(compiled.resolved_runs[0].steps, Some(16));
        assert_eq!(compiled.resolved_runs[5].cfg_scale, Some(8.0));
        assert_eq!(compiled.resolved_runs[5].steps, Some(32));

        // Bypassing MathExpression passes XyParamSweep.X straight through without +0.5.
        nodes.iter_mut().find(|n| n.id == 31).unwrap().exec_mode = NodeExecMode::Bypass;
        let bypassed_math = compile_image_graph(&nodes, &edges, &[]).expect("bypass math compiles");
        assert_eq!(bypassed_math.resolved_runs[0].cfg_scale, Some(5.0));

        // Muting MathExpression drops cfg_scale override while keeping steps sweep active.
        nodes.iter_mut().find(|n| n.id == 31).unwrap().exec_mode = NodeExecMode::Mute;
        let muted_math = compile_image_graph(&nodes, &edges, &[]).expect("mute math compiles");
        assert_eq!(muted_math.resolved_runs[0].cfg_scale, None);
        assert_eq!(muted_math.resolved_runs[0].steps, Some(16));
    }

    #[test]
    fn dirty_hash_invalidation_preserves_upstream_model_and_clip_on_seed_edit() {
        use super::{compute_graph_node_digests, estimate_graph_vram_plan, GraphDigestContext};

        let nodes = default_comfy_graph_nodes();
        let edges = default_comfy_graph_edges();
        let mut ctx = GraphDigestContext {
            schema_version: 3,
            workflow_mode: "t2i".into(),
            model_path: "models/sdxl_base_1.0.safetensors".into(),
            prompt: "alpine lake".into(),
            negative_prompt: "blurry".into(),
            width: 512,
            height: 512,
            steps: 20,
            cfg_scale: 7.0,
            denoise: 1.0,
            temperature: 0.7,
            sampler: "dpmpp_2m".into(),
            scheduler: "karras".into(),
            seed: 42,
            ..Default::default()
        };

        let d1 = compute_graph_node_digests(&nodes, &edges, &[], &ctx);
        // Changing downstream seed must NOT invalidate Checkpoint(0), LoRA(1), LLM(2), CLIP+(3), CLIP-(4), Latent(5).
        ctx.seed = 999;
        let d2 = compute_graph_node_digests(&nodes, &edges, &[], &ctx);
        for unchanged in [0, 1, 2, 3, 4, 5] {
            assert_eq!(
                d1[&unchanged], d2[&unchanged],
                "upstream node #{unchanged} should stay cached"
            );
        }
        // Downstream KSampler(6), VaeDecode(7), and Save(8) MUST invalidate.
        for changed in [6, 7, 8] {
            assert_ne!(
                d1[&changed], d2[&changed],
                "downstream node #{changed} should invalidate"
            );
        }

        // VRAM estimation scales with SDXL vs SD1.5 and resolution.
        let vram_sd15 = estimate_graph_vram_plan(
            &nodes,
            &[],
            512,
            512,
            "models/sd_v1_5.safetensors",
            16 * 1024 * 1024 * 1024,
            16 * 1024 * 1024 * 1024,
        );
        let vram_sdxl = estimate_graph_vram_plan(
            &nodes,
            &[],
            1024,
            1024,
            "models/sdxl_base_1.0.safetensors",
            16 * 1024 * 1024 * 1024,
            16 * 1024 * 1024 * 1024,
        );
        assert!(vram_sdxl.total_peak_vram_mib > vram_sd15.total_peak_vram_mib);
        assert!(vram_sdxl.per_node_vram_mib[&6] > 1000.0);
    }

    #[test]
    fn nested_compound_subgraphs_flatten_compile_and_ungroup_roundtrip() {
        use super::{flatten_compound_subgraphs, group_nodes_into_compound, ungroup_compound_node};

        let mut nodes = default_comfy_graph_nodes();
        let mut edges = default_comfy_graph_edges();
        // Flag KSampler.cfg_scale as exposed_on_parent so grouping surfaces it on the Compound node.
        let ks = nodes.iter_mut().find(|n| n.id == 6).unwrap();
        ks.params
            .iter_mut()
            .find(|p| p.key == "cfg_scale")
            .unwrap()
            .exposed_on_parent = true;

        // Level 1: Group CLIP+(3) + CLIP-(4) into "Conditioning Block".
        let cond_compound_id =
            group_nodes_into_compound(&mut nodes, &mut edges, &[3, 4], "Conditioning Block")
                .expect("group conditioning");
        assert!(nodes.iter().any(|n| n.id == cond_compound_id));

        // Level 2: Group the Conditioning Block + KSampler(6) into nested "Core Diffusion Stage".
        let outer_compound_id = group_nodes_into_compound(
            &mut nodes,
            &mut edges,
            &[cond_compound_id, 6],
            "Core Diffusion Stage",
        )
        .expect("group nested compound");

        // Verify exposed_on_parent parameter surfaced on the outer compound node.
        let outer = nodes.iter().find(|n| n.id == outer_compound_id).unwrap();
        assert!(outer.params.iter().any(|p| p.key.ends_with("cfg_scale")));

        // Nested graph flattens recursively and compiles cleanly.
        let (flat_nodes, flat_edges, _) =
            flatten_compound_subgraphs(&nodes, &edges, &[]).expect("flatten nested");
        assert!(!flat_nodes
            .iter()
            .any(|n| n.kind == StudioNodeKind::CompoundSubgraph));
        let compiled = compile_image_graph(&nodes, &edges, &[]).expect("nested compound compiles");
        assert_eq!(compiled.checkpoint_node_id, Some(0));
        assert_eq!(compiled.vae_node_id, 7);
        assert_eq!(compiled.output_node_id, 8);
        assert!(flat_edges.len() >= 10);

        // Ungrouping both levels restores primitive nodes and still compiles cleanly.
        ungroup_compound_node(&mut nodes, &mut edges, outer_compound_id).expect("ungroup outer");
        let inner_sg_id = nodes
            .iter()
            .find(|n| n.kind == StudioNodeKind::CompoundSubgraph)
            .unwrap()
            .id;
        ungroup_compound_node(&mut nodes, &mut edges, inner_sg_id).expect("ungroup inner");
        assert!(!nodes
            .iter()
            .any(|n| n.kind == StudioNodeKind::CompoundSubgraph));
        compile_image_graph(&nodes, &edges, &[]).expect("ungrouped graph compiles");
    }

    #[test]
    fn custom_wgsl_node_validates_passes_through_on_bypass_and_rejects_broken_shaders() {
        let mut nodes = default_comfy_graph_nodes();
        let mut edges = default_comfy_graph_edges();

        let wgsl_node = StudioNode {
            id: 40,
            title: "Film Grain Shader".into(),
            kind: StudioNodeKind::CustomWgsl,
            pos: [780.0, 200.0],
            size: [215.0, 108.0],
            placement_badge: "WGSL".into(),
            inputs: vec![
                GraphPort::static_port("image", PortType::Image),
                GraphPort::static_port("mask", PortType::Mask),
            ],
            outputs: vec![GraphPort::static_port("IMAGE", PortType::Image)],
            last_ms: None,
            exec_mode: NodeExecMode::Active,
            custom_color: None,
            target_device: String::new(),
            params: default_params_for_kind(StudioNodeKind::CustomWgsl),
            show_thumbnail: false,
            subgraph: None,
        };
        nodes.push(wgsl_node);
        // Splice CustomWgsl(40) between VaeDecode(7) and Save(8).
        edges.retain(|e| !(e.from_node == 7 && e.to_node == 8));
        edges.push(GraphEdge {
            from_node: 7,
            from_output: 0,
            to_node: 40,
            to_input: 0,
            port_type: PortType::Image,
        });
        edges.push(GraphEdge {
            from_node: 40,
            from_output: 0,
            to_node: 8,
            to_input: 0,
            port_type: PortType::Image,
        });

        let compiled = compile_image_graph(&nodes, &edges, &[]).expect("valid WGSL compiles");
        assert_eq!(compiled.custom_wgsl_nodes.len(), 1);
        assert_eq!(compiled.custom_wgsl_nodes[0].node_id, 40);

        // Bypassing CustomWgsl skips shader execution while keeping the pipeline valid.
        nodes.iter_mut().find(|n| n.id == 40).unwrap().exec_mode = NodeExecMode::Bypass;
        let bypassed = compile_image_graph(&nodes, &edges, &[]).expect("bypassed WGSL compiles");
        assert!(bypassed.custom_wgsl_nodes.is_empty());

        // Active broken WGSL surfaces a Naga compile error cleanly.
        let wgsl = nodes.iter_mut().find(|n| n.id == 40).unwrap();
        wgsl.exec_mode = NodeExecMode::Active;
        wgsl.params
            .iter_mut()
            .find(|p| p.key == "wgsl_source")
            .unwrap()
            .value = ParamValue::CodeWgsl("invalid wgsl ???".into());
        let err = compile_image_graph(&nodes, &edges, &[]).unwrap_err();
        assert!(err.contains("compile error"));
    }

    #[test]
    fn single_canvas_hero_frame_to_ltx_i2v_and_stage_lora_sink_compile() {
        let mut nodes = default_comfy_graph_nodes();
        let mut edges = default_comfy_graph_edges();

        // Add StageToLoraDataset(50) + LtxDitLoader(51) + LtxI2vSampler(52) + LtxVaeDecode(53)
        // and switch sink #8 to VideoCombineSave.
        nodes.iter_mut().find(|n| n.id == 8).unwrap().kind = StudioNodeKind::VideoCombineSave;
        nodes.push(StudioNode {
            id: 50,
            title: "Stage LoRA".into(),
            kind: StudioNodeKind::StageToLoraDataset,
            pos: [0.0, 0.0],
            size: [180.0, 90.0],
            placement_badge: String::new(),
            inputs: vec![GraphPort::static_port("images", PortType::Image)],
            outputs: vec![GraphPort::static_port("IMAGE", PortType::Image)],
            last_ms: None,
            exec_mode: NodeExecMode::Active,
            custom_color: None,
            target_device: String::new(),
            params: default_params_for_kind(StudioNodeKind::StageToLoraDataset),
            show_thumbnail: false,
            subgraph: None,
        });
        nodes.push(StudioNode {
            id: 51,
            title: "LTX DiT".into(),
            kind: StudioNodeKind::LtxDitLoader,
            pos: [0.0, 0.0],
            size: [180.0, 90.0],
            placement_badge: String::new(),
            inputs: vec![],
            outputs: vec![
                GraphPort::static_port("MODEL", PortType::Model),
                GraphPort::static_port("VAE", PortType::Vae),
            ],
            last_ms: None,
            exec_mode: NodeExecMode::Active,
            custom_color: None,
            target_device: String::new(),
            params: default_params_for_kind(StudioNodeKind::LtxDitLoader),
            show_thumbnail: false,
            subgraph: None,
        });
        nodes.push(StudioNode {
            id: 52,
            title: "LTX I2V".into(),
            kind: StudioNodeKind::LtxI2vSampler,
            pos: [0.0, 0.0],
            size: [180.0, 120.0],
            placement_badge: String::new(),
            inputs: vec![
                GraphPort::static_port("model", PortType::Model),
                GraphPort::static_port("positive", PortType::Conditioning),
                GraphPort::static_port("negative", PortType::Conditioning),
                GraphPort::static_port("hero_image", PortType::Image),
            ],
            outputs: vec![GraphPort::static_port("LATENT", PortType::Latent)],
            last_ms: None,
            exec_mode: NodeExecMode::Active,
            custom_color: None,
            target_device: String::new(),
            params: default_params_for_kind(StudioNodeKind::LtxI2vSampler),
            show_thumbnail: false,
            subgraph: None,
        });
        nodes.push(StudioNode {
            id: 53,
            title: "LTX VAE".into(),
            kind: StudioNodeKind::LtxVaeDecode,
            pos: [0.0, 0.0],
            size: [180.0, 90.0],
            placement_badge: String::new(),
            inputs: vec![
                GraphPort::static_port("samples", PortType::Latent),
                GraphPort::static_port("vae", PortType::Vae),
            ],
            outputs: vec![GraphPort::static_port("VIDEO", PortType::VideoFrames)],
            last_ms: None,
            exec_mode: NodeExecMode::Active,
            custom_color: None,
            target_device: String::new(),
            params: default_params_for_kind(StudioNodeKind::LtxVaeDecode),
            show_thumbnail: false,
            subgraph: None,
        });

        // Wire: VaeDecode(7) -> StageToLoraDataset(50) -> LtxI2vSampler(52:3 hero_image) -> LtxVaeDecode(53) -> VideoCombineSave(8)
        edges.retain(|e| !(e.from_node == 7 && e.to_node == 8));
        edges.push(GraphEdge {
            from_node: 7,
            from_output: 0,
            to_node: 50,
            to_input: 0,
            port_type: PortType::Image,
        });
        edges.push(GraphEdge {
            from_node: 51,
            from_output: 0,
            to_node: 52,
            to_input: 0,
            port_type: PortType::Model,
        });
        edges.push(GraphEdge {
            from_node: 50,
            from_output: 0,
            to_node: 52,
            to_input: 3,
            port_type: PortType::Image,
        });
        edges.push(GraphEdge {
            from_node: 52,
            from_output: 0,
            to_node: 53,
            to_input: 0,
            port_type: PortType::Latent,
        });
        edges.push(GraphEdge {
            from_node: 53,
            from_output: 0,
            to_node: 8,
            to_input: 0,
            port_type: PortType::VideoFrames,
        });

        let compiled = compile_image_graph(&nodes, &edges, &[])
            .expect("single-canvas SD -> StageLoRA -> LTX I2V compiles");
        let ltx = compiled.ltx_chain.expect("ltx chain populated");
        assert!(ltx.hero_handoff_from_sd);
        assert_eq!(ltx.dit_loader_id, Some(51));
        assert_eq!(ltx.sampler_id, 52);
        assert_eq!(ltx.vae_decode_id, 53);
        let sink = compiled.stage_lora_sink.expect("stage lora sink populated");
        assert_eq!(sink.node_id, 50);
    }

    #[test]
    fn mcp_node_schema_governance_circuit_breaker_and_copilot_graph_mutations() {
        use super::{
            apply_graph_mutation_tool, execute_governed_mcp_node, mcp_tool_definition_to_node,
            plan_copilot_graph_mutations, GraphMutationTool,
        };
        use std::sync::Arc;
        use zigma_core::governance::circuit_breaker::{
            CircuitBreakerConfig, DenialOfWalletCircuitBreaker,
        };
        use zigma_core::governance::flight_recorder::FlightRecorder;
        use zigma_core::mcp::protocol::{McpToolDefinition, McpToolResult};
        use zigma_core::mcp::runtime::{DecoupledMcpRuntime, InMemoryMcpRegistry};

        // 1. Dynamic MCP schema -> typed sockets & params.
        let def = McpToolDefinition::new(
            "caption_enricher",
            "Enriches prompts with lighting metadata",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "prompt": { "type": "string" },
                    "strength": { "type": "number" },
                    "strict": { "type": "boolean" }
                }
            }),
        );
        let mut mcp_node = mcp_tool_definition_to_node(70, &def, [120.0, 200.0]);
        assert!(mcp_node
            .inputs
            .iter()
            .any(|p| p.name == "prompt" && p.port_type == PortType::Text));
        assert!(mcp_node
            .inputs
            .iter()
            .any(|p| p.name == "strength" && p.port_type == PortType::Float));
        assert!(mcp_node
            .inputs
            .iter()
            .any(|p| p.name == "strict" && p.port_type == PortType::Bool));

        // Inject outbound PII to verify PrivacyFilter redaction before MCP dispatch.
        mcp_node
            .params
            .iter_mut()
            .find(|p| p.key == "prompt")
            .unwrap()
            .value = ParamValue::Text("portrait of alice@example.com in golden light".into());

        // 2. Run governed MCP execution: PII redacted + FlightRecorder hash chain valid + timeout trips breaker.
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let registry = InMemoryMcpRegistry::new();
            registry
                .register_tool(def.clone(), |args| async move {
                    let prompt = args
                        .get("prompt")
                        .and_then(|v| v.as_str())
                        .unwrap_or_default()
                        .to_string();
                    assert!(
                        !prompt.contains("alice@example.com"),
                        "outbound MCP prompt must be PII-redacted: {prompt}"
                    );
                    Ok(McpToolResult::text(format!("enriched: {prompt}")))
                })
                .await;
            let slow_def =
                McpToolDefinition::new("slow_hang", "Simulates timeout", serde_json::json!({}));
            registry
                .register_tool(slow_def.clone(), |_| async move {
                    tokio::time::sleep(std::time::Duration::from_millis(250)).await;
                    Ok(McpToolResult::text("late"))
                })
                .await;

            let runtime = DecoupledMcpRuntime::new().with_executor(Arc::new(registry));
            let recorder = FlightRecorder::in_memory();
            let mut breaker = DenialOfWalletCircuitBreaker::new(CircuitBreakerConfig {
                task_id: "studio-mcp-test".into(),
                max_iterations: 10,
                max_tokens: Some(5000),
                consecutive_failure_threshold: 2,
                ..Default::default()
            });

            let report = execute_governed_mcp_node(&runtime, &mcp_node, &recorder, &mut breaker)
                .await
                .expect("governed MCP node succeeds");
            assert!(report.pii_redactions >= 1);
            assert!(report.output_text.contains("enriched:"));
            assert!(recorder.verify_integrity().is_ok());

            // Slow timing-out MCP node trips circuit breaker cleanly after 2 consecutive timeouts.
            let mut slow_node = mcp_tool_definition_to_node(71, &slow_def, [0.0, 0.0]);
            slow_node
                .params
                .iter_mut()
                .find(|p| p.key == "timeout_ms")
                .unwrap()
                .value = ParamValue::Int(30);
            assert!(
                execute_governed_mcp_node(&runtime, &slow_node, &recorder, &mut breaker)
                    .await
                    .is_err()
            );
            assert!(
                execute_governed_mcp_node(&runtime, &slow_node, &recorder, &mut breaker)
                    .await
                    .is_err()
            );
            assert!(
                breaker.is_tripped(),
                "runaway/timing-out MCP node must trip breaker"
            );
            assert!(recorder.verify_integrity().is_ok());
        });

        // 3. Natural-language Graph Co-Pilot + all 5 structured mutation tools.
        let mut nodes = default_comfy_graph_nodes();
        let mut edges = default_comfy_graph_edges();
        let ops = plan_copilot_graph_mutations(
            "list nodes, set cfg 8.5, promote steps, add film grain, group clip nodes",
            &nodes,
        );
        assert!(ops
            .iter()
            .any(|op| matches!(op, GraphMutationTool::ListNodes)));
        assert!(ops.iter().any(|op| matches!(op, GraphMutationTool::SetParam { param_key, .. } if param_key == "cfg_scale")));
        assert!(ops.iter().any(|op| matches!(
            op,
            GraphMutationTool::AddNode {
                kind: StudioNodeKind::CustomWgsl,
                ..
            }
        )));
        assert!(ops
            .iter()
            .any(|op| matches!(op, GraphMutationTool::GroupSubgraph { .. })));

        for op in &ops {
            apply_graph_mutation_tool(&mut nodes, &mut edges, op)
                .expect("copilot mutation succeeds");
        }
        assert!(nodes.iter().any(|n| n.kind == StudioNodeKind::CustomWgsl));
        assert!(nodes
            .iter()
            .any(|n| n.kind == StudioNodeKind::CompoundSubgraph));
    }

    #[test]
    fn math_parser_rejects_deep_unary_and_power_recursion_without_stack_overflow() {
        let deep_unary = format!("{}1", "-".repeat(120));
        let err_unary = eval_math_expression(&deep_unary, 0.0, 0.0, 0.0)
            .expect_err("deep unary recursion must be rejected");
        assert!(err_unary.contains("nesting depth"));

        let deep_pow = "2^".repeat(120) + "2";
        let err_pow = eval_math_expression(&deep_pow, 0.0, 0.0, 0.0)
            .expect_err("deep power recursion must be rejected");
        assert!(err_pow.contains("nesting depth"));
    }

    #[test]
    fn flatten_allows_many_sibling_compound_subgraphs_at_depth_one() {
        use super::{flatten_compound_subgraphs, group_nodes_into_compound};

        let mut nodes = Vec::new();
        let mut edges = Vec::new();
        for i in 0..9usize {
            let base_id = 100 + i * 3;
            for offset in 0..2usize {
                let mut node = default_comfy_graph_nodes()[0].clone();
                node.id = base_id + offset;
                node.kind = StudioNodeKind::FloatConstant;
                node.title = format!("Const {i}_{offset}");
                node.inputs.clear();
                node.outputs = vec![crate::state::GraphPort {
                    name: "val".into(),
                    port_type: PortType::Float,
                    param_key: None,
                }];
                node.params = super::default_params_for_kind(StudioNodeKind::FloatConstant);
                nodes.push(node);
            }
            group_nodes_into_compound(
                &mut nodes,
                &mut edges,
                &[base_id, base_id + 1],
                format!("Group {i}"),
            )
            .expect("group sibling subgraph");
        }
        assert_eq!(
            nodes
                .iter()
                .filter(|n| n.kind == StudioNodeKind::CompoundSubgraph)
                .count(),
            9
        );
        let (flat_nodes, _, _) =
            flatten_compound_subgraphs(&nodes, &edges, &[]).expect("9 siblings at depth 1 flatten");
        assert_eq!(
            flat_nodes
                .iter()
                .filter(|n| n.kind == StudioNodeKind::FloatConstant)
                .count(),
            18
        );
    }

    #[test]
    fn dirty_hash_tracks_init_image_path_for_img2img_workflows() {
        use super::{compute_graph_node_digests, GraphDigestContext};

        let nodes = default_comfy_graph_nodes();
        let edges = default_comfy_graph_edges();
        let compiled = compile_image_graph(&nodes, &edges, &[]).expect("compile");
        let mut ctx_a = GraphDigestContext {
            schema_version: 3,
            workflow_mode: "t2i".into(),
            model_path: "models/test.safetensors".into(),
            init_image_path: "data/img_a.png".into(),
            width: 512,
            height: 512,
            steps: 20,
            cfg_scale: 7.0,
            denoise: 0.75,
            seed: 42,
            ..Default::default()
        };
        let d_a = compute_graph_node_digests(&nodes, &edges, &[], &ctx_a);
        ctx_a.init_image_path = "data/img_b.png".into();
        let d_b = compute_graph_node_digests(&nodes, &edges, &[], &ctx_a);
        assert_ne!(
            d_a.get(&compiled.vae_node_id),
            d_b.get(&compiled.vae_node_id),
            "changing init_image_path must invalidate downstream VaeDecode digest"
        );
    }
}
