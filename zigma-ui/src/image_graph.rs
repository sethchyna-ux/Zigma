use crate::state::{GraphEdge, PortType, StudioNode, StudioNodeKind};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Deterministic execution plan compiled from the Image Studio node/edge DAG.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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
}

/// Validates node connectivity and bypass flags in the Image Studio graph and compiles
/// them into an executable plan. Disconnecting or bypassing nodes changes execution
/// behavior or produces an explicit validation error.
pub fn compile_image_graph(
    nodes: &[StudioNode],
    edges: &[GraphEdge],
    bypassed: &[usize],
) -> Result<CompiledImageGraph, String> {
    let bypassed_set: HashSet<usize> = bypassed.iter().copied().collect();
    let is_bypassed = |id: usize| bypassed_set.contains(&id);

    let find_node = |id: usize| -> Result<&StudioNode, String> {
        nodes
            .iter()
            .find(|n| n.id == id)
            .ok_or_else(|| format!("Graph references missing node #{id}"))
    };

    let incoming_edge = |to_node: usize, to_input: usize, port: PortType| -> Option<&GraphEdge> {
        edges
            .iter()
            .rfind(|e| e.to_node == to_node && e.to_input == to_input && e.port_type == port)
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
    let save_to_disk = !is_bypassed(sink.id);

    // sink(0: images) <- VaeDecode
    let img_edge = incoming_edge(sink.id, 0, PortType::Image)
        .ok_or_else(|| format!("Output node '{}' has no connected IMAGE input", sink.title))?;
    let vae_node = find_node(img_edge.from_node)?;
    if vae_node.kind != StudioNodeKind::VaeDecode {
        return Err(format!(
            "Output node '{}' expects VAE Decode on its IMAGE input, got '{}'",
            sink.title, vae_node.title
        ));
    }
    if is_bypassed(vae_node.id) {
        return Err(format!(
            "Required VAE Decode node '{}' cannot be bypassed",
            vae_node.title
        ));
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
    if is_bypassed(sampler_node.id) {
        return Err(format!(
            "Required KSampler node '{}' cannot be bypassed",
            sampler_node.title
        ));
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
    if is_bypassed(latent_node.id) {
        return Err(format!(
            "Required latent source node '{}' cannot be bypassed",
            latent_node.title
        ));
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
            match node.kind {
                StudioNodeKind::CheckpointLoader => {
                    if is_bypassed(node.id) {
                        return Err(format!(
                            "CheckpointLoader '{}' cannot be bypassed",
                            node.title
                        ));
                    }
                    active_loras.reverse();
                    return Ok((node.id, active_loras, active_motion_module));
                }
                StudioNodeKind::LoraPatcher => {
                    if !is_bypassed(node.id) {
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
                    if !is_bypassed(node.id) {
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
        let mut execution_order = Vec::new();
        if let Some(c) = ckpt_id {
            execution_order.push(c);
        }
        execution_order.extend(&lora_ids);
        if let Some(m) = motion_id {
            execution_order.push(m);
        }
        execution_order.extend([latent_node.id, sampler_node.id, vae_node.id, sink.id]);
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
        });
    }

    // VaeDecode(1: vae) <- CheckpointLoader
    let vae_edge = incoming_edge(vae_node.id, 1, PortType::Vae)
        .ok_or_else(|| "VAE Decode has no connected VAE input from CheckpointLoader".to_string())?;
    let vae_ckpt = find_node(vae_edge.from_node)?;
    if vae_ckpt.kind != StudioNodeKind::CheckpointLoader || is_bypassed(vae_ckpt.id) {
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
    if pos_node.kind != StudioNodeKind::ClipTextEncodePos || is_bypassed(pos_node.id) {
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

    // Optional prompt expander edge: ClipTextEncodePos(1: text) <- ZigmaLlmExpander
    let llm_expander_node_id =
        if let Some(text_edge) = incoming_edge(pos_node.id, 1, PortType::PromptText) {
            let text_node = find_node(text_edge.from_node)?;
            if text_node.kind != StudioNodeKind::ZigmaLlmExpander {
                return Err(format!(
                    "CLIP Text Encode (+) text input expects Zigma LLM Prompt Expander, got '{}'",
                    text_node.title
                ));
            }
            (!is_bypassed(text_node.id)).then_some(text_node.id)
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
        if is_bypassed(neg_node.id) {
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

    let mut execution_order = vec![model_ckpt_id];
    execution_order.extend(&model_lora_ids);
    if let Some(motion_id) = model_motion_id {
        execution_order.push(motion_id);
    }
    if let Some(llm_id) = llm_expander_node_id {
        execution_order.push(llm_id);
    }
    execution_order.push(pos_node.id);
    if let Some(neg_id) = clip_neg_node_id {
        execution_order.push(neg_id);
    }
    execution_order.push(latent_node.id);
    execution_order.push(sampler_node.id);
    execution_order.push(vae_node.id);
    execution_order.push(sink.id);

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
    })
}

#[cfg(test)]
mod tests {
    use super::compile_image_graph;
    use crate::state::{
        default_comfy_graph_edges, default_comfy_graph_nodes, default_comfy_video_graph_edges,
        default_comfy_video_graph_nodes, GraphEdge, PortType, StudioNode, StudioNodeKind,
    };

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
}
