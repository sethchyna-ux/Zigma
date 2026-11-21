use burn::tensor::Device;
use std::collections::HashMap;
use zigma_core::training::autodiff::{
    self, clip_grad_norm, compute_grad_clip_scale, grad_norm_sq, scale_gradients, values,
    DifferentiableModel, Weights,
};
use zigma_core::training::{
    distributed::DistributedStageWorker, TrainerConfig, TransformerConfig, TransformerLm,
};

#[test]
fn clipping_bounds_combined_norm_and_preserves_direction() {
    let mut gradients = Weights::from([
        ("first".into(), vec![3.0]),
        ("second".into(), vec![4.0, 0.0]),
    ]);
    assert_eq!(clip_grad_norm(&mut gradients, 1.0), 5.0);
    assert!((gradients["first"][0] - 0.6).abs() < 1e-6);
    assert!((gradients["second"][0] - 0.8).abs() < 1e-6);
    let before = gradients.clone();
    clip_grad_norm(&mut gradients, 2.0);
    assert_eq!(gradients, before);
}

#[test]
fn distributed_stage_norms_clip_globally_not_per_stage() {
    let mut stage1 = Weights::from([("stage1.weight".into(), vec![3.0])]);
    let mut stage2 = Weights::from([("stage2.weight".into(), vec![4.0, 0.0])]);

    let global_norm = (grad_norm_sq(&stage1) + grad_norm_sq(&stage2)).sqrt();
    assert!((global_norm - 5.0).abs() < 1e-12);
    let scale = compute_grad_clip_scale(global_norm, 1.0);
    assert!((f64::from(scale) - 0.2).abs() < 1e-6);

    scale_gradients(&mut stage1, scale);
    scale_gradients(&mut stage2, scale);
    let combined_norm = (grad_norm_sq(&stage1) + grad_norm_sq(&stage2)).sqrt();
    assert!(
        (combined_norm - 1.0).abs() < 1e-6,
        "global clipping must yield combined norm 1.0, got {combined_norm}"
    );
    assert!((stage1["stage1.weight"][0] - 0.6).abs() < 1e-6);
    assert!((stage2["stage2.weight"][0] - 0.8).abs() < 1e-6);
}

fn near(actual: &[f32], reference: &[f32], tol: f32) {
    assert_eq!(actual.len(), reference.len());
    for (idx, (&a, &r)) in actual.iter().zip(reference).enumerate() {
        assert!(
            a.is_finite() && r.is_finite() && (a - r).abs() <= tol * (1.0 + r.abs()),
            "mismatch at {idx}: split={a} ref={r}"
        );
    }
}

#[tokio::test]
async fn split_and_unsplit_match_under_global_clipping() {
    let cfg = TransformerConfig {
        vocab_size: 8,
        d_model: 8,
        num_layers: 2,
        num_heads: 2,
        num_kv_heads: 2,
        d_ff: 12,
        max_seq_len: 8,
        ..Default::default()
    };

    for micro_batches in [1usize, 2] {
        let model = TransformerLm::new_seeded(cfg.clone(), 13);
        let init_weights = model.export_weights();
        let opt_cfg = TrainerConfig {
            learning_rate: 1e-3,
            weight_decay: 0.01,
            grad_clip_norm: 0.5,
            ..Default::default()
        };

        let batches: Vec<([u32; 4], [u32; 4])> = if micro_batches == 1 {
            vec![([1, 2, 3, 4], [2, 3, 4, 5])]
        } else {
            vec![([1, 2, 3, 4], [2, 3, 4, 5]), ([5, 4, 3, 2], [4, 3, 2, 1])]
        };

        // 1) Unsplit full-model reference with accumulated gradients + clip_grad_norm(0.5) + adamw
        let local_graph = DifferentiableModel::new(&cfg, &init_weights, Device::flex()).unwrap();
        let mut ref_grads: Weights = HashMap::new();
        for (tokens, targets) in &batches {
            let logits = local_graph.head(local_graph.layers(
                local_graph.embeddings(tokens),
                0,
                cfg.num_layers,
            ));
            let g = local_graph
                .gradients(local_graph.loss(logits, targets))
                .unwrap();
            for (name, vals) in g {
                let acc = ref_grads
                    .entry(name)
                    .or_insert_with(|| vec![0.0; vals.len()]);
                for (dst, val) in acc.iter_mut().zip(vals) {
                    *dst += val;
                }
            }
        }
        for vals in ref_grads.values_mut() {
            for v in vals {
                *v /= micro_batches as f32;
            }
        }
        let ref_norm = clip_grad_norm(&mut ref_grads, opt_cfg.grad_clip_norm);
        assert!(
            ref_norm > opt_cfg.grad_clip_norm,
            "test must exercise active clipping (norm={ref_norm})"
        );
        let mut ref_weights = init_weights.clone();
        let mut ref_m = HashMap::new();
        let mut ref_v = HashMap::new();
        autodiff::adamw(
            &mut ref_weights,
            &ref_grads,
            &mut ref_m,
            &mut ref_v,
            &opt_cfg,
            0,
        )
        .unwrap();

        // 2) Split stage-1 coordinator (0..1) + stage-2 DistributedStageWorker (1..2)
        let coord_graph = DifferentiableModel::new_for_stage(
            &cfg,
            &init_weights,
            Device::flex(),
            0..1,
            true,
            false,
        )
        .unwrap();
        let mut worker = DistributedStageWorker::new("clip-parity", cfg.clone(), 1, 2, 1e-3, 0.01);
        worker.optimizer_config = opt_cfg.clone();
        worker.load_weights(&init_weights);

        let mut split_stage1_grads: Weights = HashMap::new();
        for (tokens, targets) in &batches {
            let hidden = coord_graph.layers(coord_graph.embeddings(tokens), 0, 1);
            let boundary = values(hidden.clone()).unwrap();
            let (_loss, grad_act) = worker
                .step_async_with_commit(&boundary, targets, tokens.len(), false)
                .await
                .unwrap();
            let upstream = coord_graph.tensor(&grad_act, tokens.len(), cfg.d_model);
            let g = coord_graph.gradients((hidden * upstream).sum()).unwrap();
            for (name, vals) in g {
                let acc = split_stage1_grads
                    .entry(name)
                    .or_insert_with(|| vec![0.0; vals.len()]);
                for (dst, val) in acc.iter_mut().zip(vals) {
                    *dst += val;
                }
            }
        }
        for vals in split_stage1_grads.values_mut() {
            for v in vals {
                *v /= micro_batches as f32;
            }
        }

        let prep = worker.prepare_pending_gradients().unwrap();
        assert!(prep.gradients_finite);
        assert_eq!(prep.pending_steps, micro_batches);

        let global_norm = (grad_norm_sq(&split_stage1_grads) + prep.grad_norm_sq).sqrt();
        assert!(
            (global_norm - ref_norm).abs() <= 1e-5 * (1.0 + ref_norm),
            "micro_batches={micro_batches}: split norm {global_norm} != ref norm {ref_norm}"
        );
        let clip_scale = compute_grad_clip_scale(global_norm, opt_cfg.grad_clip_norm);

        scale_gradients(&mut split_stage1_grads, clip_scale);
        worker
            .commit_pending_gradients_with_scale(Some(clip_scale))
            .unwrap();

        let mut split_coord_weights = init_weights.clone();
        let mut split_m = HashMap::new();
        let mut split_v = HashMap::new();
        autodiff::adamw(
            &mut split_coord_weights,
            &split_stage1_grads,
            &mut split_m,
            &mut split_v,
            &opt_cfg,
            0,
        )
        .unwrap();

        let worker_weights = worker.export_weights();
        for (name, expected_w) in &ref_weights {
            let actual_w = worker_weights
                .get(name)
                .unwrap_or_else(|| &split_coord_weights[name]);
            near(actual_w, expected_w, 2e-5);
        }
        for (name, expected_m) in &ref_m {
            let actual_m = worker
                .optimizer_m
                .get(name)
                .unwrap_or_else(|| &split_m[name]);
            near(actual_m, expected_m, 2e-5);
        }
        for (name, expected_v) in &ref_v {
            let actual_v = worker
                .optimizer_v
                .get(name)
                .unwrap_or_else(|| &split_v[name]);
            near(actual_v, expected_v, 2e-5);
        }
    }
}
