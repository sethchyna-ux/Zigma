use burn::tensor::Device;
use std::collections::HashMap;
use zigma_core::training::{
    autodiff::{self, values, DifferentiableModel},
    *,
};
fn config() -> TransformerConfig {
    TransformerConfig {
        vocab_size: 8,
        d_model: 8,
        num_layers: 2,
        num_heads: 2,
        num_kv_heads: 2,
        d_ff: 12,
        max_seq_len: 8,
        ..Default::default()
    }
}
fn near(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len());
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() <= tol * (1.0 + b.abs()),
            "{i}: {a} != {b}"
        );
    }
}
#[test]
fn forward_and_gradients_match_numerical_reference() {
    let cfg = config();
    let model = TransformerLm::new_seeded(cfg.clone(), 7);
    let weights = model.export_weights();
    let tokens = [1, 2, 1, 3];
    let targets = [2, 1, 3, 2];
    let graph = DifferentiableModel::new(&cfg, &weights, Device::flex()).unwrap();
    let logits = graph.head(graph.layers(graph.embeddings(&tokens), 0, 2));
    near(
        &values(logits.clone()).unwrap(),
        &model.forward(&tokens),
        2e-5,
    );
    let gradients = graph.gradients(graph.loss(logits, &targets)).unwrap();
    assert_eq!(gradients.len(), weights.len());
    near(&gradients["token_embeddings"][7 * 8..8 * 8], &[0.0; 8], 0.0);
    // Sample the largest derivative in every tensor, including both attention/MLP blocks.
    for (name, grad) in &gradients {
        let (index, &analytic) = grad
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .unwrap();
        let mut perturbed = weights.clone();
        let epsilon = 1e-3;
        let mut losses = Vec::new();
        for direction in [1.0, -1.0] {
            perturbed.get_mut(name).unwrap()[index] = weights[name][index] + direction * epsilon;
            let g = DifferentiableModel::new(&cfg, &perturbed, Device::flex()).unwrap();
            let l = g.loss(g.head(g.layers(g.embeddings(&tokens), 0, 2)), &targets);
            losses.push(values(l).unwrap()[0]);
        }
        let numeric = (losses[0] - losses[1]) / (2.0 * epsilon);
        assert!(
            (analytic - numeric).abs() < 0.003 + 0.03 * numeric.abs(),
            "{name}: analytic={analytic} numerical={numeric}"
        );
    }
}
#[test]
fn split_backward_and_update_match_local() {
    let cfg = config();
    let model = TransformerLm::new_seeded(cfg.clone(), 8);
    let weights = model.export_weights();
    let tokens = [1, 2, 3, 1];
    let targets = [2, 3, 1, 2];
    let local = DifferentiableModel::new(&cfg, &weights, Device::flex()).unwrap();
    let local_loss = local.loss(
        local.head(local.layers(local.embeddings(&tokens), 0, 2)),
        &targets,
    );
    let expected_loss = values(local_loss.clone()).unwrap()[0];
    let gradients = local.gradients(local_loss).unwrap();
    let coordinator = DifferentiableModel::new(&cfg, &weights, Device::flex()).unwrap();
    let boundary = coordinator.layers(coordinator.embeddings(&tokens), 0, 1);
    let mut worker = zigma_core::training::distributed::DistributedStageWorker::new(
        "test",
        cfg.clone(),
        1,
        2,
        0.001,
        0.01,
    );
    worker.load_weights(&weights);
    let (loss, upstream) = worker
        .step(&values(boundary.clone()).unwrap(), &targets, tokens.len())
        .unwrap();
    near(&[loss], &[expected_loss], 1e-5);
    let stage1 = coordinator
        .gradients((boundary * coordinator.tensor(&upstream, 4, 8)).sum())
        .unwrap();
    let mut actual = weights.clone();
    let mut m = HashMap::new();
    let mut v = HashMap::new();
    let opt = TrainerConfig {
        learning_rate: 0.001,
        ..Default::default()
    };
    autodiff::adamw(&mut actual, &stage1, &mut m, &mut v, &opt, 0).unwrap();
    actual.extend(worker.export_weights());
    let mut expected = weights;
    autodiff::adamw(
        &mut expected,
        &gradients,
        &mut HashMap::new(),
        &mut HashMap::new(),
        &opt,
        0,
    )
    .unwrap();
    for (name, w) in expected {
        near(&actual[&name], &w, 2e-5);
    }
}
#[test]
fn learns_and_resumes_exactly() {
    let root = std::env::temp_dir().join(format!("zigma-correct-{}", uuid::Uuid::new_v4()));
    let opt = TrainerConfig {
        max_steps: 40,
        seq_len: 4,
        learning_rate: 0.01,
        checkpoint_interval_steps: 20,
        ..Default::default()
    };
    let mut full = Trainer::new(
        TransformerLm::new_seeded(config(), 9),
        opt.clone(),
        root.join("full"),
    )
    .unwrap();
    let mut data = SyntheticTokenDataset::new(128, 8);
    let initial = full
        .model
        .compute_loss_and_grad(&full.model.forward(&[5, 4, 3, 2]), &[4, 3, 2, 1])
        .0;
    assert!(matches!(
        full.train(&mut data),
        TrainExitStatus::Completed { .. }
    ));
    let final_loss = full
        .model
        .compute_loss_and_grad(&full.model.forward(&[5, 4, 3, 2]), &[4, 3, 2, 1])
        .0;
    assert!(
        final_loss < initial * 0.75,
        "initial={initial},final={final_loss}"
    );
    let mut first_opt = opt.clone();
    first_opt.max_steps = 20;
    let mut first = Trainer::new(
        TransformerLm::new_seeded(config(), 9),
        first_opt,
        root.join("split"),
    )
    .unwrap();
    let mut first_data = SyntheticTokenDataset::new(128, 8);
    assert!(matches!(
        first.train(&mut first_data),
        TrainExitStatus::Completed { .. }
    ));
    let path = root.join("split/step_00000020");
    let dest = root.join("resumed");
    let mut resumed = Trainer::resume_from(&path, opt, &dest).unwrap();
    let mut resumed_data = SyntheticTokenDataset::new(128, 8);
    assert!(matches!(
        resumed.train(&mut resumed_data),
        TrainExitStatus::Completed { .. }
    ));
    assert_eq!(full.model.export_weights(), resumed.model.export_weights());
    assert_eq!(full.optimizer_m, resumed.optimizer_m);
    assert_eq!(full.optimizer_v, resumed.optimizer_v);
    assert_eq!(data.cursor(), resumed_data.cursor());
    assert_eq!(data.next_batch(4), resumed_data.next_batch(4));
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
#[ignore = "requires hardware Burn/WGPU autodiff; run on Metal/Vulkan CI"]
fn gpu_autodiff_matches_cpu() {
    // The original 8-wide toy model missed the 66-bindings failure at width 64.
    let micro = TransformerConfig::micro_config();
    let wider = TransformerConfig {
        d_model: 128,
        num_heads: 8,
        num_kv_heads: 8,
        d_ff: 256,
        ..micro.clone()
    };
    for cfg in [micro, wider] {
        let model = TransformerLm::new_seeded(cfg.clone(), 7);
        let weights = model.export_weights();
        let tokens = [1, 2, 1, 3, 4, 2, 1, 5];
        let targets = [2, 1, 3, 4, 2, 1, 5, 2];
        let cpu = DifferentiableModel::new(&cfg, &weights, Device::flex()).unwrap();
        let logits = cpu.head(cpu.layers(cpu.embeddings(&tokens), 0, cfg.num_layers));
        let reference = values(logits.clone()).unwrap();
        near(&reference, &model.forward(&tokens), 5e-5);
        let expected = cpu.gradients(cpu.loss(logits, &targets)).unwrap();
        let gpu =
            DifferentiableModel::new(&cfg, &weights, Device::wgpu(Default::default())).unwrap();
        let logits = gpu.head(gpu.layers(gpu.embeddings(&tokens), 0, cfg.num_layers));
        near(&values(logits.clone()).unwrap(), &reference, 0.002);
        let actual = gpu.gradients(gpu.loss(logits, &targets)).unwrap();
        assert_eq!(actual.len(), expected.len());
        for (name, grad) in expected {
            near(&actual[&name], &grad, 0.003);
        }
    }
}

#[test]
fn batched_rope_and_attention_preserve_multiple_head_layouts() {
    for (width, heads) in [(8, 4), (64, 2), (128, 8)] {
        let cfg = TransformerConfig {
            d_model: width,
            num_heads: heads,
            num_kv_heads: heads,
            d_ff: width * 2,
            ..TransformerConfig::micro_config()
        };
        let model = TransformerLm::new_seeded(cfg.clone(), 7);
        let tokens = [1, 2, 3, 4, 3, 2, 1, 5];
        let graph =
            DifferentiableModel::new(&cfg, &model.export_weights(), Device::flex()).unwrap();
        let actual =
            values(graph.head(graph.layers(graph.embeddings(&tokens), 0, cfg.num_layers))).unwrap();
        near(&actual, &model.forward(&tokens), 5e-5);
    }
}
