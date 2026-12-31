use crate::commands::plan::validate_plan_link_budget;
use crate::commands::probe::error_metrics;
use crate::telemetry::{normalize_sha256_digest, verify_dataset_sha256};
use zigma_core::compute::{
    GpuDevice, InterconnectLink, InterconnectTopology, InterconnectType, ModelSpec,
    MultiGpuPlanner, SplitMode,
};

#[test]
fn reports_kernel_error_metrics() {
    let (max_abs, mean_abs, relative_l2) = error_metrics(&[1.0, 3.0], &[1.0, 2.0]);
    assert!((max_abs - 1.0).abs() < 1e-12);
    assert!((mean_abs - 0.5).abs() < 1e-12);
    assert!((relative_l2 - (1.0f64 / 5.0f64.sqrt())).abs() < 1e-12);
}

#[test]
fn rejects_live_link_below_plan_budget() {
    let mut topology =
        InterconnectTopology::homogeneous_mesh(&[0, 1], InterconnectType::HostBridge);
    topology.insert_link(
        InterconnectLink::new(0, 1, InterconnectType::HostBridge)
            .with_bandwidth(1.0)
            .with_latency_us(1_000.0)
            .with_p2p(false),
    );
    topology.insert_link(
        InterconnectLink::new(1, 0, InterconnectType::HostBridge)
            .with_bandwidth(1.0)
            .with_latency_us(1_000.0)
            .with_p2p(false),
    );
    let devices = vec![
        GpuDevice::new(0, "coordinator", 8 << 30, 7 << 30),
        GpuDevice::new(1, "worker", 8 << 30, 7 << 30),
    ];
    let model = ModelSpec::new_transformer("test", 2, 64, 160, 2, 2, 4.0, 16_384);
    let plan = MultiGpuPlanner::plan(
        SplitMode::Layer,
        &devices,
        &topology,
        &model,
        1,
        8,
        None,
        None,
        None,
    )
    .expect("plan");
    assert!(validate_plan_link_budget(&plan, 500.0, 2.0).is_err());
    assert!(validate_plan_link_budget(&plan, 7_900.0, 2.0).is_err());
    assert!(validate_plan_link_budget(&plan, 8_100.0, 1.0).is_ok());
}

#[test]
fn verify_expected_data_sha256_accepts_match_and_rejects_mismatch_or_bad_hex() {
    let temp_file = std::env::temp_dir().join(format!("zigma_cli_sha_{}.txt", std::process::id()));
    std::fs::write(&temp_file, b"zigma deterministic dataset check").unwrap();

    let actual = zigma_core::training::try_file_identity(&temp_file).unwrap();
    let bare_hex = actual.strip_prefix("sha256:").unwrap().to_ascii_uppercase();
    assert_eq!(normalize_sha256_digest(&bare_hex).unwrap(), actual);
    assert_eq!(verify_dataset_sha256(&temp_file, &actual).unwrap(), actual);
    assert_eq!(
        verify_dataset_sha256(&temp_file, &bare_hex).unwrap(),
        actual
    );

    assert!(verify_dataset_sha256(&temp_file, &"0".repeat(64)).is_err());
    assert!(verify_dataset_sha256(&temp_file, "not-a-hex-digest").is_err());

    let _ = std::fs::remove_file(&temp_file);
}

#[test]
fn validate_and_resolve_plan_lora_enforces_plan_mode_and_presence() {
    use crate::commands::validate_and_resolve_plan_lora;
    use zigma_core::compute::{LoraAdapter, LoraApplyMode, LoraPatch};

    let topology = InterconnectTopology::homogeneous_mesh(&[0, 1], InterconnectType::HostBridge);
    let devices = vec![
        GpuDevice::new(0, "coordinator", 8 << 30, 7 << 30),
        GpuDevice::new(1, "worker", 8 << 30, 7 << 30),
    ];
    let model = ModelSpec::new_transformer("test", 2, 64, 160, 2, 2, 4.0, 16_384);
    let adapter = LoraAdapter::new("adapter".to_string(), 2, 4.0, vec!["q_proj".to_string()]);

    let runtime_plan = MultiGpuPlanner::plan(
        SplitMode::Layer,
        &devices,
        &topology,
        &model,
        1,
        8,
        None,
        Some(&adapter),
        Some(LoraApplyMode::Runtime),
    )
    .expect("runtime plan");

    assert!(validate_and_resolve_plan_lora(Some(&runtime_plan), None, false).is_err());

    let patch_file =
        std::env::temp_dir().join(format!("zigma_cli_lora_{}.json", std::process::id()));
    let patches = vec![LoraPatch {
        tensor_name: "layer_0.attn.w_q".to_string(),
        input_dim: 4,
        output_dim: 4,
        rank: 2,
        a: vec![0.1; 8],
        b: vec![0.2; 8],
        scale: 2.0,
    }];
    std::fs::write(&patch_file, serde_json::to_vec(&patches).unwrap()).unwrap();

    assert!(validate_and_resolve_plan_lora(Some(&runtime_plan), Some(&patch_file), true).is_err());
    let (static_gen, runtime_gen, _) =
        validate_and_resolve_plan_lora(Some(&runtime_plan), Some(&patch_file), false)
            .expect("runtime lora generate");
    assert!(static_gen.is_empty());
    assert_eq!(runtime_gen.len(), 1);

    let immediate_plan = MultiGpuPlanner::plan(
        SplitMode::Layer,
        &devices,
        &topology,
        &model,
        1,
        8,
        None,
        Some(&adapter),
        Some(LoraApplyMode::Immediately),
    )
    .expect("immediate plan");

    let (static_train, runtime_train, _) =
        validate_and_resolve_plan_lora(Some(&immediate_plan), Some(&patch_file), true)
            .expect("immediate lora train");
    assert_eq!(static_train.len(), 1);
    assert!(runtime_train.is_empty());

    let (static_imm_gen, runtime_imm_gen, _) =
        validate_and_resolve_plan_lora(Some(&immediate_plan), Some(&patch_file), false)
            .expect("immediate lora generate");
    assert_eq!(static_imm_gen.len(), 1);
    assert!(runtime_imm_gen.is_empty());

    // Synthetic UI Planner VRAM-budget LoRA plan should warn instead of failing training
    let planner_adapter = LoraAdapter::new(
        "zircon-planner-lora".to_string(),
        8,
        16.0,
        vec!["q_proj".to_string()],
    );
    let planner_plan = MultiGpuPlanner::plan(
        SplitMode::Layer,
        &devices,
        &topology,
        &model,
        1,
        8,
        None,
        Some(&planner_adapter),
        Some(LoraApplyMode::Immediately),
    )
    .expect("planner plan");
    let (s_plan, r_plan, warnings) =
        validate_and_resolve_plan_lora(Some(&planner_plan), None, true)
            .expect("synthetic zircon-planner-lora plan should warn cleanly without patch file");
    assert!(s_plan.is_empty());
    assert!(r_plan.is_empty());
    assert_eq!(warnings.len(), 1);

    let _ = std::fs::remove_file(&patch_file);
}

#[test]
fn parses_and_validates_vision_and_image_lora_cli_flags() {
    use crate::args::{validate_execution_modes, Args};
    use crate::commands::train_image::build_image_lora_config;
    use clap::{CommandFactory, FromArgMatches};

    let parse_ok = |argv: &[&str]| -> anyhow::Result<Args> {
        let matches = Args::command().try_get_matches_from(argv)?;
        let args = Args::from_arg_matches(&matches)?;
        validate_execution_modes(&args)?;
        Ok(args)
    };

    let vlm_args = parse_ok(&[
        "zigma-cli",
        "--train-vision",
        "--vision-data",
        "/tmp/vdata",
        "--val-vision-data",
        "/tmp/vval",
        "--freeze-llm",
        "--vision-lr",
        "2e-4",
        "--llm-lr",
        "5e-5",
        "--vision-image-size",
        "64",
        "--vision-patch-size",
        "16",
        "--vision-dim",
        "128",
        "--vision-layers",
        "2",
        "--vision-heads",
        "4",
        "--vision-checkpoint",
        "/tmp/vckpt",
        "--steps",
        "5",
    ])
    .expect("valid vlm flags");
    assert!(vlm_args.train_vision);
    assert!(vlm_args.freeze_llm);
    assert_eq!(vlm_args.vision_lr, Some(2e-4));
    assert_eq!(vlm_args.llm_lr, Some(5e-5));
    assert_eq!(vlm_args.vision_image_size, 64);
    assert_eq!(vlm_args.vision_patch_size, 16);
    assert_eq!(vlm_args.vision_dim, 128);
    assert_eq!(vlm_args.vision_layers, 2);
    assert_eq!(vlm_args.vision_heads, 4);

    for strategy in [
        "auto",
        "byte",
        "char",
        "bpe",
        "gpt2-bpe",
        "hf",
        "hf-bpe",
        "wordpiece",
        "unigram",
        "wordlevel",
        "corpus-bpe",
    ] {
        let args = parse_ok(&["zigma-cli", "--tokenizer", strategy])
            .unwrap_or_else(|error| panic!("strategy {strategy} should parse: {error}"));
        assert_eq!(args.tokenizer, strategy);
    }

    let lora_args = parse_ok(&[
        "zigma-cli",
        "--train-image-lora",
        "--base-model",
        "/tmp/sd15.safetensors",
        "--image-dir",
        "/tmp/imgs",
        "--default-caption",
        "studio portrait",
        "--resolution",
        "512",
        "--micro-batches",
        "2",
        "--lora-rank",
        "16",
        "--lora-alpha",
        "16",
        "--lora-output",
        "/tmp/out_lora.safetensors",
        "--steps",
        "50",
        "--learning-rate",
        "1e-4",
        "--min-snr-gamma",
        "5.0",
        "--caption-dropout",
        "0.1",
        "--warmup-steps",
        "12",
        "--random-flip",
        "--no-aspect-bucketing",
        "--base-storage-f16",
        "--preview-interval",
        "25",
        "--preview-prompt",
        "cinematic lighting",
        "--preview-dir",
        "/tmp/previews",
        "--allow-cuda-sdxl",
    ])
    .expect("valid image lora flags");
    let lora_cfg = build_image_lora_config(&lora_args).expect("build image lora config");
    assert_eq!(lora_cfg.resolution, 512);
    assert_eq!(lora_cfg.micro_batches, 2);
    assert_eq!(lora_cfg.rank, 16);
    assert_eq!(lora_cfg.alpha, 16.0);
    assert_eq!(lora_cfg.steps, 50);
    assert_eq!(lora_cfg.warmup_steps, 12);
    assert!(lora_cfg.random_flip);
    assert!(!lora_cfg.aspect_bucketing);
    assert!(lora_cfg.base_storage_f16);
    assert_eq!(lora_cfg.preview_interval, 25);
    assert_eq!(
        lora_cfg.preview_prompt.as_deref(),
        Some("cinematic lighting")
    );
    assert!(lora_cfg.prefer_cuda_sdxl);
    assert_eq!(lora_cfg.min_snr_gamma, Some(5.0));
    assert!((lora_cfg.caption_dropout - 0.1).abs() < 1e-12);

    let disabled_snr_args = parse_ok(&[
        "zigma-cli",
        "--train-image-lora",
        "--image-dir",
        "/tmp/imgs",
        "--min-snr-gamma",
        "0.0",
    ])
    .expect("zero min_snr_gamma disables Min-SNR weighting");
    assert_eq!(
        build_image_lora_config(&disabled_snr_args)
            .expect("config")
            .min_snr_gamma,
        None
    );

    // Mutual exclusivity rejections
    assert!(parse_ok(&[
        "zigma-cli",
        "--train",
        "--train-vision",
        "--vision-data",
        "/tmp/v"
    ])
    .is_err());
    assert!(parse_ok(&[
        "zigma-cli",
        "--train-vision",
        "--train-image-lora",
        "--vision-data",
        "/tmp/v",
        "--image-dir",
        "/tmp/i"
    ])
    .is_err());
    assert!(parse_ok(&[
        "zigma-cli",
        "--generate",
        "--train-image-lora",
        "--image-dir",
        "/tmp/i"
    ])
    .is_err());
    assert!(parse_ok(&["zigma-cli", "--image", "/tmp/img.png"]).is_err());

    // Required flags & numeric range checks
    assert!(parse_ok(&["zigma-cli", "--train-vision"]).is_err());
    assert!(parse_ok(&[
        "zigma-cli",
        "--train-vision",
        "--vision-data",
        "/tmp/v",
        "--vision-image-size",
        "30",
        "--vision-patch-size",
        "16"
    ])
    .is_err());
    assert!(parse_ok(&[
        "zigma-cli",
        "--train-vision",
        "--vision-data",
        "/tmp/v",
        "--vision-lr",
        "-0.001"
    ])
    .is_err());
    assert!(parse_ok(&["zigma-cli", "--train-image-lora"]).is_err());
    assert!(parse_ok(&[
        "zigma-cli",
        "--train-image-lora",
        "--image-dir",
        "/tmp/i",
        "--resolution",
        "510"
    ])
    .is_err());
    assert!(parse_ok(&[
        "zigma-cli",
        "--train-image-lora",
        "--image-dir",
        "/tmp/i",
        "--caption-dropout",
        "1.5"
    ])
    .is_err());
    assert!(parse_ok(&[
        "zigma-cli",
        "--train-image-lora",
        "--image-dir",
        "/tmp/i",
        "--min-snr-gamma=-1.0"
    ])
    .is_err());
}

#[test]
fn tiny_synthetic_vlm_cli_smoke_writes_checkpoint_telemetry_and_generates() {
    use crate::args::{validate_execution_modes, Args};
    use crate::commands::generate::run_multimodal_generate;
    use crate::commands::train_vision::execute_vlm_training;
    use clap::{CommandFactory, FromArgMatches};
    use std::sync::{atomic::AtomicBool, Arc};
    use zigma_core::training::CheckpointManager;

    let root = std::env::temp_dir().join(format!("zigma_cli_vlm_smoke_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let train_dir = root.join("train");
    let val_dir = root.join("val");
    let ckpt_dir = root.join("ckpts");
    let vision_ckpt_dir = root.join("vision_ckpt");
    std::fs::create_dir_all(&train_dir).unwrap();
    std::fs::create_dir_all(&val_dir).unwrap();

    let write_pair = |dir: &std::path::Path, stem: &str, r: u8, g: u8, b: u8, caption: &str| {
        let img = image::RgbImage::from_fn(16, 16, |_, _| image::Rgb([r, g, b]));
        img.save(dir.join(format!("{stem}.png"))).unwrap();
        std::fs::write(dir.join(format!("{stem}.txt")), caption).unwrap();
    };
    write_pair(&train_dir, "sample0", 220, 20, 20, "a bright red square");
    write_pair(&train_dir, "sample1", 20, 40, 220, "a deep blue tile");
    write_pair(&val_dir, "val0", 200, 30, 30, "a red tile");

    let train_matches = Args::command()
        .try_get_matches_from([
            "zigma-cli",
            "--train-vision",
            "--vision-data",
            train_dir.to_str().unwrap(),
            "--val-vision-data",
            val_dir.to_str().unwrap(),
            "--eval-interval",
            "1",
            "--eval-steps",
            "1",
            "--d-model",
            "32",
            "--num-layers",
            "1",
            "--num-heads",
            "2",
            "--d-ff",
            "64",
            "--seq-len",
            "32",
            "--vision-image-size",
            "16",
            "--vision-patch-size",
            "8",
            "--vision-dim",
            "32",
            "--vision-layers",
            "1",
            "--vision-heads",
            "2",
            "--vision-lr",
            "1e-3",
            "--llm-lr",
            "5e-4",
            "--steps",
            "2",
            "--checkpoint-interval",
            "1",
            "--checkpoint-dir",
            ckpt_dir.to_str().unwrap(),
            "--vision-checkpoint",
            vision_ckpt_dir.to_str().unwrap(),
        ])
        .unwrap();
    let train_args = Args::from_arg_matches(&train_matches).unwrap();
    validate_execution_modes(&train_args).unwrap();

    let report = execute_vlm_training(
        &train_args,
        &train_matches,
        Arc::new(AtomicBool::new(false)),
    )
    .expect("tiny synthetic VLM training smoke run");
    assert_eq!(report.final_step, 2);
    assert!(report.final_loss.is_finite());
    assert!(report.val_loss.is_some_and(f32::is_finite));
    assert!(report
        .vision_checkpoint_dir
        .join("vision_meta.json")
        .is_file());
    assert!(report
        .vision_checkpoint_dir
        .join("vision_weights.zbin")
        .is_file());
    assert!(report
        .vision_checkpoint_dir
        .join("vision_opt_m.zbin")
        .is_file());
    assert!(report
        .vision_checkpoint_dir
        .join("vision_opt_v.zbin")
        .is_file());

    let telemetry_path = report
        .telemetry_path
        .as_ref()
        .expect("telemetry jsonl path should be created");
    let metrics_text = std::fs::read_to_string(telemetry_path).unwrap();
    assert_eq!(metrics_text.lines().count(), 2);
    assert!(metrics_text.contains("\"train_loss\""));

    let mgr = CheckpointManager::new(&ckpt_dir).unwrap();
    let latest_llm_ckpt = mgr.latest_dir().unwrap().expect("saved LLM checkpoint");
    let img0_path = train_dir.join("sample0.png");

    let gen_matches = Args::command()
        .try_get_matches_from([
            "zigma-cli",
            "--generate",
            "--checkpoint-dir",
            ckpt_dir.to_str().unwrap(),
            "--vision-checkpoint",
            vision_ckpt_dir.to_str().unwrap(),
            "--image",
            img0_path.to_str().unwrap(),
            "--prompt",
            "a bright",
            "--max-new-tokens",
            "4",
        ])
        .unwrap();
    let gen_args = Args::from_arg_matches(&gen_matches).unwrap();
    validate_execution_modes(&gen_args).unwrap();

    let generated = run_multimodal_generate(
        &gen_args,
        &gen_matches,
        &ckpt_dir,
        &latest_llm_ckpt,
        &img0_path,
    )
    .expect("multimodal generate smoke");
    assert!(!generated.is_empty());

    // Missing image should return a clean error
    assert!(run_multimodal_generate(
        &gen_args,
        &gen_matches,
        &ckpt_dir,
        &latest_llm_ckpt,
        &root.join("missing.png"),
    )
    .is_err());

    let _ = std::fs::remove_dir_all(&root);
    if let Some(ref path) = report.telemetry_path {
        let _ = std::fs::remove_file(path);
    }
    if let Some(ref path) = report.manifest_path {
        let _ = std::fs::remove_file(path);
    }
}

#[test]
fn growth_cli_verifies_wider_deeper_logit_parity() {
    use crate::commands::growth::verify_logit_parity;
    use zigma_core::training::{grow_weights, GrowOptions, TransformerConfig, TransformerLm};

    let source = TransformerConfig::micro_config();
    let source_weights = TransformerLm::new_seeded(source.clone(), 7).export_weights();
    let target = TransformerConfig {
        num_layers: 4,
        d_model: 96,
        d_ff: 240,
        num_heads: 3,
        num_kv_heads: 3,
        ..source.clone()
    };
    let options = GrowOptions {
        target_layers: Some(target.num_layers),
        target_d_model: Some(target.d_model),
        target_d_ff: Some(target.d_ff),
        target_heads: Some(target.num_heads),
        seed: 7,
        ..Default::default()
    };
    let grown = grow_weights(&source_weights, &source, &target, &options).expect("grow");
    let batches: Vec<(Vec<u32>, Vec<u32>)> = (0..2)
        .map(|offset| {
            let tokens: Vec<u32> = (0..16u32)
                .map(|index| (index * 5 + offset * 3) % source.vocab_size as u32)
                .collect();
            (tokens[..15].to_vec(), tokens[1..].to_vec())
        })
        .collect();
    let report = verify_logit_parity(&source, &source_weights, &target, &grown, &batches, 11)
        .expect("verify parity");
    assert_eq!(report.batches, 2);
    assert!(
        report.max_logit_diff < 1e-4,
        "max logit diff {}",
        report.max_logit_diff
    );
    assert!((report.source_loss - report.grown_loss).abs() < 1e-4);

    // A corrupted grown tensor must be detected by the parity check.
    let mut tampered = grown.clone();
    if let Some(values) = tampered.get_mut("lm_head") {
        values[0] += 0.5;
    }
    let broken = verify_logit_parity(&source, &source_weights, &target, &tampered, &batches, 11)
        .expect("verify tampered");
    assert!(broken.max_logit_diff > 1e-4);
}

#[test]
fn redact_cli_argv_redacts_sensitive_flags_and_preserves_non_secret_flags() {
    use crate::telemetry::redact_cli_argv;

    let to_vec =
        |items: &[&str]| -> Vec<String> { items.iter().map(|s| (*s).to_string()).collect() };

    // All sensitive flags in both `--flag value` and `--flag=value` forms, including mixed case.
    let raw = to_vec(&[
        "zigma-cli",
        "--train",
        "--rpc-token",
        "rpc-secret-1",
        "--RPC-TOKEN=rpc-secret-2",
        "--auth-token",
        "auth-secret-3",
        "--Auth-Token=auth-secret-4",
        "--api-key",
        "api-secret-5",
        "--API-KEY=api-secret-6",
        "--token",
        "tok-secret-7",
        "--TOKEN=tok-secret-8",
        "--secret",
        "sec-secret-9",
        "--SeCrEt=sec-secret-10",
        "--password",
        "pw-secret-11",
        "--PASSWORD=pw-secret-12",
        "--rpc_token",
        "underscore-secret-13",
        "--api_key=underscore-secret-14",
        // Non-secret flags containing "token" must remain intact.
        "--tokenizer",
        "corpus-bpe",
        "--tokenizer-path",
        "/tmp/tokenizer.json",
        "--tokenize-dataset",
        "/tmp/corpus.txt",
        "--max-new-tokens",
        "128",
        "--steps",
        "50",
    ]);

    let redacted = redact_cli_argv(&raw);
    assert_eq!(
        redacted,
        to_vec(&[
            "zigma-cli",
            "--train",
            "--rpc-token",
            "[REDACTED]",
            "--RPC-TOKEN=[REDACTED]",
            "--auth-token",
            "[REDACTED]",
            "--Auth-Token=[REDACTED]",
            "--api-key",
            "[REDACTED]",
            "--API-KEY=[REDACTED]",
            "--token",
            "[REDACTED]",
            "--TOKEN=[REDACTED]",
            "--secret",
            "[REDACTED]",
            "--SeCrEt=[REDACTED]",
            "--password",
            "[REDACTED]",
            "--PASSWORD=[REDACTED]",
            "--rpc_token",
            "[REDACTED]",
            "--api_key=[REDACTED]",
            "--tokenizer",
            "corpus-bpe",
            "--tokenizer-path",
            "/tmp/tokenizer.json",
            "--tokenize-dataset",
            "/tmp/corpus.txt",
            "--max-new-tokens",
            "128",
            "--steps",
            "50",
        ])
    );

    let serialized = serde_json::to_string(&redacted).expect("serialize redacted argv");
    for secret in [
        "rpc-secret-1",
        "rpc-secret-2",
        "auth-secret-3",
        "auth-secret-4",
        "api-secret-5",
        "api-secret-6",
        "tok-secret-7",
        "tok-secret-8",
        "sec-secret-9",
        "sec-secret-10",
        "pw-secret-11",
        "pw-secret-12",
        "underscore-secret-13",
        "underscore-secret-14",
    ] {
        assert!(
            !serialized.contains(secret),
            "serialized argv must not contain secret '{secret}': {serialized}"
        );
    }

    // Edge cases: empty argv, trailing sensitive flag with no value, empty `=` value,
    // value containing `=`, and value starting with `-`.
    assert!(redact_cli_argv(&[]).is_empty());
    assert_eq!(
        redact_cli_argv(&to_vec(&["zigma-cli", "--train", "--rpc-token"])),
        to_vec(&["zigma-cli", "--train", "--rpc-token"])
    );
    assert_eq!(
        redact_cli_argv(&to_vec(&[
            "zigma-cli",
            "--rpc-token=",
            "--api-key=part1=part2==",
            "--token",
            "-leading-dash-secret",
            "--steps",
            "5",
        ])),
        to_vec(&[
            "zigma-cli",
            "--rpc-token=[REDACTED]",
            "--api-key=[REDACTED]",
            "--token",
            "[REDACTED]",
            "--steps",
            "5",
        ])
    );
}

#[test]
fn redact_cli_argv_redacts_embedded_url_credentials_and_bearer_tokens() {
    use crate::telemetry::redact_cli_argv;

    let to_vec =
        |items: &[&str]| -> Vec<String> { items.iter().map(|s| (*s).to_string()).collect() };

    let raw = to_vec(&[
        "zigma-cli",
        "--arch-worker",
        concat!("http://", "admin", ":", "s3cr3t", "@", "192.0.2.2:50052"),
        "--arch-worker=https://ghp_pat_token@worker.local:50052/v1",
        concat!(
            "http://",
            "user",
            ":",
            "p@ssword",
            "@",
            "192.0.2.2:50052/rpc"
        ),
        concat!("http://", "user", ":", "pass", "@[::1]:50052/rpc"),
        // Non-credential URLs and `@` outside authority must stay untouched.
        "http://192.0.2.2:50052",
        "https://example.com/users/alice@example.com",
        "https://example.com?email=alice@example.com",
        // Bearer tokens (mixed case, tabs, JSON, `--flag=...`).
        "--header",
        "Authorization: Bearer top.secret.jwt",
        "--header=authorization: bearer\tlower_secret_tok",
        r#"{"Authorization":"BEARER json_secret_tok"}"#,
        // Edge cases: trailing Bearer, non-word-boundary, and multi-byte UTF-8.
        "Bearer ",
        "myBearer not_a_header",
        concat!("café http://", "u", ":", "p", "@host:8080 Bearer utf8_tok"),
    ]);

    let redacted = redact_cli_argv(&raw);
    assert_eq!(
        redacted,
        to_vec(&[
            "zigma-cli",
            "--arch-worker",
            "http://[REDACTED]@192.0.2.2:50052",
            "--arch-worker=https://[REDACTED]@worker.local:50052/v1",
            "http://[REDACTED]@192.0.2.2:50052/rpc",
            "http://[REDACTED]@[::1]:50052/rpc",
            "http://192.0.2.2:50052",
            "https://example.com/users/alice@example.com",
            "https://example.com?email=alice@example.com",
            "--header",
            "Authorization: Bearer [REDACTED]",
            "--header=authorization: bearer\t[REDACTED]",
            r#"{"Authorization":"BEARER [REDACTED]"}"#,
            "Bearer ",
            "myBearer not_a_header",
            "café http://[REDACTED]@host:8080 Bearer [REDACTED]",
        ])
    );

    // Redaction must be idempotent.
    assert_eq!(redact_cli_argv(&redacted), redacted);
}

#[test]
fn discover_rpc_token_follows_unified_precedence_and_fallbacks() {
    use crate::commands::discover_rpc_token_from;

    let root = std::env::temp_dir().join(format!("zigma_cli_token_disc_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let home = root.join("home");
    let cwd = root.join("cwd");
    std::fs::create_dir_all(home.join(".zigma")).unwrap();
    std::fs::create_dir_all(home.join(".config/zigma")).unwrap();
    std::fs::create_dir_all(cwd.join(".zigma")).unwrap();

    // No token anywhere -> None.
    assert_eq!(discover_rpc_token_from(None, None, Some(&home), &cwd), None);

    // 5. Fallback to `<cwd>/.zigma/rpc_token` (works even without HOME).
    std::fs::write(cwd.join(".zigma/rpc_token"), "  cwd-token \n").unwrap();
    assert_eq!(
        discover_rpc_token_from(None, None, None, &cwd).as_deref(),
        Some("cwd-token")
    );
    assert_eq!(
        discover_rpc_token_from(None, None, Some(std::path::Path::new("")), &cwd).as_deref(),
        Some("cwd-token")
    );
    assert_eq!(
        discover_rpc_token_from(None, None, Some(&home), &cwd).as_deref(),
        Some("cwd-token")
    );

    // 4. `$HOME/.config/zigma/rpc_token` takes precedence over `<cwd>/.zigma/rpc_token`.
    std::fs::write(home.join(".config/zigma/rpc_token"), "\tconfig-token\n").unwrap();
    assert_eq!(
        discover_rpc_token_from(None, None, Some(&home), &cwd).as_deref(),
        Some("config-token")
    );

    // 3. `$HOME/.zigma/rpc_token` takes precedence over `$HOME/.config/zigma/rpc_token`.
    // Whitespace-only `$HOME/.zigma/rpc_token` should fall through cleanly.
    std::fs::write(home.join(".zigma/rpc_token"), "   \n").unwrap();
    assert_eq!(
        discover_rpc_token_from(None, None, Some(&home), &cwd).as_deref(),
        Some("config-token")
    );
    std::fs::write(home.join(".zigma/rpc_token"), "home-token\n").unwrap();
    assert_eq!(
        discover_rpc_token_from(None, None, Some(&home), &cwd).as_deref(),
        Some("home-token")
    );

    // 2. `ZIGMA_RPC_TOKEN` env takes precedence over files; whitespace-only env falls through.
    assert_eq!(
        discover_rpc_token_from(None, Some("   "), Some(&home), &cwd).as_deref(),
        Some("home-token")
    );
    assert_eq!(
        discover_rpc_token_from(None, Some(" env-token "), Some(&home), &cwd).as_deref(),
        Some("env-token")
    );

    // 1. Explicit `--rpc-token` takes precedence over env & files; whitespace falls through.
    assert_eq!(
        discover_rpc_token_from(Some("  "), Some("env-token"), Some(&home), &cwd).as_deref(),
        Some("env-token")
    );
    assert_eq!(
        discover_rpc_token_from(Some(" cli-token "), Some("env-token"), Some(&home), &cwd)
            .as_deref(),
        Some("cli-token")
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn scheduled_learning_rate_constant_and_cosine_curve() {
    use crate::commands::train_distributed::scheduled_learning_rate;
    use crate::{validate_execution_modes, Args};
    use clap::Parser;

    // Constant schedule always returns base_lr.
    for step in [0, 50, 500, 10_000] {
        assert!(
            (scheduled_learning_rate(3e-4, Some(3e-5), "constant", 100, step, 1000) - 3e-4).abs()
                < 1e-12
        );
    }

    // Cosine with linear warmup (100 steps) -> peak at step 99/100 -> midpoint -> min_lr at end.
    let s0 = scheduled_learning_rate(3e-4, Some(3e-5), "cosine", 100, 0, 1100);
    assert!((s0 - 3e-6).abs() < 1e-12, "step 0 linear warmup: {s0}");
    let s99 = scheduled_learning_rate(3e-4, Some(3e-5), "cosine", 100, 99, 1100);
    assert!(
        (s99 - 3e-4).abs() < 1e-12,
        "end of warmup reaches peak: {s99}"
    );
    let s100 = scheduled_learning_rate(3e-4, Some(3e-5), "cosine", 100, 100, 1100);
    assert!(
        (s100 - 3e-4).abs() < 1e-12,
        "start of decay at peak: {s100}"
    );
    let mid = scheduled_learning_rate(3e-4, Some(3e-5), "cosine", 100, 600, 1100);
    assert!(
        (mid - 1.65e-4).abs() < 1e-10,
        "midpoint of cosine decay: {mid}"
    );
    let end = scheduled_learning_rate(3e-4, Some(3e-5), "cosine", 100, 1100, 1100);
    assert!(
        (end - 3e-5).abs() < 1e-12,
        "end of decay reaches min_lr: {end}"
    );

    // Default min_lr = 0.1 * base_lr.
    let def_end = scheduled_learning_rate(2e-4, None, "cosine", 0, 1000, 1000);
    assert!((def_end - 2e-5).abs() < 1e-12);

    // Edge case: max_steps <= warmup_steps returns floor_lr once past warmup.
    let edge = scheduled_learning_rate(2e-4, Some(2e-5), "cosine", 500, 500, 500);
    assert!((edge - 2e-5).abs() < 1e-12);

    // CLI flag parsing & validation.
    let ok = Args::try_parse_from([
        "zigma-cli",
        "--train",
        "--lr-schedule",
        "cosine",
        "--learning-rate",
        "3e-4",
        "--min-lr",
        "3e-5",
        "--warmup-steps",
        "200",
    ])
    .expect("valid cosine flags");
    validate_execution_modes(&ok).expect("valid cosine modes");
    assert_eq!(ok.lr_schedule, "cosine");
    assert_eq!(ok.min_lr, Some(3e-5));
    assert_eq!(ok.warmup_steps, 200);

    let bad = Args::try_parse_from(["zigma-cli", "--train", "--min-lr=-1e-5"])
        .expect("parses negative float");
    assert!(validate_execution_modes(&bad).is_err());
}

#[test]
fn collect_strided_eval_batches_spans_full_stream_and_bin_direct_seek() {
    use crate::commands::train_distributed::collect_strided_eval_batches;
    use zigma_core::training::{BinaryTokenStream, TokenStream};

    // Custom monotonic stream where token value equals its position so we can verify exact spread.
    struct MonotonicStream {
        tokens: Vec<u32>,
        cursor: usize,
    }
    impl TokenStream for MonotonicStream {
        fn cursor(&self) -> u64 {
            self.cursor as u64
        }
        fn seek(&mut self, cursor: u64) -> Result<(), zigma_core::training::DatasetError> {
            self.cursor = cursor as usize;
            Ok(())
        }
        fn next_batch(
            &mut self,
            seq_len: usize,
        ) -> Result<(Vec<u32>, Vec<u32>), zigma_core::training::DatasetError> {
            if self.cursor + seq_len + 1 > self.tokens.len() {
                self.cursor = 0;
            }
            let inputs = self.tokens[self.cursor..self.cursor + seq_len].to_vec();
            let targets = self.tokens[self.cursor + 1..self.cursor + seq_len + 1].to_vec();
            self.cursor += seq_len;
            Ok((inputs, targets))
        }
    }

    let total_tokens = 10_000usize;
    let mut stream = MonotonicStream {
        tokens: (0..total_tokens as u32).collect(),
        cursor: 64,
    };
    let batches = collect_strided_eval_batches(&mut stream, 16, 10).expect("strided batches");
    assert_eq!(batches.len(), 10);
    assert_eq!(stream.cursor(), 64, "cursor must be restored");
    let first_start = batches[0].0[0];
    let last_start = batches[batches.len() - 1].0[0];
    assert_eq!(first_start, 0, "first batch starts at beginning of stream");
    assert!(
        last_start >= 8_000,
        "last batch should reach near end of stream, got {last_start}"
    );
    // Strictly increasing offsets across the stream.
    for pair in batches.windows(2) {
        assert!(pair[1].0[0] > pair[0].0[0]);
    }

    // Direct-seek `.bin` path.
    let tmp_dir =
        std::env::temp_dir().join(format!("zigma_strided_val_bin_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).expect("mkdir");
    let bin_path = tmp_dir.join("val.bin");
    let mut bytes = Vec::with_capacity(4096 * 2);
    for i in 0u16..4096u16 {
        bytes.extend_from_slice(&i.to_le_bytes());
    }
    std::fs::write(&bin_path, &bytes).expect("write val.bin");

    let mut bin_stream = BinaryTokenStream::open(&bin_path, 8192).expect("open bin");
    let bin_batches =
        collect_strided_eval_batches(&mut bin_stream, 16, 8).expect("bin strided batches");
    assert_eq!(bin_batches.len(), 8);
    assert_eq!(bin_batches[0].0[0], 0);
    assert_eq!(bin_batches[7].0[0], 4096 - 17);
    assert_eq!(bin_stream.cursor(), 0);
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn byte_patch_cli_flags_default_and_parse() {
    use crate::Args;
    use clap::{CommandFactory, Parser};

    let defaults = Args::try_parse_from(["zigma-cli", "--train", "--tokenizer", "byte-patch"])
        .expect("default byte-patch args");
    assert_eq!(defaults.patch_layout, "byte-grid");
    assert_eq!(defaults.patcher, "fixed-stride");
    assert_eq!(defaults.patch_stride, 4);
    assert!(defaults.patch_utf8_safe);
    assert_eq!(defaults.denoise, "off");
    assert_eq!(defaults.denoise_mask_ratio, 0.15);
    assert!(defaults.git_sha.is_none());

    let parsed = Args::try_parse_from([
        "zigma-cli",
        "--train",
        "--tokenizer",
        "byte-patch",
        "--patch-layout",
        "patch-pooled",
        "--patcher",
        "entropy-threshold",
        "--patch-stride",
        "8",
        "--patch-utf8-safe",
        "false",
        "--patch-threshold",
        "0.7",
        "--patch-min",
        "2",
        "--patch-max",
        "12",
        "--denoise",
        "noisy-byte",
        "--denoise-mask-ratio",
        "0.25",
        "--denoise-swap-prob",
        "0.1",
        "--denoise-drop-prob",
        "0.2",
        "--denoise-typo-prob",
        "0.3",
        "--denoise-latent-sigma",
        "0.4",
        "--denoise-latent-dropout",
        "0.05",
        "--denoise-masked-loss-only",
        "false",
        "--denoise-seed",
        "42",
        "--git-sha",
        "abc1234-dirty",
    ])
    .expect("parsed byte-patch args");
    assert_eq!(parsed.patch_layout, "patch-pooled");
    assert_eq!(parsed.patcher, "entropy-threshold");
    assert_eq!(parsed.patch_stride, 8);
    assert!(!parsed.patch_utf8_safe);
    assert!((parsed.patch_threshold - 0.7).abs() < 1e-6);
    assert_eq!(parsed.patch_min, 2);
    assert_eq!(parsed.patch_max, 12);
    assert_eq!(parsed.denoise, "noisy-byte");
    assert!((parsed.denoise_mask_ratio - 0.25).abs() < 1e-6);
    assert_eq!(parsed.denoise_seed, 42);
    assert_eq!(parsed.git_sha.as_deref(), Some("abc1234-dirty"));

    // Invalid values are rejected by clap before train.rs runs.
    assert!(Args::try_parse_from([
        "zigma-cli",
        "--train",
        "--tokenizer",
        "byte-patch",
        "--patch-layout",
        "invalid",
    ])
    .is_err());
    assert!(Args::try_parse_from([
        "zigma-cli",
        "--train",
        "--tokenizer",
        "byte-patch",
        "--patcher",
        "invalid",
    ])
    .is_err());
    let _ = Args::command();
}

#[test]
fn byte_patch_tokenizer_streams_raw_text_bytes() {
    use crate::commands::open_token_stream;
    use zigma_core::training::{resolve_training_tokenizer, TokenStream};

    let dir = std::env::temp_dir().join(format!("zigma_bp_stream_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("corpus.txt");
    std::fs::write(&path, "héllo 日本語\n").unwrap();
    let tok = resolve_training_tokenizer("byte-patch", None, true).expect("byte-patch tokenizer");
    let (scheme, _, mut stream) = open_token_stream(&path, Some(&tok), 261).expect("open stream");
    assert_eq!(scheme, "FileTokenStream");
    let (inputs, _targets) = stream.next_batch(8).expect("batch");
    // Raw byte-patch stream: only ids 0..=255 (no BPE/char ids, no specials).
    assert!(inputs.iter().all(|t| *t < 256));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn schedule_cli_subcommands_parse_under_agent_and_top_level() {
    use crate::args::{AgentSubcommand, CliSubcommand, ScheduleCommand};
    use crate::Args;
    use clap::Parser;

    // 1. `agent schedule add` with optional --window and --budget
    let parsed_add = Args::try_parse_from([
        "zigma-cli",
        "agent",
        "schedule",
        "add",
        "--preset",
        "NightShiftTrainingWindow",
        "--cadence",
        "every:15m",
        "--window",
        "22:00-06:00",
        "--budget",
        "100000",
    ])
    .expect("agent schedule add");
    match parsed_add.command {
        Some(CliSubcommand::Agent(a)) => match a.command {
            AgentSubcommand::Schedule(s) => match s.command {
                ScheduleCommand::Add {
                    preset,
                    cadence,
                    window,
                    budget,
                    ..
                } => {
                    assert_eq!(preset, "NightShiftTrainingWindow");
                    assert_eq!(cadence, "every:15m");
                    assert_eq!(window.as_deref(), Some("22:00-06:00"));
                    assert_eq!(budget, 100_000);
                }
                other => panic!("expected Add, got {other:?}"),
            },
        },
        other => panic!("expected Agent subcommand, got {other:?}"),
    }

    // 2. Top-level `schedule add-custom`
    let parsed_custom = Args::try_parse_from([
        "zigma-cli",
        "schedule",
        "add-custom",
        "--name",
        "Daily Status Digest",
        "--cadence",
        "0 9 * * 1-5",
        "--prompt",
        "Summarize recent training runs and watchdog alerts",
    ])
    .expect("schedule add-custom");
    match parsed_custom.command {
        Some(CliSubcommand::Schedule(s)) => match s.command {
            ScheduleCommand::AddCustom {
                name,
                cadence,
                prompt,
                ..
            } => {
                assert_eq!(name, "Daily Status Digest");
                assert_eq!(cadence, "0 9 * * 1-5");
                assert_eq!(prompt, "Summarize recent training runs and watchdog alerts");
            }
            other => panic!("expected AddCustom, got {other:?}"),
        },
        other => panic!("expected Schedule subcommand, got {other:?}"),
    }

    // 3. `list`, `run-now`, `seed-defaults`
    let parsed_list = Args::try_parse_from(["zigma-cli", "agent", "schedule", "list"])
        .expect("agent schedule list");
    assert!(matches!(
        parsed_list.command,
        Some(CliSubcommand::Agent(ref a))
            if matches!(a.command, AgentSubcommand::Schedule(ref s) if matches!(s.command, ScheduleCommand::List))
    ));

    let parsed_run_now =
        Args::try_parse_from(["zigma-cli", "schedule", "run-now", "default_cluster_probe"])
            .expect("schedule run-now");
    assert!(matches!(
        parsed_run_now.command,
        Some(CliSubcommand::Schedule(ref s))
            if matches!(&s.command, ScheduleCommand::RunNow { task_id } if task_id == "default_cluster_probe")
    ));

    let parsed_seed = Args::try_parse_from(["zigma-cli", "agent", "schedule", "seed-defaults"])
        .expect("agent schedule seed-defaults");
    assert!(matches!(
        parsed_seed.command,
        Some(CliSubcommand::Agent(ref a))
            if matches!(a.command, AgentSubcommand::Schedule(ref s) if matches!(s.command, ScheduleCommand::SeedDefaults))
    ));

    // 4. `toggle` enforces mutually exclusive --enable / --disable (at least one required)
    let toggle_en = Args::try_parse_from([
        "zigma-cli",
        "agent",
        "schedule",
        "toggle",
        "default_cluster_probe",
        "--enable",
    ])
    .expect("toggle --enable");
    assert!(matches!(
        toggle_en.command,
        Some(CliSubcommand::Agent(ref a))
            if matches!(
                a.command,
                AgentSubcommand::Schedule(ref s)
                    if matches!(&s.command, ScheduleCommand::Toggle { task_id, enable: true, disable: false } if task_id == "default_cluster_probe")
            )
    ));

    let toggle_dis = Args::try_parse_from([
        "zigma-cli",
        "schedule",
        "toggle",
        "default_cluster_probe",
        "--disable",
    ])
    .expect("toggle --disable");
    assert!(matches!(
        toggle_dis.command,
        Some(CliSubcommand::Schedule(ref s))
            if matches!(&s.command, ScheduleCommand::Toggle { task_id, enable: false, disable: true } if task_id == "default_cluster_probe")
    ));

    assert!(
        Args::try_parse_from(["zigma-cli", "schedule", "toggle", "default_cluster_probe"]).is_err(),
        "toggle without --enable or --disable must fail"
    );
    assert!(
        Args::try_parse_from([
            "zigma-cli",
            "schedule",
            "toggle",
            "default_cluster_probe",
            "--enable",
            "--disable",
        ])
        .is_err(),
        "toggle with both --enable and --disable must fail"
    );
}

#[test]
fn schedule_cli_commands_seed_list_toggle_run_now_and_add_custom_roundtrip() {
    use crate::args::ScheduleCommand;
    use crate::commands::schedule::execute_schedule_command_in;

    let ws = std::env::temp_dir().join(format!(
        "zigma_cli_sched_rt_{}_{}",
        std::process::id(),
        zigma_core::db::now_ms()
    ));
    let _ = std::fs::remove_dir_all(&ws);
    std::fs::create_dir_all(&ws).expect("mkdir ws");

    // 1. Seed all 5 default recommended presets
    let seeded_out = execute_schedule_command_in(&ws, &ScheduleCommand::SeedDefaults, false)
        .expect("seed-defaults");
    assert!(seeded_out.contains("default_cluster_probe"));
    assert!(seeded_out.contains("default_governance_audit"));
    assert!(seeded_out.contains("default_night_shift_training"));
    assert!(seeded_out.contains("default_dataset_hygiene"));
    assert!(seeded_out.contains("default_golden_eval"));

    // 2. Add a custom prompt task
    let custom_out = execute_schedule_command_in(
        &ws,
        &ScheduleCommand::AddCustom {
            name: "Custom Ops Check".into(),
            cadence: "every:30m".into(),
            prompt: "Inspect cluster telemetry and lessons".into(),
            window: None,
            budget: 25_000,
            task_id: Some("custom_ops_check".into()),
        },
        false,
    )
    .expect("add-custom");
    assert!(custom_out.contains("custom_ops_check"));

    // 3. Toggle disable then re-enable
    let dis_out = execute_schedule_command_in(
        &ws,
        &ScheduleCommand::Toggle {
            task_id: "default_cluster_probe".into(),
            enable: false,
            disable: true,
        },
        false,
    )
    .expect("toggle disable");
    assert!(dis_out.contains("DISABLED"));

    let en_out = execute_schedule_command_in(
        &ws,
        &ScheduleCommand::Toggle {
            task_id: "default_cluster_probe".into(),
            enable: true,
            disable: false,
        },
        false,
    )
    .expect("toggle enable");
    assert!(en_out.contains("ENABLED"));

    // 4. Run-now immediate verification on both a preset and custom prompt
    let run_preset = execute_schedule_command_in(
        &ws,
        &ScheduleCommand::RunNow {
            task_id: "default_cluster_probe".into(),
        },
        false,
    )
    .expect("run-now preset");
    assert!(run_preset.contains("Executed"));

    let run_custom = execute_schedule_command_in(
        &ws,
        &ScheduleCommand::RunNow {
            task_id: "custom_ops_check".into(),
        },
        false,
    )
    .expect("run-now custom");
    assert!(run_custom.contains("Executed"));

    // 5. List prints formatted table containing updated last_status & budget
    let table = execute_schedule_command_in(&ws, &ScheduleCommand::List, false).expect("list");
    assert!(table.contains("TASK ID"));
    assert!(table.contains("BUDGET"));
    assert!(table.contains("custom_ops_check"));

    let _ = std::fs::remove_dir_all(&ws);
}
