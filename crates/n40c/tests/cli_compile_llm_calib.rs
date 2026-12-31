// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! End-to-end CLI tests verifying that `n40c compile-llm` refuses uncalibrated A16/O16 builds
//! unless `--calib-tokens-file`, `--calib-tokens`, or explicit `--allow-uncalibrated-a16` is given.

use std::path::Path;
use std::process::Command;

use n40c_container::N40File;
use n40c_emit::{
    Gemma4Config, Gemma4WeightSource, LlamaConfig, SyntheticGemma4Model, SyntheticLlamaModel,
};
use n40c_ext::N40PackReader;

fn n40c_bin() -> &'static str {
    env!("CARGO_BIN_EXE_n40c")
}

fn write_safetensors_bf16(path: &Path, tensors: &[(&str, Vec<usize>, Vec<f32>)]) {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::<u8>::new();
    for (name, shape, data) in tensors {
        let start = payload.len();
        for &v in data {
            let bits = v.to_bits();
            let bf16 = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16;
            payload.extend_from_slice(&bf16.to_le_bytes());
        }
        let end = payload.len();
        header.insert(
            (*name).to_string(),
            serde_json::json!({
                "dtype": "BF16",
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let hdr_bytes = serde_json::to_vec(&header).expect("serialize safetensors header");
    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hdr_bytes);
    out.extend_from_slice(&payload);
    std::fs::write(path, out).expect("write safetensors");
}

fn write_tiny_llama_dir(dir: &Path) {
    std::fs::create_dir_all(dir).expect("mkdir llama dir");
    let model = SyntheticLlamaModel::generate(LlamaConfig::synthetic_qwen3_tiny(), 20261218);
    let cfg = &model.config;
    let cfg_json = serde_json::json!({
        "model_type": "qwen3",
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "num_hidden_layers": cfg.num_hidden_layers,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "head_dim": cfg.head_dim,
        "vocab_size": cfg.vocab_size,
        "rope_theta": cfg.rope_theta,
        "rms_norm_eps": cfg.rms_norm_eps,
        "tie_word_embeddings": cfg.tie_word_embeddings,
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg_json).expect("cfg json"),
    )
    .expect("write llama config.json");
    let mut tensors = Vec::new();
    for (name, (shape, data)) in &model.tensors {
        tensors.push((name.as_str(), shape.clone(), data.clone()));
    }
    write_safetensors_bf16(&dir.join("model.safetensors"), &tensors);
}

fn write_tiny_gemma4_dir(dir: &Path) {
    std::fs::create_dir_all(dir).expect("mkdir gemma4 dir");
    let cfg = Gemma4Config::synthetic_e2b_tiny();
    let model = SyntheticGemma4Model::generate(cfg.clone(), 20261218);
    let cfg_json = serde_json::json!({
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_size": cfg.hidden_size,
            "intermediate_size": cfg.intermediate_size,
            "use_double_wide_mlp": cfg.use_double_wide_mlp,
            "num_hidden_layers": cfg.num_hidden_layers,
            "layer_types": cfg.layer_types,
            "num_attention_heads": cfg.num_attention_heads,
            "num_key_value_heads": cfg.num_key_value_heads,
            "num_global_key_value_heads": cfg.num_global_key_value_heads,
            "head_dim": cfg.head_dim,
            "global_head_dim": cfg.global_head_dim,
            "attention_k_eq_v": cfg.attention_k_eq_v,
            "num_kv_shared_layers": cfg.num_kv_shared_layers,
            "sliding_window": cfg.sliding_window,
            "hidden_size_per_layer_input": cfg.hidden_size_per_layer_input,
            "vocab_size": cfg.vocab_size,
            "vocab_size_per_layer_input": cfg.vocab_size_per_layer_input,
            "max_position_embeddings": cfg.max_position_embeddings,
            "rms_norm_eps": cfg.rms_norm_eps,
            "final_logit_softcapping": cfg.final_logit_softcapping,
            "tie_word_embeddings": cfg.tie_word_embeddings,
            "rope_parameters": {
                "sliding_attention": { "rope_theta": cfg.sliding_rope_theta },
                "full_attention": {
                    "rope_theta": cfg.full_rope_theta,
                    "partial_rotary_factor": cfg.full_partial_rotary_factor,
                }
            }
        }
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg_json).expect("gemma4 cfg json"),
    )
    .expect("write gemma4 config.json");

    let mut rel_names: Vec<String> =
        vec!["embed_tokens.weight".to_string(), "norm.weight".to_string()];
    if !cfg.tie_word_embeddings {
        rel_names.push("lm_head.weight".to_string());
    }
    if cfg.hidden_size_per_layer_input > 0 {
        rel_names.extend([
            "embed_tokens_per_layer.weight".to_string(),
            "per_layer_model_projection.weight".to_string(),
            "per_layer_projection_norm.weight".to_string(),
        ]);
    }
    for l in 0..cfg.num_hidden_layers {
        rel_names.push(format!("layers.{l}.input_layernorm.weight"));
        rel_names.push(format!("layers.{l}.self_attn.q_proj.weight"));
        rel_names.push(format!("layers.{l}.self_attn.q_norm.weight"));
        if !cfg.is_kv_shared_layer(l) {
            rel_names.push(format!("layers.{l}.self_attn.k_proj.weight"));
            rel_names.push(format!("layers.{l}.self_attn.k_norm.weight"));
            if !cfg.layer_k_eq_v(l) {
                rel_names.push(format!("layers.{l}.self_attn.v_proj.weight"));
            }
        }
        rel_names.extend([
            format!("layers.{l}.self_attn.o_proj.weight"),
            format!("layers.{l}.post_attention_layernorm.weight"),
            format!("layers.{l}.pre_feedforward_layernorm.weight"),
            format!("layers.{l}.mlp.gate_proj.weight"),
            format!("layers.{l}.mlp.up_proj.weight"),
            format!("layers.{l}.mlp.down_proj.weight"),
            format!("layers.{l}.post_feedforward_layernorm.weight"),
            format!("layers.{l}.layer_scalar"),
        ]);
        if cfg.hidden_size_per_layer_input > 0 {
            rel_names.extend([
                format!("layers.{l}.per_layer_input_gate.weight"),
                format!("layers.{l}.per_layer_projection.weight"),
                format!("layers.{l}.post_per_layer_input_norm.weight"),
            ]);
        }
    }

    let mut owned: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::with_capacity(rel_names.len());
    for rel in rel_names {
        let (shape, data) = model
            .read_tensor_f32(&rel)
            .unwrap_or_else(|e| panic!("read synthetic gemma4 tensor '{rel}': {e}"));
        let full_name = format!("model.language_model.{rel}");
        owned.push((full_name, shape, data));
    }
    let refs: Vec<(&str, Vec<usize>, Vec<f32>)> = owned
        .iter()
        .map(|(n, s, d)| (n.as_str(), s.clone(), d.clone()))
        .collect();
    write_safetensors_bf16(&dir.join("model.safetensors"), &refs);
}

#[test]
fn cli_compile_llm_refuses_uncalibrated_a16_o16_unless_explicitly_allowed() {
    let base =
        std::env::temp_dir().join(format!("n40c_cli_a16_calib_guard_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).expect("mkdir base");

    let calib_ok = base.join("calib_ok.txt");
    std::fs::write(&calib_ok, "2 7 13 29 41 53\n").expect("write calib_ok");
    let calib_empty = base.join("calib_empty.txt");
    std::fs::write(&calib_empty, "  \n\t , \n").expect("write calib_empty");

    let llama_dir = base.join("tiny_qwen3");
    write_tiny_llama_dir(&llama_dir);
    let gemma4_dir = base.join("tiny_gemma4_e2b");
    write_tiny_gemma4_dir(&gemma4_dir);

    // 1. All A16/O16 selectors without calibration fail closed on real --model-dir checkpoints.
    for (tag, mdir) in [("llama", &llama_dir), ("gemma4", &gemma4_dir)] {
        for (name, extra_args) in [
            ("a16_o16", vec!["--act-bits", "16", "--out-bits", "16"]),
            ("a16_o8", vec!["--act-bits", "16"]),
            ("a8_o16", vec!["--out-bits", "16"]),
            ("a16_projs", vec!["--a16-projs", "down_proj"]),
            ("o16_projs", vec!["--o16-projs", "sensitive"]),
        ] {
            let out_pack = base.join(format!("refused_{tag}_{name}.n40pack"));
            let out = Command::new(n40c_bin())
                .args(["compile-llm", "--model-dir"])
                .arg(mdir)
                .args(["--bits", "8", "--lm-head-bits", "8", "-o"])
                .arg(&out_pack)
                .args(&extra_args)
                .output()
                .expect("run n40c");
            assert!(
                !out.status.success(),
                "{tag}/{name} should fail without calibration; stdout={}",
                String::from_utf8_lossy(&out.stdout)
            );
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                stderr.contains("--calib-tokens-file")
                    && stderr.contains("--allow-uncalibrated-a16"),
                "{tag}/{name} stderr missing guidance: {stderr}"
            );
            assert!(
                !out_pack.exists(),
                "{tag}/{name} must not emit an output file"
            );
        }
    }

    // 2. Empty --calib-tokens-file and empty --calib-tokens fail closed even with opt-in flag.
    for allow in [false, true] {
        let out_pack = base.join(format!("empty_calib_file_{allow}.n40pack"));
        let mut cmd = Command::new(n40c_bin());
        cmd.args(["compile-llm", "--model-dir"])
            .arg(&gemma4_dir)
            .args([
                "--bits",
                "8",
                "--lm-head-bits",
                "8",
                "--act-bits",
                "16",
                "--out-bits",
                "16",
                "--calib-tokens-file",
            ])
            .arg(&calib_empty)
            .args(["-o"])
            .arg(&out_pack);
        if allow {
            cmd.arg("--allow-uncalibrated-a16");
        }
        let out = cmd.output().expect("run empty calib file");
        assert!(
            !out.status.success(),
            "empty calib file (allow={allow}) must fail"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("contains no token IDs"),
            "unexpected empty calib file stderr: {stderr}"
        );

        let out_inline = base.join(format!("empty_calib_inline_{allow}.n40pack"));
        let mut cmd2 = Command::new(n40c_bin());
        cmd2.args(["compile-llm", "--model-dir"])
            .arg(&gemma4_dir)
            .args([
                "--bits",
                "8",
                "--lm-head-bits",
                "8",
                "--act-bits",
                "16",
                "--out-bits",
                "16",
                "--calib-tokens",
                " , ",
                "-o",
            ])
            .arg(&out_inline);
        if allow {
            cmd2.arg("--allow-uncalibrated-a16");
        }
        let out2 = cmd2.output().expect("run empty inline calib");
        assert!(
            !out2.status.success(),
            "empty inline --calib-tokens (allow={allow}) must fail"
        );
        let stderr2 = String::from_utf8_lossy(&out2.stderr);
        assert!(
            stderr2.contains("contains no token IDs"),
            "unexpected empty inline calib stderr: {stderr2}"
        );
    }

    // 3. Default A8/O8 (including explicit --a16-projs none --o16-projs none AND unused
    //    selectors like --o16-projs qkv_proj without --fuse-qkv-mlp) still succeeds without calib
    //    and stays byte-identical to a plain W8A8/O8 build.
    let a8_pack = base.join("default_a8.n40pack");
    let out = Command::new(n40c_bin())
        .args(["compile-llm", "--model-dir"])
        .arg(&gemma4_dir)
        .args(["--oc-shards", "16"])
        .args([
            "--bits",
            "8",
            "--lm-head-bits",
            "8",
            "--a16-projs",
            "none",
            "--o16-projs",
            "none",
            "-o",
        ])
        .arg(&a8_pack)
        .output()
        .expect("run default a8");
    assert!(
        out.status.success(),
        "default A8 failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(a8_pack.exists());

    let qwen_plain = base.join("qwen_plain_a8.n40pack");
    let qwen_unused = base.join("qwen_unused_o16_qkv.n40pack");
    let out_plain = Command::new(n40c_bin())
        .args(["compile-llm", "--model-dir"])
        .arg(&llama_dir)
        .args(["--oc-shards", "4"])
        .args(["--bits", "8", "--lm-head-bits", "8", "-o"])
        .arg(&qwen_plain)
        .output()
        .expect("run plain qwen A8");
    assert!(
        out_plain.status.success(),
        "plain Qwen A8 failed: {}",
        String::from_utf8_lossy(&out_plain.stderr)
    );
    let out_unused = Command::new(n40c_bin())
        .args(["compile-llm", "--model-dir"])
        .arg(&llama_dir)
        .args(["--oc-shards", "4"])
        .args([
            "--bits",
            "8",
            "--lm-head-bits",
            "8",
            "--o16-projs",
            "qkv_proj",
            "-o",
        ])
        .arg(&qwen_unused)
        .output()
        .expect("run unused o16 qkv_proj");
    assert!(
        out_unused.status.success(),
        "unused --o16-projs qkv_proj on unfused Qwen A8 must succeed: {}",
        String::from_utf8_lossy(&out_unused.stderr)
    );
    assert_eq!(
        std::fs::read(&qwen_plain).expect("read plain"),
        std::fs::read(&qwen_unused).expect("read unused"),
        "unused --o16-projs qkv_proj must stay byte-identical to plain W8A8/O8"
    );
    // Turning on --fuse-qkv-mlp makes --o16-projs qkv_proj active, so it must fail closed.
    let qwen_fused_refused = base.join("qwen_fused_o16_qkv_refused.n40pack");
    let out_fused = Command::new(n40c_bin())
        .args(["compile-llm", "--model-dir"])
        .arg(&llama_dir)
        .args(["--oc-shards", "4"])
        .args([
            "--bits",
            "8",
            "--lm-head-bits",
            "8",
            "--fuse-qkv-mlp",
            "--o16-projs",
            "qkv_proj",
            "-o",
        ])
        .arg(&qwen_fused_refused)
        .output()
        .expect("run active fused o16 qkv_proj");
    assert!(
        !out_fused.status.success(),
        "active --fuse-qkv-mlp --o16-projs qkv_proj without calib must fail closed"
    );
    assert!(!qwen_fused_refused.exists());

    // 4. Both --calib-tokens-file and inline --calib-tokens succeed and emit calibrated scales,
    //    while --allow-uncalibrated-a16 succeeds with fallback scales and prints a warning.
    for (tag, mdir) in [("llama", &llama_dir), ("gemma4", &gemma4_dir)] {
        let uncal_pack = base.join(format!("{tag}_uncal.n40pack"));
        let out = Command::new(n40c_bin())
            .args(["compile-llm", "--model-dir"])
            .arg(mdir)
            .args(["--oc-shards", if tag == "llama" { "4" } else { "16" }])
            .args([
                "--bits",
                "8",
                "--lm-head-bits",
                "8",
                "--act-bits",
                "16",
                "--out-bits",
                "16",
                "--fuse-qkv-mlp",
                "--allow-uncalibrated-a16",
                "-o",
            ])
            .arg(&uncal_pack)
            .output()
            .expect("run allow-uncalibrated-a16 model-dir");
        assert!(
            out.status.success(),
            "{tag}: --allow-uncalibrated-a16 failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("--allow-uncalibrated-a16"),
            "{tag}: expected warning on stderr when using --allow-uncalibrated-a16"
        );

        let cal_file_pack = base.join(format!("{tag}_cal_file.n40pack"));
        let out = Command::new(n40c_bin())
            .args(["compile-llm", "--model-dir"])
            .arg(mdir)
            .args(["--oc-shards", if tag == "llama" { "4" } else { "16" }])
            .args([
                "--bits",
                "8",
                "--lm-head-bits",
                "8",
                "--act-bits",
                "16",
                "--out-bits",
                "16",
                "--fuse-qkv-mlp",
                "--calib-tokens-file",
            ])
            .arg(&calib_ok)
            .args(["--calib-seq-len", "6", "-o"])
            .arg(&cal_file_pack)
            .output()
            .expect("run calibrated file model-dir");
        assert!(
            out.status.success(),
            "{tag}: --calib-tokens-file failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );

        let cal_inline_pack = base.join(format!("{tag}_cal_inline.n40pack"));
        let out = Command::new(n40c_bin())
            .args(["compile-llm", "--model-dir"])
            .arg(mdir)
            .args(["--oc-shards", if tag == "llama" { "4" } else { "16" }])
            .args([
                "--bits",
                "8",
                "--lm-head-bits",
                "8",
                "--act-bits",
                "16",
                "--out-bits",
                "16",
                "--fuse-qkv-mlp",
                "--calib-tokens",
                "2,7,13,29,41,53",
                "-o",
            ])
            .arg(&cal_inline_pack)
            .output()
            .expect("run calibrated inline model-dir");
        assert!(
            out.status.success(),
            "{tag}: --calib-tokens failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );

        // Calibrated file and inline runs with identical tokens must produce byte-identical packs,
        // and both must carry per-channel scales distinct from the --allow-uncalibrated-a16 fallback.
        let uncal_bytes = std::fs::read(&uncal_pack).expect("read uncal pack");
        let cal_file_bytes = std::fs::read(&cal_file_pack).expect("read cal file pack");
        let cal_inline_bytes = std::fs::read(&cal_inline_pack).expect("read cal inline pack");
        assert_eq!(
            cal_file_bytes, cal_inline_bytes,
            "{tag}: --calib-tokens-file and --calib-tokens with identical tokens must match"
        );
        let r_uncal = N40PackReader::parse(&uncal_bytes).expect("parse uncal pack");
        let r_cal = N40PackReader::parse(&cal_file_bytes).expect("parse cal pack");
        let probe_entry = if tag == "gemma4" {
            "ple_model_proj_s0.n40"
        } else {
            "layer_00_o_proj_s0.n40"
        };
        let u_n40 = N40File::parse(&r_uncal.read_entry(probe_entry).expect("read uncal entry"))
            .expect("parse uncal n40");
        let c_n40 = N40File::parse(&r_cal.read_entry(probe_entry).expect("read cal entry"))
            .expect("parse cal n40");
        let u_scales = &u_n40.bundles[0].outputs[0].scales;
        let c_scales = &c_n40.bundles[0].outputs[0].scales;
        assert_ne!(
            u_scales, c_scales,
            "{tag}: calibrated {probe_entry} scales must differ from uncalibrated fallback"
        );
        assert!(
            c_scales.len() > 1,
            "{tag}: calibrated {probe_entry} must carry per-channel output scales, got len={}",
            c_scales.len()
        );
    }

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
#[ignore = "requires the Qwen3-1.7B snapshot and the shipped 1,024-token calibration file"]
fn qwen3_w8a16_gptq_pack_is_byte_identical() {
    let model = std::env::var_os("N40C_QWEN3_1P7B_MODEL_DIR").expect(
        "set N40C_QWEN3_1P7B_MODEL_DIR to snapshot 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    );
    let calib = std::env::var_os("N40C_QWEN3_1P7B_CALIB_1K")
        .expect("set N40C_QWEN3_1P7B_CALIB_1K to qwen3_1p7b_calib_1024.txt");
    let pack =
        std::env::temp_dir().join(format!("n40c_qwen3_w8a16_{}.n40pack", std::process::id()));
    let status = Command::new(n40c_bin())
        .args(["compile-llm", "--model-dir"])
        .arg(model)
        .args([
            "--core-mode",
            "global8",
            "--oc-shards",
            "1",
            "--fuse-qkv-mlp",
            "--n40-version",
            "8",
            "--bits",
            "8",
            "--lm-head-bits",
            "8",
            "--weights",
            "gptq",
            "--imatrix-lambda",
            "0",
            "--w4-full-range",
            "--hadamard",
            "--act-bits",
            "16",
            "--out-bits",
            "16",
            "--o16-out-headroom",
            "4",
            "--prefill-batch",
            "64",
            "--calib-seq-len",
            "256",
            "--calib-tokens-file",
        ])
        .arg(calib)
        .arg("--output")
        .arg(&pack)
        .status()
        .expect("run n40c compile-llm");
    assert!(status.success(), "compile W8A16 Qwen3-1.7B");

    let bytes = std::fs::read(&pack).expect("read the W8A16 pack");
    std::fs::remove_file(pack).expect("remove the generated W8A16 pack");
    assert_eq!(
        n40c_ext::hex_encode(&n40c_ext::sha256_bytes(&bytes)),
        "2bc96e86ae90c1350cf7716e156041491af19b5b694de09750d371bf86c7678d"
    );
}

#[test]
fn gptq_calibration_prior_default_needs_calibration_and_skips_gemma4() {
    let base = std::env::temp_dir().join(format!("n40c_cli_gptq_prior_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).expect("mkdir base");
    let calib = base.join("calib.txt");
    std::fs::write(&calib, "2 7 13 29 41 53 61 3 11 17 23 31\n").expect("write calib");
    let llama_dir = base.join("tiny_qwen3");
    write_tiny_llama_dir(&llama_dir);
    let gemma4_dir = base.join("tiny_gemma4_e2b");
    write_tiny_gemma4_dir(&gemma4_dir);
    // The shard counts of the plain A8 builds above, whose geometries pass validation.
    let build = |dir: &Path, name: &str, extra: &[&str]| {
        let out_pack = base.join(name);
        let shards = if dir == gemma4_dir.as_path() {
            "16"
        } else {
            "4"
        };
        let out = Command::new(n40c_bin())
            .args(["compile-llm", "--model-dir"])
            .arg(dir)
            .args(["--oc-shards", shards, "--bits", "8", "--lm-head-bits", "8"])
            .args(["--weights", "gptq", "-o"])
            .arg(&out_pack)
            .args(extra)
            .output()
            .expect("run n40c");
        assert!(
            out.status.success(),
            "{name}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let bytes = std::fs::read(&out_pack).expect("read pack");
        N40PackReader::parse(&bytes)
            .expect("parse pack")
            .manifest
            .xylo_ext
            .xylo_quant
            .and_then(|q| q.gptq_prior)
            .map(|g| g.lambda)
    };
    let calib_args = ["--calib-tokens-file", calib.to_str().unwrap()];
    // Calibrated GPTQ builds get the prior at strength 1 unless --imatrix-lambda says otherwise.
    assert_eq!(build(&llama_dir, "default.n40pack", &calib_args), Some(1.0));
    let mut off = calib_args.to_vec();
    off.extend(["--imatrix-lambda", "0"]);
    assert_eq!(build(&llama_dir, "off.n40pack", &off), None);
    // Without calibration tokens there is nothing to build it from, and nothing is recorded.
    assert_eq!(build(&llama_dir, "uncalibrated.n40pack", &[]), None);
    // Gemma 4 builds go without the default prior.
    assert_eq!(build(&gemma4_dir, "gemma4.n40pack", &calib_args), None);
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn gemma4_w4_gptq_keeps_its_range_unless_asked() {
    let base = std::env::temp_dir().join(format!("n40c_cli_gemma4_w4fr_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).expect("mkdir base");
    let calib = base.join("calib.txt");
    std::fs::write(&calib, "2 7 13 29 41 53 61 3 11 17 23 31\n").expect("write calib");
    let gemma4_dir = base.join("tiny_gemma4_e2b");
    write_tiny_gemma4_dir(&gemma4_dir);
    let build = |name: &str, extra: &[&str]| {
        let out_pack = base.join(name);
        let out = Command::new(n40c_bin())
            .args(["compile-llm", "--model-dir"])
            .arg(&gemma4_dir)
            .args(["--oc-shards", "16", "--bits", "4", "--lm-head-bits", "8"])
            .args(["--weights", "gptq", "--calib-tokens-file"])
            .arg(&calib)
            .arg("-o")
            .arg(&out_pack)
            .args(extra)
            .output()
            .expect("run n40c");
        assert!(
            out.status.success(),
            "{name}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        std::fs::read(&out_pack).expect("read pack")
    };
    // Gemma 4 W4 GPTQ stays on [-7, 7] unless --w4-full-range is given.
    let default = build("default.n40pack", &[]);
    assert_eq!(default, build("narrow.n40pack", &["--no-w4-full-range"]));
    assert_ne!(default, build("full.n40pack", &["--w4-full-range"]));
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn synthetic_llama_defaults_to_global8_and_single_core_also_validates() {
    let dir = std::env::temp_dir().join(format!("n40c_synthetic_default_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join("synthetic.n40pack");
    let run = |extra: &[&str]| {
        Command::new(n40c_bin())
            .args(["compile-llm", "--synthetic-llama"])
            .args(extra)
            .arg("-o")
            .arg(&out)
            .output()
            .expect("run n40c compile-llm")
    };
    // Without --core-mode the synthetic model builds in Global8 and passes validation.
    let res = run(&[]);
    assert!(
        res.status.success(),
        "default synthetic build failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let stdout = String::from_utf8_lossy(&res.stdout);
    assert!(stdout.contains("mode=Global8"), "{stdout}");
    assert!(N40PackReader::parse(&std::fs::read(&out).unwrap()).is_ok());
    // Explicit single-core builds also pass structural validation.
    let res = run(&["--core-mode", "single"]);
    assert!(
        res.status.success(),
        "single-core synthetic build failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let stdout = String::from_utf8_lossy(&res.stdout);
    assert!(stdout.contains("mode=Single"), "{stdout}");
    assert!(N40PackReader::parse(&std::fs::read(&out).unwrap()).is_ok());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn npu_offload_is_refused_until_its_ops_are_implemented() {
    let dir = std::env::temp_dir().join(format!("n40c_npu_offload_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join("offload.n40pack");
    let res = Command::new(n40c_bin())
        .args(["compile-llm", "--synthetic-llama", "--npu-offload", "-o"])
        .arg(&out)
        .output()
        .expect("run n40c compile-llm");
    assert!(!res.status.success(), "--npu-offload build passed");
    let stderr = String::from_utf8_lossy(&res.stderr);
    for needle in [
        "not yet implemented",
        "kv_append",
        "attention_qk",
        "softmax",
        "attention_pv",
    ] {
        assert!(stderr.contains(needle), "{needle}: {stderr}");
    }
    assert!(!stderr.contains("rmsnorm"), "{stderr}");
    assert!(!out.exists(), "refused build wrote a pack");
    let _ = std::fs::remove_dir_all(&dir);
}
