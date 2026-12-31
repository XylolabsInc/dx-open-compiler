// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! End-to-end CLI tests for `n40c` `@MMA xylo_ext` and `.n40pack` commands.

use std::process::Command;

use n40c_ext::{ArchFamily, XyloArch, XyloDynParams, XyloExt};
use n40c_target::{Npu40GemmIsaKnobs, Npu40GemmSpec, CoreMode, compile_npu40_gemm};

fn n40c_bin() -> &'static str {
    env!("CARGO_BIN_EXE_n40c")
}

#[test]
fn cli_ext_attach_inspect_bundle_and_pack_hf_roundtrip() {
    let base = std::env::temp_dir().join(format!("n40c_cli_ext_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).expect("mkdir");

    // 1. Generate a synthetic ONNX model and compile it for the simulator, and one projection for
    // the card.
    let onnx_path = base.join("linear.onnx");
    let sim_path = base.join("linear.n40");
    let st = Command::new(n40c_bin())
        .args(["testgen", "linear", "-o"])
        .arg(&onnx_path)
        .status()
        .expect("run testgen");
    assert!(st.success(), "testgen failed");

    let st = Command::new(n40c_bin())
        .args(["compile"])
        .arg(&onnx_path)
        .args(["-o"])
        .arg(&sim_path)
        .args(["--n40-version", "8", "--mode", "single"])
        .status()
        .expect("run compile");
    assert!(st.success(), "compile failed");
    // It has no program, so it must not look like a card file.
    assert!(std::fs::read(&sim_path).unwrap().starts_with(b".MXS"));

    let n40_path = base.join("card.n40");
    let card = compile_npu40_gemm(&Npu40GemmSpec {
        name: "card",
        m: 1,
        k: 256,
        n: 256,
        bits: 8,
        w_q: &vec![1i8; 256 * 256],
        w_scales: &[0.01; 256],
        bias: None,
        in_scale: 0.05,
        out_scale: 0.05,
        out_scales: None,
        n40_version: 8,
        core_mode: CoreMode::Single,
        knobs: Npu40GemmIsaKnobs::default(),
    })
    .unwrap()
    .to_bytes();
    assert!(card.starts_with(b"\x2e\x4d\x58\x51"));
    std::fs::write(&n40_path, card).unwrap();

    // 2. Attach xylo_ext JSON via `n40c ext-attach` and verify via `n40c ext-inspect` + `n40c validate`.
    let ext = XyloExt {
        xylo_dyn_params: Some(XyloDynParams::npu40_pciecard_default()),
        xylo_arch: Some(XyloArch::new(ArchFamily::Qwen3)),
        ..XyloExt::default()
    };
    let ext_json_path = base.join("xylo_ext.json");
    std::fs::write(&ext_json_path, serde_json::to_vec_pretty(&ext).unwrap()).expect("write ext");

    let ext_n40_path = base.join("linear_ext.n40");
    let st = Command::new(n40c_bin())
        .args(["ext-attach"])
        .arg(&n40_path)
        .args(["--ext"])
        .arg(&ext_json_path)
        .args(["-o"])
        .arg(&ext_n40_path)
        .status()
        .expect("run ext-attach");
    assert!(st.success(), "ext-attach failed");

    let out = Command::new(n40c_bin())
        .args(["ext-inspect"])
        .arg(&ext_n40_path)
        .output()
        .expect("run ext-inspect");
    assert!(out.status.success(), "ext-inspect failed");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("\"Qwen3\""), "expected Qwen3 in {stdout}");

    // Standard `n40c validate` and `n40c roundtrip` must still pass 100%!
    let st = Command::new(n40c_bin())
        .args(["validate"])
        .arg(&ext_n40_path)
        .status()
        .expect("run validate");
    assert!(st.success(), "validate failed on enriched n40");

    let st = Command::new(n40c_bin())
        .args(["roundtrip"])
        .arg(&ext_n40_path)
        .status()
        .expect("run roundtrip");
    assert!(st.success(), "roundtrip failed on enriched n40");

    // A pack runs on the card, so the simulator's file is refused.
    let out = Command::new(n40c_bin())
        .args(["bundle", "--out"])
        .arg(base.join("sim.n40pack"))
        .args(["--n40", &format!("decoder.n40={}", sim_path.display())])
        .output()
        .expect("run bundle");
    assert!(!out.status.success(), "bundle took a file without programs");
    assert!(String::from_utf8_lossy(&out.stderr).contains("holds no program"));

    // 3. Build a `.n40pack` via `n40c bundle` and inspect with `--verify`.
    let arch_json_path = base.join("arch.json");
    std::fs::write(
        &arch_json_path,
        serde_json::to_vec_pretty(&XyloArch::new(ArchFamily::Yolo)).unwrap(),
    )
    .expect("write arch");
    let host_bin_path = base.join("embed.bin");
    std::fs::write(&host_bin_path, vec![0x33u8; 16_384]).expect("write host bin");
    let tok_path = base.join("tokenizer.json");
    std::fs::write(&tok_path, br#"{"version":"1.0"}"#).expect("write tok");

    let bundle_path = base.join("model.n40pack");
    let st = Command::new(n40c_bin())
        .args(["bundle", "--out"])
        .arg(&bundle_path)
        .args(["--arch"])
        .arg(&arch_json_path)
        .args(["--n40", &format!("decoder.n40={}", ext_n40_path.display())])
        .args([
            "--host-tensor",
            &format!("embed_tokens={}", host_bin_path.display()),
        ])
        .args(["--tokenizer"])
        .arg(&tok_path)
        .args(["--chunk-mib", "1", "--compress", "lz4"])
        .status()
        .expect("run bundle");
    assert!(st.success(), "bundle failed");

    let out = Command::new(n40c_bin())
        .args(["inspect-bundle"])
        .arg(&bundle_path)
        .args(["--verify"])
        .output()
        .expect("run inspect-bundle");
    assert!(out.status.success(), "inspect-bundle --verify failed");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("Verify:   PASS"), "stdout: {stdout}");

    // 4. Pack a synthetic HF directory via `n40c pack-hf-bundle` and verify.
    let hf_dir = base.join("Llama-3.2-1B-npu40-rb");
    std::fs::create_dir_all(&hf_dir).expect("mkdir hf");
    std::fs::copy(&n40_path, hf_dir.join("decoder.n40")).expect("copy decoder");
    std::fs::write(
        hf_dir.join("config.json"),
        br#"{"model_type":"llama","hidden_size":2048,"vocab_size":128256}"#,
    )
    .expect("write cfg");
    std::fs::write(hf_dir.join("tokenizer.json"), br#"{"version":"1.0"}"#).expect("write tok");

    let hf_pack_path = base.join("llama.n40pack");
    let st = Command::new(n40c_bin())
        .args(["pack-hf-bundle"])
        .arg(&hf_dir)
        .args(["-o"])
        .arg(&hf_pack_path)
        .args(["--chunk-mib", "64", "--compress", "zstd"])
        .status()
        .expect("run pack-hf-bundle");
    assert!(st.success(), "pack-hf-bundle failed");

    let out = Command::new(n40c_bin())
        .args(["inspect-bundle"])
        .arg(&hf_pack_path)
        .args(["--verify"])
        .output()
        .expect("run inspect-bundle hf");
    assert!(out.status.success(), "inspect-bundle hf failed");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("Llama3"), "stdout: {stdout}");
    assert!(stdout.contains("Verify:   PASS"), "stdout: {stdout}");

    let _ = std::fs::remove_dir_all(&base);
}
