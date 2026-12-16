// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! End-to-end CLI checks for decode, prefill and output sharding.

use dxcc::npy;
use dxcc_container::Dxnn;
use std::process::Command;

#[test]
fn compile_modes_preserve_weights_shapes_and_host_scales() {
    let dir = std::env::temp_dir().join(format!("dxcc-projections-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let dxcc = |args: &[&str], ok: bool| {
        let out = Command::new(env!("CARGO_BIN_EXE_dxcc")).current_dir(&dir).args(args).output().unwrap();
        assert_eq!(out.status.success(), ok, "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
    };
    let compile = |model: &str, calib: &str, output: &str, flags: &[&str]| {
        let mut args = vec!["compile", model, "--calib", calib, "-o", output];
        args.extend(flags);
        dxcc(&args, true);
        dxcc(&["validate", output], true);
        Dxnn::read(dir.join(output)).unwrap()
    };
    let (k, n, s) = (256, 192, 16);
    let w: Vec<_> = (0..k * n).map(|i| ((i * 29) % 127) as f32 / 64. - 1.).collect();
    let bias = vec![0.25; n];
    let model = dxcc_onnx::linear_model(k, n, &w, Some(&bias), false, 18);
    let mut graph = dxcc_onnx::from_model(&dxcc_onnx::decode_model(&model).unwrap()).unwrap();
    graph.inputs[0].shape[3] = s;
    graph.outputs[0].shape[3] = s;
    std::fs::write(dir.join("decode.onnx"), model).unwrap();
    std::fs::write(dir.join("batch.onnx"), dxcc_onnx::to_bytes(&graph, "dxcc")).unwrap();
    std::fs::write(dir.join("flat.onnx"), dxcc_onnx::linear_model(k, n, &w, Some(&bias), true, 18)).unwrap();
    let x: Vec<_> = (0..s * k).map(|i| ((i * 7) % 131) as f32 / 64. - 1.).collect();
    let nchw: Vec<_> = (0..k).flat_map(|i| x[i..].iter().step_by(k).copied()).collect();
    npy::write_f32(dir.join("rows.npy"), &[s, k], &x).unwrap();
    npy::write_f32(dir.join("nchw.npy"), &[1, k, 1, s], &nchw).unwrap();
    let weight = &["compiled_data", "M1A_4K", "npu_0", "weight"];
    let info = &["compiled_data", "M1A_4K", "npu_0", "rmap_info"];

    let mut decode = compile("decode.onnx", "rows.npy", "base.dxnn", &[]);
    for choice in ["1", "auto"] {
        let mut same = compile("decode.onnx", "rows.npy", "same.dxnn", &["--k-split", choice]);
        assert_eq!(decode.to_bytes(), same.to_bytes());
    }
    for model in ["decode.onnx", "batch.onnx", "flat.onnx"] {
        let batch = compile(model, "nchw.npy", "batch.dxnn", &["--prefill-seq", "16"]);
        assert_eq!(decode.section(weight), batch.section(weight));
        let json = batch.section_json(info).unwrap();
        assert_eq!(json["inputs"][0]["shape"], serde_json::json!([1, k, 1, s]));
        assert_eq!(json["outputs"][0]["shape_encoded"], serde_json::json!([1, 1, s, n]));
        assert_eq!(batch.section_json(&["compile_config"]).unwrap()["input_shapes"]["x"], serde_json::json!([1, k, 1, s]));
    }
    let plus = compile("decode.onnx", "rows.npy", "plus.dxnn", &["--plus", "rtn", "--scales", "decode.json"]);
    let batch = compile("batch.onnx", "nchw.npy", "plus-batch.dxnn", &["--prefill-seq", "16", "--plus", "rtn", "--scales", "batch.json"]);
    assert_eq!(plus.section(weight), batch.section(weight));
    let host = |name: &str| serde_json::from_slice::<serde_json::Value>(&std::fs::read(dir.join(name)).unwrap()).unwrap();
    let (a, b) = (host("decode.json"), host("batch.json"));
    for key in ["alpha", "clip", "in_scale", "bias", "inv", "off"] {
        assert_eq!(a[key], b[key]);
    }
    dxcc(
        &[
            "compile",
            "flat.onnx",
            "--calib",
            "rows.npy",
            "-o",
            "part.dxnn",
            "--plus",
            "rtn",
            "--scales",
            "split.json",
            "--split",
            "128",
            "--k-split",
            "4",
            "--prefill-seq",
            "16",
        ],
        true,
    );
    dxcc(&["validate", "part00.dxnn", "part01.dxnn"], true);
    for (shard, width) in [("part00.dxnn", 128), ("part01.dxnn", 64)] {
        let g = Dxnn::read(dir.join(shard)).unwrap();
        assert_eq!(g.section(weight).unwrap().len(), width * (k + 4 * 8));
        assert_eq!(g.section_json(info).unwrap()["outputs"][0]["shape"], serde_json::json!([1, width, 1, s]));
    }
    for (flag, v) in [("--prefill-seq", "0"), ("--prefill-seq", "129"), ("--k-split", "0"), ("--k-split", "5")] {
        dxcc(&["compile", "decode.onnx", "--calib", "rows.npy", "-o", "bad.dxnn", flag, v], false);
    }
    assert!(!dir.join("bad.dxnn").exists());
    std::fs::remove_dir_all(&dir).unwrap();
}
