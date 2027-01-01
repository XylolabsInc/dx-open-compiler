// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! End-to-end CLI checks for decode, prefill and output sharding.

use dxcc::npy;
use dxcc_container::Dxnn;
use std::process::Command;

#[test]
fn sim_and_check_read_linear_graphs_from_bundles() {
    let dir = std::env::temp_dir().join(format!("dxcc-linear-bundle-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let dxcc = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_dxcc")).current_dir(&dir).args(args).output().unwrap()
    };
    let run = |args: &[&str]| {
        let out = dxcc(args);
        assert!(out.status.success(), "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
    };

    run(&["testgen", "--k", "64", "--n", "64", "--flat", "-o", "."]);
    run(&["compile", "model.onnx", "--calib", "calib.npy", "-o", "linear.dxnn"]);
    std::fs::write(dir.join("arch.json"), r#"{"family":"Vision","model_name":"linear"}"#).unwrap();
    run(&["sim", "linear.dxnn", "--input", "inputs.npy", "-o", "reference.npy"]);
    let reference = std::fs::read(dir.join("reference.npy")).unwrap();
    for bundle in ["linear.dxpack", "linear.xyloq"] {
        run(&["bundle", "-o", bundle, "--arch", "arch.json", "--graph", "linear=linear.dxnn"]);
        run(&["sim", bundle, "--input", "inputs.npy", "-o", "sim.npy"]);
        assert_eq!(std::fs::read(dir.join("sim.npy")).unwrap(), reference);
        run(&["check", "model.onnx", bundle, "--input", "inputs.npy"]);
    }
    run(&["bundle", "-o", "multi.xyloq", "--arch", "arch.json", "--graph", "a=linear.dxnn",
        "--graph", "b=linear.dxnn"]);
    let missing = dxcc(&["sim", "multi.xyloq", "--input", "inputs.npy", "-o", "sim.npy"]);
    assert!(!missing.status.success());
    assert!(String::from_utf8_lossy(&missing.stderr).contains("specify --graph"));
    run(&["sim", "multi.xyloq", "--graph", "b", "--input", "inputs.npy", "-o", "sim.npy"]);
    assert_eq!(std::fs::read(dir.join("sim.npy")).unwrap(), reference);
    std::fs::remove_dir_all(&dir).unwrap();
}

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

#[test]
fn compile_folds_constant_int4_qdq_for_prefill() {
    use dxcc_ir::{Attr, Data, Node, Tensor, elem};
    use dxcc_onnx::{decode_model, from_model, linear_model, to_bytes};

    let dir = std::env::temp_dir().join(format!("dxcc-weight-qdq-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (k, n, rows) = (64, 64, 16);
    let scales: Vec<_> = (0..n).map(|i| if i % 2 == 0 { 0.25 } else { 0.5 }).collect();
    let values = [-10.0, -1.5, -0.5, 0.5, 1.5, 2.5, 7.5, 10.0];
    let codes = [-8.0, -2.0, 0.0, 0.0, 2.0, 2.0, 7.0, 7.0];
    let weights = |base: &[f32]| -> Vec<f32> { (0..n * k).map(|i| base[(i / k + i % k) % base.len()] * scales[i / k]).collect() };
    let model = linear_model(k, n, &weights(&values), None, false, 21);
    let mut graph = from_model(&decode_model(&model).unwrap()).unwrap();
    graph.inputs[0].shape[3] = rows;
    graph.outputs[0].shape[3] = rows;
    let weight = graph.nodes[0].inputs[1].clone();
    let plain = Tensor::f32(vec![n, k, 1, 1], weights(&codes));
    let mut reference = graph.clone();
    reference.consts.insert(weight.clone(), plain);

    graph.consts.insert("scale".into(), Tensor::f32(vec![n], scales));
    graph.consts.insert("zero".into(), Tensor { shape: vec![n], data: Data::Raw { elem_type: elem::INT4, bytes: vec![0; n / 2] } });
    graph.nodes[0].inputs[1] = "dequantized".into();
    graph.nodes.splice(
        0..0,
        [
            Node::new("q", "QuantizeLinear", &[&weight, "scale", "zero"], &["quantized"]).with("axis", Attr::Int(-4)),
            Node::new("dq", "DequantizeLinear", &["quantized", "scale", "zero"], &["dequantized"]).with("axis", Attr::Int(0)),
        ],
    );

    npy::write_f32(dir.join("rows.npy"), &[2, k], &[vec![-1.0; k], vec![1.0; k]].concat()).unwrap();
    for (name, graph) in [("plain", reference), ("qdq", graph)] {
        std::fs::write(dir.join(format!("{name}.onnx")), to_bytes(&graph, "test")).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_dxcc"))
            .current_dir(&dir)
            .args(["compile", &format!("{name}.onnx"), "--calib", "rows.npy", "--prefill-seq", "16", "-o", &format!("{name}.dxnn")])
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    }
    let weight = &["compiled_data", "M1A_4K", "npu_0", "weight"];
    let read = |name| Dxnn::read(dir.join(name)).unwrap();
    assert_eq!(read("plain.dxnn").section(weight).unwrap(), read("qdq.dxnn").section(weight).unwrap());
    std::fs::remove_dir_all(&dir).unwrap();
}
