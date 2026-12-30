// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use dxcc::npy;
use dxcc_ir::{Graph, Node, Tensor, Value};
use std::path::PathBuf;
use std::process::Command;

fn graph(nchw: Vec<usize>, const_shape: &[usize], reversed: bool, intermediate: bool) -> Graph {
    let mut g = Graph {
        name: "constant-add".into(),
        inputs: vec![Value { name: "x".into(), shape: nchw.clone() }],
        outputs: vec![Value { name: "y".into(), shape: nchw }],
        ..Graph::default()
    };
    let mut w = vec![0.0; 64 * 64];
    for ch in 0..64 {
        w[ch * 64 + ch] = 1.0;
    }
    g.consts.insert("w".into(), Tensor::f32(vec![64, 64, 1, 1], w));
    let data = (0..const_shape.iter().product::<usize>()).map(|i| ((i * 53 % 255) as f32 - 127.0) / 127.0).collect();
    g.consts.insert("offset".into(), Tensor::f32(const_shape.to_vec(), data));
    g.nodes.push(Node::new("image", "Conv", &["x", "w"], &["image"]));
    let operands = if reversed { ["offset", "image"] } else { ["image", "offset"] };
    let sum = if intermediate { "sum" } else { "y" };
    g.nodes.push(Node::new("offset_add", "Add", &operands, &[sum]));
    if intermediate {
        g.nodes.push(Node::new("result", "Conv", &[sum, "w"], &["y"]));
    }
    g
}

fn compile(name: &str, g: &Graph) -> (PathBuf, Vec<f32>, std::process::Output) {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let onnx = dir.join(format!("cnn_add_{name}.onnx"));
    let input = dir.join(format!("cnn_add_{name}.npy"));
    let dxnn = dir.join(format!("cnn_add_{name}.dxnn"));
    let shape = &g.inputs[0].shape;
    let x: Vec<f32> = (0..shape.iter().product::<usize>()).map(|i| ((i * 23 % 255) as f32 - 80.0) / 127.0).collect();
    std::fs::write(&onnx, dxcc_onnx::to_bytes(g, "test")).unwrap();
    npy::write_f32(&input, shape, &x).unwrap();
    let outcome =
        Command::new(env!("CARGO_BIN_EXE_dxcc")).arg("cnn").arg(onnx).arg("--calib").arg(input).arg("-o").arg(&dxnn).output().unwrap();
    (dxnn, x, outcome)
}

#[test]
fn constant_add_matches_float_in_either_operand_order() {
    for (name, reversed, intermediate, h, w) in [
        ("final", false, false, 2, 5),
        ("reversed", true, false, 2, 5),
        ("intermediate", false, true, 2, 5),
        ("multiple_banks", false, false, 48, 48),
    ] {
        let shape = [1, 64, h, w];
        let g = graph(shape.to_vec(), &shape, reversed, intermediate);
        let (dxnn, x, result) = compile(name, &g);
        assert!(result.status.success(), "{name}: {}", String::from_utf8_lossy(&result.stderr));
        for cmd in ["validate", "roundtrip"] {
            let check = Command::new(env!("CARGO_BIN_EXE_dxcc")).arg(cmd).arg(&dxnn).output().unwrap();
            assert!(check.status.success(), "{name} {cmd}: {}", String::from_utf8_lossy(&check.stderr));
        }
        let y = dxcc_sim::Graph::read(dxnn).unwrap().run(&x).unwrap();
        let constant = g.consts["offset"].to_f32().unwrap();
        let reference: Vec<f32> = x.iter().zip(constant).map(|(a, b)| a + b).collect();
        assert_eq!(y.len(), reference.len());
        assert!(dxcc::cosine(&y, &reference) > 0.9999, "{name}: cosine {}", dxcc::cosine(&y, &reference));
        let max_error = y.iter().zip(reference).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_error < 0.025, "{name}: max error {max_error}");
    }
}

#[test]
fn constant_add_rejects_broadcasting() {
    let (_, _, result) = compile("broadcast", &graph(vec![1, 64, 2, 5], &[1, 64, 1, 1], false, false));
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("Add initializer offset must have the full image shape [1, 64, 2, 5]"));
}

#[test]
fn constant_add_rejects_overflowing_intermediate_multiplier() {
    let shape = [1, 64, 2, 5];
    let mut g = graph(shape.to_vec(), &shape, false, true);
    g.nodes.remove(0);
    g.nodes[0].inputs[0] = "x".into();
    let sample: Vec<_> = (0..shape.iter().product()).map(|i| if i % 2 == 0 { 1e35f32 } else { -1e35 }).collect();
    // The float sum is exactly zero, so its quantization step is tiny even though the
    // constant itself needs a large step.
    g.consts.insert("offset".into(), Tensor::f32(shape.to_vec(), sample.iter().map(|&v| -v).collect()));
    let onnx = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("cnn_add_multiplier_overflow.onnx");
    std::fs::write(&onnx, dxcc_onnx::to_bytes(&g, "test")).unwrap();
    let err = dxcc::cnn::lower(&onnx, &[sample]).err().expect("an infinite residual multiplier must be rejected");
    assert!(err.to_string().contains("residual multiplier must be finite"), "{err:#}");
}
