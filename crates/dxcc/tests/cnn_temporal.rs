// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Exercise the actual ONNX -> calibration -> commands -> simulator path.
use dxcc::npy;
use dxcc_container::Dxnn;
use dxcc_ir::{Attr, Graph, Node, Tensor, Value};
use dxcc_target::{
    ConvSpec,
    m1a::{BANK_BYTES, LANES, SRAM_BANKS},
    m1a_conv::conv_steps,
};
use std::path::PathBuf;
use std::process::Command;

fn check(name: &str, c: usize, n: usize, w: usize, s: usize, add: bool, square: bool) {
    let ow = w.div_ceil(s);
    let xs = vec![1, c, 1, w];
    let ys = vec![1, n, 1, ow];
    let mut g = Graph {
        inputs: vec![Value { name: "mel".into(), shape: xs.clone() }],
        outputs: vec![Value { name: "y".into(), shape: ys.clone() }],
        ..Graph::default()
    };
    let mut seed = 19u32;
    let mut sample = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 16) as f32 / 32768.0 - 0.75
    };
    let x: Vec<_> = (0..w * c).map(|_| sample()).collect();
    let bias: Vec<_> = (0..n).map(|_| sample() * 0.25).collect();
    let offsets: Vec<_> = (0..ow * n).map(|_| if add { sample() } else { 0.0 }).collect();
    let kh = if square { 3 } else { 1 };
    let mut weight = vec![0.0; n * c * kh * 3];
    let mut expected = offsets.clone();
    // One distinct source per tap and output. Reference directly in NCHW, independent
    // of the planner's interval, halo, channel blocking and padding calculations.
    for o in 0..n {
        for (tap, coeff) in [0.5, -0.75, 1.0].into_iter().enumerate() {
            let i = (o * 47 + tap * 37) % c;
            weight[((o * c + i) * kh + kh / 2) * 3 + tap] = coeff;
            for t in 0..ow {
                let p = t * s + tap;
                if p > 0 && p <= w {
                    expected[o * ow + t] += coeff * x[i * w + p - 1];
                }
            }
        }
        for v in &mut expected[o * ow..(o + 1) * ow] {
            *v += bias[o];
        }
    }
    g.consts.insert("kernel".into(), Tensor::f32(vec![n, c, kh, 3], weight));
    g.consts.insert("bias".into(), Tensor::f32(vec![n], bias));
    let vertical = i64::from(square);
    g.nodes.push(
        Node::new("conv", "Conv", &["mel", "kernel", "bias"], &[if add { "middle" } else { "y" }])
            .with("strides", Attr::Ints(vec![if square { s as i64 } else { 1 }, s as i64]))
            .with("pads", Attr::Ints(vec![vertical, 1, vertical, 1])),
    );
    if add {
        g.consts.insert("positions".into(), Tensor::f32(ys.clone(), offsets));
        g.nodes.push(Node::new("positions_add", "Add", &["middle", "positions"], &["y"]));
    }
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let onnx = dir.join(format!("temporal_{name}.onnx"));
    let input = dir.join(format!("temporal_{name}.npy"));
    let dxnn = dir.join(format!("temporal_{name}.dxnn"));
    std::fs::write(&onnx, dxcc_onnx::to_bytes(&g, "test")).unwrap();
    npy::write_f32(&input, &xs, &x).unwrap();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_dxcc"));
    cmd.arg("cnn").arg(onnx).arg("--calib").arg(input).arg("-o").arg(&dxnn);
    if add {
        cmd.args(["--output-name-encoded", "%18"]);
    }
    let result = cmd.output().unwrap();
    assert!(result.status.success(), "{name}: {}", String::from_utf8_lossy(&result.stderr));
    for cmd in ["validate", "roundtrip"] {
        let result = Command::new(env!("CARGO_BIN_EXE_dxcc")).arg(cmd).arg(&dxnn).output().unwrap();
        assert!(result.status.success(), "{name} {cmd}: {}", String::from_utf8_lossy(&result.stderr));
    }
    let model = dxcc_sim::Graph::read(&dxnn).unwrap();
    assert_eq!((model.input_name(), model.output_name()), ("mel", "y"));
    assert_eq!(model.input_shape(), xs);
    assert_eq!(model.output_shape(), ys);
    let dx = Dxnn::read(&dxnn).unwrap();
    let info = dx.section_json(&["compiled_data", "M1A_4K", "npu_0", "rmap_info"]).unwrap();
    assert_eq!(info["inputs"][0]["name_encoded"], "%arg0");
    assert_eq!(info["inputs"][0]["shape_encoded"], serde_json::json!([1, 1, w, c]));
    assert_eq!(info["outputs"][0]["shape_encoded"], serde_json::json!([1, 1, ow, n]));
    if add {
        assert_eq!(info["outputs"][0]["name_encoded"], "%18");
    }
    let y = model.run(&x).unwrap();
    assert_eq!(y.len(), expected.len());
    let cosine = dxcc::cosine(&y, &expected);
    assert!(cosine > 0.9998, "{name}: cosine {cosine}");
    // A single wrong boundary sample can disappear in the overall cosine.
    for (i, (a, b)) in y.iter().zip(expected).enumerate() {
        assert!((a - b).abs() < 0.05, "{name}: channel {}, frame {}: {a} vs {b}", i / ow, i % ow);
    }
}

#[test]
fn temporal_weights_exceed_the_split_tile_limit() {
    check("weights", 704, 192, 11, 1, false, true);
}

#[test]
fn temporal_halo_and_stride_cover_both_right_edges() {
    for (name, w, s) in [("stride1", 3077, 1), ("stride2_even", 2052, 2), ("stride2_odd", 2051, 2)] {
        check(name, 128, 64, w, s, false, false);
    }
}

#[test]
fn temporal_conv_and_positional_add_tile_both_axes() {
    let conv = ConvSpec { c: 448, n: 832, h: 1, w: 639, k: 3, s: 2, depthwise: false };
    let add = ConvSpec { c: 832, w: 320, k: 1, s: 1, ..conv };
    for (spec, residual) in [(conv, false), (add, true)] {
        let steps = conv_steps(spec, residual, !residual).unwrap();
        assert!(steps.iter().any(|p| p.ch0[0] > 0 && p.out_cols.0 > 0));
    }
    check("both", conv.c, conv.n, conv.w, conv.s, true, false);
}

#[test]
fn cnn_rejects_malformed_convolutions_during_import_or_lowering() {
    let mut base = Graph {
        inputs: vec![Value { name: "x".into(), shape: vec![1, 16, 4, 4] }],
        outputs: vec![Value { name: "y".into(), shape: vec![1, 16, 4, 4] }],
        ..Graph::default()
    };
    base.consts.insert("w".into(), Tensor::f32(vec![16, 16, 1, 1], vec![0.5; 16 * 16]));
    base.consts.insert("b".into(), Tensor::f32(vec![16], vec![0.25; 16]));
    base.nodes.push(Node::new("conv", "Conv", &["x", "w", "b"], &["y"]));
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let sample = vec![vec![1.; 16 * 4 * 4]];
    let check = |name: &str, g: &Graph, expected: &str| {
        let file = dir.join(format!("cnn_invalid_{name}.onnx"));
        std::fs::write(&file, dxcc_onnx::to_bytes(g, "test")).unwrap();
        let err = dxcc::cnn::lower(&file, &sample).err().expect(name);
        assert!(err.to_string().contains(expected), "{name}: {err:#}");
    };

    for (name, attr, value) in [
        ("short_stride", "strides", vec![1]),
        ("zero_stride", "strides", vec![0, 0]),
        ("negative_stride", "strides", vec![-1, -1]),
        ("short_pads", "pads", vec![0, 0]),
        ("long_pads", "pads", vec![0; 5]),
        ("short_dilations", "dilations", vec![1]),
        ("long_dilations", "dilations", vec![1; 3]),
    ] {
        let mut g = base.clone();
        g.nodes[0].attrs.insert(attr.into(), Attr::Ints(value));
        check(name, &g, "two positive strides, four pads and two dilations");
    }
    let mut g = base.clone();
    g.nodes[0].attrs.insert("strides".into(), Attr::Int(1));
    check("stride_type", &g, "must be integer lists");
    for mode in ["VALID", "SAME_UPPER"] {
        let mut g = base.clone();
        g.nodes[0].attrs.insert("auto_pad".into(), Attr::Str(mode.into()));
        check(mode, &g, "auto_pad must be NOTSET");
    }
    let mut g = base.clone();
    g.consts.insert("w".into(), Tensor::f32(vec![16, 16, 1], vec![0.5; 16 * 16]));
    check("rank_three", &g, "weights must be rank four");

    for channels in [8, 32] {
        let mut g = base.clone();
        g.consts.insert("w".into(), Tensor::f32(vec![16, channels, 1, 1], vec![0.5; 16 * channels]));
        check(&format!("channels_{channels}"), &g, "weights must match the 16 input channels");
    }
    for len in [15, 17] {
        let mut g = base.clone();
        g.consts.insert("b".into(), Tensor::f32(vec![len], vec![0.25; len]));
        check(&format!("bias_{len}"), &g, "bias must have 16 values");
    }
    let mut g = base.clone();
    g.nodes[0].inputs.truncate(1);
    check("conv_inputs", &g, "Conv requires input, weights and a result");
    let mut g = base.clone();
    g.nodes[0].outputs.clear();
    check("conv_outputs", &g, "Conv requires input, weights and a result");

    let mut g = base;
    g.nodes[0].outputs[0] = "conv".into();
    g.nodes.push(Node::new("residual", "Add", &["conv", "x"], &[]));
    check("add_outputs", &g, "Add requires two operands and a result");
    g.nodes[1] = Node::new("residual", "Add", &["conv"], &["y"]);
    check("add_inputs", &g, "Add requires two operands and a result");
}

#[test]
fn temporal_front_covers_each_channel_group_and_frame_once() {
    let first = ConvSpec { c: 128, n: 1280, h: 1, w: 3000, k: 3, s: 1, depthwise: false };
    let second = ConvSpec { c: 1280, s: 2, ..first };
    let add = ConvSpec { k: 1, s: 1, w: 1500, ..second };
    for (spec, residual) in [(first, false), (second, false), (add, true)] {
        let mut next = vec![0; spec.n / LANES];
        let mut previous = None;
        for step in conv_steps(spec, residual, !residual).unwrap() {
            let (a, b) = step.out_cols;
            assert!(step.single() && a < b);
            assert_eq!(step.fetch, a == 0);
            let ch = step.ch0[0] / LANES;
            for t in &mut next[ch..ch + step.chans[0] / LANES] {
                assert_eq!(*t, a);
                *t = b;
            }
            let output = step.pixels(0) * step.chans[0] * if residual { 4 } else { 1 };
            assert!(step.in_pixels(0) * step.cp <= 2 * BANK_BYTES);
            assert!(output <= 2 * BANK_BYTES);
            assert!(step.out_bank[0] + output.div_ceil(BANK_BYTES) <= SRAM_BANKS);
            assert_ne!(previous, Some(step.out_bank[0]));
            previous = Some(step.out_bank[0]);
        }
        assert!(next.into_iter().all(|t| t == spec.w.div_ceil(spec.s)));
    }
}

#[test]
fn cnn_rejects_empty_preserved_names() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let shape = vec![1, 64, 1, 4];
    let sample = dir.join("empty_name.npy");
    let values: Vec<f32> = (0..256).map(|i| i as f32 / 256.0).collect();
    npy::write_f32(&sample, &shape, &values).unwrap();
    {
        let (case, input, output, encoded) = ("encoded_empty", "x", "y", Some(""));
        let mut g = Graph {
            inputs: vec![Value { name: input.into(), shape: shape.clone() }],
            outputs: vec![Value { name: output.into(), shape: shape.clone() }],
            ..Graph::default()
        };
        g.consts.insert("w".into(), Tensor::f32(vec![64, 64, 1, 3], vec![0.5; 64 * 64 * 3]));
        g.nodes.push(Node::new("conv", "Conv", &[input, "w"], &[output]).with("pads", Attr::Ints(vec![0, 1, 0, 1])));
        let onnx = dir.join(format!("empty_name_{case}.onnx"));
        let dxnn = dir.join(format!("empty_name_{case}.dxnn"));
        std::fs::write(&onnx, dxcc_onnx::to_bytes(&g, "test")).unwrap();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_dxcc"));
        cmd.arg("cnn").arg(onnx).arg("--calib").arg(&sample).arg("-o").arg(&dxnn);
        if let Some(name) = encoded {
            cmd.args(["--output-name-encoded", name]);
        }
        let result = cmd.output().unwrap();
        assert!(!result.status.success(), "{case}: compiler accepted an empty name");
        let expected = if case == "encoded_empty" { "must not be empty" } else { "must be named" };
        assert!(String::from_utf8_lossy(&result.stderr).contains(expected), "{case}: {}", String::from_utf8_lossy(&result.stderr));
    }
}
