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
