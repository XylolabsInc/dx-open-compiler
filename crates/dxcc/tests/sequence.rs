// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

//! Whole ONNX -> calibrated M1A file -> independent command simulator.

use dxcc::npy;
use dxcc_container::Dxnn;
use dxcc_ir::{Attr, Graph, Node, Tensor, Value};
use dxcc_onnx::proto::{ModelProto, TypeValue, data_type};
use prost::Message;
use std::path::PathBuf;
use std::process::Command;

const C: usize = 128;
const SHORT: usize = 189;

fn graph(t: usize, n: usize) -> Graph {
    Graph {
        opset: 20,
        inputs: vec![Value { name: "seq".into(), shape: vec![1, t, C] }],
        outputs: vec![Value { name: "result".into(), shape: vec![1, t, n] }],
        ..Graph::default()
    }
}

fn input(t: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..t * C)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 16) as f32 / 32768.0 - 0.85
        })
        .collect()
}

// Vary signs, scale, bias and source lanes across heads. Compute FP32
// outputs directly from the selected channels, independent of the importer.
fn linear(g: &mut Graph, x: &[f32], from: &str, to: &str, n: usize, shift: usize, bias: bool) -> Vec<f32> {
    let t = g.inputs[0].shape[1];
    let k = x.len() / t;
    let mut w = vec![0.; k * n];
    let mut b = vec![0.; n];
    let mut y = vec![0.; t * n];
    for j in 0..n {
        let i = (j * 37 + shift) % k;
        let scale = if j % 3 == 0 { -1.25 } else { 1.0 } * (1. + (j / 64) as f32 * 0.125);
        w[i * n + j] = scale;
        if bias {
            b[j] = (j as f32 * 0.23).sin() * 0.13;
        }
        for r in 0..t {
            y[r * n + j] = x[r * k + i] * scale + b[j];
        }
    }
    let (weight, offset) = (format!("{to}_w"), format!("{to}_b"));
    let mid = if bias { format!("{to}_mm") } else { to.to_string() };
    g.consts.insert(weight.clone(), Tensor::f32(vec![k, n], w));
    g.nodes.push(Node::new(&mid, "MatMul", &[from, &weight], &[&mid]));
    if bias {
        g.consts.insert(offset.clone(), Tensor::f32(vec![n], b));
        g.nodes.push(Node::new(to, "Add", &[&mid, &offset], &[to]));
    }
    y
}

fn check(g: &Graph, name: &str, encoded: &str, expected: &[f32], cos: f64, tolerance: f32) {
    let t = g.inputs[0].shape[1];
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let onnx = dir.join(format!("sequence_{name}.onnx"));
    let calib = onnx.with_extension("npy");
    let dxnn = onnx.with_extension("dxnn");
    std::fs::write(&onnx, dxcc_onnx::to_bytes(g, "test")).unwrap();
    npy::write_f32(&calib, &[2, t, C], &[input(t, 51), input(t, 171)].concat()).unwrap();
    let cli = || Command::new(env!("CARGO_BIN_EXE_dxcc"));
    let result = cli().arg("sequence").arg(&onnx).arg("--calib").arg(&calib).arg("-o").arg(&dxnn).output().unwrap();
    assert!(result.status.success(), "{name}: {}", String::from_utf8_lossy(&result.stderr));
    for op in ["validate", "roundtrip"] {
        let result = cli().arg(op).arg(&dxnn).output().unwrap();
        assert!(result.status.success(), "{name} {op}: {}", String::from_utf8_lossy(&result.stderr));
    }
    let dx = Dxnn::read(&dxnn).unwrap();
    let info = dx.section_json(&["compiled_data", "M1A_4K", "npu_0", "rmap_info"]).unwrap();
    for (key, v, id) in [("inputs", &g.inputs[0], "%arg0"), ("outputs", &g.outputs[0], encoded)] {
        let a = &info[key][0];
        assert_eq!(a["name"], v.name);
        assert_eq!(a["name_encoded"], id);
        assert_eq!(a["shape"], serde_json::json!(v.shape));
        assert_eq!(a["shape_encoded"], a["shape"]);
        assert!(a["transpose"].is_null());
        assert_eq!(a["align_unit"], 64);
        assert_eq!(a["memory"]["size"], 4 * v.shape.iter().product::<usize>());
    }
    let sim = dxcc_sim::Graph::read(&dxnn).unwrap();
    let y = sim.run(&input(t, 712)).unwrap();
    assert_eq!(y.len(), expected.len());
    let cosine = dxcc::cosine(&y, expected);
    assert!(cosine > cos, "cosine {cosine}");
    for (i, (&a, &b)) in y.iter().zip(expected).enumerate() {
        assert!((a - b).abs() < tolerance, "{name} output {i}: {a} vs {b}");
    }
}

fn attention<const T: usize>() -> (Graph, Vec<f32>) {
    let mut g = graph(T, C);
    let x = input(T, 712);
    g.consts.insert("split".into(), Tensor::i64(vec![4], vec![1, T as i64, 2, 64]));
    g.consts.insert("join".into(), Tensor::i64(vec![3], vec![1, T as i64, C as i64]));
    g.consts.insert("factor".into(), Tensor::f32(vec![], vec![0.125]));
    let mut proj = |name: &str, shift| {
        let a = format!("{name}_projection");
        let b = format!("{name}_split");
        let v = linear(&mut g, &x, "seq", &a, C, shift, name != "keys");
        g.nodes.push(Node::new(&b, "Reshape", &[&a, "split"], &[&b]));
        let perm = if name == "keys" { vec![0, 2, 3, 1] } else { vec![0, 2, 1, 3] };
        g.nodes.push(Node::new(name, "Transpose", &[&b], &[name]).with("perm", Attr::Ints(perm)));
        v
    };
    let v = proj("values", 11);
    let k = proj("keys", 29);
    let q = proj("queries", 94);
    g.nodes.extend([
        Node::new("dot", "MatMul", &["queries", "keys"], &["dot"]),
        Node::new("scaled", "Mul", &["factor", "dot"], &["scaled"]),
        Node::new("prob", "Softmax", &["scaled"], &["prob"]).with("axis", Attr::Int(-1)),
        Node::new("value", "MatMul", &["prob", "values"], &["value"]),
        Node::new("mix", "Transpose", &["value"], &["mix"]).with("perm", Attr::Ints(vec![0, 2, 1, 3])),
        Node::new("context", "Reshape", &["mix", "join"], &["context"]),
    ]);
    let mut context = vec![0.; T * C];
    for r in 0..T {
        for h in [0, 64] {
            let mut scores = [0f32; T];
            for (s, score) in scores.iter_mut().enumerate() {
                *score = (0..64).map(|i| q[r * C + h + i] * k[s * C + h + i]).sum::<f32>() / 8.;
            }
            let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e = scores.map(|z| (z - peak).exp());
            let sum = e.iter().sum::<f32>();
            for (s, p) in e.iter().enumerate() {
                for j in h..h + 64 {
                    context[r * C + j] += p / sum * v[s * C + j];
                }
            }
        }
    }
    let y = linear(&mut g, &context, "context", "result", C, 43, true);
    (g, y)
}

#[test]
fn full_width_attention_tiles_both_products_and_reductions() {
    // Exercise the 128-column score tiles, 21-row reduction tiles, and two
    // passes of 375 rows per PE with the same small pair of heads.
    let (g, y) = attention::<1500>();
    check(&g, "attention_long", "%513", &y, 0.999, 0.025);
}

#[test]
fn two_heads_short_key_tile_and_unequal_pe_rows() {
    let (g, y) = attention::<SHORT>();
    check(&g, "attention", "%513", &y, 0.999, 0.025);
}

#[test]
fn rejects_wrong_reduction_or_key_permutation() {
    let (g, _) = attention::<SHORT>();
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let onnx = dir.join("sequence_invalid.onnx");
    let calib = onnx.with_extension("npy");
    npy::write_f32(&calib, &[1, SHORT, C], &input(SHORT, 31)).unwrap();
    for (node, key, val, msg) in [("prob", "axis", Attr::Int(2), "key axis"), ("keys", "perm", Attr::Ints(vec![0, 2, 1, 3]), "permutation")]
    {
        let mut bad = g.clone();
        bad.nodes.iter_mut().find(|a| a.name == node).unwrap().attrs.insert(key.into(), val);
        std::fs::write(&onnx, dxcc_onnx::to_bytes(&bad, "test")).unwrap();
        let err = dxcc::sequence::compile(&onnx, &calib).expect_err("invalid graph accepted");
        assert!(err.to_string().contains(msg), "{err}");
    }
}

#[test]
fn time_major_gelu_mlp() {
    let mut g = graph(SHORT, C);
    let mut hidden = linear(&mut g, &input(SHORT, 712), "seq", "up", 4 * C, 19, true);
    g.nodes.push(Node::new("gelu", "Gelu", &["up"], &["activated"]));
    // Independently integrate the normal density from 0 to x.
    for z in &mut hidden {
        let dx = *z as f64 / 128.;
        let area = (0..128).map(|i| (-0.5 * ((i as f64 + 0.5) * dx).powi(2)).exp()).sum::<f64>() * dx;
        *z *= (0.5 + area / std::f64::consts::TAU.sqrt()) as f32;
    }
    let y = linear(&mut g, &hidden, "activated", "result", C, 17, true);
    check(&g, "mlp", "%31", &y, 0.9995, 0.04);
}

#[test]
fn per_frame_interleaved_cross_keys_and_values() {
    // Eight distinct groups. Checking each lane catches K/V swaps or a
    // projection that concatenates the 189-row matrices on the wrong axis.
    let mut g = graph(SHORT, 8 * C);
    let y = linear(&mut g, &input(SHORT, 712), "seq", "result", 8 * C, 11, false);
    check(&g, "grouped", "%9", &y, 0.9999, 0.02);
}

#[test]
fn wide_projection_compiles_and_simulates() {
    let mut g = graph(1, 4160);
    let y = linear(&mut g, &input(1, 712), "seq", "result", 4160, 11, true);
    check(&g, "wide", "%9", &y, 0.9999, 0.13);
}

fn reject(model: &ModelProto, name: &str, sample: &[f32], error: &str) {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let onnx = dir.join(format!("sequence_invalid_{name}.onnx"));
    let calib = onnx.with_extension("npy");
    std::fs::write(&onnx, model.encode_to_vec()).unwrap();
    npy::write_f32(&calib, &[1, sample.len() / C, C], sample).unwrap();
    let err = dxcc::sequence::compile(&onnx, &calib).unwrap_err();
    assert!(err.to_string().contains(error), "{name}: {err:#}");
}

fn single_projection() -> Graph {
    let mut g = graph(1, C);
    linear(&mut g, &input(1, 712), "seq", "result", C, 11, true);
    g
}

#[test]
fn rejects_non_finite_projection_parameters() {
    for (name, initializer, value) in [("nan_weight", "result_w", f32::NAN), ("inf_bias", "result_b", f32::NEG_INFINITY)] {
        let mut g = single_projection();
        let t = g.consts.get_mut(initializer).unwrap();
        let mut data = t.to_f32().unwrap();
        data[0] = value;
        *t = Tensor::f32(t.shape.clone(), data);
        reject(&dxcc_onnx::to_model(&g, "test"), name, &input(1, 51), "projection weights and bias must be finite");
    }

    let x = input(2, 51);
    let mut g = graph(2, C);
    let hidden = linear(&mut g, &x, "seq", "up", C, 19, true);
    g.nodes.push(Node::new("gelu", "Gelu", &["up"], &["activated"]));
    linear(&mut g, &hidden, "activated", "result", C, 17, false);
    g.consts.insert("result_w".into(), Tensor::f32(vec![C, C], vec![f32::NAN; C * C]));
    reject(&dxcc_onnx::to_model(&g, "test"), "mlp_output", &x, "projection weights and bias must be finite");

    let (mut g, _) = attention::<SHORT>();
    g.consts.insert("result_b".into(), Tensor::f32(vec![C], vec![f32::INFINITY; C]));
    reject(&dxcc_onnx::to_model(&g, "test"), "attention_output", &input(SHORT, 51), "projection weights and bias must be finite");
}

#[test]
fn rejects_projection_prefix_overflow_from_finite_inputs() {
    let mut g = single_projection();
    g.consts.insert("result_w".into(), Tensor::f32(vec![C, C], vec![f32::MAX; C * C]));
    let sample: Vec<_> = input(1, 51).into_iter().map(|v| v * 1e5).collect();
    reject(&dxcc_onnx::to_model(&g, "test"), "prefix_overflow", &sample, "quantized projection scale and bias must be finite");
}

#[test]
fn rejects_non_fp32_sequence_tensors() {
    let g = single_projection();
    let x = input(1, 51);
    for (name, output, ty) in [("fp16_input", false, data_type::FLOAT16), ("i64_output", true, data_type::INT64)] {
        let mut model = dxcc_onnx::to_model(&g, "test");
        let raw = model.graph.as_mut().unwrap();
        let value = if output { &mut raw.output[0] } else { &mut raw.input[0] };
        let Some(TypeValue::TensorType(t)) = &mut value.r#type.as_mut().unwrap().value else { unreachable!() };
        t.elem_type = Some(ty);
        reject(&model, name, &x, "sequence tensors must be FP32");
    }
    for (name, initializer, ty) in [
        ("i64_weight", "result_w", data_type::INT64),
        ("i64_bias", "result_b", data_type::INT64),
        ("fp64_weight", "result_w", data_type::DOUBLE),
    ] {
        let mut model = dxcc_onnx::to_model(&g, "test");
        let t = model.graph.as_mut().unwrap().initializer.iter_mut().find(|t| t.name.as_deref() == Some(initializer)).unwrap();
        let len = t.raw_data.take().unwrap().len() / 4;
        t.data_type = Some(ty);
        if ty == data_type::DOUBLE {
            t.double_data = vec![1.; len];
        } else {
            t.int64_data = vec![1; len];
        }
        reject(&model, name, &x, "sequence weights and biases must be FP32");
    }
}

#[test]
fn rejects_unnamed_sequence_input_and_output() {
    for (name, output) in [("unnamed_input", false), ("unnamed_output", true)] {
        let mut g = single_projection();
        if output {
            g.outputs[0].name.clear();
            g.nodes.last_mut().unwrap().outputs[0].clear();
        } else {
            g.inputs[0].name.clear();
            g.nodes[0].inputs[0].clear();
        }
        reject(&dxcc_onnx::to_model(&g, "test"), name, &input(1, 51), "sequence tensors must be named");
    }
}
