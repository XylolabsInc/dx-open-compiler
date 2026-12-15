// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! The five ONNX rewrites against the fixtures of our reference implementation
//! (tests/fixtures/rewrite/<case>: in.onnx, out.onnx, x.npy, y_in.npy, y_out.npy, applied.txt).
//! Each case must apply the same rewrites, give the same graph up to value names, and compute the
//! reference outputs when run through tract.

use dxcc::npy;
use dxcc_ir::{Data, Graph, Tensor, rewrite, run_passes};
use std::collections::HashMap;
use std::path::PathBuf;

fn dir(case: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/rewrite").join(case)
}

fn const_label(t: &Tensor) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut feed = |b: &[u8]| {
        for &x in b {
            h = (h ^ x as u64).wrapping_mul(0x100000001b3);
        }
    };
    let kind = match &t.data {
        Data::F32(v) => {
            v.iter().for_each(|x| feed(&x.to_le_bytes()));
            "f32"
        }
        Data::I64(v) => {
            v.iter().for_each(|x| feed(&x.to_le_bytes()));
            "i64"
        }
        Data::Raw { bytes, .. } => {
            feed(bytes);
            "raw"
        }
    };
    format!("const{:?}:{kind}:{h:016x}", t.shape)
}

/// The graph with value names replaced by where each value comes from.
fn canonical(g: &Graph) -> Vec<String> {
    let mut label: HashMap<&str, String> = g.inputs.iter().map(|v| (v.name.as_str(), format!("in:{}", v.name))).collect();
    let mut out = Vec::new();
    for (i, n) in g.nodes.iter().enumerate() {
        let ins: Vec<String> = n
            .inputs
            .iter()
            .map(|s| match g.consts.get(s) {
                Some(t) => const_label(t),
                None => label.get(s.as_str()).cloned().unwrap_or_else(|| format!("unknown:{s}")),
            })
            .collect();
        for (j, o) in n.outputs.iter().enumerate() {
            label.insert(o, format!("n{i}.{j}"));
        }
        let attrs: Vec<String> = n.attrs.iter().map(|(k, v)| format!("{k}={v:?}")).collect();
        out.push(format!("{} [{}] {{{}}}", n.op_type, ins.join(", "), attrs.join(", ")));
    }
    for v in &g.outputs {
        out.push(format!("output {} = {}", v.name, label.get(v.name.as_str()).cloned().unwrap_or_default()));
    }
    out
}

fn run_tract(case: &str, tag: &str, bytes: &[u8], x: &npy::Array) -> Vec<f32> {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("rewrite_{case}_{tag}.onnx"));
    std::fs::write(&path, bytes).unwrap();
    let m = dxcc_calib::FloatModel::load(&path, &x.shape, &[]).unwrap();
    m.run(&x.data).unwrap().remove(0)
}

fn max_rel(a: &[f32], b: &[f32]) -> f64 {
    let scale = b.iter().fold(0f64, |m, v| m.max(v.abs() as f64));
    a.iter().zip(b).fold(0f64, |m, (x, y)| m.max((*x as f64 - *y as f64).abs())) / scale
}

fn check(case: &str) {
    let d = dir(case);
    let mut g = dxcc_onnx::load(d.join("in.onnx")).unwrap();
    let applied = run_passes(&mut g, &rewrite::all()).unwrap();
    let want: Vec<String> = std::fs::read_to_string(d.join("applied.txt")).unwrap().lines().map(|l| l.replace('_', "-")).collect();
    assert_eq!(applied, want, "{case}: rewrites applied");
    g.prune_consts();
    let mut expected = dxcc_onnx::load(d.join("out.onnx")).unwrap();
    expected.prune_consts();
    assert_eq!(canonical(&g), canonical(&expected), "{case}: rewritten graph");

    let x = npy::read(d.join("x.npy")).unwrap();
    let y_in = npy::read(d.join("y_in.npy")).unwrap();
    let y_out = npy::read(d.join("y_out.npy")).unwrap();
    let ours = run_tract(case, "ours", &dxcc_onnx::to_bytes(&g, "test"), &x);
    let original = run_tract(case, "in", &std::fs::read(d.join("in.onnx")).unwrap(), &x);
    assert!(max_rel(&original, &y_in.data) < 1e-5, "{case}: harness does not reproduce the original outputs");
    let (e_out, e_in) = (max_rel(&ours, &y_out.data), max_rel(&ours, &y_in.data));
    assert!(e_out < 1e-5 && e_in < 1e-5, "{case}: rewritten outputs differ by {e_out:.2e} (rewritten reference), {e_in:.2e} (original)");
}

#[test]
fn rmsnorm_division_form() {
    check("rms_div");
}

#[test]
fn rmsnorm_reciprocal_form() {
    check("rms_recip");
}

#[test]
fn softmax_from_exp_sum_div() {
    check("softmax");
}

#[test]
fn constant_division_and_square() {
    check("div_pow");
}

#[test]
fn rotate_half_to_signed_permutation() {
    check("rope");
}

/// x / sqrt(mean(x * x, last axis) + eps) on a [1, 4, d] input, opset 17.
fn rms_last_axis(d: usize, shared_square: bool) -> Graph {
    use dxcc_ir::{Attr, Node, Value};
    let mut g = Graph { opset: 17, ..Default::default() };
    g.inputs.push(Value { name: "x".into(), shape: vec![1, 4, d] });
    g.outputs.push(Value { name: "y".into(), shape: vec![1, 4, d] });
    g.consts.insert("eps".into(), Tensor::f32(vec![], vec![1e-6]));
    g.nodes.push(Node::new("sq", "Mul", &["x", "x"], &["sq"]));
    g.nodes.push(Node::new("mean", "ReduceMean", &["sq"], &["mean"]).with("axes", Attr::Ints(vec![-1])));
    g.nodes.push(Node::new("add", "Add", &["mean", "eps"], &["var"]));
    g.nodes.push(Node::new("sqrt", "Sqrt", &["var"], &["rms"]));
    g.nodes.push(Node::new("div", "Div", &["x", "rms"], &["y"]));
    if shared_square {
        g.outputs.push(Value { name: "sq".into(), shape: vec![1, 4, d] });
    }
    g
}

#[test]
fn rmsnorm_on_the_last_axis_needs_no_transpose() {
    let d = 64;
    let mut g = rms_last_axis(d, false);
    assert_eq!(run_passes(&mut g, &rewrite::all()).unwrap(), vec!["rmsnorm"]);
    let ops: Vec<&str> = g.nodes.iter().map(|n| n.op_type.as_str()).collect();
    assert_eq!(ops, ["Mul", "Concat", "LayerNormalization", "Slice"]);
    let mut rng = dxcc::Lcg::new(3);
    let x = npy::Array { shape: vec![1, 4, d], data: (0..4 * d).map(|_| rng.normal() as f32 * 3.0).collect() };
    let y = run_tract("last_axis", "ours", &dxcc_onnx::to_bytes(&g, "test"), &x);
    let want: Vec<f32> = x
        .data
        .chunks(d)
        .flat_map(|row| {
            let ms = row.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / d as f64;
            row.iter().map(move |v| (*v as f64 / (ms + 1e-6).sqrt()) as f32)
        })
        .collect();
    assert!(max_rel(&y, &want) < 1e-5);
}

#[test]
fn rmsnorm_is_left_when_too_wide_or_shared() {
    for (d, shared) in [(2048, false), (64, true)] {
        let mut g = rms_last_axis(d, shared);
        assert!(run_passes(&mut g, &rewrite::all()).unwrap().is_empty(), "d={d} shared={shared}");
        assert_eq!(g.nodes.len(), 5);
    }
}

#[test]
fn softmax_is_left_when_exp_is_used_elsewhere() {
    use dxcc_ir::{Node, Value};
    let mut g = Graph { opset: 17, ..Default::default() };
    g.inputs.push(Value { name: "x".into(), shape: vec![1, 8] });
    g.outputs.push(Value { name: "z".into(), shape: vec![1, 8] });
    g.outputs.push(Value { name: "e".into(), shape: vec![1, 8] });
    g.consts.insert("ax".into(), Tensor::i64(vec![1], vec![1]));
    g.nodes.push(Node::new("exp", "Exp", &["x"], &["e"]));
    g.nodes.push(Node::new("sum", "ReduceSum", &["e", "ax"], &["s"]));
    g.nodes.push(Node::new("div", "Div", &["e", "s"], &["z"]));
    assert!(run_passes(&mut g, &rewrite::all()).unwrap().is_empty());
}
