// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Lowering to `Linear` and the folds that run after it.

use crate::{Graph, Op, Pass, PassError};

/// Conv 1x1 (group 1, default strides, pads and dilations), MatMul and Gemm (transA 0, alpha and
/// beta 1) with constant weights become `Linear`.
pub struct LowerLinear;

fn linear_of(g: &Graph, i: usize) -> Option<Op> {
    let node = &g.nodes[i];
    if node.op != Op::Onnx || !node.domain.is_empty() || g.konst(node.inputs.first()?).is_some() {
        return None;
    }
    let w = g.konst(node.inputs.get(1)?)?;
    let bias_at = |j: usize, n: usize| -> Option<Option<Vec<f32>>> {
        match node.inputs.get(j).filter(|s| !s.is_empty()) {
            None => Some(None),
            Some(name) => g.konst(name).and_then(|t| t.to_f32()).filter(|b| b.len() == n).map(Some),
        }
    };
    match node.op_type.as_str() {
        "Conv" => {
            // only a 1x1 image is a linear layer; larger images go to LowerConv
            if g.shape_of(&node.inputs[0]).is_some_and(|s| s.len() == 4 && s[2] * s[3] > 1) {
                return None;
            }
            if w.shape.len() != 4 || w.shape[2] != 1 || w.shape[3] != 1 || node.int("group").unwrap_or(1) != 1 {
                return None;
            }
            let bad = |k: &str, ok: i64| node.ints(k).is_some_and(|v| v.iter().any(|&x| x != ok));
            if bad("strides", 1) || bad("pads", 0) || bad("dilations", 1) {
                return None;
            }
            let n = w.shape[0];
            Some(Op::Linear { n, k: w.shape[1], weight: w.to_f32()?, bias: bias_at(2, n)? })
        }
        "MatMul" | "Gemm" => {
            if w.shape.len() != 2 {
                return None;
            }
            let gemm = node.op_type == "Gemm";
            if gemm
                && (node.int("transA").unwrap_or(0) != 0
                    || node.float("alpha").unwrap_or(1.0) != 1.0
                    || node.float("beta").unwrap_or(1.0) != 1.0)
            {
                return None;
            }
            let trans_b = gemm && node.int("transB").unwrap_or(0) != 0;
            let (k, n) = if trans_b { (w.shape[1], w.shape[0]) } else { (w.shape[0], w.shape[1]) };
            let weight = if trans_b {
                w.to_f32()?
            } else {
                let wd = w.f32_values()?;
                let mut t = vec![0f32; k * n];
                for r in 0..k {
                    for c in 0..n {
                        t[c * k + r] = wd[r * n + c];
                    }
                }
                t
            };
            let c = node.inputs.get(2).and_then(|name| g.konst(name));
            if gemm && c.is_some_and(|c| !matches!(c.shape.as_slice(), [_] | [1, _])) {
                return None;
            }
            let bias = if gemm { bias_at(2, n)? } else { None };
            Some(Op::Linear { n, k, weight, bias })
        }
        _ => None,
    }
}

impl Pass for LowerLinear {
    fn name(&self) -> &str {
        "lower-linear"
    }
    fn run(&self, g: &mut Graph) -> Result<bool, PassError> {
        let mut changed = false;
        for i in 0..g.nodes.len() {
            if let Some(op) = linear_of(g, i) {
                g.nodes[i].op = op;
                changed = true;
            }
        }
        Ok(changed)
    }
}

/// Conv with constant weights, group 1, square kernel, equal strides, padding k / 2 on every
/// side and no dilation becomes `Conv2d` (weights reordered to [n][ky][kx][c]).
pub struct LowerConv;

fn conv_of(g: &Graph, i: usize) -> Option<Op> {
    let node = &g.nodes[i];
    if !node.is("Conv") || g.konst(node.inputs.first()?).is_some() {
        return None;
    }
    let w = g.konst(node.inputs.get(1)?)?;
    let group = node.int("group").unwrap_or(1) as usize;
    if w.shape.len() != 4 || w.shape[2] != w.shape[3] {
        return None;
    }
    let (n, cg, k) = (w.shape[0], w.shape[1], w.shape[2]);
    let depthwise = group > 1 && cg == 1 && group == n;
    if group != 1 && !depthwise {
        return None;
    }
    let c = if depthwise { n } else { cg };
    let s = node.ints("strides").unwrap_or(&[1, 1]);
    let pads = node.ints("pads").unwrap_or(&[0; 4]);
    let dil = node.ints("dilations").unwrap_or(&[1, 1]);
    let p = (k / 2) as i64;
    if s.len() != 2 || s[0] != s[1] || s[0] < 1 || pads.iter().any(|&v| v != p) || dil.iter().any(|&v| v != 1) || k % 2 == 0 {
        return None;
    }
    if node.attrs.get("auto_pad").is_some_and(|a| !matches!(a, crate::Attr::Str(v) if v == "NOTSET")) {
        return None;
    }
    let bias = match node.inputs.get(2).filter(|v| !v.is_empty()) {
        None => None,
        Some(b) => Some(g.konst(b)?.to_f32().filter(|v| v.len() == n)?),
    };
    let wd = w.f32_values()?;
    let mut weight = vec![0f32; n * cg * k * k];
    for o in 0..n {
        for ch in 0..cg {
            for y in 0..k {
                for x in 0..k {
                    weight[((o * k + y) * k + x) * cg + ch] = wd[((o * cg + ch) * k + y) * k + x];
                }
            }
        }
    }
    Some(Op::Conv2d { n, c, k, s: s[0] as usize, depthwise, weight, bias })
}

impl Pass for LowerConv {
    fn name(&self) -> &str {
        "lower-conv"
    }
    fn run(&self, g: &mut Graph) -> Result<bool, PassError> {
        let mut changed = false;
        for i in 0..g.nodes.len() {
            if g.nodes[i].op == Op::Onnx
                && let Some(op) = conv_of(g, i)
            {
                g.nodes[i].op = op;
                changed = true;
            }
        }
        Ok(changed)
    }
}

/// Fold `Add(linear_out, const[n])` into the Linear's bias.
pub struct FoldAddBias;

/// Fold `Mul(linear_out, const[n])` (per-channel) into the Linear's weights and bias.
pub struct FoldMulScale;

/// Whether a constant of this shape, with one value for each output channel, broadcasts along the
/// channel axis of a `Linear` output: axis 1 after a Conv, the last axis otherwise. An output of
/// unknown shape is taken to fit.
fn per_channel(g: &Graph, linear: usize, output: &str, constant: &[usize]) -> bool {
    let Some(out) = g.shape_of(output) else { return true };
    let axis = if g.nodes[linear].op_type == "Conv" { 1 } else { out.len().saturating_sub(1) };
    let from_right = out.len().saturating_sub(axis);
    constant.len() >= from_right
        && constant.len() <= out.len().max(1)
        && constant.iter().enumerate().all(|(i, &d)| d == 1 || i == constant.len() - from_right)
}

fn fold_elementwise(g: &mut Graph, op_type: &str, apply: impl Fn(&mut Op, &[f32])) -> bool {
    let mut changed = false;
    let consts = &g.consts;
    let mut i = 0;
    while i < g.nodes.len() {
        let hit = (|| {
            let node = &g.nodes[i];
            if !node.is(op_type) || node.inputs.len() != 2 {
                return None;
            }
            let ci = node.inputs.iter().position(|s| consts.contains_key(s))?;
            let other = &node.inputs[1 - ci];
            if consts.contains_key(other) {
                return None;
            }
            let t = consts.get(&node.inputs[ci])?;
            let c = t.f32_values()?;
            let p = g.producer(other)?;
            let fits = matches!(&g.nodes[p].op, Op::Linear { n, .. }
                if c.len() == 1 || (*n == c.len() && per_channel(g, p, other, &t.shape)));
            (fits && g.only_used_by(other, &[i])).then_some((p, c))
        })();
        if let Some((p, c)) = hit {
            let out = g.nodes[i].outputs.clone();
            apply(&mut g.nodes[p].op, &c);
            g.nodes[p].outputs = out;
            g.nodes.remove(i);
            changed = true;
        } else {
            i += 1;
        }
    }
    changed
}

impl Pass for FoldAddBias {
    fn name(&self) -> &str {
        "fold-add-bias"
    }
    fn run(&self, g: &mut Graph) -> Result<bool, PassError> {
        Ok(fold_elementwise(g, "Add", |op, c| {
            if let Op::Linear { n, bias, .. } = op {
                let b = bias.get_or_insert_with(|| vec![0.0; *n]);
                for (j, v) in b.iter_mut().enumerate() {
                    *v += c[if c.len() == 1 { 0 } else { j }];
                }
            }
        }))
    }
}

impl Pass for FoldMulScale {
    fn name(&self) -> &str {
        "fold-mul-scale"
    }
    fn run(&self, g: &mut Graph) -> Result<bool, PassError> {
        Ok(fold_elementwise(g, "Mul", |op, c| {
            if let Op::Linear { n, k, weight, bias } = op {
                for r in 0..*n {
                    let s = c[if c.len() == 1 { 0 } else { r }];
                    for v in &mut weight[r * *k..(r + 1) * *k] {
                        *v *= s;
                    }
                    if let Some(b) = bias.as_mut() {
                        b[r] *= s;
                    }
                }
            }
        }))
    }
}

#[cfg(test)]
mod tests {
    use crate::{Graph, Node, Op, Tensor, Value, run_passes};

    use super::*;

    #[test]
    fn lowering_borrows_float_constants_and_preserves_transposed_bits() {
        let mut g = Graph::default();
        g.nodes.push(Node::new("fc", "MatMul", &["x", "w"], &["y"]));
        let a = f32::from_bits(0x7fc0_1234);
        let w = Tensor::f32(vec![2, 3], vec![a, -0.0, 2.0, 3.0, 4.0, 5.0]);
        assert!(matches!(w.f32_values(), Some(std::borrow::Cow::Borrowed(_))));
        g.consts.insert("w".into(), w);
        let Op::Linear { weight, .. } = linear_of(&g, 0).unwrap() else { unreachable!() };
        assert_eq!(weight.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), [a, 3.0, -0.0, 4.0, 2.0, 5.0].map(f32::to_bits));

        g.consts.insert("w".into(), Tensor::i64(vec![2, 2], vec![1, -2, 3, 4]));
        let Op::Linear { weight, .. } = linear_of(&g, 0).unwrap() else { unreachable!() };
        assert_eq!(weight, [1.0, 3.0, -2.0, 4.0]);
        g.consts.get_mut("w").unwrap().data = crate::Data::Raw { elem_type: 2, bytes: vec![1, 2, 3, 4] };
        assert!(linear_of(&g, 0).is_none());
    }

    #[test]
    fn lowers_and_folds() {
        let mut g = Graph::default();
        g.inputs.push(Value { name: "x".into(), shape: vec![1, 2] });
        g.outputs.push(Value { name: "y".into(), shape: vec![1, 2] });
        // MatMul weight is [k x n]: W^T of [[1, 2], [3, 4]]
        g.consts.insert("w".into(), Tensor::f32(vec![2, 2], vec![1.0, 3.0, 2.0, 4.0]));
        g.consts.insert("c".into(), Tensor::f32(vec![2], vec![10.0, 20.0]));
        g.nodes.push(Node::new("fc", "MatMul", &["x", "w"], &["h"]));
        g.nodes.push(Node::new("m", "Mul", &["h", "c"], &["s"]));
        g.nodes.push(Node::new("a", "Add", &["c", "s"], &["y"]));
        let changed = run_passes(&mut g, &[&LowerLinear, &FoldMulScale, &FoldAddBias]).unwrap();
        assert_eq!(changed, vec!["lower-linear", "fold-mul-scale", "fold-add-bias"]);
        assert_eq!(g.nodes.len(), 1);
        assert_eq!(g.nodes[0].outputs, vec!["y"]);
        assert_eq!(g.nodes[0].inputs, vec!["x", "w"]);
        match &g.nodes[0].op {
            Op::Linear { weight, bias, .. } => {
                assert_eq!(weight, &vec![10.0, 20.0, 60.0, 80.0]);
                assert_eq!(bias.as_deref(), Some(&[10.0, 20.0][..]));
            }
            _ => panic!(),
        }
    }

    #[test]
    fn lowers_3x3_convolutions_to_tap_major_weights() {
        let mut g = Graph::default();
        g.inputs.push(Value { name: "x".into(), shape: vec![1, 2, 4, 4] });
        // weight [n=1][c=2][3][3]: value = 10 * c + 3 * y + x
        let w: Vec<f32> = (0..2).flat_map(|c| (0..9).map(move |t| (10 * c + t) as f32)).collect();
        g.consts.insert("w".into(), Tensor::f32(vec![1, 2, 3, 3], w));
        g.nodes.push(
            Node::new("c", "Conv", &["x", "w"], &["y"])
                .with("pads", crate::Attr::Ints(vec![1; 4]))
                .with("strides", crate::Attr::Ints(vec![2, 2])),
        );
        crate::shape::infer_shapes(&mut g);
        run_passes(&mut g, &[&LowerLinear, &LowerConv]).unwrap();
        match &g.nodes[0].op {
            Op::Conv2d { n: 1, c: 2, k: 3, s: 2, depthwise: false, weight, bias: None } => {
                // [ky][kx][c]: tap 0 holds (c0, c1) = (0, 10), tap 1 holds (1, 11)
                assert_eq!(&weight[..4], &[0.0, 10.0, 1.0, 11.0]);
            }
            op => panic!("{op:?}"),
        }
        crate::shape::infer_shapes(&mut g);
        assert_eq!(g.shapes["y"], vec![1, 1, 2, 2]);
    }

    #[test]
    fn keeps_shared_outputs() {
        let mut g = Graph::default();
        g.inputs.push(Value { name: "x".into(), shape: vec![1, 2] });
        g.consts.insert("w".into(), Tensor::f32(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]));
        g.consts.insert("c".into(), Tensor::f32(vec![1], vec![2.0]));
        g.nodes.push(Node::new("fc", "MatMul", &["x", "w"], &["h"]));
        g.nodes.push(Node::new("m", "Mul", &["h", "c"], &["s"]));
        g.nodes.push(Node::new("r", "Relu", &["h"], &["t"]));
        run_passes(&mut g, &[&LowerLinear, &FoldMulScale]).unwrap();
        assert_eq!(g.nodes.len(), 3);
    }

    #[test]
    fn folds_skip_constants_off_the_channel_axis() {
        // 1x1 Conv [1, 4, 1, 1] + Add with 1D [4] constant broadcasts along axis 3, not channel axis 1.
        let mut g_conv = Graph::default();
        g_conv.inputs.push(Value { name: "x".into(), shape: vec![1, 4, 1, 1] });
        g_conv.outputs.push(Value { name: "y".into(), shape: vec![1, 4, 1, 4] });
        g_conv.consts.insert("w".into(), Tensor::f32(vec![4, 4, 1, 1], vec![1.0; 16]));
        g_conv.consts.insert("c".into(), Tensor::f32(vec![4], vec![1.0, 2.0, 3.0, 4.0]));
        g_conv.nodes.push(Node::new("conv", "Conv", &["x", "w"], &["h"]));
        g_conv.nodes.push(Node::new("add", "Add", &["h", "c"], &["y"]));
        crate::shape::infer_shapes(&mut g_conv);
        run_passes(&mut g_conv, &[&LowerLinear, &FoldAddBias, &FoldMulScale]).unwrap();
        assert_eq!(g_conv.nodes.len(), 2, "1D [4] Add constant must not fold into 4D Conv bias");

        // MatMul [4, 8] * [8, 4] + Add/Mul with [4, 1] constant broadcasts per row, not per channel.
        for op in ["Add", "Mul"] {
            let mut g_mm = Graph::default();
            g_mm.inputs.push(Value { name: "x".into(), shape: vec![4, 8] });
            g_mm.outputs.push(Value { name: "y".into(), shape: vec![4, 4] });
            g_mm.consts.insert("w".into(), Tensor::f32(vec![8, 4], vec![1.0; 32]));
            g_mm.consts.insert("c".into(), Tensor::f32(vec![4, 1], vec![1.0, 2.0, 3.0, 4.0]));
            g_mm.nodes.push(Node::new("mm", "MatMul", &["x", "w"], &["h"]));
            g_mm.nodes.push(Node::new("ew", op, &["h", "c"], &["y"]));
            crate::shape::infer_shapes(&mut g_mm);
            run_passes(&mut g_mm, &[&LowerLinear, &FoldAddBias, &FoldMulScale]).unwrap();
            assert_eq!(g_mm.nodes.len(), 2, "[4, 1] {op} constant must not fold into MatMul Linear");
        }

        // Gemm [4, 8] * [8, 4] + C: [4, 1] has a per-row bias, not a per-channel bias.
        let mut g_gemm = Graph::default();
        g_gemm.inputs.push(Value { name: "x".into(), shape: vec![4, 8] });
        g_gemm.outputs.push(Value { name: "y".into(), shape: vec![4, 4] });
        g_gemm.consts.insert("w".into(), Tensor::f32(vec![8, 4], vec![1.0; 32]));
        g_gemm.consts.insert("c".into(), Tensor::f32(vec![4, 1], vec![1.0, 2.0, 3.0, 4.0]));
        g_gemm.nodes.push(Node::new("gemm", "Gemm", &["x", "w", "c"], &["y"]));
        crate::shape::infer_shapes(&mut g_gemm);
        run_passes(&mut g_gemm, &[&LowerLinear]).unwrap();
        assert_eq!(g_gemm.nodes[0].op, Op::Onnx, "Gemm with [4, 1] per-row bias must not lower to per-channel Linear");
    }
}
