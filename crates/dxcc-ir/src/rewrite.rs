// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Rewrites that turn patterns DEEPX's compiler (2.5.1) splits off to the CPU into equivalents
//! it keeps on the NPU. Each is an identity in real arithmetic; replacing a division by a
//! constant with a product changes results by at most one FP32 unit in the last place.
//!
//! | Pass | From | To |
//! |---|---|---|
//! | `pow2` | `Pow(x, 2)` | `Mul(x, x)` |
//! | `div-const` | `Div(x, c)`, `c` constant | `Mul(x, 1 / c)` |
//! | `softmax` | `Exp(x) / ReduceSum(Exp(x), axis)` | `Softmax(x, axis)` |
//! | `rmsnorm` | `x / Sqrt(ReduceMean(x * x, axis) + eps)` (or `x * Reciprocal(..)`) | `LayerNormalization` over `[x, -x]` on `axis`, first half kept |
//! | `rotate-half` | RoPE `rotate_half` on a `[1, H, hd, 1]` view (Reshape, two Slices, Neg, Concat, Reshape) | 1x1 Conv with a signed permutation |
//!
//! Over `[x, -x]` the mean is zero and the variance is `mean(x^2)`, so LayerNormalization with
//! unit scale and zero bias gives `x / sqrt(mean(x^2) + eps)` in the first half. It needs twice
//! the channels; LayerNormalization stays on the NPU up to [`LAYERNORM_MAX`] of them.

use crate::shape::infer_shapes;
use crate::{Attr, Data, Graph, Node, Pass, PassError, Tensor};

/// Longest LayerNormalization axis DEEPX's compiler kept on the NPU in our compiles.
pub const LAYERNORM_MAX: usize = 4079;

pub struct Pow2ToMul;
pub struct DivConstToMul;
pub struct SoftmaxFuse;
pub struct RmsNormToLayerNorm;
pub struct RotateHalfToConv;

/// The rewrites in the order they should run (`pow2` first, so `rmsnorm` sees one square form).
pub fn all() -> [&'static dyn Pass; 5] {
    [&Pow2ToMul, &DivConstToMul, &SoftmaxFuse, &RmsNormToLayerNorm, &RotateHalfToConv]
}

/// Apply `once` until it finds nothing more, refreshing shapes before each try.
fn repeat(g: &mut Graph, once: fn(&mut Graph) -> bool) -> Result<bool, PassError> {
    let mut changed = false;
    loop {
        infer_shapes(g);
        if !once(g) {
            return Ok(changed);
        }
        changed = true;
    }
}

fn scalar(g: &Graph, name: &str) -> Option<f32> {
    g.konst(name).filter(|t| t.len() == 1).and_then(|t| t.to_f32()).map(|v| v[0])
}

fn ints(g: &Graph, name: &str) -> Option<Vec<i64>> {
    g.konst(name).and_then(|t| t.to_i64())
}

/// Reduction axes: an input from `input_from` on, an attribute before.
fn reduce_axes(g: &Graph, n: &Node, input_from: i64) -> Option<Vec<i64>> {
    if g.opset >= input_from { ints(g, n.inputs.get(1)?) } else { n.ints("axes").map(|v| v.to_vec()) }
}

fn node_name(g: &Graph, keep: &Node, base: &str) -> String {
    if keep.name.is_empty() { g.fresh(base) } else { keep.name.clone() }
}

impl Pass for Pow2ToMul {
    fn name(&self) -> &str {
        "pow2"
    }
    fn run(&self, g: &mut Graph) -> Result<bool, PassError> {
        repeat(g, |g| {
            let Some(i) = g.nodes.iter().position(|n| n.is("Pow") && n.inputs.len() == 2 && scalar(g, &n.inputs[1]) == Some(2.0)) else {
                return false;
            };
            let n = &g.nodes[i];
            let x = n.inputs[0].as_str();
            let new = Node::new(node_name(g, n, "pow2"), "Mul", &[x, x], &[n.outputs[0].as_str()]);
            g.replace(&[i], vec![new]);
            true
        })
    }
}

impl Pass for DivConstToMul {
    fn name(&self) -> &str {
        "div-const"
    }
    fn run(&self, g: &mut Graph) -> Result<bool, PassError> {
        repeat(g, |g| {
            let found = g.nodes.iter().enumerate().find_map(|(i, n)| {
                if !n.is("Div") || n.inputs.len() != 2 {
                    return None;
                }
                let c = g.konst(&n.inputs[1])?;
                match &c.data {
                    Data::F32(v) if v.iter().all(|&x| x != 0.0) => {
                        Some((i, Tensor::f32(c.shape.clone(), v.iter().map(|&x| 1.0 / x).collect())))
                    }
                    _ => None,
                }
            });
            let Some((i, recip)) = found else { return false };
            let r = g.add_const("recip", recip);
            let n = &g.nodes[i];
            let new = Node::new(node_name(g, n, "div_const"), "Mul", &[n.inputs[0].as_str(), r.as_str()], &[n.outputs[0].as_str()]);
            g.replace(&[i], vec![new]);
            true
        })
    }
}

impl Pass for SoftmaxFuse {
    fn name(&self) -> &str {
        "softmax"
    }
    fn run(&self, g: &mut Graph) -> Result<bool, PassError> {
        if g.opset < 13 {
            return Ok(false);
        }
        repeat(g, |g| {
            let found = (0..g.nodes.len()).find_map(|d| {
                let div = &g.nodes[d];
                if !div.is("Div") || div.inputs.len() != 2 {
                    return None;
                }
                let e = g.producer_is(&div.inputs[0], "Exp")?;
                let s = g.producer_is(&div.inputs[1], "ReduceSum")?;
                let sum = &g.nodes[s];
                let eo = &g.nodes[e].outputs[0];
                if sum.inputs[0] != *eo || sum.int("keepdims").unwrap_or(1) != 1 {
                    return None;
                }
                let axes = reduce_axes(g, sum, 13)?;
                if axes.len() != 1 || !g.only_used_by(eo, &[s, d]) || !g.only_used_by(&sum.outputs[0], &[d]) {
                    return None;
                }
                Some((e, s, d, axes[0]))
            });
            let Some((e, s, d, axis)) = found else { return false };
            let div = &g.nodes[d];
            let new = Node::new(node_name(g, div, "softmax"), "Softmax", &[g.nodes[e].inputs[0].as_str()], &[div.outputs[0].as_str()])
                .with("axis", Attr::Int(axis));
            g.replace(&[e, s, d], vec![new]);
            true
        })
    }
}

/// `x` and the node index if `value` is `x * x` or `x ^ 2`.
fn square_of(g: &Graph, value: &str) -> Option<(String, usize)> {
    let p = g.producer(value)?;
    let n = &g.nodes[p];
    if n.is("Mul") && n.inputs.len() == 2 && n.inputs[0] == n.inputs[1] {
        return Some((n.inputs[0].clone(), p));
    }
    if n.is("Pow") && n.inputs.len() == 2 && scalar(g, &n.inputs[1]) == Some(2.0) {
        return Some((n.inputs[0].clone(), p));
    }
    None
}

struct RmsMatch {
    x: String,
    out: String,
    old: Vec<usize>,
    axis: usize,
    rank: usize,
    width: usize,
    eps: f32,
}

fn match_rmsnorm(g: &Graph, q: usize) -> Option<RmsMatch> {
    let sqrt = &g.nodes[q];
    if !sqrt.is("Sqrt") {
        return None;
    }
    let add = g.producer_is(&sqrt.inputs[0], "Add")?;
    let an = &g.nodes[add];
    let (rm, eps) = (0..2).find_map(|i| {
        let p = g.producer_is(an.inputs.get(i)?, "ReduceMean")?;
        Some((p, scalar(g, an.inputs.get(1 - i)?)?))
    })?;
    let rmn = &g.nodes[rm];
    let axes = reduce_axes(g, rmn, 18)?;
    if rmn.int("keepdims").unwrap_or(1) != 1 || axes.len() != 1 {
        return None;
    }
    let (x, sq) = square_of(g, &rmn.inputs[0])?;
    let users = g.users(&sqrt.outputs[0]);
    if users.len() != 1 || g.is_output(&sqrt.outputs[0]) {
        return None;
    }
    let u = users[0];
    let un = &g.nodes[u];
    let (tail, out) = if un.is("Div") && un.inputs[0] == x && un.inputs[1] == sqrt.outputs[0] {
        (vec![u], un.outputs[0].clone())
    } else if un.is("Reciprocal") {
        let m = g.users(&un.outputs[0]);
        if m.len() != 1 || g.is_output(&un.outputs[0]) {
            return None;
        }
        let mn = &g.nodes[m[0]];
        if !mn.is("Mul") || mn.inputs.len() != 2 || !mn.inputs.contains(&x) || !mn.inputs.contains(&un.outputs[0]) {
            return None;
        }
        (vec![u, m[0]], mn.outputs[0].clone())
    } else {
        return None;
    };
    let shape = g.shape_of(&x)?;
    let rank = shape.len();
    let a = if axes[0] < 0 { axes[0] + rank as i64 } else { axes[0] };
    if !(0..rank as i64).contains(&a) {
        return None;
    }
    let axis = a as usize;
    let width = shape[axis];
    if 2 * width > LAYERNORM_MAX {
        return None;
    }
    let mut old = vec![sq, rm, add, q];
    old.extend(&tail);
    let inner = [&g.nodes[sq].outputs[0], &rmn.outputs[0], &an.outputs[0]];
    if inner.iter().any(|v| !g.only_used_by(v, &old)) {
        return None;
    }
    Some(RmsMatch { x, out, old, axis, rank, width, eps })
}

impl Pass for RmsNormToLayerNorm {
    fn name(&self) -> &str {
        "rmsnorm"
    }
    fn run(&self, g: &mut Graph) -> Result<bool, PassError> {
        if g.opset < 17 {
            return Ok(false);
        }
        repeat(g, |g| {
            let Some(m) = (0..g.nodes.len()).find_map(|q| match_rmsnorm(g, q)) else { return false };
            let (d, ax) = (m.width, m.axis);
            let minus = g.add_const("minus_one", Tensor::f32(vec![], vec![-1.0]));
            let scale = g.add_const("ln_scale", Tensor::f32(vec![2 * d], vec![1.0; 2 * d]));
            let bias = g.add_const("ln_bias", Tensor::f32(vec![2 * d], vec![0.0; 2 * d]));
            let start = g.add_const("half_start", Tensor::i64(vec![1], vec![0]));
            let end = g.add_const("half_end", Tensor::i64(vec![1], vec![d as i64]));
            let neg = g.fresh("rms_neg");
            let pair = format!("{neg}_pair");
            let mut new = vec![
                Node::new(neg.clone(), "Mul", &[&m.x, &minus], &[&neg]),
                Node::new(pair.clone(), "Concat", &[&m.x, &neg], &[&pair]).with("axis", Attr::Int(ax as i64)),
            ];
            let ln = format!("{neg}_ln");
            let layer_norm = |input: &str| {
                Node::new(ln.clone(), "LayerNormalization", &[input, &scale, &bias], &[&ln])
                    .with("axis", Attr::Int(-1))
                    .with("epsilon", Attr::Float(m.eps))
            };
            let src = if ax == m.rank - 1 {
                new.push(layer_norm(&pair));
                ln.clone()
            } else {
                let perm: Vec<i64> = (0..m.rank).filter(|&i| i != ax).chain([ax]).map(|i| i as i64).collect();
                let back: Vec<i64> = (0..m.rank as i64).map(|i| perm.iter().position(|&p| p == i).unwrap() as i64).collect();
                let (t1, t2) = (format!("{neg}_to_last"), format!("{neg}_back"));
                new.push(Node::new(t1.clone(), "Transpose", &[&pair], &[&t1]).with("perm", Attr::Ints(perm)));
                new.push(layer_norm(&t1));
                new.push(Node::new(t2.clone(), "Transpose", &[&ln], &[&t2]).with("perm", Attr::Ints(back)));
                t2
            };
            let axc = g.add_const("half_axis", Tensor::i64(vec![1], vec![ax as i64]));
            new.push(Node::new(format!("{neg}_half"), "Slice", &[&src, &start, &end, &axc], &[&m.out]));
            g.replace(&m.old, new);
            true
        })
    }
}

/// (start, end, axis) of a Slice with constant arguments and unit steps.
fn slice_args(g: &Graph, n: &Node) -> Option<(i64, i64, i64)> {
    let one = |i: usize| ints(g, n.inputs.get(i)?).filter(|v| v.len() == 1).map(|v| v[0]);
    if let Some(steps) = n.inputs.get(4).filter(|s| !s.is_empty())
        && ints(g, steps)? != [1]
    {
        return None;
    }
    Some((one(1)?, one(2)?, one(3)?))
}

fn match_rotate_half(g: &Graph, c: usize) -> Option<(Vec<usize>, String, usize, usize, String)> {
    let cat = &g.nodes[c];
    if !cat.is("Concat") || cat.inputs.len() != 2 || !matches!(cat.int("axis"), Some(2 | -2)) {
        return None;
    }
    let neg = g.producer_is(&cat.inputs[0], "Neg")?;
    let sa = g.producer_is(&cat.inputs[1], "Slice")?;
    let sb = g.producer_is(&g.nodes[neg].inputs[0], "Slice")?;
    let src = &g.nodes[sa].inputs[0];
    if g.nodes[sb].inputs[0] != *src {
        return None;
    }
    let r1 = g.producer_is(src, "Reshape")?;
    let users = g.users(&cat.outputs[0]);
    if users.len() != 1 || !g.nodes[users[0]].is("Reshape") {
        return None;
    }
    let r2 = users[0];
    let s1 = ints(g, g.nodes[r1].inputs.get(1)?)?;
    let s2 = ints(g, g.nodes[r2].inputs.get(1)?)?;
    if s1.len() != 4 || s1[0] != 1 || s1[3] != 1 || s2.len() != 4 || s2[0] != 1 || s2[2] != 1 || s2[3] != 1 {
        return None;
    }
    // the head count may be left to -1; the other sizes must be given
    let (Ok(hd), Ok(ch)) = (usize::try_from(s1[2]), usize::try_from(s2[1])) else { return None };
    if hd == 0 || ch == 0 {
        return None;
    }
    let h = if s1[1] == -1 { ch / hd } else { usize::try_from(s1[1]).ok()? };
    if hd % 2 != 0 || h.checked_mul(hd) != Some(ch) {
        return None;
    }
    let half = (hd / 2) as i64;
    let on_axis = |a: i64| a == 2 || a == -2;
    match (slice_args(g, &g.nodes[sa])?, slice_args(g, &g.nodes[sb])?) {
        ((0, e1, a1), (s2b, e2, a2)) if e1 == half && s2b == half && e2 >= hd as i64 && on_axis(a1) && on_axis(a2) => {}
        _ => return None,
    }
    let old = vec![r1, sa, sb, neg, c, r2];
    let inner = [src, &g.nodes[sa].outputs[0], &g.nodes[sb].outputs[0], &g.nodes[neg].outputs[0], &cat.outputs[0]];
    if inner.iter().any(|v| !g.only_used_by(v, &old)) {
        return None;
    }
    let x = g.nodes[r1].inputs[0].clone();
    if g.shape_of(&x)? != [1, ch, 1, 1] {
        return None;
    }
    Some((old, x, h, hd, g.nodes[r2].outputs[0].clone()))
}

impl Pass for RotateHalfToConv {
    fn name(&self) -> &str {
        "rotate-half"
    }
    fn run(&self, g: &mut Graph) -> Result<bool, PassError> {
        repeat(g, |g| {
            let Some((old, x, h, hd, out)) = (0..g.nodes.len()).find_map(|c| match_rotate_half(g, c)) else { return false };
            let ch = h * hd;
            let half = hd / 2;
            let mut p = vec![0f32; ch * ch];
            for head in 0..h {
                for j in 0..half {
                    let (lo, hi) = (head * hd + j, head * hd + j + half);
                    p[lo * ch + hi] = -1.0;
                    p[hi * ch + lo] = 1.0;
                }
            }
            let w = g.add_const("rotate_half", Tensor::f32(vec![ch, ch, 1, 1], p));
            let name = g.fresh("rotate_half");
            g.replace(&old, vec![Node::new(name, "Conv", &[&x, &w], &[&out]).with("kernel_shape", Attr::Ints(vec![1, 1]))]);
            true
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Value;

    fn rotate_half_graph(ch: usize, s1: [i64; 4], s2: [i64; 4], half: i64, hd: i64) -> Graph {
        let mut g = Graph::default();
        g.inputs.push(Value { name: "x".into(), shape: vec![1, ch, 1, 1] });
        g.outputs.push(Value { name: "y".into(), shape: vec![1, ch, 1, 1] });
        g.consts.insert("s1".into(), Tensor::i64(vec![4], s1.to_vec()));
        g.consts.insert("s2".into(), Tensor::i64(vec![4], s2.to_vec()));
        g.consts.insert("zero".into(), Tensor::i64(vec![1], vec![0]));
        g.consts.insert("half".into(), Tensor::i64(vec![1], vec![half]));
        g.consts.insert("hd".into(), Tensor::i64(vec![1], vec![hd]));
        g.consts.insert("ax".into(), Tensor::i64(vec![1], vec![2]));
        g.nodes.push(Node::new("r1", "Reshape", &["x", "s1"], &["r1"]));
        g.nodes.push(Node::new("sa", "Slice", &["r1", "zero", "half", "ax"], &["sa"]));
        g.nodes.push(Node::new("sb", "Slice", &["r1", "half", "hd", "ax"], &["sb"]));
        g.nodes.push(Node::new("neg", "Neg", &["sb"], &["neg"]));
        g.nodes.push(Node::new("cat", "Concat", &["neg", "sa"], &["cat"]).with("axis", Attr::Int(2)));
        g.nodes.push(Node::new("r2", "Reshape", &["cat", "s2"], &["y"]));
        g
    }

    #[test]
    fn rotate_half_takes_an_inferred_head_count() {
        // Valid ONNX Reshape with inferred -1 head dimension must not overflow/panic.
        let mut g1 = rotate_half_graph(512, [1, -1, 64, 1], [1, 512, 1, 1], 32, 64);
        assert!(RotateHalfToConv.run(&mut g1).is_ok());

        // Degenerate Reshape with -1 and 0 must not match or loop over usize::MAX.
        let mut g2 = rotate_half_graph(0, [1, -1, 0, 1], [1, 0, 1, 1], 0, 0);
        assert!(!RotateHalfToConv.run(&mut g2).unwrap());
    }
}
