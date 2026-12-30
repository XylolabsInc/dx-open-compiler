// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Static shape inference for the ops the passes look at. Values whose shape cannot be worked
//! out (unknown ops, data-dependent shapes) keep whatever shape the model declared, if any.

use crate::{Graph, Node, Op};

type Shape = Vec<usize>;

const SAME_SHAPE: &[&str] = &[
    "Relu",
    "Sigmoid",
    "Tanh",
    "Exp",
    "Log",
    "Sqrt",
    "Reciprocal",
    "Neg",
    "Abs",
    "Erf",
    "Softmax",
    "LogSoftmax",
    "Identity",
    "Cast",
    "HardSigmoid",
    "HardSwish",
    "Gelu",
    "Clip",
    "Dropout",
    "LeakyRelu",
    "Elu",
    "Selu",
    "Softplus",
    "Sin",
    "Cos",
    "Floor",
    "Ceil",
    "Round",
    "Sign",
    "Not",
    "LayerNormalization",
    "BatchNormalization",
    "InstanceNormalization",
    "Mish",
    "LRN",
];
const BROADCAST: &[&str] = &[
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Pow",
    "Max",
    "Min",
    "Sum",
    "Mean",
    "Equal",
    "Less",
    "Greater",
    "LessOrEqual",
    "GreaterOrEqual",
    "And",
    "Or",
    "Xor",
    "Where",
    "PRelu",
    "Mod",
];
const REDUCE: &[&str] =
    &["ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin", "ReduceProd", "ReduceL1", "ReduceL2", "ReduceSumSquare", "ReduceLogSumExp"];

pub fn broadcast(a: &[usize], b: &[usize]) -> Option<Shape> {
    let r = a.len().max(b.len());
    let get = |s: &[usize], i: usize| if i + s.len() >= r { s[i + s.len() - r] } else { 1 };
    (0..r)
        .map(|i| match (get(a, i), get(b, i)) {
            (x, y) if x == y => Some(x),
            (1, y) => Some(y),
            (x, 1) => Some(x),
            _ => None,
        })
        .collect()
}

fn norm_axis(a: i64, rank: usize) -> Option<usize> {
    let a = if a < 0 { a + rank as i64 } else { a };
    (0..rank as i64).contains(&a).then_some(a as usize)
}

/// Integer list from an attribute (older opsets) or a constant input (newer ones).
fn ints_from(g: &Graph, n: &Node, attr: &str, input: usize) -> Option<Option<Vec<i64>>> {
    if let Some(v) = n.ints(attr) {
        return Some(Some(v.to_vec()));
    }
    match n.inputs.get(input).filter(|s| !s.is_empty()) {
        None => Some(None),
        Some(name) => g.konst(name).and_then(|t| t.to_i64()).map(Some),
    }
}

fn slice_len(dim: usize, start: i64, end: i64, step: i64) -> Option<usize> {
    let d = dim as i64;
    let fix = |v: i64| if v < 0 { v + d } else { v };
    if step > 0 {
        let (s, e) = (fix(start).clamp(0, d), fix(end).clamp(0, d));
        Some(if e > s { ((e - s + step - 1) / step) as usize } else { 0 })
    } else if step < 0 {
        let (s, e) = (fix(start).clamp(0, d - 1), fix(end).clamp(-1, d - 1));
        Some(if s > e { ((s - e - step - 1) / -step) as usize } else { 0 })
    } else {
        None
    }
}

fn infer(g: &Graph, n: &Node) -> Option<Shape> {
    let s = |i: usize| n.inputs.get(i).filter(|v| !v.is_empty()).and_then(|v| g.shape_of(v));
    if let Op::Linear { n: out, .. } = &n.op {
        let mut x = s(0)?;
        let axis = if n.op_type == "Conv" { 1 } else { x.len().checked_sub(1)? };
        *x.get_mut(axis)? = *out;
        return Some(x);
    }
    if let Op::Conv2d { n: out, k, s: st, .. } = &n.op {
        let x = s(0)?;
        let o = |d: usize| (d + 2 * (k / 2) - k) / st + 1;
        return Some(vec![x[0], *out, o(x[2]), o(x[3])]);
    }
    let op = n.op_type.as_str();
    if SAME_SHAPE.contains(&op) {
        return s(0);
    }
    if BROADCAST.contains(&op) {
        let mut acc = s(0)?;
        for i in 1..n.inputs.len() {
            acc = broadcast(&acc, &s(i)?)?;
        }
        return Some(acc);
    }
    if REDUCE.contains(&op) {
        let x = s(0)?;
        let attr_axes = op != "ReduceSum" && g.opset < 18 || op == "ReduceSum" && g.opset < 13;
        let axes = if attr_axes { n.ints("axes").map(|v| v.to_vec()) } else { ints_from(g, n, "axes", 1)? };
        let keep = n.int("keepdims").unwrap_or(1) != 0;
        let axes: Vec<usize> = match axes {
            Some(a) if !a.is_empty() => a.iter().map(|&v| norm_axis(v, x.len())).collect::<Option<_>>()?,
            _ if n.int("noop_with_empty_axes").unwrap_or(0) != 0 => return Some(x),
            _ => (0..x.len()).collect(),
        };
        return Some(x.iter().enumerate().filter_map(|(i, &d)| if axes.contains(&i) { keep.then_some(1) } else { Some(d) }).collect());
    }
    match op {
        "MatMul" => {
            let (a, b) = (s(0)?, s(1)?);
            if a.len() < 2 || b.len() < 2 || a[a.len() - 1] != b[b.len() - 2] {
                return None;
            }
            let mut out = broadcast(&a[..a.len() - 2], &b[..b.len() - 2])?;
            out.extend([a[a.len() - 2], b[b.len() - 1]]);
            Some(out)
        }
        "Gemm" => {
            let (a, b) = (s(0)?, s(1)?);
            let m = if n.int("transA").unwrap_or(0) != 0 { a.get(1)? } else { a.first()? };
            let nn = if n.int("transB").unwrap_or(0) != 0 { b.first()? } else { b.get(1)? };
            Some(vec![*m, *nn])
        }
        "Conv" => {
            let (x, w) = (s(0)?, s(1)?);
            let sp = x.len().checked_sub(2)?;
            if w.len() != x.len()
                || n.attrs.get("auto_pad").is_some_and(|a| !matches!(a, crate::Attr::Str(v) if v == "NOTSET" || v == "VALID"))
            {
                return None;
            }
            let pads = n.ints("pads").map(|v| v.to_vec()).unwrap_or(vec![0; 2 * sp]);
            let strides = n.ints("strides").map(|v| v.to_vec()).unwrap_or(vec![1; sp]);
            let dil = n.ints("dilations").map(|v| v.to_vec()).unwrap_or(vec![1; sp]);
            if pads.len() != 2 * sp || strides.len() != sp || dil.len() != sp || strides.iter().chain(&dil).any(|&v| v <= 0) {
                return None;
            }
            let mut out = vec![x[0], w[0]];
            for i in 0..sp {
                let kernel = i64::try_from(w[2 + i]).ok()?;
                let span = dil[i].checked_mul(kernel - 1)?.checked_add(1)?;
                let input = i64::try_from(x[2 + i]).ok()?;
                let len = input.checked_add(pads[i])?.checked_add(pads[sp + i])?.checked_sub(span)?;
                if len < 0 {
                    return None;
                }
                out.push(usize::try_from((len / strides[i]).checked_add(1)?).ok()?);
            }
            Some(out)
        }
        "Reshape" => {
            let x = s(0)?;
            let target = g.konst(n.inputs.get(1)?)?.to_i64()?;
            let allow_zero = n.int("allowzero").unwrap_or(0) != 0;
            let total: usize = x.iter().product();
            let mut out: Vec<Option<usize>> = target
                .iter()
                .enumerate()
                .map(|(i, &d)| match d {
                    0 if !allow_zero => x.get(i).copied(),
                    -1 => None,
                    d => Some(d as usize),
                })
                .collect();
            let known: usize = out.iter().flatten().product();
            if let Some(slot) = out.iter_mut().find(|d| d.is_none()) {
                *slot = Some(total.checked_div(known).unwrap_or(0));
            }
            out.into_iter().collect()
        }
        "Transpose" => {
            let x = s(0)?;
            let perm: Vec<i64> = n.ints("perm").map(|v| v.to_vec()).unwrap_or_else(|| (0..x.len() as i64).rev().collect());
            perm.iter().map(|&p| x.get(p as usize).copied()).collect()
        }
        "Concat" => {
            let mut out = s(0)?;
            let ax = norm_axis(n.int("axis")?, out.len())?;
            for i in 1..n.inputs.len() {
                let t = s(i)?;
                if t.len() != out.len() {
                    return None;
                }
                out[ax] += t[ax];
            }
            Some(out)
        }
        "Slice" => {
            let mut x = s(0)?;
            let (starts, ends, axes, steps) = if g.opset < 10 {
                (n.ints("starts")?.to_vec(), n.ints("ends")?.to_vec(), n.ints("axes").map(|v| v.to_vec()), None)
            } else {
                let c = |i: usize| n.inputs.get(i).filter(|v| !v.is_empty()).map(|v| g.konst(v).and_then(|t| t.to_i64()));
                (c(1)??, c(2)??, c(3).map(|v| v.unwrap_or_default()), c(4).map(|v| v.unwrap_or_default()))
            };
            let axes = axes.filter(|a| !a.is_empty()).unwrap_or_else(|| (0..starts.len() as i64).collect());
            for (j, &a) in axes.iter().enumerate() {
                let ax = norm_axis(a, x.len())?;
                let step = steps.as_ref().and_then(|v| v.get(j).copied()).unwrap_or(1);
                x[ax] = slice_len(x[ax], *starts.get(j)?, *ends.get(j)?, step)?;
            }
            Some(x)
        }
        "Flatten" => {
            let x = s(0)?;
            let ax = norm_axis(n.int("axis").unwrap_or(1), x.len() + 1)?;
            Some(vec![x[..ax].iter().product(), x[ax..].iter().product()])
        }
        "Unsqueeze" | "Squeeze" => {
            let x = s(0)?;
            let axes = if g.opset < 13 { n.ints("axes").map(|v| v.to_vec()) } else { ints_from(g, n, "axes", 1)? };
            if op == "Squeeze" {
                let axes: Vec<usize> = match axes {
                    Some(a) => a.iter().map(|&v| norm_axis(v, x.len())).collect::<Option<_>>()?,
                    None => (0..x.len()).filter(|&i| x[i] == 1).collect(),
                };
                Some(x.iter().enumerate().filter(|(i, _)| !axes.contains(i)).map(|(_, &d)| d).collect())
            } else {
                let rank = x.len() + axes.as_ref()?.len();
                let axes: Vec<usize> = axes?.iter().map(|&v| norm_axis(v, rank)).collect::<Option<_>>()?;
                let mut it = x.into_iter();
                (0..rank).map(|i| if axes.contains(&i) { Some(1) } else { it.next() }).collect()
            }
        }
        _ => None,
    }
}

/// Fill [`Graph::shapes`] for every node output whose shape follows from its inputs.
pub fn infer_shapes(g: &mut Graph) {
    for i in 0..g.nodes.len() {
        if let Some(shape) = infer(g, &g.nodes[i])
            && let Some(out) = g.nodes[i].outputs.first().filter(|o| !o.is_empty()).cloned()
        {
            g.shapes.insert(out, shape);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Attr, Tensor, Value};

    #[test]
    fn shapes_through_common_ops() {
        let mut g = Graph::default();
        g.inputs.push(Value { name: "x".into(), shape: vec![1, 8, 1, 1] });
        g.consts.insert("sh".into(), Tensor::i64(vec![4], vec![1, 2, 4, 1]));
        g.consts.insert("st".into(), Tensor::i64(vec![1], vec![0]));
        g.consts.insert("en".into(), Tensor::i64(vec![1], vec![2]));
        g.consts.insert("ax".into(), Tensor::i64(vec![1], vec![2]));
        g.nodes.push(Node::new("r", "Reshape", &["x", "sh"], &["r"]));
        g.nodes.push(Node::new("s", "Slice", &["r", "st", "en", "ax"], &["s"]));
        g.nodes.push(Node::new("c", "Concat", &["s", "s"], &["c"]).with("axis", Attr::Int(-2)));
        g.nodes.push(Node::new("t", "Transpose", &["c"], &["t"]).with("perm", Attr::Ints(vec![0, 2, 3, 1])));
        g.nodes.push(Node::new("m", "ReduceMean", &["t"], &["m"]).with("axes", Attr::Ints(vec![-1])));
        g.nodes.push(Node::new("a", "Add", &["m", "x"], &["a"]));
        infer_shapes(&mut g);
        assert_eq!(g.shapes["r"], vec![1, 2, 4, 1]);
        assert_eq!(g.shapes["s"], vec![1, 2, 2, 1]);
        assert_eq!(g.shapes["c"], vec![1, 2, 4, 1]);
        assert_eq!(g.shapes["t"], vec![1, 4, 1, 2]);
        assert_eq!(g.shapes["m"], vec![1, 4, 1, 1]);
        assert!(!g.shapes.contains_key("a"));
    }
}
