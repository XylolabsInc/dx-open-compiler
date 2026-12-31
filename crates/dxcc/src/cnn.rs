// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! ONNX front end for convolutional networks: a chain of Conv (dense or depthwise), activations
//! (Relu, Clip 0..6, Sigmoid, SiLU as Sigmoid * x, HardSwish, LeakyRelu,
//! Gelu), residual Add,
//! MaxPool and AveragePool becomes one [`CnnGraph`].
//!
//! Every intermediate image is INT8 with the min/max range of its float values over the
//! calibration samples (tract runs the float model). A convolution's activation and a following
//! residual addition fuse into the convolution command; its result is requantized for the next
//! layer (FORMAT.md section 4d).

use anyhow::{Context, Result, bail, ensure};
use dxcc_calib::FloatModel;
use dxcc_ir::{Attr, Data, Graph};
use dxcc_target::ConvSpec;
use dxcc_target::m1a::LANES;
use dxcc_target::m1a_cnn::{CnnGraph, Conv, Image, Op, Pool, PoolKind, Requant, Resize, r15, t15};
use dxcc_target::m1a_conv::ConvAct;
use dxcc_target::m1a_graph::Pwl;
use std::collections::BTreeMap;
use std::path::Path;

const EPS: f32 = f32::EPSILON;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Act {
    None,
    Relu,
    Relu6,
    Sigmoid,
    Silu,
    HardSwish,
    Leaky(f32),
    /// x times the normal distribution function of x, or its tanh approximation
    Gelu {
        tanh: bool,
    },
    /// max(Gelu(x) - above, 0): the upper part of a Gelu split over two images with their own steps
    GeluAbove {
        tanh: bool,
        above: f32,
    },
}

/// Error function, within 1.5e-7 (Abramowitz and Stegun 7.1.26). An 8-bit output step is far coarser.
fn erf(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let p = [1.061_405_429, -1.453_152_027, 1.421_413_741, -0.284_496_736, 0.254_829_592];
    let y = 1.0 - p.iter().fold(0.0, |a, c| (a + c) * t) * (-x * x).exp();
    y.copysign(x)
}

impl Act {
    fn f(self, x: f64) -> f64 {
        let sig = |v: f64| 1.0 / (1.0 + (-v).exp());
        match self {
            Act::None => x,
            Act::Relu => x.max(0.0),
            Act::Relu6 => x.clamp(0.0, 6.0),
            Act::Sigmoid => sig(x),
            Act::Silu => x * sig(x),
            Act::HardSwish => x * (x + 3.0).clamp(0.0, 6.0) / 6.0,
            Act::Leaky(a) => {
                if x >= 0.0 {
                    x
                } else {
                    a as f64 * x
                }
            }
            Act::Gelu { tanh: false } => 0.5 * x * (1.0 + erf(x * std::f64::consts::FRAC_1_SQRT_2)),
            Act::Gelu { tanh: true } => {
                let u = (2.0 * std::f64::consts::FRAC_1_PI).sqrt() * (x + 0.044715 * x * x * x);
                0.5 * x * (1.0 + u.tanh())
            }
            Act::GeluAbove { tanh, above } => (Act::Gelu { tanh }.f(x) - f64::from(above)).max(0.0),
        }
    }
    fn table(self) -> bool {
        !matches!(self, Act::None | Act::Relu | Act::Relu6)
    }
}

/// A convolution with what follows it, before quantization.
#[derive(Clone)]
struct ConvNode {
    x: String,
    /// value after the convolution (pre-activation)
    pre: String,
    /// value the next layers read
    out: String,
    spec: ConvSpec,
    /// float weights [n][ky][kx][c] ([n][ky][kx] depthwise) and bias
    w: Vec<f32>,
    b: Vec<f32>,
    act: Act,
    residual: Option<String>,
    /// a GlobalAveragePool after the convolution, and its output
    gap: Option<String>,
    /// an addition of two images (`x + residual`) as an identity 1x1 convolution
    identity: bool,
    /// the residual adds after a table activation (SiLU then Add) [R]
    post_add: bool,
    /// Synthetic convolution whose output is calibrated from its float input and weights.
    partial: bool,
}

enum Layer {
    Conv(ConvNode),
    Pool {
        x: String,
        out: String,
        kind: PoolKind,
        k: usize,
        s: usize,
        p: usize,
    },
    /// channel ranges (start, count) of an image
    Split {
        x: String,
        outs: Vec<(String, usize, usize)>,
    },
    /// images side by side along the channels
    Concat {
        parts: Vec<String>,
        out: String,
    },
    /// nearest-neighbour upsampling by two
    Resize {
        x: String,
        out: String,
    },
    Constant {
        name: String,
        image: Image,
    },
    /// an image the host computes and the next graph reads, `[c, h, w]`
    External {
        name: String,
        shape: Vec<usize>,
    },
}

/// Where a network is cut: FP32 outputs of the NPU graphs, and a part the host computes from
/// `host_in` (values the first graph writes) to `host_out` (values the second graph reads).
#[derive(Clone, Debug, Default)]
pub struct Cut {
    pub outputs: Vec<String>,
    pub host_in: Vec<String>,
    pub host_out: Vec<String>,
}

impl Cut {
    pub fn is_empty(&self) -> bool {
        self.outputs.is_empty() && self.host_in.is_empty() && self.host_out.is_empty()
    }
}

/// Nodes to lower: ancestors of the outputs (every node without outputs), less the host part
/// (descendants of `host_in` that `host_out` depends on).
fn selected(g: &Graph, cut: &Cut) -> Result<Vec<bool>> {
    let n = g.nodes.len();
    let ancestors = |vals: &[String]| -> Vec<bool> {
        let mut keep = vec![false; n];
        let mut stack: Vec<String> = vals.to_vec();
        while let Some(v) = stack.pop() {
            if let Some(p) = g.producer(&v)
                && !keep[p]
            {
                keep[p] = true;
                stack.extend(g.nodes[p].inputs.iter().cloned());
            }
        }
        keep
    };
    let mut keep = if cut.outputs.is_empty() { vec![true; n] } else { ancestors(&cut.outputs) };
    for v in cut.outputs.iter().chain(&cut.host_in).chain(&cut.host_out) {
        if g.producer(v).is_none() {
            bail!("{v} is not a value of the model");
        }
    }
    if !cut.host_out.is_empty() {
        // descendants of host_in
        let mut down = vec![false; n];
        let mut stack: Vec<String> = cut.host_in.clone();
        while let Some(v) = stack.pop() {
            for u in g.users(&v) {
                if !down[u] {
                    down[u] = true;
                    stack.extend(g.nodes[u].outputs.iter().cloned());
                }
            }
        }
        let up = ancestors(&cut.host_out);
        for i in 0..n {
            if down[i] && up[i] {
                keep[i] = false;
            }
        }
    }
    Ok(keep)
}

fn attr_ints(n: &dxcc_ir::Node, k: &str) -> Option<Vec<i64>> {
    n.ints(k).map(|v| v.to_vec())
}

/// Parse the graph into layers (fusing activations and residual additions).
fn layers(g: &Graph, cut: &Cut) -> Result<(String, Vec<usize>, Vec<Layer>)> {
    let input = g.inputs.iter().find(|v| g.konst(&v.name).is_none()).context("no graph input")?;
    if input.shape.len() != 4 || input.shape[0] != 1 {
        bail!("input {} of shape {:?}: one NCHW image expected", input.name, input.shape);
    }
    let users = |v: &str| g.users(v);
    // a value the cut names stays a value: nothing that follows it is fused into its producer
    let at_cut = |v: &str| cut.outputs.iter().chain(&cut.host_in).any(|c| c == v);
    let single_user = |v: &str| -> Option<usize> {
        let u = users(v);
        if u.len() == 1 && !g.is_output(v) { Some(u[0]) } else { None }
    };
    let mut shape: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    shape.insert(input.name.clone(), input.shape[1..].to_vec());
    let mut done: Vec<bool> = selected(g, cut)?.iter().map(|k| !k).collect();
    // Residual fusion reads an Add's operands and result before visiting the Add itself.
    for (n, &skip) in g.nodes.iter().zip(&done) {
        if skip {
            continue;
        }
        match n.op_type.as_str() {
            "Conv" => ensure!(n.inputs.len() >= 2 && !n.outputs.is_empty(), "{}: Conv requires input, weights and a result", n.name),
            "Add" => ensure!(n.inputs.len() == 2 && !n.outputs.is_empty(), "{}: Add requires two operands and a result", n.name),
            _ => {}
        }
    }
    let mut out = Vec::new();
    for v in g.inputs.iter().filter(|v| g.konst(&v.name).is_none() && v.name != input.name) {
        if v.shape.len() != 4 || v.shape[0] != 1 {
            bail!("input {} of shape {:?}: one NCHW image expected", v.name, v.shape);
        }
        shape.insert(v.name.clone(), v.shape[1..].to_vec());
        out.push(Layer::External { name: v.name.clone(), shape: v.shape[1..].to_vec() });
    }
    for v in &cut.host_out {
        let sh = g.shape_of(v).with_context(|| format!("no shape for {v} (run shape inference on the model)"))?;
        if sh.len() != 4 || sh[0] != 1 {
            bail!("{v}: host values must be one NCHW image, not {sh:?}");
        }
        shape.insert(v.clone(), sh[1..].to_vec());
        out.push(Layer::External { name: v.clone(), shape: sh[1..].to_vec() });
    }
    // an activation that follows value v (single user), and the value after it
    let act_after = |v: &str, done: &mut Vec<bool>| -> Result<(Act, String)> {
        let Some(i) = single_user(v) else { return Ok((Act::None, v.to_string())) };
        if done[i] || at_cut(v) {
            return Ok((Act::None, v.to_string()));
        }
        let n = &g.nodes[i];
        let a = match n.op_type.as_str() {
            "Relu" => Some(Act::Relu),
            "HardSwish" => Some(Act::HardSwish),
            "Gelu" => match n.attrs.get("approximate") {
                None => Some(Act::Gelu { tanh: false }),
                Some(Attr::Str(a)) if a == "none" => Some(Act::Gelu { tanh: false }),
                Some(Attr::Str(a)) if a == "tanh" => Some(Act::Gelu { tanh: true }),
                Some(a) => bail!("{}: Gelu approximate={a:?} is neither none nor tanh", n.name),
            },
            "LeakyRelu" => Some(Act::Leaky(n.float("alpha").unwrap_or(0.01))),
            "Clip" => {
                let lo = n.inputs.get(1).and_then(|c| g.konst(c)).and_then(|t| t.scalar_f32()).or(n.float("min"));
                let hi = n.inputs.get(2).and_then(|c| g.konst(c)).and_then(|t| t.scalar_f32()).or(n.float("max"));
                match (lo, hi) {
                    (Some(l), Some(h)) if l == 0.0 && h == 6.0 => Some(Act::Relu6),
                    (Some(0.0), None) => Some(Act::Relu),
                    _ => None,
                }
            }
            "Sigmoid" => Some(Act::Sigmoid),
            _ => None,
        };
        match a {
            Some(Act::Gelu { tanh }) => {
                done[i] = true;
                let v = &n.outputs[0];
                // Gelu, Sub(constant), Relu
                let cut_at = |v: &String| cut.outputs.contains(v) || cut.host_in.contains(v);
                if let Some(j) = single_user(v)
                    && !done[j]
                    && g.nodes[j].is("Sub")
                    && g.nodes[j].inputs.len() == 2
                    && !g.nodes[j].outputs.is_empty()
                    && !cut_at(v)
                    && !cut_at(&g.nodes[j].outputs[0])
                    && g.nodes[j].inputs[0] == *v
                    && let Some(above) = g.konst(&g.nodes[j].inputs[1]).and_then(|t| t.scalar_f32())
                    && above.is_finite()
                    && above >= 0.0
                    && let Some(k) = single_user(&g.nodes[j].outputs[0])
                    && !done[k]
                    && g.nodes[k].is("Relu")
                {
                    done[j] = true;
                    done[k] = true;
                    return Ok((Act::GeluAbove { tanh, above }, g.nodes[k].outputs[0].clone()));
                }
                Ok((Act::Gelu { tanh }, v.clone()))
            }
            Some(a) => {
                done[i] = true;
                Ok((a, n.outputs[0].clone()))
            }
            None => Ok((Act::None, v.to_string())),
        }
    };
    // level order (longest path from the input, then file order), as DEEPX's compiler
    // schedules: a downsampling branch runs before the convolutions of the main branch, and the
    // residual addition fuses into the main branch's last convolution [R]
    let mut producer: BTreeMap<&str, usize> = BTreeMap::new();
    let mut level = vec![0usize; g.nodes.len()];
    for (i, n) in g.nodes.iter().enumerate() {
        level[i] = n.inputs.iter().filter_map(|v| producer.get(v.as_str())).map(|&p| level[p] + 1).max().unwrap_or(0);
        for o in &n.outputs {
            producer.insert(o.as_str(), i);
        }
    }
    let mut order: Vec<usize> = (0..g.nodes.len()).collect();
    order.sort_by_key(|&i| (level[i], i));
    for i in order {
        let n = &g.nodes[i];
        if done[i] {
            continue;
        }
        match n.op_type.as_str() {
            "Conv" => {
                let x = n.inputs[0].clone();
                let xs = shape.get(&x).cloned().with_context(|| format!("{}: input {x} is not an image we produce", n.name))?;
                let wt = g.konst(&n.inputs[1]).context("Conv weights must be constant")?;
                let [nout, cg, kh, kw] = wt.shape[..] else { bail!("{}: Conv weights must be rank four", n.name) };
                ensure!(nout > 0, "{}: Conv must produce channels", n.name);
                let wd = wt.to_f32().context("Conv weights must be float")?;
                let group = n.int("group").unwrap_or(1) as usize;
                let c = xs[0];
                let depthwise = group > 1 && group == c && cg == 1 && nout == c;
                // At height one the outer rows of a 3x3 filter only see padding.
                // Embed a 1x3 filter in its centre row and use the ordinary square MAC.
                let temporal = group == 1 && xs[1] == 1 && (kh, kw) == (1, 3);
                if (group != 1 && !depthwise) || (kh != kw && !temporal) {
                    bail!("{}: grouped or non-square convolutions are not lowered yet", n.name);
                }
                ensure!(depthwise || cg == c, "{}: Conv weights must match the {c} input channels", n.name);
                ensure!(
                    n.attrs.get("auto_pad").is_none_or(|a| matches!(a, Attr::Str(s) if s == "NOTSET")),
                    "{}: Conv auto_pad must be NOTSET",
                    n.name
                );
                let k = kw;
                ensure!(
                    ["strides", "pads", "dilations"].iter().all(|&key| !n.attrs.contains_key(key) || n.ints(key).is_some()),
                    "{}: Conv strides, pads and dilations must be integer lists",
                    n.name
                );
                let st = attr_ints(n, "strides").unwrap_or(vec![1, 1]);
                let pads = attr_ints(n, "pads").unwrap_or(vec![0; 4]);
                let dil = attr_ints(n, "dilations").unwrap_or(vec![1, 1]);
                ensure!(
                    st.len() == 2 && st.iter().all(|&s| s > 0) && pads.len() == 4 && dil.len() == 2,
                    "{}: Conv needs two positive strides, four pads and two dilations",
                    n.name
                );
                let valid = if temporal {
                    matches!(st.as_slice(), [1, 1 | 2]) && pads == [0, 1, 0, 1]
                } else {
                    st[0] == st[1] && pads.iter().all(|&p| p == (k / 2) as i64)
                };
                if !valid || dil.iter().any(|&d| d != 1) || k % 2 == 0 {
                    if temporal {
                        bail!("{}: one-row 1x3 Conv needs strides [1,1] or [1,2], pads [0,1,0,1] and no dilation", n.name);
                    }
                    bail!("{}: only odd square kernels with padding k/2, equal strides and no dilation", n.name);
                }
                let s = st[1] as usize;
                let b = match n.inputs.get(2).filter(|v| !v.is_empty()) {
                    Some(bn) => g.konst(bn).and_then(|t| t.to_f32()).context("Conv bias must be constant")?,
                    None => vec![0.0; nout],
                };
                ensure!(b.len() == nout, "{}: Conv bias must have {nout} values", n.name);
                let mut w = vec![0f32; nout * cg * k * k];
                for o in 0..nout {
                    for ch in 0..cg {
                        for y in 0..kh {
                            let row = y + (k - kh) / 2;
                            for xx in 0..k {
                                w[((o * k + row) * k + xx) * cg + ch] = wd[((o * cg + ch) * kh + y) * k + xx];
                            }
                        }
                    }
                }
                let (h, wi) = (xs[1], xs[2]);
                let ho = (h + 2 * (k / 2) - k) / s + 1;
                let wo = (wi + 2 * (k / 2) - k) / s + 1;
                let spec = ConvSpec { c, n: nout, h, w: wi, k, s, depthwise };
                let pre = n.outputs[0].clone();
                let (mut act, mut v) = act_after(&pre, &mut done)?;
                // SiLU pattern: Sigmoid and Mul both reading the conv output
                if act == Act::None {
                    let u = users(&pre);
                    if u.len() == 2 && !g.is_output(&pre) && !at_cut(&pre) && !done[u[0]] && !done[u[1]] {
                        let (a, b2) = (&g.nodes[u[0]], &g.nodes[u[1]]);
                        let (sig, mul, si, mi) = if a.is("Sigmoid") { (a, b2, u[0], u[1]) } else { (b2, a, u[1], u[0]) };
                        if sig.is("Sigmoid")
                            && mul.is("Mul")
                            && single_user(&sig.outputs[0]) == Some(mi)
                            && !at_cut(&sig.outputs[0])
                            && mul.inputs.contains(&sig.outputs[0])
                            && mul.inputs.contains(&pre)
                        {
                            done[si] = true;
                            done[mi] = true;
                            act = Act::Silu;
                            v = mul.outputs[0].clone();
                        }
                    }
                }
                // residual: Add(v, r) with r an image we already have, then an optional Relu
                let mut residual = None;
                if let Some(ai) = single_user(&v)
                    && g.nodes[ai].is("Add")
                    && !done[ai]
                    && act == Act::None
                    && !cut.outputs.contains(&v)
                    && !cut.host_in.contains(&v)
                {
                    let add = &g.nodes[ai];
                    let other = if add.inputs[0] == v { &add.inputs[1] } else { &add.inputs[0] };
                    if shape.get(other) == Some(&vec![nout, ho, wo]) {
                        done[ai] = true;
                        residual = Some(other.clone());
                        let (a2, v2) = act_after(&add.outputs[0], &mut done)?;
                        if !matches!(a2, Act::None | Act::Relu | Act::Relu6) {
                            bail!("{}: only ReLU or ReLU6 after a residual addition", add.name);
                        }
                        act = a2;
                        v = v2;
                    }
                }
                // SiLU (or another table) and then an addition: the residual adds after the
                // table (word 13 0x4000), as DEEPX's compiler fuses it [R]
                let mut post_add = false;
                if residual.is_none()
                    && act.table()
                    && let Some(ai) = single_user(&v)
                    && g.nodes[ai].is("Add")
                    && !done[ai]
                    && !cut.outputs.contains(&v)
                    && !cut.host_in.contains(&v)
                {
                    let add = &g.nodes[ai];
                    let other = if add.inputs[0] == v { &add.inputs[1] } else { &add.inputs[0] };
                    if shape.get(other) == Some(&vec![nout, ho, wo]) && single_user(&add.outputs[0]).is_none_or(|u| !g.nodes[u].is("Relu"))
                    {
                        done[ai] = true;
                        residual = Some(other.clone());
                        post_add = true;
                        v = add.outputs[0].clone();
                    }
                }
                shape.insert(v.clone(), vec![nout, ho, wo]);
                // a convolution whose result only a Split reads: one convolution per part, each
                // its own image (as DEEPX's compiler lowers C2f / C3k2 blocks) [R]
                if residual.is_none()
                    && let Some(si) = single_user(&v)
                    && g.nodes[si].is("Split")
                    && !done[si]
                    && !at_cut(&v)
                    && g.nodes[si].int("axis").unwrap_or(0) == 1
                {
                    let sn = &g.nodes[si];
                    let sizes: Vec<usize> = match sn.inputs.get(1).filter(|x| !x.is_empty()) {
                        Some(sv) => g
                            .konst(sv)
                            .and_then(|t| t.to_i64())
                            .context("Split sizes must be constant")?
                            .iter()
                            .map(|&x| x as usize)
                            .collect(),
                        None => match sn.ints("split") {
                            Some(x) => x.iter().map(|&x| x as usize).collect(),
                            None => vec![nout / sn.outputs.len().max(1); sn.outputs.len()],
                        },
                    };
                    if sizes.iter().all(|&s| s > 0 && s <= nout) && sizes.iter().sum::<usize>() == nout && sizes.len() == sn.outputs.len() {
                        // A 1x1 convolution is linear in its input channels. If one concat
                        // input is ready before a Resize, compute that input's contribution
                        // first, then add its requantized image before the activation.
                        let needs_passes = sizes.iter().all(|&n| {
                            dxcc_target::m1a_conv::conv_steps(ConvSpec { n, ..spec }, false, true).is_ok_and(|steps| steps.len() > 1)
                        });
                        let split_input = if needs_passes
                            && k == 1
                            && s == 1
                            && !depthwise
                            && g.users(&x) == vec![i]
                            && !g.is_output(&x)
                            && !cut.outputs.contains(&x)
                            && !cut.host_in.contains(&x)
                            && !cut.outputs.contains(&pre)
                            && !cut.host_in.contains(&pre)
                            && !cut.outputs.contains(&v)
                            && !cut.host_in.contains(&v)
                            && sn.outputs.iter().all(|o| !g.is_output(o) && !cut.outputs.contains(o) && !cut.host_in.contains(o))
                        {
                            out.iter().enumerate().find_map(|(ci, l)| {
                                let Layer::Concat { parts, out: name } = l else { return None };
                                if name != &x || parts.len() != 2 {
                                    return None;
                                }
                                (0..2).find_map(|up| {
                                    let ri = out.iter().position(|l| matches!(l, Layer::Resize { out, .. } if out == &parts[up]))?;
                                    if ri >= ci {
                                        return None;
                                    }
                                    let early = &parts[1 - up];
                                    let available = early == &input.name
                                        || out[..ri].iter().any(|l| match l {
                                            Layer::Conv(c) => c.out == *early || c.gap.as_ref() == Some(early),
                                            Layer::Pool { out, .. } | Layer::Concat { out, .. } | Layer::Resize { out, .. } => out == early,
                                            Layer::Split { outs, .. } => outs.iter().any(|(o, _, _)| o == early),
                                            Layer::External { name, .. } => name == early,
                                            Layer::Constant { .. } => false,
                                        });
                                    let early_c = shape.get(early)?[0];
                                    let up_c = shape.get(&parts[up])?[0];
                                    (available && early_c > 0 && up_c > 0 && early_c + up_c == c)
                                        .then(|| (ci, ri, up, parts.clone(), early_c, up_c))
                                })
                            })
                        } else {
                            None
                        };
                        if let Some((ci, ri, up, parts, early_c, up_c)) = split_input {
                            let mut first = Vec::new();
                            let mut second = Vec::new();
                            let (early_at, up_at) = if up == 0 { (up_c, 0) } else { (0, early_c) };
                            let mut a = 0;
                            for (o, &cnt) in sn.outputs.iter().zip(&sizes) {
                                shape.insert(o.clone(), vec![cnt, ho, wo]);
                                let temp = format!("{o}__dxcc_partial");
                                if g.shape_of(&temp).is_some() || g.producer(&temp).is_some() || g.konst(&temp).is_some() {
                                    bail!("synthetic value name {temp} is already in use");
                                }
                                let slice = |at: usize, len: usize| -> Vec<f32> {
                                    (a..a + cnt).flat_map(|j| w[j * c + at..j * c + at + len].iter().copied()).collect()
                                };
                                first.push(Layer::Conv(ConvNode {
                                    x: parts[1 - up].clone(),
                                    pre: temp.clone(),
                                    out: temp.clone(),
                                    spec: ConvSpec { c: early_c, n: cnt, ..spec },
                                    w: slice(early_at, early_c),
                                    b: b[a..a + cnt].to_vec(),
                                    act: Act::None,
                                    residual: None,
                                    gap: None,
                                    identity: false,
                                    post_add: false,
                                    partial: true,
                                }));
                                second.push(Layer::Conv(ConvNode {
                                    x: parts[up].clone(),
                                    pre: pre.clone(),
                                    out: o.clone(),
                                    spec: ConvSpec { c: up_c, n: cnt, ..spec },
                                    w: slice(up_at, up_c),
                                    b: vec![0.0; cnt],
                                    act,
                                    residual: Some(temp),
                                    gap: None,
                                    identity: false,
                                    post_add: false,
                                    partial: false,
                                }));
                                a += cnt;
                            }
                            done[si] = true;
                            out.remove(ci);
                            out.splice(ri..ri, first);
                            out.extend(second);
                            continue;
                        }
                        done[si] = true;
                        let kk = w.len() / nout;
                        let mut a = 0;
                        for (o, &cnt) in sn.outputs.iter().zip(&sizes) {
                            shape.insert(o.clone(), vec![cnt, ho, wo]);
                            out.push(Layer::Conv(ConvNode {
                                x: x.clone(),
                                pre: pre.clone(),
                                out: o.clone(),
                                spec: ConvSpec { n: cnt, ..spec },
                                w: w[a * kk..(a + cnt) * kk].to_vec(),
                                b: b[a..a + cnt].to_vec(),
                                act,
                                residual: None,
                                gap: None,
                                identity: false,
                                post_add: false,
                                partial: false,
                            }));
                            a += cnt;
                        }
                        continue;
                    }
                }
                // a global average pool fuses into the convolution before it
                let mut gap = None;
                if let Some(gi) = single_user(&v)
                    && g.nodes[gi].is("GlobalAveragePool")
                    && !done[gi]
                    && !at_cut(&v)
                {
                    done[gi] = true;
                    let go = g.nodes[gi].outputs[0].clone();
                    shape.insert(go.clone(), vec![nout, 1, 1]);
                    gap = Some(go);
                }
                out.push(Layer::Conv(ConvNode {
                    x,
                    pre,
                    out: v,
                    spec,
                    w,
                    b,
                    act,
                    residual,
                    gap,
                    identity: false,
                    post_add,
                    partial: false,
                }));
            }
            "Gemm" => {
                // a fully connected layer on a one-pixel image: a 1x1 convolution
                let x = n.inputs[0].clone();
                let xs = shape.get(&x).cloned().with_context(|| format!("{}: input {x} is not an image we produce", n.name))?;
                if xs[1] != 1 || xs[2] != 1 || n.float("alpha").unwrap_or(1.0) != 1.0 || n.float("beta").unwrap_or(1.0) != 1.0 {
                    bail!("{}: only Gemm on one pixel with alpha = beta = 1", n.name);
                }
                if n.int("transA").unwrap_or(0) != 0 {
                    bail!("{}: Gemm with transA", n.name);
                }
                let bt = g.konst(&n.inputs[1]).context("Gemm weights must be constant")?;
                let bd = bt.to_f32().context("Gemm weights must be float")?;
                let c = xs[0];
                ensure!(bt.shape.len() == 2 && bt.shape.iter().all(|&d| d > 0), "{}: Gemm weights must be a non-empty matrix", n.name);
                let trans_b = n.int("transB").unwrap_or(0) != 0;
                let nout = if trans_b { bt.shape[0] } else { bt.shape[1] };
                if bd.len() != nout * c {
                    bail!("{}: Gemm weights of shape {:?} on {c} inputs", n.name, bt.shape);
                }
                let w: Vec<f32> = (0..nout * c).map(|i| if trans_b { bd[i] } else { bd[(i % c) * nout + i / c] }).collect();
                let b = match n.inputs.get(2).filter(|v| !v.is_empty()) {
                    Some(bn) => g.konst(bn).and_then(|t| t.to_f32()).context("Gemm bias must be constant")?,
                    None => vec![0.0; nout],
                };
                if b.len() != nout {
                    bail!("{}: Gemm bias of {} values for {nout} outputs", n.name, b.len());
                }
                let pre = n.outputs[0].clone();
                let (act, v) = act_after(&pre, &mut done)?;
                let spec = ConvSpec { c, n: nout, h: 1, w: 1, k: 1, s: 1, depthwise: false };
                shape.insert(v.clone(), vec![nout, 1, 1]);
                out.push(Layer::Conv(ConvNode {
                    x,
                    pre,
                    out: v,
                    spec,
                    w,
                    b,
                    act,
                    residual: None,
                    gap: None,
                    identity: false,
                    post_add: false,
                    partial: false,
                }));
            }
            "MaxPool" | "AveragePool" => {
                let x = n.inputs[0].clone();
                let xs = shape.get(&x).cloned().with_context(|| format!("{}: input {x} is not an image we produce", n.name))?;
                let ks = attr_ints(n, "kernel_shape").context("kernel_shape")?;
                let st = attr_ints(n, "strides").unwrap_or(vec![1, 1]);
                let pads = attr_ints(n, "pads").unwrap_or(vec![0; 4]);
                ensure!(
                    ks.len() == 2
                        && st.len() == 2
                        && pads.len() == 4
                        && ks.iter().chain(&st).all(|&v| v > 0)
                        && pads.iter().all(|&p| p >= 0),
                    "{}: pooling needs two positive kernel sizes and strides and four pads",
                    n.name
                );
                if ks[0] != ks[1] || st[0] != st[1] || pads.iter().any(|&p| p != pads[0]) || n.int("ceil_mode").unwrap_or(0) != 0 {
                    bail!("{}: only square pooling with equal strides and padding", n.name);
                }
                let (k, s, p) = (ks[0] as usize, st[0] as usize, pads[0] as usize);
                let kind = if n.is("MaxPool") { PoolKind::Max } else { PoolKind::Avg };
                if kind == PoolKind::Avg && p > 0 && n.int("count_include_pad").unwrap_or(0) == 0 {
                    bail!("{}: AveragePool with padding that excludes the pad (the device divides by k*k)", n.name);
                }
                ensure!(xs[1] + 2 * p >= k && xs[2] + 2 * p >= k, "{}: the pooling kernel is larger than the padded image", n.name);
                let ho = (xs[1] + 2 * p - k) / s + 1;
                let wo = (xs[2] + 2 * p - k) / s + 1;
                let o = n.outputs[0].clone();
                shape.insert(o.clone(), vec![xs[0], ho, wo]);
                out.push(Layer::Pool { x, out: o, kind, k, s, p });
            }
            "Identity" | "Flatten" => {
                let x = &n.inputs[0];
                if n.is("Flatten") && shape.get(x).is_some_and(|s| s[1] != 1 || s[2] != 1) {
                    bail!("{}: Flatten of an image of more than one pixel", n.name);
                }
                let xs = shape.get(x).cloned().context("Identity of an unknown value")?;
                shape.insert(n.outputs[0].clone(), xs);
                // alias: rename the producer's output
                for l in out.iter_mut() {
                    match l {
                        Layer::Conv(c) if c.gap.as_ref() == Some(x) => c.gap = Some(n.outputs[0].clone()),
                        Layer::Conv(c) if &c.out == x => c.out = n.outputs[0].clone(),
                        Layer::Pool { out: o, .. } if o == x => *o = n.outputs[0].clone(),
                        _ => {}
                    }
                }
            }
            "Split" => {
                let x = n.inputs[0].clone();
                let xs = shape.get(&x).cloned().with_context(|| format!("{}: input {x} is not an image we produce", n.name))?;
                if n.int("axis").unwrap_or(0) != 1 {
                    bail!("{}: Split along an axis other than the channels", n.name);
                }
                let sizes: Vec<usize> = match n.inputs.get(1).filter(|v| !v.is_empty()) {
                    Some(sv) => {
                        g.konst(sv).and_then(|t| t.to_i64()).context("Split sizes must be constant")?.iter().map(|&v| v as usize).collect()
                    }
                    None => match n.ints("split") {
                        Some(v) => v.iter().map(|&v| v as usize).collect(),
                        None => vec![xs[0] / n.outputs.len().max(1); n.outputs.len()],
                    },
                };
                // a negative size read as usize is far above the channel count
                if sizes.is_empty()
                    || sizes.iter().any(|&s| s == 0 || s > xs[0])
                    || sizes.iter().sum::<usize>() != xs[0]
                    || sizes.len() != n.outputs.len()
                {
                    bail!("{}: Split sizes {sizes:?} of {} channels", n.name, xs[0]);
                }
                let mut outs = Vec::new();
                let mut a = 0;
                for (o, &c) in n.outputs.iter().zip(&sizes) {
                    shape.insert(o.clone(), vec![c, xs[1], xs[2]]);
                    outs.push((o.clone(), a, c));
                    a += c;
                }
                out.push(Layer::Split { x, outs });
            }
            "Concat" => {
                let parts = n.inputs.clone();
                ensure!(!parts.is_empty(), "{}: Concat requires inputs", n.name);
                let ps: Vec<Vec<usize>> = parts
                    .iter()
                    .map(|v| shape.get(v).cloned().with_context(|| format!("{}: input {v} is not an image we produce", n.name)))
                    .collect::<Result<_>>()?;
                let axis = n.int("axis").unwrap_or(0);
                if axis != 1 || ps.iter().any(|p| p[1..] != ps[0][1..]) {
                    bail!("{}: Concat along an axis other than the channels", n.name);
                }
                let o = n.outputs[0].clone();
                shape.insert(o.clone(), vec![ps.iter().map(|p| p[0]).sum(), ps[0][1], ps[0][2]]);
                out.push(Layer::Concat { parts, out: o });
            }
            "Resize" | "Upsample" => {
                let x = n.inputs[0].clone();
                let xs = shape.get(&x).cloned().with_context(|| format!("{}: input {x} is not an image we produce", n.name))?;
                let scales = n
                    .inputs
                    .iter()
                    .skip(1)
                    .filter(|v| !v.is_empty())
                    .find_map(|v| g.konst(v).and_then(|t| t.to_f32()).filter(|t| t.len() == 4));
                let mode = n.attrs.get("mode").map(|a| format!("{a:?}")).unwrap_or_default();
                if scales.as_deref() != Some(&[1.0, 1.0, 2.0, 2.0][..]) || !mode.contains("nearest") {
                    bail!("{}: only nearest upsampling by 2 is lowered", n.name);
                }
                let o = n.outputs[0].clone();
                shape.insert(o.clone(), vec![xs[0], 2 * xs[1], 2 * xs[2]]);
                out.push(Layer::Resize { x, out: o });
            }
            "Add" => {
                // Add uses an identity 1x1 convolution with the other operand as its residual.
                let [a, b] = n.inputs.as_slice() else { bail!("{}: Add requires two operands", n.name) };
                let (a, b, constant) = match (g.konst(a), g.konst(b)) {
                    (None, None) => (a, b, None),
                    (None, Some(t)) => (a, b, Some(t)),
                    (Some(t), None) => (b, a, Some(t)),
                    (Some(_), Some(_)) => bail!("{}: Add requires an image", n.name),
                };
                let sa = shape.get(a).cloned().with_context(|| format!("{}: Add input {a} is not an image we produce", n.name))?;
                if let Some(t) = constant {
                    let [c, h, w] = sa[..] else { unreachable!("image shape is CHW") };
                    let Data::F32(values) = &t.data else {
                        bail!("{}: Add initializer {b} must be float32", n.name);
                    };
                    if t.shape != [1, c, h, w] || values.len() != c * h * w {
                        bail!("{}: Add initializer {b} must have the full image shape [1, {c}, {h}, {w}]", n.name);
                    }
                    if !out.iter().any(|l| matches!(l, Layer::Constant { name, .. } if name == b)) {
                        if values.iter().any(|v| !v.is_finite()) {
                            bail!("{}: Add initializer {b} contains a non-finite value", n.name);
                        }
                        // The residual multiplier then needs no zero-point correction.
                        let step = (values.iter().fold(0.0f32, |m, x| m.max(x.abs())) / 127.0).max(f32::MIN_POSITIVE);
                        let pixels = h * w;
                        let mut codes = vec![0i8; c.next_multiple_of(LANES) * pixels];
                        for ch in 0..c {
                            for px in 0..pixels {
                                let at = (ch / LANES * pixels + px) * LANES + ch % LANES;
                                codes[at] = (values[ch * pixels + px] / step).round_ties_even().clamp(-127.0, 127.0) as i8;
                            }
                        }
                        let image = Image { c, h, w, scale: step, constant: Some(codes), ..Default::default() };
                        out.push(Layer::Constant { name: b.clone(), image });
                    }
                } else if shape.get(b) != Some(&sa) {
                    bail!("{}: Add inputs {a} and {b} must be images of the same shape", n.name);
                }
                let c = sa[0];
                let pre = n.outputs[0].clone();
                let (act, v) = act_after(&pre, &mut done)?;
                if !matches!(act, Act::None | Act::Relu | Act::Relu6) {
                    bail!("{}: only ReLU or ReLU6 after an addition", n.name);
                }
                let mut w = vec![0f32; c * c];
                for o in 0..c {
                    w[o * c + o] = 1.0;
                }
                let spec = ConvSpec { c, n: c, h: sa[1], w: sa[2], k: 1, s: 1, depthwise: false };
                shape.insert(v.clone(), sa.clone());
                out.push(Layer::Conv(ConvNode {
                    x: a.clone(),
                    pre,
                    out: v,
                    spec,
                    w,
                    b: vec![0.0; c],
                    act,
                    residual: Some(b.clone()),
                    gap: None,
                    identity: true,
                    post_add: false,
                    partial: false,
                }));
            }
            other => bail!("{}: {other} is not lowered to the NPU yet", n.name),
        }
    }
    Ok((input.name.clone(), input.shape.clone(), out))
}

/// How the range of each quantized image comes from the calibration samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Calib {
    /// smallest and largest value over every sample
    MinMax,
    /// the given percentile at the top and its complement at the bottom (for example 99.99)
    Percentile(f64),
    /// the range whose INT8 quantization has the least squared error over the samples'
    /// histogram (rounding error inside, clipping error outside)
    Mse,
}

impl Calib {
    /// `minmax`, `pP` (for example `p99.99`) or `mse`.
    pub fn parse(s: &str) -> Result<Calib> {
        Ok(match s {
            "minmax" => Calib::MinMax,
            "mse" => Calib::Mse,
            _ => match s.strip_prefix('p').and_then(|v| v.parse::<f64>().ok()) {
                Some(p) if p > 50.0 && p <= 100.0 => Calib::Percentile(p),
                _ => bail!("--calib-method minmax, mse or pP (50 < P <= 100), not {s}"),
            },
        })
    }
}

const BINS: usize = 2048;

/// Range of one tensor from its histogram over [lo, hi].
fn pick_range(h: &[u64], lo: f32, hi: f32, method: Calib) -> (f32, f32) {
    let total: u64 = h.iter().sum();
    if total == 0 || hi <= lo {
        return (lo, hi);
    }
    let w = (hi - lo) as f64 / BINS as f64;
    let edge = |i: usize| lo as f64 + i as f64 * w;
    match method {
        Calib::MinMax => (lo, hi),
        Calib::Percentile(p) => {
            let cut = ((1.0 - p / 100.0) * total as f64).floor() as u64;
            let (mut a, mut acc) = (0, 0u64);
            while a < BINS && acc + h[a] <= cut {
                acc += h[a];
                a += 1;
            }
            let (mut b, mut acc) = (BINS, 0u64);
            while b > 0 && acc + h[b - 1] <= cut {
                acc += h[b - 1];
                b -= 1;
            }
            let l = if lo >= 0.0 { lo } else { edge(a) as f32 };
            (l.min(0.0).max(lo), (edge(b) as f32).max(l))
        }
        Calib::Mse => {
            // candidate ends on bin edges; a non-negative tensor keeps its bottom
            let centers: Vec<f64> = (0..BINS).map(|i| edge(i) + w / 2.0).collect();
            let err = |l: f64, u: f64| -> f64 {
                let (l, u) = (l.min(0.0), u.max(0.0));
                let s = ((u - l) / 255.0).max(1e-12);
                let mut e = 0.0;
                for (i, &c) in centers.iter().enumerate() {
                    if h[i] == 0 {
                        continue;
                    }
                    let d = if c < l {
                        l - c
                    } else if c > u {
                        c - u
                    } else {
                        c - (((c - l) / s).round() * s + l)
                    };
                    e += h[i] as f64 * d * d;
                }
                e
            };
            let lows: Vec<usize> = if lo >= 0.0 { vec![0] } else { (0..BINS / 2).step_by(8).collect() };
            let mut best = (f64::INFINITY, lo as f64, hi as f64);
            for &a in &lows {
                for b in (BINS / 8..=BINS).rev().step_by(8) {
                    if b <= a {
                        continue;
                    }
                    let (l, u) = (if lo >= 0.0 { lo as f64 } else { edge(a) }, edge(b));
                    let e = err(l, u);
                    if e < best.0 {
                        best = (e, l, u);
                    }
                }
            }
            (best.1 as f32, best.2 as f32)
        }
    }
}

/// Ranges each method gives, for `--ranges-out` (per value name: method -> [lo, hi]).
pub type RangeTable = BTreeMap<String, BTreeMap<String, (f32, f32)>>;

/// Explicit ranges of some values (`--ranges-in`), and where to record every method's ranges.
#[derive(Default)]
pub struct RangeOpts {
    pub fixed: BTreeMap<String, (f32, f32)>,
    pub table: Option<RangeTable>,
}

const TABLE_METHODS: [(&str, Calib); 5] = [
    ("minmax", Calib::MinMax),
    ("p99.999", Calib::Percentile(99.999)),
    ("p99.99", Calib::Percentile(99.99)),
    ("p99.9", Calib::Percentile(99.9)),
    ("mse", Calib::Mse),
];

/// The range of every captured value over the calibration samples (`exact` names keep their
/// min / max, such as the inputs of activation tables; `opts.fixed` names keep their given range).
fn ranges(
    model: &Path,
    input_shapes: &[Vec<usize>],
    names: &[String],
    samples: &[Vec<Vec<f32>>],
    method: Calib,
    exact: &[String],
    opts: &mut RangeOpts,
) -> Result<BTreeMap<String, (f32, f32)>> {
    use rayon::prelude::*;
    let todo: Vec<String> =
        if opts.table.is_some() { names.to_vec() } else { names.iter().filter(|n| !opts.fixed.contains_key(*n)).cloned().collect() };
    let mut out: BTreeMap<String, (f32, f32)> = names.iter().filter_map(|n| opts.fixed.get(n).map(|r| (n.clone(), *r))).collect();
    if todo.is_empty() {
        return Ok(out);
    }
    let fm = FloatModel::load_multi(model, input_shapes, &todo)?;
    let outs = fm.output_names().to_vec();
    let mm: Vec<(f32, f32)> = samples
        .par_iter()
        .map(|s| -> Result<Vec<(f32, f32)>> {
            Ok(fm
                .run_multi(&s.iter().map(Vec::as_slice).collect::<Vec<_>>())?
                .iter()
                .map(|v| v.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |a, &x| (a.0.min(x), a.1.max(x))))
                .collect())
        })
        .try_reduce(
            || vec![(f32::INFINITY, f32::NEG_INFINITY); outs.len()],
            |a, b| Ok(a.iter().zip(&b).map(|(x, y)| (x.0.min(y.0), x.1.max(y.1))).collect()),
        )?;
    let skip = fm.output_names().len() - todo.len();
    if method == Calib::MinMax && opts.table.is_none() {
        for (n, r) in outs.into_iter().zip(mm).skip(skip) {
            out.entry(n).or_insert(r);
        }
        return Ok(out);
    }
    let hist: Vec<Vec<u64>> = samples
        .par_iter()
        .map(|s| -> Result<Vec<Vec<u64>>> {
            Ok(fm
                .run_multi(&s.iter().map(Vec::as_slice).collect::<Vec<_>>())?
                .iter()
                .zip(&mm)
                .map(|(v, &(lo, hi))| {
                    let mut h = vec![0u64; BINS];
                    let k = BINS as f32 / (hi - lo).max(f32::MIN_POSITIVE);
                    for &x in v {
                        h[(((x - lo) * k) as usize).min(BINS - 1)] += 1;
                    }
                    h
                })
                .collect())
        })
        .try_reduce(
            || vec![vec![0u64; BINS]; outs.len()],
            |a, b| Ok(a.into_iter().zip(b).map(|(x, y)| x.iter().zip(&y).map(|(p, q)| p + q).collect()).collect()),
        )?;
    for ((n, (lo, hi)), h) in outs.into_iter().zip(mm).zip(hist).skip(skip) {
        if let Some(t) = opts.table.as_mut() {
            let e = t.entry(n.clone()).or_default();
            for (k, m) in TABLE_METHODS {
                e.insert(k.to_string(), if exact.contains(&n) { (lo, hi) } else { pick_range(&h, lo, hi, m) });
            }
        }
        let r = if exact.contains(&n) { (lo, hi) } else { pick_range(&h, lo, hi, method) };
        out.entry(n).or_insert(r);
    }
    Ok(out)
}

/// Evaluate a synthetic 1x1 partial in NCHW order, including its share of the bias.
fn partial_values(c: &ConvNode, x: &[f32]) -> Result<Vec<f32>> {
    let pixels = c.spec.h * c.spec.w;
    if x.len() != c.spec.c * pixels || c.w.len() != c.spec.n * c.spec.c || c.b.len() != c.spec.n {
        bail!("{}: invalid partial-convolution dimensions", c.out);
    }
    let mut y = vec![0.0; c.spec.n * pixels];
    for (o, row) in y.chunks_mut(pixels).enumerate() {
        row.fill(c.b[o]);
        for (ch, &weight) in c.w[o * c.spec.c..(o + 1) * c.spec.c].iter().enumerate() {
            for (v, &xi) in row.iter_mut().zip(&x[ch * pixels..(ch + 1) * pixels]) {
                *v += weight * xi;
            }
        }
    }
    Ok(y)
}

/// Calibrate partial sums that do not exist as values of the original ONNX model.
fn partial_ranges(
    model: &Path,
    inputs: &[dxcc_ir::Value],
    samples: &[Vec<Vec<f32>>],
    partials: &[&ConvNode],
    method: Calib,
    opts: &mut RangeOpts,
) -> Result<BTreeMap<String, (f32, f32)>> {
    use rayon::prelude::*;
    let todo: Vec<_> = partials.iter().copied().filter(|c| opts.table.is_some() || !opts.fixed.contains_key(&c.out)).collect();
    let mut result: BTreeMap<_, _> = partials.iter().filter_map(|c| opts.fixed.get(&c.out).map(|&r| (c.out.clone(), r))).collect();
    if todo.is_empty() {
        return Ok(result);
    }
    let mut captures: Vec<_> = todo.iter().filter(|c| !inputs.iter().any(|v| v.name == c.x)).map(|c| c.x.clone()).collect();
    captures.sort();
    captures.dedup();
    let fm = if captures.is_empty() {
        None
    } else {
        Some(FloatModel::load_multi(model, &inputs.iter().map(|v| v.shape.clone()).collect::<Vec<_>>(), &captures)?)
    };
    let values: Vec<Vec<Vec<f32>>> = samples
        .par_iter()
        .map(|sample| -> Result<_> {
            let captured = fm.as_ref().map(|m| m.run_multi(&sample.iter().map(Vec::as_slice).collect::<Vec<_>>())).transpose()?;
            let base = captured.as_ref().map_or(0, |v| v.len() - captures.len());
            todo.iter()
                .map(|c| {
                    let x = match inputs.iter().position(|v| v.name == c.x) {
                        Some(i) => &sample[i],
                        None => &captured.as_ref().unwrap()[base + captures.binary_search(&c.x).unwrap()],
                    };
                    partial_values(c, x)
                })
                .collect()
        })
        .collect::<Result<_>>()?;
    for (i, c) in todo.iter().enumerate() {
        let (lo, hi) = values.iter().flat_map(|s| &s[i]).try_fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &x| {
            if !x.is_finite() {
                bail!("{}: non-finite partial sum", c.out);
            }
            Ok((lo.min(x), hi.max(x)))
        })?;
        let mut hist = vec![0u64; BINS];
        if method != Calib::MinMax || opts.table.is_some() {
            let k = BINS as f32 / (hi - lo).max(f32::MIN_POSITIVE);
            for &x in values.iter().flat_map(|s| &s[i]) {
                hist[(((x - lo) * k) as usize).min(BINS - 1)] += 1;
            }
        }
        if let Some(t) = opts.table.as_mut() {
            let e = t.entry(c.out.clone()).or_default();
            for (name, m) in TABLE_METHODS {
                e.insert(name.to_string(), pick_range(&hist, lo, hi, m));
            }
        }
        result.entry(c.out.clone()).or_insert_with(|| pick_range(&hist, lo, hi, method));
    }
    Ok(result)
}

/// Step and zero point of a range, as the reference compiles compute them (FORMAT.md section 5).
fn qparams(lo: f32, hi: f32) -> (f32, f32) {
    let (lo, hi) = (lo.min(0.0), hi.max(0.0));
    let hi = if hi > lo { hi } else { lo + 1e-6 };
    let s = (hi - lo) / 255.0 + EPS;
    let zp = (-128.0f64 - lo as f64 / s as f64) as f32;
    (s, zp)
}

pub(crate) fn gelu_table(lo: f32, hi: f32, output: &dxcc_quant::numerics::InputQuant) -> Pwl {
    fit_table(|x| Act::Gelu { tanh: false }.f(x), lo as f64, hi as f64, output.scale as f64, output.zero_point)
}

/// A 16-segment table of f over [lo, hi] (minimax lines, breakpoints where the error is equal),
/// mapped to output codes: y = f(x) / s_out + zp_out.
pub fn fit_table(f: impl Fn(f64) -> f64, lo: f64, hi: f64, s_out: f64, zp_out: f64) -> Pwl {
    // a calibration that saw one value, or bounds given in reverse, still needs a table
    let (lo, hi) = (lo.min(hi), lo.max(hi));
    let hi = if hi - lo < 1e-6 { lo + 1e-3 } else { hi };
    let line = |a: f64, b: f64| -> (f64, f64, f64) {
        // minimax line on [a, b] by the chord shifted half the largest deviation
        let n = 64;
        let (fa, fb) = (f(a), f(b));
        let m = if b > a { (fb - fa) / (b - a) } else { 0.0 };
        let (mut dmin, mut dmax) = (0.0f64, 0.0f64);
        for i in 0..=n {
            let x = a + (b - a) * i as f64 / n as f64;
            let d = f(x) - (fa + m * (x - a));
            dmin = dmin.min(d);
            dmax = dmax.max(d);
        }
        let c = fa - m * a + (dmin + dmax) / 2.0;
        (m, c, (dmax - dmin) / 2.0)
    };
    let greedy = |eps: f64| -> (Vec<f64>, Vec<(f64, f64)>) {
        let (mut ends, mut lines) = (vec![lo], Vec::new());
        let mut a = lo;
        while a < hi && lines.len() <= 16 {
            let (mut l, mut h) = (a, hi);
            if line(a, hi).2 <= eps {
                l = hi;
            } else {
                for _ in 0..40 {
                    let mid = (l + h) / 2.0;
                    if line(a, mid).2 <= eps { l = mid } else { h = mid }
                }
            }
            if l <= a {
                l = (a + (hi - lo) * 1e-6).min(hi);
            }
            let (m, c, _) = line(a, l);
            lines.push((m, c));
            ends.push(l);
            a = l;
        }
        (ends, lines)
    };
    let (mut elo, mut ehi) = (1e-7 * (hi - lo).max(1e-6), (hi - lo).max(1e-6) * 10.0);
    // a steep function needs a larger deviation than its range suggests to fit 16 lines
    while greedy(ehi).1.len() > 16 && ehi < f64::MAX / 10.0 {
        ehi *= 10.0;
    }
    for _ in 0..40 {
        let mid = (elo * ehi).sqrt();
        if greedy(mid).1.len() <= 16 { ehi = mid } else { elo = mid }
    }
    let (mut ends, mut lines) = greedy(ehi);
    while lines.len() < 16 {
        let i = (0..lines.len()).max_by(|&a, &b| (ends[a + 1] - ends[a]).total_cmp(&(ends[b + 1] - ends[b]))).unwrap();
        let mid = (ends[i] + ends[i + 1]) / 2.0;
        let (l1, l2) = (line(ends[i], mid), line(mid, ends[i + 1]));
        ends.insert(i + 1, mid);
        lines.splice(i..i + 1, [(l1.0, l1.1), (l2.0, l2.1)]);
    }
    // 16 lines over 17 ends: the 15 inner ends are the breakpoints
    let mut breaks = [0f32; 15];
    for (i, b) in breaks.iter_mut().enumerate() {
        *b = t15(ends[i + 1] as f32);
    }
    let mut slope = [0f32; 16];
    let mut icpt = [0f32; 16];
    for (i, (m, c)) in lines.iter().enumerate() {
        slope[i] = t15((m / s_out) as f32);
        icpt[i] = t15((c / s_out + zp_out) as f32);
    }
    Pwl { breaks, slope, icpt }
}

pub struct Compiled {
    pub graph: CnnGraph,
    pub input_name: String,
    pub input_shape: Vec<usize>,
    pub output_shape: Vec<usize>,
    pub output_name: String,
    /// With a cut: the NPU graphs in order and how their tensors map to the model's values.
    pub parts: Vec<Part>,
}

/// One NPU graph of a cut network.
pub struct Part {
    pub graph: CnnGraph,
    /// Where the model's values are in this graph: (value, image, lane of each channel).
    pub values: Vec<(String, usize, Vec<usize>)>,
    /// For a byte input: each imported image and where it comes from (an image of the previous
    /// graph, or a value the host computes).
    pub imports: Vec<(usize, Import)>,
}

#[derive(Clone, Debug)]
pub enum Import {
    Image(usize),
    Host(String),
}

/// Pack the float inputs of a standalone multi-input model into its byte-input region.
pub fn pack_multi_input(part: &Part, input_names: &[String], sample: &[Vec<f32>]) -> Result<Vec<f32>> {
    if !part.graph.bytes_in || input_names.len() != sample.len() {
        bail!("expected a byte-input graph and one tensor per input name");
    }
    let g = &part.graph;
    let mut bytes = vec![128.0; g.images[0].w * LANES];
    for (img, import) in &part.imports {
        let Import::Host(name) = import else { bail!("multi-input graph has a non-host import") };
        let index = input_names.iter().position(|n| n == name).with_context(|| format!("missing input {name}"))?;
        let im = &g.images[*img];
        let x = &sample[index];
        if x.len() != im.c * im.pixels() {
            bail!("{name}: input has {} values, expected {}", x.len(), im.c * im.pixels());
        }
        let mut current = *img;
        let mut offset = 0usize;
        while let Some((parent, units)) = g.images[current].parent {
            offset += units as usize * LANES;
            current = parent;
        }
        if current != 0 {
            bail!("{name}: input image is not part of the byte region");
        }
        for ch in 0..im.c {
            for p in 0..im.pixels() {
                let pos = offset + (ch / LANES * im.pixels() + p) * LANES + ch % LANES;
                let q = (x[ch * im.pixels() + p] / im.scale + im.zp).round_ties_even().clamp(-128.0, 127.0);
                *bytes.get_mut(pos).context("input image exceeds byte region")? = q + 128.0;
            }
        }
    }
    Ok(bytes)
}

/// Lower an ONNX CNN with calibration samples (NCHW FP32, one per entry).
/// Normalization of an RGB image input: the model reads `(u / 255 - mean) / std` per channel for
/// the image's bytes u.
#[derive(Clone, Copy, Debug)]
pub struct Rgb {
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// Let the device form the first convolution's patches when it qualifies (the host pads each
    /// image row to 64 bytes, `PRE_IM2COL`); else the 64-byte formatter (`PRE_FORMATTER`).
    pub im2col: bool,
}

impl Rgb {
    /// Parse `m0,m1,m2:s0,s1,s2`.
    pub fn parse(s: &str) -> Result<Rgb> {
        let (m, sd) = s.split_once(':').context("--rgb MEAN:STD, three comma-separated values each")?;
        let three = |t: &str| -> Result<[f32; 3]> {
            let v: Vec<f32> = t.split(',').map(|x| x.trim().parse::<f32>()).collect::<Result<_, _>>()?;
            v.try_into().map_err(|_| anyhow::anyhow!("three values expected in {t}"))
        };
        Ok(Rgb { mean: three(m)?, std: three(sd)?, im2col: true })
    }
    /// The image bytes of a normalized NCHW float image, packed [H][W][3], as floats.
    pub fn bytes(&self, x: &[f32], h: usize, w: usize) -> Vec<f32> {
        let mut out = vec![0f32; 3 * h * w];
        for c in 0..3 {
            for p in 0..h * w {
                out[p * 3 + c] = ((x[c * h * w + p] * self.std[c] + self.mean[c]) * 255.0).round().clamp(0.0, 255.0);
            }
        }
        out
    }
}

/// Lower an ONNX CNN with calibration samples (NCHW FP32, one per entry); with `rgb` the graph
/// reads packed uint8 RGB images and its first convolution takes the normalization.
pub fn lower_rgb(model: &Path, samples: &[Vec<f32>], rgb: Option<Rgb>, method: Calib, opts: &mut RangeOpts) -> Result<Compiled> {
    lower_with(model, samples, rgb, method, opts, &Cut::default())
}

pub fn lower(model: &Path, samples: &[Vec<f32>]) -> Result<Compiled> {
    lower_with(model, samples, None, Calib::MinMax, &mut RangeOpts::default(), &Cut::default())
}

/// Where a value's channels are: an image and the lane of each channel.
#[derive(Clone, Debug)]
struct Slot {
    img: usize,
    lanes: Vec<usize>,
}

pub fn lower_with(
    model: &Path,
    samples: &[Vec<f32>],
    rgb: Option<Rgb>,
    method: Calib,
    opts: &mut RangeOpts,
    cut: &Cut,
) -> Result<Compiled> {
    let samples: Vec<_> = samples.iter().map(|s| vec![s.clone()]).collect();
    lower_with_inputs(model, &samples, rgb, method, opts, cut)
}

/// Without a cut the graph writes one output, the last layer's. Refuse a model with several outputs
/// instead of dropping the others.
fn check_outputs(g: &Graph, cut: &Cut) -> Result<()> {
    if cut.is_empty() && g.outputs.len() > 1 {
        let names: Vec<_> = g.outputs.iter().map(|v| v.name.as_str()).collect();
        bail!("the model has {} outputs; name the ones to keep with --outputs {}", names.len(), names.join(","));
    }
    Ok(())
}

/// Lower samples with one NCHW tensor for each ONNX input, in model input order.
pub fn lower_with_inputs(
    model: &Path,
    samples: &[Vec<Vec<f32>>],
    rgb: Option<Rgb>,
    method: Calib,
    opts: &mut RangeOpts,
    cut: &Cut,
) -> Result<Compiled> {
    let g = dxcc_onnx::load(model)?;
    let inputs: Vec<_> = g.inputs.iter().filter(|v| g.konst(&v.name).is_none()).cloned().collect();
    if samples.is_empty()
        || samples
            .iter()
            .any(|s| s.len() != inputs.len() || s.iter().zip(&inputs).any(|(x, v)| x.len() != v.shape.iter().product::<usize>()))
    {
        bail!("calibration samples must supply every ONNX input with the declared shape");
    }
    let multi = inputs.len() > 1;
    if multi && (!cut.is_empty() || rgb.is_some()) {
        bail!("multiple ONNX inputs cannot be combined with graph cuts or RGB input");
    }
    let multi_cut = Cut { outputs: g.outputs.iter().map(|v| v.name.clone()).collect(), ..Cut::default() };
    let cut = if multi { &multi_cut } else { cut };
    check_outputs(&g, cut)?;
    let (input, ishape, ls) = layers(&g, cut)?;
    let mut names: Vec<String> = Vec::new();
    let mut exact: Vec<String> = Vec::new();
    for l in &ls {
        match l {
            Layer::Conv(c) => {
                if !c.partial {
                    names.push(c.out.clone());
                }
                if c.act.table() {
                    names.push(c.pre.clone());
                    exact.push(c.pre.clone());
                }
                names.extend(c.gap.clone());
            }
            Layer::Pool { out, .. } => names.push(out.clone()),
            Layer::External { name, .. } => names.push(name.clone()),
            Layer::Split { .. } | Layer::Concat { .. } | Layer::Resize { .. } | Layer::Constant { .. } => {}
        }
    }
    names.sort();
    names.dedup();
    let mut r = ranges(model, &inputs.iter().map(|v| v.shape.clone()).collect::<Vec<_>>(), &names, samples, method, &exact, opts)?;
    let partials: Vec<_> = ls
        .iter()
        .filter_map(|l| match l {
            Layer::Conv(c) if c.partial => Some(c),
            _ => None,
        })
        .collect();
    r.extend(partial_ranges(model, &inputs, samples, &partials, method, opts)?);
    let mut lo_in = f32::INFINITY;
    let mut hi_in = f32::NEG_INFINITY;
    for s in samples {
        for &v in &s[0] {
            lo_in = lo_in.min(v);
            hi_in = hi_in.max(v);
        }
    }
    let mut iq = dxcc_quant::numerics::InputQuant::from_range(lo_in, hi_in)?;
    let mut images =
        vec![Image { c: ishape[1], h: ishape[2], w: ishape[3], scale: iq.scale, zp: iq.zero_point as f32, ..Default::default() }];
    // an RGB input: codes are the bytes minus 128 (scale 1), padded with the code of the mean
    // color (exact zero padding when the means are equal)
    let rgb_pad = rgb.map(|r| ((r.mean.iter().sum::<f32>() / 3.0 * 255.0).round() - 128.0).clamp(-128.0, 127.0));
    if let Some(p) = rgb_pad {
        if ishape[1] != 3 {
            bail!("--rgb needs a 3-channel input, not {}", ishape[1]);
        }
        (iq.inv, iq.off) = (1.0, -128.0);
        images[0].scale = 1.0;
        images[0].zp = p;
    }
    // the quantization (scale, zero point) of every lane of every image
    let mut lq: Vec<Vec<(f32, f32)>> = vec![vec![(images[0].scale, images[0].zp); ishape[1]]];
    let mut slot: BTreeMap<String, Slot> = BTreeMap::new();
    slot.insert(input.clone(), Slot { img: 0, lanes: (0..ishape[1]).collect() });
    let get = |slot: &BTreeMap<String, Slot>, v: &str| slot.get(v).cloned().with_context(|| format!("{v} is not an image"));
    let mut ops = Vec::new();
    let mut partial_images = Vec::new();
    let mut externals = if multi { vec![(0, input.clone())] } else { Vec::new() };
    let n_layers = ls.len();
    for (li, l) in ls.into_iter().enumerate() {
        match l {
            Layer::Conv(c) => {
                let last = if cut.outputs.is_empty() { li + 1 == n_layers } else { cut.outputs.contains(&c.out) };
                // an identity addition reads one image and adds the other: the residual is the
                // one whose channels fill its image from lane 0 with a uniform quantization
                // (its lanes become the output's)
                let (mut xname, mut resname) = (c.x.clone(), c.residual.clone());
                if c.identity {
                    let rs = get(&slot, resname.as_ref().unwrap())?;
                    let uniform_lanes = |s: &Slot| s.lanes.first().is_some_and(|&f| s.lanes.iter().all(|&l| lq[s.img][l] == lq[s.img][f]));
                    let plain =
                        |s: &Slot| s.lanes.iter().enumerate().all(|(i, &l)| i == l) && s.lanes.len() == images[s.img].c && uniform_lanes(s);
                    if !plain(&rs) && plain(&get(&slot, &xname)?) {
                        (xname, resname) = (resname.unwrap(), Some(xname));
                    }
                }
                let xs = get(&slot, &xname)?;
                let xi = xs.img;
                let xin = images[xi].clone();
                ensure!(!xin.fp32, "{}: cannot read FP32 output image {xname} as convolution input", c.out);
                let ConvSpec { n, k, s, depthwise, .. } = c.spec;
                let ho = (c.spec.h + 2 * (k / 2) - k) / s + 1;
                let wo = (c.spec.w + 2 * (k / 2) - k) / s + 1;
                let cin = c.spec.c;
                let taps = k * k;
                let (lo, hi) = *r.get(&c.out).with_context(|| format!("no range for {}", c.out))?;
                let (s_out, zp_out) = qparams(lo, hi);
                let table = c.act.table();
                let real = last || table; // scale and bias left in real units
                // output lanes: the residual's lanes, else the channels (at least 16)
                let rs = resname.as_ref().map(|rn| get(&slot, rn)).transpose()?;
                let (n_l, out_map): (usize, Vec<usize>) = match &rs {
                    Some(rs) => (images[rs.img].c, rs.lanes.clone()),
                    None if !depthwise && !n.is_multiple_of(8) => (n.next_multiple_of(16), (0..n).collect()),
                    None => (n, (0..n).collect()),
                };
                if depthwise && (xs.lanes != (0..cin).collect::<Vec<_>>() || out_map != (0..n).collect::<Vec<_>>() || xin.c != cin) {
                    bail!("{}: a depthwise convolution of part of an image", c.out);
                }
                let res = rs.as_ref().map(|r| r.img);
                let res_q = match &rs {
                    Some(rs) => {
                        ensure!(
                            !images[rs.img].fp32,
                            "{}: cannot read FP32 output image {} as residual",
                            c.out,
                            resname.as_deref().unwrap_or("")
                        );
                        let qres: Vec<(f32, f32)> = rs.lanes.iter().map(|&l| lq[rs.img][l]).collect();
                        if qres.is_empty() || !qres.iter().all(|&q| q == qres[0]) {
                            bail!("{}: residual has lanes with different quantizations", c.out);
                        }
                        Some(qres[0])
                    }
                    None => None,
                };
                let constant = res.is_some_and(|ri| images[ri].constant.is_some());
                let m = res_q.map(|(step, _)| r15(if (last && constant) || (table && !c.post_add) { step } else { step / s_out }));
                ensure!(m.is_none_or(f32::is_finite), "{}: residual multiplier must be finite", c.out);
                // the RGB normalization folds into the convolution that reads the image: with
                // x' = code - pad, x_c = a_c x' + a_c (pad + 128) - mean_c / std_c, a_c = 1 / (255 std_c)
                let mut cw = c.w.clone();
                let mut cb = c.b.clone();
                let kk = c.w.len() / n;
                if let (Some(r), Some(p), 0) = (rgb, rgb_pad, xi) {
                    if depthwise {
                        bail!("a depthwise convolution on the RGB input");
                    }
                    for o in 0..n {
                        for (j, v) in cw[o * kk..(o + 1) * kk].iter_mut().enumerate() {
                            let ch = j % 3;
                            let a = 1.0 / (255.0 * r.std[ch] as f64);
                            cb[o] += (*v as f64 * (a * (p as f64 + 128.0) - r.mean[ch] as f64 / r.std[ch] as f64)) as f32;
                            *v = (*v as f64 * a) as f32;
                        }
                    }
                }
                // weights over the image's lanes ([n_l][taps][lanes], [n_l][taps] depthwise)
                let lanes_in = if depthwise { 1 } else { xin.c };
                let row = taps * lanes_in;
                let mut wl = vec![0f32; n_l * row];
                let mut bl = vec![0f32; n_l];
                for o in 0..n {
                    let ol = out_map[o];
                    bl[ol] = cb[o];
                    for t in 0..taps {
                        if depthwise {
                            wl[ol * row + t] = cw[o * kk + t];
                        } else {
                            for ch in 0..cin {
                                wl[ol * row + t * lanes_in + xs.lanes[ch]] = cw[o * kk + t * cin + ch];
                            }
                        }
                    }
                }
                let qin: Vec<(f32, f32)> = xs.lanes.iter().map(|&l| lq[xi][l]).collect();
                let uniform = qin.iter().all(|q| *q == qin[0]);
                if k > 1 && qin.iter().any(|q| q.1 != qin[0].1) {
                    bail!("{}: a {k}x{k} convolution of an image whose parts have different zero points", c.out);
                }
                let mut q = vec![0i8; n_l * row];
                let mut scale = Vec::with_capacity(n_l);
                let mut bias = Vec::with_capacity(n_l);
                for o in 0..n_l {
                    let (sr, mut br);
                    if uniform {
                        let (xs_, xz) = qin[0];
                        let rw = &wl[o * row..(o + 1) * row];
                        let amax = rw.iter().fold(0f32, |a, v| a.max(v.abs()));
                        let ws = amax / 127.0 + EPS;
                        let mut sq = 0i64;
                        for (j, &v) in rw.iter().enumerate() {
                            let qv = (v / ws).round_ties_even().clamp(-127.0, 127.0) as i8;
                            q[o * row + j] = qv;
                            sq += qv as i64;
                        }
                        sr = ws as f64 * xs_ as f64;
                        br = bl[o] as f64 - sr * xz as f64 * sq as f64;
                    } else {
                        // per-lane steps fold into the weights, per-lane zero points into the bias
                        let lane = |j: usize| if depthwise { o } else { j % lanes_in };
                        let v: Vec<f64> = (0..row).map(|j| wl[o * row + j] as f64 * lq[xi][lane(j)].0 as f64).collect();
                        let amax = v.iter().fold(0f64, |a, x| a.max(x.abs()));
                        let ws = amax / 127.0 + EPS as f64;
                        let mut zsum = 0f64;
                        for (j, &x) in v.iter().enumerate() {
                            let qv = (x / ws).round_ties_even().clamp(-127.0, 127.0) as i8;
                            q[o * row + j] = qv;
                            zsum += qv as f64 * lq[xi][lane(j)].1 as f64;
                        }
                        sr = ws;
                        br = bl[o] as f64 - ws * zsum;
                    }
                    if real {
                        if let (Some((_, rz)), Some(mm), true, false) = (res_q, m, table, c.post_add) {
                            br -= mm as f64 * rz as f64;
                        }
                        scale.push(r15(sr as f32));
                        bias.push(r15(br as f32));
                    } else {
                        let mut bb = br / s_out as f64 + zp_out as f64;
                        if let (Some((_, rz)), Some(mm), false) = (res_q, m, c.post_add) {
                            bb -= mm as f64 * rz as f64;
                        }
                        scale.push(r15((sr / s_out as f64) as f32));
                        bias.push(r15(bb as f32));
                    }
                }
                let act = if real && !table {
                    match c.act {
                        Act::None => ConvAct::None,
                        Act::Relu => ConvAct::Relu { floor: 0.0 },
                        Act::Relu6 => ConvAct::Relu6 { floor: 0.0, ceil: 6.0 },
                        a => bail!("{}: a table activation on an FP32 result is not lowered yet ({a:?})", c.out),
                    }
                } else if last {
                    bail!("{}: a table activation on an FP32 result is not lowered yet", c.out);
                } else {
                    match c.act {
                        Act::None => ConvAct::None,
                        Act::Relu => ConvAct::Relu { floor: zp_out },
                        Act::Relu6 => ConvAct::Relu6 { floor: zp_out, ceil: 6.0 / s_out + zp_out },
                        a => {
                            let (plo, phi) = *r.get(&c.pre).with_context(|| format!("no range for {}", c.pre))?;
                            let mut t = fit_table(|x| a.f(x), plo as f64, phi as f64, s_out as f64, zp_out as f64);
                            if let (true, Some((_, rz)), Some(mm)) = (c.post_add, res_q, m) {
                                // the residual's zero point, as the table's output offset
                                for v in t.icpt.iter_mut() {
                                    *v = t15((*v as f64 - mm as f64 * rz as f64) as f32);
                                }
                            }
                            ConvAct::Table(t)
                        }
                    }
                };
                if last && (res.is_some() && !constant || c.gap.is_some()) {
                    bail!("a residual addition or an average pool in the last layer is not lowered yet");
                }
                let y = images.len();
                let (oh, ow) = if c.gap.is_some() { (1, 1) } else { (ho, wo) };
                let spec = ConvSpec { c: if depthwise { n_l } else { xin.c }, n: n_l, ..c.spec };
                images.push(Image {
                    c: n_l,
                    h: oh,
                    w: ow,
                    scale: s_out,
                    zp: zp_out,
                    fp32: last && !cut.outputs.is_empty(),
                    ..Default::default()
                });
                lq.push(vec![(s_out, zp_out); n_l]);
                slot.insert(c.out.clone(), Slot { img: y, lanes: out_map });
                if c.partial {
                    partial_images.push(y);
                }
                let gap = c.gap.is_some();
                ops.push(Op::Conv(Box::new(Conv {
                    x: xi,
                    y,
                    spec,
                    q,
                    scale,
                    bias,
                    act,
                    residual: res.zip(m),
                    post_add: c.post_add,
                    int8_out: !last,
                    gap,
                })));
                if let Some(go) = &c.gap {
                    // the average keeps the convolution's quantization; requantize it to its own
                    // (narrower) range, as DEEPX's compiler does [R]
                    let (glo, ghi) = *r.get(go).with_context(|| format!("no range for {go}"))?;
                    let (s2, zp2) = qparams(glo, ghi);
                    let k = s_out / s2;
                    let y2 = images.len();
                    images.push(Image { c: n_l, h: 1, w: 1, scale: s2, zp: zp2, ..Default::default() });
                    lq.push(vec![(s2, zp2); n_l]);
                    slot.insert(go.clone(), Slot { img: y2, lanes: (0..n).collect() });
                    ops.push(Op::Requant(Requant { x: y, y: y2, scale: r15(k), off: r15(zp2 - zp_out * k) }));
                }
            }
            Layer::Pool { x, out, kind, k, s, p } => {
                let xs = get(&slot, &x)?;
                let xin = images[xs.img].clone();
                ensure!(!xin.fp32, "{out}: cannot pool FP32 output image {x}");
                let ho = (xin.h + 2 * p - k) / s + 1;
                let wo = (xin.w + 2 * p - k) / s + 1;
                let y = images.len();
                images.push(Image { h: ho, w: wo, parent: None, ..xin });
                lq.push(lq[xs.img].clone());
                slot.insert(out.clone(), Slot { img: y, lanes: xs.lanes });
                ops.push(Op::Pool(Pool { x: xs.img, y, kind, k, s, p }));
            }
            Layer::Resize { x, out } => {
                let xs = get(&slot, &x)?;
                let xin = images[xs.img].clone();
                ensure!(!xin.fp32, "{out}: cannot resize FP32 output image {x}");
                let y = images.len();
                images.push(Image { h: 2 * xin.h, w: 2 * xin.w, parent: None, ..xin });
                lq.push(lq[xs.img].clone());
                slot.insert(out.clone(), Slot { img: y, lanes: xs.lanes });
                ops.push(Op::Resize(Resize { x: xs.img, y }));
            }
            Layer::Split { x, outs } => {
                let xs = get(&slot, &x)?;
                for (o, a, c) in outs {
                    slot.insert(o, Slot { img: xs.img, lanes: xs.lanes[a..a + c].to_vec() });
                }
            }
            Layer::Concat { parts, out } => {
                // the parts' images side by side in whole 64-channel blocks of a new image
                let mut kids: Vec<usize> = Vec::new();
                let mut lanes = Vec::new();
                let mut base = 0;
                for pn in &parts {
                    let ps = get(&slot, pn)?;
                    ensure!(!images[ps.img].fp32, "{out}: cannot concatenate FP32 output image {pn}");
                    if kids.last() != Some(&ps.img) {
                        if kids.contains(&ps.img) || images[ps.img].parent.is_some() || ps.img == 0 {
                            bail!("{out}: an image in two concatenations or twice in one ({pn})");
                        }
                        if let Some(&k) = kids.last() {
                            base += images[k].cp();
                        }
                        kids.push(ps.img);
                    }
                    lanes.extend(ps.lanes.iter().map(|l| base + l));
                }
                let (h, w) = (images[kids[0]].h, images[kids[0]].w);
                let y = images.len();
                let c = base + images[*kids.last().unwrap()].c;
                let mut q = vec![(1.0f32, 0.0f32); c];
                let mut b0 = 0;
                for &k in &kids {
                    if (images[k].h, images[k].w) != (h, w) {
                        bail!("{out}: parts of different sizes");
                    }
                    images[k].parent = Some((y, (b0 / LANES * h * w) as u32));
                    for (j, &v) in lq[k].iter().enumerate() {
                        q[b0 + j] = v;
                    }
                    b0 += images[k].cp();
                }
                let (s0, z0) = q[lanes[0]];
                images.push(Image { c, h, w, scale: s0, zp: z0, ..Default::default() });
                lq.push(q);
                slot.insert(out, Slot { img: y, lanes });
            }
            Layer::Constant { name, image } => {
                let img = images.len();
                lq.push(vec![(image.scale, 0.0); image.c]);
                slot.insert(name, Slot { img, lanes: (0..image.c).collect() });
                images.push(image);
            }
            Layer::External { name, shape } => {
                let (lo, hi) = *r.get(&name).with_context(|| format!("no range for {name}"))?;
                let (sc, zp) = qparams(lo, hi);
                let y = images.len();
                images.push(Image { c: shape[0], h: shape[1], w: shape[2], scale: sc, zp, ..Default::default() });
                lq.push(vec![(sc, zp); shape[0]]);
                slot.insert(name.clone(), Slot { img: y, lanes: (0..shape[0]).collect() });
                externals.push((y, name));
            }
        }
    }
    let output_name = g.outputs.first().map(|v| v.name.clone()).unwrap_or_else(|| "y".into());
    if cut.is_empty() {
        let mut graph = CnnGraph {
            images,
            inv: iq.inv,
            off: iq.off,
            ops,
            rgb: rgb.is_some(),
            bytes_in: false,
            im2col: None,
            resident: false,
            outputs: Vec::new(),
        };
        if rgb.is_some_and(|r| r.im2col) {
            dxcc_target::m1a_cnn::im2col_stem(&mut graph);
        }
        let o = graph.output();
        let output_shape = vec![1, o.c, o.h, o.w];
        return Ok(Compiled { graph, input_name: input, input_shape: ishape, output_shape, output_name, parts: Vec::new() });
    }
    let outs: Vec<usize> = cut.outputs.iter().map(|v| get(&slot, v).map(|s| s.img)).collect::<Result<_>>()?;
    let host_in: Vec<usize> = cut.host_in.iter().map(|v| get(&slot, v).map(|s| s.img)).collect::<Result<_>>()?;
    let mut full = CnnGraph {
        images,
        inv: iq.inv,
        off: iq.off,
        ops,
        rgb: rgb.is_some(),
        bytes_in: false,
        im2col: None,
        resident: false,
        outputs: outs.clone(),
    };
    if rgb.is_some_and(|r| r.im2col) {
        dxcc_target::m1a_cnn::im2col_stem(&mut full);
    }
    let mut parts = partition(&full, &slot, &outs, &host_in, &externals, &partial_images)?;
    if multi {
        parts.remove(0);
    }
    let graph = parts[0].graph.clone();
    Ok(Compiled { graph, input_name: input, input_shape: ishape, output_shape: Vec::new(), output_name, parts })
}

/// Split a lowered network at the images the host computes (`externals`): operations that
/// depend on them form the second graph, the rest the first. The first graph writes the images
/// the second one reads and the host's inputs; the second reads them as one byte input.
fn partition(
    full: &CnnGraph,
    slot: &BTreeMap<String, Slot>,
    outs: &[usize],
    host_in: &[usize],
    externals: &[(usize, String)],
    partial_images: &[usize],
) -> Result<Vec<Part>> {
    let n = full.images.len();
    let leaves = |i: usize| -> Vec<usize> {
        let mut v = Vec::new();
        let mut st = vec![i];
        while let Some(j) = st.pop() {
            let ch = full.children(j);
            if ch.is_empty() {
                v.push(j);
            } else {
                st.extend(ch);
            }
        }
        v
    };
    let mut tainted = vec![false; n];
    for (e, _) in externals {
        tainted[*e] = true;
    }
    let mut in_b = vec![false; full.ops.len()];
    for (k, op) in full.ops.iter().enumerate() {
        if op.inputs().iter().any(|&x| leaves(x).iter().any(|&l| tainted[l])) {
            in_b[k] = true;
            tainted[op.output()] = true;
        }
    }
    // A synthetic partial must stay with the convolution that consumes it. Otherwise a cut
    // could move the partial into the preceding graph merely because its input is available
    // there, changing both the graph's interface and the intended command schedule.
    let mut forced = vec![false; full.ops.len()];
    for (k, op) in full.ops.iter().enumerate() {
        if partial_images.contains(&op.output())
            && full.ops.iter().enumerate().any(|(j, user)| in_b[j] && user.inputs().contains(&op.output()))
        {
            forced[k] = true;
        }
    }
    if forced.iter().any(|&v| v) {
        tainted.fill(false);
        for (e, _) in externals {
            tainted[*e] = true;
        }
        for (k, op) in full.ops.iter().enumerate() {
            in_b[k] = forced[k] || op.inputs().iter().any(|&x| leaves(x).iter().any(|&l| tainted[l]));
            if in_b[k] {
                tainted[op.output()] = true;
            }
        }
    }
    let producer: BTreeMap<usize, usize> = full.ops.iter().enumerate().map(|(k, o)| (o.output(), k)).collect();
    let made_in = |i: usize, b: bool| producer.get(&i).is_some_and(|&k| in_b[k] == b);
    // images each graph reads (whole images: the groups and their parts)
    let reads = |b: bool| -> Vec<usize> {
        let mut v: Vec<usize> = full.ops.iter().enumerate().filter(|(k, _)| in_b[*k] == b).flat_map(|(_, o)| o.inputs()).collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    // exports: images of graph A that graph B or the host reads
    let mut exports: Vec<usize> = Vec::new();
    for x in reads(true) {
        for l in leaves(x) {
            if made_in(l, false) && !exports.contains(&l) {
                exports.push(l);
            }
        }
    }
    // A partial moved ahead of a Resize changes the order in which the second graph
    // first reads exports. Visit exports in reverse producer order, as concat leaves
    // were visited before the decomposition, to keep their output region stable.
    if forced.iter().any(|&v| v) {
        exports.sort_unstable_by(|a, b| b.cmp(a));
    }
    for &h in host_in {
        if !made_in(h, false) {
            bail!("a host input is not written by the first graph");
        }
        if !exports.contains(&h) {
            exports.push(h);
        }
    }
    let a_outs: Vec<usize> = outs.iter().copied().filter(|&o| made_in(o, false)).collect();
    let b_outs: Vec<usize> = outs.iter().copied().filter(|&o| made_in(o, true)).collect();
    let values_of = |map: &BTreeMap<usize, usize>| -> Vec<(String, usize, Vec<usize>)> {
        slot.iter().filter_map(|(v, s)| map.get(&s.img).map(|&i| (v.clone(), i, s.lanes.clone()))).collect()
    };
    // graph A: the input, its operations' images, the groups it reads; exports are roots
    let mut keep_a: Vec<usize> = vec![0];
    for (k, op) in full.ops.iter().enumerate() {
        if !in_b[k] {
            keep_a.push(op.output());
        }
    }
    for x in reads(false) {
        let mut st = vec![x];
        while let Some(j) = st.pop() {
            keep_a.push(j);
            st.extend(full.children(j));
        }
    }
    keep_a.sort_unstable();
    keep_a.dedup();
    let ma: BTreeMap<usize, usize> = keep_a.iter().enumerate().map(|(i, &j)| (j, i)).collect();
    let mut ia: Vec<Image> = keep_a.iter().map(|&j| full.images[j].clone()).collect();
    for (i, &j) in keep_a.iter().enumerate() {
        ia[i].parent = full.images[j].parent.and_then(|(p, u)| ma.get(&p).map(|&pi| (pi, u)));
        if exports.contains(&j) && ia[i].parent.is_some() {
            bail!("an image passed to the next graph is part of a concatenation in the first");
        }
    }
    let remap = |op: &Op, m: &BTreeMap<usize, usize>| -> Op {
        let mut o = op.clone();
        match &mut o {
            Op::Conv(c) => {
                c.x = m[&c.x];
                c.y = m[&c.y];
                if let Some((r, _)) = c.residual.as_mut() {
                    *r = m[r];
                }
            }
            Op::Attention(a) => (a.q, a.k, a.v, a.y) = (m[&a.q], m[&a.k], m[&a.v], m[&a.y]),
            Op::Pool(p) => (p.x, p.y) = (m[&p.x], m[&p.y]),
            Op::Requant(r) => (r.x, r.y) = (m[&r.x], m[&r.y]),
            Op::Resize(r) => (r.x, r.y) = (m[&r.x], m[&r.y]),
        }
        o
    };
    let ops_a: Vec<Op> = full.ops.iter().enumerate().filter(|(k, _)| !in_b[*k]).map(|(_, o)| remap(o, &ma)).collect();
    let mut a_list: Vec<usize> = exports.iter().map(|e| ma[e]).collect();
    a_list.extend(a_outs.iter().map(|o| ma[o]));
    let ga = CnnGraph { images: ia, ops: ops_a, outputs: a_list, ..full.clone() };
    let part_a = Part { values: values_of(&ma), graph: ga, imports: Vec::new() };
    if externals.is_empty() {
        return Ok(vec![part_a]);
    }
    // graph B: a byte input holding the imported images (inside the groups B reads)
    let mut keep_b: Vec<usize> = Vec::new();
    for (k, op) in full.ops.iter().enumerate() {
        if in_b[k] {
            keep_b.push(op.output());
        }
    }
    for x in reads(true) {
        let mut st = vec![x];
        while let Some(j) = st.pop() {
            keep_b.push(j);
            st.extend(full.children(j));
        }
    }
    keep_b.sort_unstable();
    keep_b.dedup();
    let mb: BTreeMap<usize, usize> = keep_b.iter().enumerate().map(|(i, &j)| (j, i + 1)).collect();
    let mut ib: Vec<Image> = vec![Image::default()];
    ib.extend(keep_b.iter().map(|&j| full.images[j].clone()));
    for (i, &j) in keep_b.iter().enumerate() {
        ib[i + 1].parent = full.images[j].parent.and_then(|(p, u)| mb.get(&p).map(|&pi| (pi, u)));
    }
    let root_b = |ib: &Vec<Image>, mut i: usize| {
        while let Some((p, _)) = ib[i].parent {
            i = p;
        }
        i
    };
    let imported: Vec<(usize, Import)> = keep_b
        .iter()
        .filter(|&&j| !made_in(j, true) && full.children(j).is_empty() && full.images[j].constant.is_none())
        .map(|&j| {
            (
                mb[&j],
                externals
                    .iter()
                    .find(|e| e.0 == j)
                    .map_or(Import::Image(ma.get(&j).copied().unwrap_or(usize::MAX)), |e| Import::Host(e.1.clone())),
            )
        })
        .collect();
    let mut top = 0u32;
    let mut placed: Vec<usize> = Vec::new();
    for (i, _) in &imported {
        let rt = root_b(&ib, *i);
        if !placed.contains(&rt) {
            ib[rt].parent = Some((0, top));
            top += ib[rt].units();
            placed.push(rt);
        }
    }
    let units = (top as usize).div_ceil(3) * 3;
    ib[0] = Image { c: LANES, h: 1, w: units, scale: 1.0, zp: 0.0, ..Default::default() };
    for (_, im) in imported.iter() {
        if let Import::Image(usize::MAX) = im {
            bail!("the second graph reads an image the first does not write");
        }
    }
    let ops_b: Vec<Op> = full.ops.iter().enumerate().filter(|(k, _)| in_b[*k]).map(|(_, o)| remap(o, &mb)).collect();
    let gb = CnnGraph {
        images: ib,
        inv: 1.0,
        off: -128.0,
        ops: ops_b,
        rgb: false,
        bytes_in: true,
        im2col: None,
        resident: full.resident,
        outputs: b_outs.iter().map(|o| mb[o]).collect(),
    };
    let part_b = Part { values: values_of(&mb), graph: gb, imports: imported };
    Ok(vec![part_a, part_b])
}

/// Each image's place (64-byte units of the OUTPUT region), shape and quantization, and each
/// operation's inputs and output, for reading a probe graph's output (`dxcc cnn --probe`).
pub fn probe_map(g: &CnnGraph, at: &[u32]) -> serde_json::Value {
    use serde_json::json;
    let images: Vec<_> = g
        .images
        .iter()
        .enumerate()
        .map(|(i, im)| json!({"id": i, "at": at[i], "c": im.c, "cp": im.cp(), "h": im.h, "w": im.w, "scale": im.scale, "zp": im.zp, "fp32": im.fp32}))
        .collect();
    let ops: Vec<_> = g
        .ops
        .iter()
        .map(|op| match op {
            Op::Conv(c) => json!({
                "op": "conv", "x": c.x, "y": c.y, "k": c.spec.k, "s": c.spec.s, "n": c.spec.n, "dw": c.spec.depthwise,
                "residual": c.residual.map(|(r, m)| json!([r, m])), "int8": c.int8_out, "gap": c.gap,
                "act": match &c.act { ConvAct::Table(_) => "table".to_string(), a => format!("{a:?}") },
            }),
            Op::Attention(a) => json!({"op": "attention", "q": a.q, "k": a.k, "v": a.v, "y": a.y}),
            Op::Pool(p) => json!({"op": "pool", "x": p.x, "y": p.y, "kind": format!("{:?}", p.kind), "k": p.k, "s": p.s, "p": p.p}),
            Op::Requant(r) => json!({"op": "requant", "x": r.x, "y": r.y, "scale": r.scale, "off": r.off}),
            Op::Resize(r) => json!({"op": "resize", "x": r.x, "y": r.y}),
        })
        .collect();
    json!({"images": images, "ops": ops, "rgb": g.rgb})
}

/// The map of a cut network's graphs (`dxcc cnn --host-in/--host-out/--outputs`): each image's
/// place and quantization, the region each graph outputs, where the model's values are, and
/// where the second graph's imported images come from.
pub fn parts_map(parts: &[Part], placed: &[Vec<u32>]) -> serde_json::Value {
    use serde_json::json;
    let graphs: Vec<_> = parts
        .iter()
        .zip(placed)
        .map(|(p, at)| {
            let g = &p.graph;
            let images: Vec<_> = g
                .images
                .iter()
                .enumerate()
                .map(|(i, im)| {
                    json!({"id": i, "at": at[i], "c": im.c, "cp": im.cp(), "h": im.h, "w": im.w, "scale": im.scale, "zp": im.zp,
                           "fp32": im.fp32, "parent": im.parent.map(|(q, u)| json!([q, u]))})
                })
                .collect();
            let region: u32 = g.outputs.iter().map(|&o| g.images[o].units()).sum();
            json!({
                "input": if g.bytes_in { json!({"kind": "bytes", "units": g.images[0].w}) } else { json!({"kind": if g.rgb { "rgb" } else { "float" }}) },
                "outputs": g.outputs, "region_units": region, "images": images,
                "values": p.values.iter().map(|(v, i, l)| json!({"name": v, "img": i, "lanes": l})).collect::<Vec<_>>(),
                "imports": p.imports.iter().map(|(i, src)| match src {
                    Import::Image(k) => json!({"img": i, "image": k}),
                    Import::Host(n) => json!({"img": i, "host": n}),
                }).collect::<Vec<_>>(),
            })
        })
        .collect();
    json!({ "graphs": graphs })
}

#[cfg(test)]
mod split_tests {
    use super::*;
    use dxcc_ir::{Attr, Node, Tensor, Value};

    fn example(up_first: bool) -> Graph {
        let mut g = Graph {
            inputs: vec![
                Value { name: "small".into(), shape: vec![1, 128, 40, 40] },
                Value { name: "skip".into(), shape: vec![1, 128, 80, 80] },
            ],
            outputs: vec![Value { name: "z0".into(), shape: vec![1, 64, 80, 80] }, Value { name: "z1".into(), shape: vec![1, 64, 80, 80] }],
            ..Graph::default()
        };
        g.consts.insert("scales".into(), Tensor::f32(vec![4], vec![1.0, 1.0, 2.0, 2.0]));
        g.consts.insert("w".into(), Tensor::f32(vec![64, 256, 1, 1], (0..64 * 256).map(|i| i as f32).collect()));
        g.consts.insert("b".into(), Tensor::f32(vec![64], (0..64).map(|i| i as f32 + 0.5).collect()));
        g.consts.insert("tail".into(), Tensor::f32(vec![64, 32, 1, 1], vec![0.0; 64 * 32]));
        let parts = if up_first { ["up", "skip"] } else { ["skip", "up"] };
        g.nodes = vec![
            Node::new("resize", "Resize", &["small", "", "scales"], &["up"]).with("mode", Attr::Str("nearest".into())),
            Node::new("concat", "Concat", &parts, &["cat"]).with("axis", Attr::Int(1)),
            Node::new("conv", "Conv", &["cat", "w", "b"], &["pre"]),
            Node::new("sigmoid", "Sigmoid", &["pre"], &["sig"]),
            Node::new("silu", "Mul", &["pre", "sig"], &["active"]),
            Node::new("split", "Split", &["active"], &["p0", "p1"]).with("axis", Attr::Int(1)).with("split", Attr::Ints(vec![32, 32])),
            Node::new("tail0", "Conv", &["p0", "tail"], &["z0"]),
            Node::new("tail1", "Conv", &["p1", "tail"], &["z1"]),
        ];
        g
    }

    #[test]
    fn several_outputs_must_be_named() {
        let mut g = example(true);
        let err = check_outputs(&g, &Cut::default()).unwrap_err().to_string();
        assert!(err.contains("2 outputs") && err.contains("--outputs z0,z1"), "{err}");
        check_outputs(&g, &Cut { outputs: vec!["z0".into()], ..Cut::default() }).unwrap();
        g.outputs.pop();
        check_outputs(&g, &Cut::default()).unwrap();
    }

    #[test]
    fn split_slices_both_input_orders_and_schedules_partial_before_resize() {
        for up_first in [true, false] {
            let (_, _, ls) = layers(&example(up_first), &Cut::default()).unwrap();
            let resize = ls.iter().position(|l| matches!(l, Layer::Resize { .. })).unwrap();
            let partials: Vec<_> = ls
                .iter()
                .enumerate()
                .filter_map(|(i, l)| match l {
                    Layer::Conv(c) if c.partial => Some((i, c)),
                    _ => None,
                })
                .collect();
            assert_eq!(partials.len(), 2);
            assert!(partials.iter().all(|(i, c)| *i < resize && c.x == "skip" && c.spec.c == 128));
            for (part, (_, c)) in partials.iter().enumerate() {
                let expected_offset = part * 32 * 256 + if up_first { 128 } else { 0 };
                assert_eq!(c.w[0], expected_offset as f32);
                assert_eq!(c.b[0], (part * 32) as f32 + 0.5);
                let main = ls
                    .iter()
                    .find_map(|l| match l {
                        Layer::Conv(m) if m.residual.as_ref() == Some(&c.out) => Some(m),
                        _ => None,
                    })
                    .unwrap();
                assert_eq!(main.x, "up");
                assert_eq!(main.act, Act::Silu);
                assert_eq!(main.w[0], (part * 32 * 256 + if up_first { 0 } else { 128 }) as f32);
                assert!(main.b.iter().all(|&b| b == 0.0));
            }
            assert!(!ls.iter().any(|l| matches!(l, Layer::Concat { out, .. } if out == "cat")));
        }
    }

    #[test]
    fn split_does_not_remove_a_concat_that_is_an_output() {
        let mut g = example(true);
        g.outputs.push(Value { name: "cat".into(), shape: vec![1, 256, 80, 80] });
        let (_, _, ls) = layers(&g, &Cut::default()).unwrap();
        assert!(ls.iter().any(|l| matches!(l, Layer::Concat { out, .. } if out == "cat")));
        assert!(!ls.iter().any(|l| matches!(l, Layer::Conv(c) if c.partial)));
    }

    #[test]
    fn partial_ranges_use_all_samples_and_bias_and_honour_overrides() {
        let c = ConvNode {
            x: "x".into(),
            pre: "partial".into(),
            out: "partial".into(),
            spec: ConvSpec { c: 2, n: 2, h: 1, w: 2, k: 1, s: 1, depthwise: false },
            w: vec![2.0, -1.0, -2.0, 3.0],
            b: vec![0.5, -1.0],
            act: Act::None,
            residual: None,
            gap: None,
            identity: false,
            post_add: false,
            partial: true,
        };
        let inputs = vec![Value { name: "x".into(), shape: vec![1, 2, 1, 2] }];
        let samples = vec![vec![vec![1.0, 2.0, 3.0, 4.0]], vec![vec![-1.0, -2.0, 2.0, 1.0]]];
        assert_eq!(partial_values(&c, &samples[0][0]).unwrap(), vec![-0.5, 0.5, 6.0, 7.0]);
        assert!(partial_values(&c, &[1.0]).is_err());
        let mut opts = RangeOpts { fixed: BTreeMap::new(), table: Some(Default::default()) };
        let r = partial_ranges(Path::new("unused"), &inputs, &samples, &[&c], Calib::MinMax, &mut opts).unwrap();
        assert_eq!(r["partial"], (-4.5, 7.0));
        assert_eq!(opts.table.as_ref().unwrap()["partial"]["minmax"], (-4.5, 7.0));
        opts.fixed.insert("partial".into(), (-2.0, 3.0));
        let r = partial_ranges(Path::new("unused"), &inputs, &samples, &[&c], Calib::MinMax, &mut opts).unwrap();
        assert_eq!(r["partial"], (-2.0, 3.0));
    }

    #[test]
    fn cut_keeps_a_partial_with_its_fused_consumer() {
        let im = Image { c: 64, h: 2, w: 2, scale: 1.0, ..Default::default() };
        let spec = ConvSpec { c: 64, n: 64, h: 2, w: 2, k: 1, s: 1, depthwise: false };
        let conv = |x, y, residual: Option<usize>| {
            Op::Conv(Box::new(Conv {
                x,
                y,
                spec,
                q: vec![],
                scale: vec![],
                bias: vec![],
                act: ConvAct::None,
                residual: residual.map(|r| (r, 1.0)),
                post_add: false,
                int8_out: true,
                gap: false,
            }))
        };
        let g = CnnGraph {
            images: vec![im; 8],
            ops: vec![conv(0, 2, None), conv(0, 5, None), conv(2, 3, None), conv(1, 4, Some(3)), conv(5, 7, Some(4))],
            inv: 1.0,
            off: 0.0,
            rgb: false,
            bytes_in: false,
            im2col: None,
            resident: false,
            outputs: vec![7],
        };
        let parts = partition(&g, &BTreeMap::new(), &[7], &[], &[(1, "host".into())], &[3]).unwrap();
        assert_eq!(parts[0].graph.ops.len(), 2);
        assert_eq!(parts[0].graph.outputs, vec![2, 1]);
        assert_eq!(parts[1].graph.ops.len(), 3);
        assert!(parts[1].imports.iter().any(|(_, i)| matches!(i, Import::Image(_))));
        assert!(parts[1].imports.iter().any(|(_, i)| matches!(i, Import::Host(n) if n == "host")));
    }

    #[test]
    fn multi_input_packing_respects_channel_blocks_and_nested_offsets() {
        let root = Image { c: 64, h: 1, w: 8, scale: 1.0, ..Default::default() };
        let parent = Image { c: 128, h: 1, w: 2, scale: 1.0, parent: Some((0, 2)), ..Default::default() };
        let child = Image { c: 65, h: 1, w: 2, scale: 0.5, zp: -1.0, parent: Some((1, 0)), ..Default::default() };
        let part = Part {
            graph: CnnGraph {
                images: vec![root, parent, child],
                ops: vec![],
                inv: 1.0,
                off: -128.0,
                rgb: false,
                bytes_in: true,
                im2col: None,
                resident: false,
                outputs: vec![],
            },
            values: vec![],
            imports: vec![(2, Import::Host("x".into()))],
        };
        let mut input = vec![0.0; 130];
        input[0] = 1.0;
        input[1] = -1.0;
        input[128] = 2.0;
        let packed = pack_multi_input(&part, &["x".into()], &[input]).unwrap();
        assert_eq!(packed[2 * LANES], 129.0);
        assert_eq!(packed[3 * LANES], 125.0);
        assert_eq!(packed[4 * LANES], 131.0);
    }
}

#[cfg(test)]
mod gelu_tests {
    use super::*;
    use dxcc_ir::{Node, Tensor, Value};

    #[test]
    fn gelu_matches_reference_values_and_its_table_stays_below_half_a_code() {
        // Python: 0.5 * x * (1 + math.erf(x / 2 ** 0.5)) and its tanh form
        for (x, exact, tanh) in [
            (-3.0, -0.004049694, -0.003637392),
            (-0.75, -0.169970514, -0.170039445),
            (0.0, 0.0, 0.0),
            (0.5, 0.345731231, 0.345714010),
            (2.5, 2.484475837, 2.484915734),
        ] {
            assert!((Act::Gelu { tanh: false }.f(x) - exact).abs() < 5e-7, "{x}");
            assert!((Act::Gelu { tanh: true }.f(x) - tanh).abs() < 5e-7, "{x}");
        }
        let act = Act::Gelu { tanh: false };
        // the whole curve, and a narrow range around its minimum near -0.75
        for (lo, hi, s_out, zp) in [(-6.0, 6.0, (6.0 + 0.17) / 255.0, -121.0), (-2.0, 0.1, (0.17 + 0.054) / 255.0, 65.5)] {
            let t = fit_table(|x| act.f(x), lo, hi, s_out, zp);
            for i in 0..=2000 {
                let x = lo + (hi - lo) * f64::from(i) / 2000.0;
                let k = t.breaks.iter().filter(|&&b| x >= f64::from(b)).count();
                let y = f64::from(t.slope[k]) * x + f64::from(t.icpt[k]);
                assert!((y - (act.f(x) / s_out + zp)).abs() < 0.5, "{x} in {lo}..{hi}");
            }
        }
    }

    #[test]
    fn gelu_nodes_become_the_activation_of_their_convolution() {
        let graph = |attr: Option<&str>| {
            let mut g = Graph {
                inputs: vec![Value { name: "x".into(), shape: vec![1, 1, 8, 8] }],
                outputs: vec![Value { name: "y".into(), shape: vec![1, 64, 4, 4] }],
                ..Graph::default()
            };
            g.consts.insert("w".into(), Tensor::f32(vec![64, 1, 3, 3], vec![0.1; 64 * 9]));
            let gelu = Node::new("gelu", "Gelu", &["c"], &["y"]);
            g.nodes = vec![
                Node::new("conv", "Conv", &["x", "w"], &["c"]).with("strides", Attr::Ints(vec![2, 2])).with("pads", Attr::Ints(vec![1; 4])),
                match attr {
                    Some(a) => gelu.with("approximate", Attr::Str(a.into())),
                    None => gelu,
                },
            ];
            layers(&g, &Cut::default()).map(|(_, _, l)| match &l[..] {
                [Layer::Conv(c)] => c.act,
                _ => panic!("expected one convolution"),
            })
        };
        assert_eq!(graph(None).unwrap(), Act::Gelu { tanh: false });
        assert_eq!(graph(Some("none")).unwrap(), Act::Gelu { tanh: false });
        assert_eq!(graph(Some("tanh")).unwrap(), Act::Gelu { tanh: true });
        assert!(graph(Some("quick")).unwrap_err().to_string().contains("neither none nor tanh"));
    }

    #[test]
    fn gelu_minus_a_constant_then_relu_is_one_activation() {
        let graph = |above: f32, ops: [&str; 2], tanh: bool, swapped: bool, second_reader: Option<&str>, cut: &Cut| {
            let mut g = Graph {
                inputs: vec![Value { name: "x".into(), shape: vec![1, 1, 8, 8] }],
                outputs: vec![Value { name: "y".into(), shape: vec![1, 64, 4, 4] }],
                ..Graph::default()
            };
            g.consts.insert("w".into(), Tensor::f32(vec![64, 1, 3, 3], vec![0.1; 64 * 9]));
            g.consts.insert("s".into(), Tensor::f32(vec![], vec![above]));
            let sub = if swapped { ["s", "g"] } else { ["g", "s"] };
            g.nodes = vec![
                Node::new("conv", "Conv", &["x", "w"], &["c"]).with("strides", Attr::Ints(vec![2, 2])).with("pads", Attr::Ints(vec![1; 4])),
                Node::new("gelu", "Gelu", &["c"], &["g"]).with("approximate", Attr::Str(if tanh { "tanh" } else { "none" }.into())),
                Node::new("op", ops[0], &sub, &["d"]),
                Node::new("last", ops[1], &["d"], &["y"]),
            ];
            if let Some(v) = second_reader {
                g.outputs.push(Value { name: v.into(), shape: vec![1, 64, 4, 4] });
            }
            layers(&g, cut).map(|(_, _, l)| match &l[..] {
                [Layer::Conv(c)] => (c.act, c.pre.clone(), c.out.clone()),
                _ => panic!("expected one convolution"),
            })
        };
        let whole = Cut::default();
        for tanh in [false, true] {
            assert_eq!(
                graph(0.7, ["Sub", "Relu"], tanh, false, None, &whole).unwrap(),
                (Act::GeluAbove { tanh, above: 0.7 }, "c".into(), "y".into())
            );
        }
        // constant minus Gelu, a negative constant, other operators and a second reader stay unsupported
        for (above, ops, swapped, reader) in [
            (0.7, ["Sub", "Relu"], true, None),
            (-0.7, ["Sub", "Relu"], false, None),
            (0.7, ["Sub", "Tanh"], false, None),
            (0.7, ["Mul", "Relu"], false, None),
            (0.7, ["Sub", "Relu"], false, Some("g")),
            (0.7, ["Sub", "Relu"], false, Some("d")),
        ] {
            assert!(graph(above, ops, false, swapped, reader, &whole).is_err(), "{above} {ops:?} {swapped} {reader:?}");
        }
        // a cut after the Gelu keeps the Gelu: the host has the other two nodes
        let cut = Cut { outputs: vec!["g".into()], ..Cut::default() };
        assert_eq!(graph(0.7, ["Sub", "Relu"], false, false, None, &cut).unwrap(), (Act::Gelu { tanh: false }, "c".into(), "g".into()));
        // both parts add up to the Gelu
        let (gelu, upper) = (Act::Gelu { tanh: false }, Act::GeluAbove { tanh: false, above: 0.7 });
        for x in [-2.0, -0.75, 0.3, 0.9, 1.0, 4.5] {
            assert!((gelu.f(x).min(f64::from(0.7f32)) + upper.f(x) - gelu.f(x)).abs() < 1e-12, "{x}");
        }
        let t = fit_table(|x| upper.f(x), -7.5, 5.0, 4.3 / 255.0, -128.0);
        for i in 0..=2500 {
            let x = -7.5 + 12.5 * f64::from(i) / 2500.0;
            let k = t.breaks.iter().filter(|&&b| x >= f64::from(b)).count();
            let y = f64::from(t.slope[k]) * x + f64::from(t.icpt[k]);
            assert!((y - (upper.f(x) * 255.0 / 4.3 - 128.0)).abs() < 0.5, "{x}");
        }
    }
}

#[cfg(test)]
mod lowering_tests {
    use super::*;
    use dxcc_ir::{Node, Tensor, Value};

    #[test]
    fn tables_fit_flat_reversed_and_steep_ranges() {
        let check_pwl = |t: &Pwl| {
            assert!(t.breaks.iter().chain(&t.slope).chain(&t.icpt).all(|v| v.is_finite()), "table coefficients must be finite: {t:?}");
            assert!(t.breaks.windows(2).all(|w| w[0] <= w[1]), "table breakpoints must be ascending: {:?}", t.breaks);
        };

        let gelu = |x: f64| Act::Gelu { tanh: false }.f(x);
        let t_const = fit_table(gelu, 0.0, 0.0, 1.0, 0.0);
        check_pwl(&t_const);
        let k = t_const.breaks.iter().filter(|&&b| 0.0 >= f64::from(b)).count();
        let y = f64::from(t_const.slope[k]) * 0.0 + f64::from(t_const.icpt[k]);
        assert!((y - gelu(0.0)).abs() < 1e-2, "constant-range table value at 0.0 was {y}");

        let t_rev = fit_table(gelu, 1.0, -1.0, 1.0, 0.0);
        check_pwl(&t_rev);

        let t_steep = fit_table(|x: f64| 1000.0_f64 * (20.0 * x).sin(), 0.0, 1.0, 1.0, 0.0);
        check_pwl(&t_steep);
    }

    #[test]
    fn cut_values_are_not_fused_away() {
        fn base_conv(extra_nodes: Vec<Node>, outputs: Vec<Value>) -> Graph {
            let mut g = Graph { inputs: vec![Value { name: "x".into(), shape: vec![1, 1, 8, 8] }], outputs, ..Graph::default() };
            g.consts.insert("w".into(), Tensor::f32(vec![64, 1, 3, 3], vec![0.1; 64 * 9]));
            g.nodes.push(
                Node::new("conv", "Conv", &["x", "w"], &["c"]).with("strides", Attr::Ints(vec![2, 2])).with("pads", Attr::Ints(vec![1; 4])),
            );
            g.nodes.extend(extra_nodes);
            g
        }
        let cut_c = Cut { outputs: vec!["c".into()], ..Cut::default() };

        // Cut at Conv output before Relu must not fuse excluded Relu.
        let g_relu = base_conv(vec![Node::new("relu", "Relu", &["c"], &["y"])], vec![Value { name: "y".into(), shape: vec![1, 64, 4, 4] }]);
        let (_, _, ls) = layers(&g_relu, &cut_c).unwrap();
        match &ls[..] {
            [Layer::Conv(c)] => {
                assert_eq!(c.act, Act::None);
                assert_eq!(c.out.as_str(), "c");
            }
            _ => panic!("expected one Conv layer for cut before Relu"),
        }

        // Cut at Conv output before GlobalAveragePool must not fuse excluded GAP.
        let g_gap = base_conv(
            vec![Node::new("gap", "GlobalAveragePool", &["c"], &["y"])],
            vec![Value { name: "y".into(), shape: vec![1, 64, 1, 1] }],
        );
        let (_, _, ls) = layers(&g_gap, &cut_c).unwrap();
        match &ls[..] {
            [Layer::Conv(c)] => {
                assert_eq!(c.gap, None);
                assert_eq!(c.out.as_str(), "c");
            }
            _ => panic!("expected one Conv layer for cut before GlobalAveragePool"),
        }

        // Cut at Conv output before Sigmoid + Mul (SiLU) must not fuse excluded SiLU.
        let g_silu_cut = base_conv(
            vec![Node::new("sig", "Sigmoid", &["c"], &["s"]), Node::new("mul", "Mul", &["c", "s"], &["y"])],
            vec![Value { name: "y".into(), shape: vec![1, 64, 4, 4] }],
        );
        let (_, _, ls) = layers(&g_silu_cut, &cut_c).unwrap();
        match &ls[..] {
            [Layer::Conv(c)] => {
                assert_eq!(c.act, Act::None);
                assert_eq!(c.out.as_str(), "c");
            }
            _ => panic!("expected one Conv layer for cut before SiLU"),
        }

        // Sigmoid whose output is also a graph output must not be swallowed into SiLU.
        let g_silu_extra = base_conv(
            vec![Node::new("sig", "Sigmoid", &["c"], &["s"]), Node::new("mul", "Mul", &["c", "s"], &["y"])],
            vec![Value { name: "y".into(), shape: vec![1, 64, 4, 4] }, Value { name: "s".into(), shape: vec![1, 64, 4, 4] }],
        );
        if let Ok((_, _, ls)) = layers(&g_silu_extra, &Cut::default()) {
            assert!(
                !matches!(&ls[..], [Layer::Conv(c)] if c.act == Act::Silu),
                "Sigmoid with an extra output consumer must not be swallowed into SiLU"
            );
        }

        // Conv -> Split with Conv output in cut.host_in must not absorb Split.
        let g_split = base_conv(
            vec![Node::new("split", "Split", &["c"], &["p0", "p1"]).with("axis", Attr::Int(1)).with("split", Attr::Ints(vec![32, 32]))],
            vec![Value { name: "p0".into(), shape: vec![1, 32, 4, 4] }, Value { name: "p1".into(), shape: vec![1, 32, 4, 4] }],
        );
        let cut_host = Cut { host_in: vec!["c".into()], ..Cut::default() };
        let (_, _, ls) = layers(&g_split, &cut_host).unwrap();
        match &ls[..] {
            [Layer::Conv(c), Layer::Split { x, outs }] => {
                assert_eq!(c.out.as_str(), "c");
                assert_eq!(x.as_str(), "c");
                assert_eq!(outs.len(), 2);
            }
            _ => panic!("expected separate Conv and Split layers when c is in cut.host_in"),
        }
    }

    #[test]
    fn malformed_nodes_are_errors() {
        fn single_node(in_shape: Vec<usize>, out_shape: Vec<usize>, consts: Vec<(&str, Tensor)>, node: Node) -> Graph {
            let mut g = Graph {
                inputs: vec![Value { name: "x".into(), shape: in_shape }],
                outputs: vec![Value { name: "y".into(), shape: out_shape }],
                nodes: vec![node],
                ..Graph::default()
            };
            for (k, t) in consts {
                g.consts.insert(k.into(), t);
            }
            g
        }

        // 1. Malformed MaxPool attributes / undersized input
        let pool_1d = single_node(
            vec![1, 16, 4, 4],
            vec![1, 16, 2, 2],
            vec![],
            Node::new("pool", "MaxPool", &["x"], &["y"]).with("kernel_shape", Attr::Ints(vec![3])),
        );
        assert!(layers(&pool_1d, &Cut::default()).is_err(), "1D MaxPool kernel_shape must return Err");

        let pool_zero_stride = single_node(
            vec![1, 16, 4, 4],
            vec![1, 16, 2, 2],
            vec![],
            Node::new("pool", "MaxPool", &["x"], &["y"])
                .with("kernel_shape", Attr::Ints(vec![2, 2]))
                .with("strides", Attr::Ints(vec![0, 0])),
        );
        assert!(layers(&pool_zero_stride, &Cut::default()).is_err(), "zero MaxPool stride must return Err");

        let pool_too_large = single_node(
            vec![1, 16, 2, 2],
            vec![1, 16, 1, 1],
            vec![],
            Node::new("pool", "MaxPool", &["x"], &["y"])
                .with("kernel_shape", Attr::Ints(vec![3, 3]))
                .with("strides", Attr::Ints(vec![1, 1]))
                .with("pads", Attr::Ints(vec![0, 0, 0, 0])),
        );
        assert!(layers(&pool_too_large, &Cut::default()).is_err(), "MaxPool kernel larger than padded input must return Err");

        // 2. Malformed Split sizes and 0-output Split
        let split_neg = single_node(
            vec![1, 64, 4, 4],
            vec![1, 64, 4, 4],
            vec![],
            Node::new("split", "Split", &["x"], &["p0", "p1"]).with("axis", Attr::Int(1)).with("split", Attr::Ints(vec![-1, 65])),
        );
        assert!(layers(&split_neg, &Cut::default()).is_err(), "negative Split size must return Err");

        let split_empty =
            single_node(vec![1, 64, 4, 4], vec![1, 64, 4, 4], vec![], Node::new("split", "Split", &["x"], &[]).with("axis", Attr::Int(1)));
        assert!(layers(&split_empty, &Cut::default()).is_err(), "0-output Split must return Err");

        let mut conv_zero_split = Graph {
            inputs: vec![Value { name: "x".into(), shape: vec![1, 1, 8, 8] }],
            outputs: vec![Value { name: "p0".into(), shape: vec![1, 0, 4, 4] }, Value { name: "p1".into(), shape: vec![1, 64, 4, 4] }],
            ..Graph::default()
        };
        conv_zero_split.consts.insert("w".into(), Tensor::f32(vec![64, 1, 3, 3], vec![0.1; 64 * 9]));
        conv_zero_split.nodes = vec![
            Node::new("conv", "Conv", &["x", "w"], &["c"]).with("strides", Attr::Ints(vec![2, 2])).with("pads", Attr::Ints(vec![1; 4])),
            Node::new("split", "Split", &["c"], &["p0", "p1"]).with("axis", Attr::Int(1)).with("split", Attr::Ints(vec![0, 64])),
        ];
        if let Ok((_, _, ls)) = layers(&conv_zero_split, &Cut::default()) {
            assert!(
                ls.iter().all(|l| !matches!(l, Layer::Conv(c) if c.spec.n == 0)),
                "Conv + Split with zero split size must not emit a 0-channel Conv"
            );
        }

        // 3. Malformed Gemm weights (1D and 0 output channels)
        let gemm_1d = single_node(
            vec![1, 64, 1, 1],
            vec![1, 64, 1, 1],
            vec![("w", Tensor::f32(vec![64], vec![0.0; 64]))],
            Node::new("gemm", "Gemm", &["x", "w"], &["y"]),
        );
        assert!(layers(&gemm_1d, &Cut::default()).is_err(), "1D Gemm weights must return Err");

        let gemm_zero_out = single_node(
            vec![1, 64, 1, 1],
            vec![1, 0, 1, 1],
            vec![("w", Tensor::f32(vec![0, 64], vec![]))],
            Node::new("gemm", "Gemm", &["x", "w"], &["y"]).with("transB", Attr::Int(1)),
        );
        assert!(layers(&gemm_zero_out, &Cut::default()).is_err(), "0-output Gemm must return Err");

        // 4. Concat with 0 inputs
        let concat_empty =
            single_node(vec![1, 64, 4, 4], vec![1, 64, 4, 4], vec![], Node::new("cat", "Concat", &[], &["y"]).with("axis", Attr::Int(1)));
        assert!(layers(&concat_empty, &Cut::default()).is_err(), "0-input Concat must return Err");

        // 5. Gelu followed by 0-output node or 1-input Sub
        fn gelu_sub(sub: Node) -> Graph {
            let mut g = Graph {
                inputs: vec![Value { name: "x".into(), shape: vec![1, 1, 8, 8] }],
                outputs: vec![Value { name: "y".into(), shape: vec![1, 64, 4, 4] }],
                ..Graph::default()
            };
            g.consts.insert("w".into(), Tensor::f32(vec![64, 1, 3, 3], vec![0.1; 64 * 9]));
            g.nodes = vec![
                Node::new("conv", "Conv", &["x", "w"], &["c"]).with("strides", Attr::Ints(vec![2, 2])).with("pads", Attr::Ints(vec![1; 4])),
                Node::new("gelu", "Gelu", &["c"], &["g"]),
                sub,
            ];
            g
        }
        assert!(
            layers(&gelu_sub(Node::new("sub", "Sub", &["g"], &[])), &Cut::default()).is_err(),
            "Gelu followed by 0-output node must return Err"
        );
        assert!(
            layers(&gelu_sub(Node::new("sub", "Sub", &["g"], &["y"])), &Cut::default()).is_err(),
            "Gelu followed by 1-input Sub must return Err"
        );
    }

    struct TempOnnx(std::path::PathBuf);

    impl TempOnnx {
        fn write(name: &str, g: &Graph) -> Self {
            let path = std::env::temp_dir().join(format!("dxcc-{name}-{}.onnx", std::process::id()));
            std::fs::write(&path, dxcc_onnx::to_bytes(g, "test")).unwrap();
            Self(path)
        }
    }

    impl Drop for TempOnnx {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn diag_conv_weights(c: usize, scale: f32) -> Tensor {
        let mut w = vec![0.0f32; c * c];
        for i in 0..c {
            w[i * c + i] = scale;
        }
        Tensor::f32(vec![c, c, 1, 1], w)
    }

    #[test]
    fn residual_quantization_is_taken_per_lane() {
        // Part (a): Concat(a [0,10], b [0,1]) -> Split -> p1 -> Add(Conv(p1), p1) -> ConvOut.
        // Residual p1 must use b's per-lane quantization rather than lane 0's (a's) quantization.
        let mut g_split = Graph {
            inputs: vec![Value { name: "x".into(), shape: vec![1, 64, 2, 2] }],
            outputs: vec![Value { name: "y".into(), shape: vec![1, 64, 2, 2] }],
            opset: 11,
            ..Graph::default()
        };
        g_split.consts.insert("wa".into(), diag_conv_weights(64, 10.0));
        g_split.consts.insert("wb".into(), diag_conv_weights(64, 1.0));
        g_split.consts.insert("w1".into(), diag_conv_weights(64, 0.5));
        g_split.consts.insert("wo".into(), diag_conv_weights(64, 1.0));
        g_split.nodes = vec![
            Node::new("ca", "Conv", &["x", "wa"], &["a"]),
            Node::new("cb", "Conv", &["x", "wb"], &["b"]),
            Node::new("cat", "Concat", &["a", "b"], &["cat"]).with("axis", Attr::Int(1)),
            Node::new("sp", "Split", &["cat"], &["p0", "p1"]).with("axis", Attr::Int(1)).with("split", Attr::Ints(vec![64, 64])),
            Node::new("c1", "Conv", &["p1", "w1"], &["c1"]),
            Node::new("add", "Add", &["c1", "p1"], &["sum"]),
            Node::new("co", "Conv", &["sum", "wo"], &["y"]),
        ];
        let tmp_a = TempOnnx::write("residual-split", &g_split);
        let samples = vec![vec![vec![0.0f32; 64 * 4]], vec![vec![1.0f32; 64 * 4]]];
        let mut opts = RangeOpts {
            fixed: BTreeMap::from([
                ("a".into(), (0.0, 10.0)),
                ("b".into(), (0.0, 1.0)),
                ("sum".into(), (0.0, 1.5)),
                ("y".into(), (0.0, 1.5)),
            ]),
            table: None,
        };
        let compiled = lower_with_inputs(&tmp_a.0, &samples, None, Calib::MinMax, &mut opts, &Cut::default()).unwrap();
        let out = dxcc_target::m1a_cnn::emulate(&compiled.graph, &vec![0.5f32; 64 * 4]).unwrap();
        for (i, &v) in out.iter().enumerate() {
            assert!((v - 0.75).abs() < 0.05, "split residual output[{i}] = {v}, expected ~0.75");
        }

        // Part (b): Using a mixed-scale Concat directly as a residual must be rejected.
        let mut g_mixed = Graph {
            inputs: vec![Value { name: "x".into(), shape: vec![1, 64, 2, 2] }],
            outputs: vec![Value { name: "y".into(), shape: vec![1, 64, 2, 2] }],
            opset: 11,
            ..Graph::default()
        };
        g_mixed.consts.insert("wa".into(), diag_conv_weights(64, 10.0));
        g_mixed.consts.insert("wb".into(), diag_conv_weights(64, 1.0));
        g_mixed.consts.insert("w1".into(), diag_conv_weights(128, 0.5));
        g_mixed.consts.insert("wo".into(), Tensor::f32(vec![64, 128, 1, 1], vec![0.01; 64 * 128]));
        g_mixed.nodes = vec![
            Node::new("ca", "Conv", &["x", "wa"], &["a"]),
            Node::new("cb", "Conv", &["x", "wb"], &["b"]),
            Node::new("cat", "Concat", &["a", "b"], &["cat"]).with("axis", Attr::Int(1)),
            Node::new("c1", "Conv", &["cat", "w1"], &["c1"]),
            Node::new("add", "Add", &["c1", "cat"], &["sum"]),
            Node::new("co", "Conv", &["sum", "wo"], &["y"]),
        ];
        let tmp_b = TempOnnx::write("residual-mixed", &g_mixed);
        let mut opts_b = RangeOpts {
            fixed: BTreeMap::from([
                ("a".into(), (0.0, 10.0)),
                ("b".into(), (0.0, 1.0)),
                ("sum".into(), (0.0, 15.0)),
                ("y".into(), (0.0, 10.0)),
            ]),
            table: None,
        };
        assert!(
            lower_with_inputs(&tmp_b.0, &samples, None, Calib::MinMax, &mut opts_b, &Cut::default()).is_err(),
            "mixed-scale Concat used directly as residual must return Err"
        );
    }

    #[test]
    fn fp32_outputs_are_not_read_as_int8() {
        // Two-conv graph x -> Conv1 -> mid -> Conv2 -> out with --outputs mid,out must fail cleanly
        // rather than emitting an FP32 intermediate read by downstream INT8 ops.
        let mut g = Graph {
            inputs: vec![Value { name: "x".into(), shape: vec![1, 64, 2, 2] }],
            outputs: vec![Value { name: "out".into(), shape: vec![1, 64, 2, 2] }],
            opset: 11,
            ..Graph::default()
        };
        g.consts.insert("w1".into(), diag_conv_weights(64, 1.0));
        g.consts.insert("w2".into(), diag_conv_weights(64, 1.0));
        g.nodes = vec![Node::new("c1", "Conv", &["x", "w1"], &["mid"]), Node::new("c2", "Conv", &["mid", "w2"], &["out"])];
        let tmp = TempOnnx::write("fp32-cut", &g);
        let samples = vec![vec![vec![0.0f32; 64 * 4]], vec![vec![1.0f32; 64 * 4]]];
        let mut opts = RangeOpts { fixed: BTreeMap::from([("mid".into(), (0.0, 1.0)), ("out".into(), (0.0, 1.0))]), table: None };
        let cut = Cut { outputs: vec!["mid".into(), "out".into()], ..Cut::default() };
        assert!(
            lower_with_inputs(&tmp.0, &samples, None, Calib::MinMax, &mut opts, &cut).is_err(),
            "marking an intermediate tensor consumed by Conv2 in cut.outputs must return Err"
        );
    }
}
