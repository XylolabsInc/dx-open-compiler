// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
//! ONNX front end for convolutional networks: a chain of Conv (dense or depthwise), activations
//! (Relu, Clip 0..6, Sigmoid, SiLU as Sigmoid * x, HardSwish, LeakyRelu), residual Add,
//! MaxPool and AveragePool becomes one [`CnnGraph`].
//!
//! Every intermediate image is INT8 with the min/max range of its float values over the
//! calibration samples (tract runs the float model). A convolution's activation and a following
//! residual addition fuse into the convolution command; its result is requantized for the next
//! layer (FORMAT.md section 4d).

use anyhow::{Context, Result, bail};
use dxcc_calib::FloatModel;
use dxcc_ir::Graph;
use dxcc_target::ConvSpec;
use dxcc_target::m1a_cnn::{CnnGraph, Conv, Image, Op, Pool, PoolKind, Requant, r15, t15};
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
        }
    }
    fn table(self) -> bool {
        !matches!(self, Act::None | Act::Relu | Act::Relu6)
    }
}

/// A convolution with what follows it, before quantization.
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
}

enum Layer {
    Conv(ConvNode),
    Pool { x: String, out: String, kind: PoolKind, k: usize, s: usize, p: usize },
}

fn attr_ints(n: &dxcc_ir::Node, k: &str) -> Option<Vec<i64>> {
    n.ints(k).map(|v| v.to_vec())
}

/// Parse the graph into layers (fusing activations and residual additions).
fn layers(g: &Graph) -> Result<(String, Vec<usize>, Vec<Layer>)> {
    let input = g.inputs.iter().find(|v| g.konst(&v.name).is_none()).context("no graph input")?;
    if input.shape.len() != 4 || input.shape[0] != 1 {
        bail!("input {} of shape {:?}: one NCHW image expected", input.name, input.shape);
    }
    let users = |v: &str| g.users(v);
    let single_user = |v: &str| -> Option<usize> {
        let u = users(v);
        if u.len() == 1 && !g.is_output(v) { Some(u[0]) } else { None }
    };
    let mut shape: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    shape.insert(input.name.clone(), input.shape[1..].to_vec());
    let mut done = vec![false; g.nodes.len()];
    let mut out = Vec::new();
    // an activation that follows value v (single user), and the value after it
    let act_after = |v: &str, done: &mut Vec<bool>| -> Result<(Act, String)> {
        let Some(i) = single_user(v) else { return Ok((Act::None, v.to_string())) };
        let n = &g.nodes[i];
        let a = match n.op_type.as_str() {
            "Relu" => Some(Act::Relu),
            "HardSwish" => Some(Act::HardSwish),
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
                let wd = wt.to_f32().context("Conv weights must be float")?;
                let (nout, cg, kh, kw) = (wt.shape[0], wt.shape[1], wt.shape[2], wt.shape[3]);
                let group = n.int("group").unwrap_or(1) as usize;
                let c = xs[0];
                let depthwise = group > 1 && group == c && cg == 1 && nout == c;
                if (group != 1 && !depthwise) || kh != kw {
                    bail!("{}: grouped or non-square convolutions are not lowered yet", n.name);
                }
                let k = kh;
                let st = attr_ints(n, "strides").unwrap_or(vec![1, 1]);
                let pads = attr_ints(n, "pads").unwrap_or(vec![0; 4]);
                let dil = attr_ints(n, "dilations").unwrap_or(vec![1, 1]);
                if st[0] != st[1] || pads.iter().any(|&p| p != (k / 2) as i64) || dil.iter().any(|&d| d != 1) || k % 2 == 0 {
                    bail!("{}: only odd square kernels with padding k/2, equal strides and no dilation", n.name);
                }
                let s = st[0] as usize;
                let b = match n.inputs.get(2).filter(|v| !v.is_empty()) {
                    Some(bn) => g.konst(bn).and_then(|t| t.to_f32()).context("Conv bias must be constant")?,
                    None => vec![0.0; nout],
                };
                let mut w = vec![0f32; nout * cg * k * k];
                for o in 0..nout {
                    for ch in 0..cg {
                        for y in 0..k {
                            for xx in 0..k {
                                w[((o * k + y) * k + xx) * cg + ch] = wd[((o * cg + ch) * k + y) * k + xx];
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
                    if u.len() == 2 && !g.is_output(&pre) {
                        let (a, b2) = (&g.nodes[u[0]], &g.nodes[u[1]]);
                        let (sig, mul, si, mi) = if a.is("Sigmoid") { (a, b2, u[0], u[1]) } else { (b2, a, u[1], u[0]) };
                        if sig.is("Sigmoid") && mul.is("Mul") && mul.inputs.contains(&sig.outputs[0]) && mul.inputs.contains(&pre) {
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
                    && act == Act::None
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
                shape.insert(v.clone(), vec![nout, ho, wo]);
                // a global average pool fuses into the convolution before it
                let mut gap = None;
                if let Some(gi) = single_user(&v)
                    && g.nodes[gi].is("GlobalAveragePool")
                {
                    done[gi] = true;
                    let go = g.nodes[gi].outputs[0].clone();
                    shape.insert(go.clone(), vec![nout, 1, 1]);
                    gap = Some(go);
                }
                out.push(Layer::Conv(ConvNode { x, pre, out: v, spec, w, b, act, residual, gap }));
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
                out.push(Layer::Conv(ConvNode { x, pre, out: v, spec, w, b, act, residual: None, gap: None }));
            }
            "MaxPool" | "AveragePool" => {
                let x = n.inputs[0].clone();
                let xs = shape.get(&x).cloned().with_context(|| format!("{}: input {x} is not an image we produce", n.name))?;
                let ks = attr_ints(n, "kernel_shape").context("kernel_shape")?;
                let st = attr_ints(n, "strides").unwrap_or(vec![1, 1]);
                let pads = attr_ints(n, "pads").unwrap_or(vec![0; 4]);
                if ks[0] != ks[1] || st[0] != st[1] || pads.iter().any(|&p| p != pads[0]) || n.int("ceil_mode").unwrap_or(0) != 0 {
                    bail!("{}: only square pooling with equal strides and padding", n.name);
                }
                let (k, s, p) = (ks[0] as usize, st[0] as usize, pads[0] as usize);
                let kind = if n.is("MaxPool") { PoolKind::Max } else { PoolKind::Avg };
                if kind == PoolKind::Avg && p > 0 && n.int("count_include_pad").unwrap_or(0) == 0 {
                    bail!("{}: AveragePool with padding that excludes the pad (the device divides by k*k)", n.name);
                }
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
            other => bail!("{}: {other} is not lowered to the NPU yet", n.name),
        }
    }
    Ok((input.name.clone(), input.shape.clone(), out))
}

/// min / max of every captured value over the calibration samples.
fn ranges(model: &Path, input_shape: &[usize], names: &[String], samples: &[Vec<f32>]) -> Result<BTreeMap<String, (f32, f32)>> {
    let fm = FloatModel::load(model, input_shape, names)?;
    let outs = fm.output_names().to_vec();
    let mut r: BTreeMap<String, (f32, f32)> = BTreeMap::new();
    for s in samples {
        let vals = fm.run(s)?;
        for (name, v) in outs.iter().zip(vals) {
            let e = r.entry(name.clone()).or_insert((f32::INFINITY, f32::NEG_INFINITY));
            for x in v {
                e.0 = e.0.min(x);
                e.1 = e.1.max(x);
            }
        }
    }
    Ok(r)
}

/// Step and zero point of a range, as the reference compiles compute them (FORMAT.md section 5).
fn qparams(lo: f32, hi: f32) -> (f32, f32) {
    let (lo, hi) = (lo.min(0.0), hi.max(0.0));
    let hi = if hi > lo { hi } else { lo + 1e-6 };
    let s = (hi - lo) / 255.0 + EPS;
    let zp = (-128.0f64 - lo as f64 / s as f64) as f32;
    (s, zp)
}

/// A 16-segment table of f over [lo, hi] (minimax lines, breakpoints where the error is equal),
/// mapped to output codes: y = f(x) / s_out + zp_out.
pub fn fit_table(f: impl Fn(f64) -> f64, lo: f64, hi: f64, s_out: f64, zp_out: f64) -> Pwl {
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
    pub input_shape: Vec<usize>,
    pub output_shape: Vec<usize>,
    pub output_name: String,
}

/// Lower an ONNX CNN with calibration samples (NCHW FP32, one per entry).
/// Normalization of an RGB image input: the model reads `(u / 255 - mean) / std` per channel for
/// the image's bytes u.
#[derive(Clone, Copy, Debug)]
pub struct Rgb {
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl Rgb {
    /// Parse `m0,m1,m2:s0,s1,s2`.
    pub fn parse(s: &str) -> Result<Rgb> {
        let (m, sd) = s.split_once(':').context("--rgb MEAN:STD, three comma-separated values each")?;
        let three = |t: &str| -> Result<[f32; 3]> {
            let v: Vec<f32> = t.split(',').map(|x| x.trim().parse::<f32>()).collect::<Result<_, _>>()?;
            v.try_into().map_err(|_| anyhow::anyhow!("three values expected in {t}"))
        };
        Ok(Rgb { mean: three(m)?, std: three(sd)? })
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
pub fn lower_rgb(model: &Path, samples: &[Vec<f32>], rgb: Option<Rgb>) -> Result<Compiled> {
    lower_with(model, samples, rgb)
}

pub fn lower(model: &Path, samples: &[Vec<f32>]) -> Result<Compiled> {
    lower_with(model, samples, None)
}

fn lower_with(model: &Path, samples: &[Vec<f32>], rgb: Option<Rgb>) -> Result<Compiled> {
    let g = dxcc_onnx::load(model)?;
    let (input, ishape, ls) = layers(&g)?;
    let mut names: Vec<String> = Vec::new();
    for l in &ls {
        match l {
            Layer::Conv(c) => {
                names.push(c.out.clone());
                if c.act.table() {
                    names.push(c.pre.clone());
                }
                names.extend(c.gap.clone());
            }
            Layer::Pool { out, .. } => names.push(out.clone()),
        }
    }
    names.sort();
    names.dedup();
    let r = ranges(model, &ishape, &names, samples)?;
    let mut lo_in = f32::INFINITY;
    let mut hi_in = f32::NEG_INFINITY;
    for s in samples {
        for &v in s {
            lo_in = lo_in.min(v);
            hi_in = hi_in.max(v);
        }
    }
    let mut iq = dxcc_quant::numerics::InputQuant::from_range(lo_in, hi_in)?;
    let mut images = vec![Image { c: ishape[1], h: ishape[2], w: ishape[3], scale: iq.scale, zp: iq.zero_point as f32 }];
    // an RGB input: codes are the bytes minus 128 (scale 1), padded with the code of the mean
    // colour (exact zero padding when the means are equal)
    let rgb_pad = rgb.map(|r| ((r.mean.iter().sum::<f32>() / 3.0 * 255.0).round() - 128.0).clamp(-128.0, 127.0));
    if let Some(p) = rgb_pad {
        if ishape[1] != 3 {
            bail!("--rgb needs a 3-channel input, not {}", ishape[1]);
        }
        (iq.inv, iq.off) = (1.0, -128.0);
        images[0].scale = 1.0;
        images[0].zp = p;
    }
    let mut id: BTreeMap<String, usize> = BTreeMap::new();
    id.insert(input, 0);
    let mut ops = Vec::new();
    let n_layers = ls.len();
    for (li, l) in ls.into_iter().enumerate() {
        let last = li + 1 == n_layers;
        match l {
            Layer::Conv(c) => {
                let xi = *id.get(&c.x).with_context(|| format!("{} is not an image", c.x))?;
                let xin = images[xi].clone();
                let ConvSpec { n, k, s, .. } = c.spec;
                let ho = (c.spec.h + 2 * (k / 2) - k) / s + 1;
                let wo = (c.spec.w + 2 * (k / 2) - k) / s + 1;
                let kk = c.w.len() / n;
                let (lo, hi) = *r.get(&c.out).with_context(|| format!("no range for {}", c.out))?;
                let (s_out, zp_out) = qparams(lo, hi);
                let mut q = vec![0i8; c.w.len()];
                let mut scale = Vec::with_capacity(n);
                let mut bias = Vec::with_capacity(n);
                let table = c.act.table();
                let real = last || table; // scale and bias left in real units
                let res = c.residual.as_ref().map(|rn| id[rn]);
                let m = res.map(|ri| r15(images[ri].scale / s_out));
                // the RGB normalization folds into the convolution that reads the image: with
                // x' = code - pad, x_c = a_c x' + a_c (pad + 128) - mean_c / std_c, a_c = 1 / (255 std_c)
                let mut cw = c.w.clone();
                let mut cb = c.b.clone();
                if let (Some(r), Some(p), 0) = (rgb, rgb_pad, xi) {
                    if c.spec.depthwise {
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
                let c = ConvNode { w: cw, b: cb, ..c };
                for o in 0..n {
                    let row = &c.w[o * kk..(o + 1) * kk];
                    let amax = row.iter().fold(0f32, |a, v| a.max(v.abs()));
                    let ws = amax / 127.0 + EPS;
                    let mut sq = 0i64;
                    for (j, &v) in row.iter().enumerate() {
                        let qv = (v / ws).round_ties_even().clamp(-127.0, 127.0) as i8;
                        q[o * kk + j] = qv;
                        sq += qv as i64;
                    }
                    let sr = ws as f64 * xin.scale as f64;
                    let br = c.b[o] as f64 - sr * xin.zp as f64 * sq as f64;
                    if real {
                        scale.push(r15(sr as f32));
                        bias.push(r15(br as f32));
                    } else {
                        let mut bb = br / s_out as f64 + zp_out as f64;
                        if let (Some(ri), Some(mm)) = (res, m) {
                            bb -= mm as f64 * images[ri].zp as f64;
                        }
                        scale.push(r15((sr / s_out as f64) as f32));
                        bias.push(r15(bb as f32));
                    }
                }
                let act = if last {
                    match c.act {
                        Act::None => ConvAct::None,
                        Act::Relu => ConvAct::Relu { floor: 0.0 },
                        Act::Relu6 => ConvAct::Relu6 { floor: 0.0, ceil: 6.0 },
                        a => bail!("{}: a table activation on the last layer is not lowered yet ({a:?})", c.out),
                    }
                } else {
                    match c.act {
                        Act::None => ConvAct::None,
                        Act::Relu => ConvAct::Relu { floor: zp_out },
                        Act::Relu6 => ConvAct::Relu6 { floor: zp_out, ceil: 6.0 / s_out + zp_out },
                        a => {
                            let (plo, phi) = *r.get(&c.pre).with_context(|| format!("no range for {}", c.pre))?;
                            ConvAct::Table(fit_table(|x| a.f(x), plo as f64, phi as f64, s_out as f64, zp_out as f64))
                        }
                    }
                };
                if last && (res.is_some() || c.gap.is_some()) {
                    bail!("a residual addition or an average pool in the last layer is not lowered yet");
                }
                let y = images.len();
                let (oh, ow) = if c.gap.is_some() { (1, 1) } else { (ho, wo) };
                images.push(Image { c: n, h: oh, w: ow, scale: s_out, zp: zp_out });
                id.insert(c.out.clone(), y);
                let gap = c.gap.is_some();
                ops.push(Op::Conv(Box::new(Conv {
                    x: xi,
                    y,
                    spec: c.spec,
                    q,
                    scale,
                    bias,
                    act,
                    residual: res.zip(m),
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
                    images.push(Image { c: n, h: 1, w: 1, scale: s2, zp: zp2 });
                    id.insert(go.clone(), y2);
                    ops.push(Op::Requant(Requant { x: y, y: y2, scale: r15(k), off: r15(zp2 - zp_out * k) }));
                }
            }
            Layer::Pool { x, out, kind, k, s, p } => {
                let xi = *id.get(&x).with_context(|| format!("{x} is not an image"))?;
                let xin = images[xi].clone();
                let ho = (xin.h + 2 * p - k) / s + 1;
                let wo = (xin.w + 2 * p - k) / s + 1;
                let y = images.len();
                images.push(Image { h: ho, w: wo, ..xin });
                id.insert(out.clone(), y);
                ops.push(Op::Pool(Pool { x: xi, y, kind, k, s, p }));
            }
        }
    }
    let graph = CnnGraph { images, inv: iq.inv, off: iq.off, ops, rgb: rgb.is_some() };
    let o = graph.output();
    let output_shape = vec![1, o.c, o.h, o.w];
    let output_name = g.outputs.first().map(|v| v.name.clone()).unwrap_or_else(|| "y".into());
    Ok(Compiled { graph, input_shape: ishape, output_shape, output_name })
}
