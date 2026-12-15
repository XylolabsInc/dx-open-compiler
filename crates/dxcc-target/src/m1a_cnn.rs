// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
//! Convolutional graphs of several layers on M1A, and the host model of their arithmetic.
//!
//! A [`CnnGraph`] is a list of operations on images: convolutions (with an activation and an
//! optional residual addition fused in, INT8 or FP32 result) and pooling. Intermediate images are
//! INT8 in the OUTPUT region, stored in blocks of 64 channels (`[c / 64][h w][64]`); the graph
//! output is the FP32 result of the last convolution at unit 0.
//!
//! Learned from reference compiles of small CNN graphs (tools/oracle/cnn_refs.py, FORMAT.md
//! section 4d): a convolution that feeds another layer is class `0x808` and requantizes its result
//! to INT8 with the next layer's scale folded into its per-channel scale and bias; ReLU and ReLU6
//! clamp in the output code domain, other activations use the 16-segment table with the
//! quantization folded in; a residual addition loads the convolution input through the second
//! operand descriptor and adds the residual codes times word 21.

use crate::m1a::{LANES, SRAM_BANKS, ceil_div, sram, units};
use crate::m1a_conv::{
    self, CLS_CONV_INT8, ConvAct, ConvIo, ConvPlan, conv_command, conv_plan_with, input_convert, store_f32, store_input_at, store_int8,
};
use crate::m1a_graph::Pwl;
use crate::{ConvSpec, MemRegion, NpuGraph, TargetError, TensorLayout};
use dxcc_command::{Command, encode};

/// Truncate to 15 mantissa bits (the device reads FP24 constants and operands).
pub fn t15(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0xFFFF_FF00)
}

/// Round to 15 mantissa bits, ties to even.
pub fn r15(x: f32) -> f32 {
    let u = x.to_bits() as u64;
    f32::from_bits(((u + 0x7F + ((u >> 8) & 1)) & 0xFFFF_FF00) as u32)
}

/// The device's input conversion of one value (FORMAT.md section 2.1).
pub fn quantize_input(x: f32, inv: f32, off: f32) -> i8 {
    r15(r15(t15(x) * inv) + off).round_ties_even().clamp(-128.0, 127.0) as i8
}

fn unsupported<T>(what: impl Into<String>) -> Result<T, TargetError> {
    Err(TargetError::Unsupported { target: "M1A", what: what.into() })
}

/// An image tensor of the graph. INT8 images carry their quantization: real = (code - zp) * scale.
#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    pub c: usize,
    pub h: usize,
    pub w: usize,
    pub scale: f32,
    pub zp: f32,
}

impl Image {
    /// Stored channels (a multiple of 64).
    pub fn cp(&self) -> usize {
        ceil_div(self.c, LANES) * LANES
    }
    pub fn pixels(&self) -> usize {
        self.h * self.w
    }
    /// INT8 size in 64-byte units.
    pub fn units(&self) -> u32 {
        (self.cp() / LANES * self.pixels()) as u32
    }
    /// The code the device pads this image with.
    pub fn pad_code(&self) -> i8 {
        self.zp.round_ties_even().clamp(-128.0, 127.0) as i8
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolKind {
    Max,
    Avg,
}

#[derive(Clone, Debug)]
pub struct Conv {
    pub x: usize,
    pub y: usize,
    pub spec: ConvSpec,
    /// [n][ky][kx][c] ([n][ky][kx] depthwise)
    pub q: Vec<i8>,
    /// per-channel scale and bias as stored (already in the output code domain for INT8 results
    /// with no table)
    pub scale: Vec<f32>,
    pub bias: Vec<f32>,
    pub act: ConvAct,
    /// residual image and its multiplier (word 21)
    pub residual: Option<(usize, f32)>,
    pub int8_out: bool,
}

#[derive(Clone, Debug)]
pub struct Pool {
    pub x: usize,
    pub y: usize,
    pub kind: PoolKind,
    pub k: usize,
    pub s: usize,
    pub p: usize,
}

#[derive(Clone, Debug)]
pub enum Op {
    Conv(Box<Conv>),
    Pool(Pool),
}

impl Op {
    fn output(&self) -> usize {
        match self {
            Op::Conv(c) => c.y,
            Op::Pool(p) => p.y,
        }
    }
    fn inputs(&self) -> Vec<usize> {
        match self {
            Op::Conv(c) => std::iter::once(c.x).chain(c.residual.map(|r| r.0)).collect(),
            Op::Pool(p) => vec![p.x],
        }
    }
}

/// A graph on one image input: tensor 0 is the input after its conversion with (inv, off).
#[derive(Clone, Debug)]
pub struct CnnGraph {
    pub images: Vec<Image>,
    pub inv: f32,
    pub off: f32,
    pub ops: Vec<Op>,
}

impl CnnGraph {
    pub fn output(&self) -> &Image {
        &self.images[self.ops.last().map_or(0, Op::output)]
    }
    fn check(&self) -> Result<(), TargetError> {
        let Some(Op::Conv(last)) = self.ops.last() else {
            return unsupported("graphs that do not end with a convolution");
        };
        if last.int8_out || last.spec.n % LANES != 0 {
            return unsupported("a last convolution with an INT8 result or fewer than 64 outputs");
        }
        let mut written = vec![false; self.images.len()];
        written[0] = true;
        for (i, op) in self.ops.iter().enumerate() {
            for x in op.inputs() {
                if !written.get(x).copied().unwrap_or(false) {
                    return Err(TargetError::Invalid(format!("op {i} reads image {x} before it is written")));
                }
            }
            let y = op.output();
            if y >= written.len() || written[y] {
                return Err(TargetError::Invalid(format!("op {i} writes image {y} twice or out of range")));
            }
            written[y] = true;
            if let Op::Conv(c) = op
                && i + 1 < self.ops.len()
                && !c.int8_out
            {
                return unsupported("FP32 results inside the graph");
            }
        }
        Ok(())
    }
}

/// Plan of a pooling layer: output rows split between the PEs like a convolution's.
#[derive(Clone, Debug)]
pub struct PoolPlan {
    pub cp: usize,
    pub h: usize,
    pub w: usize,
    pub ho: usize,
    pub wo: usize,
    pub out_rows: [(usize, usize); 2],
    pub in_rows: [(usize, usize); 2],
}

pub fn pool_plan(x: &Image, p: &Pool) -> Result<PoolPlan, TargetError> {
    let (h, w, k, s, pad) = (x.h, x.w, p.k, p.s, p.p);
    if k == 0 || s == 0 || pad >= k || h + 2 * pad < k || w + 2 * pad < k {
        return Err(TargetError::Invalid(format!("pooling {k}x{k} stride {s} pad {pad} on {h}x{w}")));
    }
    let ho = (h + 2 * pad - k) / s + 1;
    let wo = (w + 2 * pad - k) / s + 1;
    if ho < 2 {
        return unsupported("pooling to fewer than two output rows");
    }
    let half = ho.div_ceil(2);
    let out_rows = [(0, half), (half, ho)];
    let rows = |(a, b): (usize, usize)| ((a * s).saturating_sub(pad), ((b - 1) * s + k - pad).min(h));
    let pp = PoolPlan { cp: x.cp(), h, w, ho, wo, out_rows, in_rows: [rows(out_rows[0]), rows(out_rows[1])] };
    for pe in 0..2 {
        let inb = (pp.in_rows[pe].1 - pp.in_rows[pe].0) * w * pp.cp;
        if inb > crate::m1a::BANK_BYTES {
            return unsupported("pooling inputs larger than one SRAM bank per PE");
        }
    }
    Ok(pp)
}

/// One pooling command (class `0x808`, word 10 the kind, 11 the window size, 12 the average's
/// reciprocal in Q24) [R].
pub fn pool_command(pp: &PoolPlan, p: &Pool, layer: u32, in_at: u32, pad_code: i8) -> Command {
    let mut x = Command::default();
    let cp = pp.cp as u32;
    x.set(0, CLS_CONV_INT8);
    let batch = p.kind == PoolKind::Avg && p.k == p.s && p.p == 0;
    x.set(1, if batch { 0x2040_2100 } else { 0x2000_0100 });
    x.set_halves(2, layer, 0);
    x.set(10, if p.kind == PoolKind::Max { 0x8000_0000 } else { 0xC000_0000 });
    x.set(11, (p.k * p.k) as u32);
    if p.kind == PoolKind::Avg {
        x.set(12, ((1u64 << 24) as f64 / (p.k * p.k) as f64).round() as u32);
    }
    x.set(120, 0x3F01_3F00);
    x.set(205, 0x3F03_3F02);
    x.set(125, 1);
    x.set(210, 1);
    let blocks = cp / LANES as u32;
    for pe in 0..2 {
        let o = 85 * pe;
        let (a, b) = pp.out_rows[pe];
        let (ra, rb) = pp.in_rows[pe];
        let px = ((b - a) * pp.wo) as u32;
        let inpx = ((rb - ra) * pp.w) as u32;
        x.set(83 + o, px * 64);
        x.set(92 + o, 0x8001_0001);
        x.set(94 + o, (cp << 16) | cp);
        x.set(95 + o, (((b - a) as u32) << 16) | pp.wo as u32);
        x.set(96 + o, px);
        x.set(97 + o, (cp << 16) | (rb - ra) as u32);
        x.set(98 + o, ((pp.w as u32) << 16) | cp);
        x.set(99 + o, (1 << 16) | ((p.k as u32) << 11) | ((p.k as u32) << 6));
        let pd = p.p as u32;
        let top = a * p.s < p.p;
        let bottom = (b - 1) * p.s + p.k > pp.h + p.p;
        let right = (pp.wo - 1) * p.s + p.k > pp.w + p.p;
        x.set(
            100 + o,
            if p.p > 0 || right || bottom || p.kind == PoolKind::Max {
                ((pad_code as u8 as u32) << 24)
                    | if right { pd << 18 } else { 0 }
                    | (pd << 12)
                    | if top { pd } else { 0 }
                    | if bottom { pd << 6 } else { 0 }
            } else {
                0
            },
        );
        x.set(101 + o, ((2 * p.s as u32) << 4) | p.s as u32);
        x.set(102 + o, 0x41_0000);
        x.set(113 + o, 0x2000_0000);
        x.set(116 + o, px * blocks);
        x.set(118 + o, 0x1E00);
        x.set(119 + o, (1u32 << 30) / pp.wo as u32 + 1);
        x.set(134 + o, 0xC000_0000 | (blocks << 16) | inpx);
        x.set(135 + o, if blocks > 1 { (pp.h * pp.w) as u32 } else { inpx });
        x.set(136 + o, in_at + (ra * pp.w) as u32);
        x.set(137 + o, inpx);
        x.set(138 + o, sram(if pe == 0 { 0 } else { 2 }));
    }
    x
}

fn pool_store(pp: &PoolPlan, layer: u32, out_at: u32) -> Command {
    let blocks = (pp.cp / LANES) as u32;
    let opx = (pp.ho * pp.wo) as u32;
    let mut x = Command::default();
    x.set(0, crate::m1a::CLS_STORE_INPUT);
    x.set_halves(2, layer, 0);
    x.set(94, (pp.cp as u32) << 16);
    x.set(179, (pp.cp as u32) << 16);
    x.set(120, 0x3F3F_3F3F);
    x.set(205, 0x3F3F_3F3F);
    x.set(125, 2);
    x.set(210, 2);
    for pe in 0..2 {
        let o = 85 * pe;
        let (a, b) = pp.out_rows[pe];
        let px = ((b - a) * pp.wo) as u32;
        x.set(139 + o, ((0x4000 | blocks) << 16) | px);
        x.set(140 + o, if blocks > 1 { opx } else { px });
        x.set(141 + o, out_at + (a * pp.wo) as u32);
        x.set(142 + o, px);
        x.set(143 + o, sram(if pe == 0 { 1 } else { 3 }));
    }
    x
}

/// First-fit allocation of the OUTPUT region in 64-byte units.
struct Arena {
    free: Vec<(u32, u32)>,
    top: u32,
}

impl Arena {
    fn alloc(&mut self, n: u32) -> u32 {
        if let Some(i) = self.free.iter().position(|&(_, len)| len >= n) {
            let (at, len) = self.free[i];
            if len == n {
                self.free.remove(i);
            } else {
                self.free[i] = (at + n, len - n);
            }
            return at;
        }
        let at = self.top;
        self.top += n;
        at
    }
    fn release(&mut self, at: u32, n: u32) {
        self.free.push((at, n));
        self.free.sort_unstable();
        let mut merged: Vec<(u32, u32)> = Vec::new();
        for (a, l) in self.free.drain(..) {
            match merged.last_mut() {
                Some((pa, pl)) if *pa + *pl == a => *pl += l,
                _ => merged.push((a, l)),
            }
        }
        self.free = merged;
    }
}

/// Weights of one convolution as the device reads them: per group of 64 outputs, the K rows
/// (taps outer, input channels inner) of 64 bytes (only the valid lanes in a partial group).
fn pack_rows(p: &ConvPlan, q: &[i8]) -> Vec<u8> {
    let (n, kk) = (p.spec.n, p.k_bytes());
    let mut out = Vec::with_capacity(n * kk);
    for g in 0..ceil_div(n, LANES) {
        let lanes = (n - g * LANES).min(LANES);
        for r in 0..kk {
            for lane in 0..lanes {
                out.push(q[(g * LANES + lane) * kk + r] as u8);
            }
        }
    }
    out
}

/// The command stream, weight section and memory map of a graph.
pub fn compile(g: &CnnGraph) -> Result<NpuGraph, TargetError> {
    g.check()?;
    let x0 = &g.images[0];
    let first = match &g.ops[0] {
        Op::Conv(c) => c.spec,
        Op::Pool(_) => return unsupported("graphs that start with pooling"),
    };
    if first.c != x0.c || first.h != x0.h || first.w != x0.w {
        return Err(TargetError::Invalid("the first convolution must read the input image".into()));
    }
    let in_plan = m1a_conv::input_plan(x0.c, x0.h, x0.w)?;
    let plans: Vec<Option<ConvPlan>> = g
        .ops
        .iter()
        .map(|op| match op {
            Op::Conv(c) => conv_plan_with(c.spec, c.residual.is_some(), c.int8_out).map(Some),
            Op::Pool(_) => Ok(None),
        })
        .collect::<Result<_, _>>()?;
    // last use of every image
    let mut last = vec![0usize; g.images.len()];
    for (i, op) in g.ops.iter().enumerate() {
        for x in op.inputs() {
            last[x] = i;
        }
    }
    let out = g.output();
    let lanes_out = ceil_div(out.c, LANES) * LANES;
    let out_units = (out.pixels() * lanes_out * 4 / 64) as u32;
    let mut arena = Arena { free: Vec::new(), top: out_units };
    let mut at = vec![0u32; g.images.len()];
    at[0] = arena.alloc(x0.units());
    // weight section: every scale, then every bias, then every layer's weights
    let convs: Vec<&Conv> = g.ops.iter().filter_map(|o| if let Op::Conv(c) = o { Some(&**c) } else { None }).collect();
    let padded = |n: usize| ceil_div(n, 16) * 16;
    let mut wsec: Vec<u8> = Vec::new();
    let mut scale_src = Vec::new();
    for c in &convs {
        scale_src.push(units(wsec.len()));
        for i in 0..padded(c.spec.n) {
            wsec.extend(c.scale.get(i).copied().unwrap_or(0.0).to_le_bytes());
        }
    }
    let mut bias_src = Vec::new();
    for c in &convs {
        bias_src.push(units(wsec.len()));
        for i in 0..padded(c.spec.n) {
            wsec.extend(c.bias.get(i).copied().unwrap_or(crate::m1a::PAD_BIAS).to_le_bytes());
        }
    }
    let mut weight_src = Vec::new();
    for (c, p) in convs.iter().zip(plans.iter().flatten()) {
        if c.q.len() != c.spec.n * p.k_bytes() || c.scale.len() != c.spec.n || c.bias.len() != c.spec.n {
            return Err(TargetError::Invalid(format!("convolution {:?}: weights, scales or biases of the wrong size", c.spec)));
        }
        weight_src.push(units(wsec.len()));
        wsec.extend(pack_rows(p, &c.q));
        wsec.resize(wsec.len().next_multiple_of(64), 0);
    }
    let mut cmds = vec![input_convert(&in_plan, g.inv, g.off), store_input_at(&in_plan, at[0])];
    let mut layer = 3u32;
    let mut ci = 0;
    for (i, op) in g.ops.iter().enumerate() {
        let y = op.output();
        let img = &g.images[y];
        let is_last = i + 1 == g.ops.len();
        at[y] = if is_last { 0 } else { arena.alloc(img.units()) };
        match op {
            Op::Conv(c) => {
                let p = plans[i].as_ref().unwrap();
                let (sx, sy) = (&g.images[c.x], img);
                if (sx.c, sx.h, sx.w) != (c.spec.c, c.spec.h, c.spec.w) || (sy.c, sy.h, sy.w) != (c.spec.n, p.ho, p.wo) {
                    return Err(TargetError::Invalid(format!("convolution {:?} on images {sx:?} -> {sy:?}", c.spec)));
                }
                let io = ConvIo {
                    layer,
                    input_at: at[c.x],
                    out_at: at[y],
                    int8_out: c.int8_out,
                    pad_code: sx.pad_code(),
                    weight_src: weight_src[ci],
                    scale_src: scale_src[ci],
                    bias_src: bias_src[ci],
                    act: c.act.clone(),
                    residual: c.residual.map(|(r, m)| (at[r], m)),
                };
                if let ConvAct::Table(t) = &c.act {
                    t.check()?;
                }
                cmds.push(conv_command(p, &io));
                cmds.push(if c.int8_out { store_int8(p, layer, at[y]) } else { store_f32(p, layer, at[y]) });
                ci += 1;
            }
            Op::Pool(pl) => {
                let sx = &g.images[pl.x];
                let pp = pool_plan(sx, pl)?;
                if (img.c, img.h, img.w) != (sx.c, pp.ho, pp.wo) {
                    return Err(TargetError::Invalid(format!("pooling {pl:?} on {sx:?} -> {img:?}")));
                }
                let pad = if pl.kind == PoolKind::Max { -128 } else { sx.pad_code() };
                cmds.push(pool_command(&pp, pl, layer, at[pl.x], pad));
                cmds.push(pool_store(&pp, layer, at[y]));
            }
        }
        layer += 1;
        for x in op.inputs() {
            if last[x] == i && x != y {
                arena.release(at[x], g.images[x].units());
            }
        }
    }
    for (i, c) in cmds.iter_mut().enumerate() {
        c.set_halves(2, c.high(2), i as u32);
        c.seal();
    }
    let rmap = encode(&mut cmds, false);
    let n_cmds = cmds.len();
    let input_bytes = 4 * x0.pixels() * x0.cp();
    let _ = SRAM_BANKS;
    Ok(NpuGraph {
        memory: vec![
            MemRegion { name: "RMAP", size: rmap.len() },
            MemRegion { name: "WEIGHT", size: wsec.len() },
            MemRegion { name: "INPUT", size: input_bytes },
            MemRegion { name: "OUTPUT", size: arena.top as usize * 64 },
            MemRegion { name: "TEMP", size: 0 },
        ],
        commands: n_cmds,
        layers: layer as usize,
        input: TensorLayout {
            shape_encoded: vec![1, x0.h, x0.w, x0.c],
            align_unit: 64,
            transpose: Some("CHANNEL_FIRST_TO_LAST"),
            size: input_bytes,
            name_encoded: "%arg0",
            region: "INPUT",
            formatted: None,
        },
        output: TensorLayout {
            shape_encoded: vec![1, out.h, out.w, out.c],
            align_unit: if out.c <= LANES { 16 } else { 64 },
            transpose: Some("CHANNEL_LAST_TO_FIRST"),
            size: out_units as usize * 64,
            name_encoded: "%9",
            region: "OUTPUT",
            formatted: None,
        },
        rmap,
        weight: wsec,
        own_lowering: None,
    })
}

// ---------------------------------------------------------------------------------------------
// Host model

/// An INT8 image `[h][w][c]` (unpadded channels).
#[derive(Clone, Debug)]
pub struct Codes {
    pub h: usize,
    pub w: usize,
    pub c: usize,
    pub v: Vec<i8>,
}

fn pwl(t: &Pwl, x: f32) -> f32 {
    let seg = t.breaks.iter().take_while(|&&b| b <= x).count();
    r15(r15(t15(t.slope[seg]) * x) + t15(t.icpt[seg]))
}

/// The device's arithmetic for one convolution: returns codes (INT8 result) or FP32 `[h][w][n]`.
pub fn conv_host(c: &Conv, x: &Codes, pad: i8, residual: Option<&Codes>) -> (Option<Codes>, Vec<f32>) {
    let ConvSpec { n, k, s, depthwise, .. } = c.spec;
    let pd = (k / 2) as isize;
    let ho = (x.h + 2 * pd as usize - k) / s + 1;
    let wo = (x.w + 2 * pd as usize - k) / s + 1;
    let kk = if depthwise { k * k } else { k * k * x.c };
    let mut f = vec![0f32; ho * wo * n];
    let mut codes = vec![0i8; ho * wo * n];
    for oy in 0..ho {
        for ox in 0..wo {
            for o in 0..n {
                let mut acc: i64 = 0;
                for ky in 0..k {
                    for kx in 0..k {
                        let iy = (oy * s) as isize + ky as isize - pd;
                        let ix = (ox * s) as isize + kx as isize - pd;
                        let inside = iy >= 0 && ix >= 0 && (iy as usize) < x.h && (ix as usize) < x.w;
                        let base = if inside { (iy as usize * x.w + ix as usize) * x.c } else { 0 };
                        if depthwise {
                            let v = if inside { x.v[base + o] } else { pad };
                            acc += c.q[o * kk + ky * k + kx] as i64 * v as i64;
                        } else {
                            let wrow = o * kk + (ky * k + kx) * x.c;
                            for ch in 0..x.c {
                                let v = if inside { x.v[base + ch] } else { pad };
                                acc += c.q[wrow + ch] as i64 * v as i64;
                            }
                        }
                    }
                }
                let mut y = r15(r15(t15(c.scale[o]) * r15(acc as f32)) + t15(c.bias[o]));
                if let (Some(r), Some((_, m))) = (residual, c.residual) {
                    let rv = r.v[(oy * wo + ox) * n + o] as f32;
                    y = r15(y + r15(t15(m) * rv));
                }
                y = match &c.act {
                    ConvAct::None => y,
                    ConvAct::Relu { floor } => y.max(*floor),
                    ConvAct::Relu6 { floor, ceil } => y.max(*floor).min(*ceil),
                    ConvAct::Table(t) => pwl(t, y),
                };
                let i = (oy * wo + ox) * n + o;
                f[i] = y;
                codes[i] = y.round_ties_even().clamp(-128.0, 127.0) as i8;
            }
        }
    }
    if c.int8_out { (Some(Codes { h: ho, w: wo, c: n, v: codes }), f) } else { (None, f) }
}

pub fn pool_host(p: &Pool, x: &Codes, pad: i8) -> Codes {
    let ho = (x.h + 2 * p.p - p.k) / p.s + 1;
    let wo = (x.w + 2 * p.p - p.k) / p.s + 1;
    let recip = ((1u64 << 24) as f64 / (p.k * p.k) as f64).round() as f32 / (1u32 << 24) as f32;
    let mut v = vec![0i8; ho * wo * x.c];
    for oy in 0..ho {
        for ox in 0..wo {
            for ch in 0..x.c {
                let mut m = i32::MIN;
                let mut sum = 0i32;
                for ky in 0..p.k {
                    for kx in 0..p.k {
                        let iy = (oy * p.s + ky) as isize - p.p as isize;
                        let ix = (ox * p.s + kx) as isize - p.p as isize;
                        let inside = iy >= 0 && ix >= 0 && (iy as usize) < x.h && (ix as usize) < x.w;
                        let val = if inside { x.v[(iy as usize * x.w + ix as usize) * x.c + ch] as i32 } else { pad as i32 };
                        m = m.max(val);
                        sum += val;
                    }
                }
                v[(oy * wo + ox) * x.c + ch] = match p.kind {
                    PoolKind::Max => m as i8,
                    // sum times the Q24 reciprocal, rounded half away from zero (fit to silicon)
                    PoolKind::Avg => (sum as f64 * recip as f64).round().clamp(-128.0, 127.0) as i8,
                };
            }
        }
    }
    Codes { h: ho, w: wo, c: x.c, v }
}

/// Host model of the whole graph on one NCHW FP32 input; returns the NCHW FP32 output.
pub fn emulate(g: &CnnGraph, x: &[f32]) -> Result<Vec<f32>, TargetError> {
    g.check()?;
    let x0 = &g.images[0];
    if x.len() != x0.c * x0.pixels() {
        return Err(TargetError::Invalid(format!("input of {} values, expected {}", x.len(), x0.c * x0.pixels())));
    }
    let mut v = vec![0i8; x.len()];
    for ch in 0..x0.c {
        for p in 0..x0.pixels() {
            v[p * x0.c + ch] = quantize_input(x[ch * x0.pixels() + p], g.inv, g.off);
        }
    }
    let mut codes: Vec<Option<Codes>> = vec![None; g.images.len()];
    codes[0] = Some(Codes { h: x0.h, w: x0.w, c: x0.c, v });
    let mut out = Vec::new();
    for op in &g.ops {
        match op {
            Op::Conv(c) => {
                let xin = codes[c.x].as_ref().unwrap();
                let res = c.residual.map(|(r, _)| codes[r].as_ref().unwrap());
                let (q, f) = conv_host(c, xin, g.images[c.x].pad_code(), res);
                if c.int8_out {
                    codes[c.y] = q;
                } else {
                    out = f;
                }
            }
            Op::Pool(p) => {
                let xin = codes[p.x].as_ref().unwrap();
                let pad = if p.kind == PoolKind::Max { -128 } else { g.images[p.x].pad_code() };
                codes[p.y] = Some(pool_host(p, xin, pad));
            }
        }
    }
    // [h][w][n] -> NCHW
    let o = g.output();
    let mut y = vec![0f32; out.len()];
    for p in 0..o.pixels() {
        for ch in 0..o.c {
            y[ch * o.pixels() + p] = out[p * o.c + ch];
        }
    }
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn codes(h: usize, w: usize, c: usize, v: Vec<i8>) -> Codes {
        Codes { h, w, c, v }
    }

    /// The device rounds the average half away from zero (silicon, FORMAT.md section 4d).
    #[test]
    fn average_pool_rounds_half_away_from_zero() {
        let p = Pool { x: 0, y: 1, kind: PoolKind::Avg, k: 2, s: 2, p: 0 };
        let up = pool_host(&p, &codes(2, 2, 1, vec![1, 1, 0, 0]), 0);
        let down = pool_host(&p, &codes(2, 2, 1, vec![-1, -1, 0, 0]), 0);
        assert_eq!((up.v[0], down.v[0]), (1, -1));
        let m = Pool { kind: PoolKind::Max, k: 3, s: 1, p: 1, ..p };
        let r = pool_host(&m, &codes(2, 2, 1, vec![-5, 7, 3, -128]), -128);
        assert_eq!(r.v, vec![7, 7, 7, 7]);
    }

    /// A 1x1 convolution with an INT8 result: scale, bias, ReLU floor and rounding as on the device.
    #[test]
    fn int8_convolution_clamps_in_the_code_domain() {
        let spec = ConvSpec { c: 16, n: 16, h: 2, w: 2, k: 1, s: 1, depthwise: false };
        let mut q = vec![0i8; 16 * 16];
        for o in 0..16 {
            q[o * 16 + o] = 2; // y[o] = 2 x[o]
        }
        let c = Conv {
            x: 0,
            y: 1,
            spec,
            q,
            scale: vec![0.5; 16],
            bias: vec![-10.0; 16],
            act: ConvAct::Relu { floor: -8.0 },
            residual: None,
            int8_out: true,
        };
        let x = codes(2, 2, 16, (0..64).map(|i| (i % 16) as i8 - 4).collect());
        let (y, _) = conv_host(&c, &x, 0, None);
        let y = y.unwrap();
        for (i, &v) in y.v.iter().enumerate() {
            let xv = (i % 16) as f32 - 4.0;
            assert_eq!(v as f32, (xv - 10.0).max(-8.0), "output {i}");
        }
    }
}
