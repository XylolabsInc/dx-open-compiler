// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Clean-room Phase-2 Wave-1 ISA micro-probe suite for DX-M1 (`M1A_4K`).
//!
//! Builds atomic `.dxnn` micro-probes (`DX-P2-01` .. `DX-P2-10` plus `known_good` sentinel)
//! ordered from low to medium hang risk, computes exact FP24 / INT8 reference outputs and
//! alternative decoding hypotheses, and enforces hardware safety pre-checks (`w[205] != 0`,
//! XOR checksum, valid SRAM banks `< 18`, in-bounds DRAM and `0xD0` SRAM descriptors).

use crate::m1a::{
    self, BANK_UNITS, CLS_ELEMENTWISE, CLS_INPUT_CONVERT, CLS_LINEAR, CLS_STORE, CLS_STORE_INPUT, DMA, DMA_INT8_IN, LANES, NO_EVENT, NONE4,
    SRAM_BANKS, UNIT, sram, store, units,
};
use crate::m1a_check::{self, Regions};
use crate::m1a_cnn::{self, CnnGraph, Conv, Image, Op, Pool, PoolKind, add24, mul24, quantize_input, r15, t15};
use crate::m1a_conv::{self, CLS_CONV_INT8, ConvAct};
use crate::m1a_graph::{Binary, GraphBuilder, Pwl, TwoPlaneFfn, two_plane_ffn};
use crate::m1a_pack;
use crate::{ConvSpec, LinearSpec, MemRegion, NpuGraph, TargetError, TensorLayout};
use dxcc_command::{Command, decode, encode};

const SRAM_BASE: u64 = 0x400_0000;
const CLS_FIRST_CONV: u32 = 0x8;
const CLS_PREFETCH: u32 = 0x0;
const REDUCE_SENTINEL: f32 = -777.0;

/// An alternative expected output for exploratory probes (for example, testing
/// whether an unknown reduction opcode computes Max, Min, Mean, or Sum).
#[derive(Clone, Debug)]
pub struct Hypothesis {
    pub label: String,
    pub values: Vec<f32>,
    pub tol: f32,
}

/// One self-contained Phase-2 silicon micro-probe.
#[derive(Clone, Debug)]
pub struct ProbeCase {
    pub name: String,
    pub probe_id: String,
    pub batch: &'static str,
    pub risk: &'static str,
    /// True when the command stream uses only forms already accepted by `m1a_check::check`.
    pub standard_valid: bool,
    pub description: String,
    pub graph: NpuGraph,
    pub input_shape: Vec<usize>,
    pub output_shape: Vec<usize>,
    pub input_f32: Vec<f32>,
    pub expected_f32: Vec<f32>,
    /// Empty means compare all output elements; non-empty compares only these lane indices
    /// (for example `[0]` on 1-row reductions where lanes `1..16` carry sentinel padding).
    pub active_indices: Vec<usize>,
    pub tol: f32,
    pub alternatives: Vec<Hypothesis>,
}

/// Result of verifying device output bytes against a [`ProbeCase`].
#[derive(Clone, Debug)]
pub struct VerifyReport {
    pub name: String,
    pub probe_id: String,
    pub count: usize,
    pub bit_exact: bool,
    pub within_tol: bool,
    pub max_abs_err: f32,
    pub cosine: f64,
    pub matched_hypothesis: Option<String>,
    pub actual_head: Vec<f32>,
    pub expected_head: Vec<f32>,
    pub size_error: Option<String>,
}

// ----------------------------------------------------------------------------- safety pre-gate

fn bank_bytes(w: u32) -> [u8; 4] {
    w.to_le_bytes()
}

/// Hardware-safety pre-gate run on every probe before emission or staging.
/// Enforces every known DX-M1 hang-prevention invariant even for probes that
/// deliberately exercise new `w[13]`, `w[121]`, `w[71..75]`, or `0x808` packed modes.
pub fn precheck_probe(cmds: &[Command], r: &Regions) -> Vec<String> {
    let mut issues = Vec::new();
    if cmds.is_empty() {
        issues.push("empty command stream".into());
        return issues;
    }
    let sram_top = SRAM_BASE + SRAM_BANKS as u64 * u64::from(BANK_UNITS);
    let check_dram = |issues: &mut Vec<String>, i: usize, what: &str, region: &str, cap: u64, at: u32, len: u64| {
        let end = (u64::from(at) + len) * UNIT as u64;
        if len == 0 || end > cap {
            issues.push(format!("command {i}: {what}: DRAM {at:#x}+{len:#x} outside {region} ({cap} B)"));
        }
    };
    let check_sram = |issues: &mut Vec<String>, i: usize, what: &str, addr: u32, len: u64| {
        let a = u64::from(addr);
        if len == 0 || a < SRAM_BASE || a + len > sram_top {
            issues.push(format!("command {i}: {what}: SRAM {addr:#x}+{len:#x} outside {SRAM_BANKS} banks"));
        }
    };

    for (i, c) in cmds.iter().enumerate() {
        let cls = c.get(0);
        if !c.checksum_ok() || c.get(238) != 0 || c.get(239) != 0 {
            issues.push(format!("command {i}: invalid XOR checksum (w237) or nonzero tail w238/239"));
        }
        let compute = matches!(cls, CLS_INPUT_CONVERT | CLS_LINEAR | CLS_ELEMENTWISE | CLS_CONV_INT8 | CLS_FIRST_CONV);
        if !compute && !matches!(cls, CLS_STORE | CLS_STORE_INPUT | CLS_PREFETCH) {
            issues.push(format!("command {i}: unknown Wave-1 command class {cls:#x}"));
            continue;
        }
        let (b0, b1) = (c.get(120), c.get(205));
        for (w, v) in [(120, b0), (205, b1)] {
            if v == 0 {
                issues.push(format!("command {i}: word {w} (SRAM banks) is 0 (hang hazard S8)"));
            } else if bank_bytes(v).iter().any(|&b| b != 0x3F && b as usize >= SRAM_BANKS) {
                issues.push(format!("command {i}: word {w} names bank >= {SRAM_BANKS}: {v:#010x}"));
            }
        }
        if compute {
            let b = bank_bytes(b0);
            if b[0] == 0x3F || b[2] == 0x3F {
                issues.push(format!("command {i}: word 120 missing PE0 in/out bank: {b0:#010x}"));
            }
            if b1 != NONE4 && c.get(210) == 0 {
                issues.push(format!("command {i}: PE1 names banks ({b1:#010x}) with w210 == 0"));
            }
            let sram_alu = cls == CLS_ELEMENTWISE && c.get(83) == 0;
            if (sram_alu || matches!(cls, CLS_LINEAR | CLS_CONV_INT8 | CLS_FIRST_CONV)) && b1 == NONE4 && c.get(177) != 0x8001_0000 {
                issues.push(format!("command {i}: idle PE1 lacks marker w177=0x8001_0000"));
            }
        } else if b0 != NONE4 || b1 != NONE4 {
            issues.push(format!("command {i}: store/prefetch must set w120=w205=0x3F3F3F3F"));
        }

        // Primary loads & 0xD0 SRAM-to-SRAM copies
        for (base, pe) in [(134usize, 0usize), (219, 1)] {
            let h = c.high(base);
            if h == 0 {
                continue;
            }
            if h >> 8 == 0xD0 {
                if compute {
                    issues.push(format!("command {i}: PE{pe} 0xD0 SRAM copy on compute class {cls:#x}"));
                }
                let cnt = u64::from(h & 0xFF).max(1);
                let seg = u64::from(c.low(base));
                let s_ext = (cnt - 1) * u64::from(c.get(base + 1)) + seg;
                let d_ext = (cnt - 1) * u64::from(c.get(base + 3)) + seg;
                check_sram(&mut issues, i, &format!("PE{pe} 0xD0 src"), c.get(base + 2), s_ext);
                check_sram(&mut issues, i, &format!("PE{pe} 0xD0 dst"), c.get(base + 4), d_ext);
                continue;
            }
            let cnt = u64::from(h & 0x3FFF);
            let seg = u64::from(c.low(base));
            let stride = u64::from(c.get(base + 1));
            let sram_st = u64::from(c.get(base + 3));
            if cnt == 0 || seg == 0 || stride == 0 || sram_st == 0 {
                issues.push(format!("command {i}: PE{pe} primary load has zero count/len/stride"));
                continue;
            }
            let dram_ext = ((cnt - 1) * stride + seg).max(stride);
            let sram_ext = ((cnt - 1) * sram_st + seg).max(sram_st);
            let (reg, cap) = if h & 0x8000 != 0 { ("OUTPUT", r.output) } else { ("INPUT", r.input) };
            check_dram(&mut issues, i, &format!("PE{pe} load"), reg, cap, c.get(base + 2), dram_ext);
            check_sram(&mut issues, i, &format!("PE{pe} load"), c.get(base + 4), sram_ext);
        }

        // Second operand loads
        for (base, pe) in [(126usize, 0usize), (211, 1)] {
            let h = c.high(base);
            if h == 0 {
                continue;
            }
            let cnt = u64::from(h & 0xFF).max(1);
            let seg = u64::from(c.low(base));
            let stride = u64::from(c.get(base + 1));
            let ext = if cnt > 1 { (cnt - 1) * stride + seg } else { seg.max(stride) };
            check_dram(&mut issues, i, &format!("PE{pe} second operand"), "OUTPUT", r.output, c.get(base + 2), ext);
            check_sram(&mut issues, i, &format!("PE{pe} second operand"), c.get(base + 3), ext);
        }

        // Stores
        for (base, pe) in [(139usize, 0usize), (224, 1)] {
            let h = c.high(base);
            if h == 0 {
                continue;
            }
            let cnt = u64::from(h & 0x3FFF);
            let seg = u64::from(c.low(base));
            let ext = if cnt > 1 { (cnt - 1) * u64::from(c.get(base + 1)) + seg } else { seg };
            check_dram(&mut issues, i, &format!("PE{pe} store"), "OUTPUT", r.output, c.get(base + 2), ext);
            check_sram(&mut issues, i, &format!("PE{pe} store"), c.get(base + 4), cnt * seg);
        }

        // Weight fetches
        for (base, pe) in [(130usize, 0usize), (215, 1)] {
            if c.get(base) == 0 {
                continue;
            }
            let len = u64::from(c.high(base + 1));
            check_dram(&mut issues, i, &format!("PE{pe} weight fetch"), "WEIGHT", r.weight, c.get(base + 2), len);
            check_sram(&mut issues, i, &format!("PE{pe} weight fetch"), c.get(base + 3), len);
            let off = 85 * pe;
            let field = m1a_pack::width_field(c.get(125 + off));
            if field > 4 {
                issues.push(format!("command {i}: PE{pe} Wave-1 weight width field {field} > 4"));
            }
        }

        // Scale/bias loads (PE0 at 144, PE1 private at 150)
        for base in [144usize, 150] {
            if c.get(base) == 0 {
                continue;
            }
            let seg = u64::from(c.low(base) & 0x3FFF);
            let cnt = u64::from(c.get(base + 1) >> 24) / 0x11;
            let stride = u64::from(c.get(base + 1) & 0xFFF);
            let ext = cnt.saturating_sub(1) * stride + seg;
            check_dram(&mut issues, i, "scale load", "WEIGHT", r.weight, c.get(base + 2), ext);
            check_dram(&mut issues, i, "bias load", "WEIGHT", r.weight, c.get(base + 4), ext);
        }
    }
    issues
}

pub fn regions_of(g: &NpuGraph) -> Regions {
    let get = |name: &str| g.memory.iter().find(|m| m.name == name).map_or(0, |m| m.size as u64);
    Regions { weight: get("WEIGHT"), input: get("INPUT"), output: get("OUTPUT") }
}

// ----------------------------------------------------------------------------- low-level command builders

fn ensure_nonempty_weight(graph: &mut NpuGraph) {
    if graph.weight.is_empty() {
        graph.weight.resize(UNIT, 0);
    } else {
        let padded = graph.weight.len().next_multiple_of(UNIT);
        graph.weight.resize(padded, 0);
    }
    if let Some(m) = graph.memory.iter_mut().find(|m| m.name == "WEIGHT") {
        m.size = graph.weight.len();
    }
}

fn build_graph(
    mut cmds: Vec<Command>,
    mut weight: Vec<u8>,
    input_bytes: usize,
    output_bytes: usize,
    arena_bytes: usize,
    layers: usize,
) -> NpuGraph {
    if weight.is_empty() {
        weight.resize(UNIT, 0);
    } else {
        let padded = weight.len().next_multiple_of(UNIT);
        weight.resize(padded, 0);
    }
    let rmap = encode(&mut cmds, true);
    let out_ch = output_bytes / 4;
    let in_ch = input_bytes / 4;
    let in_align = if in_ch.is_multiple_of(64) { 64 } else { 16 };
    let out_align = if out_ch.is_multiple_of(64) { 64 } else { 16 };
    NpuGraph {
        memory: vec![
            MemRegion { name: "RMAP", size: rmap.len() },
            MemRegion { name: "WEIGHT", size: weight.len() },
            MemRegion { name: "INPUT", size: input_bytes },
            MemRegion { name: "OUTPUT", size: arena_bytes.max(output_bytes) },
            MemRegion { name: "TEMP", size: 0 },
        ],
        commands: cmds.len(),
        layers,
        input: TensorLayout {
            shape_encoded: vec![1, in_ch],
            align_unit: in_align,
            transpose: None,
            size: input_bytes,
            name_encoded: "%arg0",
            region: "INPUT",
            formatted: None,
        },
        output: TensorLayout {
            shape_encoded: vec![1, out_ch],
            align_unit: out_align,
            transpose: None,
            size: output_bytes,
            name_encoded: "%out",
            region: "OUTPUT",
            formatted: None,
        },
        rmap,
        weight,
        own_lowering: Some("phase-2 isa micro-probe"),
    }
}

fn push_cmd(cmds: &mut Vec<Command>, mut c: Command, layer: u32) {
    c.set_halves(2, layer, cmds.len() as u32);
    cmds.push(c);
}

/// Emit `0x2020` scale-by-1 copy from `INPUT[src_u..src_u+u]` to `OUTPUT[dst_u..dst_u+u]`.
fn emit_input_copy(cmds: &mut Vec<Command>, layer: u32, src_u: u32, dst_u: u32, ch: usize) {
    let u = units(4 * ch);
    let mut c = Command::default();
    c.set(0, CLS_ELEMENTWISE);
    c.set(1, 0x4040_2000);
    c.set(13, 0x80);
    c.set_f32(17, 1.0);
    c.set(83, 1);
    c.set_halves(85, u, u);
    c.set_halves(86, u, 1);
    c.set(92, 0x8001_0004);
    c.set_halves(94, LANES as u32, 0);
    c.set(102, 0x41_0000);
    c.set(113, 0x2000_0000 | u);
    c.set(114, u);
    c.set(115, 1);
    c.set(116, u);
    c.set(118, 4);
    c.set_bytes(120, [0, NO_EVENT, 1, NO_EVENT]);
    c.set(125, 1);
    c.set_halves(134, DMA, u);
    c.set(135, u);
    c.set(136, src_u);
    c.set(137, u);
    c.set(138, sram(0));
    set_elem_second_block(&mut c, u);
    push_cmd(cmds, c, layer);
    emit_store_f32(cmds, layer, ch, u, dst_u, 1, true);
}

fn set_elem_second_block(c: &mut Command, last: u32) {
    for (w, v) in
        [(168, 1), (170, 0x1_0001), (171, 1), (172, 1), (173, 0x1_0000), (177, 0x1_0004), (187, 0x41_0000), (198, 0x4000_0001), (200, 1)]
    {
        c.set(w, v);
    }
    c.set(201, last);
    c.set(205, NONE4);
    c.set(210, 1);
}

fn emit_store_f32(cmds: &mut Vec<Command>, layer: u32, ch: usize, u: u32, dst_u: u32, bank: u32, end: bool) {
    let mut s = Command::default();
    s.set(0, CLS_STORE);
    s.set_halves(94, ch as u32, 0);
    s.set(120, NONE4);
    s.set(125, if end { 2 } else { 0 });
    store(&mut s, 139, u, dst_u, sram(bank));
    s.set(205, NONE4);
    push_cmd(cmds, s, layer);
}

/// Class `0x0` prefetch from `OUTPUT` DRAM into `sram(out_bank)` and optionally `WEIGHT` into `sram(w_bank)`.
fn emit_prefetch(cmds: &mut Vec<Command>, layer: u32, dram_load: Option<(u32, u32, u32)>, weight_load: Option<(u32, u32, u32)>) {
    let mut c = Command::default();
    c.set(120, NONE4);
    c.set(205, NONE4);
    if let Some((w_src, w_u, w_bank)) = weight_load {
        c.set(125, 0x40);
        c.set(130, DMA);
        c.set_halves(131, w_u, w_u);
        c.set(132, w_src);
        c.set(133, sram(w_bank));
    }
    if let Some((d_src, d_u, d_bank)) = dram_load {
        c.set_halves(134, DMA_INT8_IN, d_u);
        c.set(135, d_u);
        c.set(136, d_src);
        c.set(137, d_u);
        c.set(138, sram(d_bank));
    }
    push_cmd(cmds, c, layer);
}

/// Class `0x0` `0xD0` 2D strided SRAM-to-SRAM copy command: `src = (stride, sram_addr)`, `dst = (stride, sram_addr)`.
fn emit_d0_copy(cmds: &mut Vec<Command>, layer: u32, count: u32, seg: u32, src: (u32, u32), dst: (u32, u32)) {
    let mut c = Command::default();
    c.set(120, NONE4);
    c.set(205, NONE4);
    c.set(134, 0xD000_0000 | (count << 16) | seg);
    c.set(135, src.0);
    c.set(136, src.1);
    c.set(137, dst.0);
    c.set(138, dst.1);
    push_cmd(cmds, c, layer);
}

/// One PE0 SRAM-resident ALU command (`w[0]=0x2020`, `w[83]=0`).
fn sram_alu_cmd(flags: u32, u: u32, src: u8, rhs: u8, dst: u8) -> Command {
    let mut c = Command::default();
    c.set(0, CLS_ELEMENTWISE);
    c.set(1, 0x4000_0000);
    c.set(13, flags);
    c.set_f32(17, 1.0);
    if rhs != NO_EVENT || flags == 0xa0 {
        c.set_f32(21, 1.0);
    }
    c.set_halves(85, u, 0);
    if rhs != NO_EVENT && u > 1 {
        c.set(87, 1);
        c.set_halves(88, u, 0);
        c.set_halves(89, 1, 0);
    }
    c.set(92, 0x8001_0004);
    c.set_halves(94, LANES as u32, 0);
    c.set(102, 0x41_0000);
    c.set(116, u);
    c.set(118, 4);
    c.set_bytes(120, [src, NO_EVENT, dst, rhs]);
    c.set(125, 1);
    c.set(177, 0x8001_0000);
    c.set_halves(179, LANES as u32, 0);
    c.set(187, 0x41_0000);
    c.set(205, NONE4);
    c
}

/// One PE0 SRAM reduction command (`w[0]=0x2020`, `w[1]=0x4080_2000`, `w[13]=0`).
fn sram_reduce_cmd(op: u32, width_u: u32, rows: u32, src: u8, dst: u8) -> Command {
    let mut c = Command::default();
    c.set(0, CLS_ELEMENTWISE);
    c.set(1, 0x4080_2000);
    c.set(92, 0x8001_000a);
    c.set_halves(94, LANES as u32, 0);
    c.set(102, 0x41_0000);
    c.set(116, rows.div_ceil(16));
    c.set(118, 4);
    c.set_bytes(120, [src, NO_EVENT, dst, NO_EVENT]);
    c.set(121, (op << 24) | (width_u << 12) | width_u);
    c.set_halves(122, width_u * rows, rows);
    c.set(125, 1);
    c.set(177, 0x8001_0000);
    c.set_halves(179, LANES as u32, 0);
    c.set(187, 0x41_0000);
    c.set(205, NONE4);
    c
}

/// Encode a slice of FP32 values as little-endian bytes.
pub fn fp32_to_le_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 * v.len());
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn identity_i8(n: usize) -> Vec<i8> {
    let mut q = vec![0i8; n * n];
    for i in 0..n {
        q[i * n + i] = 1;
    }
    q
}

fn pwl_eval_fp24(pwl: &Pwl, x: f32) -> f32 {
    let x = t15(x);
    let i = pwl.breaks.iter().take_while(|&&b| t15(b) <= x).count();
    add24(mul24(t15(pwl.slope[i]), x), t15(pwl.icpt[i]))
}

/// Fit a 16-segment secant PWL for `f(x)` across 15 knots `breaks`.
fn fit_pwl(breaks: [f32; 15], f: impl Fn(f32) -> f32) -> Pwl {
    let mut slope = [0.0f32; 16];
    let mut icpt = [0.0f32; 16];
    // Extrapolate edge segments continuously from the boundary slope.
    for i in 1..15 {
        let (x0, x1) = (breaks[i - 1], breaks[i]);
        let (y0, y1) = (f(x0), f(x1));
        let s = (y1 - y0) / (x1 - x0);
        slope[i] = t15(s);
        icpt[i] = t15(y0 - slope[i] * x0);
    }
    slope[0] = slope[1];
    icpt[0] = icpt[1];
    slope[15] = slope[14];
    icpt[15] = icpt[14];
    Pwl { breaks: breaks.map(t15), slope, icpt }
}

fn silu_pwl() -> Pwl {
    let breaks: [f32; 15] = std::array::from_fn(|i| -4.0 + i as f32 * (8.0 / 14.0));
    fit_pwl(breaks, |x| x / (1.0 + (-x).exp()))
}

fn eval_pwl_exp_fp24(pwl: &Pwl, w74: u32, x: f32) -> f32 {
    let [down, right, up, left] = w74.to_le_bytes().map(|v| v as i8 as i32);
    let lo = f32::from_bits(pwl.breaks[0].to_bits() & 0xFFFF_FF00);
    let hi = f32::from_bits(pwl.breaks[14].to_bits() & 0xFFFF_FF00);
    let mut xv = t15(x);
    let (dx, dy) = if xv < lo {
        (left, up)
    } else if xv >= hi {
        (right, down)
    } else {
        (0, 0)
    };
    xv = t15(xv * 2.0f32.powi(dx));
    let y = pwl_eval_fp24(pwl, xv);
    r15(y * 2.0f32.powi(dy))
}

/// Evaluate balanced FP24 pairwise sum reduction.
fn fp24_reduce_sum(vals: &[f32]) -> f32 {
    let mut cur: Vec<f32> = vals.iter().map(|&x| t15(x)).collect();
    while cur.len() > 1 {
        let mut next = Vec::with_capacity(cur.len().div_ceil(2));
        for pair in cur.chunks(2) {
            next.push(if pair.len() == 2 { add24(pair[0], pair[1]) } else { pair[0] });
        }
        cur = next;
    }
    cur[0]
}

// ----------------------------------------------------------------------------- sentinel + Batch A probes

fn probe_known_good() -> Result<ProbeCase, TargetError> {
    let n = 64;
    let q = identity_i8(n);
    let scale = vec![1.0f32; n];
    let bias = vec![0.0f32; n];
    let input_f32: Vec<f32> = (0..n).map(|i| i as f32 - 32.0).collect();
    let expected_f32: Vec<f32> = input_f32.iter().map(|&x| f32::from(quantize_input(x, 1.0, 0.0))).collect();
    let p = m1a::plan(LinearSpec { k: n, n, flat_input: true })?;
    let mut cmds = m1a::commands(&p, 1.0, 0.0);
    let weight = m1a::pack_weights(&p, &q, &scale, &bias)?;
    let rmap = encode(&mut cmds, true);
    let graph = NpuGraph {
        memory: vec![
            MemRegion { name: "RMAP", size: rmap.len() },
            MemRegion { name: "WEIGHT", size: weight.len() },
            MemRegion { name: "INPUT", size: p.input_bytes() },
            MemRegion { name: "OUTPUT", size: p.output_arena_bytes() },
            MemRegion { name: "TEMP", size: 0 },
        ],
        commands: cmds.len(),
        layers: p.layer_count(),
        input: TensorLayout {
            shape_encoded: vec![1, n],
            align_unit: 64,
            transpose: None,
            size: p.input_bytes(),
            name_encoded: "%arg0",
            region: "INPUT",
            formatted: None,
        },
        output: TensorLayout {
            shape_encoded: vec![1, n],
            align_unit: 16,
            transpose: None,
            size: p.out_fp32_bytes(),
            name_encoded: "%7",
            region: "OUTPUT",
            formatted: None,
        },
        rmap,
        weight,
        own_lowering: None,
    };
    Ok(ProbeCase {
        name: "known_good".into(),
        probe_id: "SENTINEL".into(),
        batch: "sentinel",
        risk: "sentinel",
        standard_valid: true,
        description: "64x64 INT8 identity linear health sentinel (inv=1, off=0)".into(),
        graph,
        input_shape: vec![1, n],
        output_shape: vec![1, n],
        input_f32,
        expected_f32,
        active_indices: Vec::new(),
        tol: 0.0,
        alternatives: Vec::new(),
    })
}

fn probe_01_dram_bin_scales(mul: bool) -> Result<ProbeCase, TargetError> {
    let ch = 64;
    let a: Vec<f32> = (0..ch).map(|i| ((i as f32) - 20.0) * 0.25).collect();
    let b: Vec<f32> = (0..ch).map(|i| ((i as f32) * 0.5) - 12.0).collect();
    let mut input_f32 = Vec::with_capacity(2 * ch);
    input_f32.extend_from_slice(&a);
    input_f32.extend_from_slice(&b);

    let mut g = GraphBuilder::new(ch);
    let inp = g.input_f32(2 * ch)?;
    let ta = g.alloc_f32(ch)?;
    let tb = g.alloc_f32(ch)?;
    g.scale(inp.slice(0, ch), 1.0, ta)?;
    g.scale(inp.slice(ch, ch), 1.0, tb)?;
    let out = g.output();
    g.binary(if mul { Binary::Mul } else { Binary::Add }, ta, tb, out)?;
    let mut graph = g.finish()?;

    // Patch the binary command's w[17]=2.0 (bank 0 = b), w[21]=-0.5 (bank 2 = a), w[18]=0.25.
    let mut cmds = decode(&graph.rmap).map_err(|e| TargetError::Invalid(e.to_string()))?;
    let bin_cmd = cmds.iter_mut().find(|c| c.get(0) == CLS_ELEMENTWISE && c.get(126) != 0).expect("binary cmd");
    bin_cmd.set_f32(17, 2.0);
    bin_cmd.set_f32(18, 0.25);
    bin_cmd.set_f32(21, -0.5);
    graph.rmap = encode(&mut cmds, true);

    let op = |x: f32, y: f32| if mul { mul24(x, y) } else { add24(x, y) };
    let scaled_with_off: Vec<f32> = a.iter().zip(&b).map(|(&ai, &bi)| op(add24(mul24(t15(bi), 2.0), 0.25), mul24(t15(ai), -0.5))).collect();
    let scaled_no_off: Vec<f32> = a.iter().zip(&b).map(|(&ai, &bi)| op(mul24(t15(bi), 2.0), mul24(t15(ai), -0.5))).collect();
    let unscaled: Vec<f32> = a.iter().zip(&b).map(|(&ai, &bi)| op(t15(ai), t15(bi))).collect();
    let swapped: Vec<f32> = a.iter().zip(&b).map(|(&ai, &bi)| op(mul24(t15(ai), 2.0), mul24(t15(bi), -0.5))).collect();

    Ok(ProbeCase {
        name: if mul { "dx_p2_01b_dram_mul_scales" } else { "dx_p2_01a_dram_add_scales" }.into(),
        probe_id: "DX-P2-01".into(),
        batch: "A",
        risk: "low",
        standard_valid: true,
        description: if mul {
            "DRAM binary 0xA080 Mul with w17=2.0, w18=0.25, w21=-0.5"
        } else {
            "DRAM binary 0x6080 Add with w17=2.0, w18=0.25, w21=-0.5"
        }
        .into(),
        graph,
        input_shape: vec![1, 2 * ch],
        output_shape: vec![1, ch],
        input_f32,
        expected_f32: scaled_no_off,
        active_indices: Vec::new(),
        tol: 0.0,
        alternatives: vec![
            Hypothesis { label: "scaled_with_w18_off".into(), values: scaled_with_off, tol: 0.0 },
            Hypothesis { label: "unscaled_ignored_w17_w21".into(), values: unscaled, tol: 0.0 },
            Hypothesis { label: "swapped_w17_w21".into(), values: swapped, tol: 0.0 },
        ],
    })
}

fn probe_02a_sram_sub_add() -> Result<ProbeCase, TargetError> {
    let ch = 64;
    let u = units(4 * ch); // 4 units
    let a: Vec<f32> = (0..ch).map(|i| (i as f32) * 0.5 - 10.0).collect();
    let b: Vec<f32> = (0..ch).map(|i| 7.25 - (i as f32) * 0.25).collect();
    let mut input_f32 = Vec::with_capacity(2 * ch);
    input_f32.extend_from_slice(&a);
    input_f32.extend_from_slice(&b);

    // OUTPUT layout: [0..8] output (sub[0..4], add[4..8]), [8..12] scratch a, [12..16] scratch b
    let mut cmds = Vec::new();
    emit_input_copy(&mut cmds, 0, 0, 2 * u, ch);
    emit_input_copy(&mut cmds, 1, u, 3 * u, ch);
    emit_prefetch(&mut cmds, 2, Some((2 * u, u, 1)), None);
    emit_prefetch(&mut cmds, 2, Some((3 * u, u, 4)), None);
    push_cmd(&mut cmds, sram_alu_cmd(0xC080, u, 1, 4, 6), 2);
    push_cmd(&mut cmds, sram_alu_cmd(0x4080, u, 1, 4, 2), 2);
    emit_store_f32(&mut cmds, 2, ch, u, 0, 6, false);
    emit_store_f32(&mut cmds, 2, ch, u, u, 2, true);

    let graph = build_graph(cmds, Vec::new(), 4 * 2 * ch, 4 * 2 * ch, 4 * 4 * ch, 3);
    let mut exp_a_minus_b = Vec::with_capacity(2 * ch);
    let mut alt_b_minus_a = Vec::with_capacity(2 * ch);
    for (&ai, &bi) in a.iter().zip(&b) {
        exp_a_minus_b.push(add24(t15(ai), -t15(bi)));
        alt_b_minus_a.push(add24(t15(bi), -t15(ai)));
    }
    for (&ai, &bi) in a.iter().zip(&b) {
        let s = add24(t15(ai), t15(bi));
        exp_a_minus_b.push(s);
        alt_b_minus_a.push(s);
    }

    Ok(ProbeCase {
        name: "dx_p2_02a_sram_sub_add".into(),
        probe_id: "DX-P2-02".into(),
        batch: "A",
        risk: "low",
        standard_valid: false,
        description: "SRAM ALU 0xC080 (Sub) into out[0..64] and 0x4080 (Add) into out[64..128]".into(),
        graph,
        input_shape: vec![1, 2 * ch],
        output_shape: vec![1, 2 * ch],
        input_f32,
        expected_f32: exp_a_minus_b,
        active_indices: Vec::new(),
        tol: 0.0,
        alternatives: vec![Hypothesis { label: "rhs_minus_src".into(), values: alt_b_minus_a, tol: 0.0 }],
    })
}

fn probe_02b_dual_pe_sram_alu() -> Result<ProbeCase, TargetError> {
    let ch = 64;
    let u = units(4 * ch); // 4 units per PE
    let a: Vec<f32> = (0..2 * ch).map(|i| (i as f32 - 40.0) * 0.25).collect();
    let w: Vec<f32> = (0..2 * ch).map(|i| 0.5 + (i % 13) as f32 * 0.25).collect();

    // OUTPUT: [0..8] output, [8..12] in0, [12..16] in1. WEIGHT: [0..4] W0, [4..8] W1.
    let mut cmds = Vec::new();
    emit_input_copy(&mut cmds, 0, 0, 2 * u, ch);
    emit_input_copy(&mut cmds, 1, u, 3 * u, ch);
    emit_prefetch(&mut cmds, 2, Some((2 * u, u, 0)), Some((0, u, 2)));
    emit_prefetch(&mut cmds, 2, Some((3 * u, u, 4)), Some((u, u, 6)));

    // Single dual-PE 0x2020 SRAM ALU command: PE0 (b0*b2->b1), PE1 (b4*b6->b5).
    let mut c = sram_alu_cmd(0x8080, u, 0, 2, 1);
    c.set_halves(170, u, 0);
    c.set(172, 1);
    c.set_halves(173, u, 0);
    c.set_halves(174, 1, 0);
    c.set(177, 0x8001_0004);
    c.set_halves(179, LANES as u32, 0);
    c.set(187, 0x41_0000);
    c.set(201, u);
    c.set(203, 4);
    c.set_bytes(205, [4, NO_EVENT, 5, 6]);
    c.set(210, 1);
    push_cmd(&mut cmds, c, 2);

    // Dual-PE store from bank 1 -> out[0..4] and bank 5 -> out[4..8].
    let mut st = Command::default();
    st.set(0, CLS_STORE);
    st.set_halves(94, (2 * ch) as u32, 0);
    st.set(120, NONE4);
    st.set(125, 2);
    store(&mut st, 139, u, 0, sram(1));
    st.set_halves(179, (2 * ch) as u32, 0);
    st.set(205, NONE4);
    st.set(210, 2);
    store(&mut st, 224, u, u, sram(5));
    push_cmd(&mut cmds, st, 2);

    let graph = build_graph(cmds, fp32_to_le_bytes(&w), 4 * 2 * ch, 4 * 2 * ch, 4 * 4 * ch, 3);
    let expected_f32: Vec<f32> = a.iter().zip(&w).map(|(&ai, &wi)| mul24(t15(ai), t15(wi))).collect();

    Ok(ProbeCase {
        name: "dx_p2_02b_dual_pe_sram_alu".into(),
        probe_id: "DX-P2-02".into(),
        batch: "A",
        risk: "low",
        standard_valid: false,
        description: "Dual-PE parallel SRAM ALU 0x8080 (PE0 b0*b2->b1, PE1 b4*b6->b5)".into(),
        graph,
        input_shape: vec![1, 2 * ch],
        output_shape: vec![1, 2 * ch],
        input_f32: a,
        expected_f32,
        active_indices: Vec::new(),
        tol: 0.0,
        alternatives: Vec::new(),
    })
}

fn probe_03a_linear_fused_res() -> Result<ProbeCase, TargetError> {
    let n = 64;
    let x: Vec<f32> = (0..n).map(|i| i as f32 - 30.0).collect();
    let r: Vec<f32> = (0..n).map(|i| 24.0 - (i as f32) * 0.5).collect();
    let mut input_f32 = Vec::with_capacity(2 * n);
    input_f32.extend_from_slice(&x);
    input_f32.extend_from_slice(&r);

    // Build via GraphBuilder: quantize x -> qx, r -> qr, then run linear and patch to 0x1_6280.
    let mut g = GraphBuilder::new(n);
    let inp = g.input_f32(2 * n)?;
    let tx = g.alloc_f32(n)?;
    let tr = g.alloc_f32(n)?;
    g.scale(inp.slice(0, n), 1.0, tx)?;
    g.scale(inp.slice(n, n), 1.0, tr)?;
    let qx = g.alloc_i8(n)?;
    let qr = g.alloc_i8(n)?;
    g.quant_act(tx, &Pwl::linear(1.0), qx, None)?;
    g.quant_act(tr, &Pwl::linear(1.0), qr, None)?;
    let q = identity_i8(n);
    let s = vec![1.0f32; n];
    let b = vec![0.0f32; n];
    let out = g.output();
    g.linear(qx, 1, &q, &s, &b, out)?;
    let mut graph = g.finish()?;

    // Patch the 0x2008 linear command to fused residual (w13=0x1_6280, w21=0.5, w126=qx, w134=qr, res_bank=3).
    let mut cmds = decode(&graph.rmap).map_err(|e| TargetError::Invalid(e.to_string()))?;
    let lin = cmds.iter_mut().find(|c| c.get(0) == CLS_LINEAR).expect("linear cmd");
    let [in_b, wt_b, out_b, _] = lin.get(120).to_le_bytes();
    let res_b = 3u8; // banks 0,1,2 are in,out,wt for 64x64 linear; bank 3 is free.
    assert!(in_b != res_b && wt_b != res_b && out_b != res_b);
    lin.set(13, 0x1_6280);
    lin.set_f32(21, 0.5);
    lin.set_bytes(120, [in_b, wt_b, out_b, res_b]);
    // Move INT8 input qx to second operand (w126..129), load INT8 residual qr on primary load (w134..138).
    lin.set(126, 0x0301_0001);
    lin.set(127, 1);
    lin.set(128, qx.at);
    lin.set(129, sram(u32::from(in_b)));
    lin.set(134, 0xC001_0001);
    lin.set(135, 1);
    lin.set(136, qr.at);
    lin.set(137, 1);
    lin.set(138, sram(u32::from(res_b)));
    graph.rmap = encode(&mut cmds, true);

    let qxv: Vec<i8> = x.iter().map(|&v| quantize_input(v, 1.0, 0.0)).collect();
    let qrv: Vec<i8> = r.iter().map(|&v| quantize_input(v, 1.0, 0.0)).collect();
    let expected_f32: Vec<f32> = qxv.iter().zip(&qrv).map(|(&a, &b)| add24(f32::from(a), mul24(0.5, f32::from(b)))).collect();
    let alt_no_res: Vec<f32> = qxv.iter().map(|&a| f32::from(a)).collect();
    let alt_unscaled_res: Vec<f32> = qxv.iter().zip(&qrv).map(|(&a, &b)| add24(f32::from(a), f32::from(b))).collect();

    Ok(ProbeCase {
        name: "dx_p2_03a_linear_fused_res".into(),
        probe_id: "DX-P2-03".into(),
        batch: "A",
        risk: "low",
        standard_valid: false,
        description: "0x2008 Linear with fused residual w13=0x1_6280, w21=0.5 (w126=qx, w134=qr)".into(),
        graph,
        input_shape: vec![1, 2 * n],
        output_shape: vec![1, n],
        input_f32,
        expected_f32,
        active_indices: Vec::new(),
        tol: 0.0,
        alternatives: vec![
            Hypothesis { label: "residual_ignored".into(), values: alt_no_res, tol: 0.0 },
            Hypothesis { label: "residual_unscaled".into(), values: alt_unscaled_res, tol: 0.0 },
        ],
    })
}

fn probe_03b_linear_fused_pwl() -> Result<ProbeCase, TargetError> {
    let n = 64;
    let pwl = silu_pwl();
    let input_f32: Vec<f32> = (0..n).map(|i| i as f32 - 32.0).collect();
    let q = identity_i8(n);
    let scale = vec![0.125f32; n];
    let bias = vec![0.0f32; n];

    let mut g = GraphBuilder::new(n);
    let xin = g.alloc_i8(n)?;
    g.input_flat(n, 1.0, 0.0, xin)?;
    let out = g.output();
    g.linear(xin, 1, &q, &scale, &bias, out)?;
    let mut graph = g.finish()?;

    let mut cmds = decode(&graph.rmap).map_err(|e| TargetError::Invalid(e.to_string()))?;
    let lin = cmds.iter_mut().find(|c| c.get(0) == CLS_LINEAR).expect("linear cmd");
    lin.set(13, 0x1_1280);
    pwl.write(lin);
    graph.rmap = encode(&mut cmds, true);

    let lin_out: Vec<f32> = input_f32.iter().map(|&x| mul24(0.125, f32::from(quantize_input(x, 1.0, 0.0)))).collect();
    let expected_f32: Vec<f32> = lin_out.iter().map(|&y| pwl_eval_fp24(&pwl, y)).collect();

    Ok(ProbeCase {
        name: "dx_p2_03b_linear_fused_pwl".into(),
        probe_id: "DX-P2-03".into(),
        batch: "A",
        risk: "low",
        standard_valid: true,
        description: "0x2008 Linear with fused PWL16 SiLU (w13=0x1_1280, w24..70 table)".into(),
        graph,
        input_shape: vec![1, n],
        output_shape: vec![1, n],
        input_f32,
        expected_f32,
        active_indices: Vec::new(),
        tol: 0.0,
        alternatives: vec![Hypothesis { label: "pwl_ignored_plain_linear".into(), values: lin_out, tol: 0.0 }],
    })
}

fn probe_04_pwl_exp(sqrt_mode: bool) -> Result<ProbeCase, TargetError> {
    let ch = 64;
    let u = units(4 * ch);
    // Log-spaced positive inputs covering [2^-10, 2^10] so low, middle, and high exponent ranges all fire.
    let input_f32: Vec<f32> = (0..ch)
        .map(|i| {
            let exp = -10.0 + (i as f32) * (20.0 / 63.0);
            t15(2.0f32.powf(exp))
        })
        .collect();
    // Base PWL covers [0.25, 4.0] = [2^-2, 2^2] (4 octaves, matching shift=8 so [2^-10, 2^10] maps in).
    let breaks: [f32; 15] = std::array::from_fn(|i| 2.0f32.powf(-2.0 + i as f32 * (4.0 / 14.0)));
    let pwl = if sqrt_mode { fit_pwl(breaks, f32::sqrt) } else { fit_pwl(breaks, |x| 1.0 / x) };
    // w74 LE bytes: [down, right, up, left]
    let w74 = if sqrt_mode {
        u32::from_le_bytes([4u8, (-8i8) as u8, (-4i8) as u8, 8u8])
    } else {
        u32::from_le_bytes([(-8i8) as u8, (-8i8) as u8, 8u8, 8u8])
    };

    let mut cmds = Vec::new();
    emit_input_copy(&mut cmds, 0, 0, u, ch);
    emit_prefetch(&mut cmds, 1, Some((u, u, 2)), None);
    let mut c = sram_alu_cmd(0x1080, u, 2, NO_EVENT, 6);
    pwl.write(&mut c);
    c.set(71, 1);
    c.set(72, c.get(38) >> 8);
    c.set(73, c.get(24) >> 8);
    c.set(74, w74);
    push_cmd(&mut cmds, c, 1);
    emit_store_f32(&mut cmds, 1, ch, u, 0, 6, true);

    let graph = build_graph(cmds, Vec::new(), 4 * ch, 4 * ch, 4 * 2 * ch, 2);
    let expected_f32: Vec<f32> = input_f32.iter().map(|&x| eval_pwl_exp_fp24(&pwl, w74, x)).collect();
    let alt_no_shift: Vec<f32> = input_f32.iter().map(|&x| pwl_eval_fp24(&pwl, x)).collect();

    Ok(ProbeCase {
        name: if sqrt_mode { "dx_p2_04b_pwl_exp_sqrt" } else { "dx_p2_04a_pwl_exp_recip" }.into(),
        probe_id: "DX-P2-04".into(),
        batch: "A",
        risk: "low",
        standard_valid: false,
        description: if sqrt_mode {
            "SRAM PWL16 with w71..74 exponent shift for sqrt(x) (w74=0x08fc_f804) over [2^-10, 2^10]"
        } else {
            "SRAM PWL16 with w71..74 exponent shift for 1/x (w74=0x0808_f8f8) over [2^-10, 2^10]"
        }
        .into(),
        graph,
        input_shape: vec![1, ch],
        output_shape: vec![1, ch],
        input_f32,
        expected_f32,
        active_indices: Vec::new(),
        tol: 0.0,
        alternatives: vec![Hypothesis { label: "w71_74_ignored_plain_pwl".into(), values: alt_no_shift, tol: 0.0 }],
    })
}

/// Exact FP24 host emulator for `TwoPlaneFfn` with `device_split = true`.
fn emulate_two_plane_ffn(m: &TwoPlaneFfn, x: &[f32]) -> Vec<f32> {
    let (d, f) = (m.d, m.f);
    let q_round = |v: f32| v.round_ties_even().clamp(-128.0, 127.0) as i8;
    let linear = |rows: usize, cols: usize, q: &[i8], s: &[f32], x_hi: &[i8], x_lo: &[i8]| -> Vec<f32> {
        let mut out = vec![0.0f32; rows];
        for r in 0..rows {
            let mut acc0 = 0i32;
            let mut acc1 = 0i32;
            for c in 0..cols {
                let w = i32::from(q[r * cols + c]);
                acc0 += i32::from(x_hi[c]) * w;
                acc1 += i32::from(x_lo[c]) * w;
            }
            let y0 = mul24(t15(s[r]), r15(acc0 as f32));
            let y1 = mul24(t15(s[r]), r15(acc1 as f32));
            out[r] = add24(y0, mul24(y1, t15(1.0 / m.k)));
        }
        out
    };
    let split = |v: &[f32]| -> (Vec<i8>, Vec<i8>) {
        let mut hi = Vec::with_capacity(v.len());
        let mut lo = Vec::with_capacity(v.len());
        for &val in v {
            let qh = q_round(pwl_eval_fp24(&Pwl::linear(1.0), val));
            let dq = mul24(f32::from(qh), -1.0);
            let rem = add24(t15(val), dq);
            let ql = q_round(pwl_eval_fp24(&Pwl::linear(m.k), rem));
            hi.push(qh);
            lo.push(ql);
        }
        (hi, lo)
    };
    let xs: Vec<f32> = x.iter().map(|&v| mul24(t15(v), t15(m.inv_x))).collect();
    let (x_hi, x_lo) = split(&xs);
    let gu = linear(2 * f, d, m.q13, m.s13, &x_hi, &x_lo);
    let p: Vec<f32> = (0..f).map(|i| mul24(pwl_eval_fp24(m.silu, gu[i]), gu[f + i])).collect();
    let (p_hi, p_lo) = split(&p);
    linear(d, f, m.q2, m.s2, &p_hi, &p_lo)
}

fn probe_05a_w2_nonzero_ffn() -> Result<ProbeCase, TargetError> {
    let (d, f) = (128, 256);
    // Deterministic nonzero weights on the W2 signed grid {-2, -1, 0, 1}.
    let q13: Vec<i8> = (0..2 * f * d).map(|i| ((i * 7 + i / 31) % 4) as i8 - 2).collect();
    let q2: Vec<i8> = (0..d * f).map(|i| ((i * 5 + i / 17) % 4) as i8 - 2).collect();
    let s13: Vec<f32> = (0..2 * f).map(|i| t15(0.015 + (i % 7) as f32 * 0.002)).collect();
    let s2: Vec<f32> = (0..d).map(|i| t15(0.012 + (i % 5) as f32 * 0.002)).collect();
    let silu = silu_pwl();
    let m = TwoPlaneFfn {
        d,
        f,
        k: 256.0,
        inv_x: 32.0,
        q13: &q13,
        s13: &s13,
        q2: &q2,
        s2: &s2,
        b13: None,
        b2: None,
        silu: &silu,
        device_split: true,
        down_split: 1,
        wbits: [2, 2],
    };
    let graph = two_plane_ffn(&m)?;
    let input_f32: Vec<f32> = (0..d).map(|i| t15(((i as f32) - 64.0) / 48.0)).collect();
    let expected_f32 = emulate_two_plane_ffn(&m, &input_f32);
    assert!(expected_f32.iter().any(|&v| v.abs() > 0.1), "nonzero W2 FFN output required");

    Ok(ProbeCase {
        name: "dx_p2_05a_w2_nonzero_ffn".into(),
        probe_id: "DX-P2-05".into(),
        batch: "A",
        risk: "low",
        standard_valid: true,
        description: "Two-plane FFN (d=128, f=256) packed at W2 on both W13 and W2 with nonzero outputs".into(),
        graph,
        input_shape: vec![1, d],
        output_shape: vec![1, d],
        input_f32,
        expected_f32,
        active_indices: Vec::new(),
        tol: 1e-3,
        alternatives: vec![Hypothesis { label: "all_zero_w2_bug".into(), values: vec![0.0; d], tol: 1e-6 }],
    })
}

fn probe_05b_asym_pe_w4_w6() -> Result<ProbeCase, TargetError> {
    let (k, n) = (128, 128);
    // PE0 rows [0..64] in W4 [-8..7]; PE1 rows [64..128] in W6 [-32..31] using values outside W4.
    let mut q = vec![0i8; n * k];
    for r in 0..64 {
        for c in 0..k {
            q[r * k + c] = ((r * 3 + c * 5) % 16) as i8 - 8;
        }
    }
    for r in 64..128 {
        for c in 0..k {
            let v = ((r * 7 + c * 11) % 64) as i8 - 32;
            q[r * k + c] = if (-8..=7).contains(&v) { v.signum().max(1) * 24 } else { v };
        }
    }
    let scale = vec![0.01f32; n];
    let bias = vec![0.0f32; n];
    let input_f32: Vec<f32> = (0..k).map(|i| (i % 31) as f32 - 15.0).collect();

    let p = m1a::plan(LinearSpec { k, n, flat_input: true })?;
    assert_eq!((p.pe0.len(), p.pe0[0], p.pe1[0]), (1, 64, 64));
    let mut cmds = m1a::commands(&p, 1.0, 0.0);
    let mut weight = m1a::pack_weights(&p, &q, &scale, &bias)?;

    // Pack PE0 tile in-place at 4 bits (field=2) and PE1 tile in-place at 6 bits (field=3).
    let lin = cmds.iter_mut().find(|c| c.get(0) == CLS_LINEAR).expect("linear");
    let src0 = lin.get(132) as usize * UNIT;
    let len0 = lin.high(131) as usize * UNIT;
    let raw0: Vec<i8> = weight[src0..src0 + len0].iter().map(|&b| b as i8).collect();
    let p0 = m1a_pack::pack_rows(&raw0, 4);
    weight[src0..src0 + p0.len()].copy_from_slice(&p0);
    weight[src0 + p0.len()..src0 + len0].fill(0);
    let u0 = (p0.len() / UNIT) as u32;
    lin.set_halves(131, u0, u0);
    lin.set(125, (lin.get(125) & !0xF0) | (2 << 4));

    let src1 = lin.get(217) as usize * UNIT;
    let len1 = lin.high(216) as usize * UNIT;
    let raw1: Vec<i8> = weight[src1..src1 + len1].iter().map(|&b| b as i8).collect();
    let p1 = m1a_pack::pack_rows(&raw1, 6);
    weight[src1..src1 + p1.len()].copy_from_slice(&p1);
    weight[src1 + p1.len()..src1 + len1].fill(0);
    let u1 = (p1.len() / UNIT) as u32;
    lin.set_halves(216, u1, u1);
    lin.set(210, (lin.get(210) & !0xF0) | (3 << 4));

    let rmap = encode(&mut cmds, true);
    let graph = NpuGraph {
        memory: vec![
            MemRegion { name: "RMAP", size: rmap.len() },
            MemRegion { name: "WEIGHT", size: weight.len() },
            MemRegion { name: "INPUT", size: p.input_bytes() },
            MemRegion { name: "OUTPUT", size: p.output_arena_bytes() },
            MemRegion { name: "TEMP", size: 0 },
        ],
        commands: cmds.len(),
        layers: p.layer_count(),
        input: TensorLayout {
            shape_encoded: vec![1, k],
            align_unit: 64,
            transpose: None,
            size: p.input_bytes(),
            name_encoded: "%arg0",
            region: "INPUT",
            formatted: None,
        },
        output: TensorLayout {
            shape_encoded: vec![1, n],
            align_unit: 64,
            transpose: None,
            size: p.out_fp32_bytes(),
            name_encoded: "%7",
            region: "OUTPUT",
            formatted: None,
        },
        rmap,
        weight,
        own_lowering: Some("phase-2 asym PE0=W4 PE1=W6 probe"),
    };

    let qx: Vec<i8> = input_f32.iter().map(|&v| quantize_input(v, 1.0, 0.0)).collect();
    let expected_f32: Vec<f32> = (0..n)
        .map(|r| {
            let acc: i32 = (0..k).map(|c| i32::from(qx[c]) * i32::from(q[r * k + c])).sum();
            mul24(t15(scale[r]), r15(acc as f32))
        })
        .collect();

    Ok(ProbeCase {
        name: "dx_p2_05b_asym_pe_w4_w6".into(),
        probe_id: "DX-P2-05".into(),
        batch: "A",
        risk: "low",
        standard_valid: true,
        description: "128x128 0x2008 linear with PE0 packed at W4 and PE1 packed at W6 in one command".into(),
        graph,
        input_shape: vec![1, k],
        output_shape: vec![1, n],
        input_f32,
        expected_f32,
        active_indices: Vec::new(),
        tol: 0.0,
        alternatives: Vec::new(),
    })
}

/// Build a 2-op CNN graph: `op0` (INT8 output) -> `op1` (1x1 identity FP32 readback),
/// returning the compiled `NpuGraph` and exact FP24 expected output in HWC (`[ho*wo*n]`).
fn build_cnn_with_readback(
    op0: Op,
    in_img: Image,
    mid_img: Image,
    out_img: Image,
    input_nchw: &[f32],
) -> Result<(NpuGraph, Vec<f32>), TargetError> {
    let n = mid_img.c;
    let id_conv = Conv {
        x: 1,
        y: 2,
        spec: ConvSpec { c: n, n, h: mid_img.h, w: mid_img.w, k: 1, s: 1, depthwise: false },
        q: identity_i8(n),
        scale: vec![1.0; n],
        bias: vec![0.0; n],
        act: ConvAct::None,
        residual: None,
        post_add: false,
        int8_out: false,
        gap: false,
    };
    let g = CnnGraph {
        images: vec![in_img, mid_img, out_img],
        inv: 1.0,
        off: 0.0,
        ops: vec![op0, Op::Conv(Box::new(id_conv))],
        rgb: false,
        bytes_in: false,
        im2col: None,
        resident: false,
        outputs: Vec::new(),
    };
    let npu = m1a_cnn::compile(&g)?;
    let exp_nchw = m1a_cnn::emulate(&g, input_nchw)?;
    Ok((npu, exp_nchw))
}

fn probe_05c_conv_int8_w4() -> Result<ProbeCase, TargetError> {
    let (c, n, h, w) = (64, 64, 4, 4);
    let q0: Vec<i8> = (0..n * 9 * c).map(|i| ((i * 5 + i / 23) % 16) as i8 - 8).collect();
    let s0 = vec![0.02f32; n];
    let b0 = vec![0.0f32; n];
    let input_nchw: Vec<f32> = (0..c * h * w).map(|i| ((i % 29) as f32) - 14.0).collect();

    let op0 = Op::Conv(Box::new(Conv {
        x: 0,
        y: 1,
        spec: ConvSpec { c, n, h, w, k: 3, s: 1, depthwise: false },
        q: q0,
        scale: s0,
        bias: b0,
        act: ConvAct::None,
        residual: None,
        post_add: false,
        int8_out: true,
        gap: false,
    }));
    let img = Image { c, h, w, scale: 1.0, zp: 0.0, parent: None, fp32: false };
    let out_img = Image { c: n, h, w, scale: 1.0, zp: 0.0, parent: None, fp32: true };
    let (mut graph, exp_nchw) = build_cnn_with_readback(op0, img.clone(), img, out_img, &input_nchw)?;

    // Pack the 0x808 Conv2D tile in-place at W4 (width field = 2).
    let mut cmds = decode(&graph.rmap).map_err(|e| TargetError::Invalid(e.to_string()))?;
    let conv = cmds.iter_mut().find(|cmd| cmd.get(0) == CLS_CONV_INT8).expect("0x808 conv");
    let src = conv.get(132) as usize * UNIT;
    let len = conv.high(131) as usize * UNIT;
    let raw: Vec<i8> = graph.weight[src..src + len].iter().map(|&b| b as i8).collect();
    let packed = m1a_pack::pack_rows(&raw, 4);
    graph.weight[src..src + packed.len()].copy_from_slice(&packed);
    graph.weight[src + packed.len()..src + len].fill(0);
    let pu = (packed.len() / UNIT) as u32;
    conv.set_halves(131, pu, pu);
    conv.set(125, (conv.get(125) & !0xF0) | (2 << 4));
    graph.rmap = encode(&mut cmds, true);

    Ok(ProbeCase {
        name: "dx_p2_05c_conv_int8_w4".into(),
        probe_id: "DX-P2-05".into(),
        batch: "A",
        risk: "low",
        standard_valid: false,
        description: "0x808 INT8-output 3x3 Conv2D (64->64, 4x4) with W4 packed weights".into(),
        graph,
        input_shape: vec![1, c, h, w],
        output_shape: vec![1, n, h, w],
        input_f32: input_nchw,
        expected_f32: exp_nchw,
        active_indices: Vec::new(),
        tol: 0.0,
        alternatives: Vec::new(),
    })
}

fn probe_06_quant_boundary(ch: usize, name: &str) -> Result<ProbeCase, TargetError> {
    let input_f32: Vec<f32> = (0..ch).map(|i| ((i % 127) as f32) - 63.0).collect();
    let mut g = GraphBuilder::new(ch);
    let inp = g.input_f32(ch)?;
    let tf = g.alloc_f32(ch)?;
    let qi = g.alloc_i8(ch)?;
    g.scale(inp, 1.0, tf)?;
    g.quant_act(tf, &Pwl::linear(1.0), qi, None)?;
    let out = g.output();
    g.dequant(qi, 1.0, 0.0, out)?;
    let mut graph = g.finish()?;
    ensure_nonempty_weight(&mut graph);
    let expected_f32: Vec<f32> = input_f32.iter().map(|&v| f32::from(quantize_input(v, 1.0, 0.0))).collect();

    Ok(ProbeCase {
        name: name.into(),
        probe_id: "DX-P2-06".into(),
        batch: "A",
        risk: "low",
        standard_valid: true,
        description: format!("0x820 quant_act + 0x2008 dequant 16-bit channel boundary test (ch={ch}, {ch:#x})"),
        graph,
        input_shape: vec![1, ch],
        output_shape: vec![1, ch],
        input_f32,
        expected_f32,
        active_indices: Vec::new(),
        tol: 0.0,
        alternatives: Vec::new(),
    })
}

fn probe_06c_quant_clamp_int4() -> Result<ProbeCase, TargetError> {
    let ch = 64;
    let input_f32: Vec<f32> = (0..ch).map(|i| i as f32 - 32.0).collect();
    let mut g = GraphBuilder::new(ch);
    let inp = g.input_f32(ch)?;
    let tf = g.alloc_f32(ch)?;
    let qi = g.alloc_i8(ch)?;
    g.scale(inp, 1.0, tf)?;
    g.quant_act(tf, &Pwl::linear(1.0), qi, None)?;
    let out = g.output();
    g.dequant(qi, 1.0, 0.0, out)?;
    let mut graph = g.finish()?;
    ensure_nonempty_weight(&mut graph);

    // Patch w[14]=7, w[15]=-8 (INT4 signed clamp) on the 0x820 quantizer command.
    let mut cmds = decode(&graph.rmap).map_err(|e| TargetError::Invalid(e.to_string()))?;
    let qcmd = cmds.iter_mut().find(|c| c.get(0) == CLS_INPUT_CONVERT).expect("quant cmd");
    qcmd.set(14, 7);
    qcmd.set(15, (-8i32) as u32);
    graph.rmap = encode(&mut cmds, true);

    let expected_f32: Vec<f32> = input_f32.iter().map(|&v| v.round_ties_even().clamp(-8.0, 7.0)).collect();
    let alt_i8: Vec<f32> = input_f32.iter().map(|&v| f32::from(quantize_input(v, 1.0, 0.0))).collect();

    Ok(ProbeCase {
        name: "dx_p2_06c_quant_clamp_int4".into(),
        probe_id: "DX-P2-06".into(),
        batch: "A",
        risk: "low",
        standard_valid: true,
        description: "0x820 quantizer custom clamp w14=7, w15=-8 (INT4 output grid)".into(),
        graph,
        input_shape: vec![1, ch],
        output_shape: vec![1, ch],
        input_f32,
        expected_f32,
        active_indices: Vec::new(),
        tol: 0.0,
        alternatives: vec![Hypothesis { label: "clamp_ignored_full_int8".into(), values: alt_i8, tol: 0.0 }],
    })
}

fn probe_06d_conv_leaky_relu() -> Result<ProbeCase, TargetError> {
    let (c, n, h, w) = (64, 64, 4, 4);
    let input_nchw: Vec<f32> = (0..c * h * w)
        .map(|i| {
            let ch = i / (h * w);
            (ch as f32) - 32.0
        })
        .collect();
    let op0 = Op::Conv(Box::new(Conv {
        x: 0,
        y: 1,
        spec: ConvSpec { c, n, h, w, k: 1, s: 1, depthwise: false },
        q: identity_i8(n),
        scale: vec![1.0; n],
        bias: vec![0.0; n],
        act: ConvAct::Relu { floor: 0.0 },
        residual: None,
        post_add: false,
        int8_out: true,
        gap: false,
    }));
    let img = Image { c, h, w, scale: 1.0, zp: 0.0, parent: None, fp32: false };
    let out_img = Image { c: n, h, w, scale: 1.0, zp: 0.0, parent: None, fp32: true };
    let (mut graph, relu_nchw) = build_cnn_with_readback(op0, img.clone(), img, out_img, &input_nchw)?;

    // Switch ReLU (0x400) -> LeakyReLU (0x800) in w13, put alpha=0.25 in w22 (and 0.5 in w23 to distinguish).
    let mut cmds = decode(&graph.rmap).map_err(|e| TargetError::Invalid(e.to_string()))?;
    let conv = cmds.iter_mut().find(|cmd| cmd.get(0) == CLS_CONV_INT8).expect("0x808 conv");
    conv.set(13, (conv.get(13) & !0xC00) | 0x800);
    conv.set_f32(22, 0.25);
    conv.set_f32(23, 0.5);
    graph.rmap = encode(&mut cmds, true);

    let lrelu_of = |alpha: f32| -> Vec<f32> {
        input_nchw
            .iter()
            .map(|&v| {
                let y = if v < 0.0 { mul24(t15(v), alpha) } else { t15(v) };
                y.round_ties_even().clamp(-128.0, 127.0)
            })
            .collect()
    };

    Ok(ProbeCase {
        name: "dx_p2_06d_conv_leaky_relu".into(),
        probe_id: "DX-P2-06".into(),
        batch: "A",
        risk: "low",
        standard_valid: true,
        description: "0x808 Conv2D LeakyReLU flag w13|=0x800 with alpha=0.25 in w22, 0.5 in w23".into(),
        graph,
        input_shape: vec![1, c, h, w],
        output_shape: vec![1, n, h, w],
        input_f32: input_nchw.clone(),
        expected_f32: lrelu_of(0.25),
        active_indices: Vec::new(),
        tol: 0.0,
        alternatives: vec![
            Hypothesis { label: "alpha_from_w23_0p5".into(), values: lrelu_of(0.5), tol: 0.0 },
            Hypothesis { label: "plain_relu".into(), values: relu_nchw, tol: 0.0 },
            Hypothesis { label: "plain_linear".into(), values: input_nchw, tol: 0.0 },
        ],
    })
}

// ----------------------------------------------------------------------------- Batch B probes (medium risk)

fn probe_07_reduce_op(op: u32) -> Result<ProbeCase, TargetError> {
    let ch = 64;
    let u = units(4 * ch); // 4 units
    // Ramp with unique max (+42.0 at idx 37), unique min (-19.0 at idx 11), nonzero sum/mean/sq.
    let mut input_f32: Vec<f32> = (0..ch).map(|i| ((i as f32) * 0.5) - 10.0).collect();
    input_f32[11] = -19.0;
    input_f32[37] = 42.0;

    // OUTPUT: [0..1] reduced output unit (16 floats), [1..5] input scratch.
    // Pre-fill dst bank 0 with REDUCE_SENTINEL from WEIGHT to separate no-op from explicit 0.0 or multi-lane writes.
    let sentinel = vec![REDUCE_SENTINEL; 16];
    let mut cmds = Vec::new();
    emit_input_copy(&mut cmds, 0, 0, 1, ch);
    emit_prefetch(&mut cmds, 1, Some((1, u, 6)), Some((0, 1, 0)));
    push_cmd(&mut cmds, sram_reduce_cmd(op, u, 1, 6, 0), 1);
    emit_store_f32(&mut cmds, 1, 16, 1, 0, 0, true);

    let graph = build_graph(cmds, fp32_to_le_bytes(&sentinel), 4 * ch, 4 * 16, 4 * (16 + ch), 2);
    let sum_v = fp24_reduce_sum(&input_f32);
    let max_v = input_f32.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let min_v = input_f32.iter().copied().fold(f32::INFINITY, f32::min);
    let absmax_v = input_f32.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let mean_v = mul24(sum_v, t15(1.0 / ch as f32));
    let sum_sq_v = fp24_reduce_sum(&input_f32.iter().map(|&v| mul24(t15(v), t15(v))).collect::<Vec<_>>());
    let vec_first = |v: f32| {
        let mut o = vec![REDUCE_SENTINEL; 16];
        o[0] = v;
        o
    };

    Ok(ProbeCase {
        name: format!("dx_p2_07_red_op{op}"),
        probe_id: "DX-P2-07".into(),
        batch: "B",
        risk: if op == 4 { "low" } else { "medium" },
        standard_valid: false,
        description: format!("0x2020 SRAM reduction w121 op={op} (op=4 is proven FP24 sum control)"),
        graph,
        input_shape: vec![1, ch],
        output_shape: vec![1, 16],
        input_f32: input_f32.clone(),
        expected_f32: vec_first(if op == 4 { sum_v } else { max_v }),
        active_indices: vec![0],
        tol: 1e-3,
        alternatives: vec![
            Hypothesis { label: "sum".into(), values: vec_first(sum_v), tol: 1e-2 },
            Hypothesis { label: "max".into(), values: vec_first(max_v), tol: 1e-4 },
            Hypothesis { label: "min".into(), values: vec_first(min_v), tol: 1e-4 },
            Hypothesis { label: "absmax".into(), values: vec_first(absmax_v), tol: 1e-4 },
            Hypothesis { label: "mean".into(), values: vec_first(mean_v), tol: 1e-3 },
            Hypothesis { label: "sum_sq".into(), values: vec_first(sum_sq_v), tol: 1.0 },
            Hypothesis { label: "argmax_f32_37".into(), values: vec_first(37.0), tol: 0.0 },
            Hypothesis { label: "noop_unchanged_sentinel".into(), values: vec_first(REDUCE_SENTINEL), tol: 0.0 },
            Hypothesis { label: "zero".into(), values: vec_first(0.0), tol: 0.0 },
            Hypothesis { label: "first_elem".into(), values: vec_first(input_f32[0]), tol: 0.0 },
        ],
    })
}

fn probe_07_reduce_rows32() -> Result<ProbeCase, TargetError> {
    let rows = 32usize;
    let row_ch = 16usize; // 1 unit per row
    let total = rows * row_ch; // 512 FP32 = 32 units
    let input_f32: Vec<f32> = (0..total)
        .map(|i| {
            let r = i / row_ch;
            let c = i % row_ch;
            t15((r as f32 + 1.0) * 0.25 + c as f32 * 0.125)
        })
        .collect();

    // OUTPUT: [0..2] 32 row sums (2 units), [2..34] input scratch (32 units).
    let mut cmds = Vec::new();
    emit_input_copy(&mut cmds, 0, 0, 2, total);
    emit_prefetch(&mut cmds, 1, Some((2, 32, 6)), None);
    push_cmd(&mut cmds, sram_reduce_cmd(4, 1, rows as u32, 6, 0), 1);
    emit_store_f32(&mut cmds, 1, rows, 2, 0, 0, true);

    let graph = build_graph(cmds, Vec::new(), 4 * total, 4 * rows, 4 * (rows + total), 2);
    let expected_f32: Vec<f32> = (0..rows).map(|r| fp24_reduce_sum(&input_f32[r * row_ch..(r + 1) * row_ch])).collect();

    Ok(ProbeCase {
        name: "dx_p2_07_red_rows32".into(),
        probe_id: "DX-P2-07".into(),
        batch: "B",
        risk: "medium",
        standard_valid: false,
        description: "0x2020 SRAM sum reduction with rows=32 (testing beyond 16-row validator cap)".into(),
        graph,
        input_shape: vec![1, total],
        output_shape: vec![1, rows],
        input_f32,
        expected_f32,
        active_indices: Vec::new(),
        tol: 1e-2,
        alternatives: Vec::new(),
    })
}

fn probe_08a_pool1d_max() -> Result<ProbeCase, TargetError> {
    let (c, h, w) = (64, 2, 8);
    // Construct valid 2x2 s=1 p=0 MaxPool graph first, then mutate window to 1x4 (kh=1, kw=4, w11=4).
    let input_nchw: Vec<f32> = (0..c * h * w)
        .map(|i| {
            let ch = i / (h * w);
            let y = (i % (h * w)) / w;
            let x = i % w;
            ((ch as i32 % 17) - 8 + (y as i32) * 10 + ((x * 7 + ch) % 13) as i32) as f32
        })
        .collect();

    let (ho, wo) = (2usize, 5usize);
    let pool_op = Op::Pool(Pool { x: 0, y: 1, kind: PoolKind::Max, k: 4, s: 1, p: 0 });
    // Build command manually on a 2x8 -> 2x5 layout (since pool_plan assumes square k x k).
    let in_img = Image { c, h, w, scale: 1.0, zp: 0.0, parent: None, fp32: false };
    let mid_img = Image { c, h: ho, w: wo, scale: 1.0, zp: 0.0, parent: None, fp32: false };
    let out_img = Image { c, h: ho, w: wo, scale: 1.0, zp: 0.0, parent: None, fp32: true };

    // Use a baseline valid square k=1 pool shape (h=2, w=8 -> 2x8), wait: we need ho=2, wo=5!
    // Build input_convert + store_input + patched pool_command + pool_store + 1x1 identity FP32 conv cleanly.
    let _ = (pool_op, in_img, mid_img, out_img);
    let in_plan = m1a_conv::input_plan(c, h, w)?;
    let out_conv_plan = m1a_conv::conv_plan_with(ConvSpec { c, n: c, h: ho, w: wo, k: 1, s: 1, depthwise: false }, false, false)?;
    let out_fp32_u = (ho * wo * c * 4 / UNIT) as u32;
    let in_i8_u = (h * w * c / UNIT) as u32;
    let mid_i8_u = (ho * wo * c / UNIT) as u32;
    let in_at = out_fp32_u;
    let mid_at = in_at + in_i8_u;

    let mut cmds = Vec::new();
    cmds.push(m1a_conv::input_convert(&in_plan, 1.0, 0.0));
    cmds.push(m1a_conv::store_input_at(&in_plan, in_at));

    let pp = m1a_cnn::PoolPlan { cp: c, h, w, ho, wo, out_rows: [(0, 1), (1, 2)], in_rows: [(0, 1), (1, 2)], banks: [0, 1, 2, 3] };
    let mut pcmd = m1a_cnn::pool_command(&pp, &Pool { x: 0, y: 1, kind: PoolKind::Max, k: 1, s: 1, p: 0 }, 2, in_at, -128);
    // Patch to 1x4 horizontal window: kh=1, kw=4, window size=4.
    pcmd.set(11, 4);
    for pe in 0..2 {
        let o = 85 * pe;
        pcmd.set(99 + o, (1 << 16) | (1 << 11) | (4 << 6));
    }
    cmds.push(pcmd);

    // Store mid INT8 image from banks 1 and 3 -> mid_at.
    let mut pst = Command::default();
    pst.set(0, CLS_STORE_INPUT);
    pst.set_halves(2, 2, 0);
    for pe in 0..2 {
        let o = 85 * pe;
        pst.set(94 + o, (c as u32) << 16);
        pst.set(120 + o, NONE4);
        pst.set(125 + o, 2);
        pst.set_halves(139 + o, 0x4001, wo as u32);
        pst.set(140 + o, wo as u32);
        pst.set(141 + o, mid_at + (pe * wo) as u32);
        pst.set(142 + o, wo as u32);
        pst.set(143 + o, sram(pp.banks[2 * pe + 1]));
    }
    cmds.push(pst);

    // 1x1 identity FP32 conv reading mid_at -> out_at=0.
    let q_id = identity_i8(c);
    let s_id = vec![1.0f32; c];
    let b_id = vec![0.0f32; c];
    let weight = m1a_conv::pack_conv_weights(&out_conv_plan, &crate::ConvData { q: &q_id, scale: &s_id, bias: &b_id, inv: 1.0, off: 0.0 })?;
    let io = m1a_conv::ConvIo {
        layer: 3,
        input_at: mid_at,
        out_at: 0,
        int8_out: false,
        pad_code: 0,
        weight_src: (c / 8) as u32,
        scale_src: 0,
        bias_src: (c / 16) as u32,
        act: ConvAct::None,
        residual: None,
        post_add: false,
    };
    cmds.push(m1a_conv::conv_command(&out_conv_plan, &io, None));
    cmds.push(m1a_conv::store_f32(&out_conv_plan, 3, 0));

    for (idx, cmd) in cmds.iter_mut().enumerate() {
        cmd.set_halves(2, cmd.high(2), idx as u32);
    }
    let rmap = encode(&mut cmds, true);
    let graph = NpuGraph {
        memory: vec![
            MemRegion { name: "RMAP", size: rmap.len() },
            MemRegion { name: "WEIGHT", size: weight.len() },
            MemRegion { name: "INPUT", size: 4 * h * w * c },
            MemRegion { name: "OUTPUT", size: (mid_at + mid_i8_u) as usize * UNIT },
            MemRegion { name: "TEMP", size: 0 },
        ],
        commands: cmds.len(),
        layers: 4,
        input: TensorLayout {
            shape_encoded: vec![1, h, w, c],
            align_unit: 64,
            transpose: Some("CHANNEL_FIRST_TO_LAST"),
            size: 4 * h * w * c,
            name_encoded: "%arg0",
            region: "INPUT",
            formatted: None,
        },
        output: TensorLayout {
            shape_encoded: vec![1, ho, wo, c],
            align_unit: 16,
            transpose: Some("CHANNEL_LAST_TO_FIRST"),
            size: 4 * ho * wo * c,
            name_encoded: "%out",
            region: "OUTPUT",
            formatted: None,
        },
        rmap,
        weight,
        own_lowering: Some("phase-2 1D 1x4 MaxPool probe"),
    };

    let qin: Vec<i8> = input_nchw.iter().map(|&v| quantize_input(v, 1.0, 0.0)).collect();
    let mut exp_nchw = vec![0.0f32; c * ho * wo];
    for ch in 0..c {
        for y in 0..ho {
            for x in 0..wo {
                let m = (0..4).map(|kx| qin[ch * h * w + y * w + x + kx]).max().unwrap();
                exp_nchw[ch * ho * wo + y * wo + x] = f32::from(m);
            }
        }
    }

    Ok(ProbeCase {
        name: "dx_p2_08a_pool1d_max".into(),
        probe_id: "DX-P2-08".into(),
        batch: "B",
        risk: "medium",
        standard_valid: true,
        description: "0x808 non-square 1x4 MaxPool (h=2, w=8 -> 2x5, c=64) for 1D max/argmax fallback".into(),
        graph,
        input_shape: vec![1, c, h, w],
        output_shape: vec![1, c, ho, wo],
        input_f32: input_nchw,
        expected_f32: exp_nchw,
        active_indices: Vec::new(),
        tol: 0.0,
        alternatives: Vec::new(),
    })
}

fn probe_08b_rope_d0_swap() -> Result<ProbeCase, TargetError> {
    // 4 heads x hd=64 = 256 FP32 = 16 units; each half = 32 FP32 = 2 units (exact 64B alignment).
    let heads = 4usize;
    let hd = 64usize;
    let half = hd / 2;
    let ch = heads * hd; // 256
    let u = units(4 * ch); // 16 units
    let input_f32: Vec<f32> = (0..ch).map(|i| t15(((i as f32) - 120.0) * 0.125)).collect();
    let mut cos_w = vec![0.0f32; ch];
    let mut ssin_w = vec![0.0f32; ch];
    for h in 0..heads {
        for j in 0..half {
            let theta = ((h * half + j + 1) as f32) * 0.09;
            let c = t15(theta.cos());
            let s = t15(theta.sin());
            cos_w[h * hd + j] = c;
            cos_w[h * hd + half + j] = c;
            ssin_w[h * hd + j] = -s; // lo slot gets -hi * sin
            ssin_w[h * hd + half + j] = s; // hi slot gets +lo * sin
        }
    }
    let mut weight = fp32_to_le_bytes(&cos_w);
    weight.extend_from_slice(&fp32_to_le_bytes(&ssin_w));

    // OUTPUT: [0..16] output, [16..32] input copy.
    // SRAM: bank 1 = x, bank 2 = swapped [hi, lo], bank 4 = cos, bank 5 = [-sin, +sin], bank 6 = x*cos, bank 7 = swap*ssin, bank 0 = rope.
    let mut cmds = Vec::new();
    emit_input_copy(&mut cmds, 0, 0, u, ch);
    emit_prefetch(&mut cmds, 1, Some((u, u, 1)), Some((0, u, 4)));
    emit_prefetch(&mut cmds, 1, None, Some((u, u, 5)));
    // Two 0xD0 2D strided SRAM copies: swap [lo, hi] -> [hi, lo] across all 4 heads.
    emit_d0_copy(&mut cmds, 1, heads as u32, 2, (4, sram(1) + 2), (4, sram(2)));
    emit_d0_copy(&mut cmds, 1, heads as u32, 2, (4, sram(1)), (4, sram(2) + 2));
    push_cmd(&mut cmds, sram_alu_cmd(0x8080, u, 1, 4, 6), 1);
    push_cmd(&mut cmds, sram_alu_cmd(0x8080, u, 2, 5, 7), 1);
    push_cmd(&mut cmds, sram_alu_cmd(0x4080, u, 6, 7, 0), 1);
    emit_store_f32(&mut cmds, 1, ch, u, 0, 0, true);

    let graph = build_graph(cmds, weight, 4 * ch, 4 * ch, 4 * 2 * ch, 2);
    let mut expected_f32 = vec![0.0f32; ch];
    for h in 0..heads {
        for j in 0..half {
            let xlo = t15(input_f32[h * hd + j]);
            let xhi = t15(input_f32[h * hd + half + j]);
            let c = t15(cos_w[h * hd + j]);
            let ms = t15(ssin_w[h * hd + j]);
            let ps = t15(ssin_w[h * hd + half + j]);
            expected_f32[h * hd + j] = add24(mul24(xlo, c), mul24(xhi, ms));
            expected_f32[h * hd + half + j] = add24(mul24(xhi, c), mul24(xlo, ps));
        }
    }

    Ok(ProbeCase {
        name: "dx_p2_08b_rope_d0_swap".into(),
        probe_id: "DX-P2-08".into(),
        batch: "B",
        risk: "medium",
        standard_valid: false,
        description: "Zero-matmul on-NPU RoPE (4 heads x hd=64) via two 0xD0 SRAM swaps + 0x8080/0x4080".into(),
        graph,
        input_shape: vec![1, ch],
        output_shape: vec![1, ch],
        input_f32,
        expected_f32,
        active_indices: Vec::new(),
        tol: 0.0,
        alternatives: Vec::new(),
    })
}

fn probe_09a_bcast_multirow() -> Result<ProbeCase, TargetError> {
    let rows = 8usize;
    let row_ch = 64usize;
    let row_u = units(4 * row_ch); // 4 units
    let ch = rows * row_ch; // 512
    let u = units(4 * ch); // 32 units
    let input_f32: Vec<f32> = (0..ch)
        .map(|i| {
            let r = i / row_ch;
            let c = i % row_ch;
            t15((r as f32 + 1.0) * 0.25 + ((c % 11) as f32 - 5.0) * 0.125)
        })
        .collect();

    let mut cmds = Vec::new();
    emit_input_copy(&mut cmds, 0, 0, u, ch);
    emit_prefetch(&mut cmds, 1, Some((u, u, 1)), None);
    // Reduce 8 rows of 64 FP32 -> 8 scalar row sums in bank 0.
    push_cmd(&mut cmds, sram_reduce_cmd(4, row_u, rows as u32, 1, 0), 1);
    // Multiply each row by its reduced scalar using w[75] broadcast (no w[87]=1).
    let mut bcast = sram_alu_cmd(0x8080, u, 1, 0, 6);
    bcast.set(87, 0);
    bcast.set(88, 0);
    bcast.set(89, 0);
    bcast.set(75, (1 << 24) | (row_u << 16) | row_ch as u32);
    push_cmd(&mut cmds, bcast, 1);
    emit_store_f32(&mut cmds, 1, ch, u, 0, 6, true);

    let graph = build_graph(cmds, Vec::new(), 4 * ch, 4 * ch, 4 * 2 * ch, 2);
    let mut expected_f32 = Vec::with_capacity(ch);
    for r in 0..rows {
        let s = fp24_reduce_sum(&input_f32[r * row_ch..(r + 1) * row_ch]);
        for c in 0..row_ch {
            expected_f32.push(mul24(t15(input_f32[r * row_ch + c]), s));
        }
    }

    Ok(ProbeCase {
        name: "dx_p2_09a_bcast_multirow".into(),
        probe_id: "DX-P2-09".into(),
        batch: "B",
        risk: "medium",
        standard_valid: false,
        description: "Multi-row SRAM sum reduction (8x64) + w75 per-row scalar broadcast multiply".into(),
        graph,
        input_shape: vec![1, ch],
        output_shape: vec![1, ch],
        input_f32,
        expected_f32,
        active_indices: Vec::new(),
        tol: 1e-2,
        alternatives: Vec::new(),
    })
}

fn probe_09b_pe1_reduction() -> Result<ProbeCase, TargetError> {
    let ch = 64usize;
    let u = units(4 * ch); // 4 units per PE
    let input_f32: Vec<f32> = (0..2 * ch).map(|i| t15((i as f32) * 0.25 - 10.0)).collect();

    // OUTPUT: [0..2] two 16-float slots (PE0 sum at 0, PE1 sum at 16), [2..6] in0, [6..10] in1.
    let sentinel = vec![REDUCE_SENTINEL; 16];
    let mut cmds = Vec::new();
    emit_input_copy(&mut cmds, 0, 0, 2, ch);
    emit_input_copy(&mut cmds, 1, u, 2 + u, ch);
    emit_prefetch(&mut cmds, 2, Some((2, u, 1)), Some((0, 1, 0)));
    emit_prefetch(&mut cmds, 2, Some((2 + u, u, 5)), Some((0, 1, 4)));

    // Dual-PE reduction in one 0x2020 command: PE0 bank 1 -> bank 0, PE1 bank 5 -> bank 4.
    let mut r = sram_reduce_cmd(4, u, 1, 1, 0);
    r.set(177, 0x8001_000a);
    r.set_halves(179, LANES as u32, 0);
    r.set(187, 0x41_0000);
    r.set(201, 1);
    r.set(203, 4);
    r.set_bytes(205, [5, NO_EVENT, 4, NO_EVENT]);
    r.set(206, (4 << 24) | (u << 12) | u);
    r.set_halves(207, u, 1);
    r.set(210, 1);
    push_cmd(&mut cmds, r, 2);

    let mut st = Command::default();
    st.set(0, CLS_STORE);
    st.set_halves(94, 32, 0);
    st.set(120, NONE4);
    st.set(125, 2);
    store(&mut st, 139, 1, 0, sram(0));
    st.set_halves(179, 32, 0);
    st.set(205, NONE4);
    st.set(210, 2);
    store(&mut st, 224, 1, 1, sram(4));
    push_cmd(&mut cmds, st, 2);

    let graph = build_graph(cmds, fp32_to_le_bytes(&sentinel), 4 * 2 * ch, 4 * 32, 4 * (32 + 2 * ch), 3);
    let mut expected_f32 = vec![REDUCE_SENTINEL; 32];
    expected_f32[0] = fp24_reduce_sum(&input_f32[..ch]);
    expected_f32[16] = fp24_reduce_sum(&input_f32[ch..]);

    Ok(ProbeCase {
        name: "dx_p2_09b_pe1_reduction".into(),
        probe_id: "DX-P2-09".into(),
        batch: "B",
        risk: "medium",
        standard_valid: false,
        description: "Dual-PE SRAM sum reduction (PE0 w121..122 b1->b0, PE1 w206..207 b5->b4)".into(),
        graph,
        input_shape: vec![1, 2 * ch],
        output_shape: vec![1, 32],
        input_f32,
        expected_f32,
        active_indices: vec![0, 16],
        tol: 1e-2,
        alternatives: Vec::new(),
    })
}

/// Build an INT8 `0x808` Conv2D with general `(kh, kw)`, `(sh, sw)`, `(pt, pb, pl, pr)`, `depthwise`,
/// followed by a proven `0x2008` 1x1 identity FP32 readback.
#[allow(clippy::too_many_arguments)]
fn build_general_conv_probe(
    name: &str,
    description: &str,
    c: usize,
    h: usize,
    w: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    pads: [usize; 4], // [top, bottom, left, right]
    depthwise: bool,
    q: &[i8],
    input_nchw: &[f32],
) -> Result<ProbeCase, TargetError> {
    let n = c;
    let [pt, pb, pl, pr] = pads;
    let ho = (h + pt + pb - kh) / sh + 1;
    let wo = (w + pl + pr - kw) / sw + 1;
    assert!(ho >= 2 && ho.is_multiple_of(2), "even ho >= 2 required");
    let half = ho / 2;
    let out_rows = [(0, half), (half, ho)];
    let in_rows_of = |(a, b): (usize, usize)| ((a * sh).saturating_sub(pt), ((b - 1) * sh + kh).saturating_sub(pt).min(h));
    let in_rows = [in_rows_of(out_rows[0]), in_rows_of(out_rows[1])];

    let c_filter = if depthwise { 1 } else { c };
    let k_bytes = c_filter * kh * kw;
    let taps = kh * kw;
    // Pack weights in device order: [taps][c_filter][64 lanes].
    let mut w_conv = Vec::with_capacity(k_bytes * LANES);
    for t in 0..taps {
        for ci in 0..c_filter {
            for lane in 0..LANES {
                let idx = if depthwise { lane * taps + t } else { lane * (taps * c) + t * c + ci };
                w_conv.push(q[idx] as u8);
            }
        }
    }
    let scale0 = vec![1.0f32; n];
    let bias0 = vec![0.0f32; n];

    // Weight section: [scales0, scales1, biases0, biases1, w0, w1].
    let mut weight = Vec::new();
    let s0_u = units(weight.len());
    weight.extend_from_slice(&fp32_to_le_bytes(&scale0));
    let s1_u = units(weight.len());
    weight.extend_from_slice(&fp32_to_le_bytes(&scale0));
    let b0_u = units(weight.len());
    weight.extend_from_slice(&fp32_to_le_bytes(&bias0));
    let b1_u = units(weight.len());
    weight.extend_from_slice(&fp32_to_le_bytes(&bias0));
    let w0_u = units(weight.len());
    weight.extend_from_slice(&w_conv);
    weight.resize(weight.len().next_multiple_of(UNIT), 0);

    let out_plan = m1a_conv::conv_plan_with(ConvSpec { c: n, n, h: ho, w: wo, k: 1, s: 1, depthwise: false }, false, false)?;
    let w1_u = units(weight.len());
    weight.extend_from_slice(&m1a_conv::pack_rows(&out_plan, &identity_i8(n)));
    weight.resize(weight.len().next_multiple_of(UNIT), 0);

    let in_plan = m1a_conv::input_plan(c, h, w)?;
    let out_fp32_u = (ho * wo * n * 4 / UNIT) as u32;
    let in_i8_u = (h * w * c / UNIT) as u32;
    let mid_i8_u = (ho * wo * n / UNIT) as u32;
    let in_at = out_fp32_u;
    let mid_at = in_at + in_i8_u;

    let mut cmds = Vec::new();
    cmds.push(m1a_conv::input_convert(&in_plan, 1.0, 0.0));
    cmds.push(m1a_conv::store_input_at(&in_plan, in_at));

    // Build 0x808 Conv2D command.
    let mut conv = Command::default();
    conv.set(0, CLS_CONV_INT8);
    let mode = if depthwise {
        let f = if (half * wo) <= 4 { 8 } else { 6 };
        0x2000_2200 | (f << 20)
    } else {
        0x2000_0200
    };
    conv.set(1, mode);
    conv.set_halves(2, 2, 0);
    conv.set(13, 0x1_0280 | 0x10E);
    conv.set(14, 0x7F);
    conv.set(15, 0xFFFF_FF80);
    // SRAM banks: weight=0, PE0 in=1, out=2; PE1 in=3, out=4.
    let wb = m1a::banks(w_conv.len()) as u32;
    let (i0, o0, i1, o1) = (wb, wb + 1, wb + 2, wb + 3);
    conv.set(120, (0x3Fu32 << 24) | (o0 << 16) | i0);
    conv.set(205, (0x3Fu32 << 24) | (o1 << 16) | (0x3Fu32 << 8) | i1);
    conv.set(125, 0x41);
    conv.set(210, 1);
    let wu = (w_conv.len() / UNIT) as u32;
    conv.set(130, DMA);
    conv.set_halves(131, wu, wu);
    conv.set(132, w0_u);
    conv.set(133, sram(0));
    // PE0 & PE1 scale/bias loads (64 ch = 4 units).
    for (at, mem) in [(144usize, 0x800_0000u32), (150, 1u32 << 28)] {
        conv.set(at, 0x2000_0000 | (2 << 16) | 0x4000 | 4);
        conv.set(at + 1, (0x11u32 << 24) | (4 << 12) | 4);
        conv.set(at + 2, s0_u);
        conv.set(at + 3, mem);
        conv.set(at + 4, b0_u);
        conv.set(at + 5, mem + 0x400_0000);
    }

    let chunk = if depthwise { 1 } else { c.min(32) };
    let stride_word = ((sh as u32) << 5) | (sw as u32);
    for pe in 0..2 {
        let o = 85 * pe;
        let (a, b) = out_rows[pe];
        let (ra, rb) = in_rows[pe];
        let px = (b - a) * wo;
        let inpx = (rb - ra) * w;
        let r = (px - 1) % chunk + 1;
        conv.set(83 + o, (px * 64) as u32);
        conv.set(92 + o, if depthwise { 0x8001_0101 } else { 0x8100_0100 | ((px.min(chunk) as u32) << 16) });
        conv.set(93 + o, ((r as u32) << 26) | (px - r) as u32);
        conv.set(94 + o, ((n as u32) << 16) | n as u32);
        conv.set(95 + o, (((b - a) as u32) << 16) | wo as u32);
        conv.set(96 + o, px as u32);
        conv.set(97 + o, ((c as u32) << 16) | (rb - ra) as u32);
        conv.set(98 + o, ((w as u32) << 16) | n as u32);
        conv.set(99 + o, ((c_filter as u32) << 16) | ((kh as u32) << 11) | ((kw as u32) << 6));
        let top = pt.saturating_sub(a * sh) as u32;
        let bottom = ((b - 1) * sh + kh).saturating_sub(h + pt).min(pb) as u32;
        let right = ((wo - 1) * sw + kw).saturating_sub(w + pl).min(pr) as u32;
        let left = pl as u32;
        if kh > 1 || kw > 1 {
            conv.set(100 + o, (right << 18) | (left << 12) | (bottom << 6) | top);
        }
        conv.set(101 + o, stride_word);
        conv.set(102 + o, 0x41_0000);
        conv.set(113 + o, 0x2000_0000);
        conv.set(116 + o, px as u32);
        conv.set(118 + o, 0x1E00);
        conv.set(119 + o, (1u32 << 30) / wo as u32 + 1);
        conv.set(134 + o, 0xC001_0000 | inpx as u32);
        conv.set(135 + o, inpx as u32);
        conv.set(136 + o, in_at + (ra * w) as u32);
        conv.set(137 + o, inpx as u32);
        conv.set(138 + o, sram(if pe == 0 { i0 } else { i1 }));
    }
    cmds.push(conv);

    // Store mid INT8 image from banks o0, o1 -> mid_at.
    let mut st = Command::default();
    st.set(0, CLS_STORE_INPUT);
    st.set_halves(2, 2, 0);
    for (pe, &(r0, r1)) in out_rows.iter().enumerate() {
        let o = 85 * pe;
        let px = ((r1 - r0) * wo) as u32;
        st.set(94 + o, (n as u32) << 16);
        st.set(120 + o, NONE4);
        st.set(125 + o, 2);
        st.set_halves(139 + o, 0x4001, px);
        st.set(140 + o, px);
        st.set(141 + o, mid_at + (r0 * wo) as u32);
        st.set(142 + o, px);
        st.set(143 + o, sram(if pe == 0 { o0 } else { o1 }));
    }
    cmds.push(st);

    // 1x1 identity FP32 readback conv.
    let io1 = m1a_conv::ConvIo {
        layer: 3,
        input_at: mid_at,
        out_at: 0,
        int8_out: false,
        pad_code: 0,
        weight_src: w1_u,
        scale_src: s1_u,
        bias_src: b1_u,
        act: ConvAct::None,
        residual: None,
        post_add: false,
    };
    cmds.push(m1a_conv::conv_command(&out_plan, &io1, None));
    cmds.push(m1a_conv::store_f32(&out_plan, 3, 0));

    for (idx, cmd) in cmds.iter_mut().enumerate() {
        cmd.set_halves(2, cmd.high(2), idx as u32);
    }
    let rmap = encode(&mut cmds, true);
    let graph = NpuGraph {
        memory: vec![
            MemRegion { name: "RMAP", size: rmap.len() },
            MemRegion { name: "WEIGHT", size: weight.len() },
            MemRegion { name: "INPUT", size: 4 * h * w * c },
            MemRegion { name: "OUTPUT", size: (mid_at + mid_i8_u) as usize * UNIT },
            MemRegion { name: "TEMP", size: 0 },
        ],
        commands: cmds.len(),
        layers: 4,
        input: TensorLayout {
            shape_encoded: vec![1, h, w, c],
            align_unit: 64,
            transpose: Some("CHANNEL_FIRST_TO_LAST"),
            size: 4 * h * w * c,
            name_encoded: "%arg0",
            region: "INPUT",
            formatted: None,
        },
        output: TensorLayout {
            shape_encoded: vec![1, ho, wo, n],
            align_unit: 16,
            transpose: Some("CHANNEL_LAST_TO_FIRST"),
            size: 4 * ho * wo * n,
            name_encoded: "%out",
            region: "OUTPUT",
            formatted: None,
        },
        rmap,
        weight,
        own_lowering: Some("phase-2 extended Conv2D probe"),
    };

    // Exact INT8->FP24->INT8 reference.
    let qin: Vec<i8> = input_nchw.iter().map(|&v| quantize_input(v, 1.0, 0.0)).collect();
    let mut exp_nchw = vec![0.0f32; n * ho * wo];
    for oc in 0..n {
        for oy in 0..ho {
            for ox in 0..wo {
                let mut acc = 0i32;
                for ky in 0..kh {
                    for kx in 0..kw {
                        let iy = (oy * sh + ky) as isize - pt as isize;
                        let ix = (ox * sw + kx) as isize - pl as isize;
                        if iy < 0 || ix < 0 || iy as usize >= h || ix as usize >= w {
                            continue;
                        }
                        let t = ky * kw + kx;
                        if depthwise {
                            let xv = qin[oc * h * w + iy as usize * w + ix as usize];
                            acc += i32::from(xv) * i32::from(q[oc * taps + t]);
                        } else {
                            for ic in 0..c {
                                let xv = qin[ic * h * w + iy as usize * w + ix as usize];
                                acc += i32::from(xv) * i32::from(q[oc * (taps * c) + t * c + ic]);
                            }
                        }
                    }
                }
                let qout = r15(acc as f32).round_ties_even().clamp(-128.0, 127.0) as i8;
                exp_nchw[oc * ho * wo + oy * wo + ox] = f32::from(qout);
            }
        }
    }

    Ok(ProbeCase {
        name: name.into(),
        probe_id: "DX-P2-10".into(),
        batch: "B",
        risk: "medium",
        standard_valid: true,
        description: description.into(),
        graph,
        input_shape: vec![1, c, h, w],
        output_shape: vec![1, n, ho, wo],
        input_f32: input_nchw.to_vec(),
        expected_f32: exp_nchw,
        active_indices: Vec::new(),
        tol: 0.0,
        alternatives: Vec::new(),
    })
}

fn probe_10_dw(k: usize, name: &str) -> Result<ProbeCase, TargetError> {
    let (c, h, w) = (64, 8, 8);
    let taps = k * k;
    let mut input_nchw = vec![0.0f32; c * h * w];
    for ch in 0..c {
        input_nchw[ch * h * w + 3 * w + 4] = 1.0 + (ch % 3) as f32;
    }
    let mut q = vec![0i8; c * taps];
    for ch in 0..c {
        for t in 0..taps {
            q[ch * taps + t] = ((t as i32 + ch as i32 % 5) % 25 - 12) as i8;
        }
    }
    let pad = k / 2;
    build_general_conv_probe(
        name,
        &format!("0x808 Depthwise {k}x{k} Conv2D (c=64, 8x8, pad={pad}) on impulse"),
        c,
        h,
        w,
        k,
        k,
        1,
        1,
        [pad, pad, pad, pad],
        true,
        &q,
        &input_nchw,
    )
}

fn probe_10c_conv_nonsq_asym_pad() -> Result<ProbeCase, TargetError> {
    let (c, h, w) = (64, 4, 6);
    let mut input_nchw = vec![0.0f32; c * h * w];
    for ch in 0..c {
        input_nchw[ch * h * w + w + 2] = (ch % 5 + 1) as f32;
    }
    // 1x3 diagonal-channel weights with taps [1, 2, 3].
    let mut q = vec![0i8; c * 3 * c];
    for oc in 0..c {
        for kx in 0..3 {
            q[oc * (3 * c) + kx * c + oc] = (kx + 1) as i8;
        }
    }
    build_general_conv_probe(
        "dx_p2_10c_conv_nonsq_asym_pad",
        "0x808 non-square 1x3 Conv2D with asymmetric padding L=2, R=0, T=0, B=0",
        c,
        h,
        w,
        1,
        3,
        1,
        1,
        [0, 0, 2, 0],
        false,
        &q,
        &input_nchw,
    )
}

fn probe_10d_conv_s3() -> Result<ProbeCase, TargetError> {
    let (c, h, w) = (64, 6, 6);
    let mut input_nchw = vec![0.0f32; c * h * w];
    for ch in 0..c {
        for y in 0..h {
            for x in 0..w {
                input_nchw[ch * h * w + y * w + x] = ((y * 6 + x + ch) % 11) as f32 - 5.0;
            }
        }
    }
    let mut q = vec![0i8; c * 9 * c];
    for oc in 0..c {
        for t in 0..9 {
            q[oc * (9 * c) + t * c + oc] = (t as i8) - 4;
        }
    }
    build_general_conv_probe(
        "dx_p2_10d_conv_s3",
        "0x808 3x3 Conv2D with stride=3 (w101=0x63) on 6x6 -> 2x2",
        c,
        h,
        w,
        3,
        3,
        3,
        3,
        [0, 0, 0, 0],
        false,
        &q,
        &input_nchw,
    )
}

fn probe_10e_conv_s1x2() -> Result<ProbeCase, TargetError> {
    let (c, h, w) = (64, 4, 4);
    let mut input_nchw = vec![0.0f32; c * h * w];
    for ch in 0..c {
        for y in 0..h {
            for x in 0..w {
                input_nchw[ch * h * w + y * w + x] = ((y * 5 + x * 3 + ch) % 9) as f32 - 4.0;
            }
        }
    }
    let mut q = vec![0i8; c * 9 * c];
    for oc in 0..c {
        for t in 0..9 {
            q[oc * (9 * c) + t * c + oc] = if t == 4 { 2 } else { (t % 3) as i8 - 1 };
        }
    }
    build_general_conv_probe(
        "dx_p2_10e_conv_s1x2",
        "0x808 3x3 Conv2D with asymmetric stride sh=1, sw=2 (w101=0x22) on 4x4 -> 4x2",
        c,
        h,
        w,
        3,
        3,
        1,
        2,
        [1, 1, 1, 0],
        false,
        &q,
        &input_nchw,
    )
}

// ----------------------------------------------------------------------------- suite assembly & verification

/// Build the complete Phase-2 Wave-1 probe suite (`known_good` sentinel + `DX-P2-01` .. `DX-P2-10`),
/// strictly ordered from sentinel -> Batch A (low risk) -> Batch B (medium risk).
/// Every probe is gated by [`precheck_probe`] (and [`m1a_check::check`] for standard forms).
pub fn wave1_probes() -> Result<Vec<ProbeCase>, TargetError> {
    let mut cases = vec![
        probe_known_good()?,
        // Batch A (low risk)
        probe_01_dram_bin_scales(false)?,
        probe_01_dram_bin_scales(true)?,
        probe_02a_sram_sub_add()?,
        probe_02b_dual_pe_sram_alu()?,
        probe_03a_linear_fused_res()?,
        probe_03b_linear_fused_pwl()?,
        probe_04_pwl_exp(false)?,
        probe_04_pwl_exp(true)?,
        probe_05a_w2_nonzero_ffn()?,
        probe_05b_asym_pe_w4_w6()?,
        probe_05c_conv_int8_w4()?,
        probe_06_quant_boundary(32704, "dx_p2_06a_quant_32704")?,
        probe_06_quant_boundary(32768, "dx_p2_06b_quant_32768")?,
        probe_06c_quant_clamp_int4()?,
        probe_06d_conv_leaky_relu()?,
    ];
    // Batch B (medium risk)
    for op in 0..=8 {
        cases.push(probe_07_reduce_op(op)?);
    }
    cases.push(probe_07_reduce_rows32()?);
    cases.push(probe_08a_pool1d_max()?);
    cases.push(probe_08b_rope_d0_swap()?);
    cases.push(probe_09a_bcast_multirow()?);
    cases.push(probe_09b_pe1_reduction()?);
    cases.push(probe_10_dw(5, "dx_p2_10a_conv_dw5x5")?);
    cases.push(probe_10_dw(7, "dx_p2_10b_conv_dw7x7")?);
    cases.push(probe_10c_conv_nonsq_asym_pad()?);
    cases.push(probe_10d_conv_s3()?);
    cases.push(probe_10e_conv_s1x2()?);

    for p in &mut cases {
        ensure_nonempty_weight(&mut p.graph);
        let cmds = decode(&p.graph.rmap).map_err(|e| TargetError::Invalid(format!("{}: {e}", p.name)))?;
        let r = regions_of(&p.graph);
        let pre = precheck_probe(&cmds, &r);
        if !pre.is_empty() {
            return Err(TargetError::Invalid(format!("{} failed safety pre-check:\n{}", p.name, pre.join("\n"))));
        }
        if p.standard_valid {
            let std_issues = m1a_check::check(&cmds, &r);
            if !std_issues.is_empty() {
                return Err(TargetError::Invalid(format!("{} failed m1a_check:\n{}", p.name, std_issues.join("\n"))));
            }
        }
    }
    Ok(cases)
}

fn cosine_f32(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    if na == 0.0 && nb == 0.0 {
        1.0
    } else if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

/// Compare raw LE FP32 device output bytes against a [`ProbeCase`]'s expected values and alternatives.
pub fn verify_output(case: &ProbeCase, actual_bytes: &[u8]) -> VerifyReport {
    let want_bytes = 4 * case.expected_f32.len();
    if actual_bytes.len() < want_bytes || !actual_bytes.len().is_multiple_of(4) {
        return VerifyReport {
            name: case.name.clone(),
            probe_id: case.probe_id.clone(),
            count: actual_bytes.len() / 4,
            bit_exact: false,
            within_tol: false,
            max_abs_err: f32::INFINITY,
            cosine: 0.0,
            matched_hypothesis: None,
            actual_head: Vec::new(),
            expected_head: case.expected_f32.iter().copied().take(16).collect(),
            size_error: Some(format!("got {} bytes, expected at least {want_bytes}", actual_bytes.len())),
        };
    }
    let actual: Vec<f32> = actual_bytes[..want_bytes].as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
    let pick = |v: &[f32]| -> Vec<f32> {
        if case.active_indices.is_empty() { v.to_vec() } else { case.active_indices.iter().map(|&idx| v[idx]).collect() }
    };
    let act_sel = pick(&actual);
    let exp_sel = pick(&case.expected_f32);
    let bit_exact = act_sel.iter().zip(&exp_sel).all(|(a, b)| a.to_bits() == b.to_bits());
    let max_abs_err = act_sel
        .iter()
        .zip(&exp_sel)
        .map(|(a, b)| if a.is_finite() && b.is_finite() { (a - b).abs() } else { f32::INFINITY })
        .fold(0.0f32, f32::max);
    let within_tol = bit_exact || max_abs_err <= case.tol;
    let cosine = cosine_f32(&act_sel, &exp_sel);
    let matched_hypothesis = if within_tol {
        Some("expected".into())
    } else {
        case.alternatives.iter().find_map(|h| {
            let hs = pick(&h.values);
            let err = act_sel
                .iter()
                .zip(&hs)
                .map(|(a, b)| if a.is_finite() && b.is_finite() { (a - b).abs() } else { f32::INFINITY })
                .fold(0.0f32, f32::max);
            (err <= h.tol).then(|| h.label.clone())
        })
    };
    VerifyReport {
        name: case.name.clone(),
        probe_id: case.probe_id.clone(),
        count: act_sel.len(),
        bit_exact,
        within_tol,
        max_abs_err,
        cosine,
        matched_hypothesis,
        actual_head: actual.iter().copied().take(16).collect(),
        expected_head: case.expected_f32.iter().copied().take(16).collect(),
        size_error: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::m1a::BANK_BYTES;

    /// Offline host command-stream simulator for SRAM ALU, `0xD0` copy, reductions, and `0x2008` linear.
    fn replay_probe(p: &ProbeCase) -> Vec<f32> {
        let r = regions_of(&p.graph);
        let input = fp32_to_le_bytes(&p.input_f32);
        let mut dram = vec![0u8; r.output as usize];
        let mut ram = vec![0u8; SRAM_BANKS * BANK_BYTES];
        let mut scales = vec![0.0f32; 4096];
        let mut biases = vec![0.0f32; 4096];
        let fp = |buf: &[u8], i: usize| f32::from_le_bytes(buf[4 * i..4 * i + 4].try_into().unwrap());
        let put = |buf: &mut [u8], i: usize, v: f32| buf[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
        let saddr = |w: u32| (w as usize - SRAM_BASE as usize) * UNIT;

        for c in decode(&p.graph.rmap).unwrap() {
            let cls = c.get(0);
            // Stores
            for base in [139usize, 224] {
                let h = c.high(base);
                if h == 0 {
                    continue;
                }
                let cnt = (h & 0x3FFF) as usize;
                let seg = c.low(base) as usize * UNIT;
                for j in 0..cnt {
                    let s = saddr(c.get(base + 4)) + j * seg;
                    let d = (c.get(base + 2) as usize + j * c.get(base + 1) as usize) * UNIT;
                    dram[d..d + seg].copy_from_slice(&ram[s..s + seg]);
                }
            }
            // Primary loads & 0xD0 SRAM copies
            for base in [134usize, 219] {
                let h = c.high(base);
                if h == 0 {
                    continue;
                }
                if h >> 8 == 0xD0 {
                    let cnt = ((h & 0xFF) as usize).max(1);
                    let seg = c.low(base) as usize * UNIT;
                    for j in 0..cnt {
                        let s = saddr(c.get(base + 2)) + j * c.get(base + 1) as usize * UNIT;
                        let d = saddr(c.get(base + 4)) + j * c.get(base + 3) as usize * UNIT;
                        let tmp = ram[s..s + seg].to_vec();
                        ram[d..d + seg].copy_from_slice(&tmp);
                    }
                    continue;
                }
                let src_mem = if h & 0x8000 == 0 { &input } else { &dram };
                let cnt = (h & 0x3FFF) as usize;
                let seg = c.low(base) as usize * UNIT;
                for j in 0..cnt {
                    let s = (c.get(base + 2) as usize + j * c.get(base + 1) as usize) * UNIT;
                    let d = saddr(c.get(base + 4)) + j * c.get(base + 3) as usize * UNIT;
                    ram[d..d + seg].copy_from_slice(&src_mem[s..s + seg]);
                }
            }
            // Second operand load
            for base in [126usize, 211] {
                if c.high(base) != 0 {
                    let len = c.get(base + 1) as usize * UNIT;
                    let s = c.get(base + 2) as usize * UNIT;
                    let d = saddr(c.get(base + 3));
                    ram[d..d + len].copy_from_slice(&dram[s..s + len]);
                }
            }
            // Weight loads
            for base in [130usize, 215] {
                if c.get(base) != 0 {
                    let len = c.high(base + 1) as usize * UNIT;
                    let s = c.get(base + 2) as usize * UNIT;
                    let d = saddr(c.get(base + 3));
                    ram[d..d + len].copy_from_slice(&p.graph.weight[s..s + len]);
                }
            }
            // Scale/bias loads
            if c.get(144) != 0 {
                let seg = (c.low(144) & 0x3FFF) as usize * 16;
                let cnt = (c.get(145) >> 24) as usize / 0x11;
                let stride = (c.get(145) & 0xFFF) as usize * 16;
                for j in 0..cnt {
                    for k in 0..seg {
                        scales[j * seg + k] = fp(&p.graph.weight, c.get(146) as usize * 16 + j * stride + k);
                        biases[j * seg + k] = fp(&p.graph.weight, c.get(148) as usize * 16 + j * stride + k);
                    }
                }
            }
            // SRAM reduction & SRAM ALU (PE0 and optional PE1)
            if cls == CLS_ELEMENTWISE && c.get(83) == 0 {
                for pe in [0usize, 85] {
                    let [src_b, _, dst_b, rhs_b] = c.get(120 + pe).to_le_bytes();
                    if src_b == 0x3F || dst_b == 0x3F {
                        continue;
                    }
                    let (src, dst) = (src_b as usize * BANK_BYTES, dst_b as usize * BANK_BYTES);
                    if c.get(92 + pe) == 0x8001_000a {
                        let w_elems = (c.get(121 + pe) & 0xFFF) as usize * 16;
                        let rows = c.low(122 + pe) as usize;
                        for row in 0..rows {
                            let slice: Vec<f32> = (0..w_elems).map(|j| fp(&ram[src..], row * w_elems + j)).collect();
                            put(&mut ram[dst..], row, fp24_reduce_sum(&slice));
                        }
                    } else {
                        let rhs = rhs_b as usize * BANK_BYTES;
                        let count = c.high(85 + pe) as usize * 16;
                        for i in 0..count {
                            let x = fp(&ram[src..], i);
                            let a = add24(mul24(t15(x), t15(c.f32(17))), t15(c.f32(18)));
                            let bv = || {
                                let idx = if c.get(75) != 0 { i / c.low(75) as usize } else { i };
                                mul24(t15(fp(&ram[rhs..], idx)), t15(c.f32(21)))
                            };
                            let val = match c.get(13) {
                                0x80 => a,
                                0x1080 => {
                                    let pwl = Pwl {
                                        breaks: std::array::from_fn(|j| c.f32(24 + j)),
                                        slope: std::array::from_fn(|j| c.f32(39 + j)),
                                        icpt: std::array::from_fn(|j| c.f32(55 + j)),
                                    };
                                    if c.get(71) == 1 { eval_pwl_exp_fp24(&pwl, c.get(74), a) } else { pwl_eval_fp24(&pwl, a) }
                                }
                                0x4080 => add24(a, bv()),
                                0x8080 => mul24(a, bv()),
                                0xC080 => add24(a, -bv()),
                                op => panic!("unsupported sram op {op:#x}"),
                            };
                            put(&mut ram[dst..], i, val);
                        }
                    }
                }
                continue;
            }
            // DRAM elementwise scale / binary
            if cls == CLS_ELEMENTWISE {
                let [src_b, _, dst_b, rhs_b] = c.get(120).to_le_bytes();
                let (src, dst) = (src_b as usize * BANK_BYTES, dst_b as usize * BANK_BYTES);
                let count = c.get(114) as usize * 16;
                for i in 0..count {
                    let x = t15(fp(&ram[src..], i));
                    let v = match c.get(13) {
                        0x80 => mul24(x, t15(c.f32(17))),
                        0x6080 => add24(mul24(x, t15(c.f32(17))), mul24(t15(fp(&ram[rhs_b as usize * BANK_BYTES..], i)), t15(c.f32(21)))),
                        0xA080 => mul24(mul24(x, t15(c.f32(17))), mul24(t15(fp(&ram[rhs_b as usize * BANK_BYTES..], i)), t15(c.f32(21)))),
                        op => panic!("unsupported dram elem op {op:#x}"),
                    };
                    put(&mut ram[dst..], i, v);
                }
                continue;
            }
            // Input convert / quantizer
            if cls == CLS_INPUT_CONVERT {
                let [src_b, _, dst_b, _] = c.get(120).to_le_bytes();
                let (src, dst) = (src_b as usize * BANK_BYTES, dst_b as usize * BANK_BYTES);
                let lo = c.get(15) as i32 as f32;
                let hi = c.get(14) as i32 as f32;
                let ch = c.low(94) as usize;
                for i in 0..ch {
                    let v = if c.get(13) == 0x60_1088 {
                        let pwl = Pwl {
                            breaks: std::array::from_fn(|j| c.f32(24 + j)),
                            slope: std::array::from_fn(|j| c.f32(39 + j)),
                            icpt: std::array::from_fn(|j| c.f32(55 + j)),
                        };
                        pwl_eval_fp24(&pwl, fp(&ram[src..], i))
                    } else {
                        add24(mul24(t15(fp(&ram[src..], i)), t15(c.f32(17))), t15(c.f32(18)))
                    };
                    ram[dst + i] = v.round_ties_even().clamp(lo, hi) as i8 as u8;
                }
                continue;
            }
            // Linear / dequant
            if cls == CLS_LINEAR && c.get(13) == 0x80 {
                let [src_b, _, dst_b, _] = c.get(120).to_le_bytes();
                let (src, dst) = (src_b as usize * BANK_BYTES, dst_b as usize * BANK_BYTES);
                for i in 0..c.low(94) as usize {
                    let v = add24(mul24(f32::from(ram[src + i] as i8), t15(c.f32(17))), t15(c.f32(18)));
                    put(&mut ram[dst..], i, v);
                }
                continue;
            }
            if cls == CLS_LINEAR {
                let op = c.get(13);
                for pe in [0usize, 85] {
                    let [in_b, wt_b, out_b, res_b] = c.get(120 + pe).to_le_bytes();
                    if out_b == 0x3F {
                        continue;
                    }
                    let n = c.low(94 + pe) as usize;
                    let k = c.high(97 + pe) as usize;
                    let in_base = if in_b == 0x3F { c.get(120).to_le_bytes()[0] as usize * BANK_BYTES } else { in_b as usize * BANK_BYTES };
                    let wt_base = wt_b as usize * BANK_BYTES;
                    let out_base = out_b as usize * BANK_BYTES;
                    let bits = m1a_pack::width(c.get(125 + pe)).unwrap_or(8);
                    let w_bytes = n * k * bits as usize / 8;
                    let unpacked: Vec<i8> = if bits == 8 {
                        ram[wt_base..wt_base + w_bytes].iter().map(|&b| b as i8).collect()
                    } else {
                        m1a_pack::unpack_rows(&ram[wt_base..wt_base + w_bytes], bits)
                    };
                    let pwl = (op & 0x1000 != 0).then(|| Pwl {
                        breaks: std::array::from_fn(|j| c.f32(24 + j)),
                        slope: std::array::from_fn(|j| c.f32(39 + j)),
                        icpt: std::array::from_fn(|j| c.f32(55 + j)),
                    });
                    for oc in 0..n {
                        let mut acc = 0i32;
                        for ic in 0..k {
                            let xv = ram[in_base + ic] as i8;
                            let wv = unpacked[(oc / 64 * k + ic) * 64 + oc % 64];
                            acc += i32::from(xv) * i32::from(wv);
                        }
                        let idx = c.get(107 + pe) as usize * 32 + oc;
                        let mut y = add24(mul24(t15(scales[idx]), r15(acc as f32)), t15(biases[idx]));
                        if op & 0x6000 == 0x6000 && res_b != 0x3F {
                            let rv = f32::from(ram[res_b as usize * BANK_BYTES + oc] as i8);
                            y = add24(y, mul24(t15(c.f32(21)), rv));
                        }
                        if let Some(p) = &pwl {
                            y = pwl_eval_fp24(p, y);
                        }
                        put(&mut ram[out_base..], oc, y);
                    }
                }
            }
        }
        (0..p.expected_f32.len()).map(|i| fp(&dram, i)).collect()
    }

    fn assert_open_rt_tensor(name: &str, logical_shape: &[usize], t: &TensorLayout, region_limit: usize, is_output: bool) {
        assert!(!logical_shape.is_empty() && logical_shape.len() <= 8, "{name}: rank");
        assert!(t.align_unit.is_power_of_two() && t.align_unit <= 64, "{name}: align_unit {}", t.align_unit);
        let mut enc = logical_shape.to_vec();
        if let Some(tr) = t.transpose {
            assert!(tr == "CHANNEL_FIRST_TO_LAST" || (is_output && tr == "CHANNEL_LAST_TO_FIRST"), "{name}: transpose {tr}");
            assert!(enc.len() >= 3, "{name}: transpose rank");
            enc[1..].rotate_left(1);
        }
        assert_eq!(t.shape_encoded, enc, "{name}: shape_encoded mismatch");
        let batch = if enc.len() > 1 { enc[0] } else { 1 };
        let channels = *enc.last().unwrap();
        let rows: usize = enc.get(1..enc.len() - 1).unwrap_or(&[]).iter().product();
        let stride = channels.next_multiple_of(t.align_unit) * 4;
        assert_eq!(stride * batch * rows, t.size, "{name}: stride*batch*rows != size ({stride}*{batch}*{rows} != {})", t.size);
        assert!(t.size <= region_limit, "{name}: tensor size {} > region {}", t.size, region_limit);
    }

    #[test]
    fn wave1_suite_passes_all_safety_prechecks() {
        let probes = wave1_probes().unwrap();
        assert_eq!(probes.len(), 35);
        assert_eq!(probes[0].name, "known_good");
        for p in &probes {
            assert_eq!(p.input_f32.len() * 4, p.graph.input.size, "{}", p.name);
            assert_eq!(p.expected_f32.len() * 4, p.graph.output.size, "{}", p.name);
            assert!(!p.graph.weight.is_empty() && p.graph.weight.len().is_multiple_of(UNIT), "{} weight section", p.name);
            let r = regions_of(&p.graph);
            assert_eq!(p.graph.memory.len(), 5, "{} 5 memory regions", p.name);
            assert_eq!(r.weight, p.graph.weight.len() as u64, "{} WEIGHT region size", p.name);
            assert!(r.input.is_multiple_of(UNIT as u64) && r.output.is_multiple_of(UNIT as u64), "{} arena alignment", p.name);
            assert_open_rt_tensor(&format!("{}.in", p.name), &p.input_shape, &p.graph.input, r.input as usize, false);
            assert_open_rt_tensor(&format!("{}.out", p.name), &p.output_shape, &p.graph.output, r.output as usize, true);
            let cmds = decode(&p.graph.rmap).unwrap();
            assert!(!cmds.is_empty(), "{}", p.name);
            assert_eq!(cmds.len(), p.graph.commands, "{} command count", p.name);
            for (i, c) in cmds.iter().enumerate() {
                assert!(c.checksum_ok(), "{} cmd {i} checksum", p.name);
                assert_ne!(c.get(120), 0, "{} cmd {i} w120", p.name);
                assert_ne!(c.get(205), 0, "{} cmd {i} w205", p.name);
                assert_eq!((c.get(238), c.get(239)), (0, 0), "{} cmd {i} tail", p.name);
            }
            assert!(precheck_probe(&cmds, &r).is_empty(), "{}", p.name);
            // Verify self-consistency of verify_output on expected bytes.
            let rep = verify_output(p, &fp32_to_le_bytes(&p.expected_f32));
            assert!(rep.bit_exact && rep.within_tol, "{} self-verify failed: {rep:?}", p.name);
        }
    }

    #[test]
    fn offline_host_replay_matches_golden_probes() {
        let probes = wave1_probes().unwrap();
        for name in [
            "known_good",
            "dx_p2_01a_dram_add_scales",
            "dx_p2_01b_dram_mul_scales",
            "dx_p2_02a_sram_sub_add",
            "dx_p2_02b_dual_pe_sram_alu",
            "dx_p2_03a_linear_fused_res",
            "dx_p2_03b_linear_fused_pwl",
            "dx_p2_04a_pwl_exp_recip",
            "dx_p2_04b_pwl_exp_sqrt",
            "dx_p2_05b_asym_pe_w4_w6",
            "dx_p2_06a_quant_32704",
            "dx_p2_06b_quant_32768",
            "dx_p2_06c_quant_clamp_int4",
            "dx_p2_07_red_op4",
            "dx_p2_07_red_rows32",
            "dx_p2_08b_rope_d0_swap",
            "dx_p2_09a_bcast_multirow",
            "dx_p2_09b_pe1_reduction",
        ] {
            let p = probes.iter().find(|x| x.name == name).unwrap();
            let got = replay_probe(p);
            let rep = verify_output(p, &fp32_to_le_bytes(&got));
            assert!(
                rep.bit_exact,
                "{name}: replay mismatch max_err={} head={:?} vs {:?}",
                rep.max_abs_err,
                &rep.actual_head[..4],
                &rep.expected_head[..4]
            );
        }

        // Verify W2 and W4 weight tiles unpack to non-trivial in-range values on 05a and 05c.
        for (name, want_bits, lo, hi) in [("dx_p2_05a_w2_nonzero_ffn", 2u8, -2i8, 1i8), ("dx_p2_05c_conv_int8_w4", 4u8, -8i8, 7i8)] {
            let p = probes.iter().find(|x| x.name == name).unwrap();
            let cmds = decode(&p.graph.rmap).unwrap();
            let packed_cmd = cmds.iter().find(|c| m1a_pack::width(c.get(125)) == Some(want_bits)).expect(name);
            let src = packed_cmd.get(132) as usize * UNIT;
            let len = packed_cmd.high(131) as usize * UNIT;
            let vals = m1a_pack::unpack_rows(&p.graph.weight[src..src + len], want_bits);
            assert!(vals.iter().all(|&v| (lo..=hi).contains(&v)), "{name} unpacked out of range");
            assert!(vals.iter().any(|&v| v != 0), "{name} unpacked all zeros");
        }
    }

    #[test]
    fn precheck_catches_hang_hazards() {
        let p = probe_known_good().unwrap();
        let r = regions_of(&p.graph);
        let cmds = decode(&p.graph.rmap).unwrap();
        assert!(precheck_probe(&cmds, &r).is_empty());

        // w205 == 0 (S8 hang hazard)
        let mut bad = cmds.clone();
        bad[0].set(205, 0);
        bad[0].seal();
        assert!(precheck_probe(&bad, &r).iter().any(|e| e.contains("word 205")));

        // Bank >= 18
        let mut bad = cmds.clone();
        bad[0].set_bytes(120, [0, NO_EVENT, 18, NO_EVENT]);
        bad[0].seal();
        assert!(precheck_probe(&bad, &r).iter().any(|e| e.contains("bank >=")));

        // Bad XOR checksum
        let mut bad = cmds.clone();
        let broken = bad[0].get(237) ^ 1;
        bad[0].set(237, broken);
        assert!(precheck_probe(&bad, &r).iter().any(|e| e.contains("checksum")));

        // OOB 0xD0 SRAM copy
        let mut bad = vec![Command::default()];
        bad[0].set(120, NONE4);
        bad[0].set(205, NONE4);
        bad[0].set(134, 0xD001_0801);
        bad[0].set(135, 1);
        bad[0].set(136, sram(17));
        bad[0].set(137, 1);
        bad[0].set(138, sram(0));
        bad[0].seal();
        assert!(precheck_probe(&bad, &r).iter().any(|e| e.contains("0xD0 src")));
    }
}
