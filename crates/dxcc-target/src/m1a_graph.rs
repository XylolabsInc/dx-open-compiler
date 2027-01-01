// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Graphs of several layers on M1A: linear layers over 1 to 128 pixels, elementwise commands on
//! FP32 tensors, quantizers from FP32 tensors to INT8 and a dequantizer. Each tensor sits at an
//! explicit position of the OUTPUT region (64-byte units); the graph output is the tensor at 0.
//!
//! The word layouts come from reference compiles of small graphs (tools/oracle/fusion_refs.py):
//! constant and tensor operands, Sigmoid and SiLU, elementwise chains, elementwise results that
//! feed a linear layer, and linear layers over [1, K, 1, 2] inputs. Ordinary elementwise commands
//! load FP32 operands from DRAM and store the result from bank 1. Normalization keeps the
//! intermediate vectors and scalars in SRAM between a single prefetch and store.

pub mod device_core;
pub mod openpilot;
mod rsqrt;
pub mod step_a;
pub mod vision_step_a;
pub mod vla_step_a;

pub use openpilot::{
    DRIVING_PREP_INPUT_SHAPE, DRIVING_PREP_OUTPUT_SHAPE, MONITORING_PREP_INPUT_SHAPE, MONITORING_PREP_OUTPUT_SHAPE,
    MONITORING_SIGMOID_INPUT_LEN, MONITORING_SIGMOID_OUTPUT_LEN, openpilot_driving_prep_graph, openpilot_monitoring_prep_graph,
    openpilot_monitoring_sigmoid_graph,
};
pub use step_a::{
    ARGMAX_IDX_LANE, ARGMAX_LOCAL_IDX_LANE, ARGMAX_OUTPUT_CHANNELS, ARGMAX_PAD_SENTINEL, ARGMAX_VAL_LANE, EMBED_PLANE_K,
    TALKER_SUPPRESS_BIAS, absmax_norm_graph, add_rmsnorm_graph, argmax_f32, argmax_reduce_graph, argmax_reduce_values_graph,
    embed_row_add_graph, embed_row_bytes, embed_row_graph, encode_embed_row_2plane, encode_norm_scalar_row, gemma4_ple_combine_graph,
    head_argmax_graph, head_argmax_graph_masked, head_norm_graph, norm_linear_graph, norm_scalar_row_bytes, residual_add_graph,
    residual_add_scaled_graph, residual_rmsnorm_graph, rmsnorm_absmax_graph, rmsnorm_residual_graph, rmsnorm_residual_scaled_graph,
    stage_copy_graph, stage_scale_graph, talker_head_argmax_graph, vision_splice_graph,
};
pub use vision_step_a::{
    ImageAffine, VisionNorm, vision_linear_res_graph, vision_norm_linear_graph, vision_packed_rgb_patch_graph, vision_patch_graph,
};
pub use vla_step_a::{
    RowNorm, VlaFfnRows, vla_activation_graph, vla_grouped_norm_linear_rows_graph, vla_linear_residual_rows_graph,
    vla_norm_ffn_residual_rows_graph, vla_norm_linear_rows_graph, vla_patch_embed_graph, vla_state_proj_graph,
};

use crate::m1a::{
    self, CLS_ELEMENTWISE, CLS_INPUT_CONVERT, CLS_LINEAR, CLS_STORE, CLS_STORE_INPUT, DMA_INT8_IN, LANES, NO_EVENT, NONE4, Placement, sram,
    store, units, unsupported,
};
use crate::m1a_pack::{self, Width, Widths};
use crate::m1a_rows;
use crate::{LinearData, LinearSpec, MemRegion, NpuGraph, TargetError, TensorLayout};
use dxcc_command::{Command, encode};

/// OPAQUE descriptor class of an elementwise command's second operand load.
const DMA_SECOND: u32 = 0x0301;

/// Decode projections up to 6144 already admit two weight buffers. Above that,
/// keep each 64-output weight group within two banks.
pub fn auto_k_split(k: usize) -> usize {
    if k <= 3 * m1a::BANK_BYTES / LANES { 1 } else { k.div_ceil(2 * m1a::BANK_BYTES / LANES) }
}

/// Balanced widths, larger first. Splitting in lane groups keeps both pixel
/// planes of each group together at every cut.
pub fn split_k(k: usize, chunks: usize) -> Result<Vec<usize>, TargetError> {
    if !k.is_multiple_of(LANES) || chunks == 0 || chunks > k / LANES {
        return Err(TargetError::Invalid(format!("cannot split K={k} into {chunks} nonempty 64-channel groups")));
    }
    Ok(m1a::split_even(k / LANES, chunks).into_iter().map(|u| u * LANES).collect())
}

/// A piecewise-linear activation: 15 ascending breakpoints, then the slope and intercept of each
/// of the 16 segments (segment i covers breaks[i - 1] <= x < breaks[i]).
#[derive(Clone, Debug, PartialEq)]
pub struct Pwl {
    pub breaks: [f32; 15],
    pub slope: [f32; 16],
    pub icpt: [f32; 16],
}

impl Pwl {
    /// y = slope * x on every segment.
    pub fn linear(slope: f32) -> Pwl {
        Pwl { breaks: std::array::from_fn(|i| i as f32 - 7.0), slope: [slope; 16], icpt: [0.0; 16] }
    }
    pub(crate) fn write(&self, c: &mut Command) {
        for (i, v) in self.breaks.iter().enumerate() {
            c.set_f32(24 + i, *v);
        }
        for i in 0..16 {
            c.set_f32(39 + i, self.slope[i]);
            c.set_f32(55 + i, self.icpt[i]);
        }
    }
    pub(crate) fn check(&self) -> Result<(), TargetError> {
        let finite = self.breaks.iter().chain(&self.slope).chain(&self.icpt).all(|v| v.is_finite());
        if !finite || self.breaks.windows(2).any(|w| w[0] > w[1]) {
            return Err(TargetError::Invalid("activation table: breakpoints must be finite and ascending".into()));
        }
        Ok(())
    }
}

/// A gate activation may replace its input in place.
pub trait Activation: Send + Sync {
    /// Three disjoint tables, when this activation is a 32-segment PWL.
    fn tables(&self) -> Option<[Pwl; 3]> {
        None
    }
    fn emit(&self, g: &mut GraphBuilder, x: Tensor, out: Tensor) -> Result<(), TargetError>;
    fn emit_mul(&self, g: &mut GraphBuilder, x: Tensor, up: Tensor, out: Tensor) -> Result<(), TargetError> {
        self.emit(g, x, out)?;
        g.binary(Binary::Mul, out, up, out)
    }
    fn emit_mul_quant(&self, g: &mut GraphBuilder, x: Tensor, up: Tensor, scale: f32, out: Tensor) -> Result<(), TargetError> {
        self.emit_mul_quant_plane(g, x, up, scale, out, None)
    }
    fn emit_mul_quant_plane(
        &self,
        g: &mut GraphBuilder,
        x: Tensor,
        up: Tensor,
        scale: f32,
        out: Tensor,
        plane: Option<(usize, usize)>,
    ) -> Result<(), TargetError> {
        let tmp = g.alloc_f32(x.ch)?;
        self.emit_mul(g, x, up, tmp)?;
        g.quant_act(tmp, &Pwl::linear(scale), out, plane)?;
        g.free(tmp)
    }
}

impl Activation for Pwl {
    fn emit(&self, g: &mut GraphBuilder, x: Tensor, out: Tensor) -> Result<(), TargetError> {
        g.act(x, self, out)
    }
    fn emit_mul(&self, g: &mut GraphBuilder, x: Tensor, up: Tensor, out: Tensor) -> Result<(), TargetError> {
        g.act_mul(x, self, up, out)
    }
    fn emit_mul_quant_plane(
        &self,
        g: &mut GraphBuilder,
        x: Tensor,
        up: Tensor,
        scale: f32,
        out: Tensor,
        plane: Option<(usize, usize)>,
    ) -> Result<(), TargetError> {
        g.act_mul_quant_plane(x, up, self, scale, out, plane)
    }
}

/// A 32-segment table in the same breakpoint, slope, intercept order as [`Pwl`].
#[derive(Clone, Debug, PartialEq)]
pub struct Pwl32 {
    pub breaks: [f32; 31],
    pub slope: [f32; 32],
    pub icpt: [f32; 32],
}

impl Activation for Pwl32 {
    fn tables(&self) -> Option<[Pwl; 3]> {
        // A command has only 15 breakpoints. Keep segments 0..15, 15..17
        // and 17..32 in disjoint tables, zero elsewhere. Read x for the
        // last time before writing out, which can alias x.
        let table = |base: usize, active: std::ops::Range<usize>| Pwl {
            breaks: std::array::from_fn(|i| self.breaks[base + i]),
            slope: std::array::from_fn(|i| if active.contains(&(base + i)) { self.slope[base + i] } else { 0. }),
            icpt: std::array::from_fn(|i| if active.contains(&(base + i)) { self.icpt[base + i] } else { 0. }),
        };
        Some([table(0, 0..15), table(8, 15..17), table(16, 17..32)])
    }

    fn emit(&self, g: &mut GraphBuilder, x: Tensor, out: Tensor) -> Result<(), TargetError> {
        let [a, b, c] = self.tables().unwrap();
        let left = g.alloc_f32(x.ch)?;
        let middle = g.alloc_f32(x.ch)?;
        g.act(x, &a, left)?;
        g.act(x, &b, middle)?;
        g.binary(Binary::Add, left, middle, left)?;
        g.free(middle)?;
        g.act(x, &c, out)?;
        g.binary(Binary::Add, left, out, out)?;
        g.free(left)
    }
}

/// A tensor in the OUTPUT region (or, with `input`, the FP32 graph input in the INPUT region):
/// `ch` FP32 or INT8 values starting at unit `at`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub at: u32,
    pub ch: usize,
    pub int8: bool,
    pub input: bool,
}

impl Tensor {
    pub fn units(&self) -> u32 {
        units(if self.int8 { self.ch } else { 4 * self.ch })
    }
    /// Channels [from, from + ch) of this tensor.
    pub fn slice(&self, from: usize, ch: usize) -> Tensor {
        assert!(from + ch <= self.ch && from.is_multiple_of(LANES), "slice out of range or unaligned");
        Tensor { at: self.at + units(if self.int8 { from } else { 4 * from }), ch, ..*self }
    }
    /// Row r of a tensor holding `rows` rows back to back.
    pub fn row(&self, r: usize, rows: usize) -> Tensor {
        let ch = self.ch / rows;
        self.slice(r * ch, ch)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binary {
    Add,
    Mul,
}

impl Binary {
    /// Operation bits of word 13.
    fn bits(self) -> u32 {
        match self {
            Binary::Add => 0x6000,
            Binary::Mul => 0xA000,
        }
    }
}

/// The second operand of an elementwise command.
#[derive(Clone, Copy)]
enum Second<'a> {
    None,
    Tensor(&'a Tensor),
    /// FP32 constants at this unit of the weight section
    Weight(u32),
}

/// Builds the command stream, weight section and memory map of one graph.
pub struct GraphBuilder {
    /// Set by `mega_until`: emit `act_mul` as two layers (no preload into an unnamed bank).
    split_act_mul: bool,
    cmds: Vec<Command>,
    weight: Vec<u8>,
    layer: u32,
    top: u32,
    // Sorted live allocations. Gaps coalesce implicitly, including the unused tail.
    live: Vec<Tensor>,
    prefill: bool,
    decode_tiles: bool,
    fast_rsqrt: bool,
    fuse_add_rms: bool,
    input: Option<(usize, usize)>,
    output: Tensor,
    /// Descriptions of the graph input and output when they are not rank-2 FP32 vectors.
    input_layout: Option<TensorLayout>,
    output_layout: Option<TensorLayout>,
    /// Weight width of the linear layers added next, and the (layer, width) of every packed one.
    bits: u8,
    packed: Vec<(u32, u8)>,
}

/// An INT8 tensor over `pixels` pixels stored in blocks of 64 channels, `[K / 64][pixels][64]`,
/// in the OUTPUT region (or, with `input`, the graph input): the input layout of a linear layer
/// over many pixels (see [`m1a_rows`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Blocks {
    pub at: u32,
    pub k: usize,
    pub pixels: usize,
    pub input: bool,
}

/// FP32 values one elementwise command takes per operand (one SRAM bank).
pub const ELEMENTWISE_CHUNK: usize = m1a::BANK_UNITS as usize * m1a::UNIT / 4;

/// Values one quantizer or dequantizer takes: these commands carry the channel count in 16-bit
/// halves, and a count of 32768 gave wrong results on a DX-M1.
pub const QUANT_CHUNK: usize = ELEMENTWISE_CHUNK / 2;
/// Longest row of 64-channel blocks whose length in 16-value units fits the 8-bit field of a row sum.
pub const MAX_SUM_WIDTH: usize = 4032;

/// Ranges (start, length) of at most `step` values covering `total`.
fn chunks_of(total: usize, step: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..total).step_by(step).map(move |from| (from, step.min(total - from)))
}

/// Ranges (start, length) of at most [`ELEMENTWISE_CHUNK`] values covering `total`.
fn chunks(total: usize) -> impl Iterator<Item = (usize, usize)> {
    chunks_of(total, ELEMENTWISE_CHUNK)
}

impl GraphBuilder {
    /// A graph whose output is `out_ch` FP32 values at the start of the OUTPUT region.
    pub fn new(out_ch: usize) -> GraphBuilder {
        let output = Tensor { at: 0, ch: out_ch, int8: false, input: false };
        GraphBuilder {
            cmds: Vec::new(),
            weight: Vec::new(),
            layer: 0,
            top: output.units(),
            live: Vec::new(),
            prefill: false,
            decode_tiles: false,
            fast_rsqrt: false,
            fuse_add_rms: false,
            split_act_mul: false,
            input: None,
            output,
            input_layout: None,
            output_layout: None,
            bits: 8,
            packed: Vec::new(),
        }
    }

    /// Use the 1-table reciprocal square root (4 SRAM commands vs 6) inside RMSNorm.
    /// Defaults to `false` (3-table full-range rsqrt).
    pub fn set_fast_rsqrt(&mut self, fast: bool) {
        self.fast_rsqrt = fast;
    }

    /// Fuse residual add + store + RMSNorm + INT8 quantization into one SRAM layer on
    /// `mega_until` when `one_plane_norm` is enabled. Defaults to `false`.
    pub fn set_fuse_add_rms(&mut self, fuse: bool) {
        self.fuse_add_rms = fuse;
    }

    /// Weight width of the linear layers added from now on: 8 stores INT8, 7, 6, 5, 4 and 2 store
    /// packed weights (see [`m1a_pack`]), whose values must lie on that width's grid.
    pub fn weight_bits(&mut self, bits: u8) -> Result<(), TargetError> {
        if !m1a_pack::WIDTHS.contains(&bits) {
            return Err(TargetError::Invalid(format!("weight width {bits} (2, 4, 5, 6, 7 or 8)")));
        }
        self.bits = bits;
        Ok(())
    }

    /// A new linear layer's id; it is packed at finish when the current width is below 8.
    fn linear_layer(&mut self) -> u32 {
        let l = self.next_layer();
        if self.bits != 8 {
            self.packed.push((l, self.bits));
        }
        l
    }

    pub fn output(&self) -> Tensor {
        self.output
    }
    /// Declare one flat FP32 input before reading any of its slices.
    pub fn set_total_input(&mut self, total_ch: usize) -> Result<(), TargetError> {
        if self.input.is_some() || !self.cmds.is_empty() {
            return Err(TargetError::Invalid("the graph input must be declared first, once".into()));
        }
        if total_ch == 0 || !total_ch.is_multiple_of(LANES) || total_ch.checked_mul(4).is_none() {
            return Err(TargetError::Invalid(format!("expected a positive, 64-aligned input width, got {total_ch}")));
        }
        self.input = Some((total_ch, 4 * total_ch));
        Ok(())
    }

    fn check_input_slice(&self, src_unit: u32, ch: usize) -> Result<(), TargetError> {
        let (total, _) = self.input.ok_or_else(|| TargetError::Invalid("declare the flat input with set_total_input first".into()))?;
        if ch == 0 || !ch.is_multiple_of(LANES) || u64::from(src_unit) + (ch / 16) as u64 > (total / 16) as u64 {
            return Err(TargetError::Invalid(format!("INPUT slice of {ch} channels at unit {src_unit} outside aligned width {total}")));
        }
        Ok(())
    }
    fn alloc(&mut self, ch: usize, int8: bool) -> Result<Tensor, TargetError> {
        if ch == 0 || !ch.is_multiple_of(LANES) {
            return unsupported(format!("tensors of {ch} channels (multiples of 64 only)"));
        }
        let mut t = Tensor { at: self.output.units(), ch, int8, input: false };
        let mut pos = 0;
        for a in &self.live {
            if t.at + t.units() <= a.at {
                break;
            }
            t.at = a.at + a.units();
            pos += 1;
        }
        self.top = self.top.max(t.at + t.units());
        self.live.insert(pos, t);
        Ok(t)
    }

    /// The graph input: a rank-2 [1, K] FP32 vector that elementwise commands read straight from
    /// the INPUT region (no INT8 conversion). Slices of it are separate operands.
    pub fn input_f32(&mut self, k: usize) -> Result<Tensor, TargetError> {
        if self.input.is_some() || !self.cmds.is_empty() {
            return Err(TargetError::Invalid("the graph input must come first, once".into()));
        }
        if k == 0 || !k.is_multiple_of(LANES) {
            return unsupported(format!("graph inputs of {k} channels (multiples of 64 only)"));
        }
        self.input = Some((k, 4 * k));
        Ok(Tensor { at: 0, ch: k, int8: false, input: true })
    }

    /// FP32 values appended to the weight section on a 64-byte boundary; their position in units.
    fn constant(&mut self, v: &[f32]) -> u32 {
        self.weight.resize(self.weight.len().next_multiple_of(m1a::UNIT), 0);
        let at = units(self.weight.len());
        self.weight.extend(v.iter().flat_map(|x| x.to_le_bytes()));
        self.weight.resize(self.weight.len().next_multiple_of(m1a::UNIT), 0);
        at
    }

    /// Release a complete allocation after the last command reading it or any
    /// of its views. The graph output remains reserved at offset zero.
    pub fn free(&mut self, t: Tensor) -> Result<(), TargetError> {
        let Some(i) = self.live.iter().position(|&a| a == t) else {
            return Err(TargetError::Invalid(format!("not a live scratch allocation: {t:?}")));
        };
        self.live.remove(i);
        Ok(())
    }

    /// Reclaim a dead suffix after an in-place operation on a scratch tensor.
    fn keep_prefix(&mut self, t: Tensor, ch: usize) -> Tensor {
        let prefix = t.slice(0, ch);
        *self.live.iter_mut().find(|a| **a == t).expect("live scratch tensor") = prefix;
        prefix
    }
    pub fn alloc_f32(&mut self, ch: usize) -> Result<Tensor, TargetError> {
        self.alloc(ch, false)
    }
    pub fn alloc_i8(&mut self, ch: usize) -> Result<Tensor, TargetError> {
        self.alloc(ch, true)
    }
    fn next_layer(&mut self) -> u32 {
        let l = self.layer;
        self.layer += 1;
        l
    }
    fn push(&mut self, mut c: Command, layer: u32) {
        c.set_halves(2, layer, self.cmds.len() as u32);
        self.cmds.push(c);
    }

    /// The graph input: a rank-2 [1, K] FP32 vector converted to INT8 with (inv, off) into `dst`.
    pub fn input_flat(&mut self, k: usize, inv: f32, off: f32, dst: Tensor) -> Result<(), TargetError> {
        self.input_pixels(k, 1, inv, off, dst)
    }

    /// Convert a slice of INPUT directly to INT8. Source offsets count 64-byte units.
    pub fn input_flat_slice(&mut self, src_unit: u32, ch: usize, inv: f32, off: f32, dst: Tensor) -> Result<(), TargetError> {
        self.check_input_slice(src_unit, ch)?;
        self.convert_input(src_unit, ch, 1, inv, off, dst)
    }

    /// Convert pixel-major FP32 vectors to INT8, interleaved by 64-channel group.
    pub fn input_pixels(&mut self, k: usize, pixels: usize, inv: f32, off: f32, dst: Tensor) -> Result<(), TargetError> {
        if self.input.is_some() || !self.cmds.is_empty() {
            return Err(TargetError::Invalid("the input conversion must come first, once".into()));
        }
        self.convert_input(0, k, pixels, inv, off, dst)?;
        self.input = Some((dst.ch, 4 * dst.ch));
        Ok(())
    }

    /// Legacy 2-pixel input conversion matching `origin/main` byte-for-byte.
    fn input_pixels_legacy(&mut self, k: usize, pixels: usize, inv: f32, off: f32, dst: Tensor) -> Result<(), TargetError> {
        if self.input.is_some() || !self.cmds.is_empty() {
            return Err(TargetError::Invalid("the input conversion must come first, once".into()));
        }
        if !dst.int8 || dst.ch != k * pixels || !k.is_multiple_of(LANES) {
            return Err(TargetError::Invalid(format!("input of {pixels} x {k} channels into {dst:?}")));
        }
        if (k / LANES).checked_mul(pixels).and_then(|u| u.checked_mul(4)).is_none_or(|u| u > m1a::BANK_UNITS as usize) {
            return self.input_pixels(k, pixels, inv, off, dst);
        }
        let (kc, px, k32) = ((k / LANES) as u32, pixels as u32, k as u32);
        let layer = self.next_layer();
        let mut c = Command::default();
        c.set(0, CLS_INPUT_CONVERT);
        c.set(1, 0x4040_2000); // OPAQUE
        c.set(13, 0x60_0088); // OPAQUE conversion flags
        c.set(14, 0x7F);
        c.set(15, 0xFFFF_FF80); // INT8 clamp 127 / -128
        c.set_f32(17, inv);
        c.set_f32(18, off);
        c.set(83, 0x81); // OPAQUE
        c.set_halves(85, 4 * kc * px, 4);
        c.set_halves(86, 4 * kc, px);
        c.set(87, 0x4_0000);
        c.set(92, 0x8001_0004); // OPAQUE
        c.set_halves(94, k32, k32);
        c.set_halves(95, px, 1);
        c.set(96, px);
        c.set_halves(97, k32, px);
        c.set(98, 0x1_0000);
        c.set(101, 0x21); // OPAQUE
        c.set(102, 0x41_0000); // OPAQUE
        c.set(113, 0x2000_0000);
        c.set(116, kc * px);
        c.set(118, 0x1E00); // OPAQUE
        c.set(119, 0x4000_0001); // OPAQUE
        c.set_bytes(120, [0, NO_EVENT, 1, NO_EVENT]);
        c.set(125, 1);
        c.set_halves(134, m1a::DMA, 4 * kc * px); // FP32 input, 64-byte units
        c.set(135, 4 * kc * px);
        c.set(137, 4 * kc * px);
        c.set(138, sram(0));
        Self::second_block(&mut c, kc * px);
        c.set(205, NONE4); // no PE1 banks
        self.push(c, layer);
        let mut st = Command::default();
        st.set(0, CLS_STORE_INPUT);
        st.set_halves(94, k32, 0);
        st.set(120, NONE4);
        st.set(125, 2);
        store(&mut st, 139, kc * px, dst.at, sram(1));
        st.set(205, NONE4);
        self.push(st, layer);
        self.input = Some((k * pixels, k * pixels * 4));
        Ok(())
    }

    fn convert_input(&mut self, src_unit: u32, k: usize, pixels: usize, inv: f32, off: f32, dst: Tensor) -> Result<(), TargetError> {
        if !dst.int8 || k.checked_mul(pixels) != Some(dst.ch) || !inv.is_finite() || !off.is_finite() {
            return Err(TargetError::Invalid(format!("input of {pixels} x {k} channels into {dst:?}")));
        }
        let cmds = m1a::batch::input_commands(k, pixels, inv, off, dst.at)?;
        let layer = self.next_layer();
        for mut c in cmds {
            if c.high(134) != 0 {
                c.set(136, c.get(136) + src_unit);
            }
            self.push(c, layer);
        }
        Ok(())
    }

    fn linear_spec(x: Tensor, pixels: usize, out: Tensor) -> Result<LinearSpec, TargetError> {
        if !x.int8
            || out.int8
            || x.input
            || out.input
            || !(1..=128).contains(&pixels)
            || !x.ch.is_multiple_of(pixels)
            || !out.ch.is_multiple_of(pixels)
        {
            return Err(TargetError::Invalid(format!("linear from {x:?} to {out:?} over {pixels} pixels")));
        }
        let (k, n) = (x.ch / pixels, out.ch / pixels);
        if !(LANES..=32768).contains(&k) || !(LANES..=65472).contains(&n) || !k.is_multiple_of(LANES) || !n.is_multiple_of(LANES) {
            return unsupported(format!("linear K={k}, N={n} over {pixels} pixels (64-aligned K and N required)"));
        }
        Ok(LinearSpec { k, n, flat_input: false })
    }

    fn linear_commands(&self, x: Tensor, pixels: usize, out: Tensor) -> Result<(m1a::Plan, Vec<Command>), TargetError> {
        let spec = Self::linear_spec(x, pixels, out)?;
        let base = units(self.weight.len());
        let nq = m1a::ceil_div(spec.n, 16) * 16;
        let place = Placement {
            layer: Some(self.layer),
            dram_in: Some(x.at),
            dram_out: Some(out.at),
            weights: Some((base, base + (nq / 16) as u32, base + units(8 * nq))),
        };
        if self.decode_tiles || self.prefill || pixels > 2 {
            m1a::batch::linear_commands(spec, pixels, place, self.cmds.len(), self.decode_tiles)
        } else {
            let p = m1a::plan_placed(spec, pixels, place)?;
            let cmds = m1a::tile_commands(&p, self.cmds.len());
            Ok((p, cmds))
        }
    }

    /// y = S (W x) + b. The INT8 input has all pixels of one 64-channel group
    /// together. The FP32 output holds one contiguous row per pixel.
    pub fn linear(&mut self, x: Tensor, pixels: usize, q: &[i8], s: &[f32], b: &[f32], out: Tensor) -> Result<(), TargetError> {
        let (p, cmds) = self.linear_commands(x, pixels, out)?;
        let packed = m1a::pack_weights(&p, q, s, b)?;
        self.linear_layer();
        if self.weight.is_empty() {
            self.weight = packed;
        } else {
            self.weight.extend(packed);
        }
        self.cmds.extend(cmds);
        Ok(())
    }

    /// The graph input as INT8 blocks over `pixels` pixels of K channels: the device's own INT8
    /// values, written by the host (the `FORMATTED` encoding of DEEPX's uint8-input graphs).
    /// `layout` describes it to the runtime (logical shape and encoding).
    pub fn input_blocks(&mut self, k: usize, pixels: usize, layout: TensorLayout) -> Result<Blocks, TargetError> {
        if self.input.is_some() || !self.cmds.is_empty() {
            return Err(TargetError::Invalid("the graph input must come first, once".into()));
        }
        if k == 0 || !k.is_multiple_of(LANES) || layout.size != k * pixels {
            return Err(TargetError::Invalid(format!("blocked input of {pixels} x {k} channels described as {layout:?}")));
        }
        self.input = Some((k * pixels, k * pixels));
        self.input_layout = Some(layout);
        Ok(Blocks { at: 0, k, pixels, input: true })
    }

    pub fn alloc_blocks(&mut self, k: usize, pixels: usize) -> Result<Blocks, TargetError> {
        let t = self.alloc_i8(k * pixels)?;
        Ok(Blocks { at: t.at, k, pixels, input: false })
    }

    /// Describe the graph output to the runtime instead of as a rank-2 FP32 vector.
    pub fn output_layout(&mut self, layout: TensorLayout) {
        self.output_layout = Some(layout);
    }

    /// y = S (W x) + b for pixels [first, first + count) of the blocked INT8 tensor `x`, written
    /// to `out` as `count` FP32 rows of N (q is N x K row-major), tiled as DEEPX tiles its
    /// many-pixel compiles.
    pub fn linear_rows(&mut self, x: Blocks, px: (usize, usize), w: (&[i8], &[f32], &[f32]), out: Tensor) -> Result<(), TargetError> {
        self.linear_rows_split(x, px, w, (out, None))
    }

    /// As [`Self::linear_rows`], with the rows from pixel `s` on (counted from `first`) written
    /// to the second tensor instead: `outs` = (rows before s, Some((s, rows from s))).
    pub fn linear_rows_split(
        &mut self,
        x: Blocks,
        (first, count): (usize, usize),
        (q, s, b): (&[i8], &[f32], &[f32]),
        (out, second): (Tensor, Option<(usize, Tensor)>),
    ) -> Result<(), TargetError> {
        let rows = second.map_or(count, |(s, _)| s);
        if first + count > x.pixels || out.int8 || out.input || rows == 0 || rows > count || !out.ch.is_multiple_of(rows) {
            return Err(TargetError::Invalid(format!("linear over pixels {first}+{count} of {x:?} into {out:?}")));
        }
        let (k, n) = (x.k, out.ch / rows);
        let mut p = m1a_rows::plan_rows(k, n, count)?;
        if let Some((s, _)) = second
            && 2 * s == count
            && !(0..p.groups.len()).any(|g| p.groups[..g].iter().sum::<usize>() == s)
        {
            // halves that do not meet at a group boundary: the half's groups, once per half
            let mut h = m1a_rows::plan_rows(k, n, s)?;
            h.groups = h.groups.repeat(2);
            h.pixels = count;
            p = h;
        }
        let split = match second {
            None => None,
            Some((s, t)) => {
                let starts: Vec<usize> = (0..p.groups.len()).map(|g| p.groups[..g].iter().sum()).collect();
                if t.int8 || t.input || t.ch != (count - s) * n || !starts.contains(&s) {
                    return unsupported(format!("rows from pixel {s} into {t:?}: not a pixel-group boundary of {:?}", p.groups));
                }
                Some((s, t.at))
            }
        };
        let base = units(self.weight.len());
        p.place = m1a_rows::RowPlace {
            layer: self.linear_layer(),
            input: (x.at, x.pixels, first, x.input),
            output: (out.at, units(4 * n)),
            split,
            weights: (base, base + (n / 16) as u32, base + units(8 * n)),
        };
        self.weight.extend(m1a::pack_kn(n, k, k, q, s, b)?);
        for c in m1a_rows::commands(&p, self.cmds.len()) {
            self.cmds.push(c);
        }
        Ok(())
    }

    /// INT8 blocks of `count` FP32 rows of K channels (`src`, OUTPUT region): q = clamp(round(
    /// r15(r15(t15(x) inv) + off))) into pixels [first, first + count) of `dst`, a few pixels
    /// per command (one layer per command and its store).
    pub fn convert_rows(
        &mut self,
        src: Tensor,
        count: usize,
        (inv, off): (f32, f32),
        dst: Blocks,
        first: usize,
    ) -> Result<(), TargetError> {
        let k = dst.k;
        if src.int8 || src.input || dst.input || src.ch != count * k || first + count > dst.pixels {
            return Err(TargetError::Invalid(format!("conversion of {src:?} ({count} rows) into {dst:?} from pixel {first}")));
        }
        let mut done = 0;
        for gs in m1a_rows::conversion_groups(k, count)? {
            let layer = self.next_layer();
            let (c, bank) = m1a_rows::convert(k, gs, (src.at + units(4 * k * done), true), inv, off);
            self.push(c, layer);
            self.push(m1a_rows::store_blocks(k, gs, bank, (dst.at, dst.pixels, first + done)), layer);
            done += gs;
        }
        Ok(())
    }

    /// Results, second operands and quantizer operands live in the OUTPUT region.
    fn check_written(ts: &[&Tensor]) -> Result<(), TargetError> {
        if ts.iter().any(|t| t.input) {
            return Err(TargetError::Invalid(format!("{ts:?}: only a first elementwise operand may read the INPUT region")));
        }
        Ok(())
    }

    /// As [`Self::linear`] with K cut into `parts` equal slices (multiples of 64 channels): one
    /// linear layer per slice, each into its own FP32 tensor, then FP32 adds into `out`. A layer
    /// with a wide input then gets the double-buffered tiling of its narrower slices.
    pub fn linear_split(
        &mut self,
        x: Tensor,
        pixels: usize,
        (q, s, b): (&[i8], &[f32], &[f32]),
        out: Tensor,
        parts: usize,
    ) -> Result<(), TargetError> {
        if parts <= 1 {
            return self.linear(x, pixels, q, s, b, out);
        }
        let (k, n) = (x.ch / pixels.max(1), out.ch / pixels.max(1));
        let kp = k / parts;
        if kp * parts != k || !kp.is_multiple_of(LANES) || q.len() != n * k {
            return unsupported(format!("splitting K={k} into {parts} slices of a multiple of 64 channels"));
        }
        let zeros = vec![0.0; b.len()];
        let mut acc: Option<Tensor> = None;
        for j in 0..parts {
            let qj: Vec<i8> = (0..n).flat_map(|r| q[r * k + j * kp..r * k + (j + 1) * kp].iter().copied()).collect();
            let yj = self.alloc_f32(out.ch)?;
            self.linear(x.slice(pixels * j * kp, pixels * kp), pixels, &qj, s, if j == 0 { b } else { &zeros }, yj)?;
            acc = Some(match acc {
                None => yj,
                Some(a) => {
                    let sum = if j + 1 == parts { out } else { self.alloc_f32(out.ch)? };
                    self.binary(Binary::Add, a, yj, sum)?;
                    sum
                }
            });
        }
        Ok(())
    }

    /// Split K without changing the input quantization or requantizing partial results.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_ksplit(
        &mut self,
        x: Tensor,
        pixels: usize,
        q: &[i8],
        s: &[f32],
        b: &[f32],
        out: Tensor,
        chunks: usize,
    ) -> Result<(), TargetError> {
        if chunks > (32768 / LANES).min(x.ch / LANES) {
            return Err(TargetError::Invalid("too many K chunks".into()));
        }
        self.linear_ksplit_grouped(x, pixels, q, &vec![s; chunks], b, out)
    }

    /// One row-scale vector per K group. The bias belongs to the entire dot
    /// product, so only the first group contributes it (once per pixel).
    pub fn linear_ksplit_grouped(
        &mut self,
        x: Tensor,
        pixels: usize,
        q: &[i8],
        scales: &[&[f32]],
        b: &[f32],
        out: Tensor,
    ) -> Result<(), TargetError> {
        let LinearSpec { k, n, .. } = Self::linear_spec(x, pixels, out)?;
        let widths = split_k(k, scales.len())?;
        if !n.is_multiple_of(LANES) || q.len() != n * k || b.len() != n || scales.iter().any(|s| s.len() != n) {
            return Err(TargetError::Invalid(format!("expected aligned q {n}x{k}, scales and bias of {n}")));
        }
        if scales.len() == 1 {
            return self.linear(x, pixels, q, scales[0], b, out);
        }
        let mut acc = self.alloc_f32(out.ch)?;
        let mut tmp = self.alloc_f32(out.ch)?;
        let zeros = vec![0.0; n];
        let mut part = Vec::with_capacity(n * widths[0]);
        let mut offset = 0;
        for (i, (&width, &scale)) in widths.iter().zip(scales).enumerate() {
            part.clear();
            for row in q.chunks_exact(k) {
                part.extend_from_slice(&row[offset..offset + width]);
            }
            // Even for multiple pixels this is a view, with no data movement.
            let input = x.slice(pixels * offset, pixels * width);
            offset += width;
            if i == 0 {
                self.linear(input, pixels, &part, scale, b, acc)?;
                continue;
            }
            self.linear(input, pixels, &part, scale, &zeros, tmp)?;
            // Both inputs are loaded into SRAM before the separate store. We can
            // replace tmp in place, then use the previous accumulator as scratch.
            let dst = if i + 1 == scales.len() { out } else { tmp };
            const BANK_FLOATS: usize = m1a::BANK_BYTES / 4;
            for start in (0..out.ch).step_by(BANK_FLOATS) {
                let len = (out.ch - start).min(BANK_FLOATS);
                self.binary(Binary::Add, acc.slice(start, len), tmp.slice(start, len), dst.slice(start, len))?;
            }
            std::mem::swap(&mut acc, &mut tmp);
        }
        self.free(acc)?;
        self.free(tmp)
    }

    fn check_f32(ts: &[&Tensor], ch: usize) -> Result<(), TargetError> {
        if ts.iter().any(|t| t.int8 || t.ch != ch) {
            return Err(TargetError::Invalid(format!("elementwise operands {ts:?} must be FP32 of {ch} channels")));
        }
        if ch > m1a::BANK_BYTES / 4 {
            return unsupported(format!("elementwise commands over {ch} channels (one SRAM bank per operand)"));
        }
        Ok(())
    }

    /// Words shared by the elementwise, quantizer and dequantizer commands.
    fn common(c: &mut Command) {
        c.set(92, 0x8001_0004); // OPAQUE
        c.set(102, 0x41_0000); // OPAQUE
        c.set(125, 1);
        c.set(205, NONE4);
    }

    /// Second-block words of the elementwise and quantizer commands (OPAQUE).
    fn second_block(c: &mut Command, last: u32) {
        for (w, v) in [
            (168, 1),
            (170, 0x1_0001),
            (171, 1),
            (172, 1),
            (173, 0x1_0000),
            (177, 0x1_0004),
            (187, 0x41_0000),
            (198, 0x4000_0001),
            (200, 1),
        ] {
            c.set(w, v);
        }
        c.set(201, last);
        c.set(210, 1);
    }

    /// Operand loads: the first operand into bank 0 (unary) or bank 2 (binary), the second into
    /// bank 0; a constant operand instead comes from the weight section into bank 2 and the first
    /// operand stays in bank 0. A first operand in the INPUT region loads with descriptor class
    /// 0x4001 (as the input conversion's FP32 load), one in the OUTPUT region with 0xC001.
    fn loads(c: &mut Command, a: &Tensor, b: Second) {
        let u = a.units();
        let first = match b {
            Second::None => NO_EVENT,
            Second::Tensor(b) => {
                c.set_halves(126, DMA_SECOND, u);
                c.set(127, u);
                c.set(128, b.at);
                c.set(129, sram(0));
                2
            }
            Second::Weight(at) => {
                c.set(130, m1a::DMA);
                c.set_halves(131, u, u);
                c.set(132, at);
                c.set(133, sram(2));
                2
            }
        };
        c.set_halves(134, if a.input { m1a::DMA } else { DMA_INT8_IN }, u);
        c.set(135, u);
        c.set(136, a.at);
        c.set(137, u);
        c.set(138, sram(if matches!(b, Second::Tensor(_)) { 2 } else { 0 }));
        c.set_bytes(120, [0, NO_EVENT, 1, first]);
    }

    fn store_after(&mut self, out: &Tensor, layer: u32, int8: bool) {
        self.store_strided(out, out.ch, layer, int8, None);
    }

    /// Store of `ch` values from SRAM bank 1; with `plane = (i, n)` the 64-value groups go to
    /// plane i of n planes interleaved every 64 values in `out` (one unit each, n units apart).
    fn store_strided(&mut self, out: &Tensor, ch: usize, layer: u32, int8: bool, plane: Option<(usize, usize)>) {
        let mut c = Command::default();
        c.set(0, if int8 { CLS_STORE_INPUT } else { CLS_STORE });
        c.set_halves(94, ch as u32, 0);
        c.set(120, NONE4);
        c.set(125, 2);
        match plane {
            None => store(&mut c, 139, out.units(), out.at, sram(1)),
            Some((i, n)) => {
                c.set_halves(139, 0x4000 | (ch / LANES) as u32, 1);
                c.set(140, n as u32);
                c.set(141, out.at + i as u32);
                c.set(142, 1);
                c.set(143, sram(1));
            }
        }
        c.set(205, NONE4);
        self.push(c, layer);
    }

    /// FP32 elementwise command (w13 op flags, scales w17 / w21) plus its store.
    #[allow(clippy::too_many_arguments)]
    fn elementwise(&mut self, flags: u32, a: &Tensor, b: Second, s: f32, sb: f32, pwl: Option<&Pwl>, out: &Tensor) {
        let u = a.units();
        let mut c = Command::default();
        c.set(0, CLS_ELEMENTWISE);
        c.set(1, 0x4040_2000); // OPAQUE
        c.set(13, flags);
        c.set_f32(17, if !matches!(b, Second::None) { sb } else { s });
        if let Some(p) = pwl {
            p.write(&mut c);
        }
        c.set(83, 1);
        c.set_halves(85, u, u);
        c.set_halves(86, u, 1);
        if !matches!(b, Second::None) {
            c.set_f32(21, s);
            c.set(87, 1);
            c.set_halves(88, u, u);
            c.set(89, 0x1_0000);
        }
        Self::common(&mut c);
        if matches!(b, Second::Weight(_)) {
            c.set(125, 0x41); // as a linear tile that fetches weights
        }
        c.set_halves(94, LANES as u32, 0);
        c.set(113, 0x2000_0000 | u);
        c.set(114, u);
        c.set(115, 1);
        c.set(116, u);
        c.set(118, 4); // OPAQUE
        Self::loads(&mut c, a, b);
        Self::second_block(&mut c, u);
        let layer = self.next_layer();
        self.push(c, layer);
        self.store_after(out, layer, false);
    }

    /// The graph input: a rank-2 [1, K] FP32 vector kept in FP32 as out = s * x, read by an
    /// elementwise command straight from the INPUT region (no INT8 conversion).
    pub fn input_scaled(&mut self, k: usize, s: f32, out: Tensor) -> Result<(), TargetError> {
        self.set_total_input(k)?;
        self.input_copy_slice(0, k, s, out).inspect_err(|_| self.input = None)
    }

    /// Copy an aligned FP32 vector through SRAM by DMA, preserving all bits.
    pub fn copy_f32(&mut self, src: Tensor, dst: Tensor) -> Result<(), TargetError> {
        Self::check_f32(&[&src, &dst], src.ch)?;
        Self::check_written(&[&dst])?;
        if src.ch == 0 || !src.ch.is_multiple_of(LANES) {
            return Err(TargetError::Invalid(format!("FP32 DMA copy requires a nonempty 64-aligned vector, got {}", src.ch)));
        }
        if src.input {
            self.check_input_slice(src.at, src.ch)?;
        }
        let u = src.units();
        let layer = self.next_layer();
        let mut load = Command::default();
        load.set(120, NONE4);
        load.set_halves(134, if src.input { m1a::DMA } else { DMA_INT8_IN }, u);
        load.set(135, u);
        load.set(136, src.at);
        load.set(137, u);
        load.set(138, sram(0));
        load.set(205, NONE4);
        self.push(load, layer);
        step_a::emit_store_1pe(self, layer, CLS_STORE, dst.ch, u, dst.at, 0);
        Ok(())
    }

    /// Copy and scale FP32 values at a 64-byte unit offset in INPUT into OUTPUT.
    pub fn input_copy_slice(&mut self, src_unit: u32, ch: usize, s: f32, out: Tensor) -> Result<(), TargetError> {
        self.check_input_slice(src_unit, ch)?;
        Self::check_f32(&[&out], ch)?;
        Self::check_written(&[&out])?;
        if !s.is_finite() {
            return Err(TargetError::Invalid("non-finite input scale".into()));
        }
        let x = Tensor { at: src_unit, ch, int8: false, input: true };
        let first = self.cmds.len();
        self.elementwise(0x80, &x, Second::None, s, 1.0, None, &out);
        self.cmds[first].set_halves(134, m1a::DMA, x.units());
        Ok(())
    }

    /// Add FP32 values at a 64-byte unit offset in INPUT to an OUTPUT tensor `b`, storing in `out`.
    pub fn input_add_slice(&mut self, src_unit: u32, b: Tensor, out: Tensor) -> Result<(), TargetError> {
        let ch = b.ch;
        self.check_input_slice(src_unit, ch)?;
        Self::check_f32(&[&b, &out], ch)?;
        Self::check_written(&[&b, &out])?;
        let x = Tensor { at: src_unit, ch, int8: false, input: true };
        let first = self.cmds.len();
        self.elementwise(Binary::Add.bits() | 0x80, &x, Second::Tensor(&b), 1.0, 1.0, None, &out);
        self.cmds[first].set_halves(134, m1a::DMA, x.units());
        Ok(())
    }

    /// Multiply FP32 values at a 64-byte unit offset in INPUT by an OUTPUT tensor `b`, storing in `out`.
    pub fn input_mul_slice(&mut self, src_unit: u32, b: Tensor, out: Tensor) -> Result<(), TargetError> {
        let ch = b.ch;
        self.check_input_slice(src_unit, ch)?;
        Self::check_f32(&[&b, &out], ch)?;
        Self::check_written(&[&b, &out])?;
        let x = Tensor { at: src_unit, ch, int8: false, input: true };
        let first = self.cmds.len();
        self.elementwise(Binary::Mul.bits() | 0x80, &x, Second::Tensor(&b), 1.0, 1.0, None, &out);
        self.cmds[first].set_halves(134, m1a::DMA, x.units());
        Ok(())
    }

    /// Prefetch one contiguous FP32 vector from each of WEIGHT and OUTPUT.
    /// The weight vector has no scale or bias prefix.
    fn prefetch_vec(&mut self, x: Tensor, v: &[f32], out: Tensor, bank: u32) -> Result<u32, TargetError> {
        if v.is_empty() || !v.len().is_multiple_of(LANES) || !v.iter().all(|a| a.is_finite()) {
            return Err(TargetError::Invalid("expected a finite, nonempty constant vector aligned to 64 channels".into()));
        }
        Self::check_f32(&[&x, &out], v.len())?;
        Self::check_written(&[&x, &out])?;
        let layer = self.next_layer();
        let u = x.units();
        let offset = units(self.weight.len());
        self.weight.resize(offset as usize * m1a::UNIT, 0);
        self.weight.extend(v.iter().flat_map(|a| a.to_le_bytes()));
        let mut c = Command::default();
        c.set(120, NONE4);
        c.set(125, 0x40);
        c.set(130, m1a::DMA);
        c.set_halves(131, u, u);
        c.set(132, offset);
        c.set(133, sram(4));
        c.set_halves(134, DMA_INT8_IN, u);
        c.set(135, u);
        c.set(136, x.at);
        c.set(137, u);
        c.set(138, sram(bank));
        c.set(205, NONE4);
        self.push(c, layer);
        Ok(layer)
    }

    /// One PE0 instruction with both operands already in SRAM. The ALU
    /// runs without the DRAM input block, and PE1 carries its idle marker.
    fn sram_op(flags: u32, u: u32, src: u8, rhs: u8, dst: u8) -> Command {
        let mut c = Command::default();
        Self::common(&mut c);
        c.set(0, CLS_ELEMENTWISE);
        c.set(13, flags);
        if flags == 0 {
            c.set(1, 0x4080_2000);
            c.set(92, 0x8001_000a);
        } else {
            c.set(1, 0x4000_0000);
            c.set_f32(17, 1.);
            if rhs != NO_EVENT || flags == 0xa0 {
                c.set_f32(21, 1.);
            }
            c.set_halves(85, u, 0);
        }
        c.set_halves(94, LANES as u32, 0);
        c.set(116, u);
        c.set(118, 4);
        c.set_bytes(120, [src, NO_EVENT, dst, rhs]);
        c.set(177, 0x8001_0000);
        c.set_halves(179, LANES as u32, 0);
        c.set(187, 0x41_0000);
        c
    }

    fn mul_prefetched(&mut self, out: Tensor, layer: u32) {
        let u = out.units();
        let mut mul = Self::sram_op(0x8080, u, 6, 4, 1);
        mul.set(87, 1);
        mul.set_halves(88, u, 0);
        mul.set_halves(89, 1, 0);
        self.push(mul, layer);
        self.store_after(&out, layer, false);
    }

    /// Multiply SRAM bank 6 by SRAM bank 4, scale by `scale`, and quantize directly to INT8 in `out`.
    fn mul_prefetched_quant(&mut self, out: Tensor, channels: usize, scale: f32, layer: u32, plane: Option<(usize, usize)>) {
        let ch = channels as u32;
        let q = units(channels);
        let u = units(4 * channels);
        let mut c = Command::default();
        c.set(0, CLS_INPUT_CONVERT);
        c.set(1, 0x4000_0000);
        c.set(13, 0x60_0088 | Binary::Mul.bits());
        c.set(14, 0x7F);
        c.set(15, 0xFFFF_FF80);
        c.set_f32(17, scale);
        c.set_f32(19, 0.0);
        c.set_f32(21, 1.0);
        c.set(83, 0x41);
        c.set_halves(85, u, 4);
        c.set_halves(86, u, 1);
        c.set(87, 0x4_0001);
        c.set_halves(88, 4, u);
        c.set(89, 0x1_0004);
        Self::common(&mut c);
        c.set_halves(94, ch, ch);
        c.set(95, 0x1_0001);
        c.set(96, 1);
        c.set_halves(97, ch, 1);
        c.set(98, 0x1_0000);
        c.set(101, 0x21);
        c.set(113, 0x2000_0000);
        c.set(116, q);
        c.set(118, 0x1E00);
        c.set(119, 0x4000_0001);
        c.set_bytes(120, [6, NO_EVENT, 1, 4]);
        Self::second_block(&mut c, q);
        self.push(c, layer);
        self.store_strided(&out, channels, layer, true, plane);
    }

    /// out[i] = x[i] * vec[i], including zero coefficients.
    pub fn mul_const_vec(&mut self, x: Tensor, vec: &[f32], out: Tensor) -> Result<(), TargetError> {
        let layer = self.prefetch_vec(x, vec, out, 6)?;
        self.mul_prefetched(out, layer);
        Ok(())
    }

    /// The commands that sum a row and broadcast its result hold the row length in 8-bit fields.
    fn check_sum_width(channels: usize) -> Result<(), TargetError> {
        if channels > MAX_SUM_WIDTH {
            return unsupported(format!("RMSNorm over {channels} values, at most {MAX_SUM_WIDTH} fit in one command"));
        }
        Ok(())
    }

    /// One-row RMSNorm. Bank 1 retains x and bank 4 retains gamma until
    /// the mean square and reciprocal square root are complete.
    pub fn rmsnorm(&mut self, x: Tensor, gamma: &[f32], eps: f32, out: Tensor) -> Result<(), TargetError> {
        Self::check_sum_width(x.ch)?;
        if !eps.is_finite() || eps <= 0. {
            return Err(TargetError::Invalid("RMSNorm epsilon must be finite and positive".into()));
        }
        let layer = self.prefetch_vec(x, gamma, out, 1)?;
        let u = x.units();
        self.push(Self::sram_op(0xa0, u, 1, NO_EVENT, 6), layer);

        let mut sum = Self::sram_op(0, 1, 6, NO_EVENT, 0);
        sum.set(121, (4 << 24) | (u << 12) | u);
        sum.set_halves(122, u, 1); // total units, row count
        self.push(sum, layer);

        let mut mean = Self::sram_op(0x80, 1, 0, NO_EVENT, 2);
        mean.set_f32(17, 1. / x.ch as f32);
        mean.set_f32(18, eps);
        self.push(mean, layer);
        if self.fast_rsqrt {
            rsqrt::emit_fast(self, layer, eps);
        } else {
            rsqrt::emit(self, layer);
        }

        let mut broadcast = Self::sram_op(0x8080, u, 1, 0, 6);
        broadcast.set(75, (1 << 24) | (u << 16) | x.ch as u32);
        self.push(broadcast, layer);
        self.mul_prefetched(out, layer);
        Ok(())
    }

    /// Prefetch a constant FP32 vector (distinct WEIGHT range) into one SRAM bank on PE0.
    fn prefetch_const_bank(&mut self, v: &[f32], bank: u32, layer: u32) {
        let off = self.constant(v);
        let u = units(4 * v.len());
        let mut pf = Command::default();
        pf.set(120, NONE4);
        pf.set(125, 0x40);
        pf.set(130, m1a::DMA);
        pf.set_halves(131, u, u);
        pf.set(132, off);
        pf.set(133, sram(bank));
        pf.set(205, NONE4);
        self.push(pf, layer);
    }

    /// One-row LayerNorm: `((x - mean(x)) / sqrt(var(x) + eps)) * gamma + beta`.
    /// Uses one single-PE SRAM layer for `64 <= D <= MAX_SUM_WIDTH` and a 2-half single-PE
    /// SRAM layer for `MAX_SUM_WIDTH < D <= 2 * MAX_SUM_WIDTH` (128-aligned, e.g. `D = 4096`).
    pub fn layernorm(&mut self, x: Tensor, gamma: &[f32], beta: Option<&[f32]>, eps: f32, out: Tensor) -> Result<(), TargetError> {
        let d = x.ch;
        if !eps.is_finite() || eps <= 0. {
            return Err(TargetError::Invalid("LayerNorm epsilon must be finite and positive".into()));
        }
        if gamma.is_empty() || gamma.len() != d || !gamma.iter().all(|v| v.is_finite()) {
            return Err(TargetError::Invalid("LayerNorm gamma must be finite and match tensor width".into()));
        }
        if let Some(b) = beta
            && (b.len() != d || !b.iter().all(|v| v.is_finite()))
        {
            return Err(TargetError::Invalid("LayerNorm beta must be finite and match tensor width".into()));
        }
        Self::check_f32(&[&x, &out], d)?;
        Self::check_written(&[&x, &out])?;

        let emit_vec_bin = |g: &mut Self, layer: u32, op: u32, u: u32, src: u8, rhs: u8, dst: u8| {
            let mut c = Self::sram_op(op, u, src, rhs, dst);
            if u > 1 {
                c.set(87, 1);
                c.set_halves(88, u, 0);
                c.set_halves(89, 1, 0);
            }
            g.push(c, layer);
        };

        if d <= MAX_SUM_WIDTH {
            let layer = self.prefetch_vec(x, gamma, out, 1)?;
            let u = x.units();
            if let Some(b) = beta {
                self.prefetch_const_bank(b, 5, layer);
            }

            let mut sum_x = Self::sram_op(0, 1, 1, NO_EVENT, 0);
            sum_x.set(121, (4 << 24) | ((d as u32) << 8) | u);
            sum_x.set_halves(122, u, 1);
            self.push(sum_x, layer);

            let mut mean = Self::sram_op(0x80, 1, 0, NO_EVENT, 2);
            mean.set_f32(17, 1. / d as f32);
            mean.set_f32(18, 0.);
            self.push(mean, layer);

            let mut sub = Self::sram_op(0xC080, u, 1, 2, 3);
            sub.set(75, (1 << 24) | (u << 16) | d as u32);
            self.push(sub, layer);

            self.push(Self::sram_op(0xa0, u, 3, NO_EVENT, 6), layer);

            let mut sum2 = Self::sram_op(0, 1, 6, NO_EVENT, 0);
            sum2.set(121, (4 << 24) | ((d as u32) << 8) | u);
            sum2.set_halves(122, u, 1);
            self.push(sum2, layer);

            let mut var = Self::sram_op(0x80, 1, 0, NO_EVENT, 2);
            var.set_f32(17, 1. / d as f32);
            var.set_f32(18, eps);
            self.push(var, layer);

            if self.fast_rsqrt {
                rsqrt::emit_fast(self, layer, eps);
            } else {
                rsqrt::emit(self, layer);
            }

            let mut broadcast = Self::sram_op(0x8080, u, 3, 0, 6);
            broadcast.set(75, (1 << 24) | (u << 16) | d as u32);
            self.push(broadcast, layer);

            if beta.is_some() {
                emit_vec_bin(self, layer, 0x8080, u, 6, 4, 3);
                emit_vec_bin(self, layer, 0x4080, u, 3, 5, 1);
                self.store_after(&out, layer, false);
            } else {
                self.mul_prefetched(out, layer);
            }
            return Ok(());
        }

        if d > 2 * MAX_SUM_WIDTH || !d.is_multiple_of(2 * LANES) {
            return unsupported(format!(
                "LayerNorm over {d} values (expected 64-aligned <= {MAX_SUM_WIDTH}, or 128-aligned <= {})",
                2 * MAX_SUM_WIDTH
            ));
        }

        // Two-half single-PE LayerNorm (e.g. D = 4096 split into two 2048-float halves).
        // Bank map: x0=1, x1=7, gamma0=4, gamma1=10, beta0=5, beta1=11; scratch={0,2,3,6,8,9}.
        let half = d / 2;
        let u = units(4 * half);
        let layer = self.next_layer();

        let mut pf_x = Command::default();
        pf_x.set(120, NONE4);
        pf_x.set(205, NONE4);
        pf_x.set_halves(126, DMA_SECOND, u);
        pf_x.set(127, u);
        pf_x.set(128, x.at + u);
        pf_x.set(129, sram(7));
        pf_x.set_halves(134, DMA_INT8_IN, u);
        pf_x.set(135, u);
        pf_x.set(136, x.at);
        pf_x.set(137, u);
        pf_x.set(138, sram(1));
        self.push(pf_x, layer);

        self.prefetch_const_bank(&gamma[..half], 4, layer);
        self.prefetch_const_bank(&gamma[half..], 10, layer);
        if let Some(b) = beta {
            self.prefetch_const_bank(&b[..half], 5, layer);
            self.prefetch_const_bank(&b[half..], 11, layer);
        }

        let mut sum_x0 = Self::sram_op(0, 1, 1, NO_EVENT, 0);
        sum_x0.set(121, (4 << 24) | ((half as u32) << 8) | u);
        sum_x0.set_halves(122, u, 1);
        self.push(sum_x0, layer);

        let mut sum_x1 = Self::sram_op(0, 1, 7, NO_EVENT, 2);
        sum_x1.set(121, (4 << 24) | ((half as u32) << 8) | u);
        sum_x1.set_halves(122, u, 1);
        self.push(sum_x1, layer);

        self.push(Self::sram_op(0x4080, 1, 0, 2, 6), layer);

        let mut mean = Self::sram_op(0x80, 1, 6, NO_EVENT, 2);
        mean.set_f32(17, 1. / d as f32);
        mean.set_f32(18, 0.);
        self.push(mean, layer);

        let mut sub0 = Self::sram_op(0xC080, u, 1, 2, 3);
        sub0.set(75, (1 << 24) | (u << 16) | half as u32);
        self.push(sub0, layer);

        let mut sub1 = Self::sram_op(0xC080, u, 7, 2, 8);
        sub1.set(75, (1 << 24) | (u << 16) | half as u32);
        self.push(sub1, layer);

        self.push(Self::sram_op(0xa0, u, 3, NO_EVENT, 6), layer);
        let mut sum2_0 = Self::sram_op(0, 1, 6, NO_EVENT, 0);
        sum2_0.set(121, (4 << 24) | ((half as u32) << 8) | u);
        sum2_0.set_halves(122, u, 1);
        self.push(sum2_0, layer);

        self.push(Self::sram_op(0xa0, u, 8, NO_EVENT, 6), layer);
        let mut sum2_1 = Self::sram_op(0, 1, 6, NO_EVENT, 2);
        sum2_1.set(121, (4 << 24) | ((half as u32) << 8) | u);
        sum2_1.set_halves(122, u, 1);
        self.push(sum2_1, layer);

        self.push(Self::sram_op(0x4080, 1, 0, 2, 6), layer);

        let mut var = Self::sram_op(0x80, 1, 6, NO_EVENT, 2);
        var.set_f32(17, 1. / d as f32);
        var.set_f32(18, eps);
        self.push(var, layer);

        if self.fast_rsqrt {
            rsqrt::emit_fast(self, layer, eps);
        } else {
            rsqrt::emit(self, layer);
        }

        let mut bcast0 = Self::sram_op(0x8080, u, 3, 0, 6);
        bcast0.set(75, (1 << 24) | (u << 16) | half as u32);
        self.push(bcast0, layer);

        let mut bcast1 = Self::sram_op(0x8080, u, 8, 0, 9);
        bcast1.set(75, (1 << 24) | (u << 16) | half as u32);
        self.push(bcast1, layer);

        if beta.is_some() {
            emit_vec_bin(self, layer, 0x8080, u, 6, 4, 3);
            emit_vec_bin(self, layer, 0x4080, u, 3, 5, 1);
            emit_vec_bin(self, layer, 0x8080, u, 9, 10, 8);
            emit_vec_bin(self, layer, 0x4080, u, 8, 11, 7);
        } else {
            emit_vec_bin(self, layer, 0x8080, u, 6, 4, 1);
            emit_vec_bin(self, layer, 0x8080, u, 9, 10, 7);
        }

        // Pack the second half right behind the first in bank 1, then close the layer with one store.
        let mut cp = Command::default();
        cp.set(120, NONE4);
        cp.set(205, NONE4);
        cp.set_halves(134, 0xD001, u);
        cp.set(135, u);
        cp.set(136, sram(7));
        cp.set(137, u);
        cp.set(138, sram(1) + u);
        self.push(cp, layer);

        self.store_after(&out, layer, false);
        Ok(())
    }

    fn store_mid(&mut self, out: &Tensor, layer: u32) {
        let mut c = Command::default();
        c.set(0, CLS_STORE);
        c.set_halves(94, out.ch as u32, 0);
        c.set(120, NONE4);
        c.set(125, 0);
        store(&mut c, 139, out.units(), out.at, sram(1));
        c.set(205, NONE4);
        self.push(c, layer);
    }

    /// Fused residual add + DRAM store of sum + RMSNorm + INT8 quantization in one layer,
    /// avoiding the DRAM re-read of the residual sum.
    /// No per-graph parity record (validated by `m1a_check` and host replay only).
    #[allow(clippy::too_many_arguments)]
    pub fn add_rmsnorm_quant(
        &mut self,
        a: Tensor,
        a_from_input: bool,
        b: Tensor,
        sum_out: Tensor,
        gamma: &[f32],
        eps: f32,
        inv: f32,
        q_out: Tensor,
    ) -> Result<(), TargetError> {
        Self::check_sum_width(gamma.len())?;
        if !eps.is_finite() || eps <= 0. || !inv.is_finite() || inv <= 0. {
            return Err(TargetError::Invalid("RMSNorm epsilon and inv must be finite and positive".into()));
        }
        if gamma.is_empty() || !gamma.len().is_multiple_of(LANES) || !gamma.iter().all(|v| v.is_finite()) {
            return Err(TargetError::Invalid("expected aligned finite gamma".into()));
        }
        Self::check_f32(&[&a, &b, &sum_out], gamma.len())?;
        Self::check_written(&[&b, &sum_out, &q_out])?;
        if a.input != a_from_input {
            return Err(TargetError::Invalid(format!("operand {a:?} disagrees with a_from_input={a_from_input}")));
        }
        if a_from_input {
            self.check_input_slice(a.at, a.ch)?;
        }
        if !q_out.int8 || q_out.ch != gamma.len() {
            return Err(TargetError::Invalid(format!("expected INT8 output of {} channels", gamma.len())));
        }
        let u = sum_out.units();
        let layer = self.next_layer();
        // 1. Prefetch gamma -> SRAM bank 4 (weight DMA only)
        let offset = units(self.weight.len());
        self.weight.resize(offset as usize * m1a::UNIT, 0);
        self.weight.extend(gamma.iter().flat_map(|v| v.to_le_bytes()));
        let mut pf = Command::default();
        pf.set(120, NONE4);
        pf.set(125, 0x40);
        pf.set(130, m1a::DMA);
        pf.set_halves(131, u, u);
        pf.set(132, offset);
        pf.set(133, sram(4));
        pf.set(205, NONE4);
        self.push(pf, layer);

        // 2. Add a + b -> SRAM bank 1
        let mut add = Command::default();
        add.set(0, CLS_ELEMENTWISE);
        add.set(1, 0x4040_2000);
        add.set(13, Binary::Add.bits() | 0x80);
        add.set_f32(17, 1.0);
        add.set_f32(21, 1.0);
        add.set(83, 1);
        add.set_halves(85, u, u);
        add.set_halves(86, u, 1);
        add.set(87, 1);
        add.set_halves(88, u, u);
        add.set(89, 0x1_0000);
        Self::common(&mut add);
        add.set_halves(94, LANES as u32, 0);
        add.set(113, 0x2000_0000 | u);
        add.set(114, u);
        add.set(115, 1);
        add.set(116, u);
        add.set(118, 4);
        Self::loads(&mut add, &a, Second::Tensor(&b));
        if a_from_input {
            add.set_halves(134, m1a::DMA, u);
        }
        Self::second_block(&mut add, u);
        self.push(add, layer);

        // 3. Store sum (SRAM bank 1) -> DRAM sum_out without closing layer
        self.store_mid(&sum_out, layer);

        // 4. RMSNorm + INT8 quant directly from SRAM bank 1 (sum) & bank 4 (gamma)
        self.push(Self::sram_op(0xa0, u, 1, NO_EVENT, 6), layer);
        let mut sum = Self::sram_op(0, 1, 6, NO_EVENT, 0);
        sum.set(121, (4 << 24) | (u << 12) | u);
        sum.set_halves(122, u, 1);
        self.push(sum, layer);

        let mut mean = Self::sram_op(0x80, 1, 0, NO_EVENT, 2);
        mean.set_f32(17, 1. / gamma.len() as f32);
        mean.set_f32(18, eps);
        self.push(mean, layer);
        if self.fast_rsqrt {
            rsqrt::emit_fast(self, layer, eps);
        } else {
            rsqrt::emit(self, layer);
        }

        let mut broadcast = Self::sram_op(0x8080, u, 1, 0, 6);
        broadcast.set(75, (1 << 24) | (u << 16) | gamma.len() as u32);
        self.push(broadcast, layer);
        self.mul_prefetched_quant(q_out, q_out.ch, inv, layer, None);
        Ok(())
    }

    /// One-row RMSNorm fused directly into INT8 quantization (no intermediate FP32 DRAM store).
    pub fn rmsnorm_quant(&mut self, x: Tensor, gamma: &[f32], eps: f32, inv: f32, out: Tensor) -> Result<(), TargetError> {
        Self::check_sum_width(x.ch)?;
        if !eps.is_finite() || eps <= 0. || !inv.is_finite() || inv <= 0. {
            return Err(TargetError::Invalid("RMSNorm epsilon and inv must be finite and positive".into()));
        }
        if !out.int8 || out.ch != x.ch {
            return Err(TargetError::Invalid(format!("expected INT8 output of {} channels", x.ch)));
        }
        Self::check_written(&[&out])?;
        let layer = self.prefetch_vec(x, gamma, x, 1)?;
        let u = x.units();
        self.push(Self::sram_op(0xa0, u, 1, NO_EVENT, 6), layer);

        let mut sum = Self::sram_op(0, 1, 6, NO_EVENT, 0);
        sum.set(121, (4 << 24) | (u << 12) | u);
        sum.set_halves(122, u, 1);
        self.push(sum, layer);

        let mut mean = Self::sram_op(0x80, 1, 0, NO_EVENT, 2);
        mean.set_f32(17, 1. / x.ch as f32);
        mean.set_f32(18, eps);
        self.push(mean, layer);
        if self.fast_rsqrt {
            rsqrt::emit_fast(self, layer, eps);
        } else {
            rsqrt::emit(self, layer);
        }

        let mut broadcast = Self::sram_op(0x8080, u, 1, 0, 6);
        broadcast.set(75, (1 << 24) | (u << 16) | x.ch as u32);
        self.push(broadcast, layer);
        self.mul_prefetched_quant(out, out.ch, inv, layer, None);
        Ok(())
    }

    /// out = s * a (FP32).
    pub fn scale(&mut self, a: Tensor, s: f32, out: Tensor) -> Result<(), TargetError> {
        Self::check_f32(&[&a, &out], a.ch)?;
        Self::check_written(&[&out])?;
        self.elementwise(0x80, &a, Second::None, s, 1.0, None, &out);
        Ok(())
    }

    /// out = a op b (FP32). `b` must lie in the OUTPUT region.
    pub fn binary(&mut self, op: Binary, a: Tensor, b: Tensor, out: Tensor) -> Result<(), TargetError> {
        self.binary_scaled(op, a, 1.0, b, 1.0, out)
    }

    /// out = (sa * a) op (sb * b) (FP32).
    pub fn binary_scaled(&mut self, op: Binary, a: Tensor, sa: f32, b: Tensor, sb: f32, out: Tensor) -> Result<(), TargetError> {
        Self::check_f32(&[&a, &b, &out], a.ch)?;
        Self::check_written(&[&b, &out])?;
        if !sa.is_finite() || !sb.is_finite() {
            return Err(TargetError::Invalid("non-finite binary scale".into()));
        }
        self.elementwise(op.bits() | 0x80, &a, Second::Tensor(&b), sa, sb, None, &out);
        Ok(())
    }

    /// out = a + c (FP32) with `c` a constant of one value per channel stored in the weight section.
    /// `a` must lie in the OUTPUT region (`dxcc-sim` requires constant-add operands in OUTPUT).
    pub fn add_const(&mut self, a: Tensor, c: &[f32], out: Tensor) -> Result<(), TargetError> {
        Self::check_f32(&[&a, &out], a.ch)?;
        Self::check_written(&[&a, &out])?;
        if c.len() != a.ch || c.iter().any(|v| !v.is_finite()) {
            return Err(TargetError::Invalid(format!("constant of {} values for {} channels", c.len(), a.ch)));
        }
        let at = self.constant(c);
        self.elementwise(Binary::Add.bits() | 0x80, &a, Second::Weight(at), 1.0, 1.0, None, &out);
        Ok(())
    }

    /// out = a * c (FP32) with `c` a constant of one value per channel, stored in the weight
    /// section and fetched by the command itself (as DEEPX's compiler feeds the per-channel
    /// multipliers of a depthwise 1 x 1 convolution).
    pub fn mul_const(&mut self, a: Tensor, c: &[f32], out: Tensor) -> Result<(), TargetError> {
        Self::check_f32(&[&a, &out], a.ch)?;
        Self::check_written(&[&out])?;
        if c.len() != a.ch || c.iter().any(|v| !v.is_finite()) {
            return Err(TargetError::Invalid(format!("constant of {} values for {} channels", c.len(), a.ch)));
        }
        let at = self.constant(c);
        self.elementwise(Binary::Mul.bits() | 0x80, &a, Second::Weight(at), 1.0, 1.0, None, &out);
        Ok(())
    }

    /// out = pwl(a) (FP32).
    pub fn act(&mut self, a: Tensor, pwl: &Pwl, out: Tensor) -> Result<(), TargetError> {
        Self::check_f32(&[&a, &out], a.ch)?;
        Self::check_written(&[&out])?;
        pwl.check()?;
        self.elementwise(0x1080, &a, Second::None, 1.0, 1.0, Some(pwl), &out);
        Ok(())
    }

    /// Emit `pwl(a)` into SRAM bank 6 while preloading `b` into bank 4; returns the new layer id.
    fn act_preload(&mut self, a: Tensor, pwl: &Pwl, b: Tensor) -> u32 {
        let u = a.units();
        let mut c = Command::default();
        c.set(0, CLS_ELEMENTWISE);
        c.set(1, 0x4040_2000); // OPAQUE
        c.set(13, 0x1080);
        c.set_f32(17, 1.0);
        pwl.write(&mut c);
        c.set(83, 1);
        c.set_halves(85, u, u);
        c.set_halves(86, u, 1);
        Self::common(&mut c);
        c.set_halves(94, LANES as u32, 0);
        c.set(113, 0x2000_0000 | u);
        c.set(114, u);
        c.set(115, 1);
        c.set(116, u);
        c.set(118, 4); // OPAQUE
        // Load a into bank 0 and prefetch b into bank 4 via second-operand DMA; write pwl(a) to bank 6.
        c.set_halves(126, DMA_SECOND, u);
        c.set(127, u);
        c.set(128, b.at);
        c.set(129, sram(4));
        c.set_halves(134, DMA_INT8_IN, u);
        c.set(135, u);
        c.set(136, a.at);
        c.set(137, u);
        c.set(138, sram(0));
        c.set_bytes(120, [0, NO_EVENT, 6, NO_EVENT]);
        Self::second_block(&mut c, u);
        let layer = self.next_layer();
        self.push(c, layer);
        layer
    }

    /// out = pwl(a) * b (FP32), keeping pwl(a) in SRAM bank 6 and prefetching b into bank 4.
    pub fn act_mul(&mut self, a: Tensor, pwl: &Pwl, b: Tensor, out: Tensor) -> Result<(), TargetError> {
        Self::check_f32(&[&a, &b, &out], a.ch)?;
        Self::check_written(&[&a, &b, &out])?;
        pwl.check()?;
        // Two layers, as `Activation::emit_mul` does: the one-layer form preloads `b` into a bank
        // the unary command does not name, so the multiply can race the DMA on the card.
        if !self.split_act_mul {
            let layer = self.act_preload(a, pwl, b);
            self.mul_prefetched(out, layer);
            Ok(())
        } else if out.at == b.at {
            let tmp = self.alloc_f32(a.ch)?;
            self.act(a, pwl, tmp)?;
            self.binary(Binary::Mul, tmp, b, out)?;
            self.free(tmp)
        } else {
            self.act(a, pwl, out)?;
            self.binary(Binary::Mul, out, b, out)
        }
    }

    /// out_i8 = clamp(round(pwl(a) * b * scale)) directly from SRAM without FP32 DRAM round-trip.
    pub fn act_mul_quant(&mut self, a: Tensor, b: Tensor, pwl: &Pwl, scale: f32, out: Tensor) -> Result<(), TargetError> {
        self.act_mul_quant_plane(a, b, pwl, scale, out, None)
    }

    /// As [`Self::act_mul_quant`], storing into plane `i` of `n` interleaved planes when `plane` is `Some((i, n))`.
    pub fn act_mul_quant_plane(
        &mut self,
        a: Tensor,
        b: Tensor,
        pwl: &Pwl,
        scale: f32,
        out: Tensor,
        plane: Option<(usize, usize)>,
    ) -> Result<(), TargetError> {
        Self::check_q(&[&a, &b], &out, plane)?;
        if !scale.is_finite() {
            return Err(TargetError::Invalid("act_mul_quant requires finite scale".into()));
        }
        pwl.check()?;
        let layer = self.act_preload(a, pwl, b);
        self.mul_prefetched_quant(out, a.ch, scale, layer, plane);
        Ok(())
    }

    /// INT8 quantizer from FP32 DRAM operands: q = clamp(round(f(a, b) + off)) with f a binary
    /// operation or an activation table, then its store.
    #[allow(clippy::too_many_arguments)]
    fn quantizer(
        &mut self,
        flags: u32,
        a: &Tensor,
        b: Option<&Tensor>,
        sa: f32,
        sb: f32,
        off: f32,
        pwl: Option<&Pwl>,
        (out, plane): (&Tensor, Option<(usize, usize)>),
    ) {
        let q = units(a.ch);
        let (u, ch) = (a.units(), a.ch as u32);
        let mut c = Command::default();
        c.set(0, CLS_INPUT_CONVERT);
        c.set(1, 0x4040_2000); // OPAQUE
        c.set(13, flags);
        c.set(14, 0x7F);
        c.set(15, 0xFFFF_FF80); // INT8 clamp 127 / -128
        c.set_f32(17, if b.is_some() { sb } else { sa });
        if let Some(p) = pwl {
            p.write(&mut c);
        }
        c.set(83, 0x41);
        c.set_halves(85, u, 4);
        c.set_halves(86, u, 1);
        if b.is_some() {
            c.set_f32(19, off);
            c.set_f32(21, sa);
            c.set(87, 0x4_0001);
            c.set_halves(88, 4, u);
            c.set(89, 0x1_0004);
        } else {
            c.set(87, 0x4_0000);
        }
        Self::common(&mut c);
        c.set_halves(94, ch, ch);
        c.set(95, 0x1_0001); // OPAQUE (1 x 1 spatial)
        c.set(96, 1);
        c.set_halves(97, ch, 1);
        c.set(98, 0x1_0000);
        c.set(101, 0x21); // OPAQUE
        c.set(113, 0x2000_0000);
        c.set(116, q);
        c.set(118, 0x1E00); // OPAQUE
        c.set(119, 0x4000_0001); // OPAQUE
        Self::loads(&mut c, a, b.map_or(Second::None, Second::Tensor));
        Self::second_block(&mut c, q);
        let layer = self.next_layer();
        self.push(c, layer);
        self.store_strided(out, a.ch, layer, true, plane);
    }

    /// `out` takes the quantizer's result: the same channel count, or `n` interleaved planes.
    fn check_q(a: &[&Tensor], out: &Tensor, plane: Option<(usize, usize)>) -> Result<(), TargetError> {
        let ch = a[0].ch;
        Self::check_f32(a, ch)?;
        if ch == 0 || !ch.is_multiple_of(LANES) || ch > QUANT_CHUNK {
            return unsupported(format!("quantizer commands over {ch} channels (at most {QUANT_CHUNK}, multiple of {LANES})"));
        }
        Self::check_written(a)?;
        Self::check_written(&[out])?;
        let want = plane.map_or(Some(ch), |(i, n)| (i < n).then(|| n.checked_mul(ch)).flatten());
        if !out.int8 || want != Some(out.ch) {
            return Err(TargetError::Invalid(format!("quantizer output {out:?} must be INT8 of {want:?} channels")));
        }
        Ok(())
    }

    /// out = clamp(round(a op b + off)) as INT8.
    pub fn quant_binary(&mut self, op: Binary, a: Tensor, b: Tensor, off: f32, out: Tensor) -> Result<(), TargetError> {
        self.quant_binary_plane(op, a, b, off, out, None)
    }

    /// As [`Self::quant_binary`], into plane i of n planes interleaved every 64 channels of `out`
    /// (the input layout of a linear layer over n pixels) when `plane` is `Some((i, n))`.
    pub fn quant_binary_plane(
        &mut self,
        op: Binary,
        a: Tensor,
        b: Tensor,
        off: f32,
        out: Tensor,
        plane: Option<(usize, usize)>,
    ) -> Result<(), TargetError> {
        Self::check_q(&[&a, &b], &out, plane)?;
        self.quantizer(0x60_0088 | op.bits(), &a, Some(&b), 1.0, 1.0, off, None, (&out, plane));
        Ok(())
    }

    /// out = clamp(round((sa * a) op (sb * b) + off)) as INT8, optionally strided into plane i of n.
    #[allow(clippy::too_many_arguments)]
    pub fn quant_binary_scaled_plane(
        &mut self,
        op: Binary,
        a: Tensor,
        sa: f32,
        b: Tensor,
        sb: f32,
        off: f32,
        out: Tensor,
        plane: Option<(usize, usize)>,
    ) -> Result<(), TargetError> {
        Self::check_q(&[&a, &b], &out, plane)?;
        if !sa.is_finite() || !sb.is_finite() || !off.is_finite() {
            return Err(TargetError::Invalid("non-finite quantizer scale".into()));
        }
        self.quantizer(0x60_0088 | op.bits(), &a, Some(&b), sa, sb, off, None, (&out, plane));
        Ok(())
    }

    /// out = clamp(round(pwl(a))) as INT8, optionally into plane i of n interleaved planes.
    pub fn quant_act(&mut self, a: Tensor, pwl: &Pwl, out: Tensor, plane: Option<(usize, usize)>) -> Result<(), TargetError> {
        Self::check_q(&[&a], &out, plane)?;
        pwl.check()?;
        self.quantizer(0x60_1088, &a, None, 1.0, 1.0, 0.0, Some(pwl), (&out, plane));
        Ok(())
    }

    /// out = s * a + off (INT8 to FP32).
    pub fn dequant(&mut self, a: Tensor, s: f32, off: f32, out: Tensor) -> Result<(), TargetError> {
        self.dequant_plane(a, None, s, off, out)
    }

    /// out = s * a_plane + off (INT8 to FP32), optionally reading plane `i` of `n` interleaved planes.
    pub fn dequant_plane(&mut self, a: Tensor, plane: Option<(usize, usize)>, s: f32, off: f32, out: Tensor) -> Result<(), TargetError> {
        let ch = out.ch;
        let want = plane.map_or(Some(ch), |(i, n)| (i < n).then(|| n.checked_mul(ch)).flatten());
        if !a.int8 || out.int8 || want != Some(a.ch) || a.input || out.input {
            return Err(TargetError::Invalid(format!("dequantize {a:?} (plane {plane:?}) into {out:?}")));
        }
        Self::check_f32(&[&out], ch)?;
        if ch == 0 || !ch.is_multiple_of(LANES) || ch > QUANT_CHUNK {
            return unsupported(format!("dequantizer commands over {ch} channels (at most {QUANT_CHUNK}, multiple of {LANES})"));
        }
        let (q, u, ch) = (units(out.ch), out.units(), out.ch as u32);
        let mut c = Command::default();
        c.set(0, CLS_LINEAR);
        c.set(1, 0x2080_2000); // OPAQUE (no weights)
        c.set(13, 0x80);
        c.set_f32(17, s);
        c.set_f32(18, off);
        c.set(83, 0x40);
        c.set_halves(85, q, 0);
        c.set(92, 0x8001_0004); // OPAQUE
        c.set_halves(94, ch, ch);
        c.set(95, 0x1_0001); // OPAQUE (1 x 1 spatial)
        c.set(96, 1);
        c.set_halves(97, ch, 1);
        c.set(98, 0x1_0000);
        c.set(101, 0x21); // OPAQUE
        c.set(102, 0x41_0000); // OPAQUE
        c.set(113, 0x4000_0004);
        c.set(114, u);
        c.set(115, 4);
        c.set_halves(116, 4, u);
        c.set(118, 0x1E04); // OPAQUE
        c.set(119, 0x4000_0001); // OPAQUE
        c.set_bytes(120, [0, NO_EVENT, 1, NO_EVENT]);
        c.set(125, 1);
        match plane {
            None => {
                c.set_halves(134, DMA_INT8_IN, q);
                c.set(135, q);
                c.set(136, a.at);
                c.set(137, q);
            }
            Some((i, n)) => {
                c.set_halves(134, 0xC000 | q, 1);
                c.set(135, n as u32);
                c.set(136, a.at + i as u32);
                c.set(137, 1);
            }
        }
        c.set(138, sram(0));
        c.set(177, 0x8001_0000); // OPAQUE idle-PE marker
        c.set_halves(179, LANES as u32, 0);
        c.set(187, 0x41_0000);
        c.set(205, NONE4);
        let layer = self.next_layer();
        self.push(c, layer);
        self.store_after(&out, layer, false);
        Ok(())
    }

    /// The finished graph: packed layers rewritten (see [`Self::weight_bits`]), commands sealed,
    /// memory regions sized, a rank-2 input and output unless [`Self::input_blocks`] or
    /// [`Self::output_layout`] described them.
    pub fn finish(mut self) -> Result<NpuGraph, TargetError> {
        let (k, input_bytes) = self.input.ok_or_else(|| TargetError::Invalid("graph without an input conversion".into()))?;
        if !self.packed.is_empty() {
            let widths = Widths { layers: self.packed.iter().map(|&(l, b)| (l, Width::Bits(b))).collect(), ..Widths::default() };
            let (weight, _) = m1a_pack::pack(&mut self.cmds, &self.weight, &widths, true)?;
            self.weight = weight;
        }
        let rmap = encode(&mut self.cmds, true);
        let output_bytes = self.top as usize * m1a::UNIT;
        let regions =
            crate::m1a_check::Regions { weight: self.weight.len() as u64, input: input_bytes as u64, output: output_bytes as u64 };
        let mut issues = crate::m1a_check::check(&self.cmds, &regions);
        issues.extend(crate::m1a_check::emission_issues(&self.cmds));
        if !issues.is_empty() {
            return Err(TargetError::Invalid(issues.join("\n")));
        }
        let out = self.output;
        let memory = vec![
            MemRegion { name: "RMAP", size: rmap.len() },
            MemRegion { name: "WEIGHT", size: self.weight.len() },
            MemRegion { name: "INPUT", size: input_bytes },
            MemRegion { name: "OUTPUT", size: output_bytes },
            MemRegion { name: "TEMP", size: 0 },
        ];
        let rank2 = |ch: usize, bytes: usize, name_encoded, region| TensorLayout {
            shape_encoded: vec![1, ch],
            align_unit: 64,
            transpose: None,
            size: bytes,
            name_encoded,
            region,
            formatted: None,
        };
        Ok(NpuGraph {
            commands: self.cmds.len(),
            layers: self.layer as usize,
            input: self.input_layout.unwrap_or_else(|| rank2(k, input_bytes, "%arg0", "INPUT")),
            output: self.output_layout.unwrap_or_else(|| rank2(out.ch, 4 * out.ch, "%out", "OUTPUT")),
            rmap,
            weight: self.weight,
            memory,
            own_lowering: Some("graph built by dxcc's graph builder"),
        })
    }
}

/// Standalone `[1, D]` RMSNorm. Once the input has been prefetched the
/// result may overwrite it, keeping the entire OUTPUT arena at 4D bytes.
/// No per-graph parity record (validated against reference command dumps and host replay).
pub fn rmsnorm(gamma: &[f32], eps: f32) -> Result<NpuGraph, TargetError> {
    rmsnorm_with_options(gamma, eps, false)
}

/// Standalone `[1, D]` RMSNorm with explicit `fast_rsqrt` control (4-command 1-table
/// rsqrt when `true`, 6-command 3-table rsqrt when `false`).
pub fn rmsnorm_with_options(gamma: &[f32], eps: f32, fast_rsqrt: bool) -> Result<NpuGraph, TargetError> {
    let mut g = GraphBuilder::new(gamma.len());
    g.set_fast_rsqrt(fast_rsqrt);
    let out = g.output();
    g.input_scaled(out.ch, 1., out)?;
    g.rmsnorm(out, gamma, eps, out)?;
    g.finish()
}

/// A single projection with an optional prefill width. The conversion and
/// all K groups share one input and one externally visible output.
pub fn compile_projection(spec: LinearSpec, seq: Option<usize>, data: &LinearData, chunks: usize) -> Result<NpuGraph, TargetError> {
    let LinearSpec { k, n, flat_input } = spec;
    let pixels = seq.unwrap_or(1);
    // Input conversion can handle the full width. The prefill linear command
    // checks its own limit on each K group.
    let max_k = if seq.is_some() && chunks <= 1 { 12288 } else { 32768 };
    if !(1..=128).contains(&pixels)
        || !(LANES..=65472).contains(&n)
        || !n.is_multiple_of(LANES)
        || !(LANES..=max_k).contains(&k)
        || !k.is_multiple_of(LANES)
    {
        return unsupported(format!("projection K={k}, N={n}, S={pixels} (aligned widths required)"));
    }
    let mut g = GraphBuilder::new(pixels * n);
    let x = g.alloc_i8(pixels * k)?;
    g.prefill = seq.is_some();
    // Prefill reference graphs number the conversion and convolution 1 and 3.
    if g.prefill {
        g.next_layer();
    }
    g.input_pixels(k, pixels, data.inv, data.off, x)?;
    if g.prefill {
        g.next_layer();
    }
    g.linear_ksplit(x, pixels, data.q, data.scale, data.bias, g.output(), chunks)?;
    let mut graph = g.finish()?;
    if seq.is_some() || !flat_input {
        graph.input.shape_encoded = vec![1, 1, pixels, k];
        graph.input.transpose = Some("CHANNEL_FIRST_TO_LAST");
        graph.output.shape_encoded = vec![1, 1, pixels, n];
        graph.output.transpose = Some("CHANNEL_LAST_TO_FIRST");
    }
    graph.output.name_encoded = if seq.is_some() || flat_input { "%9" } else { "%7" };
    if n == LANES {
        graph.output.align_unit = 16;
    }
    Ok(graph)
}

/// A gated feed-forward block with two INT8 planes at W2. W13 takes two
/// planes (host or device split) or a single quantized vector. For two
/// pixels a shared bias contributes b_eff + b_eff/k, so we pack
/// b_eff = b/(1 + 1/k). One-pixel W13 takes the supplied bias unchanged.
///
/// ```text
/// [x_hi | k r] --convert(inv_x)--> INT8 planes --W13, 2 px--> [g u]_hi, [g u]_lo
/// gu = hi + lo / k;  sg = silu(g);  p = sg * u          (u rows carry inv_p, so p is in steps)
/// q_hi = round(sg * u);  d = -q_hi;  q_lo = round(k (p + d))
/// [q_hi | q_lo] --W2, 2 px--> y_hi, y_lo;  y = y_hi + y_lo / k
/// ```
pub struct TwoPlaneFfn<'a> {
    /// model width (gate/up input, down output) and FFN width
    pub d: usize,
    pub f: usize,
    pub k: f32,
    pub inv_x: f32,
    /// Input offset for a one-plane W13 (zero for symmetric quantization).
    pub off_x: f32,
    /// [2f x d]: gate rows, then up rows; per-row scales (up rows already multiplied by inv_p)
    pub q13: &'a [i8],
    pub s13: &'a [f32],
    /// Optional gate/up biases in the same units as the scaled W13 outputs.
    pub b13: Option<&'a [f32]>,
    /// [d x f] and per-row scales (with 1 / inv_p)
    pub q2: &'a [i8],
    pub s2: &'a [f32],
    pub b2: Option<&'a [f32]>,
    /// Number of K groups for W2. Use auto_k_split(f) for automatic selection.
    pub down_k_split: usize,
    /// Gate activation, SiLU for LFM and GeLU for Gemma.
    pub silu: &'a dyn Activation,
    /// Split x into its two planes on the device (graph input [1, d]); otherwise the host passes
    /// [x_hi, k r] ([1, 2d]).
    pub device_split: bool,
    /// Convert one FP32 vector with (inv_x, off_x), skipping the W13 plane combine.
    pub one_plane_in: bool,
    /// Quantize the SwiGLU product to a single INT8 plane, skipping split_planes and W2 combine.
    pub one_plane_down: bool,
    /// Weight widths of the gate/up and down projections: 8 for INT8, or 6, 4, 2 for packed
    /// weights (q13 and q2 must then lie on that width's grid).
    pub wbits: [u8; 2],
    /// Opt in to Wave 1-3 compact ops (scaled binary add, SRAM `0x8080` SiLU*up multiply,
    /// free-list arena compaction, combined bias division, and K-split accumulator).
    /// When `false` (default), standalone two-plane `ffn2` emission matches `main` byte-for-byte.
    pub compact_ops: bool,
}

/// Where [`two_plane_ffn_until`] stops: the graph then outputs that intermediate as FP32 (for
/// checks on the device). `Planes` outputs the two INT8 planes of the down-projection input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum FfnStage {
    XPlanes,
    GateUp,
    Combined,
    Silu,
    Product,
    Planes,
    Down,
    Out,
}

pub fn two_plane_ffn(m: &TwoPlaneFfn) -> Result<NpuGraph, TargetError> {
    two_plane_ffn_until(m, FfnStage::Out)
}

fn dequant_chunks(g: &mut GraphBuilder, src: Tensor, s: f32, off: f32, dst: Tensor) -> Result<(), TargetError> {
    for (from, ch) in chunks_of(dst.ch, QUANT_CHUNK) {
        g.dequant(src.slice(from, ch), s, off, dst.slice(from, ch))?;
    }
    Ok(())
}

/// Split an FP32 tensor in quantization units into planes `(hi_idx, hi_idx + 1)` of `total`
/// interleaved planes without freeing `x`.
fn split_planes_into(g: &mut GraphBuilder, x: Tensor, k: f32, planes: Tensor, hi_idx: usize, total: usize) -> Result<(), TargetError> {
    let identity = Pwl::linear(1.0);
    for (from, ch) in chunks_of(x.ch, QUANT_CHUNK) {
        let xs = x.slice(from, ch);
        let ps = planes.slice(total * from, total * ch);
        g.quant_act(xs, &identity, ps, Some((hi_idx, total)))?;
        let hi = g.alloc_i8(ch)?;
        g.quant_act(xs, &identity, hi, None)?;
        let residual = g.alloc_f32(ch)?;
        g.dequant(hi, -1.0, 0.0, residual)?;
        g.free(hi)?;
        g.quant_binary_scaled_plane(Binary::Add, xs, k, residual, k, 0.0, ps, Some((hi_idx + 1, total)))?;
        g.free(residual)?;
    }
    Ok(())
}

/// Legacy bump-allocated two-plane split matching `origin/main` byte-for-byte.
fn split_planes_legacy(g: &mut GraphBuilder, xs: Tensor, k: f32, planes: Tensor) -> Result<(), TargetError> {
    let d = xs.ch;
    g.quant_act(xs, &Pwl::linear(1.0), planes, Some((0, 2)))?;
    let xh = g.alloc_i8(d)?;
    g.quant_act(xs, &Pwl::linear(1.0), xh, None)?;
    let dx = g.alloc_f32(d)?;
    g.dequant(xh, -1.0, 0.0, dx)?;
    let rx = g.alloc_f32(d)?;
    g.binary(Binary::Add, xs, dx, rx)?;
    g.quant_act(rx, &Pwl::linear(k), planes, Some((1, 2)))
}

/// Split an FP32 tensor in quantization units, consuming its scratch space.
/// Both high-plane quantizers read the same stored product through the
/// identity table. Dequantization needs a separate contiguous INT8 copy.
fn split_planes(g: &mut GraphBuilder, x: Tensor, k: f32, planes: Tensor) -> Result<(), TargetError> {
    split_planes_into(g, x, k, planes, 0, 2)?;
    g.free(x)
}

fn plane_bias(bias: Option<&[f32]>, n: usize, pixels: usize, k: f32) -> Vec<f32> {
    let divisor = if pixels == 2 { 1.0 + 1.0 / k } else { 1.0 };
    bias.map_or_else(|| vec![0.0; n], |b| b.iter().map(|&x| x / divisor).collect())
}

/// The scale and add commands each read their operands into SRAM before
/// the following store. The low row can therefore be scaled in place and
/// the sum may replace the high row.
fn combine(g: &mut GraphBuilder, pair: Tensor, k: f32, dst: Tensor) -> Result<(), TargetError> {
    g.binary_scaled(Binary::Add, pair.row(0, 2), 1.0, pair.row(1, 2), 1.0 / k, dst)
}

fn split_input_rows(g: &mut GraphBuilder, width: usize, rows: usize, inv: f32, k: f32) -> Result<Tensor, TargetError> {
    g.set_total_input(rows * width)?;
    let planes = g.alloc_i8(2 * rows * width)?;
    let xs = g.alloc_f32(width)?;
    for r in 0..rows {
        g.input_copy_slice(units(4 * r * width), width, inv, xs)?;
        split_planes_into(g, xs, k, planes, 2 * r, 2 * rows)?;
    }
    g.free(xs)?;
    Ok(planes)
}

fn finish_prefill(g: GraphBuilder, rows: usize, k: usize, n: usize) -> Result<NpuGraph, TargetError> {
    let mut graph = g.finish()?;
    if graph.input.formatted.is_none() {
        graph.input.shape_encoded = vec![1, 1, rows, k];
        graph.input.transpose = Some("CHANNEL_FIRST_TO_LAST");
    }
    graph.output.shape_encoded = vec![1, 1, rows, n];
    graph.output.transpose = Some("CHANNEL_LAST_TO_FIRST");
    graph.output.name_encoded = "%9";
    if n == LANES {
        graph.output.align_unit = 16;
    }
    Ok(graph)
}

/// A standalone projection over host-supplied INT8 rows, without an input conversion.
/// With a low-plane scale, apply the affine to both planes before scaling the low output and adding it to the high output.
pub fn formatted_prefill_projection(
    k: usize,
    n: usize,
    rows: usize,
    projection: Projection<'_>,
    low_scale: Option<f32>,
) -> Result<NpuGraph, TargetError> {
    if !(2..=128).contains(&rows) || !(2 * LANES..=32768).contains(&n) || !(LANES..=12288).contains(&k) {
        return unsupported(format!("formatted prefill projection K={k}, N={n}, S={rows}"));
    }
    if low_scale.is_some_and(|s| !s.is_finite() || s <= 0.0 || s > 1.0) {
        return Err(TargetError::Invalid("formatted low-plane scale must be in (0, 1]".into()));
    }
    projection.check(k, n, false)?;
    let planes = if low_scale.is_some() { 2 } else { 1 };
    let pixels = rows * planes;
    let mut g = GraphBuilder::new(rows * n);
    let x = g.input_blocks(
        k,
        pixels,
        TensorLayout {
            shape_encoded: vec![1, planes, rows, k],
            align_unit: LANES,
            transpose: Some("CHANNEL_FIRST_TO_LAST"),
            size: pixels * k,
            name_encoded: "%arg0",
            region: "INPUT",
            formatted: Some(FORMATTED_SCALE_BIAS),
        },
    )?;
    let bias = plane_bias(projection.b, n, 1, 1.0);
    let weights = (projection.q, projection.s, &bias[..]);
    let out = g.output();
    if let Some(scale) = low_scale {
        let lo = g.alloc_f32(rows * n)?;
        g.linear_rows_split(x, (0, pixels), weights, (out, Some((rows, lo))))?;
        for (offset, channels) in chunks(rows * n) {
            let low = lo.slice(offset, channels);
            let high = out.slice(offset, channels);
            g.scale(low, scale, low)?;
            g.binary(Binary::Add, high, low, high)?;
        }
    } else {
        g.linear_rows(x, (0, rows), weights, out)?;
    }
    finish_prefill(g, rows, k, n)
}

/// Command layouts of a standalone prefill projection, with decode tiles or the reference
/// prefill tiling. Build the geometry without allocating or inspecting weights.
pub fn prefill_linear_geometry(spec: LinearSpec, rows: usize, inv: f32, off: f32, decode_tiles: bool) -> Result<Vec<Command>, TargetError> {
    let LinearSpec { k, n, .. } = spec;
    if !(2..=128).contains(&rows)
        || !(LANES..=12288).contains(&k)
        || !k.is_multiple_of(LANES)
        || !(LANES..=65472).contains(&n)
        || !n.is_multiple_of(LANES)
    {
        return unsupported(format!("prefill projection K={k}, N={n}, S={rows}"));
    }
    let mut g = GraphBuilder::new(rows * n);
    g.decode_tiles = decode_tiles;
    g.prefill = !decode_tiles;
    let x = g.alloc_i8(rows * k)?;
    if g.prefill {
        g.next_layer();
    }
    g.input_pixels(k, rows, inv, off, x)?;
    if g.prefill {
        g.next_layer();
    }
    let (_, commands) = g.linear_commands(x, rows, g.output())?;
    g.cmds.extend(commands);
    for command in &mut g.cmds {
        command.seal();
    }
    Ok(g.cmds)
}

/// A quantized linear projection with the weight tiles of its decode graph.
pub fn prefill_projection(
    input: usize,
    output: usize,
    rows: usize,
    projection: Projection<'_>,
    plane_k: Option<f32>,
) -> Result<NpuGraph, TargetError> {
    let pixels = if plane_k.is_some() { 2 } else { 1 };
    if !(2..=128).contains(&(rows.saturating_mul(pixels)))
        || !(1..=12288).contains(&input)
        || plane_k.is_some_and(|k| !k.is_finite() || k <= 0.0)
    {
        return unsupported(format!("prefill projection K={input}, N={output}, S={rows}, planes={pixels}"));
    }
    let width = input.next_multiple_of(LANES);
    let padded;
    let proj = if width == input || plane_k.is_some() {
        projection
    } else {
        if !(LANES..=32768).contains(&output) || projection.q.len() != input * output {
            return Err(TargetError::Invalid(format!("expected projection matrix [{output},{input}]")));
        }
        // The runtime aligns each FP32 input row to 64 lanes. Zero weights on the
        // extra input lanes make their converted codes immaterial, also with an offset.
        padded = projection
            .q
            .chunks_exact(input)
            .flat_map(|row| row.iter().copied().chain(std::iter::repeat_n(0, width - input)))
            .collect::<Vec<_>>();
        Projection { q: &padded, ..projection }
    };
    proj.check(if plane_k.is_some() { input } else { width }, output, plane_k.is_none())?;
    let mut g = GraphBuilder::new(rows * output);
    g.decode_tiles = true;
    let out = g.output();
    if let Some(k) = plane_k {
        let x = split_input_rows(&mut g, input, rows, proj.inv, k)?;
        let pair = g.alloc_f32(2 * rows * output)?;
        g.linear(x, 2 * rows, proj.q, proj.s, &plane_bias(proj.b, output, 2, k), pair)?;
        for r in 0..rows {
            combine(&mut g, pair.slice(2 * r * output, 2 * output), k, out.row(r, rows))?;
        }
    } else {
        let x = g.alloc_i8(rows * width)?;
        g.input_pixels(width, rows, proj.inv, proj.off, x)?;
        g.linear(x, rows, proj.q, proj.s, &plane_bias(proj.b, output, 1, 1.0), out)?;
    }
    finish_prefill(g, rows, input, output)
}

fn check_ffn(m: &TwoPlaneFfn) -> Result<(), TargetError> {
    let (d, f) = (m.d, m.f);
    if m.device_split && m.one_plane_in {
        return Err(TargetError::Invalid("device_split and one_plane_in are mutually exclusive".into()));
    }
    if !m.k.is_finite() || m.k <= 0.0 || !m.inv_x.is_finite() || !m.off_x.is_finite() {
        return Err(TargetError::Invalid("expected finite FFN constants and positive k".into()));
    }
    if !(LANES..=32768).contains(&d)
        || !(LANES..=32736).contains(&f)
        || !d.is_multiple_of(LANES)
        || !f.is_multiple_of(LANES)
        || m.q13.len() != 2 * f * d
        || m.s13.len() != 2 * f
        || m.q2.len() != d * f
        || m.s2.len() != d
        || m.b13.is_some_and(|b| b.len() != 2 * f)
        || m.b2.is_some_and(|b| b.len() != d)
    {
        return Err(TargetError::Invalid(format!("two-plane FFN tensors do not match aligned d={d}, f={f}")));
    }
    Ok(())
}

/// Legacy silicon-verified two-plane FFN emitter matching `origin/main` byte-for-byte.
fn two_plane_ffn_legacy(m: &TwoPlaneFfn, stop: FfnStage) -> Result<NpuGraph, TargetError> {
    use FfnStage::*;
    check_ffn(m)?;
    if m.down_k_split == 0 {
        return Err(TargetError::Invalid("down_k_split must be at least 1".into()));
    }
    let (d, f) = (m.d, m.f);
    let out_ch = match stop {
        XPlanes => 2 * d,
        GateUp => 4 * f,
        Combined | Planes => 2 * f,
        Silu | Product => f,
        Down => 2 * d,
        Out => d,
    };
    let mut g = GraphBuilder::new(out_ch);
    let dst = |g: &mut GraphBuilder, s: FfnStage, ch: usize| if s == stop { Ok(g.output()) } else { g.alloc_f32(ch) };
    let xin = g.alloc_i8(2 * d)?;
    if m.device_split {
        let xs = g.alloc_f32(d)?;
        g.input_scaled(d, m.inv_x, xs)?;
        split_planes_legacy(&mut g, xs, m.k, xin)?;
        if stop == XPlanes {
            let out = g.output();
            dequant_chunks(&mut g, xin, 1.0, 0.0, out)?;
            return g.finish();
        }
    } else {
        g.input_pixels_legacy(d, 2, m.inv_x, 0.0, xin)?;
        if stop == XPlanes {
            let out = g.output();
            dequant_chunks(&mut g, xin, 1.0, 0.0, out)?;
            return g.finish();
        }
    }
    let gu2 = dst(&mut g, GateUp, 4 * f)?;
    let zero13 = vec![0.0; 2 * f];
    g.weight_bits(m.wbits[0])?;
    g.linear(xin, 2, m.q13, m.s13, m.b13.unwrap_or(&zero13), gu2)?;
    g.weight_bits(8)?;
    if stop == GateUp {
        return g.finish();
    }
    let lo = g.alloc_f32(2 * f)?;
    g.scale(gu2.row(1, 2), 1.0 / m.k, lo)?;
    let gu = dst(&mut g, Combined, 2 * f)?;
    g.binary(Binary::Add, gu2.row(0, 2), lo, gu)?;
    if stop == Combined {
        return g.finish();
    }
    let (gate, up) = (gu.slice(0, f), gu.slice(f, f));
    let sg = dst(&mut g, Silu, f)?;
    m.silu.emit(&mut g, gate, sg)?;
    if stop == Silu {
        return g.finish();
    }
    let p = dst(&mut g, Product, f)?;
    g.binary(Binary::Mul, sg, up, p)?;
    if stop == Product {
        return g.finish();
    }
    let planes = g.alloc_i8(2 * f)?;
    split_product(&mut g, (sg, up), p, m.k, planes)?;
    if stop == Planes {
        let out = g.output();
        dequant_chunks(&mut g, planes, 1.0, 0.0, out)?;
        return g.finish();
    }
    let y2 = dst(&mut g, Down, 2 * d)?;
    let zero2 = vec![0.0; d];
    g.weight_bits(m.wbits[1])?;
    g.linear_split(planes, 2, (m.q2, m.s2, m.b2.unwrap_or(&zero2)), y2, m.down_k_split)?;
    g.weight_bits(8)?;
    if stop == Down {
        return g.finish();
    }
    let ylo = g.alloc_f32(d)?;
    g.scale(y2.row(1, 2), 1.0 / m.k, ylo)?;
    let out = g.output();
    g.binary(Binary::Add, y2.row(0, 2), ylo, out)?;
    g.finish()
}

pub fn two_plane_ffn_until(m: &TwoPlaneFfn, stop: FfnStage) -> Result<NpuGraph, TargetError> {
    if !m.compact_ops && !m.one_plane_in && !m.one_plane_down {
        return two_plane_ffn_legacy(m, stop);
    }
    use FfnStage::*;
    check_ffn(m)?;
    let (d, f) = (m.d, m.f);
    let pixels = if m.one_plane_in { 1 } else { 2 };
    let out_ch = match stop {
        XPlanes => pixels * d,
        GateUp => pixels * 2 * f,
        Combined | Planes => 2 * f,
        Silu | Product => f,
        Down => 2 * d,
        Out => d,
    };
    let mut g = GraphBuilder::new(out_ch);
    let out = g.output();
    let xin = g.alloc_i8(pixels * d)?;
    if m.device_split {
        let xs = g.alloc_f32(d)?;
        g.input_scaled(d, m.inv_x, xs)?;
        split_planes(&mut g, xs, m.k, xin)?;
    } else if m.one_plane_in {
        g.input_flat(d, m.inv_x, m.off_x, xin)?;
    } else {
        g.input_pixels(d, 2, m.inv_x, 0.0, xin)?;
    }
    two_plane_ffn_body(&mut g, m, xin, m.one_plane_in, out, stop)?;
    g.finish()
}

/// How a many-row graph describes its input and output to the runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowsIo {
    /// DEEPX's forms: a `FORMATTED` INT8 input `[1, D, 2, M]` (the planes as two rows of M
    /// pixels) and an FP32 output `[1, D, 1, M]`, both stored channel-last.
    Formatted,
    /// The same bytes as rank-2 FP32 vectors (`[1, 2 D M / 4]` in, `[1, M D]` out), for runtimes
    /// that copy tensors as they are.
    Raw,
}

/// Scale and bias of a `FORMATTED` INT8 input: the host's uint8 value u stands for the INT8
/// value u - 128 (DEEPX's compiler writes 1 - 2^-16 and -128).
pub const FORMATTED_SCALE_BIAS: (f64, f64) = (1.0 - 1.0 / 65536.0, -128.0);

/// Logical shapes of the input and output of [`two_plane_ffn_rows`].
pub fn ffn_rows_shapes(d: usize, rows: usize, io: RowsIo, out_ch: usize) -> (Vec<usize>, Vec<usize>) {
    match io {
        RowsIo::Formatted => (vec![1, d, 2, rows], vec![1, out_ch / rows, 1, rows]),
        RowsIo::Raw => (vec![1, 2 * d * rows / 4], vec![1, out_ch]),
    }
}

/// The feed-forward block of [`TwoPlaneFfn`] over `rows` tokens at once (a prefill block). The
/// host writes both INT8 planes of every token, q_hi = round(xs) and q_lo = round(k (xs - q_hi))
/// with xs = x inv_x, as blocks over 2 M pixels (pixel p < M: plane 0 of token p; p >= M: plane 1
/// of token p - M). The FFN width goes through in chunks of `chunk` channels, so the scratch
/// holds one chunk's rows and the OUTPUT region stays small:
///
/// ```text
/// per chunk of channels:  x blocks --W1, 2M px--> g rows (hi | lo);  --W3--> u rows (hi | lo)
///                         elementwise, one SRAM bank at a time: g = hi + lo / k;  u = hi + lo / k;
///                         p = silu(g) * u;  r = p - round(p)
///                         round(p), round(k r) --convert--> the chunk's blocks of the down input
/// down input --W2, pixels < M--> output rows;  --W2, pixels >= M--> lo rows (in the dead scratch)
/// output += lo / k  ->  rows [M][D]
/// ```
///
/// `stop` may end the graph after the gate/up rows (`GateUp`: [g | u] rows) or the product
/// (`Product`), both with one chunk only, or after the down projection (`Down`: hi and lo rows).
pub fn two_plane_ffn_rows(m: &TwoPlaneFfn, rows: usize, chunk: usize, stop: FfnStage, io: RowsIo) -> Result<NpuGraph, TargetError> {
    use FfnStage::*;
    let (d, f) = (m.d, m.f);
    if m.q13.len() != 2 * f * d || m.s13.len() != 2 * f || m.q2.len() != d * f || m.s2.len() != d {
        return Err(TargetError::Invalid(format!("two-plane FFN tensors do not match d={d}, f={f}")));
    }
    let chunk = chunk.min(f);
    if rows < 2 || !f.is_multiple_of(LANES) || !d.is_multiple_of(LANES) || chunk < 2 * LANES || !chunk.is_multiple_of(LANES) {
        return unsupported(format!("a {rows}-row feed-forward block with d={d}, f={f} in chunks of {chunk}"));
    }
    if matches!(stop, GateUp | Product) && chunk != f {
        return unsupported("the gate-up and product stages of a block in several chunks");
    }
    let a = rows * f; // values of one plane's gate (or up) rows
    let out_ch = match stop {
        GateUp => 4 * a,
        Product => a,
        Down => 2 * rows * d,
        Out => rows * d,
        s => return unsupported(format!("stage {s:?} of a many-row feed-forward block")),
    };
    let mut g = GraphBuilder::new(out_ch);
    let (in_shape, out_shape) = ffn_rows_shapes(d, rows, io, out_ch);
    let (input, output) = match io {
        RowsIo::Formatted => (
            TensorLayout {
                shape_encoded: vec![1, 2, rows, d],
                align_unit: 64,
                transpose: Some("CHANNEL_FIRST_TO_LAST"),
                size: 2 * rows * d,
                name_encoded: "%arg0",
                region: "INPUT",
                formatted: Some(FORMATTED_SCALE_BIAS),
            },
            TensorLayout {
                shape_encoded: vec![1, 1, rows, out_shape[1]],
                align_unit: 64,
                transpose: Some("CHANNEL_LAST_TO_FIRST"),
                size: 4 * out_ch,
                name_encoded: "%out",
                region: "OUTPUT",
                formatted: None,
            },
        ),
        RowsIo::Raw => (
            TensorLayout {
                shape_encoded: in_shape,
                align_unit: 64,
                transpose: None,
                size: 2 * rows * d,
                name_encoded: "%arg0",
                region: "INPUT",
                formatted: None,
            },
            TensorLayout {
                shape_encoded: out_shape,
                align_unit: 64,
                transpose: None,
                size: 4 * out_ch,
                name_encoded: "%out",
                region: "OUTPUT",
                formatted: None,
            },
        ),
    };
    g.output_layout(output);
    let x = g.input_blocks(d, 2 * rows, input)?;
    let out = g.output();
    let q = g.alloc_blocks(f, 2 * rows)?;
    // one scratch block, carved per chunk and reused for the down projection's lo rows
    let (n, cc) = (rows * d, ELEMENTWISE_CHUNK.min(rows * chunk));
    let per_chunk = 6 * rows * chunk + 3 * cc + cc / 4;
    let scratch = g.alloc_f32((per_chunk.max(n + ELEMENTWISE_CHUNK.min(n))).next_multiple_of(LANES))?;
    let carve = |off: &mut u32, ch: usize, int8: bool| {
        let t = Tensor { at: scratch.at + *off, ch, int8, input: false };
        *off += t.units();
        t
    };
    let b13 = if m.compact_ops { plane_bias(m.b13, 2 * f, 2, m.k) } else { m.b13.map_or_else(|| vec![0.0; 2 * f], <[f32]>::to_vec) };
    let inv_k = 1.0 / m.k;
    let px = (0, 2 * rows);
    for c0 in (0..f).step_by(chunk) {
        let c = chunk.min(f - c0);
        let ac = rows * c;
        let mut off = 0;
        let (g2, u2) = if stop == GateUp {
            (out.slice(0, 2 * a), out.slice(2 * a, 2 * a))
        } else {
            (carve(&mut off, 2 * ac, false), carve(&mut off, 2 * ac, false))
        };
        let p = if stop == Product { out } else { carve(&mut off, ac, false) };
        let r = carve(&mut off, ac, false);
        let cc = ELEMENTWISE_CHUNK.min(ac);
        let (t1, t2, t3, h) =
            (carve(&mut off, cc, false), carve(&mut off, cc, false), carve(&mut off, cc, false), carve(&mut off, cc, true));
        let (w1, w3) = (&m.q13[c0 * d..(c0 + c) * d], &m.q13[(f + c0) * d..(f + c0 + c) * d]);
        g.weight_bits(m.wbits[0])?;
        g.linear_rows(x, px, (w1, &m.s13[c0..c0 + c], &b13[c0..c0 + c]), g2)?;
        g.linear_rows(x, px, (w3, &m.s13[f + c0..f + c0 + c], &b13[f + c0..f + c0 + c]), u2)?;
        g.weight_bits(8)?;
        if stop == GateUp {
            return g.finish();
        }
        for (from, ch) in chunks(ac) {
            let (t1, t2, t3, h) = (t1.slice(0, ch), t2.slice(0, ch), t3.slice(0, ch), h.slice(0, ch));
            let pc = p.slice(from, ch);
            g.scale(g2.slice(ac + from, ch), inv_k, t1)?;
            g.binary(Binary::Add, g2.slice(from, ch), t1, t2)?;
            g.scale(u2.slice(ac + from, ch), inv_k, t1)?;
            g.binary(Binary::Add, u2.slice(from, ch), t1, t3)?;
            m.silu.emit(&mut g, t2, t1)?;
            g.binary(Binary::Mul, t1, t3, pc)?;
            if stop != Product {
                for (at, n) in chunks_of(ch, QUANT_CHUNK) {
                    g.quant_act(pc.slice(at, n), &Pwl::linear(1.0), h.slice(0, n), None)?;
                    g.dequant(h.slice(0, n), -1.0, 0.0, t2.slice(at, n))?;
                }
                g.binary(Binary::Add, pc, t2, r.slice(from, ch))?;
            }
        }
        if stop == Product {
            return g.finish();
        }
        // the chunk's channels are blocks c0 / 64 .. of the down input
        let qc = Blocks { at: q.at + units(c0 * 2 * rows), k: c, pixels: 2 * rows, input: false };
        g.convert_rows(p, rows, (1.0, 0.0), qc, 0)?;
        g.convert_rows(r, rows, (m.k, 0.0), qc, rows)?;
    }
    let b2 = if m.compact_ops { plane_bias(m.b2, d, 2, m.k) } else { m.b2.map_or_else(|| vec![0.0; d], <[f32]>::to_vec) };
    let w2 = (m.q2, m.s2, &b2[..]);
    let mut off = 0;
    let lo = if stop == Down { out.slice(n, n) } else { carve(&mut off, n, false) };
    let hi = if stop == Down { out.slice(0, n) } else { out };
    g.weight_bits(m.wbits[1])?;
    if g.linear_rows_split(q, px, w2, (hi, Some((rows, lo)))).is_err() {
        // the planes do not meet at a pixel-group boundary: two layers (the weights stored twice)
        g.linear_rows(q, (0, rows), w2, hi)?;
        g.linear_rows(q, (rows, rows), w2, lo)?;
    }
    g.weight_bits(8)?;
    if stop == Down {
        return g.finish();
    }
    let t1 = carve(&mut off, ELEMENTWISE_CHUNK.min(n), false);
    for (from, ch) in chunks(n) {
        let t1 = t1.slice(0, ch);
        g.scale(lo.slice(from, ch), inv_k, t1)?;
        g.binary(Binary::Add, out.slice(from, ch), t1, out.slice(from, ch))?;
    }
    g.finish()
}

/// Batched prefill gated feed-forward block `[1, D, 1, S] -> [1, D, 1, S]`, keeping the
/// `2F` gate/up and `F` SwiGLU intermediates on-device so only `D` floats cross PCIe per token.
///
/// With `two_plane_down = false`, `seq` may be `1..=128` (single-plane W2, one weight pass).
/// With `two_plane_down = true`, `seq` may be `1..=64` (two-plane 15-bit W2 matching decode).
/// Batched prefill FFN (`[1, D, 1, S] -> [1, D, 1, S]`).
/// No per-graph parity record (validated by `m1a_check` and host replay only).
pub fn prefill_ffn(m: &TwoPlaneFfn, seq: usize, two_plane_down: bool) -> Result<NpuGraph, TargetError> {
    check_ffn(m)?;
    let (d, f) = (m.d, m.f);
    let max_seq = if two_plane_down { 64 } else { 128 };
    if !(1..=max_seq).contains(&seq) || d > 12288 || f > 12288 {
        return unsupported(format!("prefill FFN d={d}, f={f}, seq={seq}, two_plane_down={two_plane_down}"));
    }
    let mut g = GraphBuilder::new(seq * d);
    g.prefill = true;
    let xin = g.alloc_i8(seq * d)?;
    g.input_pixels(d, seq, m.inv_x, m.off_x, xin)?;
    let raw = g.alloc_f32(seq * 2 * f)?;
    let b13 = plane_bias(m.b13, 2 * f, 1, m.k);
    g.linear(xin, seq, m.q13, m.s13, &b13, raw)?;
    g.free(xin)?;
    if two_plane_down {
        let p_i8 = g.alloc_i8(2 * seq * f)?;
        for r in 0..seq {
            let gate = raw.slice(r * 2 * f, f);
            let up = raw.slice(r * 2 * f + f, f);
            m.silu.emit_mul(&mut g, gate, up, gate)?;
            split_planes_into(&mut g, gate, m.k, p_i8, 2 * r, 2 * seq)?;
        }
        g.free(raw)?;
        let y2 = g.alloc_f32(2 * seq * d)?;
        let b2 = plane_bias(m.b2, d, 2, m.k);
        g.linear_ksplit(p_i8, 2 * seq, m.q2, m.s2, &b2, y2, m.down_k_split)?;
        g.free(p_i8)?;
        let out = g.output();
        for r in 0..seq {
            let hi = y2.slice(2 * r * d, d);
            let lo = y2.slice((2 * r + 1) * d, d);
            g.scale(lo, 1.0 / m.k, lo)?;
            g.binary(Binary::Add, hi, lo, out.slice(r * d, d))?;
        }
        g.free(y2)?;
    } else {
        let p_i8 = g.alloc_i8(seq * f)?;
        for r in 0..seq {
            let gate = raw.slice(r * 2 * f, f);
            let up = raw.slice(r * 2 * f + f, f);
            m.silu.emit_mul_quant_plane(&mut g, gate, up, 1.0, p_i8, Some((r, seq)))?;
        }
        g.free(raw)?;
        let b2 = plane_bias(m.b2, d, 1, m.k);
        g.linear_ksplit(p_i8, seq, m.q2, m.s2, &b2, g.output(), m.down_k_split)?;
        g.free(p_i8)?;
    }
    finish_prefill(g, seq, d, d)
}

/// The compact device-split decode FFN over several rows. Both weight matrices keep their decode
/// layout, and each row runs the decode graph's elementwise commands.
pub fn prefill_ffn_device_split(m: &TwoPlaneFfn, rows: usize) -> Result<NpuGraph, TargetError> {
    check_ffn(m)?;
    let (d, f) = (m.d, m.f);
    if !(2..=64).contains(&rows) || d > 12288 || f > 12288 || m.off_x != 0.0 || m.one_plane_down {
        return unsupported(format!("device-split prefill FFN d={d}, f={f}, S={rows} with symmetric two-plane I/O"));
    }
    let mut g = GraphBuilder::new(rows * d);
    g.decode_tiles = true;
    let pixels = 2 * rows;
    let x = split_input_rows(&mut g, d, rows, m.inv_x, m.k)?;
    let raw = g.alloc_f32(pixels * 2 * f)?;
    let b13 = plane_bias(m.b13, 2 * f, 2, m.k);
    g.weight_bits(m.wbits[0])?;
    g.linear(x, pixels, m.q13, m.s13, &b13, raw)?;
    g.free(x)?;
    let product = g.alloc_i8(pixels * f)?;
    for r in 0..rows {
        let pair = raw.slice(r * 4 * f, 4 * f);
        let gu = pair.row(0, 2);
        combine(&mut g, pair, m.k, gu)?;
        let (gate, up) = (gu.slice(0, f), gu.slice(f, f));
        m.silu.emit_mul(&mut g, gate, up, gate)?;
        split_planes_into(&mut g, gate, m.k, product, 2 * r, pixels)?;
    }
    g.free(raw)?;
    let y = g.alloc_f32(pixels * d)?;
    let b2 = plane_bias(m.b2, d, 2, m.k);
    g.weight_bits(m.wbits[1])?;
    g.linear_ksplit(product, pixels, m.q2, m.s2, &b2, y, m.down_k_split)?;
    let out = g.output();
    for r in 0..rows {
        combine(&mut g, y.slice(2 * r * d, 2 * d), m.k, out.row(r, rows))?;
    }
    finish_prefill(g, rows, d, d)
}

/// Consume the quantized input and emit into an existing graph. The
/// standalone FFN and the layer graph share every projection and split.
fn two_plane_ffn_body(
    g: &mut GraphBuilder,
    m: &TwoPlaneFfn,
    xin: Tensor,
    one_plane_x: bool,
    out: Tensor,
    stop: FfnStage,
) -> Result<(), TargetError> {
    use FfnStage::*;
    let (d, f) = (m.d, m.f);
    let pixels = if one_plane_x { 1 } else { 2 };
    if stop == XPlanes {
        dequant_chunks(g, xin, 1.0, 0.0, out)?;
        return g.free(xin);
    }

    let direct = stop == GateUp || (stop == Combined && one_plane_x);
    let raw = if direct { out } else { g.alloc_f32(pixels * 2 * f)? };
    let b13 = plane_bias(m.b13, 2 * f, pixels, m.k);
    g.weight_bits(m.wbits[0])?;
    g.linear(xin, pixels, m.q13, m.s13, &b13, raw)?;
    g.weight_bits(8)?;
    g.free(xin)?;
    if direct {
        return Ok(());
    }
    let gu = if one_plane_x {
        raw
    } else {
        let dst = if stop == Combined { out } else { raw.row(0, 2) };
        combine(g, raw, m.k, dst)?;
        if stop == Combined {
            return g.free(raw);
        }
        g.keep_prefix(raw, 2 * f)
    };
    let (gate, up) = (gu.slice(0, f), gu.slice(f, f));
    if stop == Silu {
        m.silu.emit(g, gate, out)?;
        return g.free(gu);
    }
    if m.one_plane_down && stop != Product {
        let q = g.alloc_i8(f)?;
        m.silu.emit_mul_quant(g, gate, up, 1.0, q)?;
        g.free(gu)?;
        if stop == Planes {
            dequant_chunks(g, q, 1.0, 0.0, out)?;
            return g.free(q);
        }
        let b2 = plane_bias(m.b2, d, 1, 1.0);
        g.weight_bits(m.wbits[1])?;
        g.linear_ksplit(q, 1, m.q2, m.s2, &b2, out, m.down_k_split)?;
        g.weight_bits(8)?;
        return g.free(q);
    }
    m.silu.emit_mul(g, gate, up, if stop == Product { out } else { gate })?;
    if stop == Product {
        return g.free(gu);
    }
    let p = g.keep_prefix(gu, f);
    let planes = g.alloc_i8(2 * f)?;
    split_planes(g, p, m.k, planes)?;
    if stop == Planes {
        dequant_chunks(g, planes, 1.0, 0.0, out)?;
        return g.free(planes);
    }
    let y2 = if stop == Down { out } else { g.alloc_f32(2 * d)? };
    let b2 = plane_bias(m.b2, d, 2, m.k);
    g.weight_bits(m.wbits[1])?;
    g.linear_ksplit(planes, 2, m.q2, m.s2, &b2, y2, m.down_k_split)?;
    g.weight_bits(8)?;
    g.free(planes)?;
    if stop == Out {
        combine(g, y2, m.k, out)?;
        g.free(y2)?;
    }
    Ok(())
}

/// An INT8 matrix in row-major order, one scale and optional bias per
/// output. The activation multiplier is folded inversely into the scales.
/// Only the single-plane input conversion accepts an additive offset.
#[derive(Clone, Copy)]
pub struct Projection<'a> {
    pub q: &'a [i8],
    pub s: &'a [f32],
    pub b: Option<&'a [f32]>,
    pub inv: f32,
    pub off: f32,
}

impl Projection<'_> {
    fn check(self, input: usize, output: usize, allow_offset: bool) -> Result<(), TargetError> {
        if !(LANES..=32768).contains(&input)
            || !input.is_multiple_of(LANES)
            || !(LANES..=32768).contains(&output)
            || !output.is_multiple_of(LANES)
            || self.q.len() != input * output
            || self.s.len() != output
            || self.b.is_some_and(|b| b.len() != output)
            || !self.inv.is_finite()
            || self.inv <= 0.
            || !self.off.is_finite()
            || (!allow_offset && self.off != 0.)
            || self.s.iter().chain(self.b.unwrap_or_default()).any(|x| !x.is_finite())
        {
            return Err(TargetError::Invalid(format!(
                "expected aligned projection [{output},{input}] with finite row parameters and positive inv"
            )));
        }
        Ok(())
    }

    /// Project the leading INPUT slice. Only this conversion accepts an offset.
    fn project_input(self, g: &mut GraphBuilder, ch: usize, k: f32, one: bool, out: Tensor) -> Result<(), TargetError> {
        if one {
            let x = g.alloc_i8(ch)?;
            g.input_flat_slice(0, ch, self.inv, self.off, x)?;
            let b = plane_bias(self.b, out.ch, 1, k);
            g.linear(x, 1, self.q, self.s, &b, out)?;
            g.free(x)
        } else {
            let x = g.alloc_f32(ch)?;
            g.input_copy_slice(0, ch, self.inv, x)?;
            self.two_plane(g, x, 1., k, out)
        }
    }

    /// Two-plane projection of the leading INPUT slice after a per-channel multiply.
    fn project_scaled_input(self, g: &mut GraphBuilder, scale: &[f32], k: f32, out: Tensor) -> Result<(), TargetError> {
        let x = g.alloc_f32(scale.len())?;
        g.input_copy_slice(0, scale.len(), 1.0, x)?;
        let scaled = g.alloc_f32(scale.len())?;
        g.mul_const(x, scale, scaled)?;
        g.free(x)?;
        self.two_plane(g, scaled, self.inv, k, out)
    }

    /// Consume an FP32 scratch allocation. Internal quantizers have no offset.
    fn project(self, g: &mut GraphBuilder, x: Tensor, k: f32, one: bool, out: Tensor) -> Result<(), TargetError> {
        if !one {
            return self.two_plane(g, x, self.inv, k, out);
        }
        let q = quantize_one_plane(g, x, self.inv)?;
        let b = plane_bias(self.b, out.ch, 1, 1.0);
        g.linear(q, 1, self.q, self.s, &b, out)?;
        g.free(q)
    }

    /// Consume an FP32 scratch allocation. The two pixels share weights
    /// and bias, then combine directly into the requested output slice.
    fn two_plane(self, g: &mut GraphBuilder, x: Tensor, inv: f32, k: f32, out: Tensor) -> Result<(), TargetError> {
        let planes = scaled_planes(g, x, inv, k)?;
        let pair = g.alloc_f32(2 * out.ch)?;
        let b = plane_bias(self.b, out.ch, 2, k);
        g.linear(planes, 2, self.q, self.s, &b, pair)?;
        g.free(planes)?;
        combine(g, pair, k, out)?;
        g.free(pair)
    }
}

fn quantize_one_plane(g: &mut GraphBuilder, x: Tensor, inv: f32) -> Result<Tensor, TargetError> {
    let q = g.alloc_i8(x.ch)?;
    g.quant_act(x, &Pwl::linear(inv), q, None)?;
    g.free(x)?;
    Ok(q)
}

fn scaled_planes(g: &mut GraphBuilder, x: Tensor, inv: f32, k: f32) -> Result<Tensor, TargetError> {
    if inv != 1. {
        g.scale(x, inv, x)?;
    }
    let planes = g.alloc_i8(2 * x.ch)?;
    split_planes(g, x, k, planes)?;
    Ok(planes)
}

/// Check the common decode block and return the width preceding the residual.
fn check_layer(ffn: &TwoPlaneFfn, next: Option<(&[f32], Projection)>) -> Result<usize, TargetError> {
    check_ffn(ffn)?;
    if !ffn.device_split || ffn.one_plane_in || ffn.off_x != 0. || ffn.inv_x <= 0. {
        return Err(TargetError::Invalid("expected a symmetric device-split FFN with positive inv_x".into()));
    }
    if let Some((_, proj)) = next {
        proj.check(ffn.d, proj.s.len(), false)?;
        Ok(proj.s.len())
    } else {
        Ok(0)
    }
}

/// Consume the normalized scratch vector. Only the gate/up projection
/// can use one plane. The product always goes through the two-plane split.
fn layer_ffn(g: &mut GraphBuilder, m: &TwoPlaneFfn, norm: Tensor, one: bool, probe: bool) -> Result<Tensor, TargetError> {
    let x = if one { quantize_one_plane(g, norm, m.inv_x)? } else { scaled_planes(g, norm, m.inv_x, m.k)? };
    let out = if probe { g.output() } else { g.alloc_f32(m.d)? };
    two_plane_ffn_body(g, m, x, one, out, FfnStage::Out)?;
    Ok(out)
}

/// The residual already occupies its final output slot. Only a following
/// projection needs a separate normalized copy, as both values are returned.
fn finish_layer(
    mut g: GraphBuilder,
    residual: Tensor,
    next: Option<(&[f32], Projection)>,
    final_norm_gamma: Option<&[f32]>,
    eps: f32,
    k: f32,
    one_norm: bool,
) -> Result<NpuGraph, TargetError> {
    if let Some((gamma, proj)) = next {
        let dst = g.output().slice(0, proj.s.len());
        if one_norm {
            let q = g.alloc_i8(residual.ch)?;
            g.rmsnorm_quant(residual, gamma, eps, proj.inv, q)?;
            let b = plane_bias(proj.b, dst.ch, 1, 1.0);
            g.linear(q, 1, proj.q, proj.s, &b, dst)?;
            g.free(q)?;
        } else {
            let norm = g.alloc_f32(residual.ch)?;
            if proj.inv != 1. {
                let scaled: Vec<f32> = gamma.iter().map(|&v| v * proj.inv).collect();
                g.rmsnorm(residual, &scaled, eps, norm)?;
                Projection { inv: 1., ..proj }.project(&mut g, norm, k, false, dst)?;
            } else {
                g.rmsnorm(residual, gamma, eps, norm)?;
                proj.project(&mut g, norm, k, false, dst)?;
            }
        }
    } else if let Some(gamma) = final_norm_gamma {
        g.rmsnorm(residual, gamma, eps, residual)?;
    }
    g.finish()
}

/// As [`split_planes`] for a product p = a * b already computed: the quantizers multiply a and b
/// themselves, the remainder uses p.
fn split_product(g: &mut GraphBuilder, (a, b): (Tensor, Tensor), p: Tensor, k: f32, planes: Tensor) -> Result<(), TargetError> {
    let d = p.ch;
    g.quant_binary_plane(Binary::Mul, a, b, 0.0, planes, Some((0, 2)))?;
    let hi = g.alloc_i8(d)?;
    g.quant_binary(Binary::Mul, a, b, 0.0, hi)?;
    let dq = g.alloc_f32(d)?;
    g.dequant(hi, -1.0, 0.0, dq)?;
    let r = g.alloc_f32(d)?;
    g.binary(Binary::Add, p, dq, r)?;
    g.quant_act(r, &Pwl::linear(k), planes, Some((1, 2)))
}

/// y = hi + lo / k of a two-pixel linear output `y2` ([hi rows | lo rows]) into `out`.
fn combine_planes(g: &mut GraphBuilder, y2: Tensor, k: f32, out: Tensor) -> Result<(), TargetError> {
    let lo = g.alloc_f32(y2.ch / 2)?;
    g.scale(y2.row(1, 2), 1.0 / k, lo)?;
    g.binary(Binary::Add, y2.row(0, 2), lo, out)
}

/// The LFM3 ShortConv operator of one layer as one graph:
///
/// ```text
/// input [x | s_0 .. s_{T-2}]   x = normalized state times the in_proj input scales,
///                              s_t = B*x of position p - (T-1) + t (zero before the start)
/// xs = inv_x x -> planes --W_in, 2 px--> [B C X]_hi, _lo;  [B C X] = hi + lo / k
/// bx = B * X;  conv = sum_t c_t s_t + c_{T-1} bx         (per-channel taps c, FP32)
/// z = C * conv (C rows carry inv_z) -> planes --W_out, 2 px--> y = hi + lo / k
/// output [y | bx]
/// ```
pub struct TwoPlaneShortConv<'a> {
    /// model width
    pub d: usize,
    pub k: f32,
    pub inv_x: f32,
    /// [3d x d]: B rows, C rows (scales already multiplied by inv_z), X rows; per-row scales
    pub q_in: &'a [i8],
    pub s_in: &'a [f32],
    /// [d x d] and per-row scales (with 1 / inv_z)
    pub q_out: &'a [i8],
    pub s_out: &'a [f32],
    /// [T x d], tap-major; tap T-1 multiplies the current B*x
    pub taps: &'a [f32],
    /// Weight widths of in_proj and out_proj: 8 for INT8, or 6, 4, 2 for packed weights.
    pub wbits: [u8; 2],
    /// Opt in to Wave 1-3 compact input plane split (`44` cmds instead of `46` cmds).
    /// When `false` (default), emission matches `main` byte-for-byte.
    pub compact_ops: bool,
}

/// Where [`two_plane_short_conv_until`] stops; the graph then outputs that intermediate as FP32.
/// `Planes` outputs the two INT8 planes of the out_proj input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ConvStage {
    InProj,
    Combined,
    Conv,
    Product,
    Planes,
    Out,
}

pub fn two_plane_short_conv(m: &TwoPlaneShortConv) -> Result<NpuGraph, TargetError> {
    two_plane_short_conv_until(m, ConvStage::Out)
}

pub fn two_plane_short_conv_until(m: &TwoPlaneShortConv, stop: ConvStage) -> Result<NpuGraph, TargetError> {
    use ConvStage::*;
    let d = m.d;
    let taps = m.taps.len().checked_div(d).unwrap_or(0);
    if m.q_in.len() != 3 * d * d
        || m.s_in.len() != 3 * d
        || m.q_out.len() != d * d
        || m.s_out.len() != d
        || taps < 3
        || taps * d != m.taps.len()
    {
        return Err(TargetError::Invalid(format!("ShortConv tensors do not match d={d} with at least 3 taps")));
    }
    let out_ch = match stop {
        InProj => 6 * d,
        Combined => 3 * d,
        Conv | Product => d,
        Planes | Out => 2 * d,
    };
    let mut g = GraphBuilder::new(out_ch);
    let dst = |g: &mut GraphBuilder, s: ConvStage, ch: usize| if s == stop { Ok(g.output()) } else { g.alloc_f32(ch) };
    let input = g.input_f32(taps * d)?;
    let (x, state) = (input.slice(0, d), input.slice(d, (taps - 1) * d));
    let xin = g.alloc_i8(2 * d)?;
    let xs = g.alloc_f32(d)?;
    g.scale(x, m.inv_x, xs)?;
    if m.compact_ops {
        split_planes(&mut g, xs, m.k, xin)?;
    } else {
        split_planes_legacy(&mut g, xs, m.k, xin)?;
    }
    let bcx2 = dst(&mut g, InProj, 6 * d)?;
    g.weight_bits(m.wbits[0])?;
    g.linear(xin, 2, m.q_in, m.s_in, &vec![0.0; 3 * d], bcx2)?;
    g.weight_bits(8)?;
    if stop == InProj {
        return g.finish();
    }
    let bcx = dst(&mut g, Combined, 3 * d)?;
    combine_planes(&mut g, bcx2, m.k, bcx)?;
    if stop == Combined {
        return g.finish();
    }
    let (b, c, xx) = (bcx.slice(0, d), bcx.slice(d, d), bcx.slice(2 * d, d));
    let bx = if stop == Out { g.output().slice(d, d) } else { g.alloc_f32(d)? };
    g.binary(Binary::Mul, b, xx, bx)?;
    // the state taps in one command; the rows then sum pairwise, the current tap joining the
    // partial sums as one more row
    let rows = taps - 1;
    let prod = g.alloc_f32(rows * d)?;
    g.mul_const(state, &m.taps[..rows * d], prod)?;
    let mut n = rows / 2 + rows % 2 + 1;
    let mut acc = g.alloc_f32(n * d)?;
    let half = rows / 2;
    g.binary(Binary::Add, prod.slice(0, half * d), prod.slice(half * d, half * d), acc.slice(0, half * d))?;
    if rows % 2 == 1 {
        g.scale(prod.slice(2 * half * d, d), 1.0, acc.slice(half * d, d))?;
    }
    g.mul_const(bx, &m.taps[rows * d..], acc.slice((n - 1) * d, d))?;
    while n > 1 {
        let h = n / 2;
        let next = if n == 2 { dst(&mut g, Conv, d)? } else { g.alloc_f32((h + n % 2) * d)? };
        g.binary(Binary::Add, acc.slice(0, h * d), acc.slice(h * d, h * d), next.slice(0, h * d))?;
        if n % 2 == 1 {
            g.scale(acc.slice(2 * h * d, d), 1.0, next.slice(h * d, d))?;
        }
        acc = next;
        n = h + n % 2;
    }
    let conv = acc;
    if stop == Conv {
        return g.finish();
    }
    let z = dst(&mut g, Product, d)?;
    g.binary(Binary::Mul, c, conv, z)?;
    if stop == Product {
        return g.finish();
    }
    let planes = g.alloc_i8(2 * d)?;
    split_product(&mut g, (c, conv), z, m.k, planes)?;
    if stop == Planes {
        let out = g.output();
        dequant_chunks(&mut g, planes, 1.0, 0.0, out)?;
        return g.finish();
    }
    let y2 = g.alloc_f32(2 * d)?;
    g.weight_bits(m.wbits[1])?;
    g.linear(planes, 2, m.q_out, m.s_out, &vec![0.0; d], y2)?;
    g.weight_bits(8)?;
    let y = g.output().slice(0, d);
    combine_planes(&mut g, y2, m.k, y)?;
    g.finish()
}

/// A decode layer between two host attention calls. Without o_proj the
/// input consists of h1 alone. Without qkv_next return normalized or raw h2.
/// Tested as part of the LFM3 `lfm-chain` run only. See `docs/llm-graphs.md`.
pub struct MegaLayer<'a> {
    pub o_proj: Option<Projection<'a>>,
    pub one_plane_in: bool,
    /// Use single-plane INT8 after RMSNorm (gate_up and next_qkv); down_proj stays two-plane.
    pub one_plane_norm: bool,
    pub post_op_norm_gamma: Option<&'a [f32]>,
    pub post_norm_gamma: &'a [f32],
    /// Device-split W13 and W2. Its k is shared by all projections.
    pub ffn: TwoPlaneFfn<'a>,
    pub post_ffn_norm_gamma: Option<&'a [f32]>,
    pub eps: f32,
    pub qkv_next: Option<(&'a [f32], Projection<'a>)>,
    pub final_norm_gamma: Option<&'a [f32]>,
    /// Use the 4-command 1-table rsqrt inside RMSNorm (default `false`).
    pub fast_rsqrt: bool,
    /// Fuse residual add + RMSNorm + INT8 quant in SRAM when `one_plane_norm` is set (default `false`).
    pub fuse_add_rms: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MegaStage {
    O,
    H1,
    N1,
    Ffn,
    H2,
    N2,
    Out,
    /// First half of a device-chained split mega layer: O + H1 + PostNorm + W13 + SiLU*up -> [p, h1].
    SplitA,
    /// Second half of a device-chained split mega layer: [p, h1] -> Down + H2 + NextNorm + NextQKV (or FinalNorm).
    SplitB,
}

pub fn mega(m: &MegaLayer) -> Result<NpuGraph, TargetError> {
    mega_until(m, MegaStage::Out)
}

pub fn mega_until(m: &MegaLayer, stop: MegaStage) -> Result<NpuGraph, TargetError> {
    mega_scaled(m, None, stop)
}

/// [`mega_until`] with an optional per-channel multiply of the attention input before o_proj
/// (SmoothQuant `in_scale`, `[Q]`).
pub fn mega_scaled(m: &MegaLayer, att_scale: Option<&[f32]>, stop: MegaStage) -> Result<NpuGraph, TargetError> {
    use MegaStage::*;
    if att_scale.is_some() && (matches!(stop, SplitA | SplitB) || m.o_proj.is_none() || m.one_plane_in) {
        return Err(TargetError::Invalid("att_scale needs a two-plane o_proj in an unsplit layer".into()));
    }
    let next_width = check_layer(&m.ffn, m.qkv_next)?;
    if stop == SplitA {
        return mega_split_a(m);
    }
    if stop == SplitB {
        return mega_split_b(m, next_width);
    }
    let (d, k) = (m.ffn.d, m.ffn.k);
    let q = if let Some(o) = m.o_proj {
        let q = o.q.len() / d;
        o.check(q, d, m.one_plane_in)?;
        q
    } else {
        if stop == O || m.one_plane_in {
            return Err(TargetError::Invalid("the o stage and one_plane_in require o_proj".into()));
        }
        0
    };
    let qkv = if stop == Out { next_width } else { 0 };
    let mut g = GraphBuilder::new(qkv + d);
    g.split_act_mul = true;
    g.set_fast_rsqrt(m.fast_rsqrt);
    g.set_fuse_add_rms(m.fuse_add_rms);
    g.set_total_input(q + d)?;
    let out = g.output();

    // The output's residual slot holds h1 across the FFN, then h2.
    // Each add reads both operands into SRAM before replacing its input.
    let residual = out.slice(qkv, d);
    if let Some(o) = m.o_proj {
        let proj = if stop == O { out } else { g.alloc_f32(d)? };
        match att_scale {
            Some(scale) => o.project_scaled_input(&mut g, scale, k, proj)?,
            None => o.project_input(&mut g, q, k, m.one_plane_in, proj)?,
        }
        if stop == O {
            return g.finish();
        }
        if let Some(gamma) = m.post_op_norm_gamma {
            g.rmsnorm(proj, gamma, m.eps, proj)?;
        }
        if g.fuse_add_rms && stop != H1 && stop != N1 && m.one_plane_norm {
            let q_in = g.alloc_i8(d)?;
            let src = Tensor { at: (q / 16) as u32, ch: d, int8: false, input: true };
            g.add_rmsnorm_quant(src, true, proj, residual, m.post_norm_gamma, m.eps, m.ffn.inv_x, q_in)?;
            g.free(proj)?;
            let out_ffn = if stop == Ffn { out } else { g.alloc_f32(d)? };
            two_plane_ffn_body(&mut g, &m.ffn, q_in, true, out_ffn, FfnStage::Out)?;
            if stop == Ffn {
                return g.finish();
            }
            if let Some(gamma) = m.post_ffn_norm_gamma {
                g.rmsnorm(out_ffn, gamma, m.eps, out_ffn)?;
            }
            if stop == Out
                && m.post_ffn_norm_gamma.is_none()
                && let Some((gamma, proj_qkv)) = m.qkv_next
            {
                let dst = g.output().slice(0, proj_qkv.s.len());
                let q2 = g.alloc_i8(d)?;
                g.add_rmsnorm_quant(residual, false, out_ffn, residual, gamma, m.eps, proj_qkv.inv, q2)?;
                g.free(out_ffn)?;
                let b = plane_bias(proj_qkv.b, dst.ch, 1, 1.0);
                g.linear(q2, 1, proj_qkv.q, proj_qkv.s, &b, dst)?;
                g.free(q2)?;
                return g.finish();
            }
            g.binary(Binary::Add, residual, out_ffn, residual)?;
            g.free(out_ffn)?;
            if stop == H2 {
                return g.finish();
            }
            if stop == N2 {
                let gamma = m.qkv_next.map(|(gamma, _)| gamma).or(m.final_norm_gamma);
                let gamma = gamma.ok_or_else(|| TargetError::Invalid("the n2 stage requires a next or final normalization".into()))?;
                g.rmsnorm(residual, gamma, m.eps, out)?;
                return g.finish();
            }
            return finish_layer(g, residual, m.qkv_next, m.final_norm_gamma, m.eps, k, m.one_plane_norm);
        }
        g.input_add_slice((q / 16) as u32, proj, residual)?;
        g.free(proj)?;
    } else {
        g.input_copy_slice(0, d, 1., residual)?;
    }
    if stop == H1 {
        return g.finish();
    }
    let ffn = if stop != N1 && m.one_plane_norm {
        let q = g.alloc_i8(d)?;
        g.rmsnorm_quant(residual, m.post_norm_gamma, m.eps, m.ffn.inv_x, q)?;
        let out_ffn = if stop == Ffn { out } else { g.alloc_f32(d)? };
        two_plane_ffn_body(&mut g, &m.ffn, q, true, out_ffn, FfnStage::Out)?;
        out_ffn
    } else {
        let n1 = if stop == N1 { out } else { g.alloc_f32(d)? };
        g.rmsnorm(residual, m.post_norm_gamma, m.eps, n1)?;
        if stop == N1 {
            return g.finish();
        }
        layer_ffn(&mut g, &m.ffn, n1, m.one_plane_norm, stop == Ffn)?
    };
    if stop == Ffn {
        return g.finish();
    }

    if let Some(gamma) = m.post_ffn_norm_gamma {
        g.rmsnorm(ffn, gamma, m.eps, ffn)?;
    }
    g.binary(Binary::Add, residual, ffn, residual)?;
    g.free(ffn)?;
    if stop == H2 {
        return g.finish();
    }
    if stop == N2 {
        let gamma = m.qkv_next.map(|(gamma, _)| gamma).or(m.final_norm_gamma);
        let gamma = gamma.ok_or_else(|| TargetError::Invalid("the n2 stage requires a next or final normalization".into()))?;
        g.rmsnorm(residual, gamma, m.eps, out)?;
        return g.finish();
    }
    finish_layer(g, residual, m.qkv_next, m.final_norm_gamma, m.eps, k, m.one_plane_norm)
}

fn linear_wide(g: &mut GraphBuilder, x: Tensor, q: &[i8], s: &[f32], b: Option<&[f32]>, out: Tensor) -> Result<(), TargetError> {
    let n = out.ch;
    let d = x.ch;
    if !n.is_multiple_of(LANES) || q.len() != n * d || s.len() != n || b.is_some_and(|bv| bv.len() != n) {
        return Err(TargetError::Invalid(format!("expected aligned wide projection [{n},{d}]")));
    }
    let shards = n.div_ceil(65472);
    let chunk = (n / LANES).div_ceil(shards) * LANES;
    for row0 in (0..n).step_by(chunk) {
        let m = (n - row0).min(chunk);
        let q_sub = &q[row0 * d..(row0 + m) * d];
        let s_sub = &s[row0..row0 + m];
        let b_sub = plane_bias(b.map(|bv| &bv[row0..row0 + m]), m, 1, 1.0);
        g.linear(x, 1, q_sub, s_sub, &b_sub, out.slice(row0, m))?;
    }
    Ok(())
}

/// Fuse the final transformer layer with final RMSNorm and the full LM head (split across
/// `<= 65472`-row chunks sharing one quantized activation vector in DRAM) so decode finishes
/// directly with `[vocab_pad]` logits and zero host round-trip before the LM head.
/// Tested as part of the LFM3 `lfm-chain` run only. See `docs/llm-graphs.md`.
pub fn mega_head(m: &MegaLayer, head_gamma: &[f32], head: Projection) -> Result<NpuGraph, TargetError> {
    check_layer(&m.ffn, None)?;
    if m.qkv_next.is_some() {
        return Err(TargetError::Invalid("mega_head cannot also have qkv_next".into()));
    }
    let (d, k) = (m.ffn.d, m.ffn.k);
    let vocab = head.s.len();
    if head_gamma.len() != d || !vocab.is_multiple_of(LANES) || head.q.len() != vocab * d || !head.inv.is_finite() || head.inv <= 0. {
        return Err(TargetError::Invalid(format!("invalid fused head [{vocab},{d}]")));
    }
    let q = if let Some(o) = m.o_proj {
        let q = o.q.len() / d;
        o.check(q, d, m.one_plane_in)?;
        q
    } else {
        0
    };
    let mut g = GraphBuilder::new(vocab);
    g.set_fast_rsqrt(m.fast_rsqrt);
    g.set_total_input(q + d)?;
    let residual = g.alloc_f32(d)?;
    if let Some(o) = m.o_proj {
        let proj = g.alloc_f32(d)?;
        o.project_input(&mut g, q, k, m.one_plane_in, proj)?;
        if let Some(gamma) = m.post_op_norm_gamma {
            g.rmsnorm(proj, gamma, m.eps, proj)?;
        }
        g.input_add_slice((q / 16) as u32, proj, residual)?;
        g.free(proj)?;
    } else {
        g.input_copy_slice(0, d, 1., residual)?;
    }
    let ffn = if m.one_plane_norm {
        let qx = g.alloc_i8(d)?;
        g.rmsnorm_quant(residual, m.post_norm_gamma, m.eps, m.ffn.inv_x, qx)?;
        let out_ffn = g.alloc_f32(d)?;
        two_plane_ffn_body(&mut g, &m.ffn, qx, true, out_ffn, FfnStage::Out)?;
        out_ffn
    } else {
        let n1 = g.alloc_f32(d)?;
        g.rmsnorm(residual, m.post_norm_gamma, m.eps, n1)?;
        layer_ffn(&mut g, &m.ffn, n1, false, false)?
    };
    if let Some(gamma) = m.post_ffn_norm_gamma {
        g.rmsnorm(ffn, gamma, m.eps, ffn)?;
    }
    g.binary(Binary::Add, residual, ffn, residual)?;
    g.free(ffn)?;
    let qh = g.alloc_i8(d)?;
    g.rmsnorm_quant(residual, head_gamma, m.eps, head.inv, qh)?;
    g.free(residual)?;
    let out = g.output();
    linear_wide(&mut g, qh, head.q, head.s, head.b, out)?;
    g.free(qh)?;
    g.finish()
}

fn mega_split_a(m: &MegaLayer) -> Result<NpuGraph, TargetError> {
    let (d, f, k) = (m.ffn.d, m.ffn.f, m.ffn.k);
    let q = if let Some(o) = m.o_proj {
        let q = o.q.len() / d;
        o.check(q, d, m.one_plane_in)?;
        q
    } else {
        if m.one_plane_in {
            return Err(TargetError::Invalid("one_plane_in requires o_proj".into()));
        }
        0
    };
    let mut g = GraphBuilder::new(f + d);
    g.set_fast_rsqrt(m.fast_rsqrt);
    g.set_total_input(q + d)?;
    let out = g.output();
    let p_out = out.slice(0, f);
    let residual = out.slice(f, d);
    if let Some(o) = m.o_proj {
        let proj = g.alloc_f32(d)?;
        o.project_input(&mut g, q, k, m.one_plane_in, proj)?;
        if let Some(gamma) = m.post_op_norm_gamma {
            g.rmsnorm(proj, gamma, m.eps, proj)?;
        }
        g.input_add_slice((q / 16) as u32, proj, residual)?;
        g.free(proj)?;
    } else {
        g.input_copy_slice(0, d, 1., residual)?;
    }
    if m.one_plane_norm {
        let xq = g.alloc_i8(d)?;
        g.rmsnorm_quant(residual, m.post_norm_gamma, m.eps, m.ffn.inv_x, xq)?;
        two_plane_ffn_body(&mut g, &m.ffn, xq, true, p_out, FfnStage::Product)?;
    } else {
        let n1 = g.alloc_f32(d)?;
        g.rmsnorm(residual, m.post_norm_gamma, m.eps, n1)?;
        let planes = g.alloc_i8(2 * d)?;
        let scaled = g.alloc_f32(d)?;
        g.scale(n1, m.ffn.inv_x, scaled)?;
        g.free(n1)?;
        split_planes(&mut g, scaled, k, planes)?;
        two_plane_ffn_body(&mut g, &m.ffn, planes, false, p_out, FfnStage::Product)?;
    }
    g.finish()
}

fn mega_split_b(m: &MegaLayer, qkv: usize) -> Result<NpuGraph, TargetError> {
    let (d, f, k) = (m.ffn.d, m.ffn.f, m.ffn.k);
    let mut g = GraphBuilder::new(qkv + d);
    g.set_fast_rsqrt(m.fast_rsqrt);
    g.set_total_input(f + d)?;
    let out = g.output();
    let residual = out.slice(qkv, d);
    let ffn = g.alloc_f32(d)?;
    if m.ffn.one_plane_down {
        let p_i8 = g.alloc_i8(f)?;
        g.input_flat_slice(0, f, 1.0, 0.0, p_i8)?;
        let b2 = plane_bias(m.ffn.b2, d, 1, 1.0);
        g.linear_ksplit(p_i8, 1, m.ffn.q2, m.ffn.s2, &b2, ffn, m.ffn.down_k_split)?;
        g.free(p_i8)?;
    } else {
        let p_f32 = g.alloc_f32(f)?;
        g.input_copy_slice(0, f, 1.0, p_f32)?;
        let planes = g.alloc_i8(2 * f)?;
        split_planes(&mut g, p_f32, k, planes)?;
        let y2 = g.alloc_f32(2 * d)?;
        let b2 = plane_bias(m.ffn.b2, d, 2, k);
        g.linear_ksplit(planes, 2, m.ffn.q2, m.ffn.s2, &b2, y2, m.ffn.down_k_split)?;
        g.free(planes)?;
        combine(&mut g, y2, k, ffn)?;
        g.free(y2)?;
    }
    if let Some(gamma) = m.post_ffn_norm_gamma {
        g.rmsnorm(ffn, gamma, m.eps, ffn)?;
    }
    g.input_add_slice((f / 16) as u32, ffn, residual)?;
    g.free(ffn)?;
    finish_layer(g, residual, m.qkv_next, m.final_norm_gamma, m.eps, k, m.one_plane_norm)
}

/// One ShortConv token. The host supplies the contribution of previous
/// taps and receives B * x_in for its next ring-buffer update.
/// Tested as part of the LFM3 `lfm-chain` run only. See `docs/llm-graphs.md`.
pub struct ShortConv2<'a> {
    pub in_proj: Projection<'a>,
    pub out_proj: Projection<'a>,
    pub k_last: &'a [f32],
    pub k: f32,
    pub one_plane_in: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShortConvStage {
    In,
    Bx,
    Conv,
    Y,
    Out,
}

pub fn shortconv2(m: &ShortConv2) -> Result<NpuGraph, TargetError> {
    shortconv2_until(m, ShortConvStage::Out)
}

pub fn shortconv2_until(m: &ShortConv2, stop: ShortConvStage) -> Result<NpuGraph, TargetError> {
    use ShortConvStage::*;
    let d = m.k_last.len();
    if !m.k.is_finite() || m.k <= 0. {
        return Err(TargetError::Invalid("expected a finite positive plane multiplier k".into()));
    }
    m.in_proj.check(d, 3 * d, m.one_plane_in)?;
    m.out_proj.check(d, d, false)?;
    let mut g = GraphBuilder::new(match stop {
        In => 3 * d,
        Out => 2 * d,
        _ => d,
    });
    g.set_total_input(2 * d)?;
    let out = g.output();
    let bcx = if stop == In { out } else { g.alloc_f32(3 * d)? };
    m.in_proj.project_input(&mut g, d, m.k, m.one_plane_in, bcx)?;
    if stop == In {
        return g.finish();
    }

    // After bx, B and x_in are dead. Reuse their slots for the last
    // tap and the history, and later keep only the first d values for y.
    let (b, c, x_in) = (bcx.row(0, 3), bcx.row(1, 3), bcx.row(2, 3));
    let bx = match stop {
        Out => out.slice(d, d),
        Bx => out,
        _ => b,
    };
    g.binary(Binary::Mul, b, x_in, bx)?;
    if stop == Bx {
        return g.finish();
    }
    g.mul_const_vec(bx, m.k_last, b)?;
    g.input_copy_slice((d / 16) as u32, d, 1., x_in)?;
    g.binary(Binary::Add, x_in, b, if stop == Conv { out } else { b })?;
    if stop == Conv {
        return g.finish();
    }
    g.binary(Binary::Mul, c, b, if stop == Y { out } else { b })?;
    if stop == Out {
        let y = g.keep_prefix(bcx, d);
        m.out_proj.two_plane(&mut g, y, m.out_proj.inv, m.k, out.slice(0, d))?;
    }
    g.finish()
}

/// A ShortConv and its FFN. Input is `[h, oldest, middle, newest]` (or `[h, s_past]` when `taps == 1`).
/// Output is `[next, h2, bx]`, `[final_norm(h2), bx]` or `[h2, bx]`.
/// Tested as part of the LFM3 `lfm-chain` run only. See `docs/llm-graphs.md`.
pub struct ConvMegaLayer<'a> {
    pub in_norm_gamma: &'a [f32],
    pub in_proj: Projection<'a>,
    /// Row-major [D, 3] or [D, 4], oldest tap first.
    pub conv_w: &'a [f32],
    /// Overrides the fourth column. A missing fourth tap defaults to one.
    pub k_last: Option<&'a [f32]>,
    pub out_proj: Projection<'a>,
    pub post_op_norm_gamma: Option<&'a [f32]>,
    pub post_norm_gamma: &'a [f32],
    pub ffn: TwoPlaneFfn<'a>,
    pub post_ffn_norm_gamma: Option<&'a [f32]>,
    pub eps: f32,
    /// Quantize the unnormalized ShortConv output before out_proj in one plane.
    pub one_plane_in: bool,
    pub one_plane_norm: bool,
    pub next_proj: Option<(&'a [f32], Projection<'a>)>,
    pub final_norm_gamma: Option<&'a [f32]>,
    /// Use the 4-command 1-table rsqrt inside RMSNorm (default `false`).
    pub fast_rsqrt: bool,
}

pub fn conv_mega(m: &ConvMegaLayer) -> Result<NpuGraph, TargetError> {
    let n = check_layer(&m.ffn, m.next_proj)?;
    let (d, k) = (m.ffn.d, m.ffn.k);
    m.in_proj.check(d, 3 * d, false)?;
    m.out_proj.check(d, d, false)?;
    if m.conv_w.len() != d && m.conv_w.len() != 3 * d && m.conv_w.len() != 4 * d {
        return Err(TargetError::Invalid(format!("expected conv_w [{d}, 1], [{d}, 3] or [{d}, 4]")));
    }
    let taps = m.conv_w.len() / d;
    let tap = |j: usize| m.conv_w.chunks_exact(taps).map(|row| row[j]).collect::<Vec<_>>();
    let mut g = GraphBuilder::new(n + 2 * d);
    g.set_fast_rsqrt(m.fast_rsqrt);
    g.set_total_input(if taps == 1 { 2 * d } else { 4 * d })?;
    let residual = g.output().slice(n, d);
    let bx = g.output().slice(n + d, d);
    g.input_copy_slice(0, d, 1., residual)?;
    let bcx = g.alloc_f32(3 * d)?;
    if m.one_plane_norm {
        let q0 = g.alloc_i8(d)?;
        g.rmsnorm_quant(residual, m.in_norm_gamma, m.eps, m.in_proj.inv, q0)?;
        let b0 = plane_bias(m.in_proj.b, 3 * d, 1, 1.0);
        g.linear(q0, 1, m.in_proj.q, m.in_proj.s, &b0, bcx)?;
        g.free(q0)?;
    } else {
        let n0 = g.alloc_f32(d)?;
        g.rmsnorm(residual, m.in_norm_gamma, m.eps, n0)?;
        m.in_proj.project(&mut g, n0, k, false, bcx)?;
    }
    let (b, c, x) = (bcx.row(0, 3), bcx.row(1, 3), bcx.row(2, 3));
    g.binary(Binary::Mul, b, x, bx)?;

    if taps == 1 {
        // Pre-summed past history `[h, s_past]` (supports any filter length, e.g. 3 or 7).
        let last = m.k_last.unwrap_or(m.conv_w);
        g.mul_const_vec(bx, last, x)?;
        g.input_add_slice((d / 16) as u32, x, b)?;
    } else {
        // bx lives in the output tail. Reuse B for the running history sum
        // and x for each subsequent tap, preserving C until the final gate.
        for j in 0..3 {
            let slot = if j == 0 { b } else { x };
            g.input_copy_slice(((j + 1) * d / 16) as u32, d, 1., slot)?;
            g.mul_const_vec(slot, &tap(j), slot)?;
            if j != 0 {
                g.binary(Binary::Add, b, slot, b)?;
            }
        }
        let fourth = (taps == 4 && m.k_last.is_none()).then(|| tap(3));
        let current = if let Some(last) = m.k_last.or(fourth.as_deref()) {
            g.mul_const_vec(bx, last, x)?;
            x
        } else {
            bx
        };
        g.binary(Binary::Add, b, current, b)?;
    }
    let sc = g.alloc_f32(d)?;
    if m.one_plane_in {
        let q = g.alloc_i8(d)?;
        g.quant_binary_scaled_plane(Binary::Mul, c, m.out_proj.inv, b, 1.0, m.out_proj.off, q, None)?;
        g.free(bcx)?;
        let b_out = plane_bias(m.out_proj.b, d, 1, 1.0);
        g.linear(q, 1, m.out_proj.q, m.out_proj.s, &b_out, sc)?;
        g.free(q)?;
    } else {
        g.binary(Binary::Mul, c, b, b)?;
        let y = g.keep_prefix(bcx, d);
        m.out_proj.project(&mut g, y, k, false, sc)?;
    }
    if let Some(gamma) = m.post_op_norm_gamma {
        g.rmsnorm(sc, gamma, m.eps, sc)?;
    }
    g.binary(Binary::Add, residual, sc, residual)?;
    g.free(sc)?;

    let ffn = if m.one_plane_norm {
        let q = g.alloc_i8(d)?;
        g.rmsnorm_quant(residual, m.post_norm_gamma, m.eps, m.ffn.inv_x, q)?;
        let out_ffn = g.alloc_f32(d)?;
        two_plane_ffn_body(&mut g, &m.ffn, q, true, out_ffn, FfnStage::Out)?;
        out_ffn
    } else {
        let n1 = g.alloc_f32(d)?;
        g.rmsnorm(residual, m.post_norm_gamma, m.eps, n1)?;
        layer_ffn(&mut g, &m.ffn, n1, false, false)?
    };
    if let Some(gamma) = m.post_ffn_norm_gamma {
        g.rmsnorm(ffn, gamma, m.eps, ffn)?;
    }
    g.binary(Binary::Add, residual, ffn, residual)?;
    g.free(ffn)?;
    finish_layer(g, residual, m.next_proj, m.final_norm_gamma, m.eps, k, m.one_plane_norm)
}

/// Gemma 4 post-attention block. Input is `[att, h, ple_in]`, output is
/// `[next_qkv, h3]` or `final_norm(h3)`. Both gates use their supplied GeLU.
/// No per-graph parity record (validated by `m1a_check` and host replay only).
pub struct Gemma4MegaLayer<'a> {
    pub o_proj: Projection<'a>,
    pub post_attn_norm_gamma: &'a [f32],
    pub pre_ffn_norm_gamma: &'a [f32],
    pub ffn: TwoPlaneFfn<'a>,
    pub post_ffn_norm_gamma: &'a [f32],
    pub ple_gate: Projection<'a>,
    pub gelu_ple: &'a dyn Activation,
    pub ple_up: Projection<'a>,
    pub post_ple_norm_gamma: &'a [f32],
    pub layer_scalar: f32,
    pub eps: f32,
    pub one_plane_in: bool,
    pub one_plane_norm: bool,
    pub one_plane_ple: bool,
    pub qkv_next: Option<(&'a [f32], Projection<'a>)>,
    pub final_norm_gamma: Option<&'a [f32]>,
    /// Use the 4-command 1-table rsqrt inside RMSNorm (default `false`).
    pub fast_rsqrt: bool,
}

pub fn gemma4_mega(m: &Gemma4MegaLayer) -> Result<NpuGraph, TargetError> {
    let n = check_layer(&m.ffn, m.qkv_next)?;
    let (d, k) = (m.ffn.d, m.ffn.k);
    let (q, p) = (m.o_proj.q.len() / d, m.ple_gate.s.len());
    m.o_proj.check(q, d, m.one_plane_in)?;
    m.ple_gate.check(d, p, false)?;
    m.ple_up.check(p, d, false)?;
    if !m.layer_scalar.is_finite() {
        return Err(TargetError::Invalid("expected a finite layer_scalar".into()));
    }
    if m.qkv_next.is_none() && m.final_norm_gamma.is_none() {
        return Err(TargetError::Invalid("Gemma 4 requires next QKV or final normalization".into()));
    }

    let mut g = GraphBuilder::new(n + d);
    g.set_fast_rsqrt(m.fast_rsqrt);
    g.set_total_input(q + d + p)?;
    let residual = g.output().slice(n, d);
    let o = g.alloc_f32(d)?;
    m.o_proj.project_input(&mut g, q, k, m.one_plane_in, o)?;
    g.rmsnorm(o, m.post_attn_norm_gamma, m.eps, o)?;
    g.input_add_slice((q / 16) as u32, o, residual)?;
    g.free(o)?;

    let ffn = if m.one_plane_norm {
        let q = g.alloc_i8(d)?;
        g.rmsnorm_quant(residual, m.pre_ffn_norm_gamma, m.eps, m.ffn.inv_x, q)?;
        let out_ffn = g.alloc_f32(d)?;
        two_plane_ffn_body(&mut g, &m.ffn, q, true, out_ffn, FfnStage::Out)?;
        out_ffn
    } else {
        let n1 = g.alloc_f32(d)?;
        g.rmsnorm(residual, m.pre_ffn_norm_gamma, m.eps, n1)?;
        layer_ffn(&mut g, &m.ffn, n1, m.one_plane_norm, false)?
    };
    g.rmsnorm(ffn, m.post_ffn_norm_gamma, m.eps, ffn)?;
    g.binary(Binary::Add, residual, ffn, residual)?;
    g.free(ffn)?;

    // The gate consumes a scaled copy of h2. Keep h2 for the PLE residual.
    let gate_input = g.alloc_f32(d)?;
    g.scale(residual, m.ple_gate.inv, gate_input)?;
    let pg = g.alloc_f32(p)?;
    let gate = Projection { inv: 1., ..m.ple_gate };
    gate.project(&mut g, gate_input, k, m.one_plane_ple, pg)?;
    m.gelu_ple.emit(&mut g, pg, pg)?;
    g.input_mul_slice(((q + d) / 16) as u32, pg, pg)?;
    let pu = g.alloc_f32(d)?;
    m.ple_up.project(&mut g, pg, k, m.one_plane_ple, pu)?;
    g.rmsnorm(pu, m.post_ple_norm_gamma, m.eps, pu)?;
    g.binary(Binary::Add, residual, pu, residual)?;
    g.free(pu)?;
    if m.layer_scalar != 1. {
        g.scale(residual, m.layer_scalar, residual)?;
    }
    finish_layer(g, residual, m.qkv_next, m.final_norm_gamma, m.eps, k, m.one_plane_norm)
}

/// Leading attention post-block (O_proj + FFN) inside an `LfmChain`.
pub struct ChainAttnPost<'a> {
    pub o_proj: Projection<'a>,
    pub post_op_norm_gamma: Option<&'a [f32]>,
    pub post_norm_gamma: &'a [f32],
    pub ffn: TwoPlaneFfn<'a>,
    pub post_ffn_norm_gamma: Option<&'a [f32]>,
    pub one_plane_in: bool,
    pub one_plane_norm: bool,
}

/// One ShortConv + FFN block inside an `LfmChain` (`taps = 1` pre-summed history `s_past`).
pub struct ChainConvBlock<'a> {
    pub in_norm_gamma: &'a [f32],
    pub in_proj: Projection<'a>,
    pub k_last: &'a [f32],
    pub out_proj: Projection<'a>,
    pub post_op_norm_gamma: Option<&'a [f32]>,
    pub post_norm_gamma: &'a [f32],
    pub ffn: TwoPlaneFfn<'a>,
    pub post_ffn_norm_gamma: Option<&'a [f32]>,
    pub one_plane_in: bool,
    pub one_plane_norm: bool,
}

/// Optional trailing next-layer projection (e.g. next attention QKV) inside an `LfmChain`.
pub struct ChainNextProj<'a> {
    pub norm_gamma: &'a [f32],
    pub proj: Projection<'a>,
    pub k: f32,
    pub one_plane_norm: bool,
}

/// Multi-layer hybrid LFM super-graph fusing an optional leading attention post-block,
/// zero or more consecutive ShortConv+FFN blocks, and an optional next projection or final RMSNorm.
/// Tested as part of the LFM3 `lfm-chain` run only. See `docs/llm-graphs.md`.
///
/// Flat FP32 input layout: `[att_in (Q if leading_attn), h_in (D), s_past_0 (D), ..., s_past_{K-1} (D)]`.
/// Flat FP32 output layout: `[next_proj (N if next_proj), h_out (D, normalized if final_norm), bx_0 (D), ..., bx_{K-1} (D)]`.
pub struct LfmChain<'a> {
    pub d: usize,
    pub eps: f32,
    pub leading_attn: Option<ChainAttnPost<'a>>,
    pub convs: &'a [ChainConvBlock<'a>],
    pub next_proj: Option<ChainNextProj<'a>>,
    pub final_norm_gamma: Option<&'a [f32]>,
    /// Use the 4-command 1-table rsqrt inside RMSNorm (default `false`).
    pub fast_rsqrt: bool,
}

pub fn lfm_chain(m: &LfmChain<'_>) -> Result<NpuGraph, TargetError> {
    if m.leading_attn.is_none() && m.convs.is_empty() {
        return Err(TargetError::Invalid("lfm_chain requires leading_attn or at least one conv block".into()));
    }
    if m.next_proj.is_some() && m.final_norm_gamma.is_some() {
        return Err(TargetError::Invalid("lfm_chain cannot combine next_proj and final_norm_gamma".into()));
    }
    let d = m.d;
    let q_in = if let Some(a) = &m.leading_attn {
        if a.ffn.d != d {
            return Err(TargetError::Invalid("leading_attn d mismatch".into()));
        }
        check_layer(&a.ffn, None)?;
        let q = a.o_proj.q.len() / d;
        a.o_proj.check(q, d, a.one_plane_in)?;
        q
    } else {
        0
    };
    for c in m.convs {
        if c.ffn.d != d {
            return Err(TargetError::Invalid("conv block d mismatch".into()));
        }
        check_layer(&c.ffn, None)?;
        c.in_proj.check(d, 3 * d, false)?;
        c.out_proj.check(d, d, false)?;
        if c.k_last.len() != d {
            return Err(TargetError::Invalid(format!("expected k_last [{d}]")));
        }
    }
    let n_out = if let Some(np) = &m.next_proj {
        np.proj.check(d, np.proj.s.len(), false)?;
        if !np.k.is_finite() || np.k <= 0. {
            return Err(TargetError::Invalid("expected a positive finite next_proj k".into()));
        }
        np.proj.s.len()
    } else {
        0
    };
    let k_convs = m.convs.len();
    let mut g = GraphBuilder::new(n_out + d + k_convs * d);
    g.set_fast_rsqrt(m.fast_rsqrt);
    g.set_total_input(q_in + d + k_convs * d)?;
    let residual = g.output().slice(n_out, d);

    if let Some(a) = &m.leading_attn {
        let o = g.alloc_f32(d)?;
        a.o_proj.project_input(&mut g, q_in, a.ffn.k, a.one_plane_in, o)?;
        if let Some(gamma) = a.post_op_norm_gamma {
            g.rmsnorm(o, gamma, m.eps, o)?;
        }
        g.input_add_slice((q_in / 16) as u32, o, residual)?;
        g.free(o)?;
        let ffn = if a.one_plane_norm {
            let q = g.alloc_i8(d)?;
            g.rmsnorm_quant(residual, a.post_norm_gamma, m.eps, a.ffn.inv_x, q)?;
            let out_ffn = g.alloc_f32(d)?;
            two_plane_ffn_body(&mut g, &a.ffn, q, true, out_ffn, FfnStage::Out)?;
            out_ffn
        } else {
            let n1 = g.alloc_f32(d)?;
            g.rmsnorm(residual, a.post_norm_gamma, m.eps, n1)?;
            layer_ffn(&mut g, &a.ffn, n1, false, false)?
        };
        if let Some(gamma) = a.post_ffn_norm_gamma {
            g.rmsnorm(ffn, gamma, m.eps, ffn)?;
        }
        g.binary(Binary::Add, residual, ffn, residual)?;
        g.free(ffn)?;
    } else {
        g.input_copy_slice(0, d, 1., residual)?;
    }

    for (j, c) in m.convs.iter().enumerate() {
        let bx = g.output().slice(n_out + d + j * d, d);
        let bcx = g.alloc_f32(3 * d)?;
        if c.one_plane_norm {
            let q0 = g.alloc_i8(d)?;
            g.rmsnorm_quant(residual, c.in_norm_gamma, m.eps, c.in_proj.inv, q0)?;
            let b0 = plane_bias(c.in_proj.b, 3 * d, 1, 1.0);
            g.linear(q0, 1, c.in_proj.q, c.in_proj.s, &b0, bcx)?;
            g.free(q0)?;
        } else {
            let n0 = g.alloc_f32(d)?;
            g.rmsnorm(residual, c.in_norm_gamma, m.eps, n0)?;
            c.in_proj.project(&mut g, n0, c.ffn.k, false, bcx)?;
        }
        let (b, c_gate, x) = (bcx.row(0, 3), bcx.row(1, 3), bcx.row(2, 3));
        g.binary(Binary::Mul, b, x, bx)?;
        g.mul_const_vec(bx, c.k_last, x)?;
        g.input_add_slice(((q_in + d + j * d) / 16) as u32, x, b)?;
        let sc = g.alloc_f32(d)?;
        if c.one_plane_in {
            let q = g.alloc_i8(d)?;
            g.quant_binary_scaled_plane(Binary::Mul, c_gate, c.out_proj.inv, b, 1.0, c.out_proj.off, q, None)?;
            g.free(bcx)?;
            let b_out = plane_bias(c.out_proj.b, d, 1, 1.0);
            g.linear(q, 1, c.out_proj.q, c.out_proj.s, &b_out, sc)?;
            g.free(q)?;
        } else {
            g.binary(Binary::Mul, c_gate, b, b)?;
            let y = g.keep_prefix(bcx, d);
            c.out_proj.project(&mut g, y, c.ffn.k, false, sc)?;
        }
        if let Some(gamma) = c.post_op_norm_gamma {
            g.rmsnorm(sc, gamma, m.eps, sc)?;
        }
        g.binary(Binary::Add, residual, sc, residual)?;
        g.free(sc)?;
        let ffn = if c.one_plane_norm {
            let q = g.alloc_i8(d)?;
            g.rmsnorm_quant(residual, c.post_norm_gamma, m.eps, c.ffn.inv_x, q)?;
            let out_ffn = g.alloc_f32(d)?;
            two_plane_ffn_body(&mut g, &c.ffn, q, true, out_ffn, FfnStage::Out)?;
            out_ffn
        } else {
            let n1 = g.alloc_f32(d)?;
            g.rmsnorm(residual, c.post_norm_gamma, m.eps, n1)?;
            layer_ffn(&mut g, &c.ffn, n1, false, false)?
        };
        if let Some(gamma) = c.post_ffn_norm_gamma {
            g.rmsnorm(ffn, gamma, m.eps, ffn)?;
        }
        g.binary(Binary::Add, residual, ffn, residual)?;
        g.free(ffn)?;
    }

    if let Some(np) = &m.next_proj {
        let dst = g.output().slice(0, n_out);
        if np.one_plane_norm {
            let q = g.alloc_i8(d)?;
            g.rmsnorm_quant(residual, np.norm_gamma, m.eps, np.proj.inv, q)?;
            let b = plane_bias(np.proj.b, dst.ch, 1, 1.0);
            g.linear(q, 1, np.proj.q, np.proj.s, &b, dst)?;
            g.free(q)?;
        } else {
            let norm = g.alloc_f32(d)?;
            if np.proj.inv != 1. {
                let scaled: Vec<f32> = np.norm_gamma.iter().map(|&v| v * np.proj.inv).collect();
                g.rmsnorm(residual, &scaled, m.eps, norm)?;
                Projection { inv: 1., ..np.proj }.project(&mut g, norm, np.k, false, dst)?;
            } else {
                g.rmsnorm(residual, np.norm_gamma, m.eps, norm)?;
                np.proj.project(&mut g, norm, np.k, false, dst)?;
            }
        }
    } else if let Some(gamma) = m.final_norm_gamma {
        g.rmsnorm(residual, gamma, m.eps, residual)?;
    }
    g.finish()
}
/// Fuse the final LFM chain with final RMSNorm and the full LM head.
/// Output layout: `[vocab_pad]` logits followed by `convs.len() * d` ShortConv ring updates.
/// Tested as part of the LFM3 `lfm-chain` run only. See `docs/llm-graphs.md`.
pub fn lfm_chain_head(m: &LfmChain, head_gamma: &[f32], head: Projection) -> Result<NpuGraph, TargetError> {
    if m.leading_attn.is_none() && m.convs.is_empty() {
        return Err(TargetError::Invalid("lfm_chain_head requires at least one block".into()));
    }
    if m.next_proj.is_some() {
        return Err(TargetError::Invalid("lfm_chain_head cannot also have next_proj".into()));
    }
    let d = m.d;
    let vocab = head.s.len();
    if head_gamma.len() != d || !vocab.is_multiple_of(LANES) || head.q.len() != vocab * d || !head.inv.is_finite() || head.inv <= 0. {
        return Err(TargetError::Invalid(format!("invalid fused head [{vocab},{d}]")));
    }
    let q_in = if let Some(a) = &m.leading_attn {
        if a.ffn.d != d {
            return Err(TargetError::Invalid("leading_attn d mismatch".into()));
        }
        check_layer(&a.ffn, None)?;
        let q = a.o_proj.q.len() / d;
        a.o_proj.check(q, d, a.one_plane_in)?;
        q
    } else {
        0
    };
    for c in m.convs {
        if c.ffn.d != d {
            return Err(TargetError::Invalid("conv block d mismatch".into()));
        }
        check_layer(&c.ffn, None)?;
        c.in_proj.check(d, 3 * d, false)?;
        c.out_proj.check(d, d, false)?;
        if c.k_last.len() != d {
            return Err(TargetError::Invalid(format!("expected k_last [{d}]")));
        }
    }
    let k_convs = m.convs.len();
    let mut g = GraphBuilder::new(vocab + k_convs * d);
    g.set_fast_rsqrt(m.fast_rsqrt);
    g.set_total_input(q_in + d + k_convs * d)?;
    let residual = g.alloc_f32(d)?;

    if let Some(a) = &m.leading_attn {
        let o = g.alloc_f32(d)?;
        a.o_proj.project_input(&mut g, q_in, a.ffn.k, a.one_plane_in, o)?;
        if let Some(gamma) = a.post_op_norm_gamma {
            g.rmsnorm(o, gamma, m.eps, o)?;
        }
        g.input_add_slice((q_in / 16) as u32, o, residual)?;
        g.free(o)?;
        let ffn = if a.one_plane_norm {
            let q = g.alloc_i8(d)?;
            g.rmsnorm_quant(residual, a.post_norm_gamma, m.eps, a.ffn.inv_x, q)?;
            let out_ffn = g.alloc_f32(d)?;
            two_plane_ffn_body(&mut g, &a.ffn, q, true, out_ffn, FfnStage::Out)?;
            out_ffn
        } else {
            let n1 = g.alloc_f32(d)?;
            g.rmsnorm(residual, a.post_norm_gamma, m.eps, n1)?;
            layer_ffn(&mut g, &a.ffn, n1, false, false)?
        };
        if let Some(gamma) = a.post_ffn_norm_gamma {
            g.rmsnorm(ffn, gamma, m.eps, ffn)?;
        }
        g.binary(Binary::Add, residual, ffn, residual)?;
        g.free(ffn)?;
    } else {
        g.input_copy_slice(0, d, 1., residual)?;
    }

    for (j, c) in m.convs.iter().enumerate() {
        let bx = g.output().slice(vocab + j * d, d);
        let bcx = g.alloc_f32(3 * d)?;
        if c.one_plane_norm {
            let q0 = g.alloc_i8(d)?;
            g.rmsnorm_quant(residual, c.in_norm_gamma, m.eps, c.in_proj.inv, q0)?;
            let b0 = plane_bias(c.in_proj.b, 3 * d, 1, 1.0);
            g.linear(q0, 1, c.in_proj.q, c.in_proj.s, &b0, bcx)?;
            g.free(q0)?;
        } else {
            let n0 = g.alloc_f32(d)?;
            g.rmsnorm(residual, c.in_norm_gamma, m.eps, n0)?;
            c.in_proj.project(&mut g, n0, c.ffn.k, false, bcx)?;
        }
        let (b, c_gate, x) = (bcx.row(0, 3), bcx.row(1, 3), bcx.row(2, 3));
        g.binary(Binary::Mul, b, x, bx)?;
        g.mul_const_vec(bx, c.k_last, x)?;
        g.input_add_slice(((q_in + d + j * d) / 16) as u32, x, b)?;
        let sc = g.alloc_f32(d)?;
        if c.one_plane_in {
            let q = g.alloc_i8(d)?;
            g.quant_binary_scaled_plane(Binary::Mul, c_gate, c.out_proj.inv, b, 1.0, c.out_proj.off, q, None)?;
            g.free(bcx)?;
            let b_out = plane_bias(c.out_proj.b, d, 1, 1.0);
            g.linear(q, 1, c.out_proj.q, c.out_proj.s, &b_out, sc)?;
            g.free(q)?;
        } else {
            g.binary(Binary::Mul, c_gate, b, b)?;
            let y = g.keep_prefix(bcx, d);
            c.out_proj.project(&mut g, y, c.ffn.k, false, sc)?;
        }
        if let Some(gamma) = c.post_op_norm_gamma {
            g.rmsnorm(sc, gamma, m.eps, sc)?;
        }
        g.binary(Binary::Add, residual, sc, residual)?;
        g.free(sc)?;
        let ffn = if c.one_plane_norm {
            let q = g.alloc_i8(d)?;
            g.rmsnorm_quant(residual, c.post_norm_gamma, m.eps, c.ffn.inv_x, q)?;
            let out_ffn = g.alloc_f32(d)?;
            two_plane_ffn_body(&mut g, &c.ffn, q, true, out_ffn, FfnStage::Out)?;
            out_ffn
        } else {
            let n1 = g.alloc_f32(d)?;
            g.rmsnorm(residual, c.post_norm_gamma, m.eps, n1)?;
            layer_ffn(&mut g, &c.ffn, n1, false, false)?
        };
        if let Some(gamma) = c.post_ffn_norm_gamma {
            g.rmsnorm(ffn, gamma, m.eps, ffn)?;
        }
        g.binary(Binary::Add, residual, ffn, residual)?;
        g.free(ffn)?;
    }

    let qh = g.alloc_i8(d)?;
    g.rmsnorm_quant(residual, head_gamma, m.eps, head.inv, qh)?;
    g.free(residual)?;
    let out = g.output().slice(0, vocab);
    linear_wide(&mut g, qh, head.q, head.s, head.b, out)?;
    g.free(qh)?;
    g.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::m1a::{plan_placed, tile_commands};

    #[test]
    fn balanced_k_groups_recover_double_buffering() {
        for (k, widths) in [
            (64, vec![64]),
            (6144, vec![6144]),
            (6208, vec![3136, 3072]),
            (7680, vec![3840; 2]),
            (8192, vec![4096; 2]),
            (8960, vec![3008, 3008, 2944]),
            (9728, vec![3264, 3264, 3200]),
            (10752, vec![3584; 3]),
            (12288, vec![4096; 3]),
        ] {
            let plan = |k| m1a::plan(LinearSpec { k, n: 2048, flat_input: false }).unwrap();
            assert_eq!(plan(k).double_buffered, k <= 6144);
            assert_eq!(split_k(k, auto_k_split(k)).unwrap(), widths);
            assert_eq!(widths.iter().sum::<usize>(), k);
            for width in widths {
                assert!(plan(width).double_buffered);
                assert!(k <= 6144 || m1a::banks(width * LANES) <= 2);
            }
        }
        for (k, count) in [(64, 0), (129, 2), (64, 2), (0, 1)] {
            assert!(split_k(k, count).is_err());
        }
    }

    #[test]
    fn scratch_reuses_coalesced_ranges_and_protects_the_output() {
        let mut g = GraphBuilder::new(64);
        let x = g.alloc_i8(128).unwrap();
        let a = g.alloc_f32(64).unwrap();
        let b = g.alloc_i8(128).unwrap();
        let tail = g.alloc_i8(64).unwrap();
        let peak = g.top;
        assert!(g.free(g.output()).is_err());
        assert!(g.free(x.slice(0, 64)).is_err());
        g.free(a).unwrap();
        assert!(g.free(a).is_err());
        g.free(x).unwrap();
        g.free(b).unwrap();
        let combined = g.alloc_f32(128).unwrap();
        assert_eq!(combined.at, g.output().units());
        assert_eq!(combined.at + combined.units(), tail.at);
        assert_eq!(g.top, peak);
        g.free(tail).unwrap();
        g.free(combined).unwrap();
        assert_eq!(g.top, peak);
    }

    #[test]
    fn invalid_splits_fail_before_emitting_or_allocating_scratch() {
        let mut g = GraphBuilder::new(64);
        let x = g.alloc_i8(128).unwrap();
        let y = g.output();
        let (q, s, b) = (vec![1; 128 * 64], [1.; 64], [0.; 64]);
        for (pixels, chunks) in [(0, 1), (3, 1), (1, 0), (1, 3), (2, 2)] {
            assert!(g.linear_ksplit(x, pixels, &q, &s, &b, y, chunks).is_err());
        }
        assert!(g.linear_ksplit_grouped(x, 1, &q, &[&s, &s[..63]], &b, y).is_err());
        assert!(g.linear_ksplit(x, 1, &q, &s, &b, Tensor { ch: 65536, ..y }, 1).is_err());
        assert_eq!(g.live, [x]);
        assert!(g.cmds.is_empty() && g.weight.is_empty());
    }

    #[test]
    fn k_split_uses_two_scratch_rows_and_bank_sized_adds() {
        let (k, n, pixels) = (1024, 16448, 2);
        for chunks in 2..=4 {
            let mut g = GraphBuilder::new(pixels * n);
            let x = g.alloc_i8(pixels * k).unwrap();
            g.input_pixels(k, pixels, 1., 0., x).unwrap();
            g.linear_ksplit(x, pixels, &vec![1; k * n], &vec![1.; n], &vec![0.; n], g.output(), chunks).unwrap();
            assert_eq!(g.live, [x]);
            let graph = g.finish().unwrap();
            assert_eq!(graph.memory[3].size, pixels * (k + 3 * 4 * n));
            let cmds = dxcc_command::decode(&graph.rmap).unwrap();
            let adds: Vec<_> = cmds.iter().enumerate().filter(|(_, c)| c.get(13) == 0x6080).collect();
            assert_eq!(adds.len(), 2 * (chunks - 1));
            for (j, (i, c)) in adds.iter().enumerate() {
                let size = if j % 2 == 0 { m1a::BANK_UNITS } else { 8 };
                assert_eq!((c.get(127), c.get(135)), (size, size));
                assert_eq!(cmds[i + 1].low(139), size);
                if j + 2 >= adds.len() {
                    assert_eq!(cmds[i + 1].get(141), (j % 2) as u32 * m1a::BANK_UNITS);
                }
            }
        }
    }

    #[test]
    fn lfm3_peak_arena_fits_three_parallel_graphs() {
        let (d, f) = (2048, 7680);
        let mut m = TwoPlaneFfn {
            d,
            f,
            k: 256.,
            inv_x: 10.,
            off_x: 0.,
            q13: &vec![1; 2 * f * d],
            s13: &vec![1.; 2 * f],
            b13: None,
            q2: &vec![1; d * f],
            s2: &vec![1.; d],
            b2: None,
            silu: &Pwl::linear(1.),
            device_split: false,
            one_plane_in: false,
            one_plane_down: false,
            down_k_split: auto_k_split(f),
            wbits: [8, 8],
            compact_ops: true,
        };
        // Original bump allocator kept every intermediate until graph exit.
        let old = 18 * d + 51 * f;
        for (device, one, peak) in [(false, false, 135168), (true, false, 135168), (false, true, 94720)] {
            m.device_split = device;
            m.one_plane_in = one;
            let graph = two_plane_ffn(&m).unwrap();
            let arena = graph.memory.iter().find(|r| r.name == "OUTPUT").unwrap().size;
            assert_eq!(arena, peak);
            assert!(2 * arena < old);
            assert!(graph.input.size + 3 * arena + 4096 <= 1 << 20);
        }
    }

    /// Nonzero words of command `c` must equal `want` (other words zero), checksum aside.
    fn words(c: &Command, want: &[(usize, u32)]) {
        for (i, v) in c.nonzero() {
            if i == 237 || (24..=70).contains(&i) {
                continue;
            }
            let w = want.iter().find(|(j, _)| *j == i).map(|(_, v)| *v);
            assert_eq!(Some(v), w, "word {i}: {v:#x}");
        }
        for (i, v) in want {
            assert_eq!(c.get(*i), *v, "word {i}");
        }
    }

    #[test]
    fn elementwise_words_match_reference_compiles() {
        // 7680 FP32 channels (480 units): our LFM3-size reference graph, unary scale by 1/256 of
        // the tensor at 0xA20 into 0, then an add of 0x840 and 0 into 0x3C0.
        let mut g = GraphBuilder::new(64);
        let a = Tensor { at: 0xA20, ch: 7680, int8: false, input: false };
        let o = Tensor { at: 0, ch: 7680, int8: false, input: false };
        g.scale(a, 1.0 / 256.0, o).unwrap();
        let common = [
            (0, 0x2020),
            (1, 0x4040_2000),
            (83, 1),
            (85, 0x1E0_01E0),
            (86, 0x1E0_0001),
            (92, 0x8001_0004),
            (94, 0x40_0000),
            (102, 0x41_0000),
            (113, 0x2000_01E0),
            (114, 0x1E0),
            (115, 1),
            (116, 0x1E0),
            (118, 4),
            (125, 1),
            (134, 0xC001_01E0),
            (135, 0x1E0),
            (137, 0x1E0),
            (168, 1),
            (170, 0x1_0001),
            (171, 1),
            (172, 1),
            (173, 0x1_0000),
            (177, 0x1_0004),
            (187, 0x41_0000),
            (198, 0x4000_0001),
            (200, 1),
            (201, 0x1E0),
            (205, NONE4),
            (210, 1),
        ];
        let mut w: Vec<(usize, u32)> = common.to_vec();
        w.extend([(13, 0x80), (17, 0x3B80_0000), (120, 0x3F01_3F00), (136, 0xA20), (138, 0x400_0000)]);
        words(&g.cmds[0], &w);
        words(
            &g.cmds[1],
            &[
                (0, 0x2000),
                (2, 1),
                (94, 0x1E00_0000),
                (120, NONE4),
                (125, 2),
                (139, 0x4001_01E0),
                (140, 0x1E0),
                (142, 0x1E0),
                (143, 0x400_0800),
                (205, NONE4),
            ],
        );
        let b = Tensor { at: 0x840, ch: 7680, int8: false, input: false };
        let o2 = Tensor { at: 0x3C0, ch: 7680, int8: false, input: false };
        g.binary(Binary::Add, o, b, o2).unwrap();
        let mut w: Vec<(usize, u32)> = common.to_vec();
        w.extend([
            (2, 0x1_0002),
            (13, 0x6080),
            (17, 0x3F80_0000),
            (21, 0x3F80_0000),
            (87, 1),
            (88, 0x1E0_01E0),
            (89, 0x1_0000),
            (120, 0x0201_3F00),
            (126, 0x0301_01E0),
            (127, 0x1E0),
            (128, 0x840),
            (129, 0x400_0000),
            (138, 0x400_1000),
        ]);
        words(&g.cmds[2], &w);
    }

    #[test]
    fn quantizer_words_match_reference_compiles() {
        // 7680 channels: binary multiply of 0x1E0 (second operand) and 0 into INT8 at 0x3C0.
        let mut g = GraphBuilder::new(64);
        let a = Tensor { at: 0, ch: 7680, int8: false, input: false };
        let b = Tensor { at: 0x1E0, ch: 7680, int8: false, input: false };
        let o = Tensor { at: 0x3C0, ch: 7680, int8: true, input: false };
        g.quant_binary(Binary::Mul, a, b, 11.106_689, o).unwrap();
        words(
            &g.cmds[0],
            &[
                (0, 0x820),
                (1, 0x4040_2000),
                (13, 0x60_A088),
                (14, 0x7F),
                (15, 0xFFFF_FF80),
                (17, 0x3F80_0000),
                (19, 0x4131_B500),
                (21, 0x3F80_0000),
                (83, 0x41),
                (85, 0x1E0_0004),
                (86, 0x1E0_0001),
                (87, 0x4_0001),
                (88, 0x4_01E0),
                (89, 0x1_0004),
                (92, 0x8001_0004),
                (94, 0x1E00_1E00),
                (95, 0x1_0001),
                (96, 1),
                (97, 0x1E00_0001),
                (98, 0x1_0000),
                (101, 0x21),
                (102, 0x41_0000),
                (113, 0x2000_0000),
                (116, 0x78),
                (118, 0x1E00),
                (119, 0x4000_0001),
                (120, 0x0201_3F00),
                (125, 1),
                (126, 0x0301_01E0),
                (127, 0x1E0),
                (128, 0x1E0),
                (129, 0x400_0000),
                (134, 0xC001_01E0),
                (135, 0x1E0),
                (137, 0x1E0),
                (138, 0x400_1000),
                (168, 1),
                (170, 0x1_0001),
                (171, 1),
                (172, 1),
                (173, 0x1_0000),
                (177, 0x1_0004),
                (187, 0x41_0000),
                (198, 0x4000_0001),
                (200, 1),
                (201, 0x78),
                (205, NONE4),
                (210, 1),
            ],
        );
        words(
            &g.cmds[1],
            &[
                (0, 0x800),
                (2, 1),
                (94, 0x1E00_0000),
                (120, NONE4),
                (125, 2),
                (139, 0x4001_0078),
                (140, 0x78),
                (141, 0x3C0),
                (142, 0x78),
                (143, 0x400_0800),
                (205, NONE4),
            ],
        );
    }

    #[test]
    fn two_pixel_input_words_match_reference_compiles() {
        // [1, 2048, 1, 2] input: FP32 conversion and the INT8 store at 0x780.
        let mut g = GraphBuilder::new(30720);
        let dst = Tensor { at: 0x780, ch: 4096, int8: true, input: false };
        g.input_pixels(2048, 2, f32::from_bits(0x42FE_FF00), f32::from_bits(0xBF00_7F00), dst).unwrap();
        words(
            &g.cmds[0],
            &[
                (0, 0x820),
                (1, 0x4040_2000),
                (13, 0x60_0088),
                (14, 0x7F),
                (15, 0xFFFF_FF80),
                (17, 0x42FE_FF00),
                (18, 0xBF00_7F00),
                (83, 0x81),
                (85, 0x100_0004),
                (86, 0x80_0002),
                (87, 0x4_0000),
                (92, 0x8001_0004),
                (94, 0x800_0800),
                (95, 0x2_0001),
                (96, 2),
                (97, 0x800_0002),
                (98, 0x1_0000),
                (101, 0x21),
                (102, 0x41_0000),
                (113, 0x2000_0000),
                (116, 0x40),
                (118, 0x1E00),
                (119, 0x4000_0001),
                (120, 0x3F01_3F00),
                (125, 1),
                (134, 0x4001_0100),
                (135, 0x100),
                (137, 0x100),
                (138, 0x400_0000),
                (168, 1),
                (170, 0x1_0001),
                (171, 1),
                (172, 1),
                (173, 0x1_0000),
                (177, 0x1_0004),
                (187, 0x41_0000),
                (198, 0x4000_0001),
                (200, 1),
                (201, 0x40),
                (205, NONE4),
                (210, 1),
            ],
        );
        words(
            &g.cmds[1],
            &[
                (0, 0x800),
                (2, 1),
                (94, 0x800_0000),
                (120, NONE4),
                (125, 2),
                (139, 0x4001_0040),
                (140, 0x40),
                (141, 0x780),
                (142, 0x40),
                (143, 0x400_0800),
                (205, NONE4),
            ],
        );
    }

    #[test]
    fn interleaved_plane_store_matches_reference_compiles() {
        // A store of 2048 INT8 values as plane 1 of 2 (the row-interleaved input store of our
        // [1, 2048, 2, 1] reference, PE1 half).
        let mut g = GraphBuilder::new(64);
        let a = Tensor { at: 0x10, ch: 2048, int8: false, input: false };
        let planes = Tensor { at: 0, ch: 4096, int8: true, input: false };
        g.quant_act(a, &Pwl::linear(1.0), planes, Some((1, 2))).unwrap();
        let st = &g.cmds[1];
        for (i, v) in [(139, 0x4020_0001), (140, 2), (141, 1), (142, 1), (143, 0x400_0800)] {
            assert_eq!(st.get(i), v, "word {i}");
        }
    }

    fn test_ffn(silu: &Pwl) -> TwoPlaneFfn<'_> {
        TwoPlaneFfn {
            d: 128,
            f: 256,
            k: 256.0,
            inv_x: 10.0,
            off_x: 0.0,
            one_plane_in: false,
            one_plane_down: false,
            b13: None,
            b2: None,
            down_k_split: 1,
            q13: &[1; 512 * 128],
            s13: &[0.01; 512],
            q2: &[1; 128 * 256],
            s2: &[0.01; 128],
            silu,
            device_split: true,
            wbits: [8, 8],
            compact_ops: false,
        }
    }

    #[test]
    fn every_command_names_its_banks() {
        // Words 120 and 205 hold each PE's SRAM banks; an unused PE must say so (0x3F bytes), or
        // the device waits on it.
        let g = two_plane_ffn(&TwoPlaneFfn { device_split: false, ..test_ffn(&Pwl::linear(1.)) }).unwrap();
        for (i, c) in dxcc_command::decode(&g.rmap).unwrap().iter().enumerate() {
            assert_ne!(c.get(120), 0, "command {i}: word 120");
            assert_ne!(c.get(205), 0, "command {i}: word 205");
        }
    }

    #[test]
    fn dequantizer_words_match_reference_compiles() {
        // 2048 channels: INT8 at 0x80 to FP32 at 0x120.
        let mut g = GraphBuilder::new(64);
        let a = Tensor { at: 0x80, ch: 2048, int8: true, input: false };
        let o = Tensor { at: 0x120, ch: 2048, int8: false, input: false };
        g.dequant(a, f32::from_bits(0x3C00_8100), f32::from_bits(0x3B81_0100), o).unwrap();
        words(
            &g.cmds[0],
            &[
                (0, 0x2008),
                (1, 0x2080_2000),
                (13, 0x80),
                (17, 0x3C00_8100),
                (18, 0x3B81_0100),
                (83, 0x40),
                (85, 0x20_0000),
                (92, 0x8001_0004),
                (94, 0x800_0800),
                (95, 0x1_0001),
                (96, 1),
                (97, 0x800_0001),
                (98, 0x1_0000),
                (101, 0x21),
                (102, 0x41_0000),
                (113, 0x4000_0004),
                (114, 0x80),
                (115, 4),
                (116, 0x4_0080),
                (118, 0x1E04),
                (119, 0x4000_0001),
                (120, 0x3F01_3F00),
                (125, 1),
                (134, 0xC001_0020),
                (135, 0x20),
                (136, 0x80),
                (137, 0x20),
                (138, 0x400_0000),
                (177, 0x8001_0000),
                (179, 0x40_0000),
                (187, 0x41_0000),
                (205, NONE4),
            ],
        );
    }

    #[test]
    fn two_pixel_linear_words_match_reference_compiles() {
        // K = 7680, N = 2048 over two pixels (single-buffered): INT8 input at 0x100, output at 0,
        // weights after 0x80 units of scales and biases.
        let place = Placement { layer: Some(3), dram_in: Some(0x100), dram_out: Some(0), weights: None };
        let p = plan_placed(LinearSpec { k: 7680, n: 2048, flat_input: false }, 2, place).unwrap();
        let cmds = tile_commands(&p, 2);
        assert_eq!(cmds.len(), 32);
        let (c, s) = (&cmds[0], &cmds[1]);
        for (i, v) in [
            (2, 0x3_0002),
            (83, 0x80),
            (92, 0x8102_0100),
            (93, 0x800_0000),
            (95, 0x1_0002),
            (96, 2),
            (119, 0x2000_0001),
            (131, 0x1E00_1E00),
            (132, 0x100),
            (134, 0xC001_00F0),
            (135, 0xF0),
            (136, 0x100),
            (137, 0xF0),
            (217, 0x1E100),
        ] {
            assert_eq!(c.get(i), v, "tile word {i}");
        }
        for (i, v) in [
            (139, 0x4002_0004),
            (140, 0x80),
            (141, 0),
            (142, 4),
            (143, 0x400_0800),
            (224, 0x4002_0004),
            (225, 0x80),
            (226, 0x40),
            (227, 4),
            (228, 0x400_3000),
        ] {
            assert_eq!(s.get(i), v, "store word {i}");
        }
        // K = 2048, N = 15360, double-buffered: the second tile stores the first tile's two rows.
        let place = Placement { layer: Some(3), dram_in: Some(0x780), dram_out: Some(0), weights: None };
        let p = plan_placed(LinearSpec { k: 2048, n: 15360, flat_input: false }, 2, place).unwrap();
        let cmds = tile_commands(&p, 2);
        assert_eq!(cmds.len(), 41);
        for (i, v) in [(139, 0x4002_000C), (140, 0x3C0), (141, 0), (142, 0xC), (224, 0x4002_000C), (225, 0x3C0), (226, 0x1E0)] {
            assert_eq!(cmds[1].get(i), v, "tile 1 word {i}");
        }
    }

    #[test]
    fn two_plane_ffn_builds() {
        let silu = Pwl::linear(1.0);
        let m = TwoPlaneFfn { device_split: false, ..test_ffn(&silu) };
        let g = two_plane_ffn(&m).unwrap();
        assert_eq!(g.rmap.len(), g.commands * 960);
        assert_eq!(g.input.size, 4 * 2 * m.d);
        assert!(two_plane_ffn(&TwoPlaneFfn { d: 100, ..m }).is_err());
    }

    #[test]
    fn constant_multiply_words_match_reference_compiles() {
        // 2048 FP32 channels at 0x9A0 times 2048 constants from the weight section, into 0: the
        // per-channel multiply of a depthwise 1 x 1 convolution in DEEPX's compile of an LFM3
        // ShortConv graph (there the constants sit at unit 0xC400 of the weight section).
        let mut g = GraphBuilder::new(2048);
        let a = Tensor { at: 0x9A0, ch: 2048, int8: false, input: false };
        let o = Tensor { at: 0, ch: 2048, int8: false, input: false };
        let k: Vec<f32> = (0..2048).map(|i| i as f32 / 64.0).collect();
        g.mul_const(a, &k, o).unwrap();
        words(
            &g.cmds[0],
            &[
                (0, 0x2020),
                (1, 0x4040_2000),
                (13, 0xA080),
                (17, 0x3F80_0000),
                (21, 0x3F80_0000),
                (83, 1),
                (85, 0x80_0080),
                (86, 0x80_0001),
                (87, 1),
                (88, 0x80_0080),
                (89, 0x1_0000),
                (92, 0x8001_0004),
                (94, 0x40_0000),
                (102, 0x41_0000),
                (113, 0x2000_0080),
                (114, 0x80),
                (115, 1),
                (116, 0x80),
                (118, 4),
                (120, 0x0201_3F00),
                (125, 0x41),
                (130, 0x4001),
                (131, 0x80_0080),
                (134, 0xC001_0080),
                (135, 0x80),
                (136, 0x9A0),
                (137, 0x80),
                (138, 0x400_0000),
                (133, 0x400_1000),
                (168, 1),
                (170, 0x1_0001),
                (171, 1),
                (172, 1),
                (173, 0x1_0000),
                (177, 0x1_0004),
                (187, 0x41_0000),
                (198, 0x4000_0001),
                (200, 1),
                (201, 0x80),
                (205, NONE4),
                (210, 1),
            ],
        );
        assert_eq!(g.weight.len(), 4 * 2048);
        assert_eq!(&g.weight[4..8], &(1.0f32 / 64.0).to_le_bytes());
    }

    #[test]
    fn input_slices_load_from_the_input_region() {
        let mut g = GraphBuilder::new(2048);
        let x = g.input_f32(3 * 2048).unwrap();
        let o = g.output();
        g.mul_const(x.slice(2048, 2048), &[1.0; 2048], o).unwrap();
        assert_eq!(g.cmds[0].get(134), 0x4001_0080);
        assert_eq!(g.cmds[0].get(136), 0x80);
        // a result, second operand or quantizer operand in the INPUT region is refused
        let t = g.alloc_f32(2048).unwrap();
        assert!(g.binary(Binary::Add, t, x.slice(0, 2048), o).is_err());
        assert!(g.scale(t, 1.0, x.slice(0, 2048)).is_err());
        let q = g.alloc_i8(2048).unwrap();
        assert!(g.quant_act(x.slice(0, 2048), &Pwl::linear(1.0), q, None).is_err());
    }

    fn short_conv_parts(d: usize) -> (Vec<i8>, Vec<i8>, Vec<f32>) {
        (vec![1i8; 3 * d * d], vec![1i8; d * d], (0..7 * d).map(|i| (i % 7) as f32 * 0.125).collect())
    }

    #[test]
    fn short_conv_builds_and_passes_the_checks() {
        let d = 256;
        let (qi, qo, taps) = short_conv_parts(d);
        let m = TwoPlaneShortConv {
            d,
            k: 256.0,
            inv_x: 10.0,
            q_in: &qi,
            s_in: &vec![0.01; 3 * d],
            q_out: &qo,
            s_out: &vec![0.01; d],
            taps: &taps,
            wbits: [8, 8],
            compact_ops: false,
        };
        for stop in [ConvStage::InProj, ConvStage::Combined, ConvStage::Conv, ConvStage::Product, ConvStage::Planes, ConvStage::Out] {
            let g = two_plane_short_conv_until(&m, stop).unwrap();
            assert_eq!(g.input.size, 4 * 7 * d);
            let size = |n: &str| g.memory.iter().find(|r| r.name == n).unwrap().size as u64;
            let r = crate::m1a_check::Regions { weight: size("WEIGHT"), input: size("INPUT"), output: size("OUTPUT") };
            let cmds = dxcc_command::decode(&g.rmap).unwrap();
            assert_eq!(crate::m1a_check::check(&cmds, &r), Vec::<String>::new(), "{stop:?}");
        }
        let g = two_plane_short_conv(&m).unwrap();
        assert_eq!(g.output.size, 4 * 2 * d);
        // two constant fetches: the six state taps in one command, the current tap in another
        let cmds = dxcc_command::decode(&g.rmap).unwrap();
        let fetches: Vec<_> = cmds.iter().filter(|c| c.get(0) == crate::m1a::CLS_ELEMENTWISE && c.get(130) != 0).collect();
        assert_eq!(fetches.len(), 2);
        assert_eq!(fetches[0].get(131) >> 16, (6 * d / 16) as u32);
        assert_eq!(fetches[0].get(136), (d / 16) as u32, "state rows start after x in the INPUT region");
        assert!(two_plane_short_conv(&TwoPlaneShortConv { taps: &taps[..2 * d], ..m }).is_err());
    }

    #[test]
    fn split_down_projection_builds() {
        let (d, f) = (128, 512);
        let (q13, q2) = (vec![1i8; 2 * f * d], vec![1i8; d * f]);
        let silu = Pwl::linear(1.0);
        let m = TwoPlaneFfn {
            d,
            f,
            k: 256.0,
            inv_x: 10.0,
            off_x: 0.0,
            q13: &q13,
            s13: &vec![0.01; 2 * f],
            q2: &q2,
            s2: &vec![0.01; d],
            b13: None,
            b2: None,
            silu: &silu,
            device_split: true,
            one_plane_in: false,
            one_plane_down: false,
            down_k_split: 2,
            wbits: [8, 8],
            compact_ops: false,
        };
        let g = two_plane_ffn(&m).unwrap();
        let one = two_plane_ffn(&TwoPlaneFfn { down_k_split: 1, ..m }).unwrap();
        // one more linear layer and one more add (with its store)
        assert_eq!(g.layers, one.layers + 2);
        let size = |n: &str| g.memory.iter().find(|r| r.name == n).unwrap().size as u64;
        let r = crate::m1a_check::Regions { weight: size("WEIGHT"), input: size("INPUT"), output: size("OUTPUT") };
        assert_eq!(crate::m1a_check::check(&dxcc_command::decode(&g.rmap).unwrap(), &r), Vec::<String>::new());
        assert!(two_plane_ffn(&TwoPlaneFfn { down_k_split: 0, ..m }).is_err());
        assert!(two_plane_ffn(&TwoPlaneFfn { down_k_split: 3, ..m }).is_err());
        assert!(two_plane_ffn(&TwoPlaneFfn { down_k_split: 9, ..m }).is_err());
    }

    #[test]
    fn packed_widths_build_what_the_packer_writes() {
        use crate::m1a_pack::{Width, Widths, pack};
        let (d, f) = (128, 512);
        // gate/up rows on the 4-bit grid, down rows on the 6-bit grid
        let q13: Vec<i8> = (0..2 * f * d).map(|i| (i * 7 % 16) as i8 - 8).collect();
        let q2: Vec<i8> = (0..d * f).map(|i| (i * 5 % 64) as i8 - 32).collect();
        let silu = Pwl::linear(1.0);
        let m = TwoPlaneFfn {
            d,
            f,
            k: 256.0,
            inv_x: 10.0,
            off_x: 0.0,
            q13: &q13,
            s13: &vec![0.01; 2 * f],
            q2: &q2,
            s2: &vec![0.01; d],
            b13: None,
            b2: None,
            silu: &silu,
            device_split: true,
            one_plane_in: false,
            one_plane_down: false,
            down_k_split: 2,
            wbits: [8, 8],
            compact_ops: false,
        };
        let check = |g: &NpuGraph| {
            let size = |n: &str| g.memory.iter().find(|r| r.name == n).unwrap().size as u64;
            assert_eq!(size("WEIGHT"), g.weight.len() as u64);
            let r = crate::m1a_check::Regions { weight: size("WEIGHT"), input: size("INPUT"), output: size("OUTPUT") };
            assert_eq!(crate::m1a_check::check(&dxcc_command::decode(&g.rmap).unwrap(), &r), Vec::<String>::new());
        };
        let int8 = two_plane_ffn(&m).unwrap();
        let mut cmds = dxcc_command::decode(&int8.rmap).unwrap();
        let (weight, rep) = pack(&mut cmds, &int8.weight, &Widths::all(Width::Auto), true).unwrap();
        assert!(rep.compacted && rep.moved_blocks == 2);
        let packed = two_plane_ffn(&TwoPlaneFfn { wbits: [4, 6], ..m }).unwrap();
        check(&packed);
        assert_eq!((packed.rmap, packed.weight.len()), (encode(&mut cmds, true), weight.len()));
        assert_eq!(packed.weight, weight);
        assert_eq!(weight.len(), int8.weight.len() - (2 * f * d) / 2 - (d * f) / 4);
        // the many-row block takes the same widths
        let rows = two_plane_ffn_rows(&TwoPlaneFfn { wbits: [4, 6], ..m }, 128, 256, FfnStage::Out, RowsIo::Formatted).unwrap();
        check(&rows);
        // values off the grid or an unknown width are refused
        assert!(two_plane_ffn(&TwoPlaneFfn { wbits: [2, 6], ..m }).is_err());
        assert!(two_plane_ffn(&TwoPlaneFfn { wbits: [4, 5], ..m }).is_err());
    }

    fn test_projection(k: usize, n: usize) -> Projection<'static> {
        Projection { q: &[1; 128 * 384][..k * n], s: &[0.01; 384][..n], b: None, inv: 16., off: 0. }
    }

    // These small projections fit in one tile each. Word 96 counts pixels,
    // so the sequence checks each projection's plane selection independently.
    fn check_planes(g: &NpuGraph, input: usize, output: usize, planes: &[u32]) {
        assert_eq!(g.input.shape_encoded, [1, input]);
        assert_eq!(g.output.shape_encoded, [1, output]);
        let cmds = dxcc_command::decode(&g.rmap).unwrap();
        let regions =
            crate::m1a_check::Regions { weight: g.weight.len() as u64, input: g.input.size as u64, output: g.memory[3].size as u64 };
        assert_eq!(crate::m1a_check::check(&cmds, &regions), Vec::<String>::new());
        let pixels: Vec<_> = cmds.iter().filter(|c| c.get(13) == 0x1_0280).map(|c| c.get(96)).collect();
        assert_eq!(pixels, planes);
    }

    #[test]
    fn mega_raw_output_stops_at_h2() {
        let act = Pwl::linear(1.);
        let m = MegaLayer {
            o_proj: Some(test_projection(192, 128)),
            one_plane_in: false,
            one_plane_norm: false,
            post_op_norm_gamma: None,
            post_norm_gamma: &[1.; 128],
            ffn: test_ffn(&act),
            post_ffn_norm_gamma: None,
            eps: 1e-6,
            qkv_next: None,
            final_norm_gamma: None,
            fast_rsqrt: false,
            fuse_add_rms: false,
        };
        let g = mega(&m).unwrap();
        check_planes(&g, 320, 128, &[2, 2, 2]);
        assert_eq!(g.rmap, mega_until(&m, MegaStage::H2).unwrap().rmap);
        assert!(mega_until(&m, MegaStage::N2).is_err());
    }

    #[test]
    fn conv_mega_layouts_and_taps() {
        let act = Pwl::linear(1.);
        let mut m = ConvMegaLayer {
            in_norm_gamma: &[1.; 128],
            in_proj: test_projection(128, 384),
            conv_w: &[0.25; 128 * 3],
            k_last: Some(&[0.25; 128]),
            out_proj: test_projection(128, 128),
            post_op_norm_gamma: None,
            post_norm_gamma: &[1.; 128],
            ffn: test_ffn(&act),
            post_ffn_norm_gamma: None,
            eps: 1e-6,
            one_plane_in: false,
            one_plane_norm: false,
            next_proj: None,
            final_norm_gamma: None,
            fast_rsqrt: false,
        };
        for (one_in, one_norm) in [(false, false), (true, false), (false, true), (true, true)] {
            m.one_plane_in = one_in;
            m.one_plane_norm = one_norm;
            let (i, n) = (if one_in { 1 } else { 2 }, if one_norm { 1 } else { 2 });
            m.next_proj = Some((&[1.; 128], test_projection(128, 192)));
            check_planes(&conv_mega(&m).unwrap(), 512, 448, &[n, i, n, 2, n]);
            m.next_proj = None;
            for gamma in [Some(&[1.; 128][..]), None] {
                m.final_norm_gamma = gamma;
                check_planes(&conv_mega(&m).unwrap(), 512, 256, &[n, i, n, 2]);
            }
        }
        let separate = conv_mega(&m).unwrap();
        m.k_last = None;
        m.conv_w = &[0.25; 128 * 4];
        let packed = conv_mega(&m).unwrap();
        assert_eq!(packed.weight, separate.weight);
        assert_eq!(packed.rmap, separate.rmap);
        m.conv_w = &[0.; 128 * 2];
        assert!(conv_mega(&m).is_err());
    }

    #[test]
    fn gemma4_mega_selects_ple_planes_and_requires_an_output_norm() {
        let act = Pwl::linear(1.);
        let mut m = Gemma4MegaLayer {
            o_proj: test_projection(192, 128),
            post_attn_norm_gamma: &[1.; 128],
            pre_ffn_norm_gamma: &[1.; 128],
            ffn: test_ffn(&act),
            post_ffn_norm_gamma: &[1.; 128],
            ple_gate: test_projection(128, 64),
            gelu_ple: &act,
            ple_up: test_projection(64, 128),
            post_ple_norm_gamma: &[1.; 128],
            layer_scalar: 0.75,
            eps: 1e-6,
            one_plane_in: false,
            one_plane_norm: false,
            one_plane_ple: false,
            qkv_next: Some((&[1.; 128], test_projection(128, 192))),
            final_norm_gamma: None,
            fast_rsqrt: false,
        };
        check_planes(&gemma4_mega(&m).unwrap(), 384, 320, &[2, 2, 2, 2, 2, 2]);
        m.one_plane_in = true;
        m.one_plane_norm = true;
        check_planes(&gemma4_mega(&m).unwrap(), 384, 320, &[1, 1, 2, 2, 2, 1]);
        m.one_plane_in = false;
        m.one_plane_ple = true;
        m.qkv_next = None;
        assert!(gemma4_mega(&m).is_err());
        m.final_norm_gamma = Some(&[1.; 128]);
        check_planes(&gemma4_mega(&m).unwrap(), 384, 128, &[2, 1, 2, 1, 1]);
        m.layer_scalar = f32::NAN;
        assert!(gemma4_mega(&m).is_err());
    }

    #[test]
    fn prefill_ffn_one_and_two_plane_pass_validator() {
        let act = Pwl::linear(1.);
        let mut m = test_ffn(&act);
        m.device_split = false;
        m.one_plane_in = true;
        for (seq, two_plane) in [(4usize, false), (8, false), (4, true), (8, true)] {
            let g = prefill_ffn(&m, seq, two_plane).unwrap();
            assert_eq!(g.input.shape_encoded, [1, 1, seq, m.d]);
            assert_eq!(g.output.shape_encoded, [1, 1, seq, m.d]);
            let cmds = dxcc_command::decode(&g.rmap).unwrap();
            let regions =
                crate::m1a_check::Regions { weight: g.weight.len() as u64, input: g.input.size as u64, output: g.memory[3].size as u64 };
            assert_eq!(crate::m1a_check::check(&cmds, &regions), Vec::<String>::new());
        }
        assert!(prefill_ffn(&m, 65, true).is_err());
        assert!(prefill_ffn(&m, 129, false).is_err());
    }

    #[test]
    fn lfm_chain_matches_conv_mega_and_validates_multi_layer_chains() {
        let act = Pwl::linear(1.);
        let single_conv = ConvMegaLayer {
            in_norm_gamma: &[1.; 128],
            in_proj: test_projection(128, 384),
            conv_w: &[0.25; 128],
            k_last: None,
            out_proj: test_projection(128, 128),
            post_op_norm_gamma: None,
            post_norm_gamma: &[1.; 128],
            ffn: test_ffn(&act),
            post_ffn_norm_gamma: None,
            eps: 1e-5,
            one_plane_in: false,
            one_plane_norm: true,
            next_proj: Some((&[1.; 128], test_projection(128, 192))),
            final_norm_gamma: None,
            fast_rsqrt: false,
        };
        let ref_g = conv_mega(&single_conv).unwrap();
        let blk = ChainConvBlock {
            in_norm_gamma: &[1.; 128],
            in_proj: test_projection(128, 384),
            k_last: &[0.25; 128],
            out_proj: test_projection(128, 128),
            post_op_norm_gamma: None,
            post_norm_gamma: &[1.; 128],
            ffn: test_ffn(&act),
            post_ffn_norm_gamma: None,
            one_plane_in: false,
            one_plane_norm: true,
        };
        let chained_1 = lfm_chain(&LfmChain {
            d: 128,
            eps: 1e-5,
            leading_attn: None,
            convs: std::slice::from_ref(&blk),
            next_proj: Some(ChainNextProj { norm_gamma: &[1.; 128], proj: test_projection(128, 192), k: 256., one_plane_norm: true }),
            final_norm_gamma: None,
            fast_rsqrt: false,
        })
        .unwrap();
        assert_eq!(chained_1.rmap, ref_g.rmap);
        assert_eq!(chained_1.weight, ref_g.weight);

        let attn = ChainAttnPost {
            o_proj: test_projection(128, 128),
            post_op_norm_gamma: None,
            post_norm_gamma: &[1.; 128],
            ffn: test_ffn(&act),
            post_ffn_norm_gamma: None,
            one_plane_in: false,
            one_plane_norm: true,
        };
        let blk2 = ChainConvBlock {
            in_norm_gamma: &[1.; 128],
            in_proj: test_projection(128, 384),
            k_last: &[0.25; 128],
            out_proj: test_projection(128, 128),
            post_op_norm_gamma: None,
            post_norm_gamma: &[1.; 128],
            ffn: test_ffn(&act),
            post_ffn_norm_gamma: None,
            one_plane_in: true,
            one_plane_norm: false,
        };
        let convs_2 = [blk, blk2];
        // attn_post + 2 convs + next_qkv: input = Q(128) + h(128) + 2*s_past(256) = 512; output = next(192) + h(128) + 2*bx(256) = 576
        let g3 = lfm_chain(&LfmChain {
            d: 128,
            eps: 1e-5,
            leading_attn: Some(attn),
            convs: &convs_2,
            next_proj: Some(ChainNextProj { norm_gamma: &[1.; 128], proj: test_projection(128, 192), k: 256., one_plane_norm: true }),
            final_norm_gamma: None,
            fast_rsqrt: false,
        })
        .unwrap();
        // planes: attn(o=2, w13=1, w2=2) + c0(in=1, out=2, w13=1, w2=2) + c1(in=2, out=1, w13=2, w2=2) + next(1)
        check_planes(&g3, 512, 576, &[2, 1, 2, 1, 2, 1, 2, 2, 1, 2, 2, 1]);

        // attn_post + 1 conv + final_norm: input = 384, output = h_norm(128) + bx(128) = 256
        let attn2 = ChainAttnPost {
            o_proj: test_projection(128, 128),
            post_op_norm_gamma: None,
            post_norm_gamma: &[1.; 128],
            ffn: test_ffn(&act),
            post_ffn_norm_gamma: None,
            one_plane_in: false,
            one_plane_norm: true,
        };
        let g_fin = lfm_chain(&LfmChain {
            d: 128,
            eps: 1e-5,
            leading_attn: Some(attn2),
            convs: &convs_2[..1],
            next_proj: None,
            final_norm_gamma: Some(&[1.; 128]),
            fast_rsqrt: false,
        })
        .unwrap();
        check_planes(&g_fin, 384, 256, &[2, 1, 2, 1, 2, 1, 2]);
    }

    #[test]
    fn mega_split_validates_and_matches_planes() {
        let act = Pwl::linear(0.5);
        for one_down in [true, false] {
            let mut ffn = test_ffn(&act);
            ffn.one_plane_down = one_down;
            let (d, f) = (ffn.d, ffn.f);
            let m = MegaLayer {
                o_proj: Some(test_projection(d, d)),
                one_plane_in: true,
                one_plane_norm: true,
                post_op_norm_gamma: None,
                post_norm_gamma: &[1.; 128],
                ffn,
                post_ffn_norm_gamma: None,
                eps: 1e-5,
                qkv_next: Some((&[1.; 128], test_projection(d, 192))),
                final_norm_gamma: None,
                fast_rsqrt: false,
                fuse_add_rms: false,
            };
            let g_a = mega_until(&m, MegaStage::SplitA).unwrap();
            let g_b = mega_until(&m, MegaStage::SplitB).unwrap();
            check_planes(&g_a, 2 * d, f + d, &[1, 1]);
            check_planes(&g_b, f + d, 192 + d, &[if one_down { 1 } else { 2 }, 1]);
        }
    }

    #[test]
    fn rmsnorm_refuses_rows_whose_length_does_not_fit_its_field() {
        assert!(rmsnorm(&[1.0; MAX_SUM_WIDTH], 1e-6).is_ok());
        for width in [4096, 8192] {
            let error = rmsnorm(&vec![1.0; width], 1e-6).unwrap_err().to_string();
            assert!(error.contains("at most 4032 fit"), "{error}");
        }

        // The checker reads the field with its real width, so a graph from another source is refused too.
        let good = dxcc_command::decode(&rmsnorm(&[1.0; MAX_SUM_WIDTH], 1e-6).unwrap().rmap).unwrap();
        let regions = crate::m1a_check::Regions { weight: 1 << 20, input: 1 << 20, output: 1 << 20 };
        assert!(crate::m1a_check::check(&good, &regions).is_empty());
        let mut wide = good.clone();
        let sum = wide.iter_mut().find(|c| c.get(0) == 0x2020 && c.get(1) == 0x4080_2000).unwrap();
        sum.set(121, 4 << 24 | 256 << 12 | 256);
        sum.set(122, 256 << 16 | 1);
        sum.seal();
        assert!(crate::m1a_check::check(&wide, &regions).iter().any(|issue| issue.contains("reduction")));

        let mut wide = good.clone();
        let broadcast = wide.iter_mut().find(|c| c.get(75) != 0).unwrap();
        for (word, value) in [(116, 256), (85, 256 << 16), (75, 0x100_1000)] {
            broadcast.set(word, value);
        }
        broadcast.seal();
        assert!(!crate::m1a_check::check(&wide, &regions).is_empty());

        // The norms that quantize have the same limit.
        let wide = vec![1.0; 4096];
        let mut g = GraphBuilder::new(4096);
        let (x, q) = (g.output(), g.alloc_i8(4096).unwrap());
        g.input_scaled(4096, 1.0, x).unwrap();
        assert!(g.rmsnorm_quant(x, &wide, 1e-6, 1.0, q).unwrap_err().to_string().contains("at most 4032 fit"));
        assert!(g.add_rmsnorm_quant(x, false, x, x, &wide, 1e-6, 1.0, q).unwrap_err().to_string().contains("at most 4032 fit"));
    }

    #[test]
    fn fast_rsqrt_and_fuse_add_rms_are_explicit_opt_in() {
        let gamma = [1.; 128];
        let g_std = rmsnorm(&gamma, 1e-6).unwrap();
        let g_fast = rmsnorm_with_options(&gamma, 1e-6, true).unwrap();
        // 1-table rsqrt saves 2 SRAM commands per RMSNorm (4 vs 6).
        assert_eq!(g_std.commands, g_fast.commands + 2);
        let cmds = dxcc_command::decode(&g_fast.rmap).unwrap();
        let regions = crate::m1a_check::Regions {
            weight: g_fast.weight.len() as u64,
            input: g_fast.input.size as u64,
            output: g_fast.memory[3].size as u64,
        };
        assert_eq!(crate::m1a_check::check(&cmds, &regions), Vec::<String>::new());

        let act = Pwl::linear(0.5);
        let mut m = MegaLayer {
            o_proj: Some(test_projection(128, 128)),
            one_plane_in: true,
            one_plane_norm: true,
            post_op_norm_gamma: None,
            post_norm_gamma: &[1.; 128],
            ffn: test_ffn(&act),
            post_ffn_norm_gamma: None,
            eps: 1e-5,
            qkv_next: Some((&[1.; 128], test_projection(128, 192))),
            final_norm_gamma: None,
            fast_rsqrt: false,
            fuse_add_rms: false,
        };
        let g_unfused = mega(&m).unwrap();
        m.fuse_add_rms = true;
        let g_fused = mega(&m).unwrap();
        // Merging both residual adds into their following RMSNorm+quant eliminates 2 layers and the DRAM re-reads.
        assert_eq!(g_fused.layers + 2, g_unfused.layers);
        assert_ne!(g_fused.rmap, g_unfused.rmap);
        check_planes(&g_fused, 256, 320, &[1, 1, 2, 1]);
        m.fast_rsqrt = true;
        let g_both = mega(&m).unwrap();
        // Two RMSNorms in mega -> 4 fewer commands with fast_rsqrt.
        assert_eq!(g_fused.commands, g_both.commands + 4);
        check_planes(&g_both, 256, 320, &[1, 1, 2, 1]);
    }

    #[test]
    fn default_ffn2_and_sconv_preserve_main_emission_until_compact_ops() {
        // LFM3 W6 FFN dimensions (d=2048, f=7680, wbits=[6,6]):
        //   device_split=true:  107 cmds default -> 98 compact (-9 cmds)
        //   device_split=false:  97 cmds default -> 90 compact (-7 cmds)
        let (d, f) = (2048, 7680);
        let q13 = vec![1i8; 2 * f * d];
        let q2 = vec![1i8; d * f];
        let s13 = vec![0.01f32; 2 * f];
        let s2 = vec![0.01f32; d];
        let silu = Pwl::linear(1.0);
        let ffn_default = TwoPlaneFfn {
            d,
            f,
            k: 256.0,
            inv_x: 10.0,
            off_x: 0.0,
            q13: &q13,
            s13: &s13,
            b13: None,
            q2: &q2,
            s2: &s2,
            b2: None,
            down_k_split: 1,
            silu: &silu,
            device_split: true,
            one_plane_in: false,
            one_plane_down: false,
            wbits: [6, 6],
            compact_ops: false,
        };
        let g_def = two_plane_ffn(&ffn_default).unwrap();
        let cmds_def = dxcc_command::decode(&g_def.rmap).unwrap();
        assert_eq!(g_def.commands, 107);
        assert!(cmds_def.iter().any(|c| c.get(0) == CLS_ELEMENTWISE && c.get(13) == 0x6080));
        assert!(cmds_def.iter().all(|c| !(c.get(0) == CLS_ELEMENTWISE && c.get(13) == 0x8080)));
        for c in &cmds_def {
            if matches!(c.get(13), 0x6080 | 0xa080 | 0x60_6088 | 0x60_a088) {
                assert_eq!(c.get(17), 1.0f32.to_bits(), "default binary op must keep w17 == 1.0");
                assert_eq!(c.get(21), 1.0f32.to_bits(), "default binary op must keep w21 == 1.0");
            }
        }
        let g_cmp = two_plane_ffn(&TwoPlaneFfn { compact_ops: true, ..ffn_default }).unwrap();
        assert_eq!(g_cmp.commands, 98);
        let g_host_def = two_plane_ffn(&TwoPlaneFfn { device_split: false, ..ffn_default }).unwrap();
        let g_host_cmp = two_plane_ffn(&TwoPlaneFfn { device_split: false, compact_ops: true, ..ffn_default }).unwrap();
        assert_eq!(g_host_def.commands, 97);
        assert_eq!(g_host_cmp.commands, 90);

        // LFM3 W6 ShortConv (d=2048, taps=7 -> 68 cmds default, 66 compact; d=256, taps=7 -> 48 default, 46 compact).
        for (sd, want_def, want_cmp) in [(2048usize, 68usize, 66usize), (256, 48, 46)] {
            let (qi, qo, taps) = short_conv_parts(sd);
            let s_in = vec![0.01f32; 3 * sd];
            let s_out = vec![0.01f32; sd];
            let sc_default = TwoPlaneShortConv {
                d: sd,
                k: 256.0,
                inv_x: 10.0,
                q_in: &qi,
                s_in: &s_in,
                q_out: &qo,
                s_out: &s_out,
                taps: &taps,
                wbits: [6, 6],
                compact_ops: false,
            };
            let s_def = two_plane_short_conv(&sc_default).unwrap();
            let scmds_def = dxcc_command::decode(&s_def.rmap).unwrap();
            assert_eq!(s_def.commands, want_def, "sconv default d={sd}");
            assert!(scmds_def.iter().any(|c| c.get(0) == CLS_ELEMENTWISE && c.get(13) == 0x6080));
            assert!(scmds_def.iter().all(|c| !(c.get(0) == CLS_ELEMENTWISE && c.get(13) == 0x8080)));
            for c in &scmds_def {
                if matches!(c.get(13), 0x6080 | 0xa080 | 0x60_6088 | 0x60_a088) {
                    assert_eq!(c.get(17), 1.0f32.to_bits(), "default sconv binary op must keep w17 == 1.0");
                    assert_eq!(c.get(21), 1.0f32.to_bits(), "default sconv binary op must keep w21 == 1.0");
                }
            }
            let s_cmp = two_plane_short_conv(&TwoPlaneShortConv { compact_ops: true, ..sc_default }).unwrap();
            assert_eq!(s_cmp.commands, want_cmp, "sconv compact d={sd}");
        }
    }

    #[test]
    fn quantizer_commands_stay_within_one_chunk() {
        for ch in [QUANT_CHUNK + LANES, ELEMENTWISE_CHUNK] {
            let mut g = GraphBuilder::new(ch);
            let a = g.alloc_f32(ch).unwrap();
            let b = g.alloc_f32(ch).unwrap();
            let q = g.alloc_i8(ch).unwrap();
            let y = g.output();
            assert!(matches!(g.quant_act(a, &Pwl::linear(1.0), q, None), Err(TargetError::Unsupported { .. })), "quant_act ch={ch}");
            assert!(matches!(g.quant_binary(Binary::Add, a, b, 0.0, q), Err(TargetError::Unsupported { .. })), "quant_binary ch={ch}");
            assert!(matches!(g.dequant(q, 1.0, 0.0, y), Err(TargetError::Unsupported { .. })), "dequant ch={ch}");
        }
    }

    #[test]
    fn operands_must_be_written_tensors() {
        let mut g = GraphBuilder::new(64);
        let x = g.input_f32(64).unwrap();
        let a = g.alloc_f32(64).unwrap();
        let b = g.alloc_f32(64).unwrap();
        let q = g.alloc_i8(64).unwrap();
        let q_in = Tensor { input: true, ..q };
        let y = g.output();
        let gamma = [1.0; 64];
        let pwl = Pwl::linear(1.0);

        assert!(matches!(g.rmsnorm(x, &gamma, 1e-6, y), Err(TargetError::Invalid(_))));
        assert!(matches!(g.rmsnorm(a, &gamma, 1e-6, x), Err(TargetError::Invalid(_))));
        assert!(matches!(g.mul_const_vec(x, &gamma, y), Err(TargetError::Invalid(_))));
        assert!(matches!(g.mul_const_vec(a, &gamma, x), Err(TargetError::Invalid(_))));
        assert!(matches!(g.act_mul(x, &pwl, b, y), Err(TargetError::Invalid(_))));
        assert!(matches!(g.act_mul(a, &pwl, x, y), Err(TargetError::Invalid(_))));
        assert!(matches!(g.act_mul(a, &pwl, b, x), Err(TargetError::Invalid(_))));
        assert!(matches!(g.rmsnorm_quant(x, &gamma, 1e-6, 1.0, q), Err(TargetError::Invalid(_))));
        assert!(matches!(g.rmsnorm_quant(a, &gamma, 1e-6, 1.0, q_in), Err(TargetError::Invalid(_))));
        assert!(matches!(g.add_rmsnorm_quant(x, false, b, y, &gamma, 1e-6, 1.0, q), Err(TargetError::Invalid(_))));
        assert!(matches!(g.add_rmsnorm_quant(a, true, b, y, &gamma, 1e-6, 1.0, q), Err(TargetError::Invalid(_))));
        assert!(matches!(g.add_rmsnorm_quant(q, false, b, y, &gamma, 1e-6, 1.0, q), Err(TargetError::Invalid(_))));
        let wide = g.alloc_f32(128).unwrap();
        assert!(matches!(g.add_rmsnorm_quant(wide, false, b, y, &gamma, 1e-6, 1.0, q), Err(TargetError::Invalid(_))));
        assert!(matches!(g.add_rmsnorm_quant(a, false, x, y, &gamma, 1e-6, 1.0, q), Err(TargetError::Invalid(_))));
        assert!(matches!(g.add_rmsnorm_quant(a, false, b, x, &gamma, 1e-6, 1.0, q), Err(TargetError::Invalid(_))));
        assert!(matches!(g.add_rmsnorm_quant(a, false, b, y, &gamma, 1e-6, 1.0, q_in), Err(TargetError::Invalid(_))));
        assert!(g.cmds.is_empty());
    }

    #[test]
    fn linear_refuses_shapes_that_are_not_multiples_of_64() {
        for n in [32usize, 80] {
            let mut g = GraphBuilder::new(n);
            let x = g.alloc_i8(64).unwrap();
            let _t = g.alloc_f32(64).unwrap();
            g.input_flat(64, 1.0, 0.0, x).unwrap();
            let err = g.linear(x, 1, &vec![1; n * 64], &vec![1.0; n], &vec![0.0; n], g.output());
            assert!(matches!(err, Err(TargetError::Unsupported { .. })), "n={n} should be refused: {err:?}");
        }
    }
}
