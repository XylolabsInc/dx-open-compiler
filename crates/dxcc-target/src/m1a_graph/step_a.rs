// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Step-A decode graph builders for moving cheap host compute onto DX-M1:
//! - [`embed_row_graph`], [`embed_row_add_graph`], and [`encode_embed_row_2plane`]: NPU embedding
//!   lookup (with optional residual accumulation) from a 2-plane INT8 + per-row FP32 scale table
//!   rebound via `WEIGHT` (`Session::arena_call`);
//! - [`vision_splice_graph`]: bit-equal pure-DMA `[1, ch]` FP32 copy (`INPUT -> SRAM -> OUTPUT`,
//!   no FP24 ALU rounding) for splicing vision embeddings directly into the device arena;
//! - [`stage_copy_graph`] + [`stage_scale_graph`]: minimal `[1, ch]` FP32 copy or per-channel
//!   `WEIGHT`-rebindable scale (`mega_o_scales`) for staging `att_i` on NPU without host math;
//! - [`residual_add_graph`] / [`residual_add_scaled_graph`]: `[1, 2*D]` `[a | b] -> (a + b) * s`;
//! - [`add_rmsnorm_graph`] / [`residual_rmsnorm_graph`]: fused `[1, 2*D]` (`[h | delta]`) residual
//!   add + `WEIGHT`-rebindable RMSNorm returning `[1, 2*D]` (`[norm | h_new]`);
//! - [`rmsnorm_residual_graph`] / [`rmsnorm_residual_scaled_graph`]:
//!   `[1, 2*D]` `[h | proj] -> (h + rmsnorm(proj, gamma)) * scalar` with `WEIGHT` rebindable per layer;
//! - [`gemma4_ple_combine_graph`]: `[1, 2*P]` `[ple_ctx | ple_emb] -> (rmsnorm(ple_ctx / sqrt(D)) + ple_emb) / sqrt(2)`;
//! - [`norm_linear_graph`]: fused `[1, D]` RMSNorm + quantized linear projection (`l00_norm_qkv`);
//! - [`head_norm_graph`] / [`rmsnorm_absmax_graph`] / [`absmax_norm_graph`]: on-NPU `head_scale`
//!   and final RMSNorm + `head_in_s` + absmax normalization;
//! - [`argmax_f32`], [`head_argmax_graph`], [`head_argmax_graph_masked`],
//!   [`talker_head_argmax_graph`], [`argmax_reduce_graph`], and [`argmax_reduce_values_graph`]:
//!   exact lower-index-tie-breaking FP24 argmax inside LM head shards (with optional tail-row
//!   padding mask or Talker repetition penalty/suppression) and cross-shard NPU reduction.
//!
//! All emitted commands are single-PE (`w205 = NONE4`), use single-channel PE0 `0xD001` SRAM
//! copies where needed, close every layer with a store (`w125 = 2`), and pass `m1a_check::check`,
//! `m1a_check::unverified`, and `dxcc-sim`.

use super::{Binary, DMA_SECOND, ELEMENTWISE_CHUNK, GraphBuilder, MAX_SUM_WIDTH, Projection, Pwl, Tensor, rsqrt};
use crate::m1a::{self, CLS_STORE, CLS_STORE_INPUT, DMA_INT8_IN, LANES, NO_EVENT, NONE4, sram, store, units, unsupported};
use crate::{LinearData, LinearSpec, NpuGraph, TargetError};
use dxcc_command::Command;

/// Plane ratio for 2-plane INT8 embedding rows (`row ≈ scale * (q_hi + q_lo / 256)`).
pub const EMBED_PLANE_K: f32 = 256.0;
/// Output channels of [`argmax_f32`] / [`head_argmax_graph`] / [`argmax_reduce_graph`] (`64` FP32 = `256` bytes).
pub const ARGMAX_OUTPUT_CHANNELS: usize = LANES;
/// Lane holding the shard or global maximum value in the `[1, 64]` argmax output.
pub const ARGMAX_VAL_LANE: usize = 0;
/// Lane holding the winning shard local index (or winning shard id in [`argmax_reduce_graph`]).
pub const ARGMAX_IDX_LANE: usize = 16;
/// Lane holding the gathered winning shard's local index in [`argmax_reduce_graph`].
pub const ARGMAX_LOCAL_IDX_LANE: usize = 32;
/// Sentinel written to masked padding rows / inactive shard slots so they never win argmax.
pub const ARGMAX_PAD_SENTINEL: f32 = -1.0e20;
/// Additive logit bias used by [`talker_head_argmax_graph`] to suppress control/EOS tokens
/// without producing `-inf` or FP24 overflow during pairwise comparisons.
pub const TALKER_SUPPRESS_BIAS: f32 = -1.0e9;

/// Encoded byte stride of one 2-plane INT8 + per-row FP32 scale embedding row (`2 * d + 64` bytes).
/// Always 64-byte aligned whenever `d` is a multiple of 64.
pub fn embed_row_bytes(d: usize) -> usize {
    2 * d + m1a::UNIT
}

/// Encode one `[d]` FP32 embedding row into `2 * d + 64` bytes for [`embed_row_graph`]:
/// `[q_hi (d B) | q_lo (d B) | scale (4 B) | zero pad (60 B)]`.
pub fn encode_embed_row_2plane(row: &[f32]) -> Result<Vec<u8>, TargetError> {
    let d = row.len();
    if !(LANES..=MAX_SUM_WIDTH).contains(&d) || !d.is_multiple_of(LANES) {
        return unsupported(format!("embed row width d={d} (expected 64-aligned in {LANES}..={MAX_SUM_WIDTH})"));
    }
    if row.iter().any(|v| !v.is_finite()) {
        return Err(TargetError::Invalid("embedding row contains non-finite values".into()));
    }
    let mut out = vec![0u8; embed_row_bytes(d)];
    let max_abs = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    if max_abs == 0.0 {
        return Ok(out);
    }
    let scale = (f64::from(max_abs) / 127.0) as f32;
    if !scale.is_finite() || scale <= 0.0 {
        return Err(TargetError::Invalid("embedding row scale underflowed".into()));
    }
    let inv_scale = 1.0 / f64::from(scale);
    let k = f64::from(EMBED_PLANE_K);
    for (i, &v) in row.iter().enumerate() {
        let xs = f64::from(v) * inv_scale;
        let qh = xs.round().clamp(-127.0, 127.0) as i8;
        let ql = (k * (xs - f64::from(qh))).round().clamp(-128.0, 127.0) as i8;
        out[i] = qh as u8;
        out[d + i] = ql as u8;
    }
    out[2 * d..2 * d + 4].copy_from_slice(&scale.to_le_bytes());
    Ok(out)
}

/// Build an NPU embedding-row graph (`embed.dxnn`) whose `WEIGHT` region holds one encoded row of
/// [`embed_row_bytes`]`(d)` bytes (`[q_hi | q_lo | scale]`). At runtime, `Session::arena_call`
/// rebinds `WEIGHT` to `embed_table_base + token_id * embed_row_bytes(d)` with `SKIP_IN`.
///
/// The graph declares a dummy `[1, 64]` FP32 `INPUT` (256 B, unread) and writes `[1, d]` FP32 to
/// `OUTPUT[0]`.
pub fn embed_row_graph(d: usize) -> Result<NpuGraph, TargetError> {
    if !(LANES..=MAX_SUM_WIDTH).contains(&d) || !d.is_multiple_of(LANES) {
        return unsupported(format!("embed graph width d={d} (expected 64-aligned in {LANES}..={MAX_SUM_WIDTH})"));
    }
    let q = units(d);
    let u = units(4 * d);
    let mut g = GraphBuilder::new(d);
    g.set_total_input(LANES)?;
    // Reserve exactly one encoded row (zero row) so WEIGHT.size == embed_row_bytes(d).
    g.weight = vec![0u8; embed_row_bytes(d)];

    let hi_i8 = g.alloc_i8(d)?;
    let lo_i8 = g.alloc_i8(d)?;
    let sc = g.alloc_f32(LANES)?;
    let hi_f32 = g.alloc_f32(d)?;
    let lo_f32 = g.alloc_f32(d)?;
    let sum_f32 = g.alloc_f32(d)?;

    // Layer 0: fetch q_hi (q units) from WEIGHT[0..q] -> scratch INT8 hi_i8.
    emit_weight_to_output(&mut g, 0, q, d, hi_i8.at, true);
    // Layer 1: fetch q_lo (q units) from WEIGHT[q..2*q] -> scratch INT8 lo_i8.
    emit_weight_to_output(&mut g, q, q, d, lo_i8.at, true);
    // Layer 2: fetch per-row scale (1 unit) from WEIGHT[2*q..2*q+1] -> scratch FP32 sc[0].
    emit_weight_to_output(&mut g, 2 * q, 1, LANES, sc.at, false);

    // Layers 3..5: dequantize both INT8 planes and add hi + lo / 256.
    g.dequant(hi_i8, 1.0, 0.0, hi_f32)?;
    g.free(hi_i8)?;
    g.dequant(lo_i8, 1.0 / EMBED_PLANE_K, 0.0, lo_f32)?;
    g.free(lo_i8)?;
    g.binary(Binary::Add, hi_f32, lo_f32, sum_f32)?;
    g.free(hi_f32)?;
    g.free(lo_f32)?;

    // Layer 6: broadcast multiply sum_f32[0..d] * sc[0] -> OUTPUT[0].
    let layer = g.next_layer();
    emit_prefetch_output_1pe(&mut g, layer, Some((sum_f32.at, u, 1)), Some((sc.at, 1, 2)));
    let mut mul = GraphBuilder::sram_op(0x8080, u, 1, 2, 6);
    mul.set(75, (1 << 24) | (u << 16) | d as u32);
    g.push(mul, layer);
    let out_at = g.output().at;
    emit_store_1pe(&mut g, layer, CLS_STORE, d, u, out_at, 6);

    g.free(sum_f32)?;
    g.free(sc)?;
    g.finish()
}

/// Build an NPU embedding-row + residual-accumulate graph (`embed_acc.dxnn`) whose `WEIGHT`
/// region holds one encoded row of [`embed_row_bytes`]`(d)` bytes (`[q_hi | q_lo | scale]`),
/// matching [`embed_row_graph`].
///
/// Reads `[1, d]` FP32 `acc_in` from `INPUT[0]` and writes `[1, 2 * d]` FP32 to `OUTPUT[0]`:
/// - `OUTPUT[0..d]` = `acc_in + row` (accumulated sum for multi-codebook / trailing embed adds)
/// - `OUTPUT[d..2 * d]` = `row` (decoded embedding row for the current step)
pub fn embed_row_add_graph(d: usize) -> Result<NpuGraph, TargetError> {
    if !(LANES..=MAX_SUM_WIDTH).contains(&d) || !d.is_multiple_of(LANES) {
        return unsupported(format!("embed_add graph width d={d} (expected 64-aligned in {LANES}..={MAX_SUM_WIDTH})"));
    }
    let q = units(d);
    let u = units(4 * d);
    let mut g = GraphBuilder::new(2 * d);
    g.set_total_input(d)?;
    // Reserve exactly one encoded row (zero row) so WEIGHT.size == embed_row_bytes(d).
    g.weight = vec![0u8; embed_row_bytes(d)];

    let hi_i8 = g.alloc_i8(d)?;
    let lo_i8 = g.alloc_i8(d)?;
    let sc = g.alloc_f32(LANES)?;
    let hi_f32 = g.alloc_f32(d)?;
    let lo_f32 = g.alloc_f32(d)?;
    let sum_f32 = g.alloc_f32(d)?;

    // Layer 0: fetch q_hi (q units) from WEIGHT[0..q] -> scratch INT8 hi_i8.
    emit_weight_to_output(&mut g, 0, q, d, hi_i8.at, true);
    // Layer 1: fetch q_lo (q units) from WEIGHT[q..2*q] -> scratch INT8 lo_i8.
    emit_weight_to_output(&mut g, q, q, d, lo_i8.at, true);
    // Layer 2: fetch per-row scale (1 unit) from WEIGHT[2*q..2*q+1] -> scratch FP32 sc[0].
    emit_weight_to_output(&mut g, 2 * q, 1, LANES, sc.at, false);

    // Layers 3..5: dequantize both INT8 planes and add hi + lo / 256.
    g.dequant(hi_i8, 1.0, 0.0, hi_f32)?;
    g.free(hi_i8)?;
    g.dequant(lo_i8, 1.0 / EMBED_PLANE_K, 0.0, lo_f32)?;
    g.free(lo_i8)?;
    g.binary(Binary::Add, hi_f32, lo_f32, sum_f32)?;
    g.free(hi_f32)?;
    g.free(lo_f32)?;

    let out = g.output();
    let acc_out = out.slice(0, d);
    let row_out = out.slice(d, d);

    // Layer 6: broadcast multiply sum_f32[0..d] * sc[0] -> OUTPUT[d..2*d] (row).
    let layer = g.next_layer();
    emit_prefetch_output_1pe(&mut g, layer, Some((sum_f32.at, u, 1)), Some((sc.at, 1, 2)));
    let mut mul = GraphBuilder::sram_op(0x8080, u, 1, 2, 6);
    mul.set(75, (1 << 24) | (u << 16) | d as u32);
    g.push(mul, layer);
    emit_store_1pe(&mut g, layer, CLS_STORE, d, u, row_out.at, 6);

    g.free(sum_f32)?;
    g.free(sc)?;

    // Layer 7: acc_out = INPUT[0..d] + row_out -> OUTPUT[0..d].
    g.input_add_slice(0, row_out, acc_out)?;
    g.finish()
}

/// Minimal `[1, ch]` FP32 pass-through copy (`INPUT[0] -> OUTPUT[0]`, `output_arena == 4 * ch`).
/// Used to stage `att_0` directly in front of device-resident `h0` in the session arena.
pub fn stage_copy_graph(ch: usize) -> Result<NpuGraph, TargetError> {
    if !(LANES..=ELEMENTWISE_CHUNK).contains(&ch) || !ch.is_multiple_of(LANES) {
        return unsupported(format!("stage copy width ch={ch} (expected 64-aligned in {LANES}..={ELEMENTWISE_CHUNK})"));
    }
    let mut g = GraphBuilder::new(ch);
    let out = g.output();
    g.input_scaled(ch, 1.0, out)?;
    // The copy reads no weights, but the runtime's loader refuses an empty WEIGHT section.
    g.weight = vec![0u8; 64];
    g.finish()
}

/// Minimal `[1, ch]` FP32 per-channel scale (`out[i] = x[i] * scale[i]`, `output_arena == 4 * ch`,
/// `WEIGHT == 4 * ch` bytes). Used to apply `mega_o_scales` on NPU across attention layers by
/// rebinding `WEIGHT` to each layer's `4 * ch` row in `mega_o_scales_table.bin`.
pub fn stage_scale_graph(scale: &[f32]) -> Result<NpuGraph, TargetError> {
    let ch = scale.len();
    if !(LANES..=ELEMENTWISE_CHUNK).contains(&ch) || !ch.is_multiple_of(LANES) {
        return unsupported(format!("stage scale width ch={ch} (expected 64-aligned in {LANES}..={ELEMENTWISE_CHUNK})"));
    }
    if scale.iter().any(|v| !v.is_finite()) {
        return Err(TargetError::Invalid("stage_scale requires finite scale values".into()));
    }
    let mut g = GraphBuilder::new(ch);
    let x = g.input_f32(ch)?;
    let out = g.output();
    g.mul_const(x, scale, out)?;
    g.finish()
}

/// Fused `[1, 2 * D]` residual add + RMSNorm (`[h | delta] -> [rmsnorm(h + delta, gamma, eps) | h + delta]`).
/// `WEIGHT` holds only `gamma` (`4 * D` bytes, 64-byte aligned), so one compiled graph runs every
/// post-op, post-FFN, and final norm in a non-mega decoder by rebinding `WEIGHT` to `rmsnorm_table.bin`.
pub fn add_rmsnorm_graph(gamma: &[f32], eps: f32, fast_rsqrt: bool) -> Result<NpuGraph, TargetError> {
    let d = gamma.len();
    if !(LANES..=MAX_SUM_WIDTH).contains(&d) || !d.is_multiple_of(LANES) {
        return unsupported(format!("add_rmsnorm width d={d} (expected 64-aligned in {LANES}..={MAX_SUM_WIDTH})"));
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(TargetError::Invalid("add_rmsnorm epsilon must be finite and positive".into()));
    }
    if gamma.iter().any(|v| !v.is_finite()) {
        return Err(TargetError::Invalid("add_rmsnorm requires finite gamma values".into()));
    }
    let mut g = GraphBuilder::new(2 * d);
    g.set_fast_rsqrt(fast_rsqrt);
    g.set_total_input(2 * d)?;
    let out = g.output();
    let norm_out = out.slice(0, d);
    let h_out = out.slice(d, d);
    g.input_copy_slice(units(4 * d), d, 1.0, h_out)?;
    g.input_add_slice(0, h_out, h_out)?;
    g.rmsnorm(h_out, gamma, eps, norm_out)?;
    g.finish()
}

/// Pure-DMA `[1, ch]` FP32 copy (`INPUT[0] -> SRAM[0] -> OUTPUT[0]`, `output_arena == 4 * ch`).
/// Never passes data through the FP24 ALU, preserving all 32 IEEE-754 bits identically for
/// bit-equal multimodal vision-embedding splice into the device arena.
pub fn vision_splice_graph(ch: usize) -> Result<NpuGraph, TargetError> {
    if !(LANES..=ELEMENTWISE_CHUNK).contains(&ch) || !ch.is_multiple_of(LANES) {
        return unsupported(format!("vision splice width ch={ch} (expected 64-aligned in {LANES}..={ELEMENTWISE_CHUNK})"));
    }
    let mut g = GraphBuilder::new(ch);
    let input = g.input_f32(ch)?;
    g.weight = vec![0u8; 64];
    g.copy_f32(input, g.output())?;
    g.finish()
}

/// Version 1 resident move. Rebind WEIGHT to the source and place the unused 256-byte INPUT
/// immediately before the destination. OUTPUT contains exactly one row with no scratch.
pub fn resident_move_graph(words: usize) -> Result<NpuGraph, TargetError> {
    if words <= ELEMENTWISE_CHUNK {
        return resident_block_transpose_graph(1, 1, words);
    }
    if words > 16 * ELEMENTWISE_CHUNK || !words.is_multiple_of(LANES) {
        return unsupported("oversized or unaligned resident move");
    }
    let mut g = GraphBuilder::new(words);
    g.set_total_input(LANES)?;
    g.weight = vec![0; words * 4];
    for at in (0..words).step_by(ELEMENTWISE_CHUNK) {
        let n = ELEMENTWISE_CHUNK.min(words - at);
        emit_weight_to_output(&mut g, units(at * 4), units(n * 4), n, units(at * 4), false);
    }
    g.finish()
}

/// Resident move of whole blocks from [rows, columns, block_words] to
/// [columns, rows, block_words]. WEIGHT and OUTPUT contain only the matrix.
/// Each block uses the same single-PE DMA as a contiguous resident move.
pub fn resident_block_transpose_graph(rows: usize, columns: usize, block_words: usize) -> Result<NpuGraph, TargetError> {
    let words = rows
        .checked_mul(columns)
        .and_then(|blocks| blocks.checked_mul(block_words))
        .filter(|&words| (LANES..=ELEMENTWISE_CHUNK).contains(&words))
        .ok_or_else(|| TargetError::Invalid("resident move exceeds the supported FP32 extent".into()))?;
    if !block_words.is_multiple_of(LANES) {
        return Err(TargetError::Invalid("resident move needs whole 64-word blocks".into()));
    }
    let mut g = GraphBuilder::new(words);
    g.set_total_input(LANES)?;
    g.weight = vec![0; words * 4];
    let block_units = units(block_words * 4);
    for row in 0..rows {
        for column in 0..columns {
            let source = (row * columns + column) as u32 * block_units;
            let destination = (column * rows + row) as u32 * block_units;
            emit_weight_to_output(&mut g, source, block_units, block_words, destination, false);
        }
    }
    g.finish()
}

/// Encoded byte stride of one `(gamma, scalar)` row for [`rmsnorm_residual_scaled_graph`]:
/// `[gamma (4 * d B) | scalar (4 B) | zero pad (60 B)]`.
pub fn norm_scalar_row_bytes(d: usize) -> usize {
    4 * d + m1a::UNIT
}

/// Encode one `(gamma, scalar)` row for [`rmsnorm_residual_scaled_graph`] `WEIGHT` rebinding.
pub fn encode_norm_scalar_row(gamma: &[f32], scalar: f32) -> Result<Vec<u8>, TargetError> {
    let d = gamma.len();
    if !(LANES..=MAX_SUM_WIDTH).contains(&d) || !d.is_multiple_of(LANES) {
        return unsupported(format!("norm_scalar row width d={d} (expected 64-aligned in {LANES}..={MAX_SUM_WIDTH})"));
    }
    if !scalar.is_finite() || gamma.iter().any(|v| !v.is_finite()) {
        return Err(TargetError::Invalid("norm_scalar row contains non-finite values".into()));
    }
    let mut out = vec![0u8; norm_scalar_row_bytes(d)];
    for (dst, &v) in out[..4 * d].as_chunks_mut::<4>().0.iter_mut().zip(gamma) {
        dst.copy_from_slice(&v.to_le_bytes());
    }
    out[4 * d..4 * d + 4].copy_from_slice(&scalar.to_le_bytes());
    Ok(out)
}

/// Residual addition `[1, 2*d]` FP32 `[a | b]` -> `[1, d]` FP32 `a + b`.
/// Also used for DeepStack residual injection (`[h | ds] -> h + ds`).
pub fn residual_add_graph(d: usize) -> Result<NpuGraph, TargetError> {
    residual_add_scaled_graph(d, 1.0)
}

/// Scaled residual addition `[1, 2*d]` FP32 `[a | b]` -> `[1, d]` FP32 `(a + b) * scale`.
pub fn residual_add_scaled_graph(d: usize, scale: f32) -> Result<NpuGraph, TargetError> {
    if !(LANES..=ELEMENTWISE_CHUNK / 2).contains(&d) || !d.is_multiple_of(LANES) {
        return unsupported(format!("residual_add width d={d} (expected 64-aligned in {LANES}..={})", ELEMENTWISE_CHUNK / 2));
    }
    if !scale.is_finite() {
        return Err(TargetError::Invalid("residual_add requires finite scale".into()));
    }
    let mut g = GraphBuilder::new(d);
    g.set_total_input(2 * d)?;
    let b = g.alloc_f32(d)?;
    g.input_copy_slice(units(4 * d), d, scale, b)?;
    let out = g.output();
    if scale == 1.0 {
        g.input_add_slice(0, b, out)?;
    } else {
        let a = g.alloc_f32(d)?;
        g.input_copy_slice(0, d, scale, a)?;
        g.binary(Binary::Add, a, b, out)?;
        g.free(a)?;
    }
    g.free(b)?;
    g.weight = vec![0u8; 64];
    g.finish()
}

/// Fused residual add + RMSNorm: `[1, 2*d]` FP32 `[h | proj]` -> `[1, 2*d]` FP32
/// `[rmsnorm(h + proj, gamma, eps) | h + proj]`.
///
/// Its `WEIGHT` section is exactly `gamma` (`4 * d` bytes), so one compiled graph can serve
/// every layer by rebinding `WEIGHT` via `Session::arena_call`.
pub fn residual_rmsnorm_graph(gamma: &[f32], eps: f32, fast_rsqrt: bool) -> Result<NpuGraph, TargetError> {
    let d = gamma.len();
    if !(LANES..=MAX_SUM_WIDTH).contains(&d) || !d.is_multiple_of(LANES) {
        return unsupported(format!("residual_rmsnorm width d={d} (expected 64-aligned in {LANES}..={MAX_SUM_WIDTH})"));
    }
    if !eps.is_finite() || eps <= 0.0 || gamma.iter().any(|v| !v.is_finite()) {
        return Err(TargetError::Invalid("residual_rmsnorm requires finite positive eps and finite gamma".into()));
    }
    let mut g = GraphBuilder::new(2 * d);
    g.set_fast_rsqrt(fast_rsqrt);
    g.set_total_input(2 * d)?;
    let out_norm = g.output().slice(0, d);
    let out_sum = g.output().slice(d, d);
    let proj = g.alloc_f32(d)?;
    g.input_copy_slice(units(4 * d), d, 1.0, proj)?;
    g.input_add_slice(0, proj, out_sum)?;
    g.free(proj)?;
    g.rmsnorm(out_sum, gamma, eps, out_norm)?;
    g.finish()
}

/// Fused post-projection RMSNorm + residual add: `[1, 2*d]` FP32 `[h | proj]` -> `[1, d]` FP32
/// `h + rmsnorm(proj, gamma, eps)`.
///
/// Its `WEIGHT` section is exactly `gamma` (`4 * d` bytes), rebindable per layer via `arena_call`.
pub fn rmsnorm_residual_graph(gamma: &[f32], eps: f32, fast_rsqrt: bool) -> Result<NpuGraph, TargetError> {
    let d = gamma.len();
    if !(LANES..=MAX_SUM_WIDTH).contains(&d) || !d.is_multiple_of(LANES) {
        return unsupported(format!("rmsnorm_residual width d={d} (expected 64-aligned in {LANES}..={MAX_SUM_WIDTH})"));
    }
    if !eps.is_finite() || eps <= 0.0 || gamma.iter().any(|v| !v.is_finite()) {
        return Err(TargetError::Invalid("rmsnorm_residual requires finite positive eps and finite gamma".into()));
    }
    let mut g = GraphBuilder::new(d);
    g.set_fast_rsqrt(fast_rsqrt);
    g.set_total_input(2 * d)?;
    let proj = g.alloc_f32(d)?;
    g.input_copy_slice(units(4 * d), d, 1.0, proj)?;
    g.rmsnorm(proj, gamma, eps, proj)?;
    let out = g.output();
    g.input_add_slice(0, proj, out)?;
    g.free(proj)?;
    g.finish()
}

/// Fused post-projection RMSNorm + residual add + layer scalar (Gemma 4 `post_ple`):
/// `[1, 2*d]` FP32 `[h | proj]` -> `[1, d]` FP32 `(h + rmsnorm(proj, gamma, eps)) * scalar`.
///
/// Its `WEIGHT` section is `[gamma (4*d B) | scalar (4 B) | 60 B zero]` ([`norm_scalar_row_bytes`]),
/// rebindable per layer via `Session::arena_call`.
pub fn rmsnorm_residual_scaled_graph(gamma: &[f32], eps: f32, scalar: f32, fast_rsqrt: bool) -> Result<NpuGraph, TargetError> {
    let d = gamma.len();
    if !(LANES..=MAX_SUM_WIDTH).contains(&d) || !d.is_multiple_of(LANES) {
        return unsupported(format!("rmsnorm_residual_scaled width d={d} (expected 64-aligned in {LANES}..={MAX_SUM_WIDTH})"));
    }
    if !eps.is_finite() || eps <= 0.0 || !scalar.is_finite() || gamma.iter().any(|v| !v.is_finite()) {
        return Err(TargetError::Invalid("rmsnorm_residual_scaled requires finite positive eps, finite gamma, and finite scalar".into()));
    }
    let u = units(4 * d);
    let mut g = GraphBuilder::new(d);
    g.set_fast_rsqrt(fast_rsqrt);
    g.set_total_input(2 * d)?;
    let proj = g.alloc_f32(d)?;
    let sum = g.alloc_f32(d)?;
    let sc = g.alloc_f32(LANES)?;
    g.input_copy_slice(units(4 * d), d, 1.0, proj)?;
    // rmsnorm appends `gamma` at WEIGHT[0..u).
    g.rmsnorm(proj, gamma, eps, proj)?;
    debug_assert_eq!(g.weight.len(), 4 * d);
    // Append `[scalar (4 B) | 60 B pad]` at WEIGHT[u..u+1).
    let mut pad = [0u8; m1a::UNIT];
    pad[..4].copy_from_slice(&scalar.to_le_bytes());
    g.weight.extend_from_slice(&pad);

    g.input_add_slice(0, proj, sum)?;
    g.free(proj)?;

    emit_weight_to_output(&mut g, u, 1, LANES, sc.at, false);

    let layer = g.next_layer();
    emit_prefetch_output_1pe(&mut g, layer, Some((sum.at, u, 1)), Some((sc.at, 1, 2)));
    let mut mul = GraphBuilder::sram_op(0x8080, u, 1, 2, 6);
    mul.set(75, (1 << 24) | (u << 16) | d as u32);
    g.push(mul, layer);
    let out_at = g.output().at;
    emit_store_1pe(&mut g, layer, CLS_STORE, d, u, out_at, 6);

    g.free(sum)?;
    g.free(sc)?;
    g.finish()
}

/// Gemma 4 per-layer embedding combine: `[1, 2*p]` FP32 `[ple_ctx_l | ple_emb_l]` -> `[1, p]` FP32
/// `(rmsnorm(ple_ctx_l * (1 / sqrt(d)), ple_norm, eps) + ple_emb_l) * FRAC_1_SQRT_2`.
///
/// `ple_emb_l` carries the already-`ple_embed_scale`-multiplied PLE lookup row from
/// [`embed_row_graph`]`(p)` (or zeros when omitted).
pub fn gemma4_ple_combine_graph(d: usize, ple_norm: &[f32], eps: f32, fast_rsqrt: bool) -> Result<NpuGraph, TargetError> {
    let p = ple_norm.len();
    if d == 0 || !(LANES..=MAX_SUM_WIDTH).contains(&p) || !p.is_multiple_of(LANES) {
        return unsupported(format!("gemma4_ple_combine d={d}, p={p} (expected d>0 and 64-aligned p in {LANES}..={MAX_SUM_WIDTH})"));
    }
    if !eps.is_finite() || eps <= 0.0 || ple_norm.iter().any(|v| !v.is_finite()) {
        return Err(TargetError::Invalid("gemma4_ple_combine requires finite positive eps and finite ple_norm".into()));
    }
    let mut g = GraphBuilder::new(p);
    g.set_fast_rsqrt(fast_rsqrt);
    g.set_total_input(2 * p)?;
    let ctx = g.alloc_f32(p)?;
    let emb = g.alloc_f32(p)?;
    let pscale = 1.0 / (d as f32).sqrt();
    g.input_copy_slice(0, p, pscale, ctx)?;
    g.rmsnorm(ctx, ple_norm, eps, ctx)?;
    g.input_copy_slice(units(4 * p), p, 1.0, emb)?;
    let s = std::f32::consts::FRAC_1_SQRT_2;
    let out = g.output();
    g.binary_scaled(Binary::Add, emb, s, ctx, s, out)?;
    g.free(emb)?;
    g.free(ctx)?;
    g.finish()
}

/// Normalize `y` in `OUTPUT` by its maximum absolute value on-device:
/// `out[i] = y[i] / sqrt(max_j(|y[j]|)^2 + 2^-28)`.
///
/// The `2^-28` floor sits strictly inside the 3-table `rsqrt` domain `[2^-30, 2^60]` so all-zero
/// inputs map cleanly to exact zeros while non-zero inputs match `y / max|y|` within FP24 rsqrt
/// accuracy (`~3.4e-4`).
fn emit_absmax_normalize(g: &mut GraphBuilder, y: Tensor, out: Tensor) -> Result<(), TargetError> {
    let peak = abs_peak(g, y)?;
    apply_inverse_peak(g, y, peak, out);
    g.free(peak)
}

fn abs_peak(g: &mut GraphBuilder, y: Tensor) -> Result<Tensor, TargetError> {
    let d = y.ch;
    let abs_y = g.alloc_f32(d)?;
    g.act(y, &abs_pwl(), abs_y)?;
    let max_out = g.alloc_f32(ARGMAX_OUTPUT_CHANNELS)?;
    argmax_f32(g, abs_y, max_out)?;
    g.free(abs_y)?;
    Ok(max_out)
}

fn apply_inverse_peak(g: &mut GraphBuilder, y: Tensor, max_out: Tensor, out: Tensor) {
    let d = y.ch;
    let u = units(4 * d);
    // Single-PE SRAM layer: bank 1 holds y, bank 5 holds max_out[0..16], rsqrt uses banks 0/2/6.
    let layer = g.next_layer();
    emit_prefetch_output_1pe(g, layer, Some((y.at, u, 1)), Some((max_out.at, 1, 5)));
    g.push(GraphBuilder::sram_op(0xa0, 1, 5, NO_EVENT, 0), layer);
    let mut add_eps = GraphBuilder::sram_op(0x80, 1, 0, NO_EVENT, 2);
    add_eps.set_f32(17, 1.0);
    // 2^-28 (exact FP24, strictly inside 3-table rsqrt range [2^-30, 2^60]).
    add_eps.set_f32(18, f32::from_bits(0x3180_0000));
    g.push(add_eps, layer);
    super::rsqrt::emit(g, layer);
    let mut broadcast = GraphBuilder::sram_op(0x8080, u, 1, 0, 6);
    broadcast.set(75, (1 << 24) | (u << 16) | d as u32);
    g.push(broadcast, layer);
    emit_store_1pe(g, layer, CLS_STORE, d, u, out.at, 6);
}

/// Gumbel-max on one live vocabulary shard. The head divides all scores by
/// the same positive norm. Divide the temperature-scaled noise by that norm
/// too, so cross-shard comparisons retain the checkpoint logit units.
/// Input = [pre-absmax row, normalized logits, independent Gumbel variates].
/// Output is the same 64-lane pair as head_argmax_graph.
pub fn sample_shard_graph(width: usize, rows: usize, temperature: f32) -> Result<NpuGraph, TargetError> {
    if !(LANES..=MAX_SUM_WIDTH).contains(&width)
        || !width.is_multiple_of(LANES)
        || !(LANES..=ELEMENTWISE_CHUNK).contains(&rows)
        || !rows.is_multiple_of(LANES)
        || !temperature.is_finite()
        || temperature <= 0.0
    {
        return unsupported("sampling needs aligned hidden and live shard widths and positive finite temperature");
    }
    let mut g = GraphBuilder::new(ARGMAX_OUTPUT_CHANNELS);
    g.set_total_input(width + 2 * rows)?;
    let y = g.alloc_f32(width)?;
    g.input_copy_slice(0, width, 1.0, y)?;
    let peak = abs_peak(&mut g, y)?;
    g.free(y)?;
    let scores = g.alloc_f32(rows)?;
    // The repeated scalar operand is limited to 255 units in a command.
    for start in (0..rows).step_by(2048) {
        let len = (rows - start).min(2048);
        let chunk = scores.slice(start, len);
        g.input_copy_slice(units(4 * (width + rows + start)), len, temperature, chunk)?;
        apply_inverse_peak(&mut g, chunk, peak, chunk);
        g.input_add_slice(units(4 * (width + start)), chunk, chunk)?;
    }
    g.free(peak)?;
    let out = g.output();
    argmax_f32(&mut g, scores, out)?;
    g.finish()
}

/// On-device `in_scale` multiply + `absmax` normalization for LM head input preparation when
/// `final_norm` already ran inside an earlier mega/chain graph:
/// `[1, d]` FP32 `x` -> `y = x * in_scale; out = y / sqrt(max|y|^2 + 2^-28)`.
pub fn absmax_norm_graph(in_scale: &[f32]) -> Result<NpuGraph, TargetError> {
    let d = in_scale.len();
    if !(LANES..=MAX_SUM_WIDTH).contains(&d) || !d.is_multiple_of(LANES) {
        return unsupported(format!("absmax_norm width d={d} (expected 64-aligned in {LANES}..={MAX_SUM_WIDTH})"));
    }
    if in_scale.iter().any(|v| !v.is_finite()) {
        return Err(TargetError::Invalid("absmax_norm requires finite in_scale".into()));
    }
    let mut g = GraphBuilder::new(d);
    let y = g.alloc_f32(d)?;
    g.input_scaled(d, 1.0, y)?;
    g.mul_const_vec(y, in_scale, y)?;
    let out = g.output();
    emit_absmax_normalize(&mut g, y, out)?;
    g.free(y)?;
    g.finish()
}

/// On-device final RMSNorm + `head_in_s` + `absmax` normalization (`final_norm_head.dxnn`):
/// `[1, d]` FP32 `hidden` -> `y = rmsnorm(hidden, gamma_scaled, eps); out = y / sqrt(max|y|^2 + 2^-28)`,
/// where `gamma_scaled[i] = final_norm[i] * head_in_s[i]`.
pub fn rmsnorm_absmax_graph(gamma_scaled: &[f32], eps: f32, fast_rsqrt: bool) -> Result<NpuGraph, TargetError> {
    let d = gamma_scaled.len();
    if !(LANES..=MAX_SUM_WIDTH).contains(&d) || !d.is_multiple_of(LANES) {
        return unsupported(format!("rmsnorm_absmax width d={d} (expected 64-aligned in {LANES}..={MAX_SUM_WIDTH})"));
    }
    if !eps.is_finite() || eps <= 0.0 || gamma_scaled.iter().any(|v| !v.is_finite()) {
        return Err(TargetError::Invalid("rmsnorm_absmax requires finite positive eps and finite gamma_scaled".into()));
    }
    let mut g = GraphBuilder::new(d);
    g.set_fast_rsqrt(fast_rsqrt);
    let y = g.alloc_f32(d)?;
    g.input_scaled(d, 1.0, y)?;
    g.rmsnorm(y, gamma_scaled, eps, y)?;
    let out = g.output();
    emit_absmax_normalize(&mut g, y, out)?;
    g.free(y)?;
    g.finish()
}

/// Standalone `[1, n]` FP32 argmax reduction (`head_argmax_reduce.dxnn`), reducing `n` (64-aligned
/// in `64..=65472`) values to `[1, 64]` FP32 (`out[0] = max_val`, `out[16] = best_idx`, lower index
/// wins ties). Used to reduce LM head shard maxima on-device without host floating-point comparison.
pub fn argmax_reduce_values_graph(n: usize) -> Result<NpuGraph, TargetError> {
    if !(LANES..=65472).contains(&n) || !n.is_multiple_of(LANES) {
        return unsupported(format!("argmax_reduce width n={n} (expected 64-aligned in {LANES}..=65472)"));
    }
    let mut g = GraphBuilder::new(ARGMAX_OUTPUT_CHANNELS);
    let vals = g.alloc_f32(n)?;
    g.input_scaled(n, 1.0, vals)?;
    let out = g.output();
    argmax_f32(&mut g, vals, out)?;
    g.free(vals)?;
    g.finish()
}

/// Fused `[1, D]` RMSNorm + linear projection (`l00_norm_qkv.dxnn`).
/// Takes raw FP32 `h0` (`[1, D]`) and returns `[1, N]` FP32 (`N = proj.s.len()`).
#[allow(clippy::too_many_arguments)]
pub fn norm_linear_graph(
    gamma: &[f32],
    eps: f32,
    proj: Projection<'_>,
    one_plane: bool,
    k: f32,
    fast_rsqrt: bool,
    wbits: u8,
) -> Result<NpuGraph, TargetError> {
    let d = gamma.len();
    let n = proj.s.len();
    if !(LANES..=MAX_SUM_WIDTH).contains(&d) || !d.is_multiple_of(LANES) {
        return unsupported(format!("norm_linear width d={d} (expected 64-aligned in {LANES}..={MAX_SUM_WIDTH})"));
    }
    if !eps.is_finite() || eps <= 0.0 || !k.is_finite() || k <= 0.0 {
        return Err(TargetError::Invalid("norm_linear requires finite positive eps and k".into()));
    }
    proj.check(d, n, false)?;

    let mut g = GraphBuilder::new(n);
    g.set_fast_rsqrt(fast_rsqrt);
    g.weight_bits(wbits)?;
    let x = g.alloc_f32(d)?;
    g.input_scaled(d, 1.0, x)?;
    let out = g.output();
    let scaled: Vec<f32> = gamma.iter().map(|&v| v * proj.inv).collect();
    g.rmsnorm(x, &scaled, eps, x)?;
    Projection { inv: 1.0, ..proj }.project(&mut g, x, k, one_plane, out)?;
    g.finish()
}

/// Exact step function `1.0` for `x < threshold`, `0.0` for `x >= threshold`.
fn step_lt_at(threshold: f32) -> Pwl {
    Pwl {
        breaks: std::array::from_fn(|i| threshold + (i as f32 - 7.0)),
        slope: [0.0; 16],
        icpt: [1., 1., 1., 1., 1., 1., 1., 1., 0., 0., 0., 0., 0., 0., 0., 0.],
    }
}

fn step_lt() -> Pwl {
    step_lt_at(0.0)
}

fn step_ge() -> Pwl {
    Pwl {
        breaks: [-7., -6., -5., -4., -3., -2., -1., 0., 1., 2., 3., 4., 5., 6., 7.],
        slope: [0.0; 16],
        icpt: [0., 0., 0., 0., 0., 0., 0., 0., 1., 1., 1., 1., 1., 1., 1., 1.],
    }
}

/// Exact `|x|` PWL: `-x` for `x < 0`, `+x` for `x >= 0`.
fn abs_pwl() -> Pwl {
    Pwl {
        breaks: [-7., -6., -5., -4., -3., -2., -1., 0., 1., 2., 3., 4., 5., 6., 7.],
        slope: [-1., -1., -1., -1., -1., -1., -1., -1., 1., 1., 1., 1., 1., 1., 1., 1.],
        icpt: [0.0; 16],
    }
}

/// Exact `max(0, x)` PWL: `0` for `x < 0`, `x` for `x >= 0`.
fn relu_pwl() -> Pwl {
    Pwl {
        breaks: [-7., -6., -5., -4., -3., -2., -1., 0., 1., 2., 3., 4., 5., 6., 7.],
        slope: [0., 0., 0., 0., 0., 0., 0., 0., 1., 1., 1., 1., 1., 1., 1., 1.],
        icpt: [0.0; 16],
    }
}

/// Exact `max(floor, x)` PWL for small positive `floor` (e.g. `1e-8`).
fn clamp_min_pwl(floor: f32) -> Pwl {
    Pwl {
        breaks: [
            floor - 7.,
            floor - 6.,
            floor - 5.,
            floor - 4.,
            floor - 3.,
            floor - 2.,
            floor - 1.,
            floor,
            floor + 1.,
            floor + 2.,
            floor + 3.,
            floor + 4.,
            floor + 5.,
            floor + 6.,
            floor + 7.,
        ],
        slope: [0., 0., 0., 0., 0., 0., 0., 0., 1., 1., 1., 1., 1., 1., 1., 1.],
        icpt: [floor, floor, floor, floor, floor, floor, floor, floor, 0., 0., 0., 0., 0., 0., 0., 0.],
    }
}

/// Exact integer indicator: `1.0` on `[-0.5, 0.5)`, `0.0` elsewhere.
fn is_zero_int_pwl() -> Pwl {
    Pwl {
        breaks: [-7.5, -6.5, -5.5, -4.5, -3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5],
        slope: [0.0; 16],
        icpt: [0., 0., 0., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0.],
    }
}

/// Reduce a 64-aligned FP32 vector `src` (`64 <= N <= 65472`) to its maximum value in `out[0]`
/// (`out` is `[1, 64]` FP32). Uses `max(a, b) = b + relu(a - b)` halving down to 64 lanes, then
/// [`argmax_f32`] on the final 64 lanes (no `mode 5` max command, 100% silicon-verified ops).
pub(super) fn max_f32(g: &mut GraphBuilder, src: Tensor, out: Tensor) -> Result<(), TargetError> {
    if src.ch == LANES {
        return argmax_f32(g, src, out);
    }
    let relu = relu_pwl();
    let mut cur = src;
    let mut owned = false;
    while cur.ch > LANES {
        let blocks = cur.ch / LANES;
        let half = (blocks / 2) * LANES;
        let rem = (blocks % 2) * LANES;
        let next_ch = half + rem;
        let a = cur.slice(0, half);
        let b = cur.slice(half, half);
        let d = g.alloc_f32(half)?;
        let r = g.alloc_f32(half)?;
        let next = g.alloc_f32(next_ch)?;
        g.binary_scaled(Binary::Add, a, 1.0, b, -1.0, d)?;
        g.act(d, &relu, r)?;
        g.free(d)?;
        g.binary(Binary::Add, b, r, next.slice(0, half))?;
        g.free(r)?;
        if rem == LANES {
            g.scale(cur.slice(2 * half, LANES), 1.0, next.slice(half, LANES))?;
        }
        if owned {
            g.free(cur)?;
        }
        cur = next;
        owned = true;
    }
    argmax_f32(g, cur, out)?;
    if owned {
        g.free(cur)?;
    }
    Ok(())
}

/// On-NPU per-token LM head input normalization (`head_norm.dxnn`):
/// `out[i] = (x[i] * scale[i]) / max(1e-8, max_j |x[j] * scale[j]|)`.
/// Matches host `dx_llm::kernels::normalize(x, head_scale, out)` to FP24 precision using
/// `rsqrt(gain)^2` followed by one Newton reciprocal step `y1 = y0 * (2 - gain * y0)`.
pub fn head_norm_graph(scale: &[f32]) -> Result<NpuGraph, TargetError> {
    let d = scale.len();
    if !(LANES..=MAX_SUM_WIDTH).contains(&d) || !d.is_multiple_of(LANES) {
        return unsupported(format!("head_norm width d={d} (expected 64-aligned in {LANES}..={MAX_SUM_WIDTH})"));
    }
    if scale.iter().any(|v| !v.is_finite()) {
        return Err(TargetError::Invalid("head_norm requires finite scale values".into()));
    }
    let mut g = GraphBuilder::new(d);
    let x = g.input_f32(d)?;
    let xs = g.alloc_f32(d)?;
    g.mul_const(x, scale, xs)?;

    let abs_xs = g.alloc_f32(d)?;
    g.act(xs, &abs_pwl(), abs_xs)?;
    let m = g.alloc_f32(LANES)?;
    max_f32(&mut g, abs_xs, m)?;
    g.free(abs_xs)?;

    // Clamp lane 0 (and zero padding lanes 1..16) to >= 1e-8 so all 16 lanes of unit 0 stay
    // strictly inside the 3-table rsqrt domain [2^-30, 2^60].
    let gain = g.alloc_f32(LANES)?;
    g.act(m, &clamp_min_pwl(1.0e-8), gain)?;
    g.free(m)?;

    let u = xs.units();
    let layer = g.next_layer();
    emit_prefetch_output_1pe(&mut g, layer, Some((xs.at, u, 1)), Some((gain.at, 1, 2)));
    // Preserve gain in bank 3 before rsqrt::emit overwrites bank 2.
    emit_copy_1pe(&mut g, layer, 1, 1, 1, sram(2), 1, sram(3));
    rsqrt::emit(&mut g, layer); // bank 0 = 1 / sqrt(gain)
    g.push(GraphBuilder::sram_op(0xa0, 1, 0, NO_EVENT, 2), layer); // bank 2 = y0 = 1 / gain (approx)
    let mut neg = GraphBuilder::sram_op(0x8080, 1, 3, 2, 0);
    neg.set_f32(17, -1.0);
    g.push(neg, layer); // bank 0 = -gain * y0
    let mut refine = GraphBuilder::sram_op(0x8080, 1, 0, 2, 4);
    refine.set_f32(18, 2.0);
    g.push(refine, layer); // bank 4 = (2 - gain * y0) * y0 = 1 / gain (FP24-exact)
    let mut bcast = GraphBuilder::sram_op(0x8080, u, 1, 4, 6);
    bcast.set(75, (1 << 24) | (u << 16) | d as u32);
    g.push(bcast, layer); // bank 6 = xs * (1 / gain)
    let out_at = g.output().at;
    emit_store_1pe(&mut g, layer, CLS_STORE, d, u, out_at, 6);

    g.free(xs)?;
    g.free(gain)?;
    g.finish()
}

/// Reduce any 64-aligned FP32 vector `logits` (`64 <= N <= 65472`) to its maximum value and exact
/// argmax index (lower index wins ties), storing `[1, 64]` FP32 at `out`:
/// - `out[0]` (`ARGMAX_VAL_LANE`) = `max_val` (FP24-exact copy of the winning logit)
/// - `out[16]` (`ARGMAX_IDX_LANE`) = `best_idx as f32` (exact FP24 integer in `0..N`)
/// - all other 62 lanes = `0.0`.
pub fn argmax_f32(g: &mut GraphBuilder, logits: Tensor, out: Tensor) -> Result<(), TargetError> {
    let n = logits.ch;
    if logits.int8 || logits.input || !(LANES..=65472).contains(&n) || !n.is_multiple_of(LANES) {
        return unsupported(format!("argmax over {n} FP32 channels (expected 64-aligned in {LANES}..=65472)"));
    }
    if out.int8 || out.input || out.ch != ARGMAX_OUTPUT_CHANNELS {
        return Err(TargetError::Invalid(format!("argmax output {out:?} must be FP32 of {ARGMAX_OUTPUT_CHANNELS} channels")));
    }
    let lt = step_lt();
    let ge = step_ge();
    let lt_half = step_lt_at(0.5);

    // Stage 1: pairwise halving tree from N down to 64 (4 units).
    // For N <= 65472, half = (N / 64 / 2) * 64 <= 32704 <= ELEMENTWISE_CHUNK (32768).
    let (mut cur_vals, mut cur_idxs) = if n == LANES {
        let vals = g.alloc_f32(LANES)?;
        let idxs = g.alloc_f32(LANES)?;
        g.scale(logits, 1.0, vals)?;
        g.scale(logits, 0.0, idxs)?;
        let init: Vec<f32> = (0..LANES).map(|i| i as f32).collect();
        g.add_const(idxs, &init, idxs)?;
        (vals, idxs)
    } else {
        let blocks = n / LANES;
        let half = (blocks / 2) * LANES;
        let rem = (blocks % 2) * LANES;
        let m_next = half + rem;
        let a = logits.slice(0, half);
        let b = logits.slice(half, half);

        let d = g.alloc_f32(half)?;
        let take_b = g.alloc_f32(half)?;
        let take_a = g.alloc_f32(half)?;
        let t0 = g.alloc_f32(half)?;
        let t1 = g.alloc_f32(half)?;
        let next_vals = g.alloc_f32(m_next)?;
        let next_idxs = g.alloc_f32(m_next)?;

        // d = a - b; d < 0 iff b > a (strictly), so lower index `a` wins ties.
        g.binary_scaled(Binary::Add, a, 1.0, b, -1.0, d)?;
        g.act(d, &lt, take_b)?;
        g.act(d, &ge, take_a)?;
        g.free(d)?;

        g.binary(Binary::Mul, take_a, a, t0)?;
        g.binary(Binary::Mul, take_b, b, t1)?;
        g.binary(Binary::Add, t0, t1, next_vals.slice(0, half))?;
        g.free(t0)?;
        g.free(t1)?;
        g.free(take_a)?;

        g.scale(take_b, half as f32, next_idxs.slice(0, half))?;
        g.free(take_b)?;
        let base_idx: Vec<f32> = (0..half).map(|i| i as f32).collect();
        g.add_const(next_idxs.slice(0, half), &base_idx, next_idxs.slice(0, half))?;

        if rem == LANES {
            let tail_src = logits.slice(2 * half, LANES);
            g.scale(tail_src, 1.0, next_vals.slice(half, LANES))?;
            g.scale(tail_src, 0.0, next_idxs.slice(half, LANES))?;
            let tail_idx: Vec<f32> = (2 * half..2 * half + LANES).map(|i| i as f32).collect();
            g.add_const(next_idxs.slice(half, LANES), &tail_idx, next_idxs.slice(half, LANES))?;
        }
        (next_vals, next_idxs)
    };

    while cur_vals.ch > LANES {
        let blocks = cur_vals.ch / LANES;
        let half = (blocks / 2) * LANES;
        let rem = (blocks % 2) * LANES;
        let m_next = half + rem;
        let a = cur_vals.slice(0, half);
        let b = cur_vals.slice(half, half);
        let ia = cur_idxs.slice(0, half);
        let ib = cur_idxs.slice(half, half);

        let d = g.alloc_f32(half)?;
        let take_b = g.alloc_f32(half)?;
        let take_a = g.alloc_f32(half)?;
        let t0 = g.alloc_f32(half)?;
        let t1 = g.alloc_f32(half)?;
        let next_vals = g.alloc_f32(m_next)?;
        let next_idxs = g.alloc_f32(m_next)?;

        g.free(d)?;
        pick_lower_index(g, (a, ia), (b, ib), take_a, take_b)?;

        g.binary(Binary::Mul, take_a, a, t0)?;
        g.binary(Binary::Mul, take_b, b, t1)?;
        g.binary(Binary::Add, t0, t1, next_vals.slice(0, half))?;

        g.binary(Binary::Mul, take_a, ia, t0)?;
        g.binary(Binary::Mul, take_b, ib, t1)?;
        g.binary(Binary::Add, t0, t1, next_idxs.slice(0, half))?;

        g.free(t0)?;
        g.free(t1)?;
        g.free(take_a)?;
        g.free(take_b)?;

        if rem == LANES {
            g.scale(cur_vals.slice(2 * half, LANES), 1.0, next_vals.slice(half, LANES))?;
            g.scale(cur_idxs.slice(2 * half, LANES), 1.0, next_idxs.slice(half, LANES))?;
        }
        g.free(cur_vals)?;
        g.free(cur_idxs)?;
        cur_vals = next_vals;
        cur_idxs = next_idxs;
    }

    // Stage 2: fold 64 -> 32 -> 16 using single-channel PE0 SRAM unit rotations and 64-wide ops.
    for shift_u in [2u32, 1u32] {
        let rot_v = g.alloc_f32(LANES)?;
        let rot_i = g.alloc_f32(LANES)?;
        emit_rotate_4u(g, cur_vals, shift_u, rot_v);
        emit_rotate_4u(g, cur_idxs, shift_u, rot_i);

        let d = g.alloc_f32(LANES)?;
        let take_b = g.alloc_f32(LANES)?;
        let take_a = g.alloc_f32(LANES)?;
        let t0 = g.alloc_f32(LANES)?;
        let t1 = g.alloc_f32(LANES)?;

        g.free(d)?;
        pick_lower_index(g, (cur_vals, cur_idxs), (rot_v, rot_i), take_a, take_b)?;

        g.binary(Binary::Mul, take_a, cur_vals, t0)?;
        g.binary(Binary::Mul, take_b, rot_v, t1)?;
        g.binary(Binary::Add, t0, t1, cur_vals)?;

        g.binary(Binary::Mul, take_a, cur_idxs, t0)?;
        g.binary(Binary::Mul, take_b, rot_i, t1)?;
        g.binary(Binary::Add, t0, t1, cur_idxs)?;

        g.free(t0)?;
        g.free(t1)?;
        g.free(take_a)?;
        g.free(take_b)?;
        g.free(rot_v)?;
        g.free(rot_i)?;
    }

    // Stage 3: exact 16 -> 1 beat-matrix argmax in single-PE SRAM (lanes 0..16 of cur_vals / cur_idxs).
    // Two zero blocks: the packer refuses two fetches of one weight range.
    // Separate zero blocks: the packer refuses two fetches of one weight range.
    let off_z_val = g.constant(&[0.0f32; 256]);
    let off_z_idx = g.constant(&[0.0f32; 256]);
    let off_z_rank = g.constant(&[0.0f32; 256]);

    let s_d = g.alloc_f32(256)?;
    let s_di = g.alloc_f32(256)?;
    let s_neg_d = g.alloc_f32(256)?;
    let s_gt = g.alloc_f32(256)?;
    let s_ge = g.alloc_f32(256)?;
    let s_ilt = g.alloc_f32(256)?;
    let s_rank = g.alloc_f32(LANES)?;
    let s_mask = g.alloc_f32(LANES)?;

    // 16x16 difference matrices D[r, c] = v[c] - v[r] and the same of the indices.
    emit_diff_16(g, cur_vals, off_z_val, s_d);
    emit_diff_16(g, cur_idxs, off_z_idx, s_di);

    // GT = [v[c] > v[r]] = step_lt(-D), GE = [v[c] >= v[r]] = step_ge(D), ILT = [i[c] < i[r]].
    g.scale(s_d, -1.0, s_neg_d)?;
    g.act(s_neg_d, &lt, s_gt)?;
    g.act(s_d, &ge, s_ge)?;
    g.act(s_di, &lt, s_ilt)?;
    g.free(s_d)?;
    g.free(s_di)?;
    g.free(s_neg_d)?;

    // Beat matrix B = GT + (GE - GT) * ILT; rank[r] = sum_c B[r, c]; pad to 4u (64 floats).
    let layer_rank = g.next_layer();
    emit_prefetch_output_1pe(g, layer_rank, Some((s_gt.at, 16, 9)), Some((s_ge.at, 16, 11)));
    emit_prefetch_output_1pe(g, layer_rank, Some((s_ilt.at, 16, 5)), None);
    emit_prefetch_const_1pe(g, layer_rank, off_z_rank, 16, 7);
    emit_sram_bin_1pe(g, layer_rank, 0xC080, 16, 11, 9, 10); // EQ = GE - GT
    emit_sram_bin_1pe(g, layer_rank, 0x8080, 16, 10, 5, 11); // TIE = EQ * ILT
    emit_sram_bin_1pe(g, layer_rank, 0x4080, 16, 9, 11, 10); // B = GT + TIE
    emit_sum_1pe(g, layer_rank, 16, 16, 10, 9); // rank[0..16] -> bank 9 (1u)
    let mut pad_rank = GraphBuilder::sram_op(0x4080, 16, 7, 9, 11);
    pad_rank.set(87, 1);
    pad_rank.set_halves(88, 1, 0);
    pad_rank.set_halves(89, 16, 0);
    g.push(pad_rank, layer_rank);
    emit_store_1pe(g, layer_rank, CLS_STORE, LANES, 4, s_rank.at, 11);
    g.free(s_gt)?;
    g.free(s_ge)?;
    g.free(s_ilt)?;

    // Unique 1-hot winner mask: [rank < 0.5].
    g.act(s_rank, &lt_half, s_mask)?;
    g.free(s_rank)?;

    // Select best_val = sum(mask * v16) and best_idx = sum(mask * i16) into [1, 64] at `out`.
    let layer_out = g.next_layer();
    emit_prefetch_output_1pe(g, layer_out, Some((s_mask.at, 4, 1)), Some((cur_vals.at, 1, 2)));
    emit_prefetch_output_1pe(g, layer_out, Some((cur_idxs.at, 1, 3)), None);
    let mut zero4 = GraphBuilder::sram_op(0x80, 4, 1, NO_EVENT, 9);
    zero4.set_f32(17, 0.0);
    zero4.set_f32(18, 0.0);
    g.push(zero4, layer_out);
    g.push(GraphBuilder::sram_op(0x8080, 1, 1, 2, 4), layer_out); // mask * v16 -> bank 4
    g.push(GraphBuilder::sram_op(0x8080, 1, 1, 3, 5), layer_out); // mask * i16 -> bank 5
    emit_sum_1pe(g, layer_out, 16, 1, 4, 6); // [best_val, 0..0] -> bank 6 (1u)
    emit_sum_1pe(g, layer_out, 16, 1, 5, 8); // [best_idx, 0..0] -> bank 8 (1u)
    emit_copy_1pe(g, layer_out, 1, 1, 1, sram(6), 1, sram(9));
    emit_copy_1pe(g, layer_out, 1, 1, 1, sram(8), 1, sram(9) + 1);
    emit_store_1pe(g, layer_out, CLS_STORE, LANES, 4, out.at, 9);

    g.free(s_mask)?;
    g.free(cur_vals)?;
    g.free(cur_idxs)
}

/// Masks for one pairwise argmax step: `take_b` where `b` is larger, or equal with a lower index.
fn pick_lower_index(
    g: &mut GraphBuilder,
    (a, ia): (Tensor, Tensor),
    (b, ib): (Tensor, Tensor),
    take_a: Tensor,
    take_b: Tensor,
) -> Result<(), TargetError> {
    let ch = a.ch;
    let d = g.alloc_f32(ch)?;
    let gt = g.alloc_f32(ch)?;
    let ge_ab = g.alloc_f32(ch)?;
    let ge_ba = g.alloc_f32(ch)?;
    let eq = g.alloc_f32(ch)?;
    let lower = g.alloc_f32(ch)?;
    g.binary_scaled(Binary::Add, a, 1.0, b, -1.0, d)?;
    g.act(d, &step_lt(), gt)?;
    g.act(d, &step_ge(), ge_ab)?;
    g.binary_scaled(Binary::Add, b, 1.0, a, -1.0, d)?;
    g.act(d, &step_ge(), ge_ba)?;
    g.binary(Binary::Mul, ge_ab, ge_ba, eq)?;
    g.binary_scaled(Binary::Add, ib, 1.0, ia, -1.0, d)?;
    g.act(d, &step_lt(), lower)?;
    g.binary(Binary::Mul, eq, lower, eq)?;
    g.binary(Binary::Add, gt, eq, take_b)?;
    g.act(take_b, &step_lt_at(0.5), take_a)?;
    for t in [d, gt, ge_ab, ge_ba, eq, lower] {
        g.free(t)?;
    }
    Ok(())
}

/// Store `D[r, c] = v[c] - v[r]` over the first 16 lanes of `v` (`zero` is a 16-unit constant).
fn emit_diff_16(g: &mut GraphBuilder, v: Tensor, zero: u32, out: Tensor) {
    let layer = g.next_layer();
    emit_prefetch_output_1pe(g, layer, Some((v.at, 1, 1)), None);
    emit_prefetch_const_1pe(g, layer, zero, 16, 7);
    let mut rep = GraphBuilder::sram_op(0x4080, 16, 7, 1, 9);
    rep.set(87, 1);
    rep.set_halves(88, 1, 0);
    rep.set_halves(89, 16, 0);
    g.push(rep, layer);
    let mut sub = GraphBuilder::sram_op(0xC080, 16, 9, 1, 10);
    sub.set(75, (1 << 24) | (1 << 16) | 16);
    g.push(sub, layer);
    emit_store_1pe(g, layer, CLS_STORE, 256, 16, out.at, 10);
}

/// Build an LM head shard graph with on-device greedy argmax (`headXX_argmax.dxnn`).
/// Takes `[1, K]` FP32 input, runs the quantized linear projection `[N, K]` (packed to `bits`),
/// and outputs `[1, 64]` FP32 (`256 B`) with `out[0] = max_val` and `out[16] = local_argmax_idx`.
pub fn head_argmax_graph(spec: LinearSpec, data: &LinearData, bits: u8) -> Result<NpuGraph, TargetError> {
    head_argmax_graph_masked(spec, data, bits, None)
}

/// Like [`head_argmax_graph`], with optional `valid_n` (`1 <= valid_n <= N`) for a last shard
/// whose live vocabulary rows are not a multiple of 64. Padded rows `valid_n..N` are zeroed in
/// weights/scales with bias [`ARGMAX_PAD_SENTINEL`] (`-1e20`) so padding can never beat live logits.
pub fn head_argmax_graph_masked(spec: LinearSpec, data: &LinearData, bits: u8, valid_n: Option<usize>) -> Result<NpuGraph, TargetError> {
    let LinearSpec { k, n, .. } = spec;
    if !(LANES..=32768).contains(&k) || !k.is_multiple_of(LANES) {
        return unsupported(format!("head_argmax input width K={k} (expected 64-aligned in {LANES}..=32768)"));
    }
    if !(LANES..=65472).contains(&n) || !n.is_multiple_of(LANES) {
        return unsupported(format!("head_argmax output width N={n} (expected 64-aligned in {LANES}..=65472)"));
    }
    if data.q.len() != n * k || data.scale.len() != n || data.bias.len() != n {
        return Err(TargetError::Invalid(format!("head_argmax tensors do not match K={k}, N={n}")));
    }
    let masked = match valid_n {
        None => None,
        Some(v) if v == n => None,
        Some(v) if v == 0 || v > n => {
            return Err(TargetError::Invalid(format!("head_argmax valid_n={v} outside 1..={n}")));
        }
        Some(v) => {
            let mut q = data.q.to_vec();
            let mut scale = data.scale.to_vec();
            let mut bias = data.bias.to_vec();
            q[v * k..n * k].fill(0);
            scale[v..n].fill(0.0);
            bias[v..n].fill(ARGMAX_PAD_SENTINEL);
            Some((q, scale, bias))
        }
    };
    let (q, scale, bias): (&[i8], &[f32], &[f32]) = match &masked {
        Some((q, s, b)) => (q, s, b),
        None => (data.q, data.scale, data.bias),
    };
    let mut g = GraphBuilder::new(ARGMAX_OUTPUT_CHANNELS);
    g.weight_bits(bits)?;
    let x = g.alloc_i8(k)?;
    g.input_flat(k, data.inv, data.off, x)?;
    let logits = g.alloc_f32(n)?;
    g.linear(x, 1, q, scale, bias, logits)?;
    g.free(x)?;
    g.weight_bits(8)?;
    let out = g.output();
    argmax_f32(&mut g, logits, out)?;
    g.free(logits)?;
    g.finish()
}

/// On-NPU cross-shard argmax reduction (`argmax_reduce.dxnn`) for `1 <= shards <= 4032`.
///
/// Input: `[1, 2 * P]` FP32 (`P = shards.next_multiple_of(64)`) containing
/// `[vals[0..shards], pad..P | local_idxs[0..shards], pad..P]`.
/// Output: `[1, 64]` FP32 with:
/// - `out[0]` (`ARGMAX_VAL_LANE`) = global max logit (FP24-exact)
/// - `out[16]` (`ARGMAX_IDX_LANE`) = winning shard index in `0..shards` (lowest shard wins ties)
/// - `out[32]` (`ARGMAX_LOCAL_IDX_LANE`) = winning shard's `local_idx` (exact FP24 integer in `0..65472`)
/// - all other 61 lanes = `0.0`.
///
/// Keeping `(best_shard, best_local_idx)` in separate FP24 lanes preserves bit-exact integer
/// indices for any vocabulary size (including `V = 65536, 128256, 151936, 200064`), avoiding
/// FP24's 16-bit (`65536`) significand limit on global token IDs.
pub fn argmax_reduce_graph(shards: usize) -> Result<NpuGraph, TargetError> {
    sharded_argmax_graph(shards, true)
}

/// Return just the exact shard and local IDs in lanes 16 and 32.
pub fn resident_winner_graph(shards: usize) -> Result<NpuGraph, TargetError> {
    sharded_argmax_graph(shards, false)
}

/// On-NPU cross-shard greedy winner reduction over `[shards, 64]` FP32 outputs produced by
/// [`head_argmax_graph`] (`row s` has `max_val` at lane `0` and `local_idx` at lane `16`).
///
/// Output is `[1, 64]` FP32 (`256 B`):
/// - `out[16]` (`ARGMAX_IDX_LANE`) = winning shard index in `0..shards` (lowest shard wins ties)
/// - `out[32]` (`ARGMAX_LOCAL_IDX_LANE`) = winning shard's `local_idx` (exact FP24 integer)
/// - all other 62 lanes (including lane `0`, so no logit score leaves the device) = `0.0`.
pub fn shard_winner_graph(shards: usize) -> Result<NpuGraph, TargetError> {
    let max_shards = ELEMENTWISE_CHUNK / LANES;
    if !(1..=max_shards).contains(&shards) {
        return unsupported(format!("shard_winner shards={shards} (expected 1..={max_shards})"));
    }
    let total_ch = shards * LANES;
    let mut g = GraphBuilder::new(ARGMAX_OUTPUT_CHANNELS);
    g.set_total_input(total_ch)?;

    let mut cur_vals = g.alloc_f32(total_ch)?;
    let mut cur_locals = g.alloc_f32(total_ch)?;
    let mut cur_shards = g.alloc_f32(total_ch)?;

    g.input_copy_slice(0, total_ch, 1.0, cur_vals)?;
    for s in 0..shards {
        emit_rotate_4u(&mut g, cur_vals.slice(s * LANES, LANES), 1, cur_locals.slice(s * LANES, LANES));
    }

    let mut shard_ids = vec![0.0f32; total_ch];
    for s in 0..shards {
        shard_ids[s * LANES] = s as f32;
    }
    g.scale(cur_vals, 0.0, cur_shards)?;
    g.add_const(cur_shards, &shard_ids, cur_shards)?;

    while cur_vals.ch > LANES {
        let blocks = cur_vals.ch / LANES;
        let half = (blocks / 2) * LANES;
        let rem = (blocks % 2) * LANES;
        let m_next = half + rem;

        let a = cur_vals.slice(0, half);
        let b = cur_vals.slice(half, half);
        let sa = cur_shards.slice(0, half);
        let sb = cur_shards.slice(half, half);
        let la = cur_locals.slice(0, half);
        let lb = cur_locals.slice(half, half);

        let take_a = g.alloc_f32(half)?;
        let take_b = g.alloc_f32(half)?;
        let t0 = g.alloc_f32(half)?;
        let t1 = g.alloc_f32(half)?;
        let next_vals = g.alloc_f32(m_next)?;
        let next_shards = g.alloc_f32(m_next)?;
        let next_locals = g.alloc_f32(m_next)?;

        pick_lower_index(&mut g, (a, sa), (b, sb), take_a, take_b)?;

        g.binary(Binary::Mul, take_a, a, t0)?;
        g.binary(Binary::Mul, take_b, b, t1)?;
        g.binary(Binary::Add, t0, t1, next_vals.slice(0, half))?;

        g.binary(Binary::Mul, take_a, sa, t0)?;
        g.binary(Binary::Mul, take_b, sb, t1)?;
        g.binary(Binary::Add, t0, t1, next_shards.slice(0, half))?;

        g.binary(Binary::Mul, take_a, la, t0)?;
        g.binary(Binary::Mul, take_b, lb, t1)?;
        g.binary(Binary::Add, t0, t1, next_locals.slice(0, half))?;

        g.free(t0)?;
        g.free(t1)?;
        g.free(take_a)?;
        g.free(take_b)?;

        if rem == LANES {
            g.scale(cur_vals.slice(2 * half, LANES), 1.0, next_vals.slice(half, LANES))?;
            g.scale(cur_shards.slice(2 * half, LANES), 1.0, next_shards.slice(half, LANES))?;
            g.scale(cur_locals.slice(2 * half, LANES), 1.0, next_locals.slice(half, LANES))?;
        }
        g.free(cur_vals)?;
        g.free(cur_shards)?;
        g.free(cur_locals)?;
        cur_vals = next_vals;
        cur_shards = next_shards;
        cur_locals = next_locals;
    }

    let layer_pack = g.next_layer();
    emit_prefetch_output_1pe(&mut g, layer_pack, Some((cur_vals.at, 4, 1)), Some((cur_shards.at, 1, 2)));
    emit_prefetch_output_1pe(&mut g, layer_pack, Some((cur_locals.at, 1, 3)), None);
    let mut zero4 = GraphBuilder::sram_op(0x80, 4, 1, NO_EVENT, 9);
    zero4.set_f32(17, 0.0);
    zero4.set_f32(18, 0.0);
    g.push(zero4, layer_pack);
    emit_copy_1pe(&mut g, layer_pack, 1, 1, 1, sram(2), 1, sram(9) + 1);
    emit_copy_1pe(&mut g, layer_pack, 1, 1, 1, sram(3), 1, sram(9) + 2);
    let out_at = g.output().at;
    emit_store_1pe(&mut g, layer_pack, CLS_STORE, LANES, 4, out_at, 9);

    g.free(cur_vals)?;
    g.free(cur_shards)?;
    g.free(cur_locals)?;
    g.finish()
}

fn sharded_argmax_graph(shards: usize, score: bool) -> Result<NpuGraph, TargetError> {
    if !(1..=MAX_SUM_WIDTH).contains(&shards) {
        return unsupported(format!("argmax_reduce shards={shards} (expected 1..={MAX_SUM_WIDTH})"));
    }
    let p = shards.next_multiple_of(LANES);
    let u = units(4 * p);
    let mut g = GraphBuilder::new(ARGMAX_OUTPUT_CHANNELS);
    g.set_total_input(2 * p)?;
    let vals = g.alloc_f32(p)?;
    let lidxs = g.alloc_f32(p)?;
    g.input_copy_slice(0, p, 1.0, vals)?;
    g.input_copy_slice(units(4 * p), p, 1.0, lidxs)?;

    if shards < p {
        let mut mask = vec![0.0f32; p];
        mask[..shards].fill(1.0);
        let mut pad = vec![ARGMAX_PAD_SENTINEL; p];
        pad[..shards].fill(0.0);
        g.mul_const(vals, &mask, vals)?;
        g.add_const(vals, &pad, vals)?;
    }

    let tmp_out = g.alloc_f32(LANES)?;
    argmax_f32(&mut g, vals, tmp_out)?;
    g.free(vals)?;

    // Gather best_local_idx = sum_s [s == best_shard] * local_idxs[s].
    let neg_idx: Vec<f32> = (0..p).map(|i| -(i as f32)).collect();
    let off_neg = g.constant(&neg_idx);
    let diff = g.alloc_f32(p)?;
    let layer_diff = g.next_layer();
    emit_prefetch_output_1pe(&mut g, layer_diff, Some((tmp_out.at + 1, 1, 2)), None);
    emit_prefetch_const_1pe(&mut g, layer_diff, off_neg, u, 1);
    let mut bcast = GraphBuilder::sram_op(0x4080, u, 1, 2, 6);
    bcast.set(75, (1 << 24) | (u << 16) | p as u32);
    g.push(bcast, layer_diff);
    emit_store_1pe(&mut g, layer_diff, CLS_STORE, p, u, diff.at, 6);

    let hit = g.alloc_f32(p)?;
    g.act(diff, &is_zero_int_pwl(), hit)?;
    g.free(diff)?;
    let prod = g.alloc_f32(p)?;
    g.binary(Binary::Mul, hit, lidxs, prod)?;
    g.free(hit)?;
    g.free(lidxs)?;

    let layer_pack = g.next_layer();
    emit_prefetch_output_1pe(&mut g, layer_pack, Some((prod.at, u, 1)), Some((tmp_out.at, 4, 2)));
    let mut zero4 = GraphBuilder::sram_op(0x80, 4, 2, NO_EVENT, 9);
    zero4.set_f32(17, 0.0);
    zero4.set_f32(18, 0.0);
    g.push(zero4, layer_pack);
    emit_sum_1pe(&mut g, layer_pack, p as u32, 1, 1, 8);
    let first = u32::from(!score);
    let count = 2 - first;
    emit_copy_1pe(&mut g, layer_pack, 1, count, count, sram(2) + first, count, sram(9) + first);
    emit_copy_1pe(&mut g, layer_pack, 1, 1, 1, sram(8), 1, sram(9) + 2);
    let out_at = g.output().at;
    emit_store_1pe(&mut g, layer_pack, CLS_STORE, LANES, 4, out_at, 9);

    g.free(prod)?;
    g.free(tmp_out)?;
    g.finish()
}

/// Build a Talker LM head graph with on-device Hugging Face repetition penalty, control/EOS
/// suppression, and exact lower-index tie-breaking greedy argmax (`t_head_argmax.dxnn`).
///
/// Input is `[1, K + 3 * N]` FP32:
/// - `[0 .. K)`: final normalized hidden state `h_final`
/// - `[K .. K + N)`: `neg_mul` (`repetition_penalty` for seen tokens, `1.0` otherwise)
/// - `[K + N .. K + 2 * N)`: `pos_mul` (`1.0 / repetition_penalty` for seen tokens, `1.0` otherwise)
/// - `[K + 2 * N .. K + 3 * N)`: `suppress_bias` ([`TALKER_SUPPRESS_BIAS`] for suppressed tokens, `0.0` otherwise)
///
/// Output is `[1, 64]` FP32 (`256 B`): `out[0] = max_val`, `out[16] = best_idx` (all other lanes `0.0`).
pub fn talker_head_argmax_graph(spec: LinearSpec, data: &LinearData, bits: u8) -> Result<NpuGraph, TargetError> {
    let LinearSpec { k, n, .. } = spec;
    if !(LANES..=32768).contains(&k) || !k.is_multiple_of(LANES) {
        return unsupported(format!("talker_head_argmax input width K={k} (expected 64-aligned in {LANES}..=32768)"));
    }
    if !(LANES..=ELEMENTWISE_CHUNK).contains(&n) || !n.is_multiple_of(LANES) {
        return unsupported(format!("talker_head_argmax output width N={n} (expected 64-aligned in {LANES}..={ELEMENTWISE_CHUNK})"));
    }
    if data.q.len() != n * k || data.scale.len() != n || data.bias.len() != n {
        return Err(TargetError::Invalid(format!("talker_head_argmax tensors do not match K={k}, N={n}")));
    }
    let total_in = k.checked_add(3 * n).ok_or_else(|| TargetError::Invalid("talker_head_argmax input size overflow".into()))?;
    let mut g = GraphBuilder::new(ARGMAX_OUTPUT_CHANNELS);
    g.set_total_input(total_in)?;
    g.weight_bits(bits)?;
    let x = g.alloc_i8(k)?;
    g.input_flat_slice(0, k, data.inv, data.off, x)?;
    let logits = g.alloc_f32(n)?;
    g.linear(x, 1, data.q, data.scale, data.bias, logits)?;
    g.free(x)?;
    g.weight_bits(8)?;

    // Repetition penalty: logits[i] < 0 -> logits[i] * neg_mul[i], else logits[i] * pos_mul[i].
    let lt = step_lt();
    let ge = step_ge();
    let is_neg = g.alloc_f32(n)?;
    let is_pos = g.alloc_f32(n)?;
    let m_neg = g.alloc_f32(n)?;
    let m_pos = g.alloc_f32(n)?;
    let mul = g.alloc_f32(n)?;
    let penalized = g.alloc_f32(n)?;
    let masked = g.alloc_f32(n)?;

    g.act(logits, &lt, is_neg)?;
    g.act(logits, &ge, is_pos)?;
    let neg_u = units(4 * k);
    let pos_u = units(4 * (k + n));
    let bias_u = units(4 * (k + 2 * n));
    g.input_mul_slice(neg_u, is_neg, m_neg)?;
    g.free(is_neg)?;
    g.input_mul_slice(pos_u, is_pos, m_pos)?;
    g.free(is_pos)?;
    g.binary(Binary::Add, m_neg, m_pos, mul)?;
    g.free(m_neg)?;
    g.free(m_pos)?;
    g.binary(Binary::Mul, logits, mul, penalized)?;
    g.free(logits)?;
    g.free(mul)?;
    g.input_add_slice(bias_u, penalized, masked)?;
    g.free(penalized)?;

    let out = g.output();
    argmax_f32(&mut g, masked, out)?;
    g.free(masked)?;
    g.finish()
}

// --- low-level single-PE helpers (silicon-verified forms matching m1a_route.rs Stage 2) ---------

pub(super) fn emit_weight_to_output(g: &mut GraphBuilder, src_unit: u32, n_units: u32, ch: usize, dst_at: u32, int8: bool) {
    let layer = g.next_layer();
    let mut pf = Command::default();
    pf.set(120, NONE4);
    pf.set(125, 0x40);
    pf.set(130, m1a::DMA);
    pf.set_halves(131, n_units, n_units);
    pf.set(132, src_unit);
    pf.set(133, sram(0));
    pf.set(205, NONE4);
    g.push(pf, layer);
    emit_store_1pe(g, layer, if int8 { CLS_STORE_INPUT } else { CLS_STORE }, ch, n_units, dst_at, 0);
}

pub(super) fn emit_prefetch_output_1pe(g: &mut GraphBuilder, layer: u32, main: Option<(u32, u32, u8)>, sec: Option<(u32, u32, u8)>) {
    let mut c = Command::default();
    c.set(120, NONE4);
    c.set(205, NONE4);
    if let Some((at, u, bank)) = sec {
        c.set_halves(126, DMA_SECOND, u);
        c.set(127, u);
        c.set(128, at);
        c.set(129, sram(u32::from(bank)));
    }
    if let Some((at, u, bank)) = main {
        c.set_halves(134, DMA_INT8_IN, u);
        c.set(135, u);
        c.set(136, at);
        c.set(137, u);
        c.set(138, sram(u32::from(bank)));
    }
    g.push(c, layer);
}

pub(super) fn emit_prefetch_const_1pe(g: &mut GraphBuilder, layer: u32, off: u32, u: u32, bank: u8) {
    let mut c = Command::default();
    c.set(120, NONE4);
    c.set(125, 0x40);
    c.set(130, m1a::DMA);
    c.set_halves(131, u, u);
    c.set(132, off);
    c.set(133, sram(u32::from(bank)));
    c.set(205, NONE4);
    g.push(c, layer);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_copy_1pe(
    g: &mut GraphBuilder,
    layer: u32,
    blocks: u32,
    seg_u: u32,
    src_stride: u32,
    src: u32,
    dst_stride: u32,
    dst: u32,
) {
    let mut c = Command::default();
    c.set(120, NONE4);
    c.set(205, NONE4);
    c.set_halves(134, 0xD000 | blocks, seg_u);
    c.set(135, src_stride);
    c.set(136, src);
    c.set(137, dst_stride);
    c.set(138, dst);
    g.push(c, layer);
}

pub(super) fn emit_sram_bin_1pe(g: &mut GraphBuilder, layer: u32, op: u32, u: u32, src: u8, rhs: u8, dst: u8) {
    let mut c = GraphBuilder::sram_op(op, u, src, rhs, dst);
    if u > 1 {
        c.set(87, 1);
        c.set_halves(88, u, 0);
        c.set_halves(89, 1, 0);
    }
    g.push(c, layer);
}

pub(super) fn emit_sum_1pe(g: &mut GraphBuilder, layer: u32, width: u32, rows: u32, src: u8, dst: u8) {
    let row_u = width.div_ceil(16);
    let out_u = rows.div_ceil(16);
    let mut c = GraphBuilder::sram_op(0, out_u, src, NO_EVENT, dst);
    c.set(121, (4 << 24) | (width << 8) | row_u);
    c.set_halves(122, row_u * rows, rows);
    g.push(c, layer);
}

pub(super) fn emit_store_1pe(g: &mut GraphBuilder, layer: u32, cls: u32, ch: usize, n_units: u32, dst_at: u32, bank: u8) {
    let mut c = Command::default();
    c.set(0, cls);
    c.set_halves(94, ch.max(LANES) as u32, 0);
    c.set(120, NONE4);
    c.set(125, 2);
    store(&mut c, 139, n_units, dst_at, sram(u32::from(bank)));
    c.set(205, NONE4);
    g.push(c, layer);
}

/// Rotate a 4-unit (64-float) FP32 tensor left by `shift_u` units (1 or 2) into `dst`.
fn emit_rotate_4u(g: &mut GraphBuilder, src: Tensor, shift_u: u32, dst: Tensor) {
    debug_assert_eq!(src.ch, LANES);
    debug_assert_eq!(dst.ch, LANES);
    debug_assert!(matches!(shift_u, 1 | 2));
    let head = 4 - shift_u;
    let layer = g.next_layer();
    emit_prefetch_output_1pe(g, layer, Some((src.at, 4, 1)), None);
    emit_copy_1pe(g, layer, 1, head, head, sram(1) + shift_u, head, sram(3));
    emit_copy_1pe(g, layer, 1, shift_u, shift_u, sram(1), shift_u, sram(3) + head);
    emit_store_1pe(g, layer, CLS_STORE, LANES, 4, dst.at, 3);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_moves_cover_exactly_the_selected_words() {
        for words in [ELEMENTWISE_CHUNK, ELEMENTWISE_CHUNK + LANES, 112 * 3072, 16 * ELEMENTWISE_CHUNK] {
            let g = resident_move_graph(words).unwrap();
            assert_eq!(g.weight.len(), words * 4);
            assert_eq!(g.commands as usize, 2 * words.div_ceil(ELEMENTWISE_CHUNK));
            assert_eq!(g.output.size as usize, words * 4);
            assert_eq!(g.input.size, 256);
        }
        assert!(resident_move_graph(ELEMENTWISE_CHUNK + 1).is_err());
        assert!(resident_move_graph(16 * ELEMENTWISE_CHUNK + LANES).is_err());
    }

    #[test]
    fn embed_row_graph_validates_for_qwen3_width() {
        let g = embed_row_graph(2048).unwrap();
        assert_eq!(g.weight.len(), embed_row_bytes(2048));
        assert_eq!(g.weight.len(), 4160);
        assert_eq!(g.input.size, 256);
        assert_eq!(g.output.size, 8192);
        assert_eq!(g.commands, 15);
    }

    #[test]
    fn stage_copy_graph_has_exact_output_arena() {
        let g = stage_copy_graph(2048).unwrap();
        assert_eq!(g.input.size, 8192);
        assert_eq!(g.output.size, 8192);
        assert_eq!(g.memory.iter().find(|r| r.name == "OUTPUT").unwrap().size, 8192);
        assert_eq!(g.commands, 2);
    }

    #[test]
    fn norm_linear_graph_validates_one_and_two_plane_and_w6() {
        let (d, n) = (128, 256);
        let q: Vec<i8> = (0..n * d).map(|i| ((i * 5 % 64) as i8) - 32).collect();
        let s = vec![0.01f32; n];
        let gamma = vec![1.0f32; d];
        let proj = Projection { q: &q, s: &s, b: None, inv: 4.0, off: 0.0 };
        for (one_plane, wbits) in [(true, 8), (false, 8), (true, 6), (false, 6)] {
            let g = norm_linear_graph(&gamma, 1e-6, proj, one_plane, 256.0, false, wbits).unwrap();
            assert_eq!(g.input.size, 4 * d);
            assert_eq!(g.output.size, 4 * n);
        }
    }

    #[test]
    fn head_argmax_graph_validates_even_and_odd_block_shards() {
        let k = 128;
        for (n, bits) in [(64usize, 8u8), (256, 8), (320, 8), (256, 6)] {
            let q: Vec<i8> = (0..n * k).map(|i| ((i * 3 % 32) as i8) - 16).collect();
            let s = vec![0.01f32; n];
            let b = vec![0.0f32; n];
            let data = LinearData { q: &q, scale: &s, bias: &b, inv: 1.0, off: 0.0 };
            let g = head_argmax_graph(LinearSpec { k, n, flat_input: true }, &data, bits).unwrap();
            assert_eq!(g.input.size, 4 * k);
            assert_eq!(g.output.size, 4 * ARGMAX_OUTPUT_CHANNELS);
        }
    }

    #[test]
    fn stage_scale_add_rmsnorm_head_norm_and_argmax_reduce_validate() {
        for ch in [1280usize, 1536, 2048, 2560, 3072, 4096] {
            let g = stage_scale_graph(&vec![1.0f32; ch]).unwrap();
            assert_eq!(g.input.size, 4 * ch);
            assert_eq!(g.output.size, 4 * ch);
            assert_eq!(g.weight.len(), 4 * ch);
            assert_eq!(g.memory.iter().find(|r| r.name == "OUTPUT").unwrap().size, 4 * ch);
            assert_eq!(g.commands, 2);
        }
        for (d, eps) in [(1280usize, 1e-6f32), (1536, 1e-6), (2048, 1e-5), (2560, 1e-6), (3072, 1e-5)] {
            let g = add_rmsnorm_graph(&vec![1.0f32; d], eps, false).unwrap();
            assert_eq!(g.input.size, 8 * d);
            assert_eq!(g.output.size, 8 * d);
            assert_eq!(g.weight.len(), 4 * d);
            assert_eq!(g.memory.iter().find(|r| r.name == "OUTPUT").unwrap().size, 8 * d);
            let hn = head_norm_graph(&vec![1.0f32; d]).unwrap();
            assert_eq!(hn.input.size, 4 * d);
            assert_eq!(hn.output.size, 4 * d);
        }
        for shards in [1usize, 8, 16, 19, 25, 64, 65] {
            let g = argmax_reduce_graph(shards).unwrap();
            let p = shards.next_multiple_of(LANES);
            assert_eq!(g.input.size, 8 * p);
            assert_eq!(g.output.size, 4 * ARGMAX_OUTPUT_CHANNELS);
        }
        // Masked head_argmax rejects invalid valid_n and accepts partial tail shard.
        let (k, n) = (128, 64);
        let q = vec![1i8; n * k];
        let s = vec![0.01f32; n];
        let b = vec![0.0f32; n];
        let data = LinearData { q: &q, scale: &s, bias: &b, inv: 1.0, off: 0.0 };
        assert!(head_argmax_graph_masked(LinearSpec { k, n, flat_input: true }, &data, 8, Some(40)).is_ok());
        assert!(head_argmax_graph_masked(LinearSpec { k, n, flat_input: true }, &data, 8, Some(0)).is_err());
        assert!(head_argmax_graph_masked(LinearSpec { k, n, flat_input: true }, &data, 8, Some(65)).is_err());
    }

    #[test]
    fn vision_splice_and_step_a_primitives_validate_across_all_model_widths() {
        for d in [1024usize, 1536, 2048, 2560, 3072] {
            let vs = vision_splice_graph(d).unwrap();
            assert_eq!(vs.input.size, 4 * d);
            assert_eq!(vs.output.size, 4 * d);
            assert_eq!(vs.commands, 2);

            let ra = residual_add_graph(d).unwrap();
            assert_eq!(ra.input.size, 8 * d);
            assert_eq!(ra.output.size, 4 * d);

            let gamma = vec![1.0f32; d];
            let rrn = residual_rmsnorm_graph(&gamma, 1e-6, false).unwrap();
            assert_eq!(rrn.input.size, 8 * d);
            assert_eq!(rrn.output.size, 8 * d);
            assert_eq!(rrn.weight.len(), 4 * d);

            let rnr = rmsnorm_residual_graph(&gamma, 1e-5, false).unwrap();
            assert_eq!(rnr.input.size, 8 * d);
            assert_eq!(rnr.output.size, 4 * d);
            assert_eq!(rnr.weight.len(), 4 * d);

            let rnrs = rmsnorm_residual_scaled_graph(&gamma, 1e-6, 0.75, false).unwrap();
            assert_eq!(rnrs.input.size, 8 * d);
            assert_eq!(rnrs.output.size, 4 * d);
            assert_eq!(rnrs.weight.len(), norm_scalar_row_bytes(d));

            let fnh = rmsnorm_absmax_graph(&gamma, 1e-6, false).unwrap();
            assert_eq!(fnh.input.size, 4 * d);
            assert_eq!(fnh.output.size, 4 * d);

            let an = absmax_norm_graph(&gamma).unwrap();
            assert_eq!(an.input.size, 4 * d);
            assert_eq!(an.output.size, 4 * d);
        }

        let ple = gemma4_ple_combine_graph(1536, &[1.0f32; 256], 1e-6, false).unwrap();
        assert_eq!(ple.input.size, 4 * 512);
        assert_eq!(ple.output.size, 4 * 256);

        let red = argmax_reduce_values_graph(64).unwrap();
        assert_eq!(red.input.size, 256);
        assert_eq!(red.output.size, 256);

        for shards in [1usize, 2, 3, 19, 64] {
            let sw = shard_winner_graph(shards).unwrap();
            assert_eq!(sw.input.size, 4 * shards * LANES);
            assert_eq!(sw.output.size, 4 * ARGMAX_OUTPUT_CHANNELS);
            let cmds = dxcc_command::decode(&sw.rmap).unwrap();
            assert!(crate::m1a_check::unverified(&cmds).is_empty(), "shard_winner({shards}) triggered unverified()");
        }
        assert!(shard_winner_graph(0).is_err());
    }

    #[test]
    fn embed_row_add_graph_validates_for_tts_width() {
        let g = embed_row_add_graph(1024).unwrap();
        assert_eq!(g.weight.len(), embed_row_bytes(1024));
        assert_eq!(g.weight.len(), 2112);
        assert_eq!(g.input.size, 4096);
        assert_eq!(g.output.size, 8192);
        assert_eq!(g.commands, 17);
        assert_eq!(g.layers, 8);
    }

    #[test]
    fn talker_head_argmax_graph_validates_w8_and_w6() {
        let k = 128;
        for (n, bits) in [(64usize, 8u8), (256, 8), (320, 8), (256, 6)] {
            let q: Vec<i8> = (0..n * k).map(|i| ((i * 3 % 32) as i8) - 16).collect();
            let s = vec![0.01f32; n];
            let b = vec![0.0f32; n];
            let data = LinearData { q: &q, scale: &s, bias: &b, inv: 1.0, off: 0.0 };
            let g = talker_head_argmax_graph(LinearSpec { k, n, flat_input: true }, &data, bits).unwrap();
            assert_eq!(g.input.size, 4 * (k + 3 * n));
            assert_eq!(g.output.size, 4 * ARGMAX_OUTPUT_CHANNELS);
        }
    }
}
