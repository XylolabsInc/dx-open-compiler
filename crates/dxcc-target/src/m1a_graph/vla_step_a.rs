// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Step-A graph builders for moving SmolVLA-base host ops onto DX-M1 without growing launches:
//! - [`vla_patch_embed_graph`]: raw unnormalized patches + `vision_pos` -> image normalization
//!   `(x * scale + bias)` + quantized `vision_patch` linear (with bias) + `vision_pos` residual add;
//! - [`vla_norm_linear_rows_graph`]: optional multi-row LayerNorm or RMSNorm (supporting padded
//!   logical widths such as expert `D=720 -> 768`) fused into a quantized row linear with bias;
//! - [`vla_linear_residual_rows_graph`]: quantized row linear with bias fused with residual add
//!   (and optional trailing LayerNorm/RMSNorm, e.g. `vision_final_norm` on layer 11);
//! - [`vla_norm_ffn_residual_rows_graph`]: multi-row pre-norm + gated SwiGLU or non-gated GELU
//!   FFN (with biases) + residual add (+ optional trailing norm);
//! - [`vla_state_proj_graph`]: raw robot state -> per-channel `(x - mean) / divisor` + quantized
//!   `state_proj` linear with bias.
//!
//! All emitted normalization and elementwise commands are single-PE (`w205 = NONE4`), use distinct
//! weight ranges per fetch, close every layer with a store (`w125 = 2`), and pass `m1a_check::check`,
//! `m1a_check::unverified`, and `dxcc-sim`.

use super::{
    Activation, Binary, Blocks, ELEMENTWISE_CHUNK, GraphBuilder, MAX_SUM_WIDTH, Projection, Pwl, QUANT_CHUNK, Tensor, chunks, chunks_of,
    plane_bias, rsqrt,
};
use crate::m1a::{self, BANK_UNITS, CLS_STORE, DMA_INT8_IN, LANES, NO_EVENT, NONE4, sram, store, units, unsupported};
use crate::{NpuGraph, TargetError};
use dxcc_command::Command;

/// Multi-row normalization fused before or after a VLA projection.
#[derive(Clone, Copy, Debug)]
pub enum RowNorm<'a> {
    /// RMSNorm over the leading `logical_d` lanes of each 64-aligned row (`logical_d <= d_pad`).
    /// Padded lanes `logical_d..d_pad` must be zero on input and stay zero on output (`gamma` is
    /// zero-padded to `d_pad` and variance divides by `logical_d`).
    Rms { gamma: &'a [f32], logical_d: usize, eps: f32 },
    /// LayerNorm over a 64-aligned row (`gamma.len() == d_pad`, optional `beta` of length `d_pad`).
    Layer { gamma: &'a [f32], beta: Option<&'a [f32]>, eps: f32 },
}

impl RowNorm<'_> {
    fn check(&self, d_pad: usize) -> Result<(), TargetError> {
        let wide_layer = matches!(self, Self::Layer { .. })
            && (MAX_SUM_WIDTH + 1..=2 * MAX_SUM_WIDTH).contains(&d_pad)
            && d_pad.is_multiple_of(2 * LANES);
        if !wide_layer && (!(LANES..=MAX_SUM_WIDTH).contains(&d_pad) || !d_pad.is_multiple_of(LANES)) {
            return unsupported(format!("unsupported VLA row norm width {d_pad}"));
        }
        match *self {
            RowNorm::Rms { gamma, logical_d, eps } => {
                if logical_d == 0 || logical_d > d_pad || gamma.len() != logical_d {
                    return Err(TargetError::Invalid(format!(
                        "RMSNorm gamma length {} must match logical_d={logical_d} <= d_pad={d_pad}",
                        gamma.len()
                    )));
                }
                if !eps.is_finite() || eps <= 0.0 || gamma.iter().any(|v| !v.is_finite()) {
                    return Err(TargetError::Invalid("RMSNorm requires finite gamma and positive eps".into()));
                }
            }
            RowNorm::Layer { gamma, beta, eps } => {
                if gamma.len() != d_pad || beta.is_some_and(|b| b.len() != d_pad) {
                    return Err(TargetError::Invalid(format!("LayerNorm gamma/beta length must match aligned d_pad={d_pad}")));
                }
                if !eps.is_finite()
                    || eps <= 0.0
                    || gamma.iter().any(|v| !v.is_finite())
                    || beta.is_some_and(|b| b.iter().any(|v| !v.is_finite()))
                {
                    return Err(TargetError::Invalid("LayerNorm requires finite gamma/beta and positive eps".into()));
                }
            }
        }
        Ok(())
    }
}

/// Configuration for [`vla_norm_ffn_residual_rows_graph`].
pub struct VlaFfnRows<'a> {
    /// 64-aligned hidden width (`768` for vision and padded expert, `960` for prefix).
    pub d_pad: usize,
    /// 64-aligned FFN intermediate width (`3072` vision, `2560` prefix, `2048` expert).
    pub f: usize,
    /// Row count per graph invocation (`>= 2`).
    pub rows: usize,
    /// FFN channel chunk size (`>= 128`, multiple of 64; clamped to `f`).
    pub chunk: usize,
    /// Pre-FFN normalization (LayerNorm for vision, RMSNorm for prefix/expert).
    pub pre_norm: RowNorm<'a>,
    /// Optional trailing normalization after the residual add (e.g. `vision_final_norm` on layer 11).
    pub trailing_norm: Option<RowNorm<'a>>,
    /// `true` for gated SwiGLU/GeGLU (`q_up` is `[2*f, d_pad]`: gate then up);
    /// `false` for non-gated MLP (`q_up` is `[f, d_pad]`, e.g. SmolVLA vision GELU).
    pub gated: bool,
    /// Activation applied to gate (gated) or up output (non-gated).
    pub act: &'a dyn Activation,
    /// Two-plane ratio (`256.0` typically).
    pub plane_k: f32,
    /// Activation quantization multiplier before the up/gate-up projection.
    pub inv_in: f32,
    /// Activation quantization multiplier before the down projection.
    pub inv_down: f32,
    /// Up / gate-up INT8 weights (`[f, d_pad]` or `[2*f, d_pad]`), per-row scales, and optional bias.
    pub q_up: &'a [i8],
    pub s_up: &'a [f32],
    pub b_up: Option<&'a [f32]>,
    /// Down INT8 weights (`[d_pad, f]`), per-row scales, and optional bias.
    pub q_down: &'a [i8],
    pub s_down: &'a [f32],
    pub b_down: Option<&'a [f32]>,
    /// Single-plane input quantization when `true`, two-plane when `false`.
    pub one_plane_in: bool,
    /// Single-plane down quantization when `true`, two-plane when `false`.
    pub one_plane_down: bool,
    /// Use 1-table fast rsqrt in normalization.
    pub fast_rsqrt: bool,
    /// Weight bit widths `[up, down]` (8, 7, 6, 5, 4, or 2).
    pub wbits: [u8; 2],
}

/// Fused image normalization + `vision_patch` linear (with bias) + optional `vision_pos` residual add.
///
/// Flat FP32 `INPUT`:
/// - `[0 .. rows * k_pad)`: raw unnormalized patch pixels (e.g. `[0, 255]`, border `0.0`);
/// - `[rows * k_pad .. rows * (k_pad + n_pad))` when `has_pos_residual`: `vision_pos` slice.
///
/// Computes `x_norm = raw * img_scale + img_bias` on-device (for SmolVLA: `2.0 / 255.0`, `-1.0`),
/// runs the quantized linear projection with hardware bias, and adds `vision_pos` on-device.
#[allow(clippy::too_many_arguments)]
pub fn vla_patch_embed_graph(
    rows: usize,
    k_pad: usize,
    n_pad: usize,
    img_scale: f32,
    img_bias: f32,
    proj: Projection<'_>,
    has_pos_residual: bool,
    one_plane: bool,
    plane_k: f32,
    wbits: u8,
) -> Result<NpuGraph, TargetError> {
    if rows == 0 {
        return unsupported("vla_patch_embed requires at least 1 row");
    }
    if !img_scale.is_finite() || !img_bias.is_finite() || !plane_k.is_finite() || plane_k <= 0.0 {
        return Err(TargetError::Invalid("vla_patch_embed requires finite scale/bias and positive plane_k".into()));
    }
    proj.check(k_pad, n_pad, one_plane && rows >= 2)?;

    let total_in = rows * k_pad + if has_pos_residual { rows * n_pad } else { 0 };
    let mut g = GraphBuilder::new(rows * n_pad);
    g.set_total_input(total_in)?;
    let out = g.output();

    let x_norm = g.alloc_f32(rows * k_pad)?;
    emit_input_affine_f32(&mut g, 0, rows * k_pad, img_scale, img_bias, x_norm)?;
    emit_linear_f32_rows(&mut g, x_norm, rows, k_pad, n_pad, proj, one_plane, plane_k, wbits, out)?;

    if has_pos_residual {
        let res_base = rows * k_pad;
        for (from, ch) in chunks(rows * n_pad) {
            g.input_add_slice(units(4 * (res_base + from)), out.slice(from, ch), out.slice(from, ch))?;
        }
    }
    g.finish()
}

/// Fused optional multi-row normalization (LayerNorm or RMSNorm) + quantized row linear with bias.
///
/// Covers `vision_XX_{qkv,up}` (LayerNorm), `prefix_XX_{qkv,up}` (RMSNorm), `expert_XX_{qkv,q,up}`
/// (RMSNorm with `logical_d=720, k_pad=768`), `action_out` (final RMSNorm + `768 -> 64` linear + bias),
/// and plain bias-fused linears (`norm = None`: `action_in`, `time_in`, `time_out`, `vision_connector`,
/// `expert_XX_{k,v}`).
#[allow(clippy::too_many_arguments)]
pub fn vla_norm_linear_rows_graph(
    rows: usize,
    k_pad: usize,
    n_pad: usize,
    norm: Option<RowNorm<'_>>,
    proj: Projection<'_>,
    one_plane: bool,
    plane_k: f32,
    fast_rsqrt: bool,
    wbits: u8,
) -> Result<NpuGraph, TargetError> {
    vla_grouped_norm_linear_rows_graph(rows, k_pad, n_pad, k_pad, norm, proj, one_plane, plane_k, fast_rsqrt, wbits)
}

/// Normalize groups of channels independently before one projection per row.
/// Qwen3-VL's main merger normalizes each patch before concatenating four patches.
#[allow(clippy::too_many_arguments)]
pub fn vla_grouped_norm_linear_rows_graph(
    rows: usize,
    k_pad: usize,
    n_pad: usize,
    norm_group: usize,
    norm: Option<RowNorm<'_>>,
    proj: Projection<'_>,
    one_plane: bool,
    plane_k: f32,
    fast_rsqrt: bool,
    wbits: u8,
) -> Result<NpuGraph, TargetError> {
    if rows == 0 {
        return unsupported("vla_norm_linear_rows requires at least 1 row");
    }
    if !plane_k.is_finite() || plane_k <= 0.0 {
        return Err(TargetError::Invalid("vla_norm_linear_rows requires positive finite plane_k".into()));
    }
    if let Some(n) = norm {
        if norm_group == 0 || !k_pad.is_multiple_of(norm_group) || !norm_group.is_multiple_of(LANES) {
            return Err(TargetError::Invalid(format!("invalid normalization group {norm_group} for K={k_pad}")));
        }
        n.check(norm_group)?;
    }
    proj.check(k_pad, n_pad, one_plane && rows >= 2)?;

    let mut g = GraphBuilder::new(rows * n_pad);
    g.set_fast_rsqrt(fast_rsqrt);
    g.set_total_input(rows * k_pad)?;
    let out = g.output();

    let x = g.alloc_f32(rows * k_pad)?;
    for (from, ch) in chunks(rows * k_pad) {
        g.input_copy_slice(units(4 * from), ch, 1.0, x.slice(from, ch))?;
    }
    if let Some(n) = norm {
        emit_row_norm(&mut g, x, rows * (k_pad / norm_group), norm_group, n, x)?;
    }
    emit_linear_f32_rows(&mut g, x, rows, k_pad, n_pad, proj, one_plane, plane_k, wbits, out)?;
    g.finish()
}

/// Fused quantized row linear (with bias) + residual add (+ optional trailing LayerNorm/RMSNorm).
///
/// Flat FP32 `INPUT`: `[x_in (rows * k_pad) | residual (rows * d_pad)]`.
/// Covers `vision_XX_{o,down}` (with `trailing_norm = Some(vision_final_norm)` on `vision_11_down`),
/// `prefix_XX_{o,down}`, and `expert_XX_{o,down}`.
#[allow(clippy::too_many_arguments)]
pub fn vla_linear_residual_rows_graph(
    rows: usize,
    k_pad: usize,
    d_pad: usize,
    proj: Projection<'_>,
    trailing_norm: Option<RowNorm<'_>>,
    one_plane: bool,
    plane_k: f32,
    fast_rsqrt: bool,
    wbits: u8,
) -> Result<NpuGraph, TargetError> {
    if rows == 0 {
        return unsupported("vla_linear_residual_rows requires at least 1 row");
    }
    if !plane_k.is_finite() || plane_k <= 0.0 {
        return Err(TargetError::Invalid("vla_linear_residual_rows requires positive finite plane_k".into()));
    }
    if let Some(n) = trailing_norm {
        n.check(d_pad)?;
    }
    proj.check(k_pad, d_pad, one_plane && rows >= 2)?;

    let mut g = GraphBuilder::new(rows * d_pad);
    g.set_fast_rsqrt(fast_rsqrt);
    g.set_total_input(rows * (k_pad + d_pad))?;
    let out = g.output();

    let x = g.alloc_f32(rows * k_pad)?;
    for (from, ch) in chunks(rows * k_pad) {
        g.input_copy_slice(units(4 * from), ch, 1.0, x.slice(from, ch))?;
    }
    emit_linear_f32_rows(&mut g, x, rows, k_pad, d_pad, proj, one_plane, plane_k, wbits, out)?;

    let res_base = rows * k_pad;
    for (from, ch) in chunks(rows * d_pad) {
        g.input_add_slice(units(4 * (res_base + from)), out.slice(from, ch), out.slice(from, ch))?;
    }
    if let Some(post) = trailing_norm {
        emit_row_norm(&mut g, out, rows, d_pad, post, out)?;
    }
    g.finish()
}

/// Fused multi-row pre-norm + FFN (gated SwiGLU/GeGLU or non-gated GELU, with biases) + residual
/// add (+ optional trailing norm for `vision_11_ffn`).
///
/// Flat FP32 `INPUT`: `[rows * d_pad]`. Reads the original input again from `INPUT` for the
/// residual add so `x` does not occupy scratch DRAM during the FFN.
pub fn vla_norm_ffn_residual_rows_graph(m: &VlaFfnRows<'_>) -> Result<NpuGraph, TargetError> {
    let (d_pad, f, rows) = (m.d_pad, m.f, m.rows);
    if rows < 2 {
        return unsupported(format!("vla_norm_ffn_residual_rows requires rows >= 2, got {rows}"));
    }
    if !(2 * LANES..=MAX_SUM_WIDTH).contains(&d_pad) || !d_pad.is_multiple_of(LANES) {
        return unsupported(format!("vla_norm_ffn_residual_rows d_pad={d_pad} (64-aligned in 128..={MAX_SUM_WIDTH})"));
    }
    if !(2 * LANES..=32768).contains(&f) || !f.is_multiple_of(LANES) {
        return unsupported(format!("vla_norm_ffn_residual_rows f={f} (64-aligned in 128..=32768)"));
    }
    let chunk = m.chunk.min(f);
    let tail = f % chunk;
    if chunk < 2 * LANES || !chunk.is_multiple_of(LANES) || (tail != 0 && tail < 2 * LANES) {
        return unsupported(format!("vla_norm_ffn_residual_rows invalid chunk={chunk} for f={f}"));
    }
    if !m.plane_k.is_finite()
        || m.plane_k <= 0.0
        || !m.inv_in.is_finite()
        || m.inv_in <= 0.0
        || !m.inv_down.is_finite()
        || m.inv_down <= 0.0
    {
        return Err(TargetError::Invalid("vla_norm_ffn_residual_rows requires positive finite scales".into()));
    }
    m.pre_norm.check(d_pad)?;
    if let Some(post) = m.trailing_norm {
        post.check(d_pad)?;
    }
    let up_rows = if m.gated { 2 * f } else { f };
    if m.q_up.len() != up_rows * d_pad
        || m.s_up.len() != up_rows
        || m.b_up.is_some_and(|b| b.len() != up_rows)
        || m.q_down.len() != d_pad * f
        || m.s_down.len() != d_pad
        || m.b_down.is_some_and(|b| b.len() != d_pad)
    {
        return Err(TargetError::Invalid(format!(
            "vla_norm_ffn_residual_rows weight shapes do not match d_pad={d_pad}, f={f}, gated={}",
            m.gated
        )));
    }

    let mut g = GraphBuilder::new(rows * d_pad);
    g.set_fast_rsqrt(m.fast_rsqrt);
    g.set_total_input(rows * d_pad)?;
    let out = g.output();

    // 1. Copy input -> scratch, apply pre_norm, quantize to blocked INT8, free FP32 scratch.
    let x_buf = g.alloc_f32(rows * d_pad)?;
    for (from, ch) in chunks(rows * d_pad) {
        g.input_copy_slice(units(4 * from), ch, 1.0, x_buf.slice(from, ch))?;
    }
    emit_row_norm(&mut g, x_buf, rows, d_pad, m.pre_norm, x_buf)?;
    let in_planes = if m.one_plane_in { 1 } else { 2 };
    let x_q = quantize_f32_to_blocks(&mut g, x_buf, rows, d_pad, m.inv_in, 0.0, m.one_plane_in, m.plane_k)?;
    let x_blocks = Blocks { at: x_q.at, k: d_pad, pixels: in_planes * rows, input: false };

    // 2. Chunked up / gate-up -> activation -> blocked INT8 down input.
    let down_planes = if m.one_plane_down { 1 } else { 2 };
    let down_q = g.alloc_i8(down_planes * rows * f)?;
    let b_up = plane_bias(m.b_up, up_rows, in_planes, m.plane_k);
    for c0 in (0..f).step_by(chunk) {
        let c = chunk.min(f - c0);
        let ac = rows * c;
        let qc = Blocks { at: down_q.at + units(c0 * down_planes * rows), k: c, pixels: down_planes * rows, input: false };
        let p_buf = g.alloc_f32(ac)?;
        if m.gated {
            let g_buf = g.alloc_f32(ac)?;
            let u_buf = g.alloc_f32(ac)?;
            emit_blocks_linear_rows(
                &mut g,
                x_blocks,
                rows,
                c,
                (&m.q_up[c0 * d_pad..(c0 + c) * d_pad], &m.s_up[c0..c0 + c], &b_up[c0..c0 + c]),
                m.one_plane_in,
                m.plane_k,
                m.wbits[0],
                g_buf,
            )?;
            emit_blocks_linear_rows(
                &mut g,
                x_blocks,
                rows,
                c,
                (&m.q_up[(f + c0) * d_pad..(f + c0 + c) * d_pad], &m.s_up[f + c0..f + c0 + c], &b_up[f + c0..f + c0 + c]),
                m.one_plane_in,
                m.plane_k,
                m.wbits[0],
                u_buf,
            )?;
            let act_tmp = g.alloc_f32(ELEMENTWISE_CHUNK.min(ac))?;
            for (from, ch) in chunks(ac) {
                let t = act_tmp.slice(0, ch);
                m.act.emit(&mut g, g_buf.slice(from, ch), t)?;
                g.binary(Binary::Mul, t, u_buf.slice(from, ch), p_buf.slice(from, ch))?;
            }
            g.free(act_tmp)?;
            g.free(u_buf)?;
            g.free(g_buf)?;
        } else {
            let u_buf = g.alloc_f32(ac)?;
            emit_blocks_linear_rows(
                &mut g,
                x_blocks,
                rows,
                c,
                (&m.q_up[c0 * d_pad..(c0 + c) * d_pad], &m.s_up[c0..c0 + c], &b_up[c0..c0 + c]),
                m.one_plane_in,
                m.plane_k,
                m.wbits[0],
                u_buf,
            )?;
            if matches!(rows, 80 | 112)
                && c == 512
                && !m.one_plane_down
                && m.plane_k == 256.
                && let Some(tables) = m.act.tables()
            {
                pack_frame_rows(&mut g, u_buf, rows, c, m.inv_down, qc, Some(&tables))?;
                g.free(u_buf)?;
                g.free(p_buf)?;
                continue;
            }
            for (from, ch) in chunks(ac) {
                m.act.emit(&mut g, u_buf.slice(from, ch), p_buf.slice(from, ch))?;
            }
            g.free(u_buf)?;
        }
        quantize_f32_into_blocks(&mut g, p_buf, rows, c, m.inv_down, 0.0, m.one_plane_down, m.plane_k, qc)?;
        g.free(p_buf)?;
    }
    g.free(x_q)?;

    // 3. Down projection (with hardware bias).
    let down_blocks = Blocks { at: down_q.at, k: f, pixels: down_planes * rows, input: false };
    let b_down = plane_bias(m.b_down, d_pad, down_planes, m.plane_k);
    emit_blocks_linear_rows(&mut g, down_blocks, rows, d_pad, (m.q_down, m.s_down, &b_down), m.one_plane_down, m.plane_k, m.wbits[1], out)?;
    g.free(down_q)?;

    // 4. Residual add with original INPUT[0..rows * d_pad] + optional trailing norm.
    for (from, ch) in chunks(rows * d_pad) {
        g.input_add_slice(units(4 * from), out.slice(from, ch), out.slice(from, ch))?;
    }
    if let Some(post) = m.trailing_norm {
        emit_row_norm(&mut g, out, rows, d_pad, post, out)?;
    }
    g.finish()
}

/// Fused `[1, k_pad]` robot state normalization `(x - mean) / divisor` + `state_proj` linear + bias.
///
/// `mean` and `divisor` have length `state_dim <= k_pad` (`state_dim = 6, k_pad = 64` for SmolVLA).
/// Padded input lanes `state_dim..k_pad` are zeroed on-device via `inv_div[state_dim..k_pad] = 0.0`.
#[allow(clippy::too_many_arguments)]
pub fn vla_state_proj_graph(
    k_pad: usize,
    n_pad: usize,
    mean: &[f32],
    divisor: &[f32],
    proj: Projection<'_>,
    one_plane: bool,
    plane_k: f32,
    wbits: u8,
) -> Result<NpuGraph, TargetError> {
    if mean.is_empty() || mean.len() != divisor.len() || mean.len() > k_pad {
        return Err(TargetError::Invalid(format!("state mean/divisor length ({}/{}) must be in 1..={k_pad}", mean.len(), divisor.len())));
    }
    if mean.iter().any(|v| !v.is_finite()) || divisor.iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return Err(TargetError::Invalid("state mean must be finite and divisor positive finite".into()));
    }
    if !plane_k.is_finite() || plane_k <= 0.0 {
        return Err(TargetError::Invalid("vla_state_proj requires positive finite plane_k".into()));
    }
    proj.check(k_pad, n_pad, false)?;

    let mut neg_mean = vec![0.0f32; k_pad];
    let mut inv_div = vec![0.0f32; k_pad];
    for i in 0..mean.len() {
        neg_mean[i] = -mean[i];
        inv_div[i] = 1.0 / divisor[i];
    }

    let mut g = GraphBuilder::new(n_pad);
    g.set_total_input(k_pad)?;
    let out = g.output();
    let x = g.alloc_f32(k_pad)?;
    g.input_copy_slice(0, k_pad, 1.0, x)?;
    g.add_const(x, &neg_mean, x)?;
    g.mul_const_vec(x, &inv_div, x)?;
    g.weight_bits(wbits)?;
    proj.project(&mut g, x, plane_k, one_plane, out)?;
    g.weight_bits(8)?;
    g.finish()
}

// --- shared internal emitters (single-PE, distinct weight ranges, store-closed layers) ----------

/// Read `ch` FP32 values from `INPUT[src_unit..]` and store `scale * x + bias` to `dst` in `OUTPUT`.
fn emit_input_affine_f32(g: &mut GraphBuilder, src_unit: u32, ch: usize, scale: f32, bias: f32, dst: Tensor) -> Result<(), TargetError> {
    if dst.int8 || dst.input || dst.ch != ch || !ch.is_multiple_of(LANES) {
        return Err(TargetError::Invalid(format!("input affine destination {dst:?} must be FP32 of {ch} channels")));
    }
    for (from, n) in chunks(ch) {
        let u = units(4 * n);
        let layer = g.next_layer();
        // Prefetch FP32 slice from INPUT -> SRAM bank 1 (`prefetch-input`).
        let mut pf = Command::default();
        pf.set(120, NONE4);
        pf.set(125, 0);
        pf.set_halves(134, m1a::DMA, u);
        pf.set(135, u);
        pf.set(136, src_unit + units(4 * from));
        pf.set(137, u);
        pf.set(138, sram(1));
        pf.set(205, NONE4);
        g.push(pf, layer);

        // Single-PE SRAM affine `scale * x + bias` (bank 1 -> bank 6).
        let mut aff = GraphBuilder::sram_op(0x80, u, 1, NO_EVENT, 6);
        aff.set_f32(17, scale);
        aff.set_f32(18, bias);
        g.push(aff, layer);

        // Store bank 6 -> OUTPUT[dst.at + units(4 * from)], closing the layer.
        emit_store_f32_1pe(g, layer, n, u, dst.at + units(4 * from), 6);
    }
    Ok(())
}

/// Multi-row single-PE RMSNorm or LayerNorm on `[rows, d_pad]` FP32 tensors in `OUTPUT`.
/// Batches 16 rows per layer whenever `16 * (d_pad / 16) <= BANK_UNITS` (`d_pad <= 2048`),
/// falling back to 1 row per layer for trailing rows or wider tensors.
fn emit_row_norm(g: &mut GraphBuilder, src: Tensor, rows: usize, d_pad: usize, norm: RowNorm<'_>, dst: Tensor) -> Result<(), TargetError> {
    norm.check(d_pad)?;
    if src.int8 || dst.int8 || src.input || dst.input || src.ch != rows * d_pad || dst.ch != rows * d_pad {
        return Err(TargetError::Invalid(format!("row norm tensors {src:?} -> {dst:?} must be FP32 [{rows}, {d_pad}]")));
    }
    if d_pad > MAX_SUM_WIDTH {
        let RowNorm::Layer { gamma, beta, eps } = norm else { unreachable!() };
        for start in (0..rows * d_pad).step_by(d_pad) {
            g.layernorm(src.slice(start, d_pad), gamma, beta, eps, dst.slice(start, d_pad))?;
        }
        return Ok(());
    }
    let u_row = units(4 * d_pad);
    let max_batch = if 16 * u_row <= BANK_UNITS { 16 } else { 1 };

    let mut gamma_pad = vec![0.0f32; d_pad];
    match norm {
        RowNorm::Rms { gamma, .. } => gamma_pad[..gamma.len()].copy_from_slice(gamma),
        RowNorm::Layer { gamma, .. } => gamma_pad.copy_from_slice(gamma),
    }

    let mut row0 = 0;
    while row0 < rows {
        let batch = if rows - row0 >= max_batch { max_batch } else { 1 };
        let src_slice = src.slice(row0 * d_pad, batch * d_pad);
        let dst_slice = dst.slice(row0 * d_pad, batch * d_pad);
        match norm {
            RowNorm::Rms { logical_d, eps, .. } => {
                emit_rmsnorm_batch(g, src_slice, batch, d_pad, logical_d, &gamma_pad, eps, dst_slice);
            }
            RowNorm::Layer { beta, eps, .. } => {
                emit_layernorm_batch(g, src_slice, batch, d_pad, &gamma_pad, beta, eps, dst_slice);
            }
        }
        row0 += batch;
    }
    Ok(())
}

/// Flat FP32 activation using an offline-supplied piecewise-linear table.
pub fn vla_activation_graph(width: usize, act: &dyn Activation) -> Result<NpuGraph, TargetError> {
    if !(LANES..=4 * ELEMENTWISE_CHUNK).contains(&width) || !width.is_multiple_of(LANES) {
        return unsupported(format!("unsupported VLA activation width {width}"));
    }
    let mut g = GraphBuilder::new(width);
    g.set_total_input(width)?;
    let x = g.alloc_f32(width.min(ELEMENTWISE_CHUNK))?;
    let out = g.output();
    for (from, n) in chunks(width) {
        g.input_copy_slice(units(4 * from), n, 1.0, x.slice(0, n))?;
        act.emit(&mut g, x.slice(0, n), out.slice(from, n))?;
    }
    if g.weight.is_empty() {
        g.constant(&[0.0; LANES]);
    }
    g.finish()
}

/// Emit one single-PE layer computing RMSNorm for `batch` (`1` or `16`) rows of `d_pad` floats.
#[allow(clippy::too_many_arguments)]
fn emit_rmsnorm_batch(
    g: &mut GraphBuilder,
    src: Tensor,
    batch: usize,
    d_pad: usize,
    logical_d: usize,
    gamma_pad: &[f32],
    eps: f32,
    dst: Tensor,
) {
    debug_assert!(matches!(batch, 1 | 16));
    let u_row = units(4 * d_pad);
    let u_all = u_row * batch as u32;
    let layer = g.next_layer();

    // Distinct weight copy per fetch so the packer sees disjoint weight ranges.
    let gamma_off = g.constant(gamma_pad);
    emit_prefetch_vec_1pe(g, layer, src.at, u_all, 1, gamma_off, u_row);

    // Bank 1 holds x, bank 4 holds gamma. Square x -> bank 6.
    g.push(GraphBuilder::sram_op(0xa0, u_all, 1, NO_EVENT, 6), layer);

    // Row-wise sum of squares -> bank 0 (1 unit holds up to 16 row sums).
    emit_sum_1pe(g, layer, d_pad as u32, batch as u32, 6, 0);

    // mean_sq + eps -> bank 2 (dividing by logical_d for exact padded RMSNorm).
    let mut mean = GraphBuilder::sram_op(0x80, 1, 0, NO_EVENT, 2);
    mean.set_f32(17, 1.0 / logical_d as f32);
    mean.set_f32(18, eps);
    g.push(mean, layer);

    if g.fast_rsqrt {
        rsqrt::emit_fast(g, layer, eps);
    } else {
        rsqrt::emit(g, layer);
    }

    // Broadcast multiply x (bank 1) * inv_rms (bank 0) -> bank 6.
    let mut bcast = GraphBuilder::sram_op(0x8080, u_all, 1, 0, 6);
    bcast.set(75, (1 << 24) | (u_row << 16) | d_pad as u32);
    g.push(bcast, layer);

    // Repeat-row multiply norm (bank 6) * gamma (bank 4) -> bank 1.
    let mut mul = GraphBuilder::sram_op(0x8080, u_all, 6, 4, 1);
    mul.set(87, 1);
    mul.set_halves(88, u_row, 0);
    mul.set_halves(89, batch as u32, 0);
    g.push(mul, layer);

    emit_store_f32_1pe(g, layer, batch * d_pad, u_all, dst.at, 1);
}

/// Emit one single-PE layer computing LayerNorm for `batch` (`1` or `16`) rows of `d_pad` floats.
#[allow(clippy::too_many_arguments)]
fn emit_layernorm_batch(
    g: &mut GraphBuilder,
    src: Tensor,
    batch: usize,
    d_pad: usize,
    gamma: &[f32],
    beta: Option<&[f32]>,
    eps: f32,
    dst: Tensor,
) {
    debug_assert!(matches!(batch, 1 | 16));
    let u_row = units(4 * d_pad);
    let u_all = u_row * batch as u32;
    let layer = g.next_layer();

    let gamma_off = g.constant(gamma);
    emit_prefetch_vec_1pe(g, layer, src.at, u_all, 1, gamma_off, u_row);
    if let Some(b) = beta {
        let beta_off = g.constant(b);
        emit_prefetch_const_1pe(g, layer, beta_off, u_row, 5);
    }

    // 1. Row-wise mean: sum(x) -> bank 0, mean = sum / d_pad -> bank 2.
    emit_sum_1pe(g, layer, d_pad as u32, batch as u32, 1, 0);
    let mut mean = GraphBuilder::sram_op(0x80, 1, 0, NO_EVENT, 2);
    mean.set_f32(17, 1.0 / d_pad as f32);
    mean.set_f32(18, 0.0);
    g.push(mean, layer);

    // 2. Center: centered = x (bank 1) - mean (bank 2) -> bank 3 (kept live across rsqrt).
    let mut sub = GraphBuilder::sram_op(0xC080, u_all, 1, 2, 3);
    sub.set(75, (1 << 24) | (u_row << 16) | d_pad as u32);
    g.push(sub, layer);

    // 3. Variance + eps: centered^2 -> bank 6, sum -> bank 0, var + eps -> bank 2.
    g.push(GraphBuilder::sram_op(0xa0, u_all, 3, NO_EVENT, 6), layer);
    emit_sum_1pe(g, layer, d_pad as u32, batch as u32, 6, 0);
    let mut var = GraphBuilder::sram_op(0x80, 1, 0, NO_EVENT, 2);
    var.set_f32(17, 1.0 / d_pad as f32);
    var.set_f32(18, eps);
    g.push(var, layer);

    // 4. inv_std -> bank 0 (clobbers only banks 0, 2, 6; banks 3, 4, 5 remain intact).
    if g.fast_rsqrt {
        rsqrt::emit_fast(g, layer, eps);
    } else {
        rsqrt::emit(g, layer);
    }

    // 5. Normalize: centered (bank 3) * inv_std (bank 0) -> bank 6.
    let mut bcast = GraphBuilder::sram_op(0x8080, u_all, 3, 0, 6);
    bcast.set(75, (1 << 24) | (u_row << 16) | d_pad as u32);
    g.push(bcast, layer);

    // 6. Affine: norm * gamma (+ beta) -> bank 1, then store.
    if beta.is_some() {
        let mut mul = GraphBuilder::sram_op(0x8080, u_all, 6, 4, 3);
        mul.set(87, 1);
        mul.set_halves(88, u_row, 0);
        mul.set_halves(89, batch as u32, 0);
        g.push(mul, layer);

        let mut add = GraphBuilder::sram_op(0x4080, u_all, 3, 5, 1);
        add.set(87, 1);
        add.set_halves(88, u_row, 0);
        add.set_halves(89, batch as u32, 0);
        g.push(add, layer);
    } else {
        let mut mul = GraphBuilder::sram_op(0x8080, u_all, 6, 4, 1);
        mul.set(87, 1);
        mul.set_halves(88, u_row, 0);
        mul.set_halves(89, batch as u32, 0);
        g.push(mul, layer);
    }

    emit_store_f32_1pe(g, layer, batch * d_pad, u_all, dst.at, 1);
}

/// Quantize `src` (`rows * k_pad` FP32 in `OUTPUT`) into a newly allocated blocked INT8 tensor,
/// freeing `src`.
#[allow(clippy::too_many_arguments)]
fn quantize_f32_to_blocks(
    g: &mut GraphBuilder,
    src: Tensor,
    rows: usize,
    k_pad: usize,
    inv: f32,
    off: f32,
    one_plane: bool,
    plane_k: f32,
) -> Result<Tensor, TargetError> {
    let planes = if one_plane { 1 } else { 2 };
    let q_raw = g.alloc_i8(planes * rows * k_pad)?;
    let dst = Blocks { at: q_raw.at, k: k_pad, pixels: planes * rows, input: false };
    quantize_f32_into_blocks(g, src, rows, k_pad, inv, off, one_plane, plane_k, dst)?;
    g.free(src)?;
    Ok(q_raw)
}

// Keep the optional 32-piece activation, its scaled output and
// both plane conversions in SRAM. Only the blocked codes leave it.
fn pack_frame_rows(
    g: &mut GraphBuilder,
    src: Tensor,
    rows: usize,
    k_pad: usize,
    inv: f32,
    dst: Blocks,
    tables: Option<&[Pwl; 3]>,
) -> Result<(), TargetError> {
    let batch = ELEMENTWISE_CHUNK / k_pad;
    for first in (0..rows).step_by(batch) {
        let n = batch.min(rows - first);
        let l = g.next_layer();
        let len = units(4 * n * k_pad);
        let at = src.at + units(first * 4 * k_pad);
        super::step_a::emit_prefetch_output_1pe(g, l, Some((at, len, 0)), None);
        let source = if let Some(tables) = tables {
            for (pw, bank) in tables.iter().zip([2, 3, 4]) {
                pw.check()?;
                let mut cmd = GraphBuilder::sram_op(0x1080, len, 0, NO_EVENT, bank);
                pw.write(&mut cmd);
                g.push(cmd, l);
            }
            super::step_a::emit_sram_bin_1pe(g, l, 0x4080, len, 2, 3, 5);
            super::step_a::emit_sram_bin_1pe(g, l, 0x4080, len, 5, 4, 6);
            6
        } else {
            0
        };
        let mut scale = GraphBuilder::sram_op(0x80, len, source, NO_EVENT, 1);
        scale.set_f32(17, inv);
        g.push(scale, l);
        let hi = dst.at + first as u32;
        super::device_core::camera::pack(g, l, k_pad as u32, n as u32, 1, dst.pixels as u32, [hi, hi + rows as u32], [1., 1., 256.]);
    }
    Ok(())
}

/// Quantize `src` (`rows * k_pad` FP32 in `OUTPUT`) into blocked INT8 `dst` (does not free `src`).
#[allow(clippy::too_many_arguments)]
fn quantize_f32_into_blocks(
    g: &mut GraphBuilder,
    src: Tensor,
    rows: usize,
    k_pad: usize,
    inv: f32,
    off: f32,
    one_plane: bool,
    plane_k: f32,
    dst: Blocks,
) -> Result<(), TargetError> {
    if one_plane {
        return g.convert_rows(src, rows, (inv, off), dst, 0);
    }
    // Camera frame tiles. Scale before splitting, as on the general
    // two-plane path. Consume the high codes again before reusing SRAM.
    if matches!(rows, 80 | 112) && matches!(k_pad, 512 | 1024) && plane_k == 256. && off == 0. {
        return pack_frame_rows(g, src, rows, k_pad, inv, dst, None);
    }
    let total = rows * k_pad;
    if inv != 1.0 {
        for (from, ch) in chunks(total) {
            g.scale(src.slice(from, ch), inv, src.slice(from, ch))?;
        }
    }
    g.convert_rows(src, rows, (1.0, 0.0), dst, 0)?;
    let r = g.alloc_f32(total)?;
    let cc = ELEMENTWISE_CHUNK.min(total);
    let dq_buf = g.alloc_f32(cc)?;
    let h_buf = g.alloc_i8(QUANT_CHUNK.min(cc))?;
    let id = Pwl::linear(1.0);
    for (from, ch) in chunks(total) {
        let xc = src.slice(from, ch);
        let dq = dq_buf.slice(0, ch);
        for (at, n) in chunks_of(ch, QUANT_CHUNK) {
            let h = h_buf.slice(0, n);
            g.quant_act(xc.slice(at, n), &id, h, None)?;
            g.dequant(h, -1.0, 0.0, dq.slice(at, n))?;
        }
        g.binary(Binary::Add, xc, dq, r.slice(from, ch))?;
    }
    g.free(h_buf)?;
    g.free(dq_buf)?;
    g.convert_rows(r, rows, (plane_k, 0.0), dst, rows)?;
    g.free(r)
}

/// Run a quantized linear over blocked INT8 `x_blocks` (`rows` or `2*rows` pixels) -> FP32 `out`.
#[allow(clippy::too_many_arguments)]
fn emit_blocks_linear_rows(
    g: &mut GraphBuilder,
    x_blocks: Blocks,
    rows: usize,
    n_pad: usize,
    weights: (&[i8], &[f32], &[f32]),
    one_plane: bool,
    plane_k: f32,
    wbits: u8,
    out: Tensor,
) -> Result<(), TargetError> {
    g.weight_bits(wbits)?;
    if one_plane {
        g.linear_rows(x_blocks, (0, rows), weights, out)?;
        return g.weight_bits(8);
    }
    let lo = g.alloc_f32(rows * n_pad)?;
    if g.linear_rows_split(x_blocks, (0, 2 * rows), weights, (out, Some((rows, lo)))).is_err() {
        g.linear_rows(x_blocks, (0, rows), weights, out)?;
        g.linear_rows(x_blocks, (rows, rows), weights, lo)?;
    }
    g.weight_bits(8)?;
    let inv_k = 1.0 / plane_k;
    for (from, ch) in chunks(rows * n_pad) {
        g.binary_scaled(Binary::Add, out.slice(from, ch), 1.0, lo.slice(from, ch), inv_k, out.slice(from, ch))?;
    }
    g.free(lo)
}

/// Consume FP32 scratch `x` (`rows * k_pad` in `OUTPUT`) and run quantized linear -> `out` (`rows * n_pad`).
#[allow(clippy::too_many_arguments)]
fn emit_linear_f32_rows(
    g: &mut GraphBuilder,
    x: Tensor,
    rows: usize,
    k_pad: usize,
    n_pad: usize,
    proj: Projection<'_>,
    one_plane: bool,
    plane_k: f32,
    wbits: u8,
    out: Tensor,
) -> Result<(), TargetError> {
    if rows == 1 {
        g.weight_bits(wbits)?;
        proj.project(g, x, plane_k, one_plane, out)?;
        return g.weight_bits(8);
    }
    let q_raw = quantize_f32_to_blocks(g, x, rows, k_pad, proj.inv, proj.off, one_plane, plane_k)?;
    let planes = if one_plane { 1 } else { 2 };
    let b = plane_bias(proj.b, n_pad, planes, plane_k);
    if n_pad >= 2 * LANES {
        let blocks = Blocks { at: q_raw.at, k: k_pad, pixels: planes * rows, input: false };
        emit_blocks_linear_rows(g, blocks, rows, n_pad, (proj.q, proj.s, &b), one_plane, plane_k, wbits, out)?;
        return g.free(q_raw);
    }
    // Narrow output (N == 64, e.g. SmolVLA `action_out`): `m1a::batch::linear_commands` handles
    // `N == 64` for `1..=128` pixels using the same `[K/64][pixels][64]` blocked INT8 layout.
    let pixels = planes * rows;
    if pixels > 128 {
        return unsupported(format!("narrow linear N={n_pad} over {pixels} pixels (at most 128)"));
    }
    let prev_decode = g.decode_tiles;
    g.decode_tiles = true;
    g.weight_bits(wbits)?;
    if one_plane {
        g.linear(q_raw, rows, proj.q, proj.s, &b, out)?;
    } else {
        let pair = g.alloc_f32(2 * rows * n_pad)?;
        g.linear(q_raw, 2 * rows, proj.q, proj.s, &b, pair)?;
        let inv_k = 1.0 / plane_k;
        for (from, ch) in chunks(rows * n_pad) {
            g.binary_scaled(Binary::Add, pair.slice(from, ch), 1.0, pair.slice(rows * n_pad + from, ch), inv_k, out.slice(from, ch))?;
        }
        g.free(pair)?;
    }
    g.weight_bits(8)?;
    g.decode_tiles = prev_decode;
    g.free(q_raw)
}

fn emit_prefetch_vec_1pe(g: &mut GraphBuilder, layer: u32, src_at: u32, u_src: u32, src_bank: u32, weight_off: u32, u_weight: u32) {
    let mut c = Command::default();
    c.set(120, NONE4);
    c.set(125, 0x40);
    c.set(130, m1a::DMA);
    c.set_halves(131, u_weight, u_weight);
    c.set(132, weight_off);
    c.set(133, sram(4));
    c.set_halves(134, DMA_INT8_IN, u_src);
    c.set(135, u_src);
    c.set(136, src_at);
    c.set(137, u_src);
    c.set(138, sram(src_bank));
    c.set(205, NONE4);
    g.push(c, layer);
}

fn emit_prefetch_const_1pe(g: &mut GraphBuilder, layer: u32, off: u32, u: u32, bank: u8) {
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

fn emit_sum_1pe(g: &mut GraphBuilder, layer: u32, width: u32, rows: u32, src: u8, dst: u8) {
    let row_u = width.div_ceil(16);
    let out_u = rows.div_ceil(16);
    let mut c = GraphBuilder::sram_op(0, out_u, src, NO_EVENT, dst);
    c.set(121, (4 << 24) | (width << 8) | row_u);
    c.set_halves(122, row_u * rows, rows);
    g.push(c, layer);
}

fn emit_store_f32_1pe(g: &mut GraphBuilder, layer: u32, ch: usize, n_units: u32, dst_at: u32, bank: u8) {
    let mut c = Command::default();
    c.set(0, CLS_STORE);
    c.set_halves(94, ch.max(LANES) as u32, 0);
    c.set(120, NONE4);
    c.set(125, 2);
    store(&mut c, 139, n_units, dst_at, sram(u32::from(bank)));
    c.set(205, NONE4);
    g.push(c, layer);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn action_in_batches_both_planes_by_eight() {
        let q = vec![1; 64 * 768];
        let proj = Projection { q: &q, s: &[0.01; 768], b: Some(&[0.05; 768]), inv: 32.0, off: 0.0 };
        let g = vla_norm_linear_rows_graph(64, 64, 768, None, proj, false, 256.0, false, 8).unwrap();
        let cmds = dxcc_command::decode(&g.rmap).unwrap();
        let macs: Vec<_> = cmds.iter().filter(|c| c.get(0) == crate::m1a::CLS_LINEAR && c.low(99) == 0x0840).collect();
        assert_eq!(macs.len(), 2);
        for c in macs {
            assert_eq!((c.high(99), c.high(94), c.low(95)), (64, 768, 64));
            assert_eq!(c.get(1), 0x2080_2800);
        }
    }

    #[test]
    fn vla_step_a_graphs_pass_m1a_check_at_representative_smolvla_shapes() {
        // Vision patch embed: 16 rows x 768 -> 768 with pos residual.
        let (rows, d, n) = (16usize, 768usize, 768usize);
        let q = vec![1i8; n * d];
        let s = vec![0.01f32; n];
        let b = vec![0.1f32; n];
        let proj = Projection { q: &q, s: &s, b: Some(&b), inv: 32.0, off: 0.0 };
        let g = vla_patch_embed_graph(rows, d, n, 2.0 / 255.0, -1.0, proj, true, true, 256.0, 8).unwrap();
        assert_eq!(g.input.size, 4 * 2 * rows * d);
        assert_eq!(g.output.size, 4 * rows * n);

        // Expert action_out: 64 rows x 720 (padded to 768) -> 64 with RMSNorm + bias.
        let (erows, k_pad, n_pad) = (64usize, 768usize, 64usize);
        let qa = vec![1i8; n_pad * k_pad];
        let sa = vec![0.01f32; n_pad];
        let ba = vec![0.05f32; n_pad];
        let gamma_e = vec![1.0f32; 720];
        let proj_a = Projection { q: &qa, s: &sa, b: Some(&ba), inv: 16.0, off: 0.0 };
        let g = vla_norm_linear_rows_graph(
            erows,
            k_pad,
            n_pad,
            Some(RowNorm::Rms { gamma: &gamma_e, logical_d: 720, eps: 1e-5 }),
            proj_a,
            true,
            256.0,
            false,
            8,
        )
        .unwrap();
        assert_eq!(g.input.size, 4 * erows * k_pad);
        assert_eq!(g.output.size, 4 * erows * n_pad);

        // State projection: 1 row x 64 -> 960 with per-channel state norm + bias.
        let qs = vec![1i8; 960 * 64];
        let ss = vec![0.01f32; 960];
        let bs = vec![0.02f32; 960];
        let proj_s = Projection { q: &qs, s: &ss, b: Some(&bs), inv: 16.0, off: 0.0 };
        let g = vla_state_proj_graph(64, 960, &[0.1; 6], &[2.0; 6], proj_s, false, 256.0, 8).unwrap();
        assert_eq!(g.input.size, 4 * 64);
        assert_eq!(g.output.size, 4 * 960);
    }
}
