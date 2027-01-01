// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Step-A vision encoder graph builders fusing cheap host operations into neighbouring linear
//! projections so NPU launch counts do not grow:
//! - [`vision_patch_graph`]: image normalization (`scale * x + offset`) + patch linear + bias +
//!   optional position-embedding add;
//! - [`vision_norm_linear_graph`]: LayerNorm (including `D = 4096` 2-half SRAM) or RMSNorm +
//!   quantized linear projection + bias (`vXX_qkv`, `vXX_fc1`, `d0..2_fc1`, `embed_proj`);
//! - [`vision_linear_res_graph`]: linear projection + bias + optional post-norm + residual add
//!   (`vXX_proj` / `vXX_o`, `vXX_fc2` / `vXX_down`).
//!
//! Every emitted non-linear command is single-PE (`w205 = NONE4`), uses distinct weight ranges
//! per constant fetch, closes every layer with a store (`w125 = 2`), and passes `m1a_check::check`,
//! `m1a_check::unverified`, and `dxcc-sim`.

use super::{GraphBuilder, MAX_SUM_WIDTH, Projection, Pwl, Tensor, chunks, combine, plane_bias, split_planes_into};
use crate::m1a::{LANES, units, unsupported};
use crate::{NpuGraph, PACKED_RGB, TargetError, TensorLayout};

/// Project a native 32x32 packed RGB still. The formatter centers byte codes
/// exactly on-device. Weights and bias include the static RGB affine and patch
/// routing, so this reads the original interleaved camera bytes.
pub fn vision_packed_rgb_patch_graph(output: usize, projection: Projection<'_>) -> Result<NpuGraph, TargetError> {
    const SIDE: usize = 32;
    const INPUT: usize = SIDE * SIDE * 3;
    projection.check(INPUT, output, false)?;
    let mut g = GraphBuilder::new(output);
    g.input = Some((INPUT, INPUT));
    g.input_layout = Some(TensorLayout {
        shape_encoded: vec![1, SIDE, SIDE, 3],
        align_unit: LANES,
        transpose: None,
        size: INPUT,
        name_encoded: "%arg0",
        region: "INPUT",
        formatted: PACKED_RGB,
    });
    let codes = g.alloc_i8(INPUT)?;
    super::openpilot::emit_byte_convert_1pe(&mut g, SIDE as u32, SIDE as u32, 0, codes.at);
    let out = g.output();
    let bias = plane_bias(projection.b, output, 1, 1.0);
    g.linear(codes, 1, projection.q, projection.s, &bias, out)?;
    g.finish()
}

/// Convert packed RGB8 to centered samples, resize the vertical axis with
/// antialiased bicubic coefficients, and arrange 16x16 patches in 2x2 merge
/// order. Each patch row has 48 live values and 16 unused values.
pub fn vision_rgb_frame_graph(height: usize, width: usize, resized_height: usize) -> Result<NpuGraph, TargetError> {
    if !(32..=1024).contains(&height)
        || !(64..=1024).contains(&width)
        || !width.is_multiple_of(64)
        || !(32..=1024).contains(&resized_height)
        || !resized_height.is_multiple_of(32)
        || resized_height * width > 2048 * 16 * 16
    {
        return unsupported("RGB frame geometry requires aligned width and at most 2048 patches");
    }
    let row = width * 3;
    let input = height * row;
    let patches = resized_height * width / 256;
    let mut g = GraphBuilder::new(patches * 1024);
    g.input = Some((input, input));
    g.input_layout = Some(TensorLayout {
        shape_encoded: vec![1, height, width, 3],
        align_unit: LANES,
        transpose: None,
        size: input,
        name_encoded: "%arg0",
        region: "INPUT",
        formatted: PACKED_RGB,
    });
    g.constant(&[0.0; 16]);
    let samples = g.alloc_f32(input)?;
    let packed = g.alloc_i8(row)?;
    for y in 0..height {
        super::openpilot::emit_byte_convert_1pe(&mut g, 1, width as u32, units(y * row), packed.at);
        g.dequant(packed, 1.0, 0.0, samples.slice(y * row, row))?;
    }

    let raster = if height == resized_height {
        samples
    } else {
        let filtered = g.alloc_f32(resized_height * row)?;
        let sum = g.alloc_f32(row)?;
        let scale = height as f64 / resized_height as f64;
        let support = scale.max(1.0);
        for y in 0..resized_height {
            let center = (y as f64 + 0.5) * scale - 0.5;
            let low = ((center - 2.0 * support).ceil() as isize).max(0) as usize;
            let high = ((center + 2.0 * support).floor() as usize).min(height - 1);
            let weights: Vec<_> = (low..=high)
                .map(|i| {
                    let x = ((i as f64 - center) / support).abs();
                    if x < 1.0 { ((1.5 * x - 2.5) * x) * x + 1.0 } else { ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0 }
                })
                .collect();
            let normalization: f64 = weights.iter().sum();
            g.scale(samples.slice(low * row, row), (weights[0] / normalization) as f32, sum)?;
            for (offset, weight) in weights.into_iter().enumerate().skip(1) {
                if weight != 0.0 {
                    g.binary_scaled(
                        super::Binary::Add,
                        sum,
                        1.0,
                        samples.slice((low + offset) * row, row),
                        (weight / normalization) as f32,
                        sum,
                    )?;
                }
            }
            g.quant_act(sum, &Pwl::linear(1.0), packed, None)?;
            g.dequant(packed, 1.0, 0.0, filtered.slice(y * row, row))?;
        }
        filtered
    };

    let out = g.output();
    let mut patch = 0;
    for ty in (0..resized_height).step_by(32) {
        for tx in (0..width).step_by(32) {
            for (dy, dx) in [(0, 0), (0, 16), (16, 0), (16, 16)] {
                for lane in 0..16 {
                    let src = (ty + dy + lane) * row + (tx + dx) * 3;
                    let dest = out.slice(patch * 1024 + lane * 64, 64);
                    // FP32 transfers are 16-value aligned. Widen to 64 lanes
                    // within the same raster row and put any shift in SRAM.
                    let start = src.min((ty + dy + lane + 1) * row - 64);
                    let shift = src - start;
                    let layer = g.next_layer();
                    super::step_a::emit_prefetch_output_1pe(&mut g, layer, Some((raster.at + units(4 * start), 4, 1)), None);
                    if shift != 0 {
                        super::step_a::emit_copy_1pe(
                            &mut g,
                            layer,
                            1,
                            3,
                            3,
                            crate::m1a::sram(1) + units(4 * shift),
                            3,
                            crate::m1a::sram(2),
                        );
                        super::step_a::emit_copy_1pe(&mut g, layer, 1, 1, 1, crate::m1a::sram(1), 1, crate::m1a::sram(2) + 3);
                    }
                    // The fourth lane group is ignored by the patch matrix.
                    super::step_a::emit_store_1pe(&mut g, layer, crate::m1a::CLS_STORE, 64, 4, dest.at, if shift == 0 { 1 } else { 2 });
                }
                patch += 1;
            }
        }
    }
    g.finish()
}

/// Sum three position-table rows with disjoint active frequency lanes.
pub fn vision_mrope_graph(width: usize) -> Result<NpuGraph, TargetError> {
    if !matches!(width, 64 | 128) {
        return unsupported("vision M-RoPE width must be 64 or 128");
    }
    let mut g = GraphBuilder::new(width);
    g.set_total_input(3 * width)?;
    g.constant(&[0.0; 16]);
    let out = g.output();
    g.input_copy_slice(0, width, 1.0, out)?;
    g.input_add_slice(units(4 * width), out, out)?;
    g.input_add_slice(units(8 * width), out, out)?;
    g.finish()
}

/// Normalization fused into a Step A vision graph.
#[derive(Clone, Copy, Debug)]
pub enum VisionNorm<'a> {
    /// RMSNorm: `x / sqrt(mean(x^2) + eps) * gamma` (unit weight when `gamma` is `None`).
    Rms { gamma: Option<&'a [f32]>, eps: f32 },
    /// LayerNorm: `((x - mean(x)) / sqrt(var(x) + eps)) * gamma + beta`.
    Layer { gamma: &'a [f32], beta: Option<&'a [f32]>, eps: f32 },
}

/// Scalar affine image normalization fused into [`vision_patch_graph`]: `scale * x + offset`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImageAffine {
    pub scale: f32,
    pub offset: f32,
}

impl ImageAffine {
    /// Pass pixels through unchanged (`x`).
    pub const IDENTITY: Self = Self { scale: 1.0, offset: 0.0 };
    /// Map `[0, 1]` pixels to `[-1, 1]` (`2 * x - 1`, used by Gemma-4 and Qwen3-VL `[0, 1]` inputs).
    pub const UNIT_TO_SIGNED: Self = Self { scale: 2.0, offset: -1.0 };
    /// Map raw `[0, 255]` RGB values to `[-1, 1]` (`(2 / 255) * x - 1`, Qwen3-VL `mean=0.5, std=0.5`).
    pub const U8_TO_SIGNED: Self = Self { scale: 2.0 / 255.0, offset: -1.0 };

    fn check(self) -> Result<(), TargetError> {
        if !self.scale.is_finite() || !self.offset.is_finite() {
            return Err(TargetError::Invalid("image normalization scale and offset must be finite".into()));
        }
        Ok(())
    }
}

fn check_batch_geometry(kind: &str, k: usize, n: usize, rows: usize, one_plane: bool, plane_k: f32) -> Result<usize, TargetError> {
    let planes = if one_plane { 1 } else { 2 };
    let total_pixels = rows.saturating_mul(planes);
    if !(1..=128).contains(&total_pixels) {
        return unsupported(format!("{kind}: rows={rows} with {planes} plane(s) exceeds 128 pixels"));
    }
    if !(LANES..=12288).contains(&k) || !k.is_multiple_of(LANES) {
        return unsupported(format!("{kind}: K={k} (expected 64-aligned in {LANES}..=12288)"));
    }
    if !(LANES..=65472).contains(&n) || !n.is_multiple_of(LANES) {
        return unsupported(format!("{kind}: N={n} (expected 64-aligned in {LANES}..=65472)"));
    }
    if !plane_k.is_finite() || plane_k <= 0.0 {
        return Err(TargetError::Invalid(format!("{kind}: plane_k must be finite and positive")));
    }
    Ok(total_pixels)
}

fn check_norm(norm: VisionNorm<'_>, d: usize) -> Result<(), TargetError> {
    match norm {
        VisionNorm::Rms { gamma, eps } => {
            if !(LANES..=MAX_SUM_WIDTH).contains(&d) || !d.is_multiple_of(LANES) {
                return unsupported(format!("vision RMSNorm width d={d} (expected 64-aligned in {LANES}..={MAX_SUM_WIDTH})"));
            }
            if !eps.is_finite() || eps <= 0.0 {
                return Err(TargetError::Invalid("vision RMSNorm eps must be finite and positive".into()));
            }
            if let Some(g) = gamma
                && (g.len() != d || !g.iter().all(|v| v.is_finite()))
            {
                return Err(TargetError::Invalid("vision RMSNorm gamma must match width and be finite".into()));
            }
        }
        VisionNorm::Layer { gamma, beta, eps } => {
            let ok_width = (LANES..=MAX_SUM_WIDTH).contains(&d) && d.is_multiple_of(LANES)
                || (MAX_SUM_WIDTH < d && d <= 2 * MAX_SUM_WIDTH && d.is_multiple_of(2 * LANES));
            if !ok_width {
                return unsupported(format!(
                    "vision LayerNorm width d={d} (expected 64-aligned <= {MAX_SUM_WIDTH}, or 128-aligned <= {})",
                    2 * MAX_SUM_WIDTH
                ));
            }
            if !eps.is_finite() || eps <= 0.0 {
                return Err(TargetError::Invalid("vision LayerNorm eps must be finite and positive".into()));
            }
            if gamma.len() != d || !gamma.iter().all(|v| v.is_finite()) {
                return Err(TargetError::Invalid("vision LayerNorm gamma must match width and be finite".into()));
            }
            if let Some(b) = beta
                && (b.len() != d || !b.iter().all(|v| v.is_finite()))
            {
                return Err(TargetError::Invalid("vision LayerNorm beta must match width and be finite".into()));
            }
        }
    }
    Ok(())
}

/// Apply `norm` to one FP32 row tensor, optionally folding `scale` into the affine output.
fn emit_norm_row(g: &mut GraphBuilder, x: Tensor, norm: VisionNorm<'_>, scale: f32, out: Tensor) -> Result<(), TargetError> {
    match norm {
        VisionNorm::Rms { gamma, eps } => {
            let scaled: Vec<f32> = match gamma {
                Some(gv) => gv.iter().map(|&v| v * scale).collect(),
                None => vec![scale; x.ch],
            };
            g.rmsnorm(x, &scaled, eps, out)
        }
        VisionNorm::Layer { gamma, beta, eps } => {
            let scaled_g: Vec<f32> = gamma.iter().map(|&v| v * scale).collect();
            let scaled_b: Option<Vec<f32>> = beta.map(|bv| bv.iter().map(|&v| v * scale).collect());
            g.layernorm(x, &scaled_g, scaled_b.as_deref(), eps, out)
        }
    }
}

/// Run a 1-plane or 2-plane linear projection from `x_i8` into `dst` (already sized `rows * n`).
#[allow(clippy::too_many_arguments)]
fn emit_linear_rows(
    g: &mut GraphBuilder,
    x_i8: Tensor,
    rows: usize,
    n: usize,
    proj: Projection<'_>,
    one_plane: bool,
    plane_k: f32,
    wbits: u8,
    dst: Tensor,
) -> Result<(), TargetError> {
    g.weight_bits(wbits)?;
    if one_plane {
        let bias = plane_bias(proj.b, n, 1, 1.0);
        g.linear(x_i8, rows, proj.q, proj.s, &bias, dst)?;
        g.weight_bits(8)?;
        return Ok(());
    }
    let pair = g.alloc_f32(2 * rows * n)?;
    let bias = plane_bias(proj.b, n, 2, plane_k);
    g.linear(x_i8, 2 * rows, proj.q, proj.s, &bias, pair)?;
    g.weight_bits(8)?;
    for r in 0..rows {
        combine(g, pair.slice(2 * r * n, 2 * n), plane_k, dst.row(r, rows))?;
    }
    g.free(pair)
}

/// Add a flat FP32 slice from `INPUT` (starting at `src_unit`) to `b`, storing in `out`,
/// chunked to `ELEMENTWISE_CHUNK` so arbitrarily large `rows * d` tensors are supported.
fn add_input_chunks(g: &mut GraphBuilder, src_unit: u32, b: Tensor, out: Tensor) -> Result<(), TargetError> {
    for (from, ch) in chunks(b.ch) {
        g.input_add_slice(src_unit + units(4 * from), b.slice(from, ch), out.slice(from, ch))?;
    }
    Ok(())
}

/// Fused Step-A patch graph: image normalization + patch linear projection + bias + optional
/// position-embedding add.
///
/// - Flat FP32 `INPUT`: `[raw_pixels (rows * k) | pos_embed (rows * d, when add_pos)]`.
/// - Flat FP32 `OUTPUT`: `[rows * d]` (`patch(affine(pixels)) + bias + pos_embed`).
/// - In 1-plane mode, `affine` folds directly into the INT8 input conversion with zero extra commands.
#[allow(clippy::too_many_arguments)]
pub fn vision_patch_graph(
    k: usize,
    d: usize,
    rows: usize,
    affine: ImageAffine,
    proj: Projection<'_>,
    add_pos: bool,
    one_plane: bool,
    plane_k: f32,
    wbits: u8,
) -> Result<NpuGraph, TargetError> {
    let total_pixels = check_batch_geometry("vision_patch", k, d, rows, one_plane, plane_k)?;
    affine.check()?;
    proj.check(k, d, one_plane)?;

    let eff_inv = affine.scale * proj.inv;
    let eff_off = affine.offset * proj.inv + proj.off;
    if !eff_inv.is_finite() || !eff_off.is_finite() {
        return Err(TargetError::Invalid("vision_patch effective scale/offset is non-finite".into()));
    }

    let pix_elems = rows * k;
    let out_elems = rows * d;
    let total_in = if add_pos { pix_elems + out_elems } else { pix_elems };

    let mut g = GraphBuilder::new(out_elems);
    g.decode_tiles = total_pixels > 2;
    g.set_total_input(total_in)?;

    let x_i8 = g.alloc_i8(total_pixels * k)?;
    if one_plane {
        g.convert_input(0, k, rows, eff_inv, eff_off, x_i8)?;
    } else {
        let row_buf = g.alloc_f32(k)?;
        let off_vec = (eff_off != 0.0).then(|| vec![eff_off; k]);
        for r in 0..rows {
            g.input_copy_slice(units(4 * r * k), k, eff_inv, row_buf)?;
            if let Some(ov) = &off_vec {
                g.add_const(row_buf, ov, row_buf)?;
            }
            split_planes_into(&mut g, row_buf, plane_k, x_i8, 2 * r, 2 * rows)?;
        }
        g.free(row_buf)?;
    }

    let out = g.output();
    if add_pos {
        let lin_out = g.alloc_f32(out_elems)?;
        emit_linear_rows(&mut g, x_i8, rows, d, proj, one_plane, plane_k, wbits, lin_out)?;
        g.free(x_i8)?;
        add_input_chunks(&mut g, units(4 * pix_elems), lin_out, out)?;
        g.free(lin_out)?;
    } else {
        emit_linear_rows(&mut g, x_i8, rows, d, proj, one_plane, plane_k, wbits, out)?;
        g.free(x_i8)?;
    }
    g.finish()
}

/// Fused Step-A norm + linear graph: LayerNorm (including `D = 4096`) or RMSNorm + linear
/// projection + bias add (`vXX_qkv`, `vXX_fc1`, `d0..2_fc1`, `m_fc1`, `embed_proj`).
///
/// - Flat FP32 `INPUT`: `[rows * d]`.
/// - Flat FP32 `OUTPUT`: `[rows * n]` (`proj(norm(x)) + bias`).
#[allow(clippy::too_many_arguments)]
pub fn vision_norm_linear_graph(
    d: usize,
    n: usize,
    rows: usize,
    norm: VisionNorm<'_>,
    proj: Projection<'_>,
    one_plane: bool,
    plane_k: f32,
    fast_rsqrt: bool,
    wbits: u8,
) -> Result<NpuGraph, TargetError> {
    let total_pixels = check_batch_geometry("vision_norm_linear", d, n, rows, one_plane, plane_k)?;
    check_norm(norm, d)?;
    proj.check(d, n, one_plane)?;

    let mut g = GraphBuilder::new(rows * n);
    g.decode_tiles = total_pixels > 2;
    g.set_fast_rsqrt(fast_rsqrt);
    g.set_total_input(rows * d)?;

    let x_i8 = g.alloc_i8(total_pixels * d)?;
    let row_buf = g.alloc_f32(d)?;
    let pwl = Pwl { icpt: [proj.off; 16], ..Pwl::linear(1.0) };

    for r in 0..rows {
        g.input_copy_slice(units(4 * r * d), d, 1.0, row_buf)?;
        emit_norm_row(&mut g, row_buf, norm, proj.inv, row_buf)?;
        if one_plane {
            let plane = if rows == 1 { None } else { Some((r, rows)) };
            g.quant_act(row_buf, &pwl, x_i8, plane)?;
        } else {
            split_planes_into(&mut g, row_buf, plane_k, x_i8, 2 * r, 2 * rows)?;
        }
    }
    g.free(row_buf)?;

    let out = g.output();
    emit_linear_rows(&mut g, x_i8, rows, n, proj, one_plane, plane_k, wbits, out)?;
    g.free(x_i8)?;
    g.finish()
}

/// Fused Step-A linear + optional post-norm + residual add graph (`vXX_proj` / `vXX_o`,
/// `vXX_fc2` / `vXX_down`).
///
/// - Flat FP32 `INPUT`: `[x (rows * k) | residual (rows * d)]`.
/// - Flat FP32 `OUTPUT`: `[rows * d]` (`residual + post_norm?(proj(x) + bias)`).
#[allow(clippy::too_many_arguments)]
pub fn vision_linear_res_graph(
    k: usize,
    d: usize,
    rows: usize,
    proj: Projection<'_>,
    post_norm: Option<VisionNorm<'_>>,
    one_plane: bool,
    plane_k: f32,
    fast_rsqrt: bool,
    wbits: u8,
) -> Result<NpuGraph, TargetError> {
    let total_pixels = check_batch_geometry("vision_linear_res", k, d, rows, one_plane, plane_k)?;
    if let Some(norm) = post_norm {
        check_norm(norm, d)?;
    }
    proj.check(k, d, one_plane)?;

    let x_elems = rows * k;
    let out_elems = rows * d;

    let mut g = GraphBuilder::new(out_elems);
    g.decode_tiles = total_pixels > 2;
    g.set_fast_rsqrt(fast_rsqrt);
    g.set_total_input(x_elems + out_elems)?;

    let x_i8 = g.alloc_i8(total_pixels * k)?;
    if one_plane {
        g.convert_input(0, k, rows, proj.inv, proj.off, x_i8)?;
    } else {
        let row_k = g.alloc_f32(k)?;
        for r in 0..rows {
            g.input_copy_slice(units(4 * r * k), k, proj.inv, row_k)?;
            split_planes_into(&mut g, row_k, plane_k, x_i8, 2 * r, 2 * rows)?;
        }
        g.free(row_k)?;
    }

    let lin_out = g.alloc_f32(out_elems)?;
    emit_linear_rows(&mut g, x_i8, rows, d, proj, one_plane, plane_k, wbits, lin_out)?;
    g.free(x_i8)?;

    if let Some(norm) = post_norm {
        for r in 0..rows {
            let row = lin_out.row(r, rows);
            emit_norm_row(&mut g, row, norm, 1.0, row)?;
        }
    }

    let out = g.output();
    add_input_chunks(&mut g, units(4 * x_elems), lin_out, out)?;
    g.free(lin_out)?;
    g.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_patch_graph_validates_qwen3vl_and_gemma_shapes() {
        for (k, d, rows, one_plane, add_pos, wbits) in [
            (1536usize, 1024usize, 4usize, true, true, 8u8),
            (1536, 1024, 2, false, true, 8),
            (768, 128, 4, true, true, 6),
            (128, 128, 1, true, false, 8),
        ] {
            let q: Vec<i8> = (0..d * k).map(|i| (((i * 7 + 3) % 63) as i8) - 31).collect();
            let s = vec![0.01f32; d];
            let b = vec![0.05f32; d];
            let proj = Projection { q: &q, s: &s, b: Some(&b), inv: 4.0, off: 0.0 };
            let g = vision_patch_graph(k, d, rows, ImageAffine::UNIT_TO_SIGNED, proj, add_pos, one_plane, 256.0, wbits).unwrap();
            let want_in = rows * k + if add_pos { rows * d } else { 0 };
            assert_eq!(g.input.size, 4 * want_in);
            assert_eq!(g.output.size, 4 * rows * d);
        }
    }

    #[test]
    fn vision_norm_linear_graph_validates_layernorm_including_4096_and_rmsnorm() {
        // Qwen3-VL block LayerNorm(1024), DeepStack merger LayerNorm(4096), and Gemma-4 RMSNorm(128).
        for (d, n, rows, is_ln, one_plane, wbits) in [
            (128usize, 384usize, 4usize, true, true, 8u8),
            (128, 256, 2, true, false, 6),
            (4096, 128, 1, true, true, 8),
            (128, 256, 4, false, true, 8),
        ] {
            let q: Vec<i8> = (0..n * d).map(|i| (((i * 5 + 1) % 63) as i8) - 31).collect();
            let s = vec![0.01f32; n];
            let b = vec![-0.02f32; n];
            let gamma = vec![1.0f32; d];
            let beta = vec![0.1f32; d];
            let norm = if is_ln {
                VisionNorm::Layer { gamma: &gamma, beta: Some(&beta), eps: 1e-6 }
            } else {
                VisionNorm::Rms { gamma: Some(&gamma), eps: 1e-6 }
            };
            let proj = Projection { q: &q, s: &s, b: Some(&b), inv: 4.0, off: 0.0 };
            let g = vision_norm_linear_graph(d, n, rows, norm, proj, one_plane, 256.0, false, wbits).unwrap();
            assert_eq!(g.input.size, 4 * rows * d);
            assert_eq!(g.output.size, 4 * rows * n);
        }
    }

    #[test]
    fn vision_linear_res_graph_validates_with_and_without_post_norm() {
        for (k, d, rows, with_norm, one_plane, wbits) in
            [(128usize, 128usize, 4usize, false, true, 8u8), (256, 128, 2, false, false, 6), (128, 128, 4, true, true, 8)]
        {
            let q: Vec<i8> = (0..d * k).map(|i| (((i * 11 + 2) % 63) as i8) - 31).collect();
            let s = vec![0.01f32; d];
            let b = vec![0.03f32; d];
            let gamma = vec![1.0f32; d];
            let post = with_norm.then_some(VisionNorm::Rms { gamma: Some(&gamma), eps: 1e-6 });
            let proj = Projection { q: &q, s: &s, b: Some(&b), inv: 4.0, off: 0.0 };
            let g = vision_linear_res_graph(k, d, rows, proj, post, one_plane, 256.0, false, wbits).unwrap();
            assert_eq!(g.input.size, 4 * rows * (k + d));
            assert_eq!(g.output.size, 4 * rows * d);
        }
    }
}

/// SmolVLA 640x480 RGB8 to [1024, 3, 16, 16] raw patches. Half-pixel
/// interpolation from 640 to 512 and 480 to 384 has only four phases.
/// Use exact eighths in a shared linear projection, undo the formatter's
/// centering, then filter rows and scatter them into CHW patch order.
pub fn smolvla_camera() -> Result<NpuGraph, TargetError> {
    use super::{Binary, NONE4, step_a};
    use crate::m1a::{CLS_STORE, sram};
    use dxcc_command::Command;
    const K: usize = 640 * 3;
    const N: usize = 512 * 3;
    const INPUT: usize = 480 * K;
    let mut g = GraphBuilder::new(512 * N);
    g.input = Some((INPUT, INPUT));
    g.input_layout = Some(TensorLayout {
        shape_encoded: vec![1, 480, 640, 3],
        align_unit: LANES,
        transpose: None,
        size: INPUT,
        name_encoded: "%arg0",
        region: "INPUT",
        formatted: PACKED_RGB,
    });
    let codes = g.alloc_i8(K)?;
    let rows = g.alloc_f32(480 * N)?;
    let mut q = vec![0i8; K * N];
    for c in 0..3 {
        for x in 0..512 {
            let left = x * 5 / 4;
            let t = (2 * (x % 4) + 1) as i8;
            let at = (c * 512 + x) * K + left * 3 + c;
            q[at] = 8 - t;
            q[at + 3] = t;
        }
    }
    // All row commands bind the same WEIGHT base. Append that payload once.
    let mut packed = None;
    for y in 0..480 {
        super::openpilot::emit_byte_convert_1pe(&mut g, 1, 640, units(y * K), codes.at);
        let (plan, commands) = g.linear_commands(codes, 1, rows.row(y, 480))?;
        if packed.is_none() {
            packed = Some(crate::m1a::pack_weights(&plan, &q, &[0.125; N], &[128.; N])?);
        }
        g.linear_layer();
        g.cmds.extend(commands);
    }
    g.weight = packed.unwrap();
    let out = g.output();
    for i in 0..16 {
        g.scale(rows.slice(0, 8 * N), 0., out.slice(i * 8 * N, 8 * N))?;
    }
    let line = g.alloc_f32(N)?;
    for y in 0..384 {
        let first = y * 5 / 4;
        let t = (2 * (y % 4) + 1) as f32 / 8.;
        g.binary_scaled(Binary::Add, rows.row(first, 480), 1. - t, rows.row(first + 1, 480), t, line)?;
        for c in 0..3 {
            let layer = g.next_layer();
            step_a::emit_prefetch_output_1pe(&mut g, layer, Some((line.at + (32 * c) as u32, 32, 1)), None);
            // One 16-pixel segment per horizontal patch. Advance by a
            // complete patch in DRAM but by only 16 samples in SRAM.
            let mut cmd = Command::default();
            cmd.set(0, CLS_STORE);
            cmd.set_halves(94, 768, 0);
            cmd.set(120, NONE4);
            cmd.set(125, 2);
            cmd.set_halves(139, 0x4000 | 32, 1);
            cmd.set(140, 48);
            cmd.set(141, out.at + (((128 + y) / 16) * 32 * 48 + c * 16 + y % 16) as u32);
            cmd.set(142, 1);
            cmd.set(143, sram(1));
            cmd.set(205, NONE4);
            g.push(cmd, layer);
        }
    }
    g.finish()
}
