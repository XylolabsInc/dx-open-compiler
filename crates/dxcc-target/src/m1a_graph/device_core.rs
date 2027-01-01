// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
//! Versioned FP32 resident vector kernels. Arithmetic is performed by the M1A vector unit.

pub mod attention;
pub mod camera;
pub mod flow;
pub mod kda;
pub mod mla;
pub mod tts;

use super::step_a::{
    argmax_f32, emit_copy_1pe, emit_prefetch_output_1pe, emit_sram_bin_1pe, emit_store_1pe, emit_sum_1pe, emit_weight_to_output,
};
use super::{Binary, CLS_STORE, GraphBuilder, LANES, NO_EVENT, NONE4, NpuGraph, Pwl, TargetError, Tensor, m1a, sram, unsupported};
use dxcc_command::Command;

#[derive(Clone, Copy, Debug)]
pub enum VectorOp {
    Rotary,
    Dot,
    Sum,
    Max,
    MaskedExp,
    Reciprocal,
    Winner,
    ShardWinner,
}

pub fn vector_graph(op: VectorOp, width: usize) -> Result<NpuGraph, TargetError> {
    if matches!(op, VectorOp::Winner) {
        return super::step_a::resident_winner_graph(width);
    }
    if matches!(op, VectorOp::ShardWinner) {
        return super::step_a::shard_winner_graph(width);
    }
    if !(LANES..=2048).contains(&width) || !width.is_multiple_of(LANES) {
        return unsupported(format!("resident vector width {width}, expected a multiple of 64 in 64..=2048"));
    }
    if matches!(op, VectorOp::Rotary) {
        return rotary_graph(width);
    }
    let reduction = matches!(op, VectorOp::Dot | VectorOp::Sum | VectorOp::Max);
    let two_inputs = matches!(op, VectorOp::Dot | VectorOp::MaskedExp);
    let mut g = GraphBuilder::new(if reduction { LANES } else { width });
    let input = g.input_f32(if two_inputs { 2 * width } else { width })?;
    let a = g.alloc_f32(width)?;
    g.scale(input.slice(0, width), 1.0, a)?;
    let out = g.output();
    match op {
        VectorOp::Dot | VectorOp::MaskedExp => {
            let b = g.alloc_f32(width)?;
            g.scale(input.slice(width, width), 1.0, b)?;
            if matches!(op, VectorOp::Dot) {
                g.binary(Binary::Mul, a, b, a)?;
                sum(&mut g, a, out);
            } else {
                exp(&mut g, a, out)?;
                g.binary(Binary::Mul, out, b, out)?;
            }
        }
        VectorOp::Sum => sum(&mut g, a, out),
        VectorOp::Max => reduce_max(&mut g, a, out)?,
        VectorOp::Reciprocal => reciprocal(&mut g, a, out)?,
        VectorOp::Rotary | VectorOp::Winner | VectorOp::ShardWinner => unreachable!(),
    }
    finish(g)
}

fn finish(mut g: GraphBuilder) -> Result<NpuGraph, TargetError> {
    // Runtime DXNN v9 readers require a nonempty WEIGHT section.
    if g.weight.is_empty() {
        g.constant(&[0.0; LANES]);
    }
    g.finish()
}

/// A D-word input row followed by [cos(D/2), sin(D/2)], taken from an immutable
/// table. Rotary partners are D/2 channels apart. V does not use this graph.
fn rotary_graph(width: usize) -> Result<NpuGraph, TargetError> {
    rotary_heads_graph(width, 1)
}

/// Rotate each head of a flat FP32 row using a single trailing cos/sin row.
pub fn rotary_heads_graph(width: usize, heads: usize) -> Result<NpuGraph, TargetError> {
    if !matches!(width, 64 | 128) {
        return unsupported(format!("half-pair rotary width {width}, expected 64 or 128"));
    }
    if !(1..=64).contains(&heads) {
        return unsupported(format!("half-pair rotary head count {heads}, expected 1..=64"));
    }
    let channels = width * heads;
    let mut g = GraphBuilder::new(channels);
    let input = g.input_f32(channels + width)?;
    let x = g.alloc_f32(width)?;
    let table = g.alloc_f32(width)?;
    g.scale(input.slice(channels, width), 1.0, table)?;
    for head in 0..heads {
        g.scale(input.slice(head * width, width), 1.0, x)?;
        let dest = g.output().slice(head * width, width);
        emit_rotary_head(&mut g, x, table, dest);
    }
    finish(g)
}

fn emit_rotary_head(g: &mut GraphBuilder, x: Tensor, table: Tensor, dest: Tensor) {
    let half = x.units() / 2;
    let layer = g.next_layer();
    emit_prefetch_output_1pe(g, layer, Some((x.at, 2 * half, 1)), Some((table.at, 2 * half, 2)));
    emit_copy_1pe(g, layer, 1, half, half, sram(1) + half, half, sram(3));
    emit_copy_1pe(g, layer, 1, half, half, sram(2) + half, half, sram(4));
    emit_sram_bin_1pe(g, layer, 0x8080, half, 1, 2, 5);
    emit_sram_bin_1pe(g, layer, 0x8080, half, 3, 4, 6);
    emit_sram_bin_1pe(g, layer, 0xc080, half, 5, 6, 7);
    emit_sram_bin_1pe(g, layer, 0x8080, half, 3, 2, 5);
    emit_sram_bin_1pe(g, layer, 0x8080, half, 1, 4, 6);
    emit_sram_bin_1pe(g, layer, 0x4080, half, 5, 6, 8);
    emit_copy_1pe(g, layer, 1, half, half, sram(8), half, sram(7) + half);
    emit_store_1pe(g, layer, CLS_STORE, x.ch, 2 * half, dest.at, 7);
}

/// Reduce into lane zero and initialize the entire 64-word result.
fn sum(g: &mut GraphBuilder, x: Tensor, out: Tensor) {
    let layer = g.next_layer();
    emit_prefetch_output_1pe(g, layer, Some((x.at, x.units(), 1)), None);
    // Clear the padding in the result bank itself. An immediate SRAM
    // copy can read the previous contents before a long sum completes.
    let mut zero = GraphBuilder::sram_op(0x80, 4, 1, NO_EVENT, 2);
    zero.set_f32(17, 0.0);
    g.push(zero, layer);
    emit_sum_1pe(g, layer, x.ch as u32, 1, 1, 2);
    emit_store_1pe(g, layer, CLS_STORE, LANES, 4, out.at, 2);
}

fn reduce_max(g: &mut GraphBuilder, scores: Tensor, out: Tensor) -> Result<(), TargetError> {
    // Select one operand directly. Adding ReLU(a-b) to b loses precision
    // when b is a masked sentinel and a is close to zero.
    let pick_a = Pwl { breaks: [0.0; 15], slope: [0.0; 16], icpt: std::array::from_fn(|i| f32::from(i != 0)) };
    let pick_b = Pwl { icpt: pick_a.icpt.map(|x| 1.0 - x), ..pick_a.clone() };
    let mut cur = scores;
    while cur.ch > LANES {
        let half = (cur.ch / (2 * LANES)) * LANES;
        let remainder = cur.ch - 2 * half;
        let a = cur.slice(0, half);
        let b = cur.slice(half, half);
        let diff = g.alloc_f32(half)?;
        let selected_b = g.alloc_f32(half)?;
        let next = g.alloc_f32(half + remainder)?;
        let selected_a = next.slice(0, half);
        g.binary_scaled(Binary::Add, a, 1.0, b, -1.0, diff)?;
        g.act_mul(diff, &pick_a, a, selected_a)?;
        g.act_mul(diff, &pick_b, b, selected_b)?;
        g.binary(Binary::Add, selected_a, selected_b, selected_a)?;
        if remainder > 0 {
            g.scale(cur.slice(2 * half, remainder), 1.0, next.slice(half, remainder))?;
        }
        g.free(diff)?;
        g.free(selected_b)?;
        if cur.at != scores.at {
            g.free(cur)?;
        }
        cur = next;
    }
    argmax_f32(g, cur, out)?;
    if cur.at != scores.at {
        g.free(cur)?;
    }
    Ok(())
}

fn interpolate(breaks: [f32; 15], f: impl Fn(f32) -> f32, lower: (f32, f32), upper: f32) -> Pwl {
    let mut pwl = Pwl { breaks, slope: [0.0; 16], icpt: [0.0; 16] };
    (pwl.slope[0], pwl.icpt[0]) = lower;
    pwl.icpt[15] = upper;
    for (i, pair) in breaks.windows(2).enumerate() {
        let (a, b) = (pair[0], pair[1]);
        let slope = (f(b) - f(a)) / (b - a);
        pwl.slope[i + 1] = slope;
        pwl.icpt[i + 1] = f(a) - a * slope;
    }
    pwl
}

fn exp_eighth() -> Pwl {
    interpolate(
        [-16., -12., -9., -7., -5.5, -4.25, -3.25, -2.5, -1.875, -1.375, -1., -0.6875, -0.4375, -0.1875, 0.],
        |x| (x / 8.0).exp(),
        (0.0, 0.0),
        1.0,
    )
}

/// Exp of a max-normalized logit, selected on [-16, 0]. Values below -16
/// are dropped. Three device squares restore the range of the fitted exp(x/8).
pub(super) fn exp(g: &mut GraphBuilder, x: Tensor, out: Tensor) -> Result<(), TargetError> {
    g.act(x, &exp_eighth(), out)?;
    for _ in 0..3 {
        g.binary(Binary::Mul, out, out, out)?;
    }
    Ok(())
}

/// The denominator is zero for an empty row, otherwise in [1, 2048].
/// Refine the piecewise seed twice using r <- r(2 - x*r).
pub(super) fn reciprocal(g: &mut GraphBuilder, x: Tensor, out: Tensor) -> Result<(), TargetError> {
    reciprocal_bounded(g, x, out, 2048.0)
}

fn reciprocal_bounded(g: &mut GraphBuilder, x: Tensor, out: Tensor, upper: f32) -> Result<(), TargetError> {
    let knots = std::array::from_fn(|i| 2f32.powf(upper.log2() * i as f32 / 14.0));
    let pwl = interpolate(knots, f32::recip, (1.0, 0.0), 1.0 / upper);
    let neg_x = g.alloc_f32(x.ch)?;
    g.scale(x, -1.0, neg_x)?;
    let seed = g.alloc_f32(x.ch)?;
    let work = g.alloc_f32(x.ch)?;
    g.act(x, &pwl, seed)?;
    for i in 0..2 {
        g.binary(Binary::Mul, neg_x, seed, work)?;
        g.add_const(work, &vec![2.0; x.ch], work)?;
        g.binary(Binary::Mul, seed, work, if i == 0 { seed } else { out })?;
    }
    g.free(work)?;
    g.free(seed)?;
    g.free(neg_x)
}

/// Score a pre-scaled logit row with a rebound, immutable Gumbel row. The
/// temperature is fixed when the graph is exported. Winner selection consumes
/// these scores on the device.
pub fn draw_graph(noise: &[f32], temperature: f32) -> Result<NpuGraph, TargetError> {
    let width = noise.len();
    if !(64..=2048).contains(&width) || !width.is_multiple_of(LANES) {
        return unsupported(format!("resident draw width {width}, expected a multiple of 64 in 64..=2048"));
    }
    if !temperature.is_finite() || temperature <= 0.0 || noise.iter().any(|value| !value.is_finite()) {
        return Err(TargetError::Invalid("resident draw requires positive finite temperature and finite noise".into()));
    }
    let mut g = GraphBuilder::new(width);
    let input = g.input_f32(width)?;
    let scores = g.alloc_f32(width)?;
    g.scale(input, 1.0, scores)?;
    let row = g.constant(noise);
    let scaled = g.alloc_f32(width)?;
    emit_weight_to_output(&mut g, row, scaled.units(), width, scaled.at, false);
    g.scale(scaled, temperature, scaled)?;
    let out = g.output();
    g.binary(Binary::Add, scores, scaled, out)?;
    finish(g)
}

/// Fused multi-head Q/K per-head RMSNorm + half-pair RoPE in one single-PE graph.
///
/// - `INPUT`: `[1, (heads + kv_heads + 1) * head_dim]` FP32 holding
///   `[Q (heads * head_dim) | K (kv_heads * head_dim) | cos (head_dim/2) | sin (head_dim/2)]`.
/// - `WEIGHT`: `8 * head_dim` bytes holding `[q_norm (head_dim f32) | k_norm (head_dim f32)]`.
///   At runtime, rebind `WEIGHT` per layer to that layer's `[q_norm | k_norm]` row so one
///   compiled graph serves every transformer layer.
/// - `OUTPUT`: `[1, (heads + kv_heads) * head_dim]` FP32 holding
///   `[Q_rot (heads * head_dim) | K_rot (kv_heads * head_dim)]`.
///
/// All commands are single-PE (`w205 = NONE4`), use only verified SRAM vector/copy ops, emit
/// zero linear commands, and pass both `m1a_check::check` and `m1a_check::unverified`.
pub fn qk_norm_rotary_graph(
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    q_norm: &[f32],
    k_norm: &[f32],
    eps: f32,
    fast_rsqrt: bool,
) -> Result<NpuGraph, TargetError> {
    if !matches!(head_dim, 64 | 128) || !(1..=32).contains(&heads) || kv_heads == 0 || kv_heads > 32 || !heads.is_multiple_of(kv_heads) {
        return unsupported(format!("qk_norm_rotary geometry heads={heads}, kv_heads={kv_heads}, head_dim={head_dim}"));
    }
    if q_norm.len() != head_dim
        || k_norm.len() != head_dim
        || !eps.is_finite()
        || eps <= 0.0
        || q_norm.iter().chain(k_norm).any(|v| !v.is_finite())
    {
        return Err(TargetError::Invalid("qk_norm_rotary requires finite positive eps and finite head_dim gammas".into()));
    }

    let total_heads = heads + kv_heads;
    let qk_words = total_heads * head_dim;
    let u = (head_dim / 16) as u32;
    let half = u / 2;

    let mut g = GraphBuilder::new(qk_words);
    g.set_total_input(qk_words + head_dim)?;
    let mut weight = Vec::with_capacity(8 * head_dim);
    for &v in q_norm.iter().chain(k_norm) {
        weight.extend_from_slice(&v.to_le_bytes());
    }
    g.weight = weight;

    let q_gamma = g.alloc_f32(head_dim)?;
    let k_gamma = g.alloc_f32(head_dim)?;
    let rope_buf = g.alloc_f32(head_dim)?;

    // Fetch each WEIGHT slice once so weight ranges never overlap, and stage [cos | sin] from INPUT.
    emit_weight_to_output(&mut g, 0, u, head_dim, q_gamma.at, false);
    emit_weight_to_output(&mut g, u, u, head_dim, k_gamma.at, false);
    {
        let layer = g.next_layer();
        let mut pf = Command::default();
        pf.set(120, NONE4);
        pf.set_halves(134, m1a::DMA, u);
        pf.set(135, u);
        pf.set(136, (qk_words / 16) as u32);
        pf.set(137, u);
        pf.set(138, sram(1));
        pf.set(205, NONE4);
        g.push(pf, layer);
        emit_store_1pe(&mut g, layer, CLS_STORE, head_dim, u, rope_buf.at, 1);
    }

    for h in 0..total_heads {
        let gamma_buf = if h < heads { q_gamma } else { k_gamma };
        let head_unit_off = (h as u32) * u;
        let layer = g.next_layer();

        // Prefetch head x -> bank 1, gamma -> bank 4, [cos | sin] -> bank 8.
        let mut pf_in = Command::default();
        pf_in.set(120, NONE4);
        pf_in.set_halves(134, m1a::DMA, u);
        pf_in.set(135, u);
        pf_in.set(136, head_unit_off);
        pf_in.set(137, u);
        pf_in.set(138, sram(1));
        pf_in.set(205, NONE4);
        g.push(pf_in, layer);
        emit_prefetch_output_1pe(&mut g, layer, Some((gamma_buf.at, u, 4)), Some((rope_buf.at, u, 8)));

        // Per-head RMSNorm in SRAM: bank 1 (x) -> bank 1 (y = rmsnorm(x, gamma, eps)).
        g.push(GraphBuilder::sram_op(0xa0, u, 1, NO_EVENT, 6), layer);
        emit_sum_1pe(&mut g, layer, head_dim as u32, 1, 6, 0);
        let mut mean = GraphBuilder::sram_op(0x80, 1, 0, NO_EVENT, 2);
        mean.set_f32(17, 1.0 / head_dim as f32);
        mean.set_f32(18, eps);
        g.push(mean, layer);
        if fast_rsqrt {
            super::rsqrt::emit_fast(&mut g, layer, eps);
        } else {
            super::rsqrt::emit(&mut g, layer);
        }
        let mut bcast = GraphBuilder::sram_op(0x8080, u, 1, 0, 6);
        bcast.set(75, (1 << 24) | (u << 16) | head_dim as u32);
        g.push(bcast, layer);
        emit_sram_bin_1pe(&mut g, layer, 0x8080, u, 6, 4, 1);

        // Half-pair RoPE in SRAM: bank 1 = [a | b], bank 8 = [cos | sin] -> bank 7 = [a*cos - b*sin | b*cos + a*sin].
        emit_copy_1pe(&mut g, layer, 1, half, half, sram(1) + half, half, sram(3));
        emit_copy_1pe(&mut g, layer, 1, half, half, sram(8) + half, half, sram(4));
        emit_sram_bin_1pe(&mut g, layer, 0x8080, half, 1, 8, 5);
        emit_sram_bin_1pe(&mut g, layer, 0x8080, half, 3, 4, 6);
        emit_sram_bin_1pe(&mut g, layer, 0xc080, half, 5, 6, 7);
        emit_sram_bin_1pe(&mut g, layer, 0x8080, half, 3, 8, 5);
        emit_sram_bin_1pe(&mut g, layer, 0x8080, half, 1, 4, 6);
        emit_sram_bin_1pe(&mut g, layer, 0x4080, half, 5, 6, 9);
        emit_copy_1pe(&mut g, layer, 1, half, half, sram(9), half, sram(7) + half);
        emit_store_1pe(&mut g, layer, CLS_STORE, head_dim, u, head_unit_off, 7);
    }

    g.free(rope_buf)?;
    g.free(k_gamma)?;
    g.free(q_gamma)?;
    g.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qk_norm_rotary_passes_check_and_unverified() {
        for (heads, kv_heads, head_dim) in [(16usize, 8usize, 128usize), (32, 8, 128), (15, 5, 64)] {
            let qn = vec![1.0f32; head_dim];
            let kn = vec![1.25f32; head_dim];
            let g = qk_norm_rotary_graph(heads, kv_heads, head_dim, &qn, &kn, 1e-6, false).unwrap();
            assert_eq!(g.input.size, 4 * (heads + kv_heads + 1) * head_dim);
            assert_eq!(g.output.size, 4 * (heads + kv_heads) * head_dim);
            assert_eq!(g.weight.len(), 8 * head_dim);
            let cmds = dxcc_command::decode(&g.rmap).unwrap();
            assert!(crate::m1a_check::unverified(&cmds).is_empty(), "qk_norm_rotary({heads},{kv_heads},{head_dim}) triggered unverified()");
        }
        assert!(qk_norm_rotary_graph(16, 8, 96, &[1.0; 96], &[1.0; 96], 1e-6, false).is_err());
        assert!(qk_norm_rotary_graph(16, 3, 128, &[1.0; 128], &[1.0; 128], 1e-6, false).is_err());
    }
}

/// Bind the native channel-last output of monitoring_prep directly to the
/// calibrated monitoring model. Each pixel occupies four 64-byte DMA units.
/// Frame values are finite by construction (u8 conversion and normalization).
pub fn monitoring_pad() -> Result<NpuGraph, TargetError> {
    const PIXELS: usize = 240 * 360;
    let mut g = GraphBuilder::new(PIXELS * 64);
    g.set_total_input(PIXELS * 16)?;
    let out = g.output();
    for start in (0..PIXELS * 64).step_by(8192) {
        g.input_copy_slice(0, 8192, 0., out.slice(start, 8192))?;
    }
    for i in (0..PIXELS).step_by(128) {
        let layer = g.next_layer();
        attention::emit_input(&mut g, layer, i * 16, 128, sram(1));
        let mut cmd = Command::default();
        cmd.set(0, CLS_STORE);
        cmd.set_halves(94, 64, 0);
        cmd.set(120, NONE4);
        cmd.set(125, 2);
        cmd.set_halves(139, 0x4000 | 128, 1);
        cmd.set(140, 4);
        cmd.set(141, out.at + (4 * i) as u32);
        cmd.set(142, 1);
        cmd.set(143, sram(1));
        cmd.set(205, NONE4);
        g.push(cmd, layer);
    }
    finish(g)
}

/// Preserve only the exact high and low token index lanes of Ling's argmax.
pub fn ling_token() -> Result<NpuGraph, TargetError> {
    let mut g = GraphBuilder::new(LANES);
    g.set_total_input(LANES)?;
    let y = g.output();
    g.input_copy_slice(0, LANES, 1., y)?;
    let mut mask = [0.; LANES];
    mask[1..3].fill(1.);
    g.mul_const(y, &mask, y)?;
    finish(g)
}
