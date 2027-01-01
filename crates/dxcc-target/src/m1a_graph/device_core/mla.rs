// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
//! Ling-3.0-tiny MLA, folded U_K and explicit U_V. The cache contains only
//! the shared 512-channel latent and 64 rotated channels per position.
use super::*;
use attention::{broadcast, emit_input};

const ROT: usize = 64 * 64;
const LATENT: usize = 512;
const HEADS: usize = 16;
const N: usize = 128 * HEADS;
const GATE: usize = ROT + HEADS * (LATENT + 64);
const MASK: usize = GATE + 64;
const CACHE: usize = MASK + 64;
const KEYS: usize = CACHE + 64 * LATENT;

// Dot sixteen rows at a time. The destination is one 16-word unit.
fn dots(g: &mut GraphBuilder, layer: u32, width: usize, dest: u32) {
    let units = (width / 16) as u32;
    let mut mul = GraphBuilder::sram_op(0x8080, 16 * units, 1, 2, 3);
    mul.set(87, 1);
    mul.set_halves(88, units, 0);
    mul.set_halves(89, 16, 0);
    g.push(mul, layer);
    emit_sum_1pe(g, layer, width as u32, 16, 3, 4);
    emit_store_1pe(g, layer, CLS_STORE, LANES, 1, dest, 4);
}

fn project(g: &mut GraphBuilder, matrix: usize, vector: usize, width: usize, out: Tensor) {
    for t in 0..4 {
        let layer = g.next_layer();
        emit_input(g, layer, matrix + t * 16 * width, width as u32, sram(1));
        emit_input(g, layer, vector, (width / 16) as u32, sram(2));
        dots(g, layer, width, out.at + t as u32);
    }
}

/// [position rotation, q_a, kv_a, k_pe, gate logits (padded)] ->
/// [q_b input, c, rotated k_pe, sigmoid gates]. The q_b projection
/// can consume the first row before the attention graph runs.
pub fn prepare(q: &[f32], kv: &[f32]) -> Result<NpuGraph, TargetError> {
    if q.len() != 256 || kv.len() != LATENT || !q.iter().chain(kv).all(|x| x.is_finite()) {
        return unsupported("MLA requires finite q_a and kv_a RMSNorm weights");
    }
    let mut g = GraphBuilder::new(896);
    let inp = g.input_f32(ROT + 896)?;
    let out = g.output();
    for (start, scale) in [(0, q), (256, kv)] {
        let y = out.slice(start, scale.len());
        g.scale(inp.slice(ROT + start, scale.len()), 1., y)?;
        g.rmsnorm(y, scale, 1e-6, y)?;
    }
    project(&mut g, 0, ROT + 768, 64, out.slice(768, 64));
    let x = out.slice(832, 64);
    g.scale(inp.slice(ROT + 832, 64), 1., x)?;
    let gate = kda::sigmoid(&mut g, x)?;
    g.scale(gate, 1., x)?;
    finish(g)
}

/// [rotation, q_latent, q_pe, gates, binary mask, c cache, rotated K cache]
/// -> [16 gated heads]. The folded key projection still uses sqrt(128+64).
pub fn attend(uv: &[f32]) -> Result<NpuGraph, TargetError> {
    if uv.len() != N * LATENT || !uv.iter().all(|x| x.is_finite()) {
        return unsupported("MLA requires finite U_V[16,128,512]");
    }
    let mut g = GraphBuilder::new(N);
    let input = g.input_f32(KEYS + 64 * 64)?;
    let out = g.output();
    let mask = g.alloc_f32(64)?;
    g.scale(input.slice(MASK, 64), 1., mask)?;
    let excluded = g.alloc_f32(64)?;
    g.scale(mask, 8192., excluded)?;
    g.add_const(excluded, &[-8192.; 64], excluded)?;
    let gate = g.alloc_f32(64)?;
    g.scale(input.slice(GATE, 64), 1., gate)?;
    let q = g.alloc_f32(64)?;
    let score = g.alloc_f32(64)?;
    let pe = g.alloc_f32(64)?;
    let scalar = g.alloc_f32(64)?;
    let inv = g.alloc_f32(64)?;
    let ctx = g.alloc_f32(LATENT)?;
    let part = g.alloc_f32(LATENT)?;
    let weights = g.alloc_f32(16 * LATENT)?;
    let value_products = g.alloc_f32(16 * LATENT)?;
    for h in 0..HEADS {
        project(&mut g, CACHE, ROT + h * LATENT, LATENT, score);
        project(&mut g, 0, ROT + HEADS * LATENT + h * 64, 64, q);
        for t in 0..4 {
            let layer = g.next_layer();
            emit_input(&mut g, layer, KEYS + 1024 * t, 64, sram(1));
            emit_prefetch_output_1pe(&mut g, layer, Some((q.at, 4, 2)), None);
            dots(&mut g, layer, 64, pe.at + t as u32);
        }
        g.binary(Binary::Add, score, pe, score)?;
        g.scale(score, 192f32.sqrt().recip(), score)?;
        g.binary(Binary::Mul, score, mask, score)?;
        g.binary(Binary::Add, score, excluded, score)?;
        reduce_max(&mut g, score, scalar)?;
        broadcast(&mut g, 0xc080, score, scalar);
        exp(&mut g, score, score)?;
        g.binary(Binary::Mul, score, mask, score)?;
        sum(&mut g, score, scalar);
        reciprocal(&mut g, scalar, inv)?;
        broadcast(&mut g, 0x8080, score, inv);
        for p in (0..64).step_by(16) {
            let dest = if p == 0 { ctx } else { part };
            attention::values(&mut g, LATENT, p, 16, score, dest, Some(value_products), |g, l, pos| {
                emit_input(g, l, CACHE + pos * LATENT, LATENT as u32, sram(1));
            });
            if p != 0 {
                g.binary(Binary::Add, ctx, part, ctx)?;
            }
        }
        for t in 0..8 {
            let at = h * 8 + t;
            let i = g.constant(&uv[at * 8192..(at + 1) * 8192]);
            emit_weight_to_output(&mut g, i, 512, 8192, weights.at, false);
            let layer = g.next_layer();
            emit_prefetch_output_1pe(&mut g, layer, Some((weights.at, 512, 1)), Some((ctx.at, 32, 2)));
            dots(&mut g, layer, LATENT, out.at + at as u32);
        }
    }
    let layer = g.next_layer();
    emit_prefetch_output_1pe(&mut g, layer, Some((out.at, 128, 1)), Some((gate.at, 1, 2)));
    kda::column_mul(&mut g, layer, 1, 2, 3);
    emit_store_1pe(&mut g, layer, CLS_STORE, N, 128, out.at, 3);
    finish(g)
}
