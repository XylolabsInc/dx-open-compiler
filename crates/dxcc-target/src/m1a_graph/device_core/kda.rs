// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
//! Single-token Ling KDA mixer. State is transposed [head, value, key]
//! so one 16-row reduction reads sixteen value channels in parallel.
//! INPUT = [state, three raw QKV rows, q|k|v|f|gate|beta(64 padded)].
//! OUTPUT = [mixed, next state, three newest raw QKV rows].
use super::*;
use crate::m1a_route::sigmoid_tables;

const HEADS: usize = 16;
const D: usize = 128;
const N: usize = HEADS * D;
const QKV: usize = 3 * N;
const STATE: usize = N * D;
const CURRENT: usize = STATE + 3 * QKV;
const U: u32 = (D / 16) as u32;
const TILE: u32 = U * 16;

pub(super) fn sigmoid(g: &mut GraphBuilder, x: Tensor) -> Result<Tensor, TargetError> {
    let out = g.alloc_f32(x.ch)?;
    let tmp = g.alloc_f32(x.ch)?;
    let tables = sigmoid_tables();
    g.act(x, &tables[0], out)?;
    for t in &tables[1..] {
        g.act(x, t, tmp)?;
        g.binary(Binary::Add, out, tmp, out)?;
    }
    g.free(tmp)?;
    Ok(out)
}

fn row_mul(g: &mut GraphBuilder, layer: u32, a: u8, b: u8, dst: u8) {
    let mut op = GraphBuilder::sram_op(0x8080, TILE, a, b, dst);
    op.set(87, 1);
    op.set_halves(88, U, 0);
    op.set_halves(89, 16, 0);
    g.push(op, layer);
}

pub(super) fn column_mul(g: &mut GraphBuilder, layer: u32, a: u8, b: u8, dst: u8) {
    let mut op = GraphBuilder::sram_op(0x8080, TILE, a, b, dst);
    op.set(75, (1 << 24) | (U << 16) | D as u32);
    g.push(op, layer);
}

/// Simultaneously decay the state and predict the values carried by the key.
fn decay_and_read(g: &mut GraphBuilder, s: u32, decay: u32, key: u32, pred: u32) {
    let layer = g.next_layer();
    emit_prefetch_output_1pe(g, layer, Some((s, TILE, 1)), Some((decay, U, 2)));
    row_mul(g, layer, 1, 2, 3);
    emit_store_1pe(g, layer, CLS_STORE, D * 16, TILE, s, 3);
    emit_prefetch_output_1pe(g, layer, Some((key, U, 4)), None);
    row_mul(g, layer, 3, 4, 5);
    emit_sum_1pe(g, layer, D as u32, 16, 5, 6);
    emit_store_1pe(g, layer, CLS_STORE, LANES, 1, pred, 6);
}

fn update_and_read(g: &mut GraphBuilder, ones: u32, s: u32, key: u32, delta: u32, q: u32, out: u32) {
    let layer = g.next_layer();
    emit_prefetch_output_1pe(g, layer, Some((key, U, 1)), Some((delta, 1, 2)));
    emit_prefetch_output_1pe(g, layer, Some((ones, TILE, 5)), None);
    row_mul(g, layer, 5, 1, 3);
    column_mul(g, layer, 3, 2, 4);
    emit_prefetch_output_1pe(g, layer, Some((s, TILE, 5)), Some((q, U, 2)));
    emit_sram_bin_1pe(g, layer, 0x4080, TILE, 5, 4, 6);
    emit_store_1pe(g, layer, CLS_STORE, D * 16, TILE, s, 6);
    row_mul(g, layer, 6, 2, 1);
    emit_sum_1pe(g, layer, D as u32, 16, 1, 3);
    emit_store_1pe(g, layer, CLS_STORE, LANES, 1, out, 3);
}

pub fn mixer(conv: &[f32], a_log: &[f32], dt: &[f32], norm: &[f32]) -> Result<NpuGraph, TargetError> {
    if (conv.len(), a_log.len(), dt.len(), norm.len()) != (4 * QKV, HEADS, N, D)
        || !conv.iter().chain(a_log).chain(dt).chain(norm).all(|x| x.is_finite())
    {
        return unsupported("Ling KDA needs finite [6144,4] taps, 16 log rates, 2048 biases and 128 norm weights");
    }
    let mut g = GraphBuilder::new(N + CURRENT);
    g.set_total_input(CURRENT + 5 * N + LANES)?;
    let output = g.output();
    let state = output.slice(N, STATE);
    let history = output.slice(N + STATE, 3 * QKV);
    let acc = g.alloc_f32(QKV)?;
    let tap = g.alloc_f32(QKV)?;
    for t in 0..4 {
        let offset = (STATE + t * QKV) / 16;
        g.input_copy_slice(offset as u32, QKV, 1., tap)?;
        if t > 0 {
            g.scale(tap, 1., history.slice((t - 1) * QKV, QKV))?;
        }
        let w: Vec<_> = conv.as_chunks::<4>().0.iter().map(|c| c[t]).collect();
        g.mul_const(tap, &w, tap)?;
        if t == 0 {
            g.scale(tap, 1., acc)?;
        } else {
            g.binary(Binary::Add, acc, tap, acc)?;
        }
    }
    g.free(tap)?;
    let sig = sigmoid(&mut g, acc)?;
    g.binary(Binary::Mul, acc, sig, acc)?;
    g.free(sig)?;
    let q = acc.slice(0, N);
    let k = acc.slice(N, N);
    let v = acc.slice(2 * N, N);
    for h in 0..HEADS {
        for (x, gain) in [(q, 1. / D as f32), (k, 1. / (D as f32).sqrt())] {
            let row = x.slice(h * D, D);
            g.rmsnorm(row, &[gain; D], 1e-6 / D as f32, row)?;
        }
    }
    let f = g.alloc_f32(N)?;
    g.input_copy_slice(((CURRENT + 3 * N) / 16) as u32, N, 1., f)?;
    g.add_const(f, dt, f)?;
    let rates: Vec<_> = a_log.iter().flat_map(|v| [v.exp(); D]).collect();
    g.mul_const(f, &rates, f)?;
    let decay = sigmoid(&mut g, f)?;
    g.scale(decay, -5., decay)?;
    exp(&mut g, decay, decay)?;
    g.free(f)?;
    let delta = g.alloc_f32(N)?;
    for h in 0..HEADS {
        let row = state.slice(h * D * D, D * D);
        g.input_copy_slice((h * D * D / 16) as u32, D * D, 1., row)?;
        let offset = h as u32 * U;
        for t in 0..U {
            decay_and_read(&mut g, row.at + t * TILE, decay.at + offset, k.at + offset, delta.at + offset + t);
        }
    }
    g.free(decay)?;
    g.binary_scaled(Binary::Add, v, 1., delta, -1., delta)?;
    let b = g.alloc_f32(LANES)?;
    g.input_copy_slice(((CURRENT + 5 * N) / 16) as u32, LANES, 1., b)?;
    let beta = sigmoid(&mut g, b)?;
    g.free(b)?;
    let layer = g.next_layer();
    emit_prefetch_output_1pe(&mut g, layer, Some((delta.at, TILE, 1)), Some((beta.at, 1, 2)));
    column_mul(&mut g, layer, 1, 2, 3);
    emit_store_1pe(&mut g, layer, CLS_STORE, N, TILE, delta.at, 3);
    g.free(beta)?;
    let ones = g.alloc_f32(N)?;
    g.scale(k, 0., ones)?;
    g.add_const(ones, &[1.; N], ones)?;
    for h in 0..HEADS {
        let offset = h as u32 * U;
        for t in 0..U {
            let at = state.at + (h as u32 * U + t) * TILE;
            update_and_read(&mut g, ones.at, at, k.at + offset, delta.at + offset + t, q.at + offset, output.at + offset + t);
        }
        let y = output.slice(h * D, D);
        g.rmsnorm(y, norm, 1e-6, y)?;
    }
    g.free(ones)?;
    g.free(acc)?;
    g.free(delta)?;
    let gate = g.alloc_f32(N)?;
    g.input_copy_slice(((CURRENT + 4 * N) / 16) as u32, N, 1., gate)?;
    let gain = sigmoid(&mut g, gate)?;
    let mixed = output.slice(0, N);
    g.binary(Binary::Mul, mixed, gain, mixed)?;
    g.free(gate)?;
    g.free(gain)?;
    g.finish()
}
