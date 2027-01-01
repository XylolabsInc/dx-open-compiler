// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
//! SmolVLA-base, ten updates of 50 x 32, six live action channels.
use super::*;

const N: usize = 50 * 32;

/// [50 x 720 projected actions padded to 36096, 720 time channels padded
/// to 768] -> 50 x 1440. All time rows are indexed from a static table.
pub fn join() -> Result<NpuGraph, TargetError> {
    let mut g = GraphBuilder::new(72000);
    g.set_total_input(36096 + 768)?;
    // A row spans 45 DMA units, not an integer number of 64-word vectors.
    for row in 0..50 {
        let layer = g.next_layer();
        attention::emit_input(&mut g, layer, row * 720, 45, sram(1));
        attention::emit_input(&mut g, layer, 36096, 45, sram(1) + 45);
        emit_store_1pe(&mut g, layer, CLS_STORE, 1440, 90, row as u32 * 90, 1);
    }
    finish(g)
}

pub fn update() -> Result<NpuGraph, TargetError> {
    let mut g = GraphBuilder::new(N);
    g.set_total_input(2 * N)?;
    let x = g.output();
    let v = g.alloc_f32(N)?;
    g.input_copy_slice(0, N, 1., x)?;
    g.input_copy_slice((N / 16) as u32, N, -0.1, v)?;
    g.binary(Binary::Add, x, v, x)?;
    finish(g)
}

/// Apply the six calibration scales and offsets, then gather 300 live
/// values into the first 300 lanes. The final 20 DMA padding lanes are zero.
pub fn actions(affine: &[f32]) -> Result<NpuGraph, TargetError> {
    if affine.len() != 12 || !affine.iter().all(|v| v.is_finite()) {
        return unsupported("expected six finite action scales followed by six offsets");
    }
    let mut g = GraphBuilder::new(320);
    g.set_total_input(N)?;
    let x = g.alloc_f32(N)?;
    g.input_copy_slice(0, N, 1., x)?;
    let padded = |start| {
        let mut v = vec![0.; N];
        for r in v.as_chunks_mut::<32>().0 {
            r[..6].copy_from_slice(&affine[start..start + 6]);
        }
        v
    };
    g.mul_const(x, &padded(0), x)?;
    g.add_const(x, &padded(6), x)?;
    // Six is not an integer number of DMA units. Reduce 16 one-hot
    // rows against a four-action window for each packed output unit.
    let masks = g.alloc_f32(2048)?;
    for u in 0..20 {
        let first = u * 16;
        let start = (first / 6 * 32).min(N - 128);
        let mut select = [0.; 2048];
        for i in first..(first + 16).min(300) {
            select[(i - first) * 128 + (i / 6 * 32 + i % 6 - start)] = 1.;
        }
        let index = g.constant(&select);
        emit_weight_to_output(&mut g, index, 128, 2048, masks.at, false);
        let layer = g.next_layer();
        emit_prefetch_output_1pe(&mut g, layer, Some((masks.at, 128, 1)), Some((x.at + (start / 16) as u32, 8, 2)));
        let mut op = GraphBuilder::sram_op(0x8080, 128, 1, 2, 3);
        op.set(87, 1);
        op.set_halves(88, 8, 0);
        op.set_halves(89, 16, 0);
        g.push(op, layer);
        emit_sum_1pe(&mut g, layer, 128, 16, 3, 4);
        emit_store_1pe(&mut g, layer, CLS_STORE, LANES, 1, u as u32, 4);
    }
    finish(g)
}
