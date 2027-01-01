// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
//! Full-frame Qwen3-VL attention. The two matrix operands are produced on
//! device. Only one head's intermediate activations are live at a time.

use super::*;
use crate::m1a_cnn::attention::{Product, command, load, save, softmax, transpose};

const RADIX: f32 = 250.;
const INV: f32 = 4.;
type Planes = [Tensor; 2];

fn gather(g: &mut GraphBuilder, l: u32, src: u32, pitch: u32, n: u32, width: u32, bank: u32) {
    let mut c = command(l, 0, 0, 0);
    load(&mut c, 0, src, bank, width, n, pitch);
    c.set_halves(134, 0x4000 | n, width); // INPUT, not the scratch area
    g.push(c, l);
}

fn scatter(g: &mut GraphBuilder, l: u32, dst: u32, pitch: u32, n: u32, width: u32, bank: u32) {
    let mut c = command(l, CLS_STORE, 0, 0);
    save(&mut c, 0, pitch * 16, width, dst, bank);
    c.set_halves(139, 0x4000 | n, width);
    c.set(140, pitch);
    g.push(c, l);
}

// INPUT = [patches,3,16,64] followed by [patches,2,32]. Addresses
// count 64-byte units. Pair the two halves of each head in separate banks.
fn collect(g: &mut GraphBuilder, t: u32, head: u32, kind: u32, x: Tensor) {
    let l = g.next_layer();
    for start in (0..t).step_by(512) {
        let n = 512.min(t - start);
        let base = start * 192 + kind * 64 + head * 4;
        let dst = x.at + start * 4;
        if kind == 2 {
            gather(g, l, base, 192, n, 4, 1);
            emit_store_1pe(g, l, CLS_STORE, (n * 64) as usize, n * 4, dst, 1);
            continue;
        }
        let table = t * 192 + start * 4;
        for half in 0..2 {
            gather(g, l, base + 2 * half, 192, n, 2, 1 + 2 * half);
            gather(g, l, table + 2 * half, 4, n, 2, 2 + 2 * half);
        }
        for (op, a, b, out) in
            [(0x8080, 1, 2, 5), (0x8080, 3, 4, 6), (0xc080, 5, 6, 7), (0x8080, 3, 2, 5), (0x8080, 1, 4, 6), (0x4080, 5, 6, 8)]
        {
            emit_sram_bin_1pe(g, l, op, n * 2, a, b, out);
        }
        scatter(g, l, dst, 4, n, 2, 7);
        scatter(g, l, dst + 2, 4, n, 2, 8);
    }
}

fn split(g: &mut GraphBuilder, x: Tensor, out: Planes) {
    let l = g.next_layer();
    let total = x.ch as u32 / 64;
    for first in (0..total).step_by(512) {
        let rows = 512.min(total - first);
        emit_prefetch_output_1pe(g, l, Some((x.at + first * 4, rows * 4, 0)), None);
        pack(g, l, 64, rows, 0, rows, out.map(|a| a.at + first), [INV, RADIX, 1.]);
    }
}

// Quantize an SRAM tile straight into [C/64,T,64]. Dequantizing
// the high plane also undoes the blocking for the residual.
#[allow(clippy::too_many_arguments)]
pub(in crate::m1a_graph) fn pack(
    g: &mut GraphBuilder,
    l: u32,
    k: u32,
    rows: u32,
    source: u32,
    pitch: u32,
    out: [u32; 2],
    [inv, radix, low]: [f32; 3],
) {
    use crate::m1a_rows::{convert, store_blocks};
    let units = rows * k / 16;
    let quant = |src, scale| {
        let (mut c, _) = convert(k as usize, rows as usize, (0, true), scale, 0.);
        for w in 134..139 {
            c.set(w, 0);
        }
        c.set(120, 0x3f0c_3f00 | src);
        c
    };
    let store = |at| store_blocks(k as usize, rows as usize, 12, (at, pitch as usize, 0));
    g.push(quant(source, inv), l);
    g.push(store(out[0]), l);
    let mut c = command(l, m1a::CLS_LINEAR, 0x2080_2000, 0x80);
    c.set_f32(17, -radix);
    c.set(83, 64 * rows);
    c.set_halves(85, units / 4, 0);
    c.set(92, 0x8001_0004);
    c.set_halves(94, k, k);
    c.set_halves(95, rows, 1);
    c.set(96, rows);
    c.set_halves(97, k, rows);
    c.set(98, 0x1_0000);
    c.set(101, 0x21);
    c.set(102, 0x41_0000);
    c.set(113, 0x4000_0004);
    c.set(114, k / 16);
    c.set(115, 4 * rows);
    c.set_halves(116, 4, units);
    c.set(118, 0x1e04);
    c.set(119, 0x4000_0001);
    c.set(120, 0x3f0d_3f0c);
    c.set(125, 1);
    c.set(177, 0x8001_0000);
    c.set(179, 0x40_0000);
    c.set(187, 0x41_0000);
    g.push(c, l);
    let mut add = GraphBuilder::sram_op(0x4080, units, source as u8, 13, 14);
    add.set_f32(17, inv * radix);
    add.set(87, 1);
    add.set_halves(88, units, 0);
    add.set_halves(89, 1, 0);
    g.push(add, l);
    g.push(quant(14, low), l);
    g.push(store(out[1]), l);
}

// Each PE holds two alternating accumulators and one partial product.
// Each takes one bank. Keep the input banks and store layout of Product::tiles.
fn contract(g: &mut GraphBuilder, t: u32, a: Planes, b: Planes, planes: Option<Planes>, out: Tensor, head: u32) {
    let scores = planes.is_some();
    let scale = if scores { 1. / (8. * INV * INV) } else { 1. / (127. * INV) };
    let (acc, part, alt) = if scores { ([1, 6], [8, 10], [12, 14]) } else { ([5, 12], [13, 14], [15, 16]) };
    let l = g.next_layer();
    let product = Product { left: a[0].at, right: b[0].at, out: out.at, scale, scores };
    let mut stages = Vec::new();
    // Use softmax's original DMA offsets as a layout description. We
    // replace both ends below, so the score matrix needs no allocation.
    if scores {
        softmax(&mut stages, l, t, out.at, Some(exp_eighth()));
    }
    let mut stages = stages.into_iter();
    product.tiles(l, t, true, |mut dot, mut store| {
        let units = dot.low(116);
        debug_assert_eq!(units, dot.low(201));
        debug_assert!(units <= m1a::BANK_UNITS);
        g.push(dot.clone(), l);
        // The left and right operands come from OUTPUT. Each left load
        // starts at the current row, and the filter at the current column.
        let row0 = dot.get(128) - a[0].at;
        let row1 = dot.get(221) - a[0].at;
        let col = dot.get(136) - b[0].at;
        for (pe, base) in [(0, 0), (1, 85)] {
            debug_assert_eq!((dot.get(120 + base) >> 16) & 255, acc[pe]);
            dot.set(120 + base, (dot.get(120 + base) & 0xff00_ffff) | part[pe] << 16);
        }
        let (mut src, mut dst) = (acc, alt);
        for (i, j, factor) in [(0, 1, RADIX), (1, 0, RADIX), (1, 1, RADIX * RADIX)] {
            dot.set(128, a[i].at + row0);
            dot.set(221, a[i].at + row1);
            dot.set(136, b[j].at + col);
            dot.set_f32(17, scale / factor);
            let mut add = command(l, m1a::CLS_ELEMENTWISE, 0x4000_0000, 0x4080);
            add.set_f32(17, 1.);
            add.set_f32(21, 1.);
            for (pe, base) in [(0, 0), (1, 85)] {
                add.set(85 + base, units << 16);
                add.set(92 + base, 0x8001_0004);
                add.set(94 + base, 0x40_0000);
                add.set(102 + base, 0x41_0000);
                add.set(116 + base, units);
                add.set(118 + base, 4);
                add.set(120 + base, part[pe] << 24 | dst[pe] << 16 | 0x3f00 | src[pe]);
                add.set(125 + base, 1);
            }
            g.push(dot.clone(), l);
            g.push(add, l);
            std::mem::swap(&mut src, &mut dst);
        }
        if let Some(planes) = planes {
            let mut compact = stages.next().expect("one softmax tile per QK tile");
            // Compact the two resident products and exclude padding
            // from both reductions. No score load on either PE.
            for (pe, b) in [(0, 0), (1, 85)] {
                for w in 134..139 {
                    compact.set(w + b, 0);
                }
                compact.set(120 + b, (compact.get(120 + b) & !255) | src[pe]);
            }
            g.push(compact, l);
            for stage in stages.by_ref() {
                let done = stage.get(0) == CLS_STORE;
                if done {
                    // The final multiply leaves P in banks 3 and 9. Convert
                    // both planes in place of the intermediate FP32 store.
                    for b in [0, 85] {
                        let z = t.next_multiple_of(64) / 16;
                        let first = (stage.get(141 + b) - out.at) / z;
                        pack(
                            g,
                            l,
                            z * 16,
                            stage.low(139 + b) / z,
                            if b == 0 { 3 } else { 9 },
                            t,
                            planes.map(|a| a.at + first),
                            [127., RADIX, 1.],
                        );
                    }
                    break;
                }
                g.push(stage, l);
            }
            return;
        }
        // Write PV directly into the head's slice of [T, 16, 64].
        for b in [0, 85] {
            let start = (store.get(141 + b) - out.at) / 4;
            store.set(94 + b, 1024 << 16);
            store.set(140 + b, 64);
            store.set(141 + b, start * 64 + 4 * head);
        }
        store.set(143, sram(src[0]));
        store.set(228, sram(src[1]));
        g.push(store, l);
    });
    debug_assert!(stages.next().is_none());
}

pub fn attention_graph(patches: usize) -> Result<NpuGraph, TargetError> {
    if !matches!(patches, 784 | 1200) {
        return unsupported("vision attention requires 784 or 1200 patches");
    }
    let t = patches as u32;
    let cap = patches.next_multiple_of(64);
    let mut g = GraphBuilder::new(patches * 1024);
    g.input_f32(patches * (3072 + 64))?;
    let x = g.alloc_f32(cap * 64)?;
    let y = x.slice(0, patches * 64);
    let mut planes = |n| -> Result<Planes, TargetError> { Ok([g.alloc_i8(n)?, g.alloc_i8(n)?]) };
    let q = planes(patches * 64)?;
    let kv = planes(cap * 64)?;
    let kt = planes(cap * 64)?;
    let blocked = planes(patches * cap)?;
    let scores = x;
    // Softmax excludes padded columns. The PV contraction spans all C
    // columns, so explicitly initialize the last V rows once.
    let tail = x.slice(patches * 64, (cap - patches) * 64);
    let zero = g.constant(&vec![0.; tail.ch]);
    emit_weight_to_output(&mut g, zero, tail.units(), tail.ch, tail.at, false);
    for h in 0..16 {
        collect(&mut g, t, h, 0, x);
        split(&mut g, y, q);
        collect(&mut g, t, h, 1, x);
        split(&mut g, x, kv);
        for i in 0..2 {
            let l = g.next_layer();
            let mut cmds = Vec::new();
            transpose(&mut cmds, l, cap as u32, kv[i].at, kt[i].at);
            for c in cmds {
                g.push(c, l);
            }
        }
        contract(&mut g, t, q, kt, Some(blocked), scores, h);
        collect(&mut g, t, h, 2, x);
        split(&mut g, x, kv);
        contract(&mut g, t, blocked, kv, None, y, h);
    }
    finish(g)
}
