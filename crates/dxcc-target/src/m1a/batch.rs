// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Prefill as a 1x1 convolution. Conversion alternates buffers for FP32 and
//! INT8. The linear layer holds weights fixed while cycling through pixels.

use super::*;

/// Compile [1, K, 1, S] to [1, N, 1, S]. The device sees S contiguous FP32
/// rows at each end. Weight packing is independent of S.
pub fn compile_linear_batched(spec: LinearSpec, seq: usize, data: &LinearData) -> Result<NpuGraph, TargetError> {
    crate::m1a_graph::compile_projection(spec, Some(seq), data, 1)
}

/// Find the fewest balanced chunks whose largest member fits.
fn chunks(seq: usize, fits: impl Fn(usize) -> bool) -> Result<Vec<usize>, TargetError> {
    let Some(count) = (1..=seq).find(|&n| fits(seq.div_ceil(n))) else {
        return unsupported("one pixel exceeds the SRAM budget");
    };
    Ok(split_even(seq, count))
}

/// Conversion also serves the one- and two-plane graph inputs. The SRAM
/// stride between buffers is fixed by the largest chunk, even at the tail.
pub(crate) fn input_commands(k: usize, seq: usize, inv: f32, off: f32, dst: u32) -> Result<Vec<Command>, TargetError> {
    if !(1..=128).contains(&seq) || !(LANES..=32768).contains(&k) || !k.is_multiple_of(LANES) {
        return unsupported(format!("input conversion for K={k}, S={seq}"));
    }
    let p = plan(LinearSpec { k, n: LANES, flat_input: true })?;
    let sizes = chunks(seq, |n| banks(4 * n * k) + banks(n * k) <= SRAM_BANKS / 2)?;
    let fp_banks = banks(4 * sizes[0] * k) as u32;
    let stride = fp_banks + banks(sizes[0] * k) as u32;
    let kc = p.kc as u32;
    let mut cmds = Vec::with_capacity(sizes.len() + 1);
    let mut start = 0;
    let mut previous = None;
    for i in 0..=sizes.len() {
        let mut c = if i == sizes.len() { store_input(&p) } else { input_convert(&p, inv, off) };
        if let Some((at, rows, bank)) = previous {
            if sizes.len() == 1 {
                store(&mut c, 139, kc * rows, dst, sram(bank));
            } else {
                // One segment per 64 channels, in [group][pixel][lane] order.
                c.set_halves(139, 0x4000 | kc, rows);
                c.set(140, seq as u32);
                c.set(141, dst + at);
                c.set(142, rows);
                c.set(143, sram(bank));
            }
        }
        if let Some(&rows) = sizes.get(i) {
            let rows = rows as u32;
            let u = 4 * kc * rows;
            let bank = (i % 2) as u32 * stride;
            let out = bank + fp_banks;
            c.set(83, 64 * rows + 1);
            c.set_halves(85, u, 4);
            c.set_halves(86, 4 * kc, rows);
            c.set_halves(95, rows, 1);
            c.set(96, rows);
            c.set_halves(97, k as u32, rows);
            c.set(116, kc * rows);
            c.set(201, kc * rows);
            c.set_bytes(120, [bank as u8, NO_EVENT, out as u8, NO_EVENT]);
            c.set_halves(134, DMA, u);
            c.set(135, u);
            c.set(136, 4 * kc * start);
            c.set(137, u);
            c.set(138, sram(bank));
            previous = Some((start, rows, out));
            start += rows;
        }
        cmds.push(c);
    }
    Ok(cmds)
}

/// Gather a pixel interval of every INT8 lane group. DRAM has S units
/// between groups, while the SRAM copy packs them without gaps.
pub(super) fn input_load(c: &mut Command, p: &Plan, tile: Tile, bank: u32) {
    let (count, len) = if tile.rows == p.px() || p.kc == 1 { (1, p.kc as u32 * tile.rows) } else { (p.kc as u32, tile.rows) };
    c.set_halves(134, 0xC000 | count, len);
    c.set(135, if count == 1 { len } else { p.px() });
    c.set(136, p.dram_in() + tile.start);
    c.set(137, len);
    c.set(138, sram(bank));
}

pub(crate) fn linear_commands(
    spec: LinearSpec,
    seq: usize,
    place: Placement,
    first: usize,
    decode_tiles: bool,
) -> Result<(Plan, Vec<Command>), TargetError> {
    let LinearSpec { k, n, .. } = spec;
    if !(1..=128).contains(&seq)
        || !(LANES..=12288).contains(&k)
        || !(LANES..=65472).contains(&n)
        || !k.is_multiple_of(LANES)
        || !n.is_multiple_of(LANES)
    {
        return unsupported(format!("prefill K={k}, N={n}, S={seq}"));
    }
    let mut p = plan_inner(spec, if decode_tiles { Schedule::Placed } else { Schedule::Prefill })?;
    if p.wide {
        return unsupported("prefill with a decode tile wider than one scale load");
    }
    p.buffers.clear();
    p.place(seq, place);
    // Keep the channel tiles and reserve weight banks at INT8 size, including for later packing.
    let (a, b) = (p.pe0[0], p.pe1[0]);
    let (w0, w1) = (banks(a * k), banks(b * k));
    let weights = w0 + w1;
    let io = |rows| banks(k * rows) + banks(4 * a * rows) + banks(4 * b * rows);
    let alternate_weights = decode_tiles && p.tiles() > 1 && 2 * (weights + io(1)) <= SRAM_BANKS;
    let weight_banks = if alternate_weights { 2 * weights } else { weights };
    p.double_buffered = weight_banks + 2 * io(1) <= SRAM_BANKS;
    let copies = if p.double_buffered { 2 } else { 1 };
    let sizes = chunks(seq, |n| weight_banks + copies * io(n) <= SRAM_BANKS)?;
    let max_rows = sizes[0];
    let in_banks = banks(k * max_rows) as u32;
    let mut inputs = [0; 2];
    if alternate_weights {
        // Same order as decode: first input, then each PE's output followed by its weights
        // for each parity. Put the second input after the decode buffers.
        let mut next = in_banks;
        for parity in 0..2 {
            for (pe, channels, weights) in [(0, a, w0), (1, b, w1)] {
                if channels > 0 {
                    let weight = next + banks(4 * channels * max_rows) as u32;
                    p.buffers.push(((pe, parity), (next, weight)));
                    next = weight + weights as u32;
                }
            }
        }
        inputs[1] = next;
    } else {
        for (parity, input) in inputs.iter_mut().take(copies).enumerate() {
            *input = (weights + parity * io(max_rows)) as u32;
            let out = *input + in_banks;
            p.buffers.push(((0, parity), (out, 0)));
            if b > 0 {
                p.buffers.push(((1, parity), (out + banks(4 * a * max_rows) as u32, w0 as u32)));
            }
        }
    }

    // With only one weight set, end the tile with a standalone store before fetching into it again.
    let drain_tile = decode_tiles && !alternate_weights;
    let mut cmds = Vec::new();
    let mut pending = None;
    for t in 0..p.tiles() {
        let mut start = 0;
        for (i, &rows) in sizes.iter().enumerate() {
            // Parity runs across tiles. A three-chunk tile flips the starting bank.
            let parity = (t * sizes.len() + i) % copies;
            let tile = Tile { t, parity, start, rows: rows as u32 };
            let mut c = linear(&p, tile, first + cmds.len(), Some(inputs[parity]));
            if let Some(prev) = pending.take() {
                store_results(&mut c, &p, prev);
            }
            cmds.push(c);
            start += tile.rows;
            let tile_end = i + 1 == sizes.len();
            let last = t + 1 == p.tiles() && tile_end;
            if p.double_buffered && !(last || (drain_tile && tile_end)) {
                pending = Some(tile);
            } else {
                cmds.push(store_command(&p, tile, first + cmds.len(), last));
            }
        }
    }
    Ok((p, cmds))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::m1a_check::{Regions, check};
    use crate::m1a_pack::{Width, Widths, pack_with_prefetch};

    const DECODE_SHAPES: [(usize, usize); 7] =
        [(2560, 2048), (4096, 896), (4096, 832), (2560, 6528), (2560, 6400), (3264, 2560), (3200, 2560)];

    // Test the largest shapes without allocating or packing an 800 MB weight matrix.
    fn stream(k: usize, n: usize, seq: usize) -> (Plan, Vec<Command>) {
        let dram = units(4 * seq * n);
        let mut cmds = input_commands(k, seq, 1.0, -0.5, dram).unwrap();
        for (i, c) in cmds.iter_mut().enumerate() {
            c.set_halves(2, 1, i as u32);
        }
        let place = Placement { layer: Some(3), dram_in: Some(dram), ..Default::default() };
        let (plan, tiles) = linear_commands(LinearSpec { k, n, flat_input: false }, seq, place, cmds.len(), false).unwrap();
        cmds.extend(tiles);
        for (i, c) in cmds.iter_mut().enumerate() {
            assert_eq!(c.low(2), i as u32);
            c.seal();
        }
        let r = Regions { weight: (n * (k + 8)) as u64, input: (4 * k * seq) as u64, output: ((4 * n + k) * seq) as u64 };
        assert_eq!(check(&cmds, &r), Vec::<String>::new(), "{k}x{n} S={seq}");
        (plan, cmds)
    }

    #[test]
    fn an_idle_pe1_names_the_outputs_only_where_it_stores() {
        // three groups: the last tile has one, on PE0, and its first chunk can store the tile before it
        for (k, pixels, decode_tiles) in [(12288, 11, false), (12288, 2, true), (6144, 11, true), (6144, 22, true)] {
            let spec = LinearSpec { k, n: 192, flat_input: false };
            let (_, mut cmds) = linear_commands(spec, pixels, Placement::default(), 0, decode_tiles).unwrap();
            let mut idle = 0;
            for c in &mut cmds {
                c.seal();
                if c.get(0) == CLS_LINEAR && c.get(205) == NONE4 {
                    assert_eq!(c.high(179), if c.get(224) == 0 { 64 } else { 192 }, "K={k}, {pixels} rows");
                    idle += 1;
                }
            }
            assert!(idle > 0);
            let r = Regions { weight: (192 * (k + 8)) as u64, input: 1 << 40, output: 1 << 40 };
            assert_eq!(check(&cmds, &r), Vec::<String>::new(), "K={k}, {pixels} rows");
        }
    }

    #[test]
    fn prefill_pixel_and_channel_tiles() {
        // Largest PE widths and pixel capacities inferred from the S=128 plans.
        // At shorter lengths verify each descriptor against the same layout.
        for (k, n, tiles, max_ch, cap, double) in [
            (7680, 2048, 16, 64, 51, true),
            (2048, 15360, 18, 448, 64, false),
            (2048, 6144, 7, 448, 64, false),
            (2048, 2048, 3, 384, 64, true),
            (1024, 6144, 4, 768, 42, true),
            (3072, 1024, 2, 256, 42, true),
            (2048, 1024, 2, 256, 128, true),
            (1024, 4096, 3, 704, 46, true),
            (1024, 3072, 2, 768, 42, true),
        ] {
            for seq in [16usize, 32, 64, 128] {
                let (p, cmds) = stream(k, n, seq);
                assert_eq!((p.tiles(), p.pe0[0], p.double_buffered), (tiles, max_ch, double));
                let conv = seq.div_ceil(7 * BANK_BYTES / (4 * k));
                let rows = split_even(seq, seq.div_ceil(cap));
                let computes = tiles * rows.len();
                assert_eq!(cmds.len(), conv + 1 + computes + if double { 1 } else { computes });
                let out_units = seq * n / 16;
                let mut pixel = 0;
                for (i, cp) in split_even(seq, conv).into_iter().enumerate() {
                    let c = &cmds[i];
                    let st = &cmds[i + 1];
                    assert_eq!(c.get(83), (64 * cp + 1) as u32);
                    assert_eq!((c.high(86), c.low(86), c.low(97)), ((k / 16) as u32, cp as u32, cp as u32));
                    assert_eq!((c.low(134), c.get(136)), ((cp * k / 16) as u32, (pixel * k / 16) as u32));
                    assert_eq!(st.get(141), (out_units + pixel) as u32);
                    let (count, len, stride) = if conv == 1 { (1, seq * k / 64, seq * k / 64) } else { (k / 64, cp, seq) };
                    assert_eq!(
                        (st.high(139), st.low(139), st.get(140), st.get(142)),
                        (0x4000 | count as u32, len as u32, stride as u32, len as u32)
                    );
                    pixel += cp;
                }
                assert_eq!(cmds[conv].get(0), CLS_STORE_INPUT);
                let mut weights = 0;
                let mut total = 0;
                for j in 0..computes {
                    let idx = conv + 1 + if double { j } else { 2 * j };
                    let c = &cmds[idx];
                    let st = &cmds[idx + 1];
                    let (tile, i) = (j / rows.len(), j % rows.len());
                    let px = rows[i] as u32;
                    let start = rows[..i].iter().sum::<usize>();
                    assert_eq!(c.get(0), CLS_LINEAR);
                    assert_eq!(c.get(136), (out_units + start) as u32);
                    let (desc, len, stride) = if rows.len() == 1 {
                        (0xC001, (seq * k / 64) as u32, (seq * k / 64) as u32)
                    } else {
                        (0xC000 | (k / 64) as u32, px, seq as u32)
                    };
                    assert_eq!((c.high(134), c.low(134), c.get(135), c.get(137)), (desc, len, stride, len));
                    for pe in 0..2 {
                        let off = pe * 85;
                        let channels = p.pe0[tile];
                        let dst = (start * n + pe * n / 2 + p.pe0[..tile].iter().sum::<usize>()) / 16;
                        let tail = (px - 1) % 32 + 1;
                        let ctrl = 1 | if i == 0 { 64 } else { 0 } | if i + 1 == rows.len() { 4 } else { 0 };
                        assert_eq!(c.get(125 + off), ctrl);
                        assert_eq!(c.get(130 + off) != 0, i == 0);
                        weights += c.high(131 + off) as usize * UNIT;
                        assert_eq!(c.get(83 + off), 64 * px);
                        assert_eq!(c.get(92 + off), 0x8100_0100 | px.min(32) << 16);
                        assert_eq!(c.get(93 + off), tail << 26 | (px - tail));
                        assert_eq!((c.get(95 + off), c.get(96 + off), c.high(98 + off)), (0x10000 | px, px, px));
                        assert_eq!(c.get(115 + off), 4 * px);
                        assert_eq!(c.get(116 + off), 0x40000 | (px * (channels / 16) as u32));
                        assert_eq!(c.get(119 + off), (1 << 30) / px + 1);
                        assert_eq!((st.high(139 + off), st.low(139 + off)), (0x4000 | px, (channels / 16) as u32));
                        assert_eq!((st.get(140 + off), st.get(141 + off)), ((n / 16) as u32, dst as u32));
                        assert_eq!(st.get(143 + off), sram(c.get(120 + off).to_le_bytes()[2] as u32));
                        total += channels * rows[i];
                    }
                }
                assert_eq!((weights, total), (n * k, n * seq));
                assert_eq!(cmds.last().unwrap().get(125), 2);
            }
        }
    }

    #[test]
    fn a_single_channel_tile_never_asks_for_a_scale_reload() {
        // pe0_ctrl and pe1_ctrl of DX-COM 2.5.1's S=128 compiles of the same shapes, one entry per pixel chunk.
        for (k, n, ctrl) in [
            (1024usize, 1024usize, &[0x41u32][..]),
            (1024, 192, &[0x41]),
            (192, 1024, &[0x41]),
            (256, 1536, &[0x41]),
            (1536, 1024, &[0x41, 0x1]),
            (1024, 1536, &[0x41, 0x1, 0x1, 0x1]),
            (2048, 1024, &[0x45, 0x45]),
            (1536, 1536, &[0x41, 0x5, 0x41, 0x5]),
        ] {
            let (_, cmds) = stream(k, n, 128);
            let linear: Vec<_> = cmds.iter().filter(|c| c.get(0) == CLS_LINEAR).collect();
            for word in [125, 210] {
                assert_eq!(linear.iter().map(|c| c.get(word)).collect::<Vec<_>>(), ctrl, "{k}x{n} word {word}");
            }
        }
    }

    #[test]
    fn narrow_inputs_batch_pixels() {
        // Word 1 of DX-COM 2.5.1's compiles of the same K, N and S.
        for (k, n, seq, mode) in [
            (64, 2048, 32, 0x2080_2800),
            (64, 2048, 128, 0x2080_2800),
            (128, 2048, 32, 0x2040_2800),
            (128, 2048, 128, 0x2040_2800),
            (192, 1024, 2, 0x2000_0800),
            (192, 1024, 128, 0x2040_2800),
            (192, 1536, 40, 0x2040_2800),
            (192, 1536, 128, 0x2040_2800),
            (256, 1536, 4, 0x2000_0800),
            (256, 1536, 128, 0x2000_0800),
            (320, 1024, 128, 0x2000_0800),
            (2048, 2048, 128, 0x2000_0800),
            (64, 128, 128, 0x2080_2800),
            // PE0-only 64x64 batches by 4 once px >= 13 (matching m1a_conv and avoiding a DX-M1 hang).
            (64, 64, 12, 0x2000_0800),
            (64, 64, 13, 0x2040_2800),
            (64, 64, 64, 0x2040_2800),
            (64, 64, 128, 0x2040_2800),
            (128, 64, 128, 0x2000_0800),
            (192, 64, 128, 0x2000_0800),
        ] {
            let (_, cmds) = stream(k, n, seq);
            for c in cmds.iter().filter(|c| c.get(0) == CLS_LINEAR) {
                assert_eq!(c.get(1), mode, "{k}x{n} S={seq}");
                if k == 64 && n == 64 && seq >= 13 {
                    assert_eq!(c.get(113), 0x4000_0004, "{k}x{n} S={seq} strided output");
                }
            }
        }
    }

    #[test]
    fn narrow_inputs_batch_only_at_the_full_batch() {
        // Every chunk length of every S, short last chunks included: word 1 is the width's full batch or none.
        let mut seen = std::collections::BTreeSet::new();
        for (k, full, from) in [(64usize, 0x2080_2800u32, 1u32), (128, 0x2040_2800, 25), (192, 0x2040_2800, 37)] {
            for n in [128, 1024, 2048] {
                for seq in 1..=128 {
                    for c in stream(k, n, seq).1.iter().filter(|c| c.get(0) == CLS_LINEAR) {
                        let px = c.get(96);
                        assert_eq!(c.get(1), if px >= from { full } else { 0x2000_0800 }, "{k}x{n} S={seq} pixels={px}");
                        seen.insert((k, px));
                    }
                }
            }
        }
        assert!((12..=30).all(|px| seen.contains(&(64, px))) && seen.contains(&(128, 24)) && seen.contains(&(192, 36)));
    }

    #[test]
    fn k64_decode_keeps_only_card_matched_unbatched_shapes() {
        for n in [128, 192, 256, 576, 768, 960, 1024, 1280, 2048] {
            for pixels in 1..=2 {
                let spec = LinearSpec { k: 64, n, flat_input: false };
                let p = plan_placed(spec, pixels, Placement::default()).unwrap();
                let cmds = tile_commands(&p, 0);
                let matched = matches!((n, pixels), (128, 1) | (256, 2) | (960, 2));
                let mac = cmds.iter().find(|c| c.get(0) == CLS_LINEAR).unwrap();
                assert_eq!(mac.get(1), if matched { 0x2000_0800 } else { 0x2080_2800 });
                assert_eq!(crate::m1a_check::unverified(&cmds).is_empty(), matched, "N={n}, pixels={pixels}");
            }
        }
    }

    #[test]
    fn prefill_decode_tiles_keep_weight_fetch_boundaries() {
        let fetches =
            |commands: &[Command]| crate::m1a_pack::tiles(commands).into_iter().map(|t| (t.pe, t.n, t.k, t.src, t.len)).collect::<Vec<_>>();
        for (k, n) in DECODE_SHAPES {
            let spec = LinearSpec { k, n, flat_input: false };
            let decode = plan_placed(spec, 2, Placement::default()).unwrap();
            let (_, rows) = linear_commands(spec, 32, Placement::default(), 0, true).unwrap();
            assert_eq!(fetches(&rows), fetches(&tile_commands(&decode, 0)), "{k}x{n}");
        }
    }

    fn bank_mask(bank: u32, bytes: usize) -> u32 {
        let count = banks(bytes);
        assert!(bank as usize + count <= SRAM_BANKS, "bank {bank} plus {count} banks");
        ((1 << count) - 1) << bank
    }

    fn dma_banks(c: &Command, word: usize, units: u32) -> u32 {
        let addr = c.get(word);
        let bank = (addr - SRAM_BASE) / BANK_UNITS;
        assert_eq!(addr, sram(bank), "word {word}");
        bank_mask(bank, units as usize * UNIT)
    }

    fn check_live_banks(cmds: &[Command], bits: u8) {
        let mut previous = 0;
        let mut outputs = [0; 2];
        let mut weights = [0; 2];
        for (i, c) in cmds.iter().enumerate() {
            for (pe, off) in [0, 85].into_iter().enumerate() {
                let count = c.high(139 + off) & 0x3fff;
                let stored = if count == 0 { 0 } else { dma_banks(c, 143 + off, count * c.low(139 + off)) };
                assert_eq!(stored, outputs[pe], "command {i}, PE{pe} previous output");
            }
            if c.get(0) == CLS_STORE {
                previous = 0;
                outputs = [0; 2];
                continue;
            }
            assert_eq!(c.get(0), CLS_LINEAR);
            let rows = c.low(95) as usize;
            let k = c.high(99) as usize;
            let input = bank_mask(c.get(120) & 0xff, k * rows);
            let loaded = (c.high(134) & 0x3fff) * c.low(134);
            assert_eq!(input, dma_banks(c, 138, loaded));
            assert_eq!(input & previous, 0, "command {i} input overlaps the previous compute");
            let mut live = input;
            for (pe, off) in [0, 85].into_iter().enumerate() {
                let [_, wb, ob, _] = c.get(120 + off).to_le_bytes();
                let channels = c.low(94 + off) as usize;
                let bytes = channels * k * usize::from(bits) / 8;
                let weight = bank_mask(u32::from(wb), bytes);
                let out = bank_mask(u32::from(ob), 4 * rows * channels);
                if c.get(130 + off) != 0 {
                    let len = c.high(131 + off);
                    assert_eq!(len as usize * UNIT, bytes);
                    weights[pe] = dma_banks(c, 133 + off, len);
                    assert_eq!(weights[pe] & previous, 0, "command {i}, PE{pe} fetch overlaps the previous compute");
                }
                assert_eq!(weight, weights[pe], "command {i}, PE{pe} resident weights");
                assert_eq!(weight & live, 0, "command {i}, PE{pe} weight overlaps another operand or output");
                assert_eq!(out & (weight | live | previous), 0, "command {i}, PE{pe} output overlaps a live operand or output");
                outputs[pe] = out;
                live |= weight | out;
            }
            previous = live;
        }
        assert_eq!(outputs, [0; 2], "last outputs were not stored");
    }

    #[test]
    fn prefill_decode_tiles_alternate_weight_banks() {
        // QKV, O, and both FFN shard widths (W13 and W2).
        for (k, n) in DECODE_SHAPES {
            let spec = LinearSpec { k, n, flat_input: false };
            let decode = plan_placed(spec, 2, Placement::default()).unwrap();
            let decode_cmds = tile_commands(&decode, 0);
            let weight = vec![1; decode.weight_bytes()];
            for planes in 1..=2 {
                let pixels = 16 * planes;
                let place = Placement { dram_in: Some(units(4 * n * pixels)), ..Default::default() };
                let (p, cmds) = linear_commands(spec, pixels, place, 0, true).unwrap();
                assert!(p.double_buffered);
                assert_eq!(cmds.len(), decode_cmds.len(), "{k}x{n}, {planes} planes");
                for (cmd, dec) in cmds.iter().take(p.tiles()).zip(&decode_cmds) {
                    for off in [0, 85] {
                        assert_eq!(cmd.get(133 + off), dec.get(133 + off));
                        assert_eq!(cmd.get(120 + off) & 0x00ff_ff00, dec.get(120 + off) & 0x00ff_ff00);
                    }
                }
                for bits in [4, 6, 8] {
                    let mut cmds = cmds.clone();
                    let widths = Widths { default: Some(Width::Bits(bits)), ..Default::default() };
                    let (weight, report) = pack_with_prefetch(&mut cmds, &weight, &widths, true, true).unwrap();
                    assert!(report.compacted);
                    let regions = Regions { weight: weight.len() as u64, input: 0, output: ((4 * n + k) * pixels) as u64 };
                    assert_eq!(check(&cmds, &regions), Vec::<String>::new(), "{k}x{n}, {planes} planes, W{bits}");
                    check_live_banks(&cmds, bits);
                    for cmd in cmds.iter().take(p.tiles()) {
                        for w in [125, 210] {
                            assert_eq!(cmd.get(w), (u32::from(bits) << 3) | 0x5);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn prefill_decode_tiles_keep_weight_parity_across_pixel_chunks() {
        let spec = LinearSpec { k: 4096, n: 832, flat_input: false };
        for (pixels, chunks) in [(64, 2), (65, 3)] {
            let (plan, cmds) = linear_commands(spec, pixels, Placement::default(), 0, true).unwrap();
            assert_eq!(cmds.len(), plan.tiles() * chunks + 1);
            check_live_banks(&cmds, 8);
            for tile in cmds[..cmds.len() - 1].chunks_exact(chunks) {
                for w in [125, 210] {
                    assert_eq!(tile[0].get(w), 0x41);
                    assert!(tile[1..chunks - 1].iter().all(|c| c.get(w) == 1));
                    assert_eq!(tile[chunks - 1].get(w), 0x5);
                }
            }
        }
    }

    #[test]
    fn prefill_decode_tiles_drain_before_reusing_weight_banks() {
        // 8 weight banks per set and at least 6 for double-buffered I/O would need 22 banks.
        let spec = LinearSpec { k: 7680, n: 256, flat_input: false };
        let (plan, cmds) = linear_commands(spec, 64, Placement::default(), 0, true).unwrap();
        assert!(plan.double_buffered);
        assert_eq!(cmds.len(), plan.tiles() * 3);
        check_live_banks(&cmds, 8);
        for tile in cmds.as_chunks::<3>().0 {
            assert_eq!([tile[0].get(0), tile[1].get(0), tile[2].get(0)], [CLS_LINEAR, CLS_LINEAR, CLS_STORE]);
            for w in [133, 218] {
                assert_eq!(tile[0].get(w), cmds[0].get(w));
            }
        }
    }

    #[test]
    fn full_sequence_range_and_edge_shapes() {
        for seq in 1..=128 {
            stream(7680, 2048, seq);
        }
        for (k, n) in
            [(64, 64), (64, 65472), (128, 4160), (1024, 8384), (2048, 192), (12288, 64), (12288, 65472), (10752, 1536), (8960, 2048)]
        {
            for seq in [1, 2, 17, 63, 127, 128] {
                let (p, _) = stream(k, n, seq);
                // Each segment must start at the first channel of its PE,
                // including when an odd channel group makes the halves uneven.
                for l in p.loads.iter().filter(|l| l.count == 2) {
                    let start = l.src + l.stride;
                    assert!(start + l.len <= n);
                    assert_eq!(
                        start + p.scale_pos[l.tile].1 - l.len,
                        p.p0() + p.pe1[..l.tile].iter().sum::<usize>(),
                        "{k}x{n} tile {}",
                        l.tile
                    );
                }
            }
        }
    }

    #[test]
    fn rejects_bad_shapes_and_lengths() {
        let data = LinearData { q: &[], scale: &[], bias: &[], inv: 1.0, off: 0.0 };
        for (k, n, seq) in
            [(64, 64, 0), (64, 64, 129), (0, 64, 16), (128, 0, 16), (65, 64, 2), (64, 72, 4), (12352, 128, 32), (64, 65536, 128)]
        {
            let spec = LinearSpec { k, n, flat_input: false };
            assert!(matches!(compile_linear_batched(spec, seq, &data), Err(TargetError::Unsupported { .. })));
        }
        assert!(matches!(compile_linear_batched(LinearSpec { k: 64, n: 64, flat_input: false }, 16, &data), Err(TargetError::Invalid(_))));
    }
}
