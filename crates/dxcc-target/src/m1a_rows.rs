// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Linear layers and input conversions over many pixels on M1A (`[1, K, 1, P]` tensors with P
//! above 2), the tiling of DEEPX's batched-prefill compiles (FORMAT.md section 4c).
//!
//! An INT8 tensor over P pixels is stored in blocks of 64 channels, `[K / 64][P][64]`: byte
//! `((c / 64) * P + p) * 64 + c % 64` holds pixel p, channel c. FP32 tensors are rows, `[P][N]`.
//! A linear layer runs its pixels in groups of at most 64; the groups of one output tile share
//! the tile's weights, which the first group's command fetches:
//!
//! ```text
//! for each output tile t (PE0 and PE1 channels, as for one pixel):
//!     for each pixel group g:  linear command: load the group's K/64 input blocks, fetch the
//!                              tile's weights (g = 0 only), multiply, scale and bias
//! double-buffered: each command also stores the previous command's outputs, the buffers
//!                  alternate between commands, and one store command ends the layer
//! single-buffered: a store command follows every linear command
//! ```

use crate::TargetError;
use crate::m1a::{
    self, CLS_INPUT_CONVERT, CLS_LINEAR, CLS_STORE, CLS_STORE_INPUT, DMA, LANES, NO_EVENT, NONE4, SCALE_CHANNELS_PER_PE, SRAM_BANKS,
    ScaleLoad, UNIT, banks, split_even, sram, unsupported,
};
use dxcc_command::Command;

/// Most pixels one command processes (the largest group in our references).
pub const MAX_GROUP: usize = 64;
/// Descriptor class of a blocked INT8 load: OR the block count into the low bits. The OUTPUT
/// region adds 0x8000, as for single-segment loads.
const DMA_BLOCKS_INPUT: u32 = 0x4000;
const DMA_BLOCKS_OUTPUT: u32 = 0xC000;

/// Where a many-pixel linear layer sits in a graph (64-byte units).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RowPlace {
    pub layer: u32,
    /// The blocked INT8 input: unit of its first block, pixels per block (the tensor's pixel
    /// count), the first pixel this layer reads, and whether it lies in the INPUT region.
    pub input: (u32, usize, usize, bool),
    /// FP32 output rows: unit of the first row and units per row.
    pub output: (u32, u32),
    /// Rows from this pixel (counted from the first pixel read) on go to rows from this unit
    /// instead; the pixel must start a group.
    pub split: Option<(usize, u32)>,
    /// Scale, bias and INT8 weight positions in the weight section.
    pub weights: (u32, u32, u32),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowPlan {
    pub k: usize,
    pub n: usize,
    pub pixels: usize,
    /// Output channels of each tile on PE0 and PE1.
    pub pe0: Vec<usize>,
    pub pe1: Vec<usize>,
    /// Pixels of each group, larger first.
    pub groups: Vec<usize>,
    pub double_buffered: bool,
    pub loads: Vec<ScaleLoad>,
    pub scale_pos: Vec<(usize, usize)>,
    /// First weight bank of PE1 (PE0's weights start at bank 0).
    w1_bank: u32,
    /// Per buffer: input bank, PE0 output bank, PE1 output bank.
    buffers: Vec<(u32, u32, u32)>,
    pub place: RowPlace,
}

impl RowPlan {
    pub fn tiles(&self) -> usize {
        self.pe0.len()
    }
    pub fn kc(&self) -> usize {
        self.k / LANES
    }
    fn p0(&self) -> usize {
        self.pe0.iter().sum()
    }
    fn group_start(&self, g: usize) -> usize {
        self.groups[..g].iter().sum()
    }
}

/// The tiling of a linear layer over `pixels` pixels. For each buffering mode the fewest output
/// tiles that fit the SRAM banks (pixel groups of at most 64, the fewest groups first); a
/// single-buffered plan is taken only when it needs fewer tiles. This reproduces DEEPX's
/// 128-pixel compiles of K x N = 2048 x 2048 (double-buffered, 2 groups, 3 tiles), 2048 x 15360
/// (single-buffered, 2 groups, 18 tiles) and 7680 x 2048 (double-buffered, 3 groups, 16 tiles).
pub fn plan_rows(k: usize, n: usize, pixels: usize) -> Result<RowPlan, TargetError> {
    if k == 0 || !k.is_multiple_of(LANES) || n < 2 * LANES || !n.is_multiple_of(LANES) {
        return unsupported(format!("many-pixel linear layer K={k}, N={n} (multiples of 64, N of at least 128)"));
    }
    if k.checked_mul(n).is_none() || k.checked_mul(pixels).is_none() || n.checked_mul(pixels).is_none() {
        return unsupported("many-pixel linear dimensions overflow");
    }
    if pixels < 2 {
        return unsupported("many-pixel linear layers take at least two pixels");
    }
    let kc = k / LANES;
    let units = n / LANES;
    let wbanks = |u: usize| banks(u * LANES * k);
    let fit = |u0: usize, u1: usize, double: bool| -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for g in 2..=pixels {
            let gs = pixels.div_ceil(g);
            if gs > MAX_GROUP {
                continue;
            }
            let inb = banks(kc * gs * UNIT);
            for t in 1..=if u1 == 0 { u0 } else { u1 } {
                let (a, b) = (u0.div_ceil(t), u1.div_ceil(t));
                if a * LANES > SCALE_CHANNELS_PER_PE {
                    continue;
                }
                let per = inb + banks(4 * gs * a * LANES) + banks(4 * gs * b * LANES);
                if wbanks(a) + wbanks(b) + if double { 2 } else { 1 } * per <= SRAM_BANKS {
                    if best.is_none_or(|bt| (t, g) < bt) {
                        best = Some((t, g));
                    }
                    break;
                }
            }
        }
        best
    };
    let schedule = |(a, b)| match (fit(a, b, true), fit(a, b, false)) {
        (Some(d), Some(s)) if s.0 < d.0 => Some((a, b, false, s)),
        (Some(d), _) => Some((a, b, true, d)),
        (None, Some(s)) => Some((a, b, false, s)),
        (None, None) => None,
    };
    let Some((u0, u1, double, (t, g))) = schedule((units.div_ceil(2), units / 2)).or_else(|| schedule((units, 0))) else {
        return unsupported(format!("K={k}, N={n} over {pixels} pixels: no tiling fits SRAM"));
    };
    let pe0: Vec<usize> = split_even(u0, t).into_iter().map(|u| u * LANES).collect();
    let pe1: Vec<usize> = split_even(u1, t).into_iter().map(|u| u * LANES).collect();
    let groups = split_even(pixels, g);
    let (mut loads, mut scale_pos) = m1a::schedule_scales(n, &pe0, &pe1, &vec![false; t]);
    m1a::fix_scale_loads(n, &pe0, &pe1, &mut loads, &mut scale_pos);
    let w0 = wbanks(pe0[0] / LANES) as u32;
    let w1 = wbanks(pe1[0] / LANES) as u32;
    let gs = groups[0];
    let inb = banks(kc * gs * UNIT) as u32;
    let (o0, o1) = (banks(4 * gs * pe0[0]) as u32, banks(4 * gs * pe1[0]) as u32);
    let buffers = (0..if double { 2 } else { 1 })
        .map(|parity| {
            let base = w0 + w1 + parity * (inb + o0 + o1);
            (base, base + inb, base + inb + o0)
        })
        .collect();
    Ok(RowPlan {
        k,
        n,
        pixels,
        pe0,
        pe1,
        groups,
        double_buffered: double,
        loads,
        scale_pos,
        w1_bank: w0,
        buffers,
        place: RowPlace {
            layer: 1,
            input: (0, pixels, 0, false),
            output: (0, (n / 16) as u32),
            split: None,
            weights: (0, (n / 16) as u32, (8 * n / UNIT) as u32),
        },
    })
}

/// Shape words of one PE block over `gs` pixels (PE1's block sits 85 words after PE0's, at 83).
/// With one or two pixels these are the words of the single- and two-pixel plans.
fn pe_block(c: &mut Command, base: usize, p: &RowPlan, outputs: usize, gs: usize) {
    let (n, o, kw, px) = (p.n as u32, outputs as u32, p.k as u32, gs as u32);
    // pixels go through in chunks of up to 32; the first chunk takes the remainder
    let chunk = px.min(32);
    let r = (px - 1) % chunk + 1;
    c.set(base + 9, 0x8100_0100 | chunk << 16); // OPAQUE apart from the chunk
    c.set(base + 10, r << 26 | (px - r));
    c.set_halves(base + 11, n, o);
    c.set_halves(base + 12, 1, px);
    c.set(base + 13, px);
    c.set_halves(base + 14, kw, 1);
    c.set_halves(base + 15, px, o);
    c.set_halves(base + 16, kw, 0x840); // low half OPAQUE
    c.set(base + 18, 0x21); // OPAQUE
    c.set(base + 19, 0x41_0000); // OPAQUE
    c.set(base + 35, 0x1E04); // OPAQUE
    c.set(base + 36, (1 << 30) / px + 1);
}

/// Store of the outputs of tile t, pixel group g from the output banks of `parity`: one segment
/// per pixel, a row apart in DRAM.
fn store_outputs(c: &mut Command, p: &RowPlan, (t, g, parity): (usize, usize, usize)) {
    let gs = p.groups[g] as u32;
    let (out_at, row) = p.place.output;
    let start = p.group_start(g);
    let first_row = match p.place.split {
        Some((s, at)) if start >= s => at + (start - s) as u32 * row,
        _ => out_at + start as u32 * row,
    };
    let (_, o0, o1) = p.buffers[parity];
    let before0: usize = p.pe0[..t].iter().sum();
    let before1 = p.p0() + p.pe1[..t].iter().sum::<usize>();
    for (base, ch, before, bank) in [(139, p.pe0[t], before0, o0), (224, p.pe1[t], before1, o1)] {
        if ch == 0 {
            continue;
        }
        let u = (ch / 16) as u32;
        c.set_halves(base, 0x4000 | gs, u);
        c.set(base + 1, row);
        c.set(base + 2, first_row + (before / 16) as u32);
        c.set(base + 3, u);
        c.set(base + 4, sram(bank));
    }
}

fn linear(p: &RowPlan, t: usize, g: usize, parity: usize) -> Command {
    let mut c = Command::default();
    let (a, b) = (p.pe0[t], p.pe1[t]);
    let gs = p.groups[g];
    let px = gs as u32;
    let fetch = g == 0;
    // 0x1 compute, 0x40 weight fetch, 0x4 last use of the tile's weights
    let ctrl = 0x1
        | if fetch {
            0x40
        } else if g + 1 == p.groups.len() {
            0x4
        } else {
            0
        };
    let (pos0, pos1) = p.scale_pos[t];
    let (inb, o0, o1) = p.buffers[parity];
    let (scales, biases, wsrc) = p.place.weights;
    let k = p.k;
    c.set(0, CLS_LINEAR);
    c.set(1, m1a::linear_mode(m1a::prefill_batch(k, p.n, gs)));
    c.set(13, 0x1_0280); // OPAQUE op flags (FP32 output, per-channel scale/bias)
    c.set(83, 0x40 * px);
    pe_block(&mut c, 83, p, a, gs);
    c.set(107, (pos0 / 32) as u32);
    c.set(108, (pos0 / 32) as u32);
    c.set(113, 0x4000_0004);
    c.set(114, (a / 16) as u32);
    c.set(115, 4 * px);
    c.set_halves(116, 4, px * (a / 16) as u32);
    c.set_bytes(120, [inb as u8, 0, o0 as u8, NO_EVENT]);
    c.set(125, ctrl);
    if fetch {
        let before0: usize = p.pe0[..t].iter().sum();
        let l0 = (a * k / UNIT) as u32;
        c.set(130, DMA);
        c.set_halves(131, l0, l0);
        c.set(132, wsrc + (before0 * k / UNIT) as u32);
        c.set(133, sram(0));
        if b != 0 {
            let before1 = p.p0() + p.pe1[..t].iter().sum::<usize>();
            let l1 = (b * k / UNIT) as u32;
            c.set(215, DMA);
            c.set_halves(216, l1, l1);
            c.set(217, wsrc + (before1 * k / UNIT) as u32);
            c.set(218, sram(p.w1_bank));
        }
        if let Some(l) = p.loads.iter().find(|l| l.tile == t) {
            m1a::scale_load_at(
                &mut c,
                (scales, biases),
                l.count as u32,
                (l.len / 16) as u32,
                (l.stride / 16) as u32,
                (l.src / 16) as u32,
                0,
            );
        }
    }
    let (at, block, first, input_region) = p.place.input;
    let cls = if input_region { DMA_BLOCKS_INPUT } else { DMA_BLOCKS_OUTPUT };
    let blocks = p.kc() as u32;
    c.set_halves(134, cls | blocks, px);
    // A single block uses a contiguous transfer, even when the group starts partway through it.
    c.set(135, if blocks == 1 { px } else { block as u32 });
    c.set(136, at + (first + p.group_start(g)) as u32);
    c.set(137, px);
    c.set(138, sram(inb));
    if b == 0 {
        c.set(177, 0x8001_0000); // OPAQUE idle-PE marker
        c.set_halves(179, LANES as u32, 0);
        c.set(187, 0x41_0000);
        c.set(205, NONE4);
    } else {
        c.set(168, 0x40 * px);
        pe_block(&mut c, 168, p, b, gs);
        c.set(192, (pos1 / 32) as u32);
        c.set(193, (pos1 / 32) as u32);
        c.set(198, 0x4000_0004);
        c.set(199, (b / 16) as u32);
        c.set(200, 4 * px);
        c.set_halves(201, 4, px * (b / 16) as u32);
        c.set_bytes(205, [NO_EVENT, p.w1_bank as u8, o1 as u8, NO_EVENT]);
        c.set(210, ctrl);
    }
    c
}

fn store_command(p: &RowPlan, tile: (usize, usize, usize), last: bool) -> Command {
    let mut c = Command::default();
    c.set(0, CLS_STORE);
    c.set_halves(94, p.n as u32, 0);
    c.set(120, NONE4);
    c.set_halves(179, p.n as u32, 0);
    c.set(205, NONE4);
    if last {
        c.set(125, 2); // the layer's last command
        if p.pe1[tile.0] != 0 {
            c.set(210, 2);
        }
    }
    store_outputs(&mut c, p, tile);
    c
}

/// The commands of a many-pixel linear layer, numbered from `first`, not sealed.
pub fn commands(p: &RowPlan, first: usize) -> Vec<Command> {
    let mut cmds: Vec<Command> = Vec::new();
    let (nt, ng) = (p.tiles(), p.groups.len());
    let mut prev = None;
    let push = |cmds: &mut Vec<Command>, mut c: Command| {
        c.set_halves(2, p.place.layer, (first + cmds.len()) as u32);
        cmds.push(c);
    };
    for t in 0..nt {
        for g in 0..ng {
            let parity = if p.double_buffered { (t * ng + g) % 2 } else { 0 };
            let mut c = linear(p, t, g, parity);
            if p.double_buffered
                && let Some(pv) = prev
            {
                store_outputs(&mut c, p, pv);
            }
            push(&mut cmds, c);
            if !p.double_buffered {
                push(&mut cmds, store_command(p, (t, g, 0), t + 1 == nt && g + 1 == ng));
            }
            prev = Some((t, g, parity));
        }
    }
    if p.double_buffered {
        push(&mut cmds, store_command(p, prev.expect("at least one command"), true));
    }
    cmds
}

/// Pixels per command of a conversion over K channels: the fewest groups whose FP32 input and
/// INT8 output fit half of the SRAM banks (DEEPX's compiles convert 64 pixels of 2048 channels
/// and 26 of 7680 per command).
pub fn conversion_groups(k: usize, pixels: usize) -> Result<Vec<usize>, TargetError> {
    for g in 1..=pixels {
        let gs = pixels.div_ceil(g);
        if gs <= MAX_GROUP && 2 * (banks(4 * k * gs) + banks(k * gs)) <= SRAM_BANKS {
            return Ok(split_even(pixels, g));
        }
    }
    unsupported(format!("conversion of {k} channels"))
}

/// Input conversion of `gs` FP32 rows of K channels (at unit `src` of the INPUT region, or of the
/// OUTPUT region when `output_region`) into INT8 blocks in SRAM: q = clamp(round(r15(r15(t15(x)
/// inv) + off))). DEEPX's compiles convert the graph input this way; reading the OUTPUT region
/// uses the operand class of our quantizers.
pub fn convert(k: usize, gs: usize, src: (u32, bool), inv: f32, off: f32) -> (Command, u32) {
    let (kc, px, k32) = ((k / LANES) as u32, gs as u32, k as u32);
    let in_units = 4 * kc * px;
    let out_bank = banks(4 * k * gs) as u32;
    let mut c = Command::default();
    c.set(0, CLS_INPUT_CONVERT);
    c.set(1, 0x4040_2000); // OPAQUE
    c.set(13, 0x60_0088); // OPAQUE conversion flags
    c.set(14, 0x7F);
    c.set(15, 0xFFFF_FF80); // INT8 clamp 127 / -128
    c.set_f32(17, inv);
    c.set_f32(18, off);
    c.set(83, 0x40 * px + 1);
    c.set_halves(85, in_units, 4);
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
    c.set_bytes(120, [0, NO_EVENT, out_bank as u8, NO_EVENT]);
    c.set(125, 1);
    let (at, output_region) = src;
    c.set_halves(134, if output_region { m1a::DMA_INT8_IN } else { DMA }, in_units);
    c.set(135, in_units);
    c.set(136, at);
    c.set(137, in_units);
    c.set(138, sram(0));
    for (w, v) in
        [(168, 1), (170, 0x1_0001), (171, 1), (172, 1), (173, 0x1_0000), (177, 0x1_0004), (187, 0x41_0000), (198, 0x4000_0001), (200, 1)]
    {
        c.set(w, v); // OPAQUE second-block words of the conversion
    }
    c.set(201, kc * px);
    c.set(205, NONE4);
    c.set(210, 1);
    (c, out_bank)
}

/// Store of a conversion's INT8 blocks (`gs` pixels from SRAM bank `bank`) into a blocked tensor
/// at unit `at`, `block` pixels per block, from pixel `first`.
pub fn store_blocks(k: usize, gs: usize, bank: u32, (at, block, first): (u32, usize, usize)) -> Command {
    let mut c = Command::default();
    c.set(0, CLS_STORE_INPUT);
    c.set_halves(94, k as u32, 0);
    c.set(120, NONE4);
    c.set(125, 2);
    c.set_halves(139, 0x4000 | (k / LANES) as u32, gs as u32);
    c.set(140, block as u32);
    c.set(141, at + first as u32);
    c.set(142, gs as u32);
    c.set(143, sram(bank));
    c.set(205, NONE4);
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(c: &Command, want: &[(usize, u32)]) {
        for &(w, v) in want {
            assert_eq!(c.get(w), v, "word {w}: {:#x} != {v:#x}", c.get(w));
        }
    }

    #[test]
    fn prefill_mode_uses_each_groups_pixel_count() {
        // Adjacent groups straddle the full-batch threshold. Neither the total pixel
        // count nor the first group's mode is valid for the tail.
        for (k, n, from, mode) in [(128, 768, 25, 0x2040_2800), (192, 1024, 37, 0x2040_2800)] {
            let p = plan_rows(k, n, 2 * from - 1).unwrap();
            assert_eq!(p.groups, [from, from - 1]);
            let cmds = commands(&p, 0);
            let modes: Vec<_> = cmds.iter().filter(|c| c.get(0) == CLS_LINEAR).map(|c| c.get(1)).collect();
            assert_eq!(modes, [mode, 0x2000_0800], "K={k}");
        }
        let p = plan_rows(256, 768, 128).unwrap();
        assert_eq!(commands(&p, 0)[0].get(1), 0x2000_0800);
    }

    #[test]
    fn k64_batches_every_tail_and_warns_by_mode_and_shape() {
        use crate::m1a_check::{emission_issues, unverified};

        for pixels in 1..=64 {
            let mut p = plan_rows(64, 768, 128).unwrap();
            p.groups = vec![64, 64 - pixels, pixels];
            p.groups.retain(|&g| g != 0);
            let mut cmds = commands(&p, 0);
            assert!(emission_issues(&cmds).is_empty());
            for c in cmds.iter_mut().filter(|c| c.get(0) == CLS_LINEAR) {
                let px = c.low(95);
                assert_eq!(c.get(1), 0x2080_2800);
                assert_eq!(unverified(std::slice::from_ref(c)).is_empty(), matches!(px, 10..=12 | 29 | 64), "pixels={px}");
                for mode in [0x2000_0800, 0x2040_2800] {
                    c.set(1, mode);
                    let one = std::slice::from_ref(c);
                    let warnings = unverified(one);
                    assert_eq!(warnings.len(), 1);
                    assert!(warnings[0].contains("dual-PE 64x768"));
                    assert_eq!(emission_issues(one), warnings);
                }
            }
        }
        for n in [128, 576, 2048] {
            let p = plan_rows(64, n, 32).unwrap();
            let mut cmds = commands(&p, 0);
            assert_eq!(unverified(&cmds).len(), 2);
            assert!(emission_issues(&cmds).is_empty());
            for c in &mut cmds[..2] {
                assert_eq!(c.get(1), 0x2080_2800);
                c.set(1, 0x2000_0800);
            }
            assert_eq!(emission_issues(&cmds).len(), 2);
        }
    }

    #[test]
    fn oversized_row_dimensions_are_rejected() {
        let huge = usize::MAX - (usize::MAX % 64);
        assert!(plan_rows(huge, 128, 2).is_err());
        assert!(plan_rows(64, 128, usize::MAX).is_err());
    }

    #[test]
    fn wide_odd_channel_tiles_fall_back_to_one_pe() {
        let mut plan = plan_rows(12288, 960, 64).unwrap();
        plan.place.input = (0, 64, 0, true);
        assert_eq!(plan.pe0.iter().sum::<usize>(), 960);
        assert!(plan.pe1.iter().all(|&channels| channels == 0));
        let mut commands = commands(&plan, 0);
        assert!(commands.iter().all(|c| c.get(205) == NONE4 && c.get(210) == 0 && c.get(224) == 0));
        for command in &mut commands {
            command.seal();
        }
        let regions = crate::m1a_check::Regions { weight: 960 * (8 + 12288), input: 64 * 12288, output: 4 * 64 * 960 };
        let issues = crate::m1a_check::check(&commands, &regions);
        assert!(issues.is_empty(), "{issues:?}");
    }

    #[test]
    fn tiling_matches_the_prefill_compiles() {
        let p = plan_rows(2048, 2048, 128).unwrap();
        assert!(p.double_buffered);
        assert_eq!((p.pe0.clone(), p.groups.clone()), (vec![384, 320, 320], vec![64, 64]));
        let p = plan_rows(2048, 15360, 128).unwrap();
        assert!(!p.double_buffered);
        assert_eq!((p.tiles(), p.pe0[0], p.pe0[17], p.groups.clone()), (18, 448, 384, vec![64, 64]));
        let p = plan_rows(7680, 2048, 128).unwrap();
        assert!(p.double_buffered);
        assert_eq!((p.tiles(), p.pe0[0], p.groups.clone()), (16, 64, vec![43, 43, 42]));
        assert_eq!(conversion_groups(2048, 128).unwrap(), vec![64, 64]);
        assert_eq!(conversion_groups(7680, 128).unwrap(), vec![26, 26, 26, 25, 25]);
    }

    /// K = N = 2048 over 128 pixels: commands 3 and 4 of DEEPX's compile (the INT8 input blocks at
    /// unit 0x4000 of the OUTPUT region, the output rows at 0).
    #[test]
    fn double_buffered_words_match_the_prefill_compile() {
        let mut p = plan_rows(2048, 2048, 128).unwrap();
        p.place.layer = 3;
        p.place.input = (0x4000, 128, 0, false);
        let cmds = commands(&p, 3);
        assert_eq!(cmds.len(), 7);
        words(
            &cmds[0],
            &[
                (0, 0x2008),
                (1, 0x2000_0800),
                (2, 0x3_0003),
                (13, 0x1_0280),
                (83, 0x1000),
                (92, 0x8120_0100),
                (93, 0x8000_0020),
                (94, 0x800_0180),
                (95, 0x1_0040),
                (96, 0x40),
                (97, 0x800_0001),
                (98, 0x40_0180),
                (99, 0x800_0840),
                (113, 0x4000_0004),
                (114, 0x18),
                (115, 0x100),
                (116, 0x4_0600),
                (119, 0x100_0001),
                (120, 0x3f0d_000c),
                (125, 0x41),
                (130, 0x4001),
                (131, 0x3000_3000),
                (132, 0x100),
                (133, 0x400_0000),
                (134, 0xc020_0040),
                (135, 0x80),
                (136, 0x4000),
                (137, 0x40),
                (138, 0x400_6000),
                (144, 0x2040_4080),
                (145, (0x11 << 24) | (128 << 12) | 128),
                (148, 0x80),
                (149, 0xc00_0000),
                (192, 0x20),
                (204, 0x100_0001),
                (205, 0x3f0e_063f),
                (210, 0x41),
                (216, 0x3000_3000),
                (217, 0x8100),
                (218, 0x400_3000),
            ],
        );
        words(
            &cmds[1],
            &[
                (120, 0x3f10_000f),
                (125, 5),
                (130, 0),
                (136, 0x4040),
                (138, 0x400_7800),
                (139, 0x4040_0018),
                (140, 0x80),
                (141, 0),
                (143, 0x400_6800),
                (205, 0x3f11_063f),
                (210, 5),
                (224, 0x4040_0018),
                (226, 0x40),
                (228, 0x400_7000),
            ],
        );
        words(&cmds[2], &[(94, 0x800_0140), (107, 0xc), (132, 0x3100), (141, 0x2000), (143, 0x400_8000), (192, 0x2c), (226, 0x2040)]);
        words(
            &cmds[6],
            &[(0, 0x2000), (94, 0x800_0000), (125, 2), (139, 0x4040_0014), (141, 0x202c), (179, 0x800_0000), (210, 2), (226, 0x206c)],
        );
    }

    /// K = 2048, N = 15360 over 128 pixels (single-buffered): commands 3 to 6 and 19 of DEEPX's
    /// compile; K = 7680, N = 2048 (three groups): its commands 6 to 8.
    #[test]
    fn single_buffered_and_three_group_words_match_the_prefill_compiles() {
        let mut p = plan_rows(2048, 15360, 128).unwrap();
        p.place.layer = 3;
        p.place.input = (0x1_e000, 128, 0, false);
        let cmds = commands(&p, 3);
        assert_eq!(cmds.len(), 72);
        words(
            &cmds[0],
            &[
                (94, 0x3c00_01c0),
                (120, 0x3f0f_000e),
                (131, 0x3800_3800),
                (132, 0x780),
                (144, 0x2038_4070),
                (145, 0x221e_01e0),
                (148, 0x3c0),
                (192, 0x38),
                (205, 0x3f10_073f),
                (217, 0x3_c780),
                (218, 0x400_3800),
            ],
        );
        words(
            &cmds[1],
            &[
                (0, 0x2000),
                (94, 0x3c00_0000),
                (125, 0),
                (139, 0x4040_001c),
                (140, 0x3c0),
                (143, 0x400_7800),
                (179, 0x3c00_0000),
                (226, 0x1e0),
            ],
        );
        words(&cmds[2], &[(125, 5), (136, 0x1_e040), (210, 5)]);
        words(&cmds[3], &[(141, 0xf000), (226, 0xf1e0)]);
        words(&cmds[12], &[(107, 0x2a), (132, 0xaf80), (192, 0x62), (217, 0x4_6f80)]);
        words(&cmds[16], &[(144, 0x2038_4070), (146, 0x70), (148, 0x430), (192, 0x38), (217, 0x4_a780)]);
        let mut p = plan_rows(7680, 2048, 128).unwrap();
        p.place.layer = 3;
        p.place.input = (0x4000, 128, 0, false);
        let cmds = commands(&p, 6);
        words(
            &cmds[0],
            &[
                (83, 0xac0),
                (93, 0x2c00_0020),
                (97, 0x1e00_0001),
                (119, 0x17d_05f5),
                (120, 0x3f0b_0008),
                (131, 0x1e00_1e00),
                (134, 0xc078_002b),
            ],
        );
        words(&cmds[1], &[(120, 0x3f10_000d), (125, 1), (136, 0x402b), (139, 0x402b_0004), (143, 0x400_5800), (205, 0x3f11_043f)]);
        words(&cmds[2], &[(83, 0xa80), (93, 0x2800_0020), (119, 0x186_1862), (125, 5), (141, 0x1580), (143, 0x400_8000)]);
    }

    /// Every word of the linear commands of DEEPX's 128-pixel compiles, when their command streams
    /// are at hand: DXCC_ROWS_REF="rmap:K:N:first:input_unit,..." (rmap = the raw `rmap` section,
    /// first = index of the first linear command, input_unit = the INT8 blocks' DRAM unit).
    #[test]
    #[ignore]
    fn whole_streams_match_reference_files() {
        let Ok(spec) = std::env::var("DXCC_ROWS_REF") else { return };
        for item in spec.split(',') {
            let f: Vec<&str> = item.split(':').collect();
            let num = |i: usize| f[i].parse::<usize>().unwrap();
            let refs = dxcc_command::decode(&std::fs::read(f[0]).unwrap()).unwrap();
            let mut p = plan_rows(num(1), num(2), 128).unwrap();
            let first = num(3);
            p.place.layer = refs[first].get(2) >> 16;
            p.place.input = (num(4) as u32, 128, 0, false);
            p.place.weights = (0, (p.n / 16) as u32, (8 * p.n / UNIT) as u32);
            let ours = commands(&p, first);
            assert_eq!(ours.len(), refs.len() - first, "{}", f[0]);
            for (i, (a, b)) in ours.iter().zip(&refs[first..]).enumerate() {
                for w in 0..237 {
                    assert_eq!(a.get(w), b.get(w), "{} command {} word {w}", f[0], first + i);
                }
            }
        }
    }

    /// The first two input conversions of DEEPX's K = 2048, 128-pixel compile, single-buffered.
    #[test]
    fn conversion_words_match_the_prefill_compile() {
        let (inv, off) = (f32::from_bits(0x42fe_ff00), f32::from_bits(0xbf00_7f00));
        let (c, bank) = convert(2048, 64, (0x2000, false), inv, off);
        assert_eq!(bank, 4);
        words(
            &c,
            &[
                (13, 0x60_0088),
                (17, 0x42fe_ff00),
                (18, 0xbf00_7f00),
                (83, 0x1001),
                (85, 0x2000_0004),
                (86, 0x80_0040),
                (94, 0x800_0800),
                (95, 0x40_0001),
                (97, 0x800_0040),
                (116, 0x800),
                (120, 0x3f04_3f00),
                (134, 0x4001_2000),
                (136, 0x2000),
                (201, 0x800),
            ],
        );
        let s = store_blocks(2048, 64, 4, (0x4000, 128, 64));
        words(
            &s,
            &[(0, 0x800), (94, 0x800_0000), (125, 2), (139, 0x4020_0040), (140, 0x80), (141, 0x4040), (142, 0x40), (143, 0x400_2000)],
        );
    }
}
