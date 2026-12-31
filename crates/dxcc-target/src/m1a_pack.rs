// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Packed weights on M1A: 2, 4, 5, 6 or 7 bits per weight instead of 8.
//!
//! Bits 7:3 of the control words 125 (PE0) and 210 (PE1) of a command that fetches weights hold
//! the weight width in bits: 8 for INT8 (what DEEPX's compiler and ours write), 7, 6, 5, 4 and 2
//! for packed weights. For even widths this is the same as width / 2 in bits 4-7. A packed tile
//! keeps the order of an INT8 tile (groups of 64 output channels, one row per input row) but
//! stores each row of 64 lanes in 8 x width bytes, lane l at bits [l w, (l + 1) w), least
//! significant bit first, signed two's complement. The weight fetch (words 131 and 216, both
//! halves) shrinks to width / 8 of the INT8 length. Scales, biases and the input conversion do not
//! change, and on a DX-M1 a packed graph's outputs equal those of the same values stored as INT8
//! (FORMAT.md section 3a). Widths 7 and 5 decode bit-exact on silicon in the same layout; widths 3
//! and 1 do not (wrong outputs), so they are refused.
//!
//! [`pack`] rewrites a command stream and its weight section, [`unpack`] restores the INT8 form.
//! Both reproduce our earlier Python packer, whose outputs are kept in `tests/fixtures/pack`.

use crate::TargetError;
use crate::m1a::{LANES, UNIT};
use dxcc_command::Command;
use std::borrow::Cow;
use std::collections::BTreeMap;

/// Descriptor class of a weight fetch (words 130 and 215).
const FETCH: u32 = 0x4001;
/// Scale and bias loads (first word of PE0 and PE1 descriptors); sources live at +2 (scale) and +4 (bias).
const PREFIX_LOADS: [usize; 2] = [144, 150];

/// Words of one PE's weight fetch: descriptor, tile outputs (low half), input rows (high half),
/// length, source, and the control word carrying the width.
struct Slot {
    fetch: usize,
    n: usize,
    k: usize,
    len: usize,
    src: usize,
    ctrl: usize,
}

const SLOTS: [Slot; 2] =
    [Slot { fetch: 130, n: 94, k: 99, len: 131, src: 132, ctrl: 125 }, Slot { fetch: 215, n: 179, k: 184, len: 216, src: 217, ctrl: 210 }];

/// The control words that carry a width field.
pub const WIDTH_WORDS: [usize; 2] = [125, 210];

/// Weight widths the device decodes.
pub const WIDTHS: [u8; 6] = [2, 4, 5, 6, 7, 8];

/// Widths [`Width::Auto`] picks from: the even widths, so automatic packing gives the same graphs
/// as before odd widths were supported. Name 5 or 7 explicitly to get them.
pub const AUTO_WIDTHS: [u8; 4] = [2, 4, 6, 8];

/// The width bits (7:3) of a control word, read together with bits 10:8. Those three are zero in every
/// graph we have compiled or read, so a graph that sets one has no known width and is refused.
const WIDTH_MASK: u32 = 0xFF << 3;

/// The width field of a control word: the weight width in bits, 0 on a command that
/// fetches no weights.
pub fn width_field(ctrl: u32) -> u32 {
    (ctrl & WIDTH_MASK) >> 3
}

/// The weight width a control word declares, if the device decodes it.
pub fn width(ctrl: u32) -> Option<u8> {
    let f = width_field(ctrl);
    WIDTHS.into_iter().find(|&b| u32::from(b) == f)
}

fn with_width(ctrl: u32, bits: u8) -> u32 {
    (ctrl & !WIDTH_MASK) | (u32::from(bits) << 3)
}

/// The signed grid of a width: [-2^(w-1), 2^(w-1) - 1].
pub fn grid(bits: u8) -> (i8, i8) {
    if bits >= 8 { (i8::MIN, i8::MAX) } else { (-(1i8 << (bits - 1)), (1i8 << (bits - 1)) - 1) }
}

/// The narrowest width whose grid holds every value.
pub fn bits_needed(v: &[i8]) -> u8 {
    required_bits(v.iter().copied())
}

fn required_bits(values: impl Iterator<Item = i8>) -> u8 {
    let (lo, hi) = values.fold((0i8, 0i8), |(lo, hi), x| (lo.min(x), hi.max(x)));
    [2, 4, 5, 6, 7].into_iter().find(|&b| lo >= grid(b).0 && hi <= grid(b).1).unwrap_or(8)
}

fn check_width(bits: u8) -> Result<(), TargetError> {
    if WIDTHS.contains(&bits) { Ok(()) } else { Err(TargetError::Invalid(format!("weight width {bits} (2, 4, 5, 6, 7 or 8)"))) }
}

/// Rows of 64 INT8 lanes as packed rows of 8 x `bits` bytes, lane l at bits [l w, (l + 1) w),
/// least significant bit first. Values outside the width's grid keep only their low bits.
pub fn pack_rows(rows: &[i8], bits: u8) -> Vec<u8> {
    assert!(matches!(bits, 2 | 4 | 5 | 6 | 7) && rows.len().is_multiple_of(LANES), "pack_rows: {} values at {bits} bits", rows.len());
    pack_codes(rows, bits, |v| v as u8)
}

// Four lanes always end on a byte boundary at even widths, including the W6 triplet; at odd
// widths eight lanes fill `bits` bytes.
fn pack_codes<T: Copy>(rows: &[T], bits: u8, byte: impl Fn(T) -> u8) -> Vec<u8> {
    if bits % 2 == 1 {
        let mask = (1u64 << bits) - 1;
        let mut out = Vec::with_capacity(rows.len() * usize::from(bits) / 8);
        for group in rows.as_chunks::<8>().0 {
            let word = group.iter().enumerate().fold(0u64, |acc, (l, &v)| acc | ((u64::from(byte(v)) & mask) << (l * usize::from(bits))));
            out.extend_from_slice(&word.to_le_bytes()[..usize::from(bits)]);
        }
        return out;
    }
    let groups = rows.as_chunks::<4>().0;
    let mut out = vec![0; groups.len() * usize::from(bits / 2)];
    match bits {
        6 => {
            for (dst, group) in out.as_chunks_mut::<3>().0.iter_mut().zip(groups) {
                let [a, b, c, d] = group.map(&byte);
                *dst = [(a & 63) | (b << 6), ((b & 63) >> 2) | (c << 4), ((c & 63) >> 4) | (d << 2)];
            }
        }
        4 => {
            for (dst, group) in out.as_chunks_mut::<2>().0.iter_mut().zip(groups) {
                let [a, b, c, d] = group.map(&byte);
                *dst = [(a & 15) | (b << 4), (c & 15) | (d << 4)];
            }
        }
        2 => {
            for (dst, group) in out.iter_mut().zip(groups) {
                let [a, b, c, d] = group.map(&byte);
                *dst = (a & 3) | ((b & 3) << 2) | ((c & 3) << 4) | (d << 6);
            }
        }
        _ => unreachable!(),
    }
    out
}

/// Inverse of [`pack_rows`]: signed values from packed rows.
pub fn unpack_rows(packed: &[u8], bits: u8) -> Vec<i8> {
    assert!(matches!(bits, 2 | 4 | 5 | 6 | 7), "unpack_rows: {bits} bits");
    let (mask, sign) = ((1u32 << bits) - 1, 1u32 << (bits - 1));
    let mut out = Vec::with_capacity(packed.len() * 8 / bits as usize);
    let (mut acc, mut have) = (0u32, 0u32);
    for &b in packed {
        acc |= u32::from(b) << have;
        have += 8;
        while have >= u32::from(bits) {
            let u = acc & mask;
            out.push(if u & sign != 0 { (u as i32 - (1 << bits)) as i8 } else { u as i8 });
            acc >>= bits;
            have -= u32::from(bits);
        }
    }
    out
}

/// One weight fetch of one command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tile {
    pub cmd: usize,
    /// 0: PE0's fetch (words 130-133), 1: PE1's (215-218)
    pub pe: usize,
    /// Output channels and input rows of the tile (words 94 / 179 low, 99 / 184 high).
    pub n: usize,
    pub k: usize,
    /// Byte offset and length of the fetched bytes in the weight section.
    pub src: usize,
    pub len: usize,
    /// Width the PE's control word declares.
    pub bits: Option<u8>,
    /// Equal halves of the length word, whole groups of 64 outputs, and a length of n K bits / 8
    /// bytes: a weight tile this module can rewrite.
    pub ok: bool,
}

/// Non-tile weight fetch with equal length halves and no prefix load (such as an RMSNorm gamma or
/// constant prefetch): stays INT8, and can relocate verbatim when `compact_prefetch` is set.
fn is_movable_raw(c: &Command, t: &Tile) -> bool {
    let s = &SLOTS[t.pe];
    let (hi, lo) = (c.high(s.len) as usize, c.low(s.len) as usize);
    !t.ok && hi == lo && hi > 0 && PREFIX_LOADS.iter().all(|&base| c.get(base) == 0)
}

/// Every scale and bias load from both PE0 (words 144..150) and PE1 (words 150..156) descriptors:
/// `(cmd, word, start_byte, span_bytes)`. Returns `None` if an active descriptor has a layout whose
/// byte extent cannot be safely verified for relocation.
fn prefix_refs(cmds: &[Command]) -> Option<Vec<(usize, usize, usize, usize)>> {
    let mut refs = Vec::new();
    for (i, c) in cmds.iter().enumerate() {
        for base in PREFIX_LOADS {
            if c.get(base) == 0 {
                continue;
            }
            let seg = (c.low(base) & 0x3FFF) as usize;
            let desc = c.get(base + 1);
            let tag = (desc >> 24) as usize;
            let stride = (desc & 0xFFF) as usize;
            let hi_stride = ((desc >> 12) & 0xFFF) as usize;
            if seg == 0 || tag == 0 || !tag.is_multiple_of(0x11) || hi_stride != stride || stride < seg {
                return None;
            }
            let count = tag / 0x11;
            let extent = (count - 1).checked_mul(stride)?.checked_add(seg)?.checked_mul(UNIT)?;
            for w in [base + 2, base + 4] {
                refs.push((i, w, c.get(w) as usize * UNIT, extent));
            }
        }
    }
    Some(refs)
}

/// Every weight fetch of a command stream, in command order.
pub fn tiles(cmds: &[Command]) -> Vec<Tile> {
    let mut out = Vec::new();
    for (i, c) in cmds.iter().enumerate() {
        for (pe, s) in SLOTS.iter().enumerate() {
            if c.get(s.fetch) != FETCH || c.get(s.len) == 0 {
                continue;
            }
            let (n, k) = (c.low(s.n) as usize, c.high(s.k) as usize);
            let (hi, lo) = (c.high(s.len) as usize, c.low(s.len) as usize);
            let bits = width(c.get(s.ctrl));
            let ok = hi == lo && n > 0 && n.is_multiple_of(LANES) && bits.is_some_and(|b| n * k * b as usize == 8 * UNIT * hi);
            out.push(Tile { cmd: i, pe, n, k, src: c.get(s.src) as usize * UNIT, len: hi * UNIT, bits, ok });
        }
    }
    out
}

/// A width request: a fixed width, or the narrowest that holds a command's values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Width {
    Auto,
    Bits(u8),
}

/// Which width each command's weights get. A command named by index or by layer must be packable
/// at its width; the default skips commands whose fetches are not weight tiles.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Widths {
    /// Commands not named below; `None` keeps them INT8.
    pub default: Option<Width>,
    /// By layer (word 2, high half).
    pub layers: BTreeMap<u32, Width>,
    /// By command index; overrides the layer.
    pub commands: BTreeMap<usize, Width>,
}

impl Widths {
    pub fn all(w: Width) -> Widths {
        Widths { default: Some(w), ..Widths::default() }
    }

    /// The request for command `i` of layer `layer`, and whether it was named.
    fn of(&self, i: usize, layer: u32) -> Option<(Width, bool)> {
        match (self.commands.get(&i), self.layers.get(&layer)) {
            (Some(&w), _) | (None, Some(&w)) => Some((w, true)),
            (None, None) => self.default.map(|w| (w, false)),
        }
    }

    fn check(&self) -> Result<(), TargetError> {
        for w in self.default.iter().chain(self.layers.values()).chain(self.commands.values()) {
            if let Width::Bits(b) = w {
                check_width(*b)?;
            }
        }
        Ok(())
    }
}

/// What [`pack`] did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    /// (command, width) of every command whose weights were rewritten.
    pub commands: Vec<(usize, u8)>,
    pub notes: Vec<String>,
    /// The tiles were moved together (otherwise each was packed where it was).
    pub compacted: bool,
    /// Blocks between tiles moved with them (prefix scales and biases of later layers).
    pub moved_blocks: usize,
    /// Weight section and fetched weight bytes, before and after.
    pub weight_bytes: (usize, usize),
    pub fetch_bytes: (usize, usize),
}

fn invalid<T>(msg: String) -> Result<T, TargetError> {
    Err(TargetError::Invalid(msg))
}

/// Writes `data[i]`, the new bytes of `tiles[i]`, into a new weight section and points the tile
/// sources at them. With `compact`, the tiles follow each other from the first tile on, in source
/// order, and the blocks between them move along when a PE0 (146/148) or PE1 (152/154) prefix word
/// names their start and every loaded prefix span stays within its block; those words follow. Data
/// between tiles that no prefix word names, or a tile this module does not understand, keeps every
/// tile in place: shorter data leaves zeros behind, longer data must fit before the next tile in
/// zeros. Returns the section, whether the tiles were moved together, and the number of blocks
/// moved.
fn relayout(
    cmds: &mut [Command],
    weight: &[u8],
    tiles: &[Tile],
    data: &[Cow<'_, [u8]>],
    compact: bool,
    compact_prefetch: bool,
) -> Result<(Vec<u8>, bool, usize), TargetError> {
    let mut order: Vec<usize> = (0..tiles.len()).collect();
    order.sort_by_key(|&i| (tiles[i].src, tiles[i].cmd, tiles[i].pe));
    for (j, &i) in order.iter().enumerate() {
        let t = &tiles[i];
        if t.src + t.len > weight.len() {
            return invalid(format!("command {}: weight fetch {:#x}+{:#x} outside the weight section", t.cmd, t.src, t.len));
        }
        if let Some(&next) = order.get(j + 1)
            && tiles[next].src < t.src + t.len
        {
            return invalid(format!("commands {} and {}: overlapping weight fetches", t.cmd, tiles[next].cmd));
        }
    }
    let first = tiles[order[0]].src;
    let refs = prefix_refs(cmds);
    // blocks after the first tile that are not tiles
    let mut gaps = Vec::new();
    let mut cur = first;
    for (a0, a1) in order.iter().map(|&i| (tiles[i].src, tiles[i].src + tiles[i].len)).chain([(weight.len(), weight.len())]) {
        if a0 > cur {
            gaps.push((cur, a0));
        }
        cur = cur.max(a1);
    }
    let movable = refs.as_ref().is_some_and(|refs| {
        let spans_ok = refs.iter().all(|&(_, _, start, span)| {
            start
                .checked_add(span)
                .is_some_and(|end| end <= weight.len() && (end <= first || gaps.iter().any(|&(g0, g1)| g0 <= start && end <= g1)))
        });
        let gaps_named = gaps.iter().all(|&(g0, g1)| refs.iter().filter(|r| (g0..g1).contains(&r.2)).map(|r| r.2).min() == Some(g0));
        spans_ok && gaps_named
    });
    let tiles_movable =
        tiles.iter().zip(data).all(|(t, d)| t.ok || (compact_prefetch && is_movable_raw(&cmds[t.cmd], t) && d.len() == t.len));
    // only the word of a one-segment fetch follows its block; a strided one keeps everything in place
    let strided = cmds.iter().any(|c| SLOTS.iter().any(|s| c.get(s.fetch) & !0xfff == FETCH & !0xfff && c.get(s.fetch) != FETCH));
    let moved_together = compact && movable && tiles_movable && !strided;
    let mut out;
    let mut moved: Vec<(usize, usize, usize)> = Vec::new();
    if moved_together {
        // segments in source order: tiles and the blocks between them
        let mut segs: Vec<(usize, Option<usize>)> = order.iter().map(|&i| (tiles[i].src, Some(i))).collect();
        segs.extend(gaps.iter().map(|&(g0, _)| (g0, None)));
        segs.sort();
        let unchanged = weight.len() - tiles.iter().map(|t| t.len).sum::<usize>();
        out = Vec::with_capacity(unchanged + data.iter().map(|d| d.len()).sum::<usize>());
        out.extend_from_slice(&weight[..first]);
        for (start, tile) in segs {
            match tile {
                None => {
                    let end = gaps.iter().find(|g| g.0 == start).unwrap().1;
                    moved.push((start, end, out.len()));
                    out.extend_from_slice(&weight[start..end]);
                }
                Some(i) => {
                    if !out.len().is_multiple_of(UNIT) || !data[i].len().is_multiple_of(UNIT) {
                        return invalid(format!("command {}: tile not on a 64-byte boundary", tiles[i].cmd));
                    }
                    cmds[tiles[i].cmd].set(SLOTS[tiles[i].pe].src, (out.len() / UNIT) as u32);
                    out.extend_from_slice(&data[i]);
                }
            }
        }
    } else {
        out = weight.to_vec();
        for (j, &i) in order.iter().enumerate() {
            let t = &tiles[i];
            let room = order.get(j + 1).map_or(weight.len(), |&n| tiles[n].src);
            let d = &data[i];
            if t.src + d.len() > room || weight[t.src + t.len.min(d.len())..t.src + d.len()].iter().any(|&b| b != 0) {
                return invalid(format!("command {}: no room to rewrite the tile in place", t.cmd));
            }
            out[t.src..t.src + d.len()].copy_from_slice(d);
            out[t.src + d.len()..t.src + t.len.max(d.len())].fill(0);
        }
    }
    if let Some(refs) = &refs {
        for &(i, w, v, _) in refs {
            if let Some(&(g0, _, to)) = moved.iter().find(|&&(g0, g1, _)| (g0..g1).contains(&v)) {
                cmds[i].set(w, ((to + v - g0) / UNIT) as u32);
            }
        }
    }
    Ok((out, moved_together, moved.len()))
}

/// Stores the weights of `cmds` packed: per command the width `widths` asks for (the narrowest
/// that holds its values for [`Width::Auto`]), then each tile packed, the width fields and fetch
/// lengths set and every checksum recomputed. With `compact` the tiles move together and the
/// returned weight section is shorter (see [`relayout`] for when they stay in place).
pub fn pack(cmds: &mut [Command], weight: &[u8], widths: &Widths, compact: bool) -> Result<(Vec<u8>, Report), TargetError> {
    pack_with_prefetch(cmds, weight, widths, compact, false)
}

/// Like [`pack`], with `compact_prefetch` allowing verbatim relocation of non-tile raw prefetches
/// (such as RMSNorm gamma loads in fused `mega` / `sconv` graphs) during weight-section compaction.
pub fn pack_with_prefetch(
    cmds: &mut [Command],
    weight: &[u8],
    widths: &Widths,
    compact: bool,
    compact_prefetch: bool,
) -> Result<(Vec<u8>, Report), TargetError> {
    widths.check()?;
    let ts = tiles(cmds);
    let mut rep = Report { weight_bytes: (weight.len(), weight.len()), ..Report::default() };
    if ts.is_empty() {
        rep.notes.push("no weight fetch: unchanged".into());
        return Ok((weight.to_vec(), rep));
    }
    if let Some(t) = ts.iter().find(|t| t.bits.is_some_and(|b| b != 8)) {
        return invalid(format!("command {}: the weights are packed already (unpack them first)", t.cmd));
    }
    let raw = |t: &Tile| -> Result<&[u8], TargetError> {
        weight.get(t.src..t.src + t.len).ok_or_else(|| TargetError::Invalid(format!("command {}: weight fetch outside the section", t.cmd)))
    };
    let mut by_cmd: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, t) in ts.iter().enumerate() {
        by_cmd.entry(t.cmd).or_default().push(i);
    }
    let mut bits_of: BTreeMap<usize, u8> = BTreeMap::new();
    for (&c, idx) in &by_cmd {
        let Some((want, named)) = widths.of(c, cmds[c].high(2)) else {
            bits_of.insert(c, 8);
            continue;
        };
        if !idx.iter().all(|&i| ts[i].ok) {
            if named && want != Width::Bits(8) {
                return invalid(format!("command {c}: its weight fetch is not a weight tile"));
            }
            rep.notes.push(format!("command {c}: weight fetch not a weight tile, kept INT8"));
            bits_of.insert(c, 8);
            continue;
        }
        let mut need = 2;
        for &i in idx {
            let codes = raw(&ts[i])?.iter().map(|&b| b as i8);
            need = need.max(required_bits(codes));
        }
        // a packed tile must stay whole 64-byte units
        let fits = |b: u8| b == 8 || idx.iter().all(|&i| (ts[i].len / UNIT * b as usize).is_multiple_of(8));
        let b = match want {
            Width::Auto => AUTO_WIDTHS.into_iter().filter(|&b| b >= need).find(|&b| fits(b)).unwrap_or(8),
            Width::Bits(b) if b < need => return invalid(format!("command {c}: the weights need {need} bits, asked for {b}")),
            Width::Bits(b) if !fits(b) => return invalid(format!("command {c}: a {b}-bit tile would not fill whole 64-byte units")),
            Width::Bits(b) => b,
        };
        bits_of.insert(c, b);
    }
    let mut data = Vec::with_capacity(ts.len());
    for t in &ts {
        let bytes = raw(t)?;
        let b = bits_of[&t.cmd];
        data.push(if b == 8 { Cow::Borrowed(bytes) } else { Cow::Owned(pack_codes(bytes, b, |v| v)) });
    }
    let (out, compacted, moved) = relayout(cmds, weight, &ts, &data, compact, compact_prefetch)?;
    if compact && !compacted {
        rep.notes.push("data between the tiles that no prefix word names: packed in place".into());
    }
    for (t, d) in ts.iter().zip(&data) {
        if bits_of[&t.cmd] != 8 {
            let units = (d.len() / UNIT) as u32;
            cmds[t.cmd].set_halves(SLOTS[t.pe].len, units, units);
        }
    }
    for (&c, &b) in &bits_of {
        if b == 8 {
            continue;
        }
        // the control words of the fetches that were rewritten, not of others on the same command
        for w in ts.iter().filter(|t| t.cmd == c).map(|t| SLOTS[t.pe].ctrl) {
            if width(cmds[c].get(w)) == Some(8) {
                let v = with_width(cmds[c].get(w), b);
                cmds[c].set(w, v);
            }
        }
        rep.commands.push((c, b));
    }
    for c in cmds.iter_mut() {
        c.seal();
    }
    rep.compacted = compacted;
    rep.moved_blocks = moved;
    rep.weight_bytes.1 = out.len();
    rep.fetch_bytes = (ts.iter().map(|t| t.len).sum(), data.iter().map(|d| d.len()).sum());
    Ok((out, rep))
}

/// The INT8 form of a packed command stream and weight section (the inverse of [`pack`]); the
/// number of commands that held packed weights. Unpacked tiles move apart again when the packed
/// ones were moved together, so `unpack(pack(x)) == x` for the graphs both compilers write.
pub fn unpack(cmds: &mut [Command], weight: &[u8]) -> Result<(Vec<u8>, usize), TargetError> {
    let ts = tiles(cmds);
    let packed: Vec<bool> = ts.iter().map(|t| t.bits.is_some_and(|b| b != 8)).collect();
    if !packed.contains(&true) {
        return Ok((weight.to_vec(), 0));
    }
    let mut data = Vec::with_capacity(ts.len());
    for (t, &p) in ts.iter().zip(&packed) {
        if p && !t.ok {
            return invalid(format!("command {}: a packed fetch whose length does not match its tile", t.cmd));
        }
        let bytes = weight
            .get(t.src..t.src + t.len)
            .ok_or_else(|| TargetError::Invalid(format!("command {}: weight fetch outside the section", t.cmd)))?;
        data.push(if p {
            Cow::Owned(unpack_rows(bytes, t.bits.unwrap()).into_iter().map(|v| v as u8).collect())
        } else {
            Cow::Borrowed(bytes)
        });
    }
    let (out, _, _) = relayout(cmds, weight, &ts, &data, true, true)?;
    let mut done: Vec<usize> = Vec::new();
    for ((t, d), &p) in ts.iter().zip(&data).zip(&packed) {
        if p {
            let units = (d.len() / UNIT) as u32;
            cmds[t.cmd].set_halves(SLOTS[t.pe].len, units, units);
            done.push(t.cmd);
        }
    }
    done.dedup();
    for &c in &done {
        for w in WIDTH_WORDS {
            if width(cmds[c].get(w)).is_some_and(|b| b != 8) {
                let v = with_width(cmds[c].get(w), 8);
                cmds[c].set(w, v);
            }
        }
    }
    for c in cmds.iter_mut() {
        c.seal();
    }
    Ok((out, done.len()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::m1a_check;

    /// A seeded stream of values on the grid of `bits`.
    fn values(n: usize, bits: u8, seed: u64) -> Vec<i8> {
        let (lo, hi) = grid(bits.min(8));
        let span = (i32::from(hi) - i32::from(lo) + 1) as u64;
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (i64::from(lo) + (s % span) as i64) as i8
            })
            .collect()
    }

    #[test]
    fn pack_all_byte_values_in_each_lane() {
        let codes: Vec<i8> = (0..256).flat_map(|i| [i as i8, !(i as i8), (i + 17) as i8, (i + 65) as i8]).collect();
        for bits in [2, 4, 5, 6, 7] {
            let mut expected = vec![0u8; codes.len() * bits / 8];
            for (i, &v) in codes.iter().enumerate() {
                for bit in 0..bits {
                    let at = i * bits + bit;
                    expected[at / 8] |= ((v as u8 >> bit) & 1) << (at % 8);
                }
            }
            assert_eq!(pack_rows(&codes, bits as u8), expected);
        }
    }

    #[test]
    fn rows_round_trip_and_lane_order() {
        for b in [2u8, 4, 5, 6, 7] {
            let v = values(64 * 7, b, u64::from(b));
            let p = pack_rows(&v, b);
            assert_eq!(p.len(), 7 * 8 * b as usize);
            assert_eq!(unpack_rows(&p, b), v);
        }
        // 4 bits: lane 0 in the low nibble of byte 0, lane 1 in its high nibble
        let mut row = [0i8; 64];
        row[0] = -1;
        row[1] = 3;
        row[63] = -8;
        let p = pack_rows(&row, 4);
        assert_eq!((p[0], p[31]), (0x3F, 0x80));
        // 6 bits: lane 1 spans bytes 0 and 1
        let mut row = [0i8; 64];
        row[1] = -32;
        let p = pack_rows(&row, 6);
        assert_eq!((p[0], p[1]), (0x00, 0x08));
        // 2 bits: four lanes per byte
        let mut row = [0i8; 64];
        row[..4].copy_from_slice(&[1, -1, -2, 0]);
        assert_eq!(pack_rows(&row, 2)[0], 0b00_10_11_01);
        assert_eq!((bits_needed(&[1, -2]), bits_needed(&[7, -8]), bits_needed(&[31, -32]), bits_needed(&[-65])), (2, 4, 6, 8));
        assert_eq!((bits_needed(&[15, -16]), bits_needed(&[-33]), bits_needed(&[63, -64]), bits_needed(&[64])), (5, 7, 7, 8));
        // 5 bits: lane 1 spans bytes 0 and 1; 7 bits: lane 7 fills the top of byte 6
        let mut row = [0i8; 64];
        row[1] = -16;
        let p = pack_rows(&row, 5);
        assert_eq!((p[0], p[1]), (0x00, 0x02));
        let mut row = [0i8; 64];
        row[7] = -1;
        let p = pack_rows(&row, 7);
        assert_eq!((p[5], p[6], p[7]), (0x00, 0xFE, 0x00));
    }

    #[test]
    fn width_field_reads_bits_7_to_3_and_refuses_higher_bits() {
        // the control words DX-COM and the w7-width kit wrote: INT8 0x41, W7 0x39, W6 0x31, W5 0x29, W4 0x21, W2 0x11
        for (ctrl, bits) in [(0x41, 8), (0x39, 7), (0x31, 6), (0x29, 5), (0x21, 4), (0x11, 2)] {
            assert_eq!(width(ctrl), Some(bits), "{ctrl:#x}");
            assert_eq!(with_width(0x41, bits), ctrl);
            assert_eq!(with_width(0x1845, bits), ctrl | 0x1804);
        }
        // 3 and 1 bits decode wrongly on silicon; 0 is a command without a fetch
        for ctrl in [0x19, 0x09, 0x01, 0x81, 0x441] {
            assert_eq!(width(ctrl), None, "{ctrl:#x}");
        }
    }

    /// A linear layer of `n` outputs over `k` inputs built by the graph builder, its weights on
    /// the grid of `bits`; returns the commands, the weight section and the INT8 matrix.
    fn graph(k: usize, n: usize, bits: u8, pixels: usize) -> (Vec<Command>, Vec<u8>, Vec<i8>) {
        use crate::m1a_graph::GraphBuilder;
        let mut g = GraphBuilder::new(n * pixels);
        let x = g.alloc_i8(k * pixels).unwrap();
        if pixels == 1 {
            g.input_flat(k, 10.0, 0.0, x).unwrap();
        } else {
            g.input_pixels(k, pixels, 10.0, 0.0, x).unwrap();
        }
        let q = values(n * k, bits, (k + n) as u64);
        let out = g.output();
        g.linear(x, pixels, &q, &vec![0.01; n], &vec![0.5; n], out).unwrap();
        let ng = g.finish().unwrap();
        (dxcc_command::decode(&ng.rmap).unwrap(), ng.weight, q)
    }

    /// Generous INPUT and OUTPUT regions: only the weight side changes here.
    fn regions(weight: usize) -> m1a_check::Regions {
        m1a_check::Regions { weight: weight as u64, input: 1 << 30, output: 1 << 30 }
    }

    #[test]
    fn packs_and_unpacks_a_linear_layer() {
        for (k, n, pixels) in [(2048, 2048, 1), (1024, 3072, 2), (128, 640, 1)] {
            for b in [2u8, 4, 6] {
                let (cmds, weight, q) = graph(k, n, b, pixels);
                let mut packed = cmds.clone();
                let (w, rep) = pack(&mut packed, &weight, &Widths::all(Width::Auto), true).unwrap();
                assert!(rep.compacted, "{k}x{n} at {b}: {rep:?}");
                assert!(rep.commands.iter().all(|&(_, x)| x == b));
                let prefix = 8 * n.next_multiple_of(16);
                assert_eq!(w.len(), prefix + n * k * b as usize / 8, "{k}x{n} at {b}");
                assert_eq!(rep.fetch_bytes.1 * 8, rep.fetch_bytes.0 * b as usize);
                assert!(m1a_check::check(&packed, &regions(w.len())).is_empty());
                // every packed tile decodes to the INT8 tile it replaced
                let before = tiles(&cmds);
                let after = tiles(&packed);
                assert_eq!(before.len(), after.len());
                for (t0, t1) in before.iter().zip(&after) {
                    assert_eq!((t1.bits, t1.ok, t1.len * 8), (Some(b), true, t0.len * b as usize));
                    let dec = unpack_rows(&w[t1.src..t1.src + t1.len], b);
                    assert!(dec.iter().zip(&weight[t0.src..t0.src + t0.len]).all(|(&a, &c)| a == c as i8));
                }
                // and the INT8 form comes back byte for byte
                let mut back = packed.clone();
                let (w2, count) = unpack(&mut back, &w).unwrap();
                assert_eq!(count, rep.commands.len());
                assert_eq!((back == cmds, w2 == weight), (true, true), "{k}x{n} at {b}");
                // and the restored section holds the layer's matrix
                let plan = crate::m1a::plan(crate::LinearSpec { k, n, flat_input: false }).unwrap();
                let (q2, _, _) = crate::m1a::unpack_weights(&plan, &w2).unwrap();
                assert_eq!(q2, q);
            }
        }
    }

    #[test]
    fn widths_by_command_and_layer() {
        let (cmds, weight, _) = graph(2048, 2048, 4, 1);
        let fetching: Vec<usize> = tiles(&cmds).iter().map(|t| t.cmd).collect();
        let (first, last) = (fetching[0], *fetching.last().unwrap());
        // one command at 4 bits, the rest INT8
        let w = Widths { commands: [(first, Width::Bits(4))].into(), ..Widths::default() };
        let mut c = cmds.clone();
        let (out, rep) = pack(&mut c, &weight, &w, true).unwrap();
        assert_eq!(rep.commands, vec![(first, 4)]);
        let issues = m1a_check::check(&c, &regions(out.len()));
        assert!(issues.is_empty(), "{issues:?}");
        assert_eq!(width(c[first].get(125)), Some(4));
        assert_eq!(width(c[last].get(125)), Some(8));
        // a layer at 6 bits with one command at 8
        let layer = cmds[first].high(2);
        let w = Widths { layers: [(layer, Width::Bits(6))].into(), commands: [(last, Width::Bits(8))].into(), ..Widths::default() };
        let mut c = cmds.clone();
        let (_, rep) = pack(&mut c, &weight, &w, true).unwrap();
        assert!(rep.commands.iter().all(|&(i, b)| b == 6 && i != last));
        assert_eq!(rep.commands.len(), fetching.iter().collect::<std::collections::BTreeSet<_>>().len() - 1);
        // too narrow a width is refused, as is an unknown one
        assert!(pack(&mut cmds.clone(), &weight, &Widths::all(Width::Bits(2)), true).is_err());
        assert!(pack(&mut cmds.clone(), &weight, &Widths::all(Width::Bits(3)), true).is_err());
        // packing twice is refused
        let mut c = cmds.clone();
        let (out, _) = pack(&mut c, &weight, &Widths::all(Width::Auto), true).unwrap();
        assert!(pack(&mut c.clone(), &out, &Widths::all(Width::Auto), true).is_err());
    }

    #[test]
    fn packs_in_place_when_unnamed_data_sits_between_tiles() {
        let (cmds, mut weight, _) = graph(2048, 2048, 6, 1);
        let ts = tiles(&cmds);
        // move the second tile one unit up and leave an unnamed unit of data in front of it
        let t = ts.iter().map(|t| t.src).filter(|&s| s > ts[0].src).min().unwrap();
        let mut cmds = cmds;
        let mut w2 = weight[..t].to_vec();
        w2.extend_from_slice(&[7u8; UNIT]);
        w2.extend_from_slice(&weight[t..]);
        for c in cmds.iter_mut() {
            for s in &SLOTS {
                if c.get(s.fetch) == FETCH && c.get(s.src) as usize * UNIT >= t {
                    let v = c.get(s.src) + 1;
                    c.set(s.src, v);
                }
            }
        }
        weight = w2;
        let mut c = cmds.clone();
        let (out, rep) = pack(&mut c, &weight, &Widths::all(Width::Auto), true).unwrap();
        assert!(!rep.compacted && out.len() == weight.len());
        assert_eq!(&out[t..t + UNIT], &[7u8; UNIT]);
        let (back, _) = unpack(&mut c.clone(), &out).unwrap();
        assert_eq!(back, weight);
        // the same without compaction asked for
        let mut c2 = cmds.clone();
        let (out2, rep2) = pack(&mut c2, &weight, &Widths::all(Width::Auto), false).unwrap();
        assert_eq!((out2, c2, rep2.compacted), (out, c, false));
    }

    #[test]
    fn many_pixel_tiles_pack_on_their_fetching_commands() {
        use crate::TensorLayout;
        use crate::m1a_graph::{Blocks, GraphBuilder};
        let (k, n, px) = (2048, 2048, 128);
        let mut g = GraphBuilder::new(n * px);
        let layout = TensorLayout {
            shape_encoded: vec![1, px, k],
            align_unit: 64,
            transpose: None,
            size: k * px,
            name_encoded: "%arg0",
            region: "INPUT",
            formatted: None,
        };
        let x: Blocks = g.input_blocks(k, px, layout).unwrap();
        let q = values(n * k, 6, 3);
        let out = g.output();
        g.linear_rows(x, (0, px), (&q, &vec![0.01; n], &vec![0.0; n]), out).unwrap();
        let ng = g.finish().unwrap();
        let cmds = dxcc_command::decode(&ng.rmap).unwrap();
        let mut c = cmds.clone();
        let (w, rep) = pack(&mut c, &ng.weight, &Widths::all(Width::Auto), true).unwrap();
        assert!(rep.compacted && !rep.commands.is_empty());
        // commands that reuse a tile keep field 0
        for (a, b) in cmds.iter().zip(&c) {
            if a.get(130) == 0 && a.get(0) == crate::m1a::CLS_LINEAR {
                assert_eq!((width_field(a.get(125)), width_field(b.get(125))), (0, 0));
            }
        }
        let (back, _) = unpack(&mut c, &w).unwrap();
        assert_eq!((back, c), (ng.weight, cmds));
    }

    #[test]
    fn pe1_prefix_relocation_and_span_fallback() {
        // Public Tile shape remains unchanged (no movable_raw field).
        let _tile = Tile { cmd: 0, pe: 0, n: 64, k: 64, src: 0, len: 4096, bits: Some(8), ok: true };

        // Build a 2-layer stream where layer 0 packs to 6 bits and layer 1 has both PE0 (144..150)
        // and PE1 (150..156) prefix loads pointing into a shared block placed after layer 0's tile.
        let (cmds0, w0, _) = graph(128, 128, 6, 1);
        let t0 = tiles(&cmds0);
        let t0_end = t0.iter().map(|t| t.src + t.len).max().unwrap();
        let mut cmds = cmds0.clone();
        let mut weight = w0[..t0_end].to_vec();
        let block_start = weight.len();
        // Shared block: PE0 scales (256B), PE1 scales (256B), PE0 biases (256B), PE1 biases (256B).
        for byte in [0x11u8, 0x22, 0x33, 0x44] {
            weight.extend_from_slice(&[byte; 4 * UNIT]);
        }
        let mut pe_cmd = Command::default();
        let last_layer = cmds0.last().unwrap().high(2);
        pe_cmd.set_halves(2, last_layer + 1, cmds0.len() as u32);
        pe_cmd.set(120, 0x3F3F_3F3F);
        pe_cmd.set(205, 0x3F3F_3F3F);
        let seg = 4u32;
        let head = ((0x2000 | (seg / 2)) << 16) | 0x4000 | ((seg & 1) << 15) | seg;
        let desc = (0x11 << 24) | (seg << 12) | seg;
        let u0 = (block_start / UNIT) as u32;
        pe_cmd.set(144, head);
        pe_cmd.set(145, desc);
        pe_cmd.set(146, u0);
        pe_cmd.set(147, 2 << 26); // PE0 scale
        pe_cmd.set(148, u0 + 8);
        pe_cmd.set(149, 3 << 26); // PE0 bias
        pe_cmd.set(150, head);
        pe_cmd.set(151, desc);
        pe_cmd.set(152, u0 + 4);
        pe_cmd.set(153, 4 << 26); // PE1 scale
        pe_cmd.set(154, u0 + 12);
        pe_cmd.set(155, 5 << 26); // PE1 bias
        pe_cmd.seal();
        cmds.push(pe_cmd);

        let mut c = cmds.clone();
        let (out, rep) = pack_with_prefetch(&mut c, &weight, &Widths::all(Width::Auto), true, true).unwrap();
        assert!(rep.compacted && rep.moved_blocks == 1 && out.len() < weight.len(), "{rep:?}");
        let moved_pe = c.last().unwrap();
        let shift = (weight.len() - out.len()) / UNIT;
        assert!(shift > 0);
        assert_eq!(moved_pe.get(146), u0 - shift as u32);
        assert_eq!(moved_pe.get(152), u0 + 4 - shift as u32);
        assert_eq!(moved_pe.get(148), u0 + 8 - shift as u32);
        assert_eq!(moved_pe.get(154), u0 + 12 - shift as u32);
        let issues = m1a_check::check(&c, &regions(out.len()));
        assert!(issues.is_empty(), "{issues:?}");
        let (back, _) = unpack(&mut c, &out).unwrap();
        assert_eq!((&back, &c), (&weight, &cmds));

        // Unrecognized PE1 descriptor tag must refuse compaction and fall back to in-place packing.
        let mut bad_tag = cmds.clone();
        bad_tag.last_mut().unwrap().set(151, 0x1300_0000 | (seg << 12) | seg);
        bad_tag.last_mut().unwrap().seal();
        let (out_bad, rep_bad) = pack_with_prefetch(&mut bad_tag, &weight, &Widths::all(Width::Auto), true, true).unwrap();
        assert!(!rep_bad.compacted && out_bad.len() == weight.len());

        // PE1 span extending past the weight section / straddling boundaries must fall back to in-place.
        let mut bad_span = cmds.clone();
        bad_span.last_mut().unwrap().set(154, (weight.len() / UNIT - 1) as u32);
        bad_span.last_mut().unwrap().seal();
        let (out_span, rep_span) = pack_with_prefetch(&mut bad_span, &weight, &Widths::all(Width::Auto), true, true).unwrap();
        assert!(!rep_span.compacted && out_span.len() == weight.len());
        // m1a_check also catches out-of-bounds PE1 prefix loads.
        let pe1_issues = m1a_check::check(&bad_span, &regions(out_span.len()));
        assert!(pe1_issues.iter().any(|s| s.contains("PE1 bias load")), "{pe1_issues:?}");
    }

    #[test]
    fn packing_leaves_strided_fetches_in_place() {
        let (cmds0, w0, _) = graph(128, 128, 6, 1);
        let t0_end = tiles(&cmds0).iter().map(|t| t.src + t.len).max().unwrap();
        let mut cmds = cmds0.clone();
        let mut weight = w0[..t0_end].to_vec();
        let block_start = weight.len();
        let u0 = (block_start / UNIT) as u32;
        // Layer 1 prefix: 4 units of scales, 4 units of biases.
        weight.extend_from_slice(&[0x11u8; 4 * UNIT]);
        weight.extend_from_slice(&[0x22u8; 4 * UNIT]);
        // Layer 1 strided weight fetch: 2 segments of 0x10 units, stride 0x20 (span 0x30 units).
        let u_strided = (weight.len() / UNIT) as u32;
        weight.extend_from_slice(&[0x5Au8; 0x10 * UNIT]);
        weight.extend_from_slice(&[0x00u8; 0x10 * UNIT]);
        weight.extend_from_slice(&[0xA5u8; 0x10 * UNIT]);

        let mut c1 = Command::default();
        let last_layer = cmds0.last().unwrap().high(2);
        c1.set(0, crate::m1a::CLS_LINEAR);
        c1.set(1, 0x2000_0200);
        c1.set_halves(2, last_layer + 1, cmds0.len() as u32);
        c1.set(13, 0x1_0280);
        c1.set(83, 0x4000);
        c1.set(94, 0x40_0040);
        c1.set(95, 0x8_0020);
        c1.set(96, 0x100);
        c1.set(97, (64 << 16) | 9);
        c1.set(98, (0x20 << 16) | 0x40);
        c1.set(99, (64 << 16) | 0x18C0);
        c1.set(113, 0x2000_0004);
        c1.set(120, 0x3F02_0001);
        c1.set(125, 0x41);
        c1.set(130, 0x4002);
        c1.set(131, 0x0010_0020);
        c1.set(132, u_strided);
        c1.set(133, 0x400_0000);
        c1.set(144, 0x2002_4004);
        c1.set(145, 0x1100_4004);
        c1.set(146, u0);
        c1.set(147, crate::m1a::SCALE_BASES[0]);
        c1.set(148, u0 + 4);
        c1.set(149, crate::m1a::SCALE_BASES[0] + crate::m1a::BIAS_OFFSET);
        c1.set(177, 0x8001_0000);
        c1.set(205, 0x3F3F_3F3F);
        c1.seal();
        cmds.push(c1);

        assert!(m1a_check::check(&cmds, &regions(weight.len())).is_empty());

        let (out, _rep) = pack(&mut cmds, &weight, &Widths::all(Width::Auto), true).unwrap();
        let issues = m1a_check::check(&cmds, &regions(out.len()));
        assert!(issues.is_empty(), "packed stream with strided weight fetch failed check: {issues:?}");
        let at = cmds.last().unwrap().get(132) as usize * UNIT;
        assert_eq!(&out[at..at + 0x10 * UNIT], &[0x5Au8; 0x10 * UNIT]);
        assert_eq!(&out[at + 0x20 * UNIT..at + 0x30 * UNIT], &[0xA5u8; 0x10 * UNIT]);
    }
}
