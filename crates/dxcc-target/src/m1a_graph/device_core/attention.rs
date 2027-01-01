// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
//! Resident FP24-vector attention over the v1 TTS slab.

use super::super::{NONE4, m1a};
use super::*;
use crate::m1a_graph::chunks_of;
use dxcc_command::Command;

const TILE: usize = 16;
// The longer Qwen3-VL text slab has contiguous, head-major K and V.
const TEXT_CAPACITY: usize = 6144;
// Valid Q/K components are bounded by 16. This sentinel stays below the
// minimum scaled score even when every product has the same sign.
const SENTINEL: f32 = -8192.0;

#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub width: usize,
    pub capacity: usize,
    pub heads: usize,
    pub kv_heads: usize,
    /// Width of the residual carried byte-for-byte past attention.
    pub residual: usize,
    /// Cache order [plane, position, head, channel]. The default is
    /// [head, plane, position, channel].
    pub packed: bool,
}

impl Shape {
    fn check(self) -> Result<(), TargetError> {
        let max_capacity = if (self.width, self.heads, self.kv_heads, self.residual, self.packed) == (128, 16, 8, 2048, false) {
            TEXT_CAPACITY
        } else {
            2048
        };
        if !matches!(self.width, 64 | 128)
            || !(64..=max_capacity).contains(&self.capacity)
            || !self.capacity.is_multiple_of(64)
            || !(1..=32).contains(&self.heads)
            || self.kv_heads == 0
            || !self.heads.is_multiple_of(self.kv_heads)
            || self.residual > 4096
            || !self.residual.is_multiple_of(64)
        {
            return unsupported(format!("invalid resident attention geometry {self:?}"));
        }
        Ok(())
    }

    pub fn input_name(self) -> String {
        let Self { width, capacity, heads, kv_heads, residual, packed } = self;
        let order = if packed { "position" } else { "head" };
        format!("kv_v1_d{width}_c{capacity}_h{heads}_g{kv_heads}_r{residual}_{order}")
    }

    fn q_words(self) -> usize {
        self.heads * self.width
    }

    fn residual_at(self) -> usize {
        self.q_words() + 2 * self.kv_heads * self.width
    }

    fn mask_at(self) -> usize {
        self.residual_at() + self.residual
    }

    fn cache_at(self) -> usize {
        self.mask_at() + self.capacity
    }

    fn cache_row(self, head: usize, plane: usize, pos: usize) -> usize {
        self.cache_at()
            + self.width
                * if self.packed { (plane * self.capacity + pos) * self.kv_heads + head } else { (2 * head + plane) * self.capacity + pos }
    }
}

/// INPUT contains the full layer slab. Mask lanes must be 0 or 1, with any
/// valid subset permitted, including an empty row. Q and K components must
/// be finite and bounded by 16 in magnitude. K/V storage starts at finite
/// zero. RMSNorm/rotary and appends precede this graph. OUTPUT starts with
/// [context, residual], followed by private work.
pub fn attention_graph(shape: Shape, pv_planes: u8) -> Result<NpuGraph, TargetError> {
    shape.check()?;
    if pv_planes > 2 {
        return unsupported("resident PV supports 0, 1 or 2 INT8 planes");
    }
    let Shape { width, capacity, heads, kv_heads, residual, .. } = shape;
    let tile = if capacity > 2048 { 64 } else { TILE };
    let mut g = GraphBuilder::new(shape.q_words() + residual);
    let out = g.output();
    let input = g.input_f32(shape.cache_at() + 2 * kv_heads * capacity * width)?;
    let mask = g.alloc_f32(capacity)?;
    g.scale(input.slice(shape.mask_at(), capacity), 1.0, mask)?;
    let excluded = g.alloc_f32(capacity)?;
    g.scale(mask, -SENTINEL, excluded)?;
    g.add_const(excluded, &vec![SENTINEL; capacity], excluded)?;

    let scores = g.alloc_f32(capacity)?;
    let max = g.alloc_f32(LANES)?;
    let den = g.alloc_f32(LANES)?;
    let inv = g.alloc_f32(LANES)?;
    let context_tile = g.alloc_f32(width)?;
    let camera = if (width, heads, kv_heads, residual, pv_planes) == (64, 16, 16, 0, 0) {
        Some((g.alloc_f32(VALUE_ROWS * width)?, g.alloc_f32(capacity / TILE * width)?))
    } else {
        None
    };
    let packed_values = (shape.packed && camera.is_none()).then(|| g.alloc_f32(tile * width)).transpose()?;
    let planes = if pv_planes > 0 { Some((g.alloc_i8(capacity)?, g.alloc_f32(capacity)?)) } else { None };
    for head in 0..heads {
        let kv = head / (heads / kv_heads);
        let q_at = head * width;
        if camera.is_some() {
            camera_scores(&mut g, shape, head, scores);
        } else {
            for pos in (0..capacity).step_by(tile) {
                emit_scores(&mut g, shape, q_at, kv, pos, tile, scores);
            }
        }
        g.scale(scores, (width as f32).sqrt().recip(), scores)?;
        g.binary(Binary::Mul, scores, mask, scores)?;
        g.binary(Binary::Add, scores, excluded, scores)?;
        reduce_max(&mut g, scores, max)?;
        broadcast(&mut g, 0xc080, scores, max);
        exp(&mut g, scores, scores)?;
        g.binary(Binary::Mul, scores, mask, scores)?;
        if capacity <= 2048 {
            sum(&mut g, scores, den);
            reciprocal(&mut g, den, inv)?;
        } else {
            let part = g.alloc_f32(LANES)?;
            for (start, len) in chunks_of(capacity, 2048) {
                sum(&mut g, scores.slice(start, len), if start == 0 { den } else { part });
                if start != 0 {
                    g.binary(Binary::Add, den, part, den)?;
                }
            }
            g.free(part)?;
            reciprocal_bounded(&mut g, den, inv, TEXT_CAPACITY as f32)?;
        }
        if let Some((q, high)) = planes {
            // Form INT8 planes of unnormalized exp weights. Accumulate the
            // numerator with the reconstructed weights on the vector unit.
            const SCALE: f32 = 127.0;
            g.quant_act(scores, &Pwl::linear(SCALE), q, None)?;
            g.dequant(q, SCALE.recip(), 0.0, high)?;
            if pv_planes == 2 {
                g.binary_scaled(Binary::Add, scores, 1.0, high, -1.0, scores)?;
                g.quant_act(scores, &Pwl::linear(SCALE * SCALE), q, None)?;
                g.dequant(q, (SCALE * SCALE).recip(), 0.0, scores)?;
                g.binary(Binary::Add, high, scores, high)?;
            }
        } else {
            broadcast(&mut g, 0x8080, scores, inv);
        }

        let context = out.slice(q_at, width);
        if let Some((scratch, tiles)) = camera {
            camera_values(&mut g, shape, head, scores, scratch, tiles, context)?;
            continue;
        }
        let weights = planes.map_or(scores, |(_, high)| high);
        for pos in (0..capacity).step_by(tile) {
            let dest = if pos == 0 { context } else { context_tile };
            values(&mut g, width, pos, tile, weights, dest, packed_values, |g, layer, start| {
                emit_tile(g, layer, shape, kv, 1, start, TILE);
            });
            if pos != 0 {
                g.binary(Binary::Add, context, context_tile, context)?;
            }
        }
        if planes.is_some() {
            broadcast(&mut g, 0x8080, context, inv);
        }
    }
    if residual != 0 {
        let layer = g.next_layer();
        let units = (residual / 16) as u32;
        emit_input(&mut g, layer, shape.residual_at(), units, sram(1));
        emit_store_1pe(&mut g, layer, CLS_STORE, residual, units, out.at + (shape.q_words() / 16) as u32, 1);
    }
    finish(g)
}

pub(super) fn emit_input(g: &mut GraphBuilder, layer: u32, from_words: usize, units: u32, sram_at: u32) {
    let mut cmd = Command::default();
    cmd.set(120, NONE4);
    cmd.set_halves(134, m1a::DMA, units);
    cmd.set(135, units);
    cmd.set(136, (from_words / 16) as u32);
    cmd.set(137, units);
    cmd.set(138, sram_at);
    cmd.set(205, NONE4);
    g.push(cmd, layer);
}

fn emit_tile(g: &mut GraphBuilder, layer: u32, shape: Shape, kv: usize, plane: usize, pos: usize, tile: usize) {
    let units = (shape.width / 16) as u32;
    if shape.packed && shape.kv_heads > 1 {
        for row in 0..tile {
            emit_input(g, layer, shape.cache_row(kv, plane, pos + row), units, sram(1) + row as u32 * units);
        }
    } else {
        emit_input(g, layer, shape.cache_row(kv, plane, pos), units * tile as u32, sram(1));
    }
}

fn emit_scores(g: &mut GraphBuilder, shape: Shape, q_at: usize, kv: usize, pos: usize, tile: usize, out: Tensor) {
    let layer = g.next_layer();
    let q_units = (shape.width / 16) as u32;
    let tile_units = q_units * tile as u32;
    emit_input(g, layer, q_at, q_units, sram(2));
    emit_tile(g, layer, shape, kv, 0, pos, tile);
    let mut mul = GraphBuilder::sram_op(0x8080, tile_units, 1, 2, 3);
    mul.set(87, 1);
    mul.set_halves(88, q_units, 0);
    mul.set_halves(89, tile as u32, 0);
    g.push(mul, layer);
    let batch_units = q_units * TILE as u32;
    for start in (0..tile).step_by(TILE) {
        let bank = if start == 0 {
            3
        } else {
            emit_copy_1pe(g, layer, 1, batch_units, batch_units, sram(3) + q_units * start as u32, batch_units, sram(5));
            5
        };
        emit_sum_1pe(g, layer, shape.width as u32, TILE as u32, bank, 4);
        emit_store_1pe(g, layer, CLS_STORE, LANES, 1, out.at + ((pos + start) / 16) as u32, 4);
    }
}

pub(super) fn broadcast(g: &mut GraphBuilder, op: u32, vec: Tensor, scalar: Tensor) {
    for (start, len) in chunks_of(vec.ch, 2048) {
        let vec = vec.slice(start, len);
        let layer = g.next_layer();
        let units = vec.units();
        emit_prefetch_output_1pe(g, layer, Some((vec.at, units, 1)), Some((scalar.at, 1, 2)));
        let mut cmd = GraphBuilder::sram_op(op, units, 1, 2, 3);
        cmd.set(75, (1 << 24) | (units << 16) | vec.ch as u32);
        g.push(cmd, layer);
        emit_store_1pe(g, layer, CLS_STORE, vec.ch, units, vec.at, 3);
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn values(
    g: &mut GraphBuilder,
    width: usize,
    pos: usize,
    tile: usize,
    probabilities: Tensor,
    out: Tensor,
    product_scratch: Option<Tensor>,
    mut load: impl FnMut(&mut GraphBuilder, u32, usize),
) {
    let layer = g.next_layer();
    let row_units = (width / 16) as u32;
    let batch_units = row_units * TILE as u32;
    // The probability broadcast addresses at most 16 rows. For the larger
    // text tiles, put each batch in a contiguous SRAM range before reducing.
    for start in (0..tile).step_by(TILE) {
        load(g, layer, pos + start);
        emit_prefetch_output_1pe(g, layer, Some((probabilities.at + ((pos + start) / 16) as u32, 1, 2)), None);
        let mut mul = GraphBuilder::sram_op(0x8080, batch_units, 1, 2, 3);
        mul.set(75, (1 << 24) | (row_units << 16) | width as u32);
        g.push(mul, layer);
        if tile > TILE {
            let dst = sram(6) + row_units * start as u32;
            emit_copy_1pe(g, layer, 1, batch_units, batch_units, sram(3), batch_units, dst);
        }
    }
    let mut bank = if tile > TILE { 6 } else { 3 };
    let mut rows = tile as u32 / 2;
    if let Some(scratch) = product_scratch {
        debug_assert_eq!(tile, TILE);
        let half = row_units * rows;
        // Drain the product before reading its upper half.
        emit_store_1pe(g, layer, CLS_STORE, tile * width, 2 * half, scratch.at, 3);
        if batch_units == 512 {
            // Wide MLA sums need the same drain before each reduction step.
            // Keep the 8/4/2/1 reduction order and its FP24 rounding points.
            while rows > 0 {
                let layer = g.next_layer();
                let units = row_units * rows;
                emit_prefetch_output_1pe(g, layer, Some((scratch.at, units, 1)), Some((scratch.at + units, units, 2)));
                emit_sram_bin_1pe(g, layer, 0x4080, units, 1, 2, 3);
                let dest = if rows == 1 { out } else { scratch };
                emit_store_1pe(g, layer, CLS_STORE, width * rows as usize, units, dest.at, 3);
                rows /= 2;
            }
            return;
        }
        emit_prefetch_output_1pe(g, layer, Some((scratch.at, half, 1)), Some((scratch.at + half, half, 2)));
        emit_sram_bin_1pe(g, layer, 0x4080, half, 1, 2, 3);
        rows /= 2;
    }
    while rows > 0 {
        let units = row_units * rows;
        let next = if bank == 3 { 5 } else { 3 };
        emit_copy_1pe(g, layer, 1, units, units, sram(bank) + units, units, sram(4));
        emit_sram_bin_1pe(g, layer, 0x4080, units, bank as u8, 4, next as u8);
        bank = next;
        rows /= 2;
    }
    emit_store_1pe(g, layer, CLS_STORE, width, row_units, out.at, bank as u8);
}

// Both PEs operate on consecutive ranges of positions for the same head.
// All lengths and addresses in descriptors count 64-byte units.
const SCORE_ROWS: usize = 512;
// Keep the first PV tree addition at most 128 units per PE. Wider
// broadcasts followed by the SRAM reduction can stall the card.
const VALUE_ROWS: usize = 128;
const ROW_UNITS: u32 = 4;
const PE: [(usize, u32); 2] = [(0, 0), (85, 8)];

fn paired(mut op: Command) -> Command {
    for w in 83..=125 {
        op.set(w + 85, op.get(w));
    }
    op.set_bytes(205, op.get(120).to_le_bytes().map(|b| if b == NO_EVENT { b } else { b + 8 }));
    op
}

fn store_pair(g: &mut GraphBuilder, layer: u32, units: u32, at: u32, bank: u32) {
    let mut cmd = Command::default();
    cmd.set(0, CLS_STORE);
    for (i, (b, shift)) in PE.into_iter().enumerate() {
        cmd.set_halves(94 + b, (units * 16).max(64), 0);
        cmd.set(120 + b, NONE4);
        cmd.set(125 + b, 2);
        cmd.set_halves(139 + b, m1a::DMA, units);
        cmd.set(140 + b, units);
        cmd.set(141 + b, at + i as u32 * units);
        cmd.set(142 + b, units);
        cmd.set(143 + b, sram(bank + shift));
    }
    g.push(cmd, layer);
}

fn load_rows(cmd: &mut Command, b: usize, from: usize, rows: u32, heads: u32, bank: u32) {
    let (count, units, pitch) = if heads == 1 { (1, rows * ROW_UNITS, rows * ROW_UNITS) } else { (rows, ROW_UNITS, ROW_UNITS * heads) };
    cmd.set(120 + b, NONE4);
    cmd.set_halves(134 + b, 0x4000 | count, units);
    cmd.set(135 + b, pitch);
    cmd.set(136 + b, (from / 16) as u32);
    cmd.set(137 + b, units);
    cmd.set(138 + b, sram(bank));
}

/// Convert the whole camera cache once per layer, from [plane, position,
/// head, channel] to [head, plane, position, channel]. Unused space at the
/// end of INPUT leaves the query header and mask intact just before OUTPUT.
pub fn camera_kv_graph(capacity: usize) -> Result<NpuGraph, TargetError> {
    let shape = Shape { width: 64, capacity, heads: 16, kv_heads: 16, residual: 0, packed: true };
    shape.check()?;
    let words = 2 * capacity * shape.q_words();
    let mut g = GraphBuilder::new(words);
    g.input_f32(words + shape.cache_at())?;
    for head in 0..shape.heads {
        for plane in 0..2 {
            for (pos, rows) in chunks_of(capacity, SCORE_ROWS / 2) {
                let layer = g.next_layer();
                let src = shape.cache_row(head, plane, pos) - shape.cache_at();
                let dst = ((2 * head + plane) * capacity + pos) as u32 * ROW_UNITS;
                let mut cmd = Command::default();
                load_rows(&mut cmd, 0, src, rows as u32, shape.heads as u32, 1);
                cmd.set(205, NONE4);
                g.push(cmd, layer);
                emit_store_1pe(&mut g, layer, CLS_STORE, rows * shape.width, rows as u32 * ROW_UNITS, dst, 1);
            }
        }
    }
    finish(g)
}

// Load one head with one input descriptor per PE.
// The second channel brings in either the query or the probabilities.
fn camera_product(g: &mut GraphBuilder, shape: Shape, head: usize, pos: usize, rows: u32, probabilities: Option<Tensor>) -> u32 {
    let layer = g.next_layer();
    let mut cmd = Command::default();
    for (i, (b, shift)) in PE.into_iter().enumerate() {
        let start = pos + i * rows as usize;
        let src = shape.cache_row(head, usize::from(probabilities.is_some()), start);
        let (mode, at, units) = match probabilities {
            Some(p) => (0x301, p.at + start as u32 / 16, rows / 16),
            None => (0x101, head as u32 * ROW_UNITS, ROW_UNITS),
        };
        load_rows(&mut cmd, b, src, rows, if shape.packed { shape.kv_heads as u32 } else { 1 }, 1 + shift);
        cmd.set_halves(126 + b, mode, units);
        cmd.set(127 + b, units);
        cmd.set(128 + b, at);
        cmd.set(129 + b, sram(2 + shift));
    }
    g.push(cmd, layer);
    let mut mul = GraphBuilder::sram_op(0x8080, rows * ROW_UNITS, 1, 2, 3);
    if probabilities.is_some() {
        mul.set(75, (1 << 24) | (ROW_UNITS << 16) | 64);
    } else {
        mul.set(87, 1);
        mul.set_halves(88, ROW_UNITS, 0);
        mul.set_halves(89, rows, 0);
    }
    g.push(paired(mul), layer);
    layer
}

fn camera_scores(g: &mut GraphBuilder, shape: Shape, head: usize, out: Tensor) {
    for (pos, len) in chunks_of(shape.capacity, SCORE_ROWS) {
        let rows = len as u32 / 2;
        let layer = camera_product(g, shape, head, pos, rows, None);
        let mut sum = GraphBuilder::sram_op(0, rows / 16, 3, NO_EVENT, 4);
        sum.set(121, (4 << 24) | (64 << 8) | ROW_UNITS);
        sum.set_halves(122, ROW_UNITS * rows, rows);
        g.push(paired(sum), layer);
        store_pair(g, layer, rows / 16, out.at + (pos / 16) as u32, 4);
    }
}

fn camera_values(
    g: &mut GraphBuilder,
    shape: Shape,
    head: usize,
    p: Tensor,
    scratch: Tensor,
    tiles: Tensor,
    out: Tensor,
) -> Result<(), TargetError> {
    for (pos, len) in chunks_of(shape.capacity, VALUE_ROWS) {
        let rows = len as u32 / 2;
        let layer = camera_product(g, shape, head, pos, rows, Some(p));
        // Drain the broadcast before reading its halves, as in the scalar path.
        let units = ROW_UNITS * rows;
        store_pair(g, layer, units, scratch.at, 3);
        let mut reload = Command::default();
        for (i, (b, shift)) in PE.into_iter().enumerate() {
            reload.set(120 + b, NONE4);
            reload.set_halves(134 + b, 0xc001, units);
            reload.set(135 + b, units);
            reload.set(136 + b, scratch.at + i as u32 * units);
            reload.set(137 + b, units);
            reload.set(138 + b, sram(3 + shift));
        }
        g.push(reload, layer);
        // Each 16-row tree keeps its own FP24 rounding points. Gather
        // corresponding halves of every tree before each vector addition.
        let blocks = rows / TILE as u32;
        for half in [8, 4, 2, 1] {
            let n = half * ROW_UNITS;
            let mut copy = Command::default();
            for (b, shift) in PE {
                copy.set(120 + b, NONE4);
                copy.set_halves(126 + b, 0x340 | blocks, n);
                copy.set(127 + b, 2 * n);
                copy.set(128 + b, sram(3 + shift));
                copy.set(129 + b, sram(1 + shift));
                copy.set_halves(134 + b, 0xd000 | blocks, n);
                copy.set(135 + b, 2 * n);
                copy.set(136 + b, sram(3 + shift) + n);
                copy.set(137 + b, n);
                copy.set(138 + b, sram(2 + shift));
            }
            g.push(copy, layer);
            g.push(paired(GraphBuilder::sram_op(0x4080, blocks * n, 1, 2, 3)), layer);
        }
        store_pair(g, layer, blocks * ROW_UNITS, tiles.at + (pos / TILE) as u32 * ROW_UNITS, 3);
    }
    // Accumulate the reduced tiles in their original order.
    for i in 1..shape.capacity / TILE {
        let prev = if i == 1 { tiles.slice(0, 64) } else { out };
        g.binary(Binary::Add, prev, tiles.slice(i * 64, 64), out)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_attention_command_budget() {
        for capacity in [832, 1216] {
            for packed in [false, true] {
                let shape = Shape { width: 64, capacity, heads: 16, kv_heads: 16, residual: 0, packed };
                let graph = attention_graph(shape, 0).unwrap();
                assert!(graph.rmap.len() / dxcc_command::COMMAND_BYTES <= if capacity == 832 { 7000 } else { 9500 });
            }
        }
    }
}
