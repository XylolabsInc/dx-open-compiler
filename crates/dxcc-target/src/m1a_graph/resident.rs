// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Row kernels for a resident decoder. All public graph boundaries
//! are 64-channel aligned. Internally the SFU moves 16 floats per DMA unit.

use super::*;
use Binary::{Add, Mul};
type Result<T> = std::result::Result<T, TargetError>;

fn width(n: usize) -> Result<()> {
    if !(64..=32768).contains(&n) || !n.is_multiple_of(64) {
        return unsupported(format!("resident row width {n}"));
    }
    Ok(())
}

fn part(x: Tensor, start: usize, len: usize) -> Tensor {
    assert!(start + len <= x.ch && start.is_multiple_of(16) && len.is_multiple_of(16) && !x.int8);
    Tensor { at: x.at + (start / 16) as u32, ch: len, ..x }
}

fn finish(mut g: GraphBuilder) -> Result<NpuGraph> {
    // FAST_PLAN requires a nonempty WEIGHT region even on pure ALU graphs.
    if g.weight.is_empty() {
        g.weight.resize(64, 0);
    }
    if g.cmds.len() > 65535 {
        return unsupported("resident stream exceeds the command index");
    }
    g.finish()
}

// WEIGHT is rebound to the selected device row. No host input is read.
// Use one raw 8-bit fetch followed immediately by the matching store.
// The stored placeholder is a finite ramp, so a standalone first run on
// silicon shows whether the row was moved rather than returning zeros.
fn fetch(g: &mut GraphBuilder, dst: Tensor) {
    let u = dst.units();
    let layer = g.next_layer();
    assert!(g.weight.is_empty(), "the fetched row must start the WEIGHT region");
    let len = u as usize * 64;
    g.weight = if dst.int8 {
        (0..len).map(|i| ((i % 249) as i32 - 124) as i8 as u8).collect()
    } else {
        (0..len / 4).flat_map(|i| ((i % 4096) as f32 / 64. - 32.).to_le_bytes()).collect()
    };
    let mut c = Command::default();
    c.set(120, NONE4);
    c.set(125, 0x40);
    c.set(130, m1a::DMA);
    c.set_halves(131, u, u);
    c.set(133, sram(1));
    c.set(205, NONE4);
    g.push(c, layer);
    g.store_after(&dst, layer, dst.int8);
}

pub fn copy(n: usize) -> Result<NpuGraph> {
    width(n)?;
    let mut g = GraphBuilder::new(n);
    g.set_total_input(64)?;
    let y = g.output();
    fetch(&mut g, y);
    finish(g)
}

/// Exact FP16 row lookup. Export the sign and upper seven magnitude bits
/// as +/- (high + 1), and the low byte as low - 128. For magnitude h the
/// half exponent is floor(h/4). Exponents 0 and 1 share a linear segment.
/// Two disjoint sets of 15 breakpoints cover all finite halves.
pub fn embedding(n: usize) -> Result<NpuGraph> {
    width(n)?;
    let mut g = GraphBuilder::new(n);
    g.set_total_input(64)?;
    let y = g.output();
    let codes = g.alloc_i8(n * 2)?;
    fetch(&mut g, codes);
    let hi = g.alloc_f32(n)?;
    let low = g.alloc_f32(n)?;
    let h = g.alloc_f32(n)?;
    let temp = g.alloc_f32(n)?;
    let scale = g.alloc_f32(n)?;
    g.dequant(codes.slice(0, n), 1., 0., hi)?;
    g.dequant(codes.slice(n, n), 1., 0., low)?;
    let mut abs = magnitude();
    abs.icpt.fill(-1.);
    g.act(hi, &abs, h)?;
    for (out, mantissa) in [(y, true), (scale, false)] {
        for upper in [false, true] {
            let mut table = Pwl::linear(0.);
            for (j, knot) in table.breaks.iter_mut().enumerate() {
                *knot = 4. * (j + if upper { 16 } else { 2 }) as f32;
            }
            for j in 0..16 {
                if (!upper && j == 15) || (upper && j == 0) {
                    continue;
                }
                let exp = if upper { j + 15 } else { j + 1 };
                let step = 2f32.powi(exp as i32 - 25);
                if mantissa {
                    table.slope[j] = 256. * step;
                    table.icpt[j] = (1152. - 1024. * exp as f32) * step;
                } else {
                    table.icpt[j] = step;
                }
            }
            g.act(h, &table, if upper { temp } else { out })?;
            if upper {
                g.binary(Add, out, temp, out)?;
            }
        }
    }
    g.binary(Mul, low, scale, temp)?;
    g.binary(Add, y, temp, y)?;
    g.act(hi, &sign(-1., 1.), temp)?;
    g.binary(Mul, y, temp, y)?;
    finish(g)
}

fn prefetch(g: &mut GraphBuilder, x: Tensor, other: Option<Tensor>) -> u32 {
    let mut c = Command::default();
    c.set(120, NONE4);
    c.set(205, NONE4);
    let u = x.units();
    c.set_halves(134, if x.input { m1a::DMA } else { DMA_INT8_IN }, u);
    c.set(135, u);
    c.set(136, x.at);
    c.set(137, u);
    c.set(138, sram(1));
    if let Some(y) = other {
        assert!(!y.input);
        // A separate main load permits a shorter scalar or repeated row.
        c.set_halves(219, DMA_INT8_IN, y.units());
        c.set(220, y.units());
        c.set(221, y.at);
        c.set(222, y.units());
        c.set(223, sram(4));
    }
    let layer = g.next_layer();
    g.push(c, layer);
    layer
}

fn reduce(g: &mut GraphBuilder, layer: u32, src: u8, dst: u8, cols: usize, rows: usize) {
    let u = (cols / 16) as u32;
    assert!(cols.is_multiple_of(16) && rows <= 16 && rows * cols <= 32768);
    let mut c = GraphBuilder::sram_op(0, 1, src, NO_EVENT, dst);
    c.set(121, (4 << 24) | (u << 12) | u);
    c.set_halves(122, u * rows as u32, rows as u32);
    g.push(c, layer);
}

fn save(g: &mut GraphBuilder, layer: u32, bank: u32, out: Tensor) {
    g.store_after(&out, layer, false);
    g.cmds.last_mut().unwrap().set(143, sram(bank));
}

fn times(g: &mut GraphBuilder, layer: u32, x: u8, b: u8, n: usize, period: usize, broadcast: bool) {
    assert!(n.is_multiple_of(period) && period.is_multiple_of(16));
    let mut c = GraphBuilder::sram_op(0x8080, (n / 16) as u32, x, b, 6);
    if broadcast {
        c.set(75, (1 << 24) | ((period as u32 / 16) << 16) | period as u32);
    } else {
        c.set(87, 1);
        c.set_halves(88, (period / 16) as u32, 0);
        c.set_halves(89, (n / period) as u32, 0);
    }
    g.push(c, layer);
}

fn repeat_mul(g: &mut GraphBuilder, x: Tensor, row: Tensor, out: Tensor) {
    let l = prefetch(g, x, Some(row));
    times(g, l, 1, 4, x.ch, row.ch, false);
    save(g, l, 6, out);
}

// Replicate a lane permutation by applying 16 one-hot rows and reducing.
// No dependence on a maximum-mode encoding or a particular sum tree.
fn permute(g: &mut GraphBuilder, x: Tensor, bit: usize, out: Tensor) {
    let l = permute_load(g, x, bit);
    times(g, l, 4, 1, 256, 16, false);
    reduce(g, l, 6, 1, 16, 16);
    g.store_after(&out, l, false);
}

// One 16-float row into bank 1 and the 16 one-hot rows into bank 4.
fn permute_load(g: &mut GraphBuilder, x: Tensor, bit: usize) -> u32 {
    let l = prefetch(g, x, None);
    let mask: Vec<f32> = (0..256).map(|i| if (i / 16) ^ bit == i % 16 { 1. } else { 0. }).collect();
    let at = g.constant(&mask);
    let c = g.cmds.last_mut().unwrap();
    c.set(125, 0x40);
    c.set(130, m1a::DMA);
    c.set_halves(131, 16, 16);
    c.set(132, at);
    c.set(133, sram(4));
    l
}

// The segment taken by an input exactly on a breakpoint is not measured on
// silicon. A zero difference marks a tie in max_pair and winner, so keep it
// strictly inside the upper segment under either boundary rule.
const BELOW_ZERO: f32 = -1e-30;

fn sign(negative: f32, nonnegative: f32) -> Pwl {
    let mut t = Pwl::linear(0.);
    t.breaks[7] = BELOW_ZERO;
    t.icpt[..8].fill(negative);
    t.icpt[8..].fill(nonnegative);
    t
}

fn sub(g: &mut GraphBuilder, a: Tensor, b: Tensor, out: Tensor) -> Result<()> {
    let t = g.alloc_f32(b.ch.next_multiple_of(64))?;
    let tmp = part(t, 0, b.ch);
    g.scale(b, -1., tmp)?;
    g.binary(Add, a, tmp, out)?;
    g.free(t)
}

// Select an original operand. Reconstructing max as b+relu(a-b) loses
// low bits to cancellation and can turn a genuine winner into a tie.
fn max_pair(g: &mut GraphBuilder, a: Tensor, b: Tensor, out: Tensor) -> Result<()> {
    let mut temp = Vec::new();
    let mut alloc = || -> Result<Tensor> {
        let t = g.alloc_f32(a.ch.next_multiple_of(64))?;
        temp.push(t);
        Ok(part(t, 0, a.ch))
    };
    let (diff, mask, left, right) = (alloc()?, alloc()?, alloc()?, alloc()?);
    sub(g, a, b, diff)?;
    g.act(diff, &sign(0., 1.), mask)?;
    g.binary(Mul, a, mask, left)?;
    g.act(diff, &sign(1., 0.), mask)?;
    g.binary(Mul, b, mask, right)?;
    g.binary(Add, left, right, out)?;
    for t in temp {
        g.free(t)?;
    }
    Ok(())
}

/// Destructive maximum over a multiple of 16 channels. Tail first, then
/// halve, then a butterfly within the final DMA word. All 16 lanes agree.
fn maximum(g: &mut GraphBuilder, mut x: Tensor) -> Result<Tensor> {
    while x.ch > 16 {
        let take = x.ch.next_power_of_two() / 2;
        let mut i = 0;
        while i < x.ch - take {
            let n = (x.ch - take - i).min(32768);
            let a = part(x, i, n);
            max_pair(g, a, part(x, take + i, n), a)?;
            i += n;
        }
        x = part(x, 0, take);
    }
    let scratch = g.alloc_f32(64)?;
    for bit in [1, 2, 4, 8] {
        let b = part(scratch, 0, 16);
        permute(g, x, bit, b);
        max_pair(g, x, b, x)?;
    }
    g.free(scratch)?;
    Ok(x)
}

// Compute 1/x on one repeated positive scalar. Square the existing
// range-reduced rsqrt and take one reciprocal Newton step.
fn inverse(g: &mut GraphBuilder, x: Tensor) -> Result<Tensor> {
    let tmp = g.alloc_f32(64)?;
    let inv = part(tmp, 0, 16);
    inverse_into(g, x, inv);
    Ok(inv)
}

fn inverse_into(g: &mut GraphBuilder, x: Tensor, inv: Tensor) {
    let l = prefetch(g, x, None);
    g.push(GraphBuilder::sram_op(0x80, 1, 1, NO_EVENT, 2), l);
    rsqrt::emit(g, l);
    g.push(GraphBuilder::sram_op(0xa0, 1, 0, NO_EVENT, 6), l);
    let mut neg = GraphBuilder::sram_op(0x8080, 1, 1, 6, 2);
    neg.set_f32(17, -1.);
    g.push(neg, l);
    let mut step = GraphBuilder::sram_op(0x8080, 1, 2, 6, 1);
    step.set_f32(18, 2.);
    g.push(step, l);
    g.store_after(&inv, l, false);
}

fn magnitude() -> Pwl {
    let mut p = Pwl::linear(1.);
    p.slope[..8].fill(-1.);
    p
}

/// [x, scale] -> [gain (64 copies), x*scale/gain]. The gain is passed
/// around a packed projection and restored by post(). For the head the
/// positive common factor does not affect greedy selection.
pub fn balance(n: usize) -> Result<NpuGraph> {
    width(n)?;
    let mut g = GraphBuilder::new(n + 64);
    let input = g.input_f32(2 * n)?;
    let x = g.alloc_f32(n)?;
    g.scale(input.slice(n, n), 1., x)?;
    g.binary(Mul, input.slice(0, n), x, x)?;
    let abs = g.alloc_f32(n)?;
    g.act(x, &magnitude(), abs)?;
    let peak = maximum(&mut g, abs)?;
    let mut floor = Pwl::linear(1.);
    floor.breaks[7] = 1e-8;
    floor.slope[..8].fill(0.);
    floor.icpt[..8].fill(1e-8);
    g.act(peak, &floor, peak)?;
    let out = g.output();
    for i in 0..4 {
        g.scale(peak, 1., part(out, 16 * i, 16))?;
    }
    let inv = inverse(&mut g, peak)?;
    repeat_mul(&mut g, x, inv, out.slice(64, n));
    finish(g)
}

/// [projection, scale, gain] -> projection * scale * gain.
pub fn post(n: usize) -> Result<NpuGraph> {
    width(n)?;
    let mut g = GraphBuilder::new(n);
    let x = g.input_f32(2 * n + 64)?;
    let y = g.output();
    g.scale(x.slice(n, n), 1., y)?;
    g.binary(Mul, x.slice(0, n), y, y)?;
    let gain = g.alloc_f32(64)?;
    g.scale(x.slice(2 * n, 64), 1., gain)?;
    repeat_mul(&mut g, y, gain, y);
    finish(g)
}

/// Apply a packed input scale without peak normalization (fused FFN and mega).
pub fn product(n: usize) -> Result<NpuGraph> {
    width(n)?;
    let mut g = GraphBuilder::new(n);
    let x = g.input_f32(2 * n)?;
    let y = g.output();
    g.scale(x.slice(0, n), 1., y)?;
    g.binary(Mul, x.slice(n, n), y, y)?;
    finish(g)
}

/// [x, gamma] -> RMSNorm(x)*gamma or [x, residual] -> x+residual.
pub fn pair(n: usize, eps: Option<f32>) -> Result<NpuGraph> {
    width(n)?;
    let mut g = GraphBuilder::new(n);
    let x = g.input_f32(2 * n)?;
    let y = g.output();
    g.scale(x.slice(0, n), 1., y)?;
    if let Some(eps) = eps {
        g.rmsnorm(y, &vec![1.; n], eps, y)?;
        g.binary(Mul, x.slice(n, n), y, y)?;
    } else {
        g.binary(Add, x.slice(n, n), y, y)?;
    }
    finish(g)
}

/// [Q,K,V,gamma_q,gamma_k,cos,sin] -> [rotated Q, rotated K, V].
pub fn rotate(heads: usize, kv: usize, eps: f32) -> Result<NpuGraph> {
    if heads == 0 || heads > 64 || kv == 0 || !heads.is_multiple_of(kv) {
        return unsupported("invalid GQA shape");
    }
    let n = (heads + 2 * kv) * 128;
    let mut g = GraphBuilder::new(n);
    let x = g.input_f32(n + 384)?;
    let y = g.output();
    let t = g.alloc_f32(128)?;
    let u = g.alloc_f32(128)?;
    for h in 0..heads + kv {
        g.scale(x.slice(h * 128, 128), 1., t)?;
        g.rmsnorm(t, &[1.; 128], eps, t)?;
        g.binary(Mul, x.slice(n + 128 * usize::from(h >= heads), 128), t, t)?;
        for i in 0..2 {
            let a = u.slice(0, 64);
            let b = u.slice(64, 64);
            g.binary(Mul, x.slice(n + 256, 64), t.slice(i * 64, 64), a)?;
            g.binary(Mul, x.slice(n + 320, 64), t.slice((1 - i) * 64, 64), b)?;
            if i == 0 {
                g.scale(b, -1., b)?;
            }
            g.binary(Add, a, b, y.slice(h * 128 + i * 64, 64))?;
        }
    }
    g.scale(x.slice(n - kv * 128, kv * 128), 1., y.slice(n - kv * 128, kv * 128))?;
    finish(g)
}

// exp(x), x <= 0. A cubic about the midpoint of each unit interval
// approximates exp(x/8); three squarings undo the range reduction.
// Below -14 the absolute discarded mass per entry is less than 8.4e-7.
fn exp_neg(g: &mut GraphBuilder, x: Tensor) -> Result<()> {
    let d = g.alloc_f32(x.ch)?;
    let y = g.alloc_f32(x.ch)?;
    let mut frac = Pwl::linear(0.);
    let mut value = Pwl::linear(0.);
    for i in 0..15 {
        let knot = i as f32 - 14.;
        frac.breaks[i] = knot;
        value.breaks[i] = knot;
        let center = (knot + 0.5).min(0.) / 8.;
        frac.slope[i + 1] = 0.125;
        frac.icpt[i + 1] = -center;
        value.icpt[i + 1] = center.exp();
    }
    g.act(x, &frac, d)?;
    g.act(x, &value, x)?;
    let affine = |scale: f32, offset: f32| {
        let mut p = Pwl::linear(scale);
        p.icpt.fill(offset);
        p
    };
    g.act(d, &affine(1. / 6., 0.5), y)?;
    for _ in 0..2 {
        g.binary(Mul, d, y, y)?;
        g.act(y, &affine(1., 1.), y)?;
    }
    g.binary(Mul, x, y, x)?;
    for _ in 0..3 {
        g.binary(Mul, x, x, x)?;
    }
    g.free(d)?;
    g.free(y)
}

/// [gate, up] -> (max(gate,0) - |gate|*exp(-|gate|)/(1+exp(-|gate|))) * up.
pub fn swiglu(n: usize) -> Result<NpuGraph> {
    width(n)?;
    let mut g = GraphBuilder::new(n);
    let x = g.input_f32(n * 2)?;
    let y = g.output();
    let a = g.alloc_f32(n)?;
    let e = g.alloc_f32(n)?;
    let denom = g.alloc_f32(n)?;
    let t = g.alloc_f32(n)?;
    g.act(x.slice(0, n), &magnitude(), a)?;
    g.scale(a, -1., e)?;
    exp_neg(&mut g, e)?;
    let mut p = Pwl::linear(1.);
    p.icpt.fill(1.);
    g.act(e, &p, denom)?;
    // 2/3 has relative error <= 1/3 for reciprocals on [1,2].
    p.slope.fill(0.);
    p.icpt.fill(2. / 3.);
    g.act(e, &p, y)?;
    p.slope.fill(-1.);
    p.icpt.fill(2.);
    for _ in 0..4 {
        g.binary(Mul, y, denom, t)?;
        g.act(t, &p, t)?;
        g.binary(Mul, y, t, y)?;
    }
    g.binary(Mul, y, e, y)?;
    g.binary(Mul, y, a, y)?;
    let mut relu = Pwl::linear(1.);
    relu.slope[..8].fill(0.);
    g.act(x.slice(0, n), &relu, t)?;
    sub(&mut g, t, y, y)?;
    g.binary(Mul, x.slice(n, n), y, y)?;
    finish(g)
}

/// A single query head over a resident, head-major KV slab. Grouped
/// query heads bind the same K and V ranges. The additional row is a
/// causal additive mask, zero through the just-written position.
pub fn attention(context: usize) -> Result<NpuGraph> {
    attention_group(context, 1)
}

/// `heads` query heads of one KV head: [Q (heads x 128), mask, K, V] ->
/// [O (heads x 128)]. Each head repeats the single-head commands at its
/// own Q and output offsets, reusing the same scratch.
pub fn attention_group(context: usize, heads: usize) -> Result<NpuGraph> {
    if !(64..=2048).contains(&context) || !context.is_multiple_of(64) {
        return unsupported("invalid resident context");
    }
    if !(1..=8).contains(&heads) {
        return unsupported("invalid attention group");
    }
    const D: usize = 128;
    let q = heads * D;
    let mut g = GraphBuilder::new(q);
    let x = g.input_f32(q + context + 2 * D * context)?;
    let mask = x.slice(q, context);
    let k = x.slice(q + context, context * D);
    let v = x.slice(q + context + context * D, context * D);
    let out = g.output();
    for h in 0..heads {
        attend(&mut g, x.slice(h * D, D), mask, k, v, out.slice(h * D, D))?;
    }
    finish(g)
}

/// All heads of one layer: [Q (heads x 128), new K and V rows (2 x kv x
/// 128), 128 unused, mask, then K and V for each KV head] -> [O]. A
/// staging call uploads the first block in place; its 128-float output
/// lands in the unused row. Each head repeats the single-head commands.
pub fn attention_layer(context: usize, heads: usize, kv: usize) -> Result<NpuGraph> {
    if !(64..=2048).contains(&context) || !context.is_multiple_of(64) {
        return unsupported("invalid resident context");
    }
    if heads == 0 || heads > 64 || kv == 0 || !heads.is_multiple_of(kv) {
        return unsupported("invalid GQA shape");
    }
    const D: usize = 128;
    let staged = (heads + 2 * kv) * D;
    let slab = 2 * context * D;
    let mut g = GraphBuilder::new(heads * D);
    let x = g.input_f32(staged + D + context + kv * slab)?;
    let mask = x.slice(staged + D, context);
    let out = g.output();
    for h in 0..heads {
        let at = staged + D + context + h / (heads / kv) * slab;
        let (k, v) = (x.slice(at, context * D), x.slice(at + context * D, context * D));
        attend(&mut g, x.slice(h * D, D), mask, k, v, out.slice(h * D, D))?;
    }
    finish(g)
}

fn attend(g: &mut GraphBuilder, query: Tensor, mask: Tensor, k: Tensor, v: Tensor, out: Tensor) -> Result<()> {
    const D: usize = 128;
    const TILE: usize = D * 16;
    let context = mask.ch;
    let q = g.alloc_f32(D)?;
    g.scale(query, 1., q)?;
    let scores = g.alloc_f32(context)?;
    for start in (0..context).step_by(16) {
        let l = prefetch(g, k.slice(start * D, TILE), Some(q));
        times(g, l, 1, 4, TILE, D, false);
        reduce(g, l, 6, 1, D, 16);
        g.store_after(&part(scores, start, 16), l, false);
    }
    g.scale(scores, 1. / (D as f32).sqrt(), scores)?;
    g.binary(Add, mask, scores, scores)?;
    let tmp = g.alloc_f32(context)?;
    g.scale(scores, 1., tmp)?;
    let peak = maximum(g, tmp)?;
    let ones = g.alloc_f32(context)?;
    let mut one = Pwl::linear(0.);
    one.icpt.fill(1.);
    g.act(scores, &one, ones)?;
    repeat_mul(g, ones, peak, tmp);
    sub(g, scores, tmp, scores)?;
    exp_neg(g, scores)?;
    let l = prefetch(g, scores, None);
    reduce(g, l, 1, 6, context, 1);
    let sum = part(tmp, 0, 16);
    save(g, l, 6, sum);
    let inv = inverse(g, sum)?;
    let l = prefetch(g, scores, Some(inv));
    times(g, l, 1, 4, context, context, true);
    save(g, l, 6, scores);
    // Broadcast each probability across one V row, then sum columns
    // with a balanced tree. Keep K/V in FP32 storage through attention.
    let pv = g.alloc_f32(context * D)?;
    for start in (0..context).step_by(16) {
        let l = prefetch(g, v.slice(start * D, TILE), Some(part(scores, start, 16)));
        times(g, l, 1, 4, TILE, D, true);
        save(g, l, 6, pv.slice(start * D, TILE));
    }
    let mut rows = context;
    while rows > 1 {
        let split = rows.next_power_of_two() / 2;
        let n = (rows - split) * D;
        for i in (0..n).step_by(32768) {
            let len = (n - i).min(32768);
            let a = pv.slice(i, len);
            g.binary(Add, a, pv.slice(split * D + i, len), a)?;
        }
        rows = split;
    }
    g.scale(pv.slice(0, D), 1., out)?;
    // inverse() keeps its 64-float allocation; release it with the rest.
    for t in [q, scores, tmp, ones, Tensor { ch: 64, ..inv }, pv] {
        g.free(t)?;
    }
    Ok(())
}

/// A row copy with `n` staged input floats in front of its output. The
/// commands equal those of `copy(128)`: a call uploads the staged rows
/// with its input and leaves one placeholder row behind them.
pub fn stage(n: usize) -> Result<NpuGraph> {
    width(n)?;
    let mut g = GraphBuilder::new(128);
    g.set_total_input(n)?;
    let y = g.output();
    fetch(&mut g, y);
    finish(g)
}

/// Gumbel-max sampling. WEIGHT points to this shard of the next noise
/// row. The two scalar inputs have 64 copies each. Scaling by temperature
/// here avoids dividing logits by a potentially very small temperature.
pub fn draw(n: usize) -> Result<NpuGraph> {
    width(n)?;
    let mut g = GraphBuilder::new(n);
    let x = g.input_f32(n + 128)?;
    let noise = g.alloc_f32(n)?;
    fetch(&mut g, noise);
    let t = g.alloc_f32(64)?;
    g.scale(x.slice(n + 64, 64), 1., t)?;
    repeat_mul(&mut g, noise, t, noise);
    g.scale(x.slice(n, 64), 1., t)?;
    let out = g.output();
    repeat_mul(&mut g, x.slice(0, n), t, out);
    g.binary(Add, out, noise, out)?;
    finish(g)
}

/// Return the first maximum as a single exact FP24 word. Descending
/// positive FP24 codes make a second maximum choose the least tied ID.
/// A numeric FP24 cast would lose odd token IDs above 65536.
pub fn winner(vocab: usize) -> Result<NpuGraph> {
    if !(64..=262144).contains(&vocab) || !vocab.is_multiple_of(64) {
        return unsupported("invalid resident vocabulary");
    }
    let mut g = GraphBuilder::new(64);
    let x = g.input_f32(vocab)?;
    let buf = g.alloc_f32(vocab)?;
    let chunks = || (0..vocab).step_by(32768).map(|i| (i, (vocab - i).min(32768)));
    for (i, n) in chunks() {
        g.scale(x.slice(i, n), 1., buf.slice(i, n))?;
    }
    let peak = maximum(&mut g, buf)?;
    let neg = g.alloc_f32(64)?;
    let neg = part(neg, 0, 16);
    g.scale(peak, -1., neg)?;
    let mut one = Pwl::linear(0.);
    one.icpt.fill(1.);
    for (i, n) in chunks() {
        let a = x.slice(i, n);
        let b = buf.slice(i, n);
        g.act(a, &one, b)?;
        repeat_mul(&mut g, b, neg, b);
        g.binary(Add, a, b, b)?;
        g.act(b, &sign(0., 1.), b)?;
        let codes: Vec<_> = (i..i + n).map(|j| f32::from_bits(0x4000_0000 - ((j as u32) << 8))).collect();
        g.mul_const(b, &codes, b)?;
    }
    let best = maximum(&mut g, buf)?;
    for i in 0..4 {
        g.scale(best, 1., part(g.output(), 16 * i, 16))?;
    }
    finish(g)
}

/// MAC-array attention, research track. One INT8 GEMV whose WEIGHT is
/// rebound at run time to a cache stored in the packed W8 layout
/// (per-output scales, biases, then codes by 64-output group): QK with the
/// K cache as weights (n = positions, k = 128), or PV with V transposed as
/// weights (n = 128, k = positions). The FP32 input row is converted to
/// INT8 with unit scale, so the host or a preceding graph prescales it.
/// The compiled placeholder weights are zero.
pub fn mac_gemv(n: usize, k: usize) -> Result<NpuGraph> {
    width(n)?;
    width(k)?;
    let mut g = GraphBuilder::new(n);
    let x = g.alloc_i8(k)?;
    g.input_flat(k, 1., 0., x)?;
    g.linear(x, 1, &vec![0; n * k], &vec![1.; n], &vec![0.; n], g.output())?;
    finish(g)
}

/// Silicon canaries for the SRAM vector forms of `attention`, in run order.
/// Each graph adds one form to forms already run on silicon or validated
/// by an earlier canary, at the field values `attention` uses:
/// f6 bank-6 store, f9 main-only prefetch, f2 dual load, f3 cyclic repeat,
/// f4 period broadcast, f5 multi-row reduce, f7 reduce from bank 1 into
/// bank 6, f8 reciprocal chain, e16k elementwise add over 16,384 floats.
pub const CANARIES: [&str; 9] = ["f6", "f9", "f2", "f3", "f4", "f5", "f7", "f8", "e16k"];

const HEAD: usize = 128;
const TILE: usize = HEAD * 16;

// Copy `len` input channels into scratch with a validated elementwise
// command. Rows shorter than 64 channels use the start of a 64-wide copy.
fn take(g: &mut GraphBuilder, x: Tensor, from: usize, len: usize) -> Result<Tensor> {
    let n = len.next_multiple_of(64);
    let t = g.alloc_f32(n)?;
    g.scale(x.slice(from, n), 1., t)?;
    Ok(part(t, 0, len))
}

// Square bank 1 into bank 6, as the RMSNorm graphs do.
fn square(g: &mut GraphBuilder, layer: u32, x: Tensor) {
    g.push(GraphBuilder::sram_op(0xa0, x.units(), 1, NO_EVENT, 6), layer);
}

pub fn canary(form: &str) -> Result<NpuGraph> {
    match form {
        // [x 2048] -> [x^2, x^2[..256], x^2[..16], x[16..64]]
        "f6" => {
            let mut g = GraphBuilder::new(TILE + 320);
            let x = g.input_f32(TILE)?;
            let y = g.output();
            g.scale(x.slice(0, 64), 1., y.slice(TILE + 256, 64))?;
            let t = take(&mut g, x, 0, TILE)?;
            let l = g.prefetch_vec(t, &[1.; TILE], t, 1)?;
            square(&mut g, l, t);
            save(&mut g, l, 6, y.slice(0, TILE));
            save(&mut g, l, 6, y.slice(TILE, 256));
            save(&mut g, l, 6, part(y, TILE + 256, 16));
            finish(g)
        }
        // [s 256, r 64] -> [s^2, r[..16]^2, r[16..64]]
        "f9" => {
            let mut g = GraphBuilder::new(320);
            let x = g.input_f32(320)?;
            let y = g.output();
            g.scale(x.slice(256, 64), 1., y.slice(256, 64))?;
            let s = take(&mut g, x, 0, 256)?;
            let r = take(&mut g, x, 256, 16)?;
            for (a, at) in [(s, 0), (r, 256)] {
                let l = prefetch(&mut g, a, None);
                square(&mut g, l, a);
                save(&mut g, l, 6, part(y, at, a.ch));
            }
            finish(g)
        }
        // [K 2048, V 2048, q 128, p 64, z 256, s 64] ->
        // [K^2, K^2[..128] q, V^2, V^2[..16] p, z^2, z^2[..16] s], gaps keep input rows
        "f2" => {
            let mut g = GraphBuilder::new(4608);
            let x = g.input_f32(4608)?;
            let y = g.output();
            g.scale(x.slice(4096 + 128, 64), 1., y.slice(TILE + 128 + TILE, 64))?;
            g.scale(x.slice(4096 + 128 + 64 + 256, 64), 1., y.slice(4608 - 64, 64))?;
            let q = take(&mut g, x, 4096, HEAD)?;
            let p = take(&mut g, x, 4096 + 128, 16)?;
            let z = take(&mut g, x, 4096 + 192, 256)?;
            let s = take(&mut g, x, 4096 + 448, 16)?;
            let cases = [(x.slice(0, TILE), q, 0), (x.slice(TILE, TILE), p, TILE + 128), (z, s, 2 * TILE + 192)];
            for (a, b, at) in cases {
                let l = prefetch(&mut g, a, Some(b));
                square(&mut g, l, a);
                save(&mut g, l, 6, part(y, at, a.ch));
                g.mul_prefetched(part(y, at + a.ch, b.ch), l);
            }
            finish(g)
        }
        // [K 2048, q 128, x 64, ones 256, peak 64] ->
        // [K q (q repeated per row), one-hot(bit 1) * x repeated, ones * peak repeated]
        "f3" => {
            let mut g = GraphBuilder::new(TILE + 512);
            let x = g.input_f32(TILE + 512)?;
            let y = g.output();
            let q = take(&mut g, x, TILE, HEAD)?;
            let r = take(&mut g, x, TILE + 128, 16)?;
            let ones = take(&mut g, x, TILE + 192, 256)?;
            let peak = take(&mut g, x, TILE + 448, 16)?;
            let l = prefetch(&mut g, x.slice(0, TILE), Some(q));
            times(&mut g, l, 1, 4, TILE, HEAD, false);
            save(&mut g, l, 6, y.slice(0, TILE));
            let l = permute_load(&mut g, r, 1);
            times(&mut g, l, 4, 1, 256, 16, false);
            save(&mut g, l, 6, y.slice(TILE, 256));
            repeat_mul(&mut g, ones, peak, y.slice(TILE + 256, 256));
            finish(g)
        }
        // [V 2048, p 64, s 256, inv 64] -> [V row i * p[i], s * inv]
        "f4" => {
            let mut g = GraphBuilder::new(TILE + 256);
            let x = g.input_f32(TILE + 384)?;
            let y = g.output();
            let p = take(&mut g, x, TILE, 16)?;
            let s = take(&mut g, x, TILE + 64, 256)?;
            let inv = take(&mut g, x, TILE + 320, 16)?;
            let l = prefetch(&mut g, x.slice(0, TILE), Some(p));
            times(&mut g, l, 1, 4, TILE, HEAD, true);
            save(&mut g, l, 6, y.slice(0, TILE));
            let l = prefetch(&mut g, s, Some(inv));
            times(&mut g, l, 1, 4, 256, 256, true);
            save(&mut g, l, 6, y.slice(TILE, 256));
            finish(g)
        }
        // [K 2048, q 128, x 64] -> [K q (16 dot products), x permuted by bits 1, 2, 4, 8, x[16..64]]
        "f5" => {
            let mut g = GraphBuilder::new(128);
            let x = g.input_f32(TILE + 192)?;
            let y = g.output();
            g.scale(x.slice(TILE + 128, 64), 1., y.slice(64, 64))?;
            let q = take(&mut g, x, TILE, HEAD)?;
            let r = take(&mut g, x, TILE + 128, 16)?;
            let l = prefetch(&mut g, x.slice(0, TILE), Some(q));
            times(&mut g, l, 1, 4, TILE, HEAD, false);
            reduce(&mut g, l, 6, 1, HEAD, 16);
            g.store_after(&part(y, 0, 16), l, false);
            for (i, bit) in [1, 2, 4, 8].into_iter().enumerate() {
                permute(&mut g, r, bit, part(y, 16 * (i + 1), 16));
            }
            finish(g)
        }
        // [s 256] -> [sum(s), s[16..64]]
        "f7" => {
            let mut g = GraphBuilder::new(64);
            let x = g.input_f32(256)?;
            let y = g.output();
            g.scale(x.slice(0, 64), 1., y)?;
            let s = take(&mut g, x, 0, 256)?;
            let l = prefetch(&mut g, s, None);
            reduce(&mut g, l, 1, 6, 256, 1);
            save(&mut g, l, 6, part(y, 0, 16));
            finish(g)
        }
        // [x 64] -> [1/x[..16], x[16..64]], x[..16] positive
        "f8" => {
            let mut g = GraphBuilder::new(64);
            let x = g.input_f32(64)?;
            let y = g.output();
            g.scale(x, 1., y)?;
            let r = take(&mut g, x, 0, 16)?;
            inverse_into(&mut g, r, part(y, 0, 16));
            finish(g)
        }
        // [a 16384, b 16384] -> a + b, both operands in scratch as in the PV tree
        "e16k" => {
            const N: usize = 16384;
            let mut g = GraphBuilder::new(N);
            let x = g.input_f32(2 * N)?;
            let a = take(&mut g, x, 0, N)?;
            let b = take(&mut g, x, N, N)?;
            let y = g.output();
            g.binary(Add, a, b, y)?;
            finish(g)
        }
        _ => unsupported(format!("resident canary {form}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Every attention command other than a DRAM-loading elementwise command
    // or a bank-1 store (forms with silicon precedent) must occur in a canary
    // with the same words, apart from DRAM addresses, the index and checksum.
    fn address_free(c: &Command) -> [u32; dxcc_command::WORDS] {
        let mut w = c.words;
        for i in [2, 128, 132, 136, 141, 221, dxcc_command::CHECKSUM_WORD] {
            w[i] = 0;
        }
        w
    }

    // A grouped graph repeats the single-head commands at other addresses.
    #[test]
    fn grouped_attention_adds_no_command_form() {
        let single: std::collections::HashSet<_> =
            dxcc_command::decode(&attention(256).unwrap().rmap).unwrap().iter().map(address_free).collect();
        let layer = attention_layer(256, 16, 8).unwrap();
        assert_eq!(layer.commands, 16 * single_len());
        for (i, c) in dxcc_command::decode(&layer.rmap).unwrap().iter().enumerate() {
            assert!(single.contains(&address_free(c)), "layer command {i}: {c:?}");
        }
        for heads in [2, 4] {
            let g = attention_group(256, heads).unwrap();
            let cmds = dxcc_command::decode(&g.rmap).unwrap();
            assert_eq!(cmds.len(), heads * single_len(), "{heads}");
            for (i, c) in cmds.iter().enumerate() {
                assert!(single.contains(&address_free(c)), "group {heads} command {i}: {c:?}");
            }
        }
    }

    fn single_len() -> usize {
        attention(256).unwrap().commands
    }

    // The rebound cache must have exactly the compiled W8 layout size.
    #[test]
    fn mac_gemv_weights_have_the_packed_cache_size() {
        for (n, k) in [(256, 128), (128, 256), (2048, 128), (128, 2048)] {
            let g = mac_gemv(n, k).unwrap();
            assert_eq!(g.weight.len(), 8 * n + n * k, "{n}x{k}");
            assert_eq!((g.input.size, g.output.size), (4 * k, 4 * n));
        }
    }

    #[test]
    fn stage_commands_equal_a_128_float_move() {
        let (a, b) = (copy(128).unwrap(), stage(4096).unwrap());
        assert_eq!(a.rmap, b.rmap);
        assert_eq!(a.weight, b.weight);
        assert_eq!((b.input.size, b.output.size), (4 * 4096, 4 * 128));
    }

    #[test]
    fn canaries_cover_every_attention_vector_form() {
        let key = address_free;
        let mut seen = std::collections::HashSet::new();
        for form in CANARIES {
            for c in dxcc_command::decode(&canary(form).unwrap().rmap).unwrap() {
                seen.insert(key(&c));
            }
        }
        for ctx in [256] {
            let cmds = dxcc_command::decode(&attention(ctx).unwrap().rmap).unwrap();
            let mut checked = 0;
            for (i, c) in cmds.iter().enumerate() {
                let elementwise = c.get(0) == CLS_ELEMENTWISE && c.get(134) != 0;
                let plain_store = c.get(0) == CLS_STORE && c.get(143) == sram(1);
                if !elementwise && !plain_store {
                    assert!(seen.contains(&key(c)), "attention command {i} has no canary: {c:?}");
                    checked += 1;
                }
            }
            assert!(checked > 100, "{checked}");
        }
    }

    #[test]
    fn zero_difference_stays_nonnegative_under_either_boundary_rule() {
        let t = sign(0., 1.);
        assert!(t.check().is_ok());
        for inclusive in [false, true] {
            let mask = |x: f32| t.icpt[t.breaks.iter().filter(|&&b| if inclusive { b <= x } else { b < x }).count()];
            for x in [0., -0., f32::MIN_POSITIVE, 1.] {
                assert_eq!(mask(x), 1., "{x} inclusive={inclusive}");
            }
            for x in [-1e-20, -2f32.powi(-15), -1.] {
                assert_eq!(mask(x), 0., "{x} inclusive={inclusive}");
            }
        }
    }
}
