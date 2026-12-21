// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Auxiliary encoder graphs. Weights and intermediate rows stay in the arena.

use super::*;

/// Dynamic row quantization has already mapped the input to [-1, 1].
/// Scale and bias restoration after GEMM are separate device operations.
pub fn linear(k: usize, q: &[i8], scales: &[f32], bits: u8) -> Result<NpuGraph> {
    width(k)?;
    let n = scales.len();
    width(n)?;
    if q.len() != k * n || !matches!(bits, 6 | 8) || scales.iter().any(|x| !x.is_finite() || *x <= 0.) {
        return unsupported("invalid encoder projection");
    }
    let mut g = GraphBuilder::new(n);
    let x = g.alloc_i8(k)?;
    g.input_flat(k, 127., 0., x)?;
    g.weight_bits(bits)?;
    g.linear(x, 1, q, scales, &vec![0.; n], g.output())?;
    finish(g)
}

/// Half-split rotation per axis. Each axis has its own [cos, sin] row.
pub fn rope(n: usize, axes: usize) -> Result<NpuGraph> {
    width(n)?;
    if !matches!(axes, 1 | 2) {
        return unsupported("expected one or two rotation axes");
    }
    let mut g = GraphBuilder::new(n);
    let x = g.input_f32(2 * n)?;
    let t = g.alloc_f32(n)?;
    let u = g.alloc_f32(n)?;
    g.scale(x.slice(0, n), 1., t)?;
    let half = n / (2 * axes);
    for axis in 0..axes {
        let off = axis * half * 2;
        let cos = part(x, n + off, half);
        let sin = part(x, n + off + half, half);
        for i in 0..2 {
            let at = off + i * half;
            let a = part(u, 0, half);
            let b = part(u, half, half);
            g.binary(Mul, cos, part(t, at, half), a)?;
            g.binary(Mul, sin, part(t, off + (1 - i) * half, half), b)?;
            if i == 0 {
                g.scale(b, -1., b)?;
            }
            g.binary(Add, a, b, part(g.output(), at, half))?;
        }
    }
    finish(g)
}

/// [values, gamma, beta]. Center first to avoid cancellation in E[x²]-E[x]².
pub fn layer_norm(n: usize, eps: f32) -> Result<NpuGraph> {
    width(n)?;
    let mut g = GraphBuilder::new(n);
    let x = g.input_f32(3 * n)?;
    let y = g.output();
    let tmp = g.alloc_f32(64)?;
    let sum = part(tmp, 0, 16);
    let l = prefetch(&mut g, x.slice(0, n), None);
    reduce(&mut g, l, 1, 6, n, 1);
    save(&mut g, l, 6, sum);
    g.scale(sum, -1. / n as f32, sum)?;
    let mut one = Pwl::linear(0.);
    one.icpt.fill(1.);
    g.act(x.slice(0, n), &one, y)?;
    for i in (0..n).step_by(2048) {
        let tile = y.slice(i, (n - i).min(2048));
        let l = prefetch(&mut g, tile, Some(sum));
        times(&mut g, l, 1, 4, tile.ch, tile.ch, true);
        save(&mut g, l, 6, tile);
    }
    g.binary(Add, x.slice(0, n), y, y)?;
    g.rmsnorm(y, &vec![1.; n], eps, y)?;
    g.binary(Mul, x.slice(n, n), y, y)?;
    g.binary(Add, x.slice(2 * n, n), y, y)?;
    finish(g)
}

/// RMSNorm with gain 1/sqrt(n) gives a unit vector. Apply after balancing
/// for tiny vectors so the mean square remains in the SFU seed range.
pub fn l2(n: usize) -> Result<NpuGraph> {
    width(n)?;
    let mut g = GraphBuilder::new(n);
    let x = g.input_f32(n)?;
    g.scale(x, 1., g.output())?;
    g.rmsnorm(g.output(), &vec![1. / (n as f32).sqrt(); n], 1e-12, g.output())?;
    finish(g)
}

/// Reduce exactly the supplied rows, including a non-power-of-two tail.
pub fn mean(n: usize, rows: usize) -> Result<NpuGraph> {
    width(n)?;
    if !(1..=4096).contains(&rows) || n * rows > 4_194_304 {
        return unsupported("invalid pool size");
    }
    let mut g = GraphBuilder::new(n);
    let x = g.input_f32(rows * n)?;
    let mut buf = Vec::new();
    for i in 0..rows {
        let mut row = g.alloc_f32(n)?;
        g.scale(x.slice(i * n, n), 1., row)?;
        let mut count = i + 1;
        while count.is_multiple_of(2) {
            let a = buf.pop().unwrap();
            g.binary(Add, a, row, a)?;
            g.free(row)?;
            row = a;
            count /= 2;
        }
        buf.push(row);
    }
    let y = buf.pop().unwrap();
    while let Some(a) = buf.pop() {
        g.binary(Add, a, y, y)?;
    }
    g.scale(y, 1. / rows as f32, g.output())?;
    finish(g)
}

pub fn softmax(n: usize) -> Result<NpuGraph> {
    width(n)?;
    let mut g = GraphBuilder::new(n);
    let x = g.input_f32(n)?;
    let y = g.output();
    g.scale(x, 1., y)?;
    softmax_in_place(&mut g, y)?;
    finish(g)
}

/// Compute sigmoid(z) or tanh(z) without positive exponent overflow.
/// Newton refinement for 1/(1+exp(-abs(z))) on the interval [1,2].
fn sigmoid(g: &mut GraphBuilder, z: Tensor, y: Tensor, tanh: bool) -> Result<()> {
    let n = z.ch;
    let e = g.alloc_f32(n)?;
    let denom = g.alloc_f32(n)?;
    let tmp = g.alloc_f32(n)?;
    g.act(z, &magnitude(), e)?;
    g.scale(e, if tanh { -2. } else { -1. }, e)?;
    exp_neg(g, e)?;
    let mut p = Pwl::linear(1.);
    p.icpt.fill(1.);
    g.act(e, &p, denom)?;
    p.slope.fill(0.);
    p.icpt.fill(2. / 3.);
    g.act(e, &p, y)?;
    p.slope.fill(-1.);
    p.icpt.fill(2.);
    for _ in 0..4 {
        g.binary(Mul, y, denom, tmp)?;
        g.act(tmp, &p, tmp)?;
        g.binary(Mul, y, tmp, y)?;
    }
    g.act(z, &sign(-1., 1.), tmp)?;
    p.slope.fill(if tanh { 2. } else { 1. });
    p.icpt.fill(if tanh { -1. } else { -0.5 });
    g.act(y, &p, y)?;
    g.binary(Mul, tmp, y, y)?;
    if !tanh {
        p.icpt.fill(0.5);
        g.act(y, &p, y)?;
    }
    Ok(())
}

pub fn activation(n: usize, kind: &str) -> Result<NpuGraph> {
    width(n)?;
    let gated = matches!(kind, "glu" | "geglu");
    let mut g = GraphBuilder::new(n);
    let input = g.input_f32(if gated { 2 * n } else { n })?;
    let x = input.slice(0, n);
    let y = g.output();
    match kind {
        "relu" => {
            let mut relu = Pwl::linear(1.);
            relu.slope[..8].fill(0.);
            g.act(x, &relu, y)?;
        }
        "sigmoid" | "tanh" | "glu" | "silu" => {
            sigmoid(&mut g, if kind == "glu" { input.slice(n, n) } else { x }, y, kind == "tanh")?;
            if matches!(kind, "glu" | "silu") {
                g.binary(Mul, x, y, y)?;
            }
        }
        "gelu" | "geglu" => {
            // tanh GELU = x * sigmoid(sqrt(8/pi) * (x + 0.044715*x³)).
            let z = g.alloc_f32(n)?;
            g.scale(x, 1., z)?;
            g.binary(Mul, x, z, z)?;
            g.binary(Mul, x, z, z)?;
            let a = 2. * std::f32::consts::FRAC_2_PI.sqrt();
            g.scale(z, 0.044715, z)?;
            g.binary(Add, x, z, z)?;
            g.scale(z, a, z)?;
            sigmoid(&mut g, z, y, false)?;
            g.binary(Mul, x, y, y)?;
            if gated {
                g.binary(Mul, input.slice(n, n), y, y)?;
            }
        }
        _ => return unsupported("unknown activation"),
    }
    finish(g)
}

/// One output position. Gather K input rows in tap order, then K channel
/// weight vectors and the bias. Stride and boundary padding are DMA choices.
pub fn depthwise(n: usize, taps: usize) -> Result<NpuGraph> {
    width(n)?;
    if !matches!(taps, 7 | 9) {
        return unsupported("expected seven or nine taps");
    }
    let mut g = GraphBuilder::new(n);
    let x = g.input_f32((2 * taps + 1) * n)?;
    let y = g.output();
    let t = g.alloc_f32(n)?;
    g.scale(x.slice(2 * taps * n, n), 1., y)?;
    for i in 0..taps {
        g.scale(x.slice((taps + i) * n, n), 1., t)?;
        g.binary(Mul, x.slice(i * n, n), t, t)?;
        g.binary(Add, t, y, y)?;
    }
    finish(g)
}
