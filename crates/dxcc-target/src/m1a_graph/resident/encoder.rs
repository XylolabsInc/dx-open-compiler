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

// GELU(x) = ReLU(x) - |x| Phi(-|x|). Tabulate the second term as
// local cubics. The last segment has zero correction, so large inputs
// never enter a polynomial with growing powers of x.
fn gaussian_gelu(g: &mut GraphBuilder, x: Tensor, y: Tensor) -> Result<()> {
    const H: f64 = 0.375;
    let density = |z: f64| (-0.5 * z * z).exp() / std::f64::consts::TAU.sqrt();
    let mut table = Pwl::linear(0.);
    table.breaks = std::array::from_fn(|i| ((i + 1) as f64 * H) as f32);
    let mut local = table.clone();
    let mut coeff = [table.clone(), table.clone(), table.clone(), table.clone()];
    let mut tail = 0.5;
    for i in 0..15 {
        let a = i as f64 * H;
        let b = a + H;
        let (u, du) = (-a * tail, a * density(a) - tail);
        // Composite Simpson rule at graph construction time only.
        for j in 0..8 {
            let z = a + j as f64 * H / 8.;
            tail -= (density(z) + 4. * density(z + H / 16.) + density(z + H / 8.)) * H / 48.;
        }
        let (v, dv) = (-b * tail, b * density(b) - tail);
        let slope = (v - u) / H;
        local.slope[i] = 1.;
        local.icpt[i] = -a as f32;
        coeff[0].icpt[i] = u as f32;
        coeff[1].icpt[i] = du as f32;
        coeff[2].icpt[i] = ((3. * slope - 2. * du - dv) / H) as f32;
        coeff[3].icpt[i] = ((du + dv - 2. * slope) / (H * H)) as f32;
    }
    let mag = g.alloc_f32(x.ch)?;
    let t = g.alloc_f32(x.ch)?;
    let c = g.alloc_f32(x.ch)?;
    g.act(x, &magnitude(), mag)?;
    g.act(mag, &local, t)?;
    g.act(mag, &coeff[3], y)?;
    for polynomial in coeff[..3].iter().rev() {
        g.act(mag, polynomial, c)?;
        g.binary(Mul, y, t, y)?;
        g.binary(Add, y, c, y)?;
    }
    let mut relu = Pwl::linear(1.);
    relu.slope[..8].fill(0.);
    g.act(x, &relu, c)?;
    g.binary(Add, y, c, y)
}

pub fn activation(n: usize, kind: &str) -> Result<NpuGraph> {
    width(n)?;
    let gated = matches!(kind, "glu" | "geglu");
    let mut g = GraphBuilder::new(n);
    let input = g.input_f32(if gated {
        2 * n
    } else if kind == "clip" {
        3 * n
    } else {
        n
    })?;
    let x = input.slice(0, n);
    let y = g.output();
    match kind {
        "clip" => {
            let upper = g.alloc_f32(n)?;
            g.scale(x, 1., y)?;
            max_pair(&mut g, y, input.slice(n, n), y)?;
            g.scale(y, -1., y)?;
            g.scale(input.slice(2 * n, n), -1., upper)?;
            max_pair(&mut g, y, upper, y)?;
            g.scale(y, -1., y)?;
        }
        "gelu_erf" => gaussian_gelu(&mut g, x, y)?,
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
