// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Per-group W8A8 quantizer ("plus"): smoothing and activation clip chosen on the true INT8 output
//! error, then GPTQ with act-order on MSE-searched row scales and a bias correction.
//!
//! A group is the set of projections that read the same NPU input. The host feeds the NPU
//! `xn = (x * in_scale) / (clip * max|x * in_scale|)` per token; this module chooses `in_scale`
//! (1 / smoothing), `clip`, the INT8 rows, one step per row and a bias correction.
//!
//! Methods: `Rtn` (alpha from a quick row-cosine probe, rounded rows), `Search` (alpha and clip
//! searched, rounded rows), `Gptq` (probe alpha, GPTQ rows, bias correction), `Plus` (search,
//! GPTQ, bias correction).
//! Every choice follows our reference implementation; tests/fixtures/quant holds its outputs.
//!
//! [`GroupOptions`] adds two things the defaults leave off: the signed 6-, 4- or 2-bit grid of the
//! DX-M1 packed widths, and an importance vector (the mean square input per channel, e.g. from a
//! llama.cpp imatrix) that replaces the calibration Hessian's diagonal in the row-step search and
//! rescales the GPTQ Hessian to that diagonal. The defaults (8 bits, no importance) take exactly
//! the code path of [`quantize_group`].

use crate::numerics::t15;
use crate::{Matrix, QuantError};
use rayon::prelude::*;

pub const ALPHAS: [f64; 9] = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
pub const CLIPS: [f64; 4] = [1.0, 0.95, 0.9, 0.85];
/// Input conversion of a graph compiled for the range [-1, 1].
pub const INV_UNIT: f32 = 127.498_05;
pub const OFF_UNIT: f32 = -0.501_937_87;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Rtn,
    Search,
    Gptq,
    Plus,
}

/// The signed integer grid of a weight width, and the row-step search that goes with it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grid {
    pub lo: f32,
    pub hi: f32,
    /// smallest clip ratio of the row-step search
    pub ratio_lo: f64,
    /// ratios tried between 1 and `ratio_lo`
    pub steps: usize,
}

impl Grid {
    /// INT8 keeps [-127, 127] and the search over ratios 1 to 0.8 in 16 steps; the packed widths
    /// use the full two's-complement range [-2^(b-1), 2^(b-1) - 1] with ratios down to 0.7 (7 bits),
    /// 0.6 (6 bits), 0.5 (5 bits) or 0.45 (4 and 2 bits) in 32 steps, as tools/llm/wq.py does.
    pub fn bits(bits: u8) -> Result<Grid, QuantError> {
        Ok(match bits {
            8 => Grid { lo: -127.0, hi: 127.0, ratio_lo: 0.80, steps: 16 },
            7 => Grid { lo: -64.0, hi: 63.0, ratio_lo: 0.70, steps: 32 },
            6 => Grid { lo: -32.0, hi: 31.0, ratio_lo: 0.60, steps: 32 },
            5 => Grid { lo: -16.0, hi: 15.0, ratio_lo: 0.50, steps: 32 },
            4 => Grid { lo: -8.0, hi: 7.0, ratio_lo: 0.45, steps: 32 },
            2 => Grid { lo: -2.0, hi: 1.0, ratio_lo: 0.45, steps: 32 },
            _ => return Err(QuantError::Invalid(format!("weight width {bits} (2, 4, 5, 6, 7 or 8)"))),
        })
    }
}

pub const INT8: Grid = Grid { lo: -127.0, hi: 127.0, ratio_lo: 0.80, steps: 16 };

/// Options of [`quantize_group_with`]; the default is what [`quantize_group`] does.
#[derive(Clone, Debug, PartialEq)]
pub struct GroupOptions {
    /// weight width: 8, 7, 6, 5, 4 or 2
    pub bits: u8,
    /// mean square of each input channel (unscaled inputs, length k), e.g. a llama.cpp imatrix
    pub importance: Option<Vec<f32>>,
}

impl Default for GroupOptions {
    fn default() -> Self {
        GroupOptions { bits: 8, importance: None }
    }
}

#[derive(Clone, Debug)]
pub struct GroupResult {
    /// [n x k] integer values on the grid ([-127, 127] at 8 bits)
    pub q: Vec<i8>,
    /// one step per row, in normalized-input units
    pub s_w: Vec<f32>,
    /// bias correction in normalized output units (zeros for Rtn and Search)
    pub bias: Vec<f32>,
    /// host per-channel input multiplier (1 / smoothing)
    pub in_scale: Vec<f32>,
    pub clip: f32,
    pub alpha: f32,
}

impl GroupResult {
    /// Prefix (S, B) for a graph whose input conversion constants are (inv, off): the clip moves
    /// into the graph's input range, so the bias scales with it.
    pub fn prefix(&self, k: usize, inv: f32, off: f32) -> (Vec<f32>, Vec<f32>) {
        let n = self.s_w.len();
        let mut s_out = Vec::with_capacity(n);
        let mut b_out = Vec::with_capacity(n);
        for r in 0..n {
            let s = t15((self.s_w[r] as f64 / inv as f64) as f32);
            let rows: i64 = self.q[r * k..(r + 1) * k].iter().map(|&v| v as i64).sum();
            let b = -(s as f64) * off as f64 * rows as f64 + self.bias[r] as f64 * self.clip as f64;
            s_out.push(s);
            b_out.push(t15(b as f32));
        }
        (s_out, b_out)
    }
}

// ------------------------------------------------------------------ float32 helpers
fn col_absmax(w: &Matrix) -> Vec<f32> {
    let mut m = vec![0f32; w.cols];
    for r in 0..w.rows {
        for (c, v) in w.row(r).iter().enumerate() {
            m[c] = m[c].max(v.abs());
        }
    }
    m
}

fn row_absmax(w: &Matrix) -> Vec<f32> {
    (0..w.rows).map(|r| w.row(r).iter().fold(0f32, |a, v| a.max(v.abs()))).collect()
}

/// Lower median (the middle element for odd counts, the lower of the two middle ones otherwise).
fn lower_median(v: &[f32]) -> f32 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    s[(s.len() - 1) / 2]
}

/// Linear-interpolation quantile of one column: the rank is computed in double precision from the
/// FP32 quantile, the weight and the interpolation in FP32 (as the reference does).
fn quantile(sorted: &[f32], q: f32) -> f32 {
    let rank = q as f64 * (sorted.len() - 1) as f64;
    let lo = rank.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let w = (rank - lo as f64) as f32;
    let (a, b) = (sorted[lo], sorted[hi]);
    if w < 0.5 { a + w * (b - a) } else { b - (b - a) * (1.0 - w) }
}

fn max_relative(v: &[f32]) -> Vec<f32> {
    let med = lower_median(v).max(1e-8);
    v.iter().map(|x| x.max(1e-8) / med).collect()
}

/// x^e for an FP32 exponent, correctly rounded to FP32 on every platform: the power is taken in
/// double precision and rounded once. A libm `powf` is not correctly rounded and differs between
/// C libraries (glibc and Apple's libm disagree by one unit in the last place on 2% of the
/// smoothing factors of tests/fixtures/quant); the double-precision power is within one FP64 unit
/// on both, which cannot change the FP32 rounding unless the exact power lies within 2^-29 of a
/// rounding boundary.
fn powf(x: f32, e: f64) -> f32 {
    if e == 0.0 {
        1.0
    } else if e == 1.0 {
        x
    } else if e == 0.5 {
        x.sqrt()
    } else {
        (x as f64).powf(f64::from(e as f32)) as f32
    }
}

/// SmoothQuant-style factor per input channel: act^alpha / wcol^(1 - alpha), both normalized by
/// their median, clamped to [0.10, 12]. Activations are the 0.995 quantile of |x| over at most
/// 2048 strided tokens.
pub fn smooth_vector(x: &Matrix, w: &Matrix, alpha: f64) -> Vec<f32> {
    Smoothing::new(x, w).vector(alpha)
}

/// The alpha-independent parts of [`smooth_vector`]: median-relative activation quantiles and
/// weight-column magnitudes.
struct Smoothing {
    acts: Vec<f32>,
    cols: Vec<f32>,
}

impl Smoothing {
    fn new(x: &Matrix, w: &Matrix) -> Smoothing {
        let step = (x.rows / 2048).max(1);
        let rows: Vec<usize> = (0..x.rows).step_by(step).take(2048).collect();
        let acts: Vec<f32> = (0..x.cols)
            .into_par_iter()
            .map(|c| {
                let mut col: Vec<f32> = rows.iter().map(|&r| x.data[r * x.cols + c].abs()).collect();
                col.sort_by(|a, b| a.total_cmp(b));
                quantile(&col, 0.995)
            })
            .collect();
        Smoothing { acts: max_relative(&acts), cols: max_relative(&col_absmax(w)) }
    }

    fn vector(&self, alpha: f64) -> Vec<f32> {
        self.acts.iter().zip(&self.cols).map(|(&a, &c)| (powf(a, alpha) / powf(c, 1.0 - alpha)).clamp(0.10, 12.0)).collect()
    }
}

fn scale_cols(w: &Matrix, sm: &[f32]) -> Matrix {
    let mut out = w.clone();
    out.data.par_chunks_mut(w.cols.max(1)).for_each(|row| {
        for (v, s) in row.iter_mut().zip(sm) {
            *v *= s;
        }
    });
    out
}

/// Rounded rows: step = absmax / 127 (at least 1e-12 / 127).
pub fn rtn_rows(w: &Matrix) -> (Vec<f32>, Vec<f32>) {
    rtn_rows_grid(w, &INT8)
}

/// Rounded rows on a grid: step = absmax / hi (at least 1e-12 / hi).
pub fn rtn_rows_grid(w: &Matrix, g: &Grid) -> (Vec<f32>, Vec<f32>) {
    let s: Vec<f32> = row_absmax(w).iter().map(|a| a.max(1e-12) / g.hi).collect();
    (round_rows(w, &s, g), s)
}

/// Rows rounded with given steps, clamped to the grid.
fn round_rows(w: &Matrix, s: &[f32], g: &Grid) -> Vec<f32> {
    let mut q = vec![0f32; w.data.len()];
    q.par_chunks_mut(w.cols.max(1)).zip(w.data.par_chunks(w.cols.max(1))).zip(s).for_each(|((qr, wr), &sr)| {
        for (q, &v) in qr.iter_mut().zip(wr) {
            *q = (v / sr).round_ties_even().clamp(g.lo, g.hi);
        }
    });
    q
}

/// Per-row step minimizing sum_k h_kk (w - q(w))^2 over clip ratios 1 - 0.2 i / 16, i = 0..16
/// (first minimum wins).
pub fn mse_scale(w: &Matrix, hdiag: &[f32]) -> Vec<f32> {
    mse_scale_grid(w, hdiag, &INT8)
}

/// [`mse_scale`] on a grid: ratios 1 - (1 - ratio_lo) i / steps, i = 0..steps.
pub fn mse_scale_grid(w: &Matrix, hdiag: &[f32], g: &Grid) -> Vec<f32> {
    let grid = g.steps;
    (0..w.rows)
        .into_par_iter()
        .map(|r| {
            let row = w.row(r);
            let amax = row.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-12);
            let (mut best_s, mut best_e) = (0f32, f32::INFINITY);
            for i in 0..=grid {
                let ratio = (1.0 - (1.0 - g.ratio_lo) * i as f64 / grid as f64) as f32;
                let s = amax * ratio / g.hi;
                let mut e = 0f64;
                for (&v, &h) in row.iter().zip(hdiag) {
                    let q = (v / s).round_ties_even().clamp(g.lo, g.hi);
                    let d = v - q * s;
                    e += (d * d * h) as f64;
                }
                let e = e as f32;
                if i == 0 || e < best_e {
                    best_s = s;
                    best_e = e;
                }
            }
            best_s
        })
        .collect()
}

fn normalize(x: &Matrix, in_scale: &[f32], clip: f32) -> (Matrix, Vec<f32>) {
    let mut xs = x.clone();
    let gain = xs
        .data
        .par_chunks_mut(x.cols.max(1))
        .map(|row| {
            for (v, s) in row.iter_mut().zip(in_scale) {
                *v *= s;
            }
            let g = (row.iter().fold(0f32, |a, v| a.max(v.abs())) * clip).max(1e-8);
            for v in row.iter_mut() {
                *v /= g;
            }
            g
        })
        .collect();
    (xs, gain)
}

fn dequant_input(xn: &Matrix, inv: f32, off: f32) -> Matrix {
    let mut out = xn.clone();
    out.data.par_iter_mut().for_each(|v| {
        let q = (*v * inv + off).round_ties_even().clamp(-128.0, 127.0);
        *v = (q - off) / inv;
    });
    out
}

/// Column-major FP64 copy of a row-major FP32 matrix (the layout the products have always used).
struct ColMajor {
    data: Vec<f64>,
    rows: usize,
    cols: usize,
}

impl ColMajor {
    fn view(&self) -> faer::MatRef<'_, f64> {
        faer::MatRef::from_column_major_slice(&self.data, self.rows, self.cols)
    }
}

fn to_f64(m: &Matrix) -> ColMajor {
    let mut data = vec![0f64; m.rows * m.cols];
    if m.rows > 0 {
        data.par_chunks_mut(m.rows).enumerate().for_each(|(j, col)| {
            for (i, v) in col.iter_mut().enumerate() {
                *v = m.data[i * m.cols + j] as f64;
            }
        });
    }
    ColMajor { data, rows: m.rows, cols: m.cols }
}

/// a [m x k] times b^T ([n x k]) -> [m x n]: FP64 products and sums, rounded to FP32.
fn matmul_t(a: &Matrix, b: &Matrix) -> Matrix {
    matmul_t_with(&to_f64(a), &to_f64(b))
}

/// [`matmul_t`] with both operands already in FP64.
fn matmul_t_with(a: &ColMajor, b: &ColMajor) -> Matrix {
    let (m, n) = (a.rows, b.rows);
    let mut out = vec![0f64; m * n];
    faer::linalg::matmul::matmul(
        faer::MatMut::from_column_major_slice_mut(&mut out, m, n),
        faer::Accum::Replace,
        a.view(),
        b.view().transpose(),
        1.0,
        faer::get_global_parallelism(),
    );
    let mut data = vec![0f32; m * n];
    data.par_chunks_mut(n.max(1)).enumerate().for_each(|(i, row)| {
        for (j, v) in row.iter_mut().enumerate() {
            *v = out[j * m + i] as f32;
        }
    });
    Matrix::new(m, n, data)
}

/// Rows of `x` from `start` to `end` (exclusive).
fn rows_of(x: &Matrix, start: usize, end: usize) -> Matrix {
    Matrix::new(end - start, x.cols, x.data[start * x.cols..end * x.cols].to_vec())
}

/// Output groups this wide (an LM head) search on fewer tokens and run GPTQ on at most 4096.
const WIDE_GROUP: usize = 32768;

fn strided_rows(x: &Matrix, count: usize) -> Matrix {
    let count = count.min(x.rows);
    let mut data = Vec::with_capacity(count * x.cols);
    for i in 0..count {
        // torch.linspace(0, T - 1, count) in FP32, then truncation
        let r = if count == 1 { 0.0 } else { (i as f32) * ((x.rows - 1) as f32 / (count - 1) as f32) };
        let r = r as usize;
        data.extend_from_slice(x.row(r));
    }
    Matrix::new(count, x.cols, data)
}

/// Alpha and clip minimizing the gain-weighted squared output error of the INT8 group.
pub fn search_alpha_clip(x: &Matrix, w: &Matrix, inv: f32, off: f32) -> (f64, f64, Vec<f32>) {
    search_alpha_clip_grid(x, w, inv, off, &INT8)
}

/// [`search_alpha_clip`] with the weights rounded on a grid.
pub fn search_alpha_clip_grid(x: &Matrix, w: &Matrix, inv: f32, off: f32, g: &Grid) -> (f64, f64, Vec<f32>) {
    let sub = strided_rows(x, if w.rows > WIDE_GROUP { 1024 } else { 2048 });
    let y = matmul_t(&sub, w);
    let smoothing = Smoothing::new(x, w);
    let mut best: Option<(f64, f64, f64, Vec<f32>)> = None;
    for &a in &ALPHAS {
        let sm = smoothing.vector(a);
        let (q, s) = rtn_rows_grid(&scale_cols(w, &sm), g);
        let mut wq = Matrix::new(w.rows, w.cols, q);
        wq.data.par_chunks_mut(w.cols.max(1)).zip(&s).for_each(|(row, &sr)| {
            for v in row.iter_mut() {
                *v *= sr;
            }
        });
        let wq = to_f64(&wq);
        let inv_sm: Vec<f32> = sm.iter().map(|v| 1.0 / v).collect();
        for &c in &CLIPS {
            let (xn, gain) = normalize(&sub, &inv_sm, c as f32);
            let yq = matmul_t_with(&to_f64(&dequant_input(&xn, inv, off)), &wq);
            let mut e = 0f64;
            for i in 0..yq.rows {
                for j in 0..yq.cols {
                    let d = yq.data[i * yq.cols + j] * gain[i] - y.data[i * y.cols + j];
                    e += (d * d) as f64;
                }
            }
            if best.as_ref().is_none_or(|b| e < b.0) {
                best = Some((e, a, c, sm.clone()));
            }
        }
    }
    let (_, a, c, sm) = best.unwrap();
    (a, c, sm)
}

/// Alpha by mean row cosine under a per-tensor emulation (the quick probe used by Rtn and Gptq).
pub fn probe_alpha(x: &Matrix, w: &Matrix) -> (f64, Vec<f32>) {
    let sample = strided_rows(x, 32);
    let exact = matmul_t(&sample, w);
    let smoothing = Smoothing::new(x, w);
    let mut best: Option<(f64, f64, Vec<f32>)> = None;
    for &a in &[0.3, 0.5, 0.7] {
        let sm = smoothing.vector(a);
        let adj = scale_cols(w, &sm);
        let d = adj.data.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
        let mut xs = sample.clone();
        for r in 0..xs.rows {
            let row = &mut xs.data[r * xs.cols..(r + 1) * xs.cols];
            for (v, s) in row.iter_mut().zip(&sm) {
                *v /= s;
            }
        }
        let mut wq = adj.clone();
        for v in &mut wq.data {
            *v = (*v / d).round_ties_even().clamp(-127.0, 127.0) * d;
        }
        let mut xq = xs.clone();
        let mut gains = Vec::new();
        for r in 0..xq.rows {
            let row = &mut xq.data[r * xq.cols..(r + 1) * xq.cols];
            let g = row.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-8);
            for v in row.iter_mut() {
                *v = (*v / g * 127.0).round_ties_even().clamp(-127.0, 127.0) / 127.0;
            }
            gains.push(g);
        }
        let sim = matmul_t(&xq, &wq);
        let mut cos = 0f64;
        for i in 0..sim.rows {
            let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
            for j in 0..sim.cols {
                let (p, q) = (exact.data[i * sim.cols + j] as f64, (sim.data[i * sim.cols + j] * gains[i]) as f64);
                dot += p * q;
                na += p * p;
                nb += q * q;
            }
            cos += dot / (na.sqrt() * nb.sqrt()).max(1e-8);
        }
        cos /= sim.rows as f64;
        if best.as_ref().is_none_or(|b| cos > b.0) {
            best = Some((cos, a, sm));
        }
    }
    let (_, a, sm) = best.unwrap();
    (a, sm)
}

/// GPTQ with act-order, 0.01 mean-diagonal damping, block 128, fixed per-row steps; FP64 inside.
pub fn gptq_rows(w: &Matrix, h: &[f64], s: &[f32]) -> Result<Vec<f32>, QuantError> {
    gptq_rows_grid(w, h, s, &INT8)
}

/// [`gptq_rows`] on a grid.
pub fn gptq_rows_grid(w: &Matrix, h: &[f64], s: &[f32], g: &Grid) -> Result<Vec<f32>, QuantError> {
    let (glo, ghi) = (g.lo as f64, g.hi as f64);
    use faer::Mat;
    use faer::linalg::solvers::DenseSolveCore;
    let (n, k) = (w.rows, w.cols);
    let mut hm = Mat::<f64>::from_fn(k, k, |i, j| h[i * k + j]);
    let mut wm = Mat::<f64>::from_fn(n, k, |i, j| w.data[i * k + j] as f64);
    for j in 0..k {
        if hm[(j, j)] == 0.0 {
            hm[(j, j)] = 1.0;
            for i in 0..n {
                wm[(i, j)] = 0.0;
            }
        }
    }
    let mut perm: Vec<usize> = (0..k).collect();
    perm.sort_by(|&a, &b| hm[(b, b)].total_cmp(&hm[(a, a)]));
    let mut hp = Mat::<f64>::from_fn(k, k, |i, j| hm[(perm[i], perm[j])]);
    let mut wp = Mat::<f64>::from_fn(n, k, |i, j| wm[(i, perm[j])]);
    let mean = (0..k).map(|i| hp[(i, i)]).sum::<f64>() / k as f64;
    for i in 0..k {
        hp[(i, i)] += 0.01 * mean;
    }
    let llt = hp.llt(faer::Side::Lower).map_err(|e| QuantError::LinAlg(format!("{e:?}")))?;
    let hinv = llt.inverse();
    let l2 = hinv.llt(faer::Side::Lower).map_err(|e| QuantError::LinAlg(format!("{e:?}")))?;
    let lm = l2.L().to_owned();
    let u = Mat::<f64>::from_fn(k, k, |i, j| if j >= i { lm[(j, i)] } else { 0.0 });
    let sd: Vec<f64> = s.iter().map(|&v| v as f64).collect();
    let mut qp = vec![0f64; n * k];
    let block = 128;
    let mut b0 = 0;
    while b0 < k {
        let b1 = (b0 + block).min(k);
        let bw = b1 - b0;
        // the block's columns of U, row-major, for contiguous access
        let ublk: Vec<f64> = (b0..b1).flat_map(|j| (b0..b1).map(move |jj| (j, jj))).map(|(j, jj)| u[(j, jj)]).collect();
        // each row is updated on its own: copy its block out, run the column loop, copy back
        let rows: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = (0..n)
            .into_par_iter()
            .map(|r| {
                let mut v: Vec<f64> = (b0..b1).map(|j| wp[(r, j)]).collect();
                let mut qr = vec![0f64; bw];
                let mut er = vec![0f64; bw];
                for j in 0..bw {
                    let x = v[j];
                    let q = (x / sd[r]).round_ties_even().clamp(glo, ghi);
                    qr[j] = q;
                    let e = (x - q * sd[r]) / ublk[j * bw + j];
                    er[j] = e;
                    for jj in j..bw {
                        v[jj] -= e * ublk[j * bw + jj];
                    }
                }
                (v, qr, er)
            })
            .collect();
        let mut err = Mat::<f64>::zeros(n, bw);
        for (r, (v, qr, er)) in rows.into_iter().enumerate() {
            for j in 0..bw {
                wp[(r, b0 + j)] = v[j];
                qp[r * k + b0 + j] = qr[j];
                err[(r, j)] = er[j];
            }
        }
        if b1 < k {
            let ub = Mat::<f64>::from_fn(bw, k - b1, |i, j| u[(b0 + i, b1 + j)]);
            let upd: Mat<f64> = &err * &ub;
            wp.as_mut().subcols_mut(b1, k - b1).par_col_iter_mut().enumerate().for_each(|(j, mut col)| {
                for r in 0..n {
                    col[r] -= upd[(r, j)];
                }
            });
        }
        b0 = b1;
    }
    let mut q = vec![0f32; n * k];
    for r in 0..n {
        for (pj, &j) in perm.iter().enumerate() {
            q[r * k + j] = qp[r * k + pj] as f32;
        }
    }
    Ok(q)
}

/// Phase timer printed to stderr when DXCC_PROFILE is set.
struct Phases {
    on: bool,
    last: std::time::Instant,
}

impl Phases {
    fn new() -> Phases {
        Phases { on: std::env::var_os("DXCC_PROFILE").is_some(), last: std::time::Instant::now() }
    }
    fn mark(&mut self, what: &str) {
        if self.on {
            eprintln!("profile {what}: {:.3}s", self.last.elapsed().as_secs_f64());
        }
        self.last = std::time::Instant::now();
    }
}

/// Quantize one group: x [t x k] FP32 calibration inputs (unscaled), w [n x k] FP32 weights.
pub fn quantize_group(x: &Matrix, w: &Matrix, method: Method, inv: f32, off: f32) -> Result<GroupResult, QuantError> {
    quantize_group_with(x, w, method, inv, off, &GroupOptions::default())
}

/// The importance of each channel as the NPU sees it: the input is divided by the smoothing
/// factor, so its mean square is imp / sm^2; scaled to the mean of `like` (the scale does not
/// change any argmin, only keeps the numbers near the calibration Hessian's).
fn scaled_importance(imp: &[f32], sm: &[f32], like: &[f32]) -> Vec<f32> {
    let mut d: Vec<f64> = imp.iter().zip(sm).map(|(&i, &s)| (i.max(0.0) as f64) / ((s as f64) * (s as f64))).collect();
    // a channel the importance never saw is down-weighted, not removed: a zero would zero the
    // channel's Hessian row and GPTQ would treat its weights as dead
    let floor = 1e-6 * d.iter().sum::<f64>() / d.len() as f64;
    d.iter_mut().for_each(|v| *v = v.max(floor));
    let (dm, lm) = (d.iter().sum::<f64>() / d.len() as f64, like.iter().map(|&v| v as f64).sum::<f64>() / like.len() as f64);
    let f = if dm > 0.0 && lm > 0.0 { lm / dm } else { 1.0 };
    d.iter().map(|v| (v * f) as f32).collect()
}

/// [`quantize_group`] with a weight width and an optional importance vector ([`GroupOptions`]).
pub fn quantize_group_with(
    x: &Matrix,
    w: &Matrix,
    method: Method,
    inv: f32,
    off: f32,
    opts: &GroupOptions,
) -> Result<GroupResult, QuantError> {
    if x.cols != w.cols {
        return Err(QuantError::Shape { got: x.cols, want: w.cols });
    }
    if let Some(imp) = &opts.importance
        && imp.len() != w.cols
    {
        return Err(QuantError::Shape { got: imp.len(), want: w.cols });
    }
    if let Some(imp) = &opts.importance
        && !imp.iter().any(|&v| v > 0.0)
    {
        return Err(QuantError::Invalid("the importance vector has no positive value".into()));
    }
    let grid = Grid::bits(opts.bits)?;
    let mut ph = Phases::new();
    let (alpha, clip, sm) = match method {
        Method::Plus | Method::Search => search_alpha_clip_grid(x, w, inv, off, &grid),
        Method::Rtn | Method::Gptq => {
            let (a, sm) = probe_alpha(x, w);
            (a, 1.0, sm)
        }
    };
    ph.mark("search");
    let in_scale: Vec<f32> = sm.iter().map(|v| 1.0 / v).collect();
    let wp = scale_cols(w, &sm);
    let (n, k) = (w.rows, w.cols);
    if matches!(method, Method::Rtn | Method::Search) {
        let (q, s) = match &opts.importance {
            // importance-weighted row steps (llama.cpp's use of an imatrix), then rounding
            Some(imp) => {
                let d = scaled_importance(imp, &sm, &vec![1.0; k]);
                let s = mse_scale_grid(&wp, &d, &grid);
                (round_rows(&wp, &s, &grid), s)
            }
            None => rtn_rows_grid(&wp, &grid),
        };
        return Ok(GroupResult {
            q: q.iter().map(|&v| v as i8).collect(),
            s_w: s,
            bias: vec![0.0; n],
            in_scale,
            clip: clip as f32,
            alpha: alpha as f32,
        });
    }
    let fewer;
    let x = if w.rows > WIDE_GROUP && x.rows > 4096 {
        fewer = strided_rows(x, 4096);
        &fewer
    } else {
        x
    };
    let (xn, gain) = normalize(x, &in_scale, clip as f32);
    let xq = dequant_input(&xn, inv, off);
    let gmean = (gain.iter().map(|&g| g as f64).sum::<f64>() / gain.len() as f64) as f32;
    let wgt: Vec<f32> = gain.iter().map(|&g| (g / gmean) * (g / gmean)).collect();
    // H = (xq * wgt)^T xq / T, FP32 like the reference, kept in FP64 for GPTQ
    let t = x.rows;
    let weighted = {
        let mut m = xq.clone();
        m.data.par_chunks_mut(k.max(1)).zip(&wgt).for_each(|(row, &g)| {
            for v in row.iter_mut() {
                *v *= g;
            }
        });
        to_f64(&m)
    };
    let mut hm = vec![0f64; k * k];
    faer::linalg::matmul::matmul(
        faer::MatMut::from_column_major_slice_mut(&mut hm, k, k),
        faer::Accum::Replace,
        weighted.view().transpose(),
        to_f64(&xq).view(),
        1.0,
        faer::get_global_parallelism(),
    );
    drop(weighted);
    let mut h = vec![0f64; k * k];
    h.par_chunks_mut(k.max(1)).enumerate().for_each(|(i, row)| {
        for (j, v) in row.iter_mut().enumerate() {
            *v = ((hm[j * k + i] as f32) / t as f32) as f64;
        }
    });
    drop(hm);
    ph.mark("hessian");
    let mut hdiag: Vec<f32> = (0..k).map(|i| h[i * k + i] as f32).collect();
    if let Some(imp) = &opts.importance {
        // keep the calibration correlations, take the diagonal from the importance vector
        let d = scaled_importance(imp, &sm, &hdiag);
        let r: Vec<f64> = d.iter().zip(&hdiag).map(|(&di, &hi)| if hi > 0.0 { (di as f64 / hi as f64).sqrt() } else { 1.0 }).collect();
        h.par_chunks_mut(k.max(1)).enumerate().for_each(|(i, row)| {
            for (j, v) in row.iter_mut().enumerate() {
                *v *= r[i] * r[j];
            }
        });
        // a channel the calibration never drove has an empty Hessian row: its diagonal is the importance alone
        for (i, &di) in d.iter().enumerate() {
            if h[i * k + i] <= 0.0 {
                h[i * k + i] = di as f64;
            }
        }
        hdiag = (0..k).map(|i| h[i * k + i] as f32).collect();
    }
    let s = mse_scale_grid(&wp, &hdiag, &grid);
    ph.mark("mse_scale");
    let q = gptq_rows_grid(&wp, &h, &s, &grid)?;
    ph.mark("gptq");
    let mut bias = vec![0f32; n];
    {
        let mut wq = Matrix::new(n, k, q.clone());
        wq.data.par_chunks_mut(k.max(1)).zip(&s).for_each(|(row, &sr)| {
            for v in row.iter_mut() {
                *v *= sr;
            }
        });
        let (wp64, wq64) = (to_f64(&wp), to_f64(&wq));
        drop(wq);
        let mut num = vec![0f64; n];
        for start in (0..t).step_by(2048) {
            let end = (start + 2048).min(t);
            let a = matmul_t_with(&to_f64(&rows_of(&xn, start, end)), &wp64);
            let b = matmul_t_with(&to_f64(&rows_of(&xq, start, end)), &wq64);
            // per output the sum runs over the tokens in order, as before
            num.par_iter_mut().enumerate().for_each(|(j, acc)| {
                for r in 0..end - start {
                    *acc += ((a.data[r * n + j] - b.data[r * n + j]) * wgt[start + r]) as f64;
                }
            });
        }
        let wsum: f64 = wgt.iter().map(|&v| v as f64).sum();
        bias = num.iter().map(|v| (v / wsum) as f32).collect();
    }
    ph.mark("bias");
    Ok(GroupResult { q: q.iter().map(|&v| v as i8).collect(), s_w: s, bias, in_scale, clip: clip as f32, alpha: alpha as f32 })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_statistics_do_not_wipe_weights() {
        let w = Matrix::new(4, 4, vec![1.0, 0.5, -0.3, 0.8, -0.7, 1.0, 0.4, -0.2, 0.6, -0.9, 1.0, 0.3, -0.5, 0.2, -0.8, 1.0]);
        let x_live = Matrix::new(
            8,
            4,
            vec![
                0.8, 1.0, 0.2, -0.5, -0.5, -0.8, 1.0, 0.3, 0.3, 0.4, -0.7, 1.0, -0.9, 0.9, 0.6, 0.1, 0.6, -0.3, -0.9, 0.7, -0.2, 0.5, 0.1,
                -0.9, 0.7, -1.0, 0.4, 0.6, -0.4, 0.2, -0.5, -0.4,
            ],
        );

        // Case A: all-zero importance vector must either return Err(QuantError::Invalid)
        // or preserve nonzero weights instead of wiping q to all zeros.
        let opts_zero = GroupOptions { bits: 8, importance: Some(vec![0.0; 4]) };
        match quantize_group_with(&x_live, &w, Method::Gptq, INV_UNIT, OFF_UNIT, &opts_zero) {
            Err(QuantError::Invalid(_)) => {}
            Ok(res) => assert!(res.q.iter().any(|&v| v != 0), "all-zero importance silently wiped all quantized weights to zero"),
            Err(e) => panic!("unexpected error for all-zero importance: {e:?}"),
        }

        // Case B: dead calibration channel (column 0 all zero on a zero-exact input grid)
        // with strictly positive importance must not wipe column 0 of q to all zeros.
        let x_dead = Matrix::new(
            8,
            4,
            vec![
                0.0, 1.0, 0.2, -0.5, 0.0, -0.8, 1.0, 0.3, 0.0, 0.4, -0.7, 1.0, 0.0, 0.9, 0.6, 0.1, 0.0, -0.3, -0.9, 0.7, 0.0, 0.5, 0.1,
                -0.9, 0.0, -1.0, 0.4, 0.6, 0.0, 0.2, -0.5, -0.4,
            ],
        );
        let opts_pos = GroupOptions { bits: 8, importance: Some(vec![1.0; 4]) };
        let res = quantize_group_with(&x_dead, &w, Method::Gptq, 127.0, 0.0, &opts_pos).unwrap();
        let col0_nonzero = (0..w.rows).any(|r| res.q[r * w.cols] != 0);
        assert!(col0_nonzero, "positive importance on dead calibration channel 0 still wiped column 0 to zeros");
    }
}
