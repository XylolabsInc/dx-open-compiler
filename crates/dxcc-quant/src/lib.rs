// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Quantizers for DEEPX NPUs: per-output-channel symmetric INT8 weights and per-tensor activation
//! ranges, plus the NPU number formats (`numerics`).
//!
//! The two traits are the seams other quantization methods plug into:
//!
//! * [`WeightQuantizer`]: float weights `[n x k]` and optional calibration inputs `[s x k]` in,
//!   INT8 weights and one step per output channel out.
//! * [`ActivationCalibrator`]: observe batches, report a `(lo, hi)` range.

pub mod numerics;

/// Threads for the matrix products of the quantizers (0: all cores).
pub fn set_threads(n: usize) {
    faer::set_global_parallelism(faer::Par::rayon(n));
}
pub mod plus;

use numerics::weight_step;

pub const QMAX: f64 = 127.0;

/// Row-major float matrix.
#[derive(Clone, Debug)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Matrix {
    pub fn new(rows: usize, cols: usize, data: Vec<f32>) -> Matrix {
        assert_eq!(rows * cols, data.len(), "matrix shape");
        Matrix { rows, cols, data }
    }
    pub fn row(&self, r: usize) -> &[f32] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }
}

#[derive(Clone, Debug)]
pub struct QuantizedWeights {
    pub rows: usize,
    pub cols: usize,
    /// INT8 weights, row-major `[rows x cols]`.
    pub q: Vec<i8>,
    /// One step per row: w ~ q * step.
    pub step: Vec<f64>,
}

#[derive(Debug, thiserror::Error)]
pub enum QuantError {
    #[error("{0} needs calibration inputs")]
    NeedsCalibration(&'static str),
    #[error("calibration inputs have {got} columns, the weights {want}")]
    Shape { got: usize, want: usize },
    #[error("linear algebra: {0}")]
    LinAlg(String),
    #[error("calibration range {0} is empty or not finite")]
    Range(String),
    #[error("{0}")]
    Invalid(String),
}

pub trait WeightQuantizer: Send + Sync {
    fn name(&self) -> &str;
    fn quantize(&self, w: &Matrix, x: Option<&Matrix>) -> Result<QuantizedWeights, QuantError>;
}

/// Per-row steps a quantizer would use for `w` (used by GPTQ for its fixed grid).
pub trait StepRule: Send + Sync {
    fn steps(&self, w: &Matrix) -> Vec<f64>;
}

fn round_rows(w: &Matrix, step: &[f64]) -> Vec<i8> {
    let mut q = Vec::with_capacity(w.data.len());
    for (r, &s) in step.iter().enumerate().take(w.rows) {
        let s = s as f32;
        q.extend(w.row(r).iter().map(|&v| ((v / s).round_ties_even() as f64).clamp(-QMAX, QMAX) as i8));
    }
    q
}

fn absmax(row: &[f32]) -> f32 {
    row.iter().fold(0.0f32, |m, &v| m.max(v.abs()))
}

/// step = absmax / 127 + eps in FP32, round half to even.
#[derive(Clone, Copy, Debug, Default)]
pub struct MinMax;

impl StepRule for MinMax {
    fn steps(&self, w: &Matrix) -> Vec<f64> {
        (0..w.rows).map(|r| weight_step(absmax(w.row(r))) as f64).collect()
    }
}

impl WeightQuantizer for MinMax {
    fn name(&self) -> &str {
        "minmax"
    }
    fn quantize(&self, w: &Matrix, _x: Option<&Matrix>) -> Result<QuantizedWeights, QuantError> {
        let step = self.steps(w);
        Ok(QuantizedWeights { rows: w.rows, cols: w.cols, q: round_rows(w, &step), step })
    }
}

/// Per-row clip ratio from a grid in [low, 1], minimizing the squared weight error.
#[derive(Clone, Copy, Debug)]
pub struct MseClip {
    pub grid: usize,
    pub low: f64,
}

impl Default for MseClip {
    fn default() -> Self {
        MseClip { grid: 40, low: 0.5 }
    }
}

impl StepRule for MseClip {
    fn steps(&self, w: &Matrix) -> Vec<f64> {
        (0..w.rows)
            .map(|r| {
                let row = w.row(r);
                let amax = absmax(row);
                let mut best = (f64::INFINITY, weight_step(amax) as f64);
                for i in 0..self.grid {
                    let ratio = self.low + (1.0 - self.low) * i as f64 / (self.grid - 1).max(1) as f64;
                    let s = weight_step((amax as f64 * ratio) as f32) as f64;
                    let err: f64 = row
                        .iter()
                        .map(|&v| {
                            let q = (v as f64 / s).round_ties_even().clamp(-QMAX, QMAX);
                            (q * s - v as f64).powi(2)
                        })
                        .sum();
                    if err < best.0 {
                        best = (err, s);
                    }
                }
                best.1
            })
            .collect()
    }
}

impl WeightQuantizer for MseClip {
    fn name(&self) -> &str {
        "mse"
    }
    fn quantize(&self, w: &Matrix, _x: Option<&Matrix>) -> Result<QuantizedWeights, QuantError> {
        let step = self.steps(w);
        Ok(QuantizedWeights { rows: w.rows, cols: w.cols, q: round_rows(w, &step), step })
    }
}

/// GPTQ (Frantar et al., 2022) on a fixed per-row grid from `base`, with optional activation
/// ordering and relative damping.
pub struct Gptq<R: StepRule> {
    pub base: R,
    pub damp: f64,
    pub act_order: bool,
    pub block: usize,
}

impl<R: StepRule> Gptq<R> {
    pub fn new(base: R) -> Self {
        Gptq { base, damp: 0.01, act_order: true, block: 128 }
    }
}

impl<R: StepRule> WeightQuantizer for Gptq<R> {
    fn name(&self) -> &str {
        "gptq"
    }

    fn quantize(&self, w: &Matrix, x: Option<&Matrix>) -> Result<QuantizedWeights, QuantError> {
        use faer::Mat;
        use faer::linalg::solvers::DenseSolveCore;
        let x = x.ok_or(QuantError::NeedsCalibration("GPTQ"))?;
        if x.cols != w.cols {
            return Err(QuantError::Shape { got: x.cols, want: w.cols });
        }
        if x.data.iter().any(|v| !v.is_finite()) {
            return Err(QuantError::Invalid("GPTQ calibration inputs hold NaN or infinity".into()));
        }
        let (n, k) = (w.rows, w.cols);
        let step = self.base.steps(w);
        // Hessian of the layer's squared output error: H = X^T X / s
        let xm = Mat::<f64>::from_fn(x.rows, k, |i, j| x.data[i * k + j] as f64);
        let mut h: Mat<f64> = xm.transpose() * &xm;
        let inv_s = 1.0 / x.rows.max(1) as f64;
        let mut wm = Mat::<f64>::from_fn(n, k, |i, j| w.data[i * k + j] as f64);
        for j in 0..k {
            for i in 0..k {
                h[(i, j)] *= inv_s;
            }
        }
        for j in 0..k {
            if h[(j, j)] == 0.0 {
                h[(j, j)] = 1.0;
                for i in 0..n {
                    wm[(i, j)] = 0.0;
                }
            }
        }
        let mut perm: Vec<usize> = (0..k).collect();
        if self.act_order {
            perm.sort_by(|&a, &b| h[(b, b)].partial_cmp(&h[(a, a)]).unwrap_or(std::cmp::Ordering::Equal));
        }
        let mut hp = Mat::<f64>::from_fn(k, k, |i, j| h[(perm[i], perm[j])]);
        let mut wp = Mat::<f64>::from_fn(n, k, |i, j| wm[(i, perm[j])]);
        let mean_diag = (0..k).map(|i| hp[(i, i)]).sum::<f64>() / k as f64;
        for i in 0..k {
            hp[(i, i)] += self.damp * mean_diag;
        }
        // Upper Cholesky factor of H^-1.
        let llt = hp.llt(faer::Side::Lower).map_err(|e| QuantError::LinAlg(format!("{e:?}")))?;
        let hinv = llt.inverse();
        let l2 = hinv.llt(faer::Side::Lower).map_err(|e| QuantError::LinAlg(format!("{e:?}")))?;
        let lmat = l2.L().to_owned();
        let u = Mat::<f64>::from_fn(k, k, |i, j| if j >= i { lmat[(j, i)] } else { 0.0 });

        let mut qp = vec![0i8; n * k];
        let mut b0 = 0;
        while b0 < k {
            let b1 = (b0 + self.block).min(k);
            let mut err_block = Mat::<f64>::zeros(n, b1 - b0);
            for j in b0..b1 {
                let d = u[(j, j)];
                for r in 0..n {
                    let v = wp[(r, j)];
                    let q = (v / step[r]).round_ties_even().clamp(-QMAX, QMAX);
                    qp[r * k + j] = q as i8;
                    let e = (v - q * step[r]) / d;
                    err_block[(r, j - b0)] = e;
                    for jj in j + 1..b1 {
                        wp[(r, jj)] -= e * u[(j, jj)];
                    }
                }
            }
            if b1 < k {
                let ub = Mat::<f64>::from_fn(b1 - b0, k - b1, |i, j| u[(b0 + i, b1 + j)]);
                let upd: Mat<f64> = &err_block * &ub;
                for r in 0..n {
                    for j in 0..k - b1 {
                        wp[(r, b1 + j)] -= upd[(r, j)];
                    }
                }
            }
            b0 = b1;
        }
        let mut q = vec![0i8; n * k];
        for r in 0..n {
            for (pj, &j) in perm.iter().enumerate() {
                q[r * k + j] = qp[r * k + pj];
            }
        }
        Ok(QuantizedWeights { rows: n, cols: k, q, step })
    }
}

pub fn weight_quantizer(name: &str) -> Option<Box<dyn WeightQuantizer>> {
    Some(match name {
        "minmax" => Box::new(MinMax),
        "mse" => Box::new(MseClip::default()),
        "gptq" => Box::new(Gptq::new(MinMax)),
        "gptq-mse" => Box::new(Gptq::new(MseClip::default())),
        _ => return None,
    })
}

// ------------------------------------------------------------------------------- activations
pub trait ActivationCalibrator {
    fn observe(&mut self, batch: &[f32]);
    fn range(&self) -> Option<(f32, f32)>;
}

#[derive(Clone, Copy, Debug)]
pub struct MinMaxCalibrator {
    lo: f32,
    hi: f32,
}

impl Default for MinMaxCalibrator {
    fn default() -> Self {
        MinMaxCalibrator { lo: f32::INFINITY, hi: f32::NEG_INFINITY }
    }
}

impl ActivationCalibrator for MinMaxCalibrator {
    fn observe(&mut self, batch: &[f32]) {
        for &v in batch {
            self.lo = self.lo.min(v);
            self.hi = self.hi.max(v);
        }
    }
    fn range(&self) -> Option<(f32, f32)> {
        (self.hi >= self.lo).then_some((self.lo, self.hi))
    }
}

/// Clip the range to a percentile of all observed values (keeps them in memory).
#[derive(Clone, Debug)]
pub struct PercentileCalibrator {
    pub percentile: f64,
    seen: Vec<f32>,
}

impl PercentileCalibrator {
    pub fn new(percentile: f64) -> Self {
        PercentileCalibrator { percentile, seen: Vec::new() }
    }
}

impl ActivationCalibrator for PercentileCalibrator {
    fn observe(&mut self, batch: &[f32]) {
        self.seen.extend_from_slice(batch);
    }
    fn range(&self) -> Option<(f32, f32)> {
        if self.seen.is_empty() || !(0.0..=100.0).contains(&self.percentile) {
            return None;
        }
        // NaN and infinity have no percentile.
        let mut v: Vec<f32> = self.seen.iter().copied().filter(|v| v.is_finite()).collect();
        if v.is_empty() {
            return None;
        }
        v.sort_by(f32::total_cmp);
        let at = |p: f64| v[((p / 100.0) * (v.len() - 1) as f64).round() as usize];
        let (a, b) = (at(100.0 - self.percentile), at(self.percentile));
        Some((a.min(b), a.max(b)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 33) as f64 / (1u64 << 31) as f64 * 2.0 - 1.0) as f32
            })
            .collect()
    }

    fn out_err(w: &Matrix, qw: &QuantizedWeights, x: &Matrix) -> f64 {
        let mut e = 0.0;
        for s in 0..x.rows {
            for r in 0..w.rows {
                let mut a = 0.0f64;
                let mut b = 0.0f64;
                for c in 0..w.cols {
                    let xv = x.data[s * w.cols + c] as f64;
                    a += w.data[r * w.cols + c] as f64 * xv;
                    b += qw.q[r * w.cols + c] as f64 * qw.step[r] * xv;
                }
                e += (a - b).powi(2);
            }
        }
        e
    }

    #[test]
    fn minmax_hits_full_range() {
        let w = Matrix::new(4, 64, lcg(256, 1));
        let q = MinMax.quantize(&w, None).unwrap();
        for r in 0..4 {
            assert_eq!(q.q[r * 64..(r + 1) * 64].iter().map(|v| v.unsigned_abs()).max(), Some(127));
        }
    }

    #[test]
    fn gptq_not_worse_than_rtn() {
        // Correlated inputs make GPTQ's error feedback pay off.
        let (n, k, s) = (16, 64, 256);
        let w = Matrix::new(n, k, lcg(n * k, 7));
        let base = lcg(s * k, 9);
        let mut xd = vec![0f32; s * k];
        for i in 0..s {
            for j in 0..k {
                xd[i * k + j] = base[i * k + j] + 0.8 * base[i * k + (j + 1) % k];
            }
        }
        let x = Matrix::new(s, k, xd);
        // Coarse grid so the difference is visible.
        struct Coarse;
        impl StepRule for Coarse {
            fn steps(&self, w: &Matrix) -> Vec<f64> {
                MinMax.steps(w).iter().map(|s| s * 16.0).collect()
            }
        }
        let rtn_step = Coarse.steps(&w);
        let rtn = QuantizedWeights { rows: n, cols: k, q: round_rows(&w, &rtn_step), step: rtn_step };
        let g = Gptq::new(Coarse).quantize(&w, Some(&x)).unwrap();
        assert!(out_err(&w, &g, &x) < out_err(&w, &rtn, &x));
    }

    #[test]
    fn calibrators() {
        let mut c = MinMaxCalibrator::default();
        c.observe(&[-0.5, 2.0, 1.0]);
        assert_eq!(c.range(), Some((-0.5, 2.0)));
        let mut p = PercentileCalibrator::new(100.0);
        p.observe(&[3.0, -1.0, 0.0]);
        assert_eq!(p.range(), Some((-1.0, 3.0)));
    }

    #[test]
    fn percentile_outside_its_range_has_no_clip() {
        for p in [150.0, -50.0, f64::INFINITY, f64::NAN] {
            let mut cal = PercentileCalibrator::new(p);
            cal.observe(&[-1.0, 0.0, 1.0]);
            assert_eq!(cal.range(), None, "out-of-range percentile {p} must return None");
        }
        let mut cal = PercentileCalibrator::new(10.0);
        cal.observe(&[-1.0, 0.0, 1.0]);
        if let Some((lo, hi)) = cal.range() {
            assert!(lo <= hi, "percentile 10.0 produced inverted range ({lo}, {hi})");
        }
    }

    #[test]
    fn nan_does_not_reach_ranges_or_gptq() {
        let mut cal5 = PercentileCalibrator::new(100.0);
        cal5.observe(&[1.0, 10.0, f32::NAN, -10.0, 2.0]);
        if let Some((lo, hi)) = cal5.range()
            && lo.is_finite()
            && hi.is_finite()
        {
            assert!(lo <= -10.0 && hi >= 10.0, "NaN corrupted percentile range to ({lo}, {hi})");
        }

        let pat = [10.0f32, f32::NAN, 1.0, 2.0, 5.0, 6.0, 7.0, 8.0];
        let xs32: Vec<f32> = pat.iter().copied().cycle().take(32).collect();
        let mut cal32 = PercentileCalibrator::new(100.0);
        cal32.observe(&xs32);
        if let Some((lo, hi)) = cal32.range()
            && lo.is_finite()
            && hi.is_finite()
        {
            assert!(lo <= 1.0 && hi >= 10.0, "NaN corrupted 32-element percentile range to ({lo}, {hi})");
        }

        let w32 = Matrix::new(1, 32, vec![1.0; 32]);
        let x32 = Matrix::new(1, 32, xs32);
        let res32 = Gptq::new(MinMax).quantize(&w32, Some(&x32));
        assert!(
            matches!(res32, Err(QuantError::LinAlg(_) | QuantError::Invalid(_) | QuantError::Range(_))),
            "expected error on NaN calibration input in GPTQ (k=32), got {res32:?}"
        );

        let pat_mixed = [10.0f32, 1.0, f32::NAN, 9.0, 2.0, 8.0, 3.0, 7.0];
        let xs64: Vec<f32> = pat_mixed.iter().copied().cycle().take(64).collect();
        let w64 = Matrix::new(1, 64, vec![1.0; 64]);
        let x64 = Matrix::new(1, 64, xs64);
        let res64 = Gptq::new(MinMax).quantize(&w64, Some(&x64));
        assert!(
            matches!(res64, Err(QuantError::LinAlg(_) | QuantError::Invalid(_) | QuantError::Range(_))),
            "expected error on NaN calibration input in GPTQ (k=64), got {res64:?}"
        );
    }
}
