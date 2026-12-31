// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Per-channel INT8, INT4, and INT2 weight quantization (MinMax, MSE clip, SmoothQuant, GPTQ).

use crate::math::PortableMath;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum WeightQuantMethod {
    MinMax,
    MseClip,
    SmoothQuant {
        alpha: f32,
    },
    Gptq {
        damp_percent: f32,
        actorder: bool,
        block_size: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ActQuantMethod {
    MinMax,
    Percentile(f32),
    Mse,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct QuantConfig {
    pub weight_method: WeightQuantMethod,
    /// `8` for INT8, `4` for INT4, or `2` for INT2 (`W2xA8`).
    pub bits: u8,
    pub act_method: ActQuantMethod,
    pub bias_correction: bool,
}

impl Default for QuantConfig {
    fn default() -> Self {
        Self {
            weight_method: WeightQuantMethod::MseClip,
            bits: 8,
            act_method: ActQuantMethod::Percentile(99.99),
            bias_correction: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct QuantizedWeight {
    pub qdata: Vec<i8>,
    pub scales: Vec<f32>,
    pub bits: u8,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct W4GptqOptions {
    /// Permit the W4 code `-8` (codes on `[-8, 7]`).
    pub full_range: bool,
    /// Use a dense Hessian up to input width 6,144 for W4.
    pub wide_hessian: bool,
}

/// Default strength `lambda` of the Hessian prior that GPTQ adds with `--imatrix`
/// ([`GptqImportance::lambda`]).
pub const IMATRIX_GPTQ_LAMBDA: f64 = 1.0;

/// Importance-matrix input (`--imatrix`) for [`quantize_gptq_from_activations`].
#[derive(Debug, Clone, Copy)]
pub struct GptqImportance<'a> {
    /// Per-column importance (mean square input) in the basis of the weights, rotated and
    /// SmoothQuant-folded as they are, for the clip search. `None` keeps `diag(H)` there.
    pub importance: Option<&'a [f64]>,
    /// Blend weight `W` in `[0, 1]` of the importance against the calibration diagonal.
    pub weight: f64,
    /// Strength `lambda` of the Hessian prior: the prior is scaled so that its diagonal averages
    /// `lambda * mean(diag(H))`, then added to `H` before damping.
    pub lambda: f64,
    /// The Hessian prior, in the basis of the weights. `None` adds no prior.
    pub prior: Option<&'a crate::imatrix::HessianPrior>,
}

#[inline]
pub fn qmax_for_bits(bits: u8) -> f32 {
    match bits {
        2 => 1.0,
        4 => 7.0,
        6 => 29.0,
        _ => 127.0,
    }
}

/// Default signed integer quantization bounds `(qmin, qmax)` for PCIe NPU card `bits` (`2`, `4`, `6`,
/// or `8`).
///
/// Native `W2xA8` (`regs[6] = 0x8000`) unpacks 2-bit two's complement values `{-2, -1, 0, +1}`,
/// so `bits == 2` uses asymmetric bounds `(-2.0, 1.0)` for 4 distinct levels instead of 3.
/// `bits == 6` is the W6 plane code range `[-34, 29]` (64 levels, `c = 4h + l` with a W4 plane
/// `h` and a W2 plane `l`, see [`crate::split_w6_code`]); its scale bases use `qmax = 29`.
#[inline]
pub fn qbounds_for_bits(bits: u8) -> (f32, f32) {
    match bits {
        2 => (-2.0, 1.0),
        4 => (-7.0, 7.0),
        6 => (-34.0, 29.0),
        _ => (-127.0, 127.0),
    }
}

fn qbounds_with_full_w4_range(bits: u8, w4_full_range: bool) -> (f32, f32) {
    if bits == 4 && w4_full_range {
        (-8.0, 7.0)
    } else {
        qbounds_for_bits(bits)
    }
}

#[inline]
fn quantize_scalar_bounds(val: f32, inv_scale: f32, qmin: f32, qmax: f32) -> i8 {
    (val * inv_scale).round().clamp(qmin, qmax) as i8
}

#[inline]
fn base_scale_for_row(row: &[f32], qmin: f32, qmax: f32) -> f32 {
    let mut pos_max = 0.0f32;
    let mut neg_max = 0.0f32;
    for &v in row {
        if v > pos_max {
            pos_max = v;
        } else if -v > neg_max {
            neg_max = -v;
        }
    }
    let s_pos = pos_max / qmax.max(1.0);
    let s_neg = neg_max / (-qmin).max(1.0);
    s_pos.max(s_neg)
}

/// Per-channel min-max quantization over `[OC, K]` (supports 2, 4, 6, and 8 bits).
pub fn quantize_per_channel_minmax(
    weights: &[f32],
    oc: usize,
    k: usize,
    bits: u8,
) -> QuantizedWeight {
    let (qmin, qmax) = qbounds_for_bits(bits);
    let results: Vec<(f32, Vec<i8>)> = (0..oc)
        .into_par_iter()
        .map(|c| {
            let row = &weights[c * k..(c + 1) * k];
            let scale = if bits <= 2 {
                base_scale_for_row(row, qmin, qmax).max(1e-8)
            } else {
                let amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                (amax / qmax).max(1e-8)
            };
            let inv = 1.0 / scale;
            let qrow: Vec<i8> = row
                .iter()
                .map(|&v| quantize_scalar_bounds(v, inv, qmin, qmax))
                .collect();
            (scale, qrow)
        })
        .collect();

    let mut scales = Vec::with_capacity(oc);
    let mut qdata = Vec::with_capacity(oc * k);
    for (s, qrow) in results {
        scales.push(s);
        qdata.extend_from_slice(&qrow);
    }
    QuantizedWeight {
        qdata,
        scales,
        bits,
    }
}

/// Per-channel MSE clip search (`clip_ratio in [0.55..=1.00]` for W4/W8, `[0.30..=1.00]` for W2,
/// optional per-column activation energy weights `col_weights[k]`).
pub fn quantize_per_channel_weighted_mse(
    weights: &[f32],
    oc: usize,
    k: usize,
    col_weights: Option<&[f64]>,
    bits: u8,
) -> QuantizedWeight {
    quantize_per_channel_weighted_mse_with_w4_range(weights, oc, k, col_weights, bits, false)
}

fn quantize_per_channel_weighted_mse_with_w4_range(
    weights: &[f32],
    oc: usize,
    k: usize,
    col_weights: Option<&[f64]>,
    bits: u8,
    w4_full_range: bool,
) -> QuantizedWeight {
    let (qmin, qmax) = qbounds_with_full_w4_range(bits, w4_full_range);
    let signed_extrema = bits <= 2 || (bits == 4 && w4_full_range);
    let cw = col_weights.filter(|w| w.len() == k);
    let (r_lo, r_span, steps) = if bits <= 2 {
        (0.30f32, 0.70f32, 28usize)
    } else {
        (0.55f32, 0.45f32, 18usize)
    };
    let results: Vec<(f32, Vec<i8>)> = (0..oc)
        .into_par_iter()
        .map(|c| {
            let row = &weights[c * k..(c + 1) * k];
            let (base_num, base_s) = if signed_extrema {
                let s = base_scale_for_row(row, qmin, qmax);
                if s <= 1e-8 {
                    return (1e-8, vec![0i8; k]);
                }
                (s, s)
            } else {
                // Keep exact `(amax * ratio / qmax)` f32 rounding order for symmetric INT4/INT8.
                let amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                if amax <= 1e-8 {
                    return (1e-8, vec![0i8; k]);
                }
                (amax, amax / qmax)
            };
            let mut best_scale = base_s;
            let mut best_err = f64::INFINITY;
            for step in 0..=steps {
                let ratio = r_lo + r_span * (step as f32 / steps as f32);
                let scale = if signed_extrema {
                    (base_num * ratio).max(1e-8)
                } else {
                    (base_num * ratio / qmax).max(1e-8)
                };
                let inv = 1.0 / scale;
                let mut err = 0.0f64;
                if let Some(wcol) = cw {
                    for (&v, &w) in row.iter().zip(wcol.iter()) {
                        let q = (v * inv).round().clamp(qmin, qmax);
                        let diff = f64::from(v - q * scale);
                        err += w * diff * diff;
                    }
                } else {
                    for &v in row {
                        let q = (v * inv).round().clamp(qmin, qmax);
                        let diff = f64::from(v - q * scale);
                        err += diff * diff;
                    }
                }
                if err < best_err {
                    best_err = err;
                    best_scale = scale;
                }
            }
            let inv = 1.0 / best_scale;
            let qrow: Vec<i8> = row
                .iter()
                .map(|&v| quantize_scalar_bounds(v, inv, qmin, qmax))
                .collect();
            (best_scale, qrow)
        })
        .collect();

    let mut scales = Vec::with_capacity(oc);
    let mut qdata = Vec::with_capacity(oc * k);
    for (s, qrow) in results {
        scales.push(s);
        qdata.extend_from_slice(&qrow);
    }
    QuantizedWeight {
        qdata,
        scales,
        bits,
    }
}

/// Per-channel MSE clip search (`clip_ratio in [0.55..=1.00]` for W4/W8, `[0.30..=1.00]` for W2).
pub fn quantize_per_channel_mse(weights: &[f32], oc: usize, k: usize, bits: u8) -> QuantizedWeight {
    quantize_per_channel_weighted_mse(weights, oc, k, None, bits)
}

/// Compute SmoothQuant per-input-channel migration scales `s_j = act_max[j]^alpha / w_max[j]^(1-alpha)`.
pub fn compute_smoothquant_scales(
    act_absmax: &[f32],
    weights: &[f32],
    oc: usize,
    ic: usize,
    alpha: f32,
) -> Vec<f32> {
    let mut s = vec![1.0f32; ic];
    for j in 0..ic {
        let mut wmax = 1e-6f32;
        for c in 0..oc {
            wmax = wmax.max(weights[c * ic + j].abs());
        }
        let amax = act_absmax.get(j).copied().unwrap_or(1.0).max(1e-6);
        let val = amax.p_powf(alpha) / wmax.p_powf(1.0 - alpha);
        s[j] = val.clamp(1e-3, 1e3);
    }
    s
}

/// Apply SmoothQuant scales to weight matrix `W[OC, IC]` (`W'[:, j] = W[:, j] * s[j]`).
pub fn apply_smoothquant_to_weights(weights: &[f32], oc: usize, ic: usize, s: &[f32]) -> Vec<f32> {
    let mut out = weights.to_vec();
    for c in 0..oc {
        for j in 0..ic {
            out[c * ic + j] *= s[j];
        }
    }
    out
}

/// Compute Cholesky factor `L` (lower triangular, `H = L L^T`) in-place; returns `false` if not SPD.
///
/// Uses column-major right-looking panel updates so large matrices (`n >= 512`) parallelize
/// cleanly across trailing rows with Rayon while staying exact in `f64`.
fn cholesky_lower(n: usize, a: &mut [f64]) -> bool {
    if n < 256 {
        for i in 0..n {
            for j in 0..=i {
                let mut sum = a[i * n + j];
                for k in 0..j {
                    sum -= a[i * n + k] * a[j * n + k];
                }
                if i == j {
                    if sum <= 1e-12 || !sum.is_finite() {
                        return false;
                    }
                    a[i * n + j] = sum.sqrt();
                } else {
                    a[i * n + j] = sum / a[j * n + j];
                }
            }
            for j in (i + 1)..n {
                a[i * n + j] = 0.0;
            }
        }
        return true;
    }

    // Right-looking Cholesky for large n (e.g., Full-Hessian K=2048):
    // Step j computes pivot L[j,j], scales column j below diagonal, then rank-1 updates
    // the lower triangle a[i, k] -= L[i, j] * L[k, j] for i > j, k in (j+1)..=i in parallel.
    for j in 0..n {
        let diag = a[j * n + j];
        if diag <= 1e-12 || !diag.is_finite() {
            return false;
        }
        let ljj = diag.sqrt();
        a[j * n + j] = ljj;
        let inv_ljj = 1.0 / ljj;
        for c in (j + 1)..n {
            a[j * n + c] = 0.0;
        }
        if j + 1 >= n {
            break;
        }
        let mut col_j = vec![0.0f64; n - (j + 1)];
        for i in (j + 1)..n {
            let v = a[i * n + j] * inv_ljj;
            a[i * n + j] = v;
            col_j[i - (j + 1)] = v;
        }
        let tail = &mut a[(j + 1) * n..];
        tail.par_chunks_mut(n).enumerate().for_each(|(off, row)| {
            let lij = col_j[off];
            if lij == 0.0 {
                return;
            }
            let end = j + 1 + off;
            for k in (j + 1)..=end {
                row[k] -= lij * col_j[k - (j + 1)];
            }
        });
    }
    true
}

/// Invert lower-triangular matrix `L` into `L_inv`, then compute upper-triangular Cholesky of `H^-1`.
fn cholesky_inv_upper(n: usize, h: &[f64], damp_percent: f32) -> Option<Vec<f64>> {
    let diag_mean = (0..n).map(|i| h[i * n + i].abs()).sum::<f64>() / (n.max(1) as f64);
    let base_damp = (f64::from(damp_percent) * diag_mean).max(1e-6);

    let mut l = vec![0.0f64; n * n];
    let mut ok = false;
    for retry in 0..5 {
        let damp = base_damp * 10f64.powi(retry);
        l.copy_from_slice(h);
        for i in 0..n {
            l[i * n + i] += damp;
        }
        if cholesky_lower(n, &mut l) {
            ok = true;
            break;
        }
    }
    if !ok {
        return None;
    }

    // Invert lower-triangular L -> Linv (parallel across columns when n >= 256)
    let mut linv = vec![0.0f64; n * n];
    if n < 256 {
        for i in 0..n {
            linv[i * n + i] = 1.0 / l[i * n + i];
            for j in 0..i {
                let mut s = 0.0f64;
                for k in j..i {
                    s += l[i * n + k] * linv[k * n + j];
                }
                linv[i * n + j] = -s / l[i * n + i];
            }
        }
    } else {
        // Store Linv^T row-major so each column j of Linv is a contiguous row solved independently
        let mut linv_t = vec![0.0f64; n * n];
        linv_t.par_chunks_mut(n).enumerate().for_each(|(j, col_j)| {
            col_j[j] = 1.0 / l[j * n + j];
            for i in (j + 1)..n {
                let l_row = &l[i * n..];
                let mut s = 0.0f64;
                for k in j..i {
                    s += l_row[k] * col_j[k];
                }
                col_j[i] = -s / l_row[i];
            }
        });
        // H_inv = Linv^T * Linv -> H_inv[i, j] = sum_{k >= max(i,j)} linv_t[i, k] * linv_t[j, k]
        let mut hinv = vec![0.0f64; n * n];
        hinv.par_chunks_mut(n).enumerate().for_each(|(i, out_row)| {
            let row_i = &linv_t[i * n..];
            for j in 0..=i {
                let row_j = &linv_t[j * n..];
                let mut s = 0.0f64;
                for k in i..n {
                    s += row_i[k] * row_j[k];
                }
                out_row[j] = s;
            }
        });
        for i in 0..n {
            for j in 0..i {
                hinv[j * n + i] = hinv[i * n + j];
            }
        }
        let mut u_lower = hinv;
        if !cholesky_lower(n, &mut u_lower) {
            return None;
        }
        let mut u = vec![0.0f64; n * n];
        for i in 0..n {
            for j in i..n {
                u[i * n + j] = u_lower[j * n + i];
            }
        }
        return Some(u);
    }

    // H_inv = Linv^T * Linv
    let mut hinv = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = 0.0f64;
            for k in i..n {
                s += linv[k * n + i] * linv[k * n + j];
            }
            hinv[i * n + j] = s;
            hinv[j * n + i] = s;
        }
    }

    // Cholesky of H_inv -> U = chol(H_inv)^T (upper triangular)
    let mut u_lower = hinv;
    if !cholesky_lower(n, &mut u_lower) {
        return None;
    }
    let mut u = vec![0.0f64; n * n];
    for i in 0..n {
        for j in i..n {
            u[i * n + j] = u_lower[j * n + i];
        }
    }
    Some(u)
}

/// GPTQ post-training quantization of weight matrix `W[OC, K]` given Hessian `H[K, K] = X^T X`.
///
/// Implements Frantar et al. (2022) with Cholesky inverse Hessian, damping, optional activation
/// ordering (`actorder`), and blockwise lazy error propagation.
#[allow(clippy::too_many_arguments)]
pub fn quantize_gptq(
    weights: &[f32],
    oc: usize,
    k: usize,
    hessian: &[f64],
    bits: u8,
    damp_percent: f32,
    actorder: bool,
    block_size: usize,
) -> QuantizedWeight {
    if k == 0 || hessian.len() != k * k || k > 1536 {
        return quantize_per_channel_mse(weights, oc, k, bits);
    }

    let (qmin_f, qmax_f) = qbounds_for_bits(bits);
    let (qmin, qmax) = (f64::from(qmin_f), f64::from(qmax_f));
    let diag: Vec<f64> = (0..k).map(|i| hessian[i * k + i].max(1e-12)).collect();
    // Initial per-channel scales from activation-weighted MSE clip
    let init = quantize_per_channel_weighted_mse(weights, oc, k, Some(&diag), bits);
    let scales: Vec<f64> = init.scales.iter().map(|&s| f64::from(s)).collect();

    // Optional activation ordering by descending diag(H)
    let mut perm: Vec<usize> = (0..k).collect();
    if actorder {
        perm.sort_by(|&a, &b| {
            hessian[b * k + b]
                .partial_cmp(&hessian[a * k + a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    let mut h_perm = vec![0.0f64; k * k];
    for i in 0..k {
        let pi = perm[i];
        for j in 0..k {
            let pj = perm[j];
            h_perm[i * k + j] = hessian[pi * k + pj];
        }
    }

    let Some(hinv_u) = cholesky_inv_upper(k, &h_perm, damp_percent) else {
        return init;
    };

    // Permute W into f64 working copy
    let mut w_work = vec![0.0f64; oc * k];
    for c in 0..oc {
        for j in 0..k {
            w_work[c * k + j] = f64::from(weights[c * k + perm[j]]);
        }
    }
    let mut q_perm = vec![0i8; oc * k];

    let blk = block_size.clamp(16, 128);
    let mut i1 = 0usize;
    while i1 < k {
        let i2 = (i1 + blk).min(k);
        let count = i2 - i1;
        let mut err = vec![0.0f64; oc * count];

        for i in i1..i2 {
            let local = i - i1;
            let d = hinv_u[i * k + i].max(1e-12);
            for c in 0..oc {
                let s = scales[c].max(1e-12);
                let w = w_work[c * k + i];
                let q = (w / s).round().clamp(qmin, qmax);
                q_perm[c * k + i] = q as i8;
                let e = (w - q * s) / d;
                err[c * count + local] = e;
                // Intra-block update
                for j in (i + 1)..i2 {
                    w_work[c * k + j] -= e * hinv_u[i * k + j];
                }
            }
        }

        // Lazy inter-block rank-B update
        if i2 < k {
            w_work.par_chunks_mut(k).enumerate().for_each(|(c, w_row)| {
                let e_row = &err[c * count..(c + 1) * count];
                for j in i2..k {
                    let mut delta = 0.0f64;
                    for local in 0..count {
                        delta += e_row[local] * hinv_u[(i1 + local) * k + j];
                    }
                    w_row[j] -= delta;
                }
            });
        }
        i1 = i2;
    }

    // Un-permute columns back to original order
    let mut qdata = vec![0i8; oc * k];
    for c in 0..oc {
        for j in 0..k {
            qdata[c * k + perm[j]] = q_perm[c * k + j];
        }
    }

    QuantizedWeight {
        qdata,
        scales: init.scales,
        bits,
    }
}

/// Scalable activation-aware Hessian GPTQ over arbitrary input dimension `K`.
///
/// - Uses the full Hessian for `K <= 2048`, so each
///   column's quantization error can propagate across all remaining columns.
/// - For wider inputs, partitions globally ordered columns into Cholesky blocks of width
///   `block_size.clamp(128, 512)`.
/// - For `bits <= 4`, applies an exact activation-space closed-form per-channel scale refit
///   `s* = (X w) . (X q) / ||X q||^2` (monotonic safeguard) to remove W4/W2 clipping shrinkage.
#[allow(clippy::too_many_arguments)]
pub fn quantize_gptq_from_activations(
    weights: &[f32],
    oc: usize,
    k: usize,
    activations: &[Vec<f32>],
    bits: u8,
    damp_percent: f32,
    actorder: bool,
    block_size: usize,
) -> QuantizedWeight {
    quantize_gptq_from_activations_with_options(
        weights,
        oc,
        k,
        activations,
        bits,
        damp_percent,
        actorder,
        block_size,
        W4GptqOptions::default(),
        None,
    )
}

/// Activation-aware GPTQ with overrides for W4 projections.
#[allow(clippy::too_many_arguments)]
pub fn quantize_gptq_from_activations_with_w4_options(
    weights: &[f32],
    oc: usize,
    k: usize,
    activations: &[Vec<f32>],
    bits: u8,
    damp_percent: f32,
    actorder: bool,
    block_size: usize,
    w4: W4GptqOptions,
) -> QuantizedWeight {
    quantize_gptq_from_activations_with_options(
        weights,
        oc,
        k,
        activations,
        bits,
        damp_percent,
        actorder,
        block_size,
        w4,
        None,
    )
}

/// [`quantize_gptq_from_activations`] with an optional importance matrix (`--imatrix`). With
/// `importance.importance`, the clip search uses the blend [`crate::imatrix::blend_importance`]
/// of `diag(H)` and the importance. With `importance.prior` and `lambda > 0`, the Hessian gets
/// `c * prior` before damping, with `c` chosen so the diagonal of `c * prior` averages
/// `lambda * mean(diag(H))`; activation order follows the diagonal of that Hessian. Without
/// `importance` the float operations are those of [`quantize_gptq_from_activations`].
#[allow(clippy::too_many_arguments)]
pub fn quantize_gptq_from_activations_with_importance(
    weights: &[f32],
    oc: usize,
    k: usize,
    activations: &[Vec<f32>],
    bits: u8,
    damp_percent: f32,
    actorder: bool,
    block_size: usize,
    importance: Option<GptqImportance<'_>>,
) -> QuantizedWeight {
    quantize_gptq_from_activations_with_options(
        weights,
        oc,
        k,
        activations,
        bits,
        damp_percent,
        actorder,
        block_size,
        W4GptqOptions::default(),
        importance,
    )
}

/// Add `scale * prior` to the `k x k` Hessian `h` whose row and column `i` is input column
/// `perm[i]`. Only pairs that share a rotation block are visited.
fn add_prior_permuted(
    h: &mut [f64],
    perm: &[usize],
    prior: &crate::imatrix::HessianPrior,
    scale: f64,
) {
    let k = perm.len();
    let mut inv = vec![0usize; k];
    for (i, &c) in perm.iter().enumerate() {
        inv[c] = i;
    }
    h.par_chunks_mut(k).enumerate().for_each(|(i, row)| {
        let a = perm[i];
        for b in prior.block_of(a) {
            row[inv[b]] += scale * prior.get(a, b);
        }
    });
}

/// GPTQ with the W4 overrides and an optional importance matrix; the other entry points call it.
/// With an importance prior, the wide W4 path adds it to the Hessian before the factorization, on
/// the faer path as on the dense fallback.
#[allow(clippy::too_many_arguments)]
pub fn quantize_gptq_from_activations_with_options(
    weights: &[f32],
    oc: usize,
    k: usize,
    activations: &[Vec<f32>],
    bits: u8,
    damp_percent: f32,
    actorder: bool,
    block_size: usize,
    w4: W4GptqOptions,
    importance: Option<GptqImportance<'_>>,
) -> QuantizedWeight {
    if k == 0 || oc == 0 || activations.is_empty() || activations.iter().any(|x| x.len() != k) {
        return quantize_per_channel_weighted_mse_with_w4_range(
            weights,
            oc,
            k,
            None,
            bits,
            w4.full_range,
        );
    }

    let (qmin_f, qmax_f) = qbounds_with_full_w4_range(bits, w4.full_range);
    let (qmin, qmax) = (f64::from(qmin_f), f64::from(qmax_f));
    let n_act = activations.len();
    let inv_n = 1.0 / (n_act as f64);

    // 1. Compute per-column activation energy diag(H) = (1/N) * sum_t x_{t,j}^2
    let mut diag = vec![0.0f64; k];
    for x in activations {
        for (d, &xv) in diag.iter_mut().zip(x.iter()) {
            let v = f64::from(xv);
            *d += v * v * inv_n;
        }
    }
    let diag_mean = (diag.iter().sum::<f64>() / (k as f64)).max(1e-12);
    let floor = diag_mean * 1e-4;
    let mut col_w: Vec<f64> = diag.iter().map(|&d| d.max(floor)).collect();
    // The prior with its scale, and its scaled diagonal.
    let mut h_prior: Option<(&crate::imatrix::HessianPrior, f64)> = None;
    let mut prior_diag: Option<Vec<f64>> = None;
    if let Some(imx) = importance {
        if let Some(blended) = imx
            .importance
            .and_then(|imp| crate::imatrix::blend_importance(Some(&col_w), imp, imx.weight))
        {
            col_w = blended;
        }
        if let Some(p) = imx.prior.filter(|p| p.len() == k)
            && imx.lambda > 0.0
        {
            let pd = p.diag();
            let p_mean = pd.iter().sum::<f64>() / (k as f64);
            if p_mean.is_finite() && p_mean > 0.0 {
                let scale = imx.lambda * diag_mean / p_mean;
                prior_diag = Some(pd.iter().map(|&d| d * scale).collect());
                h_prior = Some((p, scale));
            }
        }
    }

    // 2. Activation-weighted per-channel MSE scale search (cuts outlier KL before OBS updates)
    let init = quantize_per_channel_weighted_mse_with_w4_range(
        weights,
        oc,
        k,
        Some(&col_w),
        bits,
        w4.full_range,
    );
    let mut out_scales = init.scales;
    let scales: Vec<f64> = out_scales.iter().map(|&s| f64::from(s)).collect();

    // 3. Global activation ordering so top-energy channels share OBS Cholesky blocks
    let mut perm: Vec<usize> = (0..k).collect();
    if actorder {
        let order: std::borrow::Cow<'_, [f64]> = match &prior_diag {
            Some(p) => diag.iter().zip(p).map(|(&d, &q)| d + q).collect(),
            None => std::borrow::Cow::Borrowed(&diag),
        };
        perm.sort_by(|&a, &b| {
            order[b]
                .partial_cmp(&order[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    // Build contiguous transposed activation matrix X_t[j][t] in permuted column order for
    // cache-friendly SIMD Gram matrix construction H = (1/N) X^T X.
    let mut x_perm_t = vec![0.0f64; k * n_act];
    x_perm_t
        .par_chunks_mut(n_act)
        .enumerate()
        .for_each(|(pi, col_dst)| {
            let orig_col = perm[pi];
            for (t, x) in activations.iter().enumerate() {
                col_dst[t] = f64::from(x[orig_col]);
            }
        });

    let mut qdata = vec![0i8; oc * k];

    // Cover wide W4 down projections such as Qwen3-1.7B while bounding each dense matrix to 288 MiB.
    let w4_wide = bits == 4 && w4.wide_hessian && k <= 6144;
    let w4_factor = if w4_wide {
        let prior = h_prior.map(|(p, scale)| (p, scale, perm.as_slice()));
        crate::w4_hessian::inverse_cholesky(&x_perm_t, k, n_act, damp_percent, prior)
    } else {
        None
    };
    if k <= 2048 || w4_factor.is_some() || (w4_wide && h_prior.is_some()) {
        let factor = w4_factor.or_else(|| {
            let mut h_full = vec![0.0f64; k * k];
            h_full.par_chunks_mut(k).enumerate().for_each(|(i, h_row)| {
                let xi = &x_perm_t[i * n_act..(i + 1) * n_act];
                for j in i..k {
                    let xj = &x_perm_t[j * n_act..(j + 1) * n_act];
                    let mut s = 0.0f64;
                    for t in 0..n_act {
                        s += xi[t] * xj[t];
                    }
                    h_row[j] = s * inv_n;
                }
            });
            for i in 0..k {
                for j in 0..i {
                    h_full[i * k + j] = h_full[j * k + i];
                }
            }
            if let Some((p, scale)) = h_prior {
                add_prior_permuted(&mut h_full, &perm, p, scale);
            }
            cholesky_inv_upper(k, &h_full, damp_percent)
        });
        if let Some(hinv_u) = factor {
            qdata.par_chunks_mut(k).enumerate().for_each(|(c, q_row)| {
                let w_row = &weights[c * k..(c + 1) * k];
                let s = scales[c].max(1e-12);
                let inv_s = 1.0 / s;
                let mut w_work = Vec::with_capacity(k);
                for &col in &perm {
                    w_work.push(f64::from(w_row[col]));
                }
                for i in 0..k {
                    let w = w_work[i];
                    let q = (w * inv_s).round().clamp(qmin, qmax);
                    q_row[perm[i]] = q as i8;
                    let d = hinv_u[i * k + i].max(1e-12);
                    let e = (w - q * s) / d;
                    if e != 0.0 {
                        let u_row = &hinv_u[i * k..(i + 1) * k];
                        for j in (i + 1)..k {
                            w_work[j] -= e * u_row[j];
                        }
                    }
                }
            });
        } else {
            qdata.copy_from_slice(&init.qdata);
        }
    } else {
        // Chunked block-diagonal Hessian for widths beyond the dense limit or a failed factorization.
        let chunk_cols = block_size.clamp(128, 512);
        let n_chunks = k.div_ceil(chunk_cols);
        let chunk_hinv: Vec<(usize, usize, Option<Vec<f64>>)> = (0..n_chunks)
            .into_par_iter()
            .map(|ci| {
                let c0 = ci * chunk_cols;
                let c1 = (c0 + chunk_cols).min(k);
                let m = c1 - c0;
                let mut h_blk = vec![0.0f64; m * m];
                for i in 0..m {
                    let xi = &x_perm_t[(c0 + i) * n_act..(c0 + i + 1) * n_act];
                    for j in i..m {
                        let xj = &x_perm_t[(c0 + j) * n_act..(c0 + j + 1) * n_act];
                        let mut s = 0.0f64;
                        for t in 0..n_act {
                            s += xi[t] * xj[t];
                        }
                        let v = s * inv_n;
                        h_blk[i * m + j] = v;
                        h_blk[j * m + i] = v;
                    }
                }
                if let Some((p, scale)) = h_prior {
                    let cols = &perm[c0..c1];
                    for (i, &ci) in cols.iter().enumerate() {
                        for (j, &cj) in cols.iter().enumerate() {
                            h_blk[i * m + j] += scale * p.get(ci, cj);
                        }
                    }
                }
                let u = cholesky_inv_upper(m, &h_blk, damp_percent);
                (c0, c1, u)
            })
            .collect();

        qdata.par_chunks_mut(k).enumerate().for_each(|(c, q_row)| {
            let w_row = &weights[c * k..(c + 1) * k];
            let s = scales[c].max(1e-12);
            let inv_s = 1.0 / s;
            let mut w_blk = Vec::with_capacity(chunk_cols);

            for (c0, c1, hinv_opt) in &chunk_hinv {
                let m = c1 - c0;
                let cols = &perm[*c0..*c1];
                if let Some(hinv_u) = hinv_opt {
                    w_blk.clear();
                    for &col in cols {
                        w_blk.push(f64::from(w_row[col]));
                    }
                    for i in 0..m {
                        let w = w_blk[i];
                        let q = (w * inv_s).round().clamp(qmin, qmax);
                        q_row[cols[i]] = q as i8;
                        let d = hinv_u[i * m + i].max(1e-12);
                        let e = (w - q * s) / d;
                        if e != 0.0 {
                            let u_row = &hinv_u[i * m..(i + 1) * m];
                            for j in (i + 1)..m {
                                w_blk[j] -= e * u_row[j];
                            }
                        }
                    }
                } else {
                    for &col in cols {
                        let q = (f64::from(w_row[col]) * inv_s).round().clamp(qmin, qmax);
                        q_row[col] = q as i8;
                    }
                }
            }
        });
    }

    // 4. Exact activation-space closed-form per-channel scale refit for low-bit (W4/W2):
    //    s* = (X w_c) . (X q_c) / ||X q_c||^2, accepted only when it strictly lowers MSE.
    if bits <= 4 {
        let max_ref = 256usize;
        let stride = (n_act / max_ref).max(1);
        let ref_rows: Vec<&[f32]> = activations
            .iter()
            .step_by(stride)
            .take(max_ref)
            .map(Vec::as_slice)
            .collect();
        out_scales
            .par_iter_mut()
            .enumerate()
            .for_each(|(c, s_dst)| {
                let s0 = f64::from(*s_dst);
                if s0 <= 1e-12 {
                    return;
                }
                let w_row = &weights[c * k..(c + 1) * k];
                let q_row = &qdata[c * k..(c + 1) * k];
                let mut dot_rr = 0.0f64;
                let mut dot_rq = 0.0f64;
                let mut dot_qq = 0.0f64;
                for x in &ref_rows {
                    let mut yr = 0.0f64;
                    let mut yq = 0.0f64;
                    for j in 0..k {
                        let xv = f64::from(x[j]);
                        yr += xv * f64::from(w_row[j]);
                        yq += xv * f64::from(q_row[j]);
                    }
                    dot_rr += yr * yr;
                    dot_rq += yr * yq;
                    dot_qq += yq * yq;
                }
                if dot_qq > 1e-12 && dot_rq > 0.0 {
                    let s_opt = (dot_rq / dot_qq).clamp(s0 * 0.65, s0 * 1.35);
                    let err0 = dot_rr - 2.0 * s0 * dot_rq + s0 * s0 * dot_qq;
                    let err1 = dot_rr - 2.0 * s_opt * dot_rq + s_opt * s_opt * dot_qq;
                    if err1 < err0 && s_opt.is_finite() {
                        *s_dst = s_opt as f32;
                    }
                }
            });
    }

    QuantizedWeight {
        qdata,
        scales: out_scales,
        bits,
    }
}

/// Determine symmetric INT8 activation scale from observed calibration values.
pub fn compute_activation_scale(values: &[f32], method: ActQuantMethod) -> f32 {
    if values.is_empty() {
        return 1.0 / 127.0;
    }
    let amax = match method {
        ActQuantMethod::MinMax => values.iter().fold(0.0f32, |m, &v| m.max(v.abs())),
        ActQuantMethod::Percentile(p) => {
            let mut abs_vals: Vec<f32> = values.iter().map(|v| v.abs()).collect();
            abs_vals.sort_by(|a, b| a.total_cmp(b));
            let idx = (((p / 100.0).clamp(0.5, 1.0) * (abs_vals.len() - 1) as f32).round()
                as usize)
                .min(abs_vals.len() - 1);
            abs_vals[idx]
        }
        ActQuantMethod::Mse => {
            let raw_max = values.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            if raw_max <= 1e-8 {
                return 1e-6;
            }
            let mut best = raw_max;
            let mut best_err = f64::INFINITY;
            for step in 0..=16 {
                let cand = raw_max * (0.60 + 0.40 * (step as f32 / 16.0));
                let s = (cand / 127.0).max(1e-8);
                let inv = 1.0 / s;
                let mut err = 0.0f64;
                for &v in values.iter().step_by((values.len() / 4096).max(1)) {
                    let q = (v * inv).round().clamp(-127.0, 127.0);
                    let d = f64::from(v - q * s);
                    err += d * d;
                }
                if err < best_err {
                    best_err = err;
                    best = cand;
                }
            }
            best
        }
    };
    (amax / 127.0).max(1e-6)
}
