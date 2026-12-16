// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Calibration-time selection of a single INT8 input grid per graph.
//!
//! Row normalization fixes the required span even if calibration only saw one sign.
//! On signed inputs the mid-riser grid retains information inside half a step. A single
//! such row can matter during decoding, even when the corpus mean favors exact zero.

use crate::QuantError;
use crate::numerics::{InputQuant, STEP_EPS};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InputGridPolicy {
    /// Protect signed sub-step values, then check for sparsity and asymmetry.
    Auto,
    /// Use a mid-riser grid spanning both signs of the maximum magnitude.
    Symmetric,
    /// Map zero to code 0 and reconstruct that code as zero.
    ZeroExact,
    /// Keep the calibrator's range or the per-group quantizer's original clip search.
    #[default]
    Calibrated,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputGridKind {
    SymmetricUnit,
    ZeroExactUnit,
    Calibrated,
    CalibratedZeroExact,
}

const UNIT: (f32, f32) = (-1.0, 1.0);
const HALF_STEP: f32 = 0.5 / 127.0;
// Below delta/8 (a quarter of a half-step), mid-riser inflates tiny values by >= 4x
// relative to mid-tread since E_sym(u) - E_zex(u) = delta * (delta/4 - |u|).
const COLLAPSED_BAND: f32 = HALF_STEP * 0.25;
const COLLAPSED_ROW: f64 = 0.98;
// Require at least one minority entry in four, both in the band and on the row.
const BALANCED: f64 = 0.25;
const SIGNED_MASS: f64 = 0.25;

/// Statistics in device input units. Fractions use all entries, including zero, as
/// the denominator. Sign balances use only nonzero entries in the respective band.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActivationStats {
    pub rows: usize,
    pub cols: usize,
    pub normalized: bool,
    pub min: f32,
    pub max: f32,
    pub absmax: f32,
    pub row_max_p50: f32,
    pub row_max_p99: f32,
    pub row_max_max: f32,
    pub zero_fraction: f64,
    pub sub_step_mass: f64,
    pub sub_step_row_p90: f64,
    /// Largest sub-step fraction on a row with balanced signs overall and in-band
    /// whose in-band mean magnitude is at least a quarter of a half-step.
    pub signed_sub_step_row_max: f64,
    /// Largest fraction of entries below a quarter of a half-step on a nonzero row.
    pub collapsed_sub_step_row_max: f64,
    pub sign_balance: f64,
    pub sub_step_sign_balance: f64,
    /// Smaller sign's share of total absolute magnitude. GELU can have many tiny negatives.
    pub magnitude_balance: f64,
    /// Ratio MSE(SymmetricUnit) / MSE(ZeroExactUnit) on row-normalized nonzero inputs
    /// under the exact device FP24 converter, capped at 1e6 for finite JSON output.
    pub unit_mse_ratio: f64,
    /// Fraction strictly outside this candidate interval, before grid selection.
    pub clip_range: (f32, f32),
    pub clip_fraction: f64,
}

#[derive(Default)]
struct Signs {
    positive: usize,
    negative: usize,
}

impl Signs {
    fn add(&mut self, x: f32) {
        self.positive += usize::from(x > 0.0);
        self.negative += usize::from(x < 0.0);
    }

    fn count(&self) -> usize {
        self.positive + self.negative
    }

    fn balance(&self) -> f64 {
        self.positive.min(self.negative) as f64 / self.count().max(1) as f64
    }
}

impl ActivationStats {
    /// Observe a matrix or an iterator of equally sized rows. If normalized, divide
    /// each nonzero row by its absmax first. Already normalized rows are unchanged.
    /// By default clipping is measured against [-1, 1].
    pub fn from_rows(rows: impl IntoIterator<Item = impl AsRef<[f32]>>, normalized: bool) -> Result<Self, QuantError> {
        Self::from_rows_with_range(rows, normalized, UNIT)
    }

    /// As in [`Self::from_rows`], measuring clipping against an existing range.
    /// Memory use is proportional to the row count, independent of row width.
    pub fn from_rows_with_range(
        rows: impl IntoIterator<Item = impl AsRef<[f32]>>,
        normalized: bool,
        clip_range: (f32, f32),
    ) -> Result<Self, QuantError> {
        let (lo, hi) = clip_range;
        if !(lo.is_finite() && hi.is_finite() && lo <= hi) {
            return Err(QuantError::Range(format!("[{lo}, {hi}]")));
        }
        let (mut min, mut max) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut maxima, mut masses) = (Vec::new(), Vec::new());
        let (mut signs, mut band) = (Signs::default(), Signs::default());
        let (mut positive, mut negative) = (0.0f64, 0.0f64);
        let mut signed_sub_step_row_max = 0.0f64;
        let mut collapsed_sub_step_row_max = 0.0f64;
        let (mut mse_sym, mut mse_zex) = (0.0f64, 0.0f64);
        let sym_iq = InputQuant::symmetric_unit();
        let zex_iq = InputQuant::zero_exact_unit();
        let (mut cols, mut clipped) = (0, 0usize);
        for row in rows {
            let row = row.as_ref();
            if row.is_empty() {
                return Err(QuantError::NeedsCalibration("input grid"));
            }
            if cols != 0 && cols != row.len() {
                return Err(QuantError::Shape { got: row.len(), want: cols });
            }
            cols = row.len();
            let peak = crate::absmax(row);
            let gain = if normalized && peak > 0.0 { peak } else { 1.0 };
            let row_max = peak / gain;
            maxima.push(row_max);
            let (mut row_signs, mut row_band) = (Signs::default(), Signs::default());
            let mut row_band_abs = 0.0f64;
            let mut row_collapsed = 0usize;
            for &value in row {
                let x = value / gain;
                if !x.is_finite() {
                    return Err(QuantError::Range("non-finite activation".into()));
                }
                min = min.min(x);
                max = max.max(x);
                clipped += usize::from(x < lo || x > hi);
                positive += x.max(0.0) as f64;
                negative += (-x).max(0.0) as f64;
                row_signs.add(x);
                // Express the band in row-relative units even for raw diagnostics.
                let ax = x.abs();
                if ax < HALF_STEP * row_max {
                    row_band.add(x);
                    if x != 0.0 {
                        row_band_abs += ax as f64;
                    }
                }
                if peak > 0.0 {
                    if ax < COLLAPSED_BAND * row_max {
                        row_collapsed += 1;
                    }
                    let u = value / peak;
                    let us = (sym_iq.quantize(u) as f64 - sym_iq.off as f64) / sym_iq.inv as f64;
                    let uz = zex_iq.quantize(u) as f64 / zex_iq.inv as f64;
                    mse_sym += (us - u as f64).powi(2);
                    mse_zex += (uz - u as f64).powi(2);
                }
            }
            let mass = row_band.count() as f64 / cols as f64;
            masses.push(mass);
            if peak > 0.0 {
                collapsed_sub_step_row_max = collapsed_sub_step_row_max.max(row_collapsed as f64 / cols as f64);
                let band_mean = if row_band.count() > 0 { row_band_abs / row_band.count() as f64 } else { 0.0 };
                if row_signs.balance() >= BALANCED && row_band.balance() >= BALANCED && band_mean >= (COLLAPSED_BAND * row_max) as f64 {
                    signed_sub_step_row_max = signed_sub_step_row_max.max(mass);
                }
            }
            signs.positive += row_signs.positive;
            signs.negative += row_signs.negative;
            band.positive += row_band.positive;
            band.negative += row_band.negative;
        }
        let rows = maxima.len();
        if rows == 0 {
            return Err(QuantError::NeedsCalibration("input grid"));
        }
        let total = rows * cols;
        maxima.sort_unstable_by(f32::total_cmp);
        masses.sort_unstable_by(f64::total_cmp);
        // Nearest rank, including for a single calibration row.
        let rank = |p: usize| (rows * p).div_ceil(100) - 1;
        let unit_mse_ratio = if mse_zex > 0.0 {
            (mse_sym / mse_zex).min(1e6)
        } else if mse_sym > 0.0 {
            1e6
        } else {
            1.0
        };
        Ok(Self {
            rows,
            cols,
            normalized,
            min,
            max,
            absmax: min.abs().max(max.abs()),
            row_max_p50: maxima[rank(50)],
            row_max_p99: maxima[rank(99)],
            row_max_max: maxima[rows - 1],
            zero_fraction: (total - signs.count()) as f64 / total as f64,
            sub_step_mass: band.count() as f64 / total as f64,
            sub_step_row_p90: masses[rank(90)],
            signed_sub_step_row_max,
            collapsed_sub_step_row_max,
            sign_balance: signs.balance(),
            sub_step_sign_balance: band.balance(),
            magnitude_balance: if positive + negative == 0.0 { 0.0 } else { positive.min(negative) / (positive + negative) },
            unit_mse_ratio,
            clip_range,
            clip_fraction: clipped as f64 / total as f64,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridDecision {
    pub policy: InputGridPolicy,
    pub kind: InputGridKind,
    pub range: (f32, f32),
    pub iq: InputQuant,
    pub reason: &'static str,
    pub stats: ActivationStats,
}

impl GridDecision {
    /// Measure the previous interval's clipping and select the new grid on the same rows.
    pub fn from_rows(
        rows: impl IntoIterator<Item = impl AsRef<[f32]>>,
        policy: InputGridPolicy,
        normalized: bool,
        existing_range: Option<(f32, f32)>,
    ) -> Result<Self, QuantError> {
        let stats = ActivationStats::from_rows_with_range(rows, normalized, existing_range.unwrap_or(UNIT))?;
        select_input_grid(&stats, policy, normalized, existing_range)
    }

    /// Origin used for dequantization and the per-group prefix. STEP_EPS shifts the
    /// conversion threshold slightly on the zero-exact unit grid, but code 0 means 0.
    pub fn reconstruction_offset(&self) -> f32 {
        match self.kind {
            InputGridKind::ZeroExactUnit | InputGridKind::CalibratedZeroExact => 0.0,
            _ => self.iq.off,
        }
    }
}

/// Return whether to put zero on the grid and why.
///
/// Extreme outlier-collapsed rows (>= 98% below delta/8) suffer severe mid-riser noise
/// amplification because E_sym(u) - E_zex(u) = delta * (delta/4 - |u|). Otherwise,
/// informative balanced signed rows take precedence over corpus averages: a single chat
/// token can fall outside the 90th percentile.
fn auto(stats: &ActivationStats) -> (bool, &'static str) {
    if stats.collapsed_sub_step_row_max >= COLLAPSED_ROW {
        return (true, "outlier-collapsed row below quarter-half-step");
    }
    if stats.signed_sub_step_row_max >= SIGNED_MASS
        || (stats.sub_step_mass >= SIGNED_MASS && stats.sign_balance >= BALANCED && stats.sub_step_sign_balance >= BALANCED)
    {
        return (false, "preserve balanced sub-step signs");
    }
    if stats.zero_fraction >= 0.25 {
        return (true, "at least a quarter of activations are zero");
    }
    if stats.sign_balance <= 0.14 || stats.magnitude_balance <= 0.20 || (stats.sign_balance <= 0.18 && stats.unit_mse_ratio >= 1.10) {
        return (true, "one sign dominates activation counts or magnitude");
    }
    if (-stats.min).min(stats.max) <= 0.35 * (-stats.min).max(stats.max) {
        return (true, "strongly asymmetric observed range");
    }
    (false, "preserve signed activations")
}

/// Select a grid from statistics of the actual device inputs. An existing range is
/// the raw calibrator's interval or a previous normalized clip. Only Calibrated may
/// retain a sub-unit interval when the runtime uses per-row absmax normalization.
pub fn select_input_grid(
    stats: &ActivationStats,
    policy: InputGridPolicy,
    runtime_normalized: bool,
    existing_range: Option<(f32, f32)>,
) -> Result<GridDecision, QuantError> {
    use InputGridKind::*;
    let (lo, hi) = existing_range.unwrap_or((stats.min, stats.max));
    if !(lo.is_finite() && hi.is_finite() && lo <= hi) {
        return Err(QuantError::Range(format!("[{lo}, {hi}]")));
    }
    let (zero, reason) = match policy {
        InputGridPolicy::Auto => auto(stats),
        InputGridPolicy::Symmetric => (false, "symmetric grid requested"),
        InputGridPolicy::ZeroExact => (true, "zero-exact grid requested"),
        InputGridPolicy::Calibrated => (false, "keep calibrated range"),
    };
    let (kind, range, iq) = if policy == InputGridPolicy::Calibrated {
        (Calibrated, (lo, hi), InputQuant::from_range(lo, hi)?)
    } else if runtime_normalized {
        if zero {
            (ZeroExactUnit, (-128.0 / 127.0, 1.0), InputQuant::zero_exact_unit())
        } else {
            (SymmetricUnit, UNIT, InputQuant::symmetric_unit())
        }
    } else if zero {
        let iq = InputQuant::zero_exact_from_range(lo, hi)?;
        let range = ((-128.0 * iq.scale).max(f32::MIN), (127.0 * iq.scale).min(f32::MAX));
        (CalibratedZeroExact, range, iq)
    } else {
        let range = if policy == InputGridPolicy::Symmetric || lo == hi {
            let a = lo.abs().max(hi.abs()).max(STEP_EPS);
            (-a, a)
        } else {
            (lo, hi)
        };
        (Calibrated, range, InputQuant::from_range(range.0, range.1)?)
    };
    Ok(GridDecision { policy, kind, range, iq, reason, stats: *stats })
}

#[cfg(test)]
mod tests {
    use super::*;
    use InputGridKind::*;
    use InputGridPolicy::Auto;

    #[test]
    fn statistics_match_the_device_input_domain() {
        let rows = [[0.0; 4], [2.0, -2.0, 0.004, -0.004], [0.0, 1.0, 0.0, 0.25]];
        let raw = ActivationStats::from_rows_with_range(rows, false, (-0.95, 0.95)).unwrap();
        assert_eq!((raw.min, raw.max, raw.absmax), (-2.0, 2.0, 2.0));
        assert_eq!((raw.row_max_p50, raw.row_max_p99, raw.row_max_max), (1.0, 2.0, 2.0));
        assert_eq!((raw.zero_fraction, raw.clip_fraction), (0.5, 0.25));
        let unit = ActivationStats::from_rows(rows, true).unwrap();
        assert_eq!((unit.min, unit.max, unit.absmax), (-1.0, 1.0, 1.0));
        assert_eq!((unit.row_max_p50, unit.row_max_p99, unit.row_max_max), (1.0, 1.0, 1.0));
        assert_eq!((unit.zero_fraction, unit.clip_fraction), (0.5, 0.0));
        assert_eq!((unit.sub_step_mass, unit.sub_step_row_p90), (1.0 / 6.0, 0.5));
        assert_eq!((unit.sign_balance, unit.sub_step_sign_balance), (1.0 / 3.0, 0.5));
        let edge = ActivationStats::from_rows([[1.0, HALF_STEP, -HALF_STEP, -0.0]], true).unwrap();
        assert_eq!((edge.zero_fraction, edge.sub_step_mass), (0.25, 0.0));
    }

    #[test]
    fn one_signed_token_can_override_the_mean_and_p90() {
        let mut rows = vec![[0.0, 0.0, 1.0, 0.25, 0.0, -0.02, 0.0, 0.0]; 101];
        let select = |rows: &[[f32; 8]]| {
            let stats = ActivationStats::from_rows(rows, true).unwrap();
            select_input_grid(&stats, Auto, true, Some((-0.68, 1.0))).unwrap()
        };
        assert_eq!(select(&rows).kind, ZeroExactUnit);
        rows[77] = [1.0, -1.0, 0.001, -0.001, 0.001, -0.001, 0.001, -0.001];
        let d = select(&rows);
        assert!(d.stats.sub_step_mass < 0.01);
        assert_eq!(d.stats.sub_step_row_p90, 0.0);
        assert_eq!(d.stats.signed_sub_step_row_max, 0.75);
        assert_eq!(d.kind, SymmetricUnit);
        rows[77] = [1.0, -1.0, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001];
        assert_eq!(select(&rows).kind, ZeroExactUnit);
    }

    #[test]
    fn normalized_auto_covers_both_signs_even_when_calibration_did_not_clip() {
        let dense = [[1.0, -1.0, 0.25, -0.25]];
        let narrow = (-0.95, 0.95);
        let asymmetric = (-0.68, 1.0);
        for (rows, range, kind, clipped) in [
            (dense, narrow, SymmetricUnit, 0.5),
            // A dense symmetric activation whose prior range was asymmetric widens back to [-1, 1].
            (dense, asymmetric, SymmetricUnit, 0.25),
            ([[1.0, 0.0, 0.0, -0.03]], asymmetric, ZeroExactUnit, 0.0),
            ([[1.0, 0.1, -0.001, -0.002]], UNIT, ZeroExactUnit, 0.0),
            ([[1.0, 0.001, 0.001, 0.001]], UNIT, ZeroExactUnit, 0.0),
            ([[1.0, 0.25, -0.18, -0.15]], UNIT, ZeroExactUnit, 0.0),
            // Moderate peak asymmetry on dense balanced signed audio rows stays SymmetricUnit.
            ([[1.0, -0.50, 0.40, -0.35]], UNIT, SymmetricUnit, 0.0),
            ([[0.0; 4]], narrow, ZeroExactUnit, 0.0),
            (dense, UNIT, SymmetricUnit, 0.0),
        ] {
            let stats = ActivationStats::from_rows_with_range(rows, true, range).unwrap();
            assert_eq!(stats.clip_fraction, clipped);
            let d = select_input_grid(&stats, Auto, true, Some(range)).unwrap();
            assert_eq!(d.kind, kind);
            assert!(d.range.0 <= -1.0 && d.range.1 >= 1.0);
            let legacy = select_input_grid(&stats, InputGridPolicy::Calibrated, true, Some(range)).unwrap();
            assert_eq!((legacy.kind, legacy.range), (Calibrated, range));
            assert_eq!(legacy.iq, InputQuant::from_range(range.0, range.1).unwrap());
        }
    }

    #[test]
    fn outlier_collapsed_row_switches_to_zero_exact_while_informative_sub_step_stays_symmetric() {
        // 1 spike + 63 balanced noise entries at +-0.0002 (63/64 = 98.4% < delta/8).
        let mut collapsed = [0.0f32; 64];
        collapsed[0] = 1.0;
        for (i, v) in collapsed[1..].iter_mut().enumerate() {
            *v = if i % 2 == 0 { 0.0002 } else { -0.0002 };
        }
        let c_stats = ActivationStats::from_rows([collapsed], true).unwrap();
        assert!(c_stats.collapsed_sub_step_row_max >= COLLAPSED_ROW);
        assert!(c_stats.unit_mse_ratio > 10.0);
        assert_eq!(select_input_grid(&c_stats, Auto, true, None).unwrap().kind, ZeroExactUnit);

        // Same 1 spike + 63 informative balanced entries at +-0.003 (> delta/4): mid-riser wins.
        let mut informative = [0.0f32; 64];
        informative[0] = 1.0;
        for (i, v) in informative[1..].iter_mut().enumerate() {
            *v = if i % 2 == 0 { 0.003 } else { -0.003 };
        }
        let i_stats = ActivationStats::from_rows([informative], true).unwrap();
        assert_eq!(i_stats.collapsed_sub_step_row_max, 0.0);
        assert!(i_stats.signed_sub_step_row_max > 0.98);
        assert!(i_stats.unit_mse_ratio < 1.0);
        assert_eq!(select_input_grid(&i_stats, Auto, true, None).unwrap().kind, SymmetricUnit);
    }

    #[test]
    fn asymmetric_high_mse_ratio_selects_zero_exact_without_tripping_dense_layers() {
        // One-sided GELU-like rows (sign_balance ~0.16, many tiny values so unit_mse_ratio >= 1.10).
        let mut gelu = [0.0f32; 64];
        gelu[0] = 1.0;
        for v in &mut gelu[1..10] {
            *v = -0.0002;
        }
        for v in &mut gelu[10..40] {
            *v = 0.0002;
        }
        for (i, v) in gelu[40..].iter_mut().enumerate() {
            *v = if i == 0 { -0.45 } else { 0.12 };
        }
        let g_stats = ActivationStats::from_rows([gelu], true).unwrap();
        assert!(g_stats.sign_balance > 0.14 && g_stats.sign_balance <= 0.18);
        assert!(g_stats.unit_mse_ratio >= 1.10);
        assert_eq!(select_input_grid(&g_stats, Auto, true, None).unwrap().kind, ZeroExactUnit);
    }

    #[test]
    fn raw_grids_stay_in_calibrated_units() {
        for (row, kind) in [
            ([-9.0, 10.0, 5.0, -7.0], Calibrated),
            ([-1.0, 9.0, 0.0, 0.0], CalibratedZeroExact),
            ([0.0; 4], CalibratedZeroExact),
            ([5.0; 4], CalibratedZeroExact),
        ] {
            let stats = ActivationStats::from_rows([row], false).unwrap();
            let d = select_input_grid(&stats, Auto, false, None).unwrap();
            assert_eq!(d.kind, kind);
            assert!(d.range.0 <= stats.min && d.range.1 >= stats.max);
            if kind == CalibratedZeroExact {
                assert_eq!(d.iq.quantize(0.0), 0);
            } else {
                assert_eq!(d.range, (-9.0, 10.0));
            }
        }
        let stats = ActivationStats::from_rows([[-2.0, 17.0]], false).unwrap();
        let d = select_input_grid(&stats, InputGridPolicy::Symmetric, false, None).unwrap();
        assert_eq!(d.range, (-17.0, 17.0));
    }

    #[test]
    fn reject_bad_samples_and_ranges() {
        assert!(ActivationStats::from_rows([[f32::NAN]], true).is_err());
        assert!(ActivationStats::from_rows([[f32::INFINITY]], false).is_err());
        assert!(ActivationStats::from_rows([vec![], vec![1.0]], false).is_err());
        assert!(ActivationStats::from_rows([vec![1.0], vec![1.0, 2.0]], false).is_err());
        assert!(ActivationStats::from_rows(Vec::<Vec<f32>>::new(), true).is_err());
        let stats = ActivationStats::from_rows([[1.0, -1.0]], true).unwrap();
        assert!(select_input_grid(&stats, Auto, true, Some((2.0, 1.0))).is_err());
    }
}
