// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Number formats and the INT8 arithmetic of one linear layer.
//!
//! Constants in commands and in the weight prefix keep 15 mantissa bits (the low byte of the FP32
//! pattern is zero in every reference file); we call that FP24. Per output channel n:
//!
//! ```text
//! qx[k] = clamp(round_half_even(r15(r15(t15(x[k]) * inv) + off)), -128, 127)   input conversion
//! acc[n] = sum_k q[n, k] * qx[k]                                 integer accumulate
//! y[n]  = r15(r15(t15(S[n]) * r15(acc[n])) + t15(B[n]))          per-channel scale and bias
//! ```
//!
//! with S[n] = step[n] * in_scale and B[n] = b[n] - S[n] * off * sum_k q[n, k], so y ~ W x + b.

/// Added to every quantization step (activation and weight), so a zero range still gives a
/// usable step. Fit to our reference compiles: it is the FP32 machine epsilon.
pub const STEP_EPS: f32 = f32::EPSILON;

/// Truncate to 15 mantissa bits (toward zero).
pub fn t15(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0xFFFF_FF00)
}

/// Round to 15 mantissa bits, ties to even.
pub fn r15(x: f32) -> f32 {
    let u = x.to_bits() as u64;
    f32::from_bits(((u + 0x7F + ((u >> 8) & 1)) & 0xFFFF_FF00) as u32)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InputQuant {
    pub inv: f32,
    pub off: f32,
    /// Activation step before rounding (1 / inv); weights are folded with it.
    pub scale: f32,
    /// Zero point before rounding (off is its FP24 value).
    pub zero_point: f64,
}

impl InputQuant {
    /// Mid-riser grid. Signed values just either side of zero use adjacent codes.
    pub fn symmetric_unit() -> Self {
        Self::from_range(-1.0, 1.0).unwrap()
    }

    /// Mid-tread grid. The conversion offset includes STEP_EPS, but the code for zero
    /// is exactly 0. Reconstruct relative to that code to avoid a residual DC bias.
    pub fn zero_exact_unit() -> Self {
        Self::from_range(-128.0 / 127.0, 1.0).unwrap()
    }

    /// Fix the code for zero at 0. The negative side has 128 steps and the positive
    /// side has 127, so the larger required step covers both ends without clipping.
    /// A constant calibration set is valid here, including the all-zero case.
    pub fn zero_exact_from_range(lo: f32, hi: f32) -> Result<Self, crate::QuantError> {
        if !(lo.is_finite() && hi.is_finite() && hi >= lo) {
            return Err(crate::QuantError::Range(format!("[{lo}, {hi}]")));
        }
        let mut scale = (-lo / 128.0).max(hi / 127.0) + STEP_EPS;
        // For large steps STEP_EPS can round away after a downward division.
        if 127.0 * scale < hi {
            scale = scale.next_up();
        }
        Ok(Self { inv: r15(1.0 / scale), off: 0.0, scale, zero_point: 0.0 })
    }

    /// Constants for a calibration range, computed the way our reference compiles store them.
    pub fn from_range(lo: f32, hi: f32) -> Result<InputQuant, crate::QuantError> {
        if !(lo.is_finite() && hi.is_finite() && hi > lo) {
            return Err(crate::QuantError::Range(format!("[{lo}, {hi}]")));
        }
        let s = (hi - lo) / 255.0f32 + STEP_EPS;
        let inv = r15(1.0f32 / s);
        let zero_point = -128.0f64 - lo as f64 / s as f64;
        Ok(InputQuant { inv, off: r15(zero_point as f32), scale: s, zero_point })
    }

    /// Constants given directly (for example read back from a file).
    pub fn from_constants(inv: f32, off: f32) -> InputQuant {
        InputQuant { inv, off, scale: 1.0 / inv, zero_point: off as f64 }
    }

    /// The device's conversion of one input value: the input is truncated to FP24, the product
    /// and the sum are rounded to FP24, then rounded half to even.
    pub fn quantize(&self, x: f32) -> i8 {
        let t = r15(r15(t15(x) * self.inv) + self.off);
        t.round_ties_even().clamp(-128.0, 127.0) as i8
    }
}

/// Symmetric per-channel weight step for a channel absmax, in FP32 like the activation step.
pub fn weight_step(amax: f32) -> f32 {
    amax / 127.0f32 + STEP_EPS
}

/// Per-channel prefix (S, B) from INT8 weights [n x k], their steps and the input conversion.
pub fn fold_prefix(q: &[i8], n: usize, k: usize, step: &[f64], iq: &InputQuant, bias: Option<&[f32]>) -> (Vec<f32>, Vec<f32>) {
    let mut s_out = Vec::with_capacity(n);
    let mut b_out = Vec::with_capacity(n);
    for r in 0..n {
        let exact = (step[r] as f32) * iq.scale;
        let rows: i64 = q[r * k..(r + 1) * k].iter().map(|&v| v as i64).sum();
        let b = bias.map_or(0.0, |b| b[r] as f64);
        s_out.push(r15(exact));
        b_out.push(r15((b - exact as f64 * iq.zero_point * rows as f64) as f32));
    }
    (s_out, b_out)
}

/// Host model of the device's output step for one input vector. The device reads the prefix with
/// 15 mantissa bits and rounds the integer sum to 15 bits before the multiply (fit to silicon:
/// tests/fixtures/silicon).
pub fn linear_int8(qx: &[i8], q: &[i8], n: usize, s: &[f32], b: &[f32]) -> Vec<f32> {
    let k = qx.len();
    (0..n)
        .map(|r| {
            let acc: i64 = q[r * k..(r + 1) * k].iter().zip(qx).map(|(&w, &x)| w as i64 * x as i64).sum();
            r15(r15(t15(s[r]) * r15(acc as f32)) + t15(b[r]))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn empty_or_non_finite_ranges_are_errors() {
        assert!(InputQuant::from_range(1.0, 1.0).is_err());
        assert!(InputQuant::from_range(0.0, f32::NAN).is_err());
        assert!(InputQuant::from_range(f32::NEG_INFINITY, 1.0).is_err());
    }

    use super::*;

    #[test]
    fn fp24() {
        assert_eq!(t15(f32::from_bits(0x42FE_FFFF)).to_bits(), 0x42FE_FF00);
        assert_eq!(r15(f32::from_bits(0x42FE_FF80)).to_bits(), 0x42FF_0000); // tie, odd -> even
        assert_eq!(r15(f32::from_bits(0x42FE_FE80)).to_bits(), 0x42FE_FE00); // tie, even stays
    }

    #[test]
    fn input_range_constants() {
        let iq = InputQuant::symmetric_unit();
        assert_eq!(iq, InputQuant::from_range(-1.0, 1.0).unwrap());
        assert_eq!(iq.inv.to_bits(), 0x42FE_FF00);
        assert_eq!(iq.off.to_bits(), 0xBF00_7F00);
        let iq = InputQuant::zero_exact_unit();
        assert_eq!(iq, InputQuant::from_range(-128.0 / 127.0, 1.0).unwrap());
        assert_eq!(iq.inv.to_bits(), 0x42FD_FF00);
        assert_eq!(iq.off.to_bits(), 0xBAFD_FF00);
        let iq = InputQuant::from_range(0.0, 1.0).unwrap();
        assert_eq!(iq.inv.to_bits(), 0x437E_FE00);
        assert_eq!(iq.off, -128.0);
    }

    #[test]
    fn snapped_ranges_keep_zero_and_cover_both_endpoints() {
        for (lo, hi) in [(-8.0, 0.5), (-2.5, 31.0), (0.1, 4.2), (-1.7, -0.2), (-1e-10, 1e-10), (0.0, 0.0), (-1.0, 2037.0)] {
            let iq = InputQuant::zero_exact_from_range(lo, hi).unwrap();
            assert_eq!((iq.off, iq.zero_point, iq.quantize(0.0)), (0.0, 0.0, 0));
            assert!(-128.0 * iq.scale <= lo && 127.0 * iq.scale >= hi);
            for x in [lo, hi] {
                assert_eq!(r15(t15(x) * iq.inv).round_ties_even(), iq.quantize(x) as f32);
            }
        }
        assert!(InputQuant::zero_exact_from_range(1.0, -1.0).is_err());
        assert!(InputQuant::zero_exact_from_range(f32::NAN, 2.0).is_err());
    }
}
