// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Elementary functions that give the same bits on every platform.
//!
//! `f32::exp` and its relatives call the C library of the operating system, and those round the
//! last bit differently. Activation tables and calibrated scales go into the compiled files, so
//! the same model gave different files on macOS and Linux. These call the `libm` crate instead;
//! `clippy.toml` forbids the standard ones. `sqrt`, `mul_add` and `powi` are not affected.

/// Elementary functions with one implementation for all platforms.
pub trait PortableMath {
    fn p_exp(self) -> Self;
    fn p_ln(self) -> Self;
    fn p_log2(self) -> Self;
    fn p_powf(self, exponent: Self) -> Self;
    fn p_sin(self) -> Self;
    fn p_cos(self) -> Self;
    fn p_tanh(self) -> Self;
}

macro_rules! portable {
    ($t:ty, $exp:ident, $ln:ident, $log2:ident, $pow:ident, $sin:ident, $cos:ident, $tanh:ident) => {
        impl PortableMath for $t {
            fn p_exp(self) -> Self {
                libm::$exp(self)
            }
            fn p_ln(self) -> Self {
                libm::$ln(self)
            }
            fn p_log2(self) -> Self {
                libm::$log2(self)
            }
            fn p_powf(self, exponent: Self) -> Self {
                libm::$pow(self, exponent)
            }
            fn p_sin(self) -> Self {
                libm::$sin(self)
            }
            fn p_cos(self) -> Self {
                libm::$cos(self)
            }
            fn p_tanh(self) -> Self {
                libm::$tanh(self)
            }
        }
    };
}

portable!(f32, expf, logf, log2f, powf, sinf, cosf, tanhf);
portable!(f64, exp, log, log2, pow, sin, cos, tanh);

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact bits, so a platform that computes any of these differently fails here.
    #[test]
    fn results_have_the_same_bits_everywhere() {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        let mut mix = |bits: u64| h = (h ^ bits).wrapping_mul(0x0000_0100_0000_01b3);
        for i in -4000..4000_i32 {
            let x = i as f32 * 0.005;
            let pos = x.abs() + 1e-3;
            for v in [
                x.p_exp(),
                x.p_sin(),
                x.p_cos(),
                x.p_tanh(),
                pos.p_ln(),
                pos.p_log2(),
                pos.p_powf(0.37),
            ] {
                mix(u64::from(v.to_bits()));
            }
            let (x, pos) = (f64::from(x), f64::from(pos));
            for v in [
                x.p_exp(),
                x.p_sin(),
                x.p_cos(),
                x.p_tanh(),
                pos.p_ln(),
                pos.p_log2(),
                pos.p_powf(0.37),
            ] {
                mix(v.to_bits());
            }
        }
        assert_eq!(h, 0xef20_b5c7_9d84_1c0f, "{h:#018x}");
    }

    #[test]
    fn results_are_close_to_the_standard_ones() {
        #[allow(clippy::disallowed_methods)]
        for i in -800..800_i32 {
            let x = f64::from(i) * 0.02;
            assert!((x.p_exp() / x.exp() - 1.0).abs() < 1e-15);
            assert!((x.p_tanh() - x.tanh()).abs() < 1e-15);
            assert!(((x as f32).p_exp() / (x as f32).exp() - 1.0).abs() < 3e-7);
        }
    }
}
