// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

pub(crate) use dxcc_target::m1a_cnn::{add24 as add, mul24 as mul, r24 as round, t15 as truncate};

pub(crate) fn affine(x: f32, scale: f32, offset: f32) -> f32 {
    add(mul(x, scale), offset)
}

pub(crate) fn code(x: f32) -> i8 {
    x.round_ties_even().clamp(-128.0, 127.0) as i8
}

pub(crate) fn mac_output(acc: i64, scale: f32, bias: f32) -> f32 {
    affine(round(acc as f64), truncate(scale), truncate(bias))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_product_on_the_other_side_of_an_fp32_tie() {
        let a = 1.0f32 + 17.0 / 32768.0;
        let b = 1.0f32 + 960.0 / 32768.0;
        assert_eq!((a * b).to_bits(), 0x3f83_d180);
        assert_eq!(mul(a, b).to_bits(), 0x3f83_d100);
        assert_eq!(mul(-a, b).to_bits(), 0xbf83_d100);
    }

    #[test]
    fn accumulator_rounds_directly_from_integer() {
        assert_eq!(round(16_777_473.0), 16_777_728.0);
        assert_eq!(round(16_777_472.0), 16_777_216.0);
        assert_eq!(round(-16_777_473.0), -16_777_728.0);
    }
}
