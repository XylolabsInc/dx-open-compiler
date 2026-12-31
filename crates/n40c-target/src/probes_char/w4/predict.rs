// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Alternate predictions use logical signed rows before compilation, constructed purely
//! from the candidate arithmetic rules.

use n40c_quant::{NPU40_A16_MAX, NPU40_A16_MIN, NPU40_ACC_I30_MAX, NPU40_ACC_I30_MIN};
use serde::Serialize;

use super::{CharFamily, Experiment};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Rule {
    Model,
    ClampAfterBias,
    BiasBeforeSaturation,
    LeftShift,
    ShiftModulo64,
    BasePlusNibbleModulo128,
    RoundBeforeOvershift,
    RoundByByte,
    FullShiftRounding,
    TruncateOvershift,
    GainBeforeBias,
    FullSignedPairRange,
    ClampHighOnly,
    TiesAway,
    RotateRight3,
    RotateRight7,
    Limit2,
    Limit3,
    Limit4,
    Limit5,
    Limit6,
    Limit7,
    InteriorExchange,
    ResetAfterTwo,
    MidpointExchange,
    ResetToFront,
    CarryToEnd,
    MoveToEdge,
    ResetEachBlock,
    ForwardInterior,
    Forward,
    Reverse,
    RotateRight3PerProduct,
    ForwardPerProduct,
    PerPass,
    FinalOnly,
}

fn sat(v: i64) -> i64 {
    v.clamp(NPU40_ACC_I30_MIN, NPU40_ACC_I30_MAX)
}

impl Rule {
    pub(super) fn candidates(family: CharFamily) -> &'static [Self] {
        use Rule::*;
        match family {
            CharFamily::N8 => &[Model, ClampAfterBias, BiasBeforeSaturation],
            CharFamily::N9 => &[Model, LeftShift, ShiftModulo64, BasePlusNibbleModulo128],
            CharFamily::N10 => &[Model, FullSignedPairRange, ClampHighOnly, TiesAway],
            CharFamily::N11 => &[Model, RotateRight7, Forward, Reverse, PerPass],
            CharFamily::N12 => &[
                Model,
                RotateRight3PerProduct,
                PerPass,
                FinalOnly,
                RotateRight7,
                RotateRight3,
                ForwardPerProduct,
            ],
            _ => unreachable!(),
        }
    }

    pub(super) fn order(self, slots: &mut [usize], pass: usize, last: bool) {
        let n = slots.len();
        let mid = (n - 1) / 2;
        let first = pass == 0 || (self == Self::ResetEachBlock && pass.is_multiple_of(2));
        // The middle slot is ordered earlier on interior passes and later on commit;
        // Limit2..Limit7 vary the move distance.
        let distance = match self {
            Self::Limit2 => 2,
            Self::Limit3 => 3,
            Self::Limit4 => 4,
            Self::Limit5 => 5,
            Self::Limit6 => 6,
            Self::Limit7 => 7,
            Self::InteriorExchange if !first && !last => 1,
            Self::ResetAfterTwo if first => mid.saturating_sub(2),
            _ => n,
        };
        match self {
            Self::Forward | Self::ForwardPerProduct => {}
            Self::ForwardInterior if !first && !last => {}
            Self::ResetToFront | Self::MoveToEdge if first => slots[..=mid].rotate_right(1),
            Self::CarryToEnd | Self::MoveToEdge if !first => slots[mid..].rotate_left(1),
            Self::Reverse => slots.reverse(),
            Self::RotateRight7 => slots.rotate_right(7 % n),
            Self::RotateRight3 | Self::RotateRight3PerProduct => slots.rotate_right(3 % n),
            Self::MidpointExchange
            | Self::ResetEachBlock
            | Self::ResetToFront
            | Self::CarryToEnd
            | Self::ForwardInterior => {
                if first {
                    slots.swap(mid, mid.saturating_sub(1));
                } else {
                    slots.swap(mid, mid + 1);
                }
            }
            _ if last => slots[mid..=(mid + distance).min(n - 1)].rotate_left(1),
            _ => slots[mid.saturating_sub(distance)..=mid].rotate_right(1),
        }
    }

    fn dot(self, weights: &[i8], x: i64) -> i64 {
        let mut acc = 0;
        // M <= 64, so each 32-tile block issues one pass per nonempty bank.
        let blocks = weights.chunks(32 * 64);
        let last_block = blocks.len() - 1;
        for (index, block) in blocks.enumerate() {
            for bank in 0..2 {
                let n = (block.len() / 64 + 1 - bank) / 2;
                let mut slots: [usize; 16] = std::array::from_fn(|j| j);
                if n > 1 {
                    let last = index == last_block && (bank == 1 || block.len() == 64);
                    self.order(&mut slots[..n], index * 2 + bank, last);
                }
                for &slot in &slots[..n] {
                    let start = (2 * slot + bank) * 64;
                    let tile = &block[start..start + 64];
                    if matches!(self, Self::RotateRight3PerProduct | Self::ForwardPerProduct) {
                        for &weight in tile {
                            acc = sat(acc + x * i64::from(weight));
                        }
                    } else {
                        acc += x * tile.iter().map(|&w| i64::from(w)).sum::<i64>();
                        if !matches!(
                            self,
                            Self::PerPass | Self::FinalOnly | Self::BiasBeforeSaturation
                        ) {
                            acc = sat(acc);
                        }
                    }
                }
                if self == Self::PerPass {
                    acc = sat(acc);
                }
            }
        }
        if self == Self::FinalOnly {
            sat(acc)
        } else {
            acc
        }
    }

    fn scale(self, product: i64, base: u8, nibble: u8, d: u8) -> i64 {
        let shift = base + nibble;
        let (exp, tail) = match self {
            Self::BasePlusNibbleModulo128 => ((shift & 127).saturating_sub(d), 0),
            Self::ShiftModulo64 => (shift.saturating_sub(d) % 64, 0),
            Self::LeftShift if shift < d => return product << (d - shift),
            Self::LeftShift => (shift - d, 0),
            _ => {
                let e = (base % 64 + nibble).saturating_sub(d) % 64;
                if e <= 48 || self == Self::FullShiftRounding {
                    (e, 0)
                } else if self == Self::TruncateOvershift {
                    return product >> e;
                } else if matches!(self, Self::RoundBeforeOvershift | Self::RoundByByte) {
                    // Alternate overshift rounding and its byte-granular variant.
                    let tail = 16 + if self == Self::RoundByByte { e % 8 } else { 0 };
                    (e - tail, tail)
                } else {
                    // The high word supplies only the guard bit that can round
                    // a negative sign extension up to zero.
                    let high = product >> 32;
                    let guard = (high >> (e - 49)) & 1;
                    return if product < 0 { guard - 1 } else { 0 };
                }
            }
        };
        if exp == 0 {
            return product;
        }
        if exp >= 63 {
            return 0;
        }
        let den = 1i64 << exp;
        if self == Self::TiesAway {
            product.signum() * ((product.abs() + den / 2) / den)
        } else {
            (product + den / 2).div_euclid(den) >> tail
        }
    }

    fn planes(self, q: i64) -> (u8, u8) {
        let q = match self {
            Self::FullSignedPairRange => q.clamp(-32896, 32639),
            Self::ClampHighOnly => q.clamp(-32768, 32767),
            _ => q.clamp(i64::from(NPU40_A16_MIN), i64::from(NPU40_A16_MAX)),
        };
        (((q + 128) >> 8).min(127) as u8, q as u8)
    }
}

impl Experiment {
    pub(super) fn predict(&self, rule: Rule) -> Vec<u8> {
        let plane = self.inputs.len() * 64;
        let bytes = plane * usize::from(self.widths.o / 8);
        let mut out = vec![0; bytes * self.params.len()];
        for (t, p) in self.params.iter().enumerate() {
            for c in 0..64 {
                let start = (t * 64 + c) * self.k;
                let weights = &self.weights[start..start + self.k];
                for (r, &x) in self.inputs.iter().enumerate() {
                    let dot = rule.dot(weights, i64::from(x));
                    let mut sum = dot + i64::from(p.bias[c]);
                    if matches!(rule, Rule::ClampAfterBias | Rule::BiasBeforeSaturation) {
                        sum = sat(sum);
                    }
                    let sign = if rule == Rule::GainBeforeBias {
                        dot
                    } else {
                        sum
                    };
                    let gain = if sign < 0 { p.nm[c] } else { p.pm[c] };
                    let q = rule.scale(
                        sum * i64::from(gain),
                        p.b496_d0,
                        p.nibs[c],
                        self.widths.o - 1,
                    );
                    let i = t * bytes + r * 64 + c;
                    if self.widths.o == 16 {
                        (out[i], out[i + plane]) = rule.planes(q);
                    } else {
                        out[i] = q.clamp(-128, 127) as u8;
                    }
                }
            }
        }
        out
    }
}
