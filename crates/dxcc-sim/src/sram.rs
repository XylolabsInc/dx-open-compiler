// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Vector operations whose operands are already in SRAM.

use crate::decode::{Function, VectorRows};
use crate::fp24::{add, affine, mul};

/// Values one step of a reduction adds in a tree.
pub(crate) const SUM_BLOCK: usize = 64;
/// The widest sum with a recorded result.
pub(crate) const MAX_SUM: usize = 4032;

#[derive(Debug)]
pub(crate) enum Op {
    Reduce { width: usize, max: bool },
    Affine,
    Square,
    Table { function: Function, shifts: Option<[i8; 4]> },
    Add,
    Subtract,
    Multiply,
}

#[derive(Debug)]
pub(crate) struct Alu {
    pub src: usize,
    pub dst: usize,
    pub count: usize,
    pub rhs: Option<usize>,
    pub row: usize,
    pub repeat: usize,
    pub scale: f32,
    pub bias: f32,
    pub other: f32,
    pub op: Op,
    pub layout: Option<VectorRows>,
    pub word: usize,
}

/// Add adjacent pairs in each block of 64, then add the block sums in order.
/// The driving recordings distinguish this from a serial sum of nine live values.
fn sum(row: &[f32]) -> f32 {
    row.chunks(SUM_BLOCK)
        .map(|block| {
            let mut v = block.to_vec();
            while v.len() > 1 {
                v = v.chunks(2).map(|pair| pair.iter().copied().reduce(add).unwrap()).collect();
            }
            v[0]
        })
        .reduce(add)
        .unwrap()
}

/// The value of a zero after [`unshift`] by -5.
const WRAPPED: f32 = f32::from_bits(251 << 23);

/// Undo the range reduction of a table: scale the result by 2^`shift`.
///
/// A recorded RMSNorm returns infinities for inputs above its only table, where the table gives zero.
/// An explanation that fits: the device adds `shift` to the exponent field, and the field of a zero
/// wraps to 2^124. The wrap is only modeled for the recorded shift of -5.
fn unshift(y: f32, shift: i8) -> Result<(f32, bool), &'static str> {
    if y == 0.0 && shift < 0 {
        if shift != -5 {
            return Err("zero after a negative table output shift other than -5");
        }
        return Ok((WRAPPED.copysign(y), true));
    }
    Ok((y * 2f32.powi(i32::from(shift)), false))
}

impl Alu {
    pub fn output_count(&self) -> usize {
        if let Op::Reduce { width, .. } = self.op {
            return (self.count / width.next_multiple_of(16)).next_multiple_of(16);
        }
        self.layout.as_ref().map_or(self.count, |r| self.count / r.input_pitch * r.output_pitch)
    }

    pub fn eval(&self, a: &[f32], b: &[f32], wrapped: bool) -> Result<(Vec<f32>, bool), &'static str> {
        if let Op::Reduce { width, max } = self.op {
            // An older card recording establishes zero result padding for the original sums.
            let padded = if !max && (matches!(width, 9 | 16) || width.is_multiple_of(SUM_BLOCK)) { 0.0 } else { f32::NAN };
            let mut out = vec![padded; self.output_count()];
            for (y, row) in out.iter_mut().zip(a.chunks_exact(width.next_multiple_of(16))) {
                let row = &row[..width];
                if row.iter().any(|x| x.is_infinite()) {
                    return Err("no recording covers an infinite reduction operand");
                }
                if row.iter().any(|x| x.is_nan()) {
                    *y = f32::NAN;
                    continue;
                }
                *y = if max { row.iter().copied().fold(f32::NEG_INFINITY, f32::max) } else { sum(row) };
                if !y.is_finite() {
                    return Err("non-finite SRAM result");
                }
            }
            return Ok((out, false));
        }
        // A recorded RMSNorm ends in infinities. Products after the wrapped root explain them.
        let allow_infinity = wrapped && matches!(self.op, Op::Multiply);
        let mut out = vec![f32::NAN; self.output_count()];
        let mut wrapped_zero = false;
        for (i, &x) in a.iter().enumerate() {
            let at = if let Some(r) = &self.layout {
                let lane = i % r.input_pitch;
                if lane >= r.width {
                    continue;
                }
                i / r.input_pitch * r.output_pitch + lane
            } else {
                i
            };
            let rhs = self.rhs.map(|_| b[(i / self.row) % self.repeat]);
            if !allow_infinity && (x.is_infinite() || rhs.is_some_and(f32::is_infinite)) {
                return Err("no recording covers an infinite SRAM operand");
            }
            if x.is_nan() || rhs.is_some_and(f32::is_nan) {
                continue;
            }
            let y = affine(x, self.scale, self.bias);
            let z = || mul(rhs.unwrap_or(0.0), self.other);
            let result = match &self.op {
                Op::Affine => y,
                Op::Square => mul(y, mul(x, self.other)),
                Op::Add => add(y, z()),
                Op::Subtract => add(y, -z()),
                Op::Multiply => mul(y, z()),
                Op::Table { function, shifts } => {
                    let (input, output) = match (function, shifts) {
                        (Function::Table(t), Some([input, output, ..])) if y < t.breaks[0] => (*input, *output),
                        (Function::Table(t), Some([.., input, output])) if y >= t.breaks[14] => (*input, *output),
                        _ => (0, 0),
                    };
                    let shifted = y * 2f32.powi(i32::from(input));
                    if !shifted.is_finite() {
                        return Err("table input range reduction overflows");
                    }
                    let (value, wraps) = unshift(function.eval(shifted, 0.), output)?;
                    wrapped_zero |= wraps;
                    match rhs {
                        Some(_) if wraps => return Err("no recording adds a wrapped zero to another table"),
                        Some(_) => add(value, z()),
                        None => value,
                    }
                }
                Op::Reduce { .. } => unreachable!(),
            };
            if result.is_nan() || (result.is_infinite() && !allow_infinity) {
                return Err("non-finite SRAM result");
            }
            out[at] = result;
        }
        Ok((out, wrapped_zero))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_sums_add_blocks_of_64_in_order() {
        // Beside 65,536, FP24 drops a single 1, but not the 64 that a block of ones adds up to.
        let mut row = vec![1.0; 192];
        row[0] = 65_536.0;
        let first: f32 = 65_536.0 + 62.0;
        assert_eq!(sum(&row[..64]), first);
        assert_eq!(sum(&row), first + 128.0);

        // Two single ones survive only if they meet in the tree of one block: this fixes the block size.
        let mut row = vec![0.0; 128];
        (row[0], row[64], row[96]) = (65_536.0, 1.0, 1.0);
        assert_eq!(sum(&row), 65_538.0);

        // The last small value survives only if it is added after 1 and -1 have cancelled.
        let small = 2.0f32.powi(-20);
        let mut row = vec![0.0; 256];
        (row[0], row[64], row[128], row[192]) = (1.0, small, -1.0, small);
        assert_eq!(sum(&row), small);
    }

    #[test]
    fn short_sum_carries_the_unpaired_lane() {
        let mut row = [1.0; 9];
        row[0] = 65_536.0;
        assert_eq!(sum(&row), 65_544.0);
        assert_eq!(row.into_iter().reduce(add), Some(65_536.0));
    }

    #[test]
    fn a_sum_rejects_overflow_in_a_known_row_beside_an_unknown_row() {
        let alu = Alu {
            src: 0,
            dst: 0,
            count: 32,
            rhs: None,
            row: 1,
            repeat: 32,
            scale: 1.0,
            bias: 0.0,
            other: 1.0,
            op: Op::Reduce { width: 9, max: false },
            layout: None,
            word: 120,
        };
        let mut rows = [0.0; 32];
        rows[0] = f32::NAN;
        rows[16..20].copy_from_slice(&[3e38, 3e38, -3e38, -3e38]);
        assert_eq!(alu.eval(&rows, &[], false), Err("non-finite SRAM result"));
    }

    #[test]
    fn broadcast_subtract_and_multiply_keep_padding_unknown() {
        let mut alu = Alu {
            src: 0,
            dst: 0,
            count: 32,
            rhs: Some(1),
            row: 16,
            repeat: 2,
            scale: 1.0,
            bias: 0.0,
            other: 0.5,
            op: Op::Subtract,
            layout: Some(VectorRows { width: 3, input_pitch: 16, output_pitch: 32, probabilities: false }),
            word: 120,
        };
        let a = [5.0; 32];
        let b = [2.0, 8.0];
        let (out, wrapped) = alu.eval(&a, &b, false).unwrap();
        assert!(!wrapped);
        assert_eq!(&out[..3], &[4.0; 3]);
        assert_eq!(&out[32..35], &[1.0; 3]);
        assert!(out[3..32].iter().all(|x| x.is_nan()));
        alu.op = Op::Add;
        assert_eq!(alu.eval(&a, &b, false).unwrap().0[32], 9.0);
        alu.op = Op::Multiply;
        assert_eq!(alu.eval(&a, &b, false).unwrap().0[32], 20.0);
    }

    #[test]
    fn table_range_shifts_scale_the_selected_result() {
        use dxcc_target::m1a_graph::Pwl;

        let mut table = Pwl::linear(0.0);
        table.breaks = std::array::from_fn(|i| 16. + i as f32);
        table.icpt = [2.; 16];
        table.icpt[15] = 0.0;
        let alu = Alu {
            src: 0,
            dst: 0,
            count: 3,
            rhs: None,
            row: 1,
            repeat: 3,
            scale: 1.,
            bias: 0.,
            other: 1.,
            op: Op::Table { function: Function::Table(Box::new(table)), shifts: Some([4, 4, -4, -4]) },
            layout: None,
            word: 120,
        };
        assert_eq!(alu.eval(&[1., 17., 32.], &[], false).unwrap(), (vec![32., 2., 0.125], false));
        assert_eq!(alu.eval(&[-2f32.powi(126)], &[], false), Err("table input range reduction overflows"));
        assert_eq!(alu.eval(&[512.], &[], false), Err("zero after a negative table output shift other than -5"));
    }

    #[test]
    fn a_zero_from_a_shifted_table_wraps_its_exponent() {
        assert_eq!(unshift(0.0, -5), Ok((2f32.powi(124), true)));
        assert_eq!(
            [unshift(0.0, 0), unshift(0.0, 5), unshift(3.0, -5), unshift(3.0, 5)],
            [0.0, 0.0, 0.093_75, 96.0].map(|y| Ok((y, false)))
        );
    }

    #[test]
    fn sram_operations_have_no_denormals() {
        let min = f32::MIN_POSITIVE;
        let alu = |op, scale, bias, rhs| Alu {
            src: 0,
            dst: 0,
            count: 1,
            rhs,
            row: 1,
            repeat: 1,
            scale,
            bias,
            other: 1.0,
            op,
            layout: None,
            word: 120,
        };
        let same = |alu: Alu, a: f32, b: f32, want: f32| {
            assert_eq!(alu.eval(&[a], &[b], false).unwrap().0[0].to_bits(), want.to_bits(), "{a:e}, {b:e}")
        };
        same(alu(Op::Affine, 1.0, -0.5 * min, None), 0.0, 0.0, 0.0);
        same(alu(Op::Affine, 0.5 * min, 0.0, None), 1e30, 0.0, 0.0);
        same(alu(Op::Affine, 1.0, -min, None), 1.5 * min, 0.0, 0.0);
        same(alu(Op::Affine, 1.0, -1.5 * min, None), min, 0.0, -0.0);
        // recorded: an underflowing product is +0, a product with a zero keeps its sign
        same(alu(Op::Multiply, 1.0, 0.0, Some(0)), -1e-20, 1e-20, 0.0);
        same(alu(Op::Multiply, 1.0, 0.0, Some(0)), 0.0, -1.0, -0.0);
        assert_eq!(sum(&[1.5 * min, -min]).to_bits(), 0);
        assert_eq!(sum(&[min, -1.5 * min]).to_bits(), (-0.0f32).to_bits());
        assert_eq!(sum(&[0.5 * min, 4.0 * min]), 4.0 * min);
    }
}
