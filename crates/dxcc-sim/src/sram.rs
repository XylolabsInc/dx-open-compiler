// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Vector operations whose operands are already in SRAM.

use crate::decode::Function;
use crate::fp24::{add, affine, mul};

/// Values one step of a reduction adds in a tree.
pub(crate) const SUM_BLOCK: usize = 64;
/// The widest sum with a recorded result.
pub(crate) const MAX_SUM: usize = 2560;

#[derive(Debug)]
pub(crate) enum Op {
    Sum {
        width: usize,
    },
    Affine,
    Square,
    /// A table over a range-reduced input.
    Table(Function),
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
}

/// The device adds each block of 64 values in a balanced tree of FP24 additions, then adds the
/// block sums in order. Recorded attention and RMSNorm outputs tell this apart from other orders.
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

impl Alu {
    pub fn eval(&self, a: &[f32], b: &[f32]) -> Vec<f32> {
        if let Op::Sum { width } = self.op {
            return a.chunks_exact(width).map(sum).collect();
        }
        a.iter()
            .enumerate()
            .map(|(i, &x)| {
                let y = affine(x, self.scale, self.bias);
                let z = || mul(b[(i / self.row) % self.repeat], self.other);
                match &self.op {
                    Op::Affine => y,
                    Op::Square => mul(y, mul(x, self.other)),
                    Op::Multiply => mul(y, z()),
                    Op::Table(table) => {
                        let shift = match table {
                            Function::Table(t) if y < t.breaks[0] => 10,
                            Function::Table(t) if y >= t.breaks[14] => -10,
                            _ => 0,
                        };
                        let value = table.eval(y * 2f32.powi(shift), 0.) * 2f32.powi(shift / 2);
                        if self.rhs.is_some() { add(value, z()) } else { value }
                    }
                    Op::Sum { .. } => unreachable!(),
                }
            })
            .collect()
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
    fn sram_operations_have_no_denormals() {
        let min = f32::MIN_POSITIVE;
        let alu = |op, scale, bias, rhs| Alu { src: 0, dst: 0, count: 1, rhs, row: 1, repeat: 1, scale, bias, other: 1.0, op };
        let same = |alu: Alu, a: f32, b: f32, want: f32| assert_eq!(alu.eval(&[a], &[b])[0].to_bits(), want.to_bits(), "{a:e}, {b:e}");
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
