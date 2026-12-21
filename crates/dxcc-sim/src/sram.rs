// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Operations on preloaded banks. Row sums use a balanced FP24 tree, an
//! assumption also used by the decoder replay tests. Device order is unknown.

use crate::decode::Function;
use crate::fp24::{add, affine, mul};

#[derive(Debug)]
pub(crate) enum Op {
    Sum { width: usize },
    Affine,
    Square,
    Table { table: Function, shifts: bool },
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

impl Alu {
    pub fn eval(&self, a: &[f32], b: &[f32]) -> Vec<f32> {
        if let Op::Sum { width } = self.op {
            return a
                .chunks_exact(width)
                .map(|row| {
                    let mut v = row.to_vec();
                    while v.len() > 1 {
                        for i in 0..v.len().div_ceil(2) {
                            v[i] = add(v[2 * i], v.get(2 * i + 1).copied().unwrap_or_default());
                        }
                        v.truncate(v.len().div_ceil(2));
                    }
                    v[0]
                })
                .collect();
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
                    Op::Table { table, shifts } => {
                        let shift = if *shifts && let Function::Table(t) = table {
                            if y < t.breaks[0] {
                                10
                            } else if y >= t.breaks[14] {
                                -10
                            } else {
                                0
                            }
                        } else {
                            0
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
