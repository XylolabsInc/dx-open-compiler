// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
//! Update two 64-code penalty spans with a single rebound row.
//! A row contains [keep_lo | keep_hi | replace_lo | replace_hi].
//! Assignment is idempotent even if a code occurs more than once.
use super::*;

pub fn mark() -> Result<NpuGraph, TargetError> {
    let mut g = GraphBuilder::new(128);
    g.set_total_input(128)?;
    g.constant(&[0.; 256]);
    let y = g.output();
    let tmp = g.alloc_f32(128)?;
    g.input_copy_slice(0, 128, 1., y)?;
    emit_weight_to_output(&mut g, 0, 8, 128, tmp.at, false);
    g.binary(Binary::Mul, y, tmp, y)?;
    emit_weight_to_output(&mut g, 8, 8, 128, tmp.at, false);
    g.binary(Binary::Add, y, tmp, y)?;
    finish(g)
}

/// Strip all scores from the head result before the single ID readback.
pub fn code() -> Result<NpuGraph, TargetError> {
    let mut g = GraphBuilder::new(64);
    g.set_total_input(64)?;
    let y = g.output();
    g.input_copy_slice(0, 64, 1., y)?;
    let mut mask = [0.; 64];
    mask[16] = 1.;
    g.mul_const(y, &mask, y)?;
    finish(g)
}
