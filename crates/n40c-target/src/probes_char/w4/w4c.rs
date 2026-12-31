// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Distance-discriminator probes comparing the lower middle slot with each slot.

use serde_json::json;

use super::Rule::*;
use super::{
    CharCase, CharFamily, Experiment, Rule, Widths, fill_sum, order_inputs, positive_limit, uniform,
};

fn rank(rows: usize, tiles: usize) -> CharCase {
    let k = tiles * 64;
    let passes = 2 * tiles.div_ceil(32);
    let mut weights = vec![0; 64 * k];
    let mut params = uniform(15, 1);
    params.nibs[2..].fill(15);
    for (c, lane) in weights.chunks_exact_mut(k).enumerate() {
        let pass = c / 16 % passes;
        let bank = pass % 2;
        let block = pass / 2 * 32;
        let n = ((tiles - block).min(32) + 1 - bank) / 2;
        let mid = (n - 1) / 2;
        let j = c % 16;
        let base = block + bank;
        let mut tile = |t: usize, w| lane[t * 64..][..64].fill(w);
        if c < 2 {
            // Only two full -128 tiles on -32768 can cross +i30 by one.
            // Test whether slots 0 and 1 both precede mid, then whether
            // 0 and mid precede 1. Cancel exactly in the next pass and
            // retain the lost unit with shift zero.
            tile(0, -128);
            tile(2, if c == 0 { -128 } else { 127 });
            tile(2 * mid, if c == 0 { 127 } else { -128 });
            tile(1, 127);
            tile(3, 2);
        } else if j < n && j != mid && (pass != 0 || j >= 2) {
            // Preload on reset. With row zero, j before mid hits the
            // rail and gives 8256. The opposite order gives 16256.
            let w = if c / 16 < passes { -127 } else { 127 };
            tile(0, w);
            tile(2, w);
            tile(base + 2 * j, w);
            tile(base + 2 * mid, -w);
        }
    }
    // For two passes, the distance to the end of the final pass is
    // floor(floor(tiles/2)/2). Only smaller limits can change a result.
    // Four passes also distinguish the interior-only exchange.
    const RULES: &[Rule] = &[
        Model,
        ResetAfterTwo,
        Limit2,
        Limit3,
        Limit4,
        Limit5,
        Limit6,
        Limit7,
        InteriorExchange,
    ];
    let rules = if passes > 2 {
        RULES
    } else {
        &RULES[..tiles / 4]
    };
    Experiment {
        widths: Widths { w: 8, a: 16, o: 16 },
        inputs: order_inputs(rows),
        k,
        weights,
        params: vec![params],
    }
    .with_rules(
        CharFamily::N11,
        &format!("w4c_rank_m{rows}_kt{tiles}"),
        json!({
            "unproven_rule": "distance moved toward the front before commit and toward the end on commit",
            "passes": passes,
            "lanes": "OC0/1 retain one unit lost at +i30 for (0,1) before mid or (0,mid) before 1. Other groups of 16 test pass order, j=OC%16 vs lower middle. Unused slots are zero. Two-pass cases repeat with reversed signs in OC32..63.",
            "row0": "OC2 onward in the first sweep gives 8256 for j before mid and 16256 for mid before j."
        }),
        rules,
    )
}

fn interior(w: u8) -> CharCase {
    // Reuse the N12_w*a16o16_w4b_interior_n1 preload, cancellation and
    // packed lane spacing. Compare slot 7 directly to the whole pass.
    let step = positive_limit(w);
    let preload = 16384 - 4 * step as usize;
    let span = preload.div_ceil(step as usize).next_multiple_of(2048);
    let k = 2 * span + 2048;
    let mut weights = vec![0; 64 * k];
    for (c, lane) in weights.chunks_exact_mut(k).enumerate() {
        fill_sum(&mut lane[..span], preload, -step);
        fill_sum(&mut lane[span + 2048..], preload, step);
        let j = 4 * (c % 4) + c / 4 % 4;
        let other = if j == 7 { 8 } else { j };
        let base = span + c / 16 % 2 * 64;
        let sign = if c < 32 { -step } else { step };
        lane[base + 128 * 7..][..16].fill(sign);
        lane[base + 128 * other..][..16].fill(-sign);
    }
    Experiment {
        widths: Widths { w, a: 16, o: 16 },
        inputs: &[-32768, 32639],
        k,
        weights,
        params: vec![uniform(30, 1)],
    }
    .with_rules(
        CharFamily::N12,
        "w4c_rank",
        json!({
            "unproven_rule": "how early slot 7 is reduced in both interior passes",
            "preload_k": span, "preload_abs": preload, "weight_abs": step,
            "lanes": "Compare 7 with j=4*(OC%4)+OC/4%4, repeating 8 for j=7. Bit 4 selects odd, bit 5 reverses signs. In OC0..31 row zero gives -12 times weight_abs for 7 first and zero otherwise."
        }),
        &[Model, InteriorExchange, Limit2, Limit3, Limit4, Limit5, Limit6],
    )
}

/// Opt-in distance-discriminator probes for N11/N12 carriers.
pub fn generate_w4c_probe_suite() -> Vec<CharCase> {
    let mut cases = vec![rank(4, 64), rank(4, 31), rank(4, 17)];
    cases.extend([1, 4, 64].map(|rows| rank(rows, 32)));
    cases.extend([8, 4, 2].map(interior));
    cases
}
