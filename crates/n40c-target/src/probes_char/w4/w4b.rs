// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Follow-up operands for N3/N9/N11/N12 carriers, keeping their dimensions and instruction
//! streams unchanged.

use serde_json::json;

use super::Rule::*;
use super::{
    CharCase, CharFamily, Experiment, Rule, SHIFT_INPUTS, Widths, fill_sum, identity_weights,
    order_inputs, positive_limit, uniform,
};

fn rounding(widths: Widths) -> CharCase {
    let d = widths.o - 1;
    let bases = [d - 1, d + 63, 126, 127, 126, 127, 126, 127];
    // One (bias, positive gain, negative gain) per 16-lane nibble sweep.
    // Hold out ordinary shifts for sign selection, then straddle negative
    // products of magnitude 2^32, 2^37, 2^38 and 2^39.
    let groups = [
        [(-128, 1, 2), (128, 2, 1), (-1, 65535, 1), (1, 1, 65535)],
        [
            (-65537, 1, 65535),
            (-4194304, 2, 32768),
            (-8388608, 1, 32768),
            (-8388608, 2, 65535),
        ],
        [
            (-4194304, 1, 32767),
            (-4194304, 1, 32769),
            (-8388608, 2, 32767),
            (-8388608, 2, 32769),
        ],
        [
            (0, 1, 65535),
            (8388607, 65535, 1),
            (-8388607, 2, 65535),
            (-8388608, 65535, 1),
        ],
    ];
    let mut params = Vec::new();
    for (tile, base) in bases.into_iter().enumerate() {
        let mut p = uniform(base, 1);
        for c in 0..64 {
            (p.bias[c], p.pm[c], p.nm[c]) = groups[tile / 2][c / 16];
            p.nibs[c] = (c % 16) as u8;
        }
        params.push(p);
    }
    // At gain 65535, bias -2^23 and x=-128 the identity misses -2^39
    // by 128. Doubling x crosses it, separating shifts 55 and 56.
    let mut weights = identity_weights().repeat(bases.len());
    for tile in [2, 3] {
        for c in 48..64 {
            weights[(tile * 64 + c) * 64 + c] = 2;
        }
    }
    Experiment {
        widths,
        inputs: SHIFT_INPUTS,
        k: 64,
        weights,
        params,
    }
    .with_rules(
        CharFamily::N9,
        "w4b_round",
        json!({
            "unproven_rule": "rounding bit beyond shift 48 and gain selection across zero",
            "bias_pm_nm": groups, "lanes": "group[tile/2][lane/16], nibble = lane%16",
            "weights": "identity, doubled for lanes 48..63 in tiles 2 and 3"
        }),
        &[
            Model,
            RoundByByte,
            FullShiftRounding,
            TruncateOvershift,
            GainBeforeBias,
            RoundBeforeOvershift,
        ],
    )
}

// Keep the follow-up operands fixed to the midpoint-exchange order
// even as the scalar model changes. Compare neighbors including the wrap.
// On reset the first two contributions must preload the accumulator: even
// two full tiles cannot overflow it. Continuations use an earlier pass.
fn predicted_order(n: usize, pass: usize) -> Vec<usize> {
    let mut slots: Vec<_> = (0..n).collect();
    MidpointExchange.order(&mut slots, pass, false);
    slots
}

fn pair(slots: &[usize], lane: usize, interior: bool) -> (usize, usize) {
    let i = lane % 16 % slots.len();
    let j = (i + 1) % slots.len();
    if lane < 32 {
        (slots[i], slots[j])
    } else if interior {
        // Physical neighbors also expose a reset at each block: the first
        // and continuation exchanges straddle different boundaries.
        (j, i)
    } else {
        (slots[j], slots[i])
    }
}

fn order(rows: usize, tiles: usize, block: usize) -> CharCase {
    let k = tiles * 64;
    let mut weights = vec![0; 64 * k];
    let count = (tiles - block * 32).min(32);
    let even = predicted_order(count.div_ceil(2), block * 2);
    let odd = predicted_order(count / 2, block * 2 + 1);
    for (c, lane) in weights.chunks_exact_mut(k).enumerate() {
        let bank = c / 16 % 2;
        let mut tile = |slot: usize, w| lane[slot * 64..][..64].fill(w);
        let slots = if block == 0 && bank == 0 {
            tile(2 * even[0], -127);
            tile(2 * even[1], -127);
            &even[2..]
        } else {
            tile(0, -127);
            tile(2, -127);
            if bank == 0 { &even } else { &odd }
        };
        let (a, b) = pair(slots, c, block != 0);
        tile(block * 32 + bank + 2 * a, -127);
        tile(block * 32 + bank + 2 * b, 127);
    }
    let rules: &'static [Rule] = if block != 0 {
        &[
            Model,
            MidpointExchange,
            CarryToEnd,
            ResetEachBlock,
            ForwardInterior,
            Forward,
        ]
    } else if tiles > 32 {
        &[
            Model,
            MidpointExchange,
            ResetToFront,
            CarryToEnd,
            MoveToEdge,
            ForwardInterior,
            Forward,
        ]
    } else if even.len().div_ceil(2) <= 4 {
        // Moving the midpoint to the front only permutes the first three
        // contributions here. The fourth is the earliest observable rank.
        &[Model, MidpointExchange, Forward]
    } else {
        &[Model, ResetToFront, CarryToEnd, MidpointExchange, Forward]
    };
    Experiment {
        widths: Widths { w: 8, a: 16, o: 16 },
        inputs: order_inputs(rows),
        k,
        weights,
        params: vec![uniform(30, 1)],
    }
    .with_rules(
        CharFamily::N11,
        &format!("w4b_m{rows}_kt{tiles}_block{block}"),
        json!({
            "unproven_rule": "adjacent exchange versus moving the middle tile to an end",
            "block": block, "even_order": even, "odd_order": odd,
            "lanes": "two -127 tiles preload. Sweep consecutive -127,+127 pairs in the listed order. Skip two preload slots on reset. Bit 4 selects odd. Bit 5 reverses listed neighbors in block 0 or physical neighbors in later blocks."
        }),
        rules,
    )
}

fn interior(w: u8) -> CharCase {
    let step = positive_limit(w);
    let preload = 16384 - 4 * step as usize;
    let span = preload.div_ceil(step as usize).next_multiple_of(2048);
    let k = 2 * span + 2048;
    let slots = predicted_order(16, span / 2048 * 2);
    let mut weights = vec![0; 64 * k];
    for (c, lane) in weights.chunks_exact_mut(k).enumerate() {
        fill_sum(&mut lane[..span], preload, -step);
        fill_sum(&mut lane[span + 2048..], preload, step);
        // Spread each packed W2 quartet across four disjoint pairs. No
        // packed byte then mixes opposite signs from adjacent comparisons.
        let comparison = (c & !15) + (c % 4) * 4 + c / 4 % 4;
        let (a, b) = pair(&slots, comparison, true);
        let base = span + (c / 16 % 2) * 64;
        lane[base + 128 * a..][..16].fill(-step);
        lane[base + 128 * b..][..16].fill(step);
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
        "w4b_interior",
        json!({
            "unproven_rule": "order in both passes of an interior block with carry",
            "order": slots, "preload_k": span, "preload_abs": preload, "weight_abs": step,
            "lanes": "start at 4*(lane%4)+lane/4%4 in the listed order with 16 negative then 16 positive weights. Bit 4 selects odd. Bit 5 tests reversed physical neighbors."
        }),
        &[Model, MidpointExchange, CarryToEnd, ResetEachBlock, Forward],
    )
}

/// Opt-in rounding and accumulation-order follow-up probe suite.
pub fn generate_w4b_probe_suite() -> Vec<CharCase> {
    let mut cases = Vec::new();
    for (w, a) in [(8, 8), (4, 16)] {
        for o in [8, 16] {
            cases.push(rounding(Widths { w, a, o }));
        }
    }
    for tiles in (8..=32).step_by(2).chain([15, 17, 31]) {
        cases.push(order(4, tiles, 0));
    }
    for tiles in [16, 32] {
        for rows in [1, 64] {
            cases.push(order(rows, tiles, 0));
        }
    }
    for block in [0, 1] {
        cases.push(order(4, 64, block));
    }
    for w in [8, 4, 2] {
        cases.push(interior(w));
    }
    cases
}
