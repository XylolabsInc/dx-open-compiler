// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Numerics discriminator carriers (N8-N12). Each row broadcasts one input so the scalar model
//! can use the original signed weight rows, independently of packing, DMA and VM execution.

mod predict;
mod w4b;
mod w4c;

pub use w4b::generate_w4b_probe_suite;
pub use w4c::generate_w4c_probe_suite;

use serde_json::{Value, json};

use super::mac::{GemmData, Widths, encode_input, identity_weights};
use super::{CharCase, CharFamily, CharMode};
use crate::probes_a16::TileParamSpec;
use predict::Rule;

struct Experiment {
    widths: Widths,
    inputs: &'static [i32],
    k: usize,
    weights: Vec<i8>,
    params: Vec<TileParamSpec>,
}

impl Experiment {
    fn case(self, family: CharFamily, name: &str, meta: Value) -> CharCase {
        self.with_rules(family, name, meta, Rule::candidates(family))
    }

    fn with_rules(
        self,
        family: CharFamily,
        name: &str,
        mut meta: Value,
        rules: &'static [Rule],
    ) -> CharCase {
        let widths = self.widths;
        let rows = self.inputs.len();
        let cols = self.params.len() * 64;
        meta["weight_bits"] = json!(widths.w);
        meta["in_act_bits"] = json!(widths.a);
        meta["out_act_bits"] = json!(widths.o);
        meta["m"] = json!(rows);
        meta["k"] = json!(self.k);
        meta["output_channels"] = json!(cols);
        meta["input_values"] = json!(self.inputs);
        meta["b496"] = json!(self.params.iter().map(|p| p.b496_d0).collect::<Vec<_>>());
        meta["candidates"] = json!(rules);
        CharCase::with_predictions(
            family,
            format!("{}_{name}", widths.label()),
            CharMode::Single,
            &[1],
            meta,
            move |id, _| {
                let predictions = rules.iter().map(|&rule| self.predict(rule)).collect();
                let (n40, raw) = GemmData {
                    rows,
                    k: self.k,
                    cols,
                    widths,
                    mode: CharMode::Single,
                    input: encode_input(rows, self.k, widths.a, |r, _| self.inputs[r]),
                    weights: self.weights.clone(),
                    params: self.params.iter().flat_map(|p| p.encode(0)).collect(),
                }
                .compile(id)?;
                Ok((n40, raw, predictions))
            },
        )
    }
}

fn uniform(base: u8, gain: u16) -> TileParamSpec {
    let mut p = TileParamSpec::uniform(base);
    p.pm.fill(gain);
    p.nm.fill(gain);
    p
}

// A row of -32768 reaches the i30 boundary at a weight sum of +/-16384.
fn fill_sum(weights: &mut [i8], sum: usize, step: i8) {
    let mag = usize::from(step.unsigned_abs());
    weights[..sum / mag].fill(step);
    if !sum.is_multiple_of(mag) {
        weights[sum / mag] = step.signum() * (sum % mag) as i8;
    }
}

fn positive_limit(w: u8) -> i8 {
    ((1u8 << (w - 1)) - 1) as i8
}

fn bias_case(w: u8, o: u8) -> CharCase {
    let widths = Widths { w, a: 16, o };
    let limit = positive_limit(w);
    let sums = [16383usize, 16384, 16385, 16896];
    let biases = [-8388608, -8388607, -65537, -1, 0, 65536, 8388606, 8388607];
    let k = sums[3].div_ceil(limit as usize).next_multiple_of(64);
    let mut weights = vec![0; 64 * k];
    let mut p = uniform(30, 1);
    for (c, lane) in weights.chunks_exact_mut(k).enumerate() {
        let step = if c < 32 { limit } else { -limit };
        fill_sum(lane, sums[c / 8 % 4], step);
        p.bias[c] = biases[c % 8];
    }
    Experiment {
        widths,
        inputs: &[-32768, 32639, -32767, 0],
        k,
        weights,
        params: vec![p],
    }
    .case(
        CharFamily::N8,
        "i24",
        json!({
            "unproven_rule": "bias after i30 saturation, with or without a second clamp",
            "bias_i24": biases, "weight_sums_abs": sums, "weight_step": limit, "multiplier": 1,
            "lanes": "OC%8 bias, OC/8%4 sum, OC>=32 negates weights"
        }),
    )
}

const SHIFT_INPUTS: &[i32] = &[-128, -65, -5, -3, -2, -1, 0, 1, 2, 3, 5, 7, 15, 63, 65, 127];

fn shift_case(widths: Widths) -> CharCase {
    let d = widths.o - 1;
    let bases = [0, d - 1, d + 15, d + 23, d + 31, d + 63, 126, 127];
    let gains = [1, 2, 32768, 65535];
    let biases = [0, 0, 8388607, -8388608];
    let mut params = Vec::new();
    for base in bases {
        let mut p = uniform(base, 1);
        for c in 0..64 {
            p.nibs[c] = (c % 16) as u8;
            p.bias[c] = biases[c / 16];
            p.pm[c] = gains[c / 16];
            p.nm[c] = gains[c / 16];
        }
        params.push(p);
    }
    Experiment {
        widths,
        inputs: SHIFT_INPUTS,
        k: 64,
        weights: identity_weights().repeat(bases.len()),
        params,
    }
    .case(
        CharFamily::N9,
        "shifts",
        json!({
            "unproven_rule": "shift floor and counter width at 31/32, 63/64 and the top of the FF44 field",
            "bias_i24": biases, "multipliers": gains, "lanes": "lane%16 nibble, lane/16 bias and gain"
        }),
    )
}

fn rail_case(w: u8, a: u8) -> CharCase {
    let widths = Widths { w, a, o: 16 };
    let edges = [
        -32896, -32769, -32768, -32767, -129, -128, -127, -1, 0, 127, 128, 129, 32638, 32639,
        32640, 32767,
    ];
    let scales = [(15, 1), (16, 1), (30, 32768), (31, 32768)];
    let mut params = Vec::new();
    for (base, gain) in scales {
        let mut p = uniform(base, gain);
        let inverse_scale = (1 << (base - 15)) / i32::from(gain);
        for c in 0..64 {
            p.bias[c] = edges[c % 16] * inverse_scale + (c / 16) as i32 - 2;
        }
        params.push(p);
    }
    Experiment {
        widths,
        inputs: &[-5, -3, -2, -1, 0, 1, 2, 3],
        k: 64,
        weights: identity_weights().repeat(scales.len()),
        params,
    }
    .case(
        CharFamily::N10,
        "rails",
        json!({
            "unproven_rule": "O16 clipping, signed low byte carry and half ties at both rails",
            "edges": edges, "base_gain": scales, "bias": "edge[lane%16] / scale + lane/16 - 2"
        }),
    )
}

fn order_inputs(rows: usize) -> &'static [i32] {
    match rows {
        1 => &[-32768],
        4 => &[-32768, 32639, 30000, 0],
        64 => &[-32768; 64],
        _ => unreachable!(),
    }
}

fn order_case(rows: usize, tiles: usize) -> CharCase {
    let widths = Widths { w: 8, a: 16, o: 16 };
    let k = tiles * 64;
    let mut weights = vec![0; 64 * k];
    let even = tiles.div_ceil(2);
    let odd = tiles / 2;
    for (c, lane) in weights.chunks_exact_mut(k).enumerate() {
        let first = if c < 32 { -127 } else { 127 };
        if c % 32 >= 16 && even >= 4 {
            // Rotate +++- through the first pass. Saturation is visible only
            // when the negative contribution follows all three positive ones.
            for offset in 0..4 {
                let start = ((c % 16 + offset) % even) * 128;
                lane[start..start + 64].fill(if offset == 3 { -first } else { first });
            }
            continue;
        }
        // Two even tiles leave 128 weight units of headroom. The next two
        // nonzero tiles have opposite signs. Only their relative order matters.
        lane[..64].fill(first);
        lane[128..192].fill(first);
        let i = c % 16 % odd;
        let j = (i + 1) % odd;
        lane[(2 * i + 1) * 64..(2 * i + 2) * 64].fill(first);
        lane[(2 * j + 1) * 64..(2 * j + 2) * 64].fill(-first);
    }
    Experiment {
        widths,
        inputs: order_inputs(rows),
        k,
        weights,
        params: vec![uniform(30, 1)],
    }
    .case(
        CharFamily::N11,
        &format!("order_m{rows}_kt{tiles}"),
        json!({
            "unproven_rule": "cyclic start and direction of the A16 pass reduction",
            "even_tiles": even, "odd_tiles": odd, "weight_abs": 127, "multiplier": 1,
            "lanes": "lane%16 sets the slot. Bit 5 negates weights.",
            "pattern": "Bit 4 sweeps +++- in the even pass if it fits. Otherwise preload two even tiles then cancel adjacent odd slots."
        }),
    )
}

fn crossing_case(w: u8, o: u8) -> CharCase {
    let widths = Widths { w, a: 16, o };
    let step = positive_limit(w);
    let prefix = 16384 - 4 * step as usize;
    // A whole number of 32-tile blocks before and after the crossing block.
    // Cancel the preload as well, so even O8 can observe a single lost product.
    let span = prefix.div_ceil(step as usize).next_multiple_of(2048);
    let k = 2 * span + 2048;
    let lengths = [5, 6, 7, 8, 12, 16, 24, 32];
    // Include the two candidate wrap points and a pair spanning slots 15 and 0.
    let slots = [0, 8, 12, 15, 4, 8, 12, 15];
    let mut weights = vec![0; 64 * k];
    for (c, lane) in weights.chunks_exact_mut(k).enumerate() {
        let sign = if c % 16 < 8 { -step } else { step };
        fill_sum(&mut lane[..span], prefix, sign);
        fill_sum(&mut lane[span + 2048..], prefix, -sign);
        let n = lengths[c % 8];
        let block = &mut lane[span..span + 2048];
        let (a, b) = match c / 16 {
            0 => (0, n), // Same 64-IC dot.
            1 => {
                let slot = slots[c % 8];
                (slot * 128, ((slot + 1) % 16) * 128)
            }
            2 => (0, 64), // Even then odd pass.
            _ => (64, 0), // Opposite order, no overflow.
        };
        block[a..a + n].fill(sign);
        block[b..b + n].fill(-sign);
    }
    Experiment {
        widths,
        inputs: &[-32768, 32639],
        k,
        weights,
        params: vec![uniform(o - 1 + 15, 1)],
    }
    .case(
        CharFamily::N12,
        "cross",
        json!({
            "unproven_rule": "low-bit i30 crossing inside a tile, across tiles and across passes",
            "weight_abs": step, "preload_abs": prefix, "preload_k": span,
            "run_lengths": lengths, "even_slots": slots, "exponent": 15, "multiplier": 1,
            "lanes": "OC/16 selects same tile, next even tile, next pass, control. Bit 3 negates weights"
        }),
    )
}

pub(super) fn add_cases(family: CharFamily, cases: &mut Vec<CharCase>) {
    match family {
        CharFamily::N8 => {
            for w in [8, 4, 2] {
                for o in [8, 16] {
                    cases.push(bias_case(w, o));
                }
            }
        }
        CharFamily::N9 | CharFamily::N10 => {
            for w in [8, 4] {
                for a in [8, 16] {
                    if family == CharFamily::N10 {
                        cases.push(rail_case(w, a));
                    } else {
                        for o in [8, 16] {
                            cases.push(shift_case(Widths { w, a, o }));
                        }
                    }
                }
            }
        }
        CharFamily::N11 => {
            for tiles in 4..=32 {
                cases.push(order_case(4, tiles));
            }
            for rows in [1, 64] {
                for tiles in [4, 6, 8, 10, 16, 24, 32] {
                    cases.push(order_case(rows, tiles));
                }
            }
        }
        CharFamily::N12 => {
            for w in [8, 4, 2] {
                for o in [8, 16] {
                    cases.push(crossing_case(w, o));
                }
            }
        }
        _ => unreachable!(),
    }
}
