// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use n40c_quant::encode_post_mac_params_with_lut_64;
use serde_json::json;

use super::mac::{GemmData, Widths, encode_input, identity_weights, set_mac_activation};
use super::{CharCase, CharFamily, CharMode, vec_probe};
use crate::probes_a16::TileParamSpec;

const BIASES: [i32; 7] = [0, 1, -1, 1 << 22, -(1 << 22), -(1 << 23), (1 << 23) - 1];
const MULTS: [u16; 7] = [0, 1, 2, 32767, 32768, 32769, 65535];
const WIDTHS: [(u8, u8); 4] = [(8, 8), (8, 16), (16, 8), (16, 16)];

/// SplitMix64 supplies a stable sequence independent of the host and the compiler's RNG.
struct Samples(u64);

impl Samples {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((x ^ (x >> 31)) >> 32) as u32
    }
}

fn corner_cases(cases: &mut Vec<CharCase>, widths: Widths) {
    let family = CharFamily::N1;
    let hw_offset = if widths.o == 16 { 15 } else { 7 };
    let bases = [(hw_offset - 8).max(0), hw_offset + 8, hw_offset + 15];
    let rows = 16;
    cases.push(CharCase::new(
        family,
        format!("{}_corners", widths.label()),
        CharMode::Single,
        &[1],
        json!({"weight_bits": widths.w, "in_act_bits": widths.a, "out_act_bits": widths.o,
               "m": rows, "k": 64, "output_channels": 192, "bias_i24": BIASES,
               "multiplier_values": MULTS, "asymmetric_multipliers": true, "nibbles": [0, 15],
               "b496": bases, "exponent_min": bases[0] - hw_offset, "exponent_max": 30,
               "unproven_rule": "full FF44 bias, multiplier and exponent corner grid"}),
        move |id, _| {
            let mut params = Vec::new();
            for (tile, base) in bases.into_iter().enumerate() {
                let mut p = TileParamSpec::uniform(base as u8);
                for lane in 0..64 {
                    p.bias[lane] = BIASES[(lane + 2 * tile) % BIASES.len()];
                    let pos = (lane / 4 + tile) % MULTS.len();
                    let neg = (pos + 1 + lane % (MULTS.len() - 1)) % MULTS.len();
                    p.pm[lane] = MULTS[pos];
                    p.nm[lane] = MULTS[neg];
                    p.nibs[lane] = ((lane + 3 * tile) % 16) as u8;
                }
                params.extend(p.encode(0));
            }
            let stimuli = [
                -128, -127, -65, -64, -17, -9, -5, -1, 0, 1, 4, 5, 8, 9, 63, 127,
            ];
            GemmData {
                rows,
                k: 64,
                cols: 192,
                widths,
                mode: CharMode::Single,
                input: encode_input(rows, 64, widths.a, |r, c| stimuli[(r + c) % rows]),
                weights: identity_weights().repeat(3),
                params,
            }
            .compile(id)
        },
    ));

    let tie_inputs = [
        -13, -12, -11, -5, -4, -3, 3, 4, 5, 11, 12, 13, -128, 127, -1, 0,
    ];
    cases.push(CharCase::new(
        family,
        format!("{}_ties", widths.label()),
        CharMode::Single,
        &[1],
        json!({"weight_bits": widths.w, "in_act_bits": widths.a, "out_act_bits": widths.o,
               "m": rows, "k": 64, "output_channels": 64, "exponent": 3,
               "b496": hw_offset + 3, "nibble": 0, "bias_i24": 0,
               "accumulators": tie_inputs, "multipliers": [1, 65535],
               "unproven_rule": "signed ties with unequal gains at extreme multiplier values"}),
        move |id, _| {
            let mut p = TileParamSpec::uniform((hw_offset + 3) as u8);
            for i in 0..64 {
                (p.pm[i], p.nm[i]) = if i % 2 == 0 { (1, 65535) } else { (65535, 1) };
            }
            GemmData {
                rows,
                k: 64,
                cols: 64,
                widths,
                mode: CharMode::Single,
                input: encode_input(rows, 64, widths.a, |r, _| tie_inputs[r]),
                weights: identity_weights(),
                params: p.encode(0),
            }
            .compile(id)
        },
    ));
}

fn random_cases(cases: &mut Vec<CharCase>, widths: Widths) {
    let (rows, k, cols) = (64, 64, 512);
    for i in 0..32 {
        let seed = (u64::from(widths.w) << 24)
            | (u64::from(widths.a) << 16)
            | (u64::from(widths.o) << 8)
            | i;
        cases.push(CharCase::new(
            CharFamily::N2,
            format!("{}_seed{i:02}", widths.label()),
            CharMode::Single,
            &[1],
            json!({"weight_bits": widths.w, "in_act_bits": widths.a, "out_act_bits": widths.o,
                   "m": rows, "k": k, "output_channels": cols, "seed": seed,
                   "unproven_rule": "independently sampled asymmetric FF44 gains and exponents"}),
            move |id, _| {
                let mut rng = Samples(seed);
                let mut next = |row, col| {
                    let raw = rng.next();
                    // Include both low-amplitude values and full-range stimulus.
                    if widths.a == 16 && (row + col) % 2 == 0 {
                        i32::from(raw as i16).min(32639)
                    } else {
                        i32::from(raw as i8)
                    }
                };
                let mut values = Vec::with_capacity(rows * k);
                for row in 0..rows {
                    values.extend((0..k).map(|col| next(row, col)));
                }
                let input = encode_input(rows, k, widths.a, |r, c| values[r * k + c]);
                let limit = 1 << (widths.w - 1);
                let weights = (0..k * cols)
                    .map(|_| ((rng.next() & (2 * limit - 1)) as i32 - limit as i32) as i8)
                    .collect();
                let mut params = Vec::new();
                for _ in 0..cols / 64 {
                    let mut p = TileParamSpec::uniform((rng.next() % 39) as u8);
                    for lane in 0..64 {
                        let b = rng.next() as i32;
                        p.bias[lane] = if lane % 2 == 0 {
                            (b << 8) >> 8
                        } else {
                            i32::from(b as i16)
                        };
                        p.pm[lane] = rng.next() as u16;
                        p.nm[lane] = rng.next() as u16;
                        p.nibs[lane] = (rng.next() & 15) as u8;
                    }
                    params.extend(p.encode(0));
                }
                GemmData {
                    rows,
                    k,
                    cols,
                    widths,
                    mode: CharMode::Single,
                    weights,
                    input,
                    params,
                }
                .compile(id)
            },
        ));
    }
}

fn saturation_cases(cases: &mut Vec<CharCase>) {
    for k in [256usize, 384, 1024, 2048, 4096] {
        let widths = Widths { w: 8, a: 16, o: 16 };
        let offsets = [127, 128, 129, 130, 131, 143, 159, 191];
        cases.push(CharCase::new(
            CharFamily::N3, format!("a16_i30_k{k}"), CharMode::Single, &[1],
            json!({"weight_bits": 8, "in_act_bits": 16, "out_act_bits": 16,
                   "m": 4, "k": k, "output_channels": 64, "input_values": [-32768, 32639],
                   "weight_values": [-127, 127], "first_run_lengths": offsets,
                   "sign_orders": ["positive_then_negative", "negative_then_positive"], "b496": 33,
                   "unproven_rule": "i30 saturation and cancellation at swept within-pass offsets"}),
            move |id, _| {
                let input = encode_input(4, k, 16, |row, col| {
                    if row == 0 || (row >= 2 && (row + col / 64).is_multiple_of(2)) {
                        32639
                    } else { -32768 }
                });
                let mut weights = vec![0; 64 * k];
                for lane in 0..64 {
                    let split = offsets[lane % offsets.len()];
                    let first = if (lane / offsets.len()) % 2 == 0 { 127 } else { -127 };
                    for col in 0..k {
                        let tile = col / 64;
                        let chunk_start = tile / 32 * 32;
                        let chunk_tiles = (k / 64 - chunk_start).min(32);
                        let within = tile - chunk_start;
                        let order = chunk_start + within / 2 + (within % 2) * chunk_tiles.div_ceil(2);
                        let position = order * 64 + col % 64;
                        weights[lane * k + col] = if position < split {
                            first
                        } else if position < 2 * split || (lane / 16) % 2 == 1 {
                            -first
                        } else if position % 2 == 0 { first } else { -first };
                    }
                }
                let mut p = TileParamSpec::uniform(33);
                p.pm.fill(1);
                p.nm.fill(1);
                GemmData { rows: 4, k, cols: 64, widths, mode: CharMode::Single,
                           weights, input, params: p.encode(0) }.compile(id)
            },
        ));
    }
}

fn activation_cases(cases: &mut Vec<CharCase>) {
    // The bias selects a 64-value window, while identity weights route each row's 0..63.
    // Each lane observes the complete input domain for each of the four hardware table selectors.
    let seed = 0x4d4c_4131_3030;
    for selector in 0..4u8 {
        for block in 0..4 {
            let bias = -128 + 64 * block;
            cases.push(CharCase::new(
                CharFamily::N4,
                format!("pwl_table{selector}_bin{block}"),
                CharMode::Single,
                &[1],
                json!({"operation": "inline_pwl", "mac_flag": 3, "selector": selector, "seed": seed,
                       "m": 64, "k": 64, "output_channels": 64, "weight_bits": 8,
                       "in_act_bits": 8, "out_act_bits": 8, "bias": bias,
                       "pre_activation_min": bias, "pre_activation_max": bias + 63,
                       "intercept_q2_range": [-512, 511], "slope_range": [-32, 31],
                       "unproven_rule": "inline PWL extreme Q2 coefficients across all bins"}),
                move |id, _| {
                    let mut rng = Samples(seed);
                    let mut tables = [[(0, 0); 16]; 4];
                    for (t, table) in tables.iter_mut().enumerate() {
                        for (bin, point) in table.iter_mut().enumerate() {
                            *point = match (t + bin) % 4 {
                                0 => (-512, 31),
                                1 => (511, -32),
                                _ => (
                                    (rng.next() % 1024) as i16 - 512,
                                    (rng.next() % 64) as i8 - 32,
                                ),
                            };
                        }
                    }
                    let params = encode_post_mac_params_with_lut_64(
                        &[bias; 64],
                        &[32768; 64],
                        &[32768; 64],
                        &[0; 64],
                        22,
                        &[selector; 64],
                        &tables,
                    );
                    let (mut n40, input) = GemmData {
                        rows: 64,
                        k: 64,
                        cols: 64,
                        widths: Widths { w: 8, a: 8, o: 8 },
                        mode: CharMode::Single,
                        weights: identity_weights(),
                        input: encode_input(64, 64, 8, |r, _| r as i32),
                        params,
                    }
                    .compile(id)?;
                    set_mac_activation(&mut n40, 3)?;
                    Ok((n40, input))
                },
            ));
        }
    }
    for o in [8, 16] {
        let widths = Widths { w: 8, a: 8, o };
        let mut meta = json!({"operation": "relu", "mac_flag": 1, "m": 4, "k": 64,
                              "output_channels": 64, "weight_bits": 8, "in_act_bits": 8,
                              "out_act_bits": o, "input_range": [-128, 127]});
        if o == 16 {
            meta["unproven_rule"] = json!("fused ReLU with O16 output");
        }
        cases.push(CharCase::new(
            CharFamily::N4,
            format!("relu_o{o}"),
            CharMode::Single,
            &[1],
            meta,
            move |id, _| {
                let (mut n40, input) = GemmData {
                    rows: 4,
                    k: 64,
                    cols: 64,
                    widths,
                    mode: CharMode::Single,
                    weights: identity_weights(),
                    input: encode_input(4, 64, 8, |r, c| (r * 64 + c) as i32 - 128),
                    params: TileParamSpec::uniform(widths.unity_base()).encode(0),
                }
                .compile(id)?;
                set_mac_activation(&mut n40, 1)?;
                Ok((n40, input))
            },
        ));
    }
}

fn weight_cases(cases: &mut Vec<CharCase>) {
    for w in [4, 2] {
        let widths = Widths { w, a: 8, o: 8 };
        let radix = 1usize << w;
        for value in 0..radix {
            cases.push(CharCase::new(
                CharFamily::N5,
                format!("w{w}_code{value}"),
                CharMode::Single,
                &[1],
                json!({"weight_bits": w, "in_act_bits": 8, "out_act_bits": 8, "k": 128, "m": 128,
                       "output_channels": 64, "code_rotation": value, "k_interleave": [0, 1],
                       "packed_lane_positions": 8 / w, "one_hot_inputs": true}),
                move |id, _| {
                    let weights = (0..64 * 128)
                        .map(|i| {
                            let raw = (value + (i / 128) + (i % 128) * 3) % radix;
                            ((raw ^ (radix / 2)) as i8) - (radix / 2) as i8
                        })
                        .collect();
                    GemmData {
                        rows: 128,
                        k: 128,
                        cols: 64,
                        widths,
                        mode: CharMode::Single,
                        weights,
                        input: encode_input(128, 128, 8, |r, c| i32::from(r == c)),
                        params: TileParamSpec::uniform(22).encode(0),
                    }
                    .compile(id)
                },
            ));
        }
        cases.push(CharCase::new(
            CharFamily::N5,
            format!("w{w}_one_hot"),
            CharMode::Single,
            &[1],
            json!({"weight_bits": w, "in_act_bits": 8, "out_act_bits": 8,
                   "k": 256, "m": 64, "output_channels": 64, "k_interleave": [0, 2, 1, 3],
                   "one_hot_inputs": true, "one_hot_weights": true}),
            move |id, _| {
                let mut weights = vec![0; 256 * 64];
                for lane in 0..64 {
                    weights[lane * 256 + (lane % 4) * 64 + lane] =
                        if lane % 2 == 0 { 1 } else { -(radix as i8) / 2 };
                }
                GemmData {
                    rows: 64,
                    k: 256,
                    cols: 64,
                    widths,
                    mode: CharMode::Single,
                    weights,
                    input: encode_input(64, 256, 8, |r, c| i32::from(c == (r % 4) * 64 + r)),
                    params: TileParamSpec::uniform(22).encode(0),
                }
                .compile(id)
            },
        ));
    }
}

fn plane_cases(cases: &mut Vec<CharCase>) {
    let stride = 128 * 64;
    for i in 0..65536 / stride {
        let start = i * stride;
        let mut meta = json!({"weight_bits": 8, "in_act_bits": 16, "out_act_bits": 16,
                              "m": 128, "k": 64, "output_channels": 64,
                              "pair_encoding": "signed high and low byte bit patterns",
                              "pair_index_start": start, "pair_count": stride});
        if (start..start + stride).contains(&0x8080) {
            meta["unproven_rule"] = json!("raw S8S8 pairs below the canonical signed-16 range");
        }
        cases.push(CharCase::new(
            CharFamily::N6,
            format!("a16_pairs{i}"),
            CharMode::Single,
            &[1],
            meta,
            move |id, _| {
                let mut input = Vec::with_capacity(2 * stride);
                for row in 0..128 {
                    let base = start + row * 64;
                    input.extend((base..base + 64).map(|pair| (pair >> 8) as u8));
                    input.extend((base..base + 64).map(|pair| pair as u8));
                }
                GemmData {
                    rows: 128,
                    k: 64,
                    cols: 64,
                    widths: Widths { w: 8, a: 16, o: 16 },
                    mode: CharMode::Single,
                    weights: identity_weights(),
                    input,
                    params: TileParamSpec::uniform(30).encode(0),
                }
                .compile(id)
            },
        ));
    }
}

pub(super) fn add_cases(family: CharFamily, cases: &mut Vec<CharCase>) {
    match family {
        CharFamily::N1 | CharFamily::N2 => {
            for w in [8, 4] {
                for (a, o) in WIDTHS {
                    let widths = Widths { w, a, o };
                    if family == CharFamily::N1 {
                        corner_cases(cases, widths);
                    } else {
                        random_cases(cases, widths);
                    }
                }
            }
        }
        CharFamily::N3 => saturation_cases(cases),
        CharFamily::N4 => activation_cases(cases),
        CharFamily::N5 => weight_cases(cases),
        CharFamily::N6 => plane_cases(cases),
        CharFamily::N7 => vec_probe::add_numerics_cases(cases),
        _ => unreachable!(),
    }
}
