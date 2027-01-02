// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! INT8/INT4 quantization engine, PCIe NPU card native tensor/parameter packers, and llama.cpp
//! importance matrices.

pub mod imatrix;
pub mod math;
pub mod pack;
pub mod quantize;
mod w4_hessian;

pub use math::PortableMath;
pub use pack::*;
pub use quantize::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn w2_linear_packing_matches_the_expanded_tiles() {
        for (oc, ic) in [(1, 1), (67, 79), (131, 2131)] {
            let q: Vec<_> = (0..oc * ic).map(|i| (i % 17) as i8 - 8).collect();
            for interleave in [false, true] {
                let tiles = pack_weights_npu40_int8(&q, oc, ic, 1, 1, interleave);
                let expected: Vec<_> = tiles
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|codes| {
                        let [a, b, c, d] = codes
                            .map(|code| ((code.reverse_bits() as i8).clamp(-2, 1) as u8) & 3);
                        (a | (b << 2) | (c << 4) | (d << 6)).reverse_bits()
                    })
                    .collect();
                assert_eq!(
                    pack_weights_npu40_int2_with_interleave(&q, oc, ic, 1, 1, interleave),
                    expected
                );
            }
        }
    }

    #[test]
    fn w6_codes_split_into_w4_and_w2_planes() {
        assert_eq!(qbounds_for_bits(6), (-34.0, 29.0));
        assert_eq!(qmax_for_bits(6), 29.0);
        for c in NPU40_W6_QMIN..=NPU40_W6_QMAX {
            let (h, l) = split_w6_code(c);
            assert!((-8..=7).contains(&h), "c={c} h={h}");
            assert!((-2..=1).contains(&l), "c={c} l={l}");
            assert_eq!(
                i32::from(h) * NPU40_W6_PLANE_FACTOR + i32::from(l),
                i32::from(c)
            );
            assert_eq!(i32::from(h), (i32::from(c) + 2).div_euclid(4));
        }
        assert_eq!(4 * NPU40_W6_A16_CODE_MAX, 32_636);
        const { assert!(4 * NPU40_W6_A16_CODE_MAX <= NPU40_A16_MAX) };
        const { assert!(-4 * NPU40_W6_A16_CODE_MAX >= NPU40_A16_MIN) };
    }

    #[test]
    fn w6_pack_is_w4_plane_then_w2_plane_per_oc_block_and_roundtrips() {
        // OC = 130 pads the last block; K = 4224 (66 tiles) spans three 32-tile super-tiles.
        for (oc, ic) in [(130usize, 4224usize), (64, 128), (192, 256)] {
            let q: Vec<i8> = (0..oc * ic)
                .map(|i| ((i * 37 + i / 7) % 64) as i8 + NPU40_W6_QMIN)
                .collect();
            let packed = pack_weights_npu40_w6_with_interleave(&q, oc, ic, true);
            let (h, l) = split_w6_planes(&q);
            let hp = pack_weights_npu40_int4_with_interleave(&h, oc, ic, 1, 1, true);
            let lp = pack_weights_npu40_int2_with_interleave(&l, oc, ic, 1, 1, true);
            let kt = ic.div_ceil(64);
            let (hb, lb) = (kt * 2048, kt * 1024);
            assert_eq!(packed.len(), oc.div_ceil(64) * kt * 3072);
            for ob in 0..oc.div_ceil(64) {
                let blk = &packed[ob * (hb + lb)..(ob + 1) * (hb + lb)];
                assert_eq!(
                    &blk[..hb],
                    &hp[ob * hb..(ob + 1) * hb],
                    "W4 plane block {ob}"
                );
                assert_eq!(
                    &blk[hb..],
                    &lp[ob * lb..(ob + 1) * lb],
                    "W2 plane block {ob}"
                );
            }
            let (uh, ul) = unpack_weights_npu40_w6_planes(&packed, oc, ic, true).unwrap();
            assert_eq!((uh, ul), (h.clone(), l.clone()));
            assert!(unpack_weights_npu40_w6_planes(&packed[1..], oc, ic, true).is_none());
            // The guard norm covers the W4-plane partial sums and the composite codes.
            let bound = max_weight_row_l2_w6(&h, &l, oc, ic);
            for (r, (hr, lr)) in h.chunks_exact(ic).zip(l.chunks_exact(ic)).enumerate() {
                let sq_c: i64 = hr
                    .iter()
                    .zip(lr)
                    .map(|(&a, &b)| (4 * i64::from(a) + i64::from(b)).pow(2))
                    .sum();
                let sq_h: i64 = hr.iter().map(|&a| (4 * i64::from(a)).pow(2)).sum();
                assert!((sq_c.max(sq_h) as f32).sqrt() <= bound * 1.0001, "row {r}");
            }
        }
    }

    #[test]
    fn w4_gptq_emits_minus_eight_only_with_full_range() {
        let weights = [-8.0, 7.0];
        let activations = [vec![1.0, 0.0], vec![0.0, 1.0]];
        for inputs in [activations.as_slice(), &[]] {
            let symmetric =
                quantize_gptq_from_activations(&weights, 1, 2, inputs, 4, 0.01, true, 32);
            assert!(symmetric.qdata.iter().all(|code| (-7..=7).contains(code)));

            let full = quantize_gptq_from_activations_with_w4_options(
                &weights,
                1,
                2,
                inputs,
                4,
                0.01,
                true,
                32,
                W4GptqOptions {
                    full_range: true,
                    ..Default::default()
                },
            );
            assert_eq!(full.qdata, [-8, 7]);
            assert_eq!(full.scales, [1.0]);
            let packed = pack_weights_npu40_int4(&full.qdata, 1, 2, 1, 1);
            assert_eq!(unpack_weights_npu40_int4(&packed, 1, 2, 1, 1), full.qdata);
        }
    }

    #[test]
    fn w6_packing_clamps_codes_and_pads_partial_tiles_in_both_bank_orders() {
        for (oc, ic) in [(0, 64), (7, 0), (1, 1), (67, 129), (70, 34 * 64 + 5)] {
            let q: Vec<_> = (0..oc * ic).map(|i| (i * 89 + i / 11) as i8).collect();
            for interleave in [false, true] {
                let bytes = pack_weights_npu40_w6_with_interleave(&q, oc, ic, interleave);
                let mut expected = Vec::new();
                for block in q.chunks((64 * ic).max(1)) {
                    let (h, l) = split_w6_planes(block);
                    let n = block.len() / ic;
                    expected.extend(pack_weights_npu40_int4_with_interleave(
                        &h, n, ic, 1, 1, interleave,
                    ));
                    expected.extend(pack_weights_npu40_int2_with_interleave(
                        &l, n, ic, 1, 1, interleave,
                    ));
                }
                assert_eq!(bytes, expected);
                let unpacked = unpack_weights_npu40_w6_planes(&bytes, oc, ic, interleave);
                assert_eq!(unpacked.unwrap(), split_w6_planes(&q));
            }
        }
    }

    #[test]
    fn w6_quantizers_stay_inside_the_plane_code_range() {
        let (oc, k) = (8usize, 256usize);
        let w: Vec<f32> = (0..oc * k)
            .map(|i| ((i * 2654435761usize) % 1000) as f32 / 500.0 - 1.0)
            .collect();
        let acts: Vec<Vec<f32>> = (0..32)
            .map(|t| {
                (0..k)
                    .map(|j| (((t * 31 + j * 17) % 97) as f32) / 48.0 - 1.0)
                    .collect()
            })
            .collect();
        for qw in [
            quantize_per_channel_minmax(&w, oc, k, 6),
            quantize_per_channel_mse(&w, oc, k, 6),
            quantize_gptq_from_activations(&w, oc, k, &acts, 6, 0.01, true, 128),
        ] {
            assert!(
                qw.qdata
                    .iter()
                    .all(|&c| (NPU40_W6_QMIN..=NPU40_W6_QMAX).contains(&c))
            );
            assert!(
                qw.qdata.iter().any(|&c| !(-8..=7).contains(&c)),
                "uses more than W4 range"
            );
        }
        // Min-max takes its scale base from qmax = 29.
        let mm = quantize_per_channel_minmax(&w, oc, k, 6);
        let amax = w[..k].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        assert_eq!(mm.scales[0], (amax / 29.0).max(1e-8));
    }

    #[test]
    fn full_w4_range_leaves_w2_and_w8_gptq_unchanged() {
        let weights = [-8.1, 7.3, 4.5, -3.2];
        let inputs = [vec![1.0, 2.0], vec![0.5, -1.0]];
        for bits in [2, 8] {
            let baseline =
                quantize_gptq_from_activations(&weights, 2, 2, &inputs, bits, 0.01, true, 32);
            let full_w4 = quantize_gptq_from_activations_with_w4_options(
                &weights,
                2,
                2,
                &inputs,
                bits,
                0.01,
                true,
                32,
                W4GptqOptions {
                    full_range: true,
                    wide_hessian: true,
                },
            );
            assert_eq!(full_w4.qdata, baseline.qdata);
            assert_eq!(full_w4.scales, baseline.scales);
        }
    }

    #[test]
    fn wide_w4_gptq_propagates_error_across_the_input() {
        let k = 2050;
        let mut weights = vec![0.0; k];
        weights[0] = 0.44;
        weights[1] = 7.0;
        weights[2] = -7.0;
        weights[k - 1] = 0.39;

        let mut inputs = vec![vec![0.0; k]; 4];
        inputs[0][0] = 1.0;
        inputs[0][k - 1] = 1.0;
        inputs[1][0] = -1.0;
        inputs[1][k - 1] = -1.0;
        inputs[2][1] = 4.0;
        inputs[3][2] = 4.0;

        let q = quantize_gptq_from_activations_with_w4_options(
            &weights,
            1,
            k,
            &inputs,
            4,
            0.01,
            false,
            256,
            W4GptqOptions {
                wide_hessian: true,
                ..Default::default()
            },
        );
        assert_eq!(q.qdata[0], 0);
        assert_eq!(q.qdata[k - 1], 1);
    }

    #[test]
    fn o16_tile_widening_rounds_half_up_and_refuses_unsupported_factors() {
        let tile_with = |base: u8, m0: u16, m1: u16| {
            let mut t = vec![0u8; 512];
            for (lane, m) in [(0usize, m0), (1, m1)] {
                for (lo, hi) in [(192, 256), (320, 384)] {
                    t[lo + lane] = (m & 0xff) as u8;
                    t[hi + lane] = (m >> 8) as u8;
                }
            }
            t[NPU40_POST_MAC_BASE_SHIFT_OFF] = base;
            t
        };
        let m = |t: &[u8], lane: usize| u16::from(t[192 + lane]) | (u16::from(t[256 + lane]) << 8);
        // Room: base + log2.
        let mut t = tile_with(40, 49153, 3);
        assert_eq!(widen_o16_param_tile(&mut t, 2), Ok(false));
        assert_eq!((t[NPU40_POST_MAC_BASE_SHIFT_OFF], m(&t, 0), m(&t, 1)), (42, 49153, 3));
        // No room: halve with odd multipliers rounding half up (49153 / 2 = 24576.5 -> 24577).
        let mut t = tile_with(63, 49153, 6);
        assert_eq!(widen_o16_param_tile(&mut t, 1), Ok(true));
        assert_eq!((t[NPU40_POST_MAC_BASE_SHIFT_OFF], m(&t, 0), m(&t, 1)), (63, 24577, 3));
        // Partial room: base 62 takes 1 of the 2, the multipliers halve for the rest.
        let mut t = tile_with(62, 49154, 6);
        assert_eq!(widen_o16_param_tile(&mut t, 2), Ok(true));
        assert_eq!((t[NPU40_POST_MAC_BASE_SHIFT_OFF], m(&t, 0), m(&t, 1)), (63, 24577, 3));
        // The lane shift limits the raise the same way: nibble 15 at base 47 has room for 1.
        let mut t = tile_with(47, 49152, 6);
        t[448] = 0xf0;
        assert_eq!(widen_o16_param_tile(&mut t, 2), Ok(true));
        assert_eq!((t[NPU40_POST_MAC_BASE_SHIFT_OFF], m(&t, 0), m(&t, 1)), (48, 24576, 3));
        // A nonzero multiplier that would round to zero.
        let mut t = tile_with(63, 49152, 1);
        assert!(
            widen_o16_param_tile(&mut t, 2)
                .unwrap_err()
                .contains("rounds to zero")
        );
        // A divided multiplier more than 1/64 off is refused, and the tile is left unchanged:
        // 3 / 4 rounds to 1 (+33 %); 65 / 2 rounds to 33 (+1.5 %) and passes.
        let mut t = tile_with(63, 49152, 3);
        let before = t.clone();
        let e = widen_o16_param_tile(&mut t, 2).unwrap_err();
        assert!(e.contains("lane 1") && e.contains("lower headroom"), "{e}");
        assert_eq!(t, before);
        let mut t = tile_with(63, 49152, 65);
        assert_eq!(widen_o16_param_tile(&mut t, 1), Ok(true));
        assert_eq!(m(&t, 1), 33);
        let mut t = tile_with(63, 49152, 63);
        assert!(widen_o16_param_tile(&mut t, 1).is_err());
        // Unsupported factors are errors, never a shift overflow.
        for bad in [3u8, 33, 255] {
            let mut t = tile_with(80, 49152, 49152);
            assert!(widen_o16_param_tile(&mut t, bad).is_err(), "{bad}");
        }
        // The input must already be inside the limits: bit 7 or 6 of the base, or a lane shift
        // above 48, is refused instead of widened.
        for (base, nib) in [(0x80u8, 0u8), (0x40, 0), (49, 0xf0)] {
            let mut t = tile_with(base, 49152, 49152);
            t[448] = nib;
            let before = t.clone();
            assert!(widen_o16_param_tile(&mut t, 2).is_err(), "0x{base:02x}");
            assert!(
                widen_o16_param_tile(&mut t, 0).is_err(),
                "0x{base:02x} at H=1"
            );
            assert_eq!(t, before);
        }
        // The limit check.
        assert!(check_o16_param_tile(&tile_with(63, 1, 1)).is_ok());
        assert!(check_o16_param_tile(&tile_with(64, 1, 1)).is_err());
        let mut t = tile_with(49, 1, 1);
        t[448] = 0xf0;
        assert!(check_o16_param_tile(&t).unwrap_err().contains("exceeds 48"));
    }

    #[test]
    fn o16_min_active_exp_ignores_lanes_without_a_multiplier() {
        let mut t = vec![0u8; 512];
        t[NPU40_POST_MAC_BASE_SHIFT_OFF] = 12;
        assert_eq!(o16_tile_min_active_exp(&t), None);
        // Rev2 MSB-first nibbles: even lane in [7:4], odd lane in [3:0].
        // Lane 3 (odd): nibble 2, multiplier 1 -> 12 + 2 - 15 = -1; lane 4 (even): nibble 9 -> 6.
        t[448 + 1] = 2;
        t[192 + 3] = 1;
        t[448 + 2] = 9 << 4;
        t[320 + 4] = 1;
        assert_eq!(o16_tile_min_active_exp(&t), Some(-1));
        assert!(check_o16_param_tile(&t).is_ok());
    }

    #[test]
    fn o8_tiles_need_a_six_bit_base_and_lane_shifts_up_to_48() {
        let mut t = vec![0u8; 512];
        t[NPU40_POST_MAC_BASE_SHIFT_OFF] = 55;
        assert!(check_o8_param_tile(&t).is_ok());
        t[NPU40_POST_MAC_BASE_SHIFT_OFF] = 64;
        assert!(check_o8_param_tile(&t).unwrap_err().contains("6-bit base"));
        t[NPU40_POST_MAC_BASE_SHIFT_OFF] = 127;
        assert!(check_o8_param_tile(&t).is_err());
        // Bit 7 enables the PWL LUT; bit 6 must stay clear with it too.
        t[NPU40_POST_MAC_BASE_SHIFT_OFF] = 0x80 | 55;
        assert!(check_o8_param_tile(&t).is_ok());
        t[NPU40_POST_MAC_BASE_SHIFT_OFF] = 0xC0 | 40;
        assert!(check_o8_param_tile(&t).is_err());
        assert!(check_o8_param_tile(&t[..511]).is_err());
        // Lane shift base + nibble - 7: 41 + 14 - 7 = 48 passes, 49 and above do not.
        t[NPU40_POST_MAC_BASE_SHIFT_OFF] = 41;
        t[448 + 5] = 14 << 4;
        assert!(check_o8_param_tile(&t).is_ok());
        t[448 + 5] = 15 << 4;
        assert!(
            check_o8_param_tile(&t)
                .unwrap_err()
                .contains("lane shift 49")
        );
        t[448 + 5] = 0;
        for base in [56, 63, 0x80 | 56] {
            t[NPU40_POST_MAC_BASE_SHIFT_OFF] = base;
            assert!(
                check_o8_param_tile(&t).unwrap_err().contains("exceeds 48"),
                "{base}"
            );
        }
    }

    #[test]
    fn pack_unpack_int8_conv_and_interleaved_fc() {
        let oc = 128;
        let ic = 128;
        let kh = 3;
        let kw = 3;
        let q: Vec<i8> = (0..oc * ic * kh * kw)
            .map(|i| ((i * 17) % 251) as i8)
            .collect();
        let packed = pack_weights_npu40_int8(&q, oc, ic, kh, kw, false);
        assert_eq!(packed.len(), oc * ic * kh * kw);
        let unpacked = unpack_weights_npu40_int8(&packed, oc, ic, kh, kw, false);
        assert_eq!(q, unpacked);

        // Interleaved FC (all multi-tile K >= 128, e.g. 256, 1280, 2048, 9216)
        for fc_ic in [256usize, 1280usize, 2048usize, 9216usize] {
            let fc_oc = 64;
            let qfc: Vec<i8> = (0..fc_oc * fc_ic).map(|i| ((i * 31) % 241) as i8).collect();
            let pfc = pack_weights_npu40_int8(&qfc, fc_oc, fc_ic, 1, 1, true);
            let ufc = unpack_weights_npu40_int8(&pfc, fc_oc, fc_ic, 1, 1, true);
            assert_eq!(qfc, ufc);
        }
    }

    #[test]
    fn w4_fc_matches_tiled_i8_for_partial_and_interleaved_blocks() {
        for (oc, ic) in [(0, 64), (3, 0), (1, 1), (64, 64), (65, 131), (127, 2241)] {
            let q: Vec<i8> = (0..oc * ic).map(|i| (i * 17 + i / 13) as i8).collect();
            for interleave in [false, true] {
                let tiled = pack_weights_npu40_int8(&q, oc, ic, 1, 1, interleave);
                let expected: Vec<_> = tiled
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| {
                        let lo = (pair[0].reverse_bits() as i8).clamp(-8, 7) as u8;
                        let hi = (pair[1].reverse_bits() as i8).clamp(-8, 7) as u8;
                        ((lo & 15) | (hi << 4)).reverse_bits()
                    })
                    .collect();
                assert_eq!(
                    pack_weights_npu40_int4_with_interleave(&q, oc, ic, 1, 1, interleave),
                    expected
                );
            }
        }
    }

    #[test]
    fn pack_unpack_int4_exact() {
        let (oc, ic) = (64, 64);
        let q: Vec<i8> = (0..oc * ic).map(|i| ((i % 15) as i8) - 7).collect();
        let p = pack_weights_npu40_int4(&q, oc, ic, 1, 1);
        assert_eq!(p.len(), oc * ic / 2);
        // Verify rev2 bit-reversed 0xFF4C W4 nibble layout
        for ii in 0..64 {
            for c in 0..32 {
                let b = p[ii * 32 + c].reverse_bits();
                let lo = ((b & 0x0f) << 4) as i8 >> 4;
                let hi = (b & 0xf0) as i8 >> 4;
                assert_eq!(lo, q[(2 * c) * 64 + ii]);
                assert_eq!(hi, q[(2 * c + 1) * 64 + ii]);
            }
        }
        let u = unpack_weights_npu40_int4(&p, oc, ic, 1, 1);
        assert_eq!(q, u);

        // Interleaved multi-tile W4 (K = 256, N = 256)
        let q256: Vec<i8> = (0..256 * 256).map(|i| ((i * 7) % 15) as i8 - 7).collect();
        let p256 = pack_weights_npu40_int4_with_interleave(&q256, 256, 256, 1, 1, true);
        assert_eq!(p256.len(), 256 * 256 / 2);
        let u256 = unpack_weights_npu40_int4_with_interleave(&p256, 256, 256, 1, 1, true);
        assert_eq!(q256, u256);
    }

    #[test]
    fn post_mac_params_encode_decode_roundtrip() {
        let oc = 70;
        let bias: Vec<f32> = (0..oc).map(|i| (i as f32 - 35.0) * 0.05).collect();
        let w_scales: Vec<f32> = (0..oc).map(|i| 0.002 + (i as f32) * 0.0001).collect();
        let (bytes, _base_shift) = encode_post_mac_params(&bias, 0.02, &w_scales, 0.05, 1.0);
        assert_eq!(bytes.len(), 2 * 512);
        // Rev2 Stripe 7: bytes [480..511] must be zero, byte[511] holds base_shift_hw
        for blk in 0..2 {
            let base = blk * 512;
            assert!(bytes[base + 480..base + 511].iter().all(|&b| b == 0));
            assert!(bytes[base + NPU40_POST_MAC_BASE_SHIFT_OFF] >= 20);
        }
        let decoded = decode_post_mac_params(&bytes, oc);
        assert_eq!(decoded.len(), oc);
        for c in 0..oc {
            let p = decoded[c];
            let acc_scale = 0.02f64 * f64::from(w_scales[c]);
            let eff_recon = p.eff_scale_pos();
            let eff_true = acc_scale / 0.05;
            assert!((eff_recon - eff_true).abs() / eff_true < 1e-4);
            let b_recon = f64::from(p.bias_i24) * acc_scale;
            assert!((b_recon - f64::from(bias[c])).abs() < 1e-3);
        }

        // Exact identity unity check: mult=32768, nib=0, base_shift_hw=22 -> eff_scale = 1.0
        let (id_bytes, _) = encode_post_mac_params(&vec![0.0; 64], 1.0, &vec![1.0; 64], 1.0, 1.0);
        assert_eq!(id_bytes[NPU40_POST_MAC_BASE_SHIFT_OFF], 22);
        let id_dec = decode_post_mac_params(&id_bytes, 64);
        assert_eq!(id_dec[0].mult_pos, 32768);
        assert_eq!(id_dec[0].shift_lo, 0);
        assert_eq!(id_dec[0].base_shift_hw, 22);
        assert!((id_dec[0].eff_scale_pos() - 1.0).abs() < 1e-12);

        // Per-channel out_scales spanning 500x dynamic range within a single 64-channel OC tile
        let out_scales: Vec<f32> = (0..oc)
            .map(|c| {
                if c == 7 {
                    5.0
                } else {
                    0.01 + (c as f32) * 0.0005
                }
            })
            .collect();
        let (pc_bytes, _) =
            encode_post_mac_params_per_channel(&bias, 0.02, &w_scales, &out_scales, 1.0);
        let pc_dec = decode_post_mac_params(&pc_bytes, oc);
        for c in 0..oc {
            let eff_true = (0.02f64 * f64::from(w_scales[c])) / f64::from(out_scales[c]);
            let eff_recon = pc_dec[c].eff_scale_pos();
            assert!(
                (eff_recon - eff_true).abs() / eff_true < 1e-4,
                "ch {c}: recon={eff_recon} true={eff_true}"
            );
        }
    }

    #[test]
    fn gptq_int4_reduces_weighted_output_error() {
        let (oc, ic) = (32, 64);
        let mut w = vec![0.0f32; oc * ic];
        let mut x_samples = vec![0.0f32; 128 * ic];
        let mut st = 12345u64;
        let mut next = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((st >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0
        };
        for v in &mut w {
            *v = next() * 0.3;
        }
        for n in 0..128 {
            for j in 0..ic {
                // Correlated activations so Hessian has non-trivial structure
                x_samples[n * ic + j] = next() * (if j < 8 { 4.0 } else { 0.5 });
            }
        }
        let mut h = vec![0.0f64; ic * ic];
        for n in 0..128 {
            for i in 0..ic {
                let xi = f64::from(x_samples[n * ic + i]);
                for j in 0..ic {
                    h[i * ic + j] += xi * f64::from(x_samples[n * ic + j]);
                }
            }
        }
        let q_mm = quantize_per_channel_minmax(&w, oc, ic, 4);
        let q_gptq = quantize_gptq(&w, oc, ic, &h, 4, 0.01, true, 32);

        let eval_mse = |qw: &QuantizedWeight| -> f64 {
            let mut err = 0.0f64;
            for n in 0..128 {
                for c in 0..oc {
                    let mut y_fp = 0.0f64;
                    let mut y_q = 0.0f64;
                    for j in 0..ic {
                        let x = f64::from(x_samples[n * ic + j]);
                        y_fp += x * f64::from(w[c * ic + j]);
                        y_q += x * f64::from(qw.qdata[c * ic + j]) * f64::from(qw.scales[c]);
                    }
                    err += (y_fp - y_q).powi(2);
                }
            }
            err / (128 * oc) as f64
        };
        assert!(eval_mse(&q_gptq) < eval_mse(&q_mm));
    }

    #[test]
    fn mobile_classifier_ic_block_order() {
        let q: Vec<_> = (0..1280).map(|i| (i / 64) as i8).collect();
        let packed = pack_weights_npu40_int8(&q, 1, 1280, 1, 1, true);
        let order: Vec<_> = packed
            .iter()
            .step_by(4096)
            .map(|b| b.reverse_bits())
            .collect();
        assert_eq!(
            order,
            [
                0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19
            ]
        );
        assert_eq!(unpack_weights_npu40_int8(&packed, 1, 1280, 1, 1, true), q);
    }

    #[test]
    fn depthwise_records_include_params_and_pad_final_block() {
        use n40c_ir::FusedAct;
        for (k, act, header, bytes) in [
            (3, FusedAct::Clip { min: 0., max: 6. }, 512, 1088),
            (3, FusedAct::Silu, 640, 1216),
            (5, FusedAct::Silu, 640, 2240),
        ] {
            let layout = DepthwiseLayout::new(k, k, act).unwrap();
            let w: Vec<_> = (0..65 * k * k).map(|x| x as i8).collect();
            let params: Vec<_> = (0..1024).map(|x| (x / 64) as u8).collect();
            let mut packed = vec![];
            layout.append(&mut packed, &w, &params);
            assert_eq!(packed.len(), 2 * bytes);
            assert_eq!(&packed[bytes..bytes + 512], &params[512..]);
            assert_eq!(packed[header + 1], (k * k) as u8);
            assert_eq!(packed[header + 64], 1);
            assert_eq!(packed[bytes + header], (64 * k * k) as u8);
            assert_eq!(packed[bytes + header + 1], 0);
            assert_eq!(layout.unpack(&packed, 65), Some((w, params)));
            packed.pop();
            assert!(layout.unpack(&packed, 65).is_none());
        }
    }

    #[test]
    fn paired_shifts_and_base_are_encoded_at_known_offsets() {
        let mut scales = vec![0.5; 65];
        scales[1] = 0.125;
        scales[2] = 0.0625;
        scales[63] = 0.25;
        scales[64] = 0.03125;
        scales[3] = 0.5 / 262_144.; // needs 18 bits, only 15 nib shifts available -> mult scales down
        let (b, base) = encode_post_mac_params(&[], 1., &scales, 1., 1.);
        assert_eq!(base, 0);
        // Rev2 MSB-first paired nibbles: even lane in [7:4], odd lane in [3:0].
        assert_eq!(&b[448..450], &[0x02, 0x3f]);
        assert_eq!(decode_post_mac_params(&b, 65)[3].mult_pos, 4096);
        assert_eq!(b[479], 0x01);
        assert_eq!(b[511], NPU40_POST_MAC_SHIFT_OFFSET as u8);
        // Second 64-channel tile has its own tight min shift (4) -> nib=0, base_shift_hw = 23 + 4 = 27
        assert_eq!(b[512 + 448], 0);
        assert_eq!(b[512 + 511], (NPU40_POST_MAC_SHIFT_OFFSET + 4) as u8);
        assert_eq!(decode_post_mac_params(&b, 65)[63].shift_lo, 1);
        assert!((decode_post_mac_params(&b, 65)[64].eff_scale_pos() - 0.03125).abs() < 1e-6);
    }

    #[test]
    fn pack_unpack_int2_matches_hardware_byte_order() {
        // Native rev2 0xFF4C W2 byte order (`regs[6] = 0x8000`, wire bytes bit-reversed):
        // canonical bytes [0x11, 0x22, 0x33, 0x44] reversed on wire unpack as:
        // [1, 0, 1, 0, -2, 0, -2, 0, -1, 0, -1, 0, 0, 1, 0, 1].
        let mut raw = vec![0u8; 1024];
        raw[0] = 0x11u8.reverse_bits();
        raw[1] = 0x22u8.reverse_bits();
        raw[2] = 0x33u8.reverse_bits();
        raw[3] = 0x44u8.reverse_bits();
        let unpacked = unpack_weights_npu40_int2(&raw, 64, 64, 1, 1);
        let ic0_first16: Vec<i8> = (0..16).map(|oc| unpacked[oc * 64]).collect();
        assert_eq!(
            ic0_first16,
            vec![1, 0, 1, 0, -2, 0, -2, 0, -1, 0, -1, 0, 0, 1, 0, 1]
        );
        assert_eq!(pack_weights_npu40_int2(&unpacked, 64, 64, 1, 1), raw);

        // Interleaved multi-tile W2 roundtrip (256x128 -> 8 * 1024B = 8192B)
        let vals = [-2i8, -1, 0, 1];
        let q: Vec<i8> = (0..128 * 256).map(|i| vals[(i * 7 + 3) % 4]).collect();
        let p = pack_weights_npu40_int2_with_interleave(&q, 128, 256, 1, 1, true);
        assert_eq!(p.len(), 128 * 256 / 4);
        assert_eq!(
            unpack_weights_npu40_int2_with_interleave(&p, 128, 256, 1, 1, true),
            q
        );
    }

    #[test]
    fn post_mac_lut_record_sets_bit7_and_128b_piecewise_table() {
        let mut tables = [[(0i16, 0i8); 16]; 4];
        tables[0][0] = (0, 16);
        tables[0][1] = (64, 16);
        tables[0][15] = (32, -8);
        let mut sel = [0u8; 64];
        sel[0] = 0;
        sel[1] = 1;
        sel[2] = 2;
        sel[3] = 3;
        let rec = encode_post_mac_params_with_lut_64(
            &[0i32; 64],
            &[32768u16; 64],
            &[32768u16; 64],
            &[0u8; 64],
            24,
            &sel,
            &tables,
        );
        assert_eq!(rec.len(), 640);
        assert_eq!(rec[480], 0b11_10_01_00);
        assert_eq!(rec[511], 0x80 | 24);
        // bin 0: y0=0, slope=+16 -> 0x0010; bin 1: y0=64, slope=+16 -> 0x1010
        assert_eq!(u16::from_le_bytes([rec[512], rec[513]]), 0x0010);
        assert_eq!(u16::from_le_bytes([rec[514], rec[515]]), 0x1010);
        // bin 15: y0=32 (0x0800), slope=-8 (0x38) -> 0x0838
        assert_eq!(u16::from_le_bytes([rec[542], rec[543]]), 0x0838);
    }

    #[test]
    fn chunked_activation_gptq_beats_rtn_on_wide_k2048_in_w4_and_w2() {
        let (oc, k, n_tok) = (32usize, 2048usize, 48usize);
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_f = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((seed >> 33) as f64) / ((1u64 << 31) as f64) * 2.0 - 1.0) as f32
        };

        // Correlated activations with 8x outlier channels (realistic LLM hidden-state geometry)
        let mut acts: Vec<Vec<f32>> = Vec::with_capacity(n_tok);
        for _ in 0..n_tok {
            let mut row = vec![0.0f32; k];
            let mut z = [0.0f32; 8];
            for slot in &mut z {
                *slot = next_f();
            }
            for j in 0..k {
                let amp = if j % 32 == 0 { 8.0 } else { 1.0 };
                row[j] = amp * (0.75 * z[j % 8] + 0.25 * next_f());
            }
            acts.push(row);
        }
        let mut w = vec![0.0f32; oc * k];
        for v in &mut w {
            *v = next_f() * 0.4;
        }

        let eval_mse = |qw: &QuantizedWeight| -> f64 {
            let mut err = 0.0f64;
            for x in &acts {
                for c in 0..oc {
                    let mut y_ref = 0.0f64;
                    let mut y_q = 0.0f64;
                    let s = f64::from(qw.scales[c]);
                    for j in 0..k {
                        let xv = f64::from(x[j]);
                        y_ref += xv * f64::from(w[c * k + j]);
                        y_q += xv * (f64::from(qw.qdata[c * k + j]) * s);
                    }
                    let d = y_ref - y_q;
                    err += d * d;
                }
            }
            err / ((n_tok * oc) as f64)
        };

        for bits in [4u8, 2u8] {
            let rtn = quantize_per_channel_mse(&w, oc, k, bits);
            let gptq = quantize_gptq_from_activations(&w, oc, k, &acts, bits, 0.01, true, 128);
            let (qmin, qmax) = qbounds_for_bits(bits);
            assert!(
                gptq.qdata
                    .iter()
                    .all(|&q| f32::from(q) >= qmin && f32::from(q) <= qmax),
                "W{bits} GPTQ qdata out of hardware bounds [{qmin}, {qmax}]"
            );
            let mse_rtn = eval_mse(&rtn);
            let mse_gptq = eval_mse(&gptq);
            assert!(
                mse_gptq < mse_rtn * 0.85,
                "W{bits} chunked GPTQ did not beat RTN on k={k}: gptq={mse_gptq:.6} vs rtn={mse_rtn:.6}"
            );
        }
    }

    #[test]
    fn full_hessian_parallel_cholesky_gptq_beats_rtn_for_k512() {
        // Exercises the n >= 256 right-looking parallel Cholesky + parallel Linv path in quantize.rs.
        let (oc, k, n_tok) = (32usize, 512usize, 256usize);
        let mut st = 0x5120_9911u64;
        let mut next_f = || -> f32 {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((st >> 40) as i32 - 8_388_608) as f32) / 8_388_608.0
        };
        let mut acts = Vec::with_capacity(n_tok);
        for _ in 0..n_tok {
            let mut z = [0.0f32; 16];
            for slot in &mut z {
                *slot = next_f();
            }
            let mut row = vec![0.0f32; k];
            for j in 0..k {
                let amp = if j % 32 == 0 { 10.0 } else { 1.0 };
                row[j] = amp * (0.8 * z[j % 16] + 0.2 * next_f());
            }
            acts.push(row);
        }
        let w: Vec<f32> = (0..oc * k).map(|_| next_f() * 0.35).collect();

        let eval_mse = |qw: &QuantizedWeight| -> f64 {
            let mut err = 0.0f64;
            for x in &acts {
                for c in 0..oc {
                    let mut y_ref = 0.0f64;
                    let mut y_q = 0.0f64;
                    let s = f64::from(qw.scales[c]);
                    for j in 0..k {
                        let xv = f64::from(x[j]);
                        y_ref += xv * f64::from(w[c * k + j]);
                        y_q += xv * (f64::from(qw.qdata[c * k + j]) * s);
                    }
                    let d = y_ref - y_q;
                    err += d * d;
                }
            }
            err / ((n_tok * oc) as f64)
        };

        for bits in [4u8, 2u8] {
            let rtn = quantize_per_channel_mse(&w, oc, k, bits);
            let gptq = quantize_gptq_from_activations(&w, oc, k, &acts, bits, 0.01, true, 128);
            let mse_rtn = eval_mse(&rtn);
            let mse_gptq = eval_mse(&gptq);
            assert!(
                mse_gptq < mse_rtn * 0.80,
                "Full-Hessian parallel Cholesky W{bits} GPTQ did not beat RTN on k={k}: gptq={mse_gptq:.6} vs rtn={mse_rtn:.6}"
            );
        }
    }

    #[test]
    fn symmetric_w4_w8_mse_preserves_exact_f32_scale_rounding() {
        let row: Vec<f32> = (0..64).map(|i| ((i as f32) - 31.3) * 0.037).collect();
        let amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        for (bits, qmax) in [(4u8, 7.0f32), (8u8, 127.0f32)] {
            let qw = quantize_per_channel_mse(&row, 1, 64, bits);
            let mut best_s = amax / qmax;
            let mut best_e = f64::INFINITY;
            for step in 0..=18 {
                let ratio = 0.55f32 + 0.45f32 * (step as f32 / 18.0f32);
                let scale = (amax * ratio / qmax).max(1e-8);
                let inv = 1.0 / scale;
                let mut err = 0.0f64;
                for &v in &row {
                    let q = (v * inv).round().clamp(-qmax, qmax);
                    let d = f64::from(v - q * scale);
                    err += d * d;
                }
                if err < best_e {
                    best_e = err;
                    best_s = scale;
                }
            }
            assert_eq!(qw.scales[0].to_bits(), best_s.to_bits());
        }
    }

    #[test]
    fn gptq_imatrix_prior_lowers_the_error_it_weights() {
        // Calibration inputs are uniform, so they prefer no column; the imatrix marks 8 of 64
        // columns 50x as important. GPTQ with the prior must beat plain GPTQ on the objective
        // tr(dW H' dW^T) of the Hessian with the prior, and on the important columns.
        let (oc, k, n_tok) = (24usize, 64usize, 96usize);
        let mut st = 0x1ea7_beefu64;
        let mut next_f = || -> f32 {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((st >> 40) as i32 - 8_388_608) as f32) / 8_388_608.0
        };
        let acts: Vec<Vec<f32>> = (0..n_tok)
            .map(|_| (0..k).map(|_| next_f()).collect())
            .collect();
        let w: Vec<f32> = (0..oc * k).map(|_| 0.3 * next_f()).collect();
        let imp: Vec<f64> = (0..k).map(|j| if j < 8 { 50.0 } else { 1.0 }).collect();

        let plain = quantize_gptq_from_activations(&w, oc, k, &acts, 4, 0.01, true, 128);
        let none = quantize_gptq_from_activations_with_importance(
            &w, oc, k, &acts, 4, 0.01, true, 128, None,
        );
        assert_eq!(plain.qdata, none.qdata);
        assert_eq!(plain.scales, none.scales);
        let with = quantize_gptq_from_activations_with_importance(
            &w,
            oc,
            k,
            &acts,
            4,
            0.01,
            true,
            128,
            Some(GptqImportance {
                importance: Some(&imp),
                weight: 1.0,
                lambda: 1.0,
                prior: Some(&imatrix::HessianPrior::new(&imp, 1, None)),
            }),
        );

        // H' = (1/N) X^T X + lambda * diag(imp) * mean(diag H) / mean(imp).
        let mut h = vec![0.0f64; k * k];
        for x in &acts {
            for i in 0..k {
                for j in 0..k {
                    h[i * k + j] += f64::from(x[i]) * f64::from(x[j]) / n_tok as f64;
                }
            }
        }
        let diag_mean = (0..k).map(|i| h[i * k + i]).sum::<f64>() / k as f64;
        let imp_mean = imp.iter().sum::<f64>() / k as f64;
        for (i, d) in imp.iter().enumerate() {
            h[i * k + i] += d * diag_mean / imp_mean;
        }
        let dw = |q: &QuantizedWeight, c: usize, j: usize| {
            f64::from(w[c * k + j]) - f64::from(q.qdata[c * k + j]) * f64::from(q.scales[c])
        };
        let objective = |q: &QuantizedWeight| {
            let mut total = 0.0f64;
            for c in 0..oc {
                for i in 0..k {
                    for j in 0..k {
                        total += dw(q, c, i) * h[i * k + j] * dw(q, c, j);
                    }
                }
            }
            total
        };
        let important = |q: &QuantizedWeight| {
            (0..oc)
                .map(|c| (0..8).map(|j| dw(q, c, j).powi(2)).sum::<f64>())
                .sum::<f64>()
        };
        let (o_plain, o_with) = (objective(&plain), objective(&with));
        assert!(o_with < o_plain, "objective {o_with} !< {o_plain}");
        let (i_plain, i_with) = (important(&plain), important(&with));
        assert!(i_with < i_plain, "important columns {i_with} !< {i_plain}");
    }

    #[test]
    fn gptq_rotated_prior_keeps_the_importance_shape_inside_one_block() {
        // One 64-column Walsh-Hadamard block spans the input, so the block mean of the
        // importance is one constant: as a diagonal prior it only adds damping. The rotated prior
        // R diag(d) R^T keeps the shape of d. In the unrotated basis 8 of 64 columns are 50x as
        // important; GPTQ with the rotated prior must beat GPTQ with the constant prior on the
        // objective tr(dW H' dW^T) of the Hessian with the rotated prior, measured in the
        // unrotated basis on those 8 columns as well.
        let (oc, k, n_tok, block) = (24usize, 64usize, 96usize, 64usize);
        let mut st = 0x5eed_cafeu64;
        let mut next_f = || -> f32 {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((st >> 40) as i32 - 8_388_608) as f32) / 8_388_608.0
        };
        // Orthonormal Sylvester Walsh-Hadamard matrix of order `block` (symmetric).
        let r = |i: usize, j: usize| -> f64 {
            let sign = if (i & j).count_ones().is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            sign / (block as f64).sqrt()
        };
        let rotate = |v: &[f32]| -> Vec<f32> {
            (0..k)
                .map(|i| (0..k).map(|j| r(i, j) * f64::from(v[j])).sum::<f64>() as f32)
                .collect()
        };
        let acts_raw: Vec<Vec<f32>> = (0..n_tok)
            .map(|_| (0..k).map(|_| next_f()).collect())
            .collect();
        let acts: Vec<Vec<f32>> = acts_raw.iter().map(|x| rotate(x)).collect();
        let w_raw: Vec<f32> = (0..oc * k).map(|_| 0.3 * next_f()).collect();
        // W x = (W R)(R x): the rotated weights rows are R applied to each raw row.
        let w: Vec<f32> = w_raw.chunks_exact(k).flat_map(rotate).collect();
        let d: Vec<f64> = (0..k)
            .map(|j| if j % 8 == 3 { 50.0 } else { 1.0 })
            .collect();
        let d_mean = d.iter().sum::<f64>() / k as f64;
        let flat = vec![d_mean; k];

        let exact = imatrix::HessianPrior::new(&d, block, None);
        let constant = imatrix::HessianPrior::new(&flat, block, None);
        // Both have the same diagonal (the block mean), so the same scale and act order.
        assert_eq!(exact.diag(), constant.diag());
        assert!(exact.get(0, 3).abs() > 1e-9 && constant.get(0, 3) == 0.0);
        let run = |p: &imatrix::HessianPrior| {
            quantize_gptq_from_activations_with_importance(
                &w,
                oc,
                k,
                &acts,
                4,
                0.01,
                true,
                128,
                Some(GptqImportance {
                    importance: None,
                    weight: 1.0,
                    lambda: 1.0,
                    prior: Some(p),
                }),
            )
        };
        let (with, damp) = (run(&exact), run(&constant));
        assert_ne!(with.qdata, damp.qdata);

        // H' = (1/N) X^T X + c * R diag(d) R^T with mean(diag(c * prior)) = mean(diag H).
        let mut h = vec![0.0f64; k * k];
        for x in &acts {
            for i in 0..k {
                for j in 0..k {
                    h[i * k + j] += f64::from(x[i]) * f64::from(x[j]) / n_tok as f64;
                }
            }
        }
        let diag_mean = (0..k).map(|i| h[i * k + i]).sum::<f64>() / k as f64;
        let c = diag_mean / d_mean;
        for i in 0..k {
            for j in 0..k {
                let p: f64 = (0..k).map(|t| r(i, t) * d[t] * r(t, j)).sum();
                assert!((p - exact.get(i, j)).abs() < 1e-9, "({i}, {j})");
                h[i * k + j] += c * p;
            }
        }
        let dw = |q: &QuantizedWeight, c: usize, j: usize| {
            f64::from(w[c * k + j]) - f64::from(q.qdata[c * k + j]) * f64::from(q.scales[c])
        };
        let objective = |q: &QuantizedWeight| {
            let mut total = 0.0f64;
            for c in 0..oc {
                for i in 0..k {
                    for j in 0..k {
                        total += dw(q, c, i) * h[i * k + j] * dw(q, c, j);
                    }
                }
            }
            total
        };
        // Weight error on the important unrotated columns: (dW R)_j, R symmetric.
        let important = |q: &QuantizedWeight| {
            (0..oc)
                .map(|c| {
                    (0..k)
                        .filter(|j| j % 8 == 3)
                        .map(|j| (0..k).map(|i| dw(q, c, i) * r(i, j)).sum::<f64>().powi(2))
                        .sum::<f64>()
                })
                .sum::<f64>()
        };
        let (o_damp, o_with) = (objective(&damp), objective(&with));
        assert!(o_with < o_damp, "objective {o_with} !< {o_damp}");
        let (i_damp, i_with) = (important(&damp), important(&with));
        assert!(i_with < i_damp, "important columns {i_with} !< {i_damp}");
    }
}
