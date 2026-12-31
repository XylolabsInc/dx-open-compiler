// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Compatibility facade forwarding host simulation APIs to the standalone `n40c-sim` crate.

use std::borrow::Cow;

use n40c_calib::TensorF32;
use n40c_container::{BlobKind, N40File};
use n40c_ir::FusedAct;
use n40c_quant::{
    NPU40_A16_MAX, NPU40_A16_MIN, NPU40_ACC_I30_GUARD_MAX, NPU40_W6_A16_CODE_MAX,
    NPU40_W6_PLANE_FACTOR, decode_post_mac_params, max_weight_row_l2, max_weight_row_l2_w6,
    unpack_weights_npu40_int2_with_interleave, unpack_weights_npu40_int4_with_interleave,
    unpack_weights_npu40_int8, unpack_weights_npu40_w6_planes,
};
use n40c_target::SimOpKind;
use rayon::prelude::*;

use crate::EmitError;

pub use n40c_sim::{
    Npu40Vm, SimError, SimOutput, SimTensor, VmConfig, VmMode, VmOutputTensor, VmRunResult,
    load_sim_plan, requant_post_mac_o16, requant_post_mac_with_legacy, runtime_order, simulate_n40,
    simulate_outputs, simulate_outputs_multi,
};

fn quantize_f32_to_i8(x: f32, scale: f32) -> i8 {
    (x / scale.max(1e-8)).round().clamp(-128.0, 127.0) as i8
}

/// Pre-unpacked single-op PCIe NPU card linear projection matching `simulate_n40` / `Npu40Vm` bit-for-bit
/// while amortizing `0xFF4C` weight unpacking and `0xFF44` parameter decoding across token batches.
pub(crate) struct CachedNpu40Linear {
    pub(crate) oc: usize,
    pub(crate) ic: usize,
    pub(crate) in_act_bits: u8,
    pub(crate) out_act_bits: u8,
    pub(crate) is_global: bool,
    pub(crate) in_scale: f32,
    pub(crate) out_scales: Vec<f32>,
    pub(crate) max_w_l2: f32,
    /// W6 planes: `w_q` rows are `[h | l]` (`2 * ic` codes) and the input is `[4q ; q]` with
    /// `|q| <= 8159`, accumulated in that order like the MAC passes.
    pub(crate) w6: bool,
    w_q: Vec<i8>,
    ch_params: Vec<n40c_quant::PostMacChannelParam>,
    base_shift: i32,
    paired_shifts: bool,
    act: FusedAct,
    lut: Option<Vec<u8>>,
}

impl CachedNpu40Linear {
    pub(crate) fn from_n40(n40: &N40File) -> Result<Self, String> {
        let plan = load_sim_plan(n40)?;
        if plan.ops.len() != 1 {
            return Err("CachedNpu40Linear requires single-op Linear N40".into());
        }
        let bundle = n40.bundles.first().ok_or("N40 has no bundles")?;
        let op = &plan.ops[0];
        let SimOpKind::Linear {
            weight_blob_idx,
            param_byte_offset,
            base_shift,
            lut_byte_offset,
            oc,
            ic,
            bits,
            bank_interleaved,
            act,
            smooth_scales,
            ..
        } = &op.kind
        else {
            return Err("N40 op is not Linear".into());
        };
        if smooth_scales.is_some() {
            return Err("CachedNpu40Linear does not support inline smooth_scales".into());
        }
        let expected_w_bytes = oc.div_ceil(64) * ic.div_ceil(64) * 512 * usize::from(*bits);
        if !matches!(*bits, 2 | 4 | 6 | 8) {
            return Err("invalid weight bitwidth".into());
        }
        let w6 = *bits == 6;
        let first_w = bundle
            .blobs
            .get(*weight_blob_idx)
            .filter(|b| b.kind == BlobKind::Weights)
            .map(|b| b.data.as_slice())
            .ok_or("missing weight blob")?;
        let w_blob: Cow<'_, [u8]> = if first_w.len() == expected_w_bytes {
            Cow::Borrowed(first_w)
        } else {
            let mut striped: Vec<(u64, &[u8])> = bundle
                .blobs
                .iter()
                .filter(|b| b.kind == BlobKind::Weights)
                .map(|b| {
                    let addr = b.locs.first().map_or(0, |l| l.npu_addr);
                    (addr, b.data.as_slice())
                })
                .collect();
            striped.sort_by_key(|&(addr, _)| addr);
            let total: usize = striped.iter().map(|(_, s)| s.len()).sum();
            if total != expected_w_bytes {
                return Err("invalid weight blob length".into());
            }
            let mut merged = Vec::with_capacity(total);
            for (_, slice) in striped {
                merged.extend_from_slice(slice);
            }
            Cow::Owned(merged)
        };
        let mut w6_planes = None;
        let w_q = match *bits {
            6 => {
                let (h, l) = unpack_weights_npu40_w6_planes(&w_blob, *oc, *ic, *bank_interleaved)
                    .ok_or("invalid W6 weight blob length")?;
                let mut rows = Vec::with_capacity(2 * oc * ic);
                for (hr, lr) in h.chunks_exact(*ic).zip(l.chunks_exact(*ic)) {
                    rows.extend_from_slice(hr);
                    rows.extend_from_slice(lr);
                }
                w6_planes = Some((h, l));
                rows
            }
            2 => unpack_weights_npu40_int2_with_interleave(
                &w_blob,
                *oc,
                *ic,
                1,
                1,
                *bank_interleaved,
            ),
            4 => unpack_weights_npu40_int4_with_interleave(
                &w_blob,
                *oc,
                *ic,
                1,
                1,
                *bank_interleaved,
            ),
            _ => unpack_weights_npu40_int8(&w_blob, *oc, *ic, 1, 1, *bank_interleaved),
        };
        let is_global = bundle
            .cores
            .iter()
            .any(|c| matches!(c.mode_mask & 0x0f, 0x03 | 0x04));
        let params_bytes = plan
            .params_blob_idx
            .and_then(|i| bundle.blobs.get(i))
            .filter(|b| b.kind == BlobKind::Params)
            .map(|b| b.data.as_slice())
            .ok_or("missing params blob")?;
        let p_slice = params_bytes
            .get(*param_byte_offset..)
            .and_then(|s| s.get(..oc.div_ceil(64) * 512))
            .ok_or("truncated post-MAC stripes")?;
        let mut ch_params = decode_post_mac_params(p_slice, *oc);
        if !plan.paired_shifts {
            for (i, p) in ch_params.iter_mut().enumerate() {
                let v = p_slice[i / 64 * 512 + 448 + i % 64];
                p.shift_lo = v & 15;
                p.shift_hi = v >> 4;
            }
        }
        let lut = if let Some(off) = lut_byte_offset {
            let lut_bytes = plan
                .lut_blob_idx
                .and_then(|i| bundle.blobs.get(i))
                .filter(|b| b.kind == BlobKind::Lut)
                .map(|b| b.data.as_slice())
                .ok_or("missing lut blob")?;
            let tbl = lut_bytes
                .get(*off..)
                .and_then(|s| s.get(..256))
                .ok_or("truncated lut")?;
            Some(tbl.to_vec())
        } else {
            None
        };
        let in_scale = bundle
            .inputs
            .first()
            .and_then(|t| t.scales.first().copied())
            .unwrap_or(plan.input_scale);
        let out_scales = bundle
            .outputs
            .first()
            .map(|t| t.scales.clone())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| vec![op.out_scale]);
        let in_act_bits = if plan.in_act_bits == 16
            || bundle
                .inputs
                .first()
                .is_some_and(|t| t.padded_shape[2] as usize == 2 * ic.div_ceil(64) * 64)
        {
            16
        } else {
            8
        };
        if w6 {
            // The subgraph takes `2K` A16 channels `[4q ; q]`.
            let in_ok = bundle.inputs.first().is_some_and(|t| {
                t.logical_shape[2] as usize == 2 * ic && t.padded_shape[2] as usize == 4 * ic
            });
            if in_act_bits != 16 || !in_ok || !ic.is_multiple_of(128) {
                return Err("W6 planes need a 2K-channel A16 input".into());
            }
        }
        let out_act_bits = if plan.out_act_bits == 16
            || bundle
                .outputs
                .first()
                .is_some_and(|t| t.padded_shape[2] as usize == 2 * oc.div_ceil(64) * 64)
        {
            16
        } else {
            8
        };
        // O16 tiles must sit inside the hardware limits, whether the plan or the output shape
        // marks the output as 16-bit.
        if out_act_bits == 16 {
            for (t, tile) in p_slice.as_chunks::<512>().0.iter().enumerate() {
                n40c_quant::check_o16_param_tile(tile).map_err(|m| format!("O16 tile {t}: {m}"))?;
            }
        }
        let max_w_l2 = if let Some((h, l)) = &w6_planes {
            max_weight_row_l2_w6(h, l, *oc, *ic)
        } else if in_act_bits == 16 {
            max_weight_row_l2(&w_q, *oc, *ic)
        } else {
            0.0
        };
        Ok(Self {
            oc: *oc,
            ic: *ic,
            in_act_bits,
            out_act_bits,
            is_global,
            in_scale,
            out_scales,
            max_w_l2,
            w6,
            w_q,
            ch_params,
            base_shift: *base_shift,
            paired_shifts: plan.paired_shifts,
            act: *act,
            lut,
        })
    }

    /// Execute a batch of `T` activation vectors with per-token homogeneous dynamic INT8 or
    /// `S8_PLANES_HI_LO` A16 scaling (with Cauchy-Schwarz `i30` guard), matching `Npu40Vm` bit-for-bit.
    pub(crate) fn run_batch_dynamic(&self, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        self.run_batch_dynamic_with_w_l2(xs, self.max_w_l2)
    }

    pub(crate) fn run_batch_dynamic_with_w_l2(
        &self,
        xs: &[Vec<f32>],
        max_w_l2: f32,
    ) -> Vec<Vec<f32>> {
        let n_tok = xs.len();
        if n_tok == 0 {
            return Vec::new();
        }
        let timer = n40c_container::compile_timing::Stage::Simulation.start();
        let ic = self.ic;
        let oc = self.oc;
        let in_scale = self.in_scale;
        let in_is_16 = self.in_act_bits == 16;
        let out_is_16 = self.out_act_bits == 16;

        let per_ch = self.out_scales.len() == oc;
        let scalar_out = self.out_scales.first().copied().unwrap_or(1.0);
        let base_shift = self.base_shift;
        let paired_shifts = self.paired_shifts;
        let act = self.act;
        let lut = self.lut.as_deref();

        if in_is_16 || out_is_16 {
            // W6: the MAC input is `[4q ; q]` (2K codes) against weight rows `[h | l]`.
            let row_k = if self.w6 { 2 * ic } else { ic };
            let (code_min, code_max) = if self.w6 {
                (-NPU40_W6_A16_CODE_MAX, NPU40_W6_A16_CODE_MAX)
            } else {
                (NPU40_A16_MIN, NPU40_A16_MAX)
            };
            let mut x_q_all = vec![0i16; n_tok * row_k];
            let mut inv_ratios = vec![1.0f32; n_tok];
            for (t, x) in xs.iter().enumerate() {
                if in_is_16 {
                    let mut amax = 0.0f32;
                    let mut sum_sq = 0.0f64;
                    for &v in x {
                        amax = amax.max(v.abs());
                        sum_sq += f64::from(v) * f64::from(v);
                    }
                    let l2 = sum_sq.sqrt() as f32;
                    let guard_min = if max_w_l2 > 0.0 {
                        (l2 * max_w_l2) / NPU40_ACC_I30_GUARD_MAX
                    } else {
                        0.0
                    };
                    let dyn_in = (amax / (code_max as f32)).max(guard_min).max(1e-9);
                    let inv_dyn = 1.0 / dyn_in;
                    inv_ratios[t] = dyn_in / in_scale.max(1e-12);
                    let dst = &mut x_q_all[t * row_k..(t + 1) * row_k];
                    for (d, &v) in dst[..ic].iter_mut().zip(x.iter()) {
                        *d = (v * inv_dyn)
                            .round()
                            .clamp(code_min as f32, code_max as f32)
                            as i16;
                    }
                    if self.w6 {
                        let (hi, lo) = dst.split_at_mut(ic);
                        for (h4, q) in hi.iter_mut().zip(lo.iter_mut()) {
                            *q = *h4;
                            *h4 *= NPU40_W6_PLANE_FACTOR as i16;
                        }
                    }
                } else {
                    let amax = x.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let dyn_in = (amax / 127.0).max(1e-7);
                    let ratio = in_scale / dyn_in;
                    inv_ratios[t] = dyn_in / in_scale.max(1e-12);
                    let dst = &mut x_q_all[t * ic..(t + 1) * ic];
                    for (d, &v) in dst.iter_mut().zip(x.iter()) {
                        *d = i16::from(quantize_f32_to_i8(v * ratio, in_scale));
                    }
                }
            }

            let mut by_oc = vec![0.0f32; oc * n_tok];
            by_oc
                .par_chunks_mut(n_tok)
                .enumerate()
                .for_each(|(o, row_out)| {
                    let w_row = &self.w_q[o * row_k..(o + 1) * row_k];
                    let p = self.ch_params[o];
                    let os = if per_ch {
                        self.out_scales[o]
                    } else {
                        scalar_out
                    };
                    for t in 0..n_tok {
                        let x_row = &x_q_all[t * row_k..(t + 1) * row_k];
                        let dot = n40c_sim::numerics::dot_i16_i8(x_row, w_row, in_is_16);
                        let acc = dot + i64::from(p.bias_i24);
                        if out_is_16 {
                            let mut qv = requant_post_mac_o16(acc, p);
                            if act == FusedAct::Relu {
                                qv = qv.max(0);
                            }
                            row_out[t] = (qv as f32) * (os * inv_ratios[t]);
                        } else {
                            let mut qv =
                                requant_post_mac_with_legacy(acc, p, base_shift, paired_shifts);
                            if let Some(l) = lut {
                                qv = l[qv as u8 as usize] as i8;
                            } else if act == FusedAct::Relu {
                                qv = qv.max(0);
                            }
                            row_out[t] = f32::from(qv) * (os * inv_ratios[t]);
                        }
                    }
                });

            let mut out = vec![vec![0.0f32; oc]; n_tok];
            for o in 0..oc {
                let src = &by_oc[o * n_tok..(o + 1) * n_tok];
                for t in 0..n_tok {
                    out[t][o] = src[t];
                }
            }
            timer.finish(self.w_q.len().saturating_mul(n_tok));
            return out;
        }

        let mut x_q_all = vec![0i8; n_tok * ic];
        let mut inv_ratios = vec![1.0f32; n_tok];
        for (t, x) in xs.iter().enumerate() {
            let amax = x.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let dyn_in = (amax / 127.0).max(1e-7);
            let ratio = in_scale / dyn_in;
            inv_ratios[t] = dyn_in / in_scale.max(1e-12);
            let dst = &mut x_q_all[t * ic..(t + 1) * ic];
            for (d, &v) in dst.iter_mut().zip(x.iter()) {
                *d = quantize_f32_to_i8(v * ratio, in_scale);
            }
        }

        // Compute [oc][n_tok] reading each weight row once across all tokens in the batch
        let mut by_oc = vec![0.0f32; oc * n_tok];
        by_oc
            .par_chunks_mut(n_tok)
            .enumerate()
            .for_each(|(o, row_out)| {
                let w_row = &self.w_q[o * ic..(o + 1) * ic];
                let p = self.ch_params[o];
                let os = if per_ch {
                    self.out_scales[o]
                } else {
                    scalar_out
                };
                for t in 0..n_tok {
                    let x_row = &x_q_all[t * ic..(t + 1) * ic];
                    let acc = i64::from(p.bias_i24) + n40c_sim::numerics::dot_i8_i8(x_row, w_row);
                    let mut qv = requant_post_mac_with_legacy(acc, p, base_shift, paired_shifts);
                    if let Some(l) = lut {
                        qv = l[qv as u8 as usize] as i8;
                    } else if act == FusedAct::Relu {
                        qv = qv.max(0);
                    }
                    row_out[t] = (f32::from(qv) * os) * inv_ratios[t];
                }
            });

        let mut out = vec![vec![0.0f32; oc]; n_tok];
        for o in 0..oc {
            let src = &by_oc[o * n_tok..(o + 1) * n_tok];
            for t in 0..n_tok {
                out[t][o] = src[t];
            }
        }
        timer.finish(self.w_q.len().saturating_mul(n_tok));
        out
    }
}

pub(crate) enum SimShard {
    Fast(CachedNpu40Linear),
    Fallback(N40File),
}

pub(crate) fn run_shards_batch(
    shards: &[SimShard],
    xs: &[Vec<f32>],
) -> crate::Result<Vec<Vec<f32>>> {
    const LOCAL_CORES: usize = 8;
    let n_tok = xs.len();
    if n_tok == 0 {
        return Ok(Vec::new());
    }
    let wave_size = if shards
        .iter()
        .any(|s| matches!(s, SimShard::Fast(sh) if sh.is_global))
    {
        1
    } else {
        LOCAL_CORES
    };
    let mut combined = vec![Vec::new(); n_tok];
    for wave in shards.chunks(wave_size) {
        for shard in wave {
            match shard {
                SimShard::Fast(sh) => {
                    // Compatible A16 shards share an input buffer and its quantization scale.
                    let wave_w_l2 = if sh.in_act_bits == 16 {
                        wave.iter()
                            .filter_map(|c| {
                                if let SimShard::Fast(c) = c
                                    && c.in_act_bits == 16
                                    && c.ic == sh.ic
                                    && c.w6 == sh.w6
                                    && c.in_scale.to_bits() == sh.in_scale.to_bits()
                                {
                                    Some(c.max_w_l2)
                                } else {
                                    None
                                }
                            })
                            .fold(sh.max_w_l2, f32::max)
                    } else {
                        sh.max_w_l2
                    };
                    let ys = sh.run_batch_dynamic_with_w_l2(xs, wave_w_l2);
                    for (dst, y) in combined.iter_mut().zip(ys.iter()) {
                        dst.extend_from_slice(y);
                    }
                }
                SimShard::Fallback(n40) => {
                    let in_scale = n40.bundles[0].inputs[0]
                        .scales
                        .first()
                        .copied()
                        .unwrap_or(1.0);
                    for (dst, inp) in combined.iter_mut().zip(xs.iter()) {
                        let amax = inp.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                        let dyn_in = (amax / 127.0).max(1e-7);
                        let ratio = in_scale / dyn_in;
                        let scaled_in: Vec<f32> = inp.iter().map(|&v| v * ratio).collect();
                        let mut out = simulate_n40(
                            n40,
                            &TensorF32 {
                                shape: vec![1, inp.len()],
                                data: scaled_in,
                            },
                        )
                        .map_err(EmitError::Other)?;
                        let inv_ratio = dyn_in / in_scale.max(1e-12);
                        for v in &mut out.data {
                            *v *= inv_ratio;
                        }
                        dst.extend_from_slice(&out.data);
                    }
                }
            }
        }
    }
    Ok(combined)
}

#[cfg(test)]
mod tests {
    use super::*;
    use n40c_quant::PortableMath;
    use n40c_quant::{
        NPU40_O16_SHIFT_DELTA, NPU40_POST_MAC_HW_Q7_OFFSET, NPU40_POST_MAC_SHIFT_OFFSET,
    };

    #[test]
    fn a16_shards_share_the_i30_guard_within_each_wave() {
        let ic = 256;
        let make_shard = |w_q: Vec<i8>| CachedNpu40Linear {
            oc: 1,
            ic,
            in_act_bits: 16,
            out_act_bits: 16,
            is_global: false,
            in_scale: 1.0,
            out_scales: vec![1.0],
            max_w_l2: max_weight_row_l2(&w_q, 1, ic),
            w6: false,
            w_q,
            ch_params: vec![n40c_quant::PostMacChannelParam {
                bias_i24: 0,
                mult_pos: 1,
                mult_neg: 1,
                shift_hi: 0,
                shift_lo: 0,
                base_shift_hw: (NPU40_POST_MAC_HW_Q7_OFFSET + NPU40_O16_SHIFT_DELTA) as u8,
            }],
            base_shift: 0,
            paired_shifts: true,
            act: FusedAct::None,
            lut: None,
        };
        let light_shard = || {
            let mut w_q = vec![0; ic];
            w_q[0] = 1;
            make_shard(w_q)
        };
        let heavy_shard = make_shard(vec![127; ic]);
        let xs = vec![vec![1.0; ic]];
        let wave_scale = (ic as f32).sqrt() * heavy_shard.max_w_l2 / NPU40_ACC_I30_GUARD_MAX;
        let guarded = (1.0 / wave_scale).round() * wave_scale;
        let unguarded = light_shard().run_batch_dynamic(&xs)[0][0];
        assert_ne!(guarded, unguarded);

        let mut other_scale = light_shard();
        other_scale.in_scale = 2.0;
        let other_out = other_scale.run_batch_dynamic(&xs)[0][0];
        let heavy_out = heavy_shard.run_batch_dynamic(&xs)[0][0];
        let mut shards: Vec<_> = (0..6).map(|_| SimShard::Fast(light_shard())).collect();
        shards.extend([
            SimShard::Fast(other_scale),
            SimShard::Fast(heavy_shard),
            SimShard::Fast(light_shard()),
        ]);

        let ys = run_shards_batch(&shards, &xs).unwrap();
        assert_eq!(&ys[0][..6], &[guarded; 6]);
        assert_eq!(&ys[0][6..], &[other_out, heavy_out, unguarded]);
    }

    #[test]
    fn a16_o16_evaluator_matches_device_dequant_multiply_order() {
        // Choose (q, out_scale, inv_ratio) where `(q * os) * inv_ratio` and `q * (os * inv_ratio)`
        // differ by 1 ULP in IEEE-754 f32.
        let out_scale = 0.031_387_f32;
        let in_scale = 0.3_f32;
        let x_val = 1.0_f32;
        let dyn_in_16 = x_val / (n40c_quant::NPU40_A16_MAX as f32);
        let inv_ratio_16 = dyn_in_16 / in_scale;
        let q16 = 32_639_f32;
        let dev_o16 = q16 * (out_scale * inv_ratio_16);
        let old_o16 = (q16 * out_scale) * inv_ratio_16;
        assert_ne!(
            dev_o16.to_bits(),
            old_o16.to_bits(),
            "test vector must separate multiply orders by >= 1 ULP for A16->O16"
        );

        let shard_a16_o16 = CachedNpu40Linear {
            oc: 1,
            ic: 1,
            in_act_bits: 16,
            out_act_bits: 16,
            is_global: false,
            in_scale,
            out_scales: vec![out_scale],
            max_w_l2: 1.0,
            w6: false,
            w_q: vec![1],
            ch_params: vec![n40c_quant::PostMacChannelParam {
                bias_i24: 0,
                mult_pos: 1,
                mult_neg: 1,
                shift_hi: 0,
                shift_lo: 0,
                base_shift_hw: (NPU40_POST_MAC_HW_Q7_OFFSET + NPU40_O16_SHIFT_DELTA) as u8,
            }],
            base_shift: 0,
            paired_shifts: true,
            act: FusedAct::None,
            lut: None,
        };
        let y_o16 = shard_a16_o16.run_batch_dynamic(&[vec![x_val]])[0][0];
        assert_eq!(
            y_o16.to_bits(),
            dev_o16.to_bits(),
            "A16->O16 evaluator must use device multiply order q * (out_scale * inv_ratio)"
        );

        // Also check A16->O8 matches device `dequant_into` multiply order `q * (out_scale * inv_ratio)`.
        let q8 = 127_f32;
        let dev_o8 = q8 * (out_scale * inv_ratio_16);
        let old_o8 = (q8 * out_scale) * inv_ratio_16;
        assert_ne!(
            dev_o8.to_bits(),
            old_o8.to_bits(),
            "test vector must separate multiply orders by >= 1 ULP for A16->O8"
        );
        let shard_a16_o8 = CachedNpu40Linear {
            out_act_bits: 8,
            ch_params: vec![n40c_quant::PostMacChannelParam {
                bias_i24: 0,
                mult_pos: 32_768,
                mult_neg: 32_768,
                shift_hi: 0,
                shift_lo: 0,
                base_shift_hw: NPU40_POST_MAC_SHIFT_OFFSET as u8,
            }],
            ..shard_a16_o16
        };
        let y_o8 = shard_a16_o8.run_batch_dynamic(&[vec![x_val]])[0][0];
        assert_eq!(
            y_o8.to_bits(),
            dev_o8.to_bits(),
            "A16->O8 evaluator must use device multiply order q * (out_scale * inv_ratio)"
        );
    }

    #[test]
    fn signed_requantization_uses_both_stripes_and_rounds_ties_away() {
        let p = n40c_quant::PostMacChannelParam {
            bias_i24: 0,
            mult_pos: 32768,
            mult_neg: 49152,
            shift_hi: 1,
            shift_lo: 0,
            base_shift_hw: NPU40_POST_MAC_SHIFT_OFFSET as u8,
        };
        assert_eq!(requant_post_mac_with_legacy(1, p, 0, false), 1);
        assert_eq!(requant_post_mac_with_legacy(-1, p, 0, false), 0);
        assert_eq!(requant_post_mac_with_legacy(-4, p, 0, false), -2);
        assert_eq!(requant_post_mac_with_legacy(-1000, p, 0, false), -128);
        assert_eq!(requant_post_mac_with_legacy(1000, p, 0, false), 127);
        assert_eq!(requant_post_mac_with_legacy(1, p, 0, true), 1);
        assert_eq!(requant_post_mac_with_legacy(-4, p, 0, true), -2);
    }

    #[test]
    fn npu40_vm_matches_sim_plan_bit_exact_across_synthetic_2layer_llama_subgraphs() {
        n40c_sim::vm::rule5::allow_unproven_replays_in_tests();
        use crate::llm::{
            CompileLlmOptions, LlamaConfig, SyntheticLlamaModel, compile_llama_to_n40pack,
        };
        use n40c_calib::TensorF32;
        use n40c_container::N40File;
        use n40c_ext::N40PackReader;

        let src = SyntheticLlamaModel::generate(LlamaConfig::synthetic_tiny(), 42);
        let opts = CompileLlmOptions {
            core_mode: n40c_target::CoreMode::Global4,
            ..Default::default()
        };
        let (pack_bytes, summary) = compile_llama_to_n40pack(&src, &opts, None).unwrap();
        assert_eq!(summary.subgraphs_emitted, 15);

        let reader = N40PackReader::parse(&pack_bytes).unwrap();
        let mut tested = 0usize;
        for entry in &reader.manifest.entries {
            if !entry.name.ends_with(".n40") {
                continue;
            }
            let raw = reader.read_entry(&entry.name).unwrap();
            let n40 = N40File::parse(&raw).unwrap();
            let ipt = &n40.bundles[0].inputs[0];
            let k = ipt.logical_shape[2] as usize;
            let in_scale = ipt.scales[0];
            let x_i8: Vec<i8> = (0..k)
                .map(|i| (((i as i32 * 11 + tested as i32 * 7) % 41) - 20) as i8)
                .collect();

            let mut vm = Npu40Vm::new(VmConfig::default()).unwrap();
            let vm_res = vm.run_n40_i8(&n40, &[&x_i8]).unwrap();

            let x_f32: Vec<f32> = x_i8.iter().map(|&v| f32::from(v) * in_scale).collect();
            let plan_out = simulate_n40(
                &n40,
                &TensorF32 {
                    shape: vec![1, k],
                    data: x_f32,
                },
            )
            .unwrap();
            let out_scale = n40.bundles[0].outputs[0].scales[0];
            let plan_i8: Vec<i8> = plan_out
                .data
                .iter()
                .map(|&v| (v / out_scale).round().clamp(-128.0, 127.0) as i8)
                .collect();

            assert_eq!(
                vm_res.outputs[0].data_i8, plan_i8,
                "LLM subgraph {} VM vs SimPlan max_err != 0",
                entry.name
            );
            tested += 1;
        }
        assert_eq!(tested, 15);
    }

    /// W8 64x64 A16/O16 GEMM spec whose calibrated O16 tile base is `b1` (`+8` delta included),
    /// with lane 1 `nib` shifts below lane 0, compiled with its output scales widened by
    /// `2^log2` (the shape of `o16_tile_with` in n40c-target's tests).
    fn o16_case_scales(b1: u8, nib: u8, log2: u8, n: usize) -> Vec<f32> {
        let sh = i32::from(b1) - 31;
        (0..n)
            .map(|c| {
                let lane_sh = sh + if c == 1 { i32::from(nib) } else { 0 };
                (1.0 / (0.75 * 2f64.powi(-lane_sh)) * f64::from(1u32 << log2)) as f32
            })
            .collect()
    }

    /// Tiles that take part of the headroom in their multipliers (base 62 and a nibble-15 lane
    /// at base 47, H=4) compile to the same parameters through the decode, variants and batched
    /// lowerers; every lowerer runs the same in `Npu40Vm`; `CachedNpu40Linear` agrees with the
    /// VM bit for bit; and the outputs stay within one widened LSB plus the multiplier rounding
    /// of the H=1 build's.
    #[test]
    fn divided_o16_multipliers_agree_in_vm_cache_and_every_lowerer() {
        use n40c_target::{
            Npu40GemmIsaKnobs, Npu40GemmSpec, BatchedGemmKnobs, CoreMode, compile_npu40_gemm,
            compile_npu40_gemm_batched, compile_npu40_gemm_variants,
            pack_batched_activations_planar_tile_major, unpack_batched_output_planar_per_oc_tile,
        };
        let (k, n, rows) = (64usize, 64usize, 32usize);
        let w_q = vec![1i8; n * k];
        let w_scales = vec![1.0f32; n];
        let xs: Vec<Vec<f32>> = (0..rows)
            .map(|r| {
                (0..k)
                    .map(|i| ((r * 7 + i * 3) as f32 * 0.37).p_sin() * (1.0 + r as f32))
                    .collect()
            })
            .collect();
        let params = |m: &N40File| {
            m.bundles[0]
                .blobs
                .iter()
                .find(|b| b.kind == BlobKind::Params)
                .expect("params")
                .data[..512]
                .to_vec()
        };
        let mult = |t: &[u8], lane: usize, lo: usize, hi: usize| {
            u32::from(t[lo + lane]) | (u32::from(t[hi + lane]) << 8)
        };
        for (b1, nib) in [(62u8, 0u8), (47, 15)] {
            // Per headroom: parameter tile, cache outputs, widened output scales, inverse ratios.
            let mut runs = Vec::new();
            for log2 in [0u8, 2] {
                let out_scales = o16_case_scales(b1, nib, log2, n);
                let spec = Npu40GemmSpec {
                    name: "divided_o16_case",
                    m: 1,
                    k,
                    n,
                    bits: 8,
                    w_q: &w_q,
                    w_scales: &w_scales,
                    bias: None,
                    in_scale: 1.0,
                    out_scale: out_scales[0],
                    out_scales: Some(&out_scales),
                    n40_version: 8,
                    core_mode: CoreMode::Single,
                    knobs: Npu40GemmIsaKnobs::default()
                        .with_act_bits(16, 16)
                        .with_o16_headroom_log2(log2),
                };
                let decode = compile_npu40_gemm(&spec).expect("decode");
                let variants =
                    compile_npu40_gemm_variants(&spec, &[rows], BatchedGemmKnobs::default())
                        .expect("variants");
                let batched = compile_npu40_gemm_batched(
                    &Npu40GemmSpec { m: rows, ..spec },
                    &BatchedGemmKnobs::default(),
                )
                .expect("batched");
                let tile = params(&decode);
                assert_eq!(params(&variants), tile, "{b1}/{nib} H={log2}: variants");
                assert_eq!(params(&batched), tile, "{b1}/{nib} H={log2}: batched");

                let lin = CachedNpu40Linear::from_n40(&decode).expect("cache");
                let cache = lin.run_batch_dynamic(&xs);
                // The cache's A16 quantization of each row, fed to the VM unchanged.
                let mut inv_ratios = Vec::with_capacity(rows);
                let mut x_rows: Vec<u8> = Vec::with_capacity(rows * 128);
                for x in &xs {
                    let amax = x.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let l2 = x
                        .iter()
                        .map(|&v| f64::from(v) * f64::from(v))
                        .sum::<f64>()
                        .sqrt() as f32;
                    let dyn_in = (amax / (NPU40_A16_MAX as f32))
                        .max((l2 * lin.max_w_l2) / NPU40_ACC_I30_GUARD_MAX)
                        .max(1e-9);
                    inv_ratios.push(dyn_in / spec.in_scale);
                    let q: Vec<i32> = x
                        .iter()
                        .map(|&v| {
                            (v / dyn_in)
                                .round()
                                .clamp(NPU40_A16_MIN as f32, NPU40_A16_MAX as f32)
                                as i32
                        })
                        .collect();
                    x_rows.extend(n40c_quant::encode_a16_s8s8_vec(&q));
                }
                let as_i8 = |v: &[u8]| v.iter().map(|&b| b as i8).collect::<Vec<i8>>();
                let codes = |raw: &[i8]| {
                    let bytes: Vec<u8> = raw.iter().map(|&b| b as u8).collect();
                    n40c_quant::decode_a16_s8s8_vec(&bytes, n)
                };

                // Decode lowerer and the variants file's M=1 variant, one row at a time.
                let mut vm = Npu40Vm::new(VmConfig::default()).unwrap();
                let mut p1 = vm.load_n40_variant(&variants, 1).expect("variant m1");
                let mut per_row = Vec::with_capacity(rows * n);
                for r in 0..rows {
                    let row = as_i8(&x_rows[r * 128..(r + 1) * 128]);
                    let mut vm_d = Npu40Vm::new(VmConfig::default()).unwrap();
                    let d = codes(
                        &vm_d
                            .run_n40_i8(&decode, &[&row])
                            .expect("vm decode")
                            .outputs[0]
                            .data_i8,
                    );
                    let v = codes(
                        &vm.execute_loaded(&mut p1, &[&row]).expect("vm m1").outputs[0].data_i8,
                    );
                    assert_eq!(v, d, "{b1}/{nib} H={log2} row {r}: variants m1 vs decode");
                    for o in 0..n {
                        let want = (d[o] as f32) * (out_scales[o] * inv_ratios[r]);
                        assert_eq!(
                            cache[r][o].to_bits(),
                            want.to_bits(),
                            "{b1}/{nib} H={log2} row {r} ch {o}: cache {} vs VM {want}",
                            cache[r][o]
                        );
                    }
                    per_row.extend(d);
                }
                // The variants file's M=32 variant and the batched lowerer, all rows at once.
                let packed = as_i8(&pack_batched_activations_planar_tile_major(
                    &x_rows, rows, 1, true, 32,
                ));
                let mut vm32 = Npu40Vm::new(VmConfig::default()).unwrap();
                let mut p32 = vm32.load_n40_variant(&variants, rows).expect("variant m32");
                let mut vmb = Npu40Vm::new(VmConfig::default()).unwrap();
                for (label, raw) in [
                    (
                        "variants m32",
                        vm32.execute_loaded(&mut p32, &[&packed])
                            .expect("vm m32")
                            .outputs[0]
                            .data_i8
                            .clone(),
                    ),
                    (
                        "batched",
                        vmb.run_n40_i8(&batched, &[&packed])
                            .expect("vm batched")
                            .outputs[0]
                            .data_i8
                            .clone(),
                    ),
                ] {
                    let bytes: Vec<u8> = raw.iter().map(|&b| b as u8).collect();
                    let unpacked = unpack_batched_output_planar_per_oc_tile(&bytes, rows, 1, true);
                    let got: Vec<i32> = unpacked
                        .chunks(128)
                        .flat_map(|row| n40c_quant::decode_a16_s8s8_vec(row, n))
                        .collect();
                    assert_eq!(got, per_row, "{b1}/{nib} H={log2}: {label}");
                }
                runs.push((tile, cache, out_scales, inv_ratios));
            }
            let (t1, y1, _, inv) = &runs[0];
            let (t4, y4, os4, _) = &runs[1];
            let raise = t4[496] - t1[496];
            assert!(raise < 2, "{b1}/{nib}: the multipliers take part of H=4");
            let d = 2 - u32::from(raise);
            for o in 0..n {
                // Relative multiplier rounding of this lane, both planes.
                let rel = [(192, 256), (320, 384)]
                    .iter()
                    .map(|&(lo, hi)| {
                        let (m1, m4) = (mult(t1, o, lo, hi), mult(t4, o, lo, hi));
                        if m1 == 0 {
                            0.0
                        } else {
                            f64::from((m4 << d).abs_diff(m1)) / f64::from(m1)
                        }
                    })
                    .fold(0.0f64, f64::max);
                for r in 0..rows {
                    let lsb4 = f64::from(os4[o]) * f64::from(inv[r]);
                    let (a, b) = (f64::from(y1[r][o]), f64::from(y4[r][o]));
                    let tol = lsb4 + a.abs() * rel + 1e-6 * a.abs();
                    assert!(
                        (a - b).abs() <= tol,
                        "{b1}/{nib} row {r} ch {o}: H=1 {a} vs H=4 {b} (tol {tol})"
                    );
                }
            }
        }
    }
}
