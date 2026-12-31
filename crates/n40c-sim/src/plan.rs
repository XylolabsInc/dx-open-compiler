// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Graph-level `@MMA.n40c_sim` host reference simulator using `n40c-sim`'s shared exact numerics.
//!
//! Used for `host-reference-only` vision/ONNX containers whose 64-bit vector/depthwise ISA streams
//! are not yet lowered, and as a cross-check oracle for `Npu40Vm`.

use n40c_quant::PortableMath;
use std::borrow::Cow;
use std::collections::HashMap;

use n40c_calib::{TensorF32, apply_fused_act};
use n40c_container::{BlobKind, N40File};
use n40c_ir::FusedAct;
use n40c_quant::{
    NPU40_POST_MAC_SHIFT_OFFSET, decode_post_mac_params, unpack_weights_npu40_int4,
    unpack_weights_npu40_int4_with_interleave, unpack_weights_npu40_int8,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::numerics::{
    dot_i8_i8, requant_post_mac_with_legacy, rounded_div_i8,
    unpack_weights_npu40_int2_with_interleave,
};

#[inline]
fn quantize_f32_to_i8(x: f32, scale: f32) -> i8 {
    (x / scale.max(1e-8)).round().clamp(-128.0, 127.0) as i8
}

const ONE: i128 = 1 << 32;

fn factor(src: f32, dst: f32) -> i128 {
    (f64::from(src) / f64::from(dst) * ONE as f64).round() as i64 as i128
}

fn rescale(q: i8, scale: i128) -> i8 {
    if scale == ONE {
        q
    } else {
        rounded_div_i8(i128::from(q) * scale, ONE)
    }
}

fn broadcast_index(mut index: usize, shape: &[usize], out: &[usize]) -> usize {
    if shape == out {
        return index;
    }
    let mut offset = 0;
    let mut stride = 1;
    for (&dim, &width) in shape.iter().rev().zip(out.iter().rev()) {
        if dim != 1 {
            offset += (index % width) * stride;
        }
        stride *= dim;
        index /= width;
    }
    offset
}

#[derive(Debug, Clone)]
pub struct SimTensor {
    pub shape: Vec<usize>,
    /// Quantized INT8 activations (dequantized value = `q[i] as f32 * scale`).
    pub q: Vec<i8>,
    pub scale: f32,
}

impl SimTensor {
    pub fn from_f32(t: &TensorF32, scale: f32) -> Self {
        let q = t
            .data
            .iter()
            .map(|&v| quantize_f32_to_i8(v, scale))
            .collect();
        Self {
            shape: t.shape.clone(),
            q,
            scale,
        }
    }

    pub fn to_f32(&self) -> TensorF32 {
        TensorF32 {
            shape: self.shape.clone(),
            data: self.q.iter().map(|&v| f32::from(v) * self.scale).collect(),
        }
    }
}

/// Extract the `SimPlan` from `@MMA["n40c_sim"]`.
pub fn load_sim_plan(n40: &N40File) -> Result<SimPlan, String> {
    let mma = n40
        .mma
        .first()
        .ok_or_else(|| "N40 file has no @MMA metadata".to_string())?;
    let json = mma.decode_json().map_err(|e| e.to_string())?;
    let sim_val = json.get("n40c_sim").ok_or_else(|| {
        "N40 @MMA has no n40c_sim execution metadata (not compiled by n40c)".to_string()
    })?;
    serde_json::from_value(sim_val.clone()).map_err(|e| e.to_string())
}

/// Execute a compiled `.n40` container on the host using its packed `0xFF4C` weights,
/// `0xFF44` post-MAC parameter stripes, and `0xFF48` activation LUTs.
pub fn simulate_n40(n40: &N40File, input: &TensorF32) -> Result<TensorF32, String> {
    let outputs = simulate_outputs(n40, input)?;
    match outputs.as_slice() {
        [single] => Ok(single.to_f32()),
        _ => Err("multiple outputs, use simulate_outputs".into()),
    }
}

/// Convert one NCHW tensor to the logical HWC order of `infer_f32`, before
/// the runtime applies `@IPT` scatter or after it has applied `@OPT` gather.
pub fn runtime_order<T: Copy>(shape: &[usize], data: &[T]) -> Vec<T> {
    let [1, c, h, w] = shape else {
        return data.to_vec();
    };
    let mut out = Vec::with_capacity(data.len());
    for i in 0..h * w {
        for channel in 0..*c {
            out.push(data[channel * h * w + i]);
        }
    }
    out
}

/// Logical output in ONNX order. Scale vectors always follow the logical C
/// axis, even if the physical HWC descriptor folds channel tiles into W.
#[derive(Debug, Clone)]
pub struct SimOutput {
    pub shape: Vec<usize>,
    pub q: Vec<i8>,
    pub scales: Vec<f32>,
}

impl SimOutput {
    pub fn to_f32(&self) -> TensorF32 {
        if self.scales.len() > 1 && self.shape.len() == 2 && self.scales.len() == self.shape[1] {
            let oc = self.scales.len();
            return TensorF32 {
                shape: self.shape.clone(),
                data: self
                    .q
                    .iter()
                    .enumerate()
                    .map(|(i, &q)| f32::from(q) * self.scales[i % oc])
                    .collect(),
            };
        }
        let plane = self.q.len() / self.scales.len();
        TensorF32 {
            shape: self.shape.clone(),
            data: self
                .q
                .iter()
                .enumerate()
                .map(|(i, &q)| f32::from(q) * self.scales[i / plane])
                .collect(),
        }
    }
}

/// Return every signed INT8 output without a float round trip (single-input convenience wrapper).
pub fn simulate_outputs(n40: &N40File, input: &TensorF32) -> Result<Vec<SimOutput>, String> {
    simulate_outputs_multi(n40, std::slice::from_ref(input))
}

/// Return every signed INT8 output for a single- or multi-input compiled `.n40` container.
pub fn simulate_outputs_multi(
    n40: &N40File,
    inputs: &[TensorF32],
) -> Result<Vec<SimOutput>, String> {
    let timer = n40c_container::compile_timing::Stage::Simulation.start();
    let plan = load_sim_plan(n40)?;
    if plan.in_act_bits == 16 || plan.out_act_bits == 16 {
        return Err(
            "SimPlan plan-engine supports A8->O8 only; use Npu40Vm (--engine vm) for A16/O16"
                .into(),
        );
    }
    let bundle = n40
        .bundles
        .first()
        .ok_or_else(|| "N40 has no bundles".to_string())?;

    let in_vids: Vec<usize> = if plan.input_vids.is_empty() {
        vec![plan.input_vid]
    } else {
        plan.input_vids.clone()
    };
    let in_shapes: Vec<&[usize]> = if plan.input_shapes.is_empty() {
        vec![plan.input_shape.as_slice()]
    } else {
        plan.input_shapes.iter().map(Vec::as_slice).collect()
    };
    if inputs.len() != in_vids.len() || in_shapes.len() != in_vids.len() {
        return Err(format!(
            "expected {} input(s), got {}",
            in_vids.len(),
            inputs.len()
        ));
    }
    for (idx, (inp, &expected_shape)) in inputs.iter().zip(in_shapes.iter()).enumerate() {
        if inp.shape != expected_shape
            || inp.data.len() != expected_shape.iter().product::<usize>()
            || inp.data.iter().any(|x| !x.is_finite())
        {
            return Err(format!(
                "expected finite input[{idx}] with shape {expected_shape:?}, got {:?}",
                inp.shape
            ));
        }
    }

    let ids = if plan.output_vids.is_empty() {
        std::slice::from_ref(&plan.output_vid)
    } else {
        &plan.output_vids
    };
    if ids.len() != bundle.outputs.len() {
        return Err("output descriptor count mismatch".into());
    }
    let address = |vid: usize| -> Result<u64, String> {
        if plan.addresses.is_empty() {
            return Ok(vid as u64);
        }
        plan.addresses
            .get(vid)
            .copied()
            .filter(|&a| a >= n40c_container::NPU40_DRAM_BASE_ADDR)
            .ok_or_else(|| format!("missing DDR slot for {vid}"))
    };

    let blob = |idx: usize, kind: BlobKind| {
        bundle
            .blobs
            .get(idx)
            .filter(|b| b.kind == kind)
            .map(|b| b.data.as_slice())
            .ok_or_else(|| format!("missing {kind:?} blob {idx}"))
    };
    let params_bytes = plan
        .params_blob_idx
        .map(|i| blob(i, BlobKind::Params))
        .transpose()?
        .unwrap_or(&[]);
    let lut_bytes = plan
        .lut_blob_idx
        .map(|i| blob(i, BlobKind::Lut))
        .transpose()?
        .unwrap_or(&[]);
    let table = |off: usize| {
        lut_bytes
            .get(off..)
            .and_then(|s| s.get(..256))
            .ok_or("missing activation LUT")
    };
    let params = |data: &[u8], off: usize, oc: usize, base: i32| {
        if !(-30..=60).contains(&base) {
            return Err("out-of-range post-MAC shift");
        }
        let bytes = data
            .get(off..)
            .and_then(|s| s.get(..oc.div_ceil(64) * 512))
            .ok_or("truncated post-MAC stripes")?;
        let mut decoded = decode_post_mac_params(bytes, oc);
        if plan.paired_shifts {
            let o16_delta = if plan.out_act_bits == 16 {
                n40c_quant::NPU40_O16_SHIFT_DELTA
            } else {
                0
            };
            let min_hw = (base + NPU40_POST_MAC_SHIFT_OFFSET + o16_delta).clamp(0, 255) as u8;
            let blocks = bytes.as_chunks::<512>().0;
            let actual_min = blocks.iter().map(|block| block[496]).min();
            if actual_min != Some(min_hw)
                || blocks.iter().any(|block| {
                    block[480..496].iter().any(|&b| b != 0)
                        || block[497..512].iter().any(|&b| b != 0)
                })
            {
                return Err("post-MAC shift disagrees with plan");
            }
        } else {
            for (i, p) in decoded.iter_mut().enumerate() {
                let v = bytes[i / 64 * 512 + 448 + i % 64];
                p.shift_lo = v & 15;
                p.shift_hi = v >> 4;
            }
        }
        Ok(decoded)
    };
    let weights =
        |idx: usize, oc: usize, ic: usize, kh: usize, kw: usize, bits: u8, interleave: bool| {
            if !matches!(bits, 2 | 4 | 8) {
                return Err(format!("unsupported weight bitwidth {bits} in blob {idx}"));
            }
            let expected = oc.div_ceil(64) * ic.div_ceil(64) * kh * kw * 512 * usize::from(bits);
            let first = blob(idx, BlobKind::Weights)?;
            let data: Cow<'_, [u8]> = if first.len() == expected {
                Cow::Borrowed(first)
            } else if plan.ops.len() == 1 {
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
                if total != expected {
                    return Err(format!("incorrect weight size in blob {idx}"));
                }
                let mut merged = Vec::with_capacity(total);
                for (_, slice) in striped {
                    merged.extend_from_slice(slice);
                }
                Cow::Owned(merged)
            } else {
                return Err(format!("incorrect weight size in blob {idx}"));
            };
            Ok(match bits {
                2 => unpack_weights_npu40_int2_with_interleave(&data, oc, ic, kh, kw, interleave),
                4 => unpack_weights_npu40_int4_with_interleave(&data, oc, ic, kh, kw, interleave),
                _ => unpack_weights_npu40_int8(&data, oc, ic, kh, kw, interleave),
            })
        };

    let mut env: HashMap<u64, (usize, SimTensor)> = HashMap::new();
    let mut exact_consts: HashMap<usize, Vec<f32>> = HashMap::new();
    for (i, (&vid, inp)) in in_vids.iter().zip(inputs.iter()).enumerate() {
        let sc = bundle
            .inputs
            .get(i)
            .and_then(|t| t.scales.first().copied())
            .or_else(|| plan.input_scales.get(i).copied())
            .unwrap_or(plan.input_scale);
        env.insert(address(vid)?, (vid, SimTensor::from_f32(inp, sc)));
    }

    for op in &plan.ops {
        let get = |idx: usize| -> Result<&SimTensor, String> {
            let vid = *op
                .inputs
                .get(idx)
                .ok_or_else(|| format!("missing input {idx} for {}", op.name))?;
            env.get(&address(vid)?)
                .filter(|(owner, _)| *owner == vid)
                .map(|(_, t)| t)
                .ok_or_else(|| format!("sim missing value {vid} for op {}", op.name))
        };

        let out_t = match &op.kind {
            SimOpKind::Conv2d {
                weight_blob_idx,
                param_byte_offset,
                base_shift,
                lut_byte_offset,
                oc,
                ic,
                kh,
                kw,
                strides,
                pads,
                dilations,
                groups,
                bits,
                act,
                ..
            } => {
                let x = get(0)?;
                let (n, x_ic, ih, iw) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
                let oc_g = *oc / (*groups).max(1);
                let eff_kh = dilations[0] * (kh - 1) + 1;
                let eff_kw = dilations[1] * (kw - 1) + 1;
                let oh = (ih + pads[0] + pads[2] - eff_kh) / strides[0] + 1;
                let ow = (iw + pads[1] + pads[3] - eff_kw) / strides[1] + 1;

                let (w_q, ch_params) = if let Some(idx) = weight_blob_idx {
                    (
                        weights(*idx, *oc, *ic, *kh, *kw, *bits, false)?,
                        params(params_bytes, *param_byte_offset, *oc, *base_shift)?,
                    )
                } else {
                    let layout = n40c_quant::DepthwiseLayout::new(*kh, *kw, *act)
                        .filter(|_| *bits == 8 && *ic == 1 && oc == groups)
                        .ok_or("invalid depthwise geometry")?;
                    let (w, stripes) = lut_bytes
                        .get(*param_byte_offset..)
                        .and_then(|s| layout.unpack(s, *oc))
                        .ok_or("truncated depthwise record")?;
                    (w, params(&stripes, 0, *oc, *base_shift)?)
                };
                let lut = lut_byte_offset.map(table).transpose()?;

                let conv = n40c_calib::conv::ConvPlane {
                    input: [ih, iw],
                    output: [oh, ow],
                    kernel: [*kh, *kw],
                    strides: *strides,
                    dilations: *dilations,
                    pads: *pads,
                };
                let hw_out = oh * ow;
                let mut q_out = vec![0i8; n * (*oc) * hw_out];
                q_out.par_chunks_mut(hw_out).enumerate().for_each_init(
                    || vec![0i64; hw_out],
                    |acc, (no_idx, plane)| {
                        let b = no_idx / *oc;
                        let o = no_idx % *oc;
                        let g = o / oc_g;
                        let ic_start = g * *ic;
                        let w_off_o = o * (*ic) * (*kh) * (*kw);
                        let p = ch_params[o];

                        let start = (b * x_ic + ic_start) * ih * iw;
                        acc.fill(i64::from(p.bias_i24));
                        conv.accumulate(
                            &x.q[start..start + ic * ih * iw],
                            &w_q[w_off_o..w_off_o + ic * kh * kw],
                            acc,
                        );
                        for (v, &sum) in plane.iter_mut().zip(acc.iter()) {
                            let q = requant_post_mac_with_legacy(
                                sum,
                                p,
                                *base_shift,
                                plan.paired_shifts,
                            );
                            *v = if let Some(l) = lut {
                                l[q as u8 as usize] as i8
                            } else if *act == FusedAct::Relu {
                                q.max(0)
                            } else {
                                q
                            };
                        }
                    },
                );

                SimTensor {
                    shape: vec![n, *oc, oh, ow],
                    q: q_out,
                    scale: op.out_scale,
                }
            }
            SimOpKind::Linear {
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
            } => {
                let x = get(0)?;
                let rows = x.q.len() / *ic;
                let w_q = weights(*weight_blob_idx, *oc, *ic, 1, 1, *bits, *bank_interleaved)?;
                let ch_params = params(params_bytes, *param_byte_offset, *oc, *base_shift)?;
                let lut = lut_byte_offset.map(table).transpose()?;

                let mut q_out = vec![0i8; rows * (*oc)];
                if rows == 1 && *oc >= 256 {
                    let x_row = &x.q[..*ic];
                    q_out.par_iter_mut().enumerate().for_each(|(o, dst)| {
                        let w_row = &w_q[o * (*ic)..(o + 1) * (*ic)];
                        let p = ch_params[o];
                        let acc: i64 = if let Some(sm) = smooth_scales {
                            let mut f_acc = f64::from(p.bias_i24);
                            for k in 0..*ic {
                                f_acc +=
                                    (f64::from(x_row[k]) / f64::from(sm[k])) * f64::from(w_row[k]);
                            }
                            f_acc.round() as i64
                        } else {
                            i64::from(p.bias_i24) + dot_i8_i8(x_row, w_row)
                        };
                        let mut qv =
                            requant_post_mac_with_legacy(acc, p, *base_shift, plan.paired_shifts);
                        if let Some(l) = lut {
                            qv = l[qv as u8 as usize] as i8;
                        } else if *act == FusedAct::Relu {
                            qv = qv.max(0);
                        }
                        *dst = qv;
                    });
                } else {
                    q_out
                        .par_chunks_mut(*oc)
                        .enumerate()
                        .for_each(|(r, row_out)| {
                            let x_row = &x.q[r * (*ic)..(r + 1) * (*ic)];
                            for o in 0..*oc {
                                let w_row = &w_q[o * (*ic)..(o + 1) * (*ic)];
                                let p = ch_params[o];
                                let acc: i64 = if let Some(sm) = smooth_scales {
                                    let mut f_acc = f64::from(p.bias_i24);
                                    for k in 0..*ic {
                                        f_acc += (f64::from(x_row[k]) / f64::from(sm[k]))
                                            * f64::from(w_row[k]);
                                    }
                                    f_acc.round() as i64
                                } else {
                                    i64::from(p.bias_i24) + dot_i8_i8(x_row, w_row)
                                };
                                let mut qv = requant_post_mac_with_legacy(
                                    acc,
                                    p,
                                    *base_shift,
                                    plan.paired_shifts,
                                );
                                if let Some(l) = lut {
                                    qv = l[qv as u8 as usize] as i8;
                                } else if *act == FusedAct::Relu {
                                    qv = qv.max(0);
                                }
                                row_out[o] = qv;
                            }
                        });
                }

                SimTensor {
                    shape: op.out_shape.clone(),
                    q: q_out,
                    scale: op.out_scale,
                }
            }
            SimOpKind::SwiGlu {
                gate_blob_idx,
                up_blob_idx,
                down_blob_idx,
                gate_scales,
                up_scales,
                down_scales,
                d,
                ff,
                bits,
            } => {
                let x = get(0)?;
                let rows = x.q.len() / *d;
                let unpack = |bidx: usize, oc: usize, ic: usize| -> Vec<i8> {
                    let b = &bundle.blobs[bidx].data;
                    match *bits {
                        2 => unpack_weights_npu40_int2_with_interleave(b, oc, ic, 1, 1, false),
                        4 => unpack_weights_npu40_int4(b, oc, ic, 1, 1),
                        _ => unpack_weights_npu40_int8(b, oc, ic, 1, 1, false),
                    }
                };
                let wg = unpack(*gate_blob_idx, *ff, *d);
                let wu = unpack(*up_blob_idx, *ff, *d);
                let wd = unpack(*down_blob_idx, *d, *ff);

                let mut out_f = vec![0.0f32; rows * (*d)];
                for r in 0..rows {
                    let xr = &x.q[r * (*d)..(r + 1) * (*d)];
                    let mut hid = vec![0.0f32; *ff];
                    for f in 0..*ff {
                        let mut ag = 0i64;
                        let mut au = 0i64;
                        for j in 0..*d {
                            let xj = i64::from(xr[j]);
                            ag += xj * i64::from(wg[f * (*d) + j]);
                            au += xj * i64::from(wu[f * (*d) + j]);
                        }
                        let g_f = (ag as f32) * x.scale * gate_scales[f];
                        let u_f = (au as f32) * x.scale * up_scales[f];
                        hid[f] = apply_fused_act(g_f, FusedAct::Silu) * u_f;
                    }
                    let h_max = hid.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let h_sc = (h_max / 127.0).max(1e-6);
                    let h_q: Vec<i8> = hid.iter().map(|&v| quantize_f32_to_i8(v, h_sc)).collect();
                    for o in 0..*d {
                        let mut ad = 0i64;
                        for f in 0..*ff {
                            ad += i64::from(h_q[f]) * i64::from(wd[o * (*ff) + f]);
                        }
                        out_f[r * (*d) + o] = (ad as f32) * h_sc * down_scales[o];
                    }
                }
                SimTensor::from_f32(
                    &TensorF32 {
                        shape: op.out_shape.clone(),
                        data: out_f,
                    },
                    op.out_scale,
                )
            }
            SimOpKind::MaxPool2d {
                kernel,
                strides,
                pads,
            } => {
                let x = get(0)?;
                let (n, c, ih, iw) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
                let oh = (ih + pads[0] + pads[2] - kernel[0]) / strides[0] + 1;
                let ow = (iw + pads[1] + pads[3] - kernel[1]) / strides[1] + 1;
                let mut q_out = vec![0i8; n * c * oh * ow];
                for b in 0..n {
                    for ch in 0..c {
                        let in_b = (b * c + ch) * ih * iw;
                        let out_b = (b * c + ch) * oh * ow;
                        for y in 0..oh {
                            for xp in 0..ow {
                                let mut m = i8::MIN;
                                for ky in 0..kernel[0] {
                                    let iy = (y * strides[0] + ky) as isize - pads[0] as isize;
                                    if iy < 0 || iy >= ih as isize {
                                        continue;
                                    }
                                    for kx in 0..kernel[1] {
                                        let ix = (xp * strides[1] + kx) as isize - pads[1] as isize;
                                        if ix < 0 || ix >= iw as isize {
                                            continue;
                                        }
                                        m = m.max(x.q[in_b + iy as usize * iw + ix as usize]);
                                    }
                                }
                                q_out[out_b + y * ow + xp] =
                                    rescale(m, factor(x.scale, op.out_scale));
                            }
                        }
                    }
                }
                SimTensor {
                    shape: vec![n, c, oh, ow],
                    q: q_out,
                    scale: op.out_scale,
                }
            }
            SimOpKind::AvgPool2d {
                kernel,
                strides,
                pads,
            } => {
                let x = get(0)?;
                let (n, c, ih, iw) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
                let oh = (ih + pads[0] + pads[2] - kernel[0]) / strides[0] + 1;
                let ow = (iw + pads[1] + pads[3] - kernel[1]) / strides[1] + 1;
                let mut q_out = vec![0i8; n * c * oh * ow];
                for b in 0..n {
                    for ch in 0..c {
                        let in_b = (b * c + ch) * ih * iw;
                        let out_b = (b * c + ch) * oh * ow;
                        for y in 0..oh {
                            for xp in 0..ow {
                                let mut s = 0i32;
                                let mut cnt = 0i32;
                                for ky in 0..kernel[0] {
                                    let iy = (y * strides[0] + ky) as isize - pads[0] as isize;
                                    if iy < 0 || iy >= ih as isize {
                                        continue;
                                    }
                                    for kx in 0..kernel[1] {
                                        let ix = (xp * strides[1] + kx) as isize - pads[1] as isize;
                                        if ix < 0 || ix >= iw as isize {
                                            continue;
                                        }
                                        s += i32::from(x.q[in_b + iy as usize * iw + ix as usize]);
                                        cnt += 1;
                                    }
                                }
                                q_out[out_b + y * ow + xp] = rounded_div_i8(
                                    i128::from(s) * factor(x.scale, op.out_scale),
                                    i128::from(cnt.max(1)) * ONE,
                                );
                            }
                        }
                    }
                }
                SimTensor {
                    shape: vec![n, c, oh, ow],
                    q: q_out,
                    scale: op.out_scale,
                }
            }
            SimOpKind::Spatial(spatial) => {
                let tensors = (0..op.inputs.len())
                    .map(get)
                    .collect::<Result<Vec<_>, _>>()?;
                if matches!(spatial, n40c_ir::Spatial::Resize { linear: true, .. }) {
                    let f_tensors: Vec<TensorF32> = tensors.iter().map(|t| t.to_f32()).collect();
                    let inputs_f: Vec<_> = f_tensors
                        .iter()
                        .map(|t| (t.shape.as_slice(), t.data.as_slice()))
                        .collect();
                    let data = spatial.apply_f32(&inputs_f)?;
                    SimTensor::from_f32(
                        &TensorF32 {
                            shape: op.out_shape.clone(),
                            data,
                        },
                        op.out_scale,
                    )
                } else {
                    let inputs: Vec<_> = tensors
                        .iter()
                        .map(|t| (t.shape.as_slice(), t.q.as_slice()))
                        .collect();
                    let factors: Vec<_> = tensors
                        .iter()
                        .map(|t| factor(t.scale, op.out_scale))
                        .collect();
                    let q = spatial.apply(&inputs, |i, v| rescale(v, factors[i]))?;
                    SimTensor {
                        shape: op.out_shape.clone(),
                        q,
                        scale: op.out_scale,
                    }
                }
            }
            SimOpKind::GlobalAvgPool => {
                let x = get(0)?;
                let (n, c, ih, iw) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
                let hw = (ih * iw).max(1);
                let mut q_out = vec![0i8; n * c];
                for b in 0..n {
                    for ch in 0..c {
                        let base = (b * c + ch) * hw;
                        let s: i32 = x.q[base..base + hw].iter().map(|&v| i32::from(v)).sum();
                        q_out[b * c + ch] = rounded_div_i8(
                            i128::from(s) * factor(x.scale, op.out_scale),
                            hw as i128 * ONE,
                        );
                    }
                }
                SimTensor {
                    shape: vec![n, c, 1, 1],
                    q: q_out,
                    scale: op.out_scale,
                }
            }
            SimOpKind::Flatten { .. }
            | SimOpKind::Reshape
            | SimOpKind::Squeeze
            | SimOpKind::Unsqueeze
            | SimOpKind::Identity => {
                let x = get(0)?;
                SimTensor {
                    shape: op.out_shape.clone(),
                    q: x.q.clone(),
                    scale: op.out_scale,
                }
            }
            SimOpKind::Transpose { perm } => {
                let x = get(0)?;
                let rank = x.shape.len();
                let p: Vec<usize> = if perm.is_empty() {
                    (0..rank).rev().collect()
                } else {
                    perm.clone()
                };
                let mut in_strides = vec![1usize; rank];
                for i in (0..rank.saturating_sub(1)).rev() {
                    in_strides[i] = in_strides[i + 1] * x.shape[i + 1];
                }
                let mut q_out = vec![0i8; x.q.len()];
                for (out_idx, slot) in q_out.iter_mut().enumerate() {
                    let mut rem = out_idx;
                    let mut in_idx = 0usize;
                    for d in (0..rank).rev() {
                        let coord = rem % op.out_shape[d];
                        rem /= op.out_shape[d];
                        in_idx += coord * in_strides[p[d]];
                    }
                    *slot = x.q[in_idx];
                }
                SimTensor {
                    shape: op.out_shape.clone(),
                    q: q_out,
                    scale: op.out_scale,
                }
            }
            SimOpKind::RmsNorm { gamma, eps } => {
                let xf = get(0)?.to_f32();
                let d = *xf.shape.last().unwrap_or(&1);
                let mut out = vec![0.0f32; xf.data.len()];
                for (r, row) in xf.data.chunks_exact(d).enumerate() {
                    let ms = row.iter().map(|&v| v * v).sum::<f32>() / d as f32;
                    let inv = 1.0 / (ms + eps).sqrt();
                    for j in 0..d {
                        out[r * d + j] = row[j] * inv * gamma[j];
                    }
                }
                SimTensor::from_f32(
                    &TensorF32 {
                        shape: op.out_shape.clone(),
                        data: out,
                    },
                    op.out_scale,
                )
            }
            SimOpKind::LayerNorm { gamma, beta, eps } => {
                let xf = get(0)?.to_f32();
                let d = *xf.shape.last().unwrap_or(&1);
                let mut out = vec![0.0f32; xf.data.len()];
                for (r, row) in xf.data.chunks_exact(d).enumerate() {
                    let mean = row.iter().sum::<f32>() / d as f32;
                    let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
                    let inv = 1.0 / (var + eps).sqrt();
                    for j in 0..d {
                        let b = beta.as_ref().map(|bb| bb[j]).unwrap_or(0.0);
                        out[r * d + j] = (row[j] - mean) * inv * gamma[j] + b;
                    }
                }
                SimTensor::from_f32(
                    &TensorF32 {
                        shape: op.out_shape.clone(),
                        data: out,
                    },
                    op.out_scale,
                )
            }
            SimOpKind::GqaAttention { scale } => {
                let qf = get(0)?.to_f32();
                let kf = get(1)?.to_f32();
                let vf = get(2)?.to_f32();
                let rank = qf.shape.len();
                let seq = qf.shape[rank - 2];
                let dim = qf.shape[rank - 1];
                let batch: usize = qf.shape[..rank - 2].iter().product::<usize>().max(1);
                let mut out = vec![0.0f32; batch * seq * dim];
                for bi in 0..batch {
                    let off = bi * seq * dim;
                    for i in 0..seq {
                        let mut scores = vec![0.0f32; seq];
                        let mut m = f32::NEG_INFINITY;
                        for j in 0..seq {
                            let mut s = 0.0f32;
                            for k in 0..dim {
                                s += qf.data[off + i * dim + k] * kf.data[off + j * dim + k];
                            }
                            s *= *scale;
                            scores[j] = s;
                            m = m.max(s);
                        }
                        let mut sum = 0.0f32;
                        for s in &mut scores {
                            *s = (*s - m).p_exp();
                            sum += *s;
                        }
                        for j in 0..seq {
                            let p = scores[j] / sum.max(1e-12);
                            for k in 0..dim {
                                out[off + i * dim + k] += p * vf.data[off + j * dim + k];
                            }
                        }
                    }
                }
                SimTensor::from_f32(
                    &TensorF32 {
                        shape: op.out_shape.clone(),
                        data: out,
                    },
                    op.out_scale,
                )
            }
            SimOpKind::Add | SimOpKind::Sub | SimOpKind::Mul | SimOpKind::Div => {
                let (a, b) = (get(0)?, get(1)?);
                let sa = factor(a.scale, op.out_scale);
                let sb = factor(b.scale, op.out_scale);
                let product = factor(a.scale * b.scale, op.out_scale);
                let q = (0..op.out_shape.iter().product())
                    .map(|i| {
                        let x = a.q[broadcast_index(i, &a.shape, &op.out_shape)];
                        let y = b.q[broadcast_index(i, &b.shape, &op.out_shape)];
                        match op.kind {
                            SimOpKind::Add => {
                                rounded_div_i8(i128::from(x) * sa + i128::from(y) * sb, ONE)
                            }
                            SimOpKind::Sub => {
                                rounded_div_i8(i128::from(x) * sa - i128::from(y) * sb, ONE)
                            }
                            SimOpKind::Mul => {
                                rounded_div_i8(i128::from(x) * i128::from(y) * product, ONE)
                            }
                            _ => quantize_f32_to_i8(
                                (f32::from(x) * a.scale) / (f32::from(y) * b.scale),
                                op.out_scale,
                            ),
                        }
                    })
                    .collect();
                SimTensor {
                    shape: op.out_shape.clone(),
                    q,
                    scale: op.out_scale,
                }
            }
            SimOpKind::Relu => {
                let x = get(0)?;
                let ratio = factor(x.scale, op.out_scale);
                SimTensor {
                    shape: x.shape.clone(),
                    q: x.q.iter().map(|&v| rescale(v.max(0), ratio)).collect(),
                    scale: op.out_scale,
                }
            }
            SimOpKind::Lut { byte_offset } => {
                let lut = table(*byte_offset)?;
                let x = get(0)?;
                SimTensor {
                    shape: x.shape.clone(),
                    q: x.q.iter().map(|&v| lut[v as u8 as usize] as i8).collect(),
                    scale: op.out_scale,
                }
            }
            SimOpKind::Clip { min, max } => {
                let xf = get(0)?.to_f32();
                let data = xf.data.iter().map(|&v| v.clamp(*min, *max)).collect();
                SimTensor::from_f32(
                    &TensorF32 {
                        shape: xf.shape,
                        data,
                    },
                    op.out_scale,
                )
            }
            SimOpKind::Gelu | SimOpKind::Silu | SimOpKind::Sigmoid | SimOpKind::Tanh => {
                let xf = get(0)?.to_f32();
                let data = xf
                    .data
                    .iter()
                    .map(|&v| match op.kind {
                        SimOpKind::Gelu => apply_fused_act(v, FusedAct::Gelu),
                        SimOpKind::Silu => apply_fused_act(v, FusedAct::Silu),
                        SimOpKind::Tanh => v.p_tanh(),
                        _ => 1.0 / (1.0 + (-v).p_exp()),
                    })
                    .collect();
                SimTensor::from_f32(
                    &TensorF32 {
                        shape: xf.shape,
                        data,
                    },
                    op.out_scale,
                )
            }
            SimOpKind::Unary(f) => {
                let xf = get(0)?.to_f32();
                let data = xf.data.iter().map(|&v| f.apply(v)).collect();
                SimTensor::from_f32(
                    &TensorF32 {
                        shape: xf.shape,
                        data,
                    },
                    op.out_scale,
                )
            }
            SimOpKind::Elu { alpha } => {
                let xf = get(0)?.to_f32();
                let data = xf
                    .data
                    .iter()
                    .map(|&v| {
                        if v >= 0.0 {
                            v
                        } else {
                            *alpha * (v.p_exp() - 1.0)
                        }
                    })
                    .collect();
                SimTensor::from_f32(
                    &TensorF32 {
                        shape: xf.shape,
                        data,
                    },
                    op.out_scale,
                )
            }
            SimOpKind::Pow => {
                let a = get(0)?.to_f32();
                let b_vid = op.inputs[1];
                let b_data = exact_consts
                    .get(&b_vid)
                    .cloned()
                    .unwrap_or_else(|| get(1).map(|t| t.to_f32().data).unwrap_or_default());
                let b_shape = &get(1)?.shape;
                let total: usize = op.out_shape.iter().product();
                let data: Vec<f32> = (0..total)
                    .map(|i| {
                        let x = a.data[broadcast_index(i, &a.shape, &op.out_shape)];
                        let y = b_data[broadcast_index(i, b_shape, &op.out_shape)];
                        x.p_powf(y)
                    })
                    .collect();
                SimTensor::from_f32(
                    &TensorF32 {
                        shape: op.out_shape.clone(),
                        data,
                    },
                    op.out_scale,
                )
            }
            SimOpKind::Sqrt => {
                let xf = get(0)?.to_f32();
                let data = xf.data.iter().map(|&v| v.sqrt()).collect();
                SimTensor::from_f32(
                    &TensorF32 {
                        shape: xf.shape,
                        data,
                    },
                    op.out_scale,
                )
            }
            SimOpKind::Pad { pads, value, mode } => {
                let xf = get(0)?.to_f32();
                let rank = xf.shape.len();
                let mut in_strides = vec![1usize; rank];
                for d in (0..rank.saturating_sub(1)).rev() {
                    in_strides[d] = in_strides[d + 1] * xf.shape[d + 1];
                }
                let total: usize = op.out_shape.iter().product::<usize>().max(1);
                let mut data = vec![*value; total];
                for (out_idx, slot) in data.iter_mut().enumerate().take(total) {
                    let mut rem = out_idx;
                    let mut in_idx = 0usize;
                    let mut oob = false;
                    for d in (0..rank).rev() {
                        let oc = rem % op.out_shape[d];
                        rem /= op.out_shape[d];
                        let ic = oc as isize - pads[d] as isize;
                        let dim = xf.shape[d] as isize;
                        let mapped = if ic >= 0 && ic < dim {
                            ic as usize
                        } else {
                            match mode {
                                n40c_ir::PadMode::Constant => {
                                    oob = true;
                                    0
                                }
                                n40c_ir::PadMode::Edge => ic.clamp(0, dim - 1) as usize,
                                n40c_ir::PadMode::Reflect => {
                                    let mut r = ic;
                                    let span = (dim - 1).max(1);
                                    while r < 0 || r >= dim {
                                        if r < 0 {
                                            r = -r;
                                        }
                                        if r >= dim {
                                            r = 2 * span - r;
                                        }
                                    }
                                    r as usize
                                }
                            }
                        };
                        in_idx += mapped * in_strides[d];
                    }
                    if !oob {
                        *slot = xf.data[in_idx];
                    }
                }
                SimTensor::from_f32(
                    &TensorF32 {
                        shape: op.out_shape.clone(),
                        data,
                    },
                    op.out_scale,
                )
            }
            SimOpKind::ReduceMean { axes, .. }
            | SimOpKind::ReduceSum { axes, .. }
            | SimOpKind::ReduceMax { axes, .. }
            | SimOpKind::ReduceL2 { axes, .. } => {
                let xf = get(0)?.to_f32();
                let rank = xf.shape.len();
                let norm_axes: Vec<usize> = if axes.is_empty() {
                    (0..rank).collect()
                } else {
                    axes.iter()
                        .map(|&a| {
                            if a < 0 {
                                (a + rank as i64) as usize
                            } else {
                                a as usize
                            }
                        })
                        .collect()
                };
                let mut is_red = vec![false; rank];
                for &ax in &norm_axes {
                    if ax < rank {
                        is_red[ax] = true;
                    }
                }
                let mut kept_shape = Vec::with_capacity(rank);
                let mut red_count = 1usize;
                for (d, &sz) in xf.shape.iter().enumerate() {
                    if is_red[d] {
                        kept_shape.push(1);
                        red_count *= sz;
                    } else {
                        kept_shape.push(sz);
                    }
                }
                let out_numel: usize = kept_shape.iter().product::<usize>().max(1);
                let mut kept_strides = vec![1usize; rank];
                for d in (0..rank.saturating_sub(1)).rev() {
                    kept_strides[d] = kept_strides[d + 1] * kept_shape[d + 1];
                }
                let init = if matches!(op.kind, SimOpKind::ReduceMax { .. }) {
                    f32::NEG_INFINITY
                } else {
                    0.0
                };
                let mut acc = vec![init; out_numel];
                for (in_idx, &v) in xf.data.iter().enumerate() {
                    let mut rem = in_idx;
                    let mut out_idx = 0usize;
                    for d in (0..rank).rev() {
                        let c = rem % xf.shape[d];
                        rem /= xf.shape[d];
                        if !is_red[d] {
                            out_idx += c * kept_strides[d];
                        }
                    }
                    match op.kind {
                        SimOpKind::ReduceMean { .. } | SimOpKind::ReduceSum { .. } => {
                            acc[out_idx] += v
                        }
                        SimOpKind::ReduceMax { .. } => acc[out_idx] = acc[out_idx].max(v),
                        SimOpKind::ReduceL2 { .. } => acc[out_idx] += v * v,
                        _ => {}
                    }
                }
                if matches!(op.kind, SimOpKind::ReduceMean { .. }) {
                    let inv = 1.0 / red_count.max(1) as f32;
                    for v in &mut acc {
                        *v *= inv;
                    }
                } else if matches!(op.kind, SimOpKind::ReduceL2 { .. }) {
                    for v in &mut acc {
                        *v = v.sqrt();
                    }
                }
                SimTensor::from_f32(
                    &TensorF32 {
                        shape: op.out_shape.clone(),
                        data: acc,
                    },
                    op.out_scale,
                )
            }
            SimOpKind::Expand => {
                let x = get(0)?;
                let ratio = factor(x.scale, op.out_scale);
                let total: usize = op.out_shape.iter().product();
                let q = (0..total)
                    .map(|i| rescale(x.q[broadcast_index(i, &x.shape, &op.out_shape)], ratio))
                    .collect();
                SimTensor {
                    shape: op.out_shape.clone(),
                    q,
                    scale: op.out_scale,
                }
            }
            SimOpKind::Gather { axis } => {
                let data_t = get(0)?;
                let idx_t = get(1)?;
                let idx_vals: Cow<'_, [f32]> = match exact_consts.get(&op.inputs[1]) {
                    Some(v) => Cow::Borrowed(v.as_slice()),
                    None => Cow::Owned(idx_t.to_f32().data),
                };
                let rank = data_t.shape.len();
                let ax = if *axis < 0 {
                    (*axis + rank as i64) as usize
                } else {
                    *axis as usize
                };
                let outer: usize = data_t.shape[..ax].iter().product::<usize>().max(1);
                let inner: usize = data_t.shape[ax + 1..].iter().product::<usize>().max(1);
                let axis_dim = data_t.shape[ax] as i64;
                let ratio = factor(data_t.scale, op.out_scale);
                let mut q = Vec::with_capacity(outer * idx_vals.len() * inner);
                for o in 0..outer {
                    for &raw_i in idx_vals.iter() {
                        let mut idx = raw_i.round() as i64;
                        if idx < 0 {
                            idx += axis_dim;
                        }
                        if idx < 0 || idx >= axis_dim {
                            return Err(format!("Gather index {raw_i} out of bounds"));
                        }
                        let base = (o * data_t.shape[ax] + idx as usize) * inner;
                        q.extend(
                            data_t.q[base..base + inner]
                                .iter()
                                .map(|&v| rescale(v, ratio)),
                        );
                    }
                }
                SimTensor {
                    shape: op.out_shape.clone(),
                    q,
                    scale: op.out_scale,
                }
            }
            SimOpKind::GatherNd { batch_dims } => {
                let data_t = get(0)?;
                let idx_t = get(1)?;
                let idx_vals: Cow<'_, [f32]> = match exact_consts.get(&op.inputs[1]) {
                    Some(v) => Cow::Borrowed(v.as_slice()),
                    None => Cow::Owned(idx_t.to_f32().data),
                };
                let k = *idx_t.shape.last().ok_or("GatherND empty indices")?;
                let batch_size: usize =
                    data_t.shape[..*batch_dims].iter().product::<usize>().max(1);
                let idx_outer: usize = idx_t.shape[*batch_dims..idx_t.shape.len() - 1]
                    .iter()
                    .product::<usize>()
                    .max(1);
                let slice_size: usize = data_t.shape[*batch_dims + k..]
                    .iter()
                    .product::<usize>()
                    .max(1);
                let data_batch_stride: usize =
                    data_t.shape[*batch_dims..].iter().product::<usize>().max(1);
                let mut k_strides = vec![slice_size; k];
                for i in (0..k.saturating_sub(1)).rev() {
                    k_strides[i] = k_strides[i + 1] * data_t.shape[*batch_dims + i + 1];
                }
                let ratio = factor(data_t.scale, op.out_scale);
                let mut q = Vec::with_capacity(batch_size * idx_outer * slice_size);
                for b in 0..batch_size {
                    for j in 0..idx_outer {
                        let idx_base = (b * idx_outer + j) * k;
                        let mut data_off = b * data_batch_stride;
                        for i in 0..k {
                            let dim = data_t.shape[*batch_dims + i] as i64;
                            let mut c = idx_vals[idx_base + i].round() as i64;
                            if c < 0 {
                                c += dim;
                            }
                            if c < 0 || c >= dim {
                                return Err(format!("GatherND index {c} out of range"));
                            }
                            data_off += c as usize * k_strides[i];
                        }
                        q.extend(
                            data_t.q[data_off..data_off + slice_size]
                                .iter()
                                .map(|&v| rescale(v, ratio)),
                        );
                    }
                }
                SimTensor {
                    shape: op.out_shape.clone(),
                    q,
                    scale: op.out_scale,
                }
            }
            SimOpKind::Where => {
                let c_t = get(0)?;
                let x_t = get(1)?;
                let y_t = get(2)?;
                let c_vals: Cow<'_, [f32]> = match exact_consts.get(&op.inputs[0]) {
                    Some(v) => Cow::Borrowed(v.as_slice()),
                    None => Cow::Owned(c_t.to_f32().data),
                };
                let x_vals: Cow<'_, [f32]> = match exact_consts.get(&op.inputs[1]) {
                    Some(v) => Cow::Borrowed(v.as_slice()),
                    None => Cow::Owned(x_t.to_f32().data),
                };
                let y_vals: Cow<'_, [f32]> = match exact_consts.get(&op.inputs[2]) {
                    Some(v) => Cow::Borrowed(v.as_slice()),
                    None => Cow::Owned(y_t.to_f32().data),
                };
                let total: usize = op.out_shape.iter().product::<usize>().max(1);
                let mut f_out = Vec::with_capacity(total);
                let mut has_nonfinite = false;
                for i in 0..total {
                    let cv = c_vals[broadcast_index(i, &c_t.shape, &op.out_shape)];
                    let v = if cv != 0.0 {
                        x_vals[broadcast_index(i, &x_t.shape, &op.out_shape)]
                    } else {
                        y_vals[broadcast_index(i, &y_t.shape, &op.out_shape)]
                    };
                    if !v.is_finite() {
                        has_nonfinite = true;
                    }
                    f_out.push(v);
                }
                if has_nonfinite {
                    exact_consts.insert(op.output, f_out.clone());
                }
                SimTensor::from_f32(
                    &TensorF32 {
                        shape: op.out_shape.clone(),
                        data: f_out,
                    },
                    op.out_scale,
                )
            }
            SimOpKind::Tile { repeats } => {
                let x = get(0)?;
                let rank = x.shape.len();
                let mut in_strides = vec![1usize; rank];
                for d in (0..rank.saturating_sub(1)).rev() {
                    in_strides[d] = in_strides[d + 1] * x.shape[d + 1];
                }
                let _ = repeats;
                let total: usize = op.out_shape.iter().product::<usize>().max(1);
                let ratio = factor(x.scale, op.out_scale);
                let mut q = vec![0i8; total];
                for (idx, slot) in q.iter_mut().enumerate().take(total) {
                    let mut rem = idx;
                    let mut in_idx = 0usize;
                    for d in (0..rank).rev() {
                        let c = rem % op.out_shape[d];
                        rem /= op.out_shape[d];
                        in_idx += (c % x.shape[d]) * in_strides[d];
                    }
                    *slot = rescale(x.q[in_idx], ratio);
                }
                SimTensor {
                    shape: op.out_shape.clone(),
                    q,
                    scale: op.out_scale,
                }
            }
            SimOpKind::Softmax => {
                let x_t = get(0)?;
                let xf = match exact_consts.get(&op.inputs[0]) {
                    Some(v) => TensorF32 {
                        shape: x_t.shape.clone(),
                        data: v.clone(),
                    },
                    None => x_t.to_f32(),
                };
                let d = *xf.shape.last().unwrap_or(&1);
                let mut data = vec![0.0f32; xf.data.len()];
                for (r, row) in xf.data.chunks_exact(d).enumerate() {
                    let m = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                    let exps: Vec<f32> = row.iter().map(|&v| (v - m).p_exp()).collect();
                    let s: f32 = exps.iter().sum::<f32>().max(1e-12);
                    for j in 0..d {
                        data[r * d + j] = exps[j] / s;
                    }
                }
                SimTensor::from_f32(
                    &TensorF32 {
                        shape: xf.shape,
                        data,
                    },
                    op.out_scale,
                )
            }
            SimOpKind::SoftmaxAxis { axis } => {
                let x_t = get(0)?;
                let xf = match exact_consts.get(&op.inputs[0]) {
                    Some(v) => TensorF32 {
                        shape: x_t.shape.clone(),
                        data: v.clone(),
                    },
                    None => x_t.to_f32(),
                };
                let rank = xf.shape.len();
                let ax = if *axis < 0 {
                    (*axis + rank as i32).clamp(0, rank as i32 - 1) as usize
                } else {
                    (*axis as usize).min(rank.saturating_sub(1))
                };
                let d = xf.shape[ax];
                let outer: usize = xf.shape[..ax].iter().product::<usize>().max(1);
                let inner: usize = xf.shape[ax + 1..].iter().product::<usize>().max(1);
                let mut data = vec![0.0f32; xf.data.len()];
                for o in 0..outer {
                    for i in 0..inner {
                        let mut m = f32::NEG_INFINITY;
                        for k in 0..d {
                            m = m.max(xf.data[(o * d + k) * inner + i]);
                        }
                        let mut s = 0.0f32;
                        for k in 0..d {
                            let e = (xf.data[(o * d + k) * inner + i] - m).p_exp();
                            data[(o * d + k) * inner + i] = e;
                            s += e;
                        }
                        let inv = 1.0 / s.max(1e-12);
                        for k in 0..d {
                            data[(o * d + k) * inner + i] *= inv;
                        }
                    }
                }
                SimTensor::from_f32(
                    &TensorF32 {
                        shape: xf.shape,
                        data,
                    },
                    op.out_scale,
                )
            }
            SimOpKind::RoPE { head_dim, theta } => {
                let mut xf = get(0)?.to_f32();
                let half = head_dim / 2;
                let seq = xf
                    .shape
                    .get(xf.shape.len().saturating_sub(2))
                    .copied()
                    .unwrap_or(1);
                for (ri, row) in xf.data.chunks_exact_mut(*head_dim).enumerate() {
                    let pos = (ri % seq) as f32;
                    for i in 0..half {
                        let freq = pos / theta.p_powf((2 * i) as f32 / *head_dim as f32);
                        let (s, c) = (freq.p_sin(), freq.p_cos());
                        let x0 = row[i];
                        let x1 = row[i + half];
                        row[i] = x0 * c - x1 * s;
                        row[i + half] = x0 * s + x1 * c;
                    }
                }
                SimTensor::from_f32(&xf, op.out_scale)
            }
            SimOpKind::MatMul => {
                let af = get(0)?.to_f32();
                let bf = get(1)?.to_f32();
                let ra = af.shape.len();
                let rb = bf.shape.len();
                let m = af.shape[ra - 2];
                let k = af.shape[ra - 1];
                let n = bf.shape[rb - 1];
                let lead_out = &op.out_shape[..op.out_shape.len() - 2];
                let batch: usize = lead_out.iter().product::<usize>().max(1);
                let mut data = vec![0.0f32; batch * m * n];
                for bi in 0..batch {
                    let ab = broadcast_index(bi, &af.shape[..ra - 2], lead_out);
                    let bb = broadcast_index(bi, &bf.shape[..rb - 2], lead_out);
                    for i in 0..m {
                        for j in 0..n {
                            let mut acc = 0.0f32;
                            for p in 0..k {
                                acc += af.data[ab * m * k + i * k + p]
                                    * bf.data[bb * k * n + p * n + j];
                            }
                            data[bi * m * n + i * n + j] = acc;
                        }
                    }
                }
                SimTensor::from_f32(
                    &TensorF32 {
                        shape: op.out_shape.clone(),
                        data,
                    },
                    op.out_scale,
                )
            }
            SimOpKind::Constant { shape, data } => {
                exact_consts.insert(op.output, data.clone());
                SimTensor::from_f32(
                    &TensorF32 {
                        shape: shape.clone(),
                        data: data.clone(),
                    },
                    op.out_scale,
                )
            }
        };

        if out_t.shape != op.out_shape || out_t.q.len() != op.out_shape.iter().product::<usize>() {
            return Err(format!("invalid output geometry at {}", op.name));
        }
        env.insert(address(op.output)?, (op.output, out_t));
    }

    let result = ids
        .iter()
        .zip(&bundle.outputs)
        .map(|(&vid, desc)| {
            let (_, tensor) = env
                .remove(&address(vid)?)
                .filter(|(owner, _)| *owner == vid)
                .ok_or("sim output tensor missing")?;
            if desc
                .logical_shape
                .iter()
                .map(|&v| v as usize)
                .product::<usize>()
                != tensor.q.len()
            {
                return Err("output length disagrees with @OPT".into());
            }
            if desc.scales.len() != 1
                && !matches!(tensor.shape.as_slice(), [1, c, _, _] if *c == desc.scales.len())
                && !matches!(tensor.shape.as_slice(), [_, c] if *c == desc.scales.len())
                || desc.scales.iter().any(|&s| s <= 0. || !s.is_finite())
            {
                return Err("invalid output scales".into());
            }
            Ok(SimOutput {
                shape: tensor.shape,
                q: tensor.q,
                scales: desc.scales.clone(),
            })
        })
        .collect();
    timer.finish_with(|| {
        bundle
            .blobs
            .iter()
            .map(|blob| blob.data.len())
            .sum::<usize>()
            + inputs
                .iter()
                .map(|input| std::mem::size_of_val(input.data.as_slice()))
                .sum::<usize>()
    });
    result
}

fn default_act_bits_8() -> u8 {
    8
}

fn is_act_bits_8(v: &u8) -> bool {
    *v == 8
}

/// Simulation descriptor embedded in `@MMA["n40c_sim"]` pointing directly into the `.n40`
/// container's actual `0xFF4C` packed weights, `0xFF44` post-MAC parameters, and `0xFF48` LUTs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimPlan {
    /// Earlier n40c files encoded two sign-specific shifts per channel.
    #[serde(default)]
    pub paired_shifts: bool,
    /// Input activation bitwidth (`8` or `16`; omitted from JSON when `8` for byte parity).
    #[serde(default = "default_act_bits_8", skip_serializing_if = "is_act_bits_8")]
    pub in_act_bits: u8,
    /// Output activation bitwidth (`8` or `16`; omitted from JSON when `8` for byte parity).
    #[serde(default = "default_act_bits_8", skip_serializing_if = "is_act_bits_8")]
    pub out_act_bits: u8,
    pub input_vid: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub input_vids: Vec<usize>,
    pub output_vid: usize,
    #[serde(default)]
    pub output_vids: Vec<usize>,
    /// DDR slots indexed by SSA value. Zero denotes a dead value.
    #[serde(default)]
    pub addresses: Vec<u64>,
    pub input_shape: Vec<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub input_shapes: Vec<Vec<usize>>,
    pub output_shape: Vec<usize>,
    pub input_scale: f32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub input_scales: Vec<f32>,
    pub output_scale: f32,
    pub params_blob_idx: Option<usize>,
    pub lut_blob_idx: Option<usize>,
    pub ops: Vec<SimOp>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimOp {
    pub name: String,
    pub inputs: Vec<usize>,
    pub output: usize,
    pub out_shape: Vec<usize>,
    pub in_scale: f32,
    pub out_scale: f32,
    pub kind: SimOpKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum SimOpKind {
    Conv2d {
        /// None for a compact depthwise record at param_byte_offset in 0xFF48.
        weight_blob_idx: Option<usize>,
        param_byte_offset: usize,
        base_shift: i32,
        lut_byte_offset: Option<usize>,
        oc: usize,
        ic: usize,
        kh: usize,
        kw: usize,
        strides: [usize; 2],
        pads: [usize; 4],
        dilations: [usize; 2],
        groups: usize,
        bits: u8,
        act: FusedAct,
        w_scales: Vec<f32>,
    },
    Linear {
        weight_blob_idx: usize,
        param_byte_offset: usize,
        base_shift: i32,
        lut_byte_offset: Option<usize>,
        oc: usize,
        ic: usize,
        bits: u8,
        bank_interleaved: bool,
        act: FusedAct,
        w_scales: Vec<f32>,
        smooth_scales: Option<Vec<f32>>,
    },
    SwiGlu {
        gate_blob_idx: usize,
        up_blob_idx: usize,
        down_blob_idx: usize,
        gate_scales: Vec<f32>,
        up_scales: Vec<f32>,
        down_scales: Vec<f32>,
        d: usize,
        ff: usize,
        bits: u8,
    },
    RmsNorm {
        gamma: Vec<f32>,
        eps: f32,
    },
    LayerNorm {
        gamma: Vec<f32>,
        beta: Option<Vec<f32>>,
        eps: f32,
    },
    RoPE {
        head_dim: usize,
        theta: f32,
    },
    GqaAttention {
        scale: f32,
    },
    MaxPool2d {
        kernel: [usize; 2],
        strides: [usize; 2],
        pads: [usize; 4],
    },
    AvgPool2d {
        kernel: [usize; 2],
        strides: [usize; 2],
        pads: [usize; 4],
    },
    Spatial(n40c_ir::Spatial),
    GlobalAvgPool,
    Relu,
    Clip {
        min: f32,
        max: f32,
    },
    Gelu,
    Silu,
    Unary(n40c_ir::Unary),
    Elu {
        alpha: f32,
    },
    Tanh,
    Sigmoid,
    Lut {
        byte_offset: usize,
    },
    Softmax,
    SoftmaxAxis {
        axis: i32,
    },
    Pad {
        pads: Vec<i64>,
        value: f32,
        mode: n40c_ir::PadMode,
    },
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Sqrt,
    ReduceMean {
        axes: Vec<i64>,
        keepdims: bool,
    },
    ReduceSum {
        axes: Vec<i64>,
        keepdims: bool,
    },
    ReduceMax {
        axes: Vec<i64>,
        keepdims: bool,
    },
    ReduceL2 {
        axes: Vec<i64>,
        keepdims: bool,
    },
    Squeeze,
    Unsqueeze,
    Expand,
    Gather {
        axis: i64,
    },
    GatherNd {
        batch_dims: usize,
    },
    Where,
    Tile {
        repeats: Vec<i64>,
    },
    MatMul,
    Flatten {
        axis: usize,
    },
    Reshape,
    Transpose {
        perm: Vec<usize>,
    },
    Constant {
        shape: Vec<usize>,
        data: Vec<f32>,
    },
    Identity,
}
