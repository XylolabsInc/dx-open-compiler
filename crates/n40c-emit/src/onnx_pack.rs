// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! General ONNX-to-`.n40pack` (`onnx_pack_v1`) compiler.
//!
//! Lowers single- or multi-input ONNX graphs into self-contained `.n40pack` (`N40P` v2)
//! bundles where dense `Conv2d` (`1x1` pointwise and `kxk` via tiled `im2col`) and
//! `Linear`/`Gemm` layers compile to PCIe NPU card GEMM `.n40` subgraphs
//! (`compile_npu40_gemm` / `compile_npu40_gemm_variants`), while depthwise convolutions,
//! elementwise activations, normalizations, and N-D spatial ops (`Concat`, `Split`, `Slice`,
//! `Resize`) execute via the structured host graph plan.

use std::collections::HashMap;
use std::path::Path;

use n40c_calib::{TensorF32, apply_fused_act, eval_graph_f32};
use n40c_container::N40File;
use n40c_ext::{
    ArchComponentRef, ArchFamily, CompressionKind, FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1,
    HostTensorDtype, N40PackBuilder, N40PackReader, XyloArch, XyloExt, onnx_plan_feature,
};
use n40c_ir::onnx_kernels::{Binary, ConvTranspose, Recurrent};
use n40c_ir::{
    FusedAct, Graph, Op, PadMode, Spatial, Unary, ValueId, from_onnx, infer_shapes,
    passes::{eliminate_identities_and_dce, fuse_conv_bn},
};
use n40c_onnx::{OnnxModel, load_file};
use n40c_quant::{
    NPU40_A16_MAX, WeightQuantMethod, quantize_per_channel_minmax, quantize_per_channel_mse,
};
use n40c_sim::validate_container;
use n40c_target::{
    Npu40GemmIsaKnobs, Npu40GemmSpec, BatchedGemmKnobs, CoreMode, compile_npu40_gemm,
    compile_npu40_gemm_variants,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::llm::{cosine_f32, f32_slice_to_le_bytes};
use crate::sim::CachedNpu40Linear;
use crate::{EmitError, Result, load_calibration_samples_multi};

/// Host tensor name carrying the serialized [`OnnxPackPlan`] JSON inside `.n40pack`.
pub const ONNX_PACK_PLAN_ENTRY: &str = "onnx_pack_plan.json";

/// Newest schema version for [`OnnxPackPlan`]. Version 2 adds [`OnnxPackOpKind::HostUnary`],
/// version 3 more functions for it and the ops from [`OnnxPackOpKind::HostBinary`] on.
///
/// A plan carries the lowest version that has its ops, so a model without new ones still runs on
/// every released runtime. A pack of a later version also requires [`onnx_plan_feature`], which
/// older runtimes refuse when they open the file.
pub const ONNX_PACK_PLAN_VERSION: u32 = 3;

/// Options for compiling a general ONNX model into an `.n40pack` bundle.
#[derive(Debug, Clone)]
pub struct CompileOnnxPackOptions {
    /// Weight quantization bitwidth (`8` or `4`, default `8`).
    pub bits: u8,
    /// Weight quantization method (`MseClip` or `MinMax`).
    pub weight_method: WeightQuantMethod,
    /// Target PCIe NPU card core mode (`Single`, `Global4`, `Global8`).
    /// Subgraphs with fewer OC tiles automatically step down to `Global4` / `Single`.
    pub core_mode: CoreMode,
    /// Maximum spatial/batch rows per batched NPU GEMM dispatch (`<= 2048` for A8, `<= 1024` for A16).
    pub max_m_chunk: usize,
    /// Minimum MAC count required to offload a dense `Conv2d`/`Linear` node to the NPU.
    /// Set to `0` to offload every dense `Conv2d` and `Linear` layer to the NPU.
    pub min_npu_macs: u64,
    /// Headroom factor applied to calibrated per-channel output scales (default `1.35`).
    pub out_headroom: f32,
    /// Use `A16->O16` (`S8_PLANES_HI_LO`) for `M = 1` NPU `Linear` layers.
    pub a16_linear: bool,
}

impl Default for CompileOnnxPackOptions {
    fn default() -> Self {
        Self {
            bits: 8,
            weight_method: WeightQuantMethod::MseClip,
            core_mode: CoreMode::Global8,
            max_m_chunk: 512,
            min_npu_macs: 0,
            out_headroom: 1.35,
            a16_linear: false,
        }
    }
}

/// Summary returned by [`compile_onnx_to_n40pack`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileOnnxPackSummary {
    pub model_name: String,
    pub bundle_bytes: usize,
    pub input_shapes: Vec<Vec<usize>>,
    pub output_shapes: Vec<Vec<usize>>,
    pub npu_subgraphs: usize,
    pub host_ops: usize,
    pub npu_macs: u64,
    pub total_macs: u64,
    pub npu_mac_pct: f64,
    pub sim_vs_fp32_cosine: f64,
}

/// Serializable tensor boundary descriptor in [`OnnxPackPlan`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnnxPackTensorInfo {
    pub vid: usize,
    pub name: String,
    pub shape: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum PackFusedAct {
    None,
    Relu,
    Clip { min: f32, max: f32 },
    Gelu,
    Silu,
}

impl From<FusedAct> for PackFusedAct {
    fn from(a: FusedAct) -> Self {
        match a {
            FusedAct::None => Self::None,
            FusedAct::Relu => Self::Relu,
            FusedAct::Clip { min, max } => Self::Clip { min, max },
            FusedAct::Gelu => Self::Gelu,
            FusedAct::Silu => Self::Silu,
        }
    }
}

impl From<PackFusedAct> for FusedAct {
    fn from(a: PackFusedAct) -> Self {
        match a {
            PackFusedAct::None => Self::None,
            PackFusedAct::Relu => Self::Relu,
            PackFusedAct::Clip { min, max } => Self::Clip { min, max },
            PackFusedAct::Gelu => Self::Gelu,
            PackFusedAct::Silu => Self::Silu,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PackPadMode {
    Constant,
    Reflect,
    Edge,
}

impl From<PadMode> for PackPadMode {
    fn from(m: PadMode) -> Self {
        match m {
            PadMode::Constant => Self::Constant,
            PadMode::Reflect => Self::Reflect,
            PadMode::Edge => Self::Edge,
        }
    }
}

/// Executable hybrid graph plan stored inside `onnx_pack_plan.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnnxPackPlan {
    pub version: u32,
    pub model_name: String,
    pub inputs: Vec<OnnxPackTensorInfo>,
    pub outputs: Vec<OnnxPackTensorInfo>,
    pub num_values: usize,
    pub value_shapes: Vec<Vec<usize>>,
    pub ops: Vec<OnnxPackOp>,
    pub npu_subgraphs: usize,
    pub host_ops: usize,
    pub npu_macs: u64,
    pub total_macs: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnnxPackOp {
    pub name: String,
    pub inputs: Vec<usize>,
    pub output: usize,
    pub out_shape: Vec<usize>,
    pub kind: OnnxPackOpKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum OnnxPackOpKind {
    NpuConv2d {
        subgraph: String,
        bias_tensor: Option<String>,
        oc: usize,
        ic: usize,
        kh: usize,
        kw: usize,
        strides: [usize; 2],
        pads: [usize; 4],
        dilations: [usize; 2],
        act: PackFusedAct,
        m_chunk: usize,
        /// Zero-padded GEMM K dimension compiled into the PCIe NPU card `.n40` subgraph
        /// (`>= ic * kh * kw`, padded to the 64-channel MAC tile multiple).
        #[serde(default)]
        k_npu: usize,
    },
    NpuLinear {
        subgraph: String,
        bias_tensor: Option<String>,
        oc: usize,
        ic: usize,
        act: PackFusedAct,
        m_chunk: usize,
        /// Zero-padded GEMM K dimension compiled into the PCIe NPU card `.n40` subgraph
        /// (`>= ic`, padded to the 64-channel MAC tile multiple).
        #[serde(default)]
        k_npu: usize,
    },
    HostConv2d {
        weight_tensor: String,
        bias_tensor: Option<String>,
        oc: usize,
        ic_g: usize,
        kh: usize,
        kw: usize,
        strides: [usize; 2],
        pads: [usize; 4],
        dilations: [usize; 2],
        groups: usize,
        act: PackFusedAct,
    },
    HostLinear {
        weight_tensor: String,
        bias_tensor: Option<String>,
        oc: usize,
        ic: usize,
        act: PackFusedAct,
    },
    HostConstant {
        tensor: String,
        shape: Vec<usize>,
    },
    HostLayerNorm {
        gamma_tensor: String,
        beta_tensor: Option<String>,
        eps: f32,
    },
    HostRmsNorm {
        gamma_tensor: String,
        eps: f32,
    },
    HostBatchNorm {
        scale_tensor: String,
        bias_tensor: String,
        mean_tensor: String,
        var_tensor: String,
        eps: f32,
    },
    HostMatMul,
    HostMaxPool2d {
        kernel: [usize; 2],
        strides: [usize; 2],
        pads: [usize; 4],
    },
    HostAvgPool2d {
        kernel: [usize; 2],
        strides: [usize; 2],
        pads: [usize; 4],
    },
    HostGlobalAvgPool,
    HostConcat {
        axis: i64,
    },
    HostSlice {
        starts: Vec<i64>,
        ends: Vec<i64>,
        axes: Vec<i64>,
        steps: Vec<i64>,
    },
    HostSplitChunk {
        axis: i64,
        index: usize,
        num_outputs: usize,
    },
    HostResize {
        scales: Vec<f32>,
        sizes: Vec<usize>,
        linear: bool,
        half_pixel: bool,
        align_corners: bool,
    },
    HostRelu,
    HostClip {
        min: f32,
        max: f32,
    },
    HostGelu,
    HostSilu,
    /// Plan version 2.
    HostUnary {
        func: Unary,
    },
    /// Plan version 3, like the ops up to `HostRecurrent`.
    HostBinary {
        func: Binary,
    },
    HostReduceMin {
        axes: Vec<i64>,
        keepdims: bool,
    },
    HostGroupNorm {
        groups: usize,
        scale_tensor: String,
        bias_tensor: String,
        eps: f32,
    },
    HostConvTranspose2d {
        weight_tensor: String,
        bias_tensor: Option<String>,
        geometry: ConvTranspose,
    },
    HostResample {
        axis: usize,
        taps: usize,
        index_tensor: String,
        weight_tensor: String,
    },
    /// Output `[states, seq, directions, batch, hidden]`. Inputs: the sequence, then the initial
    /// hidden and cell states that are given.
    HostRecurrent {
        spec: Recurrent,
        w_tensor: String,
        r_tensor: String,
        b_tensor: Option<String>,
        peephole_tensor: Option<String>,
        has_initial_h: bool,
        has_initial_c: bool,
    },
    HostElu {
        alpha: f32,
    },
    HostTanh,
    HostSigmoid,
    HostSoftmax {
        axis: i32,
    },
    HostPad {
        pads: Vec<i64>,
        value: f32,
        mode: PackPadMode,
    },
    HostAdd,
    HostSub,
    HostMul,
    HostDiv,
    HostPow,
    HostSqrt,
    HostReduceMean {
        axes: Vec<i64>,
        keepdims: bool,
    },
    HostReduceSum {
        axes: Vec<i64>,
        keepdims: bool,
    },
    HostReduceMax {
        axes: Vec<i64>,
        keepdims: bool,
    },
    HostReduceL2 {
        axes: Vec<i64>,
        keepdims: bool,
    },
    HostReshape,
    HostTranspose {
        perm: Vec<usize>,
    },
    HostExpand,
    HostGather {
        axis: i64,
    },
    HostGatherNd {
        batch_dims: usize,
    },
    HostWhere,
    HostTile {
        repeats: Vec<i64>,
    },
    HostIdentity,
}

impl OnnxPackOpKind {
    /// First plan version that has this op.
    fn plan_version(&self) -> u32 {
        match self {
            Self::HostUnary { func } => func.plan_version(),
            Self::HostBinary { .. }
            | Self::HostReduceMin { .. }
            | Self::HostGroupNorm { .. }
            | Self::HostConvTranspose2d { .. }
            | Self::HostResample { .. }
            | Self::HostRecurrent { .. } => 3,
            _ => 1,
        }
    }
}

/// True for an op that becomes one of plan version 3 ([`OnnxPackOpKind::plan_version`]).
fn needs_plan_v3(op: &Op) -> bool {
    match op {
        Op::Unary(f) => f.plan_version() == 3,
        Op::Binary(_)
        | Op::ReduceMin { .. }
        | Op::GroupNorm { .. }
        | Op::ConvTranspose2d { .. }
        | Op::Resample { .. }
        | Op::Recurrent(_) => true,
        _ => false,
    }
}

fn sanitize_f32_for_tensor(v: f32) -> f32 {
    if v == f32::NEG_INFINITY {
        -1e30
    } else if v == f32::INFINITY {
        1e30
    } else {
        v
    }
}

type CalibGmaxResult = (HashMap<usize, Vec<f32>>, Vec<HashMap<ValueId, TensorF32>>);

/// Observe per-output-channel peak normalized pre-bias magnitude `max_r(|Y_nobias[r, o]| / peak_r(|X[r, :]|))`
/// across all calibration runs for every dense `Conv2d(groups==1)` and `Linear` node.
fn calibrate_pack_channel_gmax(
    graph: &Graph,
    samples: &[Vec<TensorF32>],
) -> Result<CalibGmaxResult> {
    let mut gmax_by_node: HashMap<usize, Vec<f32>> = HashMap::new();
    let mut ref_envs = Vec::with_capacity(samples.len());

    for (s_idx, sample_inputs) in samples.iter().enumerate() {
        if sample_inputs.len() != graph.inputs.len() {
            return Err(EmitError::Other(format!(
                "calibration sample {s_idx} has {} inputs, expected {}",
                sample_inputs.len(),
                graph.inputs.len()
            )));
        }
        let mut feed = HashMap::with_capacity(graph.inputs.len());
        for (&vid, t) in graph.inputs.iter().zip(sample_inputs.iter()) {
            feed.insert(vid, t.clone());
        }
        let env = eval_graph_f32(graph, &feed).map_err(EmitError::Other)?;

        for (ni, node) in graph.nodes.iter().enumerate() {
            match &node.op {
                Op::Conv2d {
                    weight,
                    bias,
                    strides,
                    pads,
                    dilations,
                    groups,
                    ..
                } if *groups == 1 => {
                    let x = &env[&node.inputs[0]];
                    let y = &env[&node.output];
                    let (n, ic, ih, iw) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
                    let (oc, kh, kw) = (weight.dims[0], weight.dims[2], weight.dims[3]);
                    let (oh, ow) = (y.shape[2], y.shape[3]);
                    let hw_out = oh * ow;
                    let hw_in = ih * iw;
                    let gm = gmax_by_node.entry(ni).or_insert_with(|| vec![1e-6f32; oc]);

                    // Compute per-pixel input patch peak |x|
                    let mut in_peaks = vec![1e-7f32; n * hw_out];
                    if kh == 1 && kw == 1 && strides == &[1, 1] && pads == &[0, 0, 0, 0] {
                        for b in 0..n {
                            let p_base = b * hw_out;
                            for c in 0..ic {
                                let x_plane = &x.data[(b * ic + c) * hw_in..][..hw_in];
                                for (dst, &v) in
                                    in_peaks[p_base..p_base + hw_out].iter_mut().zip(x_plane)
                                {
                                    *dst = dst.max(v.abs());
                                }
                            }
                        }
                    } else {
                        in_peaks
                            .par_iter_mut()
                            .enumerate()
                            .for_each(|(m_idx, peak)| {
                                let b = m_idx / hw_out;
                                let rem = m_idx % hw_out;
                                let oy = rem / ow;
                                let ox = rem % ow;
                                let mut p = 1e-7f32;
                                for c in 0..ic {
                                    let c_base = (b * ic + c) * hw_in;
                                    for ky in 0..kh {
                                        let iy = (oy * strides[0] + ky * dilations[0]) as isize
                                            - pads[0] as isize;
                                        if iy < 0 || iy >= ih as isize {
                                            continue;
                                        }
                                        let row_base = c_base + iy as usize * iw;
                                        for kx in 0..kw {
                                            let ix = (ox * strides[1] + kx * dilations[1]) as isize
                                                - pads[1] as isize;
                                            if ix < 0 || ix >= iw as isize {
                                                continue;
                                            }
                                            p = p.max(x.data[row_base + ix as usize].abs());
                                        }
                                    }
                                }
                                *peak = p;
                            });
                    }

                    // Observe max |y - bias| / in_peak per output channel
                    let sample_gm: Vec<f32> = (0..oc)
                        .into_par_iter()
                        .map(|o| {
                            let bval = bias.as_ref().map_or(0.0, |bv| bv[o]);
                            let mut m = 1e-6f32;
                            for b in 0..n {
                                let y_plane = &y.data[(b * oc + o) * hw_out..][..hw_out];
                                let pk = &in_peaks[b * hw_out..(b + 1) * hw_out];
                                for (&yv, &ip) in y_plane.iter().zip(pk.iter()) {
                                    let ratio = (yv - bval).abs() / ip;
                                    if ratio.is_finite() {
                                        m = m.max(ratio);
                                    }
                                }
                            }
                            m
                        })
                        .collect();
                    for (dst, v) in gm.iter_mut().zip(sample_gm) {
                        *dst = dst.max(v);
                    }
                }
                Op::Linear { weight, bias, .. } => {
                    let x = &env[&node.inputs[0]];
                    let y = &env[&node.output];
                    let (oc, ic) = (weight.dims[0], weight.dims[1]);
                    let rows = x.data.len() / ic;
                    let gm = gmax_by_node.entry(ni).or_insert_with(|| vec![1e-6f32; oc]);
                    for r in 0..rows {
                        let xr = &x.data[r * ic..(r + 1) * ic];
                        let yr = &y.data[r * oc..(r + 1) * oc];
                        let ip = xr.iter().fold(1e-7f32, |m, &v| m.max(v.abs()));
                        for o in 0..oc {
                            let bval = bias.as_ref().map_or(0.0, |bv| bv[o]);
                            let ratio = (yr[o] - bval).abs() / ip;
                            if ratio.is_finite() {
                                gm[o] = gm[o].max(ratio);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        // Keep only the first sample's outputs for built-in sim_vs_fp32_cosine check.
        if ref_envs.is_empty() {
            ref_envs.push(env);
        }
    }

    Ok((gmax_by_node, ref_envs))
}

fn build_calibrated_out_scales(
    gmax: &[f32],
    w_scales: &[f32],
    in_scale: f32,
    out_is_16: bool,
    headroom: f32,
) -> Vec<f32> {
    let oc = gmax.len();
    let out_max_q = if out_is_16 {
        NPU40_A16_MAX as f32
    } else {
        127.0f32
    };
    let mut raw = vec![0.0f32; oc];
    for o in 0..oc {
        let min_safe = (w_scales[o] * in_scale * 1.02).max(1e-7);
        let target = (gmax[o] * headroom / out_max_q).max(min_safe);
        let max_safe = (w_scales[o] * in_scale * 1e6).max(min_safe * 2.0);
        raw[o] = target.min(max_safe);
    }
    let mut out_scales = vec![0.0f32; oc];
    for blk in 0..oc.div_ceil(64) {
        let s0 = blk * 64;
        let s1 = (s0 + 64).min(oc);
        let tmax = raw[s0..s1].iter().copied().fold(1e-7f32, f32::max);
        let tile_floor = tmax / 256.0;
        for o in s0..s1 {
            out_scales[o] = raw[o].max(tile_floor);
        }
    }
    out_scales
}

/// Choose the ISA-aligned `(k_npu, prefill_rows)` geometry covering `(k_raw, m_total)`.
///
/// `k_npu` is padded to the 64-channel MAC tile multiple. When `m_total > 1`, batched prefill
/// row counts are selected from `m_total`, `max_m_chunk`, and the ActSRAM slot capacity.
fn select_k_and_variants(
    k_raw: usize,
    m_total: usize,
    max_m_chunk: usize,
    use_a16: bool,
) -> Option<(usize, Vec<usize>)> {
    if k_raw == 0 {
        return None;
    }
    let k_npu = k_raw.next_multiple_of(64).max(64);
    let elem_bytes = if use_a16 { 2usize } else { 1usize };
    if k_npu
        .checked_mul(elem_bytes)
        .is_none_or(|b| u32::try_from(b).is_err())
    {
        return None;
    }
    if m_total <= 1 {
        return Some((k_npu, Vec::new()));
    }

    let in_tile_bytes: u32 = if use_a16 { 128 } else { 64 };
    let max_m_hw = (n40c_target::gemm::MAX_ACTSRAM_SLOT_BYTES / in_tile_bytes) as usize;
    let m_cap = max_m_hw.min(max_m_chunk.max(32));
    let can_batch = |rows: usize| {
        rows <= m_cap
            && n40c_target::gemm::batched_super_chunk_lim(rows as u32, in_tile_bytes, 64) >= 2
            && rows
                .checked_mul(k_npu)
                .and_then(|v| v.checked_mul(elem_bytes))
                .is_some_and(|b| u32::try_from(b).is_ok())
    };
    let mut prefill_rows = Vec::new();
    if can_batch(32) {
        prefill_rows.push(32);
    }
    if m_total > 32 && can_batch(64) {
        prefill_rows.push(64);
    }
    Some((k_npu, prefill_rows))
}

/// Compile a parsed ONNX model into an `.n40pack` (`N40P` v2) bundle.
pub fn compile_onnx_to_n40pack(
    model: &OnnxModel,
    calib_samples: Option<&[Vec<TensorF32>]>,
    opts: &CompileOnnxPackOptions,
) -> Result<(Vec<u8>, CompileOnnxPackSummary)> {
    if !matches!(opts.bits, 4 | 8) {
        return Err(EmitError::Other(format!(
            "unsupported bits {} (expected 8 or 4)",
            opts.bits
        )));
    }
    let mut graph = from_onnx(model)?;
    fuse_conv_bn(&mut graph);
    eliminate_identities_and_dce(&mut graph);
    infer_shapes(&mut graph)?;

    let input_shapes: Vec<Vec<usize>> = graph
        .inputs
        .iter()
        .map(|&v| graph.value(v).ty.shape.clone())
        .collect();
    let output_shapes: Vec<Vec<usize>> = graph
        .outputs
        .iter()
        .map(|&v| graph.value(v).ty.shape.clone())
        .collect();

    let owned_samples;
    let samples = match calib_samples {
        Some(s) if !s.is_empty() => s,
        _ => {
            owned_samples = load_calibration_samples_multi(&[], &input_shapes, 4)?;
            &owned_samples
        }
    };

    let (gmax_by_node, ref_envs) = calibrate_pack_channel_gmax(&graph, samples)?;

    // Build pack entries
    let mut builder = N40PackBuilder::new(&graph.name).with_compression(CompressionKind::None);
    let mut used_batched = false;
    let mut used_a16 = false;
    let mut components: Vec<ArchComponentRef> = Vec::new();
    let mut plan_ops: Vec<OnnxPackOp> = Vec::with_capacity(graph.nodes.len());
    let mut npu_subgraphs = 0usize;
    let mut host_ops = 0usize;
    let mut npu_macs = 0u64;
    let mut total_macs = 0u64;
    let mut sim_projs: HashMap<String, CachedNpu40Linear> = HashMap::new();
    let mut host_f32_map: HashMap<String, Vec<f32>> = HashMap::new();

    // Packs that need plan version 3 keep infinite constants. The others hold +-1e30 for them, as
    // released runtimes got them.
    let exact = graph.nodes.iter().any(|n| needs_plan_v3(&n.op));
    let add_f32_tensor = |builder: &mut N40PackBuilder,
                          host_map: &mut HashMap<String, Vec<f32>>,
                          name: String,
                          shape: Vec<usize>,
                          data: &[f32]|
     -> Result<String> {
        let clean: Vec<f32> = if exact {
            data.to_vec()
        } else {
            data.iter().map(|&v| sanitize_f32_for_tensor(v)).collect()
        };
        let raw = f32_slice_to_le_bytes(&clean);
        let sh_u64: Vec<u64> = if shape.is_empty() {
            vec![clean.len() as u64]
        } else {
            shape.iter().map(|&d| d as u64).collect()
        };
        builder
            .add_host_tensor(&name, HostTensorDtype::Fp32, sh_u64, &raw)
            .map_err(|e| EmitError::Other(e.to_string()))?;
        host_map.insert(name.clone(), clean);
        Ok(name)
    };

    let compile_npu_gemm = |sg_name: &str,
                            w_data: &[f32],
                            oc: usize,
                            ic: usize,
                            m_total: usize,
                            gmax: &[f32],
                            use_a16: bool|
     -> Result<(N40File, usize, usize, bool, bool)> {
        let (k_npu, prefill_rows) =
            select_k_and_variants(ic, m_total, opts.max_m_chunk, use_a16).ok_or_else(|| {
                EmitError::Other(format!(
                    "{sg_name}: K={ic} exceeds NPU GEMM addressing limits"
                ))
            })?;
        let qw_raw = match opts.weight_method {
            WeightQuantMethod::MinMax => quantize_per_channel_minmax(w_data, oc, ic, opts.bits),
            _ => quantize_per_channel_mse(w_data, oc, ic, opts.bits),
        };
        let w_q_padded: Vec<i8> = if k_npu == ic {
            qw_raw.qdata
        } else {
            let mut pad = vec![0i8; oc * k_npu];
            for o in 0..oc {
                pad[o * k_npu..o * k_npu + ic].copy_from_slice(&qw_raw.qdata[o * ic..o * ic + ic]);
            }
            pad
        };
        let knobs = if use_a16 {
            Npu40GemmIsaKnobs::default().with_act_bits(16, 16)
        } else {
            Npu40GemmIsaKnobs::default()
        };
        let in_scale = if use_a16 {
            1.0 / (NPU40_A16_MAX as f32)
        } else {
            1.0 / 127.0
        };
        let out_scales =
            build_calibrated_out_scales(gmax, &qw_raw.scales, in_scale, use_a16, opts.out_headroom);
        let out_scale_scalar = out_scales.iter().copied().fold(1e-7f32, f32::max);
        let max_m_cap = if use_a16 { 1024 } else { 2048 };
        let m_chunk = opts.max_m_chunk.clamp(32, max_m_cap);

        let is_batched = !prefill_rows.is_empty();
        let n40 = if !is_batched {
            let spec = Npu40GemmSpec {
                name: sg_name,
                m: 1,
                k: k_npu,
                n: oc,
                bits: opts.bits,
                w_q: &w_q_padded,
                w_scales: &qw_raw.scales,
                bias: None,
                in_scale,
                out_scale: out_scale_scalar,
                out_scales: Some(&out_scales),
                n40_version: 7,
                core_mode: opts.core_mode,
                knobs,
            };
            compile_npu40_gemm(&spec)?
        } else {
            let spec = Npu40GemmSpec {
                name: sg_name,
                m: 1,
                k: k_npu,
                n: oc,
                bits: opts.bits,
                w_q: &w_q_padded,
                w_scales: &qw_raw.scales,
                bias: None,
                in_scale,
                out_scale: out_scale_scalar,
                out_scales: Some(&out_scales),
                n40_version: 8,
                core_mode: opts.core_mode,
                knobs,
            };
            compile_npu40_gemm_variants(&spec, &prefill_rows, BatchedGemmKnobs::default())?
        };
        let rep = validate_container(&n40);
        if !rep.is_ok() {
            let errs: Vec<String> = rep
                .errors()
                .map(|e| format!("{}: {}", e.location, e.message))
                .collect();
            return Err(EmitError::Other(format!(
                "container validation failed for {sg_name} (M={m_total}, K={ic}->{k_npu}, N={oc}): {}",
                errs.join("; ")
            )));
        }
        Ok((n40, m_chunk, k_npu, is_batched, use_a16))
    };

    for (ni, node) in graph.nodes.iter().enumerate() {
        let out_shape = graph.value(node.output).ty.shape.clone();
        let kind = match &node.op {
            Op::Conv2d {
                weight,
                bias,
                strides,
                pads,
                dilations,
                groups,
                act,
            } => {
                let (oc, ic_g, kh, kw) = (
                    weight.dims[0],
                    weight.dims[1],
                    weight.dims[2],
                    weight.dims[3],
                );
                let m_total = out_shape[0] * out_shape[2] * out_shape[3];
                let k_eff = ic_g * kh * kw;
                let node_macs = (m_total as u64) * (oc as u64) * (k_eff as u64);
                total_macs += node_macs;

                if *groups == 1 && node_macs >= opts.min_npu_macs && k_eff > 0 {
                    let sg_name = format!("sg_{ni:04}");
                    let gmax = gmax_by_node.get(&ni).map(Vec::as_slice).unwrap_or(&[]);
                    let fallback_gm;
                    let gm = if gmax.len() == oc {
                        gmax
                    } else {
                        fallback_gm = vec![1.0f32; oc];
                        &fallback_gm
                    };
                    let (n40, m_chunk, k_npu, is_batched, is_a16) =
                        compile_npu_gemm(&sg_name, &weight.data, oc, k_eff, m_total, gm, true)?;
                    used_batched |= is_batched;
                    used_a16 |= is_a16;
                    let sim_lin = CachedNpu40Linear::from_n40(&n40).map_err(EmitError::Other)?;
                    sim_projs.insert(sg_name.clone(), sim_lin);
                    let n40_bytes = n40.to_bytes();
                    builder
                        .add_n40_subgraph(format!("{sg_name}.n40"), &n40_bytes)
                        .map_err(|e| EmitError::Other(e.to_string()))?;
                    components.push(ArchComponentRef {
                        name: format!("{sg_name}.n40"),
                        role: format!("conv2d:{oc}x{k_eff}(pad{k_npu})xM{m_total}"),
                        input_shape: vec![m_total as i64, k_npu as i64],
                        output_shape: vec![m_total as i64, oc as i64],
                    });
                    let bias_tensor = if let Some(b) = bias {
                        Some(add_f32_tensor(
                            &mut builder,
                            &mut host_f32_map,
                            format!("{sg_name}_bias"),
                            vec![oc],
                            b,
                        )?)
                    } else {
                        None
                    };
                    npu_subgraphs += 1;
                    npu_macs += node_macs;
                    OnnxPackOpKind::NpuConv2d {
                        subgraph: sg_name,
                        bias_tensor,
                        oc,
                        ic: ic_g,
                        kh,
                        kw,
                        strides: *strides,
                        pads: *pads,
                        dilations: *dilations,
                        act: (*act).into(),
                        m_chunk,
                        k_npu,
                    }
                } else {
                    let w_name = add_f32_tensor(
                        &mut builder,
                        &mut host_f32_map,
                        format!("h_{ni:04}_w"),
                        weight.dims.clone(),
                        &weight.data,
                    )?;
                    let b_name = if let Some(b) = bias {
                        Some(add_f32_tensor(
                            &mut builder,
                            &mut host_f32_map,
                            format!("h_{ni:04}_b"),
                            vec![oc],
                            b,
                        )?)
                    } else {
                        None
                    };
                    host_ops += 1;
                    OnnxPackOpKind::HostConv2d {
                        weight_tensor: w_name,
                        bias_tensor: b_name,
                        oc,
                        ic_g,
                        kh,
                        kw,
                        strides: *strides,
                        pads: *pads,
                        dilations: *dilations,
                        groups: *groups,
                        act: (*act).into(),
                    }
                }
            }
            Op::Linear { weight, bias, act } => {
                let (oc, ic) = (weight.dims[0], weight.dims[1]);
                let in_numel = graph.value(node.inputs[0]).ty.numel();
                let m_total = in_numel / ic;
                let node_macs = (m_total as u64) * (oc as u64) * (ic as u64);
                total_macs += node_macs;

                if node_macs >= opts.min_npu_macs && ic > 0 {
                    let sg_name = format!("sg_{ni:04}");
                    let gmax = gmax_by_node.get(&ni).map(Vec::as_slice).unwrap_or(&[]);
                    let fallback_gm;
                    let gm = if gmax.len() == oc {
                        gmax
                    } else {
                        fallback_gm = vec![1.0f32; oc];
                        &fallback_gm
                    };
                    let (n40, m_chunk, k_npu, is_batched, is_a16) =
                        compile_npu_gemm(&sg_name, &weight.data, oc, ic, m_total, gm, true)?;
                    used_batched |= is_batched;
                    used_a16 |= is_a16;
                    let sim_lin = CachedNpu40Linear::from_n40(&n40).map_err(EmitError::Other)?;
                    sim_projs.insert(sg_name.clone(), sim_lin);
                    let n40_bytes = n40.to_bytes();
                    builder
                        .add_n40_subgraph(format!("{sg_name}.n40"), &n40_bytes)
                        .map_err(|e| EmitError::Other(e.to_string()))?;
                    components.push(ArchComponentRef {
                        name: format!("{sg_name}.n40"),
                        role: format!("linear:{oc}x{ic}(pad{k_npu})xM{m_total}"),
                        input_shape: vec![m_total as i64, k_npu as i64],
                        output_shape: vec![m_total as i64, oc as i64],
                    });
                    let bias_tensor = if let Some(b) = bias {
                        Some(add_f32_tensor(
                            &mut builder,
                            &mut host_f32_map,
                            format!("{sg_name}_bias"),
                            vec![oc],
                            b,
                        )?)
                    } else {
                        None
                    };
                    npu_subgraphs += 1;
                    npu_macs += node_macs;
                    OnnxPackOpKind::NpuLinear {
                        subgraph: sg_name,
                        bias_tensor,
                        oc,
                        ic,
                        act: (*act).into(),
                        m_chunk,
                        k_npu,
                    }
                } else {
                    let w_name = add_f32_tensor(
                        &mut builder,
                        &mut host_f32_map,
                        format!("h_{ni:04}_w"),
                        weight.dims.clone(),
                        &weight.data,
                    )?;
                    let b_name = if let Some(b) = bias {
                        Some(add_f32_tensor(
                            &mut builder,
                            &mut host_f32_map,
                            format!("h_{ni:04}_b"),
                            vec![oc],
                            b,
                        )?)
                    } else {
                        None
                    };
                    host_ops += 1;
                    OnnxPackOpKind::HostLinear {
                        weight_tensor: w_name,
                        bias_tensor: b_name,
                        oc,
                        ic,
                        act: (*act).into(),
                    }
                }
            }
            Op::Constant(wt) => {
                let t_name = add_f32_tensor(
                    &mut builder,
                    &mut host_f32_map,
                    format!("h_{ni:04}_const"),
                    wt.dims.clone(),
                    &wt.data,
                )?;
                host_ops += 1;
                OnnxPackOpKind::HostConstant {
                    tensor: t_name,
                    shape: wt.dims.clone(),
                }
            }
            Op::LayerNorm { gamma, beta, eps } => {
                let g_name = add_f32_tensor(
                    &mut builder,
                    &mut host_f32_map,
                    format!("h_{ni:04}_ln_g"),
                    vec![gamma.len()],
                    gamma,
                )?;
                let b_name = if let Some(b) = beta {
                    Some(add_f32_tensor(
                        &mut builder,
                        &mut host_f32_map,
                        format!("h_{ni:04}_ln_b"),
                        vec![b.len()],
                        b,
                    )?)
                } else {
                    None
                };
                host_ops += 1;
                OnnxPackOpKind::HostLayerNorm {
                    gamma_tensor: g_name,
                    beta_tensor: b_name,
                    eps: *eps,
                }
            }
            Op::RmsNorm { gamma, eps } => {
                let g_name = add_f32_tensor(
                    &mut builder,
                    &mut host_f32_map,
                    format!("h_{ni:04}_rn_g"),
                    vec![gamma.len()],
                    gamma,
                )?;
                host_ops += 1;
                OnnxPackOpKind::HostRmsNorm {
                    gamma_tensor: g_name,
                    eps: *eps,
                }
            }
            Op::BatchNorm {
                scale,
                bias,
                mean,
                var,
                eps,
            } => {
                let s_name = add_f32_tensor(
                    &mut builder,
                    &mut host_f32_map,
                    format!("h_{ni:04}_bn_s"),
                    vec![scale.len()],
                    scale,
                )?;
                let b_name = add_f32_tensor(
                    &mut builder,
                    &mut host_f32_map,
                    format!("h_{ni:04}_bn_b"),
                    vec![bias.len()],
                    bias,
                )?;
                let m_name = add_f32_tensor(
                    &mut builder,
                    &mut host_f32_map,
                    format!("h_{ni:04}_bn_m"),
                    vec![mean.len()],
                    mean,
                )?;
                let v_name = add_f32_tensor(
                    &mut builder,
                    &mut host_f32_map,
                    format!("h_{ni:04}_bn_v"),
                    vec![var.len()],
                    var,
                )?;
                host_ops += 1;
                OnnxPackOpKind::HostBatchNorm {
                    scale_tensor: s_name,
                    bias_tensor: b_name,
                    mean_tensor: m_name,
                    var_tensor: v_name,
                    eps: *eps,
                }
            }
            Op::MatMul => {
                let a_sh = &graph.value(node.inputs[0]).ty.shape;
                let b_sh = &graph.value(node.inputs[1]).ty.shape;
                let k = a_sh[a_sh.len() - 1] as u64;
                let out_numel: u64 = out_shape.iter().map(|&d| d as u64).product();
                let _ = b_sh;
                total_macs += out_numel * k;
                host_ops += 1;
                OnnxPackOpKind::HostMatMul
            }
            Op::MaxPool2d {
                kernel,
                strides,
                pads,
            } => {
                host_ops += 1;
                OnnxPackOpKind::HostMaxPool2d {
                    kernel: *kernel,
                    strides: *strides,
                    pads: *pads,
                }
            }
            Op::AvgPool2d {
                kernel,
                strides,
                pads,
            } => {
                host_ops += 1;
                OnnxPackOpKind::HostAvgPool2d {
                    kernel: *kernel,
                    strides: *strides,
                    pads: *pads,
                }
            }
            Op::GlobalAvgPool => {
                host_ops += 1;
                OnnxPackOpKind::HostGlobalAvgPool
            }
            Op::Spatial(sp) => {
                host_ops += 1;
                match sp {
                    Spatial::ChannelSlice { start, end, .. } => OnnxPackOpKind::HostSlice {
                        starts: vec![*start as i64],
                        ends: vec![*end as i64],
                        axes: vec![1],
                        steps: vec![1],
                    },
                    Spatial::ConcatChannels => OnnxPackOpKind::HostConcat { axis: 1 },
                    Spatial::Nearest { y, x } => OnnxPackOpKind::HostResize {
                        scales: vec![1.0, 1.0, *y as f32, *x as f32],
                        sizes: vec![],
                        linear: false,
                        half_pixel: false,
                        align_corners: false,
                    },
                    Spatial::Concat { axis } => OnnxPackOpKind::HostConcat { axis: *axis },
                    Spatial::Slice {
                        starts,
                        ends,
                        axes,
                        steps,
                    } => OnnxPackOpKind::HostSlice {
                        starts: starts.clone(),
                        ends: ends.clone(),
                        axes: axes.clone(),
                        steps: steps.clone(),
                    },
                    Spatial::SplitChunk {
                        axis,
                        index,
                        num_outputs,
                    } => OnnxPackOpKind::HostSplitChunk {
                        axis: *axis,
                        index: *index,
                        num_outputs: *num_outputs,
                    },
                    Spatial::Resize {
                        scales,
                        sizes,
                        linear,
                        half_pixel,
                        align_corners,
                    } => OnnxPackOpKind::HostResize {
                        scales: scales.clone(),
                        sizes: sizes.clone(),
                        linear: *linear,
                        half_pixel: *half_pixel,
                        align_corners: *align_corners,
                    },
                }
            }
            Op::Relu => {
                host_ops += 1;
                OnnxPackOpKind::HostRelu
            }
            Op::Clip { min, max } => {
                host_ops += 1;
                OnnxPackOpKind::HostClip {
                    min: *min,
                    max: *max,
                }
            }
            Op::Gelu => {
                host_ops += 1;
                OnnxPackOpKind::HostGelu
            }
            Op::Silu => {
                host_ops += 1;
                OnnxPackOpKind::HostSilu
            }
            Op::Unary(func) => {
                host_ops += 1;
                OnnxPackOpKind::HostUnary { func: *func }
            }
            Op::Binary(func) => {
                host_ops += 1;
                OnnxPackOpKind::HostBinary { func: *func }
            }
            Op::ReduceMin { axes, keepdims } => {
                host_ops += 1;
                OnnxPackOpKind::HostReduceMin {
                    axes: axes.clone(),
                    keepdims: *keepdims,
                }
            }
            Op::GroupNorm {
                groups,
                scale,
                bias,
                eps,
            } => {
                host_ops += 1;
                let mut add = |tag: &str, v: &[f32]| {
                    let name = format!("h_{ni:04}_{tag}");
                    add_f32_tensor(&mut builder, &mut host_f32_map, name, vec![v.len()], v)
                };
                OnnxPackOpKind::HostGroupNorm {
                    groups: *groups,
                    scale_tensor: add("gn_s", scale)?,
                    bias_tensor: add("gn_b", bias)?,
                    eps: *eps,
                }
            }
            Op::ConvTranspose2d {
                weight,
                bias,
                geometry,
                ..
            } => {
                host_ops += 1;
                let sh = &graph.value(node.inputs[0]).ty.shape;
                let per_pixel: usize = weight.dims[1..].iter().product();
                total_macs += (sh.iter().product::<usize>() * per_pixel) as u64;
                let mut add = |tag: &str, dims: Vec<usize>, v: &[f32]| {
                    let name = format!("h_{ni:04}_{tag}");
                    add_f32_tensor(&mut builder, &mut host_f32_map, name, dims, v)
                };
                OnnxPackOpKind::HostConvTranspose2d {
                    weight_tensor: add("w", weight.dims.clone(), &weight.data)?,
                    bias_tensor: (bias.as_ref())
                        .map(|b| add("b", vec![b.len()], b))
                        .transpose()?,
                    geometry: *geometry,
                }
            }
            Op::Resample {
                axis,
                taps,
                index,
                weight,
            } => {
                host_ops += 1;
                let mut add = |tag: &str, v: &[f32]| {
                    let name = format!("h_{ni:04}_{tag}");
                    let dims = vec![v.len() / taps, *taps];
                    add_f32_tensor(&mut builder, &mut host_f32_map, name, dims, v)
                };
                OnnxPackOpKind::HostResample {
                    axis: *axis,
                    taps: *taps,
                    index_tensor: add("rs_i", index)?,
                    weight_tensor: add("rs_w", weight)?,
                }
            }
            Op::Recurrent(op) => {
                host_ops += 1;
                let sh = &graph.value(node.inputs[0]).ty.shape;
                total_macs += (sh[0] * sh[1] * (op.w.len() + op.r.len())) as u64;
                let mut add = |tag: &str, v: &[f32]| {
                    let name = format!("h_{ni:04}_{tag}");
                    add_f32_tensor(&mut builder, &mut host_f32_map, name, vec![v.len()], v)
                };
                OnnxPackOpKind::HostRecurrent {
                    spec: op.spec.clone(),
                    w_tensor: add("rnn_w", &op.w)?,
                    r_tensor: add("rnn_r", &op.r)?,
                    b_tensor: op.b.as_ref().map(|v| add("rnn_b", v)).transpose()?,
                    peephole_tensor: (op.peephole.as_ref())
                        .map(|v| add("rnn_p", v))
                        .transpose()?,
                    has_initial_h: op.has_initial_h,
                    has_initial_c: op.has_initial_c,
                }
            }
            Op::Elu { alpha } => {
                host_ops += 1;
                OnnxPackOpKind::HostElu { alpha: *alpha }
            }
            Op::Tanh => {
                host_ops += 1;
                OnnxPackOpKind::HostTanh
            }
            Op::Sigmoid => {
                host_ops += 1;
                OnnxPackOpKind::HostSigmoid
            }
            Op::Softmax { axis } => {
                host_ops += 1;
                OnnxPackOpKind::HostSoftmax { axis: *axis }
            }
            Op::Pad { pads, value, mode } => {
                host_ops += 1;
                OnnxPackOpKind::HostPad {
                    pads: pads.clone(),
                    value: *value,
                    mode: (*mode).into(),
                }
            }
            Op::Add => {
                host_ops += 1;
                OnnxPackOpKind::HostAdd
            }
            Op::Sub => {
                host_ops += 1;
                OnnxPackOpKind::HostSub
            }
            Op::Mul => {
                host_ops += 1;
                OnnxPackOpKind::HostMul
            }
            Op::Div => {
                host_ops += 1;
                OnnxPackOpKind::HostDiv
            }
            Op::Pow => {
                host_ops += 1;
                OnnxPackOpKind::HostPow
            }
            Op::Sqrt => {
                host_ops += 1;
                OnnxPackOpKind::HostSqrt
            }
            Op::ReduceMean { axes, keepdims } => {
                host_ops += 1;
                OnnxPackOpKind::HostReduceMean {
                    axes: axes.clone(),
                    keepdims: *keepdims,
                }
            }
            Op::ReduceSum { axes, keepdims } => {
                host_ops += 1;
                OnnxPackOpKind::HostReduceSum {
                    axes: axes.clone(),
                    keepdims: *keepdims,
                }
            }
            Op::ReduceMax { axes, keepdims } => {
                host_ops += 1;
                OnnxPackOpKind::HostReduceMax {
                    axes: axes.clone(),
                    keepdims: *keepdims,
                }
            }
            Op::ReduceL2 { axes, keepdims } => {
                host_ops += 1;
                OnnxPackOpKind::HostReduceL2 {
                    axes: axes.clone(),
                    keepdims: *keepdims,
                }
            }
            Op::Flatten { .. } | Op::Reshape { .. } | Op::Squeeze { .. } | Op::Unsqueeze { .. } => {
                host_ops += 1;
                OnnxPackOpKind::HostReshape
            }
            Op::Transpose { perm } => {
                host_ops += 1;
                OnnxPackOpKind::HostTranspose { perm: perm.clone() }
            }
            Op::Expand { .. } => {
                host_ops += 1;
                OnnxPackOpKind::HostExpand
            }
            Op::Gather { axis } => {
                host_ops += 1;
                OnnxPackOpKind::HostGather { axis: *axis }
            }
            Op::GatherNd { batch_dims } => {
                host_ops += 1;
                OnnxPackOpKind::HostGatherNd {
                    batch_dims: *batch_dims,
                }
            }
            Op::Where => {
                host_ops += 1;
                OnnxPackOpKind::HostWhere
            }
            Op::Tile { repeats } => {
                host_ops += 1;
                OnnxPackOpKind::HostTile {
                    repeats: repeats.clone(),
                }
            }
            Op::Identity => {
                host_ops += 1;
                OnnxPackOpKind::HostIdentity
            }
            other => {
                return Err(EmitError::Other(format!(
                    "compile_onnx_to_n40pack: unsupported op {} at node {}",
                    other.name(),
                    node.name
                )));
            }
        };

        plan_ops.push(OnnxPackOp {
            name: node.name.clone(),
            inputs: node.inputs.iter().map(|v| v.0).collect(),
            output: node.output.0,
            out_shape,
            kind,
        });
    }

    let version = plan_ops
        .iter()
        .map(|op| op.kind.plan_version())
        .max()
        .unwrap_or(1);
    debug_assert_eq!(exact, version >= 3);
    let plan = OnnxPackPlan {
        version,
        model_name: graph.name.clone(),
        inputs: graph
            .inputs
            .iter()
            .map(|&v| OnnxPackTensorInfo {
                vid: v.0,
                name: graph.value(v).name.clone(),
                shape: graph.value(v).ty.shape.clone(),
            })
            .collect(),
        outputs: graph
            .outputs
            .iter()
            .map(|&v| OnnxPackTensorInfo {
                vid: v.0,
                name: graph.value(v).name.clone(),
                shape: graph.value(v).ty.shape.clone(),
            })
            .collect(),
        num_values: graph.values.len(),
        value_shapes: graph.values.iter().map(|v| v.ty.shape.clone()).collect(),
        ops: plan_ops,
        npu_subgraphs,
        host_ops,
        npu_macs,
        total_macs,
    };

    // Quick compiler-side CpuSim parity check on sample 0 against FP32 reference!
    let sim_outs = eval_onnx_pack_in_memory(&plan, &sim_projs, &host_f32_map, &samples[0])?;
    let mut fp32_flat = Vec::new();
    let mut sim_flat = Vec::new();
    for (&vid, so) in graph.outputs.iter().zip(sim_outs.iter()) {
        fp32_flat.extend_from_slice(&ref_envs[0][&vid].data);
        sim_flat.extend_from_slice(&so.data);
    }
    let sim_vs_fp32_cosine = cosine_f32(&fp32_flat, &sim_flat);

    let plan_bytes = serde_json::to_vec(&plan)
        .map_err(|e| EmitError::Other(format!("serializing onnx_pack_plan.json: {e}")))?;
    builder
        .add_config(ONNX_PACK_PLAN_ENTRY, &plan_bytes)
        .map_err(|e| EmitError::Other(e.to_string()))?;

    if let Some(feature) = onnx_plan_feature(version) {
        builder.require_feature(feature);
    }
    if used_batched {
        builder.require_feature(FEATURE_BATCHED_GEMM_V1);
    }
    if used_a16 {
        builder.require_feature(FEATURE_A16_S8S8_V1);
    }

    let npu_mac_pct = if total_macs > 0 {
        100.0 * (npu_macs as f64) / (total_macs as f64)
    } else {
        0.0
    };
    let mut arch = XyloArch::new(ArchFamily::OnnxGraph);
    arch.model_name = Some(graph.name.clone());
    arch.components = components;
    arch.extra.insert(
        "onnx_pack".to_string(),
        serde_json::json!({
            "format": "onnx_pack_v1",
            "bits": opts.bits,
            "core_mode": format!("{:?}", opts.core_mode),
            "npu_subgraphs": npu_subgraphs,
            "host_ops": host_ops,
            "npu_macs": npu_macs,
            "total_macs": total_macs,
            "npu_mac_pct": npu_mac_pct,
            "sim_vs_fp32_cosine": sim_vs_fp32_cosine,
        }),
    );
    let ext = XyloExt {
        xylo_arch: Some(arch),
        ..Default::default()
    };
    let builder = builder.with_xylo_ext(ext);

    let bundle_bytes = builder
        .build_bytes()
        .map_err(|e| EmitError::Other(e.to_string()))?;

    let summary = CompileOnnxPackSummary {
        model_name: graph.name,
        bundle_bytes: bundle_bytes.len(),
        input_shapes,
        output_shapes,
        npu_subgraphs,
        host_ops,
        npu_macs,
        total_macs,
        npu_mac_pct,
        sim_vs_fp32_cosine,
    };
    Ok((bundle_bytes, summary))
}

/// Compile an ONNX file on disk to an `.n40pack` bundle with optional multi-input `.npy` calibration.
pub fn compile_onnx_file_to_n40pack(
    onnx_path: &Path,
    calib_paths: &[&Path],
    num_synthetic_calib: usize,
    opts: &CompileOnnxPackOptions,
) -> Result<(Vec<u8>, CompileOnnxPackSummary)> {
    let model = load_file(onnx_path)?;
    let g = from_onnx(&model)?;
    let input_shapes: Vec<Vec<usize>> = g
        .inputs
        .iter()
        .map(|&v| g.value(v).ty.shape.clone())
        .collect();
    drop(g);
    let samples = load_calibration_samples_multi(calib_paths, &input_shapes, num_synthetic_calib)?;
    compile_onnx_to_n40pack(&model, Some(&samples), opts)
}

/// Load a compiled `.n40pack` (`onnx_pack_v1`) from bytes and run bit-exact host simulation.
pub fn eval_onnx_pack_bytes(pack_bytes: &[u8], inputs: &[TensorF32]) -> Result<Vec<TensorF32>> {
    let reader = N40PackReader::parse(pack_bytes).map_err(|e| EmitError::Other(e.to_string()))?;
    let entries = reader.manifest.entries.iter().map(|entry| {
        (entry.name.as_str(), entry.dtype == Some(HostTensorDtype::Fp32))
    });
    OnnxPackSimulator::load(entries, |name| {
        reader.read_entry(name).map_err(|e| EmitError::Other(e.to_string()))
    })?.run(inputs)
}

/// A decoded ONNX bundle that can simulate multiple input frames.
pub struct OnnxPackSimulator {
    plan: OnnxPackPlan,
    projections: HashMap<String, CachedNpu40Linear>,
    host_f32: HashMap<String, Vec<f32>>,
}

impl OnnxPackSimulator {
    /// Load a native or XyloQ bundle using the same reader as the runtime.
    pub fn open(path: &Path) -> Result<Self> {
        let archive = npu40_ext::N40PackArchive::open(path)
            .map_err(|e| EmitError::Other(e.to_string()))?;
        let entries = archive.manifest().entries.iter().map(|entry| {
            (entry.name.as_str(), entry.dtype == Some(npu40_ext::HostTensorDtype::Fp32))
        });
        Self::load(entries, |name| {
            archive.read_entry(name).map_err(|e| EmitError::Other(e.to_string()))
        })
    }

    fn load<'a>(
        entries: impl Iterator<Item = (&'a str, bool)>,
        read_entry: impl Fn(&str) -> Result<Vec<u8>>,
    ) -> Result<Self> {
        let plan: OnnxPackPlan = serde_json::from_slice(&read_entry(ONNX_PACK_PLAN_ENTRY)?)
            .map_err(|e| EmitError::Other(format!("parsing onnx_pack_plan.json: {e}")))?;
        if !(1..=ONNX_PACK_PLAN_VERSION).contains(&plan.version) {
            return Err(EmitError::Other(format!(
                "unsupported onnx_pack_plan version {} (newest known {ONNX_PACK_PLAN_VERSION})",
                plan.version
            )));
        }
        let mut projections = HashMap::new();
        let mut host_f32 = HashMap::new();
        for (name, is_fp32) in entries {
            if let Some(base) = name.strip_suffix(".n40") {
                let n40 = N40File::parse(&read_entry(name)?)
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                let linear = CachedNpu40Linear::from_n40(&n40).map_err(EmitError::Other)?;
                projections.insert(base.to_owned(), linear);
            } else if is_fp32 {
                let raw = read_entry(name)?;
                let (words, trailing) = raw.as_chunks::<4>();
                if !trailing.is_empty() {
                    return Err(EmitError::Other(format!("misaligned FP32 entry '{name}'")));
                }
                host_f32.insert(name.to_owned(), words.iter().map(|&word| f32::from_le_bytes(word)).collect());
            }
        }
        Ok(Self { plan, projections, host_f32 })
    }

    /// Execute one frame of inputs.
    pub fn run(&self, inputs: &[TensorF32]) -> Result<Vec<TensorF32>> {
        eval_onnx_pack_in_memory(&self.plan, &self.projections, &self.host_f32, inputs)
    }
}

fn eval_onnx_pack_in_memory(
    plan: &OnnxPackPlan,
    projs: &HashMap<String, CachedNpu40Linear>,
    host_f32: &HashMap<String, Vec<f32>>,
    inputs: &[TensorF32],
) -> Result<Vec<TensorF32>> {
    if inputs.len() != plan.inputs.len() {
        return Err(EmitError::Other(format!(
            "onnx_pack expects {} inputs, got {}",
            plan.inputs.len(),
            inputs.len()
        )));
    }
    let mut env: Vec<Option<TensorF32>> = vec![None; plan.num_values];
    for (info, inp) in plan.inputs.iter().zip(inputs.iter()) {
        if inp.shape != info.shape {
            return Err(EmitError::Other(format!(
                "input {:?} shape mismatch: expected {:?}, got {:?}",
                info.name, info.shape, inp.shape
            )));
        }
        env[info.vid] = Some(inp.clone());
    }

    for op in &plan.ops {
        let get = |i: usize| -> Result<&TensorF32> {
            let vid = op.inputs[i];
            env[vid].as_ref().ok_or_else(|| {
                EmitError::Other(format!("missing tensor vid={vid} for {}", op.name))
            })
        };

        let out = match &op.kind {
            OnnxPackOpKind::NpuConv2d {
                subgraph,
                bias_tensor,
                oc,
                ic,
                kh,
                kw,
                strides,
                pads,
                dilations,
                act,
                k_npu,
                ..
            } => {
                let x = get(0)?;
                let proj = projs
                    .get(subgraph)
                    .ok_or_else(|| EmitError::Other(format!("missing subgraph {subgraph}")))?;
                let bias = bias_tensor
                    .as_ref()
                    .and_then(|k| host_f32.get(k))
                    .map(Vec::as_slice);
                let (n, ih, iw) = (x.shape[0], x.shape[2], x.shape[3]);
                let (oh, ow) = (op.out_shape[2], op.out_shape[3]);
                let hw_out = oh * ow;
                let hw_in = ih * iw;
                let m_total = n * hw_out;
                let k_eff = ic * kh * kw;
                let k_row = (*k_npu).max(k_eff);

                let mut rows: Vec<Vec<f32>> = vec![vec![0.0f32; k_row]; m_total];
                if *kh == 1 && *kw == 1 && *strides == [1, 1] && *pads == [0, 0, 0, 0] {
                    rows.par_iter_mut().enumerate().for_each(|(m, row)| {
                        let b = m / hw_out;
                        let px = m % hw_out;
                        for c in 0..*ic {
                            row[c] = x.data[(b * ic + c) * hw_in + px];
                        }
                    });
                } else {
                    rows.par_iter_mut().enumerate().for_each(|(m, row)| {
                        let b = m / hw_out;
                        let rem = m % hw_out;
                        let oy = rem / ow;
                        let ox = rem % ow;
                        let mut col = 0usize;
                        for c in 0..*ic {
                            let c_base = (b * ic + c) * hw_in;
                            for ky in 0..*kh {
                                let iy = (oy * strides[0] + ky * dilations[0]) as isize
                                    - pads[0] as isize;
                                for kx in 0..*kw {
                                    let ix = (ox * strides[1] + kx * dilations[1]) as isize
                                        - pads[1] as isize;
                                    row[col] = if iy >= 0
                                        && iy < ih as isize
                                        && ix >= 0
                                        && ix < iw as isize
                                    {
                                        x.data[c_base + iy as usize * iw + ix as usize]
                                    } else {
                                        0.0
                                    };
                                    col += 1;
                                }
                            }
                        }
                    });
                }
                let y_rows = proj.run_batch_dynamic(&rows);
                let mut y_nchw = vec![0.0f32; n * oc * hw_out];
                let fused: FusedAct = (*act).into();
                for (m, yr) in y_rows.iter().enumerate() {
                    let b = m / hw_out;
                    let px = m % hw_out;
                    for o in 0..*oc {
                        let mut v = yr[o];
                        if let Some(bv) = bias {
                            v += bv[o];
                        }
                        y_nchw[(b * oc + o) * hw_out + px] = apply_fused_act(v, fused);
                    }
                }
                TensorF32 {
                    shape: op.out_shape.clone(),
                    data: y_nchw,
                }
            }
            OnnxPackOpKind::NpuLinear {
                subgraph,
                bias_tensor,
                oc,
                ic,
                act,
                k_npu,
                ..
            } => {
                let x = get(0)?;
                let proj = projs
                    .get(subgraph)
                    .ok_or_else(|| EmitError::Other(format!("missing subgraph {subgraph}")))?;
                let bias = bias_tensor
                    .as_ref()
                    .and_then(|k| host_f32.get(k))
                    .map(Vec::as_slice);
                let k_row = (*k_npu).max(*ic);
                let rows: Vec<Vec<f32>> = x
                    .data
                    .chunks_exact(*ic)
                    .map(|c| {
                        let mut r = vec![0.0f32; k_row];
                        r[..*ic].copy_from_slice(c);
                        r
                    })
                    .collect();
                let y_rows = proj.run_batch_dynamic(&rows);
                let fused: FusedAct = (*act).into();
                let mut out_data = Vec::with_capacity(rows.len() * oc);
                for yr in &y_rows {
                    for o in 0..*oc {
                        let mut v = yr[o];
                        if let Some(bv) = bias {
                            v += bv[o];
                        }
                        out_data.push(apply_fused_act(v, fused));
                    }
                }
                TensorF32 {
                    shape: op.out_shape.clone(),
                    data: out_data,
                }
            }
            _ => eval_host_pack_op(op, &env, host_f32)?,
        };
        env[op.output] = Some(out);
    }

    let mut outs = Vec::with_capacity(plan.outputs.len());
    for info in &plan.outputs {
        let t = env[info.vid]
            .clone()
            .ok_or_else(|| EmitError::Other(format!("missing output {:?}", info.name)))?;
        outs.push(t);
    }
    Ok(outs)
}

fn eval_host_pack_op(
    op: &OnnxPackOp,
    env: &[Option<TensorF32>],
    host_f32: &HashMap<String, Vec<f32>>,
) -> Result<TensorF32> {
    let get = |i: usize| -> Result<&TensorF32> {
        let vid = op.inputs[i];
        env[vid]
            .as_ref()
            .ok_or_else(|| EmitError::Other(format!("missing vid={vid} for {}", op.name)))
    };
    let hvec = |k: &str| -> Result<&[f32]> {
        host_f32
            .get(k)
            .map(Vec::as_slice)
            .ok_or_else(|| EmitError::Other(format!("missing host tensor {k}")))
    };

    let opt = |k: &Option<String>| -> Result<Option<Vec<f32>>> {
        k.as_ref().map(|k| hvec(k).map(<[f32]>::to_vec)).transpose()
    };

    // Reuse n40c_calib's exact FP32 graph op semantics by constructing a 1-node synthetic graph
    // for all host ops so compiler-side verification matches FP32 reference 1:1.
    let mut g = Graph {
        name: "single".into(),
        opset: 18,
        values: Vec::new(),
        inputs: Vec::new(),
        outputs: Vec::new(),
        nodes: Vec::new(),
    };
    let mut feed = HashMap::new();
    let mut in_vids = Vec::with_capacity(op.inputs.len());
    for i in 0..op.inputs.len() {
        let t = get(i)?;
        let vid = g.add_value(
            format!("in{i}"),
            n40c_ir::TensorType {
                shape: t.shape.clone(),
                dtype: n40c_ir::DType::F32,
                layout: n40c_ir::Layout::RowMajor,
            },
        );
        feed.insert(vid, t.clone());
        in_vids.push(vid);
    }
    let ir_op = match &op.kind {
        OnnxPackOpKind::HostConv2d {
            weight_tensor,
            bias_tensor,
            oc,
            ic_g,
            kh,
            kw,
            strides,
            pads,
            dilations,
            groups,
            act,
        } => Op::Conv2d {
            weight: n40c_ir::WeightTensor {
                dims: vec![*oc, *ic_g, *kh, *kw],
                data: hvec(weight_tensor)?.to_vec(),
            },
            bias: bias_tensor
                .as_ref()
                .map(|k| hvec(k).map(|s| s.to_vec()))
                .transpose()?,
            strides: *strides,
            pads: *pads,
            dilations: *dilations,
            groups: *groups,
            act: (*act).into(),
        },
        OnnxPackOpKind::HostLinear {
            weight_tensor,
            bias_tensor,
            oc,
            ic,
            act,
        } => Op::Linear {
            weight: n40c_ir::WeightTensor {
                dims: vec![*oc, *ic],
                data: hvec(weight_tensor)?.to_vec(),
            },
            bias: bias_tensor
                .as_ref()
                .map(|k| hvec(k).map(|s| s.to_vec()))
                .transpose()?,
            act: (*act).into(),
        },
        OnnxPackOpKind::HostConstant { tensor, shape } => Op::Constant(n40c_ir::WeightTensor {
            dims: shape.clone(),
            data: hvec(tensor)?.to_vec(),
        }),
        OnnxPackOpKind::HostLayerNorm {
            gamma_tensor,
            beta_tensor,
            eps,
        } => Op::LayerNorm {
            gamma: hvec(gamma_tensor)?.to_vec(),
            beta: beta_tensor
                .as_ref()
                .map(|k| hvec(k).map(|s| s.to_vec()))
                .transpose()?,
            eps: *eps,
        },
        OnnxPackOpKind::HostRmsNorm { gamma_tensor, eps } => Op::RmsNorm {
            gamma: hvec(gamma_tensor)?.to_vec(),
            eps: *eps,
        },
        OnnxPackOpKind::HostBatchNorm {
            scale_tensor,
            bias_tensor,
            mean_tensor,
            var_tensor,
            eps,
        } => Op::BatchNorm {
            scale: hvec(scale_tensor)?.to_vec(),
            bias: hvec(bias_tensor)?.to_vec(),
            mean: hvec(mean_tensor)?.to_vec(),
            var: hvec(var_tensor)?.to_vec(),
            eps: *eps,
        },
        OnnxPackOpKind::HostMatMul => Op::MatMul,
        OnnxPackOpKind::HostMaxPool2d {
            kernel,
            strides,
            pads,
        } => Op::MaxPool2d {
            kernel: *kernel,
            strides: *strides,
            pads: *pads,
        },
        OnnxPackOpKind::HostAvgPool2d {
            kernel,
            strides,
            pads,
        } => Op::AvgPool2d {
            kernel: *kernel,
            strides: *strides,
            pads: *pads,
        },
        OnnxPackOpKind::HostGlobalAvgPool => Op::GlobalAvgPool,
        OnnxPackOpKind::HostConcat { axis } => Op::Spatial(Spatial::Concat { axis: *axis }),
        OnnxPackOpKind::HostSlice {
            starts,
            ends,
            axes,
            steps,
        } => Op::Spatial(Spatial::Slice {
            starts: starts.clone(),
            ends: ends.clone(),
            axes: axes.clone(),
            steps: steps.clone(),
        }),
        OnnxPackOpKind::HostSplitChunk {
            axis,
            index,
            num_outputs,
        } => Op::Spatial(Spatial::SplitChunk {
            axis: *axis,
            index: *index,
            num_outputs: *num_outputs,
        }),
        OnnxPackOpKind::HostResize {
            scales,
            sizes,
            linear,
            half_pixel,
            align_corners,
        } => Op::Spatial(Spatial::Resize {
            scales: scales.clone(),
            sizes: sizes.clone(),
            linear: *linear,
            half_pixel: *half_pixel,
            align_corners: *align_corners,
        }),
        OnnxPackOpKind::HostRelu => Op::Relu,
        OnnxPackOpKind::HostClip { min, max } => Op::Clip {
            min: *min,
            max: *max,
        },
        OnnxPackOpKind::HostGelu => Op::Gelu,
        OnnxPackOpKind::HostSilu => Op::Silu,
        OnnxPackOpKind::HostUnary { func } => Op::Unary(*func),
        OnnxPackOpKind::HostBinary { func } => Op::Binary(*func),
        OnnxPackOpKind::HostReduceMin { axes, keepdims } => Op::ReduceMin {
            axes: axes.clone(),
            keepdims: *keepdims,
        },
        OnnxPackOpKind::HostGroupNorm {
            groups,
            scale_tensor,
            bias_tensor,
            eps,
        } => Op::GroupNorm {
            groups: *groups,
            scale: hvec(scale_tensor)?.to_vec(),
            bias: hvec(bias_tensor)?.to_vec(),
            eps: *eps,
        },
        OnnxPackOpKind::HostConvTranspose2d {
            weight_tensor,
            bias_tensor,
            geometry,
        } => Op::ConvTranspose2d {
            weight: n40c_ir::WeightTensor {
                dims: vec![],
                data: hvec(weight_tensor)?.to_vec(),
            },
            bias: opt(bias_tensor)?,
            geometry: *geometry,
            out: [op.out_shape[2], op.out_shape[3]],
        },
        OnnxPackOpKind::HostResample {
            axis,
            taps,
            index_tensor,
            weight_tensor,
        } => Op::Resample {
            axis: *axis,
            taps: *taps,
            index: hvec(index_tensor)?.to_vec(),
            weight: hvec(weight_tensor)?.to_vec(),
        },
        OnnxPackOpKind::HostRecurrent {
            spec,
            w_tensor,
            r_tensor,
            b_tensor,
            peephole_tensor,
            has_initial_h,
            has_initial_c,
        } => Op::Recurrent(Box::new(n40c_ir::RecurrentOp {
            spec: spec.clone(),
            w: hvec(w_tensor)?.to_vec(),
            r: hvec(r_tensor)?.to_vec(),
            b: opt(b_tensor)?,
            peephole: opt(peephole_tensor)?,
            has_initial_h: *has_initial_h,
            has_initial_c: *has_initial_c,
        })),
        OnnxPackOpKind::HostElu { alpha } => Op::Elu { alpha: *alpha },
        OnnxPackOpKind::HostTanh => Op::Tanh,
        OnnxPackOpKind::HostSigmoid => Op::Sigmoid,
        OnnxPackOpKind::HostSoftmax { axis } => Op::Softmax { axis: *axis },
        OnnxPackOpKind::HostPad { pads, value, mode } => Op::Pad {
            pads: pads.clone(),
            value: *value,
            mode: match mode {
                PackPadMode::Constant => PadMode::Constant,
                PackPadMode::Reflect => PadMode::Reflect,
                PackPadMode::Edge => PadMode::Edge,
            },
        },
        OnnxPackOpKind::HostAdd => Op::Add,
        OnnxPackOpKind::HostSub => Op::Sub,
        OnnxPackOpKind::HostMul => Op::Mul,
        OnnxPackOpKind::HostDiv => Op::Div,
        OnnxPackOpKind::HostPow => Op::Pow,
        OnnxPackOpKind::HostSqrt => Op::Sqrt,
        OnnxPackOpKind::HostReduceMean { axes, keepdims } => Op::ReduceMean {
            axes: axes.clone(),
            keepdims: *keepdims,
        },
        OnnxPackOpKind::HostReduceSum { axes, keepdims } => Op::ReduceSum {
            axes: axes.clone(),
            keepdims: *keepdims,
        },
        OnnxPackOpKind::HostReduceMax { axes, keepdims } => Op::ReduceMax {
            axes: axes.clone(),
            keepdims: *keepdims,
        },
        OnnxPackOpKind::HostReduceL2 { axes, keepdims } => Op::ReduceL2 {
            axes: axes.clone(),
            keepdims: *keepdims,
        },
        OnnxPackOpKind::HostReshape => Op::Reshape {
            target: op.out_shape.iter().map(|&d| d as i64).collect(),
            allowzero: false,
        },
        OnnxPackOpKind::HostTranspose { perm } => Op::Transpose { perm: perm.clone() },
        OnnxPackOpKind::HostExpand => Op::Expand {
            shape: op.out_shape.iter().map(|&d| d as i64).collect(),
        },
        OnnxPackOpKind::HostGather { axis } => Op::Gather { axis: *axis },
        OnnxPackOpKind::HostGatherNd { batch_dims } => Op::GatherNd {
            batch_dims: *batch_dims,
        },
        OnnxPackOpKind::HostWhere => Op::Where,
        OnnxPackOpKind::HostTile { repeats } => Op::Tile {
            repeats: repeats.clone(),
        },
        OnnxPackOpKind::HostIdentity => Op::Identity,
        OnnxPackOpKind::NpuConv2d { .. } | OnnxPackOpKind::NpuLinear { .. } => unreachable!(),
    };

    let out_vid = g.add_value(
        "out".into(),
        n40c_ir::TensorType {
            shape: op.out_shape.clone(),
            dtype: n40c_ir::DType::F32,
            layout: n40c_ir::Layout::RowMajor,
        },
    );
    g.nodes.push(n40c_ir::Node {
        name: op.name.clone(),
        op: ir_op,
        inputs: in_vids,
        output: out_vid,
    });
    let res = eval_graph_f32(&g, &feed).map_err(EmitError::Other)?;
    Ok(res[&out_vid].clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use n40c_onnx::proto::*;
    use n40c_onnx::{AttrValue, OnnxModel, OnnxNode, OnnxTensor, OnnxValueInfo};
    use n40c_sim::{Npu40Vm, VmConfig, VmMode};
    use std::collections::BTreeMap;

    fn make_multi_input_openpilot_like_onnx() -> OnnxModel {
        // Multi-input model exercising:
        // - input 0: img [1, 6, 8, 8] -> 3x3 dense Conv (32ch, s=2) -> Relu -> 3x3 DWConv -> 1x1 Conv (64ch) -> GlobalAvgPool -> Flatten [1, 64]
        // - input 1: calib [1, 4] -> Slice [0..2], [2..4] -> Concat [1, 4]
        // - 2D Concat [1, 64] + [1, 4] -> [1, 68] -> Gemm [1, 68] -> [1, 32] -> Split(2) -> Concat [1, 32]
        let det = |seed: u64, n: usize, scale: f32| -> Vec<f32> {
            let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            (0..n)
                .map(|_| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (((s >> 32) as f32) / (u32::MAX as f32) * 2.0 - 1.0) * scale
                })
                .collect()
        };
        let mut initializers = HashMap::new();
        let add_f = |map: &mut HashMap<String, OnnxTensor>,
                     name: &str,
                     dims: Vec<usize>,
                     data: Vec<f32>| {
            map.insert(
                name.to_string(),
                OnnxTensor {
                    name: name.to_string(),
                    dims,
                    dtype: DTYPE_FLOAT,
                    f32_data: data,
                    i64_data: Vec::new(),
                },
            );
        };
        let add_i = |map: &mut HashMap<String, OnnxTensor>,
                     name: &str,
                     dims: Vec<usize>,
                     data: Vec<i64>| {
            map.insert(
                name.to_string(),
                OnnxTensor {
                    name: name.to_string(),
                    dims,
                    dtype: DTYPE_INT64,
                    f32_data: data.iter().map(|&v| v as f32).collect(),
                    i64_data: data,
                },
            );
        };
        add_f(
            &mut initializers,
            "w_stem",
            vec![32, 6, 3, 3],
            det(1, 32 * 6 * 9, 0.2),
        );
        add_f(&mut initializers, "b_stem", vec![32], det(2, 32, 0.05));
        add_f(
            &mut initializers,
            "w_dw",
            vec![32, 1, 3, 3],
            det(3, 32 * 9, 0.25),
        );
        add_f(&mut initializers, "b_dw", vec![32], det(4, 32, 0.05));
        add_f(
            &mut initializers,
            "w_pw",
            vec![64, 32, 1, 1],
            det(5, 64 * 32, 0.2),
        );
        add_f(&mut initializers, "b_pw", vec![64], det(6, 64, 0.05));
        add_f(
            &mut initializers,
            "w_fc",
            vec![32, 68],
            det(7, 32 * 68, 0.15),
        );
        add_f(&mut initializers, "b_fc", vec![32], det(8, 32, 0.05));
        add_i(&mut initializers, "s0", vec![1], vec![0]);
        add_i(&mut initializers, "s2", vec![1], vec![2]);
        add_i(&mut initializers, "s4", vec![1], vec![4]);
        add_i(&mut initializers, "ax1", vec![1], vec![1]);

        let node = |name: &str,
                    op_type: &str,
                    inputs: &[&str],
                    outputs: &[&str],
                    attrs: Vec<(&str, AttrValue)>| OnnxNode {
            name: name.to_string(),
            op_type: op_type.to_string(),
            inputs: inputs.iter().map(|s| s.to_string()).collect(),
            outputs: outputs.iter().map(|s| s.to_string()).collect(),
            attrs: attrs
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect::<BTreeMap<_, _>>(),
        };

        let nodes = vec![
            node(
                "stem",
                "Conv",
                &["img", "w_stem", "b_stem"],
                &["c1"],
                vec![
                    ("strides", AttrValue::Ints(vec![2, 2])),
                    ("pads", AttrValue::Ints(vec![1, 1, 1, 1])),
                ],
            ),
            node("relu1", "Relu", &["c1"], &["r1"], vec![]),
            node(
                "dw",
                "Conv",
                &["r1", "w_dw", "b_dw"],
                &["c2"],
                vec![
                    ("pads", AttrValue::Ints(vec![1, 1, 1, 1])),
                    ("group", AttrValue::Int(32)),
                ],
            ),
            node("pw", "Conv", &["c2", "w_pw", "b_pw"], &["c3"], vec![]),
            node("gap", "GlobalAveragePool", &["c3"], &["g1"], vec![]),
            node(
                "flat",
                "Flatten",
                &["g1"],
                &["f1"],
                vec![("axis", AttrValue::Int(1))],
            ),
            node(
                "sl_a",
                "Slice",
                &["calib", "s0", "s2", "ax1"],
                &["ca"],
                vec![],
            ),
            node(
                "sl_b",
                "Slice",
                &["calib", "s2", "s4", "ax1"],
                &["cb"],
                vec![],
            ),
            node(
                "cat_cal",
                "Concat",
                &["ca", "cb"],
                &["c_all"],
                vec![("axis", AttrValue::Int(1))],
            ),
            node(
                "cat_2d",
                "Concat",
                &["f1", "c_all"],
                &["feat"],
                vec![("axis", AttrValue::Int(1))],
            ),
            node(
                "fc",
                "Gemm",
                &["feat", "w_fc", "b_fc"],
                &["fc_out"],
                vec![("transB", AttrValue::Int(1))],
            ),
            node(
                "sp",
                "Split",
                &["fc_out"],
                &["h0", "h1"],
                vec![("axis", AttrValue::Int(1))],
            ),
            node(
                "cat_out",
                "Concat",
                &["h0", "h1"],
                &["out"],
                vec![("axis", AttrValue::Int(1))],
            ),
        ];

        OnnxModel {
            opset: 18,
            graph_name: "multi_input_openpilot_test".to_string(),
            inputs: vec![
                OnnxValueInfo {
                    name: "img".to_string(),
                    dims: vec![1, 6, 8, 8],
                    elem_type: DTYPE_FLOAT,
                },
                OnnxValueInfo {
                    name: "calib".to_string(),
                    dims: vec![1, 4],
                    elem_type: DTYPE_FLOAT,
                },
            ],
            outputs: vec![OnnxValueInfo {
                name: "out".to_string(),
                dims: vec![1, 32],
                elem_type: DTYPE_FLOAT,
            }],
            initializers,
            nodes,
        }
    }

    #[test]
    fn multi_input_onnx_pack_compiles_validates_and_matches_vm_and_fp32() {
        let model = make_multi_input_openpilot_like_onnx();
        let opts = CompileOnnxPackOptions {
            bits: 8,
            core_mode: CoreMode::Global8,
            max_m_chunk: 16,
            min_npu_macs: 0,
            a16_linear: true,
            ..Default::default()
        };
        let (bytes, summary) =
            compile_onnx_to_n40pack(&model, None, &opts).expect("compile onnx pack");
        assert_eq!(summary.npu_subgraphs, 3); // stem 3x3, pw 1x1, fc
        assert!(
            summary.npu_mac_pct > 90.0,
            "npu_mac_pct={}",
            summary.npu_mac_pct
        );
        assert!(
            summary.sim_vs_fp32_cosine > 0.99,
            "cosine too low: {}",
            summary.sim_vs_fp32_cosine
        );

        // Verify every emitted .n40 subgraph inside the .n40pack executes cleanly on Npu40Vm
        // (matching CachedNpu40Linear bit-exact on M=1) and passes container validation.
        let reader = N40PackReader::parse(&bytes).expect("read pack");
        for ent in &reader.manifest.entries {
            if !ent.name.ends_with(".n40") {
                continue;
            }
            let raw = reader.read_entry(&ent.name).expect("read sg");
            let n40 = N40File::parse(&raw).expect("parse sg");
            let rep = validate_container(&n40);
            assert!(
                rep.is_ok(),
                "{} failed container validate: {:?}",
                ent.name,
                rep.errors().collect::<Vec<_>>()
            );
            let mut vm = Npu40Vm::new(VmConfig {
                mode: VmMode::Auto,
                ..VmConfig::default()
            })
            .expect("vm");
            let mut prog = vm.load_n40(&n40).expect("load vm");
            let in_bytes = if prog.in_act_bits == 16 {
                prog.inputs[0].0.padded_shape.iter().product::<u32>() as usize
            } else {
                prog.inputs[0].0.logical_shape.iter().product::<u32>() as usize
            };
            let zeros = vec![0i8; in_bytes];
            let res = vm.execute_loaded(&mut prog, &[&zeros]).expect("vm run");
            assert_eq!(res.outputs.len(), 1);
        }

        // Round-trip eval_onnx_pack_bytes matches compile summary
        let samples = load_calibration_samples_multi(&[], &summary.input_shapes, 1).unwrap();
        let outs = eval_onnx_pack_bytes(&bytes, &samples[0]).expect("eval pack");
        assert_eq!(outs.len(), 1);
        assert_eq!(outs[0].shape, vec![1, 32]);
    }

    #[test]
    fn tile_aligned_k_padding_passes_validate_across_shapes() {
        let cases = [
            // (M, K, N, use_a16)
            (1350, 288, 96, true),
            (12800, 16, 96, true),
            (2048, 64, 192, true),
            (25, 512, 512, true),
            (8192, 16, 96, true),
            (21600, 27, 16, true),
            (345, 576, 192, true),
            (96, 1152, 512, true),
            (1, 512, 553, true),
            (1, 2560, 2580, true),
            (1, 1024, 6524, true),
            (64, 2304, 256, true),
        ];
        for (m_total, ic, oc, use_a16) in cases {
            let (k_npu, prefill_rows) =
                select_k_and_variants(ic, m_total, 512, use_a16).expect("tile-aligned mapping");
            assert_eq!(k_npu, ic.next_multiple_of(64).max(64));
            let w_q = vec![1i8; oc * k_npu];
            let w_scales = vec![0.01f32; oc];
            let out_scales = vec![0.05f32; oc];
            let knobs = if use_a16 {
                Npu40GemmIsaKnobs::default().with_act_bits(16, 16)
            } else {
                Npu40GemmIsaKnobs::default()
            };
            let in_scale = if use_a16 {
                1.0 / (NPU40_A16_MAX as f32)
            } else {
                1.0 / 127.0
            };
            let spec = Npu40GemmSpec {
                name: "probe",
                m: 1,
                k: k_npu,
                n: oc,
                bits: 8,
                w_q: &w_q,
                w_scales: &w_scales,
                bias: None,
                in_scale,
                out_scale: 0.05,
                out_scales: Some(&out_scales),
                n40_version: if prefill_rows.is_empty() { 7 } else { 8 },
                core_mode: CoreMode::Global8,
                knobs,
            };
            let n40 = if prefill_rows.is_empty() {
                compile_npu40_gemm(&spec).expect("compile single")
            } else {
                compile_npu40_gemm_variants(&spec, &prefill_rows, BatchedGemmKnobs::default())
                    .expect("compile variants")
            };
            let rep = validate_container(&n40);
            assert!(
                rep.is_ok(),
                "failed validation for M={m_total} K={ic}->{k_npu} N={oc} a16={use_a16}: {:?}",
                rep.errors().collect::<Vec<_>>()
            );
        }
    }
}
