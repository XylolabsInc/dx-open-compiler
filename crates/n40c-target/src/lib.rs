// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Hardware target abstraction and PCIe NPU card (`npu40-rb`) lowering backend.

pub mod gemm;
mod layout;
pub mod offload;
pub mod probes;
pub mod probes_a16;
pub mod probes_char;
pub mod probes_g2;
pub mod probes_p2;
pub mod npu40u_kernel;
pub mod npu40u_math;
pub mod npu40u_plan;
pub use gemm::{
    NPU40_DDR_ALLOC_ALIGN, Npu40GemmIsaKnobs, Npu40GemmSpec, BatchedActLayout, BatchedGemmKnobs,
    MAX_ACTSRAM_SLOT_BYTES, MAX_BANK_WEIGHT_BYTES, MAX_PARAM_OC_TILES_PER_CHUNK,
    batched_super_chunk_lim, compile_npu40_gemm, compile_npu40_gemm_batched,
    compile_npu40_gemm_prompt_programs, compile_npu40_gemm_variants, o16_tile_stats,
    pack_batched_activations_parity_chunk_row, pack_batched_activations_planar_tile_major,
    pack_batched_output_planar_per_oc_tile, packed_resident_bank_budget, packed_weight_bank_budget,
    reset_o16_tile_stats, unpack_batched_output_planar_per_oc_tile,
};
use n40c_quant::PortableMath;
pub use n40c_sim::plan::{SimOp, SimOpKind, SimPlan};
pub use probes::{
    GeneratedProbe, ProbeManifestEntry, build_compile_gemm_probe, emit_ax31_shape_probes,
    generate_silicon_probe_suite,
};
pub use probes_a16::{
    A16CarrierArtifact, A16CarrierManifest, A16FamilyManifest, A16ProbeFamily, A16SuiteManifest,
    ActWidthMode, a16_probe_export_check, generate_a16_probe_suite, validate_a16_probe_n40,
};
pub use probes_char::{
    ARCH_GAP_LOOPS, ARCH_GAP_NEW_GEOMETRIES, ARCH_LOOPS, ArchGap, CHAR_LOOPS, CHAR_MAX_BYTES,
    CHAR_MAX_DEVICE_US, CHAR_MAX_PROGRAMS, CHAR_SUITE, CharCase, CharFamily, CharManifestEntry,
    CharMode, CharProbe, CharSuiteManifest, KT_TILE_BYTES, OFFLOAD_CMAX_GEOMETRIES, OffloadVecOp,
    QKT_VARIANTS, ROW_MAX_LADDER, ROW_MAX_VARIANTS, ReplayGrid, SFU_ROWS_VARIANTS, TilePattern,
    check_exec_operands, generate_arch_dma_probe_suite, generate_arch_gap_probe_suite,
    generate_arch_mac_probe_suite, generate_arch_spm_probe_suite, generate_char_probe_suite,
    generate_offload_cmax_probe_suite, generate_offload_vec_probe_suite,
    generate_replay_grid_probe_suite, generate_w4b_probe_suite, generate_w4c_probe_suite,
    kt_key_rows, kt_program, n7_source_channel1, offload_cmax_input, qkt_operands, qkt_program,
    row_max_program, row_max_program_n, row_max_scores, sfu_rows_lanes, sfu_rows_operands,
    sfu_rows_program, split_rows, validate_char_probe,
};
pub use probes_g2::{G2ManifestEntry, G2Probe, G2SuiteManifest, generate_g2_probe_suite};
pub use probes_p2::{
    Phase2ManifestEntry, Phase2Probe, generate_phase2_wave1_probes, verify_global_cluster_contract,
    verify_probe_scoreboard,
};

use n40c_calib::CalibrationStats;
use n40c_container::*;
use n40c_ir::{FusedAct, Graph, Op, Unary, ValueId};
use n40c_quant::{
    DepthwiseLayout, QuantConfig, WeightQuantMethod, align_up, apply_smoothquant_to_weights,
    build_activation_lut_i8, compute_smoothquant_scales, encode_post_mac_params,
    pack_weights_npu40_int4, pack_weights_npu40_int4_with_interleave, pack_weights_npu40_int8,
    quantize_gptq, quantize_per_channel_minmax, quantize_per_channel_mse,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum TargetError {
    #[error("DDR memory budget exceeded: needed {needed} bytes, limit {limit} bytes")]
    DdrOverflow { needed: u64, limit: u64 },

    #[error("{0}")]
    UnsupportedProfile(String),

    #[error("graph has no inputs or outputs")]
    EmptyBoundary,

    #[error("lowering failed at node {node:?}: {message}")]
    Lowering { node: String, message: String },
}

pub type Result<T> = std::result::Result<T, TargetError>;

/// Check every 512-byte O8 post-MAC tile a graph node emits against the hardware base and lane
/// shift limits ([`n40c_quant::check_o8_param_tile`]).
fn check_o8_param_tiles(node: &str, params: &[u8]) -> Result<()> {
    for (t, tile) in params.chunks(512).enumerate() {
        n40c_quant::check_o8_param_tile(tile).map_err(|m| TargetError::Lowering {
            node: node.to_string(),
            message: format!("O8 tile {t}: {m}"),
        })?;
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CoreMode {
    Single,
    Multi,
    Global4,
    Global8,
    /// Emit all 4 core modes (Single + Multi + Global4 + Global8) in one file.
    All,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompileTargetOptions {
    pub target: TargetProfile,
    pub core_mode: CoreMode,
    pub n40_version: u16,
    pub max_ddr_bytes: u64,
}

impl Default for CompileTargetOptions {
    fn default() -> Self {
        Self {
            target: TargetProfile::Npu40Rb,
            core_mode: CoreMode::Single,
            n40_version: 7,
            max_ddr_bytes: 16u64 << 30, // 16 GiB default PCIe NPU card DDR budget
        }
    }
}

impl CompileTargetOptions {
    pub fn checked(self) -> Result<Self> {
        if self.target == TargetProfile::Npu40uRbUsb {
            if !matches!(self.core_mode, CoreMode::Single | CoreMode::All) {
                return Err(TargetError::UnsupportedProfile(
                    "USB NPU stick USB requires Single mode".into(),
                ));
            }
            if self.n40_version != 7 {
                return Err(TargetError::UnsupportedProfile(
                    "USB NPU stick USB emission requires N40v7".into(),
                ));
            }
            return Ok(Self {
                core_mode: CoreMode::Single,
                ..self
            });
        }
        Ok(self)
    }
}

/// Hardware target specification trait.
pub trait Target {
    fn name(&self) -> &'static str;
    fn arch_id(&self) -> u32;
    fn num_clusters(&self) -> usize;
    fn cores_per_cluster(&self) -> usize;
    fn mac_tile_oc(&self) -> usize;
    fn mac_tile_ic(&self) -> usize;
    fn ddr_base(&self) -> u64;
    fn local_sram_bytes(&self) -> usize;
    fn l2_sram_bytes(&self) -> usize;

    fn compile(
        &self,
        graph: &Graph,
        calib: &CalibrationStats,
        qcfg: &QuantConfig,
        opts: &CompileTargetOptions,
    ) -> Result<N40File>;
}

/// PCIe NPU card (`npu40-rb`) NPU target: 2 clusters x 5 cores (4 local + 1 global).
#[derive(Debug, Clone, Copy, Default)]
pub struct Npu40pciecard;

struct DdrArena {
    base: u64,
    cursor: u64,
    limit: u64,
    regions: Vec<RlcRegion>,
}

impl DdrArena {
    fn new(base: u64, limit: u64) -> Self {
        Self {
            base,
            cursor: 0,
            limit,
            regions: Vec::new(),
        }
    }

    fn alloc(&mut self, size: usize, align: usize, kind: u32) -> Result<u64> {
        let a = align.max(64) as u64;
        let off = self.cursor.div_ceil(a) * a;
        let sz = (size.max(64) as u64).div_ceil(64) * 64;
        if off + sz > self.limit {
            return Err(TargetError::DdrOverflow {
                needed: off + sz,
                limit: self.limit,
            });
        }
        self.cursor = off + sz;
        let addr = self.base + off;
        self.regions.push(RlcRegion {
            npu_addr: addr,
            size: sz,
            kind,
        });
        Ok(addr)
    }
}

fn shape_to_hwc(shape: &[usize]) -> ([u32; 3], [u32; 3]) {
    match shape.len() {
        4 => {
            // NCHW -> NHWC (fold N > 1 into H so H*W*C == numel)
            let h = (shape[0] * shape[2]) as u32;
            let w = shape[3] as u32;
            let c = shape[1] as u32;
            let w_pad = align_up(w as usize, 64) as u32;
            ([h, w, c], [h, w_pad, c])
        }
        3 => {
            let h = shape[0] as u32;
            let w = shape[1] as u32;
            let c = shape[2] as u32;
            let c_pad = align_up(c as usize, 64) as u32;
            ([h, w, c], [h, w, c_pad])
        }
        2 => {
            let h = 1u32;
            let w = shape[0] as u32;
            let c = shape[1] as u32;
            let c_pad = align_up(c as usize, 64) as u32;
            ([h, w, c], [h, w, c_pad])
        }
        1 => {
            let c = shape[0] as u32;
            let c_pad = align_up(c as usize, 64) as u32;
            ([1, 1, c], [1, 1, c_pad])
        }
        n if n > 4 => {
            let h = shape[..n - 2].iter().product::<usize>() as u32;
            let w = shape[n - 2] as u32;
            let c = shape[n - 1] as u32;
            let c_pad = align_up(c as usize, 64) as u32;
            ([h, w, c], [h, w, c_pad])
        }
        _ => ([1, 1, 1], [1, 1, 64]),
    }
}

fn core_configs_for_mode(mode: CoreMode) -> Vec<CoreConfig> {
    let single = || {
        vec![CoreConfig {
            core_id: 1,
            cluster_id: 1,
            mode_mask: 0x20,
        }]
    };
    let multi = || {
        vec![
            CoreConfig {
                core_id: -2,
                cluster_id: 1,
                mode_mask: 0x01,
            },
            CoreConfig {
                core_id: 1,
                cluster_id: 1,
                mode_mask: 0x21,
            },
            CoreConfig {
                core_id: 2,
                cluster_id: 1,
                mode_mask: 0x41,
            },
            CoreConfig {
                core_id: 3,
                cluster_id: 1,
                mode_mask: 0x81,
            },
            CoreConfig {
                core_id: 4,
                cluster_id: 1,
                mode_mask: 0x101,
            },
        ]
    };
    let global4 = || {
        vec![
            CoreConfig {
                core_id: 1,
                cluster_id: 1,
                mode_mask: 0x23,
            },
            CoreConfig {
                core_id: 2,
                cluster_id: 1,
                mode_mask: 0x43,
            },
            CoreConfig {
                core_id: 3,
                cluster_id: 1,
                mode_mask: 0x83,
            },
            CoreConfig {
                core_id: 4,
                cluster_id: 1,
                mode_mask: 0x103,
            },
            CoreConfig {
                core_id: -2,
                cluster_id: 1,
                mode_mask: 0x03,
            },
        ]
    };
    let global8 = || {
        vec![
            CoreConfig {
                core_id: 1,
                cluster_id: 1,
                mode_mask: 0x24,
            },
            CoreConfig {
                core_id: 2,
                cluster_id: 1,
                mode_mask: 0x44,
            },
            CoreConfig {
                core_id: 3,
                cluster_id: 1,
                mode_mask: 0x84,
            },
            CoreConfig {
                core_id: 4,
                cluster_id: 1,
                mode_mask: 0x104,
            },
            CoreConfig {
                core_id: -2,
                cluster_id: 1,
                mode_mask: 0x04,
            },
            CoreConfig {
                core_id: 1,
                cluster_id: 2,
                mode_mask: 0x24,
            },
            CoreConfig {
                core_id: 2,
                cluster_id: 2,
                mode_mask: 0x44,
            },
            CoreConfig {
                core_id: 3,
                cluster_id: 2,
                mode_mask: 0x84,
            },
            CoreConfig {
                core_id: 4,
                cluster_id: 2,
                mode_mask: 0x104,
            },
            CoreConfig {
                core_id: -2,
                cluster_id: 2,
                mode_mask: 0x04,
            },
        ]
    };
    match mode {
        CoreMode::Single => single(),
        CoreMode::Multi => multi(),
        CoreMode::Global4 => global4(),
        CoreMode::Global8 => global8(),
        CoreMode::All => {
            let mut v = single();
            v.extend(multi());
            v.extend(global4());
            v.extend(global8());
            v
        }
    }
}

fn loc_for(core: CoreConfig, npu_addr: u64) -> TargetLoc {
    TargetLoc {
        core_id: core.core_id,
        cluster_id: core.cluster_id,
        mode_mask: core.mode_mask,
        mem_flags: 0x3f,
        reserved: 0,
        npu_addr,
    }
}

impl Target for Npu40pciecard {
    fn name(&self) -> &'static str {
        "npu40-rb"
    }
    fn arch_id(&self) -> u32 {
        TARGET_ARCH_NPU40_RB
    }
    fn num_clusters(&self) -> usize {
        2
    }
    fn cores_per_cluster(&self) -> usize {
        5
    }
    fn mac_tile_oc(&self) -> usize {
        64
    }
    fn mac_tile_ic(&self) -> usize {
        64
    }
    fn ddr_base(&self) -> u64 {
        NPU40_DRAM_BASE_ADDR
    }
    fn local_sram_bytes(&self) -> usize {
        2 * 1024 * 1024
    }
    fn l2_sram_bytes(&self) -> usize {
        16 * 1024 * 1024
    }

    fn compile(
        &self,
        graph: &Graph,
        calib: &CalibrationStats,
        qcfg: &QuantConfig,
        opts: &CompileTargetOptions,
    ) -> Result<N40File> {
        if opts.target != TargetProfile::Npu40Rb {
            return Err(TargetError::UnsupportedProfile(
                "PCIe NPU card lowering requires the npu40-rb profile".into(),
            ));
        }
        Self::compile_reference(graph, calib, qcfg, opts)
    }
}

impl Npu40pciecard {
    /// Compile for the portable evaluator using the canonical packing and plan format.
    pub fn compile_reference(
        graph: &Graph,
        calib: &CalibrationStats,
        qcfg: &QuantConfig,
        opts: &CompileTargetOptions,
    ) -> Result<N40File> {
        let opts = opts.checked()?;
        let &inp_vid = graph.inputs.first().ok_or(TargetError::EmptyBoundary)?;
        let &out_vid = graph.outputs.first().ok_or(TargetError::EmptyBoundary)?;

        let cores = core_configs_for_mode(opts.core_mode);
        let mut arena = DdrArena::new(NPU40_DRAM_BASE_ADDR, opts.max_ddr_bytes.min(1 << 32));
        let inp_info = graph.value(inp_vid);
        let out_info = graph.value(out_vid);
        let scale_of = |vid: ValueId| -> f32 {
            calib
                .value_scales
                .get(&vid)
                .copied()
                .unwrap_or(1.0 / 127.0)
                .max(1e-6)
        };
        let inputs = graph
            .inputs
            .iter()
            .map(|&v| layout::boundary(graph.value(v), true, scale_of(v), &cores, &mut arena))
            .collect::<Result<Vec<_>>>()?;
        let mut outputs = graph
            .outputs
            .iter()
            .map(|&v| layout::boundary(graph.value(v), false, scale_of(v), &cores, &mut arena))
            .collect::<Result<Vec<_>>>()?;
        let addresses = layout::allocate(graph, &inputs, &outputs, &mut arena)?;
        let input_names: Vec<_> = inputs.iter().map(|t| t.name.clone()).collect();
        let output_names: Vec<_> = outputs.iter().map(|t| t.name.clone()).collect();

        // Quantize weights, pack 0xFF4C blobs, build 0xFF44 post-MAC params and 0xFF48 LUTs
        let mut blobs: Vec<BinBlob> = Vec::new();
        let mut params_buf: Vec<u8> = Vec::new();
        let mut lut_buf: Vec<u8> = Vec::new();
        let mut sim_ops: Vec<SimOp> = Vec::new();

        let quantize_matrix = |node_idx: usize, w: &[f32], oc: usize, k: usize, in_vid: ValueId| {
            let mut smooth_used: Option<Vec<f32>> = None;
            let qw = match qcfg.weight_method {
                WeightQuantMethod::MinMax => quantize_per_channel_minmax(w, oc, k, qcfg.bits),
                WeightQuantMethod::MseClip => quantize_per_channel_mse(w, oc, k, qcfg.bits),
                WeightQuantMethod::SmoothQuant { alpha } => {
                    if let Some(am) = calib.value_ch_absmax.get(&in_vid)
                        && am.len() == k
                    {
                        let s = compute_smoothquant_scales(am, w, oc, k, alpha);
                        let w_rot = apply_smoothquant_to_weights(w, oc, k, &s);
                        smooth_used = Some(s);
                        quantize_per_channel_mse(&w_rot, oc, k, qcfg.bits)
                    } else {
                        quantize_per_channel_mse(w, oc, k, qcfg.bits)
                    }
                }
                WeightQuantMethod::Gptq {
                    damp_percent,
                    actorder,
                    block_size,
                } => {
                    if let Some(h) = calib.linear_hessians.get(&node_idx) {
                        quantize_gptq(w, oc, k, h, qcfg.bits, damp_percent, actorder, block_size)
                    } else {
                        quantize_per_channel_mse(w, oc, k, qcfg.bits)
                    }
                }
            };
            (qw, smooth_used)
        };

        for (node_idx, node) in graph.nodes.iter().enumerate() {
            let in_vid = node.inputs.first().copied().unwrap_or(inp_vid);
            let in_scale = scale_of(in_vid);
            let out_scale = scale_of(node.output);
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
                    let k = ic_g * kh * kw;
                    let qw = match qcfg.weight_method {
                        WeightQuantMethod::MinMax => {
                            quantize_per_channel_minmax(&weight.data, oc, k, qcfg.bits)
                        }
                        _ => quantize_per_channel_mse(&weight.data, oc, k, qcfg.bits),
                    };
                    // Bias correction (optional): adjust bias for mean quantization error
                    let mut b_vec = bias.clone().unwrap_or_else(|| vec![0.0; oc]);
                    if qcfg.bias_correction
                        && let Some(in_means) = calib.value_means.get(&in_vid)
                        && in_means.len() == ic_g * groups
                    {
                        for c in 0..oc {
                            let g = c / (oc / (*groups).max(1));
                            let mut err = 0.0f64;
                            for ci in 0..ic_g {
                                let m = f64::from(in_means[g * ic_g + ci]);
                                for hw in 0..(kh * kw) {
                                    let idx = (c * ic_g + ci) * (kh * kw) + hw;
                                    let w_fp = f64::from(weight.data[idx]);
                                    let w_dq = f64::from(qw.qdata[idx]) * f64::from(qw.scales[c]);
                                    err += (w_fp - w_dq) * m;
                                }
                            }
                            b_vec[c] += err as f32;
                        }
                    }

                    // The raw detection heads leave the graph here. No following
                    // MAC or LUT needs a common input scale on these tensors.
                    let (p_bytes, base_shift) = if *act == FusedAct::None
                        && oc > 1
                        && graph.outputs.len() > 1
                        && let Some(i) = graph.outputs.iter().position(|&id| id == node.output)
                        && !graph.nodes.iter().any(|n| n.inputs.contains(&node.output))
                        && let Some(maxima) = calib.value_ch_absmax.get(&node.output)
                        && maxima.len() == oc
                    {
                        let desc = &mut outputs[i];
                        desc.tensor_flags |= 1;
                        desc.scales = maxima.iter().map(|&m| (m / 127.).max(1e-6)).collect();
                        // npu40-rb folds the extra 64-channel tiles into the
                        // physical width. The byte strides and gather stay fixed.
                        let [h, w, c] = desc.padded_shape;
                        desc.padded_shape = [h, w * (c / 64), 64];
                        desc.orig_shape = desc.padded_shape;
                        desc.recompute_checksums();
                        n40c_quant::encode_mac_scales(
                            &b_vec,
                            in_scale,
                            &qw.scales,
                            &desc.scales,
                            1.0,
                        )
                    } else {
                        encode_post_mac_params(&b_vec, in_scale, &qw.scales, out_scale, 1.0)
                    };
                    check_o8_param_tiles(&node.name, &p_bytes)?;
                    let (w_blob_idx, param_off) = if qcfg.bits == 8
                        && ic_g == 1
                        && *groups == oc
                        && let Some(layout) = DepthwiseLayout::new(kh, kw, *act)
                    {
                        let off = lut_buf.len();
                        layout.append(&mut lut_buf, &qw.qdata, &p_bytes);
                        (None, off)
                    } else {
                        let packed = if qcfg.bits == 4 {
                            pack_weights_npu40_int4(&qw.qdata, oc, ic_g, kh, kw)
                        } else {
                            pack_weights_npu40_int8(&qw.qdata, oc, ic_g, kh, kw, false)
                        };
                        let w_addr = arena.alloc(align_up(packed.len(), 4096), 4096, 5)?;
                        let w_blob_idx = blobs.len();
                        blobs.push(BinBlob::new(
                            BlobKind::Weights,
                            layout::shared(&cores, w_addr),
                            packed,
                        ));
                        let off = params_buf.len();
                        params_buf.extend_from_slice(&p_bytes);
                        (Some(w_blob_idx), off)
                    };

                    let lut_off =
                        if matches!(act, FusedAct::Clip { .. } | FusedAct::Gelu | FusedAct::Silu) {
                            let o = lut_buf.len();
                            let lut = build_activation_lut_i8(*act, out_scale, out_scale);
                            lut_buf.extend_from_slice(&lut);
                            Some(o)
                        } else {
                            None
                        };

                    SimOpKind::Conv2d {
                        weight_blob_idx: w_blob_idx,
                        param_byte_offset: param_off,
                        base_shift,
                        lut_byte_offset: lut_off,
                        oc,
                        ic: ic_g,
                        kh,
                        kw,
                        strides: *strides,
                        pads: *pads,
                        dilations: *dilations,
                        groups: *groups,
                        bits: qcfg.bits,
                        act: *act,
                        w_scales: qw.scales,
                    }
                }
                Op::Linear { weight, bias, act } => {
                    let (oc, ic) = (weight.dims[0], weight.dims[1]);
                    let (qw, smooth_scales) =
                        quantize_matrix(node_idx, &weight.data, oc, ic, in_vid);
                    let bank_interleaved = ic >= 128;
                    let packed = if qcfg.bits == 4 {
                        pack_weights_npu40_int4_with_interleave(
                            &qw.qdata,
                            oc,
                            ic,
                            1,
                            1,
                            bank_interleaved,
                        )
                    } else {
                        pack_weights_npu40_int8(&qw.qdata, oc, ic, 1, 1, bank_interleaved)
                    };
                    let w_addr = arena.alloc(align_up(packed.len(), 4096), 4096, 5)?;
                    let w_blob_idx = blobs.len();
                    blobs.push(BinBlob::new(
                        BlobKind::Weights,
                        layout::shared(&cores, w_addr),
                        packed,
                    ));

                    let mut b_vec = bias.clone().unwrap_or_else(|| vec![0.0; oc]);
                    if qcfg.bias_correction
                        && smooth_scales.is_none()
                        && let Some(in_means) = calib.value_means.get(&in_vid)
                        && in_means.len() == ic
                    {
                        for c in 0..oc {
                            let mut err = 0.0f64;
                            for (j, &m) in in_means.iter().enumerate().take(ic) {
                                let idx = c * ic + j;
                                let w_fp = f64::from(weight.data[idx]);
                                let w_dq = f64::from(qw.qdata[idx]) * f64::from(qw.scales[c]);
                                err += (w_fp - w_dq) * f64::from(m);
                            }
                            b_vec[c] += err as f32;
                        }
                    }

                    let param_off = params_buf.len();
                    let (p_bytes, base_shift) =
                        encode_post_mac_params(&b_vec, in_scale, &qw.scales, out_scale, 1.0);
                    check_o8_param_tiles(&node.name, &p_bytes)?;
                    params_buf.extend_from_slice(&p_bytes);

                    let lut_off =
                        if matches!(act, FusedAct::Clip { .. } | FusedAct::Gelu | FusedAct::Silu) {
                            let o = lut_buf.len();
                            let lut = build_activation_lut_i8(*act, out_scale, out_scale);
                            lut_buf.extend_from_slice(&lut);
                            Some(o)
                        } else {
                            None
                        };

                    SimOpKind::Linear {
                        weight_blob_idx: w_blob_idx,
                        param_byte_offset: param_off,
                        base_shift,
                        lut_byte_offset: lut_off,
                        oc,
                        ic,
                        bits: qcfg.bits,
                        bank_interleaved,
                        act: *act,
                        w_scales: qw.scales,
                        smooth_scales,
                    }
                }
                Op::SwiGlu {
                    w_gate,
                    w_up,
                    w_down,
                } => {
                    let (ff, d) = (w_gate.dims[0], w_gate.dims[1]);
                    let mut pack_sub = |wt: &n40c_ir::WeightTensor| -> Result<(usize, Vec<f32>)> {
                        let (oc, ic) = (wt.dims[0], wt.dims[1]);
                        let qw = quantize_per_channel_mse(&wt.data, oc, ic, qcfg.bits);
                        let packed = if qcfg.bits == 4 {
                            pack_weights_npu40_int4(&qw.qdata, oc, ic, 1, 1)
                        } else {
                            pack_weights_npu40_int8(&qw.qdata, oc, ic, 1, 1, false)
                        };
                        let addr = arena.alloc(align_up(packed.len(), 4096), 4096, 5)?;
                        let idx = blobs.len();
                        blobs.push(BinBlob::new(
                            BlobKind::Weights,
                            layout::shared(&cores, addr),
                            packed,
                        ));
                        Ok((idx, qw.scales))
                    };
                    let (gate_blob_idx, gate_scales) = pack_sub(w_gate)?;
                    let (up_blob_idx, up_scales) = pack_sub(w_up)?;
                    let (down_blob_idx, down_scales) = pack_sub(w_down)?;
                    // Add a SiLU LUT entry
                    let silu_lut = build_activation_lut_i8(FusedAct::Silu, in_scale, out_scale);
                    lut_buf.extend_from_slice(&silu_lut);
                    SimOpKind::SwiGlu {
                        gate_blob_idx,
                        up_blob_idx,
                        down_blob_idx,
                        gate_scales,
                        up_scales,
                        down_scales,
                        d,
                        ff,
                        bits: qcfg.bits,
                    }
                }
                Op::RmsNorm { gamma, eps } => SimOpKind::RmsNorm {
                    gamma: gamma.clone(),
                    eps: *eps,
                },
                Op::LayerNorm { gamma, beta, eps } => SimOpKind::LayerNorm {
                    gamma: gamma.clone(),
                    beta: beta.clone(),
                    eps: *eps,
                },
                Op::RoPE { head_dim, theta } => SimOpKind::RoPE {
                    head_dim: *head_dim,
                    theta: *theta,
                },
                Op::GqaAttention { scale, .. } => SimOpKind::GqaAttention { scale: *scale },
                Op::MaxPool2d {
                    kernel,
                    strides,
                    pads,
                } => SimOpKind::MaxPool2d {
                    kernel: *kernel,
                    strides: *strides,
                    pads: *pads,
                },
                Op::AvgPool2d {
                    kernel,
                    strides,
                    pads,
                } => SimOpKind::AvgPool2d {
                    kernel: *kernel,
                    strides: *strides,
                    pads: *pads,
                },
                Op::GlobalAvgPool => SimOpKind::GlobalAvgPool,
                Op::Spatial(op) => SimOpKind::Spatial(op.clone()),
                Op::Relu => SimOpKind::Relu,
                Op::Clip { min, max } => SimOpKind::Clip {
                    min: *min,
                    max: *max,
                },
                Op::Gelu => SimOpKind::Gelu,
                Op::Silu => {
                    let byte_offset = lut_buf.len();
                    lut_buf.extend(build_activation_lut_i8(FusedAct::Silu, in_scale, out_scale));
                    SimOpKind::Lut { byte_offset }
                }
                // INT8 codes are not exact integers, so these would be off by one.
                Op::Unary(Unary::Trunc | Unary::NonZero | Unary::Wrap { .. }) => {
                    return Err(TargetError::Lowering {
                        node: node.name.clone(),
                        message: "casts to integer types or BOOL and integer division are \
                                  unsupported here; use compile-onnx-pack"
                            .into(),
                    });
                }
                Op::Unary(f) => SimOpKind::Unary(*f),
                Op::Elu { alpha } => SimOpKind::Elu { alpha: *alpha },
                Op::Tanh => SimOpKind::Tanh,
                Op::Sigmoid => {
                    let byte_offset = lut_buf.len();
                    lut_buf.extend((0..=255u8).map(|v| {
                        let x = f32::from(v as i8) * in_scale;
                        (1.0 / (1.0 + (-x).p_exp()) / out_scale)
                            .round()
                            .clamp(0., 127.) as u8
                    }));
                    SimOpKind::Lut { byte_offset }
                }
                Op::Softmax { axis } => {
                    if *axis == -1 {
                        SimOpKind::Softmax
                    } else {
                        SimOpKind::SoftmaxAxis { axis: *axis }
                    }
                }
                Op::Pad { pads, value, mode } => SimOpKind::Pad {
                    pads: pads.clone(),
                    value: *value,
                    mode: *mode,
                },
                Op::Add => SimOpKind::Add,
                Op::Sub => SimOpKind::Sub,
                Op::Mul => SimOpKind::Mul,
                Op::Div => SimOpKind::Div,
                Op::Pow => SimOpKind::Pow,
                Op::Sqrt => SimOpKind::Sqrt,
                Op::ReduceMean { axes, keepdims } => SimOpKind::ReduceMean {
                    axes: axes.clone(),
                    keepdims: *keepdims,
                },
                Op::ReduceSum { axes, keepdims } => SimOpKind::ReduceSum {
                    axes: axes.clone(),
                    keepdims: *keepdims,
                },
                Op::ReduceMax { axes, keepdims } => SimOpKind::ReduceMax {
                    axes: axes.clone(),
                    keepdims: *keepdims,
                },
                Op::ReduceL2 { axes, keepdims } => SimOpKind::ReduceL2 {
                    axes: axes.clone(),
                    keepdims: *keepdims,
                },
                Op::Squeeze { .. } => SimOpKind::Squeeze,
                Op::Unsqueeze { .. } => SimOpKind::Unsqueeze,
                Op::Expand { .. } => SimOpKind::Expand,
                Op::Gather { axis } => SimOpKind::Gather { axis: *axis },
                Op::GatherNd { batch_dims } => SimOpKind::GatherNd {
                    batch_dims: *batch_dims,
                },
                Op::Where => SimOpKind::Where,
                Op::Tile { repeats } => SimOpKind::Tile {
                    repeats: repeats.clone(),
                },
                Op::MatMul => SimOpKind::MatMul,
                Op::Flatten { axis } => SimOpKind::Flatten { axis: *axis },
                Op::Reshape { .. } => SimOpKind::Reshape,
                Op::Transpose { perm } => SimOpKind::Transpose { perm: perm.clone() },
                Op::Constant(wt) => SimOpKind::Constant {
                    shape: wt.dims.clone(),
                    data: wt
                        .data
                        .iter()
                        .map(|&v| {
                            if v == f32::NEG_INFINITY {
                                -1e30
                            } else if v == f32::INFINITY {
                                1e30
                            } else {
                                v
                            }
                        })
                        .collect(),
                },
                Op::Identity => SimOpKind::Identity,
                other => {
                    return Err(TargetError::Lowering {
                        node: node.name.clone(),
                        message: format!("unlowered op {:?}", other.name()),
                    });
                }
            };

            sim_ops.push(SimOp {
                name: node.name.clone(),
                inputs: node.inputs.iter().map(|v| v.0).collect(),
                output: node.output.0,
                out_shape,
                in_scale,
                out_scale,
                kind,
            });
        }

        // Emit 0xFF44 post-MAC parameters blob if non-empty
        let params_blob_idx = if !params_buf.is_empty() {
            let p_len = params_buf.len();
            let p_addr = arena.alloc(align_up(p_len, 4096), 4096, 6)?;
            let idx = blobs.len();
            blobs.push(BinBlob::new(
                BlobKind::Params,
                layout::shared(&cores, p_addr),
                params_buf,
            ));
            Some(idx)
        } else {
            None
        };

        // Emit 0xFF48 depthwise records and activation tables.
        let lut_blob_idx = if !lut_buf.is_empty() {
            let l_addr = arena.alloc(align_up(lut_buf.len(), 4096), 4096, 6)?;
            let idx = blobs.len();
            blobs.push(BinBlob::new(
                BlobKind::Lut,
                layout::shared(&cores, l_addr),
                lut_buf,
            ));
            Some(idx)
        } else {
            None
        };

        let multi_in = graph.inputs.len() > 1;
        let sim_plan = SimPlan {
            paired_shifts: true,
            in_act_bits: 8,
            out_act_bits: 8,
            input_vid: inp_vid.0,
            input_vids: if multi_in {
                graph.inputs.iter().map(|v| v.0).collect()
            } else {
                Vec::new()
            },
            output_vid: out_vid.0,
            output_vids: graph.outputs.iter().map(|v| v.0).collect(),
            addresses,
            input_shape: inp_info.ty.shape.clone(),
            input_shapes: if multi_in {
                graph
                    .inputs
                    .iter()
                    .map(|&v| graph.value(v).ty.shape.clone())
                    .collect()
            } else {
                Vec::new()
            },
            output_shape: out_info.ty.shape.clone(),
            input_scale: scale_of(inp_vid),
            input_scales: if multi_in {
                graph.inputs.iter().map(|&v| scale_of(v)).collect()
            } else {
                Vec::new()
            },
            output_scale: scale_of(out_vid),
            params_blob_idx,
            lut_blob_idx,
            ops: sim_ops,
        };

        let mut shape_map = serde_json::Map::new();
        for v in &graph.values {
            shape_map.insert(v.name.clone(), serde_json::json!(v.ty.shape));
        }

        let mma_json = serde_json::json!({
            "info": {
                "infTypeMap": { "sg1": "Deeplearning" },
                "layerOrder": ["sg1"],
                "modelInputList": input_names,
                "modelOutputList": output_names,
                "opset": graph.opset,
                "recurrentStates": {},
                "source": "onnx",
                "srcShapeMap": shape_map,
            },
            "provenance": {
                "compiler": "npu40-open-compiler/n40c",
                "version": "0.1.0",
                "targetDevice": opts.target.name(),
                "bits": qcfg.bits,
                "activationCalibration":qcfg.act_method,
                "programStatus":"host-reference-only",
            },
            "sg1": {
                "bundleIndex": 0,
                "inputList": input_names,
                "isUnsupported": true,
                "layerName": "sg1",
                "layerType": "DeepLearning",
                "outputList": output_names,
                "removeActList": [],
            },
            "n40c_sim": sim_plan,
        });

        // The file holds weights, tables and the typed plan, but no programs: it runs in the host
        // simulator only, as `programStatus` says.
        let tail = if opts.n40_version >= 8 {
            TailSection::V8InbIvg {
                inb: Vec::new(),
                ivg: Vec::new(),
            }
        } else {
            TailSection::V7Rlc(Vec::new())
        };

        let mut file = N40File {
            header: N40Header {
                reserved0: 0,
                format_version: opts.n40_version,
                target_arch: opts.target.wire_id(),
                compiler_patch: 0,
                compiler_minor: 1,
                compiler_major: 0,
                flags: 0,
                file_checksum: 0,
                components: vec![
                    ComponentRev {
                        name: "npu40-open-compiler".to_string(),
                        git_rev: *b"00000001",
                    },
                    ComponentRev {
                        name: "n40c-container".to_string(),
                        git_rev: *b"00000001",
                    },
                ],
            },
            mma: vec![MmaEntry::from_json(0x1fe0, &mma_json)],
            gcx: if opts.n40_version >= 8 {
                Some([0u8; 20])
            } else {
                None
            },
            bundles: vec![Bundle {
                mta: [0, 0],
                cores,
                inputs,
                outputs,
                sql: vec![],
                blobs,
                rmi: vec![
                    RmiEntry {
                        id: 16,
                        index: 0,
                        scale: 1.0,
                        zero_point: 0,
                    },
                    RmiEntry {
                        id: 17,
                        index: 1,
                        scale: 1.0,
                        zero_point: 0,
                    },
                ],
                cad: vec![],
                tail,
            }],
        };
        file.recompute_checksums();
        Ok(file)
    }
}
