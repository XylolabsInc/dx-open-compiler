// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Gemma 4 multimodal encoder compiler (`n40c compile-gemma4-mm`) emitting modular PCIe NPU card
//! W8xA8 `.n40pack` sidecar bundles for all three Gemma 4 variants:
//! - `gemma4_vision` (`E2B`, `E4B`): 16-layer SigLIP-style ViT (`H=768`, `I=3072`, 12 heads,
//!   axial 2D RoPE, `Gemma4ClippableLinear`, 3x3 spatial pooler, `embed_vision` projection).
//! - `gemma4_audio` (`E2B`, `E4B`): 12-layer Conformer (`H=1024`, `FFW=4096`, 8 heads,
//!   2x stride-2 subsampling Conv2d, chunked relative attention, causal depthwise Conv1d `k=5`,
//!   `output_proj`, `embed_audio` projection).
//! - `gemma4_unified_mm` (`12B`): encoder-free `Gemma4UnifiedVisionEmbedder` (`patch_dense
//!   [3840, 6912]` + `embed_vision [3840, 3840]`) and unified audio embedder (`embed_audio
//!   [3840, 640]`).

use n40c_quant::PortableMath;
use std::path::Path;

use n40c_container::N40File;
use n40c_ext::{
    ArchComponentRef, ArchFamily, HostTensorDtype, LayerQuantMeta, N40PackBuilder, QuantMethodTag,
    QuantScheme, TensorLayout, XyloArch, XyloDynParams, XyloExt, XyloHybridGraph, XyloIoHints,
    XyloQuant,
};
use n40c_quant::quantize_per_channel_mse;
use n40c_sim::validate_container;
use n40c_target::{Npu40GemmIsaKnobs, Npu40GemmSpec, CoreMode, compile_npu40_gemm};
use serde::{Deserialize, Serialize};

use crate::gemma4::{
    Gemma4SafetensorsDir, Gemma4WeightSource, compute_shard_count, geglu_f32,
    gemma4_v_norm_heads_inplace, quantize_row_q8_groups,
};
use crate::llm::{
    compute_per_channel_out_scales, cosine_f32, f32_slice_to_le_bytes, fwht_blocks_inplace,
    fwht_vecs, matmul_batch_f32, partition_oc_shards, rms_norm_f32, rms_norm_heads_inplace,
};
use crate::sim::CachedNpu40Linear;
use crate::{EmitError, Result};

/// Multimodal sidecar modality to compile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Gemma4MmKind {
    Gemma4Vision,
    Gemma4Audio,
    Gemma4UnifiedMm,
}

/// Compilation options for Gemma 4 multimodal sidecar bundles.
#[derive(Debug, Clone)]
pub struct CompileGemma4MmOptions {
    pub oc_shards: usize,
    pub hadamard_max_block: usize,
    pub core_mode: CoreMode,
    /// When `> 1`, emit N40v8 dual-variant (`decode_m1` + `prefill_m{M}`) subgraphs and mark the
    /// bundle with `batched_gemm_v1` so multi-patch vision / multi-frame audio runs in batched
    /// NPU dispatches instead of one dispatch per patch/frame.
    pub prefill_batch: usize,
}

impl Default for CompileGemma4MmOptions {
    fn default() -> Self {
        Self {
            oc_shards: 4,
            hadamard_max_block: 0,
            core_mode: CoreMode::Single,
            prefill_batch: 0,
        }
    }
}

/// Summary returned after compiling a Gemma 4 multimodal sidecar bundle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileGemma4MmSummary {
    pub kind: Gemma4MmKind,
    pub bundle_bytes: usize,
    pub subgraphs: usize,
    pub host_tensors: usize,
    pub npu_weight_bytes: u64,
    pub sim_vs_fp32_cosine: f64,
}

/// Normalized vision encoder configuration (`E2B` / `E4B` `gemma4_vision`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gemma4VisionConfig {
    pub mm_kind: Gemma4MmKind,
    pub model_name: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub pooling_kernel_size: usize,
    pub position_embedding_size: usize,
    pub default_output_length: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub use_clipped_linears: bool,
    pub standardize: bool,
    pub text_hidden_size: usize,
    pub image_token_id: u32,
    pub boi_token_id: u32,
    pub eoi_token_id: u32,
}

impl Gemma4VisionConfig {
    pub fn from_hf_config_json(path: &Path, fallback_name: &str) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| EmitError::Other(format!("reading {}: {e}", path.display())))?;
        let root: serde_json::Value = serde_json::from_str(&raw)
            .map_err(|e| EmitError::Other(format!("parsing {}: {e}", path.display())))?;
        let vc = root
            .get("vision_config")
            .ok_or_else(|| EmitError::Other("missing vision_config in config.json".into()))?;
        let tc = root.get("text_config").unwrap_or(&root);
        let mt = vc
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or("gemma4_vision");
        if mt != "gemma4_vision" {
            return Err(EmitError::Other(format!(
                "expected vision_config.model_type == 'gemma4_vision', got '{mt}'"
            )));
        }
        let u = |obj: &serde_json::Value, k: &str, d: usize| -> usize {
            obj.get(k)
                .and_then(|v| v.as_u64())
                .map(|x| x as usize)
                .unwrap_or(d)
        };
        let hidden_size = u(vc, "hidden_size", 768);
        let num_attention_heads = u(vc, "num_attention_heads", 12);
        let rope_theta = vc
            .get("rope_parameters")
            .and_then(|r| r.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .unwrap_or(100.0);
        Ok(Self {
            mm_kind: Gemma4MmKind::Gemma4Vision,
            model_name: fallback_name.to_string(),
            hidden_size,
            intermediate_size: u(vc, "intermediate_size", 3072),
            num_hidden_layers: u(vc, "num_hidden_layers", 16),
            num_attention_heads,
            num_key_value_heads: u(vc, "num_key_value_heads", num_attention_heads),
            head_dim: u(vc, "head_dim", hidden_size / num_attention_heads.max(1)),
            patch_size: u(vc, "patch_size", 16),
            pooling_kernel_size: u(vc, "pooling_kernel_size", 3),
            position_embedding_size: u(vc, "position_embedding_size", 10240),
            default_output_length: u(vc, "default_output_length", 280),
            rms_norm_eps: vc
                .get("rms_norm_eps")
                .and_then(|v| v.as_f64())
                .unwrap_or(1e-6) as f32,
            rope_theta,
            use_clipped_linears: vc
                .get("use_clipped_linears")
                .and_then(|v| v.as_bool())
                .unwrap_or(true),
            standardize: vc
                .get("standardize")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            text_hidden_size: u(tc, "hidden_size", 1536),
            image_token_id: u(&root, "image_token_id", 258880) as u32,
            boi_token_id: u(&root, "boi_token_id", 255999) as u32,
            eoi_token_id: u(&root, "eoi_token_id", 258882) as u32,
        })
    }
}

/// Normalized audio encoder configuration (`E2B` / `E4B` `gemma4_audio`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gemma4AudioConfig {
    pub mm_kind: Gemma4MmKind,
    pub model_name: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub conv_kernel_size: usize,
    pub subsampling_conv_channels: [usize; 2],
    pub output_proj_dims: usize,
    pub text_hidden_size: usize,
    pub attention_chunk_size: usize,
    pub attention_context_left: usize,
    pub attention_context_right: usize,
    pub attention_logit_cap: f32,
    pub attention_invalid_logits_value: f32,
    pub residual_weight: f32,
    pub gradient_clipping: f32,
    pub rms_norm_eps: f32,
    pub use_clipped_linears: bool,
    pub audio_token_id: u32,
    pub boa_token_id: u32,
    pub eoa_token_id: u32,
}

impl Gemma4AudioConfig {
    pub fn from_hf_config_json(path: &Path, fallback_name: &str) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| EmitError::Other(format!("reading {}: {e}", path.display())))?;
        let root: serde_json::Value = serde_json::from_str(&raw)
            .map_err(|e| EmitError::Other(format!("parsing {}: {e}", path.display())))?;
        let ac = root
            .get("audio_config")
            .ok_or_else(|| EmitError::Other("missing audio_config in config.json".into()))?;
        let tc = root.get("text_config").unwrap_or(&root);
        let mt = ac
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or("gemma4_audio");
        if mt != "gemma4_audio" {
            return Err(EmitError::Other(format!(
                "expected audio_config.model_type == 'gemma4_audio', got '{mt}'"
            )));
        }
        let u = |obj: &serde_json::Value, k: &str, d: usize| -> usize {
            obj.get(k)
                .and_then(|v| v.as_u64())
                .map(|x| x as usize)
                .unwrap_or(d)
        };
        let f = |obj: &serde_json::Value, k: &str, d: f64| -> f32 {
            obj.get(k).and_then(|v| v.as_f64()).unwrap_or(d) as f32
        };
        let hidden_size = u(ac, "hidden_size", 1024);
        let num_attention_heads = u(ac, "num_attention_heads", 8);
        let sub_ch = ac
            .get("subsampling_conv_channels")
            .and_then(|v| v.as_array())
            .filter(|a| a.len() == 2)
            .map(|a| {
                [
                    a[0].as_u64().unwrap_or(128) as usize,
                    a[1].as_u64().unwrap_or(32) as usize,
                ]
            })
            .unwrap_or([128, 32]);
        Ok(Self {
            mm_kind: Gemma4MmKind::Gemma4Audio,
            model_name: fallback_name.to_string(),
            hidden_size,
            num_hidden_layers: u(ac, "num_hidden_layers", 12),
            num_attention_heads,
            head_dim: hidden_size / num_attention_heads.max(1),
            conv_kernel_size: u(ac, "conv_kernel_size", 5),
            subsampling_conv_channels: sub_ch,
            output_proj_dims: u(ac, "output_proj_dims", 1536),
            text_hidden_size: u(tc, "hidden_size", 1536),
            attention_chunk_size: u(ac, "attention_chunk_size", 12),
            attention_context_left: u(ac, "attention_context_left", 13),
            attention_context_right: u(ac, "attention_context_right", 0),
            attention_logit_cap: f(ac, "attention_logit_cap", 50.0),
            attention_invalid_logits_value: f(ac, "attention_invalid_logits_value", -1e9),
            residual_weight: f(ac, "residual_weight", 0.5),
            gradient_clipping: f(ac, "gradient_clipping", 1e10),
            rms_norm_eps: f(ac, "rms_norm_eps", 1e-6),
            use_clipped_linears: ac
                .get("use_clipped_linears")
                .and_then(|v| v.as_bool())
                .unwrap_or(true),
            audio_token_id: u(&root, "audio_token_id", 258881) as u32,
            boa_token_id: u(&root, "boa_token_id", 256000) as u32,
            eoa_token_id: u(&root, "eoa_token_id", 258883) as u32,
        })
    }

    pub fn context_size(&self) -> usize {
        self.attention_chunk_size
            + self.attention_context_left.saturating_sub(1)
            + self.attention_context_right
    }
}

/// Normalized unified multimodal configuration (`12B` `gemma4_unified_vision` + `audio`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gemma4UnifiedMmConfig {
    pub mm_kind: Gemma4MmKind,
    pub model_name: String,
    pub patch_size: usize,
    pub pooling_kernel_size: usize,
    pub model_patch_size: usize,
    pub mm_embed_dim: usize,
    pub mm_posemb_size: usize,
    pub num_soft_tokens: usize,
    pub audio_samples_per_token: usize,
    pub text_hidden_size: usize,
    pub rms_norm_eps: f32,
    pub layer_norm_eps: f32,
    pub image_token_id: u32,
    pub boi_token_id: u32,
    pub eoi_token_id: u32,
    pub audio_token_id: u32,
    pub boa_token_id: u32,
    pub eoa_token_id: u32,
}

impl Gemma4UnifiedMmConfig {
    pub fn from_hf_config_json(path: &Path, fallback_name: &str) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| EmitError::Other(format!("reading {}: {e}", path.display())))?;
        let root: serde_json::Value = serde_json::from_str(&raw)
            .map_err(|e| EmitError::Other(format!("parsing {}: {e}", path.display())))?;
        let vc = root
            .get("vision_config")
            .ok_or_else(|| EmitError::Other("missing vision_config in config.json".into()))?;
        let ac = root.get("audio_config").unwrap_or(&root);
        let tc = root.get("text_config").unwrap_or(&root);
        let mt = vc
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or("gemma4_unified_vision");
        if mt != "gemma4_unified_vision" {
            return Err(EmitError::Other(format!(
                "expected vision_config.model_type == 'gemma4_unified_vision', got '{mt}'"
            )));
        }
        let u = |obj: &serde_json::Value, k: &str, d: usize| -> usize {
            obj.get(k)
                .and_then(|v| v.as_u64())
                .map(|x| x as usize)
                .unwrap_or(d)
        };
        let patch_size = u(vc, "patch_size", 16);
        let pool_k = u(vc, "pooling_kernel_size", 3);
        Ok(Self {
            mm_kind: Gemma4MmKind::Gemma4UnifiedMm,
            model_name: fallback_name.to_string(),
            patch_size,
            pooling_kernel_size: pool_k,
            model_patch_size: u(vc, "model_patch_size", patch_size * pool_k),
            mm_embed_dim: u(vc, "mm_embed_dim", 3840),
            mm_posemb_size: u(vc, "mm_posemb_size", 1120),
            num_soft_tokens: u(vc, "num_soft_tokens", 280),
            audio_samples_per_token: u(ac, "audio_samples_per_token", 640),
            text_hidden_size: u(tc, "hidden_size", 3840),
            rms_norm_eps: vc
                .get("rms_norm_eps")
                .and_then(|v| v.as_f64())
                .unwrap_or(1e-6) as f32,
            layer_norm_eps: 1e-5,
            image_token_id: u(&root, "image_token_id", 258880) as u32,
            boi_token_id: u(&root, "boi_token_id", 255999) as u32,
            eoi_token_id: u(&root, "eoi_token_id", 258882) as u32,
            audio_token_id: u(&root, "audio_token_id", 258881) as u32,
            boa_token_id: u(&root, "boa_token_id", 256000) as u32,
            eoa_token_id: u(&root, "eoa_token_id", 258883) as u32,
        })
    }
}

// ============================================================================
// Shared Multimodal Math Primitives
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct ClipBounds {
    in_min: f32,
    in_max: f32,
    out_min: f32,
    out_max: f32,
}

impl Default for ClipBounds {
    fn default() -> Self {
        Self {
            in_min: f32::NEG_INFINITY,
            in_max: f32::INFINITY,
            out_min: f32::NEG_INFINITY,
            out_max: f32::INFINITY,
        }
    }
}

impl ClipBounds {
    fn to_f32_array(self) -> [f32; 4] {
        [self.in_min, self.in_max, self.out_min, self.out_max]
    }
}

fn read_clip_bounds(src: &dyn Gemma4WeightSource, base: &str, enabled: bool) -> Result<ClipBounds> {
    if !enabled {
        return Ok(ClipBounds::default());
    }
    let rd = |suffix: &str, def: f32| -> Result<f32> {
        let k = format!("{base}.{suffix}");
        if src.has_tensor(&k) {
            let (_, v) = src.read_tensor_f32(&k)?;
            Ok(v.first().copied().unwrap_or(def))
        } else {
            Ok(def)
        }
    };
    Ok(ClipBounds {
        in_min: rd("input_min", f32::NEG_INFINITY)?,
        in_max: rd("input_max", f32::INFINITY)?,
        out_min: rd("output_min", f32::NEG_INFINITY)?,
        out_max: rd("output_max", f32::INFINITY)?,
    })
}

fn clamp_vecs(xs: &[Vec<f32>], lo: f32, hi: f32) -> Vec<Vec<f32>> {
    if lo.is_infinite() && hi.is_infinite() {
        return xs.to_vec();
    }
    xs.iter()
        .map(|row| row.iter().map(|&v| v.clamp(lo, hi)).collect())
        .collect()
}

fn rms_norm_no_scale_f32(x: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|&v| v * v).sum::<f32>() / (x.len().max(1) as f32);
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter().map(|&v| v * inv).collect()
}

fn layer_norm_f32(x: &[f32], weight: &[f32], bias: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let n = x.len().max(1) as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    let mut out = vec![0.0f32; x.len()];
    match bias {
        Some(b) => {
            for i in 0..x.len() {
                out[i] = (x[i] - mean) * inv * weight[i] + b[i];
            }
        }
        None => {
            for i in 0..x.len() {
                out[i] = (x[i] - mean) * inv * weight[i];
            }
        }
    }
    out
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).p_exp())
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.p_exp()).p_ln()
    }
}

/// Axial 2D RoPE matching `Gemma4VisionRotaryEmbedding` + `apply_multidimensional_rope`.
pub(crate) fn gemma4_vision_2d_rope_inplace(
    x: &mut [f32],
    head_dim: usize,
    px: i32,
    py: i32,
    rope_theta: f64,
) {
    let spatial_dim = head_dim / 2;
    let rot_pairs = spatial_dim / 2;
    let n_heads = x.len() / head_dim;
    let pos_x = px.max(0) as f64;
    let pos_y = py.max(0) as f64;
    for d in 0..rot_pairs {
        let freq = 1.0 / rope_theta.p_powf((2 * d) as f64 / (spatial_dim as f64));
        let ax = pos_x * freq;
        let ay = pos_y * freq;
        let (sx, cx) = (ax.p_sin() as f32, ax.p_cos() as f32);
        let (sy, cy) = (ay.p_sin() as f32, ay.p_cos() as f32);
        for h in 0..n_heads {
            let base = h * head_dim;
            let a0 = x[base + d];
            let b0 = x[base + rot_pairs + d];
            x[base + d] = a0 * cx - b0 * sx;
            x[base + rot_pairs + d] = b0 * cx + a0 * sx;

            let a1 = x[base + spatial_dim + d];
            let b1 = x[base + spatial_dim + rot_pairs + d];
            x[base + spatial_dim + d] = a1 * cy - b1 * sy;
            x[base + spatial_dim + rot_pairs + d] = b1 * cy + a1 * sy;
        }
    }
}

/// Quantize a flat `[n_rows, row_cols]` f32 table into per-row Q8 + Fp32 scales.
fn quantize_table_q8(data: &[f32], n_rows: usize, row_cols: usize) -> (Vec<u8>, Vec<f32>) {
    let mut q8 = vec![0u8; n_rows * row_cols];
    let mut scales = vec![0.0f32; n_rows];
    for r in 0..n_rows {
        let src = &data[r * row_cols..(r + 1) * row_cols];
        let dst = &mut q8[r * row_cols..(r + 1) * row_cols];
        quantize_row_q8_groups(src, row_cols, dst, &mut scales[r..r + 1]);
    }
    (q8, scales)
}

#[allow(clippy::too_many_arguments)]
fn compile_w8_sharded_proj(
    builder: &mut N40PackBuilder,
    proj_name: &str,
    role: &str,
    w_f32: &[f32],
    oc: usize,
    ic: usize,
    out_scales: &[f32],
    opts: &CompileGemma4MmOptions,
    components: &mut Vec<ArchComponentRef>,
    quant_layers: &mut Vec<LayerQuantMeta>,
    total_subgraphs: &mut usize,
    total_npu_weight_bytes: &mut u64,
) -> Result<Vec<CachedNpu40Linear>> {
    let mut w_rot = w_f32.to_vec();
    if opts.hadamard_max_block > 1 {
        for r in 0..oc {
            fwht_blocks_inplace(&mut w_rot[r * ic..(r + 1) * ic], opts.hadamard_max_block);
        }
    }
    let qw = quantize_per_channel_mse(&w_rot, oc, ic, 8);
    let n_shards = compute_shard_count(oc, ic, 8, opts.oc_shards, false)?;
    let ranges = partition_oc_shards(oc, n_shards);
    let in_scale = 1.0f32 / 127.0;
    let mut sim_shards = Vec::with_capacity(ranges.len());

    for (si, &(oc_start, oc_len)) in ranges.iter().enumerate() {
        let shard_name = if ranges.len() == 1 {
            proj_name.to_string()
        } else {
            format!("{proj_name}_s{si}")
        };
        let entry_name = format!("{shard_name}.n40");
        let sub_wq = &qw.qdata[oc_start * ic..(oc_start + oc_len) * ic];
        let sub_ws = &qw.scales[oc_start..oc_start + oc_len];
        let sub_os = &out_scales[oc_start..oc_start + oc_len];

        let emit_batched = opts.prefill_batch > 1;
        let spec = Npu40GemmSpec {
            name: &shard_name,
            m: 1,
            k: ic,
            n: oc_len,
            bits: 8,
            w_q: sub_wq,
            w_scales: sub_ws,
            bias: None,
            in_scale,
            out_scale: sub_os[0],
            out_scales: Some(sub_os),
            n40_version: if emit_batched { 8 } else { 7 },
            core_mode: opts.core_mode,
            knobs: Npu40GemmIsaKnobs::default(),
        };
        let n40 = if emit_batched {
            n40c_target::compile_npu40_gemm_variants(
                &spec,
                &[opts.prefill_batch],
                n40c_target::BatchedGemmKnobs::default(),
            )?
        } else {
            compile_npu40_gemm(&spec)?
        };
        let val = validate_container(&n40);
        if !val.is_ok() {
            return Err(EmitError::Other(format!(
                "{entry_name} ISA validation failed: {:?}",
                val.errors().collect::<Vec<_>>()
            )));
        }
        let n40_bytes = n40.to_bytes();
        let parsed = N40File::parse(&n40_bytes)
            .map_err(|e| EmitError::Other(format!("re-parse {entry_name}: {e}")))?;
        let sim = CachedNpu40Linear::from_n40(&parsed)
            .map_err(|e| EmitError::Other(format!("CachedNpu40Linear {entry_name}: {e}")))?;
        sim_shards.push(sim);

        builder
            .add_n40_subgraph(&entry_name, &n40_bytes)
            .map_err(|e| EmitError::Other(e.to_string()))?;
        *total_subgraphs += 1;
        *total_npu_weight_bytes += (oc_len * ic) as u64;
        components.push(ArchComponentRef {
            name: entry_name,
            role: role.to_string(),
            input_shape: vec![1, ic as i64],
            output_shape: vec![1, oc_len as i64],
        });
    }

    quant_layers.push(LayerQuantMeta {
        name: proj_name.to_string(),
        weight_bits: 8,
        act_bits: 8,
        group_size: 0,
        method: QuantMethodTag::Mse,
        scales: vec![in_scale, out_scales[0]],
        zero_points: Vec::new(),
        smooth_scales: Vec::new(),
        outlier_channels: Vec::new(),
        w6_planes: None,
    });
    Ok(sim_shards)
}

fn run_sim_shards(
    shards: &[CachedNpu40Linear],
    xs: &[Vec<f32>],
    hadamard_blk: usize,
) -> Vec<Vec<f32>> {
    let xs_rot = if hadamard_blk > 1 {
        fwht_vecs(xs, hadamard_blk)
    } else {
        xs.to_vec()
    };
    let mut combined = vec![Vec::new(); xs.len()];
    for sh in shards {
        let ys = sh.run_batch_dynamic(&xs_rot);
        for (dst, y) in combined.iter_mut().zip(ys.iter()) {
            dst.extend_from_slice(y);
        }
    }
    combined
}

/// Compute per-channel output scales with optional QAT clip-bound ceiling so out_scales never
/// inflate past the module's own `output_min`/`output_max` clamp.
fn compute_mm_out_scales(
    xs: &[Vec<f32>],
    ys: &[Vec<f32>],
    oc: usize,
    hadamard_blk: usize,
    clip: ClipBounds,
) -> Vec<f32> {
    let xs_cal = if hadamard_blk > 1 {
        fwht_vecs(xs, hadamard_blk)
    } else {
        xs.to_vec()
    };
    let ones = vec![1.0f32; xs.first().map_or(0, Vec::len)];
    let mut scales = compute_per_channel_out_scales(&xs_cal, ys, &ones, oc);
    if clip.out_min.is_finite() || clip.out_max.is_finite() {
        let out_cap = clip.out_min.abs().max(clip.out_max.abs());
        if out_cap > 0.0 && out_cap.is_finite() {
            // Respect tile dynamic range while preventing absurd >10x spikes over clip bounds
            let min_x_peak = xs_cal
                .iter()
                .map(|r| r.iter().fold(1e-6f32, |m, &v| m.max(v.abs())))
                .fold(f32::INFINITY, f32::min)
                .max(1e-4);
            let max_s = (out_cap / min_x_peak) * 1.35 / 127.0;
            for s in &mut scales {
                *s = s.min(max_s).max(1e-7);
            }
        }
    }
    scales
}

/// Deterministic diverse synthetic patch grid `[n_patches, 3*patch_size^2]` in `[0, 1]` + `(x, y)`
/// coordinates for calibrating `gemma4_vision` (`12x12` = 144 patches -> `4x4` = 16 soft tokens).
pub fn synthetic_vision_calib_patches(
    grid_h: usize,
    grid_w: usize,
    patch_size: usize,
) -> (Vec<Vec<f32>>, Vec<(i32, i32)>) {
    let dim = 3 * patch_size * patch_size;
    let mut patches = Vec::with_capacity(grid_h * grid_w);
    let mut pos = Vec::with_capacity(grid_h * grid_w);
    let mut st = 0x517cc1b727220a95u64;
    for y in 0..grid_h {
        for x in 0..grid_w {
            let mut p = Vec::with_capacity(dim);
            let gx = (x as f32) / (grid_w.max(1) as f32);
            let gy = (y as f32) / (grid_h.max(1) as f32);
            for py in 0..patch_size {
                for px in 0..patch_size {
                    for c in 0..3 {
                        st ^= st << 13;
                        st ^= st >> 7;
                        st ^= st << 17;
                        let noise = ((st >> 40) as f32) / ((1u32 << 24) as f32);
                        let pat = match c {
                            0 => 0.5 * gx + 0.3 * ((px as f32) / (patch_size as f32)) + 0.2 * noise,
                            1 => 0.5 * gy + 0.3 * ((py as f32) / (patch_size as f32)) + 0.2 * noise,
                            _ => {
                                let edge = if (x + y) % 2 == 0 { 0.85 } else { 0.15 };
                                0.6 * edge + 0.4 * noise
                            }
                        };
                        p.push(pat.clamp(0.0, 1.0));
                    }
                }
            }
            patches.push(p);
            pos.push((x as i32, y as i32));
        }
    }
    (patches, pos)
}

// ============================================================================
// 1. Gemma 4 Vision Tower (`gemma4_vision` — E2B / E4B)
// ============================================================================

/// Exact FP32 forward pass of `Gemma4VisionModel` + `embed_vision` matching `transformers==5.27.1`.
pub fn forward_gemma4_vision_fp32(
    src: &dyn Gemma4WeightSource,
    cfg: &Gemma4VisionConfig,
    pixel_values: &[Vec<f32>],
    positions: &[(i32, i32)],
) -> Result<Vec<Vec<f32>>> {
    let n_patch = pixel_values.len();
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let hd = cfg.head_dim;
    let n_heads = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let q_dim = n_heads * hd;
    let kv_dim = n_kv * hd;
    let eps = cfg.rms_norm_eps;
    let p_dim = 3 * cfg.patch_size * cfg.patch_size;

    let (_, in_proj) =
        src.read_tensor_f32("model.vision_tower.patch_embedder.input_proj.weight")?;
    let (_, pos_tbl) =
        src.read_tensor_f32("model.vision_tower.patch_embedder.position_embedding_table")?;
    let scaled_px: Vec<Vec<f32>> = pixel_values
        .iter()
        .map(|row| row.iter().map(|&v| 2.0 * (v - 0.5)).collect())
        .collect();
    let mut hidden = matmul_batch_f32(&scaled_px, &in_proj, h, p_dim);
    let pos_stride = cfg.position_embedding_size * h;
    let valid_mask: Vec<bool> = positions.iter().map(|&(x, y)| x >= 0 && y >= 0).collect();
    for (i, &(px, py)) in positions.iter().enumerate() {
        if valid_mask[i] {
            let x_off = (px as usize) * h;
            let y_off = pos_stride + (py as usize) * h;
            for d in 0..h {
                hidden[i][d] += pos_tbl[x_off + d] + pos_tbl[y_off + d];
            }
        }
    }

    for l in 0..cfg.num_hidden_layers {
        let lp = format!("model.vision_tower.encoder.layers.{l}");
        let (_, in_ln) = src.read_tensor_f32(&format!("{lp}.input_layernorm.weight"))?;
        let (_, post_attn_ln) =
            src.read_tensor_f32(&format!("{lp}.post_attention_layernorm.weight"))?;
        let (_, pre_ff_ln) =
            src.read_tensor_f32(&format!("{lp}.pre_feedforward_layernorm.weight"))?;
        let (_, post_ff_ln) =
            src.read_tensor_f32(&format!("{lp}.post_feedforward_layernorm.weight"))?;
        let (_, q_norm) = src.read_tensor_f32(&format!("{lp}.self_attn.q_norm.weight"))?;
        let (_, k_norm) = src.read_tensor_f32(&format!("{lp}.self_attn.k_norm.weight"))?;

        let read_cl = |sub: &str| -> Result<(Vec<f32>, ClipBounds)> {
            let base = format!("{lp}.{sub}");
            let wkey = if src.has_tensor(&format!("{base}.linear.weight")) {
                format!("{base}.linear.weight")
            } else {
                format!("{base}.weight")
            };
            let (_, w) = src.read_tensor_f32(&wkey)?;
            let cb = read_clip_bounds(src, &base, cfg.use_clipped_linears)?;
            Ok((w, cb))
        };
        let (qw, qcb) = read_cl("self_attn.q_proj")?;
        let (kw, kcb) = read_cl("self_attn.k_proj")?;
        let (vw, vcb) = read_cl("self_attn.v_proj")?;
        let (ow, ocb) = read_cl("self_attn.o_proj")?;
        let (gw, gcb) = read_cl("mlp.gate_proj")?;
        let (uw, ucb) = read_cl("mlp.up_proj")?;
        let (dw, dcb) = read_cl("mlp.down_proj")?;

        let xns: Vec<Vec<f32>> = hidden
            .iter()
            .map(|r| rms_norm_f32(r, &in_ln, eps))
            .collect();
        let mut qs = clamp_vecs(
            &matmul_batch_f32(&clamp_vecs(&xns, qcb.in_min, qcb.in_max), &qw, q_dim, h),
            qcb.out_min,
            qcb.out_max,
        );
        let mut ks = clamp_vecs(
            &matmul_batch_f32(&clamp_vecs(&xns, kcb.in_min, kcb.in_max), &kw, kv_dim, h),
            kcb.out_min,
            kcb.out_max,
        );
        let mut vs = clamp_vecs(
            &matmul_batch_f32(&clamp_vecs(&xns, vcb.in_min, vcb.in_max), &vw, kv_dim, h),
            vcb.out_min,
            vcb.out_max,
        );
        for i in 0..n_patch {
            rms_norm_heads_inplace(&mut qs[i], &q_norm, eps);
            rms_norm_heads_inplace(&mut ks[i], &k_norm, eps);
            gemma4_v_norm_heads_inplace(&mut vs[i], hd, eps);
            let (px, py) = positions[i];
            gemma4_vision_2d_rope_inplace(&mut qs[i], hd, px, py, cfg.rope_theta);
            gemma4_vision_2d_rope_inplace(&mut ks[i], hd, px, py, cfg.rope_theta);
        }

        // Bidirectional self-attention with scaling = 1.0
        let gqa = (n_heads / n_kv.max(1)).max(1);
        let mut attn_out = vec![vec![0.0f32; q_dim]; n_patch];
        for i in 0..n_patch {
            let mut scores = vec![0.0f32; n_patch];
            for head in 0..n_heads {
                let kvh = head / gqa;
                let qh = &qs[i][head * hd..(head + 1) * hd];
                let mut max_s = f32::NEG_INFINITY;
                for j in 0..n_patch {
                    if !valid_mask[j] {
                        scores[j] = f32::NEG_INFINITY;
                        continue;
                    }
                    let kh = &ks[j][kvh * hd..(kvh + 1) * hd];
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += qh[d] * kh[d];
                    }
                    scores[j] = dot;
                    if dot > max_s {
                        max_s = dot;
                    }
                }
                let mut sum = 0.0f64;
                for j in 0..n_patch {
                    if valid_mask[j] {
                        let e = f64::from(scores[j] - max_s).p_exp();
                        scores[j] = e as f32;
                        sum += e;
                    } else {
                        scores[j] = 0.0;
                    }
                }
                let inv = (1.0 / sum.max(1e-30)) as f32;
                let dst = &mut attn_out[i][head * hd..(head + 1) * hd];
                for j in 0..n_patch {
                    let w = scores[j] * inv;
                    if w == 0.0 {
                        continue;
                    }
                    let vh = &vs[j][kvh * hd..(kvh + 1) * hd];
                    for d in 0..hd {
                        dst[d] += w * vh[d];
                    }
                }
            }
        }

        let os = clamp_vecs(
            &matmul_batch_f32(
                &clamp_vecs(&attn_out, ocb.in_min, ocb.in_max),
                &ow,
                h,
                q_dim,
            ),
            ocb.out_min,
            ocb.out_max,
        );
        for (hv, ov) in hidden.iter_mut().zip(os.iter()) {
            let on = rms_norm_f32(ov, &post_attn_ln, eps);
            for (a, &b) in hv.iter_mut().zip(on.iter()) {
                *a += b;
            }
        }

        let xn2s: Vec<Vec<f32>> = hidden
            .iter()
            .map(|r| rms_norm_f32(r, &pre_ff_ln, eps))
            .collect();
        let gs = clamp_vecs(
            &matmul_batch_f32(&clamp_vecs(&xn2s, gcb.in_min, gcb.in_max), &gw, inter, h),
            gcb.out_min,
            gcb.out_max,
        );
        let us = clamp_vecs(
            &matmul_batch_f32(&clamp_vecs(&xn2s, ucb.in_min, ucb.in_max), &uw, inter, h),
            ucb.out_min,
            ucb.out_max,
        );
        let acts: Vec<Vec<f32>> = gs
            .iter()
            .zip(us.iter())
            .map(|(g, u)| geglu_f32(g, u))
            .collect();
        let ds = clamp_vecs(
            &matmul_batch_f32(&clamp_vecs(&acts, dcb.in_min, dcb.in_max), &dw, h, inter),
            dcb.out_min,
            dcb.out_max,
        );
        for (hv, dv) in hidden.iter_mut().zip(ds.iter()) {
            let dn = rms_norm_f32(dv, &post_ff_ln, eps);
            for (a, &b) in hv.iter_mut().zip(dn.iter()) {
                *a += b;
            }
        }
    }

    // Spatial pooling + sqrt(hidden_size) + optional standardize + multimodal embedder
    let pooled = vision_pool_f32(&hidden, positions, cfg.pooling_kernel_size, h);
    let mut post_pool = pooled;
    if cfg.standardize
        && src.has_tensor("model.vision_tower.std_bias")
        && src.has_tensor("model.vision_tower.std_scale")
    {
        let (_, sb) = src.read_tensor_f32("model.vision_tower.std_bias")?;
        let (_, ss) = src.read_tensor_f32("model.vision_tower.std_scale")?;
        for row in &mut post_pool {
            for d in 0..h {
                row[d] = (row[d] - sb[d]) * ss[d];
            }
        }
    }
    let normed: Vec<Vec<f32>> = post_pool
        .iter()
        .map(|r| rms_norm_no_scale_f32(r, eps))
        .collect();
    let (_, emb_proj) = src.read_tensor_f32("model.embed_vision.embedding_projection.weight")?;
    Ok(matmul_batch_f32(
        &normed,
        &emb_proj,
        cfg.text_hidden_size,
        h,
    ))
}

fn vision_pool_f32(
    hidden: &[Vec<f32>],
    positions: &[(i32, i32)],
    k: usize,
    h: usize,
) -> Vec<Vec<f32>> {
    let k_i32 = k as i32;
    let k2 = (k * k) as f32;
    let max_x = positions
        .iter()
        .filter(|&&(x, y)| x >= 0 && y >= 0)
        .map(|&(x, _)| x)
        .max()
        .unwrap_or(0)
        + 1;
    let max_y = positions
        .iter()
        .filter(|&&(x, y)| x >= 0 && y >= 0)
        .map(|&(_, y)| y)
        .max()
        .unwrap_or(0)
        + 1;
    let gw = (max_x as usize / k).max(1);
    let gh = (max_y as usize / k).max(1);
    let total_out = gw * gh;
    let mut acc = vec![vec![0.0f32; h]; total_out];
    let mut used = vec![false; total_out];
    for (i, &(x, y)) in positions.iter().enumerate() {
        if x < 0 || y < 0 {
            continue;
        }
        let idx = ((x / k_i32) as usize) + gw * ((y / k_i32) as usize);
        if idx < total_out {
            used[idx] = true;
            for d in 0..h {
                acc[idx][d] += hidden[i][d] / k2;
            }
        }
    }
    let scale = (h as f32).sqrt();
    let mut out = Vec::new();
    for (idx, mut row) in acc.into_iter().enumerate() {
        if used[idx] {
            for v in &mut row {
                *v *= scale;
            }
            out.push(row);
        }
    }
    out
}

/// Compile Gemma 4 Vision Tower (`E2B` / `E4B`) to a verified W8A8 `.n40pack` sidecar bundle.
pub fn compile_gemma4_vision_to_n40pack(
    src: &dyn Gemma4WeightSource,
    cfg: &Gemma4VisionConfig,
    opts: &CompileGemma4MmOptions,
) -> Result<(Vec<u8>, CompileGemma4MmSummary)> {
    let (calib_px, calib_pos) = synthetic_vision_calib_patches(12, 12, cfg.patch_size);
    let n_patch = calib_px.len();
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let hd = cfg.head_dim;
    let n_heads = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let q_dim = n_heads * hd;
    let kv_dim = n_kv * hd;
    let eps = cfg.rms_norm_eps;
    let p_dim = 3 * cfg.patch_size * cfg.patch_size;
    let hblk = opts.hadamard_max_block;

    let mut builder = N40PackBuilder::new(cfg.model_name.clone());
    let mut components = Vec::new();
    let mut quant_layers = Vec::new();
    let mut total_subgraphs = 0usize;
    let mut host_tensors = 0usize;
    let mut total_npu_weight_bytes = 0u64;

    let cfg_bytes = serde_json::to_vec_pretty(cfg).map_err(|e| EmitError::Other(e.to_string()))?;
    builder
        .add_config("gemma4_mm_config.json", &cfg_bytes)
        .map_err(|e| EmitError::Other(e.to_string()))?;

    if hblk > 1 {
        if !hblk.is_power_of_two() {
            return Err(EmitError::Other(format!(
                "invalid hadamard_max_block {hblk}: must be 0 or a power of 2 >= 2"
            )));
        }
        builder.require_hadamard_rotation();
        builder
            .add_host_tensor(
                "hadamard_max_block",
                HostTensorDtype::Fp32,
                vec![1],
                &f32_slice_to_le_bytes(&[hblk as f32]),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        host_tensors += 1;
    }

    // 1. Patch embedder: input_proj [H, p_dim] + Q8 position_embedding_table [2*pos_size, H]
    let (_, in_proj) =
        src.read_tensor_f32("model.vision_tower.patch_embedder.input_proj.weight")?;
    let (_, pos_tbl) =
        src.read_tensor_f32("model.vision_tower.patch_embedder.position_embedding_table")?;
    let (pos_q8, pos_scales) = quantize_table_q8(&pos_tbl, 2 * cfg.position_embedding_size, h);
    builder
        .add_host_tensor(
            "vision_pos_embed",
            HostTensorDtype::Q8,
            vec![(2 * cfg.position_embedding_size) as u64, h as u64],
            &pos_q8,
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    builder
        .add_host_tensor(
            "vision_pos_embed_scales",
            HostTensorDtype::Fp32,
            vec![(2 * cfg.position_embedding_size) as u64],
            &f32_slice_to_le_bytes(&pos_scales),
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    host_tensors += 2;

    let scaled_px: Vec<Vec<f32>> = calib_px
        .iter()
        .map(|row| row.iter().map(|&v| 2.0 * (v - 0.5)).collect())
        .collect();
    let mut h_fp32 = matmul_batch_f32(&scaled_px, &in_proj, h, p_dim);
    let os_in = compute_mm_out_scales(&scaled_px, &h_fp32, h, hblk, ClipBounds::default());
    let sh_in = compile_w8_sharded_proj(
        &mut builder,
        "vision_patch_input_proj",
        "vision_patch_input_proj",
        &in_proj,
        h,
        p_dim,
        &os_in,
        opts,
        &mut components,
        &mut quant_layers,
        &mut total_subgraphs,
        &mut total_npu_weight_bytes,
    )?;
    let mut h_sim = run_sim_shards(&sh_in, &scaled_px, hblk);

    let pos_stride = cfg.position_embedding_size * h;
    for (i, &(px, py)) in calib_pos.iter().enumerate() {
        let x_off = (px as usize) * h;
        let y_off = pos_stride + (py as usize) * h;
        for d in 0..h {
            let pe_fp = pos_tbl[x_off + d] + pos_tbl[y_off + d];
            h_fp32[i][d] += pe_fp;
            let xr = px as usize;
            let yr = cfg.position_embedding_size + (py as usize);
            let pe_q8 = (pos_q8[xr * h + d] as i8 as f32) * pos_scales[xr]
                + (pos_q8[yr * h + d] as i8 as f32) * pos_scales[yr];
            h_sim[i][d] += pe_q8;
        }
    }

    // 2. 16 Vision Encoder layers
    let add_host_f32 =
        |b: &mut N40PackBuilder, name: &str, v: &[f32], cnt: &mut usize| -> Result<()> {
            b.add_host_tensor(
                name,
                HostTensorDtype::Fp32,
                vec![v.len() as u64],
                &f32_slice_to_le_bytes(v),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
            *cnt += 1;
            Ok(())
        };

    for l in 0..cfg.num_hidden_layers {
        let lp = format!("model.vision_tower.encoder.layers.{l}");
        let (_, in_ln) = src.read_tensor_f32(&format!("{lp}.input_layernorm.weight"))?;
        let (_, post_attn_ln) =
            src.read_tensor_f32(&format!("{lp}.post_attention_layernorm.weight"))?;
        let (_, pre_ff_ln) =
            src.read_tensor_f32(&format!("{lp}.pre_feedforward_layernorm.weight"))?;
        let (_, post_ff_ln) =
            src.read_tensor_f32(&format!("{lp}.post_feedforward_layernorm.weight"))?;
        let (_, q_norm) = src.read_tensor_f32(&format!("{lp}.self_attn.q_norm.weight"))?;
        let (_, k_norm) = src.read_tensor_f32(&format!("{lp}.self_attn.k_norm.weight"))?;

        add_host_f32(
            &mut builder,
            &format!("vis_l{l:02}_in_ln"),
            &in_ln,
            &mut host_tensors,
        )?;
        add_host_f32(
            &mut builder,
            &format!("vis_l{l:02}_post_attn_ln"),
            &post_attn_ln,
            &mut host_tensors,
        )?;
        add_host_f32(
            &mut builder,
            &format!("vis_l{l:02}_pre_ff_ln"),
            &pre_ff_ln,
            &mut host_tensors,
        )?;
        add_host_f32(
            &mut builder,
            &format!("vis_l{l:02}_post_ff_ln"),
            &post_ff_ln,
            &mut host_tensors,
        )?;
        add_host_f32(
            &mut builder,
            &format!("vis_l{l:02}_q_norm"),
            &q_norm,
            &mut host_tensors,
        )?;
        add_host_f32(
            &mut builder,
            &format!("vis_l{l:02}_k_norm"),
            &k_norm,
            &mut host_tensors,
        )?;

        let read_cl = |sub: &str| -> Result<(Vec<f32>, ClipBounds)> {
            let base = format!("{lp}.{sub}");
            let wkey = if src.has_tensor(&format!("{base}.linear.weight")) {
                format!("{base}.linear.weight")
            } else {
                format!("{base}.weight")
            };
            let (_, w) = src.read_tensor_f32(&wkey)?;
            let cb = read_clip_bounds(src, &base, cfg.use_clipped_linears)?;
            Ok((w, cb))
        };
        let (qw, qcb) = read_cl("self_attn.q_proj")?;
        let (kw, kcb) = read_cl("self_attn.k_proj")?;
        let (vw, vcb) = read_cl("self_attn.v_proj")?;
        let (ow, ocb) = read_cl("self_attn.o_proj")?;
        let (gw, gcb) = read_cl("mlp.gate_proj")?;
        let (uw, ucb) = read_cl("mlp.up_proj")?;
        let (dw, dcb) = read_cl("mlp.down_proj")?;

        // Pack all 7 clip tuples [in_min, in_max, out_min, out_max] into one 28-f32 host tensor
        let mut clips_28 = Vec::with_capacity(28);
        for cb in [qcb, kcb, vcb, ocb, gcb, ucb, dcb] {
            clips_28.extend_from_slice(&cb.to_f32_array());
        }
        add_host_f32(
            &mut builder,
            &format!("vis_l{l:02}_clips"),
            &clips_28,
            &mut host_tensors,
        )?;

        let xns_fp: Vec<Vec<f32>> = h_fp32
            .iter()
            .map(|r| rms_norm_f32(r, &in_ln, eps))
            .collect();
        let xns_sim: Vec<Vec<f32>> = h_sim.iter().map(|r| rms_norm_f32(r, &in_ln, eps)).collect();

        let q_in = clamp_vecs(&xns_fp, qcb.in_min, qcb.in_max);
        let k_in = clamp_vecs(&xns_fp, kcb.in_min, kcb.in_max);
        let v_in = clamp_vecs(&xns_fp, vcb.in_min, vcb.in_max);
        let q_raw = matmul_batch_f32(&q_in, &qw, q_dim, h);
        let k_raw = matmul_batch_f32(&k_in, &kw, kv_dim, h);
        let v_raw = matmul_batch_f32(&v_in, &vw, kv_dim, h);
        let os_q = compute_mm_out_scales(&q_in, &q_raw, q_dim, hblk, qcb);
        let os_k = compute_mm_out_scales(&k_in, &k_raw, kv_dim, hblk, kcb);
        let os_v = compute_mm_out_scales(&v_in, &v_raw, kv_dim, hblk, vcb);

        let sh_q = compile_w8_sharded_proj(
            &mut builder,
            &format!("vis_l{l:02}_q_proj"),
            "vis_q_proj",
            &qw,
            q_dim,
            h,
            &os_q,
            opts,
            &mut components,
            &mut quant_layers,
            &mut total_subgraphs,
            &mut total_npu_weight_bytes,
        )?;
        let sh_k = compile_w8_sharded_proj(
            &mut builder,
            &format!("vis_l{l:02}_k_proj"),
            "vis_k_proj",
            &kw,
            kv_dim,
            h,
            &os_k,
            opts,
            &mut components,
            &mut quant_layers,
            &mut total_subgraphs,
            &mut total_npu_weight_bytes,
        )?;
        let sh_v = compile_w8_sharded_proj(
            &mut builder,
            &format!("vis_l{l:02}_v_proj"),
            "vis_v_proj",
            &vw,
            kv_dim,
            h,
            &os_v,
            opts,
            &mut components,
            &mut quant_layers,
            &mut total_subgraphs,
            &mut total_npu_weight_bytes,
        )?;

        let run_attn_pass = |mut qs: Vec<Vec<f32>>,
                             mut ks: Vec<Vec<f32>>,
                             mut vs: Vec<Vec<f32>>|
         -> Vec<Vec<f32>> {
            for i in 0..n_patch {
                rms_norm_heads_inplace(&mut qs[i], &q_norm, eps);
                rms_norm_heads_inplace(&mut ks[i], &k_norm, eps);
                gemma4_v_norm_heads_inplace(&mut vs[i], hd, eps);
                let (px, py) = calib_pos[i];
                gemma4_vision_2d_rope_inplace(&mut qs[i], hd, px, py, cfg.rope_theta);
                gemma4_vision_2d_rope_inplace(&mut ks[i], hd, px, py, cfg.rope_theta);
            }
            let gqa = (n_heads / n_kv.max(1)).max(1);
            let mut out = vec![vec![0.0f32; q_dim]; n_patch];
            for i in 0..n_patch {
                let mut scores = vec![0.0f32; n_patch];
                for head in 0..n_heads {
                    let kvh = head / gqa;
                    let qh = &qs[i][head * hd..(head + 1) * hd];
                    let mut max_s = f32::NEG_INFINITY;
                    for j in 0..n_patch {
                        let kh = &ks[j][kvh * hd..(kvh + 1) * hd];
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += qh[d] * kh[d];
                        }
                        scores[j] = dot;
                        if dot > max_s {
                            max_s = dot;
                        }
                    }
                    let mut sum = 0.0f64;
                    for s in &mut scores {
                        let e = f64::from(*s - max_s).p_exp();
                        *s = e as f32;
                        sum += e;
                    }
                    let inv = (1.0 / sum.max(1e-30)) as f32;
                    let dst = &mut out[i][head * hd..(head + 1) * hd];
                    for j in 0..n_patch {
                        let w = scores[j] * inv;
                        let vh = &vs[j][kvh * hd..(kvh + 1) * hd];
                        for d in 0..hd {
                            dst[d] += w * vh[d];
                        }
                    }
                }
            }
            out
        };

        let attn_fp = run_attn_pass(
            clamp_vecs(&q_raw, qcb.out_min, qcb.out_max),
            clamp_vecs(&k_raw, kcb.out_min, kcb.out_max),
            clamp_vecs(&v_raw, vcb.out_min, vcb.out_max),
        );
        let attn_sim = run_attn_pass(
            clamp_vecs(
                &run_sim_shards(&sh_q, &clamp_vecs(&xns_sim, qcb.in_min, qcb.in_max), hblk),
                qcb.out_min,
                qcb.out_max,
            ),
            clamp_vecs(
                &run_sim_shards(&sh_k, &clamp_vecs(&xns_sim, kcb.in_min, kcb.in_max), hblk),
                kcb.out_min,
                kcb.out_max,
            ),
            clamp_vecs(
                &run_sim_shards(&sh_v, &clamp_vecs(&xns_sim, vcb.in_min, vcb.in_max), hblk),
                vcb.out_min,
                vcb.out_max,
            ),
        );

        let o_in = clamp_vecs(&attn_fp, ocb.in_min, ocb.in_max);
        let o_raw = matmul_batch_f32(&o_in, &ow, h, q_dim);
        let os_o = compute_mm_out_scales(&o_in, &o_raw, h, hblk, ocb);
        let sh_o = compile_w8_sharded_proj(
            &mut builder,
            &format!("vis_l{l:02}_o_proj"),
            "vis_o_proj",
            &ow,
            h,
            q_dim,
            &os_o,
            opts,
            &mut components,
            &mut quant_layers,
            &mut total_subgraphs,
            &mut total_npu_weight_bytes,
        )?;
        let o_fp = clamp_vecs(&o_raw, ocb.out_min, ocb.out_max);
        let o_sim = clamp_vecs(
            &run_sim_shards(&sh_o, &clamp_vecs(&attn_sim, ocb.in_min, ocb.in_max), hblk),
            ocb.out_min,
            ocb.out_max,
        );
        for (hv, ov) in h_fp32.iter_mut().zip(o_fp.iter()) {
            let on = rms_norm_f32(ov, &post_attn_ln, eps);
            for (a, &b) in hv.iter_mut().zip(on.iter()) {
                *a += b;
            }
        }
        for (hv, ov) in h_sim.iter_mut().zip(o_sim.iter()) {
            let on = rms_norm_f32(ov, &post_attn_ln, eps);
            for (a, &b) in hv.iter_mut().zip(on.iter()) {
                *a += b;
            }
        }

        // MLP
        let xn2_fp: Vec<Vec<f32>> = h_fp32
            .iter()
            .map(|r| rms_norm_f32(r, &pre_ff_ln, eps))
            .collect();
        let xn2_sim: Vec<Vec<f32>> = h_sim
            .iter()
            .map(|r| rms_norm_f32(r, &pre_ff_ln, eps))
            .collect();
        let g_in = clamp_vecs(&xn2_fp, gcb.in_min, gcb.in_max);
        let u_in = clamp_vecs(&xn2_fp, ucb.in_min, ucb.in_max);
        let g_raw = matmul_batch_f32(&g_in, &gw, inter, h);
        let u_raw = matmul_batch_f32(&u_in, &uw, inter, h);
        let os_g = compute_mm_out_scales(&g_in, &g_raw, inter, hblk, gcb);
        let os_u = compute_mm_out_scales(&u_in, &u_raw, inter, hblk, ucb);
        let sh_g = compile_w8_sharded_proj(
            &mut builder,
            &format!("vis_l{l:02}_gate_proj"),
            "vis_gate_proj",
            &gw,
            inter,
            h,
            &os_g,
            opts,
            &mut components,
            &mut quant_layers,
            &mut total_subgraphs,
            &mut total_npu_weight_bytes,
        )?;
        let sh_u = compile_w8_sharded_proj(
            &mut builder,
            &format!("vis_l{l:02}_up_proj"),
            "vis_up_proj",
            &uw,
            inter,
            h,
            &os_u,
            opts,
            &mut components,
            &mut quant_layers,
            &mut total_subgraphs,
            &mut total_npu_weight_bytes,
        )?;
        let g_fp = clamp_vecs(&g_raw, gcb.out_min, gcb.out_max);
        let u_fp = clamp_vecs(&u_raw, ucb.out_min, ucb.out_max);
        let act_fp: Vec<Vec<f32>> = g_fp
            .iter()
            .zip(u_fp.iter())
            .map(|(g, u)| geglu_f32(g, u))
            .collect();
        let g_sim = clamp_vecs(
            &run_sim_shards(&sh_g, &clamp_vecs(&xn2_sim, gcb.in_min, gcb.in_max), hblk),
            gcb.out_min,
            gcb.out_max,
        );
        let u_sim = clamp_vecs(
            &run_sim_shards(&sh_u, &clamp_vecs(&xn2_sim, ucb.in_min, ucb.in_max), hblk),
            ucb.out_min,
            ucb.out_max,
        );
        let act_sim: Vec<Vec<f32>> = g_sim
            .iter()
            .zip(u_sim.iter())
            .map(|(g, u)| geglu_f32(g, u))
            .collect();

        let d_in = clamp_vecs(&act_fp, dcb.in_min, dcb.in_max);
        let d_raw = matmul_batch_f32(&d_in, &dw, h, inter);
        let os_d = compute_mm_out_scales(&d_in, &d_raw, h, hblk, dcb);
        let sh_d = compile_w8_sharded_proj(
            &mut builder,
            &format!("vis_l{l:02}_down_proj"),
            "vis_down_proj",
            &dw,
            h,
            inter,
            &os_d,
            opts,
            &mut components,
            &mut quant_layers,
            &mut total_subgraphs,
            &mut total_npu_weight_bytes,
        )?;
        let d_fp = clamp_vecs(&d_raw, dcb.out_min, dcb.out_max);
        let d_sim = clamp_vecs(
            &run_sim_shards(&sh_d, &clamp_vecs(&act_sim, dcb.in_min, dcb.in_max), hblk),
            dcb.out_min,
            dcb.out_max,
        );
        for (hv, dv) in h_fp32.iter_mut().zip(d_fp.iter()) {
            let dn = rms_norm_f32(dv, &post_ff_ln, eps);
            for (a, &b) in hv.iter_mut().zip(dn.iter()) {
                *a += b;
            }
        }
        for (hv, dv) in h_sim.iter_mut().zip(d_sim.iter()) {
            let dn = rms_norm_f32(dv, &post_ff_ln, eps);
            for (a, &b) in hv.iter_mut().zip(dn.iter()) {
                *a += b;
            }
        }
    }

    // 3. Pooler + optional standardize + embed_vision projection
    let mut pool_fp = vision_pool_f32(&h_fp32, &calib_pos, cfg.pooling_kernel_size, h);
    let mut pool_sim = vision_pool_f32(&h_sim, &calib_pos, cfg.pooling_kernel_size, h);
    if cfg.standardize
        && src.has_tensor("model.vision_tower.std_bias")
        && src.has_tensor("model.vision_tower.std_scale")
    {
        let (_, sb) = src.read_tensor_f32("model.vision_tower.std_bias")?;
        let (_, ss) = src.read_tensor_f32("model.vision_tower.std_scale")?;
        add_host_f32(&mut builder, "vision_std_bias", &sb, &mut host_tensors)?;
        add_host_f32(&mut builder, "vision_std_scale", &ss, &mut host_tensors)?;
        for row in &mut pool_fp {
            for d in 0..h {
                row[d] = (row[d] - sb[d]) * ss[d];
            }
        }
        for row in &mut pool_sim {
            for d in 0..h {
                row[d] = (row[d] - sb[d]) * ss[d];
            }
        }
    }
    let norm_fp: Vec<Vec<f32>> = pool_fp
        .iter()
        .map(|r| rms_norm_no_scale_f32(r, eps))
        .collect();
    let norm_sim: Vec<Vec<f32>> = pool_sim
        .iter()
        .map(|r| rms_norm_no_scale_f32(r, eps))
        .collect();
    let (_, emb_w) = src.read_tensor_f32("model.embed_vision.embedding_projection.weight")?;
    let out_fp = matmul_batch_f32(&norm_fp, &emb_w, cfg.text_hidden_size, h);
    let os_emb = compute_mm_out_scales(
        &norm_fp,
        &out_fp,
        cfg.text_hidden_size,
        hblk,
        ClipBounds::default(),
    );
    let sh_emb = compile_w8_sharded_proj(
        &mut builder,
        "vision_embed_proj",
        "vision_embed_proj",
        &emb_w,
        cfg.text_hidden_size,
        h,
        &os_emb,
        opts,
        &mut components,
        &mut quant_layers,
        &mut total_subgraphs,
        &mut total_npu_weight_bytes,
    )?;
    let out_sim = run_sim_shards(&sh_emb, &norm_sim, hblk);

    let flat_fp: Vec<f32> = out_fp.into_iter().flatten().collect();
    let flat_sim: Vec<f32> = out_sim.into_iter().flatten().collect();
    let cos = cosine_f32(&flat_fp, &flat_sim);

    let pack_bytes = finish_mm_bundle(
        builder,
        &format!("{}-vision", cfg.model_name),
        cfg.hidden_size,
        cfg.num_hidden_layers,
        components,
        quant_layers,
        "pixel_patches",
        "vision_soft_tokens",
        opts.prefill_batch > 1,
    )?;
    Ok((
        pack_bytes,
        CompileGemma4MmSummary {
            kind: Gemma4MmKind::Gemma4Vision,
            bundle_bytes: 0,
            subgraphs: total_subgraphs,
            host_tensors,
            npu_weight_bytes: total_npu_weight_bytes,
            sim_vs_fp32_cosine: cos,
        },
    ))
}

// ============================================================================
// 2. Gemma 4 Audio Tower (`gemma4_audio` — E2B / E4B 12L Conformer)
// ============================================================================

/// Compute sinusoidal relative positional encoding `[context_size/2 + 1, hidden_size]`.
pub(crate) fn audio_rel_pos_encoding(cfg: &Gemma4AudioConfig) -> Vec<Vec<f32>> {
    let h = cfg.hidden_size;
    let half = h / 2;
    let ctx_half = cfg.context_size() / 2;
    let max_ts = 10000.0f64;
    let log_inc = max_ts.p_ln() / ((half.saturating_sub(1)).max(1) as f64);
    let inv_ts: Vec<f64> = (0..half).map(|j| (-(j as f64) * log_inc).p_exp()).collect();
    let mut out = Vec::with_capacity(ctx_half + 1);
    for p in (0..=ctx_half).rev() {
        let pf = p as f64;
        let mut row = vec![0.0f32; h];
        for j in 0..half {
            let ang = pf * inv_ts[j];
            row[j] = ang.p_sin() as f32;
            row[half + j] = ang.p_cos() as f32;
        }
        out.push(row);
    }
    out
}

/// 2D convolution (`kernel=3x3, stride=2, pad=1, no bias`) + per-channel LayerNorm (no bias) + ReLU.
#[allow(clippy::too_many_arguments)]
fn subsample_conv2d_layer(
    x: &[f32],
    c_in: usize,
    t_in: usize,
    f_in: usize,
    mask: &[bool],
    conv_w: &[f32],
    c_out: usize,
    norm_w: &[f32],
    eps: f32,
) -> (Vec<f32>, usize, usize, Vec<bool>) {
    // Zero masked time frames first
    let mut xm = x.to_vec();
    for c in 0..c_in {
        for (t, &valid) in mask.iter().enumerate().take(t_in) {
            if !valid {
                let off = (c * t_in + t) * f_in;
                xm[off..off + f_in].fill(0.0);
            }
        }
    }
    let t_out = (t_in + 2 - 3) / 2 + 1;
    let f_out = (f_in + 2 - 3) / 2 + 1;
    let mut y = vec![0.0f32; c_out * t_out * f_out];
    for co in 0..c_out {
        for to in 0..t_out {
            let ti0 = (to * 2) as isize - 1;
            for fo in 0..f_out {
                let fi0 = (fo * 2) as isize - 1;
                let mut acc = 0.0f32;
                for ci in 0..c_in {
                    let w_base = (co * c_in + ci) * 9;
                    let x_c = ci * t_in * f_in;
                    for kt in 0..3isize {
                        let ti = ti0 + kt;
                        if ti < 0 || ti >= t_in as isize {
                            continue;
                        }
                        let x_t = x_c + (ti as usize) * f_in;
                        for kf in 0..3isize {
                            let fi = fi0 + kf;
                            if fi < 0 || fi >= f_in as isize {
                                continue;
                            }
                            acc += xm[x_t + (fi as usize)]
                                * conv_w[w_base + (kt as usize) * 3 + (kf as usize)];
                        }
                    }
                }
                y[(co * t_out + to) * f_out + fo] = acc;
            }
        }
    }
    // LayerNorm across c_out (permute [t, f, c]) with bias=None + ReLU
    let mut out = vec![0.0f32; c_out * t_out * f_out];
    let mut tmp = vec![0.0f32; c_out];
    for to in 0..t_out {
        for fo in 0..f_out {
            for co in 0..c_out {
                tmp[co] = y[(co * t_out + to) * f_out + fo];
            }
            let normed = layer_norm_f32(&tmp, norm_w, None, eps);
            for co in 0..c_out {
                out[(co * t_out + to) * f_out + fo] = normed[co].max(0.0);
            }
        }
    }
    let out_mask: Vec<bool> = mask.iter().step_by(2).take(t_out).copied().collect();
    (out, t_out, f_out, out_mask)
}

/// Exact chunked local attention with relative position bias matching `Gemma4AudioAttention`.
#[allow(clippy::too_many_arguments)]
fn audio_chunked_attention_f32(
    qs: &[Vec<f32>],
    ks: &[Vec<f32>],
    vs: &[Vec<f32>],
    rel_k: &[Vec<f32>],
    per_dim_scale: &[f32],
    valid_mask: &[bool],
    cfg: &Gemma4AudioConfig,
) -> Vec<Vec<f32>> {
    let seq_len = qs.len();
    let n_heads = cfg.num_attention_heads;
    let hd = cfg.head_dim;
    let h_dim = n_heads * hd;
    let chunk_size = cfg.attention_chunk_size;
    let max_past = cfg.attention_context_left.saturating_sub(1);
    let max_future = cfg.attention_context_right;
    let ctx_size = cfg.context_size();
    let pos_len = rel_k.len(); // context_size / 2 + 1
    let q_scale = (hd as f32).p_powf(-0.5) / std::f32::consts::LN_2;
    let k_scale = (1.0f32 + std::f32::consts::E).p_ln() / std::f32::consts::LN_2;
    let softcap = cfg.attention_logit_cap;
    let inv_logit = cfg.attention_invalid_logits_value;

    let mut q_scaled = vec![vec![0.0f32; h_dim]; seq_len];
    let mut k_scaled = vec![vec![0.0f32; h_dim]; seq_len];
    let pds: Vec<f32> = per_dim_scale
        .iter()
        .map(|&v| q_scale * softplus_f32(v))
        .collect();
    for t in 0..seq_len {
        for head in 0..n_heads {
            let base = head * hd;
            for d in 0..hd {
                q_scaled[t][base + d] = qs[t][base + d] * pds[d];
                k_scaled[t][base + d] = ks[t][base + d] * k_scale;
            }
        }
    }

    let num_blocks = seq_len.div_ceil(chunk_size);
    let mut out = vec![vec![0.0f32; h_dim]; seq_len];
    let mut bd_raw = vec![0.0f32; chunk_size * pos_len];
    let mut bd_pad = vec![0.0f32; chunk_size * (ctx_size + 1)];

    for head in 0..n_heads {
        let base = head * hd;
        for b in 0..num_blocks {
            let b0 = b * chunk_size;
            // Compute matrix_bd [chunk_size, pos_len] and apply _rel_shift -> [chunk_size, ctx_size]
            for i in 0..chunk_size {
                let tq = b0 + i;
                for p in 0..pos_len {
                    let mut dot = 0.0f32;
                    if tq < seq_len {
                        let qh = &q_scaled[tq][base..base + hd];
                        let rk = &rel_k[p][base..base + hd];
                        for d in 0..hd {
                            dot += qh[d] * rk[d];
                        }
                    }
                    bd_raw[i * pos_len + p] = dot;
                }
            }
            bd_pad.fill(0.0);
            for i in 0..chunk_size {
                bd_pad[i * (ctx_size + 1)..i * (ctx_size + 1) + pos_len]
                    .copy_from_slice(&bd_raw[i * pos_len..(i + 1) * pos_len]);
            }

            for i in 0..chunk_size {
                let tq = b0 + i;
                if tq >= seq_len {
                    continue;
                }
                let qh = &q_scaled[tq][base..base + hd];
                let mut scores = vec![inv_logit; ctx_size];
                let mut max_s = f32::NEG_INFINITY;
                for c in 0..ctx_size {
                    let tk_signed = (b0 as isize) - (max_past as isize) + (c as isize);
                    let mut ac = 0.0f32;
                    if tk_signed >= 0 && (tk_signed as usize) < seq_len {
                        let kh = &k_scaled[tk_signed as usize][base..base + hd];
                        for d in 0..hd {
                            ac += qh[d] * kh[d];
                        }
                    }
                    let bd = bd_pad[i * ctx_size + c];
                    let mut w = softcap * ((ac + bd) / softcap).p_tanh();
                    let rel = (tq as isize) - tk_signed;
                    let left_ok = rel >= 0 && rel < (max_past as isize);
                    let right_ok = rel < 0 && (-rel) < (max_future as isize);
                    let in_window = tk_signed >= 0
                        && (tk_signed as usize) < seq_len
                        && valid_mask[tk_signed as usize]
                        && (left_ok || right_ok);
                    if !in_window {
                        w = inv_logit;
                    }
                    scores[c] = w;
                    if w > max_s {
                        max_s = w;
                    }
                }
                let mut sum = 0.0f64;
                for s in &mut scores {
                    let e = f64::from(*s - max_s).p_exp();
                    *s = e as f32;
                    sum += e;
                }
                let inv = (1.0 / sum.max(1e-30)) as f32;
                let dst = &mut out[tq][base..base + hd];
                for (c, &sc) in scores.iter().enumerate() {
                    let tk_signed = (b0 as isize) - (max_past as isize) + (c as isize);
                    if tk_signed >= 0 && (tk_signed as usize) < seq_len {
                        let w = sc * inv;
                        let vh = &vs[tk_signed as usize][base..base + hd];
                        for d in 0..hd {
                            dst[d] += w * vh[d];
                        }
                    }
                }
            }
        }
    }
    out
}

/// Causal depthwise Conv1d (`kernel_size = k`, `left_pad = k - 1`, `bias = None`).
fn causal_depthwise_conv1d_f32(xs: &[Vec<f32>], w: &[f32], h: usize, k: usize) -> Vec<Vec<f32>> {
    let seq_len = xs.len();
    let left_pad = k.saturating_sub(1);
    let mut out = vec![vec![0.0f32; h]; seq_len];
    for (t, out_t) in out.iter_mut().enumerate() {
        for (c, out_tc) in out_t.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            let w_c = &w[c * k..(c + 1) * k];
            for (ki, &wk) in w_c.iter().enumerate() {
                let src_t = (t as isize) - (left_pad as isize) + (ki as isize);
                if src_t >= 0 && (src_t as usize) < seq_len {
                    acc += xs[src_t as usize][c] * wk;
                }
            }
            *out_tc = acc;
        }
    }
    out
}

fn glu_vecs(xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
    xs.iter()
        .map(|row| {
            let half = row.len() / 2;
            let mut o = Vec::with_capacity(half);
            for i in 0..half {
                let sig = 1.0 / (1.0 + (-row[half + i]).p_exp());
                o.push(row[i] * sig);
            }
            o
        })
        .collect()
}

/// Deterministic synthetic log-mel spectrogram `[t_frames, 128]` for audio tower calibration.
pub fn synthetic_audio_calib_mel(t_frames: usize) -> (Vec<f32>, Vec<bool>) {
    let f_bins = 128usize;
    let mut mel = Vec::with_capacity(t_frames * f_bins);
    let mut st = 0x9e3779b97f4a7c15u64;
    for t in 0..t_frames {
        let tf = (t as f32) * 0.08;
        for f in 0..f_bins {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            let u = (((st >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0;
            let formant = (tf + (f as f32) * 0.15).p_sin() * 2.0 - 3.5;
            mel.push(formant + 0.6 * u);
        }
    }
    (mel, vec![true; t_frames])
}

/// Exact FP32 forward pass of `Gemma4AudioModel` + `embed_audio` matching `transformers==5.27.1`.
pub fn forward_gemma4_audio_fp32(
    src: &dyn Gemma4WeightSource,
    cfg: &Gemma4AudioConfig,
    mel_flat: &[f32],
    t_frames: usize,
    mask: &[bool],
) -> Result<(Vec<Vec<f32>>, Vec<bool>)> {
    let h = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    let gclip = cfg.gradient_clipping;
    let res_w = cfg.residual_weight;

    let (_, c0_w) =
        src.read_tensor_f32("model.audio_tower.subsample_conv_projection.layer0.conv.weight")?;
    let (_, n0_w) =
        src.read_tensor_f32("model.audio_tower.subsample_conv_projection.layer0.norm.weight")?;
    let (_, c1_w) =
        src.read_tensor_f32("model.audio_tower.subsample_conv_projection.layer1.conv.weight")?;
    let (_, n1_w) =
        src.read_tensor_f32("model.audio_tower.subsample_conv_projection.layer1.norm.weight")?;
    let (_, inp_w) = src
        .read_tensor_f32("model.audio_tower.subsample_conv_projection.input_proj_linear.weight")?;

    let (x1, t1, f1, m1) = subsample_conv2d_layer(
        mel_flat,
        1,
        t_frames,
        128,
        mask,
        &c0_w,
        cfg.subsampling_conv_channels[0],
        &n0_w,
        eps,
    );
    let (x2, t2, f2, m2) = subsample_conv2d_layer(
        &x1,
        cfg.subsampling_conv_channels[0],
        t1,
        f1,
        &m1,
        &c1_w,
        cfg.subsampling_conv_channels[1],
        &n1_w,
        eps,
    );
    let c2 = cfg.subsampling_conv_channels[1];
    let proj_in_dim = f2 * c2;
    let mut sub_flat = vec![vec![0.0f32; proj_in_dim]; t2];
    for t in 0..t2 {
        for f in 0..f2 {
            for c in 0..c2 {
                sub_flat[t][f * c2 + c] = x2[(c * t2 + t) * f2 + f];
            }
        }
    }
    let mut hidden = matmul_batch_f32(&sub_flat, &inp_w, h, proj_in_dim);
    let pos_enc = audio_rel_pos_encoding(cfg);

    for l in 0..cfg.num_hidden_layers {
        let lp = format!("model.audio_tower.layers.{l}");
        let read_cl = |sub: &str| -> Result<(Vec<f32>, ClipBounds)> {
            let base = format!("{lp}.{sub}");
            let wkey = if src.has_tensor(&format!("{base}.linear.weight")) {
                format!("{base}.linear.weight")
            } else {
                format!("{base}.weight")
            };
            let (_, w) = src.read_tensor_f32(&wkey)?;
            let cb = read_clip_bounds(src, &base, cfg.use_clipped_linears)?;
            Ok((w, cb))
        };

        // FFW 1
        let (_, f1_pre) =
            src.read_tensor_f32(&format!("{lp}.feed_forward1.pre_layer_norm.weight"))?;
        let (_, f1_post) =
            src.read_tensor_f32(&format!("{lp}.feed_forward1.post_layer_norm.weight"))?;
        let (f1_w1, f1_cb1) = read_cl("feed_forward1.ffw_layer_1")?;
        let (f1_w2, f1_cb2) = read_cl("feed_forward1.ffw_layer_2")?;
        let f1_in: Vec<Vec<f32>> = hidden
            .iter()
            .map(|r| {
                let cl: Vec<f32> = r.iter().map(|&v| v.clamp(-gclip, gclip)).collect();
                rms_norm_f32(&cl, &f1_pre, eps)
            })
            .collect();
        let f1_h = clamp_vecs(
            &matmul_batch_f32(
                &clamp_vecs(&f1_in, f1_cb1.in_min, f1_cb1.in_max),
                &f1_w1,
                4 * h,
                h,
            ),
            f1_cb1.out_min,
            f1_cb1.out_max,
        );
        let f1_act: Vec<Vec<f32>> = f1_h
            .iter()
            .map(|r| r.iter().map(|&v| silu_f32(v)).collect())
            .collect();
        let f1_o = clamp_vecs(
            &matmul_batch_f32(
                &clamp_vecs(&f1_act, f1_cb2.in_min, f1_cb2.in_max),
                &f1_w2,
                h,
                4 * h,
            ),
            f1_cb2.out_min,
            f1_cb2.out_max,
        );
        for (hv, ov) in hidden.iter_mut().zip(f1_o.iter()) {
            let cl: Vec<f32> = ov.iter().map(|&v| v.clamp(-gclip, gclip)).collect();
            let on = rms_norm_f32(&cl, &f1_post, eps);
            for (a, &b) in hv.iter_mut().zip(on.iter()) {
                *a += b * res_w;
            }
        }

        // Self-Attention
        let (_, pre_a) = src.read_tensor_f32(&format!("{lp}.norm_pre_attn.weight"))?;
        let (_, post_a) = src.read_tensor_f32(&format!("{lp}.norm_post_attn.weight"))?;
        let (qw, qcb) = read_cl("self_attn.q_proj")?;
        let (kw, kcb) = read_cl("self_attn.k_proj")?;
        let (vw, vcb) = read_cl("self_attn.v_proj")?;
        let (pw, pcb) = read_cl("self_attn.post")?;
        let (_, rk_w) = src.read_tensor_f32(&format!("{lp}.self_attn.relative_k_proj.weight"))?;
        let (_, pds) = src.read_tensor_f32(&format!("{lp}.self_attn.per_dim_scale"))?;
        let rel_k = matmul_batch_f32(&pos_enc, &rk_w, h, h);

        let a_in: Vec<Vec<f32>> = hidden
            .iter()
            .map(|r| {
                let cl: Vec<f32> = r.iter().map(|&v| v.clamp(-gclip, gclip)).collect();
                rms_norm_f32(&cl, &pre_a, eps)
            })
            .collect();
        let qs = clamp_vecs(
            &matmul_batch_f32(&clamp_vecs(&a_in, qcb.in_min, qcb.in_max), &qw, h, h),
            qcb.out_min,
            qcb.out_max,
        );
        let ks = clamp_vecs(
            &matmul_batch_f32(&clamp_vecs(&a_in, kcb.in_min, kcb.in_max), &kw, h, h),
            kcb.out_min,
            kcb.out_max,
        );
        let vs = clamp_vecs(
            &matmul_batch_f32(&clamp_vecs(&a_in, vcb.in_min, vcb.in_max), &vw, h, h),
            vcb.out_min,
            vcb.out_max,
        );
        let ctx = audio_chunked_attention_f32(&qs, &ks, &vs, &rel_k, &pds, &m2, cfg);
        let ao = clamp_vecs(
            &matmul_batch_f32(&clamp_vecs(&ctx, pcb.in_min, pcb.in_max), &pw, h, h),
            pcb.out_min,
            pcb.out_max,
        );
        for (hv, ov) in hidden.iter_mut().zip(ao.iter()) {
            let cl: Vec<f32> = ov.iter().map(|&v| v.clamp(-gclip, gclip)).collect();
            let on = rms_norm_f32(&cl, &post_a, eps);
            for (a, &b) in hv.iter_mut().zip(on.iter()) {
                *a += b;
            }
        }

        // LightConv1d
        let (_, lc_pre) = src.read_tensor_f32(&format!("{lp}.lconv1d.pre_layer_norm.weight"))?;
        let (_, lc_cn) = src.read_tensor_f32(&format!("{lp}.lconv1d.conv_norm.weight"))?;
        let (_, lc_dw) = src.read_tensor_f32(&format!("{lp}.lconv1d.depthwise_conv1d.weight"))?;
        let (lc_sw, lc_scb) = read_cl("lconv1d.linear_start")?;
        let (lc_ew, lc_ecb) = read_cl("lconv1d.linear_end")?;
        let lc_in: Vec<Vec<f32>> = hidden
            .iter()
            .map(|r| rms_norm_f32(r, &lc_pre, eps))
            .collect();
        let lc_s = clamp_vecs(
            &matmul_batch_f32(
                &clamp_vecs(&lc_in, lc_scb.in_min, lc_scb.in_max),
                &lc_sw,
                2 * h,
                h,
            ),
            lc_scb.out_min,
            lc_scb.out_max,
        );
        let lc_g = glu_vecs(&lc_s);
        let lc_c = causal_depthwise_conv1d_f32(&lc_g, &lc_dw, h, cfg.conv_kernel_size);
        let lc_a: Vec<Vec<f32>> = lc_c
            .iter()
            .map(|r| {
                let cl: Vec<f32> = r.iter().map(|&v| v.clamp(-gclip, gclip)).collect();
                rms_norm_f32(&cl, &lc_cn, eps)
                    .into_iter()
                    .map(silu_f32)
                    .collect()
            })
            .collect();
        let lc_o = clamp_vecs(
            &matmul_batch_f32(
                &clamp_vecs(&lc_a, lc_ecb.in_min, lc_ecb.in_max),
                &lc_ew,
                h,
                h,
            ),
            lc_ecb.out_min,
            lc_ecb.out_max,
        );
        for (hv, ov) in hidden.iter_mut().zip(lc_o.iter()) {
            for (a, &b) in hv.iter_mut().zip(ov.iter()) {
                *a += b;
            }
        }

        // FFW 2
        let (_, f2_pre) =
            src.read_tensor_f32(&format!("{lp}.feed_forward2.pre_layer_norm.weight"))?;
        let (_, f2_post) =
            src.read_tensor_f32(&format!("{lp}.feed_forward2.post_layer_norm.weight"))?;
        let (f2_w1, f2_cb1) = read_cl("feed_forward2.ffw_layer_1")?;
        let (f2_w2, f2_cb2) = read_cl("feed_forward2.ffw_layer_2")?;
        let f2_in: Vec<Vec<f32>> = hidden
            .iter()
            .map(|r| {
                let cl: Vec<f32> = r.iter().map(|&v| v.clamp(-gclip, gclip)).collect();
                rms_norm_f32(&cl, &f2_pre, eps)
            })
            .collect();
        let f2_h = clamp_vecs(
            &matmul_batch_f32(
                &clamp_vecs(&f2_in, f2_cb1.in_min, f2_cb1.in_max),
                &f2_w1,
                4 * h,
                h,
            ),
            f2_cb1.out_min,
            f2_cb1.out_max,
        );
        let f2_act: Vec<Vec<f32>> = f2_h
            .iter()
            .map(|r| r.iter().map(|&v| silu_f32(v)).collect())
            .collect();
        let f2_o = clamp_vecs(
            &matmul_batch_f32(
                &clamp_vecs(&f2_act, f2_cb2.in_min, f2_cb2.in_max),
                &f2_w2,
                h,
                4 * h,
            ),
            f2_cb2.out_min,
            f2_cb2.out_max,
        );
        for (hv, ov) in hidden.iter_mut().zip(f2_o.iter()) {
            let cl: Vec<f32> = ov.iter().map(|&v| v.clamp(-gclip, gclip)).collect();
            let on = rms_norm_f32(&cl, &f2_post, eps);
            for (a, &b) in hv.iter_mut().zip(on.iter()) {
                *a += b * res_w;
            }
        }

        // norm_out
        let (_, n_out) = src.read_tensor_f32(&format!("{lp}.norm_out.weight"))?;
        for hv in &mut hidden {
            let cl: Vec<f32> = hv.iter().map(|&v| v.clamp(-gclip, gclip)).collect();
            *hv = rms_norm_f32(&cl, &n_out, eps);
        }
    }

    // output_proj (+ bias) -> RMSNorm(no scale) -> embed_audio.embedding_projection
    let (_, op_w) = src.read_tensor_f32("model.audio_tower.output_proj.weight")?;
    let (_, op_b) = src.read_tensor_f32("model.audio_tower.output_proj.bias")?;
    let mut ap = matmul_batch_f32(&hidden, &op_w, cfg.output_proj_dims, h);
    for row in &mut ap {
        for (a, &b) in row.iter_mut().zip(op_b.iter()) {
            *a += b;
        }
    }
    let normed: Vec<Vec<f32>> = ap.iter().map(|r| rms_norm_no_scale_f32(r, eps)).collect();
    let (_, emb_w) = src.read_tensor_f32("model.embed_audio.embedding_projection.weight")?;
    let out = matmul_batch_f32(&normed, &emb_w, cfg.text_hidden_size, cfg.output_proj_dims);
    Ok((out, m2))
}

/// Compile Gemma 4 Audio Conformer (`E2B` / `E4B`) to a verified W8A8 `.n40pack` sidecar bundle.
pub fn compile_gemma4_audio_to_n40pack(
    src: &dyn Gemma4WeightSource,
    cfg: &Gemma4AudioConfig,
    opts: &CompileGemma4MmOptions,
) -> Result<(Vec<u8>, CompileGemma4MmSummary)> {
    let (calib_mel, calib_mask) = synthetic_audio_calib_mel(192);
    let t_frames = 192usize;
    let h = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    let gclip = cfg.gradient_clipping;
    let res_w = cfg.residual_weight;
    let hblk = opts.hadamard_max_block;

    let mut builder = N40PackBuilder::new(cfg.model_name.clone());
    let mut components = Vec::new();
    let mut quant_layers = Vec::new();
    let mut total_subgraphs = 0usize;
    let mut host_tensors = 0usize;
    let mut total_npu_weight_bytes = 0u64;

    let cfg_bytes = serde_json::to_vec_pretty(cfg).map_err(|e| EmitError::Other(e.to_string()))?;
    builder
        .add_config("gemma4_mm_config.json", &cfg_bytes)
        .map_err(|e| EmitError::Other(e.to_string()))?;
    if hblk > 1 {
        if !hblk.is_power_of_two() {
            return Err(EmitError::Other(format!(
                "invalid hadamard_max_block {hblk}: must be 0 or a power of 2 >= 2"
            )));
        }
        builder.require_hadamard_rotation();
        builder
            .add_host_tensor(
                "hadamard_max_block",
                HostTensorDtype::Fp32,
                vec![1],
                &f32_slice_to_le_bytes(&[hblk as f32]),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        host_tensors += 1;
    }

    let add_host_f32 =
        |b: &mut N40PackBuilder, name: &str, v: &[f32], cnt: &mut usize| -> Result<()> {
            b.add_host_tensor(
                name,
                HostTensorDtype::Fp32,
                vec![v.len() as u64],
                &f32_slice_to_le_bytes(v),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
            *cnt += 1;
            Ok(())
        };

    // 1. Subsampling Conv2d (tiny host weights) + input_proj_linear (NPU W8A8)
    let (_, c0_w) =
        src.read_tensor_f32("model.audio_tower.subsample_conv_projection.layer0.conv.weight")?;
    let (_, n0_w) =
        src.read_tensor_f32("model.audio_tower.subsample_conv_projection.layer0.norm.weight")?;
    let (_, c1_w) =
        src.read_tensor_f32("model.audio_tower.subsample_conv_projection.layer1.conv.weight")?;
    let (_, n1_w) =
        src.read_tensor_f32("model.audio_tower.subsample_conv_projection.layer1.norm.weight")?;
    let (_, inp_w) = src
        .read_tensor_f32("model.audio_tower.subsample_conv_projection.input_proj_linear.weight")?;

    add_host_f32(&mut builder, "aud_sub_c0_w", &c0_w, &mut host_tensors)?;
    add_host_f32(&mut builder, "aud_sub_n0_w", &n0_w, &mut host_tensors)?;
    add_host_f32(&mut builder, "aud_sub_c1_w", &c1_w, &mut host_tensors)?;
    add_host_f32(&mut builder, "aud_sub_n1_w", &n1_w, &mut host_tensors)?;

    let (x1, t1, f1, m1) = subsample_conv2d_layer(
        &calib_mel,
        1,
        t_frames,
        128,
        &calib_mask,
        &c0_w,
        cfg.subsampling_conv_channels[0],
        &n0_w,
        eps,
    );
    let (x2, t2, f2, m2) = subsample_conv2d_layer(
        &x1,
        cfg.subsampling_conv_channels[0],
        t1,
        f1,
        &m1,
        &c1_w,
        cfg.subsampling_conv_channels[1],
        &n1_w,
        eps,
    );
    let c2 = cfg.subsampling_conv_channels[1];
    let proj_in_dim = f2 * c2;
    let mut sub_flat = vec![vec![0.0f32; proj_in_dim]; t2];
    for t in 0..t2 {
        for f in 0..f2 {
            for c in 0..c2 {
                sub_flat[t][f * c2 + c] = x2[(c * t2 + t) * f2 + f];
            }
        }
    }
    let mut h_fp32 = matmul_batch_f32(&sub_flat, &inp_w, h, proj_in_dim);
    let os_inp = compute_mm_out_scales(&sub_flat, &h_fp32, h, hblk, ClipBounds::default());
    let sh_inp = compile_w8_sharded_proj(
        &mut builder,
        "aud_sub_input_proj",
        "aud_sub_input_proj",
        &inp_w,
        h,
        proj_in_dim,
        &os_inp,
        opts,
        &mut components,
        &mut quant_layers,
        &mut total_subgraphs,
        &mut total_npu_weight_bytes,
    )?;
    let mut h_sim = run_sim_shards(&sh_inp, &sub_flat, hblk);

    let pos_enc = audio_rel_pos_encoding(cfg);

    // 2. 12 Conformer layers
    for l in 0..cfg.num_hidden_layers {
        let lp = format!("model.audio_tower.layers.{l}");
        let read_cl = |sub: &str| -> Result<(Vec<f32>, ClipBounds)> {
            let base = format!("{lp}.{sub}");
            let wkey = if src.has_tensor(&format!("{base}.linear.weight")) {
                format!("{base}.linear.weight")
            } else {
                format!("{base}.weight")
            };
            let (_, w) = src.read_tensor_f32(&wkey)?;
            let cb = read_clip_bounds(src, &base, cfg.use_clipped_linears)?;
            Ok((w, cb))
        };

        let (_, f1_pre) =
            src.read_tensor_f32(&format!("{lp}.feed_forward1.pre_layer_norm.weight"))?;
        let (_, f1_post) =
            src.read_tensor_f32(&format!("{lp}.feed_forward1.post_layer_norm.weight"))?;
        let (f1_w1, f1_cb1) = read_cl("feed_forward1.ffw_layer_1")?;
        let (f1_w2, f1_cb2) = read_cl("feed_forward1.ffw_layer_2")?;
        let (_, pre_a) = src.read_tensor_f32(&format!("{lp}.norm_pre_attn.weight"))?;
        let (_, post_a) = src.read_tensor_f32(&format!("{lp}.norm_post_attn.weight"))?;
        let (qw, qcb) = read_cl("self_attn.q_proj")?;
        let (kw, kcb) = read_cl("self_attn.k_proj")?;
        let (vw, vcb) = read_cl("self_attn.v_proj")?;
        let (pw, pcb) = read_cl("self_attn.post")?;
        let (_, rk_w) = src.read_tensor_f32(&format!("{lp}.self_attn.relative_k_proj.weight"))?;
        let (_, pds) = src.read_tensor_f32(&format!("{lp}.self_attn.per_dim_scale"))?;
        let (_, lc_pre) = src.read_tensor_f32(&format!("{lp}.lconv1d.pre_layer_norm.weight"))?;
        let (_, lc_cn) = src.read_tensor_f32(&format!("{lp}.lconv1d.conv_norm.weight"))?;
        let (_, lc_dw) = src.read_tensor_f32(&format!("{lp}.lconv1d.depthwise_conv1d.weight"))?;
        let (lc_sw, lc_scb) = read_cl("lconv1d.linear_start")?;
        let (lc_ew, lc_ecb) = read_cl("lconv1d.linear_end")?;
        let (_, f2_pre) =
            src.read_tensor_f32(&format!("{lp}.feed_forward2.pre_layer_norm.weight"))?;
        let (_, f2_post) =
            src.read_tensor_f32(&format!("{lp}.feed_forward2.post_layer_norm.weight"))?;
        let (f2_w1, f2_cb1) = read_cl("feed_forward2.ffw_layer_1")?;
        let (f2_w2, f2_cb2) = read_cl("feed_forward2.ffw_layer_2")?;
        let (_, n_out) = src.read_tensor_f32(&format!("{lp}.norm_out.weight"))?;

        // Precompute constant rel_k = pos_enc @ relative_k_proj^T (only 13 * 1024 floats = 52 KB!)
        let rel_k = matmul_batch_f32(&pos_enc, &rk_w, h, h);
        let rel_k_flat: Vec<f32> = rel_k.iter().flatten().copied().collect();

        add_host_f32(
            &mut builder,
            &format!("aud_l{l:02}_f1_pre"),
            &f1_pre,
            &mut host_tensors,
        )?;
        add_host_f32(
            &mut builder,
            &format!("aud_l{l:02}_f1_post"),
            &f1_post,
            &mut host_tensors,
        )?;
        add_host_f32(
            &mut builder,
            &format!("aud_l{l:02}_pre_attn"),
            &pre_a,
            &mut host_tensors,
        )?;
        add_host_f32(
            &mut builder,
            &format!("aud_l{l:02}_post_attn"),
            &post_a,
            &mut host_tensors,
        )?;
        add_host_f32(
            &mut builder,
            &format!("aud_l{l:02}_rel_k"),
            &rel_k_flat,
            &mut host_tensors,
        )?;
        add_host_f32(
            &mut builder,
            &format!("aud_l{l:02}_pds"),
            &pds,
            &mut host_tensors,
        )?;
        add_host_f32(
            &mut builder,
            &format!("aud_l{l:02}_lc_pre"),
            &lc_pre,
            &mut host_tensors,
        )?;
        add_host_f32(
            &mut builder,
            &format!("aud_l{l:02}_lc_cn"),
            &lc_cn,
            &mut host_tensors,
        )?;
        add_host_f32(
            &mut builder,
            &format!("aud_l{l:02}_lc_dw"),
            &lc_dw,
            &mut host_tensors,
        )?;
        add_host_f32(
            &mut builder,
            &format!("aud_l{l:02}_f2_pre"),
            &f2_pre,
            &mut host_tensors,
        )?;
        add_host_f32(
            &mut builder,
            &format!("aud_l{l:02}_f2_post"),
            &f2_post,
            &mut host_tensors,
        )?;
        add_host_f32(
            &mut builder,
            &format!("aud_l{l:02}_norm_out"),
            &n_out,
            &mut host_tensors,
        )?;

        // 10 clip tuples (40 f32s): f1_1, f1_2, q, k, v, post, lc_s, lc_e, f2_1, f2_2
        let mut clips_40 = Vec::with_capacity(40);
        for cb in [
            f1_cb1, f1_cb2, qcb, kcb, vcb, pcb, lc_scb, lc_ecb, f2_cb1, f2_cb2,
        ] {
            clips_40.extend_from_slice(&cb.to_f32_array());
        }
        add_host_f32(
            &mut builder,
            &format!("aud_l{l:02}_clips"),
            &clips_40,
            &mut host_tensors,
        )?;

        // FFW 1
        let f1_in_fp: Vec<Vec<f32>> = h_fp32
            .iter()
            .map(|r| {
                rms_norm_f32(
                    &r.iter()
                        .map(|&v| v.clamp(-gclip, gclip))
                        .collect::<Vec<_>>(),
                    &f1_pre,
                    eps,
                )
            })
            .collect();
        let f1_in_sim: Vec<Vec<f32>> = h_sim
            .iter()
            .map(|r| {
                rms_norm_f32(
                    &r.iter()
                        .map(|&v| v.clamp(-gclip, gclip))
                        .collect::<Vec<_>>(),
                    &f1_pre,
                    eps,
                )
            })
            .collect();
        let f1_x1 = clamp_vecs(&f1_in_fp, f1_cb1.in_min, f1_cb1.in_max);
        let f1_y1_raw = matmul_batch_f32(&f1_x1, &f1_w1, 4 * h, h);
        let os_f1_1 = compute_mm_out_scales(&f1_x1, &f1_y1_raw, 4 * h, hblk, f1_cb1);
        let sh_f1_1 = compile_w8_sharded_proj(
            &mut builder,
            &format!("aud_l{l:02}_f1_1"),
            "aud_f1_1",
            &f1_w1,
            4 * h,
            h,
            &os_f1_1,
            opts,
            &mut components,
            &mut quant_layers,
            &mut total_subgraphs,
            &mut total_npu_weight_bytes,
        )?;
        let f1_act_fp: Vec<Vec<f32>> = clamp_vecs(&f1_y1_raw, f1_cb1.out_min, f1_cb1.out_max)
            .into_iter()
            .map(|r| r.into_iter().map(silu_f32).collect())
            .collect();
        let f1_act_sim: Vec<Vec<f32>> = clamp_vecs(
            &run_sim_shards(
                &sh_f1_1,
                &clamp_vecs(&f1_in_sim, f1_cb1.in_min, f1_cb1.in_max),
                hblk,
            ),
            f1_cb1.out_min,
            f1_cb1.out_max,
        )
        .into_iter()
        .map(|r| r.into_iter().map(silu_f32).collect())
        .collect();

        let f1_x2 = clamp_vecs(&f1_act_fp, f1_cb2.in_min, f1_cb2.in_max);
        let f1_y2_raw = matmul_batch_f32(&f1_x2, &f1_w2, h, 4 * h);
        let os_f1_2 = compute_mm_out_scales(&f1_x2, &f1_y2_raw, h, hblk, f1_cb2);
        let sh_f1_2 = compile_w8_sharded_proj(
            &mut builder,
            &format!("aud_l{l:02}_f1_2"),
            "aud_f1_2",
            &f1_w2,
            h,
            4 * h,
            &os_f1_2,
            opts,
            &mut components,
            &mut quant_layers,
            &mut total_subgraphs,
            &mut total_npu_weight_bytes,
        )?;
        let f1_o_fp = clamp_vecs(&f1_y2_raw, f1_cb2.out_min, f1_cb2.out_max);
        let f1_o_sim = clamp_vecs(
            &run_sim_shards(
                &sh_f1_2,
                &clamp_vecs(&f1_act_sim, f1_cb2.in_min, f1_cb2.in_max),
                hblk,
            ),
            f1_cb2.out_min,
            f1_cb2.out_max,
        );
        for (hv, ov) in h_fp32.iter_mut().zip(f1_o_fp.iter()) {
            let on = rms_norm_f32(
                &ov.iter()
                    .map(|&v| v.clamp(-gclip, gclip))
                    .collect::<Vec<_>>(),
                &f1_post,
                eps,
            );
            for (a, &b) in hv.iter_mut().zip(on.iter()) {
                *a += b * res_w;
            }
        }
        for (hv, ov) in h_sim.iter_mut().zip(f1_o_sim.iter()) {
            let on = rms_norm_f32(
                &ov.iter()
                    .map(|&v| v.clamp(-gclip, gclip))
                    .collect::<Vec<_>>(),
                &f1_post,
                eps,
            );
            for (a, &b) in hv.iter_mut().zip(on.iter()) {
                *a += b * res_w;
            }
        }

        // Self-Attention
        let a_in_fp: Vec<Vec<f32>> = h_fp32
            .iter()
            .map(|r| {
                rms_norm_f32(
                    &r.iter()
                        .map(|&v| v.clamp(-gclip, gclip))
                        .collect::<Vec<_>>(),
                    &pre_a,
                    eps,
                )
            })
            .collect();
        let a_in_sim: Vec<Vec<f32>> = h_sim
            .iter()
            .map(|r| {
                rms_norm_f32(
                    &r.iter()
                        .map(|&v| v.clamp(-gclip, gclip))
                        .collect::<Vec<_>>(),
                    &pre_a,
                    eps,
                )
            })
            .collect();
        let q_x = clamp_vecs(&a_in_fp, qcb.in_min, qcb.in_max);
        let k_x = clamp_vecs(&a_in_fp, kcb.in_min, kcb.in_max);
        let v_x = clamp_vecs(&a_in_fp, vcb.in_min, vcb.in_max);
        let q_raw = matmul_batch_f32(&q_x, &qw, h, h);
        let k_raw = matmul_batch_f32(&k_x, &kw, h, h);
        let v_raw = matmul_batch_f32(&v_x, &vw, h, h);
        let os_q = compute_mm_out_scales(&q_x, &q_raw, h, hblk, qcb);
        let os_k = compute_mm_out_scales(&k_x, &k_raw, h, hblk, kcb);
        let os_v = compute_mm_out_scales(&v_x, &v_raw, h, hblk, vcb);
        let sh_q = compile_w8_sharded_proj(
            &mut builder,
            &format!("aud_l{l:02}_q_proj"),
            "aud_q_proj",
            &qw,
            h,
            h,
            &os_q,
            opts,
            &mut components,
            &mut quant_layers,
            &mut total_subgraphs,
            &mut total_npu_weight_bytes,
        )?;
        let sh_k = compile_w8_sharded_proj(
            &mut builder,
            &format!("aud_l{l:02}_k_proj"),
            "aud_k_proj",
            &kw,
            h,
            h,
            &os_k,
            opts,
            &mut components,
            &mut quant_layers,
            &mut total_subgraphs,
            &mut total_npu_weight_bytes,
        )?;
        let sh_v = compile_w8_sharded_proj(
            &mut builder,
            &format!("aud_l{l:02}_v_proj"),
            "aud_v_proj",
            &vw,
            h,
            h,
            &os_v,
            opts,
            &mut components,
            &mut quant_layers,
            &mut total_subgraphs,
            &mut total_npu_weight_bytes,
        )?;
        let ctx_fp = audio_chunked_attention_f32(
            &clamp_vecs(&q_raw, qcb.out_min, qcb.out_max),
            &clamp_vecs(&k_raw, kcb.out_min, kcb.out_max),
            &clamp_vecs(&v_raw, vcb.out_min, vcb.out_max),
            &rel_k,
            &pds,
            &m2,
            cfg,
        );
        let ctx_sim = audio_chunked_attention_f32(
            &clamp_vecs(
                &run_sim_shards(&sh_q, &clamp_vecs(&a_in_sim, qcb.in_min, qcb.in_max), hblk),
                qcb.out_min,
                qcb.out_max,
            ),
            &clamp_vecs(
                &run_sim_shards(&sh_k, &clamp_vecs(&a_in_sim, kcb.in_min, kcb.in_max), hblk),
                kcb.out_min,
                kcb.out_max,
            ),
            &clamp_vecs(
                &run_sim_shards(&sh_v, &clamp_vecs(&a_in_sim, vcb.in_min, vcb.in_max), hblk),
                vcb.out_min,
                vcb.out_max,
            ),
            &rel_k,
            &pds,
            &m2,
            cfg,
        );
        let p_x = clamp_vecs(&ctx_fp, pcb.in_min, pcb.in_max);
        let p_raw = matmul_batch_f32(&p_x, &pw, h, h);
        let os_p = compute_mm_out_scales(&p_x, &p_raw, h, hblk, pcb);
        let sh_p = compile_w8_sharded_proj(
            &mut builder,
            &format!("aud_l{l:02}_attn_post"),
            "aud_attn_post",
            &pw,
            h,
            h,
            &os_p,
            opts,
            &mut components,
            &mut quant_layers,
            &mut total_subgraphs,
            &mut total_npu_weight_bytes,
        )?;
        let ao_fp = clamp_vecs(&p_raw, pcb.out_min, pcb.out_max);
        let ao_sim = clamp_vecs(
            &run_sim_shards(&sh_p, &clamp_vecs(&ctx_sim, pcb.in_min, pcb.in_max), hblk),
            pcb.out_min,
            pcb.out_max,
        );
        for (hv, ov) in h_fp32.iter_mut().zip(ao_fp.iter()) {
            let on = rms_norm_f32(
                &ov.iter()
                    .map(|&v| v.clamp(-gclip, gclip))
                    .collect::<Vec<_>>(),
                &post_a,
                eps,
            );
            for (a, &b) in hv.iter_mut().zip(on.iter()) {
                *a += b;
            }
        }
        for (hv, ov) in h_sim.iter_mut().zip(ao_sim.iter()) {
            let on = rms_norm_f32(
                &ov.iter()
                    .map(|&v| v.clamp(-gclip, gclip))
                    .collect::<Vec<_>>(),
                &post_a,
                eps,
            );
            for (a, &b) in hv.iter_mut().zip(on.iter()) {
                *a += b;
            }
        }

        // LightConv1d
        let lc_in_fp: Vec<Vec<f32>> = h_fp32
            .iter()
            .map(|r| rms_norm_f32(r, &lc_pre, eps))
            .collect();
        let lc_in_sim: Vec<Vec<f32>> = h_sim
            .iter()
            .map(|r| rms_norm_f32(r, &lc_pre, eps))
            .collect();
        let lcs_x = clamp_vecs(&lc_in_fp, lc_scb.in_min, lc_scb.in_max);
        let lcs_raw = matmul_batch_f32(&lcs_x, &lc_sw, 2 * h, h);
        let os_lcs = compute_mm_out_scales(&lcs_x, &lcs_raw, 2 * h, hblk, lc_scb);
        let sh_lcs = compile_w8_sharded_proj(
            &mut builder,
            &format!("aud_l{l:02}_lc_start"),
            "aud_lc_start",
            &lc_sw,
            2 * h,
            h,
            &os_lcs,
            opts,
            &mut components,
            &mut quant_layers,
            &mut total_subgraphs,
            &mut total_npu_weight_bytes,
        )?;
        let lc_c_fp = causal_depthwise_conv1d_f32(
            &glu_vecs(&clamp_vecs(&lcs_raw, lc_scb.out_min, lc_scb.out_max)),
            &lc_dw,
            h,
            cfg.conv_kernel_size,
        );
        let lc_c_sim = causal_depthwise_conv1d_f32(
            &glu_vecs(&clamp_vecs(
                &run_sim_shards(
                    &sh_lcs,
                    &clamp_vecs(&lc_in_sim, lc_scb.in_min, lc_scb.in_max),
                    hblk,
                ),
                lc_scb.out_min,
                lc_scb.out_max,
            )),
            &lc_dw,
            h,
            cfg.conv_kernel_size,
        );
        let lc_a_fp: Vec<Vec<f32>> = lc_c_fp
            .iter()
            .map(|r| {
                rms_norm_f32(
                    &r.iter()
                        .map(|&v| v.clamp(-gclip, gclip))
                        .collect::<Vec<_>>(),
                    &lc_cn,
                    eps,
                )
                .into_iter()
                .map(silu_f32)
                .collect()
            })
            .collect();
        let lc_a_sim: Vec<Vec<f32>> = lc_c_sim
            .iter()
            .map(|r| {
                rms_norm_f32(
                    &r.iter()
                        .map(|&v| v.clamp(-gclip, gclip))
                        .collect::<Vec<_>>(),
                    &lc_cn,
                    eps,
                )
                .into_iter()
                .map(silu_f32)
                .collect()
            })
            .collect();
        let lce_x = clamp_vecs(&lc_a_fp, lc_ecb.in_min, lc_ecb.in_max);
        let lce_raw = matmul_batch_f32(&lce_x, &lc_ew, h, h);
        let os_lce = compute_mm_out_scales(&lce_x, &lce_raw, h, hblk, lc_ecb);
        let sh_lce = compile_w8_sharded_proj(
            &mut builder,
            &format!("aud_l{l:02}_lc_end"),
            "aud_lc_end",
            &lc_ew,
            h,
            h,
            &os_lce,
            opts,
            &mut components,
            &mut quant_layers,
            &mut total_subgraphs,
            &mut total_npu_weight_bytes,
        )?;
        let lco_fp = clamp_vecs(&lce_raw, lc_ecb.out_min, lc_ecb.out_max);
        let lco_sim = clamp_vecs(
            &run_sim_shards(
                &sh_lce,
                &clamp_vecs(&lc_a_sim, lc_ecb.in_min, lc_ecb.in_max),
                hblk,
            ),
            lc_ecb.out_min,
            lc_ecb.out_max,
        );
        for (hv, ov) in h_fp32.iter_mut().zip(lco_fp.iter()) {
            for (a, &b) in hv.iter_mut().zip(ov.iter()) {
                *a += b;
            }
        }
        for (hv, ov) in h_sim.iter_mut().zip(lco_sim.iter()) {
            for (a, &b) in hv.iter_mut().zip(ov.iter()) {
                *a += b;
            }
        }

        // FFW 2
        let f2_in_fp: Vec<Vec<f32>> = h_fp32
            .iter()
            .map(|r| {
                rms_norm_f32(
                    &r.iter()
                        .map(|&v| v.clamp(-gclip, gclip))
                        .collect::<Vec<_>>(),
                    &f2_pre,
                    eps,
                )
            })
            .collect();
        let f2_in_sim: Vec<Vec<f32>> = h_sim
            .iter()
            .map(|r| {
                rms_norm_f32(
                    &r.iter()
                        .map(|&v| v.clamp(-gclip, gclip))
                        .collect::<Vec<_>>(),
                    &f2_pre,
                    eps,
                )
            })
            .collect();
        let f2_x1 = clamp_vecs(&f2_in_fp, f2_cb1.in_min, f2_cb1.in_max);
        let f2_y1_raw = matmul_batch_f32(&f2_x1, &f2_w1, 4 * h, h);
        let os_f2_1 = compute_mm_out_scales(&f2_x1, &f2_y1_raw, 4 * h, hblk, f2_cb1);
        let sh_f2_1 = compile_w8_sharded_proj(
            &mut builder,
            &format!("aud_l{l:02}_f2_1"),
            "aud_f2_1",
            &f2_w1,
            4 * h,
            h,
            &os_f2_1,
            opts,
            &mut components,
            &mut quant_layers,
            &mut total_subgraphs,
            &mut total_npu_weight_bytes,
        )?;
        let f2_act_fp: Vec<Vec<f32>> = clamp_vecs(&f2_y1_raw, f2_cb1.out_min, f2_cb1.out_max)
            .into_iter()
            .map(|r| r.into_iter().map(silu_f32).collect())
            .collect();
        let f2_act_sim: Vec<Vec<f32>> = clamp_vecs(
            &run_sim_shards(
                &sh_f2_1,
                &clamp_vecs(&f2_in_sim, f2_cb1.in_min, f2_cb1.in_max),
                hblk,
            ),
            f2_cb1.out_min,
            f2_cb1.out_max,
        )
        .into_iter()
        .map(|r| r.into_iter().map(silu_f32).collect())
        .collect();

        let f2_x2 = clamp_vecs(&f2_act_fp, f2_cb2.in_min, f2_cb2.in_max);
        let f2_y2_raw = matmul_batch_f32(&f2_x2, &f2_w2, h, 4 * h);
        let os_f2_2 = compute_mm_out_scales(&f2_x2, &f2_y2_raw, h, hblk, f2_cb2);
        let sh_f2_2 = compile_w8_sharded_proj(
            &mut builder,
            &format!("aud_l{l:02}_f2_2"),
            "aud_f2_2",
            &f2_w2,
            h,
            4 * h,
            &os_f2_2,
            opts,
            &mut components,
            &mut quant_layers,
            &mut total_subgraphs,
            &mut total_npu_weight_bytes,
        )?;
        let f2_o_fp = clamp_vecs(&f2_y2_raw, f2_cb2.out_min, f2_cb2.out_max);
        let f2_o_sim = clamp_vecs(
            &run_sim_shards(
                &sh_f2_2,
                &clamp_vecs(&f2_act_sim, f2_cb2.in_min, f2_cb2.in_max),
                hblk,
            ),
            f2_cb2.out_min,
            f2_cb2.out_max,
        );
        for (hv, ov) in h_fp32.iter_mut().zip(f2_o_fp.iter()) {
            let on = rms_norm_f32(
                &ov.iter()
                    .map(|&v| v.clamp(-gclip, gclip))
                    .collect::<Vec<_>>(),
                &f2_post,
                eps,
            );
            for (a, &b) in hv.iter_mut().zip(on.iter()) {
                *a += b * res_w;
            }
        }
        for (hv, ov) in h_sim.iter_mut().zip(f2_o_sim.iter()) {
            let on = rms_norm_f32(
                &ov.iter()
                    .map(|&v| v.clamp(-gclip, gclip))
                    .collect::<Vec<_>>(),
                &f2_post,
                eps,
            );
            for (a, &b) in hv.iter_mut().zip(on.iter()) {
                *a += b * res_w;
            }
        }

        // norm_out
        for hv in &mut h_fp32 {
            *hv = rms_norm_f32(
                &hv.iter()
                    .map(|&v| v.clamp(-gclip, gclip))
                    .collect::<Vec<_>>(),
                &n_out,
                eps,
            );
        }
        for hv in &mut h_sim {
            *hv = rms_norm_f32(
                &hv.iter()
                    .map(|&v| v.clamp(-gclip, gclip))
                    .collect::<Vec<_>>(),
                &n_out,
                eps,
            );
        }
    }

    // 3. output_proj (+ host bias) + embed_audio projection
    let (_, op_w) = src.read_tensor_f32("model.audio_tower.output_proj.weight")?;
    let (_, op_b) = src.read_tensor_f32("model.audio_tower.output_proj.bias")?;
    add_host_f32(
        &mut builder,
        "aud_output_proj_bias",
        &op_b,
        &mut host_tensors,
    )?;

    let op_fp_raw = matmul_batch_f32(&h_fp32, &op_w, cfg.output_proj_dims, h);
    let os_op = compute_mm_out_scales(
        &h_fp32,
        &op_fp_raw,
        cfg.output_proj_dims,
        hblk,
        ClipBounds::default(),
    );
    let sh_op = compile_w8_sharded_proj(
        &mut builder,
        "aud_output_proj",
        "aud_output_proj",
        &op_w,
        cfg.output_proj_dims,
        h,
        &os_op,
        opts,
        &mut components,
        &mut quant_layers,
        &mut total_subgraphs,
        &mut total_npu_weight_bytes,
    )?;
    let mut op_fp = op_fp_raw;
    let mut op_sim = run_sim_shards(&sh_op, &h_sim, hblk);
    for row in &mut op_fp {
        for (a, &b) in row.iter_mut().zip(op_b.iter()) {
            *a += b;
        }
    }
    for row in &mut op_sim {
        for (a, &b) in row.iter_mut().zip(op_b.iter()) {
            *a += b;
        }
    }

    let norm_fp: Vec<Vec<f32>> = op_fp
        .iter()
        .map(|r| rms_norm_no_scale_f32(r, eps))
        .collect();
    let norm_sim: Vec<Vec<f32>> = op_sim
        .iter()
        .map(|r| rms_norm_no_scale_f32(r, eps))
        .collect();
    let (_, emb_w) = src.read_tensor_f32("model.embed_audio.embedding_projection.weight")?;
    let out_fp = matmul_batch_f32(&norm_fp, &emb_w, cfg.text_hidden_size, cfg.output_proj_dims);
    let os_emb = compute_mm_out_scales(
        &norm_fp,
        &out_fp,
        cfg.text_hidden_size,
        hblk,
        ClipBounds::default(),
    );
    let sh_emb = compile_w8_sharded_proj(
        &mut builder,
        "aud_embed_proj",
        "aud_embed_proj",
        &emb_w,
        cfg.text_hidden_size,
        cfg.output_proj_dims,
        &os_emb,
        opts,
        &mut components,
        &mut quant_layers,
        &mut total_subgraphs,
        &mut total_npu_weight_bytes,
    )?;
    let out_sim = run_sim_shards(&sh_emb, &norm_sim, hblk);

    let flat_fp: Vec<f32> = out_fp.into_iter().flatten().collect();
    let flat_sim: Vec<f32> = out_sim.into_iter().flatten().collect();
    let cos = cosine_f32(&flat_fp, &flat_sim);

    let pack_bytes = finish_mm_bundle(
        builder,
        &format!("{}-audio", cfg.model_name),
        cfg.hidden_size,
        cfg.num_hidden_layers,
        components,
        quant_layers,
        "mel_features",
        "audio_soft_tokens",
        opts.prefill_batch > 1,
    )?;
    Ok((
        pack_bytes,
        CompileGemma4MmSummary {
            kind: Gemma4MmKind::Gemma4Audio,
            bundle_bytes: 0,
            subgraphs: total_subgraphs,
            host_tensors,
            npu_weight_bytes: total_npu_weight_bytes,
            sim_vs_fp32_cosine: cos,
        },
    ))
}

// ============================================================================
// 3. Gemma 4 Unified Multimodal Embedder (`12B` Vision + Audio)
// ============================================================================

/// Exact FP32 forward pass of 12B `Gemma4UnifiedVisionEmbedder`.
pub fn forward_gemma4_unified_vision_fp32(
    src: &dyn Gemma4WeightSource,
    cfg: &Gemma4UnifiedMmConfig,
    merged_patches: &[Vec<f32>],
    positions: &[(i32, i32)],
) -> Result<Vec<Vec<f32>>> {
    let p_dim = cfg.model_patch_size * cfg.model_patch_size * 3;
    let d_mm = cfg.mm_embed_dim;
    let (_, ln1_w) = src.read_tensor_f32("model.vision_embedder.patch_ln1.weight")?;
    let (_, ln1_b) = src.read_tensor_f32("model.vision_embedder.patch_ln1.bias")?;
    let (_, pd_w) = src.read_tensor_f32("model.vision_embedder.patch_dense.weight")?;
    let (_, pd_b) = src.read_tensor_f32("model.vision_embedder.patch_dense.bias")?;
    let (_, ln2_w) = src.read_tensor_f32("model.vision_embedder.patch_ln2.weight")?;
    let (_, ln2_b) = src.read_tensor_f32("model.vision_embedder.patch_ln2.bias")?;
    let (_, pos_emb) = src.read_tensor_f32("model.vision_embedder.pos_embedding")?;
    let (_, pn_w) = src.read_tensor_f32("model.vision_embedder.pos_norm.weight")?;
    let (_, pn_b) = src.read_tensor_f32("model.vision_embedder.pos_norm.bias")?;
    let (_, ev_w) = src.read_tensor_f32("model.embed_vision.embedding_projection.weight")?;

    let x1: Vec<Vec<f32>> = merged_patches
        .iter()
        .map(|r| layer_norm_f32(r, &ln1_w, Some(&ln1_b), cfg.layer_norm_eps))
        .collect();
    let mut x2 = matmul_batch_f32(&x1, &pd_w, d_mm, p_dim);
    for row in &mut x2 {
        for (a, &b) in row.iter_mut().zip(pd_b.iter()) {
            *a += b;
        }
    }
    let mut x3: Vec<Vec<f32>> = x2
        .iter()
        .map(|r| layer_norm_f32(r, &ln2_w, Some(&ln2_b), cfg.layer_norm_eps))
        .collect();
    // pos_embedding shape: [mm_posemb_size, 2, mm_embed_dim]
    for (i, &(px, py)) in positions.iter().enumerate() {
        if px >= 0 {
            let off = ((px as usize) * 2) * d_mm;
            for d in 0..d_mm {
                x3[i][d] += pos_emb[off + d];
            }
        }
        if py >= 0 {
            let off = ((py as usize) * 2 + 1) * d_mm;
            for d in 0..d_mm {
                x3[i][d] += pos_emb[off + d];
            }
        }
        x3[i] = layer_norm_f32(&x3[i], &pn_w, Some(&pn_b), cfg.layer_norm_eps);
        x3[i] = rms_norm_no_scale_f32(&x3[i], cfg.rms_norm_eps);
    }
    Ok(matmul_batch_f32(&x3, &ev_w, cfg.text_hidden_size, d_mm))
}

/// Exact FP32 forward pass of 12B unified audio embedder (`[N, 640]` raw frames -> `[N, 3840]`).
pub fn forward_gemma4_unified_audio_fp32(
    src: &dyn Gemma4WeightSource,
    cfg: &Gemma4UnifiedMmConfig,
    raw_frames: &[Vec<f32>],
) -> Result<Vec<Vec<f32>>> {
    let (_, ea_w) = src.read_tensor_f32("model.embed_audio.embedding_projection.weight")?;
    let normed: Vec<Vec<f32>> = raw_frames
        .iter()
        .map(|r| rms_norm_no_scale_f32(r, cfg.rms_norm_eps))
        .collect();
    Ok(matmul_batch_f32(
        &normed,
        &ea_w,
        cfg.text_hidden_size,
        cfg.audio_samples_per_token,
    ))
}

/// Compile 12B unified Vision + Audio embedders into one compact W8A8 `.n40pack` sidecar (~52 MB).
pub fn compile_gemma4_unified_mm_to_n40pack(
    src: &dyn Gemma4WeightSource,
    cfg: &Gemma4UnifiedMmConfig,
    opts: &CompileGemma4MmOptions,
) -> Result<(Vec<u8>, CompileGemma4MmSummary)> {
    let p_dim = cfg.model_patch_size * cfg.model_patch_size * 3;
    let d_mm = cfg.mm_embed_dim;
    let hblk = opts.hadamard_max_block;

    let mut builder = N40PackBuilder::new(cfg.model_name.clone());
    let mut components = Vec::new();
    let mut quant_layers = Vec::new();
    let mut total_subgraphs = 0usize;
    let mut host_tensors = 0usize;
    let mut total_npu_weight_bytes = 0u64;

    let cfg_bytes = serde_json::to_vec_pretty(cfg).map_err(|e| EmitError::Other(e.to_string()))?;
    builder
        .add_config("gemma4_mm_config.json", &cfg_bytes)
        .map_err(|e| EmitError::Other(e.to_string()))?;
    if hblk > 1 {
        if !hblk.is_power_of_two() {
            return Err(EmitError::Other(format!(
                "invalid hadamard_max_block {hblk}: must be 0 or a power of 2 >= 2"
            )));
        }
        builder.require_hadamard_rotation();
        builder
            .add_host_tensor(
                "hadamard_max_block",
                HostTensorDtype::Fp32,
                vec![1],
                &f32_slice_to_le_bytes(&[hblk as f32]),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        host_tensors += 1;
    }

    let add_host_f32 =
        |b: &mut N40PackBuilder, name: &str, v: &[f32], cnt: &mut usize| -> Result<()> {
            b.add_host_tensor(
                name,
                HostTensorDtype::Fp32,
                vec![v.len() as u64],
                &f32_slice_to_le_bytes(v),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
            *cnt += 1;
            Ok(())
        };

    let (_, ln1_w) = src.read_tensor_f32("model.vision_embedder.patch_ln1.weight")?;
    let (_, ln1_b) = src.read_tensor_f32("model.vision_embedder.patch_ln1.bias")?;
    let (_, pd_w) = src.read_tensor_f32("model.vision_embedder.patch_dense.weight")?;
    let (_, pd_b) = src.read_tensor_f32("model.vision_embedder.patch_dense.bias")?;
    let (_, ln2_w) = src.read_tensor_f32("model.vision_embedder.patch_ln2.weight")?;
    let (_, ln2_b) = src.read_tensor_f32("model.vision_embedder.patch_ln2.bias")?;
    let (_, pos_emb) = src.read_tensor_f32("model.vision_embedder.pos_embedding")?;
    let (_, pn_w) = src.read_tensor_f32("model.vision_embedder.pos_norm.weight")?;
    let (_, pn_b) = src.read_tensor_f32("model.vision_embedder.pos_norm.bias")?;
    let (_, ev_w) = src.read_tensor_f32("model.embed_vision.embedding_projection.weight")?;

    add_host_f32(&mut builder, "uni_patch_ln1_w", &ln1_w, &mut host_tensors)?;
    add_host_f32(&mut builder, "uni_patch_ln1_b", &ln1_b, &mut host_tensors)?;
    add_host_f32(&mut builder, "uni_patch_dense_b", &pd_b, &mut host_tensors)?;
    add_host_f32(&mut builder, "uni_patch_ln2_w", &ln2_w, &mut host_tensors)?;
    add_host_f32(&mut builder, "uni_patch_ln2_b", &ln2_b, &mut host_tensors)?;
    add_host_f32(&mut builder, "uni_pos_norm_w", &pn_w, &mut host_tensors)?;
    add_host_f32(&mut builder, "uni_pos_norm_b", &pn_b, &mut host_tensors)?;

    let (pos_q8, pos_scales) = quantize_table_q8(&pos_emb, cfg.mm_posemb_size * 2, d_mm);
    builder
        .add_host_tensor(
            "uni_pos_embed",
            HostTensorDtype::Q8,
            vec![(cfg.mm_posemb_size * 2) as u64, d_mm as u64],
            &pos_q8,
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    builder
        .add_host_tensor(
            "uni_pos_embed_scales",
            HostTensorDtype::Fp32,
            vec![(cfg.mm_posemb_size * 2) as u64],
            &f32_slice_to_le_bytes(&pos_scales),
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    host_tensors += 2;

    // Synthetic merged 48x48x3 calibration patches (8x8 = 64 tokens)
    let (calib_px, calib_pos) = synthetic_vision_calib_patches(8, 8, cfg.model_patch_size);
    let x1: Vec<Vec<f32>> = calib_px
        .iter()
        .map(|r| layer_norm_f32(r, &ln1_w, Some(&ln1_b), cfg.layer_norm_eps))
        .collect();
    let pd_raw = matmul_batch_f32(&x1, &pd_w, d_mm, p_dim);
    let os_pd = compute_mm_out_scales(&x1, &pd_raw, d_mm, hblk, ClipBounds::default());
    let sh_pd = compile_w8_sharded_proj(
        &mut builder,
        "uni_patch_dense",
        "uni_patch_dense",
        &pd_w,
        d_mm,
        p_dim,
        &os_pd,
        opts,
        &mut components,
        &mut quant_layers,
        &mut total_subgraphs,
        &mut total_npu_weight_bytes,
    )?;

    let post_pd = |mut rows: Vec<Vec<f32>>, use_q8_pos: bool| -> Vec<Vec<f32>> {
        for (i, row) in rows.iter_mut().enumerate() {
            for (a, &b) in row.iter_mut().zip(pd_b.iter()) {
                *a += b;
            }
            let mut x = layer_norm_f32(row, &ln2_w, Some(&ln2_b), cfg.layer_norm_eps);
            let (px, py) = calib_pos[i];
            let rx = (px as usize) * 2;
            let ry = (py as usize) * 2 + 1;
            if use_q8_pos {
                for d in 0..d_mm {
                    x[d] += (pos_q8[rx * d_mm + d] as i8 as f32) * pos_scales[rx]
                        + (pos_q8[ry * d_mm + d] as i8 as f32) * pos_scales[ry];
                }
            } else {
                for d in 0..d_mm {
                    x[d] += pos_emb[rx * d_mm + d] + pos_emb[ry * d_mm + d];
                }
            }
            x = layer_norm_f32(&x, &pn_w, Some(&pn_b), cfg.layer_norm_eps);
            *row = rms_norm_no_scale_f32(&x, cfg.rms_norm_eps);
        }
        rows
    };
    let ev_in_fp = post_pd(pd_raw, false);
    let ev_in_sim = post_pd(run_sim_shards(&sh_pd, &x1, hblk), true);
    let ev_fp = matmul_batch_f32(&ev_in_fp, &ev_w, cfg.text_hidden_size, d_mm);
    let os_ev = compute_mm_out_scales(
        &ev_in_fp,
        &ev_fp,
        cfg.text_hidden_size,
        hblk,
        ClipBounds::default(),
    );
    let sh_ev = compile_w8_sharded_proj(
        &mut builder,
        "uni_embed_vision_proj",
        "uni_embed_vision_proj",
        &ev_w,
        cfg.text_hidden_size,
        d_mm,
        &os_ev,
        opts,
        &mut components,
        &mut quant_layers,
        &mut total_subgraphs,
        &mut total_npu_weight_bytes,
    )?;
    let ev_sim = run_sim_shards(&sh_ev, &ev_in_sim, hblk);

    let flat_fp: Vec<f32> = ev_fp.into_iter().flatten().collect();
    let flat_sim: Vec<f32> = ev_sim.into_iter().flatten().collect();
    let cos = cosine_f32(&flat_fp, &flat_sim);

    // Optional unified audio embedder [text_hidden_size, audio_samples_per_token]
    if src.has_tensor("model.embed_audio.embedding_projection.weight") {
        let (_, ea_w) = src.read_tensor_f32("model.embed_audio.embedding_projection.weight")?;
        let mut raw_frames = Vec::with_capacity(64);
        let mut st = 0x123456789abcdef1u64;
        for t in 0..64 {
            let mut fr = Vec::with_capacity(cfg.audio_samples_per_token);
            for s in 0..cfg.audio_samples_per_token {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                let u = (((st >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0;
                fr.push(0.4 * ((t * 17 + s) as f32 * 0.05).p_sin() + 0.2 * u);
            }
            raw_frames.push(rms_norm_no_scale_f32(&fr, cfg.rms_norm_eps));
        }
        let ea_fp = matmul_batch_f32(
            &raw_frames,
            &ea_w,
            cfg.text_hidden_size,
            cfg.audio_samples_per_token,
        );
        let os_ea = compute_mm_out_scales(
            &raw_frames,
            &ea_fp,
            cfg.text_hidden_size,
            hblk,
            ClipBounds::default(),
        );
        let _ = compile_w8_sharded_proj(
            &mut builder,
            "uni_embed_audio_proj",
            "uni_embed_audio_proj",
            &ea_w,
            cfg.text_hidden_size,
            cfg.audio_samples_per_token,
            &os_ea,
            opts,
            &mut components,
            &mut quant_layers,
            &mut total_subgraphs,
            &mut total_npu_weight_bytes,
        )?;
    }

    let pack_bytes = finish_mm_bundle(
        builder,
        &format!("{}-unified-mm", cfg.model_name),
        cfg.mm_embed_dim,
        0,
        components,
        quant_layers,
        "merged_patches",
        "mm_soft_tokens",
        opts.prefill_batch > 1,
    )?;
    Ok((
        pack_bytes,
        CompileGemma4MmSummary {
            kind: Gemma4MmKind::Gemma4UnifiedMm,
            bundle_bytes: 0,
            subgraphs: total_subgraphs,
            host_tensors,
            npu_weight_bytes: total_npu_weight_bytes,
            sim_vs_fp32_cosine: cos,
        },
    ))
}

#[allow(clippy::too_many_arguments)]
fn finish_mm_bundle(
    mut builder: N40PackBuilder,
    model_name: &str,
    hidden_size: usize,
    num_layers: usize,
    components: Vec<ArchComponentRef>,
    quant_layers: Vec<LayerQuantMeta>,
    input_name: &str,
    output_name: &str,
    batched_prefill: bool,
) -> Result<Vec<u8>> {
    if batched_prefill {
        builder.require_batched_gemm();
    }
    let mut arch = XyloArch::new(ArchFamily::Gemma4);
    arch.model_name = Some(model_name.to_string());
    arch.hidden_size = Some(hidden_size as u32);
    arch.num_hidden_layers = Some(num_layers as u32);
    arch.components = components;

    let xylo_ext = XyloExt {
        xylo_dyn_params: Some(XyloDynParams::npu40_pciecard_default()),
        xylo_arch: Some(arch),
        xylo_io_hints: Some(XyloIoHints {
            input_layout: TensorLayout::SeqHidden,
            output_layout: TensorLayout::SeqHidden,
            tile_alignment: Some([1, 1, 64]),
            ..XyloIoHints::default()
        }),
        xylo_quant: Some(XyloQuant {
            scheme: QuantScheme::W8A8,
            default_weight_bits: 8,
            default_act_bits: 8,
            default_group_size: 0,
            layers: quant_layers,
            imatrix: None,
            bits_map: None,
            gptq_prior: None,
        }),
        xylo_mesh: None,
        xylo_hybrid: Some(XyloHybridGraph {
            inputs: vec![input_name.to_string()],
            outputs: vec![output_name.to_string()],
            nodes: Vec::new(),
        }),
        ..XyloExt::default()
    };
    builder
        .with_xylo_ext(xylo_ext)
        .build_bytes()
        .map_err(|e| EmitError::Other(e.to_string()))
}

/// Top-level helper dispatching `vision`, `audio`, or `unified` compilation from a HF model dir.
pub fn compile_gemma4_mm_dir(
    model_dir: &Path,
    modality: &str,
    opts: &CompileGemma4MmOptions,
) -> Result<(Vec<u8>, CompileGemma4MmSummary)> {
    let src = Gemma4SafetensorsDir::open(model_dir)?;
    let fallback = model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("gemma4");
    let cfg_path = model_dir.join("config.json");
    let (bytes, mut summary) = match modality {
        "vision" => {
            let vcfg = Gemma4VisionConfig::from_hf_config_json(&cfg_path, fallback)?;
            compile_gemma4_vision_to_n40pack(&src, &vcfg, opts)?
        }
        "audio" => {
            let acfg = Gemma4AudioConfig::from_hf_config_json(&cfg_path, fallback)?;
            compile_gemma4_audio_to_n40pack(&src, &acfg, opts)?
        }
        "unified" => {
            let ucfg = Gemma4UnifiedMmConfig::from_hf_config_json(&cfg_path, fallback)?;
            compile_gemma4_unified_mm_to_n40pack(&src, &ucfg, opts)?
        }
        other => {
            return Err(EmitError::Other(format!(
                "unknown modality '{other}' (expected 'vision', 'audio', or 'unified')"
            )));
        }
    };
    summary.bundle_bytes = bytes.len();
    Ok((bytes, summary))
}

pub(crate) type MmCalibChunk = (Vec<Vec<f32>>, Option<(usize, usize)>);

/// Build diverse multimodal calibration chunks (vision + audio) for encoder-free unified Gemma 4
/// models (`gemma4_unified`, e.g., 12B) where early decoder MLP layers act directly on raw pixel
/// and waveform embeddings (`img_y/x` can be 10x–53x higher than text-only channels in layers 0–5).
///
/// Returns `Vec<(embeds [len, H], optional bidirectional (start, end) span)>`.
pub(crate) fn build_unified_mm_calib_chunks(
    src: &dyn Gemma4WeightSource,
    cfg: &crate::gemma4::Gemma4Config,
) -> Result<Vec<MmCalibChunk>> {
    if cfg.has_ple() || !src.has_tensor("model.vision_embedder.patch_dense.weight") {
        return Ok(Vec::new());
    }
    let (pd_shape, _) = src.read_tensor_f32("model.vision_embedder.patch_dense.weight")?;
    let (pe_shape, _) = src.read_tensor_f32("model.vision_embedder.pos_embedding")?;
    if pd_shape.len() != 2 || pe_shape.len() < 2 {
        return Ok(Vec::new());
    }
    let d_mm = pd_shape[0];
    let p_dim = pd_shape[1];
    let model_patch_size = ((p_dim / 3) as f64).sqrt().round() as usize;
    let mm_posemb_size = pe_shape[0];
    let audio_samples = if src.has_tensor("model.embed_audio.embedding_projection.weight") {
        src.read_tensor_f32("model.embed_audio.embedding_projection.weight")?
            .0
            .get(1)
            .copied()
            .unwrap_or(640)
    } else {
        640
    };
    let ucfg = Gemma4UnifiedMmConfig {
        mm_kind: Gemma4MmKind::Gemma4UnifiedMm,
        model_name: cfg.model_name.clone(),
        patch_size: model_patch_size / 3,
        pooling_kernel_size: 3,
        model_patch_size,
        mm_embed_dim: d_mm,
        mm_posemb_size,
        num_soft_tokens: 280,
        audio_samples_per_token: audio_samples,
        text_hidden_size: cfg.hidden_size,
        rms_norm_eps: cfg.rms_norm_eps,
        layer_norm_eps: 1e-5,
        image_token_id: 258_880,
        boi_token_id: 255_999,
        eoi_token_id: 258_882,
        audio_token_id: 258_881,
        boa_token_id: 256_000,
        eoa_token_id: 258_883,
    };

    let emb_scale = cfg.embed_scale();
    let embed_text_ids = |ids: &[usize]| -> Result<Vec<Vec<f32>>> {
        let (_, mut rows) = src.read_rows_f32("embed_tokens.weight", ids)?;
        for r in &mut rows {
            for v in r.iter_mut() {
                *v *= emb_scale;
            }
        }
        Ok(rows)
    };

    // 1. Diverse 8x8 = 64 vision patches: solid flat colors, sharp edges/stripes/circles,
    // gradients, and textured patches so both flat backgrounds and complex images stay unclipped.
    let ps = model_patch_size;
    let mut patches = Vec::with_capacity(64);
    let mut positions = Vec::with_capacity(64);
    let solid_rgb: [(f32, f32, f32); 16] = [
        (0.16, 0.47, 0.90), // blue background
        (0.98, 0.86, 0.12), // bright yellow
        (0.86, 0.08, 0.08), // red
        (0.10, 0.72, 0.22), // green
        (1.00, 1.00, 1.00), // white
        (0.04, 0.04, 0.04), // black
        (0.50, 0.50, 0.50), // mid gray
        (0.95, 0.50, 0.10), // orange
        (0.60, 0.15, 0.85), // purple
        (0.10, 0.80, 0.85), // cyan
        (0.90, 0.75, 0.62), // skin tone
        (0.35, 0.22, 0.12), // brown
        (0.12, 0.20, 0.35), // navy
        (0.85, 0.88, 0.92), // sky
        (0.25, 0.40, 0.20), // foliage
        (0.75, 0.18, 0.45), // magenta
    ];
    let mut rng = 0x51a7_9b3c_1d2e_4f61u64;
    let mut next_u = || -> f32 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        ((rng >> 40) as f32) / ((1u32 << 24) as f32)
    };
    for py in 0..8usize {
        for px in 0..8usize {
            let idx = py * 8 + px;
            let mut p = Vec::with_capacity(p_dim);
            if idx < 16 {
                let (r, g, b) = solid_rgb[idx];
                for _ in 0..(ps * ps) {
                    p.push(r);
                    p.push(g);
                    p.push(b);
                }
            } else if idx < 32 {
                // High-contrast stripes, edges, and circular shapes
                let (r0, g0, b0) = solid_rgb[idx % 16];
                let (r1, g1, b1) = solid_rgb[(idx * 5 + 3) % 16];
                let mode = idx % 4;
                for y in 0..ps {
                    for x in 0..ps {
                        let fg = match mode {
                            0 => y >= ps / 3 && y < (2 * ps) / 3,
                            1 => x >= ps / 2,
                            2 => ((x / 8) + (y / 8)) % 2 == 0,
                            _ => {
                                let dx = x as isize - (ps / 2) as isize;
                                let dy = y as isize - (ps / 2) as isize;
                                dx * dx + dy * dy <= ((ps / 3) as isize).pow(2)
                            }
                        };
                        if fg {
                            p.extend_from_slice(&[r1, g1, b1]);
                        } else {
                            p.extend_from_slice(&[r0, g0, b0]);
                        }
                    }
                }
            } else if idx < 48 {
                // Smooth RGB gradients
                let f = (idx - 32) as f32 * 0.15 + 0.5;
                for y in 0..ps {
                    let yf = y as f32 / (ps as f32);
                    for x in 0..ps {
                        let xf = x as f32 / (ps as f32);
                        p.push((xf * f).clamp(0.0, 1.0));
                        p.push((yf * f).clamp(0.0, 1.0));
                        p.push(((1.0 - 0.5 * (xf + yf)) * f).clamp(0.0, 1.0));
                    }
                }
            } else {
                // Multi-frequency textures + natural-like noise
                let fx = ((idx % 5) + 1) as f32 * 0.25;
                let fy = (((idx / 3) % 4) + 1) as f32 * 0.25;
                for y in 0..ps {
                    for x in 0..ps {
                        let s = 0.5 + 0.35 * (x as f32 * fx + y as f32 * fy).p_sin();
                        let n = (next_u() - 0.5) * 0.25;
                        p.push((s + n).clamp(0.0, 1.0));
                        p.push((1.0 - s * 0.7 + n).clamp(0.0, 1.0));
                        p.push((0.5 * s + 0.25 + n).clamp(0.0, 1.0));
                    }
                }
            }
            patches.push(p);
            positions.push((px as i32, py as i32));
        }
    }
    let vis_embs = forward_gemma4_unified_vision_fp32(src, &ucfg, &patches, &positions)?;
    let mut v_chunk = embed_text_ids(&[2, 105, 2364, 107, 255_999])?;
    let v_start = v_chunk.len();
    v_chunk.extend(vis_embs);
    let v_end = v_chunk.len();
    v_chunk.extend(embed_text_ids(&[
        258_882, 82858, 1144, 611, 1460, 528, 672, 2471, 106, 107, 105,
    ])?);
    let mut out = vec![(v_chunk, Some((v_start, v_end)))];

    // 2. Diverse 16-frame raw waveform audio calibration chunk if unified audio embedder is present
    if src.has_tensor("model.embed_audio.embedding_projection.weight") {
        let mut frames = Vec::with_capacity(16);
        for t in 0..16usize {
            let mut fr = Vec::with_capacity(audio_samples);
            let freq = 150.0 + (t as f32) * 180.0;
            let amp = if t == 0 { 0.001 } else { 0.35 };
            for s in 0..audio_samples {
                let tm = (s as f32) / 16_000.0;
                let sig = amp
                    * (0.6 * (2.0 * std::f32::consts::PI * freq * tm).p_sin()
                        + 0.25 * (2.0 * std::f32::consts::PI * freq * 2.0 * tm).p_sin()
                        + 0.15 * (next_u() * 2.0 - 1.0));
                fr.push(sig);
            }
            frames.push(fr);
        }
        let aud_embs = forward_gemma4_unified_audio_fp32(src, &ucfg, &frames)?;
        let mut a_chunk = embed_text_ids(&[2, 105, 2364, 107, 256_000])?;
        a_chunk.extend(aud_embs);
        a_chunk.extend(embed_text_ids(&[
            258_883, 106, 107, 105, 4368, 107, 100, 45518, 107, 101,
        ])?);
        out.push((a_chunk, None));
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gemma4::Gemma4Config;
    use std::collections::HashMap;

    struct SyntheticMmSource {
        text_cfg: Gemma4Config,
        tensors: HashMap<String, (Vec<usize>, Vec<f32>)>,
    }

    impl Gemma4WeightSource for SyntheticMmSource {
        fn config(&self) -> &Gemma4Config {
            &self.text_cfg
        }
        fn has_tensor(&self, rel_name: &str) -> bool {
            self.tensors.contains_key(rel_name)
        }
        fn read_tensor_f32(&self, rel_name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
            self.tensors.get(rel_name).cloned().ok_or_else(|| {
                EmitError::Other(format!("missing synthetic mm tensor '{rel_name}'"))
            })
        }
    }

    fn make_mat(st: &mut u64, rows: usize, cols: usize, scale: f32) -> (Vec<usize>, Vec<f32>) {
        let mut v = Vec::with_capacity(rows * cols);
        for _ in 0..rows * cols {
            *st ^= *st << 13;
            *st ^= *st >> 7;
            *st ^= *st << 17;
            let u = ((*st >> 40) as f32) / ((1u32 << 24) as f32);
            v.push((u * 2.0 - 1.0) * scale);
        }
        (vec![rows, cols], v)
    }

    fn dummy_text_cfg(h: usize) -> Gemma4Config {
        Gemma4Config {
            model_name: "synth-g4".into(),
            model_type: "gemma4_text".into(),
            weight_prefix: "model.language_model.".into(),
            hidden_size: h,
            intermediate_size: h * 2,
            use_double_wide_mlp: false,
            num_hidden_layers: 1,
            layer_types: vec!["full_attention".into()],
            num_attention_heads: 2,
            num_key_value_heads: 1,
            num_global_key_value_heads: 1,
            head_dim: 64,
            global_head_dim: 64,
            attention_k_eq_v: false,
            num_kv_shared_layers: 0,
            sliding_window: 512,
            hidden_size_per_layer_input: 0,
            vocab_size: 128,
            vocab_size_per_layer_input: 128,
            max_position_embeddings: 512,
            sliding_rope_theta: 10000.0,
            full_rope_theta: 1000000.0,
            full_partial_rotary_factor: 0.25,
            rms_norm_eps: 1e-6,
            final_logit_softcapping: 30.0,
            bos_token_id: Some(2),
            eos_token_ids: vec![1],
            tie_word_embeddings: true,
        }
    }

    #[test]
    fn gemma4_mm_synthetic_vision_audio_and_unified_roundtrip() {
        // 1. Synthetic Vision (patch=8 -> 192 dim, H=128, I=256, 2 heads, 1 layer)
        let mut st = 0x1111_2222_3333_4445u64;
        let vcfg = Gemma4VisionConfig {
            mm_kind: Gemma4MmKind::Gemma4Vision,
            model_name: "synth-e2b".into(),
            hidden_size: 128,
            intermediate_size: 256,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            head_dim: 64,
            patch_size: 8,
            pooling_kernel_size: 3,
            position_embedding_size: 32,
            default_output_length: 16,
            rms_norm_eps: 1e-6,
            rope_theta: 100.0,
            use_clipped_linears: false,
            standardize: false,
            text_hidden_size: 128,
            image_token_id: 258880,
            boi_token_id: 255999,
            eoi_token_id: 258882,
        };
        let mut vt = HashMap::new();
        vt.insert(
            "model.vision_tower.patch_embedder.input_proj.weight".into(),
            make_mat(&mut st, 128, 192, 0.08),
        );
        vt.insert(
            "model.vision_tower.patch_embedder.position_embedding_table".into(),
            make_mat(&mut st, 64, 128, 0.05),
        );
        for k in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
        ] {
            vt.insert(
                format!("model.vision_tower.encoder.layers.0.{k}"),
                (vec![128], vec![1.0; 128]),
            );
        }
        vt.insert(
            "model.vision_tower.encoder.layers.0.self_attn.q_norm.weight".into(),
            (vec![64], vec![1.0; 64]),
        );
        vt.insert(
            "model.vision_tower.encoder.layers.0.self_attn.k_norm.weight".into(),
            (vec![64], vec![1.0; 64]),
        );
        for (sub, r, c) in [
            ("self_attn.q_proj.linear.weight", 128, 128),
            ("self_attn.k_proj.linear.weight", 128, 128),
            ("self_attn.v_proj.linear.weight", 128, 128),
            ("self_attn.o_proj.linear.weight", 128, 128),
            ("mlp.gate_proj.linear.weight", 256, 128),
            ("mlp.up_proj.linear.weight", 256, 128),
            ("mlp.down_proj.linear.weight", 128, 256),
        ] {
            vt.insert(
                format!("model.vision_tower.encoder.layers.0.{sub}"),
                make_mat(&mut st, r, c, 0.08),
            );
        }
        vt.insert(
            "model.embed_vision.embedding_projection.weight".into(),
            make_mat(&mut st, 128, 128, 0.08),
        );
        let vsrc = SyntheticMmSource {
            text_cfg: dummy_text_cfg(128),
            tensors: vt,
        };
        let opts = CompileGemma4MmOptions {
            oc_shards: 16,
            hadamard_max_block: 0,
            core_mode: CoreMode::Single,
            prefill_batch: 0,
        };
        let (vbytes, vsum) = compile_gemma4_vision_to_n40pack(&vsrc, &vcfg, &opts).unwrap();
        assert!(!vbytes.is_empty());
        assert!(
            vsum.sim_vs_fp32_cosine > 0.99,
            "vision cos={}",
            vsum.sim_vs_fp32_cosine
        );
        {
            let vrdr = n40c_ext::N40PackReader::parse_v1_only(&vbytes).unwrap();
            for ent in &vrdr.manifest.entries {
                if ent.name.ends_with(".n40") {
                    let raw = vrdr.read_entry(&ent.name).unwrap();
                    let n40 = n40c_container::N40File::parse(&raw).unwrap();
                    let rep = n40c_sim::validate_container(&n40);
                    assert!(
                        rep.is_ok() && rep.warnings().next().is_none(),
                        "vision/{} failed validate_container: {:?}",
                        ent.name,
                        rep.findings
                    );
                }
            }
        }

        // 2. Synthetic Unified 12B MM (patch=8 -> 192 dim, d_mm=128, audio=64)
        let ucfg = Gemma4UnifiedMmConfig {
            mm_kind: Gemma4MmKind::Gemma4UnifiedMm,
            model_name: "synth-12b".into(),
            patch_size: 4,
            pooling_kernel_size: 2,
            model_patch_size: 8,
            mm_embed_dim: 128,
            mm_posemb_size: 16,
            num_soft_tokens: 64,
            audio_samples_per_token: 64,
            text_hidden_size: 128,
            rms_norm_eps: 1e-6,
            layer_norm_eps: 1e-5,
            image_token_id: 258880,
            boi_token_id: 255999,
            eoi_token_id: 258882,
            audio_token_id: 258881,
            boa_token_id: 256000,
            eoa_token_id: 258883,
        };
        let mut ut = HashMap::new();
        ut.insert(
            "model.vision_embedder.patch_ln1.weight".into(),
            (vec![192], vec![1.0; 192]),
        );
        ut.insert(
            "model.vision_embedder.patch_ln1.bias".into(),
            (vec![192], vec![0.0; 192]),
        );
        ut.insert(
            "model.vision_embedder.patch_dense.weight".into(),
            make_mat(&mut st, 128, 192, 0.08),
        );
        ut.insert(
            "model.vision_embedder.patch_dense.bias".into(),
            (vec![128], vec![0.0; 128]),
        );
        ut.insert(
            "model.vision_embedder.patch_ln2.weight".into(),
            (vec![128], vec![1.0; 128]),
        );
        ut.insert(
            "model.vision_embedder.patch_ln2.bias".into(),
            (vec![128], vec![0.0; 128]),
        );
        ut.insert(
            "model.vision_embedder.pos_embedding".into(),
            make_mat(&mut st, 32, 128, 0.05),
        );
        ut.insert(
            "model.vision_embedder.pos_norm.weight".into(),
            (vec![128], vec![1.0; 128]),
        );
        ut.insert(
            "model.vision_embedder.pos_norm.bias".into(),
            (vec![128], vec![0.0; 128]),
        );
        ut.insert(
            "model.embed_vision.embedding_projection.weight".into(),
            make_mat(&mut st, 128, 128, 0.08),
        );
        ut.insert(
            "model.embed_audio.embedding_projection.weight".into(),
            make_mat(&mut st, 128, 64, 0.08),
        );
        let usrc = SyntheticMmSource {
            text_cfg: dummy_text_cfg(128),
            tensors: ut,
        };
        let (ubytes, usum) = compile_gemma4_unified_mm_to_n40pack(&usrc, &ucfg, &opts).unwrap();
        assert!(!ubytes.is_empty());
        assert!(
            usum.sim_vs_fp32_cosine > 0.99,
            "unified cos={}",
            usum.sim_vs_fp32_cosine
        );
        {
            let urdr = n40c_ext::N40PackReader::parse_v1_only(&ubytes).unwrap();
            for ent in &urdr.manifest.entries {
                if ent.name.ends_with(".n40") {
                    let raw = urdr.read_entry(&ent.name).unwrap();
                    let n40 = n40c_container::N40File::parse(&raw).unwrap();
                    let rep = n40c_sim::validate_container(&n40);
                    assert!(
                        rep.is_ok() && rep.warnings().next().is_none(),
                        "unified/{} failed validate_container: {:?}",
                        ent.name,
                        rep.findings
                    );
                }
            }
        }
    }

    #[test]
    fn gemma4_mm_config_parsers_cover_vision_audio_unified_and_reject_invalid() {
        let dir = std::env::temp_dir().join(format!("n40c_gemma4_mm_cfg_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let e2b_path = dir.join("e2b_mm.json");
        std::fs::write(
            &e2b_path,
            r#"{
                "model_type": "gemma4",
                "image_token_id": 258880,
                "boi_token_id": 255999,
                "eoi_token_id": 258882,
                "audio_token_id": 258881,
                "boa_token_id": 256000,
                "eoa_token_id": 258883,
                "text_config": {"hidden_size": 1536},
                "vision_config": {
                    "hidden_size": 768,
                    "intermediate_size": 3072,
                    "num_hidden_layers": 16,
                    "num_attention_heads": 12,
                    "num_key_value_heads": 12,
                    "head_dim": 64,
                    "patch_size": 16,
                    "pooling_kernel_size": 3,
                    "position_embedding_size": 10240,
                    "default_output_length": 280,
                    "rms_norm_eps": 1e-6,
                    "use_clipped_linears": true
                },
                "audio_config": {
                    "hidden_size": 1024,
                    "num_hidden_layers": 12,
                    "num_attention_heads": 8,
                    "conv_kernel_size": 5,
                    "attention_chunk_size": 12,
                    "attention_context_left": 13,
                    "attention_context_right": 0,
                    "output_proj_dims": 1536,
                    "subsampling_conv_channels": [128, 32],
                    "rms_norm_eps": 1e-6,
                    "use_clipped_linears": true
                }
            }"#,
        )
        .unwrap();

        let vcfg = Gemma4VisionConfig::from_hf_config_json(&e2b_path, "e2b").unwrap();
        assert_eq!(vcfg.hidden_size, 768);
        assert_eq!(vcfg.patch_size, 16);
        assert_eq!(vcfg.text_hidden_size, 1536);
        assert!(vcfg.use_clipped_linears);

        let acfg = Gemma4AudioConfig::from_hf_config_json(&e2b_path, "e2b").unwrap();
        assert_eq!(acfg.hidden_size, 1024);
        assert_eq!(acfg.num_hidden_layers, 12);
        assert_eq!(acfg.context_size(), 24);
        assert_eq!(acfg.text_hidden_size, 1536);

        let g12_path = dir.join("12b_mm.json");
        std::fs::write(
            &g12_path,
            r#"{
                "model_type": "gemma4",
                "text_config": {"hidden_size": 3840},
                "vision_config": {
                    "patch_size": 16,
                    "pooling_kernel_size": 2,
                    "hidden_size": 3840,
                    "position_embedding_size": 10240
                }
            }"#,
        )
        .unwrap();
        let ucfg = Gemma4UnifiedMmConfig::from_hf_config_json(&g12_path, "12b").unwrap();
        assert_eq!(ucfg.text_hidden_size, 3840);
        assert_eq!(ucfg.mm_embed_dim, 3840);

        // Missing sections / invalid JSON must fail cleanly.
        let empty = dir.join("empty.json");
        std::fs::write(&empty, r#"{"model_type": "gemma4"}"#).unwrap();
        assert!(Gemma4VisionConfig::from_hf_config_json(&empty, "x").is_err());
        assert!(Gemma4AudioConfig::from_hf_config_json(&empty, "x").is_err());
        let bad = dir.join("bad.json");
        std::fs::write(&bad, "not-json").unwrap();
        assert!(Gemma4UnifiedMmConfig::from_hf_config_json(&bad, "x").is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gemma4_mm_audio_conformer_vision_and_unified_validate_and_12b_mmcal_works() {
        use n40c_container::N40File;
        use n40c_ext::{
            ExtError, FEATURE_HADAMARD_BLOCK_V1, FLAG_HAS_HADAMARD_ROTATION, N40P_VERSION_EXTENDED,
            N40PackReader,
        };
        use n40c_sim::validate_container;

        // 1. Calib generators produce finite tensors with expected shapes.
        let (patches, pos) = synthetic_vision_calib_patches(6, 6, 8);
        assert_eq!(patches.len(), 36);
        assert_eq!(pos.len(), 36);
        for row in &patches {
            assert_eq!(row.len(), 3 * 8 * 8);
            assert!(row.iter().all(|v| v.is_finite()));
        }

        let (mel, mask) = synthetic_audio_calib_mel(64);
        assert_eq!(mel.len(), 64 * 128);
        assert_eq!(mask.len(), 64);
        assert!(mel.iter().all(|v| v.is_finite()));

        // 2. Synthetic Audio USM Conformer (1 layer, H=128, heads=2, subsampling [4, 4] -> proj_in=128)
        let mut st = 0xA0D1_0001u64;
        let acfg = Gemma4AudioConfig {
            mm_kind: Gemma4MmKind::Gemma4Audio,
            model_name: "synth-e2b-audio".into(),
            hidden_size: 128,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            head_dim: 64,
            conv_kernel_size: 5,
            attention_chunk_size: 12,
            attention_context_left: 13,
            attention_context_right: 0,
            attention_logit_cap: 50.0,
            attention_invalid_logits_value: -1e9,
            gradient_clipping: 1e10,
            residual_weight: 0.5,
            output_proj_dims: 128,
            subsampling_conv_channels: [4, 4],
            rms_norm_eps: 1e-6,
            use_clipped_linears: false,
            text_hidden_size: 128,
            audio_token_id: 258881,
            boa_token_id: 256000,
            eoa_token_id: 258883,
        };
        let mut at = HashMap::new();
        at.insert(
            "model.audio_tower.subsample_conv_projection.layer0.conv.weight".into(),
            make_mat(&mut st, 4, 9, 0.08),
        );
        at.insert(
            "model.audio_tower.subsample_conv_projection.layer0.norm.weight".into(),
            (vec![4], vec![1.0; 4]),
        );
        at.insert(
            "model.audio_tower.subsample_conv_projection.layer1.conv.weight".into(),
            make_mat(&mut st, 4, 4 * 9, 0.08),
        );
        at.insert(
            "model.audio_tower.subsample_conv_projection.layer1.norm.weight".into(),
            (vec![4], vec![1.0; 4]),
        );
        at.insert(
            "model.audio_tower.subsample_conv_projection.input_proj_linear.weight".into(),
            make_mat(&mut st, 128, 128, 0.08),
        );
        for k in [
            "feed_forward1.pre_layer_norm.weight",
            "feed_forward1.post_layer_norm.weight",
            "norm_pre_attn.weight",
            "norm_post_attn.weight",
            "lconv1d.pre_layer_norm.weight",
            "lconv1d.conv_norm.weight",
            "feed_forward2.pre_layer_norm.weight",
            "feed_forward2.post_layer_norm.weight",
            "norm_out.weight",
        ] {
            at.insert(
                format!("model.audio_tower.layers.0.{k}"),
                (vec![128], vec![1.0; 128]),
            );
        }
        at.insert(
            "model.audio_tower.layers.0.self_attn.per_dim_scale".into(),
            (vec![64], vec![0.5; 64]),
        );
        at.insert(
            "model.audio_tower.layers.0.lconv1d.depthwise_conv1d.weight".into(),
            make_mat(&mut st, 128, 5, 0.08),
        );
        for (sub, r, c) in [
            ("feed_forward1.ffw_layer_1.weight", 512, 128),
            ("feed_forward1.ffw_layer_2.weight", 128, 512),
            ("self_attn.q_proj.weight", 128, 128),
            ("self_attn.k_proj.weight", 128, 128),
            ("self_attn.v_proj.weight", 128, 128),
            ("self_attn.post.weight", 128, 128),
            ("self_attn.relative_k_proj.weight", 128, 128),
            ("lconv1d.linear_start.weight", 256, 128),
            ("lconv1d.linear_end.weight", 128, 128),
            ("feed_forward2.ffw_layer_1.weight", 512, 128),
            ("feed_forward2.ffw_layer_2.weight", 128, 512),
        ] {
            at.insert(
                format!("model.audio_tower.layers.0.{sub}"),
                make_mat(&mut st, r, c, 0.06),
            );
        }
        at.insert(
            "model.audio_tower.output_proj.weight".into(),
            make_mat(&mut st, 128, 128, 0.08),
        );
        at.insert(
            "model.audio_tower.output_proj.bias".into(),
            (vec![128], vec![0.0; 128]),
        );
        at.insert(
            "model.embed_audio.embedding_projection.weight".into(),
            make_mat(&mut st, 128, 128, 0.08),
        );
        let asrc = SyntheticMmSource {
            text_cfg: dummy_text_cfg(128),
            tensors: at,
        };

        // Compile non-Hadamard (N40P v1) and verify EVERY emitted .n40 passes validate_container (0 errors, 0 warnings).
        let opts_v1 = CompileGemma4MmOptions {
            oc_shards: 16,
            hadamard_max_block: 0,
            core_mode: CoreMode::Single,
            prefill_batch: 0,
        };
        let (abytes_v1, asum_v1) = compile_gemma4_audio_to_n40pack(&asrc, &acfg, &opts_v1).unwrap();
        assert!(asum_v1.sim_vs_fp32_cosine > 0.99);
        let ardr_v1 = N40PackReader::parse_v1_only(&abytes_v1).expect("audio v1");
        let mut aud_n40s = 0usize;
        for ent in &ardr_v1.manifest.entries {
            if ent.name.ends_with(".n40") {
                let raw = ardr_v1.read_entry(&ent.name).unwrap();
                let n40 = N40File::parse(&raw).unwrap();
                let rep = validate_container(&n40);
                assert!(
                    rep.is_ok() && rep.warnings().next().is_none(),
                    "audio/{} failed validate_container: {:?}",
                    ent.name,
                    rep.findings
                );
                aud_n40s += 1;
            }
        }
        assert_eq!(aud_n40s, asum_v1.subgraphs);

        // Compile with --hadamard -> N40P v2 rejected by v1-only parser!
        let opts_v2 = CompileGemma4MmOptions {
            oc_shards: 16,
            hadamard_max_block: 128,
            core_mode: CoreMode::Single,
            prefill_batch: 0,
        };
        let (abytes_v2, _) = compile_gemma4_audio_to_n40pack(&asrc, &acfg, &opts_v2).unwrap();
        assert!(matches!(
            N40PackReader::parse_v1_only(&abytes_v2),
            Err(ExtError::UnsupportedVersion(N40P_VERSION_EXTENDED))
        ));
        let ardr_v2 = N40PackReader::parse(&abytes_v2).expect("audio v2");
        assert_ne!(ardr_v2.header.flags & FLAG_HAS_HADAMARD_ROTATION, 0);
        assert_eq!(
            ardr_v2.manifest.required_features,
            vec![FEATURE_HADAMARD_BLOCK_V1.to_string()]
        );

        // Compile with --prefill-batch 32 on K=256
        // -> N40P v2 with batched_gemm_v1 + validated N40v8 dual-variant subgraphs!
        let mut acfg_b = acfg.clone();
        acfg_b.hidden_size = 256;
        acfg_b.num_hidden_layers = 0;
        acfg_b.num_attention_heads = 4;
        acfg_b.output_proj_dims = 256;
        acfg_b.subsampling_conv_channels = [4, 8]; // 8 * (128/4) = 256 -> sub_in = 256
        acfg_b.text_hidden_size = 256;
        let mut at_b = HashMap::new();
        at_b.insert(
            "model.audio_tower.subsample_conv_projection.layer0.conv.weight".into(),
            make_mat(&mut st, 4, 9, 0.08),
        );
        at_b.insert(
            "model.audio_tower.subsample_conv_projection.layer0.norm.weight".into(),
            (vec![4], vec![1.0; 4]),
        );
        at_b.insert(
            "model.audio_tower.subsample_conv_projection.layer1.conv.weight".into(),
            make_mat(&mut st, 8, 4 * 9, 0.08),
        );
        at_b.insert(
            "model.audio_tower.subsample_conv_projection.layer1.norm.weight".into(),
            (vec![8], vec![1.0; 8]),
        );
        at_b.insert(
            "model.audio_tower.subsample_conv_projection.input_proj_linear.weight".into(),
            make_mat(&mut st, 256, 256, 0.08),
        );
        at_b.insert(
            "model.audio_tower.output_proj.weight".into(),
            make_mat(&mut st, 256, 256, 0.08),
        );
        at_b.insert(
            "model.audio_tower.output_proj.bias".into(),
            (vec![256], vec![0.0; 256]),
        );
        at_b.insert(
            "model.embed_audio.embedding_projection.weight".into(),
            make_mat(&mut st, 256, 256, 0.08),
        );
        let asrc_b = SyntheticMmSource {
            text_cfg: dummy_text_cfg(256),
            tensors: at_b,
        };
        let opts_batched = CompileGemma4MmOptions {
            oc_shards: 1,
            hadamard_max_block: 0,
            core_mode: CoreMode::Global8,
            prefill_batch: 32,
        };
        let (abytes_b, asum_b) =
            compile_gemma4_audio_to_n40pack(&asrc_b, &acfg_b, &opts_batched).unwrap();
        assert!(
            asum_b.sim_vs_fp32_cosine > 0.99,
            "batched audio cos={}",
            asum_b.sim_vs_fp32_cosine
        );
        let ardr_b = N40PackReader::parse(&abytes_b).expect("audio batched");
        assert_ne!(ardr_b.header.flags & n40c_ext::FLAG_HAS_BATCHED_PREFILL, 0);
        assert!(
            ardr_b
                .manifest
                .required_features
                .iter()
                .any(|f| f == n40c_ext::FEATURE_BATCHED_GEMM_V1)
        );

        // 3. 12B unified mmcal calibration chunks cover both vision (bidirectional span) & audio,
        //    and return empty on PLE E2B models.
        let mut ut = HashMap::new();
        ut.insert(
            "model.vision_embedder.patch_ln1.weight".into(),
            (vec![192], vec![1.0; 192]),
        );
        ut.insert(
            "model.vision_embedder.patch_ln1.bias".into(),
            (vec![192], vec![0.0; 192]),
        );
        ut.insert(
            "model.vision_embedder.patch_dense.weight".into(),
            make_mat(&mut st, 128, 192, 0.08),
        );
        ut.insert(
            "model.vision_embedder.patch_dense.bias".into(),
            (vec![128], vec![0.0; 128]),
        );
        ut.insert(
            "model.vision_embedder.patch_ln2.weight".into(),
            (vec![128], vec![1.0; 128]),
        );
        ut.insert(
            "model.vision_embedder.patch_ln2.bias".into(),
            (vec![128], vec![0.0; 128]),
        );
        ut.insert(
            "model.vision_embedder.pos_embedding".into(),
            make_mat(&mut st, 32, 128, 0.05),
        );
        ut.insert(
            "model.vision_embedder.pos_norm.weight".into(),
            (vec![128], vec![1.0; 128]),
        );
        ut.insert(
            "model.vision_embedder.pos_norm.bias".into(),
            (vec![128], vec![0.0; 128]),
        );
        ut.insert(
            "model.embed_vision.embedding_projection.weight".into(),
            make_mat(&mut st, 128, 128, 0.08),
        );
        ut.insert(
            "model.embed_audio.embedding_projection.weight".into(),
            make_mat(&mut st, 128, 64, 0.08),
        );
        ut.insert(
            "embed_tokens.weight".into(),
            make_mat(&mut st, 64, 128, 0.1),
        );
        let cfg12 = dummy_text_cfg(128);
        let usrc = SyntheticMmSource {
            text_cfg: cfg12.clone(),
            tensors: ut,
        };
        let chunks = build_unified_mm_calib_chunks(&usrc, &cfg12).expect("12b mmcal chunks");
        assert!(
            chunks.len() >= 2,
            "expected vision + audio calibration chunks, got {}",
            chunks.len()
        );
        assert!(
            chunks.iter().any(|(_, bidir)| bidir.is_some()),
            "expected at least one bidirectional vision span chunk"
        );
        for (seq, _) in &chunks {
            assert!(!seq.is_empty());
            for row in seq {
                assert_eq!(row.len(), 128);
                assert!(row.iter().all(|v| v.is_finite()));
            }
        }
        // PLE E2B model must return empty unified mmcal chunks.
        let e2b_cfg = Gemma4Config::synthetic_e2b_tiny();
        assert!(
            build_unified_mm_calib_chunks(&usrc, &e2b_cfg)
                .unwrap()
                .is_empty()
        );
    }
}
