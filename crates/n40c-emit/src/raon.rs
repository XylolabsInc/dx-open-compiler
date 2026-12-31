// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! KRAFTON `Raon-1-nano` text-decoder compiler (`n40c compile-llm`) emitting native PCIe NPU card
//! `.n40` subgraphs packaged into a `.n40pack` (`N40P` v2) bundle with `ArchFamily::Raon1Nano`.
//!
//! Architecture coverage:
//! - 4-stream `Raon_mHC` residual routing (Helmert-basis doubly-stochastic chart on host)
//! - Hybrid 18 RDA (Raon Delta Attention: depthwise short conv + V-first gated delta rule) +
//!   6 NoPE gated MLA (Multi-head Latent Attention, 192-wide Q/K, 128-wide V, sigmoid output gate)
//! - SwiGLU MLP (`gate_up_proj` + `down_proj`)
//! - Per-Layer Embeddings (`embed_tokens_per_layer` Q8 host table + `ple_model_proj` +
//!   per-layer `ple_gate`/`ple_proj`/`ple_output_norm`)
//!
//! Host-resident token tables (`embed_tokens` and `embed_tokens_per_layer`) are quantized as
//! `HostTensorDtype::Q8` with per-row / per-(token, layer) `Fp32` scales so bundles never embed
//! uncompressed BF16 base weights.

use n40c_quant::PortableMath;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use n40c_container::N40File;
use n40c_ext::{
    ArchComponentRef, ArchFamily, HostTensorDtype, LayerQuantMeta, N40PackBuilder, N40PackReader,
    QuantMethodTag, QuantScheme, TensorLayout, W6PlanesMeta, XyloArch, XyloDynParams, XyloExt,
    XyloIoHints, XyloQuant,
};
use n40c_quant::{
    NPU40_W6_A16_CODE_MAX, NPU40_W6_PLANE_FACTOR, WeightQuantMethod,
    quantize_gptq_from_activations, quantize_per_channel_minmax, quantize_per_channel_mse,
};
use n40c_sim::validate_container;
use n40c_target::{Npu40GemmSpec, CoreMode, compile_npu40_gemm};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::gemma4::compute_shard_count_for_mode_resident_checked;
use crate::llm::{
    CompileLlmOptions, CompileLlmSummary, LlamaCalibData, LlmEvalReport, SafetensorEntry,
    argmax_f32, bf16_to_f32, check_a16_calib_entry, compute_per_channel_out_scales, cosine_f32,
    decode_host_tensor_f32 as decode_raw_host_f32, f16_to_f32, f32_slice_to_le_bytes,
    fwht_blocks_inplace, fwht_vecs, index_safetensors_file, kl_divergence_logits,
    matmul_batch_f32 as llm_matmul_batch_f32, matrix_row_rms, matvec_f32, nll_for_target,
    o16_fallback_step, o16_out_step, partition_oc_shards, rms_norm_f32, rms_vec,
};

fn matmul_batch_f32(w: &[f32], oc: usize, ic: usize, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
    llm_matmul_batch_f32(xs, w, oc, ic)
}

fn decode_host_tensor_f32(reader: &N40PackReader, name: &str) -> Result<Vec<f32>> {
    let entry = reader
        .manifest
        .find_entry(name)
        .ok_or_else(|| EmitError::Other(format!("host tensor '{name}' not found")))?;
    let dtype = entry.dtype;
    let raw = reader
        .read_entry(name)
        .map_err(|e| EmitError::Other(e.to_string()))?;
    Ok(decode_raw_host_f32(&raw, dtype))
}
use crate::sim::{CachedNpu40Linear, SimShard, run_shards_batch};
use crate::{EmitError, Result};

fn default_raon_model_type() -> String {
    "raon1_nano".to_string()
}

fn default_mla_latent_eps() -> f32 {
    1e-6
}

fn default_mhc_streams() -> usize {
    4
}

fn default_mhc_post_factor() -> f32 {
    2.0
}

fn default_mhc_selector_eps() -> f32 {
    1e-5
}

fn default_rda_decay_rank() -> usize {
    128
}

/// Normalized KRAFTON `Raon-1-nano` configuration stored inside `raon1_nano_config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Raon1NanoConfig {
    pub model_name: String,
    #[serde(default = "default_raon_model_type")]
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    #[serde(default = "default_mla_latent_eps")]
    pub mla_latent_norm_eps: f32,
    pub tie_word_embeddings: bool,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    // MLA
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub mla_use_nope: bool,
    pub mla_use_output_gate: bool,
    // RDA
    pub rda_num_heads: usize,
    pub rda_head_dim: usize,
    pub rda_conv_kernel_size: usize,
    #[serde(default = "default_rda_decay_rank")]
    pub rda_decay_rank: usize,
    pub rda_gate_lower_bound: Option<f32>,
    /// Length `num_hidden_layers`; `true` for RDA (linear attention), `false` for MLA.
    pub layer_is_rda: Vec<bool>,
    // Raon_mHC
    #[serde(default = "default_mhc_streams")]
    pub raon_mhc_streams: usize,
    #[serde(default = "default_mhc_post_factor")]
    pub raon_mhc_post_factor: f32,
    #[serde(default = "default_mhc_selector_eps")]
    pub raon_mhc_selector_eps: f32,
    // Per-Layer Embeddings
    #[serde(default)]
    pub per_layer_embedding_dim: usize,
}

impl Raon1NanoConfig {
    #[inline]
    pub fn is_rda_layer(&self, l: usize) -> bool {
        self.layer_is_rda.get(l).copied().unwrap_or(false)
    }

    #[inline]
    pub fn rda_proj_size(&self) -> usize {
        self.rda_num_heads * self.rda_head_dim
    }

    #[inline]
    pub fn mla_q_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    #[inline]
    pub fn mla_q_dim(&self) -> usize {
        self.num_attention_heads * self.mla_q_head_dim()
    }

    #[inline]
    pub fn mla_kv_b_dim(&self) -> usize {
        self.num_attention_heads * (self.qk_nope_head_dim + self.v_head_dim)
    }

    #[inline]
    pub fn mla_v_dim(&self) -> usize {
        self.num_attention_heads * self.v_head_dim
    }

    #[inline]
    pub fn mla_in_proj_dim(&self) -> usize {
        self.q_lora_rank
            + self.kv_lora_rank
            + self.qk_rope_head_dim
            + if self.mla_use_output_gate {
                self.mla_v_dim()
            } else {
                0
            }
    }

    #[inline]
    pub fn mhc_rows(&self) -> usize {
        let n = self.raon_mhc_streams;
        2 * n + (n - 1) * (n - 1)
    }

    #[inline]
    pub fn has_ple(&self) -> bool {
        self.per_layer_embedding_dim > 0
    }

    /// Returns true if any emitted projection uses 16-bit input or output activations.
    pub fn emits_any_a16(&self, opts: &CompileLlmOptions) -> bool {
        opts.uses_any_a16()
    }

    pub fn from_hf_config_json(path: &Path, fallback_name: &str) -> Result<Self> {
        let txt = std::fs::read_to_string(path)
            .map_err(|e| EmitError::Other(format!("reading {}: {e}", path.display())))?;
        let v: serde_json::Value = serde_json::from_str(&txt)
            .map_err(|e| EmitError::Other(format!("parsing {}: {e}", path.display())))?;
        let model_type = v
            .get("model_type")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("raon1_nano")
            .to_string();
        if model_type != "raon1_nano" {
            return Err(EmitError::Other(format!(
                "expected model_type='raon1_nano', got '{model_type}'"
            )));
        }
        let u = |k: &str, d: usize| -> usize {
            v.get(k)
                .and_then(serde_json::Value::as_u64)
                .map_or(d, |x| x as usize)
        };
        let f = |k: &str, d: f32| -> f32 {
            v.get(k)
                .and_then(serde_json::Value::as_f64)
                .map_or(d, |x| x as f32)
        };
        let b = |k: &str, d: bool| -> bool {
            v.get(k).and_then(serde_json::Value::as_bool).unwrap_or(d)
        };

        let hidden_size = u("hidden_size", 1536);
        let intermediate_size = u("intermediate_size", 6144);
        let num_hidden_layers = u("num_hidden_layers", 24);
        let num_attention_heads = u("num_attention_heads", 32);
        let head_dim = u("head_dim", 128);
        let vocab_size = u("vocab_size", 259_840);
        let max_position_embeddings = u("max_position_embeddings", 262_144);
        let rms_norm_eps = f("rms_norm_eps", 1e-6);
        let mla_latent_norm_eps = f("mla_latent_norm_eps", rms_norm_eps);
        let tie_word_embeddings = b("tie_word_embeddings", true);
        let bos_token_id = v
            .get("bos_token_id")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as u32);
        let mut eos_token_ids = match v.get("eos_token_id") {
            Some(serde_json::Value::Number(n)) => {
                n.as_u64().map(|x| vec![x as u32]).unwrap_or_default()
            }
            Some(serde_json::Value::Array(arr)) => arr
                .iter()
                .filter_map(|x| x.as_u64().map(|y| y as u32))
                .collect(),
            _ => Vec::new(),
        };
        if eos_token_ids.is_empty() {
            // Check sibling generation_config.json if present.
            if let Some(dir) = path.parent()
                && let Ok(gtxt) = std::fs::read_to_string(dir.join("generation_config.json"))
                && let Ok(gv) = serde_json::from_str::<serde_json::Value>(&gtxt)
            {
                match gv.get("eos_token_id") {
                    Some(serde_json::Value::Number(n)) => {
                        if let Some(x) = n.as_u64() {
                            eos_token_ids.push(x as u32);
                        }
                    }
                    Some(serde_json::Value::Array(arr)) => {
                        for x in arr {
                            if let Some(y) = x.as_u64() {
                                eos_token_ids.push(y as u32);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if eos_token_ids.is_empty() {
            eos_token_ids = vec![259_202, 259_200];
        }

        let rda = v.get("rda_config");
        let rda_num_heads = rda
            .and_then(|r| r.get("num_heads"))
            .and_then(serde_json::Value::as_u64)
            .map_or(16, |x| x as usize);
        let rda_head_dim = rda
            .and_then(|r| r.get("head_dim"))
            .and_then(serde_json::Value::as_u64)
            .map_or(head_dim, |x| x as usize);
        let rda_conv_kernel_size = rda
            .and_then(|r| r.get("conv_kernel_size"))
            .and_then(serde_json::Value::as_u64)
            .map_or(4, |x| x as usize);
        let rda_decay_rank = u("rda_decay_rank", 128);
        let rda_gate_lower_bound = match rda.and_then(|r| r.get("gate_lower_bound")) {
            Some(serde_json::Value::Null) => None,
            Some(val) => val.as_f64().map(|x| x as f32),
            None => Some(-5.0),
        };
        let mut layer_is_rda = vec![false; num_hidden_layers];
        if let Some(arr) = rda
            .and_then(|r| r.get("rda_layers"))
            .and_then(serde_json::Value::as_array)
        {
            for idx_val in arr {
                if let Some(one_based) = idx_val.as_u64() {
                    let z = one_based.saturating_sub(1) as usize;
                    if z < num_hidden_layers {
                        layer_is_rda[z] = true;
                    }
                }
            }
        } else {
            // Released default: 3 RDA + 1 MLA repeating.
            for (i, flag) in layer_is_rda.iter_mut().enumerate() {
                *flag = (i + 1) % 4 != 0;
            }
        }

        let raon_mhc_streams = u("raon_mhc_streams", 4);
        let raon_mhc_post_factor = f("raon_mhc_post_factor", 2.0);
        let raon_mhc_selector_eps = f("raon_mhc_selector_eps", 1e-5);
        let per_layer_embedding_dim = u("per_layer_embedding_dim", 256);

        Ok(Self {
            model_name: fallback_name.to_string(),
            model_type,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            head_dim,
            vocab_size,
            max_position_embeddings,
            rms_norm_eps,
            mla_latent_norm_eps,
            tie_word_embeddings,
            bos_token_id,
            eos_token_ids,
            q_lora_rank: u("q_lora_rank", 512),
            kv_lora_rank: u("kv_lora_rank", 512),
            qk_nope_head_dim: u("qk_nope_head_dim", 128),
            qk_rope_head_dim: u("qk_rope_head_dim", 64),
            v_head_dim: u("v_head_dim", 128),
            mla_use_nope: b("mla_use_nope", true),
            mla_use_output_gate: b("mla_use_output_gate", true),
            rda_num_heads,
            rda_head_dim,
            rda_conv_kernel_size,
            rda_decay_rank,
            rda_gate_lower_bound,
            layer_is_rda,
            raon_mhc_streams,
            raon_mhc_post_factor,
            raon_mhc_selector_eps,
            per_layer_embedding_dim,
        })
    }

    pub fn synthetic_tiny() -> Self {
        Self {
            model_name: "synthetic-raon1-nano-tiny".to_string(),
            model_type: "raon1_nano".to_string(),
            hidden_size: 256,
            intermediate_size: 512,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            head_dim: 64,
            vocab_size: 512,
            max_position_embeddings: 256,
            rms_norm_eps: 1e-6,
            mla_latent_norm_eps: 1e-6,
            tie_word_embeddings: true,
            bos_token_id: Some(1),
            eos_token_ids: vec![2],
            q_lora_rank: 256,
            kv_lora_rank: 256,
            qk_nope_head_dim: 32,
            qk_rope_head_dim: 32,
            v_head_dim: 64,
            mla_use_nope: true,
            mla_use_output_gate: true,
            rda_num_heads: 4,
            rda_head_dim: 64,
            rda_conv_kernel_size: 4,
            rda_decay_rank: 32,
            rda_gate_lower_bound: Some(-5.0),
            layer_is_rda: vec![true, false],
            raon_mhc_streams: 4,
            raon_mhc_post_factor: 2.0,
            raon_mhc_selector_eps: 1e-5,
            per_layer_embedding_dim: 256,
        }
    }
}

/// Detect whether `config.json` describes a `Raon-1-nano` model.
pub fn is_raon1_nano_config_json(path: &Path) -> bool {
    let Ok(txt) = std::fs::read_to_string(path) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) else {
        return false;
    };
    v.get("model_type")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|s| s == "raon1_nano")
}

// ============================================================================
// Math helpers (exact Raon-1-nano ops)
// ============================================================================

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).p_exp())
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).p_exp())
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.p_exp()
    } else {
        (1.0 + x.p_exp()).p_ln()
    }
}

#[inline]
fn logsigmoid_f32(x: f32) -> f32 {
    -softplus_f32(-x)
}

#[inline]
fn gelu_tanh_f32(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const COEFF: f32 = 0.044_715;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + COEFF * x * x * x)).p_tanh())
}

fn helmert_basis(n: usize) -> Vec<f32> {
    let nm = n - 1;
    let mut q = vec![0.0f32; n * nm];
    for k in 1..n {
        let denom = ((k * (k + 1)) as f32).sqrt();
        for r in 0..k {
            q[r * nm + (k - 1)] = 1.0 / denom;
        }
        q[k * nm + (k - 1)] = -(k as f32) / denom;
    }
    q
}

fn mhc_chart_b(n: usize) -> Vec<f32> {
    let mut b = vec![0.5 / (n as f32); n * n];
    for i in 0..n {
        b[i * n + i] += 0.5;
    }
    b
}

#[derive(Clone)]
struct MhcSite {
    /// `[2*n + (n-1)^2, n*c]` row-major: `[phi_pre; phi_post; phi_z]`.
    weight: Vec<f32>,
    alpha_pre: f32,
    alpha_post: f32,
    alpha_z: f32,
    eta: f32,
    b_pre: Vec<f32>,
    b_post: Vec<f32>,
    b_z: Vec<f32>,
}

impl MhcSite {
    fn pack_params(&self) -> Vec<f32> {
        let mut p = Vec::with_capacity(4 + self.b_pre.len() + self.b_post.len() + self.b_z.len());
        p.push(self.alpha_pre);
        p.push(self.alpha_post);
        p.push(self.alpha_z);
        p.push(self.eta);
        p.extend_from_slice(&self.b_pre);
        p.extend_from_slice(&self.b_post);
        p.extend_from_slice(&self.b_z);
        p
    }

    /// Compute `(h_pre [n], h_post [n], h_res [n*n])` for one token `stream_flat [n*c]`.
    fn route(
        &self,
        stream_flat: &[f32],
        n: usize,
        eps: f32,
        post_factor: f32,
        helmert: &[f32],
        chart_b: &[f32],
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let nc = stream_flat.len();
        let nm = n - 1;
        let rows = 2 * n + nm * nm;
        let mean_sq: f32 = stream_flat.iter().map(|&v| v * v).sum::<f32>() / (nc as f32);
        let inv = (mean_sq + eps).sqrt().recip();

        let mut z = vec![0.0f32; rows];
        for (r, zr) in z.iter_mut().enumerate() {
            let w_row = &self.weight[r * nc..(r + 1) * nc];
            let dot: f32 = w_row
                .iter()
                .zip(stream_flat.iter())
                .map(|(&w, &x)| w * x)
                .sum();
            *zr = dot * inv;
        }

        let mut h_pre = vec![0.0f32; n];
        let mut h_post = vec![0.0f32; n];
        for i in 0..n {
            h_pre[i] = sigmoid_f32(self.alpha_pre * z[i] + self.b_pre[i]);
            h_post[i] = post_factor * sigmoid_f32(self.alpha_post * z[n + i] + self.b_post[i]);
        }
        let mut t_z = vec![0.0f32; nm * nm];
        for k in 0..nm * nm {
            t_z[k] = self.alpha_z * z[2 * n + k] + self.b_z[k];
        }

        // e = Q @ t_z @ Q^T  ([n, nm] @ [nm, nm] @ [nm, n])
        let mut qt = vec![0.0f32; n * nm];
        for i in 0..n {
            for k in 0..nm {
                let mut acc = 0.0f32;
                for m in 0..nm {
                    acc += helmert[i * nm + m] * t_z[m * nm + k];
                }
                qt[i * nm + k] = acc;
            }
        }
        let mut e = vec![0.0f32; n * n];
        let mut rho = 0.0f32;
        for i in 0..n {
            for j in 0..n {
                let mut acc = 0.0f32;
                for k in 0..nm {
                    acc += qt[i * nm + k] * helmert[j * nm + k];
                }
                e[i * n + j] = acc;
                let ratio = -acc / chart_b[i * n + j];
                if ratio > rho {
                    rho = ratio;
                }
            }
        }
        let gamma = sigmoid_f32(self.eta);
        let inv_1p_rho = 1.0 / (1.0 + rho);
        let mut h_res = vec![0.0f32; n * n];
        for i in 0..n {
            for j in 0..n {
                let phi = chart_b[i * n + j] + e[i * n + j] * inv_1p_rho;
                let eye = if i == j { 1.0 } else { 0.0 };
                h_res[i * n + j] = (1.0 - gamma) * eye + gamma * phi;
            }
        }
        (h_pre, h_post, h_res)
    }
}

fn mhc_aggregate(stream_flat: &[f32], h_pre: &[f32], n: usize, c: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; c];
    for s in 0..n {
        let hp = h_pre[s];
        let src = &stream_flat[s * c..(s + 1) * c];
        for (o, &v) in out.iter_mut().zip(src.iter()) {
            *o += hp * v;
        }
    }
    out
}

fn mhc_mix_inplace(
    stream_flat: &mut [f32],
    branch_out: &[f32],
    h_post: &[f32],
    h_res: &[f32],
    n: usize,
    c: usize,
) {
    let prev = stream_flat.to_vec();
    for i in 0..n {
        let dst = &mut stream_flat[i * c..(i + 1) * c];
        let hp = h_post[i];
        for d in 0..c {
            let mut acc = hp * branch_out[d];
            for j in 0..n {
                acc += h_res[i * n + j] * prev[j * c + d];
            }
            dst[d] = acc;
        }
    }
}

// ============================================================================
// Weight Sources
// ============================================================================

fn decode_raw_slice_to_f32(raw: &[u8], dtype: &str, out: &mut [f32]) -> Result<()> {
    match dtype {
        "BF16" => {
            for (dst, b) in out.iter_mut().zip(raw.as_chunks::<2>().0) {
                *dst = bf16_to_f32(u16::from_le_bytes(*b));
            }
        }
        "F16" => {
            for (dst, b) in out.iter_mut().zip(raw.as_chunks::<2>().0) {
                *dst = f16_to_f32(u16::from_le_bytes(*b));
            }
        }
        "F32" => {
            for (dst, b) in out.iter_mut().zip(raw.as_chunks::<4>().0) {
                *dst = f32::from_le_bytes(*b);
            }
        }
        other => {
            return Err(EmitError::Other(format!(
                "unsupported safetensors dtype '{other}'"
            )));
        }
    }
    Ok(())
}

fn dtype_elem_bytes(dtype: &str) -> Result<usize> {
    match dtype {
        "BF16" | "F16" => Ok(2),
        "F32" => Ok(4),
        other => Err(EmitError::Other(format!(
            "unsupported safetensors dtype '{other}'"
        ))),
    }
}

pub trait Raon1NanoWeightSource: Sync {
    fn config(&self) -> &Raon1NanoConfig;
    fn has_tensor(&self, name: &str) -> bool;
    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)>;
    fn read_rows_f32(&self, name: &str, row_indices: &[usize]) -> Result<(usize, Vec<Vec<f32>>)>;
    fn quantize_rows_q8(
        &self,
        name: &str,
        keep_cols: usize,
        group_cols: usize,
    ) -> Result<(Vec<u8>, Vec<f32>, Vec<u64>)>;
    fn read_optional_file(&self, filename: &str) -> Option<Vec<u8>> {
        let _ = filename;
        None
    }
}

pub struct Raon1NanoSafetensorsDir {
    dir: PathBuf,
    config: Raon1NanoConfig,
    index: HashMap<String, SafetensorEntry>,
}

impl Raon1NanoSafetensorsDir {
    pub fn open(dir: &Path) -> Result<Self> {
        let fallback_name = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("raon1-nano");
        let config = Raon1NanoConfig::from_hf_config_json(&dir.join("config.json"), fallback_name)?;
        let mut index = HashMap::new();
        let idx_path = dir.join("model.safetensors.index.json");
        if idx_path.exists() {
            let txt = std::fs::read_to_string(&idx_path)
                .map_err(|e| EmitError::Other(format!("reading {}: {e}", idx_path.display())))?;
            let v: serde_json::Value = serde_json::from_str(&txt)
                .map_err(|e| EmitError::Other(format!("parsing index json: {e}")))?;
            let mut shards: Vec<String> = v
                .get("weight_map")
                .and_then(serde_json::Value::as_object)
                .map(|m| {
                    m.values()
                        .filter_map(|x| x.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            shards.sort();
            shards.dedup();
            for sf in shards {
                index_safetensors_file(&dir.join(sf), &mut index)?;
            }
        } else {
            let single = dir.join("model.safetensors");
            if !single.exists() {
                return Err(EmitError::Other(format!(
                    "no model.safetensors or model.safetensors.index.json in {}",
                    dir.display()
                )));
            }
            index_safetensors_file(&single, &mut index)?;
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            config,
            index,
        })
    }

    fn resolve_entry(&self, name: &str) -> Result<&SafetensorEntry> {
        if let Some(e) = self.index.get(name) {
            return Ok(e);
        }
        if name == "lm_head.weight"
            && self.config.tie_word_embeddings
            && let Some(e) = self.index.get("model.embed_tokens.weight")
        {
            return Ok(e);
        }
        Err(EmitError::Other(format!(
            "tensor '{name}' not found in Raon1Nano safetensors"
        )))
    }
}

impl Raon1NanoWeightSource for Raon1NanoSafetensorsDir {
    fn config(&self) -> &Raon1NanoConfig {
        &self.config
    }

    fn has_tensor(&self, name: &str) -> bool {
        self.resolve_entry(name).is_ok()
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let entry = self.resolve_entry(name)?;
        let mut f = File::open(&entry.file_path)
            .map_err(|e| EmitError::Other(format!("opening {}: {e}", entry.file_path.display())))?;
        f.seek(SeekFrom::Start(entry.data_start))
            .map_err(|e| EmitError::Other(format!("seeking '{name}': {e}")))?;
        let mut raw = vec![0u8; entry.byte_len];
        f.read_exact(&mut raw)
            .map_err(|e| EmitError::Other(format!("reading '{name}': {e}")))?;
        let elem_bytes = dtype_elem_bytes(&entry.dtype)?;
        let mut out = vec![0.0f32; entry.byte_len / elem_bytes];
        decode_raw_slice_to_f32(&raw, &entry.dtype, &mut out)?;
        Ok((entry.shape.clone(), out))
    }

    fn read_rows_f32(&self, name: &str, row_indices: &[usize]) -> Result<(usize, Vec<Vec<f32>>)> {
        let entry = self.resolve_entry(name)?;
        if entry.shape.len() != 2 {
            return Err(EmitError::Other(format!(
                "expected 2D tensor for '{name}', got {:?}",
                entry.shape
            )));
        }
        let n_rows = entry.shape[0];
        let cols = entry.shape[1];
        let elem_bytes = dtype_elem_bytes(&entry.dtype)?;
        let row_bytes = cols * elem_bytes;
        let mut f = File::open(&entry.file_path)
            .map_err(|e| EmitError::Other(format!("opening {}: {e}", entry.file_path.display())))?;
        let mut raw = vec![0u8; row_bytes];
        let mut out = Vec::with_capacity(row_indices.len());
        for &r in row_indices {
            let idx = r % n_rows;
            let off = entry.data_start + (idx as u64) * (row_bytes as u64);
            f.seek(SeekFrom::Start(off))
                .map_err(|e| EmitError::Other(format!("seeking row {idx} of '{name}': {e}")))?;
            f.read_exact(&mut raw)
                .map_err(|e| EmitError::Other(format!("reading row {idx} of '{name}': {e}")))?;
            let mut row = vec![0.0f32; cols];
            decode_raw_slice_to_f32(&raw, &entry.dtype, &mut row)?;
            out.push(row);
        }
        Ok((cols, out))
    }

    fn quantize_rows_q8(
        &self,
        name: &str,
        keep_cols: usize,
        group_cols: usize,
    ) -> Result<(Vec<u8>, Vec<f32>, Vec<u64>)> {
        let entry = self.resolve_entry(name)?;
        if entry.shape.len() != 2 {
            return Err(EmitError::Other(format!(
                "expected 2D tensor for '{name}', got {:?}",
                entry.shape
            )));
        }
        let n_rows = entry.shape[0];
        let full_cols = entry.shape[1];
        if keep_cols == 0 || keep_cols > full_cols || !keep_cols.is_multiple_of(group_cols) {
            return Err(EmitError::Other(format!(
                "invalid keep_cols={keep_cols} / group_cols={group_cols} for '{name}' shape {:?}",
                entry.shape
            )));
        }
        let groups_per_row = keep_cols / group_cols;
        let elem_bytes = dtype_elem_bytes(&entry.dtype)?;
        let row_bytes = full_cols * elem_bytes;
        let keep_bytes = keep_cols * elem_bytes;

        let mut f = File::open(&entry.file_path)
            .map_err(|e| EmitError::Other(format!("opening {}: {e}", entry.file_path.display())))?;
        f.seek(SeekFrom::Start(entry.data_start))
            .map_err(|e| EmitError::Other(format!("seeking '{name}': {e}")))?;

        let chunk_rows = 4096usize.min(n_rows.max(1));
        let mut raw_buf = vec![0u8; chunk_rows * row_bytes];
        let mut q8_out = vec![0u8; n_rows * keep_cols];
        let mut scales_out = vec![0.0f32; n_rows * groups_per_row];

        let mut row0 = 0usize;
        while row0 < n_rows {
            let take = (n_rows - row0).min(chunk_rows);
            f.read_exact(&mut raw_buf[..take * row_bytes])
                .map_err(|e| EmitError::Other(format!("reading rows {row0}.. of '{name}': {e}")))?;
            let q_chunk = &mut q8_out[row0 * keep_cols..(row0 + take) * keep_cols];
            let s_chunk = &mut scales_out[row0 * groups_per_row..(row0 + take) * groups_per_row];
            let raw_slice = &raw_buf[..take * row_bytes];
            let dtype = entry.dtype.as_str();

            q_chunk
                .par_chunks_mut(keep_cols)
                .zip(s_chunk.par_chunks_mut(groups_per_row))
                .enumerate()
                .try_for_each(|(ri, (q_row, s_row))| -> Result<()> {
                    let src_raw = &raw_slice[ri * row_bytes..ri * row_bytes + keep_bytes];
                    let mut vals = vec![0.0f32; keep_cols];
                    decode_raw_slice_to_f32(src_raw, dtype, &mut vals)?;
                    for g in 0..groups_per_row {
                        let gs = &vals[g * group_cols..(g + 1) * group_cols];
                        let amax = gs.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                        let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 };
                        let inv = 1.0 / scale;
                        s_row[g] = scale;
                        let dst = &mut q_row[g * group_cols..(g + 1) * group_cols];
                        for (d, &v) in dst.iter_mut().zip(gs.iter()) {
                            let qi = (v * inv).round().clamp(-127.0, 127.0) as i8;
                            *d = qi as u8;
                        }
                    }
                    Ok(())
                })?;
            row0 += take;
        }
        Ok((q8_out, scales_out, vec![n_rows as u64, keep_cols as u64]))
    }

    fn read_optional_file(&self, filename: &str) -> Option<Vec<u8>> {
        std::fs::read(self.dir.join(filename)).ok()
    }
}

/// Deterministic synthetic `Raon1Nano` weights for unit testing.
pub struct SyntheticRaon1NanoModel {
    config: Raon1NanoConfig,
    tensors: HashMap<String, (Vec<usize>, Vec<f32>)>,
}

impl SyntheticRaon1NanoModel {
    pub fn generate(config: Raon1NanoConfig, seed: u64) -> Self {
        let st = std::cell::Cell::new(seed.wrapping_add(0x9E37_79B9_7F4A_7C15));
        let next_f = || -> f32 {
            let v = st
                .get()
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            st.set(v);
            let u = ((v >> 33) as u32) as f32 / (u32::MAX as f32);
            u * 2.0 - 1.0
        };
        let make_mat = |rows: usize, cols: usize, scale: f32| -> (Vec<usize>, Vec<f32>) {
            let data: Vec<f32> = (0..rows * cols).map(|_| next_f() * scale).collect();
            (vec![rows, cols], data)
        };
        let make_norm = |dim: usize| -> (Vec<usize>, Vec<f32>) {
            let data: Vec<f32> = (0..dim).map(|_| 1.0 + next_f() * 0.05).collect();
            (vec![dim], data)
        };

        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let n_l = config.num_hidden_layers;
        let n = config.raon_mhc_streams;
        let nm = n - 1;
        let mut tensors = HashMap::new();

        let emb = make_mat(config.vocab_size, h, 0.08);
        tensors.insert("model.embed_tokens.weight".into(), emb.clone());
        tensors.insert("lm_head.weight".into(), emb);
        tensors.insert("model.norm.weight".into(), make_norm(h));

        if config.has_ple() {
            let ple = config.per_layer_embedding_dim;
            tensors.insert(
                "model.per_layer_inputs.table".into(),
                make_mat(config.vocab_size, n_l * ple, 0.05),
            );
            tensors.insert(
                "model.per_layer_inputs.embedding_projection".into(),
                make_mat(n_l * ple, h, 0.06),
            );
            tensors.insert(
                "model.per_layer_inputs.projection_norm.weight".into(),
                make_norm(ple),
            );
        }

        let inv_h = (h as f32).sqrt().recip() * 0.5;
        for l in 0..n_l {
            tensors.insert(
                format!("model.layers.{l}.input_layernorm.weight"),
                make_norm(h),
            );
            tensors.insert(
                format!("model.layers.{l}.post_attention_layernorm.weight"),
                make_norm(h),
            );
            for site in ["self_attn_raon_mhc", "mlp_raon_mhc"] {
                let p = format!("model.layers.{l}.{site}");
                tensors.insert(format!("{p}.phi_pre"), make_mat(n, n * h, 0.02));
                tensors.insert(format!("{p}.phi_post"), make_mat(n, n * h, 0.02));
                tensors.insert(format!("{p}.alpha_pre"), (vec![], vec![0.2]));
                tensors.insert(format!("{p}.alpha_post"), (vec![], vec![0.2]));
                tensors.insert(format!("{p}.b_pre"), (vec![n], vec![0.0; n]));
                tensors.insert(format!("{p}.b_post"), (vec![n], vec![0.0; n]));
                tensors.insert(format!("{p}.res.phi_z"), make_mat(nm * nm, n * h, 0.02));
                tensors.insert(format!("{p}.res.alpha_z"), (vec![], vec![0.2]));
                tensors.insert(format!("{p}.res.b_z"), (vec![nm * nm], vec![0.0; nm * nm]));
                tensors.insert(format!("{p}.res.eta"), (vec![], vec![-1.0]));
            }
            if config.is_rda_layer(l) {
                let ps = config.rda_proj_size();
                let ksz = config.rda_conv_kernel_size;
                let dr = config.rda_decay_rank;
                let nh = config.rda_num_heads;
                let hd = config.rda_head_dim;
                for name in ["q_proj", "k_proj", "v_proj", "g_proj"] {
                    tensors.insert(
                        format!("model.layers.{l}.self_attn.{name}.weight"),
                        make_mat(ps, h, inv_h),
                    );
                }
                tensors.insert(
                    format!("model.layers.{l}.self_attn.o_proj.weight"),
                    make_mat(h, ps, (ps as f32).sqrt().recip() * 0.5),
                );
                for cname in ["q_conv1d", "k_conv1d", "v_conv1d"] {
                    tensors.insert(
                        format!("model.layers.{l}.self_attn.{cname}.weight"),
                        make_mat(ps, ksz, 0.25),
                    );
                }
                tensors.insert(
                    format!("model.layers.{l}.self_attn.f_a_proj.weight"),
                    make_mat(dr, h, inv_h),
                );
                tensors.insert(
                    format!("model.layers.{l}.self_attn.f_b_proj.weight"),
                    make_mat(ps, dr, (dr as f32).sqrt().recip() * 0.5),
                );
                tensors.insert(
                    format!("model.layers.{l}.self_attn.b_proj.weight"),
                    make_mat(nh, h, inv_h),
                );
                tensors.insert(
                    format!("model.layers.{l}.self_attn.rda_w_proj.weight"),
                    make_mat(nh, h, inv_h),
                );
                tensors.insert(
                    format!("model.layers.{l}.self_attn.A_log"),
                    (vec![nh], vec![-0.5; nh]),
                );
                tensors.insert(
                    format!("model.layers.{l}.self_attn.dt_bias"),
                    (vec![ps], vec![0.1; ps]),
                );
                tensors.insert(
                    format!("model.layers.{l}.self_attn.o_norm.weight"),
                    make_norm(hd),
                );
            } else {
                tensors.insert(
                    format!("model.layers.{l}.self_attn.q_a_proj.weight"),
                    make_mat(config.q_lora_rank, h, inv_h),
                );
                tensors.insert(
                    format!("model.layers.{l}.self_attn.q_a_layernorm.weight"),
                    make_norm(config.q_lora_rank),
                );
                tensors.insert(
                    format!("model.layers.{l}.self_attn.q_b_proj.weight"),
                    make_mat(
                        config.mla_q_dim(),
                        config.q_lora_rank,
                        (config.q_lora_rank as f32).sqrt().recip() * 0.5,
                    ),
                );
                tensors.insert(
                    format!("model.layers.{l}.self_attn.kv_a_proj_with_mqa.weight"),
                    make_mat(config.kv_lora_rank + config.qk_rope_head_dim, h, inv_h),
                );
                tensors.insert(
                    format!("model.layers.{l}.self_attn.kv_a_layernorm.weight"),
                    make_norm(config.kv_lora_rank),
                );
                tensors.insert(
                    format!("model.layers.{l}.self_attn.kv_b_proj.weight"),
                    make_mat(
                        config.mla_kv_b_dim(),
                        config.kv_lora_rank,
                        (config.kv_lora_rank as f32).sqrt().recip() * 0.5,
                    ),
                );
                if config.mla_use_output_gate {
                    tensors.insert(
                        format!("model.layers.{l}.self_attn.g_proj.weight"),
                        make_mat(config.mla_v_dim(), h, inv_h),
                    );
                }
                tensors.insert(
                    format!("model.layers.{l}.self_attn.o_proj.weight"),
                    make_mat(
                        h,
                        config.mla_v_dim(),
                        (config.mla_v_dim() as f32).sqrt().recip() * 0.5,
                    ),
                );
            }
            tensors.insert(
                format!("model.layers.{l}.mlp.gate_proj.weight"),
                make_mat(inter, h, inv_h),
            );
            tensors.insert(
                format!("model.layers.{l}.mlp.up_proj.weight"),
                make_mat(inter, h, inv_h),
            );
            tensors.insert(
                format!("model.layers.{l}.mlp.down_proj.weight"),
                make_mat(h, inter, (inter as f32).sqrt().recip() * 0.5),
            );
            if config.has_ple() {
                let ple = config.per_layer_embedding_dim;
                tensors.insert(
                    format!("model.layers.{l}.per_layer_input_gate.gate"),
                    make_mat(ple, h, inv_h),
                );
                tensors.insert(
                    format!("model.layers.{l}.per_layer_input_gate.projection"),
                    make_mat(h, ple, (ple as f32).sqrt().recip() * 0.5),
                );
                tensors.insert(
                    format!("model.layers.{l}.per_layer_input_gate.output_norm.weight"),
                    make_norm(h),
                );
            }
        }
        Self { config, tensors }
    }
}

impl Raon1NanoWeightSource for SyntheticRaon1NanoModel {
    fn config(&self) -> &Raon1NanoConfig {
        &self.config
    }

    fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        self.tensors
            .get(name)
            .cloned()
            .ok_or_else(|| EmitError::Other(format!("missing synthetic tensor '{name}'")))
    }

    fn read_rows_f32(&self, name: &str, row_indices: &[usize]) -> Result<(usize, Vec<Vec<f32>>)> {
        let (sh, data) = self.read_tensor_f32(name)?;
        let n_rows = sh[0];
        let cols = sh[1];
        let mut out = Vec::with_capacity(row_indices.len());
        for &r in row_indices {
            let idx = r % n_rows;
            out.push(data[idx * cols..(idx + 1) * cols].to_vec());
        }
        Ok((cols, out))
    }

    fn quantize_rows_q8(
        &self,
        name: &str,
        keep_cols: usize,
        group_cols: usize,
    ) -> Result<(Vec<u8>, Vec<f32>, Vec<u64>)> {
        let (sh, data) = self.read_tensor_f32(name)?;
        let n_rows = sh[0];
        let full_cols = sh[1];
        let groups_per_row = keep_cols / group_cols;
        let mut q8_out = vec![0u8; n_rows * keep_cols];
        let mut scales_out = vec![0.0f32; n_rows * groups_per_row];
        for r in 0..n_rows {
            let row = &data[r * full_cols..r * full_cols + keep_cols];
            for g in 0..groups_per_row {
                let gs = &row[g * group_cols..(g + 1) * group_cols];
                let amax = gs.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 };
                scales_out[r * groups_per_row + g] = scale;
                for (i, &v) in gs.iter().enumerate() {
                    q8_out[r * keep_cols + g * group_cols + i] =
                        (v / scale).round().clamp(-127.0, 127.0) as i8 as u8;
                }
            }
        }
        Ok((q8_out, scales_out, vec![n_rows as u64, keep_cols as u64]))
    }
}

fn load_mhc_site<S: Raon1NanoWeightSource>(
    src: &S,
    prefix: &str,
    n: usize,
    c: usize,
) -> Result<MhcSite> {
    let (_, phi_pre) = src.read_tensor_f32(&format!("{prefix}.phi_pre"))?;
    let (_, phi_post) = src.read_tensor_f32(&format!("{prefix}.phi_post"))?;
    let (_, phi_z) = src.read_tensor_f32(&format!("{prefix}.res.phi_z"))?;
    let mut weight = Vec::with_capacity(phi_pre.len() + phi_post.len() + phi_z.len());
    weight.extend_from_slice(&phi_pre);
    weight.extend_from_slice(&phi_post);
    weight.extend_from_slice(&phi_z);
    let expected = (2 * n + (n - 1) * (n - 1)) * n * c;
    if weight.len() != expected {
        return Err(EmitError::Other(format!(
            "{prefix} mhc weight len mismatch: got {}, expected {expected}",
            weight.len()
        )));
    }
    let (_, a_pre) = src.read_tensor_f32(&format!("{prefix}.alpha_pre"))?;
    let (_, a_post) = src.read_tensor_f32(&format!("{prefix}.alpha_post"))?;
    let (_, a_z) = src.read_tensor_f32(&format!("{prefix}.res.alpha_z"))?;
    let (_, eta) = src.read_tensor_f32(&format!("{prefix}.res.eta"))?;
    let (_, b_pre) = src.read_tensor_f32(&format!("{prefix}.b_pre"))?;
    let (_, b_post) = src.read_tensor_f32(&format!("{prefix}.b_post"))?;
    let (_, b_z) = src.read_tensor_f32(&format!("{prefix}.res.b_z"))?;
    Ok(MhcSite {
        weight,
        alpha_pre: a_pre[0],
        alpha_post: a_post[0],
        alpha_z: a_z[0],
        eta: eta[0],
        b_pre,
        b_post,
        b_z,
    })
}

fn apply_short_conv_seq(
    x: &[Vec<f32>],
    conv_w: &[f32],
    channels: usize,
    k: usize,
) -> Vec<Vec<f32>> {
    let t_len = x.len();
    let mut out = vec![vec![0.0f32; channels]; t_len];
    for (t, out_t) in out.iter_mut().enumerate() {
        for c in 0..channels {
            let w_row = &conv_w[c * k..(c + 1) * k];
            let mut acc = 0.0f32;
            for (j, &w) in w_row.iter().enumerate() {
                let src_t = (t as isize) - ((k - 1 - j) as isize);
                if src_t >= 0 {
                    acc += w * x[src_t as usize][c];
                }
            }
            out_t[c] = silu_f32(acc);
        }
    }
    out
}

// ============================================================================
// FP32 Reference Forward & Calibration
// ============================================================================

fn record_proj_calib(
    out_scales: &mut BTreeMap<String, Vec<f32>>,
    calib_inputs: &mut BTreeMap<String, Vec<Vec<f32>>>,
    key: &str,
    xs: &[Vec<f32>],
    ys: &[Vec<f32>],
    collect_gptq_inputs: bool,
    hadamard_blk: usize,
) {
    if xs.is_empty() || ys.is_empty() {
        return;
    }
    let ic = xs[0].len();
    let oc = ys[0].len();
    let ones = vec![1.0f32; ic];
    let xs_rot = if hadamard_blk > 1 {
        Some(fwht_vecs(xs, hadamard_blk))
    } else {
        None
    };
    let xs_eff = xs_rot.as_deref().unwrap_or(xs);
    let sc = compute_per_channel_out_scales(xs_eff, ys, &ones, oc);
    match out_scales.get_mut(key) {
        Some(prev) if prev.len() == sc.len() => {
            for (a, b) in prev.iter_mut().zip(sc) {
                *a = a.max(b);
            }
        }
        _ => {
            out_scales.insert(key.to_string(), sc);
        }
    }
    if collect_gptq_inputs {
        calib_inputs
            .entry(key.to_string())
            .or_default()
            .extend(xs_eff.iter().cloned());
    }
}

pub fn forward_raon_fp32_chunks<S: Raon1NanoWeightSource>(
    src: &S,
    chunks: &[&[usize]],
    max_layers: Option<usize>,
    collect_gptq_inputs: bool,
    hadamard_max_block: usize,
) -> Result<(Vec<Vec<f32>>, LlamaCalibData)> {
    let cfg = src.config();
    let n_layers = max_layers
        .unwrap_or(cfg.num_hidden_layers)
        .min(cfg.num_hidden_layers);
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let n_s = cfg.raon_mhc_streams;
    let helmert = helmert_basis(n_s);
    let chart_b = mhc_chart_b(n_s);

    let mut out_scales: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut calib_inputs: BTreeMap<String, Vec<Vec<f32>>> = BTreeMap::new();
    let mut all_logits: Vec<Vec<f32>> = Vec::new();

    // Load global PLE projection once if enabled.
    let ple_global = if cfg.has_ple() {
        let (_, proj_w) = src.read_tensor_f32("model.per_layer_inputs.embedding_projection")?;
        let (_, pnorm) = src.read_tensor_f32("model.per_layer_inputs.projection_norm.weight")?;
        Some((proj_w, pnorm))
    } else {
        None
    };

    // Per-chunk embedding + PLE setup; run layer-by-layer across chunks so weights load only once!
    let mut streams_by_chunk: Vec<Vec<Vec<f32>>> = Vec::with_capacity(chunks.len());
    let mut ple_by_chunk: Vec<Vec<Vec<f32>>> = Vec::with_capacity(chunks.len());
    let total_ple = cfg.num_hidden_layers * cfg.per_layer_embedding_dim;
    let keep_ple = n_layers * cfg.per_layer_embedding_dim;

    for &toks in chunks {
        let (_, embeds) = src.read_rows_f32("model.embed_tokens.weight", toks)?;
        let mut s_chunk = Vec::with_capacity(toks.len());
        for e in &embeds {
            let mut st = Vec::with_capacity(n_s * h);
            for _ in 0..n_s {
                st.extend_from_slice(e);
            }
            s_chunk.push(st);
        }
        streams_by_chunk.push(s_chunk);

        if let Some((ref proj_w, ref pnorm)) = ple_global {
            let ple_d = cfg.per_layer_embedding_dim;
            let proj_sub = &proj_w[..keep_ple * h];
            let proj_raw = matmul_batch_f32(proj_sub, keep_ple, h, &embeds);
            record_proj_calib(
                &mut out_scales,
                &mut calib_inputs,
                "ple_model_proj",
                &embeds,
                &proj_raw,
                collect_gptq_inputs,
                hadamard_max_block,
            );
            let (_, tbl_rows) = src.read_rows_f32("model.per_layer_inputs.table", toks)?;
            let scale_tbl = (ple_d as f32).sqrt();
            let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
            let mut ple_c = Vec::with_capacity(toks.len());
            for (ti, raw) in proj_raw.iter().enumerate() {
                let mut combined = vec![0.0f32; keep_ple];
                for l in 0..n_layers {
                    let off = l * ple_d;
                    let normed = rms_norm_f32(&raw[off..off + ple_d], pnorm, cfg.rms_norm_eps);
                    let trow = &tbl_rows[ti][off..off + ple_d];
                    for d in 0..ple_d {
                        combined[off + d] = (normed[d] + trow[d] * scale_tbl) * inv_sqrt2;
                    }
                }
                ple_c.push(combined);
            }
            let _ = total_ple;
            ple_by_chunk.push(ple_c);
        }
    }
    drop(ple_global);

    for l in 0..n_layers {
        let (_, in_ln) =
            src.read_tensor_f32(&format!("model.layers.{l}.input_layernorm.weight"))?;
        let (_, post_ln) =
            src.read_tensor_f32(&format!("model.layers.{l}.post_attention_layernorm.weight"))?;
        let attn_mhc = load_mhc_site(src, &format!("model.layers.{l}.self_attn_raon_mhc"), n_s, h)?;
        let mlp_mhc = load_mhc_site(src, &format!("model.layers.{l}.mlp_raon_mhc"), n_s, h)?;

        if cfg.is_rda_layer(l) {
            let ps = cfg.rda_proj_size();
            let nh = cfg.rda_num_heads;
            let hd = cfg.rda_head_dim;
            let ksz = cfg.rda_conv_kernel_size;
            let dr = cfg.rda_decay_rank;
            let (_, q_w) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.q_proj.weight"))?;
            let (_, k_w) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.k_proj.weight"))?;
            let (_, v_w) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.v_proj.weight"))?;
            let (_, g_w) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.g_proj.weight"))?;
            let mut rda_in_w = Vec::with_capacity(4 * ps * h);
            rda_in_w.extend_from_slice(&q_w);
            rda_in_w.extend_from_slice(&k_w);
            rda_in_w.extend_from_slice(&v_w);
            rda_in_w.extend_from_slice(&g_w);
            let (_, o_w) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.o_proj.weight"))?;
            let (_, q_cw) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.q_conv1d.weight"))?;
            let (_, k_cw) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.k_conv1d.weight"))?;
            let (_, v_cw) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.v_conv1d.weight"))?;
            let (_, fa_w) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.f_a_proj.weight"))?;
            let (_, fb_w) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.f_b_proj.weight"))?;
            let (_, b_w) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.b_proj.weight"))?;
            let (_, rw_w) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.rda_w_proj.weight"))?;
            let (_, a_log) = src.read_tensor_f32(&format!("model.layers.{l}.self_attn.A_log"))?;
            let (_, dt_bias) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.dt_bias"))?;
            let (_, o_norm) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.o_norm.weight"))?;

            for streams in &mut streams_by_chunk {
                let t_len = streams.len();
                let mut routes = Vec::with_capacity(t_len);
                let mut branch_in = Vec::with_capacity(t_len);
                for st in streams.iter() {
                    let (hp, hpo, hr) = attn_mhc.route(
                        st,
                        n_s,
                        cfg.raon_mhc_selector_eps,
                        cfg.raon_mhc_post_factor,
                        &helmert,
                        &chart_b,
                    );
                    let agg = mhc_aggregate(st, &hp, n_s, h);
                    branch_in.push(rms_norm_f32(&agg, &in_ln, cfg.rms_norm_eps));
                    routes.push((hpo, hr));
                }

                let rda_in = matmul_batch_f32(&rda_in_w, 4 * ps, h, &branch_in);
                record_proj_calib(
                    &mut out_scales,
                    &mut calib_inputs,
                    &format!("layer_{l:02}_rda_in_proj"),
                    &branch_in,
                    &rda_in,
                    collect_gptq_inputs,
                    hadamard_max_block,
                );

                let q_raw: Vec<Vec<f32>> = rda_in.iter().map(|r| r[0..ps].to_vec()).collect();
                let k_raw: Vec<Vec<f32>> = rda_in.iter().map(|r| r[ps..2 * ps].to_vec()).collect();
                let v_raw: Vec<Vec<f32>> =
                    rda_in.iter().map(|r| r[2 * ps..3 * ps].to_vec()).collect();
                let q_c = apply_short_conv_seq(&q_raw, &q_cw, ps, ksz);
                let k_c = apply_short_conv_seq(&k_raw, &k_cw, ps, ksz);
                let v_c = apply_short_conv_seq(&v_raw, &v_cw, ps, ksz);

                let fa = matmul_batch_f32(&fa_w, dr, h, &branch_in);
                let decay_raw = matmul_batch_f32(&fb_w, ps, dr, &fa);
                let beta_raw = matmul_batch_f32(&b_w, nh, h, &branch_in);
                let rda_delta = matmul_batch_f32(&rw_w, nh, h, &branch_in);

                let mut state = vec![0.0f32; nh * hd * hd];
                let q_scale = (hd as f32).sqrt().recip();
                let mut o_in = vec![vec![0.0f32; ps]; t_len];

                for t in 0..t_len {
                    for head in 0..nh {
                        let off = head * hd;
                        let qh = &q_c[t][off..off + hd];
                        let kh = &k_c[t][off..off + hd];
                        let vh = &v_c[t][off..off + hd];
                        let gh = &rda_in[t][3 * ps + off..3 * ps + off + hd];

                        let qn = qh.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-6);
                        let kn = kh.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-6);
                        let mut q_u = vec![0.0f32; hd];
                        let mut k_u = vec![0.0f32; hd];
                        for j in 0..hd {
                            q_u[j] = (qh[j] / qn) * q_scale;
                            k_u[j] = kh[j] / kn;
                        }

                        let a_exp = a_log[head].p_exp();
                        let mut alpha = vec![0.0f32; hd];
                        for j in 0..hd {
                            let scaled = a_exp * (decay_raw[t][off + j] + dt_bias[off + j]);
                            let la = match cfg.rda_gate_lower_bound {
                                Some(lb) => lb * sigmoid_f32(scaled),
                                None => -softplus_f32(scaled),
                            };
                            alpha[j] = la.p_exp();
                        }
                        let br = beta_raw[t][head];
                        let beta = sigmoid_f32(br);
                        let ratio =
                            (logsigmoid_f32(br + rda_delta[t][head]) - logsigmoid_f32(br)).p_exp();

                        let st_h = &mut state[head * hd * hd..(head + 1) * hd * hd];
                        let mut out_h = vec![0.0f32; hd];
                        for vi in 0..hd {
                            let row = &mut st_h[vi * hd..(vi + 1) * hd];
                            let mut pred = 0.0f32;
                            for ki in 0..hd {
                                let s = row[ki] * alpha[ki];
                                row[ki] = s;
                                pred += s * k_u[ki];
                            }
                            let scale_err = beta * (vh[vi] * ratio - pred);
                            let mut acc = 0.0f32;
                            for ki in 0..hd {
                                let s = row[ki] + scale_err * k_u[ki];
                                row[ki] = s;
                                acc += s * q_u[ki];
                            }
                            out_h[vi] = acc;
                        }
                        let normed = rms_norm_f32(&out_h, &o_norm, cfg.rms_norm_eps);
                        for j in 0..hd {
                            o_in[t][off + j] = normed[j] * sigmoid_f32(gh[j]);
                        }
                    }
                }

                let branch_out = matmul_batch_f32(&o_w, h, ps, &o_in);
                record_proj_calib(
                    &mut out_scales,
                    &mut calib_inputs,
                    &format!("layer_{l:02}_o_proj"),
                    &o_in,
                    &branch_out,
                    collect_gptq_inputs,
                    hadamard_max_block,
                );
                for (t, (hpo, hr)) in routes.into_iter().enumerate() {
                    mhc_mix_inplace(&mut streams[t], &branch_out[t], &hpo, &hr, n_s, h);
                }
            }
        } else {
            // MLA layer
            let ql = cfg.q_lora_rank;
            let kvl = cfg.kv_lora_rank;
            let qk_nope = cfg.qk_nope_head_dim;
            let qk_pe = cfg.qk_rope_head_dim;
            let vd = cfg.v_head_dim;
            let q_hd = cfg.mla_q_head_dim();
            let nh = cfg.num_attention_heads;
            let mla_in_dim = cfg.mla_in_proj_dim();

            let (_, qa_w) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.q_a_proj.weight"))?;
            let (_, kva_w) = src.read_tensor_f32(&format!(
                "model.layers.{l}.self_attn.kv_a_proj_with_mqa.weight"
            ))?;
            let mut mla_in_w = Vec::with_capacity(mla_in_dim * h);
            mla_in_w.extend_from_slice(&qa_w);
            mla_in_w.extend_from_slice(&kva_w);
            if cfg.mla_use_output_gate {
                let (_, g_w) =
                    src.read_tensor_f32(&format!("model.layers.{l}.self_attn.g_proj.weight"))?;
                mla_in_w.extend_from_slice(&g_w);
            }
            let (_, qa_ln) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.q_a_layernorm.weight"))?;
            let (_, kva_ln) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.kv_a_layernorm.weight"))?;
            let (_, qb_w) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.q_b_proj.weight"))?;
            let (_, kvb_w) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.kv_b_proj.weight"))?;
            let (_, o_w) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.o_proj.weight"))?;

            let scale = (q_hd as f32).sqrt().recip();
            for streams in &mut streams_by_chunk {
                let t_len = streams.len();
                let mut routes = Vec::with_capacity(t_len);
                let mut branch_in = Vec::with_capacity(t_len);
                for st in streams.iter() {
                    let (hp, hpo, hr) = attn_mhc.route(
                        st,
                        n_s,
                        cfg.raon_mhc_selector_eps,
                        cfg.raon_mhc_post_factor,
                        &helmert,
                        &chart_b,
                    );
                    let agg = mhc_aggregate(st, &hp, n_s, h);
                    branch_in.push(rms_norm_f32(&agg, &in_ln, cfg.rms_norm_eps));
                    routes.push((hpo, hr));
                }

                let mla_in = matmul_batch_f32(&mla_in_w, mla_in_dim, h, &branch_in);
                record_proj_calib(
                    &mut out_scales,
                    &mut calib_inputs,
                    &format!("layer_{l:02}_mla_in_proj"),
                    &branch_in,
                    &mla_in,
                    collect_gptq_inputs,
                    hadamard_max_block,
                );

                let q_lat: Vec<Vec<f32>> = mla_in
                    .iter()
                    .map(|r| rms_norm_f32(&r[0..ql], &qa_ln, cfg.mla_latent_norm_eps))
                    .collect();
                let kv_lat: Vec<Vec<f32>> = mla_in
                    .iter()
                    .map(|r| rms_norm_f32(&r[ql..ql + kvl], &kva_ln, cfg.mla_latent_norm_eps))
                    .collect();

                let q_all = matmul_batch_f32(&qb_w, cfg.mla_q_dim(), ql, &q_lat);
                record_proj_calib(
                    &mut out_scales,
                    &mut calib_inputs,
                    &format!("layer_{l:02}_q_b_proj"),
                    &q_lat,
                    &q_all,
                    collect_gptq_inputs,
                    hadamard_max_block,
                );

                let kv_all = matmul_batch_f32(&kvb_w, cfg.mla_kv_b_dim(), kvl, &kv_lat);
                record_proj_calib(
                    &mut out_scales,
                    &mut calib_inputs,
                    &format!("layer_{l:02}_kv_b_proj"),
                    &kv_lat,
                    &kv_all,
                    collect_gptq_inputs,
                    hadamard_max_block,
                );

                let mut o_in = vec![vec![0.0f32; cfg.mla_v_dim()]; t_len];
                for t in 0..t_len {
                    for head in 0..nh {
                        let qh = &q_all[t][head * q_hd..(head + 1) * q_hd];
                        let mut scores = vec![0.0f32; t + 1];
                        let mut max_s = f32::NEG_INFINITY;
                        for s in 0..=t {
                            let kv_off = head * (qk_nope + vd);
                            let k_nope = &kv_all[s][kv_off..kv_off + qk_nope];
                            let k_pe = &mla_in[s][ql + kvl..ql + kvl + qk_pe];
                            let mut dot = 0.0f32;
                            for d in 0..qk_nope {
                                dot += qh[d] * k_nope[d];
                            }
                            for d in 0..qk_pe {
                                dot += qh[qk_nope + d] * k_pe[d];
                            }
                            let sc = dot * scale;
                            scores[s] = sc;
                            if sc > max_s {
                                max_s = sc;
                            }
                        }
                        let mut denom = 0.0f32;
                        for sc in &mut scores {
                            *sc = (*sc - max_s).p_exp();
                            denom += *sc;
                        }
                        let inv_d = 1.0 / denom;
                        let dst = &mut o_in[t][head * vd..(head + 1) * vd];
                        for s in 0..=t {
                            let w = scores[s] * inv_d;
                            let v_off = head * (qk_nope + vd) + qk_nope;
                            let vh = &kv_all[s][v_off..v_off + vd];
                            for d in 0..vd {
                                dst[d] += w * vh[d];
                            }
                        }
                    }
                    if cfg.mla_use_output_gate {
                        let g_off = ql + kvl + qk_pe;
                        let gate = &mla_in[t][g_off..g_off + cfg.mla_v_dim()];
                        for (o, &g) in o_in[t].iter_mut().zip(gate.iter()) {
                            *o *= sigmoid_f32(g);
                        }
                    }
                }

                let branch_out = matmul_batch_f32(&o_w, h, cfg.mla_v_dim(), &o_in);
                record_proj_calib(
                    &mut out_scales,
                    &mut calib_inputs,
                    &format!("layer_{l:02}_o_proj"),
                    &o_in,
                    &branch_out,
                    collect_gptq_inputs,
                    hadamard_max_block,
                );
                for (t, (hpo, hr)) in routes.into_iter().enumerate() {
                    mhc_mix_inplace(&mut streams[t], &branch_out[t], &hpo, &hr, n_s, h);
                }
            }
        }

        // MLP
        let (_, gate_w) = src.read_tensor_f32(&format!("model.layers.{l}.mlp.gate_proj.weight"))?;
        let (_, up_w) = src.read_tensor_f32(&format!("model.layers.{l}.mlp.up_proj.weight"))?;
        let mut gu_w = Vec::with_capacity(2 * inter * h);
        gu_w.extend_from_slice(&gate_w);
        gu_w.extend_from_slice(&up_w);
        let (_, down_w) = src.read_tensor_f32(&format!("model.layers.{l}.mlp.down_proj.weight"))?;

        for streams in &mut streams_by_chunk {
            let t_len = streams.len();
            let mut routes = Vec::with_capacity(t_len);
            let mut mlp_in = Vec::with_capacity(t_len);
            for st in streams.iter() {
                let (hp, hpo, hr) = mlp_mhc.route(
                    st,
                    n_s,
                    cfg.raon_mhc_selector_eps,
                    cfg.raon_mhc_post_factor,
                    &helmert,
                    &chart_b,
                );
                let agg = mhc_aggregate(st, &hp, n_s, h);
                mlp_in.push(rms_norm_f32(&agg, &post_ln, cfg.rms_norm_eps));
                routes.push((hpo, hr));
            }
            let gu = matmul_batch_f32(&gu_w, 2 * inter, h, &mlp_in);
            record_proj_calib(
                &mut out_scales,
                &mut calib_inputs,
                &format!("layer_{l:02}_gate_up_proj"),
                &mlp_in,
                &gu,
                collect_gptq_inputs,
                hadamard_max_block,
            );
            let mut act = vec![vec![0.0f32; inter]; t_len];
            for t in 0..t_len {
                for d in 0..inter {
                    act[t][d] = silu_f32(gu[t][d]) * gu[t][inter + d];
                }
            }
            let mlp_out = matmul_batch_f32(&down_w, h, inter, &act);
            record_proj_calib(
                &mut out_scales,
                &mut calib_inputs,
                &format!("layer_{l:02}_down_proj"),
                &act,
                &mlp_out,
                collect_gptq_inputs,
                hadamard_max_block,
            );
            for (t, (hpo, hr)) in routes.into_iter().enumerate() {
                mhc_mix_inplace(&mut streams[t], &mlp_out[t], &hpo, &hr, n_s, h);
            }
        }

        // Per-layer input gate
        if cfg.has_ple() {
            let ple_d = cfg.per_layer_embedding_dim;
            let (_, pg_w) =
                src.read_tensor_f32(&format!("model.layers.{l}.per_layer_input_gate.gate"))?;
            let (_, pp_w) =
                src.read_tensor_f32(&format!("model.layers.{l}.per_layer_input_gate.projection"))?;
            let (_, p_norm) = src.read_tensor_f32(&format!(
                "model.layers.{l}.per_layer_input_gate.output_norm.weight"
            ))?;
            let inv_ns = 1.0 / (n_s as f32);
            for (ci, streams) in streams_by_chunk.iter_mut().enumerate() {
                let t_len = streams.len();
                let mut h_mean = vec![vec![0.0f32; h]; t_len];
                for t in 0..t_len {
                    for s in 0..n_s {
                        for d in 0..h {
                            h_mean[t][d] += streams[t][s * h + d];
                        }
                    }
                    for v in h_mean[t].iter_mut() {
                        *v *= inv_ns;
                    }
                }
                let pg = matmul_batch_f32(&pg_w, ple_d, h, &h_mean);
                record_proj_calib(
                    &mut out_scales,
                    &mut calib_inputs,
                    &format!("layer_{l:02}_ple_gate"),
                    &h_mean,
                    &pg,
                    collect_gptq_inputs,
                    hadamard_max_block,
                );
                let mut gated = vec![vec![0.0f32; ple_d]; t_len];
                let ple_off = l * ple_d;
                for t in 0..t_len {
                    let pli = &ple_by_chunk[ci][t][ple_off..ple_off + ple_d];
                    for d in 0..ple_d {
                        gated[t][d] = gelu_tanh_f32(pg[t][d]) * pli[d];
                    }
                }
                let pp = matmul_batch_f32(&pp_w, h, ple_d, &gated);
                record_proj_calib(
                    &mut out_scales,
                    &mut calib_inputs,
                    &format!("layer_{l:02}_ple_proj"),
                    &gated,
                    &pp,
                    collect_gptq_inputs,
                    hadamard_max_block,
                );
                for t in 0..t_len {
                    let delta = rms_norm_f32(&pp[t], &p_norm, cfg.rms_norm_eps);
                    for s in 0..n_s {
                        for d in 0..h {
                            streams[t][s * h + d] += delta[d];
                        }
                    }
                }
            }
        }
    }

    // Final reduction -> norm -> lm_head
    let (_, final_norm) = src.read_tensor_f32("model.norm.weight")?;
    let (_, lm_w) = src.read_tensor_f32("lm_head.weight")?;
    let inv_ns = 1.0 / (n_s as f32);

    for streams in &streams_by_chunk {
        let t_len = streams.len();
        let mut h_normed = Vec::with_capacity(t_len);
        for st in streams {
            let mut mean = vec![0.0f32; h];
            for s in 0..n_s {
                for d in 0..h {
                    mean[d] += st[s * h + d];
                }
            }
            for v in &mut mean {
                *v *= inv_ns;
            }
            h_normed.push(rms_norm_f32(&mean, &final_norm, cfg.rms_norm_eps));
        }
        let logits = matmul_batch_f32(&lm_w, cfg.vocab_size, h, &h_normed);
        record_proj_calib(
            &mut out_scales,
            &mut calib_inputs,
            "lm_head",
            &h_normed,
            &logits,
            collect_gptq_inputs,
            hadamard_max_block,
        );
        all_logits.extend(logits);
    }

    Ok((
        all_logits,
        LlamaCalibData {
            smooth_scales: BTreeMap::new(),
            out_scales,
            calib_inputs,
            input_stats: BTreeMap::new(),
        },
    ))
}

pub fn calibrate_raon_fp32_chunks_rot<S: Raon1NanoWeightSource>(
    src: &S,
    chunks: &[&[usize]],
    max_layers: Option<usize>,
    collect_gptq_inputs: bool,
    hadamard_max_block: usize,
) -> Result<(Vec<Vec<f32>>, LlamaCalibData)> {
    forward_raon_fp32_chunks(
        src,
        chunks,
        max_layers,
        collect_gptq_inputs,
        hadamard_max_block,
    )
}

// ============================================================================
// Compiler: Raon1Nano -> .n40pack
// ============================================================================

pub fn compile_raon_to_n40pack_calibrated<S: Raon1NanoWeightSource>(
    src: &S,
    opts: &CompileLlmOptions,
    calib: Option<&LlamaCalibData>,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    opts.reject_prefill_rows("Raon1 Nano")?;
    let cfg = src.config();
    let n_layers = opts
        .max_layers
        .unwrap_or(cfg.num_hidden_layers)
        .min(cfg.num_hidden_layers);
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let n_s = cfg.raon_mhc_streams;
    let oc_shards = opts.oc_shards.max(1);
    let verbose = std::env::var_os("N40C_VERBOSE").is_some();

    let pack_uses_a16 = cfg.emits_any_a16(opts);
    if pack_uses_a16 && calib.is_none() && !opts.allow_uncalibrated_a16 {
        return Err(EmitError::Other(
            "A16/O16 Raon1Nano compilation requires calibration tokens (`--calib-tokens-file` or `--allow-uncalibrated-a16`)"
                .into(),
        ));
    }

    let mut builder = N40PackBuilder::new(&cfg.model_name);
    let mut subgraphs_emitted = 0usize;
    let mut host_tensors_emitted = 0usize;
    let mut total_npu_weight_bytes = 0u64;
    let mut components: Vec<ArchComponentRef> = Vec::new();
    let mut quant_layers: Vec<LayerQuantMeta> = Vec::new();
    let mut observed_bits: BTreeSet<u8> = BTreeSet::new();

    // 1. Q8 embed_tokens
    let (emb_q8, emb_scales, emb_shape) =
        src.quantize_rows_q8("model.embed_tokens.weight", h, h)?;
    builder
        .add_host_tensor("embed_tokens", HostTensorDtype::Q8, emb_shape, &emb_q8)
        .map_err(|e| EmitError::Other(e.to_string()))?;
    builder
        .add_host_tensor(
            "embed_tokens_scales",
            HostTensorDtype::Fp32,
            vec![cfg.vocab_size as u64],
            &f32_slice_to_le_bytes(&emb_scales),
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    drop((emb_q8, emb_scales));
    host_tensors_emitted += 2;

    if opts.hadamard_max_block > 1 {
        builder.require_hadamard_rotation();
        builder
            .add_host_tensor(
                "hadamard_max_block",
                HostTensorDtype::Fp32,
                vec![1],
                &(opts.hadamard_max_block as f32).to_le_bytes(),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        host_tensors_emitted += 1;
    }

    let method_tag = match opts.weight_method {
        WeightQuantMethod::MinMax => QuantMethodTag::MinMax,
        WeightQuantMethod::MseClip => QuantMethodTag::Mse,
        WeightQuantMethod::SmoothQuant { .. } => QuantMethodTag::SmoothQuant,
        WeightQuantMethod::Gptq { .. } => QuantMethodTag::Gptq,
    };

    #[allow(clippy::too_many_arguments)]
    let mut compile_proj = |builder: &mut N40PackBuilder,
                            proj_name: &str,
                            role: &str,
                            mut w_f32: Vec<f32>,
                            oc: usize,
                            ic: usize,
                            bits: u8,
                            in_rms_hint: f32,
                            is_lm_head: bool|
     -> Result<f32> {
        observed_bits.insert(bits);
        if opts.hadamard_max_block > 1 {
            let hblk = opts.hadamard_max_block;
            w_f32.par_chunks_mut(ic).for_each(|row| {
                fwht_blocks_inplace(row, hblk);
            });
        }

        let (in_act_bits, out_act_bits) = opts.effective_act_bits_for(role);
        if bits == 6 && in_act_bits != 16 {
            return Err(EmitError::Other(format!(
                "projection '{proj_name}' (role '{role}') uses W6 planes, which require 16-bit input activations"
            )));
        }
        if in_act_bits == 16 || out_act_bits == 16 {
            builder.require_a16_activations();
        }
        if bits == 6 {
            builder.require_w6_planes();
        }

        let per_ch_out = calib
            .and_then(|c| c.out_scales.get(proj_name))
            .filter(|v| v.len() == oc)
            .map(Vec::as_slice);
        let fallback_override = calib
            .and_then(|c| c.out_scales.get(proj_name))
            .and_then(|v| v.first().copied());
        let w_row_rms = matrix_row_rms(&w_f32, oc, ic);
        let est_out_rms = (in_rms_hint * w_row_rms).max(1e-4);
        let in_scale = if bits == 6 {
            1.0f32 / NPU40_W6_A16_CODE_MAX as f32
        } else if in_act_bits == 16 {
            1.0f32 / 32_639.0f32
        } else {
            1.0f32 / 127.0f32
        };
        let scaled_per_ch_out: Option<Vec<f32>> = if out_act_bits == 16 {
            per_ch_out.map(|v| {
                v.iter()
                    .map(|&s| o16_out_step(s, opts.o16_out_headroom))
                    .collect()
            })
        } else {
            None
        };
        let eff_per_ch_out = scaled_per_ch_out.as_deref().or(per_ch_out);
        if pack_uses_a16
            && eff_per_ch_out.is_none()
            && fallback_override.is_none()
            && !opts.allow_uncalibrated_a16
        {
            return Err(EmitError::Other(format!(
                "projection '{proj_name}' missing calibrated output scale"
            )));
        }
        let fallback_out_scale = if out_act_bits == 16 {
            fallback_override
                .map(|s| o16_out_step(s, opts.o16_out_headroom))
                .or_else(|| eff_per_ch_out.and_then(|v| v.first().copied()))
                .unwrap_or_else(|| o16_fallback_step(w_row_rms, opts.o16_out_headroom))
        } else {
            fallback_override
                .or_else(|| per_ch_out.and_then(|v| v.first().copied()))
                .unwrap_or_else(|| (w_row_rms * 3.0 / 127.0).max(1e-6))
        };

        let calib_acts = calib
            .and_then(|c| c.calib_inputs.get(proj_name))
            .map(Vec::as_slice);
        let qw = match opts.weight_method {
            WeightQuantMethod::MinMax => quantize_per_channel_minmax(&w_f32, oc, ic, bits),
            WeightQuantMethod::Gptq {
                damp_percent,
                actorder,
                block_size,
            } => {
                if let Some(xs) = calib_acts
                    && !xs.is_empty()
                    && xs[0].len() == ic
                {
                    quantize_gptq_from_activations(
                        &w_f32,
                        oc,
                        ic,
                        xs,
                        bits,
                        damp_percent,
                        actorder,
                        block_size,
                    )
                } else {
                    quantize_per_channel_mse(&w_f32, oc, ic, bits)
                }
            }
            _ => quantize_per_channel_mse(&w_f32, oc, ic, bits),
        };
        drop(w_f32);

        let emit_batched = opts.prefill_batch > 1 && !is_lm_head;
        let prefill_rows_slice: &[usize] = if emit_batched {
            std::slice::from_ref(&opts.prefill_batch)
        } else {
            &[]
        };
        let proj_knobs = opts
            .knobs
            .with_act_bits(in_act_bits, out_act_bits)
            .with_o16_headroom_log2(opts.o16_out_headroom.log2());
        let n_shards = compute_shard_count_for_mode_resident_checked(
            oc,
            ic,
            bits,
            oc_shards,
            is_lm_head,
            opts.core_mode,
            prefill_rows_slice,
            proj_knobs,
        )?;
        let shard_ranges = partition_oc_shards(oc, n_shards);
        let is_sharded = shard_ranges.len() > 1;
        for (si, &(oc_start, oc_len)) in shard_ranges.iter().enumerate() {
            let shard_name = if is_sharded {
                format!("{proj_name}_s{si}")
            } else {
                proj_name.to_string()
            };
            let w_q_slice = &qw.qdata[oc_start * ic..(oc_start + oc_len) * ic];
            let w_s_slice = &qw.scales[oc_start..oc_start + oc_len];
            let out_s_slice = eff_per_ch_out.map(|v| &v[oc_start..oc_start + oc_len]);
            let scalar_out = out_s_slice
                .and_then(|v| v.first().copied())
                .unwrap_or(fallback_out_scale);

            if emit_batched {
                builder.require_batched_gemm();
            }
            let spec = Npu40GemmSpec {
                name: &shard_name,
                m: 1,
                k: ic,
                n: oc_len,
                bits,
                w_q: w_q_slice,
                w_scales: w_s_slice,
                bias: None,
                in_scale,
                out_scale: scalar_out,
                out_scales: out_s_slice,
                n40_version: if emit_batched {
                    opts.n40_version.max(8)
                } else {
                    opts.n40_version
                },
                core_mode: if !emit_batched
                    && opts.decode_global4
                    && opts.core_mode == CoreMode::Global8
                {
                    CoreMode::Global4
                } else {
                    opts.core_mode
                },
                knobs: proj_knobs,
            };
            let n40 = if emit_batched {
                n40c_target::compile_npu40_gemm_variants(
                    &spec,
                    &[opts.prefill_batch],
                    n40c_target::BatchedGemmKnobs {
                        decode_global4: opts.decode_global4,
                        ..Default::default()
                    },
                )?
            } else {
                compile_npu40_gemm(&spec)?
            };
            let rep = validate_container(&n40);
            if !rep.is_ok() {
                return Err(EmitError::Other(format!(
                    "subgraph '{shard_name}' failed static validation: {:?}",
                    rep.errors().collect::<Vec<_>>()
                )));
            }
            let n40_bytes = n40.to_bytes();
            let entry_name = format!("{shard_name}.n40");
            total_npu_weight_bytes += ((oc_len * ic) as u64 * u64::from(bits)) / 8;
            builder
                .add_n40_subgraph(&entry_name, &n40_bytes)
                .map_err(|e| EmitError::Other(e.to_string()))?;
            subgraphs_emitted += 1;
            components.push(ArchComponentRef {
                name: entry_name,
                role: role.to_string(),
                input_shape: vec![1, ic as i64],
                output_shape: vec![1, oc_len as i64],
            });
        }

        quant_layers.push(LayerQuantMeta {
            name: proj_name.to_string(),
            weight_bits: bits,
            act_bits: in_act_bits,
            group_size: 0,
            method: method_tag,
            scales: vec![in_scale, fallback_out_scale],
            zero_points: Vec::new(),
            smooth_scales: Vec::new(),
            outlier_channels: Vec::new(),
            w6_planes: (bits == 6).then_some(W6PlanesMeta {
                k: ic as u32,
                factor: NPU40_W6_PLANE_FACTOR as u32,
                a16_code_max: NPU40_W6_A16_CODE_MAX as u32,
            }),
        });
        Ok(est_out_rms)
    };

    // 2. Model-level PLE
    if cfg.has_ple() {
        let ple_d = cfg.per_layer_embedding_dim;
        let keep_cols = n_layers * ple_d;
        let (ple_q8, ple_scales, ple_shape) =
            src.quantize_rows_q8("model.per_layer_inputs.table", keep_cols, ple_d)?;
        builder
            .add_host_tensor(
                "embed_tokens_per_layer",
                HostTensorDtype::Q8,
                ple_shape,
                &ple_q8,
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        builder
            .add_host_tensor(
                "embed_tokens_per_layer_scales",
                HostTensorDtype::Fp32,
                vec![cfg.vocab_size as u64, n_layers as u64],
                &f32_slice_to_le_bytes(&ple_scales),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        drop((ple_q8, ple_scales));
        host_tensors_emitted += 2;

        let (_, pnorm) = src.read_tensor_f32("model.per_layer_inputs.projection_norm.weight")?;
        builder
            .add_host_tensor(
                "per_layer_projection_norm",
                HostTensorDtype::Fp32,
                vec![ple_d as u64],
                &f32_slice_to_le_bytes(&pnorm),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        host_tensors_emitted += 1;

        let (_, proj_w_full) =
            src.read_tensor_f32("model.per_layer_inputs.embedding_projection")?;
        let proj_w = proj_w_full[..keep_cols * h].to_vec();
        compile_proj(
            &mut builder,
            "ple_model_proj",
            "ple_model_proj",
            proj_w,
            keep_cols,
            h,
            opts.effective_bits_for(None, "ple_model_proj"),
            1.0,
            false,
        )?;
    }

    // 3. Per-layer compilation
    let mhc_rows = cfg.mhc_rows();
    for l in 0..n_layers {
        if verbose {
            eprintln!(
                "  [raon-compile] layer {l:02}/{n_layers:02} ({})...",
                if cfg.is_rda_layer(l) { "RDA" } else { "MLA" }
            );
        }
        let (_, in_ln) =
            src.read_tensor_f32(&format!("model.layers.{l}.input_layernorm.weight"))?;
        let (_, post_ln) =
            src.read_tensor_f32(&format!("model.layers.{l}.post_attention_layernorm.weight"))?;
        let attn_mhc = load_mhc_site(src, &format!("model.layers.{l}.self_attn_raon_mhc"), n_s, h)?;
        let mlp_mhc = load_mhc_site(src, &format!("model.layers.{l}.mlp_raon_mhc"), n_s, h)?;
        let attn_mhc_p = attn_mhc.pack_params();
        let mlp_mhc_p = mlp_mhc.pack_params();

        for (name, shape, data) in [
            (
                format!("layer_{l:02}_input_layernorm"),
                vec![h as u64],
                &in_ln,
            ),
            (
                format!("layer_{l:02}_post_attention_layernorm"),
                vec![h as u64],
                &post_ln,
            ),
            (
                format!("layer_{l:02}_attn_mhc_w"),
                vec![mhc_rows as u64, (n_s * h) as u64],
                &attn_mhc.weight,
            ),
            (
                format!("layer_{l:02}_attn_mhc_params"),
                vec![attn_mhc_p.len() as u64],
                &attn_mhc_p,
            ),
            (
                format!("layer_{l:02}_mlp_mhc_w"),
                vec![mhc_rows as u64, (n_s * h) as u64],
                &mlp_mhc.weight,
            ),
            (
                format!("layer_{l:02}_mlp_mhc_params"),
                vec![mlp_mhc_p.len() as u64],
                &mlp_mhc_p,
            ),
        ] {
            builder
                .add_host_tensor(
                    name,
                    HostTensorDtype::Fp32,
                    shape,
                    &f32_slice_to_le_bytes(data),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            host_tensors_emitted += 1;
        }

        let in_rms = rms_vec(&in_ln).max(1e-4);
        if cfg.is_rda_layer(l) {
            let ps = cfg.rda_proj_size();
            let nh = cfg.rda_num_heads;
            let hd = cfg.rda_head_dim;
            let ksz = cfg.rda_conv_kernel_size;
            let dr = cfg.rda_decay_rank;

            let (_, q_w) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.q_proj.weight"))?;
            let (_, k_w) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.k_proj.weight"))?;
            let (_, v_w) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.v_proj.weight"))?;
            let (_, g_w) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.g_proj.weight"))?;
            let mut rda_in_w = Vec::with_capacity(4 * ps * h);
            rda_in_w.extend_from_slice(&q_w);
            rda_in_w.extend_from_slice(&k_w);
            rda_in_w.extend_from_slice(&v_w);
            rda_in_w.extend_from_slice(&g_w);

            compile_proj(
                &mut builder,
                &format!("layer_{l:02}_rda_in_proj"),
                "rda_in_proj",
                rda_in_w,
                4 * ps,
                h,
                opts.effective_bits_for(Some(l), "qkv_proj"),
                in_rms,
                false,
            )?;

            let (_, q_cw) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.q_conv1d.weight"))?;
            let (_, k_cw) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.k_conv1d.weight"))?;
            let (_, v_cw) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.v_conv1d.weight"))?;
            let (_, fa_w) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.f_a_proj.weight"))?;
            let (_, fb_w) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.f_b_proj.weight"))?;
            let (_, b_w) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.b_proj.weight"))?;
            let (_, rw_w) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.rda_w_proj.weight"))?;
            let (_, a_log) = src.read_tensor_f32(&format!("model.layers.{l}.self_attn.A_log"))?;
            let (_, dt_bias) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.dt_bias"))?;
            let (_, o_norm) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.o_norm.weight"))?;

            for (name, shape, data) in [
                (
                    format!("layer_{l:02}_rda_q_conv1d"),
                    vec![ps as u64, ksz as u64],
                    &q_cw,
                ),
                (
                    format!("layer_{l:02}_rda_k_conv1d"),
                    vec![ps as u64, ksz as u64],
                    &k_cw,
                ),
                (
                    format!("layer_{l:02}_rda_v_conv1d"),
                    vec![ps as u64, ksz as u64],
                    &v_cw,
                ),
                (
                    format!("layer_{l:02}_rda_f_a_proj"),
                    vec![dr as u64, h as u64],
                    &fa_w,
                ),
                (
                    format!("layer_{l:02}_rda_f_b_proj"),
                    vec![ps as u64, dr as u64],
                    &fb_w,
                ),
                (
                    format!("layer_{l:02}_rda_b_proj"),
                    vec![nh as u64, h as u64],
                    &b_w,
                ),
                (
                    format!("layer_{l:02}_rda_w_proj"),
                    vec![nh as u64, h as u64],
                    &rw_w,
                ),
                (format!("layer_{l:02}_rda_a_log"), vec![nh as u64], &a_log),
                (
                    format!("layer_{l:02}_rda_dt_bias"),
                    vec![ps as u64],
                    &dt_bias,
                ),
                (format!("layer_{l:02}_rda_o_norm"), vec![hd as u64], &o_norm),
            ] {
                builder
                    .add_host_tensor(
                        name,
                        HostTensorDtype::Fp32,
                        shape,
                        &f32_slice_to_le_bytes(data),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                host_tensors_emitted += 1;
            }

            let (_, o_w) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.o_proj.weight"))?;
            compile_proj(
                &mut builder,
                &format!("layer_{l:02}_o_proj"),
                "o_proj",
                o_w,
                h,
                ps,
                opts.effective_bits_for(Some(l), "o_proj"),
                1.0,
                false,
            )?;
        } else {
            let ql = cfg.q_lora_rank;
            let kvl = cfg.kv_lora_rank;
            let mla_in_dim = cfg.mla_in_proj_dim();
            let (_, qa_w) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.q_a_proj.weight"))?;
            let (_, kva_w) = src.read_tensor_f32(&format!(
                "model.layers.{l}.self_attn.kv_a_proj_with_mqa.weight"
            ))?;
            let mut mla_in_w = Vec::with_capacity(mla_in_dim * h);
            mla_in_w.extend_from_slice(&qa_w);
            mla_in_w.extend_from_slice(&kva_w);
            if cfg.mla_use_output_gate {
                let (_, g_w) =
                    src.read_tensor_f32(&format!("model.layers.{l}.self_attn.g_proj.weight"))?;
                mla_in_w.extend_from_slice(&g_w);
            }
            compile_proj(
                &mut builder,
                &format!("layer_{l:02}_mla_in_proj"),
                "mla_in_proj",
                mla_in_w,
                mla_in_dim,
                h,
                opts.effective_bits_for(Some(l), "qkv_proj"),
                in_rms,
                false,
            )?;

            let (_, qa_ln) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.q_a_layernorm.weight"))?;
            let (_, kva_ln) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.kv_a_layernorm.weight"))?;
            for (name, shape, data) in [
                (
                    format!("layer_{l:02}_q_a_layernorm"),
                    vec![ql as u64],
                    &qa_ln,
                ),
                (
                    format!("layer_{l:02}_kv_a_layernorm"),
                    vec![kvl as u64],
                    &kva_ln,
                ),
            ] {
                builder
                    .add_host_tensor(
                        name,
                        HostTensorDtype::Fp32,
                        shape,
                        &f32_slice_to_le_bytes(data),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                host_tensors_emitted += 1;
            }

            let (_, qb_w) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.q_b_proj.weight"))?;
            compile_proj(
                &mut builder,
                &format!("layer_{l:02}_q_b_proj"),
                "q_b_proj",
                qb_w,
                cfg.mla_q_dim(),
                ql,
                opts.effective_bits_for(Some(l), "qkv_proj"),
                rms_vec(&qa_ln).max(1e-4),
                false,
            )?;
            let (_, kvb_w) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.kv_b_proj.weight"))?;
            compile_proj(
                &mut builder,
                &format!("layer_{l:02}_kv_b_proj"),
                "kv_b_proj",
                kvb_w,
                cfg.mla_kv_b_dim(),
                kvl,
                opts.effective_bits_for(Some(l), "qkv_proj"),
                rms_vec(&kva_ln).max(1e-4),
                false,
            )?;
            let (_, o_w) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.o_proj.weight"))?;
            compile_proj(
                &mut builder,
                &format!("layer_{l:02}_o_proj"),
                "o_proj",
                o_w,
                h,
                cfg.mla_v_dim(),
                opts.effective_bits_for(Some(l), "o_proj"),
                1.0,
                false,
            )?;
        }

        // MLP
        let (_, gate_w) = src.read_tensor_f32(&format!("model.layers.{l}.mlp.gate_proj.weight"))?;
        let (_, up_w) = src.read_tensor_f32(&format!("model.layers.{l}.mlp.up_proj.weight"))?;
        let mut gu_w = Vec::with_capacity(2 * inter * h);
        gu_w.extend_from_slice(&gate_w);
        gu_w.extend_from_slice(&up_w);
        compile_proj(
            &mut builder,
            &format!("layer_{l:02}_gate_up_proj"),
            "gate_up_proj",
            gu_w,
            2 * inter,
            h,
            opts.effective_bits_for(Some(l), "gate_up_proj"),
            rms_vec(&post_ln).max(1e-4),
            false,
        )?;
        let (_, down_w) = src.read_tensor_f32(&format!("model.layers.{l}.mlp.down_proj.weight"))?;
        compile_proj(
            &mut builder,
            &format!("layer_{l:02}_down_proj"),
            "down_proj",
            down_w,
            h,
            inter,
            opts.effective_bits_for(Some(l), "down_proj"),
            1.0,
            false,
        )?;

        // PLE gate
        if cfg.has_ple() {
            let ple_d = cfg.per_layer_embedding_dim;
            let (_, pg_w) =
                src.read_tensor_f32(&format!("model.layers.{l}.per_layer_input_gate.gate"))?;
            compile_proj(
                &mut builder,
                &format!("layer_{l:02}_ple_gate"),
                "ple_gate",
                pg_w,
                ple_d,
                h,
                opts.effective_bits_for(Some(l), "ple_gate"),
                1.0,
                false,
            )?;
            let (_, pp_w) =
                src.read_tensor_f32(&format!("model.layers.{l}.per_layer_input_gate.projection"))?;
            compile_proj(
                &mut builder,
                &format!("layer_{l:02}_ple_proj"),
                "ple_proj",
                pp_w,
                h,
                ple_d,
                opts.effective_bits_for(Some(l), "ple_proj"),
                1.0,
                false,
            )?;
            let (_, p_norm) = src.read_tensor_f32(&format!(
                "model.layers.{l}.per_layer_input_gate.output_norm.weight"
            ))?;
            builder
                .add_host_tensor(
                    format!("layer_{l:02}_ple_output_norm"),
                    HostTensorDtype::Fp32,
                    vec![h as u64],
                    &f32_slice_to_le_bytes(&p_norm),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            host_tensors_emitted += 1;
        }
    }

    // 4. Final norm + lm_head
    let (_, final_norm) = src.read_tensor_f32("model.norm.weight")?;
    builder
        .add_host_tensor(
            "final_norm",
            HostTensorDtype::Fp32,
            vec![h as u64],
            &f32_slice_to_le_bytes(&final_norm),
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    host_tensors_emitted += 1;

    let (_, lm_w) = src.read_tensor_f32("lm_head.weight")?;
    let lm_eff_bits = opts.effective_bits_for(None, "lm_head");
    compile_proj(
        &mut builder,
        "lm_head",
        "lm_head",
        lm_w,
        cfg.vocab_size,
        h,
        lm_eff_bits,
        rms_vec(&final_norm).max(1e-4),
        true,
    )?;

    // 5. Config + Tokenizer + XyloExt
    let mut cfg_eff = cfg.clone();
    cfg_eff.num_hidden_layers = n_layers;
    cfg_eff.layer_is_rda.truncate(n_layers);
    let raon_cfg_bytes = serde_json::to_vec_pretty(&cfg_eff)
        .map_err(|e| EmitError::Other(format!("serializing raon1_nano_config.json: {e}")))?;
    builder
        .add_config("raon1_nano_config.json", &raon_cfg_bytes)
        .map_err(|e| EmitError::Other(e.to_string()))?;
    if let Some(cfg_raw) = src.read_optional_file("config.json") {
        builder
            .add_config("config.json", &cfg_raw)
            .map_err(|e| EmitError::Other(e.to_string()))?;
    } else {
        builder
            .add_config("config.json", &raon_cfg_bytes)
            .map_err(|e| EmitError::Other(e.to_string()))?;
    }
    if let Some(tok) = src.read_optional_file("tokenizer.json") {
        builder
            .add_tokenizer("tokenizer.json", &tok)
            .map_err(|e| EmitError::Other(e.to_string()))?;
    }
    if let Some(tok_cfg) = src.read_optional_file("tokenizer_config.json") {
        builder
            .add_config("tokenizer_config.json", &tok_cfg)
            .map_err(|e| EmitError::Other(e.to_string()))?;
    }
    if let Some(gen_cfg) = src.read_optional_file("generation_config.json") {
        builder
            .add_config("generation_config.json", &gen_cfg)
            .map_err(|e| EmitError::Other(e.to_string()))?;
    }
    if let Some(ct_bytes) = src.read_optional_file("chat_template.jinja")
        && let Ok(ct_str) = String::from_utf8(ct_bytes)
    {
        builder
            .add_chat_template("chat_template.jinja", &ct_str)
            .map_err(|e| EmitError::Other(e.to_string()))?;
    }

    let mut arch = XyloArch::new(ArchFamily::Raon1Nano);
    arch.model_name = Some(cfg.model_name.clone());
    arch.hidden_size = Some(h as u32);
    arch.intermediate_size = Some(inter as u32);
    arch.vocab_size = Some(cfg.vocab_size as u32);
    arch.num_hidden_layers = Some(n_layers as u32);
    arch.num_attention_heads = Some(cfg.num_attention_heads as u32);
    arch.num_key_value_heads = Some(cfg.num_attention_heads as u32);
    arch.head_dim = Some(cfg.head_dim as u32);
    arch.max_position_embeddings = Some(cfg.max_position_embeddings as u32);
    arch.rms_norm_eps = Some(f64::from(cfg.rms_norm_eps));
    arch.bos_token_id = cfg.bos_token_id;
    arch.eos_token_ids = cfg.eos_token_ids.clone();
    arch.tie_word_embeddings = cfg.tie_word_embeddings;
    arch.components = components;

    let scheme = if observed_bits.len() == 1 {
        match observed_bits.iter().next().copied() {
            Some(4) => QuantScheme::W4A8,
            Some(8) => QuantScheme::W8A8,
            _ => QuantScheme::MixedBit,
        }
    } else {
        QuantScheme::MixedBit
    };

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
            scheme,
            default_weight_bits: opts.bits,
            default_act_bits: 8,
            default_group_size: 0,
            layers: quant_layers,
            imatrix: None,
            bits_map: None,
            gptq_prior: None,
        }),
        ..XyloExt::default()
    };

    let pack_bytes = builder
        .with_xylo_ext(xylo_ext)
        .build_bytes()
        .map_err(|e| EmitError::Other(e.to_string()))?;

    let summary = CompileLlmSummary {
        model_name: cfg.model_name.clone(),
        layers_compiled: n_layers,
        subgraphs_emitted,
        host_tensors_emitted,
        total_npu_weight_bytes,
        n40pack_bytes: pack_bytes.len(),
        bits: opts.bits,
        lm_head_bits: lm_eff_bits,
    };

    Ok((pack_bytes, summary))
}

// ============================================================================
// Pack Simulation & Verification
// ============================================================================

fn bytes_to_sim_shard(bytes: &[u8]) -> Result<SimShard> {
    let n40 = N40File::parse(bytes).map_err(|e| EmitError::Other(format!("{e:?}")))?;
    match CachedNpu40Linear::from_n40(&n40) {
        Ok(c) => Ok(SimShard::Fast(c)),
        Err(_) => Ok(SimShard::Fallback(n40)),
    }
}

fn load_pack_shards(reader: &N40PackReader, base: &str) -> Result<Vec<SimShard>> {
    let single = format!("{base}.n40");
    if reader.manifest.find_entry(&single).is_some() {
        let bytes = reader
            .read_entry(&single)
            .map_err(|e| EmitError::Other(e.to_string()))?;
        return Ok(vec![bytes_to_sim_shard(&bytes)?]);
    }
    let mut shards = Vec::new();
    for s in 0..256 {
        let name = format!("{base}_s{s}.n40");
        if reader.manifest.find_entry(&name).is_none() {
            break;
        }
        let bytes = reader
            .read_entry(&name)
            .map_err(|e| EmitError::Other(e.to_string()))?;
        shards.push(bytes_to_sim_shard(&bytes)?);
    }
    if shards.is_empty() {
        return Err(EmitError::Other(format!(
            "projection '{base}' not found in n40pack"
        )));
    }
    Ok(shards)
}

fn decode_q8_rows(
    raw_q8: &[u8],
    scales: &[f32],
    row_cols: usize,
    group_cols: usize,
    n_rows: usize,
    indices: &[usize],
) -> Vec<Vec<f32>> {
    let gpr = row_cols / group_cols;
    let mut out = Vec::with_capacity(indices.len());
    for &idx in indices {
        let r = idx % n_rows;
        let q = &raw_q8[r * row_cols..(r + 1) * row_cols];
        let mut row = vec![0.0f32; row_cols];
        for g in 0..gpr {
            let s = scales[r * gpr + g];
            for i in 0..group_cols {
                row[g * group_cols + i] = f32::from(q[g * group_cols + i] as i8) * s;
            }
        }
        out.push(row);
    }
    out
}

fn load_pack_mhc(reader: &N40PackReader, prefix: &str, n: usize) -> Result<MhcSite> {
    let weight = decode_host_tensor_f32(reader, &format!("{prefix}_w"))?;
    let p = decode_host_tensor_f32(reader, &format!("{prefix}_params"))?;
    let nm = n - 1;
    let b_pre = p[4..4 + n].to_vec();
    let b_post = p[4 + n..4 + 2 * n].to_vec();
    let b_z = p[4 + 2 * n..4 + 2 * n + nm * nm].to_vec();
    Ok(MhcSite {
        weight,
        alpha_pre: p[0],
        alpha_post: p[1],
        alpha_z: p[2],
        eta: p[3],
        b_pre,
        b_post,
        b_z,
    })
}

pub fn eval_raon_n40pack_chunks<S: Raon1NanoWeightSource>(
    src: &S,
    pack_bytes: &[u8],
    chunks: &[&[usize]],
) -> Result<LlmEvalReport> {
    let reader = N40PackReader::parse(pack_bytes).map_err(|e| EmitError::Other(e.to_string()))?;
    let cfg_bytes = reader
        .read_entry("raon1_nano_config.json")
        .map_err(|e| EmitError::Other(e.to_string()))?;
    let cfg: Raon1NanoConfig = serde_json::from_slice(&cfg_bytes)
        .map_err(|e| EmitError::Other(format!("parsing raon1_nano_config.json: {e}")))?;

    let (ref_logits, _) =
        forward_raon_fp32_chunks(src, chunks, Some(cfg.num_hidden_layers), false, 0)?;

    let hadamard_blk = if reader.manifest.find_entry("hadamard_max_block").is_some() {
        let raw = reader
            .read_entry("hadamard_max_block")
            .map_err(|e| EmitError::Other(e.to_string()))?;
        f32::from_le_bytes(raw[..4].try_into().unwrap()) as usize
    } else {
        0
    };
    let prep = |xs: &[Vec<f32>]| -> Vec<Vec<f32>> {
        if hadamard_blk > 1 {
            fwht_vecs(xs, hadamard_blk)
        } else {
            xs.to_vec()
        }
    };

    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let n_l = cfg.num_hidden_layers;
    let n_s = cfg.raon_mhc_streams;
    let helmert = helmert_basis(n_s);
    let chart_b = mhc_chart_b(n_s);

    let emb_q8 = reader
        .read_entry("embed_tokens")
        .map_err(|e| EmitError::Other(e.to_string()))?;
    let emb_s = decode_host_tensor_f32(&reader, "embed_tokens_scales")?;

    let mut streams_by_chunk: Vec<Vec<Vec<f32>>> = Vec::with_capacity(chunks.len());
    let mut ple_by_chunk: Vec<Vec<Vec<f32>>> = Vec::with_capacity(chunks.len());

    let ple_res = if cfg.has_ple() {
        let ple_q8 = reader
            .read_entry("embed_tokens_per_layer")
            .map_err(|e| EmitError::Other(e.to_string()))?;
        let ple_s = decode_host_tensor_f32(&reader, "embed_tokens_per_layer_scales")?;
        let pnorm = decode_host_tensor_f32(&reader, "per_layer_projection_norm")?;
        let pm = load_pack_shards(&reader, "ple_model_proj")?;
        Some((ple_q8, ple_s, pnorm, pm))
    } else {
        None
    };

    for &toks in chunks {
        let embeds = decode_q8_rows(&emb_q8, &emb_s, h, h, cfg.vocab_size, toks);
        let mut s_chunk = Vec::with_capacity(toks.len());
        for e in &embeds {
            let mut st = Vec::with_capacity(n_s * h);
            for _ in 0..n_s {
                st.extend_from_slice(e);
            }
            s_chunk.push(st);
        }
        streams_by_chunk.push(s_chunk);

        if let Some((ref ple_q8, ref ple_s, ref pnorm, ref pm)) = ple_res {
            let ple_d = cfg.per_layer_embedding_dim;
            let keep_ple = n_l * ple_d;
            let proj_raw = run_shards_batch(pm, &prep(&embeds))?;
            let tbl_rows = decode_q8_rows(ple_q8, ple_s, keep_ple, ple_d, cfg.vocab_size, toks);
            let scale_tbl = (ple_d as f32).sqrt();
            let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
            let mut ple_c = Vec::with_capacity(toks.len());
            for (ti, raw) in proj_raw.iter().enumerate() {
                let mut combined = vec![0.0f32; keep_ple];
                for l in 0..n_l {
                    let off = l * ple_d;
                    let normed = rms_norm_f32(&raw[off..off + ple_d], pnorm, cfg.rms_norm_eps);
                    for d in 0..ple_d {
                        combined[off + d] =
                            (normed[d] + tbl_rows[ti][off + d] * scale_tbl) * inv_sqrt2;
                    }
                }
                ple_c.push(combined);
            }
            ple_by_chunk.push(ple_c);
        }
    }
    drop((emb_q8, emb_s, ple_res));

    for l in 0..n_l {
        let in_ln = decode_host_tensor_f32(&reader, &format!("layer_{l:02}_input_layernorm"))?;
        let post_ln =
            decode_host_tensor_f32(&reader, &format!("layer_{l:02}_post_attention_layernorm"))?;
        let attn_mhc = load_pack_mhc(&reader, &format!("layer_{l:02}_attn_mhc"), n_s)?;
        let mlp_mhc = load_pack_mhc(&reader, &format!("layer_{l:02}_mlp_mhc"), n_s)?;

        if cfg.is_rda_layer(l) {
            let ps = cfg.rda_proj_size();
            let nh = cfg.rda_num_heads;
            let hd = cfg.rda_head_dim;
            let ksz = cfg.rda_conv_kernel_size;
            let dr = cfg.rda_decay_rank;
            let rda_in_sh = load_pack_shards(&reader, &format!("layer_{l:02}_rda_in_proj"))?;
            let o_sh = load_pack_shards(&reader, &format!("layer_{l:02}_o_proj"))?;
            let q_cw = decode_host_tensor_f32(&reader, &format!("layer_{l:02}_rda_q_conv1d"))?;
            let k_cw = decode_host_tensor_f32(&reader, &format!("layer_{l:02}_rda_k_conv1d"))?;
            let v_cw = decode_host_tensor_f32(&reader, &format!("layer_{l:02}_rda_v_conv1d"))?;
            let fa_w = decode_host_tensor_f32(&reader, &format!("layer_{l:02}_rda_f_a_proj"))?;
            let fb_w = decode_host_tensor_f32(&reader, &format!("layer_{l:02}_rda_f_b_proj"))?;
            let b_w = decode_host_tensor_f32(&reader, &format!("layer_{l:02}_rda_b_proj"))?;
            let rw_w = decode_host_tensor_f32(&reader, &format!("layer_{l:02}_rda_w_proj"))?;
            let a_log = decode_host_tensor_f32(&reader, &format!("layer_{l:02}_rda_a_log"))?;
            let dt_bias = decode_host_tensor_f32(&reader, &format!("layer_{l:02}_rda_dt_bias"))?;
            let o_norm = decode_host_tensor_f32(&reader, &format!("layer_{l:02}_rda_o_norm"))?;

            for streams in &mut streams_by_chunk {
                let t_len = streams.len();
                let mut routes = Vec::with_capacity(t_len);
                let mut branch_in = Vec::with_capacity(t_len);
                for st in streams.iter() {
                    let (hp, hpo, hr) = attn_mhc.route(
                        st,
                        n_s,
                        cfg.raon_mhc_selector_eps,
                        cfg.raon_mhc_post_factor,
                        &helmert,
                        &chart_b,
                    );
                    let agg = mhc_aggregate(st, &hp, n_s, h);
                    branch_in.push(rms_norm_f32(&agg, &in_ln, cfg.rms_norm_eps));
                    routes.push((hpo, hr));
                }
                let rda_in = run_shards_batch(&rda_in_sh, &prep(&branch_in))?;
                let q_raw: Vec<Vec<f32>> = rda_in.iter().map(|r| r[0..ps].to_vec()).collect();
                let k_raw: Vec<Vec<f32>> = rda_in.iter().map(|r| r[ps..2 * ps].to_vec()).collect();
                let v_raw: Vec<Vec<f32>> =
                    rda_in.iter().map(|r| r[2 * ps..3 * ps].to_vec()).collect();
                let q_c = apply_short_conv_seq(&q_raw, &q_cw, ps, ksz);
                let k_c = apply_short_conv_seq(&k_raw, &k_cw, ps, ksz);
                let v_c = apply_short_conv_seq(&v_raw, &v_cw, ps, ksz);

                let fa = matmul_batch_f32(&fa_w, dr, h, &branch_in);
                let decay_raw = matmul_batch_f32(&fb_w, ps, dr, &fa);
                let beta_raw = matmul_batch_f32(&b_w, nh, h, &branch_in);
                let rda_delta = matmul_batch_f32(&rw_w, nh, h, &branch_in);

                let mut state = vec![0.0f32; nh * hd * hd];
                let q_scale = (hd as f32).sqrt().recip();
                let mut o_in = vec![vec![0.0f32; ps]; t_len];
                for t in 0..t_len {
                    for head in 0..nh {
                        let off = head * hd;
                        let qh = &q_c[t][off..off + hd];
                        let kh = &k_c[t][off..off + hd];
                        let vh = &v_c[t][off..off + hd];
                        let gh = &rda_in[t][3 * ps + off..3 * ps + off + hd];
                        let qn = qh.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-6);
                        let kn = kh.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-6);
                        let mut q_u = vec![0.0f32; hd];
                        let mut k_u = vec![0.0f32; hd];
                        for j in 0..hd {
                            q_u[j] = (qh[j] / qn) * q_scale;
                            k_u[j] = kh[j] / kn;
                        }
                        let a_exp = a_log[head].p_exp();
                        let mut alpha = vec![0.0f32; hd];
                        for j in 0..hd {
                            let scaled = a_exp * (decay_raw[t][off + j] + dt_bias[off + j]);
                            let la = match cfg.rda_gate_lower_bound {
                                Some(lb) => lb * sigmoid_f32(scaled),
                                None => -softplus_f32(scaled),
                            };
                            alpha[j] = la.p_exp();
                        }
                        let br = beta_raw[t][head];
                        let beta = sigmoid_f32(br);
                        let ratio =
                            (logsigmoid_f32(br + rda_delta[t][head]) - logsigmoid_f32(br)).p_exp();
                        let st_h = &mut state[head * hd * hd..(head + 1) * hd * hd];
                        let mut out_h = vec![0.0f32; hd];
                        for vi in 0..hd {
                            let row = &mut st_h[vi * hd..(vi + 1) * hd];
                            let mut pred = 0.0f32;
                            for ki in 0..hd {
                                let s = row[ki] * alpha[ki];
                                row[ki] = s;
                                pred += s * k_u[ki];
                            }
                            let scale_err = beta * (vh[vi] * ratio - pred);
                            let mut acc = 0.0f32;
                            for ki in 0..hd {
                                let s = row[ki] + scale_err * k_u[ki];
                                row[ki] = s;
                                acc += s * q_u[ki];
                            }
                            out_h[vi] = acc;
                        }
                        let normed = rms_norm_f32(&out_h, &o_norm, cfg.rms_norm_eps);
                        for j in 0..hd {
                            o_in[t][off + j] = normed[j] * sigmoid_f32(gh[j]);
                        }
                    }
                }
                let branch_out = run_shards_batch(&o_sh, &prep(&o_in))?;
                for (t, (hpo, hr)) in routes.into_iter().enumerate() {
                    mhc_mix_inplace(&mut streams[t], &branch_out[t], &hpo, &hr, n_s, h);
                }
            }
        } else {
            let ql = cfg.q_lora_rank;
            let kvl = cfg.kv_lora_rank;
            let qk_nope = cfg.qk_nope_head_dim;
            let qk_pe = cfg.qk_rope_head_dim;
            let vd = cfg.v_head_dim;
            let q_hd = cfg.mla_q_head_dim();
            let nh = cfg.num_attention_heads;
            let mla_in_sh = load_pack_shards(&reader, &format!("layer_{l:02}_mla_in_proj"))?;
            let qb_sh = load_pack_shards(&reader, &format!("layer_{l:02}_q_b_proj"))?;
            let kvb_sh = load_pack_shards(&reader, &format!("layer_{l:02}_kv_b_proj"))?;
            let o_sh = load_pack_shards(&reader, &format!("layer_{l:02}_o_proj"))?;
            let qa_ln = decode_host_tensor_f32(&reader, &format!("layer_{l:02}_q_a_layernorm"))?;
            let kva_ln = decode_host_tensor_f32(&reader, &format!("layer_{l:02}_kv_a_layernorm"))?;
            let scale = (q_hd as f32).sqrt().recip();

            for streams in &mut streams_by_chunk {
                let t_len = streams.len();
                let mut routes = Vec::with_capacity(t_len);
                let mut branch_in = Vec::with_capacity(t_len);
                for st in streams.iter() {
                    let (hp, hpo, hr) = attn_mhc.route(
                        st,
                        n_s,
                        cfg.raon_mhc_selector_eps,
                        cfg.raon_mhc_post_factor,
                        &helmert,
                        &chart_b,
                    );
                    let agg = mhc_aggregate(st, &hp, n_s, h);
                    branch_in.push(rms_norm_f32(&agg, &in_ln, cfg.rms_norm_eps));
                    routes.push((hpo, hr));
                }
                let mla_in = run_shards_batch(&mla_in_sh, &prep(&branch_in))?;
                let q_lat: Vec<Vec<f32>> = mla_in
                    .iter()
                    .map(|r| rms_norm_f32(&r[0..ql], &qa_ln, cfg.mla_latent_norm_eps))
                    .collect();
                let kv_lat: Vec<Vec<f32>> = mla_in
                    .iter()
                    .map(|r| rms_norm_f32(&r[ql..ql + kvl], &kva_ln, cfg.mla_latent_norm_eps))
                    .collect();
                let q_all = run_shards_batch(&qb_sh, &prep(&q_lat))?;
                let kv_all = run_shards_batch(&kvb_sh, &prep(&kv_lat))?;

                let mut o_in = vec![vec![0.0f32; cfg.mla_v_dim()]; t_len];
                for t in 0..t_len {
                    for head in 0..nh {
                        let qh = &q_all[t][head * q_hd..(head + 1) * q_hd];
                        let mut scores = vec![0.0f32; t + 1];
                        let mut max_s = f32::NEG_INFINITY;
                        for s in 0..=t {
                            let kv_off = head * (qk_nope + vd);
                            let k_nope = &kv_all[s][kv_off..kv_off + qk_nope];
                            let k_pe = &mla_in[s][ql + kvl..ql + kvl + qk_pe];
                            let mut dot = 0.0f32;
                            for d in 0..qk_nope {
                                dot += qh[d] * k_nope[d];
                            }
                            for d in 0..qk_pe {
                                dot += qh[qk_nope + d] * k_pe[d];
                            }
                            let sc = dot * scale;
                            scores[s] = sc;
                            if sc > max_s {
                                max_s = sc;
                            }
                        }
                        let mut denom = 0.0f32;
                        for sc in &mut scores {
                            *sc = (*sc - max_s).p_exp();
                            denom += *sc;
                        }
                        let inv_d = 1.0 / denom;
                        let dst = &mut o_in[t][head * vd..(head + 1) * vd];
                        for s in 0..=t {
                            let w = scores[s] * inv_d;
                            let v_off = head * (qk_nope + vd) + qk_nope;
                            let vh = &kv_all[s][v_off..v_off + vd];
                            for d in 0..vd {
                                dst[d] += w * vh[d];
                            }
                        }
                    }
                    if cfg.mla_use_output_gate {
                        let g_off = ql + kvl + qk_pe;
                        let gate = &mla_in[t][g_off..g_off + cfg.mla_v_dim()];
                        for (o, &g) in o_in[t].iter_mut().zip(gate.iter()) {
                            *o *= sigmoid_f32(g);
                        }
                    }
                }
                let branch_out = run_shards_batch(&o_sh, &prep(&o_in))?;
                for (t, (hpo, hr)) in routes.into_iter().enumerate() {
                    mhc_mix_inplace(&mut streams[t], &branch_out[t], &hpo, &hr, n_s, h);
                }
            }
        }

        let gu_sh = load_pack_shards(&reader, &format!("layer_{l:02}_gate_up_proj"))?;
        let down_sh = load_pack_shards(&reader, &format!("layer_{l:02}_down_proj"))?;
        for streams in &mut streams_by_chunk {
            let t_len = streams.len();
            let mut routes = Vec::with_capacity(t_len);
            let mut mlp_in = Vec::with_capacity(t_len);
            for st in streams.iter() {
                let (hp, hpo, hr) = mlp_mhc.route(
                    st,
                    n_s,
                    cfg.raon_mhc_selector_eps,
                    cfg.raon_mhc_post_factor,
                    &helmert,
                    &chart_b,
                );
                let agg = mhc_aggregate(st, &hp, n_s, h);
                mlp_in.push(rms_norm_f32(&agg, &post_ln, cfg.rms_norm_eps));
                routes.push((hpo, hr));
            }
            let gu = run_shards_batch(&gu_sh, &prep(&mlp_in))?;
            let mut act = vec![vec![0.0f32; inter]; t_len];
            for t in 0..t_len {
                for d in 0..inter {
                    act[t][d] = silu_f32(gu[t][d]) * gu[t][inter + d];
                }
            }
            let mlp_out = run_shards_batch(&down_sh, &prep(&act))?;
            for (t, (hpo, hr)) in routes.into_iter().enumerate() {
                mhc_mix_inplace(&mut streams[t], &mlp_out[t], &hpo, &hr, n_s, h);
            }
        }

        if cfg.has_ple() {
            let ple_d = cfg.per_layer_embedding_dim;
            let pg_sh = load_pack_shards(&reader, &format!("layer_{l:02}_ple_gate"))?;
            let pp_sh = load_pack_shards(&reader, &format!("layer_{l:02}_ple_proj"))?;
            let p_norm = decode_host_tensor_f32(&reader, &format!("layer_{l:02}_ple_output_norm"))?;
            let inv_ns = 1.0 / (n_s as f32);
            for (ci, streams) in streams_by_chunk.iter_mut().enumerate() {
                let t_len = streams.len();
                let mut h_mean = vec![vec![0.0f32; h]; t_len];
                for t in 0..t_len {
                    for s in 0..n_s {
                        for d in 0..h {
                            h_mean[t][d] += streams[t][s * h + d];
                        }
                    }
                    for v in h_mean[t].iter_mut() {
                        *v *= inv_ns;
                    }
                }
                let pg = run_shards_batch(&pg_sh, &prep(&h_mean))?;
                let mut gated = vec![vec![0.0f32; ple_d]; t_len];
                let ple_off = l * ple_d;
                for t in 0..t_len {
                    let pli = &ple_by_chunk[ci][t][ple_off..ple_off + ple_d];
                    for d in 0..ple_d {
                        gated[t][d] = gelu_tanh_f32(pg[t][d]) * pli[d];
                    }
                }
                let pp = run_shards_batch(&pp_sh, &prep(&gated))?;
                for t in 0..t_len {
                    let delta = rms_norm_f32(&pp[t], &p_norm, cfg.rms_norm_eps);
                    for s in 0..n_s {
                        for d in 0..h {
                            streams[t][s * h + d] += delta[d];
                        }
                    }
                }
            }
        }
    }

    let final_norm = decode_host_tensor_f32(&reader, "final_norm")?;
    let lm_sh = load_pack_shards(&reader, "lm_head")?;
    let inv_ns = 1.0 / (n_s as f32);
    let mut sim_logits = Vec::new();
    for streams in &streams_by_chunk {
        let mut h_normed = Vec::with_capacity(streams.len());
        for st in streams {
            let mut mean = vec![0.0f32; h];
            for s in 0..n_s {
                for d in 0..h {
                    mean[d] += st[s * h + d];
                }
            }
            for v in &mut mean {
                *v *= inv_ns;
            }
            h_normed.push(rms_norm_f32(&mean, &final_norm, cfg.rms_norm_eps));
        }
        sim_logits.extend(run_shards_batch(&lm_sh, &prep(&h_normed))?);
    }

    let mut cos_sum = 0.0f64;
    let mut cos_min = 1.0f64;
    let mut kl_sum = 0.0f64;
    let mut kl_max = 0.0f64;
    let mut sq_sum = 0.0f64;
    let mut n_elems = 0usize;
    let mut top1 = 0usize;
    let mut ref_nll_sum = 0.0f64;
    let mut sim_nll_sum = 0.0f64;
    let mut nll_toks = 0usize;

    let mut off = 0usize;
    for &toks in chunks {
        for (ti, _) in toks.iter().enumerate() {
            let r = &ref_logits[off + ti];
            let s = &sim_logits[off + ti];
            let c = cosine_f32(r, s);
            cos_sum += c;
            if c < cos_min {
                cos_min = c;
            }
            let kl = kl_divergence_logits(r, s);
            kl_sum += kl;
            if kl > kl_max {
                kl_max = kl;
            }
            if argmax_f32(r) == argmax_f32(s) {
                top1 += 1;
            }
            for (&rv, &sv) in r.iter().zip(s.iter()) {
                let d = f64::from(rv - sv);
                sq_sum += d * d;
                n_elems += 1;
            }
            if ti + 1 < toks.len() {
                let tgt = toks[ti + 1] % cfg.vocab_size;
                ref_nll_sum += nll_for_target(r, tgt);
                sim_nll_sum += nll_for_target(s, tgt);
                nll_toks += 1;
            }
        }
        off += toks.len();
    }

    let n_toks = ref_logits.len().max(1);
    let fp32_ppl = if nll_toks > 0 {
        (ref_nll_sum / nll_toks as f64).p_exp()
    } else {
        1.0
    };
    let quant_ppl = if nll_toks > 0 {
        (sim_nll_sum / nll_toks as f64).p_exp()
    } else {
        1.0
    };
    let ppl_delta_pct = if fp32_ppl > 0.0 {
        (quant_ppl - fp32_ppl) / fp32_ppl * 100.0
    } else {
        0.0
    };
    let _ = (matvec_f32, check_a16_calib_entry);

    Ok(LlmEvalReport {
        chunks_checked: chunks.len(),
        tokens_checked: ref_logits.len(),
        nll_positions: nll_toks,
        mean_kl_div: kl_sum / n_toks as f64,
        max_kl_div: kl_max,
        fp32_ppl,
        quant_ppl,
        ppl_delta_pct,
        top1_matches: top1,
        top1_pct: 100.0 * (top1 as f64) / (n_toks as f64),
        mean_logit_cosine: cos_sum / n_toks as f64,
        min_logit_cosine: cos_min,
        rmse: (sq_sum / n_elems.max(1) as f64).sqrt(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_raon1_nano_w8a16o16_roundtrip_high_cosine() {
        n40c_sim::vm::rule5::allow_unproven_replays_in_tests();
        let cfg = Raon1NanoConfig::synthetic_tiny();
        let model = SyntheticRaon1NanoModel::generate(cfg, 42);
        let toks = [1usize, 7, 19, 43, 88, 12];
        let mut opts = CompileLlmOptions::default();
        opts.bits = 8;
        opts.lm_head_bits = 8;
        opts.core_mode = CoreMode::Global8;
        opts.oc_shards = 1;
        opts.knobs = opts.knobs.with_act_bits(16, 16);
        opts.prefill_batch = 32;
        opts.n40_version = 8;
        let (_, calib) =
            calibrate_raon_fp32_chunks_rot(&model, &[&toks], None, false, opts.hadamard_max_block)
                .unwrap();
        let (bytes, sum) = compile_raon_to_n40pack_calibrated(&model, &opts, Some(&calib)).unwrap();
        assert_eq!(sum.layers_compiled, 2);
        let rep = eval_raon_n40pack_chunks(&model, &bytes, &[&toks]).unwrap();
        assert!(
            rep.mean_logit_cosine > 0.999,
            "expected cos > 0.999, got {:.6} (KL={:.6})",
            rep.mean_logit_cosine,
            rep.mean_kl_div
        );
        assert!(
            rep.mean_kl_div < 0.01,
            "expected KL < 0.01, got {:.6}",
            rep.mean_kl_div
        );
    }
}
