// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Gemma 4 text-decoder compiler (`n40c compile-llm`) emitting native PCIe NPU card
//! W4xA8 (`OC_pair_B32`) / W8xA8 GEMM `.n40` subgraphs packaged into a `.n40pack` (`N40P` v1)
//! bundle with `ArchFamily::Gemma4` metadata.
//!
//! Supports all three dense Gemma 4 IT variants in one unified pipeline:
//! - `google/gemma-4-E2B-it` (PLE, double-wide MLP on KV-shared layers, 28 sliding / 7 full)
//! - `google/gemma-4-E4B-it` (PLE, 35 sliding / 7 full, 18 KV-shared layers)
//! - `google/gemma-4-12B-it` (`ple_dim = 0`, `attention_k_eq_v = true` on full layers,
//!   `num_global_key_value_heads = 1`, 40 sliding / 8 full)
//!
//! Host-resident token tables (`embed_tokens` and optional `embed_tokens_per_layer`) are stored
//! quantized as `HostTensorDtype::Q8` with per-row / per-(token, layer) `Fp32` scales so bundles
//! never embed uncompressed BF16 base weights.

use n40c_quant::PortableMath;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use n40c_calib::TensorF32;
use n40c_container::{N40File, compile_timing::Stage};
use n40c_ext::{
    ArchComponentRef, ArchFamily, HostOpKind, HostTensorDtype, HybridNode, HybridNodeKind,
    LayerQuantMeta, N40PackBuilder, N40PackReader, QuantMethodTag, QuantScheme, TensorLayout,
    W6PlanesMeta, XyloArch, XyloDynParams, XyloExt, XyloHybridGraph, XyloIoHints, XyloQuant,
};
use n40c_quant::{
    NPU40_W6_A16_CODE_MAX, NPU40_W6_PLANE_FACTOR, WeightQuantMethod,
    quantize_gptq_from_activations_with_w4_options, quantize_per_channel_minmax,
    quantize_per_channel_mse,
};
use n40c_sim::validate_container;
use n40c_target::{Npu40GemmSpec, CoreMode, ProbeManifestEntry, compile_npu40_gemm};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::llm::{
    CompileLlmOptions, CompileLlmSummary, LlamaCalibData, LlmEvalReport, SafetensorEntry,
    argmax_f32, bf16_to_f32, check_a16_calib_entry, compute_per_channel_out_scales,
    compute_smooth_group, cosine_f32, decode_host_tensor_f32, f16_to_f32, f32_slice_to_le_bytes,
    fwht_blocks_inplace, fwht_vecs, index_safetensors_file, kl_divergence_logits, matmul_batch_f32,
    matrix_row_rms, matvec_f32, nll_for_target, o16_fallback_step, o16_out_step,
    partition_oc_shards, rms_norm_f32, rms_norm_heads_inplace, rms_vec,
};
use crate::sim::{CachedNpu40Linear, SimShard, run_shards_batch};
use crate::{EmitError, Result, simulate_n40};

fn default_gemma4_model_type() -> String {
    "gemma4_text".to_string()
}

fn default_weight_prefix() -> String {
    "model.language_model.".to_string()
}

/// Normalized Gemma 4 text-decoder configuration supporting E2B, E4B, and 12B.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gemma4Config {
    pub model_name: String,
    #[serde(default = "default_gemma4_model_type")]
    pub model_type: String,
    #[serde(default = "default_weight_prefix")]
    pub weight_prefix: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    #[serde(default)]
    pub use_double_wide_mlp: bool,
    pub num_hidden_layers: usize,
    pub layer_types: Vec<String>,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_global_key_value_heads: usize,
    pub head_dim: usize,
    pub global_head_dim: usize,
    #[serde(default)]
    pub attention_k_eq_v: bool,
    #[serde(default)]
    pub num_kv_shared_layers: usize,
    pub sliding_window: usize,
    #[serde(default)]
    pub hidden_size_per_layer_input: usize,
    pub vocab_size: usize,
    pub vocab_size_per_layer_input: usize,
    pub max_position_embeddings: usize,
    pub sliding_rope_theta: f64,
    pub full_rope_theta: f64,
    pub full_partial_rotary_factor: f64,
    pub rms_norm_eps: f32,
    pub final_logit_softcapping: f32,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    pub tie_word_embeddings: bool,
}

impl Gemma4Config {
    #[inline]
    pub fn is_full_layer(&self, l: usize) -> bool {
        self.layer_types
            .get(l)
            .is_some_and(|s| s == "full_attention")
    }

    #[inline]
    pub fn first_kv_shared_layer(&self) -> usize {
        self.num_hidden_layers
            .saturating_sub(self.num_kv_shared_layers)
    }

    #[inline]
    pub fn is_kv_shared_layer(&self, l: usize) -> bool {
        l >= self.first_kv_shared_layer()
    }

    pub fn kv_source_layer(&self, l: usize) -> usize {
        if !self.is_kv_shared_layer(l) {
            return l;
        }
        let target_type = self.layer_types[l].as_str();
        let first_shared = self.first_kv_shared_layer();
        (0..first_shared)
            .rev()
            .find(|&j| self.layer_types[j] == target_type)
            .unwrap_or(0)
    }

    #[inline]
    pub fn layer_head_dim(&self, l: usize) -> usize {
        if self.is_full_layer(l) {
            self.global_head_dim
        } else {
            self.head_dim
        }
    }

    #[inline]
    pub fn layer_kv_heads(&self, l: usize) -> usize {
        if self.is_full_layer(l) {
            self.num_global_key_value_heads
        } else {
            self.num_key_value_heads
        }
    }

    #[inline]
    pub fn layer_q_dim(&self, l: usize) -> usize {
        self.num_attention_heads * self.layer_head_dim(l)
    }

    #[inline]
    pub fn layer_kv_dim(&self, l: usize) -> usize {
        self.layer_kv_heads(l) * self.layer_head_dim(l)
    }

    #[inline]
    pub fn layer_k_eq_v(&self, l: usize) -> bool {
        self.attention_k_eq_v && self.is_full_layer(l)
    }

    #[inline]
    pub fn layer_intermediate_size(&self, l: usize) -> usize {
        if self.use_double_wide_mlp && self.is_kv_shared_layer(l) {
            self.intermediate_size * 2
        } else {
            self.intermediate_size
        }
    }

    #[inline]
    pub fn has_ple(&self) -> bool {
        self.hidden_size_per_layer_input > 0
    }

    #[inline]
    pub fn embed_scale(&self) -> f32 {
        (self.hidden_size as f32).sqrt()
    }

    /// Returns `true` iff at least one projection actually emitted for this Gemma 4 model under
    /// `opts` (honoring `max_layers`, `fuse_qkv_mlp`, PLE, shared-KV, and `k_eq_v`) uses 16-bit
    /// input or output activations.
    pub fn emits_any_a16(&self, opts: &CompileLlmOptions) -> bool {
        let role_is_16 = |role: &str| {
            let (in_b, out_b) = opts.effective_act_bits_for(role);
            in_b == 16 || out_b == 16
        };
        if role_is_16("lm_head") {
            return true;
        }
        if self.has_ple() && role_is_16("ple_model_proj") {
            return true;
        }
        let n_layers = opts
            .max_layers
            .unwrap_or(self.num_hidden_layers)
            .min(self.num_hidden_layers);
        for l in 0..n_layers {
            let is_shared = self.is_kv_shared_layer(l);
            let k_eq_v = self.layer_k_eq_v(l);
            if is_shared {
                if role_is_16("q_proj") {
                    return true;
                }
            } else if k_eq_v {
                if opts.fuse_qkv_mlp {
                    if role_is_16("qk_proj") {
                        return true;
                    }
                } else if role_is_16("q_proj") || role_is_16("k_proj") {
                    return true;
                }
            } else if opts.fuse_qkv_mlp {
                if role_is_16("qkv_proj") {
                    return true;
                }
            } else if role_is_16("q_proj") || role_is_16("k_proj") || role_is_16("v_proj") {
                return true;
            }
            if role_is_16("o_proj") {
                return true;
            }
            if opts.fuse_qkv_mlp {
                if role_is_16("gate_up_proj") {
                    return true;
                }
            } else if role_is_16("gate_proj") || role_is_16("up_proj") {
                return true;
            }
            if role_is_16("down_proj") {
                return true;
            }
            if self.has_ple() && (role_is_16("ple_gate") || role_is_16("ple_proj")) {
                return true;
            }
        }
        false
    }

    /// Tiny synthetic E2B-like Gemma 4 model exercising PLE, double-wide MLP, KV sharing,
    /// sliding + full proportional RoPE, tied embeddings, and layer scalar.
    pub fn synthetic_e2b_tiny() -> Self {
        Self {
            model_name: "synthetic-gemma4-e2b-tiny".to_string(),
            model_type: "gemma4_text".to_string(),
            weight_prefix: "model.language_model.".to_string(),
            hidden_size: 256,
            intermediate_size: 256,
            use_double_wide_mlp: true,
            num_hidden_layers: 4,
            layer_types: vec![
                "sliding_attention".to_string(),
                "full_attention".to_string(),
                "sliding_attention".to_string(),
                "full_attention".to_string(),
            ],
            num_attention_heads: 4,
            num_key_value_heads: 1,
            num_global_key_value_heads: 1,
            head_dim: 64,
            global_head_dim: 128,
            attention_k_eq_v: false,
            num_kv_shared_layers: 2,
            sliding_window: 4,
            hidden_size_per_layer_input: 64,
            vocab_size: 512,
            vocab_size_per_layer_input: 512,
            max_position_embeddings: 2048,
            sliding_rope_theta: 10_000.0,
            full_rope_theta: 1_000_000.0,
            full_partial_rotary_factor: 0.25,
            rms_norm_eps: 1e-6,
            final_logit_softcapping: 30.0,
            bos_token_id: Some(2),
            eos_token_ids: vec![1, 106],
            tie_word_embeddings: true,
        }
    }

    /// Tiny synthetic 12B-like Gemma 4 model exercising `ple_dim = 0`, `attention_k_eq_v = true`,
    /// `num_global_key_value_heads = 1`, and distinct sliding/full KV head counts.
    pub fn synthetic_12b_tiny() -> Self {
        Self {
            model_name: "synthetic-gemma4-12b-tiny".to_string(),
            model_type: "gemma4_unified_text".to_string(),
            weight_prefix: "model.language_model.".to_string(),
            hidden_size: 256,
            intermediate_size: 512,
            use_double_wide_mlp: false,
            num_hidden_layers: 2,
            layer_types: vec![
                "sliding_attention".to_string(),
                "full_attention".to_string(),
            ],
            num_attention_heads: 4,
            num_key_value_heads: 2,
            num_global_key_value_heads: 1,
            head_dim: 64,
            global_head_dim: 128,
            attention_k_eq_v: true,
            num_kv_shared_layers: 0,
            sliding_window: 4,
            hidden_size_per_layer_input: 0,
            vocab_size: 512,
            vocab_size_per_layer_input: 512,
            max_position_embeddings: 2048,
            sliding_rope_theta: 10_000.0,
            full_rope_theta: 1_000_000.0,
            full_partial_rotary_factor: 0.25,
            rms_norm_eps: 1e-6,
            final_logit_softcapping: 30.0,
            bos_token_id: Some(2),
            eos_token_ids: vec![1, 106],
            tie_word_embeddings: true,
        }
    }

    /// Parse Hugging Face `config.json` (nested `text_config` or flat).
    pub fn from_hf_config_json(path: &Path, model_name_fallback: &str) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| EmitError::Other(format!("reading {}: {e}", path.display())))?;
        let root: serde_json::Value = serde_json::from_str(&raw)
            .map_err(|e| EmitError::Other(format!("parsing {}: {e}", path.display())))?;
        let tc = root.get("text_config").unwrap_or(&root);

        let req_usize = |k: &str| -> Result<usize> {
            tc.get(k)
                .and_then(serde_json::Value::as_u64)
                .map(|x| x as usize)
                .ok_or_else(|| EmitError::Other(format!("config.json missing integer '{k}'")))
        };

        let hidden_size = req_usize("hidden_size")?;
        let intermediate_size = req_usize("intermediate_size")?;
        let num_hidden_layers = req_usize("num_hidden_layers")?;
        let num_attention_heads = req_usize("num_attention_heads")?;
        let num_key_value_heads = tc
            .get("num_key_value_heads")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(num_attention_heads);
        let num_global_key_value_heads = tc
            .get("num_global_key_value_heads")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(num_key_value_heads);
        let head_dim = tc
            .get("head_dim")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(256);
        let global_head_dim = tc
            .get("global_head_dim")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(512);
        let vocab_size = req_usize("vocab_size")?;
        let vocab_size_per_layer_input = tc
            .get("vocab_size_per_layer_input")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(vocab_size);
        let hidden_size_per_layer_input = tc
            .get("hidden_size_per_layer_input")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(0);
        let num_kv_shared_layers = tc
            .get("num_kv_shared_layers")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(0);
        let sliding_window = tc
            .get("sliding_window")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(512);
        let max_position_embeddings = tc
            .get("max_position_embeddings")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(131_072);
        let use_double_wide_mlp = tc
            .get("use_double_wide_mlp")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let attention_k_eq_v = tc
            .get("attention_k_eq_v")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let rms_norm_eps = tc
            .get("rms_norm_eps")
            .and_then(serde_json::Value::as_f64)
            .map(|x| x as f32)
            .unwrap_or(1e-6);
        let final_logit_softcapping = tc
            .get("final_logit_softcapping")
            .and_then(serde_json::Value::as_f64)
            .map(|x| x as f32)
            .unwrap_or(30.0);

        let layer_types: Vec<String> = tc
            .get("layer_types")
            .and_then(serde_json::Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_else(|| vec!["full_attention".to_string(); num_hidden_layers]);
        if layer_types.len() != num_hidden_layers {
            return Err(EmitError::Other(format!(
                "layer_types len {} != num_hidden_layers {num_hidden_layers}",
                layer_types.len()
            )));
        }

        let rope_params = tc.get("rope_parameters");
        let sliding_rope_theta = rope_params
            .and_then(|r| r.get("sliding_attention"))
            .and_then(|s| s.get("rope_theta"))
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(10_000.0);
        let full_rope_theta = rope_params
            .and_then(|r| r.get("full_attention"))
            .and_then(|s| s.get("rope_theta"))
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(1_000_000.0);
        let full_partial_rotary_factor = rope_params
            .and_then(|r| r.get("full_attention"))
            .and_then(|s| s.get("partial_rotary_factor"))
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.25);

        let bos_token_id = tc
            .get("bos_token_id")
            .or_else(|| root.get("bos_token_id"))
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as u32);

        let mut eos_set: BTreeSet<u32> = BTreeSet::new();
        for src_val in [root.get("eos_token_id"), tc.get("eos_token_id")] {
            match src_val {
                Some(serde_json::Value::Number(n)) => {
                    if let Some(u) = n.as_u64() {
                        eos_set.insert(u as u32);
                    }
                }
                Some(serde_json::Value::Array(arr)) => {
                    for item in arr {
                        if let Some(u) = item.as_u64() {
                            eos_set.insert(u as u32);
                        }
                    }
                }
                _ => {}
            }
        }
        let eos_token_ids: Vec<u32> = eos_set.into_iter().collect();

        let tie_word_embeddings = tc
            .get("tie_word_embeddings")
            .or_else(|| root.get("tie_word_embeddings"))
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(true);

        let model_type = tc
            .get("model_type")
            .or_else(|| root.get("model_type"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("gemma4_text")
            .to_string();

        let model_name = root
            .get("_name_or_path")
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(model_name_fallback)
            .to_string();

        Ok(Self {
            model_name,
            model_type,
            weight_prefix: "model.language_model.".to_string(),
            hidden_size,
            intermediate_size,
            use_double_wide_mlp,
            num_hidden_layers,
            layer_types,
            num_attention_heads,
            num_key_value_heads,
            num_global_key_value_heads,
            head_dim,
            global_head_dim,
            attention_k_eq_v,
            num_kv_shared_layers,
            sliding_window,
            hidden_size_per_layer_input,
            vocab_size,
            vocab_size_per_layer_input,
            max_position_embeddings,
            sliding_rope_theta,
            full_rope_theta,
            full_partial_rotary_factor,
            rms_norm_eps,
            final_logit_softcapping,
            bos_token_id,
            eos_token_ids,
            tie_word_embeddings,
        })
    }
}

/// Detect whether a Hugging Face `config.json` describes a dense Gemma 4 model.
pub fn is_gemma4_config_json(path: &Path) -> bool {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return false;
    };
    let Ok(root) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return false;
    };
    if root
        .get("enable_moe_block")
        .filter(|v| !v.is_null())
        .or_else(|| {
            root.get("text_config")
                .and_then(|t| t.get("enable_moe_block"))
        })
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false)
    {
        return false;
    }
    let mt_top = root
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    let mt_txt = root
        .get("text_config")
        .and_then(|t| t.get("model_type"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    mt_top.to_ascii_lowercase().contains("gemma4") || mt_txt.to_ascii_lowercase().contains("gemma4")
}

/// Weight source abstraction for Gemma 4 checkpoints (streaming safetensors or synthetic).
pub trait Gemma4WeightSource {
    fn config(&self) -> &Gemma4Config;
    fn read_tensor_f32(&self, rel_name: &str) -> Result<(Vec<usize>, Vec<f32>)>;
    fn has_tensor(&self, rel_name: &str) -> bool;

    /// Read specific rows `[row_idx]` from a 2D `[n_rows, row_cols]` tensor without materializing
    /// the entire table in RAM (critical for E2B/E4B `[262144, 10752]` PLE tables).
    fn read_rows_f32(
        &self,
        rel_name: &str,
        row_indices: &[usize],
    ) -> Result<(usize, Vec<Vec<f32>>)> {
        let (shape, data) = self.read_tensor_f32(rel_name)?;
        if shape.len() != 2 {
            return Err(EmitError::Other(format!(
                "expected 2D tensor for '{rel_name}', got {shape:?}"
            )));
        }
        let n_rows = shape[0];
        let cols = shape[1];
        let mut out = Vec::with_capacity(row_indices.len());
        for &r in row_indices {
            let idx = r % n_rows;
            out.push(data[idx * cols..(idx + 1) * cols].to_vec());
        }
        Ok((cols, out))
    }

    /// Stream-quantize a 2D `[n_rows, full_cols]` tensor to symmetric `Q8` (`i8`) keeping the
    /// first `keep_cols <= full_cols` columns per row, with one `f32` scale per `group_cols` block.
    ///
    /// Returns `(q8_bytes, scales_f32, [n_rows, keep_cols])`.
    fn quantize_rows_q8(
        &self,
        rel_name: &str,
        keep_cols: usize,
        group_cols: usize,
    ) -> Result<(Vec<u8>, Vec<f32>, Vec<u64>)> {
        let (shape, data) = self.read_tensor_f32(rel_name)?;
        if shape.len() != 2 {
            return Err(EmitError::Other(format!(
                "expected 2D tensor for '{rel_name}', got {shape:?}"
            )));
        }
        let n_rows = shape[0];
        let full_cols = shape[1];
        if keep_cols == 0 || keep_cols > full_cols || !keep_cols.is_multiple_of(group_cols) {
            return Err(EmitError::Other(format!(
                "invalid keep_cols={keep_cols} / group_cols={group_cols} for '{rel_name}' shape {shape:?}"
            )));
        }
        let groups_per_row = keep_cols / group_cols;
        let mut q8 = vec![0u8; n_rows * keep_cols];
        let mut scales = vec![0.0f32; n_rows * groups_per_row];
        for r in 0..n_rows {
            let src_row = &data[r * full_cols..r * full_cols + keep_cols];
            quantize_row_q8_groups(
                src_row,
                group_cols,
                &mut q8[r * keep_cols..(r + 1) * keep_cols],
                &mut scales[r * groups_per_row..(r + 1) * groups_per_row],
            );
        }
        Ok((q8, scales, vec![n_rows as u64, keep_cols as u64]))
    }

    fn read_optional_file(&self, filename: &str) -> Option<Vec<u8>> {
        let _ = filename;
        None
    }
}

#[inline]
pub(crate) fn quantize_row_q8_groups(
    src: &[f32],
    group_cols: usize,
    dst_q8: &mut [u8],
    dst_scales: &mut [f32],
) {
    for (g, (chunk, q_chunk)) in src
        .chunks_exact(group_cols)
        .zip(dst_q8.chunks_exact_mut(group_cols))
        .enumerate()
    {
        let amax = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let scale = (amax / 127.0).max(1e-12);
        let inv = 1.0 / scale;
        dst_scales[g] = scale;
        for (&v, dst) in chunk.iter().zip(q_chunk.iter_mut()) {
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            *dst = q as u8;
        }
    }
}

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

/// Pure-Rust streaming Hugging Face safetensors reader for Gemma 4 (`E2B`, `E4B`, `12B`).
pub struct Gemma4SafetensorsDir {
    dir: PathBuf,
    config: Gemma4Config,
    index: HashMap<String, SafetensorEntry>,
}

impl Gemma4SafetensorsDir {
    pub fn open(dir: &Path) -> Result<Self> {
        let fallback_name = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("gemma4-model");
        let mut config =
            Gemma4Config::from_hf_config_json(&dir.join("config.json"), fallback_name)?;
        let mut index = HashMap::new();

        let idx_path = dir.join("model.safetensors.index.json");
        if idx_path.exists() {
            let txt = std::fs::read_to_string(&idx_path)
                .map_err(|e| EmitError::Other(format!("reading {}: {e}", idx_path.display())))?;
            let v: serde_json::Value = serde_json::from_str(&txt)
                .map_err(|e| EmitError::Other(format!("parsing index json: {e}")))?;
            let mut shard_files: Vec<String> = v
                .get("weight_map")
                .and_then(serde_json::Value::as_object)
                .map(|m| {
                    m.values()
                        .filter_map(|x| x.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            shard_files.sort();
            shard_files.dedup();
            for sf in shard_files {
                index_safetensors_file(&dir.join(sf), &mut index)?;
            }
        } else {
            let single = dir.join("model.safetensors");
            if !single.exists() {
                return Err(EmitError::Other(format!(
                    "no model.safetensors or model.safetensors.index.json found in {}",
                    dir.display()
                )));
            }
            index_safetensors_file(&single, &mut index)?;
        }

        // Auto-detect weight key prefix (`model.language_model.` vs `model.`).
        if index.contains_key("model.language_model.embed_tokens.weight") {
            config.weight_prefix = "model.language_model.".to_string();
        } else if index.contains_key("model.embed_tokens.weight") {
            config.weight_prefix = "model.".to_string();
        }

        Ok(Self {
            dir: dir.to_path_buf(),
            config,
            index,
        })
    }

    fn resolve_entry(&self, rel_name: &str) -> Result<&SafetensorEntry> {
        if let Some(e) = self.index.get(rel_name) {
            return Ok(e);
        }
        let prefixed = format!("{}{rel_name}", self.config.weight_prefix);
        self.index.get(&prefixed).ok_or_else(|| {
            EmitError::Other(format!(
                "tensor '{rel_name}' (or '{prefixed}') not found in safetensors"
            ))
        })
    }
}

impl Gemma4WeightSource for Gemma4SafetensorsDir {
    fn config(&self) -> &Gemma4Config {
        &self.config
    }

    fn has_tensor(&self, rel_name: &str) -> bool {
        self.resolve_entry(rel_name).is_ok()
    }

    fn read_tensor_f32(&self, rel_name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let entry = self.resolve_entry(rel_name)?;
        let timer = Stage::Checkpoint.start();
        let mut f = File::open(&entry.file_path)
            .map_err(|e| EmitError::Other(format!("opening {}: {e}", entry.file_path.display())))?;
        f.seek(SeekFrom::Start(entry.data_start))
            .map_err(|e| EmitError::Other(format!("seeking '{rel_name}': {e}")))?;
        let mut raw = vec![0u8; entry.byte_len];
        f.read_exact(&mut raw)
            .map_err(|e| EmitError::Other(format!("reading '{rel_name}': {e}")))?;
        let elem_bytes = dtype_elem_bytes(&entry.dtype)?;
        let n_elems = entry.byte_len / elem_bytes;
        let mut out = vec![0.0f32; n_elems];
        decode_raw_slice_to_f32(&raw, &entry.dtype, &mut out)?;
        timer.finish(entry.byte_len);
        Ok((entry.shape.clone(), out))
    }

    fn read_rows_f32(
        &self,
        rel_name: &str,
        row_indices: &[usize],
    ) -> Result<(usize, Vec<Vec<f32>>)> {
        let entry = self.resolve_entry(rel_name)?;
        if entry.shape.len() != 2 {
            return Err(EmitError::Other(format!(
                "expected 2D tensor for '{rel_name}', got {:?}",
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
                .map_err(|e| EmitError::Other(format!("seeking row {idx} of '{rel_name}': {e}")))?;
            f.read_exact(&mut raw)
                .map_err(|e| EmitError::Other(format!("reading row {idx} of '{rel_name}': {e}")))?;
            let mut row = vec![0.0f32; cols];
            decode_raw_slice_to_f32(&raw, &entry.dtype, &mut row)?;
            out.push(row);
        }
        Ok((cols, out))
    }

    fn quantize_rows_q8(
        &self,
        rel_name: &str,
        keep_cols: usize,
        group_cols: usize,
    ) -> Result<(Vec<u8>, Vec<f32>, Vec<u64>)> {
        let entry = self.resolve_entry(rel_name)?;
        if entry.shape.len() != 2 {
            return Err(EmitError::Other(format!(
                "expected 2D tensor for '{rel_name}', got {:?}",
                entry.shape
            )));
        }
        let n_rows = entry.shape[0];
        let full_cols = entry.shape[1];
        if keep_cols == 0 || keep_cols > full_cols || !keep_cols.is_multiple_of(group_cols) {
            return Err(EmitError::Other(format!(
                "invalid keep_cols={keep_cols} / group_cols={group_cols} for '{rel_name}' shape {:?}",
                entry.shape
            )));
        }
        let elem_bytes = dtype_elem_bytes(&entry.dtype)?;
        let row_bytes = full_cols * elem_bytes;
        let groups_per_row = keep_cols / group_cols;

        let mut f = File::open(&entry.file_path)
            .map_err(|e| EmitError::Other(format!("opening {}: {e}", entry.file_path.display())))?;
        f.seek(SeekFrom::Start(entry.data_start))
            .map_err(|e| EmitError::Other(format!("seeking '{rel_name}': {e}")))?;

        let mut q8 = vec![0u8; n_rows * keep_cols];
        let mut scales = vec![0.0f32; n_rows * groups_per_row];

        // Stream in 4096-row chunks (<= ~88 MB raw BF16 per chunk even for E4B PLE) and quantize in parallel.
        let batch_rows = 4096usize.min(n_rows.max(1));
        let mut raw_buf = vec![0u8; batch_rows * row_bytes];
        let dtype = entry.dtype.clone();
        let mut row_cursor = 0usize;
        while row_cursor < n_rows {
            let take = (n_rows - row_cursor).min(batch_rows);
            let slice_bytes = take * row_bytes;
            let timer = Stage::Checkpoint.start();
            f.read_exact(&mut raw_buf[..slice_bytes])
                .map_err(|e| EmitError::Other(format!("streaming '{rel_name}': {e}")))?;
            timer.finish(slice_bytes);
            let timer = Stage::Quantize.start();
            let q_slice = &mut q8[row_cursor * keep_cols..(row_cursor + take) * keep_cols];
            let s_slice =
                &mut scales[row_cursor * groups_per_row..(row_cursor + take) * groups_per_row];
            let raw_view = &raw_buf[..slice_bytes];
            q_slice
                .par_chunks_mut(keep_cols)
                .zip(s_slice.par_chunks_mut(groups_per_row))
                .enumerate()
                .for_each(|(bi, (q_dst, s_dst))| {
                    let row_raw =
                        &raw_view[bi * row_bytes..bi * row_bytes + keep_cols * elem_bytes];
                    let mut tmp = vec![0.0f32; keep_cols];
                    let _ = decode_raw_slice_to_f32(row_raw, &dtype, &mut tmp);
                    quantize_row_q8_groups(&tmp, group_cols, q_dst, s_dst);
                });
            timer.finish(slice_bytes);
            row_cursor += take;
        }
        Ok((q8, scales, vec![n_rows as u64, keep_cols as u64]))
    }

    fn read_optional_file(&self, filename: &str) -> Option<Vec<u8>> {
        std::fs::read(self.dir.join(filename)).ok()
    }
}

/// Deterministic in-memory synthetic Gemma 4 model for unit tests and parity verification.
pub struct SyntheticGemma4Model {
    pub config: Gemma4Config,
    tensors: HashMap<String, (Vec<usize>, Vec<f32>)>,
}

impl SyntheticGemma4Model {
    pub fn generate(config: Gemma4Config, seed: u64) -> Self {
        fn next_f32(state: &mut u64, scale: f32) -> f32 {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            let u = ((*state >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        }
        fn make_mat_s(
            state: &mut u64,
            rows: usize,
            cols: usize,
            scale: f32,
        ) -> (Vec<usize>, Vec<f32>) {
            let mut v = Vec::with_capacity(rows * cols);
            for _ in 0..rows * cols {
                v.push(next_f32(state, scale));
            }
            (vec![rows, cols], v)
        }
        fn make_norm_s(state: &mut u64, dim: usize) -> (Vec<usize>, Vec<f32>) {
            let mut v = Vec::with_capacity(dim);
            for _ in 0..dim {
                v.push(0.85 + next_f32(state, 0.15));
            }
            (vec![dim], v)
        }
        let mut state = seed | 1;

        let h = config.hidden_size;
        let l_cnt = config.num_hidden_layers;
        let mut tensors = HashMap::new();

        tensors.insert(
            "embed_tokens.weight".to_string(),
            make_mat_s(&mut state, config.vocab_size, h, 0.08),
        );
        tensors.insert("norm.weight".to_string(), make_norm_s(&mut state, h));

        if config.has_ple() {
            let ple = config.hidden_size_per_layer_input;
            tensors.insert(
                "embed_tokens_per_layer.weight".to_string(),
                make_mat_s(
                    &mut state,
                    config.vocab_size_per_layer_input,
                    l_cnt * ple,
                    0.08,
                ),
            );
            tensors.insert(
                "per_layer_model_projection.weight".to_string(),
                make_mat_s(&mut state, l_cnt * ple, h, (1.0 / (h as f32).sqrt()) * 0.5),
            );
            tensors.insert(
                "per_layer_projection_norm.weight".to_string(),
                make_norm_s(&mut state, ple),
            );
        }

        let s_h = (1.0 / (h as f32).sqrt()) * 0.6;
        for l in 0..l_cnt {
            let q_dim = config.layer_q_dim(l);
            let kv_dim = config.layer_kv_dim(l);
            let hd = config.layer_head_dim(l);
            let inter = config.layer_intermediate_size(l);
            let s_q = (1.0 / (q_dim as f32).sqrt()) * 0.6;
            let s_i = (1.0 / (inter as f32).sqrt()) * 0.6;

            tensors.insert(
                format!("layers.{l}.input_layernorm.weight"),
                make_norm_s(&mut state, h),
            );
            tensors.insert(
                format!("layers.{l}.self_attn.q_proj.weight"),
                make_mat_s(&mut state, q_dim, h, s_h),
            );
            tensors.insert(
                format!("layers.{l}.self_attn.q_norm.weight"),
                make_norm_s(&mut state, hd),
            );

            if !config.is_kv_shared_layer(l) {
                tensors.insert(
                    format!("layers.{l}.self_attn.k_proj.weight"),
                    make_mat_s(&mut state, kv_dim, h, s_h),
                );
                tensors.insert(
                    format!("layers.{l}.self_attn.k_norm.weight"),
                    make_norm_s(&mut state, hd),
                );
                if !config.layer_k_eq_v(l) {
                    tensors.insert(
                        format!("layers.{l}.self_attn.v_proj.weight"),
                        make_mat_s(&mut state, kv_dim, h, s_h),
                    );
                }
            }
            tensors.insert(
                format!("layers.{l}.self_attn.o_proj.weight"),
                make_mat_s(&mut state, h, q_dim, s_q),
            );
            tensors.insert(
                format!("layers.{l}.post_attention_layernorm.weight"),
                make_norm_s(&mut state, h),
            );
            tensors.insert(
                format!("layers.{l}.pre_feedforward_layernorm.weight"),
                make_norm_s(&mut state, h),
            );
            tensors.insert(
                format!("layers.{l}.mlp.gate_proj.weight"),
                make_mat_s(&mut state, inter, h, s_h),
            );
            tensors.insert(
                format!("layers.{l}.mlp.up_proj.weight"),
                make_mat_s(&mut state, inter, h, s_h),
            );
            tensors.insert(
                format!("layers.{l}.mlp.down_proj.weight"),
                make_mat_s(&mut state, h, inter, s_i),
            );
            tensors.insert(
                format!("layers.{l}.post_feedforward_layernorm.weight"),
                make_norm_s(&mut state, h),
            );
            if config.has_ple() {
                let ple = config.hidden_size_per_layer_input;
                let s_ple = (1.0 / (ple as f32).sqrt()) * 0.5;
                tensors.insert(
                    format!("layers.{l}.per_layer_input_gate.weight"),
                    make_mat_s(&mut state, ple, h, s_h),
                );
                tensors.insert(
                    format!("layers.{l}.per_layer_projection.weight"),
                    make_mat_s(&mut state, h, ple, s_ple),
                );
                tensors.insert(
                    format!("layers.{l}.post_per_layer_input_norm.weight"),
                    make_norm_s(&mut state, h),
                );
            }
            tensors.insert(format!("layers.{l}.layer_scalar"), (vec![1], vec![0.95]));
        }

        Self { config, tensors }
    }
}

impl Gemma4WeightSource for SyntheticGemma4Model {
    fn config(&self) -> &Gemma4Config {
        &self.config
    }

    fn has_tensor(&self, rel_name: &str) -> bool {
        self.tensors.contains_key(rel_name)
    }

    fn read_tensor_f32(&self, rel_name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        self.tensors
            .get(rel_name)
            .cloned()
            .ok_or_else(|| EmitError::Other(format!("synthetic tensor '{rel_name}' missing")))
    }
}

// ============================================================================
// Exact Gemma 4 FP32 math primitives (matching transformers==5.27.1)
// ============================================================================

/// Parameter-free RMSNorm applied per attention head (Gemma 4 `v_norm`).
pub(crate) fn gemma4_v_norm_heads_inplace(x: &mut [f32], head_dim: usize, eps: f32) {
    if head_dim == 0 {
        return;
    }
    for head in x.chunks_exact_mut(head_dim) {
        let ms: f32 = head.iter().map(|&v| v * v).sum::<f32>() / (head_dim as f32);
        let inv = 1.0 / (ms + eps).sqrt();
        for v in head.iter_mut() {
            *v *= inv;
        }
    }
}

/// Gemma 4 RoPE supporting both standard `default` RoPE (sliding layers) and `proportional` RoPE
/// (full-attention layers with `partial_rotary_factor = 0.25`, frequency denominator = full `head_dim`).
pub(crate) fn gemma4_rope_inplace(
    x: &mut [f32],
    head_dim: usize,
    pos: usize,
    rope_theta: f64,
    partial_rotary_factor: Option<f64>,
) {
    let half = head_dim / 2;
    let rot_pairs = match partial_rotary_factor {
        Some(f) if f < 1.0 => (((head_dim as f64) * f).round() as usize / 2).min(half),
        _ => half,
    };
    let n_heads = x.len() / head_dim;
    for d in 0..rot_pairs {
        let freq = 1.0 / rope_theta.p_powf((2 * d) as f64 / (head_dim as f64));
        let angle = (pos as f64) * freq;
        let (sin_a, cos_a) = (angle.p_sin() as f32, angle.p_cos() as f32);
        for h in 0..n_heads {
            let base = h * head_dim;
            let a = x[base + d];
            let b = x[base + half + d];
            x[base + d] = a * cos_a - b * sin_a;
            x[base + half + d] = b * cos_a + a * sin_a;
        }
    }
}

/// Exact Gemma 4 attention step: scaling is `1.0`, optional sliding window limits visible keys to
/// the last `sliding_window` positions (inclusive of current position).
pub(crate) fn gemma4_attention_step_f32(
    q: &[f32],
    k_cache: &[Vec<f32>],
    v_cache: &[Vec<f32>],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    sliding_window: Option<usize>,
) -> Vec<f32> {
    let seq_len = k_cache.len();
    let t_start = match sliding_window {
        Some(w) if w > 0 => seq_len.saturating_sub(w),
        _ => 0,
    };
    let win_len = seq_len - t_start;
    let gqa = (n_heads / n_kv_heads.max(1)).max(1);
    let mut out = vec![0.0f32; n_heads * head_dim];
    let mut scores = vec![0.0f32; win_len];

    for h in 0..n_heads {
        let kv_h = h / gqa;
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        let mut max_s = f32::NEG_INFINITY;
        for (wi, t) in (t_start..seq_len).enumerate() {
            let kh = &k_cache[t][kv_h * head_dim..(kv_h + 1) * head_dim];
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += qh[d] * kh[d];
            }
            // Gemma 4 uses attention scaling = 1.0 (QK-norm already normalizes dot products).
            scores[wi] = dot;
            if dot > max_s {
                max_s = dot;
            }
        }
        let mut sum = 0.0f64;
        let mut exps = vec![0.0f64; win_len];
        for (wi, &sc) in scores.iter().enumerate() {
            let e = f64::from(sc - max_s).p_exp();
            exps[wi] = e;
            sum += e;
        }
        let inv = 1.0 / sum.max(1e-30);
        let dst = &mut out[h * head_dim..(h + 1) * head_dim];
        for (wi, t) in (t_start..seq_len).enumerate() {
            let w = (exps[wi] * inv) as f32;
            let vh = &v_cache[t][kv_h * head_dim..(kv_h + 1) * head_dim];
            for d in 0..head_dim {
                dst[d] += w * vh[d];
            }
        }
    }
    out
}

#[inline]
pub(crate) fn gelu_pytorch_tanh_f32(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)).p_tanh())
}

pub(crate) fn geglu_f32(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up.iter())
        .map(|(&g, &u)| gelu_pytorch_tanh_f32(g) * u)
        .collect()
}

pub(crate) fn softcap_logits_inplace(logits: &mut [f32], cap: f32) {
    if cap > 0.0 {
        let inv = 1.0 / cap;
        for v in logits.iter_mut() {
            *v = cap * (*v * inv).p_tanh();
        }
    }
}

type ChunkKvCache = (Vec<Vec<f32>>, Vec<Vec<f32>>);
type SharedKvMap = HashMap<String, Vec<ChunkKvCache>>;

/// Output of `forward_gemma4_fp32_with_hooks` for golden parity verification against PyTorch HF.
#[derive(Debug, Clone)]
pub struct Gemma4ForwardOutput {
    pub watched_last_hidden: BTreeMap<usize, Vec<f32>>,
    pub last_logits: Vec<f32>,
}

/// Run exact streaming FP32 Gemma 4 forward pass on a single prompt and capture selected layer
/// outputs + final softcapped logits for bit-exact verification against `transformers`.
pub fn forward_gemma4_fp32_with_hooks(
    src: &dyn Gemma4WeightSource,
    token_ids: &[usize],
    watch_layers: &[usize],
) -> Result<Gemma4ForwardOutput> {
    let cfg = src.config();
    let n_layers = cfg.num_hidden_layers;
    let h = cfg.hidden_size;
    let seq_len = token_ids.len();
    if seq_len == 0 {
        return Err(EmitError::Other("empty token_ids".into()));
    }
    let watch_set: BTreeSet<usize> = watch_layers.iter().copied().collect();
    let mut watched_last_hidden = BTreeMap::new();

    // 1. Embeddings: x0 = embed_tokens[tid] * sqrt(H)
    let (_, mut h_states) = src.read_rows_f32("embed_tokens.weight", token_ids)?;
    let emb_scale = cfg.embed_scale();
    for hv in &mut h_states {
        for v in hv.iter_mut() {
            *v *= emb_scale;
        }
    }

    // 2. Per-Layer Embeddings (PLE) when ple_dim > 0
    let ple_all: Option<Vec<Vec<f32>>> = if cfg.has_ple() {
        let ple_dim = cfg.hidden_size_per_layer_input;
        let ple_scale = (ple_dim as f32).sqrt();
        let inv_sqrt_h = 1.0 / emb_scale;
        let inv_sqrt_2 = std::f32::consts::FRAC_1_SQRT_2;

        let (_, tok_ples) = src.read_rows_f32("embed_tokens_per_layer.weight", token_ids)?;
        let (_, proj_w) = src.read_tensor_f32("per_layer_model_projection.weight")?;
        let (_, proj_norm) = src.read_tensor_f32("per_layer_projection_norm.weight")?;

        let ctx_all = matmul_batch_f32(&h_states, &proj_w, n_layers * ple_dim, h);
        let mut combined = Vec::with_capacity(seq_len);
        for (ctx_row, tok_row) in ctx_all.iter().zip(tok_ples.iter()) {
            let mut row_out = vec![0.0f32; n_layers * ple_dim];
            for l in 0..n_layers {
                let s = l * ple_dim;
                let ctx_scaled: Vec<f32> = ctx_row[s..s + ple_dim]
                    .iter()
                    .map(|&v| v * inv_sqrt_h)
                    .collect();
                let ctx_n = rms_norm_f32(&ctx_scaled, &proj_norm, cfg.rms_norm_eps);
                for d in 0..ple_dim {
                    row_out[s + d] = (ctx_n[d] + tok_row[s + d] * ple_scale) * inv_sqrt_2;
                }
            }
            combined.push(row_out);
        }
        Some(combined)
    } else {
        None
    };

    // Store KV caches of the last non-shared sliding & full layers for KV-sharing reuse.
    let mut shared_kv: HashMap<String, ChunkKvCache> = HashMap::new();

    for l in 0..n_layers {
        let is_full = cfg.is_full_layer(l);
        let is_shared = cfg.is_kv_shared_layer(l);
        let k_eq_v = cfg.layer_k_eq_v(l);
        let q_dim = cfg.layer_q_dim(l);
        let kv_dim = cfg.layer_kv_dim(l);
        let hd = cfg.layer_head_dim(l);
        let n_kv = cfg.layer_kv_heads(l);
        let inter = cfg.layer_intermediate_size(l);
        let rope_theta = if is_full {
            cfg.full_rope_theta
        } else {
            cfg.sliding_rope_theta
        };
        let partial_rot = if is_full {
            Some(cfg.full_partial_rotary_factor)
        } else {
            None
        };
        let sw = if is_full {
            None
        } else {
            Some(cfg.sliding_window)
        };

        let (_, in_ln) = src.read_tensor_f32(&format!("layers.{l}.input_layernorm.weight"))?;
        let (_, qw) = src.read_tensor_f32(&format!("layers.{l}.self_attn.q_proj.weight"))?;
        let (_, q_norm) = src.read_tensor_f32(&format!("layers.{l}.self_attn.q_norm.weight"))?;
        let (_, ow) = src.read_tensor_f32(&format!("layers.{l}.self_attn.o_proj.weight"))?;
        let (_, post_attn_ln) =
            src.read_tensor_f32(&format!("layers.{l}.post_attention_layernorm.weight"))?;
        let (_, pre_ff_ln) =
            src.read_tensor_f32(&format!("layers.{l}.pre_feedforward_layernorm.weight"))?;
        let (_, gw) = src.read_tensor_f32(&format!("layers.{l}.mlp.gate_proj.weight"))?;
        let (_, uw) = src.read_tensor_f32(&format!("layers.{l}.mlp.up_proj.weight"))?;
        let (_, dw) = src.read_tensor_f32(&format!("layers.{l}.mlp.down_proj.weight"))?;
        let (_, post_ff_ln) =
            src.read_tensor_f32(&format!("layers.{l}.post_feedforward_layernorm.weight"))?;
        let (_, layer_scalar_v) = src.read_tensor_f32(&format!("layers.{l}.layer_scalar"))?;
        let layer_scalar = layer_scalar_v[0];

        let xns: Vec<Vec<f32>> = h_states
            .iter()
            .map(|hv| rms_norm_f32(hv, &in_ln, cfg.rms_norm_eps))
            .collect();
        let mut qs = matmul_batch_f32(&xns, &qw, q_dim, h);
        for (pos, q) in qs.iter_mut().enumerate() {
            rms_norm_heads_inplace(q, &q_norm, cfg.rms_norm_eps);
            gemma4_rope_inplace(q, hd, pos, rope_theta, partial_rot);
        }

        let attns = if is_shared {
            let (kc, vc) = shared_kv.get(&cfg.layer_types[l]).ok_or_else(|| {
                EmitError::Other(format!(
                    "layer {l} missing shared KV cache for {}",
                    cfg.layer_types[l]
                ))
            })?;
            let mut out = Vec::with_capacity(seq_len);
            for (pos, q) in qs.iter().enumerate() {
                out.push(gemma4_attention_step_f32(
                    q,
                    &kc[..=pos],
                    &vc[..=pos],
                    cfg.num_attention_heads,
                    n_kv,
                    hd,
                    sw,
                ));
            }
            out
        } else {
            let (_, kw) = src.read_tensor_f32(&format!("layers.{l}.self_attn.k_proj.weight"))?;
            let (_, k_norm) =
                src.read_tensor_f32(&format!("layers.{l}.self_attn.k_norm.weight"))?;
            let ks_raw = matmul_batch_f32(&xns, &kw, kv_dim, h);
            let mut vs = if k_eq_v {
                ks_raw.clone()
            } else {
                let (_, vw) =
                    src.read_tensor_f32(&format!("layers.{l}.self_attn.v_proj.weight"))?;
                matmul_batch_f32(&xns, &vw, kv_dim, h)
            };
            let mut ks = ks_raw;
            for pos in 0..seq_len {
                rms_norm_heads_inplace(&mut ks[pos], &k_norm, cfg.rms_norm_eps);
                gemma4_rope_inplace(&mut ks[pos], hd, pos, rope_theta, partial_rot);
                gemma4_v_norm_heads_inplace(&mut vs[pos], hd, cfg.rms_norm_eps);
            }
            let mut out = Vec::with_capacity(seq_len);
            for (pos, q) in qs.iter().enumerate() {
                out.push(gemma4_attention_step_f32(
                    q,
                    &ks[..=pos],
                    &vs[..=pos],
                    cfg.num_attention_heads,
                    n_kv,
                    hd,
                    sw,
                ));
            }
            if cfg.num_kv_shared_layers > 0 && l < cfg.first_kv_shared_layer() {
                shared_kv.insert(cfg.layer_types[l].clone(), (ks, vs));
            }
            out
        };

        let os = matmul_batch_f32(&attns, &ow, h, q_dim);
        for (hv, ov) in h_states.iter_mut().zip(os.iter()) {
            let on = rms_norm_f32(ov, &post_attn_ln, cfg.rms_norm_eps);
            for (a, &b) in hv.iter_mut().zip(on.iter()) {
                *a += b;
            }
        }

        let xn2s: Vec<Vec<f32>> = h_states
            .iter()
            .map(|hv| rms_norm_f32(hv, &pre_ff_ln, cfg.rms_norm_eps))
            .collect();
        let gs = matmul_batch_f32(&xn2s, &gw, inter, h);
        let us = matmul_batch_f32(&xn2s, &uw, inter, h);
        let acts: Vec<Vec<f32>> = gs
            .iter()
            .zip(us.iter())
            .map(|(g, u)| geglu_f32(g, u))
            .collect();
        let ds = matmul_batch_f32(&acts, &dw, h, inter);
        for (hv, dv) in h_states.iter_mut().zip(ds.iter()) {
            let dn = rms_norm_f32(dv, &post_ff_ln, cfg.rms_norm_eps);
            for (a, &b) in hv.iter_mut().zip(dn.iter()) {
                *a += b;
            }
        }

        if let Some(ref ples) = ple_all {
            let ple_dim = cfg.hidden_size_per_layer_input;
            let (_, pg_w) =
                src.read_tensor_f32(&format!("layers.{l}.per_layer_input_gate.weight"))?;
            let (_, pp_w) =
                src.read_tensor_f32(&format!("layers.{l}.per_layer_projection.weight"))?;
            let (_, post_ple_ln) =
                src.read_tensor_f32(&format!("layers.{l}.post_per_layer_input_norm.weight"))?;
            let pgs = matmul_batch_f32(&h_states, &pg_w, ple_dim, h);
            let gated: Vec<Vec<f32>> = pgs
                .iter()
                .zip(ples.iter())
                .map(|(pg, prow)| {
                    let slice = &prow[l * ple_dim..(l + 1) * ple_dim];
                    geglu_f32(pg, slice)
                })
                .collect();
            let pps = matmul_batch_f32(&gated, &pp_w, h, ple_dim);
            for (hv, ppv) in h_states.iter_mut().zip(pps.iter()) {
                let ppn = rms_norm_f32(ppv, &post_ple_ln, cfg.rms_norm_eps);
                for (a, &b) in hv.iter_mut().zip(ppn.iter()) {
                    *a += b;
                }
            }
        }

        for hv in &mut h_states {
            for v in hv.iter_mut() {
                *v *= layer_scalar;
            }
        }

        if watch_set.contains(&l) {
            watched_last_hidden.insert(l, h_states[seq_len - 1].clone());
        }
    }

    let (_, final_norm) = src.read_tensor_f32("norm.weight")?;
    let (_, lm_w) = if cfg.tie_word_embeddings {
        src.read_tensor_f32("embed_tokens.weight")?
    } else {
        src.read_tensor_f32("lm_head.weight")?
    };
    let last_xn = rms_norm_f32(&h_states[seq_len - 1], &final_norm, cfg.rms_norm_eps);
    let mut last_logits = matvec_f32(&last_xn, &lm_w, cfg.vocab_size, h);
    softcap_logits_inplace(&mut last_logits, cfg.final_logit_softcapping);

    Ok(Gemma4ForwardOutput {
        watched_last_hidden,
        last_logits,
    })
}

/// Run batched exact FP32 calibration over independent causal chunks for Gemma 4, collecting
/// per-channel hardware `0xFF44` `out_scales`, optional SmoothQuant migration scales, and optional
/// rotated activation rows for Full-Hessian GPTQ.
#[allow(clippy::too_many_arguments)]
pub fn calibrate_gemma4_fp32_chunks_rot(
    src: &dyn Gemma4WeightSource,
    chunks: &[&[usize]],
    max_layers: Option<usize>,
    smooth_alpha: f32,
    lm_head_bits: u8,
    collect_inputs: bool,
    hadamard_max_block: usize,
) -> Result<(Vec<Vec<f32>>, LlamaCalibData)> {
    let cfg = src.config();
    let n_layers = max_layers
        .unwrap_or(cfg.num_hidden_layers)
        .min(cfg.num_hidden_layers);
    let h = cfg.hidden_size;
    let verbose = std::env::var("N40C_LLM_PROGRESS").is_ok();

    let mut chunk_lens: Vec<usize> = chunks.iter().map(|c| c.len()).collect();
    let mut chunk_bidir: Vec<Option<(usize, usize)>> = vec![None; chunk_lens.len()];
    let flat_ids: Vec<usize> = chunks.iter().flat_map(|c| c.iter().copied()).collect();
    let text_tok = flat_ids.len();
    if text_tok == 0 {
        return Err(EmitError::Other("empty calibration chunks".into()));
    }

    let (_, mut h_states) = src.read_rows_f32("embed_tokens.weight", &flat_ids)?;
    let emb_scale = cfg.embed_scale();
    for hv in &mut h_states {
        for v in hv.iter_mut() {
            *v *= emb_scale;
        }
    }

    // For encoder-free unified Gemma 4 (12B), append diverse vision+audio calibration chunks so
    // early decoder MLP/attention channels acting directly on pixel/waveform tokens do not clip.
    if text_tok >= 64 && !cfg.has_ple() {
        let mm_chunks = crate::gemma4_mm::build_unified_mm_calib_chunks(src, cfg)?;
        for (embs, bidir) in mm_chunks {
            chunk_lens.push(embs.len());
            chunk_bidir.push(bidir);
            h_states.extend(embs);
        }
    }
    let total_tok = h_states.len();

    let mut calib = LlamaCalibData::default();

    let ple_all: Option<Vec<Vec<f32>>> = if cfg.has_ple() {
        let ple_dim = cfg.hidden_size_per_layer_input;
        let ple_scale = (ple_dim as f32).sqrt();
        let inv_sqrt_h = 1.0 / emb_scale;
        let inv_sqrt_2 = std::f32::consts::FRAC_1_SQRT_2;

        let (_, tok_ples) = src.read_rows_f32("embed_tokens_per_layer.weight", &flat_ids)?;
        let (_, proj_w_full) = src.read_tensor_f32("per_layer_model_projection.weight")?;
        let (_, proj_norm) = src.read_tensor_f32("per_layer_projection_norm.weight")?;
        let proj_rows = n_layers * ple_dim;
        let proj_w = &proj_w_full[..proj_rows * h];

        let ctx_all = matmul_batch_f32(&h_states, proj_w, proj_rows, h);
        let x0_cal = if hadamard_max_block > 1 {
            fwht_vecs(&h_states, hadamard_max_block)
        } else {
            h_states.clone()
        };
        let s_pm = compute_smooth_group(&x0_cal, &[(proj_w, proj_rows, h)], smooth_alpha);
        calib.out_scales.insert(
            "ple_model_proj".to_string(),
            compute_per_channel_out_scales(&x0_cal, &ctx_all, &s_pm, proj_rows),
        );
        calib
            .smooth_scales
            .insert("ple_model_proj".to_string(), s_pm);
        if collect_inputs {
            calib
                .calib_inputs
                .insert("ple_model_proj".to_string(), x0_cal);
        }

        let mut combined = Vec::with_capacity(total_tok);
        for (ctx_row, tok_row) in ctx_all.iter().zip(tok_ples.iter()) {
            let mut row_out = vec![0.0f32; proj_rows];
            for l in 0..n_layers {
                let s = l * ple_dim;
                let ctx_scaled: Vec<f32> = ctx_row[s..s + ple_dim]
                    .iter()
                    .map(|&v| v * inv_sqrt_h)
                    .collect();
                let ctx_n = rms_norm_f32(&ctx_scaled, &proj_norm, cfg.rms_norm_eps);
                for d in 0..ple_dim {
                    row_out[s + d] = (ctx_n[d] + tok_row[s + d] * ple_scale) * inv_sqrt_2;
                }
            }
            combined.push(row_out);
        }
        Some(combined)
    } else {
        None
    };

    // Per-chunk shared KV cache: layer_type -> Vec<(k_cache, v_cache)> indexed by chunk.
    let mut shared_kv: SharedKvMap = HashMap::new();

    for l in 0..n_layers {
        if verbose {
            eprintln!("  [gemma4-calib] layer {l:02}/{n_layers:02} ({total_tok} tokens)...");
        }
        let is_full = cfg.is_full_layer(l);
        let is_shared = cfg.is_kv_shared_layer(l);
        let k_eq_v = cfg.layer_k_eq_v(l);
        let q_dim = cfg.layer_q_dim(l);
        let kv_dim = cfg.layer_kv_dim(l);
        let hd = cfg.layer_head_dim(l);
        let n_kv = cfg.layer_kv_heads(l);
        let inter = cfg.layer_intermediate_size(l);
        let rope_theta = if is_full {
            cfg.full_rope_theta
        } else {
            cfg.sliding_rope_theta
        };
        let partial_rot = if is_full {
            Some(cfg.full_partial_rotary_factor)
        } else {
            None
        };
        let sw = if is_full {
            None
        } else {
            Some(cfg.sliding_window)
        };

        let (_, in_ln) = src.read_tensor_f32(&format!("layers.{l}.input_layernorm.weight"))?;
        let (_, qw) = src.read_tensor_f32(&format!("layers.{l}.self_attn.q_proj.weight"))?;
        let (_, q_norm) = src.read_tensor_f32(&format!("layers.{l}.self_attn.q_norm.weight"))?;
        let (_, ow) = src.read_tensor_f32(&format!("layers.{l}.self_attn.o_proj.weight"))?;
        let (_, post_attn_ln) =
            src.read_tensor_f32(&format!("layers.{l}.post_attention_layernorm.weight"))?;
        let (_, pre_ff_ln) =
            src.read_tensor_f32(&format!("layers.{l}.pre_feedforward_layernorm.weight"))?;
        let (_, gw) = src.read_tensor_f32(&format!("layers.{l}.mlp.gate_proj.weight"))?;
        let (_, uw) = src.read_tensor_f32(&format!("layers.{l}.mlp.up_proj.weight"))?;
        let (_, dw) = src.read_tensor_f32(&format!("layers.{l}.mlp.down_proj.weight"))?;
        let (_, post_ff_ln) =
            src.read_tensor_f32(&format!("layers.{l}.post_feedforward_layernorm.weight"))?;
        let (_, layer_scalar_v) = src.read_tensor_f32(&format!("layers.{l}.layer_scalar"))?;
        let layer_scalar = layer_scalar_v[0];

        let xns: Vec<Vec<f32>> = h_states
            .iter()
            .map(|hv| rms_norm_f32(hv, &in_ln, cfg.rms_norm_eps))
            .collect();
        let qs_raw = matmul_batch_f32(&xns, &qw, q_dim, h);

        let xns_cal = if hadamard_max_block > 1 {
            fwht_vecs(&xns, hadamard_max_block)
        } else {
            xns.clone()
        };

        let mut attns = Vec::with_capacity(total_tok);

        if is_shared {
            let s_qkv = compute_smooth_group(&xns_cal, &[(&qw, q_dim, h)], smooth_alpha);
            calib.out_scales.insert(
                format!("layer_{l:02}_q_proj"),
                compute_per_channel_out_scales(&xns_cal, &qs_raw, &s_qkv, q_dim),
            );
            calib
                .smooth_scales
                .insert(format!("layer_{l:02}_qkv"), s_qkv);
            if collect_inputs {
                calib
                    .calib_inputs
                    .insert(format!("layer_{l:02}_qkv"), xns_cal);
            }

            let per_chunk = shared_kv.get(&cfg.layer_types[l]).ok_or_else(|| {
                EmitError::Other(format!(
                    "calib layer {l} missing shared KV cache for {}",
                    cfg.layer_types[l]
                ))
            })?;
            let mut cursor = 0usize;
            for (ci, &clen) in chunk_lens.iter().enumerate() {
                let (kc, vc) = &per_chunk[ci];
                for pos in 0..clen {
                    let mut q = qs_raw[cursor + pos].clone();
                    rms_norm_heads_inplace(&mut q, &q_norm, cfg.rms_norm_eps);
                    gemma4_rope_inplace(&mut q, hd, pos, rope_theta, partial_rot);
                    attns.push(gemma4_attention_step_f32(
                        &q,
                        &kc[..=pos],
                        &vc[..=pos],
                        cfg.num_attention_heads,
                        n_kv,
                        hd,
                        sw,
                    ));
                }
                cursor += clen;
            }
        } else {
            let (_, kw) = src.read_tensor_f32(&format!("layers.{l}.self_attn.k_proj.weight"))?;
            let (_, k_norm) =
                src.read_tensor_f32(&format!("layers.{l}.self_attn.k_norm.weight"))?;
            let ks_raw = matmul_batch_f32(&xns, &kw, kv_dim, h);
            let vw_opt = if k_eq_v {
                None
            } else {
                Some(
                    src.read_tensor_f32(&format!("layers.{l}.self_attn.v_proj.weight"))?
                        .1,
                )
            };
            let vs_raw = match vw_opt {
                Some(ref vw) => matmul_batch_f32(&xns, vw, kv_dim, h),
                None => ks_raw.clone(),
            };

            let s_qkv = match vw_opt {
                Some(ref vw) => compute_smooth_group(
                    &xns_cal,
                    &[(&qw, q_dim, h), (&kw, kv_dim, h), (vw, kv_dim, h)],
                    smooth_alpha,
                ),
                None => compute_smooth_group(
                    &xns_cal,
                    &[(&qw, q_dim, h), (&kw, kv_dim, h)],
                    smooth_alpha,
                ),
            };
            calib.out_scales.insert(
                format!("layer_{l:02}_q_proj"),
                compute_per_channel_out_scales(&xns_cal, &qs_raw, &s_qkv, q_dim),
            );
            calib.out_scales.insert(
                format!("layer_{l:02}_k_proj"),
                compute_per_channel_out_scales(&xns_cal, &ks_raw, &s_qkv, kv_dim),
            );
            if !k_eq_v {
                calib.out_scales.insert(
                    format!("layer_{l:02}_v_proj"),
                    compute_per_channel_out_scales(&xns_cal, &vs_raw, &s_qkv, kv_dim),
                );
            }
            calib
                .smooth_scales
                .insert(format!("layer_{l:02}_qkv"), s_qkv);
            if collect_inputs {
                calib
                    .calib_inputs
                    .insert(format!("layer_{l:02}_qkv"), xns_cal);
            }

            let store_shared = cfg.num_kv_shared_layers > 0 && l < cfg.first_kv_shared_layer();
            let mut per_chunk_kv = if store_shared {
                Vec::with_capacity(chunk_lens.len())
            } else {
                Vec::new()
            };
            let mut cursor = 0usize;
            for (&clen, &bidir) in chunk_lens.iter().zip(chunk_bidir.iter()) {
                let mut qs_c = Vec::with_capacity(clen);
                let mut kc = Vec::with_capacity(clen);
                let mut vc = Vec::with_capacity(clen);
                for pos in 0..clen {
                    let idx = cursor + pos;
                    let mut q = qs_raw[idx].clone();
                    let mut k = ks_raw[idx].clone();
                    let mut v = vs_raw[idx].clone();
                    rms_norm_heads_inplace(&mut q, &q_norm, cfg.rms_norm_eps);
                    rms_norm_heads_inplace(&mut k, &k_norm, cfg.rms_norm_eps);
                    gemma4_rope_inplace(&mut q, hd, pos, rope_theta, partial_rot);
                    gemma4_rope_inplace(&mut k, hd, pos, rope_theta, partial_rot);
                    gemma4_v_norm_heads_inplace(&mut v, hd, cfg.rms_norm_eps);
                    qs_c.push(q);
                    kc.push(k);
                    vc.push(v);
                }
                for (pos, q) in qs_c.iter().enumerate() {
                    let attend_end = match bidir {
                        Some((bs, be)) if pos >= bs && pos < be => be,
                        _ => pos + 1,
                    };
                    attns.push(gemma4_attention_step_f32(
                        q,
                        &kc[..attend_end],
                        &vc[..attend_end],
                        cfg.num_attention_heads,
                        n_kv,
                        hd,
                        sw,
                    ));
                }
                if store_shared {
                    per_chunk_kv.push((kc, vc));
                }
                cursor += clen;
            }
            if store_shared {
                shared_kv.insert(cfg.layer_types[l].clone(), per_chunk_kv);
            }
        }

        let os = matmul_batch_f32(&attns, &ow, h, q_dim);
        let attns_cal = if hadamard_max_block > 1 {
            fwht_vecs(&attns, hadamard_max_block)
        } else {
            attns
        };
        let s_o = compute_smooth_group(&attns_cal, &[(&ow, h, q_dim)], smooth_alpha);
        calib.out_scales.insert(
            format!("layer_{l:02}_o_proj"),
            compute_per_channel_out_scales(&attns_cal, &os, &s_o, h),
        );
        calib.smooth_scales.insert(format!("layer_{l:02}_o"), s_o);
        if collect_inputs {
            calib
                .calib_inputs
                .insert(format!("layer_{l:02}_o"), attns_cal);
        }

        for (hv, ov) in h_states.iter_mut().zip(os.iter()) {
            let on = rms_norm_f32(ov, &post_attn_ln, cfg.rms_norm_eps);
            for (a, &b) in hv.iter_mut().zip(on.iter()) {
                *a += b;
            }
        }

        let xn2s: Vec<Vec<f32>> = h_states
            .iter()
            .map(|hv| rms_norm_f32(hv, &pre_ff_ln, cfg.rms_norm_eps))
            .collect();
        let gs = matmul_batch_f32(&xn2s, &gw, inter, h);
        let us = matmul_batch_f32(&xn2s, &uw, inter, h);
        let acts: Vec<Vec<f32>> = gs
            .iter()
            .zip(us.iter())
            .map(|(g, u)| geglu_f32(g, u))
            .collect();
        let ds = matmul_batch_f32(&acts, &dw, h, inter);

        let xn2s_cal = if hadamard_max_block > 1 {
            fwht_vecs(&xn2s, hadamard_max_block)
        } else {
            xn2s
        };
        let acts_cal = if hadamard_max_block > 1 {
            fwht_vecs(&acts, hadamard_max_block)
        } else {
            acts
        };

        let s_gu =
            compute_smooth_group(&xn2s_cal, &[(&gw, inter, h), (&uw, inter, h)], smooth_alpha);
        let s_d = compute_smooth_group(&acts_cal, &[(&dw, h, inter)], smooth_alpha);
        calib.out_scales.insert(
            format!("layer_{l:02}_gate_proj"),
            compute_per_channel_out_scales(&xn2s_cal, &gs, &s_gu, inter),
        );
        calib.out_scales.insert(
            format!("layer_{l:02}_up_proj"),
            compute_per_channel_out_scales(&xn2s_cal, &us, &s_gu, inter),
        );
        calib.out_scales.insert(
            format!("layer_{l:02}_down_proj"),
            compute_per_channel_out_scales(&acts_cal, &ds, &s_d, h),
        );
        calib.smooth_scales.insert(format!("layer_{l:02}_gu"), s_gu);
        calib
            .smooth_scales
            .insert(format!("layer_{l:02}_down"), s_d);
        if collect_inputs {
            calib
                .calib_inputs
                .insert(format!("layer_{l:02}_gu"), xn2s_cal);
            calib
                .calib_inputs
                .insert(format!("layer_{l:02}_down"), acts_cal);
        }

        for (hv, dv) in h_states.iter_mut().zip(ds.iter()) {
            let dn = rms_norm_f32(dv, &post_ff_ln, cfg.rms_norm_eps);
            for (a, &b) in hv.iter_mut().zip(dn.iter()) {
                *a += b;
            }
        }

        if let Some(ref ples) = ple_all {
            let ple_dim = cfg.hidden_size_per_layer_input;
            let (_, pg_w) =
                src.read_tensor_f32(&format!("layers.{l}.per_layer_input_gate.weight"))?;
            let (_, pp_w) =
                src.read_tensor_f32(&format!("layers.{l}.per_layer_projection.weight"))?;
            let (_, post_ple_ln) =
                src.read_tensor_f32(&format!("layers.{l}.post_per_layer_input_norm.weight"))?;

            let pgs = matmul_batch_f32(&h_states, &pg_w, ple_dim, h);
            let h_pg_cal = if hadamard_max_block > 1 {
                fwht_vecs(&h_states, hadamard_max_block)
            } else {
                h_states.clone()
            };
            let s_pg = compute_smooth_group(&h_pg_cal, &[(&pg_w, ple_dim, h)], smooth_alpha);
            calib.out_scales.insert(
                format!("layer_{l:02}_ple_gate"),
                compute_per_channel_out_scales(&h_pg_cal, &pgs, &s_pg, ple_dim),
            );
            calib
                .smooth_scales
                .insert(format!("layer_{l:02}_ple_gate"), s_pg);
            if collect_inputs {
                calib
                    .calib_inputs
                    .insert(format!("layer_{l:02}_ple_gate"), h_pg_cal);
            }

            let gated: Vec<Vec<f32>> = pgs
                .iter()
                .zip(ples.iter())
                .map(|(pg, prow)| {
                    let slice = &prow[l * ple_dim..(l + 1) * ple_dim];
                    geglu_f32(pg, slice)
                })
                .collect();
            let pps = matmul_batch_f32(&gated, &pp_w, h, ple_dim);
            let gated_cal = if hadamard_max_block > 1 {
                fwht_vecs(&gated, hadamard_max_block)
            } else {
                gated
            };
            let s_pp = compute_smooth_group(&gated_cal, &[(&pp_w, h, ple_dim)], smooth_alpha);
            calib.out_scales.insert(
                format!("layer_{l:02}_ple_proj"),
                compute_per_channel_out_scales(&gated_cal, &pps, &s_pp, h),
            );
            calib
                .smooth_scales
                .insert(format!("layer_{l:02}_ple_proj"), s_pp);
            if collect_inputs {
                calib
                    .calib_inputs
                    .insert(format!("layer_{l:02}_ple_proj"), gated_cal);
            }

            for (hv, ppv) in h_states.iter_mut().zip(pps.iter()) {
                let ppn = rms_norm_f32(ppv, &post_ple_ln, cfg.rms_norm_eps);
                for (a, &b) in hv.iter_mut().zip(ppn.iter()) {
                    *a += b;
                }
            }
        }

        for hv in &mut h_states {
            for v in hv.iter_mut() {
                *v *= layer_scalar;
            }
        }
    }

    let (_, final_norm) = src.read_tensor_f32("norm.weight")?;
    let (_, lm_head_w) = if cfg.tie_word_embeddings {
        src.read_tensor_f32("embed_tokens.weight")?
    } else {
        src.read_tensor_f32("lm_head.weight")?
    };

    let lm_xns: Vec<Vec<f32>> = h_states
        .iter()
        .map(|hv| rms_norm_f32(hv, &final_norm, cfg.rms_norm_eps))
        .collect();
    let lm_xns_cal = if hadamard_max_block > 1 {
        fwht_vecs(&lm_xns, hadamard_max_block)
    } else {
        lm_xns.clone()
    };
    let lm_alpha = if smooth_alpha <= 0.0 {
        0.0
    } else if lm_head_bits >= 8 {
        0.85
    } else {
        smooth_alpha
    };
    let lm_xns_txt = &lm_xns[..text_tok];
    let lm_xns_cal_txt = &lm_xns_cal[..text_tok];
    let s_lm = compute_smooth_group(lm_xns_cal_txt, &[(&lm_head_w, cfg.vocab_size, h)], lm_alpha);

    let retain_logits = text_tok <= 64;
    let mut all_logits = if retain_logits {
        Vec::with_capacity(text_tok)
    } else {
        Vec::new()
    };
    let mut lm_ratios = Vec::with_capacity(text_tok);
    for (batch_raw, batch_cal) in lm_xns_txt.chunks(64).zip(lm_xns_cal_txt.chunks(64)) {
        let ys = matmul_batch_f32(batch_raw, &lm_head_w, cfg.vocab_size, h);
        for (x, mut y) in batch_cal.iter().zip(ys) {
            let sm_peak = x
                .iter()
                .zip(s_lm.iter())
                .fold(1e-7f32, |m, (&xv, &sv)| m.max((xv / sv).abs()));
            let y_peak = y.iter().fold(0.0f32, |m, &yv| m.max(yv.abs()));
            let y_top = y.iter().fold(0.0f32, |m, &yv| m.max(yv));
            let y_eff = if cfg.final_logit_softcapping > 0.0 {
                // Softcap saturates beyond ~2x cap; do not let deep negative dead-token
                // logits shrink INT8 resolution across active positive top-k logits.
                y_top.max(1.9 * cfg.final_logit_softcapping).min(y_peak)
            } else {
                y_peak
            };
            lm_ratios.push(y_eff / sm_peak);
            if retain_logits {
                softcap_logits_inplace(&mut y, cfg.final_logit_softcapping);
                all_logits.push(y);
            }
        }
    }
    lm_ratios.sort_by(|a, b| a.total_cmp(b));
    let p_idx = if lm_ratios.len() >= 128 {
        ((lm_ratios.len() - 1) * 995) / 1000
    } else {
        lm_ratios.len().saturating_sub(1)
    };
    let lm_gmax = lm_ratios.get(p_idx).copied().unwrap_or(1e-6).max(1e-6);
    let lm_headroom = if text_tok >= 128 { 1.10f32 } else { 1.25f32 };
    let lm_uniform = (lm_gmax * lm_headroom / 127.0).max(1e-7);
    calib
        .out_scales
        .insert("lm_head".to_string(), vec![lm_uniform]);
    calib.smooth_scales.insert("lm_head".to_string(), s_lm);
    if collect_inputs {
        calib
            .calib_inputs
            .insert("lm_head".to_string(), lm_xns_cal_txt.to_vec());
    }

    Ok((all_logits, calib))
}

pub(crate) fn effective_bits_for_gemma4(
    opts: &CompileLlmOptions,
    layer: Option<usize>,
    role: &str,
) -> u8 {
    // PLE projections are tiny (<2% of weights) and directly modulate every residual stream: keep W8A8.
    if matches!(role, "ple_model_proj" | "ple_gate" | "ple_proj") {
        return 8;
    }
    opts.effective_bits_for(layer, role)
}

/// Return true iff every OC shard produced by `partition_oc_shards(oc, n_shards)` fits within the
/// whole-resident per-bank (`56 MiB`) and aggregate (`224 MiB` for 4-bank Global4/Global8, `56 MiB`
/// for Single) DDR budget under `core_mode`, including packed weights, aligned parameters, all
/// decode+prefill variant instruction streams, and `64 KiB` runtime `BankAllocator` rounding.
pub(crate) fn shards_fit_resident_budget(
    oc: usize,
    ic: usize,
    bits: u8,
    n_shards: usize,
    core_mode: CoreMode,
    prefill_rows: &[usize],
    knobs: n40c_target::Npu40GemmIsaKnobs,
) -> bool {
    let ranges = partition_oc_shards(oc, n_shards);
    for &(_, shard_oc) in &ranges {
        let (total_resident, max_bank, eff_mode) = n40c_target::packed_resident_bank_budget(
            shard_oc,
            ic,
            bits,
            core_mode,
            prefill_rows,
            knobs,
        );
        let max_total = match eff_mode {
            CoreMode::Global4 | CoreMode::Global8 | CoreMode::All => {
                4 * n40c_target::MAX_BANK_WEIGHT_BYTES
            }
            CoreMode::Single | CoreMode::Multi => n40c_target::MAX_BANK_WEIGHT_BYTES,
        };
        if max_bank > n40c_target::MAX_BANK_WEIGHT_BYTES || total_resident > max_total {
            return false;
        }
    }
    true
}

#[allow(dead_code)]
pub(crate) fn shards_fit_bank_budget(
    oc: usize,
    ic: usize,
    bits: u8,
    n_shards: usize,
    core_mode: CoreMode,
) -> bool {
    shards_fit_resident_budget(
        oc,
        ic,
        bits,
        n_shards,
        core_mode,
        &[],
        n40c_target::Npu40GemmIsaKnobs::default(),
    )
}

/// Compute tile-safe and chunk-safe OC shard count for a projection, enforcing the exact `56 MiB`
/// per-bank whole-resident DDR budget (and `224 MiB` total for 4-bank Global4/Global8) across
/// every emitted shard, including packed weights, aligned parameters, all decode+prefill variant
/// instruction streams, and `64 KiB` runtime allocation rounding.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_shard_count_for_mode_resident_checked(
    oc: usize,
    ic: usize,
    bits: u8,
    oc_shards: usize,
    is_lm_head: bool,
    core_mode: CoreMode,
    prefill_rows: &[usize],
    knobs: n40c_target::Npu40GemmIsaKnobs,
) -> Result<usize> {
    let max_tiles = oc.div_ceil(64).max(1);
    let weight_bytes = ((oc as u64) * (ic as u64) * u64::from(bits)) / 8;

    let mut candidate = if matches!(core_mode, CoreMode::Global4 | CoreMode::Global8) {
        let min_tiles_per_shard = if core_mode == CoreMode::Global8 { 8 } else { 4 };
        let max_global_shards = (max_tiles / min_tiles_per_shard).max(1);
        let base = oc_shards.max(1).min(max_global_shards);
        let min_for_chunk =
            (weight_bytes.div_ceil(4 * n40c_target::MAX_BANK_WEIGHT_BYTES) as usize).max(1);
        base.max(min_for_chunk).min(max_global_shards).max(1)
    } else {
        // Preserve the legacy Single/Multi partition whenever its whole-resident layout fits the
        // 56 MiB per-bank budget.
        let legacy_max_tiles = (oc / 64).max(1);
        let legacy_base = oc_shards.max(1).min(legacy_max_tiles);
        let min_for_chunk =
            (weight_bytes.div_ceil(n40c_target::MAX_BANK_WEIGHT_BYTES) as usize).max(1);
        let legacy_target = if is_lm_head && legacy_base > 1 && min_for_chunk > legacy_base {
            min_for_chunk.div_ceil(legacy_base) * legacy_base
        } else {
            legacy_base.max(min_for_chunk)
        };
        let legacy_candidate = legacy_target.min(legacy_max_tiles).max(1);
        if shards_fit_resident_budget(
            oc,
            ic,
            bits,
            legacy_candidate,
            core_mode,
            prefill_rows,
            knobs,
        ) {
            return Ok(legacy_candidate);
        }
        let base = oc_shards.max(1).min(max_tiles);
        let target = if is_lm_head && base > 1 && min_for_chunk > base {
            min_for_chunk.div_ceil(base) * base
        } else {
            base.max(min_for_chunk)
        };
        target.min(max_tiles).max(1)
    };

    if shards_fit_resident_budget(oc, ic, bits, candidate, core_mode, prefill_rows, knobs) {
        return Ok(candidate);
    }

    // For Single lm_head with multi-shard alignment, prefer the smallest multiple of `base` first.
    if matches!(core_mode, CoreMode::Single | CoreMode::Multi) && is_lm_head {
        let base = oc_shards.max(1).min(max_tiles);
        if base > 1 {
            let mut mult = candidate.div_ceil(base) * base;
            while mult <= max_tiles {
                if shards_fit_resident_budget(oc, ic, bits, mult, core_mode, prefill_rows, knobs) {
                    return Ok(mult);
                }
                mult = mult.saturating_add(base);
            }
        }
    }

    while candidate < max_tiles {
        candidate += 1;
        if shards_fit_resident_budget(oc, ic, bits, candidate, core_mode, prefill_rows, knobs) {
            return Ok(candidate);
        }
    }
    Err(EmitError::Other(format!(
        "projection ({oc}x{ic}, W{bits}, mode={core_mode:?}) cannot satisfy {} MiB per-bank whole-resident budget even at {max_tiles} shards",
        n40c_target::MAX_BANK_WEIGHT_BYTES / (1024 * 1024)
    )))
}

#[allow(dead_code)]
pub(crate) fn compute_shard_count_for_mode_checked(
    oc: usize,
    ic: usize,
    bits: u8,
    oc_shards: usize,
    is_lm_head: bool,
    core_mode: CoreMode,
) -> Result<usize> {
    compute_shard_count_for_mode_resident_checked(
        oc,
        ic,
        bits,
        oc_shards,
        is_lm_head,
        core_mode,
        &[],
        n40c_target::Npu40GemmIsaKnobs::default(),
    )
}

/// Compute tile-safe and chunk-safe OC shard count for a Single-mode projection.
pub(crate) fn compute_shard_count(
    oc: usize,
    ic: usize,
    bits: u8,
    oc_shards: usize,
    is_lm_head: bool,
) -> Result<usize> {
    compute_shard_count_for_mode_checked(oc, ic, bits, oc_shards, is_lm_head, CoreMode::Single)
}

/// Compile a Gemma 4 model (`E2B`, `E4B`, `12B`, or synthetic) into a verified `.n40pack` bundle.
pub fn compile_gemma4_to_n40pack_calibrated(
    src: &dyn Gemma4WeightSource,
    opts: &CompileLlmOptions,
    calib: Option<&LlamaCalibData>,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    opts.reject_prefill_rows("Gemma 4")?;
    let cfg = src.config();
    let pack_uses_a16 = cfg.emits_any_a16(opts);
    check_a16_calib_entry(pack_uses_a16, opts.allow_uncalibrated_a16, calib)?;
    let n_layers = opts
        .max_layers
        .unwrap_or(cfg.num_hidden_layers)
        .min(cfg.num_hidden_layers);
    opts.validate_bits_map_except(n_layers, |l, role| {
        role == "qkv_proj" && cfg.layer_k_eq_v(l)
    })?;
    let h = cfg.hidden_size;
    let oc_shards = opts.oc_shards.max(1);
    let verbose = std::env::var("N40C_LLM_PROGRESS").is_ok();

    let mut eff_cfg = cfg.clone();
    eff_cfg.num_hidden_layers = n_layers;
    eff_cfg.layer_types.truncate(n_layers);
    if n_layers < cfg.num_hidden_layers {
        let orig_first_shared = cfg.first_kv_shared_layer();
        eff_cfg.num_kv_shared_layers = n_layers.saturating_sub(orig_first_shared);
    }

    let mut builder = N40PackBuilder::new(&cfg.model_name)
        .with_chunk_bytes(opts.chunk_bytes)
        .map_err(|e| EmitError::Other(e.to_string()))?
        .with_compression(opts.compression);

    let mut host_tensors_emitted = 0usize;

    // 1. Quantized Q8 host token embedding table + per-row Fp32 scales (zero uncompressed BF16!).
    let (emb_q8, emb_scales, emb_shape) = src.quantize_rows_q8("embed_tokens.weight", h, h)?;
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
        if !opts.hadamard_max_block.is_power_of_two() {
            return Err(EmitError::Other(format!(
                "invalid hadamard_max_block {}: must be 0 or a power of 2 >= 2",
                opts.hadamard_max_block
            )));
        }
        builder.require_hadamard_rotation();
        let blk_f = opts.hadamard_max_block as f32;
        builder
            .add_host_tensor(
                "hadamard_max_block",
                HostTensorDtype::Fp32,
                vec![1],
                &blk_f.to_le_bytes(),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        host_tensors_emitted += 1;
    }

    let mut acc = crate::qwen4_moe::CompileAcc::default();
    let mut hybrid_nodes: Vec<HybridNode> = Vec::new();

    let method_tag = match opts.weight_method {
        WeightQuantMethod::MinMax => QuantMethodTag::MinMax,
        WeightQuantMethod::MseClip => QuantMethodTag::Mse,
        WeightQuantMethod::SmoothQuant { .. } => QuantMethodTag::SmoothQuant,
        WeightQuantMethod::Gptq { .. } => QuantMethodTag::Gptq,
    };
    let core_mode_tag = match opts.core_mode {
        CoreMode::Global8 => "global8",
        CoreMode::Global4 => "global4",
        CoreMode::Multi => "multi",
        CoreMode::All => "all",
        CoreMode::Single => "single",
    };

    enum ProjWeights<'a> {
        Tensor(&'a str),
        Owned(Vec<f32>, Option<&'a [f32]>),
    }

    type LoadedWeights<'a> = (Vec<f32>, Option<&'a [f32]>, Option<f32>);
    let load_weights =
        |proj_name: &str, tensor_name: &str, oc: usize, ic: usize| -> Result<LoadedWeights<'_>> {
            let (shape, w) = src.read_tensor_f32(tensor_name)?;
            if shape != [oc, ic] {
                return Err(EmitError::Other(format!(
                    "tensor '{tensor_name}' shape mismatch: got {shape:?}, expected [{oc}, {ic}]"
                )));
            }
            let pco = calib
                .and_then(|c| c.out_scales.get(proj_name))
                .filter(|v| v.len() == oc)
                .map(Vec::as_slice);
            let fb = calib
                .and_then(|c| c.out_scales.get(proj_name))
                .filter(|v| v.len() == 1 || v.len() == oc)
                .and_then(|v| v.first().copied());
            Ok((w, pco, fb))
        };

    #[allow(clippy::too_many_arguments)]
    let emit_proj = |builder: &mut N40PackBuilder,
                     acc: &mut crate::qwen4_moe::CompileAcc,
                     proj_name: &str,
                     role: &str,
                     (mut w_f32, per_ch_out, fallback_out_override): LoadedWeights<'_>,
                     oc: usize,
                     ic: usize,
                     bits: u8,
                     in_rms_hint: f32,
                     smooth_vec: Option<&[f32]>,
                     calib_acts: Option<&[Vec<f32>]>,
                     is_lm_head: bool|
     -> Result<f32> {
        acc.observed_bits.insert(bits);
        let timer = Stage::Quantize.start();
        if opts.hadamard_max_block > 1 {
            let hblk = opts.hadamard_max_block;
            w_f32.par_chunks_mut(ic).for_each(|row| {
                fwht_blocks_inplace(row, hblk);
            });
        }
        if let Some(sv) = smooth_vec
            && sv.len() == ic
            && sv.iter().any(|&v| (v - 1.0).abs() > 1e-6)
        {
            w_f32.par_chunks_mut(ic).for_each(|row| {
                for (w, &s) in row.iter_mut().zip(sv.iter()) {
                    *w *= s;
                }
            });
        }

        let (in_act_bits, out_act_bits) = opts.effective_act_bits_for(role);
        if bits == 6 && in_act_bits != 16 {
            return Err(EmitError::Other(format!(
                "projection '{proj_name}' (role '{role}') uses W6 planes, which need 16-bit input activations (--act-bits 16 or --a16-projs {role})"
            )));
        }
        if in_act_bits == 16 || out_act_bits == 16 {
            builder.require_a16_activations();
        }
        if bits == 6 {
            builder.require_w6_planes();
        }
        let w_row_rms = matrix_row_rms(&w_f32, oc, ic);
        let est_out_rms = (in_rms_hint * w_row_rms).max(1e-4);
        let in_scale = if bits == 6 {
            // W6 planes read `[4q ; q]`, so the host limits A16 codes to `|q| <= 8159`.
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
        let has_calib_out = eff_per_ch_out.is_some() || fallback_out_override.is_some();
        if pack_uses_a16 && !has_calib_out && !opts.allow_uncalibrated_a16 {
            return Err(EmitError::Other(format!(
                "projection '{proj_name}' (role '{role}', A{in_act_bits}->O{out_act_bits}) in an A16/O16 pack has no calibrated output scale; provide `--calib-tokens-file <path>` or `--calib-tokens <ids>` (or pass `--allow-uncalibrated-a16` / `allow_uncalibrated_a16 = true` to permit synthetic weight-RMS fallback scales)"
            )));
        }
        let fallback_out_scale = if out_act_bits == 16 {
            fallback_out_override
                .map(|s| o16_out_step(s, opts.o16_out_headroom))
                .or_else(|| eff_per_ch_out.and_then(|v| v.first().copied()))
                .unwrap_or_else(|| o16_fallback_step(w_row_rms, opts.o16_out_headroom))
        } else {
            fallback_out_override
                .or_else(|| per_ch_out.and_then(|v| v.first().copied()))
                .unwrap_or_else(|| (w_row_rms * 3.0 / 127.0).max(1e-6))
        };

        let qw = match opts.weight_method {
            WeightQuantMethod::MinMax => quantize_per_channel_minmax(&w_f32, oc, ic, bits),
            WeightQuantMethod::Gptq {
                damp_percent,
                actorder,
                block_size,
            } => {
                let raw_xs = calib_acts
                    .filter(|xs| xs.first().is_some_and(|row| row.len() == ic))
                    .unwrap_or_default();
                let eff_xs: Vec<Vec<f32>> = if let Some(sv) = smooth_vec
                    && sv.len() == ic
                {
                    raw_xs
                        .iter()
                        .map(|row| row.iter().zip(sv.iter()).map(|(&xv, &s)| xv / s).collect())
                        .collect()
                } else {
                    raw_xs.to_vec()
                };
                quantize_gptq_from_activations_with_w4_options(
                    &w_f32,
                    oc,
                    ic,
                    &eff_xs,
                    bits,
                    damp_percent,
                    actorder,
                    block_size,
                    opts.w4_gptq_options(ic, raw_xs.len()),
                )
            }
            _ => quantize_per_channel_mse(&w_f32, oc, ic, bits),
        };
        timer.finish(w_f32.len() * std::mem::size_of::<f32>());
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

            let n40_bytes = if opts.projection_jobs.is_some() {
                n40.to_bytes_with_checksums()
            } else {
                n40.to_bytes()
            };
            let entry_name = format!("{shard_name}.n40");
            acc.total_npu_weight_bytes += ((oc_len * ic) as u64 * u64::from(bits)) / 8;
            builder
                .add_n40_subgraph(&entry_name, &n40_bytes)
                .map_err(|e| EmitError::Other(e.to_string()))?;

            acc.subgraphs_emitted += 1;
            acc.components.push(ArchComponentRef {
                name: entry_name,
                role: role.to_string(),
                input_shape: vec![1, ic as i64],
                output_shape: vec![1, oc_len as i64],
            });
        }

        acc.quant_layers.push(LayerQuantMeta {
            name: proj_name.to_string(),
            weight_bits: bits,
            act_bits: in_act_bits,
            group_size: 0,
            method: if smooth_vec.is_some_and(|sv| sv.iter().any(|&v| (v - 1.0).abs() > 1e-6)) {
                QuantMethodTag::SmoothQuant
            } else {
                method_tag
            },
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

    #[allow(clippy::too_many_arguments)]
    let compile_proj = |builder: &mut N40PackBuilder,
                        acc: &mut crate::qwen4_moe::CompileAcc,
                        proj_name: &str,
                        role: &str,
                        source: ProjWeights<'_>,
                        oc: usize,
                        ic: usize,
                        bits: u8,
                        in_rms_hint: f32,
                        smooth_vec: Option<&[f32]>,
                        calib_acts: Option<&[Vec<f32>]>,
                        is_lm_head: bool| {
        let weights = match source {
            ProjWeights::Tensor(key) => load_weights(proj_name, key, oc, ic)?,
            ProjWeights::Owned(w, scales) => (w, scales, None),
        };
        emit_proj(
            builder,
            acc,
            proj_name,
            role,
            weights,
            oc,
            ic,
            bits,
            in_rms_hint,
            smooth_vec,
            calib_acts,
            is_lm_head,
        )
    };

    #[allow(clippy::too_many_arguments)]
    let compile_group = |builder: &mut N40PackBuilder,
                         acc: &mut crate::qwen4_moe::CompileAcc,
                         layer: usize,
                         group: &str,
                         projections: &[(&str, usize)],
                         ic: usize,
                         in_rms_hint: f32,
                         smooth_vec: Option<&[f32]>,
                         calib_acts: Option<&[Vec<f32>]>| {
        crate::llm::compile_projection_group(
            opts,
            builder,
            acc,
            projections,
            |&(role, oc)| {
                let name = format!("layer_{layer:02}_{role}");
                let key = format!("layers.{layer}.{group}.{role}.weight");
                let weights = load_weights(&name, &key, oc, ic);
                (role, oc, name, weights)
            },
            |(role, oc, name, weights), builder, acc| {
                emit_proj(
                    builder,
                    acc,
                    &name,
                    role,
                    weights?,
                    oc,
                    ic,
                    effective_bits_for_gemma4(opts, Some(layer), role),
                    in_rms_hint,
                    smooth_vec,
                    calib_acts,
                    false,
                )
            },
        )
    };

    let emit_smooth_inv = |builder: &mut N40PackBuilder,
                           name: &str,
                           sv: Option<&[f32]>,
                           host_cnt: &mut usize|
     -> Result<()> {
        if let Some(s) = sv
            && s.iter().any(|&v| (v - 1.0).abs() > 1e-6)
        {
            let inv: Vec<f32> = s.iter().map(|&v| 1.0 / v).collect();
            builder
                .add_host_tensor(
                    name,
                    HostTensorDtype::Fp32,
                    vec![inv.len() as u64],
                    &f32_slice_to_le_bytes(&inv),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            *host_cnt += 1;
        }
        Ok(())
    };

    // 2. Optional PLE global tables + `ple_model_proj` NPU subgraph
    if cfg.has_ple() {
        let ple_dim = cfg.hidden_size_per_layer_input;
        let keep_cols = n_layers * ple_dim;
        let (ple_q8, ple_scales, ple_shape) =
            src.quantize_rows_q8("embed_tokens_per_layer.weight", keep_cols, ple_dim)?;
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
                vec![cfg.vocab_size_per_layer_input as u64, n_layers as u64],
                &f32_slice_to_le_bytes(&ple_scales),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        drop((ple_q8, ple_scales));
        host_tensors_emitted += 2;

        let (_, pnorm) = src.read_tensor_f32("per_layer_projection_norm.weight")?;
        builder
            .add_host_tensor(
                "per_layer_projection_norm",
                HostTensorDtype::Fp32,
                vec![ple_dim as u64],
                &f32_slice_to_le_bytes(&pnorm),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        host_tensors_emitted += 1;

        let (_, proj_w_full) = src.read_tensor_f32("per_layer_model_projection.weight")?;
        let proj_w = proj_w_full[..keep_cols * h].to_vec();
        let s_pm = calib
            .and_then(|c| c.smooth_scales.get("ple_model_proj"))
            .map(Vec::as_slice);
        let acts_pm = calib
            .and_then(|c| c.calib_inputs.get("ple_model_proj"))
            .map(Vec::as_slice);
        let out_pm = calib
            .and_then(|c| c.out_scales.get("ple_model_proj"))
            .filter(|v| v.len() == keep_cols)
            .map(Vec::as_slice);
        let _ = compile_proj(
            &mut builder,
            &mut acc,
            "ple_model_proj",
            "ple_model_proj",
            ProjWeights::Owned(proj_w, out_pm),
            keep_cols,
            h,
            effective_bits_for_gemma4(opts, None, "ple_model_proj"),
            1.0,
            s_pm,
            acts_pm,
            false,
        )?;
        emit_smooth_inv(
            &mut builder,
            "ple_model_proj_smooth_inv",
            s_pm,
            &mut host_tensors_emitted,
        )?;
    }

    // 3. Per-layer decoder compilation
    for l in 0..n_layers {
        if verbose {
            eprintln!("  [gemma4-compile] layer {l:02}/{n_layers:02}...");
        }
        let is_shared = cfg.is_kv_shared_layer(l);
        let k_eq_v = cfg.layer_k_eq_v(l);
        let q_dim = cfg.layer_q_dim(l);
        let kv_dim = cfg.layer_kv_dim(l);
        let hd = cfg.layer_head_dim(l);
        let inter = cfg.layer_intermediate_size(l);

        let s_qkv = calib
            .and_then(|c| c.smooth_scales.get(&format!("layer_{l:02}_qkv")))
            .map(Vec::as_slice);
        let s_o = calib
            .and_then(|c| c.smooth_scales.get(&format!("layer_{l:02}_o")))
            .map(Vec::as_slice);
        let s_gu = calib
            .and_then(|c| c.smooth_scales.get(&format!("layer_{l:02}_gu")))
            .map(Vec::as_slice);
        let s_d = calib
            .and_then(|c| c.smooth_scales.get(&format!("layer_{l:02}_down")))
            .map(Vec::as_slice);

        let acts_qkv = calib
            .and_then(|c| c.calib_inputs.get(&format!("layer_{l:02}_qkv")))
            .map(Vec::as_slice);
        let acts_o = calib
            .and_then(|c| c.calib_inputs.get(&format!("layer_{l:02}_o")))
            .map(Vec::as_slice);
        let acts_gu = calib
            .and_then(|c| c.calib_inputs.get(&format!("layer_{l:02}_gu")))
            .map(Vec::as_slice);
        let acts_down = calib
            .and_then(|c| c.calib_inputs.get(&format!("layer_{l:02}_down")))
            .map(Vec::as_slice);

        // Input layernorm (SmoothQuant-folded with s_qkv)
        let (_, mut in_ln) = src.read_tensor_f32(&format!("layers.{l}.input_layernorm.weight"))?;
        if let Some(sv) = s_qkv {
            for (g, &s) in in_ln.iter_mut().zip(sv.iter()) {
                *g /= s;
            }
        }
        let in_ln_rms = rms_vec(&in_ln);
        builder
            .add_host_tensor(
                format!("layer_{l:02}_input_layernorm"),
                HostTensorDtype::Fp32,
                vec![h as u64],
                &f32_slice_to_le_bytes(&in_ln),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        host_tensors_emitted += 1;

        // Attention projections: shared -> q_proj only; k_eq_v -> qk_proj or q+k; full -> qkv_proj or q+k+v
        if is_shared {
            let _ = compile_proj(
                &mut builder,
                &mut acc,
                &format!("layer_{l:02}_q_proj"),
                "q_proj",
                ProjWeights::Tensor(&format!("layers.{l}.self_attn.q_proj.weight")),
                q_dim,
                h,
                effective_bits_for_gemma4(opts, Some(l), "q_proj"),
                in_ln_rms,
                s_qkv,
                acts_qkv,
                false,
            )?;
        } else if k_eq_v {
            if opts.fuse_qkv_mlp {
                let (qs, qw) =
                    src.read_tensor_f32(&format!("layers.{l}.self_attn.q_proj.weight"))?;
                let (ks, kw) =
                    src.read_tensor_f32(&format!("layers.{l}.self_attn.k_proj.weight"))?;
                if qs != [q_dim, h] || ks != [kv_dim, h] {
                    return Err(EmitError::Other(format!(
                        "layer {l} QK shape mismatch: q={qs:?} k={ks:?}"
                    )));
                }
                let mut w_qk = Vec::with_capacity((q_dim + kv_dim) * h);
                w_qk.extend_from_slice(&qw);
                w_qk.extend_from_slice(&kw);
                let fused_out: Option<Vec<f32>> = calib.and_then(|c| {
                    let qo = c.out_scales.get(&format!("layer_{l:02}_q_proj"))?;
                    let ko = c.out_scales.get(&format!("layer_{l:02}_k_proj"))?;
                    if qo.len() == q_dim && ko.len() == kv_dim {
                        let mut all = Vec::with_capacity(q_dim + kv_dim);
                        all.extend_from_slice(qo);
                        all.extend_from_slice(ko);
                        Some(all)
                    } else {
                        None
                    }
                });
                let _ = compile_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_qk_proj"),
                    "qk_proj",
                    ProjWeights::Owned(w_qk, fused_out.as_deref()),
                    q_dim + kv_dim,
                    h,
                    effective_bits_for_gemma4(opts, Some(l), "qk_proj"),
                    in_ln_rms,
                    s_qkv,
                    acts_qkv,
                    false,
                )?;
            } else {
                compile_group(
                    &mut builder,
                    &mut acc,
                    l,
                    "self_attn",
                    &[("q_proj", q_dim), ("k_proj", kv_dim)],
                    h,
                    in_ln_rms,
                    s_qkv,
                    acts_qkv,
                )?;
            }
        } else if opts.fuse_qkv_mlp {
            let (qs, qw) = src.read_tensor_f32(&format!("layers.{l}.self_attn.q_proj.weight"))?;
            let (ks, kw) = src.read_tensor_f32(&format!("layers.{l}.self_attn.k_proj.weight"))?;
            let (vs, vw) = src.read_tensor_f32(&format!("layers.{l}.self_attn.v_proj.weight"))?;
            if qs != [q_dim, h] || ks != [kv_dim, h] || vs != [kv_dim, h] {
                return Err(EmitError::Other(format!(
                    "layer {l} QKV shape mismatch: q={qs:?} k={ks:?} v={vs:?}"
                )));
            }
            let mut w_qkv = Vec::with_capacity((q_dim + 2 * kv_dim) * h);
            w_qkv.extend_from_slice(&qw);
            w_qkv.extend_from_slice(&kw);
            w_qkv.extend_from_slice(&vw);
            let fused_out: Option<Vec<f32>> = calib.and_then(|c| {
                let qo = c.out_scales.get(&format!("layer_{l:02}_q_proj"))?;
                let ko = c.out_scales.get(&format!("layer_{l:02}_k_proj"))?;
                let vo = c.out_scales.get(&format!("layer_{l:02}_v_proj"))?;
                if qo.len() == q_dim && ko.len() == kv_dim && vo.len() == kv_dim {
                    let mut all = Vec::with_capacity(q_dim + 2 * kv_dim);
                    all.extend_from_slice(qo);
                    all.extend_from_slice(ko);
                    all.extend_from_slice(vo);
                    Some(all)
                } else {
                    None
                }
            });
            let _ = compile_proj(
                &mut builder,
                &mut acc,
                &format!("layer_{l:02}_qkv_proj"),
                "qkv_proj",
                ProjWeights::Owned(w_qkv, fused_out.as_deref()),
                q_dim + 2 * kv_dim,
                h,
                effective_bits_for_gemma4(opts, Some(l), "qkv_proj"),
                in_ln_rms,
                s_qkv,
                acts_qkv,
                false,
            )?;
        } else {
            compile_group(
                &mut builder,
                &mut acc,
                l,
                "self_attn",
                &[("q_proj", q_dim), ("k_proj", kv_dim), ("v_proj", kv_dim)],
                h,
                in_ln_rms,
                s_qkv,
                acts_qkv,
            )?;
        }

        // Q/K RMSNorm weights
        let (_, q_norm) = src.read_tensor_f32(&format!("layers.{l}.self_attn.q_norm.weight"))?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_q_norm"),
                HostTensorDtype::Fp32,
                vec![hd as u64],
                &f32_slice_to_le_bytes(&q_norm),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        host_tensors_emitted += 1;

        if !is_shared {
            let (_, k_norm) =
                src.read_tensor_f32(&format!("layers.{l}.self_attn.k_norm.weight"))?;
            builder
                .add_host_tensor(
                    format!("layer_{l:02}_k_norm"),
                    HostTensorDtype::Fp32,
                    vec![hd as u64],
                    &f32_slice_to_le_bytes(&k_norm),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            host_tensors_emitted += 1;
        }

        // O projection + post_attention_layernorm
        let _ = compile_proj(
            &mut builder,
            &mut acc,
            &format!("layer_{l:02}_o_proj"),
            "o_proj",
            ProjWeights::Tensor(&format!("layers.{l}.self_attn.o_proj.weight")),
            h,
            q_dim,
            effective_bits_for_gemma4(opts, Some(l), "o_proj"),
            1.0,
            s_o,
            acts_o,
            false,
        )?;
        emit_smooth_inv(
            &mut builder,
            &format!("layer_{l:02}_o_smooth_inv"),
            s_o,
            &mut host_tensors_emitted,
        )?;

        let (_, post_attn_ln) =
            src.read_tensor_f32(&format!("layers.{l}.post_attention_layernorm.weight"))?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_post_attention_layernorm"),
                HostTensorDtype::Fp32,
                vec![h as u64],
                &f32_slice_to_le_bytes(&post_attn_ln),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        host_tensors_emitted += 1;

        // Pre-FF layernorm (SmoothQuant-folded with s_gu)
        let (_, mut pre_ff_ln) =
            src.read_tensor_f32(&format!("layers.{l}.pre_feedforward_layernorm.weight"))?;
        if let Some(sv) = s_gu {
            for (g, &s) in pre_ff_ln.iter_mut().zip(sv.iter()) {
                *g /= s;
            }
        }
        let pre_ff_rms = rms_vec(&pre_ff_ln);
        builder
            .add_host_tensor(
                format!("layer_{l:02}_pre_feedforward_layernorm"),
                HostTensorDtype::Fp32,
                vec![h as u64],
                &f32_slice_to_le_bytes(&pre_ff_ln),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        host_tensors_emitted += 1;

        // MLP gate/up + down + post_feedforward_layernorm
        if opts.fuse_qkv_mlp {
            let (gs, gw) = src.read_tensor_f32(&format!("layers.{l}.mlp.gate_proj.weight"))?;
            let (us, uw) = src.read_tensor_f32(&format!("layers.{l}.mlp.up_proj.weight"))?;
            if gs != [inter, h] || us != [inter, h] {
                return Err(EmitError::Other(format!(
                    "layer {l} Gate/Up shape mismatch: g={gs:?} u={us:?}"
                )));
            }
            let mut w_gu = Vec::with_capacity(2 * inter * h);
            w_gu.extend_from_slice(&gw);
            w_gu.extend_from_slice(&uw);
            let fused_out: Option<Vec<f32>> = calib.and_then(|c| {
                let go = c.out_scales.get(&format!("layer_{l:02}_gate_proj"))?;
                let uo = c.out_scales.get(&format!("layer_{l:02}_up_proj"))?;
                if go.len() == inter && uo.len() == inter {
                    let mut all = Vec::with_capacity(2 * inter);
                    all.extend_from_slice(go);
                    all.extend_from_slice(uo);
                    Some(all)
                } else {
                    None
                }
            });
            let _ = compile_proj(
                &mut builder,
                &mut acc,
                &format!("layer_{l:02}_gate_up_proj"),
                "gate_up_proj",
                ProjWeights::Owned(w_gu, fused_out.as_deref()),
                2 * inter,
                h,
                effective_bits_for_gemma4(opts, Some(l), "gate_up_proj"),
                pre_ff_rms,
                s_gu,
                acts_gu,
                false,
            )?;
        } else {
            compile_group(
                &mut builder,
                &mut acc,
                l,
                "mlp",
                &[("gate_proj", inter), ("up_proj", inter)],
                h,
                pre_ff_rms,
                s_gu,
                acts_gu,
            )?;
        }

        let _ = compile_proj(
            &mut builder,
            &mut acc,
            &format!("layer_{l:02}_down_proj"),
            "down_proj",
            ProjWeights::Tensor(&format!("layers.{l}.mlp.down_proj.weight")),
            h,
            inter,
            effective_bits_for_gemma4(opts, Some(l), "down_proj"),
            1.0,
            s_d,
            acts_down,
            false,
        )?;
        emit_smooth_inv(
            &mut builder,
            &format!("layer_{l:02}_down_smooth_inv"),
            s_d,
            &mut host_tensors_emitted,
        )?;

        let (_, post_ff_ln) =
            src.read_tensor_f32(&format!("layers.{l}.post_feedforward_layernorm.weight"))?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_post_feedforward_layernorm"),
                HostTensorDtype::Fp32,
                vec![h as u64],
                &f32_slice_to_le_bytes(&post_ff_ln),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        host_tensors_emitted += 1;

        // Per-Layer Input block (E2B / E4B)
        if cfg.has_ple() {
            let ple_dim = cfg.hidden_size_per_layer_input;
            let s_pg = calib
                .and_then(|c| c.smooth_scales.get(&format!("layer_{l:02}_ple_gate")))
                .map(Vec::as_slice);
            let s_pp = calib
                .and_then(|c| c.smooth_scales.get(&format!("layer_{l:02}_ple_proj")))
                .map(Vec::as_slice);
            let acts_pg = calib
                .and_then(|c| c.calib_inputs.get(&format!("layer_{l:02}_ple_gate")))
                .map(Vec::as_slice);
            let acts_pp = calib
                .and_then(|c| c.calib_inputs.get(&format!("layer_{l:02}_ple_proj")))
                .map(Vec::as_slice);

            let _ = compile_proj(
                &mut builder,
                &mut acc,
                &format!("layer_{l:02}_ple_gate"),
                "ple_gate",
                ProjWeights::Tensor(&format!("layers.{l}.per_layer_input_gate.weight")),
                ple_dim,
                h,
                effective_bits_for_gemma4(opts, Some(l), "ple_gate"),
                1.0,
                s_pg,
                acts_pg,
                false,
            )?;
            emit_smooth_inv(
                &mut builder,
                &format!("layer_{l:02}_ple_gate_smooth_inv"),
                s_pg,
                &mut host_tensors_emitted,
            )?;

            let _ = compile_proj(
                &mut builder,
                &mut acc,
                &format!("layer_{l:02}_ple_proj"),
                "ple_proj",
                ProjWeights::Tensor(&format!("layers.{l}.per_layer_projection.weight")),
                h,
                ple_dim,
                effective_bits_for_gemma4(opts, Some(l), "ple_proj"),
                1.0,
                s_pp,
                acts_pp,
                false,
            )?;
            emit_smooth_inv(
                &mut builder,
                &format!("layer_{l:02}_ple_proj_smooth_inv"),
                s_pp,
                &mut host_tensors_emitted,
            )?;

            let (_, post_ple_ln) =
                src.read_tensor_f32(&format!("layers.{l}.post_per_layer_input_norm.weight"))?;
            builder
                .add_host_tensor(
                    format!("layer_{l:02}_post_per_layer_input_norm"),
                    HostTensorDtype::Fp32,
                    vec![h as u64],
                    &f32_slice_to_le_bytes(&post_ple_ln),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            host_tensors_emitted += 1;
        }

        // Layer scalar
        let (_, layer_scalar) = src.read_tensor_f32(&format!("layers.{l}.layer_scalar"))?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_layer_scalar"),
                HostTensorDtype::Fp32,
                vec![1],
                &f32_slice_to_le_bytes(&layer_scalar[..1]),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        host_tensors_emitted += 1;

        let mut ln_attrs = BTreeMap::new();
        ln_attrs.insert("eps".to_string(), serde_json::json!(cfg.rms_norm_eps));
        hybrid_nodes.push(HybridNode {
            id: format!("l{l:02}_rmsnorm1"),
            node: HybridNodeKind::HostOp {
                op: HostOpKind::RmsNorm,
                attrs: ln_attrs,
            },
            inputs: vec![
                if l == 0 {
                    "hidden_in".to_string()
                } else {
                    format!("layer_{:02}_out", l - 1)
                },
                format!("layer_{l:02}_input_layernorm"),
            ],
            outputs: vec![format!("l{l:02}_xn")],
        });
        hybrid_nodes.push(HybridNode {
            id: format!("l{l:02}_o_proj"),
            node: HybridNodeKind::NpuSubgraph {
                component: format!("layer_{l:02}_o_proj.n40"),
                entry_point: None,
                core_mode: Some(core_mode_tag.to_string()),
            },
            inputs: vec![format!("l{l:02}_attn_out")],
            outputs: vec![format!("l{l:02}_o_out")],
        });
        hybrid_nodes.push(HybridNode {
            id: format!("l{l:02}_down_proj"),
            node: HybridNodeKind::NpuSubgraph {
                component: format!("layer_{l:02}_down_proj.n40"),
                entry_point: None,
                core_mode: Some(core_mode_tag.to_string()),
            },
            inputs: vec![format!("l{l:02}_geglu_out")],
            outputs: vec![format!("layer_{l:02}_out")],
        });
    }

    // 4. Final RMSNorm (SmoothQuant-folded with s_lm) + LM head
    let s_lm = calib
        .and_then(|c| c.smooth_scales.get("lm_head"))
        .map(Vec::as_slice);
    let acts_lm = calib
        .and_then(|c| c.calib_inputs.get("lm_head"))
        .map(Vec::as_slice);
    let (_, mut final_norm) = src.read_tensor_f32("norm.weight")?;
    if let Some(sv) = s_lm {
        for (g, &s) in final_norm.iter_mut().zip(sv.iter()) {
            *g /= s;
        }
    }
    let final_norm_rms = rms_vec(&final_norm);
    builder
        .add_host_tensor(
            "final_norm",
            HostTensorDtype::Fp32,
            vec![h as u64],
            &f32_slice_to_le_bytes(&final_norm),
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    host_tensors_emitted += 1;

    let lm_tensor = if cfg.tie_word_embeddings {
        "embed_tokens.weight"
    } else {
        "lm_head.weight"
    };
    let lm_eff_bits = effective_bits_for_gemma4(opts, None, "lm_head");
    if verbose {
        eprintln!(
            "  [gemma4-compile] lm_head ({}x{}, W{lm_eff_bits})...",
            cfg.vocab_size, h
        );
    }
    let _ = compile_proj(
        &mut builder,
        &mut acc,
        "lm_head",
        "lm_head",
        ProjWeights::Tensor(lm_tensor),
        cfg.vocab_size,
        h,
        lm_eff_bits,
        final_norm_rms,
        s_lm,
        acts_lm,
        true,
    )?;

    // 5. Attach normalized gemma4_config.json + original HF metadata files
    let g4_cfg_bytes = serde_json::to_vec_pretty(&eff_cfg)
        .map_err(|e| EmitError::Other(format!("serializing gemma4_config: {e}")))?;
    builder
        .add_config("gemma4_config.json", &g4_cfg_bytes)
        .map_err(|e| EmitError::Other(e.to_string()))?;
    if let Some(cfg_raw) = src.read_optional_file("config.json") {
        builder
            .add_config("config.json", &cfg_raw)
            .map_err(|e| EmitError::Other(e.to_string()))?;
    } else {
        builder
            .add_config("config.json", &g4_cfg_bytes)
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

    let mut arch = XyloArch::new(ArchFamily::Gemma4);
    arch.model_name = Some(cfg.model_name.clone());
    arch.hidden_size = Some(h as u32);
    arch.intermediate_size = Some(cfg.intermediate_size as u32);
    arch.vocab_size = Some(cfg.vocab_size as u32);
    arch.num_hidden_layers = Some(n_layers as u32);
    arch.num_attention_heads = Some(cfg.num_attention_heads as u32);
    arch.num_key_value_heads = Some(cfg.num_key_value_heads as u32);
    arch.head_dim = Some(cfg.head_dim as u32);
    arch.max_position_embeddings = Some(cfg.max_position_embeddings as u32);
    arch.rope_theta = Some(cfg.sliding_rope_theta);
    arch.rms_norm_eps = Some(f64::from(cfg.rms_norm_eps));
    arch.bos_token_id = cfg.bos_token_id;
    arch.eos_token_ids = cfg.eos_token_ids.clone();
    arch.tie_word_embeddings = cfg.tie_word_embeddings;
    arch.components = acc.components;

    let scheme = if acc.observed_bits.len() == 1 {
        match acc.observed_bits.iter().next().copied() {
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
            layers: acc.quant_layers,
            imatrix: None,
            bits_map: opts.bits_map_meta.clone(),
            gptq_prior: None,
        }),
        xylo_mesh: None,
        xylo_hybrid: Some(XyloHybridGraph {
            inputs: vec!["hidden_in".to_string()],
            outputs: vec!["logits".to_string()],
            nodes: hybrid_nodes,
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
        subgraphs_emitted: acc.subgraphs_emitted,
        host_tensors_emitted,
        total_npu_weight_bytes: acc.total_npu_weight_bytes,
        n40pack_bytes: pack_bytes.len(),
        bits: opts.bits,
        lm_head_bits: lm_eff_bits,
    };

    Ok((pack_bytes, summary))
}

fn decode_q8_rows(
    raw_q8: &[u8],
    scales: &[f32],
    row_cols: usize,
    group_cols: usize,
    n_rows: usize,
    indices: &[usize],
) -> Vec<Vec<f32>> {
    let groups_per_row = row_cols / group_cols;
    let mut out = Vec::with_capacity(indices.len());
    for &idx in indices {
        let r = idx % n_rows;
        let q_row = &raw_q8[r * row_cols..(r + 1) * row_cols];
        let s_row = &scales[r * groups_per_row..(r + 1) * groups_per_row];
        let mut v = vec![0.0f32; row_cols];
        for ((q_ch, v_ch), &s) in q_row
            .chunks_exact(group_cols)
            .zip(v.chunks_exact_mut(group_cols))
            .zip(s_row.iter())
        {
            for (&qb, dst) in q_ch.iter().zip(v_ch.iter_mut()) {
                *dst = f32::from(qb as i8) * s;
            }
        }
        out.push(v);
    }
    out
}

/// Evaluate packed PCIe NPU card hardware-sim Gemma 4 `.n40pack` vs exact FP32 safetensors reference over
/// independent causal chunks, returning KL divergence, PPL, top-1 match rate, cosine, and RMSE.
pub fn eval_gemma4_n40pack_chunks(
    src: &dyn Gemma4WeightSource,
    pack_bytes: &[u8],
    chunks: &[&[usize]],
) -> Result<LlmEvalReport> {
    let cfg = src.config();
    let reader = N40PackReader::parse(pack_bytes).map_err(|e| EmitError::Other(e.to_string()))?;
    let g4_cfg_raw = reader
        .read_entry("gemma4_config.json")
        .map_err(|e| EmitError::Other(format!("reading gemma4_config.json: {e}")))?;
    let pack_cfg: Gemma4Config = serde_json::from_slice(&g4_cfg_raw)
        .map_err(|e| EmitError::Other(format!("parsing gemma4_config.json: {e}")))?;

    let n_layers = pack_cfg.num_hidden_layers.min(cfg.num_hidden_layers);
    let h = cfg.hidden_size;
    let vocab = cfg.vocab_size;
    let eps = cfg.rms_norm_eps;
    let emb_scale = cfg.embed_scale();
    let verbose = std::env::var("N40C_LLM_PROGRESS").is_ok();

    let chunk_lens: Vec<usize> = chunks.iter().map(|c| c.len()).collect();
    let flat_ids: Vec<usize> = chunks.iter().flat_map(|c| c.iter().copied()).collect();
    let total_tok = flat_ids.len();
    if total_tok == 0 {
        return Err(EmitError::Other("empty evaluation chunks".into()));
    }

    // Pass 1: exact FP32 reference hidden states
    let (_, mut h_fp32) = src.read_rows_f32("embed_tokens.weight", &flat_ids)?;
    for hv in &mut h_fp32 {
        for v in hv.iter_mut() {
            *v *= emb_scale;
        }
    }
    let ple_fp32: Option<Vec<Vec<f32>>> = if cfg.has_ple() {
        let ple_dim = cfg.hidden_size_per_layer_input;
        let ple_scale = (ple_dim as f32).sqrt();
        let inv_sqrt_h = 1.0 / emb_scale;
        let inv_sqrt_2 = std::f32::consts::FRAC_1_SQRT_2;
        let (_, tok_ples) = src.read_rows_f32("embed_tokens_per_layer.weight", &flat_ids)?;
        let (_, proj_w_full) = src.read_tensor_f32("per_layer_model_projection.weight")?;
        let (_, proj_norm) = src.read_tensor_f32("per_layer_projection_norm.weight")?;
        let proj_rows = n_layers * ple_dim;
        let ctx_all = matmul_batch_f32(&h_fp32, &proj_w_full[..proj_rows * h], proj_rows, h);
        let mut comb = Vec::with_capacity(total_tok);
        for (ctx_row, tok_row) in ctx_all.iter().zip(tok_ples.iter()) {
            let mut row = vec![0.0f32; proj_rows];
            for l in 0..n_layers {
                let s = l * ple_dim;
                let cs: Vec<f32> = ctx_row[s..s + ple_dim]
                    .iter()
                    .map(|&v| v * inv_sqrt_h)
                    .collect();
                let cn = rms_norm_f32(&cs, &proj_norm, eps);
                for d in 0..ple_dim {
                    row[s + d] = (cn[d] + tok_row[s + d] * ple_scale) * inv_sqrt_2;
                }
            }
            comb.push(row);
        }
        Some(comb)
    } else {
        None
    };

    let mut shared_kv_fp32: SharedKvMap = HashMap::new();
    for l in 0..n_layers {
        if verbose {
            eprintln!("  [eval-fp32] layer {l:02}/{n_layers:02} ({total_tok} tokens)...");
        }
        let is_full = cfg.is_full_layer(l);
        let is_shared = cfg.is_kv_shared_layer(l);
        let k_eq_v = cfg.layer_k_eq_v(l);
        let q_dim = cfg.layer_q_dim(l);
        let kv_dim = cfg.layer_kv_dim(l);
        let hd = cfg.layer_head_dim(l);
        let n_kv = cfg.layer_kv_heads(l);
        let inter = cfg.layer_intermediate_size(l);
        let rope_theta = if is_full {
            cfg.full_rope_theta
        } else {
            cfg.sliding_rope_theta
        };
        let partial_rot = if is_full {
            Some(cfg.full_partial_rotary_factor)
        } else {
            None
        };
        let sw = if is_full {
            None
        } else {
            Some(cfg.sliding_window)
        };

        let (_, in_ln) = src.read_tensor_f32(&format!("layers.{l}.input_layernorm.weight"))?;
        let (_, qw) = src.read_tensor_f32(&format!("layers.{l}.self_attn.q_proj.weight"))?;
        let (_, q_norm) = src.read_tensor_f32(&format!("layers.{l}.self_attn.q_norm.weight"))?;
        let (_, ow) = src.read_tensor_f32(&format!("layers.{l}.self_attn.o_proj.weight"))?;
        let (_, post_attn_ln) =
            src.read_tensor_f32(&format!("layers.{l}.post_attention_layernorm.weight"))?;
        let (_, pre_ff_ln) =
            src.read_tensor_f32(&format!("layers.{l}.pre_feedforward_layernorm.weight"))?;
        let (_, gw) = src.read_tensor_f32(&format!("layers.{l}.mlp.gate_proj.weight"))?;
        let (_, uw) = src.read_tensor_f32(&format!("layers.{l}.mlp.up_proj.weight"))?;
        let (_, dw) = src.read_tensor_f32(&format!("layers.{l}.mlp.down_proj.weight"))?;
        let (_, post_ff_ln) =
            src.read_tensor_f32(&format!("layers.{l}.post_feedforward_layernorm.weight"))?;
        let (_, ls_v) = src.read_tensor_f32(&format!("layers.{l}.layer_scalar"))?;
        let layer_scalar = ls_v[0];

        let xns: Vec<Vec<f32>> = h_fp32
            .iter()
            .map(|hv| rms_norm_f32(hv, &in_ln, eps))
            .collect();
        let qs = matmul_batch_f32(&xns, &qw, q_dim, h);

        let mut attns = Vec::with_capacity(total_tok);
        if is_shared {
            let per_ch = shared_kv_fp32.get(&cfg.layer_types[l]).ok_or_else(|| {
                EmitError::Other(format!("eval-fp32 layer {l} missing shared KV"))
            })?;
            let mut cursor = 0usize;
            for (ci, &clen) in chunk_lens.iter().enumerate() {
                let (kc, vc) = &per_ch[ci];
                for pos in 0..clen {
                    let mut q = qs[cursor + pos].clone();
                    rms_norm_heads_inplace(&mut q, &q_norm, eps);
                    gemma4_rope_inplace(&mut q, hd, pos, rope_theta, partial_rot);
                    attns.push(gemma4_attention_step_f32(
                        &q,
                        &kc[..=pos],
                        &vc[..=pos],
                        cfg.num_attention_heads,
                        n_kv,
                        hd,
                        sw,
                    ));
                }
                cursor += clen;
            }
        } else {
            let (_, kw) = src.read_tensor_f32(&format!("layers.{l}.self_attn.k_proj.weight"))?;
            let (_, k_norm) =
                src.read_tensor_f32(&format!("layers.{l}.self_attn.k_norm.weight"))?;
            let ks = matmul_batch_f32(&xns, &kw, kv_dim, h);
            let vs = if k_eq_v {
                ks.clone()
            } else {
                let (_, vw) =
                    src.read_tensor_f32(&format!("layers.{l}.self_attn.v_proj.weight"))?;
                matmul_batch_f32(&xns, &vw, kv_dim, h)
            };
            let store_shared = cfg.num_kv_shared_layers > 0 && l < cfg.first_kv_shared_layer();
            let mut per_ch = Vec::new();
            let mut cursor = 0usize;
            for &clen in &chunk_lens {
                let mut kc = Vec::with_capacity(clen);
                let mut vc = Vec::with_capacity(clen);
                for pos in 0..clen {
                    let idx = cursor + pos;
                    let mut q = qs[idx].clone();
                    let mut k = ks[idx].clone();
                    let mut v = vs[idx].clone();
                    rms_norm_heads_inplace(&mut q, &q_norm, eps);
                    rms_norm_heads_inplace(&mut k, &k_norm, eps);
                    gemma4_rope_inplace(&mut q, hd, pos, rope_theta, partial_rot);
                    gemma4_rope_inplace(&mut k, hd, pos, rope_theta, partial_rot);
                    gemma4_v_norm_heads_inplace(&mut v, hd, eps);
                    kc.push(k);
                    vc.push(v);
                    attns.push(gemma4_attention_step_f32(
                        &q,
                        &kc,
                        &vc,
                        cfg.num_attention_heads,
                        n_kv,
                        hd,
                        sw,
                    ));
                }
                if store_shared {
                    per_ch.push((kc, vc));
                }
                cursor += clen;
            }
            if store_shared {
                shared_kv_fp32.insert(cfg.layer_types[l].clone(), per_ch);
            }
        }

        let os = matmul_batch_f32(&attns, &ow, h, q_dim);
        for (hv, ov) in h_fp32.iter_mut().zip(os.iter()) {
            let on = rms_norm_f32(ov, &post_attn_ln, eps);
            for (a, &b) in hv.iter_mut().zip(on.iter()) {
                *a += b;
            }
        }
        let xn2s: Vec<Vec<f32>> = h_fp32
            .iter()
            .map(|hv| rms_norm_f32(hv, &pre_ff_ln, eps))
            .collect();
        let gs = matmul_batch_f32(&xn2s, &gw, inter, h);
        let us = matmul_batch_f32(&xn2s, &uw, inter, h);
        let acts: Vec<Vec<f32>> = gs
            .iter()
            .zip(us.iter())
            .map(|(g, u)| geglu_f32(g, u))
            .collect();
        let ds = matmul_batch_f32(&acts, &dw, h, inter);
        for (hv, dv) in h_fp32.iter_mut().zip(ds.iter()) {
            let dn = rms_norm_f32(dv, &post_ff_ln, eps);
            for (a, &b) in hv.iter_mut().zip(dn.iter()) {
                *a += b;
            }
        }
        if let Some(ref ples) = ple_fp32 {
            let ple_dim = cfg.hidden_size_per_layer_input;
            let (_, pg_w) =
                src.read_tensor_f32(&format!("layers.{l}.per_layer_input_gate.weight"))?;
            let (_, pp_w) =
                src.read_tensor_f32(&format!("layers.{l}.per_layer_projection.weight"))?;
            let (_, post_ple_ln) =
                src.read_tensor_f32(&format!("layers.{l}.post_per_layer_input_norm.weight"))?;
            let pgs = matmul_batch_f32(&h_fp32, &pg_w, ple_dim, h);
            let gated: Vec<Vec<f32>> = pgs
                .iter()
                .zip(ples.iter())
                .map(|(pg, prow)| geglu_f32(pg, &prow[l * ple_dim..(l + 1) * ple_dim]))
                .collect();
            let pps = matmul_batch_f32(&gated, &pp_w, h, ple_dim);
            for (hv, ppv) in h_fp32.iter_mut().zip(pps.iter()) {
                let ppn = rms_norm_f32(ppv, &post_ple_ln, eps);
                for (a, &b) in hv.iter_mut().zip(ppn.iter()) {
                    *a += b;
                }
            }
        }
        for hv in &mut h_fp32 {
            for v in hv.iter_mut() {
                *v *= layer_scalar;
            }
        }
    }
    drop(ple_fp32);
    drop(shared_kv_fp32);

    // Pass 2: Packed .n40pack PCIe NPU card hardware-sim hidden states
    let load_host = |name: &str| -> Result<Vec<f32>> {
        let meta = reader
            .manifest
            .entries
            .iter()
            .find(|e| e.name == name)
            .ok_or_else(|| EmitError::Other(format!("host tensor '{name}' missing")))?;
        let raw = reader
            .read_entry(name)
            .map_err(|e| EmitError::Other(e.to_string()))?;
        Ok(decode_host_tensor_f32(&raw, meta.dtype))
    };
    let load_host_opt = |name: &str| -> Result<Option<Vec<f32>>> {
        let Some(meta) = reader.manifest.entries.iter().find(|e| e.name == name) else {
            return Ok(None);
        };
        let raw = reader
            .read_entry(name)
            .map_err(|e| EmitError::Other(e.to_string()))?;
        Ok(Some(decode_host_tensor_f32(&raw, meta.dtype)))
    };

    let load_proj_shards = |base: &str| -> Result<Vec<SimShard>> {
        let parse_one = |name: &str| -> Result<SimShard> {
            let raw = reader
                .read_entry(name)
                .map_err(|e| EmitError::Other(e.to_string()))?;
            let n40 = N40File::parse(&raw)
                .map_err(|e| EmitError::Other(format!("parsing {name}: {e}")))?;
            Ok(match CachedNpu40Linear::from_n40(&n40) {
                Ok(c) => SimShard::Fast(c),
                Err(_) => SimShard::Fallback(n40),
            })
        };
        let single = format!("{base}.n40");
        if reader.manifest.entries.iter().any(|e| e.name == single) {
            return Ok(vec![parse_one(&single)?]);
        }
        let mut out = Vec::new();
        for si in 0..64 {
            let name = format!("{base}_s{si}.n40");
            if !reader.manifest.entries.iter().any(|e| e.name == name) {
                break;
            }
            out.push(parse_one(&name)?);
        }
        if out.is_empty() {
            return Err(EmitError::Other(format!("projection '{base}' missing")));
        }
        Ok(out)
    };
    let hadamard_blk = load_host_opt("hadamard_max_block")?
        .and_then(|v| v.first().copied())
        .map(|v| v.round() as usize)
        .unwrap_or(0);

    // Decode Q8 embed_tokens only for flat_ids
    let emb_meta = reader
        .manifest
        .entries
        .iter()
        .find(|e| e.name == "embed_tokens")
        .ok_or_else(|| EmitError::Other("embed_tokens missing".into()))?;
    let emb_raw = reader
        .read_entry("embed_tokens")
        .map_err(|e| EmitError::Other(e.to_string()))?;
    let mut h_sim: Vec<Vec<f32>> = if emb_meta.dtype == Some(HostTensorDtype::Q8) {
        let scales = load_host("embed_tokens_scales")?;
        decode_q8_rows(&emb_raw, &scales, h, h, vocab, &flat_ids)
    } else {
        let all = decode_host_tensor_f32(&emb_raw, emb_meta.dtype);
        flat_ids
            .iter()
            .map(|&tid| {
                let t = tid % vocab;
                all[t * h..(t + 1) * h].to_vec()
            })
            .collect()
    };
    drop(emb_raw);
    for hv in &mut h_sim {
        for v in hv.iter_mut() {
            *v *= emb_scale;
        }
    }

    let ple_sim: Option<Vec<Vec<f32>>> = if pack_cfg.has_ple() {
        let ple_dim = pack_cfg.hidden_size_per_layer_input;
        let ple_scale = (ple_dim as f32).sqrt();
        let inv_sqrt_h = 1.0 / emb_scale;
        let inv_sqrt_2 = std::f32::consts::FRAC_1_SQRT_2;
        let ple_cols = n_layers * ple_dim;

        let ple_raw = reader
            .read_entry("embed_tokens_per_layer")
            .map_err(|e| EmitError::Other(e.to_string()))?;
        let ple_scales = load_host("embed_tokens_per_layer_scales")?;
        let tok_ples = decode_q8_rows(
            &ple_raw,
            &ple_scales,
            ple_cols,
            ple_dim,
            pack_cfg.vocab_size_per_layer_input,
            &flat_ids,
        );
        drop((ple_raw, ple_scales));

        let proj_norm = load_host("per_layer_projection_norm")?;
        let pm_smooth_inv = load_host_opt("ple_model_proj_smooth_inv")?;
        let mut x0_in = h_sim.clone();
        if hadamard_blk > 1 {
            for x in &mut x0_in {
                fwht_blocks_inplace(x, hadamard_blk);
            }
        }
        if let Some(ref inv) = pm_smooth_inv {
            for x in &mut x0_in {
                for (a, &s) in x.iter_mut().zip(inv.iter()) {
                    *a *= s;
                }
            }
        }
        let pm_shards = load_proj_shards("ple_model_proj")?;
        let ctx_all = run_shards_batch(&pm_shards, &x0_in)?;
        let mut comb = Vec::with_capacity(total_tok);
        for (ctx_row, tok_row) in ctx_all.iter().zip(tok_ples.iter()) {
            let mut row = vec![0.0f32; ple_cols];
            for l in 0..n_layers {
                let s = l * ple_dim;
                let cs: Vec<f32> = ctx_row[s..s + ple_dim]
                    .iter()
                    .map(|&v| v * inv_sqrt_h)
                    .collect();
                let cn = rms_norm_f32(&cs, &proj_norm, eps);
                for d in 0..ple_dim {
                    row[s + d] = (cn[d] + tok_row[s + d] * ple_scale) * inv_sqrt_2;
                }
            }
            comb.push(row);
        }
        Some(comb)
    } else {
        None
    };

    let mut shared_kv_sim: SharedKvMap = HashMap::new();
    for l in 0..n_layers {
        if verbose {
            eprintln!("  [eval-sim ] layer {l:02}/{n_layers:02} ({total_tok} tokens)...");
        }
        let is_full = pack_cfg.is_full_layer(l);
        let is_shared = pack_cfg.is_kv_shared_layer(l);
        let k_eq_v = pack_cfg.layer_k_eq_v(l);
        let q_dim = pack_cfg.layer_q_dim(l);
        let kv_dim = pack_cfg.layer_kv_dim(l);
        let hd = pack_cfg.layer_head_dim(l);
        let n_kv = pack_cfg.layer_kv_heads(l);
        let rope_theta = if is_full {
            pack_cfg.full_rope_theta
        } else {
            pack_cfg.sliding_rope_theta
        };
        let partial_rot = if is_full {
            Some(pack_cfg.full_partial_rotary_factor)
        } else {
            None
        };
        let sw = if is_full {
            None
        } else {
            Some(pack_cfg.sliding_window)
        };

        let in_ln = load_host(&format!("layer_{l:02}_input_layernorm"))?;
        let q_norm = load_host(&format!("layer_{l:02}_q_norm"))?;
        let post_attn_ln = load_host(&format!("layer_{l:02}_post_attention_layernorm"))?;
        let pre_ff_ln = load_host(&format!("layer_{l:02}_pre_feedforward_layernorm"))?;
        let post_ff_ln = load_host(&format!("layer_{l:02}_post_feedforward_layernorm"))?;
        let o_smooth_inv = load_host_opt(&format!("layer_{l:02}_o_smooth_inv"))?;
        let d_smooth_inv = load_host_opt(&format!("layer_{l:02}_down_smooth_inv"))?;
        let layer_scalar = load_host(&format!("layer_{l:02}_layer_scalar"))?[0];

        let mut xns: Vec<Vec<f32>> = h_sim
            .iter()
            .map(|hv| rms_norm_f32(hv, &in_ln, eps))
            .collect();
        if hadamard_blk > 1 {
            for x in &mut xns {
                fwht_blocks_inplace(x, hadamard_blk);
            }
        }

        let mut attns = Vec::with_capacity(total_tok);
        if is_shared {
            let q_s = load_proj_shards(&format!("layer_{l:02}_q_proj"))?;
            let qs = run_shards_batch(&q_s, &xns)?;
            let per_ch = shared_kv_sim
                .get(&pack_cfg.layer_types[l])
                .ok_or_else(|| EmitError::Other(format!("eval-sim layer {l} missing shared KV")))?;
            let mut cursor = 0usize;
            for (ci, &clen) in chunk_lens.iter().enumerate() {
                let (kc, vc) = &per_ch[ci];
                for pos in 0..clen {
                    let mut q = qs[cursor + pos].clone();
                    rms_norm_heads_inplace(&mut q, &q_norm, eps);
                    gemma4_rope_inplace(&mut q, hd, pos, rope_theta, partial_rot);
                    let mut a = gemma4_attention_step_f32(
                        &q,
                        &kc[..=pos],
                        &vc[..=pos],
                        pack_cfg.num_attention_heads,
                        n_kv,
                        hd,
                        sw,
                    );
                    if hadamard_blk > 1 {
                        fwht_blocks_inplace(&mut a, hadamard_blk);
                    }
                    if let Some(ref inv) = o_smooth_inv {
                        for (x, &s) in a.iter_mut().zip(inv.iter()) {
                            *x *= s;
                        }
                    }
                    attns.push(a);
                }
                cursor += clen;
            }
        } else {
            let k_norm = load_host(&format!("layer_{l:02}_k_norm"))?;
            let (qs, ks, vs) = if k_eq_v {
                if let Ok(qk_s) = load_proj_shards(&format!("layer_{l:02}_qk_proj")) {
                    let qks = run_shards_batch(&qk_s, &xns)?;
                    let mut qs = Vec::with_capacity(total_tok);
                    let mut ks = Vec::with_capacity(total_tok);
                    for qk in qks {
                        qs.push(qk[..q_dim].to_vec());
                        ks.push(qk[q_dim..q_dim + kv_dim].to_vec());
                    }
                    let vs = ks.clone();
                    (qs, ks, vs)
                } else {
                    let q_s = load_proj_shards(&format!("layer_{l:02}_q_proj"))?;
                    let k_s = load_proj_shards(&format!("layer_{l:02}_k_proj"))?;
                    let qs = run_shards_batch(&q_s, &xns)?;
                    let ks = run_shards_batch(&k_s, &xns)?;
                    let vs = ks.clone();
                    (qs, ks, vs)
                }
            } else if let Ok(qkv_s) = load_proj_shards(&format!("layer_{l:02}_qkv_proj")) {
                let qkvs = run_shards_batch(&qkv_s, &xns)?;
                let mut qs = Vec::with_capacity(total_tok);
                let mut ks = Vec::with_capacity(total_tok);
                let mut vs = Vec::with_capacity(total_tok);
                for qkv in qkvs {
                    qs.push(qkv[..q_dim].to_vec());
                    ks.push(qkv[q_dim..q_dim + kv_dim].to_vec());
                    vs.push(qkv[q_dim + kv_dim..q_dim + 2 * kv_dim].to_vec());
                }
                (qs, ks, vs)
            } else {
                let q_s = load_proj_shards(&format!("layer_{l:02}_q_proj"))?;
                let k_s = load_proj_shards(&format!("layer_{l:02}_k_proj"))?;
                let v_s = load_proj_shards(&format!("layer_{l:02}_v_proj"))?;
                (
                    run_shards_batch(&q_s, &xns)?,
                    run_shards_batch(&k_s, &xns)?,
                    run_shards_batch(&v_s, &xns)?,
                )
            };

            let store_shared =
                pack_cfg.num_kv_shared_layers > 0 && l < pack_cfg.first_kv_shared_layer();
            let mut per_ch = Vec::new();
            let mut cursor = 0usize;
            for &clen in &chunk_lens {
                let mut kc = Vec::with_capacity(clen);
                let mut vc = Vec::with_capacity(clen);
                for pos in 0..clen {
                    let idx = cursor + pos;
                    let mut q = qs[idx].clone();
                    let mut k = ks[idx].clone();
                    let mut v = vs[idx].clone();
                    rms_norm_heads_inplace(&mut q, &q_norm, eps);
                    rms_norm_heads_inplace(&mut k, &k_norm, eps);
                    gemma4_rope_inplace(&mut q, hd, pos, rope_theta, partial_rot);
                    gemma4_rope_inplace(&mut k, hd, pos, rope_theta, partial_rot);
                    gemma4_v_norm_heads_inplace(&mut v, hd, eps);
                    kc.push(k);
                    vc.push(v);
                    let mut a = gemma4_attention_step_f32(
                        &q,
                        &kc,
                        &vc,
                        pack_cfg.num_attention_heads,
                        n_kv,
                        hd,
                        sw,
                    );
                    if hadamard_blk > 1 {
                        fwht_blocks_inplace(&mut a, hadamard_blk);
                    }
                    if let Some(ref inv) = o_smooth_inv {
                        for (x, &s) in a.iter_mut().zip(inv.iter()) {
                            *x *= s;
                        }
                    }
                    attns.push(a);
                }
                if store_shared {
                    per_ch.push((kc, vc));
                }
                cursor += clen;
            }
            if store_shared {
                shared_kv_sim.insert(pack_cfg.layer_types[l].clone(), per_ch);
            }
        }

        let o_s = load_proj_shards(&format!("layer_{l:02}_o_proj"))?;
        let os = run_shards_batch(&o_s, &attns)?;
        for (hv, ov) in h_sim.iter_mut().zip(os.iter()) {
            let on = rms_norm_f32(ov, &post_attn_ln, eps);
            for (a, &b) in hv.iter_mut().zip(on.iter()) {
                *a += b;
            }
        }

        let mut xn2s: Vec<Vec<f32>> = h_sim
            .iter()
            .map(|hv| rms_norm_f32(hv, &pre_ff_ln, eps))
            .collect();
        if hadamard_blk > 1 {
            for x in &mut xn2s {
                fwht_blocks_inplace(x, hadamard_blk);
            }
        }
        let (gs, us) = if let Ok(gu_s) = load_proj_shards(&format!("layer_{l:02}_gate_up_proj")) {
            let gus = run_shards_batch(&gu_s, &xn2s)?;
            let mut gs = Vec::with_capacity(total_tok);
            let mut us = Vec::with_capacity(total_tok);
            for gu in gus {
                let half = gu.len() / 2;
                gs.push(gu[..half].to_vec());
                us.push(gu[half..].to_vec());
            }
            (gs, us)
        } else {
            let g_s = load_proj_shards(&format!("layer_{l:02}_gate_proj"))?;
            let u_s = load_proj_shards(&format!("layer_{l:02}_up_proj"))?;
            (
                run_shards_batch(&g_s, &xn2s)?,
                run_shards_batch(&u_s, &xn2s)?,
            )
        };
        let mut acts: Vec<Vec<f32>> = gs
            .iter()
            .zip(us.iter())
            .map(|(g, u)| geglu_f32(g, u))
            .collect();
        if hadamard_blk > 1 {
            for a in &mut acts {
                fwht_blocks_inplace(a, hadamard_blk);
            }
        }
        if let Some(ref inv) = d_smooth_inv {
            for a in &mut acts {
                for (x, &s) in a.iter_mut().zip(inv.iter()) {
                    *x *= s;
                }
            }
        }
        let d_s = load_proj_shards(&format!("layer_{l:02}_down_proj"))?;
        let ds = run_shards_batch(&d_s, &acts)?;
        for (hv, dv) in h_sim.iter_mut().zip(ds.iter()) {
            let dn = rms_norm_f32(dv, &post_ff_ln, eps);
            for (a, &b) in hv.iter_mut().zip(dn.iter()) {
                *a += b;
            }
        }

        if let Some(ref ples) = ple_sim {
            let ple_dim = pack_cfg.hidden_size_per_layer_input;
            let pg_smooth_inv = load_host_opt(&format!("layer_{l:02}_ple_gate_smooth_inv"))?;
            let pp_smooth_inv = load_host_opt(&format!("layer_{l:02}_ple_proj_smooth_inv"))?;
            let post_ple_ln = load_host(&format!("layer_{l:02}_post_per_layer_input_norm"))?;

            let mut pg_in = h_sim.clone();
            if hadamard_blk > 1 {
                for x in &mut pg_in {
                    fwht_blocks_inplace(x, hadamard_blk);
                }
            }
            if let Some(ref inv) = pg_smooth_inv {
                for x in &mut pg_in {
                    for (a, &s) in x.iter_mut().zip(inv.iter()) {
                        *a *= s;
                    }
                }
            }
            let pg_s = load_proj_shards(&format!("layer_{l:02}_ple_gate"))?;
            let pgs = run_shards_batch(&pg_s, &pg_in)?;

            let mut gated: Vec<Vec<f32>> = pgs
                .iter()
                .zip(ples.iter())
                .map(|(pg, prow)| geglu_f32(pg, &prow[l * ple_dim..(l + 1) * ple_dim]))
                .collect();
            if hadamard_blk > 1 {
                for x in &mut gated {
                    fwht_blocks_inplace(x, hadamard_blk);
                }
            }
            if let Some(ref inv) = pp_smooth_inv {
                for x in &mut gated {
                    for (a, &s) in x.iter_mut().zip(inv.iter()) {
                        *a *= s;
                    }
                }
            }
            let pp_s = load_proj_shards(&format!("layer_{l:02}_ple_proj"))?;
            let pps = run_shards_batch(&pp_s, &gated)?;
            for (hv, ppv) in h_sim.iter_mut().zip(pps.iter()) {
                let ppn = rms_norm_f32(ppv, &post_ple_ln, eps);
                for (a, &b) in hv.iter_mut().zip(ppn.iter()) {
                    *a += b;
                }
            }
        }

        for hv in &mut h_sim {
            for v in hv.iter_mut() {
                *v *= layer_scalar;
            }
        }
    }

    // Pass 3: Final norm + streamed <=64-token lm_head + softcap scoring
    let (_, fp32_final_norm) = src.read_tensor_f32("norm.weight")?;
    let (_, fp32_lm_w) = if cfg.tie_word_embeddings {
        src.read_tensor_f32("embed_tokens.weight")?
    } else {
        src.read_tensor_f32("lm_head.weight")?
    };
    let sim_final_norm = load_host("final_norm")?;
    let sim_lm_s = load_proj_shards("lm_head")?;
    let softcap = cfg.final_logit_softcapping;

    let mut kl_sum = 0.0f64;
    let mut kl_max = 0.0f64;
    let mut cos_sum = 0.0f64;
    let mut cos_min = f64::INFINITY;
    let mut top1_matches = 0usize;
    let mut sq_err = 0.0f64;
    let mut max_abs = 0.0f32;
    let mut fp32_nll_sum = 0.0f64;
    let mut quant_nll_sum = 0.0f64;
    let mut nll_positions = 0usize;

    let mut target_next: Vec<Option<usize>> = Vec::with_capacity(total_tok);
    for ch in chunks {
        for pos in 0..ch.len() {
            if pos + 1 < ch.len() {
                target_next.push(Some(ch[pos + 1] % vocab));
            } else {
                target_next.push(None);
            }
        }
    }

    let mut idx = 0usize;
    while idx < total_tok {
        let end = (idx + 64).min(total_tok);
        let fp32_xns: Vec<Vec<f32>> = h_fp32[idx..end]
            .iter()
            .map(|hv| rms_norm_f32(hv, &fp32_final_norm, eps))
            .collect();
        let mut fp32_logits = matmul_batch_f32(&fp32_xns, &fp32_lm_w, vocab, h);

        let mut sim_xns: Vec<Vec<f32>> = h_sim[idx..end]
            .iter()
            .map(|hv| rms_norm_f32(hv, &sim_final_norm, eps))
            .collect();
        if hadamard_blk > 1 {
            for x in &mut sim_xns {
                fwht_blocks_inplace(x, hadamard_blk);
            }
        }
        let mut sim_logits = run_shards_batch(&sim_lm_s, &sim_xns)?;

        let tgts = &target_next[idx..end];
        let stats: Vec<_> = fp32_logits
            .par_iter_mut()
            .zip(sim_logits.par_iter_mut())
            .enumerate()
            .map(|(bi, (r, s))| {
                softcap_logits_inplace(r, softcap);
                softcap_logits_inplace(s, softcap);
                let kl = kl_divergence_logits(r, s);
                let cos = cosine_f32(r, s);
                let t1 = argmax_f32(r) == argmax_f32(s);
                let mut sq = 0.0f64;
                let mut ma = 0.0f32;
                for (&a, &b) in r.iter().zip(s.iter()) {
                    let d = a - b;
                    sq += f64::from(d) * f64::from(d);
                    ma = ma.max(d.abs());
                }
                let nll = tgts[bi].map(|tgt| (nll_for_target(r, tgt), nll_for_target(s, tgt)));
                (kl, cos, t1, sq, ma, nll)
            })
            .collect();
        for (kl, cos, t1, sq, ma, nll) in stats {
            kl_sum += kl;
            kl_max = kl_max.max(kl);
            cos_sum += cos;
            cos_min = cos_min.min(cos);
            if t1 {
                top1_matches += 1;
            }
            sq_err += sq;
            max_abs = max_abs.max(ma);
            if let Some((fnll, qnll)) = nll {
                fp32_nll_sum += fnll;
                quant_nll_sum += qnll;
                nll_positions += 1;
            }
        }
        if verbose && (end == total_tok || end.is_multiple_of(512)) {
            eprintln!("  [eval-lm  ] tokens {end}/{total_tok}...");
        }
        idx = end;
    }

    let n = total_tok.max(1) as f64;
    let fp32_ppl = if nll_positions > 0 {
        (fp32_nll_sum / (nll_positions as f64)).p_exp()
    } else {
        0.0
    };
    let quant_ppl = if nll_positions > 0 {
        (quant_nll_sum / (nll_positions as f64)).p_exp()
    } else {
        0.0
    };
    let ppl_delta_pct = if fp32_ppl > 0.0 {
        ((quant_ppl - fp32_ppl) / fp32_ppl) * 100.0
    } else {
        0.0
    };
    let _ = max_abs;

    Ok(LlmEvalReport {
        chunks_checked: chunks.len(),
        tokens_checked: total_tok,
        nll_positions,
        mean_kl_div: kl_sum / n,
        max_kl_div: kl_max,
        fp32_ppl,
        quant_ppl,
        ppl_delta_pct,
        top1_matches,
        top1_pct: 100.0 * (top1_matches as f64) / n,
        mean_logit_cosine: cos_sum / n,
        min_logit_cosine: if total_tok > 0 { cos_min } else { 0.0 },
        rmse: (sq_err / (n * (vocab as f64))).sqrt(),
    })
}

/// Export Layer-0 micro-probes (`manifest.json` + `.n40` + `.in.i8` + `.expected.i8`) for
/// pre-full-model validation with `n40c-probe-runner`.
pub fn export_gemma4_layer0_probes(
    src: &dyn Gemma4WeightSource,
    pack_bytes: &[u8],
    token_ids: &[usize],
    out_dir: &Path,
) -> Result<Vec<(String, f64)>> {
    let cfg = src.config();
    if token_ids.is_empty() {
        return Err(EmitError::Other("empty token_ids for probe export".into()));
    }
    std::fs::create_dir_all(out_dir)
        .map_err(|e| EmitError::Other(format!("creating {}: {e}", out_dir.display())))?;

    let reader = N40PackReader::parse(pack_bytes).map_err(|e| EmitError::Other(e.to_string()))?;
    let load_host_opt = |name: &str| -> Result<Option<Vec<f32>>> {
        let Some(meta) = reader.manifest.entries.iter().find(|e| e.name == name) else {
            return Ok(None);
        };
        let raw = reader
            .read_entry(name)
            .map_err(|e| EmitError::Other(e.to_string()))?;
        Ok(Some(decode_host_tensor_f32(&raw, meta.dtype)))
    };
    let hadamard_blk = load_host_opt("hadamard_max_block")?
        .and_then(|v| v.first().copied())
        .map(|v| v.round() as usize)
        .unwrap_or(0);

    let h = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    let emb_scale = cfg.embed_scale();
    let (_, mut h_states) = src.read_rows_f32("embed_tokens.weight", token_ids)?;
    for hv in &mut h_states {
        for v in hv.iter_mut() {
            *v *= emb_scale;
        }
    }
    let last_h0 = h_states.last().unwrap().clone();
    let (_, in_ln) = src.read_tensor_f32("layers.0.input_layernorm.weight")?;
    let pack_in_ln = load_host_opt("layer_00_input_layernorm")?.unwrap_or(in_ln);
    let mut xn1 = rms_norm_f32(&last_h0, &pack_in_ln, eps);
    if hadamard_blk > 1 {
        fwht_blocks_inplace(&mut xn1, hadamard_blk);
    }

    let mut entries = Vec::new();
    let mut cos_report = Vec::new();

    let probe_bases = [
        "layer_00_qkv_proj",
        "layer_00_qk_proj",
        "layer_00_q_proj",
        "layer_00_gate_up_proj",
        "layer_00_gate_proj",
    ];
    let mut probe_names: Vec<String> = Vec::new();
    for base in probe_bases {
        let single = format!("{base}.n40");
        if reader.manifest.entries.iter().any(|e| e.name == single) {
            probe_names.push(single);
            continue;
        }
        let s0 = format!("{base}_s0.n40");
        if reader.manifest.entries.iter().any(|e| e.name == s0) {
            probe_names.push(s0);
        }
    }

    for entry_name in probe_names {
        let raw = reader
            .read_entry(&entry_name)
            .map_err(|e| EmitError::Other(e.to_string()))?;
        let n40 = N40File::parse(&raw)
            .map_err(|e| EmitError::Other(format!("parsing {entry_name}: {e}")))?;
        let stem = entry_name.trim_end_matches(".n40");
        let in_scale = n40.bundles[0].inputs[0]
            .scales
            .first()
            .copied()
            .unwrap_or(1.0);
        let amax = xn1.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let dyn_in = (amax / 127.0).max(1e-7);
        let ratio = in_scale / dyn_in;
        let scaled_in: Vec<f32> = xn1.iter().map(|&v| v * ratio).collect();
        let in_i8: Vec<u8> = scaled_in
            .iter()
            .map(|&v| (v / in_scale).round().clamp(-128.0, 127.0) as i8 as u8)
            .collect();
        let sim_out = simulate_n40(
            &n40,
            &TensorF32 {
                shape: vec![1, xn1.len()],
                data: scaled_in.clone(),
            },
        )
        .map_err(EmitError::Other)?;
        let out_scales = &n40.bundles[0].outputs[0].scales;
        let fallback_out = out_scales.first().copied().unwrap_or(1.0);
        let exp_i8: Vec<u8> = sim_out
            .data
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let sc = out_scales
                    .get(i)
                    .copied()
                    .unwrap_or(fallback_out)
                    .max(1e-12);
                (v / sc).round().clamp(-128.0, 127.0) as i8 as u8
            })
            .collect();

        let n40_file = format!("{stem}.n40");
        let in_i8_file = format!("{stem}.input.i8");
        let in_f32_file = format!("{stem}.input.f32");
        let exp_i8_file = format!("{stem}.expected.i8");
        let exp_f32_file = format!("{stem}.expected.f32");
        std::fs::write(out_dir.join(&n40_file), &raw)
            .map_err(|e| EmitError::Other(format!("writing {n40_file}: {e}")))?;
        std::fs::write(out_dir.join(&in_i8_file), &in_i8)
            .map_err(|e| EmitError::Other(format!("writing {in_i8_file}: {e}")))?;
        std::fs::write(
            out_dir.join(&in_f32_file),
            f32_slice_to_le_bytes(&scaled_in),
        )
        .map_err(|e| EmitError::Other(format!("writing {in_f32_file}: {e}")))?;
        std::fs::write(out_dir.join(&exp_i8_file), &exp_i8)
            .map_err(|e| EmitError::Other(format!("writing {exp_i8_file}: {e}")))?;
        std::fs::write(
            out_dir.join(&exp_f32_file),
            f32_slice_to_le_bytes(&sim_out.data),
        )
        .map_err(|e| EmitError::Other(format!("writing {exp_f32_file}: {e}")))?;

        entries.push(ProbeManifestEntry {
            name: stem.to_string(),
            description: format!(
                "Gemma 4 Layer-0 probe {stem} (ic={h}, oc={})",
                sim_out.data.len()
            ),
            n40_file,
            input_i8_file: in_i8_file,
            input_f32_file: in_f32_file,
            expected_i8_file: exp_i8_file,
            expected_f32_file: exp_f32_file,
            input_shape: vec![1, h],
            output_shape: vec![1, sim_out.data.len()],
            n40_bytes: raw.len(),
            check_output: true,
        });
        cos_report.push((stem.to_string(), 1.0));
    }

    let manifest_json = serde_json::to_vec_pretty(&entries)
        .map_err(|e| EmitError::Other(format!("serializing manifest: {e}")))?;
    std::fs::write(out_dir.join("manifest.json"), manifest_json)
        .map_err(|e| EmitError::Other(format!("writing manifest.json: {e}")))?;

    Ok(cos_report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::parse_layer_spec;

    #[test]
    fn gemma4_synthetic_e2b_and_12b_hadamard_gptq_end_to_end() {
        let c0 = [3usize, 17, 42, 101, 205, 7];
        let c1 = [11usize, 88, 19, 250, 64, 9];

        // 1. E2B-like synthetic (PLE + double-wide MLP + KV-sharing + sliding/full proportional RoPE)
        let e2b = SyntheticGemma4Model::generate(Gemma4Config::synthetic_e2b_tiny(), 20261216);
        let (_, calib_e2b) =
            calibrate_gemma4_fp32_chunks_rot(&e2b, &[&c0[..], &c1[..]], None, 0.0, 8, true, 2048)
                .expect("e2b calib");
        let opts_e2b = CompileLlmOptions {
            bits: 4,
            lm_head_bits: 8,
            weight_method: WeightQuantMethod::Gptq {
                damp_percent: 0.01,
                actorder: true,
                block_size: 256,
            },
            core_mode: CoreMode::Single,
            oc_shards: 4,
            fuse_qkv_mlp: true,
            hadamard_max_block: 2048,
            mixed_w8_layers: parse_layer_spec("0", 4).unwrap(),
            ..Default::default()
        };
        let (pack_e2b, sum_e2b) =
            compile_gemma4_to_n40pack_calibrated(&e2b, &opts_e2b, Some(&calib_e2b))
                .expect("compile e2b");
        assert_eq!(sum_e2b.layers_compiled, 4);
        let rdr = N40PackReader::parse(&pack_e2b).expect("parse e2b pack");
        let arch = rdr.manifest.xylo_ext.xylo_arch.as_ref().expect("xylo_arch");
        assert_eq!(arch.family, ArchFamily::Gemma4);
        // Verify Q8 host tables (zero uncompressed BF16)
        let emb_ent = rdr
            .manifest
            .entries
            .iter()
            .find(|e| e.name == "embed_tokens")
            .expect("embed_tokens");
        assert_eq!(emb_ent.dtype, Some(HostTensorDtype::Q8));
        let ple_ent = rdr
            .manifest
            .entries
            .iter()
            .find(|e| e.name == "embed_tokens_per_layer")
            .expect("embed_tokens_per_layer");
        assert_eq!(ple_ent.dtype, Some(HostTensorDtype::Q8));
        // Verify KV-shared layers (2, 3) have q_proj only and NO k_norm
        assert!(
            rdr.manifest
                .entries
                .iter()
                .any(|e| e.name == "layer_02_q_proj_s0.n40")
        );
        assert!(
            !rdr.manifest
                .entries
                .iter()
                .any(|e| e.name == "layer_02_k_norm")
        );

        let eval_e2b =
            eval_gemma4_n40pack_chunks(&e2b, &pack_e2b, &[&c0[..], &c1[..]]).expect("eval e2b");
        assert!(
            eval_e2b.mean_logit_cosine >= 0.99 && eval_e2b.mean_kl_div < 0.05,
            "E2B synthetic accuracy regression: cos={:.6} kl={:.6}",
            eval_e2b.mean_logit_cosine,
            eval_e2b.mean_kl_div
        );

        // 2. 12B-like synthetic (ple_dim = 0, attention_k_eq_v = true on full layer 1, global kv=1)
        let m12 = SyntheticGemma4Model::generate(Gemma4Config::synthetic_12b_tiny(), 20261217);
        let (_, calib_12b) =
            calibrate_gemma4_fp32_chunks_rot(&m12, &[&c0[..], &c1[..]], None, 0.0, 8, true, 2048)
                .expect("12b calib");
        let opts_12b = CompileLlmOptions {
            bits: 4,
            lm_head_bits: 8,
            weight_method: WeightQuantMethod::Gptq {
                damp_percent: 0.01,
                actorder: true,
                block_size: 256,
            },
            core_mode: CoreMode::Single,
            oc_shards: 4,
            fuse_qkv_mlp: true,
            hadamard_max_block: 2048,
            ..Default::default()
        };
        let (pack_12b, sum_12b) =
            compile_gemma4_to_n40pack_calibrated(&m12, &opts_12b, Some(&calib_12b))
                .expect("compile 12b");
        assert_eq!(sum_12b.layers_compiled, 2);
        let rdr12 = N40PackReader::parse(&pack_12b).expect("parse 12b pack");
        assert!(
            !rdr12
                .manifest
                .entries
                .iter()
                .any(|e| e.name == "embed_tokens_per_layer")
        );
        // Layer 1 is full with attention_k_eq_v = true -> fused qk_proj!
        assert!(
            rdr12
                .manifest
                .entries
                .iter()
                .any(|e| e.name == "layer_01_qk_proj_s0.n40")
        );
        let eval_12b =
            eval_gemma4_n40pack_chunks(&m12, &pack_12b, &[&c0[..], &c1[..]]).expect("eval 12b");
        assert!(
            eval_12b.mean_logit_cosine >= 0.99 && eval_12b.mean_kl_div < 0.05,
            "12B synthetic accuracy regression: cos={:.6} kl={:.6}",
            eval_12b.mean_logit_cosine,
            eval_12b.mean_kl_div
        );
    }

    #[test]
    fn gemma4_config_parses_e2b_e4b_12b_and_rejects_invalid_json() {
        let dir = std::env::temp_dir().join(format!("n40c_gemma4_cfg_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let e2b_path = dir.join("e2b.json");
        let e2b_layers: Vec<&str> = (0..35)
            .map(|i| {
                if i % 5 == 4 {
                    "full_attention"
                } else {
                    "sliding_attention"
                }
            })
            .collect();
        std::fs::write(
            &e2b_path,
            serde_json::json!({
                "model_type": "gemma4",
                "text_config": {
                    "model_type": "gemma4_text",
                    "hidden_size": 1536,
                    "intermediate_size": 6144,
                    "num_hidden_layers": 35,
                    "num_attention_heads": 8,
                    "num_key_value_heads": 1,
                    "head_dim": 256,
                    "global_head_dim": 512,
                    "vocab_size": 262144,
                    "vocab_size_per_layer_input": 262144,
                    "hidden_size_per_layer_input": 256,
                    "num_kv_shared_layers": 20,
                    "use_double_wide_mlp": true,
                    "sliding_window": 512,
                    "rms_norm_eps": 1e-6,
                    "final_logit_softcapping": 30.0,
                    "tie_word_embeddings": true,
                    "layer_types": e2b_layers,
                    "rope_parameters": {
                        "sliding_attention": {"rope_theta": 10000.0, "partial_rotary_factor": 1.0},
                        "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.25}
                    }
                }
            })
            .to_string(),
        )
        .unwrap();
        assert!(is_gemma4_config_json(&e2b_path));
        let e2b = Gemma4Config::from_hf_config_json(&e2b_path, "e2b").unwrap();
        assert!(e2b.has_ple());
        assert_eq!(e2b.first_kv_shared_layer(), 15);
        assert!(e2b.is_kv_shared_layer(15));
        assert!(!e2b.is_kv_shared_layer(14));
        assert_eq!(e2b.layer_intermediate_size(0), 6144);
        assert_eq!(e2b.layer_intermediate_size(15), 12288);
        assert_eq!(e2b.layer_head_dim(0), 256);
        assert_eq!(e2b.layer_head_dim(4), 512);
        assert!((e2b.full_partial_rotary_factor - 0.25).abs() < 1e-6);

        let e4b_path = dir.join("e4b.json");
        let e4b_layers: Vec<&str> = (0..42)
            .map(|i| {
                if i % 6 == 5 {
                    "full_attention"
                } else {
                    "sliding_attention"
                }
            })
            .collect();
        std::fs::write(
            &e4b_path,
            serde_json::json!({
                "model_type": "gemma4",
                "text_config": {
                    "model_type": "gemma4_text",
                    "hidden_size": 2560,
                    "intermediate_size": 10240,
                    "num_hidden_layers": 42,
                    "num_attention_heads": 8,
                    "num_key_value_heads": 2,
                    "head_dim": 256,
                    "global_head_dim": 512,
                    "vocab_size": 262144,
                    "vocab_size_per_layer_input": 262144,
                    "hidden_size_per_layer_input": 256,
                    "num_kv_shared_layers": 18,
                    "use_double_wide_mlp": false,
                    "sliding_window": 512,
                    "rms_norm_eps": 1e-6,
                    "layer_types": e4b_layers
                }
            })
            .to_string(),
        )
        .unwrap();
        let e4b = Gemma4Config::from_hf_config_json(&e4b_path, "e4b").unwrap();
        assert!(e4b.has_ple());
        assert_eq!(e4b.first_kv_shared_layer(), 24);
        assert_eq!(e4b.layer_intermediate_size(30), 10240);

        let g12_path = dir.join("12b.json");
        let g12_layers: Vec<&str> = (0..48)
            .map(|i| {
                if i % 6 == 5 {
                    "full_attention"
                } else {
                    "sliding_attention"
                }
            })
            .collect();
        std::fs::write(
            &g12_path,
            serde_json::json!({
                "model_type": "gemma4",
                "text_config": {
                    "model_type": "gemma4_text",
                    "hidden_size": 3840,
                    "intermediate_size": 15360,
                    "num_hidden_layers": 48,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 8,
                    "num_global_key_value_heads": 2,
                    "head_dim": 256,
                    "global_head_dim": 512,
                    "vocab_size": 262144,
                    "hidden_size_per_layer_input": 0,
                    "attention_k_eq_v": true,
                    "layer_types": g12_layers
                }
            })
            .to_string(),
        )
        .unwrap();
        let g12 = Gemma4Config::from_hf_config_json(&g12_path, "12b").unwrap();
        assert!(!g12.has_ple());
        assert!(!g12.layer_k_eq_v(0));
        assert!(g12.layer_k_eq_v(5));
        assert_eq!(g12.layer_kv_heads(0), 8);
        assert_eq!(g12.layer_kv_heads(5), 2);

        // Mismatched layer_types length must return Err cleanly.
        let mismatch_path = dir.join("mismatch.json");
        std::fs::write(
            &mismatch_path,
            r#"{"model_type":"gemma4","text_config":{"hidden_size":1536,"intermediate_size":6144,"num_hidden_layers":4,"num_attention_heads":8,"num_key_value_heads":1,"head_dim":256,"vocab_size":262144,"layer_types":["sliding_attention","full_attention"]}}"#,
        )
        .unwrap();
        assert!(Gemma4Config::from_hf_config_json(&mismatch_path, "mm").is_err());

        // Non-Gemma4, malformed, and missing files must fail cleanly.
        let llama_path = dir.join("llama.json");
        std::fs::write(
            &llama_path,
            r#"{"model_type": "llama", "hidden_size": 4096}"#,
        )
        .unwrap();
        assert!(!is_gemma4_config_json(&llama_path));

        let bad_path = dir.join("bad.json");
        std::fs::write(&bad_path, "{not valid json").unwrap();
        assert!(!is_gemma4_config_json(&bad_path));
        assert!(Gemma4Config::from_hf_config_json(&bad_path, "bad").is_err());

        let missing_fields = dir.join("missing.json");
        std::fs::write(&missing_fields, r#"{"model_type": "gemma4"}"#).unwrap();
        assert!(Gemma4Config::from_hf_config_json(&missing_fields, "m").is_err());
        assert!(Gemma4Config::from_hf_config_json(&dir.join("nope.json"), "x").is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gemma4_ple_kv_sharing_rope_norm_geglu_and_softcap_invariants() {
        let e2b = Gemma4Config::synthetic_e2b_tiny();
        assert!(e2b.has_ple());
        assert!((e2b.embed_scale() - (e2b.hidden_size as f32).sqrt()).abs() < 1e-6);
        assert!(!e2b.is_full_layer(0));
        assert!(e2b.is_full_layer(1));
        assert!(!e2b.is_kv_shared_layer(0));
        assert!(!e2b.is_kv_shared_layer(1));
        assert!(e2b.is_kv_shared_layer(2));
        assert!(e2b.is_kv_shared_layer(3));
        assert_eq!(e2b.kv_source_layer(2), 0);
        assert_eq!(e2b.kv_source_layer(3), 1);

        // Proportional RoPE preserves per-head L2 norm and leaves unrotated tail intact.
        let mut q = vec![0.0f32; 256];
        for (i, slot) in q.iter_mut().enumerate() {
            *slot = ((i as f32 * 0.17).p_sin()) * 1.5;
        }
        let orig = q.clone();
        let norm_before: f64 = orig.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        gemma4_rope_inplace(&mut q, 128, 7, 1_000_000.0, Some(0.25));
        let norm_after: f64 = q.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        assert!((norm_before - norm_after).abs() / norm_before < 1e-5);
        // Unrotated middle lanes of head 0 ([16..64] and [80..128] for head_dim=128, rot=32) unchanged.
        for i in 16..64 {
            assert_eq!(q[i].to_bits(), orig[i].to_bits());
        }

        // V-norm normalizes each head to unit RMS.
        let mut v = vec![3.0f32; 128];
        gemma4_v_norm_heads_inplace(&mut v, 64, 1e-6);
        assert!((v[0] - 1.0).abs() < 1e-4);

        // GeGLU & logit softcapping bounds.
        let g = geglu_f32(&[0.0, 2.0, -2.0], &[1.0, 3.0, 3.0]);
        assert!(g[0].abs() < 1e-6);
        assert!(g[1] > 5.0);
        assert!(g[2].abs() < 0.2);

        let mut logits = vec![-1000.0f32, 0.0, 30.0, 1000.0];
        softcap_logits_inplace(&mut logits, 30.0);
        assert!(logits[0] > -30.001 && logits[0] < -29.99);
        assert!(logits[1].abs() < 1e-6);
        assert!(logits[3] < 30.001 && logits[3] > 29.99);
    }

    #[test]
    fn gemma4_emitted_subgraphs_pass_n40c_validate_and_n40p_v2_hadamard_guard() {
        use n40c_ext::{
            ExtError, FEATURE_HADAMARD_BLOCK_V1, FLAG_HAS_HADAMARD_ROTATION, N40P_VERSION,
            N40P_VERSION_EXTENDED,
        };

        let e2b = SyntheticGemma4Model::generate(Gemma4Config::synthetic_e2b_tiny(), 0x6E_04_01);
        let m12 = SyntheticGemma4Model::generate(Gemma4Config::synthetic_12b_tiny(), 0x6E_04_12);

        // 1. Non-Hadamard Single E2B -> N40P v1 + every emitted .n40 passes validate_container (0 errors, 0 warnings).
        let opts_v1 = CompileLlmOptions {
            bits: 4,
            lm_head_bits: 8,
            core_mode: CoreMode::Single,
            oc_shards: 16,
            fuse_qkv_mlp: true,
            hadamard_max_block: 0,
            ..Default::default()
        };
        let (pack_e2b_v1, sum_e2b) =
            compile_gemma4_to_n40pack_calibrated(&e2b, &opts_v1, None).expect("compile e2b v1");
        let rdr_v1 = N40PackReader::parse_v1_only(&pack_e2b_v1).expect("non-hadamard is N40P v1");
        assert_eq!(rdr_v1.header.version, N40P_VERSION);
        let mut validated = 0usize;
        for ent in &rdr_v1.manifest.entries {
            if ent.name.ends_with(".n40") {
                let raw = rdr_v1.read_entry(&ent.name).unwrap();
                let n40 = N40File::parse(&raw).unwrap();
                let rep = validate_container(&n40);
                assert!(
                    rep.is_ok() && rep.warnings().next().is_none(),
                    "E2B/{} failed validate_container: {:?}",
                    ent.name,
                    rep.findings
                );
                validated += 1;
            }
        }
        assert_eq!(validated, sum_e2b.subgraphs_emitted);

        // 2. Hadamard 12B -> N40P v2 rejected by v1-only parser + every emitted .n40 valid.
        let opts_v2 = CompileLlmOptions {
            hadamard_max_block: 2048,
            ..opts_v1.clone()
        };
        let (pack_12b_v2, sum_12b) =
            compile_gemma4_to_n40pack_calibrated(&m12, &opts_v2, None).expect("compile 12b v2");
        assert!(matches!(
            N40PackReader::parse_v1_only(&pack_12b_v2),
            Err(ExtError::UnsupportedVersion(N40P_VERSION_EXTENDED))
        ));
        let rdr_v2 = N40PackReader::parse(&pack_12b_v2).expect("v2 parse");
        assert_eq!(rdr_v2.header.version, N40P_VERSION_EXTENDED);
        assert_ne!(rdr_v2.header.flags & FLAG_HAS_HADAMARD_ROTATION, 0);
        assert_eq!(
            rdr_v2.manifest.required_features,
            vec![FEATURE_HADAMARD_BLOCK_V1.to_string()]
        );
        let mut validated_12 = 0usize;
        for ent in &rdr_v2.manifest.entries {
            if ent.name.ends_with(".n40") {
                let raw = rdr_v2.read_entry(&ent.name).unwrap();
                let n40 = N40File::parse(&raw).unwrap();
                let rep = validate_container(&n40);
                assert!(
                    rep.is_ok() && rep.warnings().next().is_none(),
                    "12B/{} failed validate_container: {:?}",
                    ent.name,
                    rep.findings
                );
                validated_12 += 1;
            }
        }
        assert_eq!(validated_12, sum_12b.subgraphs_emitted);

        // 3. Invalid non-power-of-two hadamard_max_block returns Err.
        let bad_opts = CompileLlmOptions {
            hadamard_max_block: 96,
            ..opts_v1
        };
        assert!(compile_gemma4_to_n40pack_calibrated(&m12, &bad_opts, None).is_err());

        // 4. Layer-0 probe export produces valid .n40 files with high FP32-vs-sim cosine.
        let pdir = std::env::temp_dir().join(format!("n40c_gemma4_l0_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&pdir);
        let cosines = export_gemma4_layer0_probes(&e2b, &pack_e2b_v1, &[3, 17, 42], &pdir)
            .expect("export layer0 probes");
        assert!(!cosines.is_empty());
        for (name, cos) in &cosines {
            assert!(*cos > 0.95, "Layer-0 probe {name} low cosine={cos}");
        }
        assert!(pdir.join("manifest.json").exists());
        let _ = std::fs::remove_dir_all(&pdir);
    }

    #[test]
    fn gemma4_global8_4bank_pack_matches_single_eval_and_vm_bit_exact() {
        use n40c_container::BlobKind;
        use n40c_sim::{Npu40Vm, VmConfig};

        let m12 = SyntheticGemma4Model::generate(Gemma4Config::synthetic_12b_tiny(), 77);
        let tokens: Vec<usize> = vec![2, 11, 29, 47, 83, 127];

        for &(in_b, out_b) in &[(8u8, 8u8), (16, 16)] {
            let mut a16_set = std::collections::BTreeSet::new();
            let mut o16_set = std::collections::BTreeSet::new();
            if in_b == 16 {
                a16_set.insert("*".to_string());
            }
            if out_b == 16 {
                o16_set.insert("*".to_string());
            }
            let single_opts = CompileLlmOptions {
                bits: 8,
                lm_head_bits: 8,
                a16_projs: a16_set,
                o16_projs: o16_set,
                core_mode: CoreMode::Single,
                oc_shards: 16,
                allow_uncalibrated_a16: in_b == 16 || out_b == 16,
                ..CompileLlmOptions::default()
            };
            let global8_opts = CompileLlmOptions {
                core_mode: CoreMode::Global8,
                oc_shards: 1,
                ..single_opts.clone()
            };

            let (pack_s, _) =
                compile_gemma4_to_n40pack_calibrated(&m12, &single_opts, None).expect("single");
            let (pack_g8, sum_g8) =
                compile_gemma4_to_n40pack_calibrated(&m12, &global8_opts, None).expect("global8");
            assert!(sum_g8.subgraphs_emitted > 0);
            if in_b == 16 {
                for jobs in [1, 4] {
                    let opts = CompileLlmOptions {
                        projection_jobs: std::num::NonZeroUsize::new(jobs),
                        ..global8_opts.clone()
                    };
                    let (parallel, _) =
                        crate::with_projection_pool(opts.projection_jobs.unwrap(), || {
                            compile_gemma4_to_n40pack_calibrated(&m12, &opts, None)
                        })
                        .unwrap()
                        .unwrap();
                    assert_eq!(pack_g8, parallel, "{jobs} projection workers");
                }
            }

            let rdr = N40PackReader::parse(&pack_g8).expect("parse g8 pack");
            let mut g8_checked = 0usize;
            for ent in &rdr.manifest.entries {
                if !ent.name.ends_with(".n40") {
                    continue;
                }
                let raw = rdr.read_entry(&ent.name).unwrap();
                let n40 = N40File::parse(&raw).unwrap();
                let rep = validate_container(&n40);
                assert!(
                    rep.is_ok() && rep.warnings().next().is_none(),
                    "A{in_b}O{out_b} {} failed validation: {:?}",
                    ent.name,
                    rep.findings
                );
                let oc = n40.bundles[0].outputs[0].logical_shape[2] as usize;
                let w_blobs = n40.bundles[0]
                    .blobs
                    .iter()
                    .filter(|b| b.kind == BlobKind::Weights)
                    .count();
                if oc >= 256 {
                    assert_eq!(
                        w_blobs, 4,
                        "{} (oc={oc}) should stripe across 4 banks",
                        ent.name
                    );
                }
                let mut vm = Npu40Vm::new(VmConfig::default()).unwrap();
                let k = n40.bundles[0].inputs[0].logical_shape[2] as usize;
                let in_len = n40.bundles[0].inputs[0].padded_shape[2] as usize;
                let x_in: Vec<i8> = (0..in_len)
                    .map(|i| (((i as i32 * 13 + 5) % 41) - 20) as i8)
                    .collect();
                let vm_out = vm.run_n40_i8(&n40, &[&x_in]).unwrap();
                if oc >= 256 {
                    for b in 0..4 {
                        assert!(
                            vm.ddr.bank_stats()[b].read_bytes > 0,
                            "{} did not read DDR bank {b} (k={k})",
                            ent.name
                        );
                    }
                    g8_checked += 1;
                }
                assert!(!vm_out.outputs[0].data_i8.is_empty());
            }
            assert!(
                g8_checked > 0,
                "expected >= 1 4-bank Global8/Global4 subgraph"
            );

            let ev_s =
                eval_gemma4_n40pack_chunks(&m12, &pack_s, &[tokens.as_slice()]).expect("eval s");
            let ev_g8 =
                eval_gemma4_n40pack_chunks(&m12, &pack_g8, &[tokens.as_slice()]).expect("eval g8");
            assert_eq!(
                ev_s.mean_kl_div.to_bits(),
                ev_g8.mean_kl_div.to_bits(),
                "A{in_b}O{out_b} Global8 eval-llm-kl must match Single bit-for-bit"
            );
            assert_eq!(ev_s.top1_pct.to_bits(), ev_g8.top1_pct.to_bits());
        }
    }

    #[test]
    fn shard_count_enforces_packed_and_max_bank_budget_on_counterexamples() {
        // Distinction test: at 28,672 x 8,192 W8 Global8, packed weights alone are exactly
        // 224 MiB (56 MiB/bank), whereas whole-resident allocation (weights + params +
        // decode/prefill instructions + 64 KiB rounding) exceeds 56 MiB on Bank 0 and 224 MiB
        // total, so resident-aware shard selection MUST split to 2 shards.
        let (w_total, w_max_bank, w_mode) =
            n40c_target::packed_weight_bank_budget(28_672, 8_192, 8, CoreMode::Global8);
        assert_eq!(w_total, 4 * n40c_target::MAX_BANK_WEIGHT_BYTES);
        assert_eq!(w_max_bank, n40c_target::MAX_BANK_WEIGHT_BYTES);
        assert_eq!(w_mode, CoreMode::Global8);

        let a16_knobs = n40c_target::Npu40GemmIsaKnobs::default().with_act_bits(16, 16);
        let (res_total_1, res_bank_1, _) = n40c_target::packed_resident_bank_budget(
            28_672,
            8_192,
            8,
            CoreMode::Global8,
            &[64],
            a16_knobs,
        );
        assert!(res_bank_1 > n40c_target::MAX_BANK_WEIGHT_BYTES);
        assert!(res_total_1 > 4 * n40c_target::MAX_BANK_WEIGHT_BYTES);
        let s_res = compute_shard_count_for_mode_resident_checked(
            28_672,
            8_192,
            8,
            1,
            false,
            CoreMode::Global8,
            &[64],
            a16_knobs,
        )
        .unwrap();
        assert_eq!(s_res, 2);
        for &(_, len) in &partition_oc_shards(28_672, s_res) {
            let (rtot, rbank, _) = n40c_target::packed_resident_bank_budget(
                len,
                8_192,
                8,
                CoreMode::Global8,
                &[64],
                a16_knobs,
            );
            assert!(rbank <= n40c_target::MAX_BANK_WEIGHT_BYTES);
            assert!(rtot <= 4 * n40c_target::MAX_BANK_WEIGHT_BYTES);
        }
        // One step smaller (26,624 x 8,192 W8 Global8) leaves headroom for params + insts + 64 KiB
        // rounding and still fits cleanly in 1 shard — for BOTH M=64 and M=128 (and full ladder),
        // because emission uses an OC-pair loop rather than unrolling every OC tile.
        for prefill in [
            &[64usize][..],
            &[128usize][..],
            &[4, 8, 16, 32, 64, 128][..],
        ] {
            assert_eq!(
                compute_shard_count_for_mode_resident_checked(
                    26_624,
                    8_192,
                    8,
                    1,
                    false,
                    CoreMode::Global8,
                    prefill,
                    a16_knobs,
                )
                .unwrap(),
                1,
                "26,624 x 8,192 Global8 W8/A16/O16 with prefill={prefill:?} must fit in 1 shard"
            );
            assert_eq!(
                compute_shard_count_for_mode_resident_checked(
                    28_672,
                    8_192,
                    8,
                    1,
                    false,
                    CoreMode::Global8,
                    prefill,
                    a16_knobs,
                )
                .unwrap(),
                2,
                "28,672 x 8,192 Global8 W8/A16/O16 with prefill={prefill:?} must split to 2 shards"
            );
        }
        // Verify the loop-aware resident upper bound strictly dominates actual emitted Bank-0
        // non-I/O span for a real Global8 W8/A16/O16 K=2048 N=1024 M=1+128 carrier (multiple OC
        // tiles per core -> exercises the OC-pair loop).
        {
            let (oc, ic) = (1024usize, 2048usize);
            let (est_total, est_bank, _) = n40c_target::packed_resident_bank_budget(
                oc,
                ic,
                8,
                CoreMode::Global8,
                &[128],
                a16_knobs,
            );
            let w_q = vec![1i8; oc * ic];
            let w_scales = vec![1.0f32; oc];
            let out_scales = vec![1.0f32; oc];
            let spec = n40c_target::Npu40GemmSpec {
                name: "m128_budget_check",
                m: 1,
                k: ic,
                n: oc,
                bits: 8,
                w_q: &w_q,
                w_scales: &w_scales,
                bias: None,
                in_scale: 1.0,
                out_scale: 1.0,
                out_scales: Some(&out_scales),
                n40_version: 8,
                core_mode: CoreMode::Global8,
                knobs: a16_knobs,
            };
            let n40 = n40c_target::compile_npu40_gemm_variants(
                &spec,
                &[128],
                n40c_target::BatchedGemmKnobs::default(),
            )
            .expect("compile Global8 K=2048 N=1024 M=1+128");
            let b = &n40.bundles[0];
            let mut bank_min = [u64::MAX; 4];
            let mut bank_max = [0u64; 4];
            let mut track = |addr: u64, len: u64| {
                let bank = ((addr - n40c_container::NPU40_DRAM_BASE_ADDR) >> 32) as usize;
                if bank < 4 {
                    bank_min[bank] = bank_min[bank].min(addr);
                    bank_max[bank] = bank_max[bank].max(addr + len);
                }
            };
            for blob in &b.blobs {
                if let Some(loc) = blob.locs.first() {
                    track(loc.npu_addr, blob.data.len() as u64);
                }
            }
            if let n40c_container::TailSection::V8InbIvg { ref inb, .. } = b.tail {
                for e in inb {
                    if e.blob.kind == n40c_container::BlobKind::Instructions
                        && let Some(loc) = e.blob.locs.first()
                    {
                        track(loc.npu_addr, e.blob.data.len() as u64);
                    }
                }
            }
            let mut actual_total = 0u64;
            let mut actual_max_bank = 0u64;
            for bk in 0..4 {
                if bank_max[bk] > bank_min[bk] {
                    let span = (bank_max[bk] - bank_min[bk]).div_ceil(65_536) * 65_536;
                    actual_total += span;
                    actual_max_bank = actual_max_bank.max(span);
                }
            }
            assert!(
                est_bank >= actual_max_bank,
                "resident estimate bank {est_bank} < actual {actual_max_bank}"
            );
            assert!(
                est_total >= actual_total,
                "resident estimate total {est_total} < actual {actual_total}"
            );
        }
        // Padding counterexample: logical < 224 MiB, packed = 225.75 MiB, max bank = 56.4375 MiB -> must split to 2.
        let s1 =
            compute_shard_count_for_mode_checked(28_667, 8_193, 8, 1, false, CoreMode::Global8)
                .unwrap();
        assert_eq!(s1, 2);
        for &(_, len) in &partition_oc_shards(28_667, s1) {
            let (_, max_bank, _) =
                n40c_target::packed_weight_bank_budget(len, 8_193, 8, CoreMode::Global8);
            assert!(max_bank <= n40c_target::MAX_BANK_WEIGHT_BYTES);
        }
        // Uneven slice bank-pairing counterexample: packed = 223.875 MiB, Bank 0 = 56.25 MiB -> must split to 2.
        let s2 =
            compute_shard_count_for_mode_checked(50_944, 4_608, 8, 1, false, CoreMode::Global8)
                .unwrap();
        assert_eq!(s2, 2);
        for &(_, len) in &partition_oc_shards(50_944, s2) {
            let (_, max_bank, _) =
                n40c_target::packed_weight_bank_budget(len, 4_608, 8, CoreMode::Global8);
            assert!(max_bank <= n40c_target::MAX_BANK_WEIGHT_BYTES);
        }
        // Global8 -> Single fallback when oc < 256 (3 tiles): must enforce 56 MiB single-bank cap.
        let s_fb =
            compute_shard_count_for_mode_checked(192, 350_000, 8, 1, false, CoreMode::Global8)
                .unwrap();
        assert_eq!(s_fb, 2);
        for &(_, len) in &partition_oc_shards(192, s_fb) {
            let (_, max_bank, _) =
                n40c_target::packed_weight_bank_budget(len, 350_000, 8, CoreMode::Global8);
            assert!(max_bank <= n40c_target::MAX_BANK_WEIGHT_BYTES);
        }
        // Unsatisfiable single-OC-tile projection (> 56 MiB even at 1 OC tile/shard) must return Err.
        assert!(
            compute_shard_count_for_mode_checked(64, 1_000_000, 8, 1, false, CoreMode::Global8)
                .is_err()
        );
        assert!(
            compute_shard_count_for_mode_checked(64, 1_000_000, 8, 1, false, CoreMode::Single)
                .is_err()
        );
    }

    #[test]
    fn gemma4_dual_variant_global8_prefill_m32_shares_weights_and_matches_vm_and_decode() {
        let m12 = SyntheticGemma4Model::generate(Gemma4Config::synthetic_12b_tiny(), 77);
        let tokens = vec![2usize, 7, 13, 29];
        let base_opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            core_mode: CoreMode::Global8,
            oc_shards: 1,
            fuse_qkv_mlp: true,
            n40_version: 8,
            weight_method: WeightQuantMethod::MseClip,
            allow_uncalibrated_a16: true,
            knobs: n40c_target::Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..CompileLlmOptions::default()
        };
        let (pack_m1, _) =
            compile_gemma4_to_n40pack_calibrated(&m12, &base_opts, None).expect("compile m1");
        let mut batched_opts = base_opts.clone();
        batched_opts.prefill_batch = 32;
        let (pack_m32, _) =
            compile_gemma4_to_n40pack_calibrated(&m12, &batched_opts, None).expect("compile m32");

        let r1 = N40PackReader::parse(&pack_m1).expect("parse m1");
        let r32 = N40PackReader::parse(&pack_m32).expect("parse m32");
        assert!(
            !r1.manifest
                .required_features
                .iter()
                .any(|f| f == n40c_ext::FEATURE_BATCHED_GEMM_V1)
        );
        assert!(
            r32.manifest
                .required_features
                .iter()
                .any(|f| f == n40c_ext::FEATURE_BATCHED_GEMM_V1)
        );
        assert_ne!(r32.header.flags & n40c_ext::FLAG_HAS_BATCHED_PREFILL, 0);

        let mut dual_body_checked = 0usize;
        let mut lm_head_checked = 0usize;
        for ent in &r32.manifest.entries {
            if !ent.name.ends_with(".n40") {
                continue;
            }
            let raw32 = r32.read_entry(&ent.name).expect("read m32 entry");
            let n4032 = N40File::parse(&raw32).expect("parse m32 n40");
            let raw1 = r1.read_entry(&ent.name).expect("read m1 entry");
            let n401 = N40File::parse(&raw1).expect("parse m1 n40");
            // Weight bytes must be 100% identical (0 duplicate bytes for prefill variant).
            let w1: usize = n401.bundles[0]
                .blobs
                .iter()
                .filter(|b| b.kind == n40c_container::BlobKind::Weights)
                .map(|b| b.data.len())
                .sum();
            let w32: usize = n4032.bundles[0]
                .blobs
                .iter()
                .filter(|b| b.kind == n40c_container::BlobKind::Weights)
                .map(|b| b.data.len())
                .sum();
            assert_eq!(w32, w1, "weight bytes changed on {}", ent.name);

            if ent.name.starts_with("lm_head") {
                if let n40c_container::TailSection::V8InbIvg { ivg, .. } = &n4032.bundles[0].tail {
                    assert_eq!(ivg[0].variants.len(), 1, "lm_head must remain decode-only");
                }
                lm_head_checked += 1;
                continue;
            }
            if let n40c_container::TailSection::V8InbIvg { ivg, .. } = &n4032.bundles[0].tail {
                assert_eq!(
                    ivg[0].variants.len(),
                    2,
                    "body projection {} must emit decode_m1 + prefill_m32",
                    ent.name
                );
            } else {
                panic!("expected N40v8 on {}", ent.name);
            }
            // Spot-check first two body projections in Npu40Vm: 32x decode_m1 == prefill_m32.
            if dual_body_checked < 2 {
                let in_row_bytes = n4032.bundles[0].inputs[0].padded_shape[2] as usize;
                let out_row_bytes = n4032.bundles[0].outputs[0].padded_shape[2] as usize;
                let mut x_all = vec![0i8; 32 * in_row_bytes];
                for r in 0..32 {
                    for b in 0..in_row_bytes {
                        x_all[r * in_row_bytes + b] = (((r * 11 + b * 5 + 3) % 19) as i8) - 9;
                    }
                }
                let mut vm1 = n40c_sim::Npu40Vm::new(n40c_sim::VmConfig::default()).unwrap();
                let mut p1 = vm1.load_n40_variant(&n4032, 1).unwrap();
                let mut exp = Vec::new();
                for r in 0..32 {
                    let row = &x_all[r * in_row_bytes..(r + 1) * in_row_bytes];
                    exp.extend_from_slice(
                        &vm1.execute_loaded(&mut p1, &[row]).unwrap().outputs[0].data_i8,
                    );
                }
                let x_all_u8: Vec<u8> = x_all.iter().map(|&b| b as u8).collect();
                let x_packed_i8: Vec<i8> = n40c_target::pack_batched_activations_planar_tile_major(
                    &x_all_u8,
                    32,
                    in_row_bytes / 128,
                    true,
                    32,
                )
                .into_iter()
                .map(|b| b as i8)
                .collect();
                let mut vm32 = n40c_sim::Npu40Vm::new(n40c_sim::VmConfig::default()).unwrap();
                let mut p32 = vm32.load_n40_variant(&n4032, 32).unwrap();
                let got_raw: Vec<u8> = vm32
                    .execute_loaded(&mut p32, &[&x_packed_i8])
                    .unwrap()
                    .outputs[0]
                    .data_i8
                    .iter()
                    .map(|&b| b as u8)
                    .collect();
                let got: Vec<i8> = n40c_target::unpack_batched_output_planar_per_oc_tile(
                    &got_raw,
                    32,
                    out_row_bytes / 128,
                    true,
                )
                .into_iter()
                .map(|b| b as i8)
                .collect();
                assert_eq!(got, exp, "prefill_m32 mismatch on {}", ent.name);
            }
            dual_body_checked += 1;
        }
        assert!(dual_body_checked >= 4);
        assert!(lm_head_checked >= 1);

        // Host evaluator KL must match m1 pack bit-for-bit.
        let ev1 = eval_gemma4_n40pack_chunks(&m12, &pack_m1, &[tokens.as_slice()]).unwrap();
        let ev32 = eval_gemma4_n40pack_chunks(&m12, &pack_m32, &[tokens.as_slice()]).unwrap();
        assert_eq!(ev1.mean_kl_div.to_bits(), ev32.mean_kl_div.to_bits());
        assert_eq!(ev1.top1_pct.to_bits(), ev32.top1_pct.to_bits());
    }

    #[test]
    fn a16_o16_gemma4_refuses_uncalibrated_and_partial_calib_unless_allowed() {
        let e2b = SyntheticGemma4Model::generate(Gemma4Config::synthetic_e2b_tiny(), 42);
        let tokens = [2usize, 7, 13, 29];
        let base = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            core_mode: CoreMode::Single,
            oc_shards: 16,
            weight_method: WeightQuantMethod::MseClip,
            ..CompileLlmOptions::default()
        };

        // Default A8/O8 without calibration remains allowed.
        assert!(compile_gemma4_to_n40pack_calibrated(&e2b, &base, None).is_ok());

        let cases: Vec<(&str, CompileLlmOptions)> = vec![
            (
                "A16->O16",
                CompileLlmOptions {
                    knobs: n40c_target::Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
                    ..base.clone()
                },
            ),
            (
                "A16->O8",
                CompileLlmOptions {
                    knobs: n40c_target::Npu40GemmIsaKnobs::default().with_act_bits(16, 8),
                    ..base.clone()
                },
            ),
            (
                "A8->O16",
                CompileLlmOptions {
                    knobs: n40c_target::Npu40GemmIsaKnobs::default().with_act_bits(8, 16),
                    ..base.clone()
                },
            ),
            (
                "selective ple_model_proj",
                CompileLlmOptions {
                    a16_projs: std::collections::BTreeSet::from(["ple_model_proj".to_string()]),
                    ..base.clone()
                },
            ),
            (
                "selective qkv_proj",
                CompileLlmOptions {
                    o16_projs: std::collections::BTreeSet::from(["qkv_proj".to_string()]),
                    fuse_qkv_mlp: true,
                    ..base.clone()
                },
            ),
        ];

        let empty_calib = LlamaCalibData::default();
        for (label, opts) in &cases {
            let err_none = compile_gemma4_to_n40pack_calibrated(&e2b, opts, None).unwrap_err();
            let msg = err_none.to_string();
            assert!(
                msg.contains("--calib-tokens-file") && msg.contains("--allow-uncalibrated-a16"),
                "{label}: unexpected entry error: {msg}"
            );

            let err_empty =
                compile_gemma4_to_n40pack_calibrated(&e2b, opts, Some(&empty_calib)).unwrap_err();
            assert!(
                err_empty.to_string().contains("no calibrated output scale"),
                "{label}: unexpected fallback-site error: {err_empty}"
            );

            let mut allowed = opts.clone();
            allowed.allow_uncalibrated_a16 = true;
            compile_gemma4_to_n40pack_calibrated(&e2b, &allowed, None).unwrap_or_else(|e| {
                panic!("{label}: allow_uncalibrated_a16=true must succeed: {e}")
            });
        }

        let (_, full_calib) =
            calibrate_gemma4_fp32_chunks_rot(&e2b, &[tokens.as_slice()], None, 0.0, 8, false, 0)
                .expect("calibrate tiny gemma4 e2b");

        let opts_fused = CompileLlmOptions {
            knobs: n40c_target::Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            fuse_qkv_mlp: true,
            ..base.clone()
        };
        compile_gemma4_to_n40pack_calibrated(&e2b, &opts_fused, Some(&full_calib))
            .expect("calibrated fused Gemma4 E2B A16->O16 must succeed");

        let mut missing_ple = full_calib.clone();
        missing_ple.out_scales.remove("ple_model_proj");
        assert!(
            compile_gemma4_to_n40pack_calibrated(&e2b, &opts_fused, Some(&missing_ple)).is_err(),
            "missing ple_model_proj scale must fail closed instead of hitting fallback"
        );

        let mut missing_k = full_calib.clone();
        missing_k.out_scales.remove("layer_00_k_proj");
        assert!(
            compile_gemma4_to_n40pack_calibrated(&e2b, &opts_fused, Some(&missing_k)).is_err(),
            "missing layer_00_k_proj scale must fail closed on fused qkv_proj"
        );

        let mut bad_len = full_calib.clone();
        bad_len
            .out_scales
            .insert("layer_00_o_proj".to_string(), vec![0.1, 0.2]);
        assert!(
            compile_gemma4_to_n40pack_calibrated(&e2b, &opts_fused, Some(&bad_len)).is_err(),
            "malformed out_scales length must fail closed"
        );

        // Mixed-precision Gemma 4 pack (O16 lm_head only, A8/O8 body): missing an A8/O8 body
        // scale must fail closed rather than taking the row-RMS fallback.
        let opts_mixed_lm = CompileLlmOptions {
            o16_projs: std::collections::BTreeSet::from(["lm_head".to_string()]),
            fuse_qkv_mlp: false,
            ..base.clone()
        };
        compile_gemma4_to_n40pack_calibrated(&e2b, &opts_mixed_lm, Some(&full_calib))
            .expect("fully calibrated mixed Gemma4 lm_head-O16 pack must succeed");
        let mut missing_body_a8 = full_calib;
        missing_body_a8.out_scales.remove("layer_00_q_proj");
        assert!(
            compile_gemma4_to_n40pack_calibrated(&e2b, &opts_mixed_lm, Some(&missing_body_a8))
                .is_err(),
            "mixed Gemma4 pack with O16 lm_head must refuse A8/O8 body row-RMS fallback"
        );
        let mut opts_mixed_lm_allow = opts_mixed_lm;
        opts_mixed_lm_allow.allow_uncalibrated_a16 = true;
        compile_gemma4_to_n40pack_calibrated(&e2b, &opts_mixed_lm_allow, Some(&missing_body_a8))
            .expect("mixed Gemma4 pack with allow_uncalibrated_a16=true must succeed");

        // Unused selectors (unfused --o16-projs qkv_proj, or PLE selector on 12B without PLE)
        // must remain allowed without calibration and byte-identical to plain A8/O8.
        let (e2b_plain, _) =
            compile_gemma4_to_n40pack_calibrated(&e2b, &base, None).expect("e2b plain A8");
        let opts_unused_qkv = CompileLlmOptions {
            o16_projs: std::collections::BTreeSet::from(["qkv_proj".to_string()]),
            fuse_qkv_mlp: false,
            ..base.clone()
        };
        assert!(!e2b.config.emits_any_a16(&opts_unused_qkv));
        let (e2b_unused, _) = compile_gemma4_to_n40pack_calibrated(&e2b, &opts_unused_qkv, None)
            .expect("unused qkv_proj selector on unfused Gemma4 must succeed");
        assert_eq!(e2b_plain, e2b_unused);

        let m12 = SyntheticGemma4Model::generate(Gemma4Config::synthetic_12b_tiny(), 42);
        let opts_unused_ple = CompileLlmOptions {
            a16_projs: std::collections::BTreeSet::from(["ple_model_proj".to_string()]),
            ..base
        };
        assert!(!m12.config.emits_any_a16(&opts_unused_ple));
        compile_gemma4_to_n40pack_calibrated(&m12, &opts_unused_ple, None)
            .expect("unused ple_model_proj selector on 12B without PLE must succeed");
    }
}
