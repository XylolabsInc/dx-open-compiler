// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Llama / Qwen2.5 / Qwen3 / Qwen3.5 (hybrid Gated DeltaNet) LLM compiler (`n40c compile-llm`)
//! emitting native PCIe NPU card W2xA8 (`0x8000`) / W4xA8 (`OC_pair_B32`) / W8xA8 GEMM `.n40`
//! subgraphs (including `Global4` 1-doorbell 4-core and `Global8` 2-doorbell 8-core gang-dispatch,
//! mixed-precision per-layer / per-projection W8+W4+W2, and chunked activation-aware Hessian GPTQ)
//! packaged into a `.n40pack` bundle with `xylo_ext` metadata for `npu40-ext::HybridGraphExecutor`.

use n40c_quant::PortableMath;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use n40c_calib::TensorF32;
use n40c_container::N40File;
use n40c_container::compile_timing::Stage;
use n40c_ext::{
    ArchComponentRef, ArchFamily, BitsMapMeta, BitsMapRuleMeta, CompressionKind, GptqPriorMeta,
    HostOpKind, HostTensorDtype, HybridNode, HybridNodeKind, ImatrixMeta, LayerQuantMeta,
    MAX_STREAM_CHUNK_BYTES, N40PackBuilder, N40PackReader, N40PackValidator, QuantMethodTag,
    QuantScheme, TensorLayout, W6PlanesMeta, XyloArch, XyloDynParams, XyloExt, XyloHybridGraph,
    XyloIoHints, XyloQuant,
};
use n40c_quant::imatrix::{
    HessianPrior, Imatrix, ImatrixEntry, ImatrixInput, ResolvedImportance, blend_importance,
    rotate_importance,
};
use n40c_quant::{
    NPU40_W6_A16_CODE_MAX, NPU40_W6_PLANE_FACTOR, GptqImportance, QuantizedWeight, W4GptqOptions,
    WeightQuantMethod, quantize_gptq_from_activations_with_options, quantize_per_channel_minmax,
    quantize_per_channel_mse, quantize_per_channel_weighted_mse,
};
use n40c_sim::validate_container;
use n40c_target::{
    Npu40GemmIsaKnobs, Npu40GemmSpec, CoreMode, ProbeManifestEntry, compile_npu40_gemm,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::sim::{CachedNpu40Linear, SimShard, run_shards_batch};
use crate::{EmitError, Result, simulate_n40};

fn default_model_type() -> String {
    "llama".to_string()
}

fn default_tensor_prefix() -> String {
    "model".to_string()
}

fn default_partial_rotary() -> f64 {
    1.0
}

fn default_conv_k() -> usize {
    4
}

fn default_num_loops() -> usize {
    1
}

fn is_default_num_loops(n: &usize) -> bool {
    *n == 1
}

fn is_false(b: &bool) -> bool {
    !*b
}

fn default_one_f32() -> f32 {
    1.0
}

fn is_one_f32(v: &f32) -> bool {
    *v == 1.0
}

fn is_one_f64(v: &f64) -> bool {
    *v == 1.0
}

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, tag = "rope_type", rename = "llama3")]
pub struct Llama3RopeScaling {
    pub factor: f64,
    pub low_freq_factor: f64,
    pub high_freq_factor: f64,
    #[serde(serialize_with = "serialize_rope_context_length")]
    pub original_max_position_embeddings: f64,
}

fn serialize_rope_context_length<S: serde::Serializer>(
    length: &f64,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    // Hugging Face expects an integer context length. Preserve legacy fractional values.
    if (0.0..u64::MAX as f64).contains(length) && length.fract() == 0.0 {
        serializer.serialize_u64(*length as u64)
    } else {
        serializer.serialize_f64(*length)
    }
}

impl Default for Llama3RopeScaling {
    fn default() -> Self {
        Self {
            factor: 8.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            original_max_position_embeddings: 8192.0,
        }
    }
}

/// Parsed Llama/Qwen3/Qwen3.5/Qwen2.5 architecture configuration (compatible with HF `config.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlamaConfig {
    pub model_name: String,
    #[serde(default = "default_model_type")]
    pub model_type: String,
    #[serde(default = "default_tensor_prefix")]
    pub tensor_prefix: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rope_theta: f64,
    #[serde(
        default,
        rename = "rope_scaling",
        alias = "llama3_rope_scaling",
        skip_serializing_if = "Option::is_none"
    )]
    pub llama3_rope_scaling: Option<Llama3RopeScaling>,
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f64,
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub zero_centered_norm: bool,
    #[serde(default)]
    pub attn_output_gate: bool,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default)]
    pub linear_num_key_heads: usize,
    #[serde(default)]
    pub linear_num_value_heads: usize,
    #[serde(default)]
    pub linear_key_head_dim: usize,
    #[serde(default)]
    pub linear_value_head_dim: usize,
    #[serde(default = "default_conv_k")]
    pub linear_conv_kernel_dim: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sliding_window: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sliding_rope_theta: Option<f64>,
    #[serde(default = "default_partial_rotary", skip_serializing_if = "is_one_f64")]
    pub sliding_partial_rotary_factor: f64,
    #[serde(
        default,
        rename = "conv_L_cache",
        alias = "conv_l_cache",
        skip_serializing_if = "is_zero_usize"
    )]
    pub conv_l_cache: usize,
    #[serde(default, skip_serializing_if = "is_false")]
    pub use_sandwich_norm: bool,
    #[serde(
        default = "default_num_loops",
        skip_serializing_if = "is_default_num_loops"
    )]
    pub num_loops: usize,
    #[serde(default, skip_serializing_if = "is_false")]
    pub skip_loop_final_norm: bool,
    #[serde(default = "default_one_f32", skip_serializing_if = "is_one_f32")]
    pub embedding_multiplier: f32,
    #[serde(default = "default_one_f32", skip_serializing_if = "is_one_f32")]
    pub residual_multiplier: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attention_multiplier: Option<f32>,
    #[serde(default = "default_one_f32", skip_serializing_if = "is_one_f32")]
    pub logits_scaling: f32,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    pub tie_word_embeddings: bool,
}

impl LlamaConfig {
    /// Returns `true` for Qwen3-family models (per-head Q/K RMSNorm before RoPE, `ArchFamily::Qwen3`).
    pub fn is_qwen3(&self) -> bool {
        let low = self.model_type.to_ascii_lowercase();
        matches!(
            low.as_str(),
            "qwen3" | "kanana2_tiny" | "kanana2_o" | "kanana2_o_text" | "lfm2" | "lfm3"
        )
    }

    /// Returns `true` for Liquid AI LFM2 / LFM3 hybrid ShortConv + Attention models.
    pub fn is_lfm(&self) -> bool {
        let low = self.model_type.to_ascii_lowercase();
        low == "lfm2" || low == "lfm3"
    }

    /// Returns `true` when layer `l` is an LFM2/LFM3 gated `ShortConv` (`conv`) layer.
    pub fn is_short_conv_layer(&self, l: usize) -> bool {
        self.layer_types.get(l).is_some_and(|t| t == "conv")
    }

    /// Returns `true` when layer `l` is a sliding-window attention (`sliding_attention`) layer.
    pub fn is_sliding_attn_layer(&self, l: usize) -> bool {
        self.layer_types
            .get(l)
            .is_some_and(|t| t == "sliding_attention")
    }

    /// Returns `true` for models using LFM3 zero-tail partial RoPE (`x[i]` paired with `x[i+hd/2]`).
    pub fn zero_tail_rope(&self) -> bool {
        self.model_type.eq_ignore_ascii_case("lfm3")
    }

    /// Effective sliding window size for layer `l`, if it uses sliding attention.
    pub fn sliding_window_for_layer(&self, l: usize) -> Option<usize> {
        if self.is_sliding_attn_layer(l) {
            self.sliding_window
        } else {
            None
        }
    }

    /// Per-layer `(rope_theta, partial_rotary_factor, rotary_dim)` accounting for `sliding_attention`.
    pub fn layer_rope_params(&self, l: usize) -> (f64, f64, usize) {
        if self.is_sliding_attn_layer(l) {
            let theta = self.sliding_rope_theta.unwrap_or(self.rope_theta);
            let prf = self.sliding_partial_rotary_factor;
            let r = ((self.head_dim as f64) * prf).round() as usize;
            (theta, prf, r.clamp(2, self.head_dim) & !1)
        } else {
            (
                self.rope_theta,
                self.partial_rotary_factor,
                self.rotary_dim(),
            )
        }
    }

    /// Resolve the first matching tensor key under `self.tensor_prefix`.
    pub fn resolve_tkey(&self, src: &dyn LlamaWeightSource, primary: &str, alt: &str) -> String {
        let p = self.tkey(primary);
        if src.has_tensor(&p) {
            p
        } else {
            self.tkey(alt)
        }
    }

    pub fn final_norm_key(&self, src: &dyn LlamaWeightSource) -> String {
        self.resolve_tkey(src, "norm.weight", "embedding_norm.weight")
    }

    pub fn in_ln_key(&self, src: &dyn LlamaWeightSource, l: usize) -> String {
        self.resolve_tkey(
            src,
            &format!("layers.{l}.input_layernorm.weight"),
            &format!("layers.{l}.operator_norm.weight"),
        )
    }

    pub fn post_ln_key(&self, src: &dyn LlamaWeightSource, l: usize) -> String {
        self.resolve_tkey(
            src,
            &format!("layers.{l}.post_attention_layernorm.weight"),
            &format!("layers.{l}.ffn_norm.weight"),
        )
    }

    pub fn o_proj_key(&self, src: &dyn LlamaWeightSource, l: usize) -> String {
        self.resolve_tkey(
            src,
            &format!("layers.{l}.self_attn.o_proj.weight"),
            &format!("layers.{l}.self_attn.out_proj.weight"),
        )
    }

    pub fn q_norm_key(&self, src: &dyn LlamaWeightSource, l: usize) -> String {
        self.resolve_tkey(
            src,
            &format!("layers.{l}.self_attn.q_norm.weight"),
            &format!("layers.{l}.self_attn.q_layernorm.weight"),
        )
    }

    pub fn k_norm_key(&self, src: &dyn LlamaWeightSource, l: usize) -> String {
        self.resolve_tkey(
            src,
            &format!("layers.{l}.self_attn.k_norm.weight"),
            &format!("layers.{l}.self_attn.k_layernorm.weight"),
        )
    }

    pub fn mlp_gate_key(&self, src: &dyn LlamaWeightSource, l: usize) -> String {
        self.resolve_tkey(
            src,
            &format!("layers.{l}.mlp.gate_proj.weight"),
            &format!("layers.{l}.feed_forward.w1.weight"),
        )
    }

    pub fn mlp_up_key(&self, src: &dyn LlamaWeightSource, l: usize) -> String {
        self.resolve_tkey(
            src,
            &format!("layers.{l}.mlp.up_proj.weight"),
            &format!("layers.{l}.feed_forward.w3.weight"),
        )
    }

    pub fn mlp_down_key(&self, src: &dyn LlamaWeightSource, l: usize) -> String {
        self.resolve_tkey(
            src,
            &format!("layers.{l}.mlp.down_proj.weight"),
            &format!("layers.{l}.feed_forward.w2.weight"),
        )
    }

    /// Returns `true` for Qwen3.5 hybrid Gated DeltaNet + gated full-attention models.
    pub fn is_qwen3_5(&self) -> bool {
        let low = self.model_type.to_ascii_lowercase();
        low == "qwen3_5" || low == "qwen3_5_text"
    }

    /// Returns `true` when layer `l` is a Gated DeltaNet (`linear_attention`) layer.
    pub fn is_linear_attn_layer(&self, l: usize) -> bool {
        self.layer_types
            .get(l)
            .is_some_and(|t| t == "linear_attention")
    }

    /// Rotary head dimension (`head_dim * partial_rotary_factor`, e.g. `64` for Qwen3.5 `head_dim=256`).
    pub fn rotary_dim(&self) -> usize {
        let r = ((self.head_dim as f64) * self.partial_rotary_factor).round() as usize;
        r.clamp(2, self.head_dim) & !1
    }

    /// Attention score scale (`attention_multiplier` for Granite muP, otherwise `1 / sqrt(head_dim)`).
    pub fn attn_scale(&self) -> f64 {
        self.attention_multiplier
            .map_or_else(|| 1.0 / (self.head_dim as f64).sqrt(), f64::from)
    }

    /// Output dimension of `self_attn.q_proj` (`2 * num_heads * head_dim` when `attn_output_gate` is set).
    pub fn q_proj_out_dim(&self) -> usize {
        let q = self.num_attention_heads * self.head_dim;
        if self.attn_output_gate { q * 2 } else { q }
    }

    /// Key dimension (`hk * dk`) of Gated DeltaNet `linear_attention` layers.
    pub fn gdn_key_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    /// Value dimension (`hv * dv`) of Gated DeltaNet `linear_attention` layers.
    pub fn gdn_val_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    /// Combined QKV dimension (`2 * key_dim + val_dim`) of `linear_attn.in_proj_qkv`.
    pub fn gdn_qkv_dim(&self) -> usize {
        2 * self.gdn_key_dim() + self.gdn_val_dim()
    }

    /// Build a safetensors tensor key under `self.tensor_prefix` (e.g., `model.` or `model.language_model.`).
    pub fn tkey(&self, suffix: &str) -> String {
        format!("{}.{suffix}", self.tensor_prefix)
    }

    /// Exact configuration of `skt/A.X-3.1-Light` (7.26B, Apache-2.0).
    pub fn ax31_light() -> Self {
        Self {
            model_name: "skt/A.X-3.1-Light".to_string(),
            model_type: "llama".to_string(),
            tensor_prefix: "model".to_string(),
            hidden_size: 4096,
            intermediate_size: 10880,
            num_hidden_layers: 32,
            num_attention_heads: 32,
            num_key_value_heads: 32,
            head_dim: 128,
            vocab_size: 102400,
            max_position_embeddings: 32768,
            rope_theta: 500_000.0,
            llama3_rope_scaling: None,
            partial_rotary_factor: 1.0,
            rms_norm_eps: 1e-5,
            zero_centered_norm: false,
            attn_output_gate: false,
            layer_types: Vec::new(),
            linear_num_key_heads: 0,
            linear_num_value_heads: 0,
            linear_key_head_dim: 0,
            linear_value_head_dim: 0,
            linear_conv_kernel_dim: 4,
            sliding_window: None,
            sliding_rope_theta: None,
            sliding_partial_rotary_factor: 1.0,
            conv_l_cache: 0,
            use_sandwich_norm: false,
            num_loops: 1,
            skip_loop_final_norm: false,
            embedding_multiplier: 1.0,
            residual_multiplier: 1.0,
            attention_multiplier: None,
            logits_scaling: 1.0,
            bos_token_id: Some(0),
            eos_token_ids: vec![0],
            tie_word_embeddings: false,
        }
    }

    /// Tiny deterministic 2-layer Llama for fast CPU end-to-end verification (`h=256, int=512, kv_heads=4`).
    pub fn synthetic_tiny() -> Self {
        Self {
            model_name: "synthetic-llama-2L-256".to_string(),
            model_type: "llama".to_string(),
            tensor_prefix: "model".to_string(),
            hidden_size: 256,
            intermediate_size: 512,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 4,
            head_dim: 64,
            vocab_size: 512,
            max_position_embeddings: 2048,
            rope_theta: 500_000.0,
            llama3_rope_scaling: None,
            partial_rotary_factor: 1.0,
            rms_norm_eps: 1e-5,
            zero_centered_norm: false,
            attn_output_gate: false,
            layer_types: Vec::new(),
            linear_num_key_heads: 0,
            linear_num_value_heads: 0,
            linear_key_head_dim: 0,
            linear_value_head_dim: 0,
            linear_conv_kernel_dim: 4,
            sliding_window: None,
            sliding_rope_theta: None,
            sliding_partial_rotary_factor: 1.0,
            conv_l_cache: 0,
            use_sandwich_norm: false,
            num_loops: 1,
            skip_loop_final_norm: false,
            embedding_multiplier: 1.0,
            residual_multiplier: 1.0,
            attention_multiplier: None,
            logits_scaling: 1.0,
            bos_token_id: Some(1),
            eos_token_ids: vec![2],
            tie_word_embeddings: false,
        }
    }

    /// Tiny deterministic 2-layer Qwen3 exercising Q/K RMSNorm, GQA (`6/2`), `q_dim != hidden_size`
    /// (`384 != 256`), `rope_theta = 1_000_000`, `rms_norm_eps = 1e-6`, and `tie_word_embeddings = true`.
    pub fn synthetic_qwen3_tiny() -> Self {
        Self {
            model_name: "synthetic-qwen3-2L-256".to_string(),
            model_type: "qwen3".to_string(),
            tensor_prefix: "model".to_string(),
            hidden_size: 256,
            intermediate_size: 512,
            num_hidden_layers: 2,
            num_attention_heads: 6,
            num_key_value_heads: 2,
            head_dim: 64,
            vocab_size: 512,
            max_position_embeddings: 4096,
            rope_theta: 1_000_000.0,
            llama3_rope_scaling: None,
            partial_rotary_factor: 1.0,
            rms_norm_eps: 1e-6,
            zero_centered_norm: false,
            attn_output_gate: false,
            layer_types: Vec::new(),
            linear_num_key_heads: 0,
            linear_num_value_heads: 0,
            linear_key_head_dim: 0,
            linear_value_head_dim: 0,
            linear_conv_kernel_dim: 4,
            sliding_window: None,
            sliding_rope_theta: None,
            sliding_partial_rotary_factor: 1.0,
            conv_l_cache: 0,
            use_sandwich_norm: false,
            num_loops: 1,
            skip_loop_final_norm: false,
            embedding_multiplier: 1.0,
            residual_multiplier: 1.0,
            attention_multiplier: None,
            logits_scaling: 1.0,
            bos_token_id: Some(1),
            eos_token_ids: vec![2],
            tie_word_embeddings: true,
        }
    }

    /// Returns `true` iff at least one projection actually emitted for this model under `opts`
    /// (honoring `max_layers`, `fuse_qkv_mlp`, and GDN vs standard attention layers) uses 16-bit
    /// input or output activations.
    pub fn emits_any_a16(&self, opts: &CompileLlmOptions) -> bool {
        let role_is_16 = |role: &str| {
            let (in_b, out_b) = opts.effective_act_bits_for(role);
            in_b == 16 || out_b == 16
        };
        if role_is_16("lm_head") {
            return true;
        }
        let n_layers = opts
            .max_layers
            .unwrap_or(self.num_hidden_layers)
            .min(self.num_hidden_layers);
        (0..n_layers)
            .flat_map(|l| self.body_projection_roles(l, opts.fuse_qkv_mlp))
            .any(role_is_16)
    }

    fn body_projection_roles(
        &self,
        layer: usize,
        fused: bool,
    ) -> impl Iterator<Item = &'static str> {
        let attention: &[_] = if self.is_short_conv_layer(layer) {
            &["conv_in_proj", "conv_out_proj"]
        } else if self.is_linear_attn_layer(layer) {
            if fused {
                &["gdn_in_proj", "gdn_out_proj"]
            } else {
                &["gdn_qkv_proj", "gdn_z_proj", "gdn_out_proj"]
            }
        } else if fused {
            &["qkv_proj", "o_proj"]
        } else {
            &["q_proj", "k_proj", "v_proj", "o_proj"]
        };
        let mlp: &[_] = if fused {
            &["gate_up_proj", "down_proj"]
        } else {
            &["gate_proj", "up_proj", "down_proj"]
        };
        attention.iter().chain(mlp).copied()
    }

    /// Tiny deterministic 4-layer Qwen3.5 exercising 3:1 hybrid Gated DeltaNet (`hk=4, hv=8` repeat)
    /// + gated full attention (`q_gate`, partial RoPE `0.25`, zero-centered RMSNorm, tied embeddings).
    pub fn synthetic_qwen35_tiny() -> Self {
        Self {
            model_name: "synthetic-qwen35-4L-256".to_string(),
            model_type: "qwen3_5_text".to_string(),
            tensor_prefix: "model.language_model".to_string(),
            hidden_size: 256,
            intermediate_size: 512,
            num_hidden_layers: 4,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            vocab_size: 512,
            max_position_embeddings: 4096,
            rope_theta: 10_000_000.0,
            llama3_rope_scaling: None,
            partial_rotary_factor: 0.25,
            rms_norm_eps: 1e-6,
            zero_centered_norm: true,
            attn_output_gate: true,
            layer_types: vec![
                "linear_attention".to_string(),
                "linear_attention".to_string(),
                "linear_attention".to_string(),
                "full_attention".to_string(),
            ],
            linear_num_key_heads: 4,
            linear_num_value_heads: 8,
            linear_key_head_dim: 64,
            linear_value_head_dim: 64,
            linear_conv_kernel_dim: 4,
            sliding_window: None,
            sliding_rope_theta: None,
            sliding_partial_rotary_factor: 1.0,
            conv_l_cache: 0,
            use_sandwich_norm: false,
            num_loops: 1,
            skip_loop_final_norm: false,
            embedding_multiplier: 1.0,
            residual_multiplier: 1.0,
            attention_multiplier: None,
            logits_scaling: 1.0,
            bos_token_id: Some(1),
            eos_token_ids: vec![2],
            tie_word_embeddings: true,
        }
    }

    /// Parse a Hugging Face `config.json` text (or embedded `.n40pack` `config.json`) for
    /// Llama, Qwen2.5, Qwen3, or Qwen3.5 (`text_config` nested or flat).
    pub fn from_hf_config_str(text: &str, model_name_fallback: &str) -> Result<Self> {
        let top: serde_json::Value = serde_json::from_str(text)
            .map_err(|e| EmitError::Other(format!("parsing config: {e}")))?;
        let has_text_cfg = top
            .get("text_config")
            .is_some_and(serde_json::Value::is_object);
        let v = top
            .get("text_config")
            .filter(|x| x.is_object())
            .unwrap_or(&top);

        let req_usize = |k: &str| -> Result<usize> {
            v.get(k)
                .and_then(serde_json::Value::as_u64)
                .map(|x| x as usize)
                .ok_or_else(|| EmitError::Other(format!("config.json missing integer '{k}'")))
        };

        let hidden_size = req_usize("hidden_size")?;
        let mut intermediate_size = req_usize("intermediate_size")?;
        if v.get("block_auto_adjust_ff_dim")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
        {
            let ff = (intermediate_size * 2) / 3;
            let mult = v
                .get("block_multiple_of")
                .and_then(serde_json::Value::as_u64)
                .map(|x| x as usize)
                .unwrap_or(256)
                .max(1);
            intermediate_size = mult * ff.div_ceil(mult);
        }
        let num_hidden_layers = req_usize("num_hidden_layers")?;
        let num_attention_heads = req_usize("num_attention_heads")?;
        let num_key_value_heads = v
            .get("num_key_value_heads")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(num_attention_heads);
        let head_dim = v
            .get("head_dim")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(hidden_size / num_attention_heads.max(1));
        let vocab_size = req_usize("vocab_size")?;
        let max_position_embeddings = v
            .get("max_position_embeddings")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(32768);
        let rope_params = v.get("rope_parameters").filter(|x| x.is_object());
        let rope_params_full = rope_params
            .and_then(|rp| rp.get("full_attention"))
            .filter(|x| x.is_object());
        let rope_params_sliding = rope_params
            .and_then(|rp| rp.get("sliding_attention"))
            .filter(|x| x.is_object());
        let eff_rope_params = rope_params_full.or(rope_params);
        let llama3_rope_scaling: Option<Llama3RopeScaling> = v
            .get("rope_scaling")
            .filter(|p| p.as_object().is_some_and(|obj| !obj.is_empty()))
            .or(eff_rope_params)
            .filter(|p| {
                p.get("rope_type")
                    .and_then(serde_json::Value::as_str)
                    .or_else(|| p.get("type").and_then(serde_json::Value::as_str))
                    == Some("llama3")
            })
            .or_else(|| v.get("llama3_rope_scaling").filter(|p| !p.is_null()))
            .map(|p| serde_json::from_value(p.clone()))
            .transpose()
            .map_err(|e| EmitError::Other(format!("parsing Llama 3 RoPE scaling: {e}")))?;
        if let Some(s) = &llama3_rope_scaling
            && (s.factor <= 0.0
                || s.low_freq_factor <= 0.0
                || s.high_freq_factor <= s.low_freq_factor
                || s.original_max_position_embeddings <= 0.0)
        {
            return Err(EmitError::Other(
                "Llama 3 RoPE scaling requires positive factor, low_freq_factor and \
                 original_max_position_embeddings. high_freq_factor must exceed low_freq_factor"
                    .into(),
            ));
        }
        let rope_theta = eff_rope_params
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(serde_json::Value::as_f64)
            .or_else(|| v.get("rope_theta").and_then(serde_json::Value::as_f64))
            .unwrap_or(500_000.0);
        let top_partial_rotary = v
            .get("partial_rotary_factor")
            .and_then(serde_json::Value::as_f64);
        let partial_rotary_factor = eff_rope_params
            .and_then(|rp| rp.get("partial_rotary_factor"))
            .and_then(serde_json::Value::as_f64)
            .or(top_partial_rotary)
            .unwrap_or(1.0);
        let use_sliding_window = v
            .get("use_sliding_window")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(true);
        let sliding_window = if use_sliding_window {
            v.get("sliding_window")
                .and_then(serde_json::Value::as_u64)
                .map(|x| x as usize)
                .filter(|&w| w > 0)
        } else {
            None
        };
        let sliding_rope_theta = rope_params_sliding
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(serde_json::Value::as_f64)
            .or_else(|| {
                v.get("sliding_rope_theta")
                    .and_then(serde_json::Value::as_f64)
            });
        let sliding_partial_rotary_factor = rope_params_sliding
            .and_then(|rp| rp.get("partial_rotary_factor"))
            .and_then(serde_json::Value::as_f64)
            .or_else(|| {
                v.get("sliding_partial_rotary_factor")
                    .and_then(serde_json::Value::as_f64)
            })
            .or(top_partial_rotary)
            .unwrap_or(1.0);
        let rms_norm_eps = v
            .get("rms_norm_eps")
            .or_else(|| v.get("norm_eps"))
            .and_then(serde_json::Value::as_f64)
            .map(|x| x as f32)
            .unwrap_or(1e-5);
        let bos_token_id = v
            .get("bos_token_id")
            .or_else(|| top.get("bos_token_id"))
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as u32);
        let eos_val = v
            .get("eos_token_id")
            .or_else(|| top.get("eos_token_id"))
            .or_else(|| v.get("eos_token_ids"))
            .or_else(|| top.get("eos_token_ids"));
        let eos_token_ids = match eos_val {
            Some(serde_json::Value::Number(n)) => {
                n.as_u64().map(|x| x as u32).into_iter().collect()
            }
            Some(serde_json::Value::Array(arr)) => arr
                .iter()
                .filter_map(|x| x.as_u64().map(|u| u as u32))
                .collect(),
            _ => Vec::new(),
        };
        let model_type = v
            .get("model_type")
            .or_else(|| top.get("model_type"))
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                let archs = top
                    .get("architectures")
                    .and_then(serde_json::Value::as_array);
                if archs.is_some_and(|a| {
                    a.iter()
                        .filter_map(serde_json::Value::as_str)
                        .any(|s| s.contains("Qwen3_5"))
                }) {
                    "qwen3_5_text".to_string()
                } else if archs.is_some_and(|a| {
                    a.iter()
                        .filter_map(serde_json::Value::as_str)
                        .any(|s| s.contains("Qwen3"))
                }) {
                    "qwen3".to_string()
                } else {
                    "llama".to_string()
                }
            });
        let tie_default = matches!(
            model_type.to_ascii_lowercase().as_str(),
            "kanana2_tiny" | "kanana2_o" | "kanana2_o_text" | "lfm2" | "lfm3"
        );
        let tie_word_embeddings = v
            .get("tie_word_embeddings")
            .or_else(|| v.get("tie_embedding"))
            .and_then(serde_json::Value::as_bool)
            .or_else(|| {
                top.get("tie_word_embeddings")
                    .or_else(|| top.get("tie_embedding"))
                    .and_then(serde_json::Value::as_bool)
            })
            .unwrap_or(tie_default);
        let is_q35 = {
            let low = model_type.to_ascii_lowercase();
            low == "qwen3_5" || low == "qwen3_5_text"
        };
        let zero_centered_norm = v
            .get("zero_centered_norm")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(is_q35);
        let attn_output_gate = v
            .get("attn_output_gate")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(is_q35);
        let layer_types: Vec<String> = v
            .get("layer_types")
            .and_then(serde_json::Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        let linear_num_key_heads = v
            .get("linear_num_key_heads")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(0);
        let linear_num_value_heads = v
            .get("linear_num_value_heads")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(0);
        let linear_key_head_dim = v
            .get("linear_key_head_dim")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(0);
        let linear_value_head_dim = v
            .get("linear_value_head_dim")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(0);
        let linear_conv_kernel_dim = v
            .get("linear_conv_kernel_dim")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(4);
        let has_short_conv = layer_types.iter().any(|t| t == "conv");
        let conv_l_cache = if has_short_conv {
            let k = v
                .get("conv_L_cache")
                .or_else(|| v.get("conv_l_cache"))
                .and_then(serde_json::Value::as_u64)
                .map(|x| x as usize)
                .unwrap_or(3);
            if k == 0 {
                return Err(EmitError::Other("conv_L_cache must be positive".into()));
            }
            k
        } else {
            0
        };
        let use_sandwich_norm = v
            .get("use_sandwich_norm")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let loop_loss_weights_len = v
            .get("loop_loss_weights")
            .and_then(serde_json::Value::as_array)
            .map_or(0, Vec::len);
        let num_loops = if loop_loss_weights_len > 0 {
            loop_loss_weights_len + 1
        } else {
            v.get("num_loops")
                .and_then(serde_json::Value::as_u64)
                .map(|x| x as usize)
                .unwrap_or(1)
        };
        if num_loops == 0 {
            return Err(EmitError::Other("num_loops must be positive".into()));
        }
        let skip_loop_final_norm = v
            .get("skip_loop_final_norm")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let opt_pos_f32 = |key: &str, default: f32| -> Result<f32> {
            match v.get(key) {
                None | Some(serde_json::Value::Null) => Ok(default),
                Some(val) => {
                    let s = val.as_f64().ok_or_else(|| {
                        EmitError::Other(format!("config.json '{key}' must be a number"))
                    })? as f32;
                    if !(s > 0.0 && s.is_finite()) {
                        return Err(EmitError::Other(format!(
                            "config.json '{key}' must be finite and positive"
                        )));
                    }
                    Ok(s)
                }
            }
        };
        let embedding_multiplier = opt_pos_f32("embedding_multiplier", 1.0)?;
        let residual_multiplier = opt_pos_f32("residual_multiplier", 1.0)?;
        let attention_multiplier = match v.get("attention_multiplier") {
            None | Some(serde_json::Value::Null) => None,
            Some(_) => Some(opt_pos_f32("attention_multiplier", 1.0)?),
        };
        let logits_scaling = opt_pos_f32("logits_scaling", 1.0)?;
        let tensor_prefix = v
            .get("tensor_prefix")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| {
                if has_text_cfg {
                    "model.language_model".to_string()
                } else {
                    "model".to_string()
                }
            });
        let model_name = top
            .get("_name_or_path")
            .or_else(|| top.get("model_name"))
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(model_name_fallback)
            .to_string();

        Ok(Self {
            model_name,
            model_type,
            tensor_prefix,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            max_position_embeddings,
            rope_theta,
            llama3_rope_scaling,
            partial_rotary_factor,
            rms_norm_eps,
            zero_centered_norm,
            attn_output_gate,
            layer_types,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_conv_kernel_dim,
            sliding_window,
            sliding_rope_theta,
            sliding_partial_rotary_factor,
            conv_l_cache,
            use_sandwich_norm,
            num_loops,
            skip_loop_final_norm,
            embedding_multiplier,
            residual_multiplier,
            attention_multiplier,
            logits_scaling,
            bos_token_id,
            eos_token_ids,
            tie_word_embeddings,
        })
    }

    /// Parse a Hugging Face `config.json` file for a Llama/Qwen3/Qwen3.5-family model.
    pub fn from_hf_config_json(path: &Path, model_name_fallback: &str) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| EmitError::Other(format!("reading {}: {e}", path.display())))?;
        Self::from_hf_config_str(&text, model_name_fallback)
    }
}

/// Parse a mixed-precision layer selector spec into concrete layer indices in `0..n_layers`.
///
/// Supported tokens (comma-separated):
/// - Presets: `edges` (first 2 + last 2), `first2`, `last2`, `all`, `none`
/// - Indices (negative counts from end): `0`, `1`, `-1`, `-2`
/// - Ranges: `0..2`, `0..=1`, `28..32`
pub fn parse_layer_spec(spec: &str, n_layers: usize) -> Result<BTreeSet<usize>> {
    let mut out = BTreeSet::new();
    for raw in spec.split(',') {
        let tok = raw.trim().to_ascii_lowercase();
        if tok.is_empty() || tok == "none" {
            continue;
        }
        match tok.as_str() {
            "all" => out.extend(0..n_layers),
            "first2" => out.extend(0..n_layers.min(2)),
            "last2" => out.extend(n_layers.saturating_sub(2)..n_layers),
            "edges" => {
                out.extend(0..n_layers.min(2));
                out.extend(n_layers.saturating_sub(2)..n_layers);
            }
            _ => {
                if let Some((a, b)) = tok.split_once("..=") {
                    let lo = parse_layer_idx(a.trim(), n_layers)?;
                    let hi = parse_layer_idx(b.trim(), n_layers)?;
                    if lo > hi {
                        return Err(EmitError::Other(format!("invalid layer range '{tok}'")));
                    }
                    out.extend(lo..=hi);
                } else if let Some((a, b)) = tok.split_once("..") {
                    let lo = parse_layer_idx(a.trim(), n_layers)?;
                    let hi_raw: isize = b
                        .trim()
                        .parse()
                        .map_err(|_| EmitError::Other(format!("invalid layer index '{b}'")))?;
                    let hi = if hi_raw < 0 {
                        (n_layers as isize + hi_raw).clamp(0, n_layers as isize) as usize
                    } else {
                        (hi_raw as usize).min(n_layers)
                    };
                    out.extend(lo..hi);
                } else {
                    out.insert(parse_layer_idx(&tok, n_layers)?);
                }
            }
        }
    }
    Ok(out)
}

fn parse_layer_idx(s: &str, n_layers: usize) -> Result<usize> {
    if n_layers == 0 {
        return Err(EmitError::Other(
            "cannot index layers when n_layers == 0".into(),
        ));
    }
    let idx: isize = s
        .parse()
        .map_err(|_| EmitError::Other(format!("invalid layer index '{s}'")))?;
    let resolved = if idx < 0 {
        n_layers as isize + idx
    } else {
        idx
    };
    if resolved < 0 || resolved >= n_layers as isize {
        return Err(EmitError::Other(format!(
            "layer index '{s}' out of bounds for {n_layers} layers"
        )));
    }
    Ok(resolved as usize)
}

/// Parse a comma-separated mixed-precision W8 projection list (e.g., `down_proj,o_proj,lm_head`).
pub fn parse_proj_spec(spec: &str) -> Result<BTreeSet<String>> {
    let mut out = BTreeSet::new();
    for raw in spec.split(',') {
        let tok = raw.trim().to_ascii_lowercase();
        if tok.is_empty() || tok == "none" {
            continue;
        }
        let canon = match tok.as_str() {
            "q" | "q_proj" => "q_proj",
            "k" | "k_proj" => "k_proj",
            "v" | "v_proj" => "v_proj",
            "o" | "o_proj" => "o_proj",
            "attn_gate" | "attn_gate_proj" | "att_gate" => "attn_gate_proj",
            "qkv" | "qkv_proj" => "qkv_proj",
            "qkv_a" | "qkv_a_proj" => "qkv_a_proj",
            "q_b" | "q_b_proj" => "q_b_proj",
            "kv_b" | "kv_b_proj" => "kv_b_proj",
            "gate" | "gate_proj" => "gate_proj",
            "up" | "up_proj" => "up_proj",
            "gate_up" | "gate_up_proj" => "gate_up_proj",
            "down" | "down_proj" => "down_proj",
            "moe_gate_up" | "moe_gate_up_proj" => "moe_gate_up_proj",
            "moe_down" | "moe_down_proj" => "moe_down_proj",
            "shared_gate" | "shared_gate_proj" => "shared_gate_proj",
            "shared_up" | "shared_up_proj" => "shared_up_proj",
            "shared_gate_up" | "shared_gate_up_proj" => "shared_gate_up_proj",
            "shared_down" | "shared_down_proj" => "shared_down_proj",
            "gdn_in" | "gdn_in_proj" => "gdn_in_proj",
            "gdn_qkv" | "gdn_qkv_proj" | "in_proj_qkv" => "gdn_qkv_proj",
            "gdn_z" | "gdn_z_proj" | "in_proj_z" => "gdn_z_proj",
            "gdn_out" | "gdn_out_proj" | "out_proj" => "gdn_out_proj",
            "conv_in" | "conv_in_proj" | "short_conv_in" => "conv_in_proj",
            "conv_out" | "conv_out_proj" | "short_conv_out" => "conv_out_proj",
            "mamba_in" | "mamba_in_proj" => "mamba_in_proj",
            "mamba_out" | "mamba_out_proj" => "mamba_out_proj",
            "moe_up" | "moe_up_proj" => "moe_up_proj",
            "mlp_up" | "mlp_up_proj" => "mlp_up_proj",
            "mlp_down" | "mlp_down_proj" => "mlp_down_proj",
            "lm" | "lm_head" => "lm_head",
            "ple_gate" | "per_layer_input_gate" => "ple_gate",
            "ple_proj" | "per_layer_projection" => "ple_proj",
            "ple_model_proj" | "per_layer_model_projection" => "ple_model_proj",
            "qk" | "qk_proj" => "qk_proj",
            other => {
                return Err(EmitError::Other(format!(
                    "unknown projection '{other}' in --mixed-w8-projs (expected q_proj, k_proj, v_proj, o_proj, qkv_proj, qkv_a_proj, q_b_proj, kv_b_proj, gate_proj, up_proj, gate_up_proj, down_proj, gdn_in_proj, gdn_qkv_proj, gdn_z_proj, gdn_out_proj, mamba_in_proj, mamba_out_proj, attn_gate_proj, shared_gate_proj, shared_up_proj, shared_gate_up_proj, shared_down_proj, moe_gate_up_proj, moe_up_proj, moe_down_proj, mlp_up_proj, mlp_down_proj, lm_head)"
                )));
            }
        };
        out.insert(canon.to_string());
    }
    Ok(out)
}

/// Parse an activation-width projection selector: `"none"`, `"all"`, `"sensitive"`
/// (`down_proj,o_proj,gdn_out_proj,lm_head`), or a comma-separated list of canonical roles.
pub fn parse_a16_proj_spec(spec: &str) -> Result<BTreeSet<String>> {
    let trimmed = spec.trim().to_ascii_lowercase();
    if trimmed.is_empty() || trimmed == "none" {
        return Ok(BTreeSet::new());
    }
    if trimmed == "all" || trimmed == "*" {
        return Ok(BTreeSet::from(["*".to_string()]));
    }
    if trimmed == "sensitive" {
        return Ok(BTreeSet::from([
            "down_proj".to_string(),
            "o_proj".to_string(),
            "gdn_out_proj".to_string(),
            "conv_out_proj".to_string(),
            "lm_head".to_string(),
        ]));
    }
    parse_proj_spec(spec)
}

/// One `--bits-map` rule: role `role` in every layer of `layers` uses `bits` weight bits
/// (`2`, `4`, `6` or `8`). A rule on `lm_head` ignores `layers` (the head has no layer index).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitsRule {
    pub layers: BTreeSet<usize>,
    pub role: String,
    pub bits: u8,
}

/// Fused projection roles and their member roles (`--fuse-qkv-mlp`).
const FUSED_ROLE_GROUPS: [(&str, &[&str]); 5] = [
    ("qkv_proj", &["q_proj", "k_proj", "v_proj"]),
    ("qk_proj", &["q_proj", "k_proj"]),
    ("gate_up_proj", &["gate_proj", "up_proj"]),
    ("gdn_in_proj", &["gdn_qkv_proj", "gdn_z_proj"]),
    (
        "shared_gate_up_proj",
        &["shared_gate_proj", "shared_up_proj"],
    ),
];

fn fused_members(role: &str) -> Option<&'static [&'static str]> {
    FUSED_ROLE_GROUPS
        .iter()
        .find(|(fused, _)| *fused == role)
        .map(|&(_, members)| members)
}

/// Parse a `--bits-map` JSON document `{"rules": [{"layers": "*", "role": "gate_up_proj",
/// "bits": 6}, ...]}` for a model with `n_layers` layers. `layers` takes `"*"` (every layer) or
/// the `--mixed-w8-layers` syntax (`edges`, `first2`, `last2`, `0,1,-1`, `0..2`); `role` takes
/// the projection role names of `--mixed-w8-projs`. Later rules override earlier ones.
pub fn parse_bits_map(json: &str, n_layers: usize) -> Result<Vec<BitsRule>> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct RawRule {
        layers: String,
        role: String,
        bits: u8,
    }
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct RawMap {
        rules: Vec<RawRule>,
    }
    let raw: RawMap = serde_json::from_str(json)
        .map_err(|e| EmitError::Other(format!("invalid --bits-map JSON: {e}")))?;
    let mut rules = Vec::with_capacity(raw.rules.len());
    for (i, r) in raw.rules.into_iter().enumerate() {
        if !matches!(r.bits, 2 | 4 | 6 | 8) {
            return Err(EmitError::Other(format!(
                "--bits-map rule {i}: unsupported bits {} (expected 2, 4, 6, or 8)",
                r.bits
            )));
        }
        let roles = parse_proj_spec(&r.role)
            .map_err(|e| EmitError::Other(format!("--bits-map rule {i}: {e}")))?;
        let role = match roles.into_iter().collect::<Vec<_>>().as_slice() {
            [one] => one.clone(),
            _ => {
                return Err(EmitError::Other(format!(
                    "--bits-map rule {i}: role must name exactly one projection role, got '{}'",
                    r.role
                )));
            }
        };
        let spec = r.layers.trim();
        let layers = if spec == "*" {
            (0..n_layers).collect()
        } else {
            parse_layer_spec(spec, n_layers)
                .map_err(|e| EmitError::Other(format!("--bits-map rule {i}: {e}")))?
        };
        rules.push(BitsRule {
            layers,
            role,
            bits: r.bits,
        });
    }
    Ok(rules)
}

/// The `xylo_quant.bits_map` record of a `--bits-map` document with SHA-256 `sha256`: its rules
/// in file order with `layers` as written and the canonical role name, so `{"rules": ...}` of the
/// record is itself a valid map. Fails where [`parse_bits_map`] fails.
pub fn bits_map_meta(json: &str, n_layers: usize, sha256: String) -> Result<BitsMapMeta> {
    let rules = parse_bits_map(json, n_layers)?;
    let raw: serde_json::Value = serde_json::from_str(json)
        .map_err(|e| EmitError::Other(format!("invalid --bits-map JSON: {e}")))?;
    let layers = raw["rules"]
        .as_array()
        .map(|r| {
            r.iter()
                .map(|rule| {
                    rule["layers"]
                        .as_str()
                        .unwrap_or_default()
                        .trim()
                        .to_string()
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    Ok(BitsMapMeta {
        sha256,
        rules: rules
            .into_iter()
            .zip(layers)
            .map(|(rule, layers)| BitsMapRuleMeta {
                layers,
                role: rule.role,
                bits: rule.bits,
            })
            .collect(),
    })
}

/// Options controlling `compile_llama_to_n40pack`.
#[derive(Debug, Clone)]
pub struct CompileLlmOptions {
    /// Maximum number of projections in one work batch. None uses the original scheduling.
    pub projection_jobs: Option<std::num::NonZeroUsize>,
    /// Default weight bitwidth for transformer projections (`2` = W2xA8, `4` = W4xA8, `8` = W8xA8).
    pub bits: u8,
    /// Weight bitwidth for `lm_head` (`2`, `4`, or `8`).
    pub lm_head_bits: u8,
    /// Per-channel weight quantization method (`MseClip`, `MinMax`, `SmoothQuant`, or `Gptq`).
    pub weight_method: WeightQuantMethod,
    /// Let GPTQ emit `-8` in W4 projections. Off here; `n40c compile-llm` turns it on for
    /// Llama-family and Qwen `--weights gptq` builds unless `--no-w4-full-range`, and for Gemma 4
    /// only with `--w4-full-range`. Raon-1-nano builds do not read it.
    pub w4_full_range: bool,
    /// N40 container version for each projection subgraph (`7` or `8`).
    pub n40_version: u16,
    /// Target core allocation mode (`Single`, `Global4` 1-doorbell 4-core, `Global8` 2-doorbell 8-core).
    pub core_mode: CoreMode,
    /// `.n40pack` streaming chunk ceiling (`<= 64 MiB`).
    pub chunk_bytes: u64,
    /// `.n40pack` payload compression (`None`, `Lz4`, `Zstd`).
    pub compression: CompressionKind,
    /// Optional cap on compiled transformer layers (e.g., `Some(2)` for rapid validation).
    pub max_layers: Option<usize>,
    /// Optional SmoothQuant migration exponent (`None` -> auto `0.85` W8 / `0.50` W4 / `0.40` W2; `Some(0.0)` disables).
    pub smooth_alpha: Option<f32>,
    /// Number of 64-aligned output-channel shards per projection (`1` = unsharded, `2`/`4`/`8` = multi-subgraph).
    pub oc_shards: usize,
    /// Vertically fuse `q/k/v` (`qkv_proj`) and `gate/up` (`gate_up_proj`) per layer to cut host-NPU sync waves by 43%.
    pub fuse_qkv_mlp: bool,
    /// Transformer layer indices promoted to `W8xA8` (mixed precision for outlier-sensitive edge layers).
    pub mixed_w8_layers: BTreeSet<usize>,
    /// Projection roles promoted to `W8xA8` across all layers (e.g., `down_proj`, `o_proj`, `v_proj`, `lm_head`).
    pub mixed_w8_projs: BTreeSet<String>,
    /// Per-projection weight widths from `--bits-map` ([`parse_bits_map`]); they take precedence
    /// over `bits`, `lm_head_bits`, `mixed_w8_layers` and `mixed_w8_projs`. Empty = unused.
    pub bits_map: Vec<BitsRule>,
    /// Projection roles promoted to 16-bit `S8_PLANES_HI_LO` input activations (`"*"` = all).
    pub a16_projs: BTreeSet<String>,
    /// Projection roles promoted to 16-bit `S8_PLANES_HI_LO` output activations (`"*"` = all).
    pub o16_projs: BTreeSet<String>,
    /// Maximum power-of-2 block size for orthogonal Walsh-Hadamard rotation (`0` = disabled, e.g. `2048`).
    /// Rotates weights (`W_rot = W H`) at compile time and activations (`X_rot = H X`) on host
    /// (`H^T = H, H^2 = I`) to crush activation/weight outlier crest factors with zero NPU overhead.
    pub hadamard_max_block: usize,
    /// Optional batched prefill row count (`0` or `1` = disabled, default; e.g. `32` or `64`).
    /// When `> 1`, body projections emit dual-variant N40v8 (`decode_m1` + `prefill_m{M}`)
    /// carriers sharing one resident weight payload (`lm_head` stays decode-only) and upgrade
    /// `.n40pack` to N40P v2 `batched_gemm_v1`.
    pub prefill_batch: usize,
    /// Override batched prefill rows (2..=1024) for canonical body projection roles
    /// when `prefill_batch > 1`. An empty map uses the common row count for every role.
    pub prefill_rows: BTreeMap<String, usize>,
    /// Emit `decode_m1` (and decode-only `lm_head`) in 1-doorbell 4-core `Global4` mode while
    /// keeping batched prefill variants in full 8-core `Global8` mode (`0 B` extra weights).
    pub decode_global4: bool,
    /// Output range of 16-bit-output (`O16`) projections relative to the calibrated range
    /// ([`O16Headroom::X1`] = the calibrated `O8` range: `1.85x` for body projections, less for
    /// `lm_head`). Each factor of 2 moves one of the 16 output bits from resolution to range, so
    /// tokens outside the calibration set do not clip; `X4` keeps about 13 bits of resolution.
    pub o16_out_headroom: O16Headroom,
    /// Opt-in escape hatch allowing A16/O16 compilation without calibration output scales
    /// (falling back to synthetic weight-RMS scales). Disabled by default (`false`) so
    /// uncalibrated A16/O16 builds fail closed instead of silently degrading accuracy.
    pub allow_uncalibrated_a16: bool,
    /// Parameterized PCIe NPU card GEMM ISA knobs.
    pub knobs: Npu40GemmIsaKnobs,
    /// `--imatrix`: a llama.cpp importance matrix for the clip search and GPTQ. `None` = unused.
    pub imatrix: Option<ImatrixOptions>,
    /// Strength of a GPTQ Hessian prior built from the calibration's own mean square input alone
    /// ([`ProjImatrix::hessian_prior`]): `--imatrix-lambda` without `--imatrix`, which the CLI
    /// sets to 1 for calibrated GPTQ builds unless told otherwise. Ignored with
    /// [`Self::imatrix`], which carries its own strength, and without calibration data. `None` =
    /// no prior.
    pub calib_prior_lambda: Option<f64>,
    /// Record of the `--bits-map` file for `xylo_quant.bits_map` ([`bits_map_meta`]).
    pub bits_map_meta: Option<BitsMapMeta>,
}

/// A llama.cpp importance matrix (`--imatrix`) and how far the quantizers follow it.
#[derive(Debug, Clone)]
pub struct ImatrixOptions {
    /// The parsed file.
    pub imatrix: Imatrix,
    /// SHA-256 of the file (lowercase hex).
    pub sha256: String,
    /// Blend weight `W` in `[0, 1]` against the calibration diagonal (`--imatrix-weight`).
    pub weight: f64,
    /// Strength of the GPTQ Hessian prior (`--imatrix-lambda`,
    /// [`n40c_quant::IMATRIX_GPTQ_LAMBDA`] by default); see [`ProjImatrix::hessian_prior`].
    pub lambda: f64,
}

impl Default for CompileLlmOptions {
    fn default() -> Self {
        Self {
            projection_jobs: None,
            bits: 4,
            lm_head_bits: 4,
            weight_method: WeightQuantMethod::MseClip,
            w4_full_range: false,
            n40_version: 7,
            core_mode: CoreMode::Single,
            chunk_bytes: MAX_STREAM_CHUNK_BYTES,
            compression: CompressionKind::None,
            max_layers: None,
            smooth_alpha: None,
            oc_shards: 1,
            fuse_qkv_mlp: false,
            mixed_w8_layers: BTreeSet::new(),
            mixed_w8_projs: BTreeSet::new(),
            bits_map: Vec::new(),
            a16_projs: BTreeSet::new(),
            o16_projs: BTreeSet::new(),
            hadamard_max_block: 0,
            prefill_batch: 0,
            prefill_rows: BTreeMap::new(),
            decode_global4: false,
            o16_out_headroom: O16Headroom::X1,
            allow_uncalibrated_a16: false,
            knobs: Npu40GemmIsaKnobs::default(),
            imatrix: None,
            calib_prior_lambda: None,
            bits_map_meta: None,
        }
    }
}

/// Load no more than one batch of weights and publish results in projection order.
pub(crate) fn compile_projection_group<P, Work: Send, T: Send>(
    opts: &CompileLlmOptions,
    builder: &mut N40PackBuilder,
    acc: &mut crate::qwen4_moe::CompileAcc,
    projections: &[P],
    load: impl Fn(&P) -> Work,
    emit: impl Fn(Work, &mut N40PackBuilder, &mut crate::qwen4_moe::CompileAcc) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let mut estimates = Vec::with_capacity(projections.len());
    let jobs = opts.projection_jobs.map_or(1, std::num::NonZeroUsize::get);
    for batch in projections.chunks(jobs) {
        if let [projection] = batch {
            estimates.push(emit(load(projection), builder, acc)?);
            continue;
        }
        let work: Vec<_> = batch.iter().map(&load).collect();
        let results: Vec<_> = work
            .into_par_iter()
            .map(|weights| {
                n40c_sim::vm::rule5::defer_warnings(|| {
                    let mut entries = N40PackBuilder::new("")
                        .with_chunk_bytes(opts.chunk_bytes)
                        .map_err(|err| EmitError::Other(err.to_string()))?
                        .with_compression(opts.compression);
                    let mut local = crate::qwen4_moe::CompileAcc::default();
                    let estimate = emit(weights, &mut entries, &mut local)?;
                    Ok::<_, EmitError>((estimate, entries, local))
                })
            })
            .collect();
        for (result, warnings) in results {
            warnings.print();
            let (estimate, entries, local) = result?;
            builder
                .append_entries(entries)
                .map_err(|err| EmitError::Other(err.to_string()))?;
            estimates.push(estimate);
            acc.subgraphs_emitted += local.subgraphs_emitted;
            acc.total_npu_weight_bytes += local.total_npu_weight_bytes;
            acc.components.extend(local.components);
            acc.quant_layers.extend(local.quant_layers);
            acc.observed_bits.extend(local.observed_bits);
        }
    }
    Ok(estimates)
}

fn proj_role_matches(set: &BTreeSet<String>, role: &str) -> bool {
    if set.contains("*") || set.contains(role) {
        return true;
    }
    if role == "qkv_proj"
        && (set.contains("q_proj") || set.contains("k_proj") || set.contains("v_proj"))
    {
        return true;
    }
    if role == "qk_proj" && (set.contains("q_proj") || set.contains("k_proj")) {
        return true;
    }
    if role == "gate_up_proj" && (set.contains("gate_proj") || set.contains("up_proj")) {
        return true;
    }
    if role == "gdn_in_proj" && (set.contains("gdn_qkv_proj") || set.contains("gdn_z_proj")) {
        return true;
    }
    if role == "shared_gate_up_proj"
        && (set.contains("shared_gate_proj") || set.contains("shared_up_proj"))
    {
        return true;
    }
    if (role == "gdn_out_proj" || role == "conv_out_proj") && set.contains("o_proj") {
        return true;
    }
    false
}

impl CompileLlmOptions {
    /// Refuse projection row overrides for an operation that does not use them.
    pub fn reject_prefill_rows(&self, operation: &str) -> Result<()> {
        if !self.prefill_rows.is_empty() {
            return Err(EmitError::Other(format!(
                "--prefill-rows is unsupported for {operation}"
            )));
        }
        Ok(())
    }

    /// Validate row overrides against the body projections emitted for this model.
    pub fn validate_prefill_rows(&self, cfg: &LlamaConfig, n_layers: usize) -> Result<()> {
        if !self.prefill_rows.is_empty() && self.prefill_batch == 0 {
            return Err(EmitError::Other(
                "--prefill-rows requires --prefill-batch".into(),
            ));
        }
        for (role, &rows) in &self.prefill_rows {
            if !(2..=1024).contains(&rows) {
                return Err(EmitError::Other(format!(
                    "--prefill-rows {role}={rows}: expected 2..=1024 rows"
                )));
            }
            if !(0..n_layers)
                .flat_map(|l| cfg.body_projection_roles(l, self.fuse_qkv_mlp))
                .any(|emitted| emitted == role.as_str())
            {
                return Err(EmitError::Other(format!(
                    "--prefill-rows: '{role}' is not a body projection in the compiled model"
                )));
            }
        }
        Ok(())
    }

    pub(crate) fn w4_gptq_options(&self, width: usize, calib_rows: usize) -> W4GptqOptions {
        W4GptqOptions {
            full_range: self.w4_full_range,
            wide_hessian: (width > 2048 || self.w4_full_range)
                && calib_rows >= width
                && hadamard_block_for_dim(width, self.hadamard_max_block) > 1,
        }
    }

    /// Resolve effective SmoothQuant migration exponent (defaults to `0.0` when Hadamard rotation
    /// or full A16 activations are enabled so weights are not distorted unnecessarily).
    pub fn effective_smooth_alpha(&self) -> f32 {
        if let Some(a) = self.smooth_alpha {
            return a;
        }
        if self.hadamard_max_block > 1 || self.knobs.in_is_16() || self.a16_projs.contains("*") {
            return 0.0;
        }
        match self.bits {
            8.. => 0.85,
            4..=7 => 0.50,
            _ => 0.40,
        }
    }

    /// Resolve `(in_act_bits, out_act_bits)` (`8` or `16`) for one projection `role`.
    pub fn effective_act_bits_for(&self, role: &str) -> (u8, u8) {
        let in_b = if self.knobs.in_is_16() || proj_role_matches(&self.a16_projs, role) {
            16
        } else {
            8
        };
        let out_b = if self.knobs.out_is_16() || proj_role_matches(&self.o16_projs, role) {
            16
        } else {
            8
        };
        (in_b, out_b)
    }

    /// Returns true if any projection in this compile requests 16-bit input or output activations.
    pub fn uses_any_a16(&self) -> bool {
        self.knobs.in_is_16()
            || self.knobs.out_is_16()
            || !self.a16_projs.is_empty()
            || !self.o16_projs.is_empty()
    }

    /// Resolve effective weight bitwidth (`2`, `4`, `6`, or `8`) for `(layer, role)`: the
    /// `bits_map` rule that applies last wins, otherwise `mixed_w8_layers`, `mixed_w8_projs` and
    /// the global widths decide. A fused role takes its members' common width; members that
    /// disagree are refused by [`Self::validate_bits_map`].
    pub fn effective_bits_for(&self, layer: Option<usize>, role: &str) -> u8 {
        match self.bits_map_bits_for(layer, role) {
            Ok(Some(bits)) => bits,
            _ => self.legacy_bits_for(layer, role),
        }
    }

    pub(crate) fn bits_rule_matches(rule: &BitsRule, layer: Option<usize>, role: &str) -> bool {
        if role == "lm_head" {
            return rule.role == "lm_head";
        }
        let in_layer = layer.is_some_and(|l| rule.layers.contains(&l));
        in_layer
            && (rule.role == role
                || fused_members(&rule.role).is_some_and(|members| members.contains(&role)))
    }

    /// The `bits_map` width of `(layer, role)`, `Ok(None)` when no rule applies. For a fused
    /// role every member resolves on its own (a rule on the fused role sets every member, a
    /// member without a rule keeps its width without the map) and they must agree.
    fn bits_map_bits_for(&self, layer: Option<usize>, role: &str) -> Result<Option<u8>> {
        if self.bits_map.is_empty() {
            return Ok(None);
        }
        let last = |r: &str| {
            self.bits_map
                .iter()
                .rev()
                .find(|rule| Self::bits_rule_matches(rule, layer, r))
                .map(|rule| rule.bits)
        };
        let Some(members) = fused_members(role) else {
            return Ok(last(role));
        };
        let resolved: Vec<(&str, Option<u8>)> = members
            .iter()
            .map(|&m| {
                let direct = self.bits_map.iter().rev().find(|rule| {
                    Self::bits_rule_matches(rule, layer, m) || {
                        rule.role == role && layer.is_some_and(|l| rule.layers.contains(&l))
                    }
                });
                (m, direct.map(|rule| rule.bits))
            })
            .collect();
        if resolved.iter().all(|(_, b)| b.is_none()) {
            return Ok(None);
        }
        let widths: Vec<(&str, u8)> = resolved
            .iter()
            .map(|&(m, b)| (m, b.unwrap_or_else(|| self.legacy_bits_for(layer, m))))
            .collect();
        if widths.iter().all(|&(_, b)| b == widths[0].1) {
            return Ok(Some(widths[0].1));
        }
        let detail: Vec<String> = widths.iter().map(|(m, b)| format!("{m}={b}")).collect();
        Err(EmitError::Other(format!(
            "--bits-map: fused {role} in layer {} needs one width for all members, got {} (set every member, or put the rule on {role})",
            layer.map_or_else(|| "-".to_string(), |l| l.to_string()),
            detail.join(", ")
        )))
    }

    /// Refuse `bits_map` rules that give the members of a fused projection different widths
    /// (only fused roles are checked, and only with `fuse_qkv_mlp`).
    pub fn validate_bits_map(&self, n_layers: usize) -> Result<()> {
        self.validate_bits_map_except(n_layers, |_, _| false)
    }

    /// [`Self::validate_bits_map`] without the fused roles that `absent(layer, role)` says the
    /// layer does not have.
    pub fn validate_bits_map_except(
        &self,
        n_layers: usize,
        absent: impl Fn(usize, &str) -> bool,
    ) -> Result<()> {
        if self.bits_map.is_empty() || !self.fuse_qkv_mlp {
            return Ok(());
        }
        for l in 0..n_layers {
            for (fused, _) in FUSED_ROLE_GROUPS {
                if !absent(l, fused) {
                    self.bits_map_bits_for(Some(l), fused)?;
                }
            }
        }
        Ok(())
    }

    /// Width without `bits_map`: `mixed_w8_layers`, `mixed_w8_projs`, `bits` and `lm_head_bits`.
    fn legacy_bits_for(&self, layer: Option<usize>, role: &str) -> u8 {
        if role == "lm_head" {
            return if self.mixed_w8_projs.contains("lm_head") {
                8
            } else {
                self.lm_head_bits
            };
        }
        if let Some(l) = layer
            && self.mixed_w8_layers.contains(&l)
        {
            return 8;
        }
        if self.mixed_w8_projs.contains(role) {
            return 8;
        }
        if role == "qkv_proj"
            && (self.mixed_w8_projs.contains("q_proj")
                || self.mixed_w8_projs.contains("k_proj")
                || self.mixed_w8_projs.contains("v_proj"))
        {
            return 8;
        }
        if role == "qk_proj"
            && (self.mixed_w8_projs.contains("q_proj")
                || self.mixed_w8_projs.contains("k_proj")
                || self.mixed_w8_projs.contains("qkv_proj"))
        {
            return 8;
        }
        if role == "gate_up_proj"
            && (self.mixed_w8_projs.contains("gate_proj")
                || self.mixed_w8_projs.contains("up_proj"))
        {
            return 8;
        }
        if role == "gdn_in_proj"
            && (self.mixed_w8_projs.contains("gdn_qkv_proj")
                || self.mixed_w8_projs.contains("gdn_z_proj"))
        {
            return 8;
        }
        if role == "shared_gate_up_proj"
            && (self.mixed_w8_projs.contains("shared_gate_proj")
                || self.mixed_w8_projs.contains("shared_up_proj"))
        {
            return 8;
        }
        if role == "gdn_out_proj" && self.mixed_w8_projs.contains("o_proj") {
            return 8;
        }
        self.bits
    }
}

/// Summary returned after compiling an LLM into a `.n40pack` bundle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileLlmSummary {
    pub model_name: String,
    pub layers_compiled: usize,
    pub subgraphs_emitted: usize,
    pub host_tensors_emitted: usize,
    pub total_npu_weight_bytes: u64,
    pub n40pack_bytes: usize,
    pub bits: u8,
    pub lm_head_bits: u8,
}

/// Abstraction supplying named FP32 tensors one at a time (implemented by streaming
/// `SafetensorsDir` and by `SyntheticLlamaModel`).
pub trait LlamaWeightSource {
    fn config(&self) -> &LlamaConfig;
    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)>;
    fn has_tensor(&self, name: &str) -> bool {
        self.read_tensor_f32(name).is_ok()
    }
    fn read_optional_tensor_f32(&self, name: &str) -> Result<Option<(Vec<usize>, Vec<f32>)>> {
        if self.has_tensor(name) {
            self.read_tensor_f32(name).map(Some)
        } else {
            Ok(None)
        }
    }
    fn read_optional_file(&self, filename: &str) -> Option<Vec<u8>> {
        let _ = filename;
        None
    }
}

#[derive(Debug, Clone)]
pub(crate) struct SafetensorEntry {
    pub(crate) file_path: PathBuf,
    pub(crate) dtype: String,
    pub(crate) shape: Vec<usize>,
    pub(crate) data_start: u64,
    pub(crate) byte_len: usize,
}

impl SafetensorEntry {
    pub(crate) fn read_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let timer = Stage::Checkpoint.start();
        let mut f = File::open(&self.file_path)
            .map_err(|e| EmitError::Other(format!("opening {}: {e}", self.file_path.display())))?;
        f.seek(SeekFrom::Start(self.data_start))
            .map_err(|e| EmitError::Other(format!("seeking tensor '{name}': {e}")))?;
        let mut raw = vec![0u8; self.byte_len];
        f.read_exact(&mut raw)
            .map_err(|e| EmitError::Other(format!("reading tensor '{name}': {e}")))?;

        let floats = match self.dtype.as_str() {
            "BF16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
                .collect(),
            "F16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f16_to_f32(u16::from_le_bytes(*b)))
                .collect(),
            "F32" => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
            other => {
                return Err(EmitError::Other(format!(
                    "unsupported safetensors dtype '{other}' for tensor '{name}'"
                )));
            }
        };
        timer.finish(raw.len());
        Ok((self.shape.clone(), floats))
    }
}

/// Pure-Rust, zero-dependency streaming Hugging Face `safetensors` directory reader.
///
/// Reads ONLY one tensor at a time via `File::seek`, keeping peak RAM `< 512 MiB` even when
/// compiling a 7.26B BF16 model (`skt/A.X-3.1-Light`).
pub struct SafetensorsDir {
    dir: PathBuf,
    config: LlamaConfig,
    index: HashMap<String, SafetensorEntry>,
}

pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);
    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127i32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xff << 23) | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(out_bits)
}

#[inline]
pub(crate) fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline]
fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let round_bias = 0x7fffu32 + ((bits >> 16) & 1);
    (bits.wrapping_add(round_bias) >> 16) as u16
}

pub(crate) fn index_safetensors_file(
    path: &Path,
    out: &mut HashMap<String, SafetensorEntry>,
) -> Result<()> {
    let mut f = File::open(path)
        .map_err(|e| EmitError::Other(format!("opening {}: {e}", path.display())))?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)
        .map_err(|e| EmitError::Other(format!("reading safetensors header len: {e}")))?;
    let hdr_len = u64::from_le_bytes(len_buf) as usize;
    let mut hdr_bytes = vec![0u8; hdr_len];
    f.read_exact(&mut hdr_bytes)
        .map_err(|e| EmitError::Other(format!("reading safetensors header: {e}")))?;
    let hdr: serde_json::Value = serde_json::from_slice(&hdr_bytes)
        .map_err(|e| EmitError::Other(format!("parsing safetensors JSON header: {e}")))?;
    let obj = hdr
        .as_object()
        .ok_or_else(|| EmitError::Other("safetensors header is not a JSON object".into()))?;
    let base_off = 8u64 + (hdr_len as u64);

    for (name, meta) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype = meta
            .get("dtype")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("F32")
            .to_string();
        let shape: Vec<usize> = meta
            .get("shape")
            .and_then(serde_json::Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_u64().map(|u| u as usize))
                    .collect()
            })
            .unwrap_or_default();
        let offs = meta
            .get("data_offsets")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| EmitError::Other(format!("tensor '{name}' missing data_offsets")))?;
        if offs.len() != 2 {
            return Err(EmitError::Other(format!(
                "tensor '{name}' invalid data_offsets"
            )));
        }
        let s = offs[0].as_u64().unwrap_or(0);
        let e = offs[1].as_u64().unwrap_or(0);
        out.insert(
            name.clone(),
            SafetensorEntry {
                file_path: path.to_path_buf(),
                dtype,
                shape,
                data_start: base_off + s,
                byte_len: (e.saturating_sub(s)) as usize,
            },
        );
    }
    Ok(())
}

pub(crate) fn index_safetensors_dir(dir: &Path) -> Result<HashMap<String, SafetensorEntry>> {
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
    Ok(index)
}

#[derive(Deserialize)]
struct SafetensorHeaderEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

struct SafetensorHeader(BTreeMap<String, serde_json::Value>);

impl<'de> Deserialize<'de> for SafetensorHeader {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        struct HeaderVisitor;

        impl<'de> serde::de::Visitor<'de> for HeaderVisitor {
            type Value = SafetensorHeader;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a safetensors header object")
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut entries = BTreeMap::new();
                while let Some((name, meta)) = map.next_entry::<String, serde_json::Value>()? {
                    if entries.insert(name.clone(), meta).is_some() {
                        return Err(serde::de::Error::custom(format!(
                            "duplicate tensor '{name}'"
                        )));
                    }
                }
                Ok(SafetensorHeader(entries))
            }
        }

        deserializer.deserialize_map(HeaderVisitor)
    }
}

fn index_safetensors_header(path: &Path, out: &mut HashMap<String, SafetensorEntry>) -> Result<()> {
    let read_error = |what: &str, error: std::io::Error| {
        EmitError::Other(format!("{what} {}: {error}", path.display()))
    };
    let mut f = File::open(path).map_err(|e| read_error("opening", e))?;
    let file_len = f.metadata().map_err(|e| read_error("statting", e))?.len();
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)
        .map_err(|e| read_error("reading safetensors header length from", e))?;
    let hdr_len = u64::from_le_bytes(len_buf);
    if hdr_len > 100_000_000 || hdr_len > file_len.saturating_sub(8) {
        return Err(EmitError::Other(format!(
            "invalid safetensors header length {hdr_len} in {}",
            path.display()
        )));
    }
    let base_off = 8 + hdr_len;
    let mut hdr_bytes = vec![0u8; hdr_len as usize];
    f.read_exact(&mut hdr_bytes)
        .map_err(|e| read_error("reading safetensors header from", e))?;
    let SafetensorHeader(entries) = serde_json::from_slice(&hdr_bytes).map_err(|e| {
        EmitError::Other(format!(
            "parsing safetensors header in {}: {e}",
            path.display()
        ))
    })?;
    let mut ranges = Vec::with_capacity(entries.len());
    for (name, meta) in entries {
        if name == "__metadata__" {
            continue;
        }
        let SafetensorHeaderEntry {
            dtype,
            shape,
            data_offsets: [start, end],
        } = serde_json::from_value(meta).map_err(|e| {
            EmitError::Other(format!(
                "invalid header for tensor '{name}' in {}: {e}",
                path.display()
            ))
        })?;
        if start > end || base_off.checked_add(end).is_none() {
            return Err(EmitError::Other(format!(
                "tensor '{name}' has invalid data_offsets {start}..{end} in {}",
                path.display()
            )));
        }
        if end > file_len - base_off {
            return Err(EmitError::Other(format!(
                "tensor '{name}' exceeds truncated safetensors file {}",
                path.display()
            )));
        }
        let byte_len = usize::try_from(end - start).map_err(|_| {
            EmitError::Other(format!("tensor '{name}' byte length overflows usize"))
        })?;
        if out.contains_key(&name) {
            return Err(EmitError::Other(format!(
                "duplicate tensor '{name}' in {}",
                path.display()
            )));
        }
        ranges.push((start, end, name.clone()));
        out.insert(
            name,
            SafetensorEntry {
                file_path: path.to_path_buf(),
                dtype,
                shape,
                data_start: base_off + start,
                byte_len,
            },
        );
    }
    ranges.sort_unstable();
    let mut offset = 0;
    for (start, end, name) in ranges {
        if start != offset {
            return Err(EmitError::Other(format!(
                "tensor '{name}' has noncontiguous data_offsets in {}",
                path.display()
            )));
        }
        offset = end;
    }
    if offset < file_len - base_off {
        return Err(EmitError::Other(format!(
            "unexpected trailing data in {}",
            path.display()
        )));
    }
    Ok(())
}

pub(crate) fn index_safetensors_dir_checked(
    dir: &Path,
) -> Result<HashMap<String, SafetensorEntry>> {
    #[derive(Deserialize)]
    struct ShardIndex {
        weight_map: BTreeMap<String, String>,
    }

    let mut index = HashMap::new();
    let idx_path = dir.join("model.safetensors.index.json");
    let raw = match std::fs::read(&idx_path) {
        Ok(raw) => Some(raw),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => {
            return Err(EmitError::Other(format!(
                "reading {}: {e}",
                idx_path.display()
            )));
        }
    };
    if let Some(raw) = raw {
        let ShardIndex { weight_map } = serde_json::from_slice(&raw)
            .map_err(|e| EmitError::Other(format!("parsing {}: {e}", idx_path.display())))?;
        let mut shards = BTreeSet::new();
        for (name, shard) in &weight_map {
            if Path::new(shard).file_name().and_then(|s| s.to_str()) != Some(shard.as_str()) {
                return Err(EmitError::Other(format!(
                    "tensor '{name}' has invalid shard filename '{shard}'"
                )));
            }
            shards.insert(shard);
        }
        for shard in shards {
            index_safetensors_header(&dir.join(shard), &mut index)?;
        }
        for (name, shard) in &weight_map {
            if index
                .get(name)
                .is_none_or(|entry| entry.file_path != dir.join(shard))
            {
                return Err(EmitError::Other(format!(
                    "tensor '{name}' is missing from indexed shard '{shard}'"
                )));
            }
        }
        if let Some(name) = index.keys().find(|name| !weight_map.contains_key(*name)) {
            return Err(EmitError::Other(format!(
                "tensor '{name}' is absent from the shard index"
            )));
        }
    } else {
        let single = dir.join("model.safetensors");
        let sharded_single = dir.join("model-00001-of-00001.safetensors");
        let path = if single
            .try_exists()
            .map_err(|e| EmitError::Other(format!("checking {}: {e}", single.display())))?
        {
            single
        } else {
            sharded_single
        };
        index_safetensors_header(&path, &mut index)?;
    }
    Ok(index)
}

impl SafetensorsDir {
    /// Open a local Hugging Face checkpoint directory containing `config.json` and `*.safetensors`.
    pub fn open(dir: &Path) -> Result<Self> {
        let fallback_name = if dir
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            == Some("snapshots")
        {
            dir.parent()
                .and_then(|p| p.parent())
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str())
                .map(|s| s.strip_prefix("models--").unwrap_or(s).replace("--", "/"))
                .unwrap_or_else(|| "llama-model".to_string())
        } else {
            dir.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("llama-model")
                .to_string()
        };
        let mut config =
            LlamaConfig::from_hf_config_json(&dir.join("config.json"), &fallback_name)?;
        let index = index_safetensors_dir(dir)?;

        if index.contains_key("model.language_model.embed_tokens.weight") {
            config.tensor_prefix = "model.language_model".to_string();
        } else if index.contains_key("model.embed_tokens.weight") {
            config.tensor_prefix = "model".to_string();
        }

        Ok(Self {
            dir: dir.to_path_buf(),
            config,
            index,
        })
    }

    /// Resolve a Hugging Face repo ID (`org/name`) in the local HF hub cache if already downloaded.
    pub fn resolve_hf_cache_dir(repo_id: &str) -> Result<PathBuf> {
        let home = std::env::var("HF_HOME")
            .map(PathBuf::from)
            .or_else(|_| std::env::var("HOME").map(|h| PathBuf::from(h).join(".cache/huggingface")))
            .map_err(|_| EmitError::Other("cannot resolve HF cache directory".into()))?;
        let hub_name = format!("models--{}", repo_id.replace('/', "--"));
        let snaps = home.join("hub").join(hub_name).join("snapshots");
        if !snaps.exists() {
            return Err(EmitError::Other(format!(
                "HF repo '{repo_id}' not found in local cache ({}). Download it or pass --model-dir <dir>.",
                snaps.display()
            )));
        }
        let mut dirs: Vec<PathBuf> = std::fs::read_dir(&snaps)
            .map_err(|e| EmitError::Other(format!("reading {}: {e}", snaps.display())))?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.is_dir() && p.join("config.json").exists())
            .collect();
        dirs.sort();
        dirs.pop().ok_or_else(|| {
            EmitError::Other(format!(
                "no snapshot with config.json found under {}",
                snaps.display()
            ))
        })
    }
}

impl LlamaWeightSource for SafetensorsDir {
    fn config(&self) -> &LlamaConfig {
        &self.config
    }

    fn has_tensor(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let ent = self.index.get(name).ok_or_else(|| {
            EmitError::Other(format!(
                "tensor '{name}' missing from safetensors in {}",
                self.dir.display()
            ))
        })?;
        ent.read_f32(name)
    }

    fn read_optional_file(&self, filename: &str) -> Option<Vec<u8>> {
        std::fs::read(self.dir.join(filename)).ok()
    }
}

/// Deterministic in-memory synthetic Llama model for fast end-to-end compilation & accuracy tests.
#[derive(Debug, Clone)]
pub struct SyntheticLlamaModel {
    pub config: LlamaConfig,
    pub tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
}

impl SyntheticLlamaModel {
    /// Generate a well-conditioned deterministic Llama model with the given config and PRNG seed.
    pub fn generate(config: LlamaConfig, seed: u64) -> Self {
        let mut st = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        fn next_norm(st: &mut u64) -> f32 {
            // Sum of 4 uniforms minus 2 -> smooth approximate Gaussian with std ~ 0.58
            let mut acc = 0.0f32;
            for _ in 0..4 {
                *st = st
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((*st >> 40) as f32) / ((1u32 << 24) as f32);
                acc += u;
            }
            acc - 2.0
        }

        fn make_mat(st: &mut u64, rows: usize, cols: usize, scale: f32) -> (Vec<usize>, Vec<f32>) {
            let mut v = Vec::with_capacity(rows * cols);
            for _ in 0..rows * cols {
                v.push(next_norm(st) * scale);
            }
            (vec![rows, cols], v)
        }
        fn make_norm(st: &mut u64, dim: usize, zero_centered: bool) -> (Vec<usize>, Vec<f32>) {
            let base = if zero_centered { 0.0 } else { 1.0 };
            let mut v = Vec::with_capacity(dim);
            for _ in 0..dim {
                v.push(base + next_norm(st) * 0.08);
            }
            (vec![dim], v)
        }

        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let kv_dim = config.num_key_value_heads * config.head_dim;
        let q_dim = config.num_attention_heads * config.head_dim;
        let q_proj_out = config.q_proj_out_dim();
        let inv_h = (1.0 / (h as f32)).sqrt();
        let inv_i = (1.0 / (inter as f32)).sqrt();
        let zc = config.zero_centered_norm;

        let is_lfm = config.is_lfm();
        let mut tensors = BTreeMap::new();
        tensors.insert(
            config.tkey("embed_tokens.weight"),
            make_mat(&mut st, config.vocab_size, h, 0.35),
        );
        for l in 0..config.num_hidden_layers {
            let in_ln_suffix = if is_lfm {
                format!("layers.{l}.operator_norm.weight")
            } else {
                format!("layers.{l}.input_layernorm.weight")
            };
            tensors.insert(config.tkey(&in_ln_suffix), make_norm(&mut st, h, zc));
            if config.is_short_conv_layer(l) {
                let ck = config.conv_l_cache.max(1);
                tensors.insert(
                    config.tkey(&format!("layers.{l}.conv.in_proj.weight")),
                    make_mat(&mut st, 3 * h, h, inv_h),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.conv.conv.weight")),
                    (vec![h, 1, ck], make_mat(&mut st, h, ck, 0.25).1),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.conv.out_proj.weight")),
                    make_mat(&mut st, h, h, inv_h * 0.7),
                );
            } else if config.is_linear_attn_layer(l) {
                let gdn_qkv = config.gdn_qkv_dim();
                let gdn_val = config.gdn_val_dim();
                let hv = config.linear_num_value_heads;
                let dv = config.linear_value_head_dim;
                let ck = config.linear_conv_kernel_dim;
                let inv_v = (1.0 / (gdn_val as f32)).sqrt();
                tensors.insert(
                    config.tkey(&format!("layers.{l}.linear_attn.in_proj_qkv.weight")),
                    make_mat(&mut st, gdn_qkv, h, inv_h),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.linear_attn.in_proj_z.weight")),
                    make_mat(&mut st, gdn_val, h, inv_h),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.linear_attn.in_proj_a.weight")),
                    make_mat(&mut st, hv, h, inv_h * 0.5),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.linear_attn.in_proj_b.weight")),
                    make_mat(&mut st, hv, h, inv_h * 0.5),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.linear_attn.conv1d.weight")),
                    (vec![gdn_qkv, 1, ck], make_mat(&mut st, gdn_qkv, ck, 0.25).1),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.linear_attn.A_log")),
                    (
                        vec![hv],
                        (0..hv).map(|_| -1.5 + next_norm(&mut st) * 0.2).collect(),
                    ),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.linear_attn.dt_bias")),
                    (
                        vec![hv],
                        (0..hv).map(|_| -0.5 + next_norm(&mut st) * 0.2).collect(),
                    ),
                );
                // linear_attn.norm.weight is one-centered even on Qwen3.5
                tensors.insert(
                    config.tkey(&format!("layers.{l}.linear_attn.norm.weight")),
                    make_norm(&mut st, dv, false),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.linear_attn.out_proj.weight")),
                    make_mat(&mut st, h, gdn_val, inv_v * 0.7),
                );
            } else {
                tensors.insert(
                    config.tkey(&format!("layers.{l}.self_attn.q_proj.weight")),
                    make_mat(&mut st, q_proj_out, h, inv_h),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.self_attn.k_proj.weight")),
                    make_mat(&mut st, kv_dim, h, inv_h),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.self_attn.v_proj.weight")),
                    make_mat(&mut st, kv_dim, h, inv_h),
                );
                if config.model_type.eq_ignore_ascii_case("qwen2") {
                    tensors.insert(
                        config.tkey(&format!("layers.{l}.self_attn.q_proj.bias")),
                        (
                            vec![q_proj_out],
                            (0..q_proj_out).map(|_| next_norm(&mut st) * 0.25).collect(),
                        ),
                    );
                    tensors.insert(
                        config.tkey(&format!("layers.{l}.self_attn.k_proj.bias")),
                        (
                            vec![kv_dim],
                            (0..kv_dim).map(|_| next_norm(&mut st) * 0.25).collect(),
                        ),
                    );
                    tensors.insert(
                        config.tkey(&format!("layers.{l}.self_attn.v_proj.bias")),
                        (
                            vec![kv_dim],
                            (0..kv_dim).map(|_| next_norm(&mut st) * 0.25).collect(),
                        ),
                    );
                }
                if config.is_qwen3() || config.is_qwen3_5() {
                    tensors.insert(
                        config.tkey(&format!("layers.{l}.self_attn.q_norm.weight")),
                        make_norm(&mut st, config.head_dim, zc),
                    );
                    tensors.insert(
                        config.tkey(&format!("layers.{l}.self_attn.k_norm.weight")),
                        make_norm(&mut st, config.head_dim, zc),
                    );
                }
                if config.model_type.eq_ignore_ascii_case("lfm3") {
                    tensors.insert(
                        config.tkey(&format!("layers.{l}.self_attn.gate_proj.weight")),
                        make_mat(&mut st, config.num_attention_heads, h, inv_h * 0.5),
                    );
                }
                tensors.insert(
                    config.tkey(&format!("layers.{l}.self_attn.o_proj.weight")),
                    make_mat(&mut st, h, q_dim, inv_h * 0.7),
                );
            }
            if config.use_sandwich_norm {
                tensors.insert(
                    config.tkey(&format!("layers.{l}.post_operator_norm.weight")),
                    make_norm(&mut st, h, zc),
                );
            }
            let (post_ln_s, gate_s, up_s, down_s) = if is_lfm {
                (
                    format!("layers.{l}.ffn_norm.weight"),
                    format!("layers.{l}.feed_forward.w1.weight"),
                    format!("layers.{l}.feed_forward.w3.weight"),
                    format!("layers.{l}.feed_forward.w2.weight"),
                )
            } else {
                (
                    format!("layers.{l}.post_attention_layernorm.weight"),
                    format!("layers.{l}.mlp.gate_proj.weight"),
                    format!("layers.{l}.mlp.up_proj.weight"),
                    format!("layers.{l}.mlp.down_proj.weight"),
                )
            };
            tensors.insert(config.tkey(&post_ln_s), make_norm(&mut st, h, zc));
            tensors.insert(config.tkey(&gate_s), make_mat(&mut st, inter, h, inv_h));
            tensors.insert(config.tkey(&up_s), make_mat(&mut st, inter, h, inv_h));
            tensors.insert(
                config.tkey(&down_s),
                make_mat(&mut st, h, inter, inv_i * 0.7),
            );
            if config.use_sandwich_norm {
                tensors.insert(
                    config.tkey(&format!("layers.{l}.post_ffn_norm.weight")),
                    make_norm(&mut st, h, zc),
                );
            }
        }
        let final_norm_s = if is_lfm {
            "embedding_norm.weight"
        } else {
            "norm.weight"
        };
        tensors.insert(config.tkey(final_norm_s), make_norm(&mut st, h, zc));
        if !config.tie_word_embeddings {
            tensors.insert(
                "lm_head.weight".to_string(),
                make_mat(&mut st, config.vocab_size, h, inv_h),
            );
        }

        Self { config, tensors }
    }
}

impl LlamaWeightSource for SyntheticLlamaModel {
    fn config(&self) -> &LlamaConfig {
        &self.config
    }

    fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        self.tensors
            .get(name)
            .cloned()
            .ok_or_else(|| EmitError::Other(format!("synthetic tensor '{name}' missing")))
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust Llama math primitives (matches npu40-ext::PrePostProcessor exactly)
// ---------------------------------------------------------------------------

/// Largest power-of-2 block size dividing `dim`, capped at `max_block` (`1` when disabled).
#[inline]
pub fn hadamard_block_for_dim(dim: usize, max_block: usize) -> usize {
    if max_block <= 1 || dim == 0 {
        return 1;
    }
    let pow2_div = 1usize << dim.trailing_zeros();
    let cap = if max_block.is_power_of_two() {
        max_block
    } else {
        max_block.next_power_of_two() >> 1
    };
    pow2_div.min(cap).max(1)
}

/// In-place orthonormal block Walsh-Hadamard transform (`H = H^T, H^2 = I`) over `x`.
pub fn fwht_blocks_inplace(x: &mut [f32], max_block: usize) {
    let blk = hadamard_block_for_dim(x.len(), max_block);
    if blk <= 1 {
        return;
    }
    let inv_sqrt = (blk as f64).sqrt().recip() as f32;
    for seg in x.chunks_exact_mut(blk) {
        let mut h = 1usize;
        while h < blk {
            let step = h << 1;
            let mut i = 0usize;
            while i < blk {
                for j in 0..h {
                    let a = seg[i + j];
                    let b = seg[i + j + h];
                    seg[i + j] = a + b;
                    seg[i + j + h] = a - b;
                }
                i += step;
            }
            h = step;
        }
        for v in seg.iter_mut() {
            *v *= inv_sqrt;
        }
    }
}

pub(crate) fn fwht_vecs(xs: &[Vec<f32>], max_block: usize) -> Vec<Vec<f32>> {
    if max_block <= 1 {
        return xs.to_vec();
    }
    xs.par_iter()
        .map(|row| {
            let mut r = row.clone();
            fwht_blocks_inplace(&mut r, max_block);
            r
        })
        .collect()
}

pub(crate) fn rms_norm_f32(x: &[f32], gamma: &[f32], eps: f32) -> Vec<f32> {
    let d = gamma.len();
    let mean_sq: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / (d as f64);
    let inv = (mean_sq + f64::from(eps)).sqrt().recip() as f32;
    (0..d).map(|i| x[i] * inv * gamma[i]).collect()
}

pub(crate) fn rms_norm_heads_inplace(x: &mut [f32], gamma: &[f32], eps: f32) {
    let d = gamma.len();
    if d == 0 {
        return;
    }
    for head in x.chunks_exact_mut(d) {
        let mean_sq: f64 = head
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / (d as f64);
        let inv = (mean_sq + f64::from(eps)).sqrt().recip() as f32;
        for i in 0..d {
            head[i] = head[i] * inv * gamma[i];
        }
    }
}

fn llama3_inv_freq(rope_theta: f64, exponent: f64, scaling: &Llama3RopeScaling) -> f32 {
    // Match PyTorch's FP32 rounding of the power and its scalar-over-tensor divisions.
    let theta = f64::from(rope_theta as f32);
    let base_inv = (theta.p_powf(f64::from(exponent as f32)) as f32).recip();
    let wavelen = std::f32::consts::TAU * base_inv.recip();
    let low_wavelen = (scaling.original_max_position_embeddings / scaling.low_freq_factor) as f32;
    let high_wavelen = (scaling.original_max_position_embeddings / scaling.high_freq_factor) as f32;
    let factor = scaling.factor as f32;
    if wavelen < high_wavelen {
        base_inv
    } else if wavelen > low_wavelen {
        base_inv / factor
    } else {
        let smooth = (scaling.original_max_position_embeddings as f32 * wavelen.recip()
            - scaling.low_freq_factor as f32)
            / (scaling.high_freq_factor - scaling.low_freq_factor) as f32;
        (1.0 - smooth) * base_inv / factor + smooth * base_inv
    }
}

fn rope_inplace_partial(
    x: &mut [f32],
    head_dim: usize,
    rotary_dim: usize,
    pos: usize,
    rope_theta: f64,
    scaling: Option<&Llama3RopeScaling>,
) {
    let rdim = rotary_dim.min(head_dim) & !1;
    let half = rdim / 2;
    if half == 0 {
        return;
    }
    let mut cos = Vec::with_capacity(half);
    let mut sin = Vec::with_capacity(half);
    for i in 0..half {
        let exponent = (2 * i) as f64 / rdim as f64;
        let angle = if let Some(scaling) = scaling {
            f64::from(pos as f32 * llama3_inv_freq(rope_theta, exponent, scaling))
        } else {
            (pos as f64) * rope_theta.p_powf(-exponent)
        };
        cos.push(angle.p_cos() as f32);
        sin.push(angle.p_sin() as f32);
    }
    for head in x.chunks_exact_mut(head_dim) {
        for i in 0..half {
            let x1 = head[i];
            let x2 = head[i + half];
            head[i] = x1 * cos[i] - x2 * sin[i];
            head[i + half] = x2 * cos[i] + x1 * sin[i];
        }
    }
}

fn rope_inplace_zero_tail(
    x: &mut [f32],
    head_dim: usize,
    partial_rotary_factor: f64,
    pos: usize,
    rope_theta: f64,
) {
    let half = head_dim / 2;
    let rope_angles = (((partial_rotary_factor * head_dim as f64) as usize) / 2).min(half);
    if rope_angles == 0 {
        return;
    }
    let mut cos = Vec::with_capacity(rope_angles);
    let mut sin = Vec::with_capacity(rope_angles);
    for i in 0..rope_angles {
        let exponent = (2 * i) as f64 / head_dim as f64;
        let inv_freq =
            (f64::from(rope_theta as f32).p_powf(f64::from(exponent as f32)) as f32).recip();
        let angle = f64::from(pos as f32 * inv_freq);
        cos.push(angle.p_cos() as f32);
        sin.push(angle.p_sin() as f32);
    }
    for head in x.chunks_exact_mut(head_dim) {
        for i in 0..rope_angles {
            let x1 = head[i];
            let x2 = head[i + half];
            head[i] = x1 * cos[i] - x2 * sin[i];
            head[i + half] = x2 * cos[i] + x1 * sin[i];
        }
    }
}

fn rope_inplace_for_layer(x: &mut [f32], cfg: &LlamaConfig, layer: usize, pos: usize) {
    let (theta, prf, rdim) = cfg.layer_rope_params(layer);
    if cfg.zero_tail_rope() && prf < 1.0 {
        rope_inplace_zero_tail(x, cfg.head_dim, prf, pos, theta);
    } else {
        let scaling = if cfg.is_sliding_attn_layer(layer) {
            None
        } else {
            cfg.llama3_rope_scaling.as_ref()
        };
        rope_inplace_partial(x, cfg.head_dim, rdim, pos, theta, scaling);
    }
}

fn rope_inplace(
    x: &mut [f32],
    head_dim: usize,
    pos: usize,
    rope_theta: f64,
    scaling: Option<&Llama3RopeScaling>,
) {
    rope_inplace_partial(x, head_dim, head_dim, pos, rope_theta, scaling);
}

#[inline]
pub(crate) fn add_bias_inplace(x: &mut [f32], bias: Option<&[f32]>) {
    if let Some(b) = bias {
        for (xi, &bi) in x.iter_mut().zip(b.iter()) {
            *xi += bi;
        }
    }
}

#[inline]
fn adjust_zero_centered(mut w: Vec<f32>, zero_centered: bool) -> Vec<f32> {
    if zero_centered {
        for v in &mut w {
            *v += 1.0;
        }
    }
    w
}

/// Split interleaved `[num_heads, 2 * head_dim]` `q_proj` output into `(q[num_heads*head_dim], gate[num_heads*head_dim])`.
pub(crate) fn split_q_gate_f32(
    qg: &[f32],
    n_heads: usize,
    head_dim: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut q = Vec::with_capacity(n_heads * head_dim);
    let mut g = Vec::with_capacity(n_heads * head_dim);
    for h in 0..n_heads {
        let base = h * 2 * head_dim;
        q.extend_from_slice(&qg[base..base + head_dim]);
        g.extend_from_slice(&qg[base + head_dim..base + 2 * head_dim]);
    }
    (q, g)
}

#[inline]
pub(crate) fn apply_sigmoid_gate_inplace(x: &mut [f32], gate: &[f32]) {
    for (xi, &gi) in x.iter_mut().zip(gate.iter()) {
        let sig = 1.0 / (1.0 + (-gi).p_exp());
        *xi *= sig;
    }
}

#[inline]
fn apply_head_gate_inplace(
    attn: &mut [f32],
    xn: &[f32],
    gate_w: &[f32],
    n_heads: usize,
    head_dim: usize,
) {
    let h = xn.len();
    for head in 0..n_heads {
        let row = &gate_w[head * h..(head + 1) * h];
        let mut dot = 0.0f32;
        for i in 0..h {
            dot += row[i] * xn[i];
        }
        let g = 1.0 / (1.0 + (-dot).p_exp());
        for v in &mut attn[head * head_dim..(head + 1) * head_dim] {
            *v *= g;
        }
    }
}

/// Exact float32 causal gated ShortConv matching Hugging Face `Lfm2ShortConv` / `Lfm3ShortConv`.
fn short_conv_chunk_f32(
    bcx_rows: &[Vec<f32>],
    conv_w: &[f32],
    h: usize,
    conv_k: usize,
) -> Vec<Vec<f32>> {
    let seq_len = bcx_rows.len();
    let mut bx = vec![vec![0.0f32; h]; seq_len];
    for t in 0..seq_len {
        let row = &bcx_rows[t];
        for ch in 0..h {
            bx[t][ch] = row[ch] * row[2 * h + ch];
        }
    }
    (0..seq_len)
        .into_par_iter()
        .map(|t| {
            let c_row = &bcx_rows[t][h..2 * h];
            let mut out = vec![0.0f32; h];
            for ch in 0..h {
                let cw = &conv_w[ch * conv_k..(ch + 1) * conv_k];
                let mut acc = 0.0f32;
                for (j, &wj) in cw.iter().enumerate() {
                    let src_t = (t as isize) - ((conv_k - 1 - j) as isize);
                    if src_t >= 0 {
                        acc += bx[src_t as usize][ch] * wj;
                    }
                }
                out[ch] = c_row[ch] * acc;
            }
            out
        })
        .collect()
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
pub(crate) fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).p_exp())
}

/// Exact float32 causal Gated DeltaNet chunk evaluation matching Hugging Face `Qwen3_5GatedDeltaNet`.
///
/// Takes per-token `[T][conv_dim]` `raw_qkv`, `[T][val_dim]` `zs`, `[T][hv]` `a_vals` and `b_vals`,
/// plus `conv1d_w [conv_dim * conv_k]`, `a_log [hv]`, `dt_bias [hv]`, and one-centered `norm_w [dv]`.
/// Returns `[T][val_dim]` `core` outputs ready for `out_proj`.
#[allow(clippy::too_many_arguments)]
fn gdn_chunk_f32(
    raw_qkv: &[Vec<f32>],
    zs: &[Vec<f32>],
    a_vals: &[Vec<f32>],
    b_vals: &[Vec<f32>],
    conv1d_w: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    norm_w: &[f32],
    hk: usize,
    hv: usize,
    dk: usize,
    dv: usize,
    conv_k: usize,
    eps: f32,
) -> Vec<Vec<f32>> {
    let seq_len = raw_qkv.len();
    let key_dim = hk * dk;
    let val_dim = hv * dv;
    let conv_dim = 2 * key_dim + val_dim;
    let rep = (hv / hk.max(1)).max(1);
    let q_scale = (dk as f32).sqrt().recip();

    // 1. Causal depthwise conv1d (left-padded with conv_k - 1 zeros) + SiLU
    let mixed: Vec<Vec<f32>> = (0..seq_len)
        .into_par_iter()
        .map(|t| {
            let mut dst = vec![0.0f32; conv_dim];
            for c in 0..conv_dim {
                let cw = &conv1d_w[c * conv_k..(c + 1) * conv_k];
                let mut acc = 0.0f32;
                for (j, &w_j) in cw.iter().enumerate() {
                    let src_t = (t as isize) - ((conv_k - 1 - j) as isize);
                    if src_t >= 0 {
                        acc += raw_qkv[src_t as usize][c] * w_j;
                    }
                }
                dst[c] = silu_f32(acc);
            }
            dst
        })
        .collect();

    // 2. Recurrent Gated Delta Rule in float32 + one-centered gated RMSNorm (parallel over value heads)
    let per_head: Vec<Vec<Vec<f32>>> = (0..hv)
        .into_par_iter()
        .map(|h| {
            let kh = h / rep;
            let mut state = vec![0.0f32; dk * dv];
            let mut q_normed = vec![0.0f32; dk];
            let mut k_normed = vec![0.0f32; dk];
            let mut kv_mem = vec![0.0f32; dv];
            let mut y_head = vec![0.0f32; dv];
            let mut head_outs = Vec::with_capacity(seq_len);

            for t in 0..seq_len {
                let m = &mixed[t];
                let z_h = &zs[t][h * dv..(h + 1) * dv];
                let q_raw = &m[kh * dk..(kh + 1) * dk];
                let k_raw = &m[key_dim + kh * dk..key_dim + (kh + 1) * dk];
                let v_raw = &m[2 * key_dim + h * dv..2 * key_dim + (h + 1) * dv];

                // L2 norm with eps = 1e-6 (exact torch_recurrent_gated_delta_rule)
                let q_ss: f64 = q_raw.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                let q_inv = ((q_ss + 1e-6).sqrt().recip() as f32) * q_scale;
                for i in 0..dk {
                    q_normed[i] = q_raw[i] * q_inv;
                }
                let k_ss: f64 = k_raw.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                let k_inv = (k_ss + 1e-6).sqrt().recip() as f32;
                for i in 0..dk {
                    k_normed[i] = k_raw[i] * k_inv;
                }

                let beta = 1.0 / (1.0 + (-b_vals[t][h]).p_exp());
                let g = -a_log[h].p_exp() * softplus_f32(a_vals[t][h] + dt_bias[h]);
                let decay = g.p_exp();

                for s in &mut state {
                    *s *= decay;
                }
                kv_mem.fill(0.0);
                for i in 0..dk {
                    let ki = k_normed[i];
                    let row = &state[i * dv..(i + 1) * dv];
                    for j in 0..dv {
                        kv_mem[j] += row[j] * ki;
                    }
                }
                for i in 0..dk {
                    let ki = k_normed[i];
                    let row = &mut state[i * dv..(i + 1) * dv];
                    for j in 0..dv {
                        let delta_j = (v_raw[j] - kv_mem[j]) * beta;
                        row[j] += ki * delta_j;
                    }
                }
                y_head.fill(0.0);
                for i in 0..dk {
                    let qi = q_normed[i];
                    let row = &state[i * dv..(i + 1) * dv];
                    for j in 0..dv {
                        y_head[j] += row[j] * qi;
                    }
                }

                // One-centered RMSNorm(y_head, norm_w, eps) * SiLU(z_head)
                let y_ms: f64 = y_head
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum::<f64>()
                    / (dv as f64);
                let y_inv = (y_ms + f64::from(eps)).sqrt().recip() as f32;
                let mut dst_h = vec![0.0f32; dv];
                for j in 0..dv {
                    dst_h[j] = (y_head[j] * y_inv * norm_w[j]) * silu_f32(z_h[j]);
                }
                head_outs.push(dst_h);
            }
            head_outs
        })
        .collect();

    let mut out = vec![vec![0.0f32; val_dim]; seq_len];
    for (h, head_outs) in per_head.into_iter().enumerate() {
        for (t, dst_h) in head_outs.into_iter().enumerate() {
            out[t][h * dv..(h + 1) * dv].copy_from_slice(&dst_h);
        }
    }
    out
}

fn swiglu_f32(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up.iter())
        .map(|(&g, &u)| {
            let sig = 1.0 / (1.0 + (-g).p_exp());
            (g * sig) * u
        })
        .collect()
}

pub(crate) fn matvec_f32(x: &[f32], w: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    if rows >= 256 {
        out.par_iter_mut().enumerate().for_each(|(r, dst)| {
            let row = &w[r * cols..(r + 1) * cols];
            let mut acc = 0.0f64;
            for (&xi, &wi) in x.iter().zip(row.iter()) {
                acc += f64::from(xi) * f64::from(wi);
            }
            *dst = acc as f32;
        });
    } else {
        for (r, dst) in out.iter_mut().enumerate() {
            let row = &w[r * cols..(r + 1) * cols];
            let mut acc = 0.0f64;
            for (&xi, &wi) in x.iter().zip(row.iter()) {
                acc += f64::from(xi) * f64::from(wi);
            }
            *dst = acc as f32;
        }
    }
    out
}

/// Cache-friendly batched FP32 matmul reading each weight row once per <=128-token micro-batch.
pub(crate) fn matmul_batch_f32(
    xs: &[Vec<f32>],
    w: &[f32],
    rows: usize,
    cols: usize,
) -> Vec<Vec<f32>> {
    let n_tok = xs.len();
    if n_tok == 0 {
        return Vec::new();
    }
    if n_tok == 1 {
        return vec![matvec_f32(&xs[0], w, rows, cols)];
    }
    let mut out = Vec::with_capacity(n_tok);
    for chunk in xs.chunks(128) {
        let m = chunk.len();
        let mut x_flat = vec![0.0f32; m * cols];
        for (t, x) in chunk.iter().enumerate() {
            x_flat[t * cols..(t + 1) * cols].copy_from_slice(&x[..cols]);
        }
        let mut by_row = vec![0.0f32; rows * m];
        by_row
            .par_chunks_mut(m)
            .enumerate()
            .for_each(|(r, dst_row)| {
                let w_row = &w[r * cols..(r + 1) * cols];
                for t in 0..m {
                    let xr = &x_flat[t * cols..(t + 1) * cols];
                    let mut acc = 0.0f64;
                    for (&xi, &wi) in xr.iter().zip(w_row.iter()) {
                        acc += f64::from(xi) * f64::from(wi);
                    }
                    dst_row[t] = acc as f32;
                }
            });
        let base = out.len();
        out.resize_with(base + m, || vec![0.0f32; rows]);
        for r in 0..rows {
            let src = &by_row[r * m..(r + 1) * m];
            for t in 0..m {
                out[base + t][r] = src[t];
            }
        }
    }
    out
}

pub(crate) fn attention_step_f32(
    q: &[f32],
    k_cache: &[Vec<f32>],
    v_cache: &[Vec<f32>],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    attention_step_f32_scaled(
        q,
        k_cache,
        v_cache,
        n_heads,
        n_kv_heads,
        head_dim,
        1.0 / (head_dim as f64).sqrt(),
    )
}

#[allow(clippy::too_many_arguments)]
fn attention_step_f32_windowed(
    q: &[f32],
    k_cache: &[Vec<f32>],
    v_cache: &[Vec<f32>],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f64,
    sliding_window: Option<usize>,
) -> Vec<f32> {
    let start = sliding_window.map_or(0, |w| k_cache.len().saturating_sub(w));
    attention_step_f32_scaled(
        q,
        &k_cache[start..],
        &v_cache[start..],
        n_heads,
        n_kv_heads,
        head_dim,
        scale,
    )
}

fn attention_step_f32_scaled(
    q: &[f32],
    k_cache: &[Vec<f32>],
    v_cache: &[Vec<f32>],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f64,
) -> Vec<f32> {
    let seq_len = k_cache.len();
    let group = (n_heads / n_kv_heads.max(1)).max(1);
    let mut out = vec![0.0f32; n_heads * head_dim];

    for h in 0..n_heads {
        let kv_h = h / group;
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        let mut scores = Vec::with_capacity(seq_len);
        let mut max_s = f64::NEG_INFINITY;
        for ks in k_cache {
            let kh = &ks[kv_h * head_dim..(kv_h + 1) * head_dim];
            let dot: f64 = qh
                .iter()
                .zip(kh.iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let s = dot * scale;
            if s > max_s {
                max_s = s;
            }
            scores.push(s);
        }
        let mut exps = Vec::with_capacity(seq_len);
        let mut sum = 0.0f64;
        for s in scores {
            let e = (s - max_s).p_exp();
            sum += e;
            exps.push(e);
        }
        let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        let dst = &mut out[h * head_dim..(h + 1) * head_dim];
        for (t, vs) in v_cache.iter().enumerate() {
            let w = (exps[t] * inv) as f32;
            let vh = &vs[kv_h * head_dim..(kv_h + 1) * head_dim];
            for d in 0..head_dim {
                dst[d] += w * vh[d];
            }
        }
    }
    out
}

pub(crate) fn rms_vec(v: &[f32]) -> f32 {
    if v.is_empty() {
        return 1.0;
    }
    let ms: f64 = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() / (v.len() as f64);
    (ms.sqrt() as f32).max(1e-5)
}

pub(crate) fn matrix_row_rms(w: &[f32], rows: usize, cols: usize) -> f32 {
    if rows == 0 || cols == 0 {
        return 1.0;
    }
    let sum_sq: f64 = w.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    ((sum_sq / (rows as f64)).sqrt() as f32).max(1e-5)
}

pub(crate) fn f32_slice_to_le_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn f32_slice_to_bf16_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&f32_to_bf16(x).to_le_bytes());
    }
    out
}

pub(crate) fn decode_host_tensor_f32(raw: &[u8], dtype: Option<HostTensorDtype>) -> Vec<f32> {
    match dtype {
        Some(HostTensorDtype::Bf16) => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
            .collect(),
        Some(HostTensorDtype::Fp16) => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f16_to_f32(u16::from_le_bytes(*b)))
            .collect(),
        _ => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
    }
}

pub(crate) fn load_optional_pack_host_tensor(
    reader: &N40PackReader<'_>,
    name: &str,
) -> Result<Option<Vec<f32>>> {
    let Some(meta) = reader.manifest.entries.iter().find(|e| e.name == name) else {
        return Ok(None);
    };
    let raw = reader
        .read_entry(name)
        .map_err(|e| EmitError::Other(e.to_string()))?;
    Ok(Some(decode_host_tensor_f32(&raw, meta.dtype)))
}

pub(crate) fn load_pack_hadamard_max_block(reader: &N40PackReader<'_>) -> Result<usize> {
    let Some(values) = load_optional_pack_host_tensor(reader, "hadamard_max_block")? else {
        return Ok(0);
    };
    let [value] = values.as_slice() else {
        return Err(EmitError::Other(
            "hadamard_max_block must contain one value".into(),
        ));
    };
    const MAX_BLOCK: f32 = (1_u32 << 30) as f32;
    if !(0.0..=MAX_BLOCK).contains(value) {
        return Err(EmitError::Other(format!(
            "invalid hadamard_max_block {value}, expected a finite value in 0..={MAX_BLOCK}"
        )));
    }
    Ok(value.round() as usize)
}

pub(crate) fn embed_token_rows(
    embed: &[f32],
    vocab: usize,
    hidden_size: usize,
    token_ids: impl Iterator<Item = usize>,
) -> Result<Vec<Vec<f32>>> {
    if vocab == 0 || hidden_size == 0 {
        return Err(EmitError::Other(format!(
            "embed_tokens requires positive vocab_size and hidden_size, got {vocab} and {hidden_size}"
        )));
    }
    let expected_len = vocab.checked_mul(hidden_size).ok_or_else(|| {
        EmitError::Other(format!(
            "embed_tokens size overflows for vocab_size {vocab} and hidden_size {hidden_size}"
        ))
    })?;
    if embed.len() != expected_len {
        return Err(EmitError::Other(format!(
            "embed_tokens has {} values, expected {expected_len}",
            embed.len()
        )));
    }
    token_ids
        .map(|tid| {
            if tid >= vocab {
                return Err(EmitError::Other(format!(
                    "token id {tid} out of range for vocab_size {vocab}"
                )));
            }
            let start = tid * hidden_size;
            Ok(embed[start..start + hidden_size].to_vec())
        })
        .collect()
}

/// Per-token logits and per-projection `(in_scale, out_scale)` calibration bounds.
pub type LlamaCalibResult = (Vec<Vec<f32>>, BTreeMap<String, (f32, f32)>);

/// Full per-layer SmoothQuant migration vectors, per-output-channel `0xFF44` output scales,
/// and optional calibration activation matrices for chunked Hessian GPTQ.
#[derive(Debug, Clone, Default)]
pub struct LlamaCalibData {
    /// Per-input-group SmoothQuant migration scales (`layer_{l:02}_qkv`, `layer_{l:02}_o`,
    /// `layer_{l:02}_gu`, `layer_{l:02}_down`, `lm_head`).
    pub smooth_scales: BTreeMap<String, Vec<f32>>,
    /// Per-output-channel hardware `0xFF44` output scales (`layer_{l:02}_q_proj`, ..., `lm_head`).
    pub out_scales: BTreeMap<String, Vec<f32>>,
    /// Optional per-input-group calibration activation rows `[n_tokens][ic]` (populated when
    /// `collect_inputs == true` for activation-aware chunked Hessian GPTQ).
    pub calib_inputs: BTreeMap<String, Vec<Vec<f32>>>,
    /// Per-input-group sums of squared inputs (the statistics of an importance matrix), keyed
    /// like `calib_inputs` and always collected.
    pub input_stats: BTreeMap<String, CalibInputStats>,
}

/// Sums over calibration tokens of the squared input of every column of one input group.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CalibInputStats {
    /// Token rows summed (each loop of a looped model counts again).
    pub rows: u64,
    /// `sum_t x_{t,j}^2` of the unrotated input, the basis of llama.cpp's imatrix.
    pub sum_sq: Vec<f64>,
    /// `sum_t (H x_t)_j^2` of the block Walsh-Hadamard rotated input (empty without rotation).
    pub sum_sq_rot: Vec<f64>,
}

impl CalibInputStats {
    /// Mean square input per column in the basis the quantizer sees (rotated when the compile
    /// rotates), before the SmoothQuant fold.
    pub fn quantizer_mean_sq(&self) -> Option<Vec<f64>> {
        let sums = if self.sum_sq_rot.is_empty() {
            &self.sum_sq
        } else {
            &self.sum_sq_rot
        };
        if self.rows == 0 || sums.is_empty() {
            return None;
        }
        let inv = 1.0 / self.rows as f64;
        Some(sums.iter().map(|&v| v * inv).collect())
    }

    /// Mean square input per column in the unrotated basis (llama.cpp's imatrix basis).
    pub fn mean_sq(&self) -> Option<Vec<f64>> {
        if self.rows == 0 || self.sum_sq.is_empty() {
            return None;
        }
        let inv = 1.0 / self.rows as f64;
        Some(self.sum_sq.iter().map(|&v| v * inv).collect())
    }
}

/// Add the squared inputs of `rows` to the statistics of `key` (`rotated` = the block
/// Walsh-Hadamard rotated rows, which add to `sum_sq_rot` and not to the row count).
fn add_input_stats(
    stats: &mut BTreeMap<String, CalibInputStats>,
    key: String,
    rows: &[Vec<f32>],
    rotated: bool,
) {
    let Some(width) = rows.first().map(Vec::len) else {
        return;
    };
    let entry = stats.entry(key).or_default();
    if !rotated {
        entry.rows += rows.len() as u64;
    }
    let acc = if rotated {
        &mut entry.sum_sq_rot
    } else {
        &mut entry.sum_sq
    };
    if acc.is_empty() {
        acc.resize(width, 0.0);
    }
    if acc.len() != width {
        return;
    }
    acc.par_chunks_mut(256).enumerate().for_each(|(ci, dst)| {
        let cols = ci * 256..ci * 256 + dst.len();
        for row in rows {
            for (d, &x) in dst.iter_mut().zip(&row[cols.clone()]) {
                let v = f64::from(x);
                *d += v * v;
            }
        }
    });
}

pub(crate) fn compute_smooth_group(
    xs: &[Vec<f32>],
    ws_list: &[(&[f32], usize, usize)],
    alpha: f32,
) -> Vec<f32> {
    let ic = xs.first().map_or(0, Vec::len);
    if ic == 0 || alpha <= 0.0 {
        return vec![1.0f32; ic];
    }
    let mut xmax = vec![1e-5f32; ic];
    for x in xs {
        for (dst, &xv) in xmax.iter_mut().zip(x.iter()) {
            *dst = dst.max(xv.abs());
        }
    }
    let mut wmax = vec![1e-5f32; ic];
    for &(w, oc, k) in ws_list {
        for r in 0..oc {
            let row = &w[r * k..(r + 1) * k];
            for (dst, &wv) in wmax.iter_mut().zip(row.iter()) {
                *dst = dst.max(wv.abs());
            }
        }
    }
    (0..ic)
        .map(|c| (xmax[c].p_powf(alpha) / wmax[c].p_powf(1.0 - alpha)).clamp(1e-3, 1e3))
        .collect()
}

/// Output range of 16-bit-output projections relative to the calibrated range: 1, 2 or 4. Each
/// factor of 2 widens the output step by one bit; a post-MAC tile that cannot take the higher
/// shift keeps it in its multipliers instead (see the compiler docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum O16Headroom {
    /// The calibrated range (no change).
    #[default]
    X1,
    /// Twice the calibrated range.
    X2,
    /// Four times the calibrated range.
    X4,
}

impl O16Headroom {
    /// `log2` of the factor (`0`, `1` or `2`).
    pub const fn log2(self) -> u8 {
        match self {
            Self::X1 => 0,
            Self::X2 => 1,
            Self::X4 => 2,
        }
    }

    /// The factor (`1.0`, `2.0` or `4.0`).
    pub const fn factor(self) -> f32 {
        match self {
            Self::X1 => 1.0,
            Self::X2 => 2.0,
            Self::X4 => 4.0,
        }
    }
}

impl std::str::FromStr for O16Headroom {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s.trim() {
            "1" => Ok(Self::X1),
            "2" => Ok(Self::X2),
            "4" => Ok(Self::X4),
            other => Err(format!(
                "O16 output headroom must be 1, 2 or 4 (got {other:?})"
            )),
        }
    }
}

impl std::fmt::Display for O16Headroom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", 1u8 << self.log2())
    }
}

/// Step of a 16-bit output for a calibrated 8-bit output scale `int8_scale`, widened by
/// `headroom`. The floor applies before the headroom, so every step scales by exactly the
/// factor.
pub(crate) fn o16_out_step(int8_scale: f32, headroom: O16Headroom) -> f32 {
    (int8_scale * (127.0f32 / 32_639.0f32)).max(1e-9) * headroom.factor()
}

/// Weight-RMS O16 output step used without calibration, widened by `headroom` after its floor.
pub(crate) fn o16_fallback_step(w_row_rms: f32, headroom: O16Headroom) -> f32 {
    (w_row_rms * 3.0 / 32_639.0).max(1e-8) * headroom.factor()
}

pub(crate) fn compute_per_channel_out_scales(
    xs: &[Vec<f32>],
    ys: &[Vec<f32>],
    smooth: &[f32],
    oc: usize,
) -> Vec<f32> {
    let mut gmax = vec![1e-6f32; oc];
    for (x, y) in xs.iter().zip(ys.iter()) {
        let sm_peak = x
            .iter()
            .zip(smooth.iter())
            .fold(1e-7f32, |m, (&xv, &sv)| m.max((xv / sv).abs()));
        for (dst, &yv) in gmax.iter_mut().zip(y.iter()) {
            *dst = dst.max(yv.abs() / sm_peak);
        }
    }
    // Keep all 64 channels in each OC tile within the hardware 0xFF44 4-bit shift nibble range
    // (<= 256x within any tile) with 1.85x headroom so unseen tokens never clip active neurons at +-127.
    let mut out_scales = vec![0.0f32; oc];
    for blk in 0..oc.div_ceil(64) {
        let s0 = blk * 64;
        let s1 = (s0 + 64).min(oc);
        let tmax = gmax[s0..s1].iter().copied().fold(1e-6f32, f32::max);
        let floor = tmax / 256.0;
        for o in s0..s1 {
            out_scales[o] = (gmax[o].max(floor) * 1.85 / 127.0).max(1e-7);
        }
    }
    out_scales
}

fn merge_out_scales(map: &mut BTreeMap<String, Vec<f32>>, key: String, vals: Vec<f32>) {
    match map.get_mut(&key) {
        Some(prev) if prev.len() == vals.len() => {
            for (a, b) in prev.iter_mut().zip(vals) {
                *a = a.max(b);
            }
        }
        _ => {
            map.insert(key, vals);
        }
    }
}

fn scale_rows_inplace(rows: &mut [Vec<f32>], factor: f32) {
    if factor != 1.0 {
        for row in rows {
            for x in row {
                *x *= factor;
            }
        }
    }
}

fn add_post_norm_residual_rows(
    dst: &mut [Vec<f32>],
    src: &[Vec<f32>],
    post_norm: Option<&[f32]>,
    eps: f32,
    mult: f32,
) {
    if let Some(norm_w) = post_norm {
        let normed: Vec<Vec<f32>> = src
            .iter()
            .map(|row| rms_norm_f32(row, norm_w, eps))
            .collect();
        add_residual_rows(dst, &normed, mult);
    } else {
        add_residual_rows(dst, src, mult);
    }
}

fn add_residual_rows(dst: &mut [Vec<f32>], src: &[Vec<f32>], mult: f32) {
    for (hv, dv) in dst.iter_mut().zip(src.iter()) {
        if mult == 1.0 {
            for (a, &b) in hv.iter_mut().zip(dv.iter()) {
                *a += b;
            }
        } else {
            for (a, &b) in hv.iter_mut().zip(dv.iter()) {
                *a += b * mult;
            }
        }
    }
}

/// Partition `oc` output channels into `shards` 64-aligned `(start, len)` ranges.
pub(crate) fn partition_oc_shards(oc: usize, shards: usize) -> Vec<(usize, usize)> {
    let n_shards = shards.max(1);
    let tiles = oc.div_ceil(64);
    if n_shards <= 1 || tiles < n_shards {
        return vec![(0, oc)];
    }
    let mut out = Vec::with_capacity(n_shards);
    let base_tiles = tiles / n_shards;
    let rem_tiles = tiles % n_shards;
    let mut start = 0usize;
    for s in 0..n_shards {
        let take_tiles = base_tiles + usize::from(s < rem_tiles);
        let len = (take_tiles * 64).min(oc.saturating_sub(start));
        if len > 0 {
            out.push((start, len));
            start += len;
        }
    }
    out
}

/// Run an exact batched FP32 forward pass over independent causal chunks `chunks` to calibrate
/// per-input-group SmoothQuant migration scales (`smooth_alpha`), per-output-channel hardware
/// `0xFF44` `out_scales`, and optionally capture calibration activation rows (optionally rotated
/// by orthonormal block Walsh-Hadamard `hadamard_max_block`) for Hessian GPTQ.
#[allow(clippy::too_many_arguments)]
pub fn calibrate_llama_smooth_fp32_chunks_rot(
    src: &dyn LlamaWeightSource,
    chunks: &[&[usize]],
    max_layers: Option<usize>,
    smooth_alpha: f32,
    lm_head_bits: u8,
    collect_inputs: bool,
    hadamard_max_block: usize,
) -> Result<(Vec<Vec<f32>>, LlamaCalibData)> {
    if chunks.iter().all(|ch| ch.is_empty()) {
        return Err(EmitError::Other("empty calibration chunks".into()));
    }
    let cfg = src.config();
    let n_layers = max_layers
        .unwrap_or(cfg.num_hidden_layers)
        .min(cfg.num_hidden_layers);
    let (_, embed) = src.read_tensor_f32(&cfg.tkey("embed_tokens.weight"))?;

    let chunk_lens: Vec<usize> = chunks.iter().map(|ch| ch.len()).collect();
    let mut h_states = embed_token_rows(
        &embed,
        cfg.vocab_size,
        cfg.hidden_size,
        chunks.iter().flat_map(|ch| ch.iter().copied()),
    )?;
    scale_rows_inplace(&mut h_states, cfg.embedding_multiplier);
    drop(embed);
    let total_tok = h_states.len();

    let mut calib = LlamaCalibData::default();
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let q_proj_dim = cfg.q_proj_out_dim();
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let verbose = cfg.hidden_size >= 1024;
    let final_norm = adjust_zero_centered(
        src.read_tensor_f32(&cfg.final_norm_key(src))?.1,
        cfg.zero_centered_norm,
    );
    let num_loops = cfg.num_loops.max(1);

    for loop_idx in 0..num_loops {
        for l in 0..n_layers {
            let is_short_conv = cfg.is_short_conv_layer(l);
            let is_gdn = cfg.is_linear_attn_layer(l);
            if verbose {
                eprintln!(
                    "  [calib-smooth] loop {loop_idx}/{num_loops} layer {l:02}/{n_layers:02} ({}, {total_tok} tokens in {} chunks, alpha={smooth_alpha:.2})...",
                    if is_short_conv {
                        "conv"
                    } else if is_gdn {
                        "gdn"
                    } else if cfg.is_sliding_attn_layer(l) {
                        "swa"
                    } else {
                        "attn"
                    },
                    chunks.len()
                );
            }
            let in_ln = adjust_zero_centered(
                src.read_tensor_f32(&cfg.in_ln_key(src, l))?.1,
                cfg.zero_centered_norm,
            );
            let post_op_norm = src
                .read_optional_tensor_f32(
                    &cfg.tkey(&format!("layers.{l}.post_operator_norm.weight")),
                )?
                .map(|(_, v)| adjust_zero_centered(v, cfg.zero_centered_norm));
            let post_ln = adjust_zero_centered(
                src.read_tensor_f32(&cfg.post_ln_key(src, l))?.1,
                cfg.zero_centered_norm,
            );
            let post_ffn_norm = src
                .read_optional_tensor_f32(&cfg.tkey(&format!("layers.{l}.post_ffn_norm.weight")))?
                .map(|(_, v)| adjust_zero_centered(v, cfg.zero_centered_norm));
            let (_, gw) = src.read_tensor_f32(&cfg.mlp_gate_key(src, l))?;
            let (_, uw) = src.read_tensor_f32(&cfg.mlp_up_key(src, l))?;
            let (_, dw) = src.read_tensor_f32(&cfg.mlp_down_key(src, l))?;

            let xns: Vec<Vec<f32>> = h_states
                .iter()
                .map(|hv| rms_norm_f32(hv, &in_ln, cfg.rms_norm_eps))
                .collect();
            add_input_stats(
                &mut calib.input_stats,
                format!("layer_{l:02}_qkv"),
                &xns,
                false,
            );

            let (xns_cal, attns_cal, s_qkv, s_o) = if is_short_conv {
                let conv_k = cfg.conv_l_cache.max(1);
                let (_, in_w) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.conv.in_proj.weight")))?;
                let (_, conv_w) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.conv.conv.weight")))?;
                let (_, out_w) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.conv.out_proj.weight")))?;

                let bcx = matmul_batch_f32(&xns, &in_w, 3 * cfg.hidden_size, cfg.hidden_size);
                let mut attns = Vec::with_capacity(total_tok);
                let mut cursor = 0usize;
                for &clen in &chunk_lens {
                    let c_out = short_conv_chunk_f32(
                        &bcx[cursor..cursor + clen],
                        &conv_w,
                        cfg.hidden_size,
                        conv_k,
                    );
                    attns.extend(c_out);
                    cursor += clen;
                }
                add_input_stats(
                    &mut calib.input_stats,
                    format!("layer_{l:02}_o"),
                    &attns,
                    false,
                );
                let os = matmul_batch_f32(&attns, &out_w, cfg.hidden_size, cfg.hidden_size);
                add_post_norm_residual_rows(
                    &mut h_states,
                    &os,
                    post_op_norm.as_deref(),
                    cfg.rms_norm_eps,
                    cfg.residual_multiplier,
                );
                let xns_cal = if hadamard_max_block > 1 {
                    fwht_vecs(&xns, hadamard_max_block)
                } else {
                    xns
                };
                let attns_cal = if hadamard_max_block > 1 {
                    fwht_vecs(&attns, hadamard_max_block)
                } else {
                    attns
                };
                let s_qkv = calib
                    .smooth_scales
                    .get(&format!("layer_{l:02}_qkv"))
                    .cloned()
                    .unwrap_or_else(|| {
                        compute_smooth_group(
                            &xns_cal,
                            &[(&in_w, 3 * cfg.hidden_size, cfg.hidden_size)],
                            smooth_alpha,
                        )
                    });
                let s_o = calib
                    .smooth_scales
                    .get(&format!("layer_{l:02}_o"))
                    .cloned()
                    .unwrap_or_else(|| {
                        compute_smooth_group(
                            &attns_cal,
                            &[(&out_w, cfg.hidden_size, cfg.hidden_size)],
                            smooth_alpha,
                        )
                    });
                merge_out_scales(
                    &mut calib.out_scales,
                    format!("layer_{l:02}_conv_in_proj"),
                    compute_per_channel_out_scales(&xns_cal, &bcx, &s_qkv, 3 * cfg.hidden_size),
                );
                merge_out_scales(
                    &mut calib.out_scales,
                    format!("layer_{l:02}_conv_out_proj"),
                    compute_per_channel_out_scales(&attns_cal, &os, &s_o, cfg.hidden_size),
                );
                (xns_cal, attns_cal, s_qkv, s_o)
            } else if is_gdn {
                let conv_dim = cfg.gdn_qkv_dim();
                let val_dim = cfg.gdn_val_dim();
                let hv = cfg.linear_num_value_heads;
                let (_, qkv_w) = src.read_tensor_f32(
                    &cfg.tkey(&format!("layers.{l}.linear_attn.in_proj_qkv.weight")),
                )?;
                let (_, z_w) = src.read_tensor_f32(
                    &cfg.tkey(&format!("layers.{l}.linear_attn.in_proj_z.weight")),
                )?;
                let (_, a_w) = src.read_tensor_f32(
                    &cfg.tkey(&format!("layers.{l}.linear_attn.in_proj_a.weight")),
                )?;
                let (_, b_w) = src.read_tensor_f32(
                    &cfg.tkey(&format!("layers.{l}.linear_attn.in_proj_b.weight")),
                )?;
                let (_, conv_w) = src
                    .read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.conv1d.weight")))?;
                let (_, a_log) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.A_log")))?;
                let (_, dt_bias) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.dt_bias")))?;
                let (_, gdn_norm) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.norm.weight")))?;
                let (_, out_w) = src.read_tensor_f32(
                    &cfg.tkey(&format!("layers.{l}.linear_attn.out_proj.weight")),
                )?;

                let qkv_raw = matmul_batch_f32(&xns, &qkv_w, conv_dim, cfg.hidden_size);
                let zs = matmul_batch_f32(&xns, &z_w, val_dim, cfg.hidden_size);
                let as_ = matmul_batch_f32(&xns, &a_w, hv, cfg.hidden_size);
                let bs_ = matmul_batch_f32(&xns, &b_w, hv, cfg.hidden_size);

                let mut attns = Vec::with_capacity(total_tok);
                let mut cursor = 0usize;
                for &clen in &chunk_lens {
                    let c_out = gdn_chunk_f32(
                        &qkv_raw[cursor..cursor + clen],
                        &zs[cursor..cursor + clen],
                        &as_[cursor..cursor + clen],
                        &bs_[cursor..cursor + clen],
                        &conv_w,
                        &a_log,
                        &dt_bias,
                        &gdn_norm,
                        cfg.linear_num_key_heads,
                        hv,
                        cfg.linear_key_head_dim,
                        cfg.linear_value_head_dim,
                        cfg.linear_conv_kernel_dim,
                        cfg.rms_norm_eps,
                    );
                    attns.extend(c_out);
                    cursor += clen;
                }
                add_input_stats(
                    &mut calib.input_stats,
                    format!("layer_{l:02}_o"),
                    &attns,
                    false,
                );
                let os = matmul_batch_f32(&attns, &out_w, cfg.hidden_size, val_dim);
                add_residual_rows(&mut h_states, &os, cfg.residual_multiplier);
                let xns_cal = if hadamard_max_block > 1 {
                    fwht_vecs(&xns, hadamard_max_block)
                } else {
                    xns
                };
                let attns_cal = if hadamard_max_block > 1 {
                    fwht_vecs(&attns, hadamard_max_block)
                } else {
                    attns
                };
                let s_qkv = calib
                    .smooth_scales
                    .get(&format!("layer_{l:02}_qkv"))
                    .cloned()
                    .unwrap_or_else(|| {
                        compute_smooth_group(
                            &xns_cal,
                            &[
                                (&qkv_w, conv_dim, cfg.hidden_size),
                                (&z_w, val_dim, cfg.hidden_size),
                            ],
                            smooth_alpha,
                        )
                    });
                let s_o = calib
                    .smooth_scales
                    .get(&format!("layer_{l:02}_o"))
                    .cloned()
                    .unwrap_or_else(|| {
                        compute_smooth_group(
                            &attns_cal,
                            &[(&out_w, cfg.hidden_size, val_dim)],
                            smooth_alpha,
                        )
                    });
                merge_out_scales(
                    &mut calib.out_scales,
                    format!("layer_{l:02}_gdn_qkv_proj"),
                    compute_per_channel_out_scales(&xns_cal, &qkv_raw, &s_qkv, conv_dim),
                );
                merge_out_scales(
                    &mut calib.out_scales,
                    format!("layer_{l:02}_gdn_z_proj"),
                    compute_per_channel_out_scales(&xns_cal, &zs, &s_qkv, val_dim),
                );
                merge_out_scales(
                    &mut calib.out_scales,
                    format!("layer_{l:02}_gdn_out_proj"),
                    compute_per_channel_out_scales(&attns_cal, &os, &s_o, cfg.hidden_size),
                );
                (xns_cal, attns_cal, s_qkv, s_o)
            } else {
                let (_, qw) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.self_attn.q_proj.weight")))?;
                let (_, kw) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.self_attn.k_proj.weight")))?;
                let (_, vw) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.self_attn.v_proj.weight")))?;
                let q_bias = src
                    .read_optional_tensor_f32(
                        &cfg.tkey(&format!("layers.{l}.self_attn.q_proj.bias")),
                    )?
                    .map(|(_, v)| v);
                let k_bias = src
                    .read_optional_tensor_f32(
                        &cfg.tkey(&format!("layers.{l}.self_attn.k_proj.bias")),
                    )?
                    .map(|(_, v)| v);
                let v_bias = src
                    .read_optional_tensor_f32(
                        &cfg.tkey(&format!("layers.{l}.self_attn.v_proj.bias")),
                    )?
                    .map(|(_, v)| v);
                let q_norm = src
                    .read_optional_tensor_f32(&cfg.q_norm_key(src, l))?
                    .map(|(_, v)| adjust_zero_centered(v, cfg.zero_centered_norm));
                let k_norm = src
                    .read_optional_tensor_f32(&cfg.k_norm_key(src, l))?
                    .map(|(_, v)| adjust_zero_centered(v, cfg.zero_centered_norm));
                let head_gate = src
                    .read_optional_tensor_f32(
                        &cfg.tkey(&format!("layers.{l}.self_attn.gate_proj.weight")),
                    )?
                    .map(|(_, v)| v);
                let (_, ow) = src.read_tensor_f32(&cfg.o_proj_key(src, l))?;
                let sw = cfg.sliding_window_for_layer(l);

                let qs = matmul_batch_f32(&xns, &qw, q_proj_dim, cfg.hidden_size);
                let ks = matmul_batch_f32(&xns, &kw, kv_dim, cfg.hidden_size);
                let vs = matmul_batch_f32(&xns, &vw, kv_dim, cfg.hidden_size);

                let mut attns = Vec::with_capacity(total_tok);
                let mut cursor = 0usize;
                for &clen in &chunk_lens {
                    let mut k_cache: Vec<Vec<f32>> = Vec::with_capacity(clen);
                    let mut v_cache: Vec<Vec<f32>> = Vec::with_capacity(clen);
                    for pos in 0..clen {
                        let idx = cursor + pos;
                        let mut q_raw = qs[idx].clone();
                        let mut k = ks[idx].clone();
                        let mut v = vs[idx].clone();
                        add_bias_inplace(&mut q_raw, q_bias.as_deref());
                        add_bias_inplace(&mut k, k_bias.as_deref());
                        add_bias_inplace(&mut v, v_bias.as_deref());
                        let (mut q, gate_opt) = if cfg.attn_output_gate {
                            let (qq, gg) =
                                split_q_gate_f32(&q_raw, cfg.num_attention_heads, cfg.head_dim);
                            (qq, Some(gg))
                        } else {
                            (q_raw, None)
                        };
                        if let Some(ref qn) = q_norm {
                            rms_norm_heads_inplace(&mut q, qn, cfg.rms_norm_eps);
                        }
                        if let Some(ref kn) = k_norm {
                            rms_norm_heads_inplace(&mut k, kn, cfg.rms_norm_eps);
                        }
                        rope_inplace_for_layer(&mut q, cfg, l, pos);
                        rope_inplace_for_layer(&mut k, cfg, l, pos);
                        k_cache.push(k);
                        v_cache.push(v);
                        let mut attn = attention_step_f32_windowed(
                            &q,
                            &k_cache,
                            &v_cache,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            cfg.attn_scale(),
                            sw,
                        );
                        if let Some(ref gate) = gate_opt {
                            apply_sigmoid_gate_inplace(&mut attn, gate);
                        }
                        if let Some(ref hg) = head_gate {
                            apply_head_gate_inplace(
                                &mut attn,
                                &xns[idx],
                                hg,
                                cfg.num_attention_heads,
                                cfg.head_dim,
                            );
                        }
                        attns.push(attn);
                    }
                    cursor += clen;
                }

                add_input_stats(
                    &mut calib.input_stats,
                    format!("layer_{l:02}_o"),
                    &attns,
                    false,
                );
                let os = matmul_batch_f32(&attns, &ow, cfg.hidden_size, q_dim);
                add_post_norm_residual_rows(
                    &mut h_states,
                    &os,
                    post_op_norm.as_deref(),
                    cfg.rms_norm_eps,
                    cfg.residual_multiplier,
                );
                let xns_cal = if hadamard_max_block > 1 {
                    fwht_vecs(&xns, hadamard_max_block)
                } else {
                    xns
                };
                let attns_cal = if hadamard_max_block > 1 {
                    fwht_vecs(&attns, hadamard_max_block)
                } else {
                    attns
                };
                let s_qkv = calib
                    .smooth_scales
                    .get(&format!("layer_{l:02}_qkv"))
                    .cloned()
                    .unwrap_or_else(|| {
                        compute_smooth_group(
                            &xns_cal,
                            &[
                                (&qw, q_proj_dim, cfg.hidden_size),
                                (&kw, kv_dim, cfg.hidden_size),
                                (&vw, kv_dim, cfg.hidden_size),
                            ],
                            smooth_alpha,
                        )
                    });
                let s_o = calib
                    .smooth_scales
                    .get(&format!("layer_{l:02}_o"))
                    .cloned()
                    .unwrap_or_else(|| {
                        compute_smooth_group(
                            &attns_cal,
                            &[(&ow, cfg.hidden_size, q_dim)],
                            smooth_alpha,
                        )
                    });
                merge_out_scales(
                    &mut calib.out_scales,
                    format!("layer_{l:02}_q_proj"),
                    compute_per_channel_out_scales(&xns_cal, &qs, &s_qkv, q_proj_dim),
                );
                merge_out_scales(
                    &mut calib.out_scales,
                    format!("layer_{l:02}_k_proj"),
                    compute_per_channel_out_scales(&xns_cal, &ks, &s_qkv, kv_dim),
                );
                merge_out_scales(
                    &mut calib.out_scales,
                    format!("layer_{l:02}_v_proj"),
                    compute_per_channel_out_scales(&xns_cal, &vs, &s_qkv, kv_dim),
                );
                merge_out_scales(
                    &mut calib.out_scales,
                    format!("layer_{l:02}_o_proj"),
                    compute_per_channel_out_scales(&attns_cal, &os, &s_o, cfg.hidden_size),
                );
                (xns_cal, attns_cal, s_qkv, s_o)
            };

            let xn2s: Vec<Vec<f32>> = h_states
                .iter()
                .map(|hv| rms_norm_f32(hv, &post_ln, cfg.rms_norm_eps))
                .collect();
            let gs = matmul_batch_f32(&xn2s, &gw, cfg.intermediate_size, cfg.hidden_size);
            let us = matmul_batch_f32(&xn2s, &uw, cfg.intermediate_size, cfg.hidden_size);
            let sws: Vec<Vec<f32>> = gs
                .iter()
                .zip(us.iter())
                .map(|(g, u)| swiglu_f32(g, u))
                .collect();
            let ds = matmul_batch_f32(&sws, &dw, cfg.hidden_size, cfg.intermediate_size);
            add_post_norm_residual_rows(
                &mut h_states,
                &ds,
                post_ffn_norm.as_deref(),
                cfg.rms_norm_eps,
                cfg.residual_multiplier,
            );
            add_input_stats(
                &mut calib.input_stats,
                format!("layer_{l:02}_gu"),
                &xn2s,
                false,
            );
            add_input_stats(
                &mut calib.input_stats,
                format!("layer_{l:02}_down"),
                &sws,
                false,
            );

            let xn2s_cal = if hadamard_max_block > 1 {
                fwht_vecs(&xn2s, hadamard_max_block)
            } else {
                xn2s
            };
            let sws_cal = if hadamard_max_block > 1 {
                fwht_vecs(&sws, hadamard_max_block)
            } else {
                sws
            };

            let s_gu = calib
                .smooth_scales
                .get(&format!("layer_{l:02}_gu"))
                .cloned()
                .unwrap_or_else(|| {
                    compute_smooth_group(
                        &xn2s_cal,
                        &[
                            (&gw, cfg.intermediate_size, cfg.hidden_size),
                            (&uw, cfg.intermediate_size, cfg.hidden_size),
                        ],
                        smooth_alpha,
                    )
                });
            let s_d = calib
                .smooth_scales
                .get(&format!("layer_{l:02}_down"))
                .cloned()
                .unwrap_or_else(|| {
                    compute_smooth_group(
                        &sws_cal,
                        &[(&dw, cfg.hidden_size, cfg.intermediate_size)],
                        smooth_alpha,
                    )
                });

            merge_out_scales(
                &mut calib.out_scales,
                format!("layer_{l:02}_gate_proj"),
                compute_per_channel_out_scales(&xn2s_cal, &gs, &s_gu, cfg.intermediate_size),
            );
            merge_out_scales(
                &mut calib.out_scales,
                format!("layer_{l:02}_up_proj"),
                compute_per_channel_out_scales(&xn2s_cal, &us, &s_gu, cfg.intermediate_size),
            );
            merge_out_scales(
                &mut calib.out_scales,
                format!("layer_{l:02}_down_proj"),
                compute_per_channel_out_scales(&sws_cal, &ds, &s_d, cfg.hidden_size),
            );

            calib
                .smooth_scales
                .entry(format!("layer_{l:02}_qkv"))
                .or_insert(s_qkv);
            calib
                .smooth_scales
                .entry(format!("layer_{l:02}_o"))
                .or_insert(s_o);
            calib
                .smooth_scales
                .entry(format!("layer_{l:02}_gu"))
                .or_insert(s_gu);
            calib
                .smooth_scales
                .entry(format!("layer_{l:02}_down"))
                .or_insert(s_d);
            if hadamard_max_block > 1 {
                for (group, rows) in [
                    ("qkv", &xns_cal),
                    ("o", &attns_cal),
                    ("gu", &xn2s_cal),
                    ("down", &sws_cal),
                ] {
                    add_input_stats(
                        &mut calib.input_stats,
                        format!("layer_{l:02}_{group}"),
                        rows,
                        true,
                    );
                }
            }
            if collect_inputs {
                calib
                    .calib_inputs
                    .entry(format!("layer_{l:02}_qkv"))
                    .or_default()
                    .extend(xns_cal);
                calib
                    .calib_inputs
                    .entry(format!("layer_{l:02}_o"))
                    .or_default()
                    .extend(attns_cal);
                calib
                    .calib_inputs
                    .entry(format!("layer_{l:02}_gu"))
                    .or_default()
                    .extend(xn2s_cal);
                calib
                    .calib_inputs
                    .entry(format!("layer_{l:02}_down"))
                    .or_default()
                    .extend(sws_cal);
            }
        }
        if loop_idx + 1 < num_loops && !cfg.skip_loop_final_norm {
            for hv in &mut h_states {
                *hv = rms_norm_f32(hv, &final_norm, cfg.rms_norm_eps);
            }
        }
    }

    let (_, lm_head_w) = if cfg.tie_word_embeddings {
        src.read_tensor_f32(&cfg.tkey("embed_tokens.weight"))?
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
    add_input_stats(
        &mut calib.input_stats,
        "lm_head".to_string(),
        &lm_xns,
        false,
    );
    if hadamard_max_block > 1 {
        add_input_stats(
            &mut calib.input_stats,
            "lm_head".to_string(),
            &lm_xns_cal,
            true,
        );
    }
    let lm_alpha = if smooth_alpha <= 0.0 {
        0.0
    } else if lm_head_bits >= 8 {
        0.85
    } else {
        smooth_alpha
    };
    let s_lm = compute_smooth_group(
        &lm_xns_cal,
        &[(&lm_head_w, cfg.vocab_size, cfg.hidden_size)],
        lm_alpha,
    );
    // Stream lm_head in <=64-token slices so huge-vocab calibration (151936 x 2048) never spikes RAM.
    // Only retain all_logits when total_tok <= 64 (small unit tests / single-prompt callers).
    let retain_logits = total_tok <= 64;
    let mut all_logits = if retain_logits {
        Vec::with_capacity(total_tok)
    } else {
        Vec::new()
    };
    let mut lm_gmax = 1e-6f32;
    for (batch_raw, batch_cal) in lm_xns.chunks(64).zip(lm_xns_cal.chunks(64)) {
        let ys = matmul_batch_f32(batch_raw, &lm_head_w, cfg.vocab_size, cfg.hidden_size);
        for (x, y) in batch_cal.iter().zip(ys) {
            let sm_peak = x
                .iter()
                .zip(s_lm.iter())
                .fold(1e-7f32, |m, (&xv, &sv)| m.max((xv / sv).abs()));
            let y_peak = y.iter().fold(0.0f32, |m, &yv| m.max(yv.abs()));
            lm_gmax = lm_gmax.max(y_peak / sm_peak);
            if retain_logits {
                let mut y_out = y;
                if cfg.logits_scaling != 1.0 {
                    let inv = cfg.logits_scaling.recip();
                    for v in &mut y_out {
                        *v *= inv;
                    }
                }
                all_logits.push(y_out);
            }
        }
    }
    let lm_uniform = (lm_gmax * 1.25 / 127.0).max(1e-7);
    calib
        .out_scales
        .insert("lm_head".to_string(), vec![lm_uniform]);
    calib.smooth_scales.insert("lm_head".to_string(), s_lm);
    if collect_inputs {
        calib.calib_inputs.insert("lm_head".to_string(), lm_xns_cal);
    }

    Ok((all_logits, calib))
}

/// Run an exact batched FP32 forward pass over independent causal chunks `chunks` to calibrate
/// per-input-group SmoothQuant migration scales (`smooth_alpha`), per-output-channel hardware
/// `0xFF44` `out_scales`, and optionally capture calibration activation rows for Hessian GPTQ.
pub fn calibrate_llama_smooth_fp32_chunks(
    src: &dyn LlamaWeightSource,
    chunks: &[&[usize]],
    max_layers: Option<usize>,
    smooth_alpha: f32,
    lm_head_bits: u8,
    collect_inputs: bool,
) -> Result<(Vec<Vec<f32>>, LlamaCalibData)> {
    calibrate_llama_smooth_fp32_chunks_rot(
        src,
        chunks,
        max_layers,
        smooth_alpha,
        lm_head_bits,
        collect_inputs,
        0,
    )
}

/// Run an exact FP32 forward pass over `token_ids` to calibrate per-input-group SmoothQuant
/// migration scales (`smooth_alpha`), per-output-channel hardware `0xFF44` `out_scales`, and
/// optionally capture calibration activation rows for activation-aware Hessian GPTQ.
pub fn calibrate_llama_smooth_fp32_with_opts(
    src: &dyn LlamaWeightSource,
    token_ids: &[usize],
    max_layers: Option<usize>,
    smooth_alpha: f32,
    lm_head_bits: u8,
    collect_inputs: bool,
) -> Result<(Vec<Vec<f32>>, LlamaCalibData)> {
    calibrate_llama_smooth_fp32_chunks(
        src,
        &[token_ids],
        max_layers,
        smooth_alpha,
        lm_head_bits,
        collect_inputs,
    )
}

/// Run an exact FP32 forward pass over `token_ids` to calibrate per-input-group SmoothQuant
/// migration scales (`smooth_alpha`) and per-output-channel hardware `0xFF44` `out_scales`.
pub fn calibrate_llama_smooth_fp32(
    src: &dyn LlamaWeightSource,
    token_ids: &[usize],
    max_layers: Option<usize>,
    smooth_alpha: f32,
    lm_head_bits: u8,
) -> Result<(Vec<Vec<f32>>, LlamaCalibData)> {
    calibrate_llama_smooth_fp32_with_opts(
        src,
        token_ids,
        max_layers,
        smooth_alpha,
        lm_head_bits,
        false,
    )
}

/// Run an exact FP32 reference forward pass on a `LlamaWeightSource` over `token_ids` and
/// optionally return both per-token logits and observed per-projection `(in_scale, out_scale)`
/// calibration bounds (`max(|x|) / 127.0`).
pub fn forward_llama_fp32_with_calib(
    src: &dyn LlamaWeightSource,
    token_ids: &[usize],
    max_layers: Option<usize>,
) -> Result<LlamaCalibResult> {
    let cfg = src.config();
    let n_layers = max_layers
        .unwrap_or(cfg.num_hidden_layers)
        .min(cfg.num_hidden_layers);
    let (_, embed) = src.read_tensor_f32(&cfg.tkey("embed_tokens.weight"))?;

    let mut h_states = embed_token_rows(
        &embed,
        cfg.vocab_size,
        cfg.hidden_size,
        token_ids.iter().copied(),
    )?;
    scale_rows_inplace(&mut h_states, cfg.embedding_multiplier);
    drop(embed);

    // Track per-projection homogeneous peak gain: max_t(max(|y_t|) / max(|x_t|)).
    let mut gain_max: BTreeMap<String, f32> = BTreeMap::new();
    let mut track = |name: &str, inp: &[f32], out: &[f32]| {
        let mi = inp.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        let mo = out.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        if mi > 1e-7 {
            let g = mo / mi;
            let eg = gain_max.entry(name.to_string()).or_insert(0.0);
            *eg = eg.max(g);
        }
    };

    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let q_proj_dim = cfg.q_proj_out_dim();
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let verbose = cfg.hidden_size >= 1024;
    let final_norm = adjust_zero_centered(
        src.read_tensor_f32(&cfg.final_norm_key(src))?.1,
        cfg.zero_centered_norm,
    );
    let num_loops = cfg.num_loops.max(1);
    for loop_idx in 0..num_loops {
        for l in 0..n_layers {
            let is_short_conv = cfg.is_short_conv_layer(l);
            let is_gdn = cfg.is_linear_attn_layer(l);
            if verbose {
                eprintln!(
                    "  [calib] loop {loop_idx}/{num_loops} layer {l:02}/{n_layers:02} ({}, {} tokens)...",
                    if is_short_conv {
                        "conv"
                    } else if is_gdn {
                        "gdn"
                    } else if cfg.is_sliding_attn_layer(l) {
                        "swa"
                    } else {
                        "attn"
                    },
                    token_ids.len()
                );
            }
            let in_ln = adjust_zero_centered(
                src.read_tensor_f32(&cfg.in_ln_key(src, l))?.1,
                cfg.zero_centered_norm,
            );
            let post_op_norm = src
                .read_optional_tensor_f32(
                    &cfg.tkey(&format!("layers.{l}.post_operator_norm.weight")),
                )?
                .map(|(_, v)| adjust_zero_centered(v, cfg.zero_centered_norm));
            let post_ln = adjust_zero_centered(
                src.read_tensor_f32(&cfg.post_ln_key(src, l))?.1,
                cfg.zero_centered_norm,
            );
            let post_ffn_norm = src
                .read_optional_tensor_f32(&cfg.tkey(&format!("layers.{l}.post_ffn_norm.weight")))?
                .map(|(_, v)| adjust_zero_centered(v, cfg.zero_centered_norm));
            let (_, gw) = src.read_tensor_f32(&cfg.mlp_gate_key(src, l))?;
            let (_, uw) = src.read_tensor_f32(&cfg.mlp_up_key(src, l))?;
            let (_, dw) = src.read_tensor_f32(&cfg.mlp_down_key(src, l))?;

            let xns: Vec<Vec<f32>> = h_states
                .iter()
                .map(|hv| rms_norm_f32(hv, &in_ln, cfg.rms_norm_eps))
                .collect();

            if is_short_conv {
                let conv_k = cfg.conv_l_cache.max(1);
                let (_, in_w) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.conv.in_proj.weight")))?;
                let (_, conv_w) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.conv.conv.weight")))?;
                let (_, out_w) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.conv.out_proj.weight")))?;
                let bcx = matmul_batch_f32(&xns, &in_w, 3 * cfg.hidden_size, cfg.hidden_size);
                for t in 0..xns.len() {
                    track(&format!("layer_{l:02}_conv_in_proj"), &xns[t], &bcx[t]);
                }
                let attns = short_conv_chunk_f32(&bcx, &conv_w, cfg.hidden_size, conv_k);
                let os = matmul_batch_f32(&attns, &out_w, cfg.hidden_size, cfg.hidden_size);
                for t in 0..attns.len() {
                    track(&format!("layer_{l:02}_conv_out_proj"), &attns[t], &os[t]);
                }
                add_post_norm_residual_rows(
                    &mut h_states,
                    &os,
                    post_op_norm.as_deref(),
                    cfg.rms_norm_eps,
                    cfg.residual_multiplier,
                );
            } else if is_gdn {
                let conv_dim = cfg.gdn_qkv_dim();
                let val_dim = cfg.gdn_val_dim();
                let hv = cfg.linear_num_value_heads;
                let (_, qkv_w) = src.read_tensor_f32(
                    &cfg.tkey(&format!("layers.{l}.linear_attn.in_proj_qkv.weight")),
                )?;
                let (_, z_w) = src.read_tensor_f32(
                    &cfg.tkey(&format!("layers.{l}.linear_attn.in_proj_z.weight")),
                )?;
                let (_, a_w) = src.read_tensor_f32(
                    &cfg.tkey(&format!("layers.{l}.linear_attn.in_proj_a.weight")),
                )?;
                let (_, b_w) = src.read_tensor_f32(
                    &cfg.tkey(&format!("layers.{l}.linear_attn.in_proj_b.weight")),
                )?;
                let (_, conv_w) = src
                    .read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.conv1d.weight")))?;
                let (_, a_log) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.A_log")))?;
                let (_, dt_bias) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.dt_bias")))?;
                let (_, gdn_norm) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.norm.weight")))?;
                let (_, out_w) = src.read_tensor_f32(
                    &cfg.tkey(&format!("layers.{l}.linear_attn.out_proj.weight")),
                )?;

                let qkv_raw = matmul_batch_f32(&xns, &qkv_w, conv_dim, cfg.hidden_size);
                let zs = matmul_batch_f32(&xns, &z_w, val_dim, cfg.hidden_size);
                let as_ = matmul_batch_f32(&xns, &a_w, hv, cfg.hidden_size);
                let bs_ = matmul_batch_f32(&xns, &b_w, hv, cfg.hidden_size);
                for t in 0..xns.len() {
                    track(&format!("layer_{l:02}_gdn_qkv_proj"), &xns[t], &qkv_raw[t]);
                    track(&format!("layer_{l:02}_gdn_z_proj"), &xns[t], &zs[t]);
                }
                let attns = gdn_chunk_f32(
                    &qkv_raw,
                    &zs,
                    &as_,
                    &bs_,
                    &conv_w,
                    &a_log,
                    &dt_bias,
                    &gdn_norm,
                    cfg.linear_num_key_heads,
                    hv,
                    cfg.linear_key_head_dim,
                    cfg.linear_value_head_dim,
                    cfg.linear_conv_kernel_dim,
                    cfg.rms_norm_eps,
                );
                let os = matmul_batch_f32(&attns, &out_w, cfg.hidden_size, val_dim);
                for t in 0..h_states.len() {
                    track(&format!("layer_{l:02}_gdn_out_proj"), &attns[t], &os[t]);
                    for i in 0..cfg.hidden_size {
                        h_states[t][i] += os[t][i] * cfg.residual_multiplier;
                    }
                }
            } else {
                let (_, qw) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.self_attn.q_proj.weight")))?;
                let (_, kw) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.self_attn.k_proj.weight")))?;
                let (_, vw) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.self_attn.v_proj.weight")))?;
                let q_bias = src
                    .read_optional_tensor_f32(
                        &cfg.tkey(&format!("layers.{l}.self_attn.q_proj.bias")),
                    )?
                    .map(|(_, v)| v);
                let k_bias = src
                    .read_optional_tensor_f32(
                        &cfg.tkey(&format!("layers.{l}.self_attn.k_proj.bias")),
                    )?
                    .map(|(_, v)| v);
                let v_bias = src
                    .read_optional_tensor_f32(
                        &cfg.tkey(&format!("layers.{l}.self_attn.v_proj.bias")),
                    )?
                    .map(|(_, v)| v);
                let q_norm = src
                    .read_optional_tensor_f32(&cfg.q_norm_key(src, l))?
                    .map(|(_, v)| adjust_zero_centered(v, cfg.zero_centered_norm));
                let k_norm = src
                    .read_optional_tensor_f32(&cfg.k_norm_key(src, l))?
                    .map(|(_, v)| adjust_zero_centered(v, cfg.zero_centered_norm));
                let head_gate = src
                    .read_optional_tensor_f32(
                        &cfg.tkey(&format!("layers.{l}.self_attn.gate_proj.weight")),
                    )?
                    .map(|(_, v)| v);
                let (_, ow) = src.read_tensor_f32(&cfg.o_proj_key(src, l))?;
                let sw = cfg.sliding_window_for_layer(l);

                let mut k_cache: Vec<Vec<f32>> = Vec::with_capacity(token_ids.len());
                let mut v_cache: Vec<Vec<f32>> = Vec::with_capacity(token_ids.len());

                for (pos, (h_vec, xn)) in h_states.iter_mut().zip(xns.iter()).enumerate() {
                    let mut q_raw = matvec_f32(xn, &qw, q_proj_dim, cfg.hidden_size);
                    let mut k = matvec_f32(xn, &kw, kv_dim, cfg.hidden_size);
                    let mut v = matvec_f32(xn, &vw, kv_dim, cfg.hidden_size);
                    track(&format!("layer_{l:02}_q_proj"), xn, &q_raw);
                    track(&format!("layer_{l:02}_k_proj"), xn, &k);
                    track(&format!("layer_{l:02}_v_proj"), xn, &v);
                    add_bias_inplace(&mut q_raw, q_bias.as_deref());
                    add_bias_inplace(&mut k, k_bias.as_deref());
                    add_bias_inplace(&mut v, v_bias.as_deref());

                    let (mut q, gate_opt) = if cfg.attn_output_gate {
                        let (qq, gg) =
                            split_q_gate_f32(&q_raw, cfg.num_attention_heads, cfg.head_dim);
                        (qq, Some(gg))
                    } else {
                        (q_raw, None)
                    };
                    if let Some(ref qn) = q_norm {
                        rms_norm_heads_inplace(&mut q, qn, cfg.rms_norm_eps);
                    }
                    if let Some(ref kn) = k_norm {
                        rms_norm_heads_inplace(&mut k, kn, cfg.rms_norm_eps);
                    }
                    rope_inplace_for_layer(&mut q, cfg, l, pos);
                    rope_inplace_for_layer(&mut k, cfg, l, pos);
                    k_cache.push(k);
                    v_cache.push(v);

                    let mut attn = attention_step_f32_windowed(
                        &q,
                        &k_cache,
                        &v_cache,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        cfg.attn_scale(),
                        sw,
                    );
                    if let Some(ref gate) = gate_opt {
                        apply_sigmoid_gate_inplace(&mut attn, gate);
                    }
                    if let Some(ref hg) = head_gate {
                        apply_head_gate_inplace(
                            &mut attn,
                            xn,
                            hg,
                            cfg.num_attention_heads,
                            cfg.head_dim,
                        );
                    }
                    let mut o_out = matvec_f32(&attn, &ow, cfg.hidden_size, q_dim);
                    track(&format!("layer_{l:02}_o_proj"), &attn, &o_out);
                    if let Some(ref pn) = post_op_norm {
                        o_out = rms_norm_f32(&o_out, pn, cfg.rms_norm_eps);
                    }
                    for i in 0..cfg.hidden_size {
                        h_vec[i] += o_out[i] * cfg.residual_multiplier;
                    }
                }
            }

            for h_vec in &mut h_states {
                let xn2 = rms_norm_f32(h_vec, &post_ln, cfg.rms_norm_eps);
                let gate = matvec_f32(&xn2, &gw, cfg.intermediate_size, cfg.hidden_size);
                let up = matvec_f32(&xn2, &uw, cfg.intermediate_size, cfg.hidden_size);
                track(&format!("layer_{l:02}_gate_proj"), &xn2, &gate);
                track(&format!("layer_{l:02}_up_proj"), &xn2, &up);

                let sw = swiglu_f32(&gate, &up);
                let mut down = matvec_f32(&sw, &dw, cfg.hidden_size, cfg.intermediate_size);
                track(&format!("layer_{l:02}_down_proj"), &sw, &down);
                if let Some(ref pn) = post_ffn_norm {
                    down = rms_norm_f32(&down, pn, cfg.rms_norm_eps);
                }
                for i in 0..cfg.hidden_size {
                    h_vec[i] += down[i] * cfg.residual_multiplier;
                }
            }
        }
        if loop_idx + 1 < num_loops && !cfg.skip_loop_final_norm {
            for h_vec in &mut h_states {
                *h_vec = rms_norm_f32(h_vec, &final_norm, cfg.rms_norm_eps);
            }
        }
    }

    let (_, lm_head_w) = if cfg.tie_word_embeddings {
        src.read_tensor_f32(&cfg.tkey("embed_tokens.weight"))?
    } else {
        src.read_tensor_f32("lm_head.weight")?
    };

    let mut all_logits = Vec::with_capacity(h_states.len());
    for h_vec in &h_states {
        let xn = rms_norm_f32(h_vec, &final_norm, cfg.rms_norm_eps);
        let mut logits = matvec_f32(&xn, &lm_head_w, cfg.vocab_size, cfg.hidden_size);
        track("lm_head", &xn, &logits);
        if cfg.logits_scaling != 1.0 {
            let inv = cfg.logits_scaling.recip();
            for v in &mut logits {
                *v *= inv;
            }
        }
        all_logits.push(logits);
    }

    let mut scales = BTreeMap::new();
    for (k, &gmax) in &gain_max {
        // Homogeneous normalized scale pair: in_scale = 1/127, out_scale = (gain_max * 1.10) / 127.
        scales.insert(
            k.clone(),
            (1.0f32 / 127.0f32, (gmax * 1.10 / 127.0).max(1e-6)),
        );
    }
    Ok((all_logits, scales))
}

/// Fail closed at LLM compiler entry when the compiled pack actually emits an A16/O16
/// projection without calibration data unless `allow_uncalibrated_a16` is explicitly enabled.
pub(crate) fn check_a16_calib_entry(
    pack_uses_a16: bool,
    allow_uncalibrated_a16: bool,
    calib: Option<&LlamaCalibData>,
) -> Result<()> {
    if pack_uses_a16 && calib.is_none() && !allow_uncalibrated_a16 {
        return Err(EmitError::Other(
            "A16/O16 LLM compilation requires calibration data (`--calib-tokens-file <path>` or `--calib-tokens <ids>`); pass `--allow-uncalibrated-a16` (or set `CompileLlmOptions::allow_uncalibrated_a16 = true`) to permit synthetic weight-RMS fallback scales".to_string(),
        ));
    }
    Ok(())
}

/// Calibration input group (`calib_inputs` and `input_stats` key) of an importance-matrix input.
pub fn imatrix_group_key(input: ImatrixInput) -> String {
    match input {
        ImatrixInput::Qkv(l) => format!("layer_{l:02}_qkv"),
        ImatrixInput::AttnOut(l) => format!("layer_{l:02}_o"),
        ImatrixInput::GateUp(l) => format!("layer_{l:02}_gu"),
        ImatrixInput::Down(l) => format!("layer_{l:02}_down"),
        ImatrixInput::LmHead => "lm_head".to_string(),
    }
}

/// Calibration input group of projection `proj_name` with `role`; `None` for the Gated DeltaNet
/// and ShortConv projections, which have no llama.cpp imatrix mapping here.
pub(crate) fn proj_input_group(proj_name: &str, role: &str) -> Option<String> {
    if role == "lm_head" {
        return Some("lm_head".to_string());
    }
    let group = match role {
        "q_proj" | "k_proj" | "v_proj" | "qkv_proj" | "qk_proj" => "qkv",
        "o_proj" => "o",
        "gate_proj" | "up_proj" | "gate_up_proj" => "gu",
        "down_proj" => "down",
        _ => return None,
    };
    let layer = proj_name.strip_prefix("layer_")?.split('_').next()?;
    Some(format!("layer_{layer}_{group}"))
}

/// Importance-matrix inputs of a compile of `n_layers` layers with their widths: the `qkv` and
/// `o` inputs of attention layers (not Gated DeltaNet or ShortConv layers), the MLP inputs of
/// every layer, and `lm_head`.
pub fn imatrix_inputs(cfg: &LlamaConfig, n_layers: usize) -> Vec<(ImatrixInput, usize)> {
    let mut out = Vec::with_capacity(4 * n_layers + 1);
    for l in 0..n_layers {
        if !cfg.is_linear_attn_layer(l) && !cfg.is_short_conv_layer(l) {
            out.push((ImatrixInput::Qkv(l), cfg.hidden_size));
            out.push((
                ImatrixInput::AttnOut(l),
                cfg.num_attention_heads * cfg.head_dim,
            ));
        }
        out.push((ImatrixInput::GateUp(l), cfg.hidden_size));
        out.push((ImatrixInput::Down(l), cfg.intermediate_size));
    }
    out.push((ImatrixInput::LmHead, cfg.hidden_size));
    out
}

/// Importance columns of one calibration input group ([`resolve_imatrix_columns`]).
#[derive(Debug, Clone, PartialEq)]
pub struct ImatrixColumns {
    /// In the basis the quantizer sees (the block mean over each rotation block when
    /// `hadamard_max_block > 1`, see [`rotate_importance`]), before the SmoothQuant fold.
    pub rotated: Vec<f64>,
    /// In the unrotated basis of the imatrix file.
    pub raw: Vec<f64>,
}

/// Importance columns of `imx` per calibration input group.
pub fn resolve_imatrix_columns(
    cfg: &LlamaConfig,
    n_layers: usize,
    hadamard_max_block: usize,
    imx: &Imatrix,
) -> Result<(BTreeMap<String, ImatrixColumns>, ResolvedImportance)> {
    let resolved = imx
        .resolve(&imatrix_inputs(cfg, n_layers))
        .map_err(|e| EmitError::Other(format!("--imatrix: {e}")))?;
    let cols = resolved
        .inputs
        .iter()
        .map(|(&input, d)| {
            let block = hadamard_block_for_dim(d.len(), hadamard_max_block);
            (
                imatrix_group_key(input),
                ImatrixColumns {
                    rotated: rotate_importance(d, block),
                    raw: d.clone(),
                },
            )
        })
        .collect();
    Ok((cols, resolved))
}

fn report_imatrix(imx: &Imatrix, resolved: &ResolvedImportance) {
    eprintln!(
        "  [imatrix] {} of {} entries used ({} unused), {} inputs without an entry",
        resolved.used.len(),
        imx.entries.len(),
        resolved.unused.len(),
        resolved.missing.len()
    );
    if !resolved.missing.is_empty() {
        let shown: Vec<String> = resolved
            .missing
            .iter()
            .take(4)
            .map(|m| m.to_string())
            .collect();
        eprintln!(
            "  [imatrix] without an entry (calibration diagonal or plain MSE): {}{}",
            shown.join(", "),
            if resolved.missing.len() > 4 {
                ", ..."
            } else {
                ""
            }
        );
    }
}

/// `--imatrix` columns of one projection for [`quantize_projection`].
pub(crate) struct ProjImatrix<'a> {
    /// Importance columns of the projection's input (`None` when the imatrix has no entry).
    pub(crate) cols: Option<&'a ImatrixColumns>,
    /// Calibration mean squares in the rotated basis (`None` without calibration).
    pub(crate) calib: Option<Vec<f64>>,
    /// Calibration mean squares in the unrotated basis (`None` without calibration).
    pub(crate) calib_raw: Option<Vec<f64>>,
    /// Walsh-Hadamard block of the input rotation (`1` without rotation).
    pub(crate) block: usize,
    /// Blend weight `W`.
    pub(crate) weight: f64,
    /// GPTQ prior strength.
    pub(crate) lambda: f64,
}

impl<'a> ProjImatrix<'a> {
    /// The `--imatrix` inputs of the projection reading calibration group `group`: the imatrix
    /// columns with `--imatrix`, the calibration alone with [`CompileLlmOptions::calib_prior_lambda`]
    /// (weight `0`, no columns), or `None` with neither.
    pub(crate) fn for_group(
        opts: &CompileLlmOptions,
        imx_cols: Option<&'a BTreeMap<String, ImatrixColumns>>,
        calib: Option<&LlamaCalibData>,
        group: &str,
        ic: usize,
    ) -> Option<Self> {
        let (cols, weight, lambda) = match (&opts.imatrix, opts.calib_prior_lambda) {
            (Some(o), _) => (imx_cols.and_then(|c| c.get(group)), o.weight, o.lambda),
            (None, Some(lambda)) => (None, 0.0, lambda),
            (None, None) => return None,
        };
        let stats = calib.and_then(|c| c.input_stats.get(group));
        Some(Self {
            cols,
            calib: stats.and_then(CalibInputStats::quantizer_mean_sq),
            calib_raw: stats.and_then(CalibInputStats::mean_sq),
            block: hadamard_block_for_dim(ic, opts.hadamard_max_block),
            weight,
            lambda,
        })
    }

    /// Importance per column in the rotated basis, before the SmoothQuant fold.
    pub(crate) fn rotated(&self) -> Option<&'a [f64]> {
        self.cols.map(|c| c.rotated.as_slice())
    }

    /// The GPTQ Hessian prior `S^-1 R diag(d) R^T S^-1` for `ic` input columns, in the basis of
    /// the rotated, SmoothQuant-folded (`smooth`) weights. `d`, in the unrotated input basis, is
    /// the blend `W * imatrix / mean(imatrix) + (1 - W) * calib / mean(calib)` of the imatrix
    /// and the calibration's own mean square input; the imatrix alone without calibration
    /// statistics, the calibration alone when the imatrix has no entry for this input. GPTQ
    /// scales the prior to `lambda` times the mean of `diag(H)`.
    pub(crate) fn hessian_prior(&self, ic: usize, smooth: Option<&[f32]>) -> Option<HessianPrior> {
        let calib_raw = self.calib_raw.as_deref().filter(|c| c.len() == ic);
        let d = match self
            .cols
            .map(|c| c.raw.as_slice())
            .filter(|r| r.len() == ic)
        {
            Some(raw) => blend_importance(calib_raw, raw, self.weight)?,
            None => calib_raw?.to_vec(),
        };
        let col_scale = smooth
            .filter(|sv| sv.len() == ic)
            .map(|sv| sv.iter().map(|&s| 1.0 / f64::from(s)).collect());
        Some(HessianPrior::new(&d, self.block, col_scale))
    }
}

/// Quantize the prepared (rotated and SmoothQuant-folded) weights `w_f32` (`[oc, ic]`) of one
/// projection with `method`. GPTQ uses `calib_acts` (rotated, before the fold) when present and
/// falls back to the clip search. With `imx`, the clip search weighs columns by the blend of the
/// imatrix and calibration diagonals, and GPTQ also adds [`ProjImatrix::hessian_prior`] to its
/// Hessian.
#[allow(clippy::too_many_arguments)]
pub(crate) fn quantize_projection(
    method: WeightQuantMethod,
    w4: W4GptqOptions,
    w_f32: &[f32],
    oc: usize,
    ic: usize,
    bits: u8,
    smooth_vec: Option<&[f32]>,
    calib_acts: Option<&[Vec<f32>]>,
    imx: Option<&ProjImatrix<'_>>,
) -> QuantizedWeight {
    // The SmoothQuant fold multiplies weight column `j` by `s_j` and divides its input by `s_j`,
    // so the mean square input of the folded column is divided by `s_j^2`.
    let fold = |d: &[f64]| -> Vec<f64> {
        match smooth_vec {
            Some(sv) if sv.len() == ic => d
                .iter()
                .zip(sv)
                .map(|(&v, &s)| v / (f64::from(s) * f64::from(s)))
                .collect(),
            _ => d.to_vec(),
        }
    };
    let imx_cols = imx
        .and_then(ProjImatrix::rotated)
        .filter(|c| c.len() == ic)
        .map(fold);
    let clip_search = || {
        if let (Some(cols), Some(m)) = (&imx_cols, imx) {
            let calib = m.calib.as_deref().filter(|c| c.len() == ic).map(fold);
            if let Some(cw) = blend_importance(calib.as_deref(), cols, m.weight) {
                return quantize_per_channel_weighted_mse(w_f32, oc, ic, Some(&cw), bits);
            }
        }
        quantize_per_channel_mse(w_f32, oc, ic, bits)
    };
    match method {
        WeightQuantMethod::MinMax => quantize_per_channel_minmax(w_f32, oc, ic, bits),
        WeightQuantMethod::Gptq {
            damp_percent,
            actorder,
            block_size,
        } => {
            let raw_xs = calib_acts
                .filter(|xs| xs.first().is_some_and(|row| row.len() == ic))
                .unwrap_or_default();
            if raw_xs.is_empty() && imx_cols.is_some() {
                return clip_search();
            }
            // Match the inverse SmoothQuant input transform to the folded weights.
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
            let prior = imx.and_then(|m| m.hessian_prior(ic, smooth_vec));
            let importance = imx.map(|m| GptqImportance {
                importance: imx_cols.as_deref(),
                weight: m.weight,
                lambda: m.lambda,
                prior: prior.as_ref(),
            });
            quantize_gptq_from_activations_with_options(
                w_f32,
                oc,
                ic,
                &eff_xs,
                bits,
                damp_percent,
                actorder,
                block_size,
                w4,
                importance,
            )
        }
        _ => clip_search(),
    }
}

/// Our calibration statistics as a llama.cpp importance matrix: `in_sum2` and `counts` of the
/// unrotated inputs under llama.cpp names (`blk.{l}.attn_q|attn_k|attn_v`, `attn_output`,
/// `ffn_gate|ffn_up`, `ffn_down`, and `output`, or `token_embd` with tied embeddings). Gated
/// DeltaNet and ShortConv layers contribute only their MLP inputs.
pub fn calib_to_imatrix(
    cfg: &LlamaConfig,
    calib: &LlamaCalibData,
    n_layers: usize,
    datasets: Vec<String>,
    chunk_count: u32,
    chunk_size: u32,
) -> Result<Imatrix> {
    let mut imx = Imatrix::new(datasets, chunk_count, chunk_size);
    for (input, width) in imatrix_inputs(cfg, n_layers) {
        let key = imatrix_group_key(input);
        let Some(st) = calib.input_stats.get(&key) else {
            return Err(EmitError::Other(format!(
                "--imatrix-out: no calibration statistics for {input}"
            )));
        };
        if st.sum_sq.len() != width || st.rows == 0 {
            return Err(EmitError::Other(format!(
                "--imatrix-out: {input} has {} columns over {} rows, expected {width} columns",
                st.sum_sq.len(),
                st.rows
            )));
        }
        let entry = ImatrixEntry {
            sums: st.sum_sq.iter().map(|&v| v as f32).collect(),
            counts: vec![st.rows as i64],
        };
        for name in input.llama_cpp_names(cfg.tie_word_embeddings) {
            imx.entries.insert(name, entry.clone());
        }
    }
    Ok(imx)
}

/// Compile a Llama model (`skt/A.X-3.1-Light`, local HF safetensors dir, or synthetic model) into
/// a verified `.n40pack` (`N40P` v1) bundle with SmoothQuant input migration, per-output-channel
/// hardware `0xFF44` scales, and optional multi-core output-channel sharding (`opts.oc_shards`).
pub fn compile_llama_to_n40pack_calibrated(
    src: &dyn LlamaWeightSource,
    opts: &CompileLlmOptions,
    calib: Option<&LlamaCalibData>,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    let cfg = src.config();
    let n_layers = opts
        .max_layers
        .unwrap_or(cfg.num_hidden_layers)
        .min(cfg.num_hidden_layers);
    opts.validate_prefill_rows(cfg, n_layers)?;
    let pack_uses_a16 = cfg.emits_any_a16(opts);
    check_a16_calib_entry(pack_uses_a16, opts.allow_uncalibrated_a16, calib)?;
    opts.validate_bits_map(n_layers)?;
    let oc_shards = opts.oc_shards.max(1);

    let mut builder = N40PackBuilder::new(&cfg.model_name)
        .with_chunk_bytes(opts.chunk_bytes)
        .map_err(|e| EmitError::Other(e.to_string()))?
        .with_compression(opts.compression);

    // 1. Add host-resident token embedding table (BF16 when large to save 50% disk, FP32 when small)
    let (_, embed_w) = src.read_tensor_f32(&cfg.tkey("embed_tokens.weight"))?;
    let use_bf16_embed = embed_w.len() > 4 * 1024 * 1024;
    let (embed_dtype, embed_bytes) = if use_bf16_embed {
        (HostTensorDtype::Bf16, f32_slice_to_bf16_bytes(&embed_w))
    } else {
        (HostTensorDtype::Fp32, f32_slice_to_le_bytes(&embed_w))
    };
    builder
        .add_host_tensor(
            "embed_tokens",
            embed_dtype,
            vec![cfg.vocab_size as u64, cfg.hidden_size as u64],
            &embed_bytes,
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    drop(embed_w);
    drop(embed_bytes);

    let mut host_tensors_emitted = 1usize;
    if opts.hadamard_max_block > 1 {
        if !opts.hadamard_max_block.is_power_of_two() {
            return Err(EmitError::Other(format!(
                "invalid hadamard_max_block {}: must be 0 or a power of 2 >= 2",
                opts.hadamard_max_block
            )));
        }
        // Upgrade bundle to N40P v2 (`required_features = ["hadamard_block_v1"]`,
        // `FLAG_HAS_HADAMARD_ROTATION`) so N40P v1-only runtimes reject it loudly instead of
        // running rotated weights with unrotated activations.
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

    enum ProjWeights<'a> {
        Tensor(&'a str),
        Fused(Vec<f32>, Option<&'a [f32]>),
    }

    let core_mode_tag = match opts.core_mode {
        CoreMode::Global8 => "global8",
        CoreMode::Global4 => "global4",
        CoreMode::Multi => "multi",
        CoreMode::All => "all",
        CoreMode::Single => "single",
    };
    let mut imatrix_meta: Option<ImatrixMeta> = None;
    let imx_cols = match &opts.imatrix {
        Some(o) => {
            let (cols, resolved) =
                resolve_imatrix_columns(cfg, n_layers, opts.hadamard_max_block, &o.imatrix)?;
            report_imatrix(&o.imatrix, &resolved);
            imatrix_meta = Some(ImatrixMeta {
                sha256: o.sha256.clone(),
                format: o.imatrix.format.as_str().to_string(),
                datasets: o.imatrix.datasets.clone(),
                chunk_count: o.imatrix.chunk_count,
                chunk_size: o.imatrix.chunk_size,
                weight: o.weight,
                lambda: o.lambda,
                entries_used: u32::try_from(resolved.used.len()).unwrap_or(u32::MAX),
            });
            Some(cols)
        }
        None => None,
    };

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
                     calib_acts: Option<&[Vec<f32>]>|
     -> Result<f32> {
        acc.observed_bits.insert(bits);
        let timer = Stage::Quantize.start();
        // Optional orthogonal block Walsh-Hadamard rotation on weight columns: W_rot = W * H
        if opts.hadamard_max_block > 1 {
            let hblk = opts.hadamard_max_block;
            w_f32.par_chunks_mut(ic).for_each(|row| {
                fwht_blocks_inplace(row, hblk);
            });
        }
        // Fold SmoothQuant migration scale into weight columns before quantization: W_eff[:, c] = W[:, c] * s[c]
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

        let imx = proj_input_group(proj_name, role)
            .and_then(|group| ProjImatrix::for_group(opts, imx_cols.as_ref(), calib, &group, ic));
        let w4_rows = calib_acts
            .filter(|xs| xs.first().is_some_and(|row| row.len() == ic))
            .map_or(0, <[Vec<f32>]>::len);
        let qw = quantize_projection(
            opts.weight_method,
            opts.w4_gptq_options(ic, w4_rows),
            &w_f32,
            oc,
            ic,
            bits,
            smooth_vec,
            calib_acts,
            imx.as_ref(),
        );
        timer.finish(w_f32.len() * size_of::<f32>());
        drop(w_f32);

        let emit_batched = opts.prefill_batch > 1 && role != "lm_head";
        let prefill_rows = opts
            .prefill_rows
            .get(role)
            .copied()
            .unwrap_or(opts.prefill_batch);
        let prefill_rows_slice: &[usize] = if emit_batched {
            std::slice::from_ref(&prefill_rows)
        } else {
            &[]
        };
        let proj_knobs = opts
            .knobs
            .with_act_bits(in_act_bits, out_act_bits)
            .with_o16_headroom_log2(opts.o16_out_headroom.log2());
        let shard_ranges = if matches!(opts.core_mode, CoreMode::Single | CoreMode::Multi)
            && crate::gemma4::shards_fit_resident_budget(
                oc,
                ic,
                bits,
                oc_shards,
                opts.core_mode,
                prefill_rows_slice,
                proj_knobs,
            ) {
            partition_oc_shards(oc, oc_shards)
        } else {
            let effective_shards = crate::gemma4::compute_shard_count_for_mode_resident_checked(
                oc,
                ic,
                bits,
                oc_shards,
                role == "lm_head",
                opts.core_mode,
                prefill_rows_slice,
                proj_knobs,
            )?;
            partition_oc_shards(oc, effective_shards)
        };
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
                    prefill_rows_slice,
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
            method: if smooth_vec.is_some() {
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
                        calib_acts: Option<&[Vec<f32>]>| {
        let weights = match source {
            ProjWeights::Tensor(key) => load_weights(proj_name, key, oc, ic)?,
            ProjWeights::Fused(w, scales) => (w, scales, None),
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
        )
    };

    #[allow(clippy::too_many_arguments)]
    let compile_group = |builder: &mut N40PackBuilder,
                         acc: &mut crate::qwen4_moe::CompileAcc,
                         layer: usize,
                         projections: &[(&str, &str, usize)],
                         ic: usize,
                         in_rms_hint: f32,
                         smooth_vec: Option<&[f32]>,
                         calib_acts: Option<&[Vec<f32>]>|
     -> Result<Vec<f32>> {
        compile_projection_group(
            opts,
            builder,
            acc,
            projections,
            |&(role, key, oc)| {
                let name = format!("layer_{layer:02}_{role}");
                let weights = load_weights(&name, key, oc, ic);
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
                    opts.effective_bits_for(Some(layer), role),
                    in_rms_hint,
                    smooth_vec,
                    calib_acts,
                )
            },
        )
    };

    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let q_proj_dim = cfg.q_proj_out_dim();
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

    let verbose = cfg.hidden_size >= 1024;
    for l in 0..n_layers {
        let is_short_conv = cfg.is_short_conv_layer(l);
        let is_gdn = cfg.is_linear_attn_layer(l);
        if verbose {
            eprintln!(
                "  [compile] layer {l:02}/{n_layers:02} ({}, shards={oc_shards}, fused={})...",
                if is_short_conv {
                    "conv"
                } else if is_gdn {
                    "gdn"
                } else if cfg.is_sliding_attn_layer(l) {
                    "swa"
                } else {
                    "attn"
                },
                opts.fuse_qkv_mlp
            );
        }
        let s_qkv = calib
            .and_then(|c| c.smooth_scales.get(&format!("layer_{l:02}_qkv")))
            .map(Vec::as_slice);
        let s_o = calib
            .and_then(|c| c.smooth_scales.get(&format!("layer_{l:02}_o")))
            .map(Vec::as_slice);
        let s_gu = calib
            .and_then(|c| c.smooth_scales.get(&format!("layer_{l:02}_gu")))
            .map(Vec::as_slice);
        let s_down = calib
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

        // Zero-cost SmoothQuant fold into input_layernorm: gamma_eff[c] = gamma[c] / s_qkv[c]
        let mut in_ln = adjust_zero_centered(
            src.read_tensor_f32(&cfg.in_ln_key(src, l))?.1,
            cfg.zero_centered_norm,
        );
        if let Some(sv) = s_qkv {
            for (g, &s) in in_ln.iter_mut().zip(sv.iter()) {
                *g /= s;
            }
        }
        let in_ln_rms = rms_vec(&in_ln);
        let in_ln_name = format!("layer_{l:02}_input_layernorm");
        builder
            .add_host_tensor(
                &in_ln_name,
                HostTensorDtype::Fp32,
                vec![cfg.hidden_size as u64],
                &f32_slice_to_le_bytes(&in_ln),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        host_tensors_emitted += 1;

        if is_short_conv {
            let conv_k = cfg.conv_l_cache.max(1);
            let (_, conv_w) =
                src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.conv.conv.weight")))?;
            builder
                .add_host_tensor(
                    format!("layer_{l:02}_conv_kernel"),
                    HostTensorDtype::Fp32,
                    vec![cfg.hidden_size as u64, conv_k as u64],
                    &f32_slice_to_le_bytes(&conv_w),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            host_tensors_emitted += 1;

            let in_key = cfg.tkey(&format!("layers.{l}.conv.in_proj.weight"));
            let conv_in_rms = compile_proj(
                &mut builder,
                &mut acc,
                &format!("layer_{l:02}_conv_in_proj"),
                "conv_in_proj",
                ProjWeights::Tensor(&in_key),
                3 * cfg.hidden_size,
                cfg.hidden_size,
                opts.effective_bits_for(Some(l), "conv_in_proj"),
                in_ln_rms,
                s_qkv,
                acts_qkv,
            )?;
            if let Some(sv) = s_o
                && sv.iter().any(|&v| (v - 1.0).abs() > 1e-6)
            {
                let inv: Vec<f32> = sv.iter().map(|&v| 1.0 / v).collect();
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_o_in_smooth_inv"),
                        HostTensorDtype::Fp32,
                        vec![cfg.hidden_size as u64],
                        &f32_slice_to_le_bytes(&inv),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                host_tensors_emitted += 1;
            }
            let out_key = cfg.tkey(&format!("layers.{l}.conv.out_proj.weight"));
            let _o_rms = compile_proj(
                &mut builder,
                &mut acc,
                &format!("layer_{l:02}_conv_out_proj"),
                "conv_out_proj",
                ProjWeights::Tensor(&out_key),
                cfg.hidden_size,
                cfg.hidden_size,
                opts.effective_bits_for(Some(l), "conv_out_proj"),
                conv_in_rms,
                s_o,
                acts_o,
            )?;
        } else if is_gdn {
            let conv_dim = cfg.gdn_qkv_dim();
            let val_dim = cfg.gdn_val_dim();
            let hv = cfg.linear_num_value_heads;
            let dv = cfg.linear_value_head_dim;
            let conv_k = cfg.linear_conv_kernel_dim;

            // Tiny GDN recurrent control projections (in_proj_a/b) and conv/decay/norm stay FP32 on host
            let (_, mut a_w) = src
                .read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.in_proj_a.weight")))?;
            let (_, mut b_w) = src
                .read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.in_proj_b.weight")))?;
            if let Some(sv) = s_qkv
                && sv.len() == cfg.hidden_size
                && sv.iter().any(|&v| (v - 1.0).abs() > 1e-6)
            {
                for row in a_w.chunks_exact_mut(cfg.hidden_size) {
                    for (w, &s) in row.iter_mut().zip(sv.iter()) {
                        *w *= s;
                    }
                }
                for row in b_w.chunks_exact_mut(cfg.hidden_size) {
                    for (w, &s) in row.iter_mut().zip(sv.iter()) {
                        *w *= s;
                    }
                }
            }
            let (_, conv_w) =
                src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.conv1d.weight")))?;
            let (_, a_log) =
                src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.A_log")))?;
            let (_, dt_bias) =
                src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.dt_bias")))?;
            let (_, gdn_norm) =
                src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.norm.weight")))?;

            for (name, shape, data) in [
                (
                    format!("layer_{l:02}_gdn_in_proj_a"),
                    vec![hv as u64, cfg.hidden_size as u64],
                    &a_w,
                ),
                (
                    format!("layer_{l:02}_gdn_in_proj_b"),
                    vec![hv as u64, cfg.hidden_size as u64],
                    &b_w,
                ),
                (
                    format!("layer_{l:02}_gdn_conv1d"),
                    vec![conv_dim as u64, conv_k as u64],
                    &conv_w,
                ),
                (format!("layer_{l:02}_gdn_a_log"), vec![hv as u64], &a_log),
                (
                    format!("layer_{l:02}_gdn_dt_bias"),
                    vec![hv as u64],
                    &dt_bias,
                ),
                (format!("layer_{l:02}_gdn_norm"), vec![dv as u64], &gdn_norm),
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

            let gdn_in_rms = if opts.fuse_qkv_mlp {
                let (qs, qkv_w) = src.read_tensor_f32(
                    &cfg.tkey(&format!("layers.{l}.linear_attn.in_proj_qkv.weight")),
                )?;
                let (zs, z_w) = src.read_tensor_f32(
                    &cfg.tkey(&format!("layers.{l}.linear_attn.in_proj_z.weight")),
                )?;
                if qs != [conv_dim, cfg.hidden_size] || zs != [val_dim, cfg.hidden_size] {
                    return Err(EmitError::Other(format!(
                        "layer {l} GDN input shape mismatch: qkv={qs:?} z={zs:?}"
                    )));
                }
                let mut w_all = Vec::with_capacity((conv_dim + val_dim) * cfg.hidden_size);
                w_all.extend_from_slice(&qkv_w);
                w_all.extend_from_slice(&z_w);
                drop((qkv_w, z_w));
                let fused_out: Option<Vec<f32>> = calib.and_then(|c| {
                    let q_o = c.out_scales.get(&format!("layer_{l:02}_gdn_qkv_proj"))?;
                    let z_o = c.out_scales.get(&format!("layer_{l:02}_gdn_z_proj"))?;
                    if q_o.len() == conv_dim && z_o.len() == val_dim {
                        let mut all = Vec::with_capacity(conv_dim + val_dim);
                        all.extend_from_slice(q_o);
                        all.extend_from_slice(z_o);
                        Some(all)
                    } else {
                        None
                    }
                });
                compile_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_gdn_in_proj"),
                    "gdn_in_proj",
                    ProjWeights::Fused(w_all, fused_out.as_deref()),
                    conv_dim + val_dim,
                    cfg.hidden_size,
                    opts.effective_bits_for(Some(l), "gdn_in_proj"),
                    in_ln_rms,
                    s_qkv,
                    acts_qkv,
                )?
            } else {
                let qkv_key = cfg.tkey(&format!("layers.{l}.linear_attn.in_proj_qkv.weight"));
                let z_key = cfg.tkey(&format!("layers.{l}.linear_attn.in_proj_z.weight"));
                compile_group(
                    &mut builder,
                    &mut acc,
                    l,
                    &[
                        ("gdn_qkv_proj", &qkv_key, conv_dim),
                        ("gdn_z_proj", &z_key, val_dim),
                    ],
                    cfg.hidden_size,
                    in_ln_rms,
                    s_qkv,
                    acts_qkv,
                )?[1]
            };

            if let Some(sv) = s_o
                && sv.iter().any(|&v| (v - 1.0).abs() > 1e-6)
            {
                let inv: Vec<f32> = sv.iter().map(|&v| 1.0 / v).collect();
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_o_in_smooth_inv"),
                        HostTensorDtype::Fp32,
                        vec![val_dim as u64],
                        &f32_slice_to_le_bytes(&inv),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                host_tensors_emitted += 1;
            }
            let out_key = cfg.tkey(&format!("layers.{l}.linear_attn.out_proj.weight"));
            let _o_rms = compile_proj(
                &mut builder,
                &mut acc,
                &format!("layer_{l:02}_gdn_out_proj"),
                "gdn_out_proj",
                ProjWeights::Tensor(&out_key),
                cfg.hidden_size,
                val_dim,
                opts.effective_bits_for(Some(l), "gdn_out_proj"),
                gdn_in_rms,
                s_o,
                acts_o,
            )?;
        } else {
            let v_rms = if opts.fuse_qkv_mlp {
                let (qs, qw) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.self_attn.q_proj.weight")))?;
                let (ks, kw) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.self_attn.k_proj.weight")))?;
                let (vs, vw) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.self_attn.v_proj.weight")))?;
                if qs != [q_proj_dim, cfg.hidden_size]
                    || ks != [kv_dim, cfg.hidden_size]
                    || vs != [kv_dim, cfg.hidden_size]
                {
                    return Err(EmitError::Other(format!(
                        "layer {l} QKV weight shape mismatch: q={qs:?} k={ks:?} v={vs:?}"
                    )));
                }
                let mut w_qkv = Vec::with_capacity((q_proj_dim + 2 * kv_dim) * cfg.hidden_size);
                w_qkv.extend_from_slice(&qw);
                w_qkv.extend_from_slice(&kw);
                w_qkv.extend_from_slice(&vw);
                drop((qw, kw, vw));
                let fused_out: Option<Vec<f32>> = calib.and_then(|c| {
                    let q_o = c.out_scales.get(&format!("layer_{l:02}_q_proj"))?;
                    let k_o = c.out_scales.get(&format!("layer_{l:02}_k_proj"))?;
                    let v_o = c.out_scales.get(&format!("layer_{l:02}_v_proj"))?;
                    if q_o.len() == q_proj_dim && k_o.len() == kv_dim && v_o.len() == kv_dim {
                        let mut all = Vec::with_capacity(q_proj_dim + 2 * kv_dim);
                        all.extend_from_slice(q_o);
                        all.extend_from_slice(k_o);
                        all.extend_from_slice(v_o);
                        Some(all)
                    } else {
                        None
                    }
                });
                compile_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_qkv_proj"),
                    "qkv_proj",
                    ProjWeights::Fused(w_qkv, fused_out.as_deref()),
                    q_proj_dim + 2 * kv_dim,
                    cfg.hidden_size,
                    opts.effective_bits_for(Some(l), "qkv_proj"),
                    in_ln_rms,
                    s_qkv,
                    acts_qkv,
                )?
            } else {
                let q_key = cfg.tkey(&format!("layers.{l}.self_attn.q_proj.weight"));
                let k_key = cfg.tkey(&format!("layers.{l}.self_attn.k_proj.weight"));
                let v_key = cfg.tkey(&format!("layers.{l}.self_attn.v_proj.weight"));
                compile_group(
                    &mut builder,
                    &mut acc,
                    l,
                    &[
                        ("q_proj", &q_key, q_proj_dim),
                        ("k_proj", &k_key, kv_dim),
                        ("v_proj", &v_key, kv_dim),
                    ],
                    cfg.hidden_size,
                    in_ln_rms,
                    s_qkv,
                    acts_qkv,
                )?[2]
            };
            // Optional Qwen2.5 Q/K/V projection biases (added on host after NPU dequantization)
            for (proj, hname) in [
                ("q_proj.bias", format!("layer_{l:02}_q_bias")),
                ("k_proj.bias", format!("layer_{l:02}_k_bias")),
                ("v_proj.bias", format!("layer_{l:02}_v_bias")),
            ] {
                if let Some((_, b)) = src
                    .read_optional_tensor_f32(&cfg.tkey(&format!("layers.{l}.self_attn.{proj}")))?
                {
                    builder
                        .add_host_tensor(
                            hname,
                            HostTensorDtype::Fp32,
                            vec![b.len() as u64],
                            &f32_slice_to_le_bytes(&b),
                        )
                        .map_err(|e| EmitError::Other(e.to_string()))?;
                    host_tensors_emitted += 1;
                }
            }
            // Optional Qwen3/Qwen3.5/LFM per-head Q/K RMSNorm weights (applied before RoPE on host)
            if let Some((_, qn_raw)) = src.read_optional_tensor_f32(&cfg.q_norm_key(src, l))? {
                let qn = adjust_zero_centered(qn_raw, cfg.zero_centered_norm);
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_q_norm"),
                        HostTensorDtype::Fp32,
                        vec![qn.len() as u64],
                        &f32_slice_to_le_bytes(&qn),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                host_tensors_emitted += 1;
            }
            if let Some((_, kn_raw)) = src.read_optional_tensor_f32(&cfg.k_norm_key(src, l))? {
                let kn = adjust_zero_centered(kn_raw, cfg.zero_centered_norm);
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_k_norm"),
                        HostTensorDtype::Fp32,
                        vec![kn.len() as u64],
                        &f32_slice_to_le_bytes(&kn),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                host_tensors_emitted += 1;
            }
            // Optional LFM3 per-head attention output gate [num_attention_heads, hidden_size]
            if let Some((_, mut hg_w)) = src.read_optional_tensor_f32(
                &cfg.tkey(&format!("layers.{l}.self_attn.gate_proj.weight")),
            )? {
                if let Some(sv) = s_qkv
                    && sv.len() == cfg.hidden_size
                    && sv.iter().any(|&v| (v - 1.0).abs() > 1e-6)
                {
                    for row in hg_w.chunks_exact_mut(cfg.hidden_size) {
                        for (w, &s) in row.iter_mut().zip(sv.iter()) {
                            *w *= s;
                        }
                    }
                }
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_attn_head_gate"),
                        HostTensorDtype::Fp32,
                        vec![cfg.num_attention_heads as u64, cfg.hidden_size as u64],
                        &f32_slice_to_le_bytes(&hg_w),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                host_tensors_emitted += 1;
            }

            if let Some(sv) = s_o
                && sv.iter().any(|&v| (v - 1.0).abs() > 1e-6)
            {
                let inv: Vec<f32> = sv.iter().map(|&v| 1.0 / v).collect();
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_o_in_smooth_inv"),
                        HostTensorDtype::Fp32,
                        vec![q_dim as u64],
                        &f32_slice_to_le_bytes(&inv),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                host_tensors_emitted += 1;
            }
            let o_key = cfg.o_proj_key(src, l);
            let _o_rms = compile_proj(
                &mut builder,
                &mut acc,
                &format!("layer_{l:02}_o_proj"),
                "o_proj",
                ProjWeights::Tensor(&o_key),
                cfg.hidden_size,
                q_dim,
                opts.effective_bits_for(Some(l), "o_proj"),
                v_rms,
                s_o,
                acts_o,
            )?;
        }

        if let Some((_, pn_raw)) = src
            .read_optional_tensor_f32(&cfg.tkey(&format!("layers.{l}.post_operator_norm.weight")))?
        {
            let pn = adjust_zero_centered(pn_raw, cfg.zero_centered_norm);
            builder
                .add_host_tensor(
                    format!("layer_{l:02}_post_operator_norm"),
                    HostTensorDtype::Fp32,
                    vec![cfg.hidden_size as u64],
                    &f32_slice_to_le_bytes(&pn),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            host_tensors_emitted += 1;
        }

        // Zero-cost SmoothQuant fold into post_attention_layernorm: gamma_eff[c] = gamma[c] / s_gu[c]
        let mut post_ln = adjust_zero_centered(
            src.read_tensor_f32(&cfg.post_ln_key(src, l))?.1,
            cfg.zero_centered_norm,
        );
        if let Some(sv) = s_gu {
            for (g, &s) in post_ln.iter_mut().zip(sv.iter()) {
                *g /= s;
            }
        }
        let post_ln_rms = rms_vec(&post_ln);
        let post_ln_name = format!("layer_{l:02}_post_attention_layernorm");
        builder
            .add_host_tensor(
                &post_ln_name,
                HostTensorDtype::Fp32,
                vec![cfg.hidden_size as u64],
                &f32_slice_to_le_bytes(&post_ln),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        host_tensors_emitted += 1;

        let swiglu_rms = if opts.fuse_qkv_mlp {
            let (gs, gw) = src.read_tensor_f32(&cfg.mlp_gate_key(src, l))?;
            let (us, uw) = src.read_tensor_f32(&cfg.mlp_up_key(src, l))?;
            if gs != [cfg.intermediate_size, cfg.hidden_size]
                || us != [cfg.intermediate_size, cfg.hidden_size]
            {
                return Err(EmitError::Other(format!(
                    "layer {l} Gate/Up weight shape mismatch: gate={gs:?} up={us:?}"
                )));
            }
            let mut w_gu = Vec::with_capacity(2 * cfg.intermediate_size * cfg.hidden_size);
            w_gu.extend_from_slice(&gw);
            w_gu.extend_from_slice(&uw);
            drop((gw, uw));
            let fused_out: Option<Vec<f32>> = calib.and_then(|c| {
                let g_o = c.out_scales.get(&format!("layer_{l:02}_gate_proj"))?;
                let u_o = c.out_scales.get(&format!("layer_{l:02}_up_proj"))?;
                if g_o.len() == cfg.intermediate_size && u_o.len() == cfg.intermediate_size {
                    let mut all = Vec::with_capacity(2 * cfg.intermediate_size);
                    all.extend_from_slice(g_o);
                    all.extend_from_slice(u_o);
                    Some(all)
                } else {
                    None
                }
            });
            let gu_rms = compile_proj(
                &mut builder,
                &mut acc,
                &format!("layer_{l:02}_gate_up_proj"),
                "gate_up_proj",
                ProjWeights::Fused(w_gu, fused_out.as_deref()),
                2 * cfg.intermediate_size,
                cfg.hidden_size,
                opts.effective_bits_for(Some(l), "gate_up_proj"),
                post_ln_rms,
                s_gu,
                acts_gu,
            )?;
            (0.5 * gu_rms * gu_rms).max(1e-3)
        } else {
            let gate_key = cfg.mlp_gate_key(src, l);
            let up_key = cfg.mlp_up_key(src, l);
            let estimates = compile_group(
                &mut builder,
                &mut acc,
                l,
                &[
                    ("gate_proj", &gate_key, cfg.intermediate_size),
                    ("up_proj", &up_key, cfg.intermediate_size),
                ],
                cfg.hidden_size,
                post_ln_rms,
                s_gu,
                acts_gu,
            )?;
            (0.5 * estimates[0] * estimates[1]).max(1e-3)
        };
        if let Some(sv) = s_down
            && sv.iter().any(|&v| (v - 1.0).abs() > 1e-6)
        {
            let inv: Vec<f32> = sv.iter().map(|&v| 1.0 / v).collect();
            builder
                .add_host_tensor(
                    format!("layer_{l:02}_down_in_smooth_inv"),
                    HostTensorDtype::Fp32,
                    vec![cfg.intermediate_size as u64],
                    &f32_slice_to_le_bytes(&inv),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            host_tensors_emitted += 1;
        }
        let down_key = cfg.mlp_down_key(src, l);
        let _down_rms = compile_proj(
            &mut builder,
            &mut acc,
            &format!("layer_{l:02}_down_proj"),
            "down_proj",
            ProjWeights::Tensor(&down_key),
            cfg.hidden_size,
            cfg.intermediate_size,
            opts.effective_bits_for(Some(l), "down_proj"),
            swiglu_rms,
            s_down,
            acts_down,
        )?;
        if let Some((_, pn_raw)) =
            src.read_optional_tensor_f32(&cfg.tkey(&format!("layers.{l}.post_ffn_norm.weight")))?
        {
            let pn = adjust_zero_centered(pn_raw, cfg.zero_centered_norm);
            builder
                .add_host_tensor(
                    format!("layer_{l:02}_post_ffn_norm"),
                    HostTensorDtype::Fp32,
                    vec![cfg.hidden_size as u64],
                    &f32_slice_to_le_bytes(&pn),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            host_tensors_emitted += 1;
        }

        // Record declarative hybrid DAG nodes for this transformer block
        let prev_h = if l == 0 {
            "hidden_in".to_string()
        } else {
            format!("layer_{:02}_out", l - 1)
        };
        let mut norm_attrs = BTreeMap::new();
        norm_attrs.insert("eps".to_string(), serde_json::json!(cfg.rms_norm_eps));
        hybrid_nodes.push(HybridNode {
            id: format!("l{l:02}_in_rmsnorm"),
            node: HybridNodeKind::HostOp {
                op: HostOpKind::RmsNorm,
                attrs: norm_attrs.clone(),
            },
            inputs: vec![prev_h, in_ln_name],
            outputs: vec![format!("l{l:02}_xn1")],
        });
        if is_short_conv {
            hybrid_nodes.push(HybridNode {
                id: format!("l{l:02}_conv_in_proj"),
                node: HybridNodeKind::NpuSubgraph {
                    component: format!("layer_{l:02}_conv_in_proj.n40"),
                    entry_point: None,
                    core_mode: Some(core_mode_tag.to_string()),
                },
                inputs: vec![format!("l{l:02}_xn1")],
                outputs: vec![format!("l{l:02}_conv_in_out")],
            });
            hybrid_nodes.push(HybridNode {
                id: format!("l{l:02}_conv_out_proj"),
                node: HybridNodeKind::NpuSubgraph {
                    component: format!("layer_{l:02}_conv_out_proj.n40"),
                    entry_point: None,
                    core_mode: Some(core_mode_tag.to_string()),
                },
                inputs: vec![format!("l{l:02}_conv_in_out")],
                outputs: vec![format!("l{l:02}_o_out")],
            });
        } else if is_gdn {
            let gdn_in_comp = if opts.fuse_qkv_mlp {
                format!("layer_{l:02}_gdn_in_proj.n40")
            } else {
                format!("layer_{l:02}_gdn_qkv_proj.n40")
            };
            hybrid_nodes.push(HybridNode {
                id: format!("l{l:02}_gdn_in_proj"),
                node: HybridNodeKind::NpuSubgraph {
                    component: gdn_in_comp,
                    entry_point: None,
                    core_mode: Some(core_mode_tag.to_string()),
                },
                inputs: vec![format!("l{l:02}_xn1")],
                outputs: vec![format!("l{l:02}_gdn_in_out")],
            });
            hybrid_nodes.push(HybridNode {
                id: format!("l{l:02}_gdn_out_proj"),
                node: HybridNodeKind::NpuSubgraph {
                    component: format!("layer_{l:02}_gdn_out_proj.n40"),
                    entry_point: None,
                    core_mode: Some(core_mode_tag.to_string()),
                },
                inputs: vec![format!("l{l:02}_gdn_in_out")],
                outputs: vec![format!("l{l:02}_o_out")],
            });
        } else {
            for proj in ["q_proj", "k_proj", "v_proj"] {
                hybrid_nodes.push(HybridNode {
                    id: format!("l{l:02}_{proj}"),
                    node: HybridNodeKind::NpuSubgraph {
                        component: format!("layer_{l:02}_{proj}.n40"),
                        entry_point: None,
                        core_mode: Some(core_mode_tag.to_string()),
                    },
                    inputs: vec![format!("l{l:02}_xn1")],
                    outputs: vec![format!("l{l:02}_{proj}_out")],
                });
            }
            let mut rope_attrs = BTreeMap::new();
            rope_attrs.insert("head_dim".to_string(), serde_json::json!(cfg.head_dim));
            rope_attrs.insert("rope_theta".to_string(), serde_json::json!(cfg.rope_theta));
            rope_attrs.insert(
                "rotary_dim".to_string(),
                serde_json::json!(cfg.rotary_dim()),
            );
            hybrid_nodes.push(HybridNode {
                id: format!("l{l:02}_q_rope"),
                node: HybridNodeKind::HostOp {
                    op: HostOpKind::RoPE,
                    attrs: rope_attrs.clone(),
                },
                inputs: vec![format!("l{l:02}_q_proj_out")],
                outputs: vec![format!("l{l:02}_q_rope_out")],
            });
            hybrid_nodes.push(HybridNode {
                id: format!("l{l:02}_k_rope"),
                node: HybridNodeKind::HostOp {
                    op: HostOpKind::RoPE,
                    attrs: rope_attrs,
                },
                inputs: vec![format!("l{l:02}_k_proj_out")],
                outputs: vec![format!("l{l:02}_k_rope_out")],
            });
            hybrid_nodes.push(HybridNode {
                id: format!("l{l:02}_o_proj"),
                node: HybridNodeKind::NpuSubgraph {
                    component: format!("layer_{l:02}_o_proj.n40"),
                    entry_point: None,
                    core_mode: Some(core_mode_tag.to_string()),
                },
                inputs: vec![format!("l{l:02}_q_rope_out")],
                outputs: vec![format!("l{l:02}_o_out")],
            });
        }
        hybrid_nodes.push(HybridNode {
            id: format!("l{l:02}_post_rmsnorm"),
            node: HybridNodeKind::HostOp {
                op: HostOpKind::RmsNorm,
                attrs: norm_attrs,
            },
            inputs: vec![format!("l{l:02}_o_out"), post_ln_name],
            outputs: vec![format!("l{l:02}_xn2")],
        });
        hybrid_nodes.push(HybridNode {
            id: format!("l{l:02}_gate_proj"),
            node: HybridNodeKind::NpuSubgraph {
                component: format!("layer_{l:02}_gate_proj.n40"),
                entry_point: None,
                core_mode: Some(core_mode_tag.to_string()),
            },
            inputs: vec![format!("l{l:02}_xn2")],
            outputs: vec![format!("l{l:02}_gate_out")],
        });
        hybrid_nodes.push(HybridNode {
            id: format!("l{l:02}_up_proj"),
            node: HybridNodeKind::NpuSubgraph {
                component: format!("layer_{l:02}_up_proj.n40"),
                entry_point: None,
                core_mode: Some(core_mode_tag.to_string()),
            },
            inputs: vec![format!("l{l:02}_xn2")],
            outputs: vec![format!("l{l:02}_up_out")],
        });
        hybrid_nodes.push(HybridNode {
            id: format!("l{l:02}_swiglu"),
            node: HybridNodeKind::HostOp {
                op: HostOpKind::SwiGLU,
                attrs: BTreeMap::new(),
            },
            inputs: vec![format!("l{l:02}_gate_out"), format!("l{l:02}_up_out")],
            outputs: vec![format!("l{l:02}_swiglu_out")],
        });
        hybrid_nodes.push(HybridNode {
            id: format!("l{l:02}_down_proj"),
            node: HybridNodeKind::NpuSubgraph {
                component: format!("layer_{l:02}_down_proj.n40"),
                entry_point: None,
                core_mode: Some(core_mode_tag.to_string()),
            },
            inputs: vec![format!("l{l:02}_swiglu_out")],
            outputs: vec![format!("layer_{l:02}_out")],
        });
    }

    // Final RMSNorm (with zero-cost SmoothQuant fold for lm_head) + LM head
    let s_lm = calib
        .and_then(|c| c.smooth_scales.get("lm_head"))
        .map(Vec::as_slice);
    let acts_lm = calib
        .and_then(|c| c.calib_inputs.get("lm_head"))
        .map(Vec::as_slice);
    let raw_final_norm = adjust_zero_centered(
        src.read_tensor_f32(&cfg.final_norm_key(src))?.1,
        cfg.zero_centered_norm,
    );
    if cfg.num_loops > 1 && !cfg.skip_loop_final_norm {
        builder
            .add_host_tensor(
                "loop_final_norm",
                HostTensorDtype::Fp32,
                vec![cfg.hidden_size as u64],
                &f32_slice_to_le_bytes(&raw_final_norm),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        host_tensors_emitted += 1;
    }
    let mut final_norm = raw_final_norm;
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
            vec![cfg.hidden_size as u64],
            &f32_slice_to_le_bytes(&final_norm),
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    host_tensors_emitted += 1;

    let lm_tensor = if cfg.tie_word_embeddings {
        cfg.tkey("embed_tokens.weight")
    } else {
        "lm_head.weight".to_string()
    };
    let lm_eff_bits = opts.effective_bits_for(None, "lm_head");
    let _lm_rms = compile_proj(
        &mut builder,
        &mut acc,
        "lm_head",
        "lm_head",
        ProjWeights::Tensor(&lm_tensor),
        cfg.vocab_size,
        cfg.hidden_size,
        lm_eff_bits,
        final_norm_rms,
        s_lm,
        acts_lm,
    )?;

    let mut fn_attrs = BTreeMap::new();
    fn_attrs.insert("eps".to_string(), serde_json::json!(cfg.rms_norm_eps));
    let last_layer_out = if n_layers == 0 {
        "hidden_in".to_string()
    } else {
        format!("layer_{:02}_out", n_layers - 1)
    };
    hybrid_nodes.push(HybridNode {
        id: "final_rmsnorm".to_string(),
        node: HybridNodeKind::HostOp {
            op: HostOpKind::RmsNorm,
            attrs: fn_attrs,
        },
        inputs: vec![last_layer_out, "final_norm".to_string()],
        outputs: vec!["final_xn".to_string()],
    });
    hybrid_nodes.push(HybridNode {
        id: "lm_head".to_string(),
        node: HybridNodeKind::NpuSubgraph {
            component: "lm_head.n40".to_string(),
            entry_point: None,
            core_mode: Some(core_mode_tag.to_string()),
        },
        inputs: vec!["final_xn".to_string()],
        outputs: vec!["logits".to_string()],
    });

    // Attach optional Hugging Face metadata files (config.json, tokenizer.json, tokenizer_config.json)
    if let Some(tok) = src.read_optional_file("tokenizer.json") {
        builder
            .add_tokenizer("tokenizer.json", &tok)
            .map_err(|e| EmitError::Other(e.to_string()))?;
    }
    if let Some(cfg_raw) = src.read_optional_file("config.json") {
        builder
            .add_config("config.json", &cfg_raw)
            .map_err(|e| EmitError::Other(e.to_string()))?;
    } else {
        let cfg_bytes = serde_json::to_vec_pretty(cfg)
            .map_err(|e| EmitError::Other(format!("serializing config: {e}")))?;
        builder
            .add_config("config.json", &cfg_bytes)
            .map_err(|e| EmitError::Other(e.to_string()))?;
    }

    let family = if cfg.is_qwen3_5() {
        ArchFamily::Qwen3_5
    } else if cfg.is_qwen3() {
        ArchFamily::Qwen3
    } else if cfg.model_type.eq_ignore_ascii_case("qwen2") {
        ArchFamily::Qwen2_5
    } else {
        ArchFamily::Llama3
    };
    let mut arch = XyloArch::new(family);
    arch.model_name = Some(cfg.model_name.clone());
    arch.hidden_size = Some(cfg.hidden_size as u32);
    arch.intermediate_size = Some(cfg.intermediate_size as u32);
    arch.vocab_size = Some(cfg.vocab_size as u32);
    arch.num_hidden_layers = Some(n_layers as u32);
    arch.num_attention_heads = Some(cfg.num_attention_heads as u32);
    arch.num_key_value_heads = Some(cfg.num_key_value_heads as u32);
    arch.head_dim = Some(cfg.head_dim as u32);
    arch.max_position_embeddings = Some(cfg.max_position_embeddings as u32);
    arch.rope_theta = Some(cfg.rope_theta);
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
            // Recorded only when GPTQ had calibration statistics to build the prior from.
            gptq_prior: opts
                .calib_prior_lambda
                .filter(|_| imatrix_meta.is_none() && calib.is_some())
                .map(|lambda| GptqPriorMeta { lambda }),
            imatrix: imatrix_meta,
            bits_map: opts.bits_map_meta.clone(),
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
        lm_head_bits: opts.lm_head_bits,
    };
    Ok((pack_bytes, summary))
}

/// Compile a Llama model into a verified `.n40pack` (`N40P` v1) bundle using scalar per-projection
/// `(in_scale, out_scale)` calibration bounds (convenience wrapper over
/// `compile_llama_to_n40pack_calibrated`).
pub fn compile_llama_to_n40pack(
    src: &dyn LlamaWeightSource,
    opts: &CompileLlmOptions,
    calib_scales: Option<&BTreeMap<String, (f32, f32)>>,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    let calib = calib_scales.map(|m| {
        let mut out_scales = BTreeMap::new();
        for (k, &(_in_s, out_s)) in m {
            out_scales.insert(k.clone(), vec![out_s]);
        }
        LlamaCalibData {
            smooth_scales: BTreeMap::new(),
            out_scales,
            calib_inputs: BTreeMap::new(),
            input_stats: BTreeMap::new(),
        }
    });
    compile_llama_to_n40pack_calibrated(src, opts, calib.as_ref())
}

/// Accuracy verification summary comparing exact FP32 Llama forward pass vs `.n40pack`
/// execution using `simulate_n40` on every compiled PCIe NPU card `.n40` projection subgraph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmVerifyReport {
    pub tokens_checked: usize,
    pub mean_logit_cosine: f64,
    pub min_logit_cosine: f64,
    pub mean_kl_div: f64,
    pub top1_matches: usize,
    pub rmse: f64,
}

pub(crate) fn kl_divergence_logits(p_logits: &[f32], q_logits: &[f32]) -> f64 {
    if p_logits.is_empty() || p_logits.len() != q_logits.len() {
        return 0.0;
    }
    let max_p = p_logits
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, |a, b| a.max(f64::from(b)));
    let max_q = q_logits
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, |a, b| a.max(f64::from(b)));
    let sum_p: f64 = p_logits
        .iter()
        .map(|&v| (f64::from(v) - max_p).p_exp())
        .sum();
    let sum_q: f64 = q_logits
        .iter()
        .map(|&v| (f64::from(v) - max_q).p_exp())
        .sum();
    let log_zp = max_p + sum_p.p_ln();
    let log_zq = max_q + sum_q.p_ln();
    let mut kl = 0.0f64;
    for (&pl, &ql) in p_logits.iter().zip(q_logits.iter()) {
        let lp = f64::from(pl) - log_zp;
        let lq = f64::from(ql) - log_zq;
        let p = lp.p_exp();
        if p > 1e-18 {
            kl += p * (lp - lq);
        }
    }
    kl.max(0.0)
}

pub(crate) fn cosine_f32(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

pub(crate) fn argmax_f32(v: &[f32]) -> usize {
    // The first maximum wins a tie, as in the runtime's token choice.
    let mut best = 0;
    for (i, x) in v.iter().enumerate().skip(1) {
        if x.total_cmp(&v[best]).is_gt() {
            best = i;
        }
    }
    best
}

/// Detailed multi-chunk WikiText-2 / held-out evaluation report comparing exact FP32 reference
/// logits against packed `.n40pack` PCIe NPU card hardware-simulated logits (`0xFF4C` W2/W4/W8 weights
/// + `0xFF44` post-MAC requantization stripes).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmEvalReport {
    pub chunks_checked: usize,
    pub tokens_checked: usize,
    pub nll_positions: usize,
    pub mean_kl_div: f64,
    pub max_kl_div: f64,
    pub fp32_ppl: f64,
    pub quant_ppl: f64,
    pub ppl_delta_pct: f64,
    pub top1_matches: usize,
    pub top1_pct: f64,
    pub mean_logit_cosine: f64,
    pub min_logit_cosine: f64,
    pub rmse: f64,
}

pub(crate) fn nll_for_target(logits: &[f32], target_id: usize) -> f64 {
    if logits.is_empty() || target_id >= logits.len() {
        return 0.0;
    }
    let max_v = logits
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, |a, b| a.max(f64::from(b)));
    let sum_e: f64 = logits.iter().map(|&v| (f64::from(v) - max_v).p_exp()).sum();
    let log_z = max_v + sum_e.p_ln();
    (log_z - f64::from(logits[target_id])).max(0.0)
}

/// Evaluate a compiled `.n40pack` Llama/Qwen3 bundle across one or more independent causal token
/// chunks against the exact FP32 safetensors reference, streaming one layer and `<=64`-token
/// logit micro-batch at a time (`< 500 MiB` peak RAM even at 2048 tokens / 152k vocab).
pub fn eval_llm_n40pack_chunks(
    src: &dyn LlamaWeightSource,
    pack_bytes: &[u8],
    chunks: &[&[usize]],
) -> Result<LlmEvalReport> {
    let reader = N40PackReader::parse(pack_bytes).map_err(|e| EmitError::Other(e.to_string()))?;
    N40PackValidator::verify_all(&reader).map_err(|e| EmitError::Other(e.to_string()))?;

    let arch = reader
        .manifest
        .xylo_ext
        .xylo_arch
        .as_ref()
        .ok_or_else(|| EmitError::Other("n40pack missing xylo_arch".into()))?;
    let n_layers = arch.num_hidden_layers.unwrap_or(0) as usize;
    let h = arch.hidden_size.unwrap_or(0) as usize;
    let vocab = arch.vocab_size.unwrap_or(0) as usize;
    let load_host_opt = |name: &str| load_optional_pack_host_tensor(&reader, name);
    let load_host = |name: &str| -> Result<Vec<f32>> {
        load_host_opt(name)?
            .ok_or_else(|| EmitError::Other(format!("host tensor '{name}' missing")))
    };
    let hadamard_blk = load_pack_hadamard_max_block(&reader)?;
    let tokens = || chunks.iter().flat_map(|ch| ch.iter().copied());
    let mut h_sim = embed_token_rows(&load_host("embed_tokens")?, vocab, h, tokens())?;
    let cfg = src.config();
    let mut h_fp32 = embed_token_rows(
        &src.read_tensor_f32(&cfg.tkey("embed_tokens.weight"))?.1,
        cfg.vocab_size,
        cfg.hidden_size,
        tokens(),
    )?;

    let n_heads = arch.num_attention_heads.unwrap_or(1) as usize;
    let n_kv_heads = arch.num_key_value_heads.unwrap_or(n_heads as u32) as usize;
    let head_dim = arch.head_dim.unwrap_or((h / n_heads) as u32) as usize;
    let eps = arch.rms_norm_eps.unwrap_or(1e-5) as f32;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let pack_cfg: LlamaConfig = reader
        .read_entry("config.json")
        .ok()
        .and_then(|raw| std::str::from_utf8(&raw).ok().map(str::to_string))
        .and_then(|txt| LlamaConfig::from_hf_config_str(&txt, &cfg.model_name).ok())
        .unwrap_or_else(|| cfg.clone());
    scale_rows_inplace(&mut h_fp32, cfg.embedding_multiplier);
    scale_rows_inplace(&mut h_sim, pack_cfg.embedding_multiplier);
    let q_proj_dim = cfg.q_proj_out_dim();
    let pack_q_proj_dim = pack_cfg.q_proj_out_dim();
    let verbose = h >= 1024;

    let chunk_lens: Vec<usize> = chunks.iter().map(|c| c.len()).collect();
    let total_tok = h_sim.len();

    let fp32_final_norm = adjust_zero_centered(
        src.read_tensor_f32(&cfg.final_norm_key(src))?.1,
        cfg.zero_centered_norm,
    );
    let fp32_num_loops = cfg.num_loops.max(1);

    // Pass 1: Exact FP32 reference hidden states (layer-by-layer streaming, batched matmuls)
    for loop_idx in 0..fp32_num_loops {
        for l in 0..n_layers {
            let is_short_conv = cfg.is_short_conv_layer(l);
            let is_gdn = cfg.is_linear_attn_layer(l);
            if verbose {
                eprintln!(
                    "  [eval-fp32] loop {loop_idx}/{fp32_num_loops} layer {l:02}/{n_layers:02} ({}, {total_tok} tokens)...",
                    if is_short_conv {
                        "conv"
                    } else if is_gdn {
                        "gdn"
                    } else if cfg.is_sliding_attn_layer(l) {
                        "swa"
                    } else {
                        "attn"
                    }
                );
            }
            let in_ln = adjust_zero_centered(
                src.read_tensor_f32(&cfg.in_ln_key(src, l))?.1,
                cfg.zero_centered_norm,
            );
            let post_op_norm = src
                .read_optional_tensor_f32(
                    &cfg.tkey(&format!("layers.{l}.post_operator_norm.weight")),
                )?
                .map(|(_, v)| adjust_zero_centered(v, cfg.zero_centered_norm));
            let post_ln = adjust_zero_centered(
                src.read_tensor_f32(&cfg.post_ln_key(src, l))?.1,
                cfg.zero_centered_norm,
            );
            let post_ffn_norm = src
                .read_optional_tensor_f32(&cfg.tkey(&format!("layers.{l}.post_ffn_norm.weight")))?
                .map(|(_, v)| adjust_zero_centered(v, cfg.zero_centered_norm));
            let (_, gw) = src.read_tensor_f32(&cfg.mlp_gate_key(src, l))?;
            let (_, uw) = src.read_tensor_f32(&cfg.mlp_up_key(src, l))?;
            let (_, dw) = src.read_tensor_f32(&cfg.mlp_down_key(src, l))?;

            let xns: Vec<Vec<f32>> = h_fp32
                .iter()
                .map(|hv| rms_norm_f32(hv, &in_ln, cfg.rms_norm_eps))
                .collect();

            if is_short_conv {
                let conv_k = cfg.conv_l_cache.max(1);
                let (_, in_w) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.conv.in_proj.weight")))?;
                let (_, conv_w) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.conv.conv.weight")))?;
                let (_, out_w) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.conv.out_proj.weight")))?;
                let bcx = matmul_batch_f32(&xns, &in_w, 3 * cfg.hidden_size, cfg.hidden_size);
                let mut attns = Vec::with_capacity(total_tok);
                let mut cursor = 0usize;
                for &clen in &chunk_lens {
                    attns.extend(short_conv_chunk_f32(
                        &bcx[cursor..cursor + clen],
                        &conv_w,
                        cfg.hidden_size,
                        conv_k,
                    ));
                    cursor += clen;
                }
                let os = matmul_batch_f32(&attns, &out_w, cfg.hidden_size, cfg.hidden_size);
                add_post_norm_residual_rows(
                    &mut h_fp32,
                    &os,
                    post_op_norm.as_deref(),
                    cfg.rms_norm_eps,
                    cfg.residual_multiplier,
                );
            } else if is_gdn {
                let conv_dim = cfg.gdn_qkv_dim();
                let val_dim = cfg.gdn_val_dim();
                let hv = cfg.linear_num_value_heads;
                let (_, qkv_w) = src.read_tensor_f32(
                    &cfg.tkey(&format!("layers.{l}.linear_attn.in_proj_qkv.weight")),
                )?;
                let (_, z_w) = src.read_tensor_f32(
                    &cfg.tkey(&format!("layers.{l}.linear_attn.in_proj_z.weight")),
                )?;
                let (_, a_w) = src.read_tensor_f32(
                    &cfg.tkey(&format!("layers.{l}.linear_attn.in_proj_a.weight")),
                )?;
                let (_, b_w) = src.read_tensor_f32(
                    &cfg.tkey(&format!("layers.{l}.linear_attn.in_proj_b.weight")),
                )?;
                let (_, conv_w) = src
                    .read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.conv1d.weight")))?;
                let (_, a_log) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.A_log")))?;
                let (_, dt_bias) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.dt_bias")))?;
                let (_, gdn_norm) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.norm.weight")))?;
                let (_, out_w) = src.read_tensor_f32(
                    &cfg.tkey(&format!("layers.{l}.linear_attn.out_proj.weight")),
                )?;

                let qkv_raw = matmul_batch_f32(&xns, &qkv_w, conv_dim, cfg.hidden_size);
                let zs = matmul_batch_f32(&xns, &z_w, val_dim, cfg.hidden_size);
                let as_ = matmul_batch_f32(&xns, &a_w, hv, cfg.hidden_size);
                let bs_ = matmul_batch_f32(&xns, &b_w, hv, cfg.hidden_size);

                let mut attns = Vec::with_capacity(total_tok);
                let mut cursor = 0usize;
                for &clen in &chunk_lens {
                    let c_out = gdn_chunk_f32(
                        &qkv_raw[cursor..cursor + clen],
                        &zs[cursor..cursor + clen],
                        &as_[cursor..cursor + clen],
                        &bs_[cursor..cursor + clen],
                        &conv_w,
                        &a_log,
                        &dt_bias,
                        &gdn_norm,
                        cfg.linear_num_key_heads,
                        hv,
                        cfg.linear_key_head_dim,
                        cfg.linear_value_head_dim,
                        cfg.linear_conv_kernel_dim,
                        cfg.rms_norm_eps,
                    );
                    attns.extend(c_out);
                    cursor += clen;
                }
                let os = matmul_batch_f32(&attns, &out_w, cfg.hidden_size, val_dim);
                add_residual_rows(&mut h_fp32, &os, cfg.residual_multiplier);
            } else {
                let (_, qw) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.self_attn.q_proj.weight")))?;
                let (_, kw) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.self_attn.k_proj.weight")))?;
                let (_, vw) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.self_attn.v_proj.weight")))?;
                let q_bias = src
                    .read_optional_tensor_f32(
                        &cfg.tkey(&format!("layers.{l}.self_attn.q_proj.bias")),
                    )?
                    .map(|(_, v)| v);
                let k_bias = src
                    .read_optional_tensor_f32(
                        &cfg.tkey(&format!("layers.{l}.self_attn.k_proj.bias")),
                    )?
                    .map(|(_, v)| v);
                let v_bias = src
                    .read_optional_tensor_f32(
                        &cfg.tkey(&format!("layers.{l}.self_attn.v_proj.bias")),
                    )?
                    .map(|(_, v)| v);
                let q_norm = src
                    .read_optional_tensor_f32(&cfg.q_norm_key(src, l))?
                    .map(|(_, v)| adjust_zero_centered(v, cfg.zero_centered_norm));
                let k_norm = src
                    .read_optional_tensor_f32(&cfg.k_norm_key(src, l))?
                    .map(|(_, v)| adjust_zero_centered(v, cfg.zero_centered_norm));
                let head_gate = src
                    .read_optional_tensor_f32(
                        &cfg.tkey(&format!("layers.{l}.self_attn.gate_proj.weight")),
                    )?
                    .map(|(_, v)| v);
                let (_, ow) = src.read_tensor_f32(&cfg.o_proj_key(src, l))?;
                let sw = cfg.sliding_window_for_layer(l);

                let qs = matmul_batch_f32(&xns, &qw, q_proj_dim, cfg.hidden_size);
                let ks = matmul_batch_f32(&xns, &kw, kv_dim, cfg.hidden_size);
                let vs = matmul_batch_f32(&xns, &vw, kv_dim, cfg.hidden_size);

                let mut attns = Vec::with_capacity(total_tok);
                let mut cursor = 0usize;
                for &clen in &chunk_lens {
                    let mut k_cache: Vec<Vec<f32>> = Vec::with_capacity(clen);
                    let mut v_cache: Vec<Vec<f32>> = Vec::with_capacity(clen);
                    for pos in 0..clen {
                        let idx = cursor + pos;
                        let mut q_raw = qs[idx].clone();
                        let mut k = ks[idx].clone();
                        let mut v = vs[idx].clone();
                        add_bias_inplace(&mut q_raw, q_bias.as_deref());
                        add_bias_inplace(&mut k, k_bias.as_deref());
                        add_bias_inplace(&mut v, v_bias.as_deref());
                        let (mut q, gate_opt) = if cfg.attn_output_gate {
                            let (qq, gg) =
                                split_q_gate_f32(&q_raw, cfg.num_attention_heads, cfg.head_dim);
                            (qq, Some(gg))
                        } else {
                            (q_raw, None)
                        };
                        if let Some(ref qn) = q_norm {
                            rms_norm_heads_inplace(&mut q, qn, cfg.rms_norm_eps);
                        }
                        if let Some(ref kn) = k_norm {
                            rms_norm_heads_inplace(&mut k, kn, cfg.rms_norm_eps);
                        }
                        rope_inplace_for_layer(&mut q, cfg, l, pos);
                        rope_inplace_for_layer(&mut k, cfg, l, pos);
                        k_cache.push(k);
                        v_cache.push(v);
                        let mut attn = attention_step_f32_windowed(
                            &q,
                            &k_cache,
                            &v_cache,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            cfg.attn_scale(),
                            sw,
                        );
                        if let Some(ref gate) = gate_opt {
                            apply_sigmoid_gate_inplace(&mut attn, gate);
                        }
                        if let Some(ref hg) = head_gate {
                            apply_head_gate_inplace(
                                &mut attn,
                                &xns[idx],
                                hg,
                                cfg.num_attention_heads,
                                cfg.head_dim,
                            );
                        }
                        attns.push(attn);
                    }
                    cursor += clen;
                }
                let os = matmul_batch_f32(&attns, &ow, cfg.hidden_size, q_dim);
                add_post_norm_residual_rows(
                    &mut h_fp32,
                    &os,
                    post_op_norm.as_deref(),
                    cfg.rms_norm_eps,
                    cfg.residual_multiplier,
                );
            }
            let xn2s: Vec<Vec<f32>> = h_fp32
                .iter()
                .map(|hv| rms_norm_f32(hv, &post_ln, cfg.rms_norm_eps))
                .collect();
            let gs = matmul_batch_f32(&xn2s, &gw, cfg.intermediate_size, cfg.hidden_size);
            let us = matmul_batch_f32(&xn2s, &uw, cfg.intermediate_size, cfg.hidden_size);
            let sws: Vec<Vec<f32>> = gs
                .iter()
                .zip(us.iter())
                .map(|(g, u)| swiglu_f32(g, u))
                .collect();
            let ds = matmul_batch_f32(&sws, &dw, cfg.hidden_size, cfg.intermediate_size);
            add_post_norm_residual_rows(
                &mut h_fp32,
                &ds,
                post_ffn_norm.as_deref(),
                cfg.rms_norm_eps,
                cfg.residual_multiplier,
            );
        }
        if loop_idx + 1 < fp32_num_loops && !cfg.skip_loop_final_norm {
            for hv in &mut h_fp32 {
                *hv = rms_norm_f32(hv, &fp32_final_norm, cfg.rms_norm_eps);
            }
        }
    }

    // Pass 2: Packed .n40pack PCIe NPU card hardware-sim hidden states (bit-exact with simulate_n40)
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

    let sim_final_norm = load_host("final_norm")?;
    let sim_loop_final_norm = load_host_opt("loop_final_norm")?;
    let sim_num_loops = pack_cfg.num_loops.max(1);

    for loop_idx in 0..sim_num_loops {
        for l in 0..n_layers {
            let is_short_conv = pack_cfg.is_short_conv_layer(l);
            let is_gdn = pack_cfg.is_linear_attn_layer(l);
            if verbose {
                eprintln!(
                    "  [eval-sim ] loop {loop_idx}/{sim_num_loops} layer {l:02}/{n_layers:02} ({}, {total_tok} tokens)...",
                    if is_short_conv {
                        "conv"
                    } else if is_gdn {
                        "gdn"
                    } else if pack_cfg.is_sliding_attn_layer(l) {
                        "swa"
                    } else {
                        "attn"
                    }
                );
            }
            let in_ln = load_host(&format!("layer_{l:02}_input_layernorm"))?;
            let post_op_norm = load_host_opt(&format!("layer_{l:02}_post_operator_norm"))?;
            let post_ln = load_host(&format!("layer_{l:02}_post_attention_layernorm"))?;
            let post_ffn_norm = load_host_opt(&format!("layer_{l:02}_post_ffn_norm"))?;
            let o_smooth_inv = load_host_opt(&format!("layer_{l:02}_o_in_smooth_inv"))?;
            let d_smooth_inv = load_host_opt(&format!("layer_{l:02}_down_in_smooth_inv"))?;

            let xns_raw: Vec<Vec<f32>> = h_sim
                .iter()
                .map(|hv| rms_norm_f32(hv, &in_ln, eps))
                .collect();
            let mut xns = xns_raw.clone();
            if hadamard_blk > 1 {
                for x in &mut xns {
                    fwht_blocks_inplace(x, hadamard_blk);
                }
            }

            if is_short_conv {
                let conv_k = pack_cfg.conv_l_cache.max(1);
                let conv_w = load_host(&format!("layer_{l:02}_conv_kernel"))?;
                let in_s = load_proj_shards(&format!("layer_{l:02}_conv_in_proj"))?;
                let bcx = run_shards_batch(&in_s, &xns)?;
                let mut attns = Vec::with_capacity(total_tok);
                let mut cursor = 0usize;
                for &clen in &chunk_lens {
                    let mut c_out =
                        short_conv_chunk_f32(&bcx[cursor..cursor + clen], &conv_w, h, conv_k);
                    for attn in &mut c_out {
                        if hadamard_blk > 1 {
                            fwht_blocks_inplace(attn, hadamard_blk);
                        }
                        if let Some(ref inv) = o_smooth_inv {
                            for (a, &s) in attn.iter_mut().zip(inv.iter()) {
                                *a *= s;
                            }
                        }
                    }
                    attns.extend(c_out);
                    cursor += clen;
                }
                let out_s = load_proj_shards(&format!("layer_{l:02}_conv_out_proj"))?;
                let os = run_shards_batch(&out_s, &attns)?;
                add_post_norm_residual_rows(
                    &mut h_sim,
                    &os,
                    post_op_norm.as_deref(),
                    eps,
                    pack_cfg.residual_multiplier,
                );
            } else if is_gdn {
                let conv_dim = pack_cfg.gdn_qkv_dim();
                let val_dim = pack_cfg.gdn_val_dim();
                let hv = pack_cfg.linear_num_value_heads;
                let a_w = load_host(&format!("layer_{l:02}_gdn_in_proj_a"))?;
                let b_w = load_host(&format!("layer_{l:02}_gdn_in_proj_b"))?;
                let conv_w = load_host(&format!("layer_{l:02}_gdn_conv1d"))?;
                let a_log = load_host(&format!("layer_{l:02}_gdn_a_log"))?;
                let dt_bias = load_host(&format!("layer_{l:02}_gdn_dt_bias"))?;
                let gdn_norm = load_host(&format!("layer_{l:02}_gdn_norm"))?;

                let as_ = matmul_batch_f32(&xns_raw, &a_w, hv, h);
                let bs_ = matmul_batch_f32(&xns_raw, &b_w, hv, h);
                let (qkv_raw, zs) =
                    if let Ok(in_s) = load_proj_shards(&format!("layer_{l:02}_gdn_in_proj")) {
                        let all = run_shards_batch(&in_s, &xns)?;
                        let mut qkvs = Vec::with_capacity(total_tok);
                        let mut zs = Vec::with_capacity(total_tok);
                        for row in all {
                            qkvs.push(row[..conv_dim].to_vec());
                            zs.push(row[conv_dim..conv_dim + val_dim].to_vec());
                        }
                        (qkvs, zs)
                    } else {
                        let qkv_s = load_proj_shards(&format!("layer_{l:02}_gdn_qkv_proj"))?;
                        let z_s = load_proj_shards(&format!("layer_{l:02}_gdn_z_proj"))?;
                        (
                            run_shards_batch(&qkv_s, &xns)?,
                            run_shards_batch(&z_s, &xns)?,
                        )
                    };

                let mut attns = Vec::with_capacity(total_tok);
                let mut cursor = 0usize;
                for &clen in &chunk_lens {
                    let mut c_out = gdn_chunk_f32(
                        &qkv_raw[cursor..cursor + clen],
                        &zs[cursor..cursor + clen],
                        &as_[cursor..cursor + clen],
                        &bs_[cursor..cursor + clen],
                        &conv_w,
                        &a_log,
                        &dt_bias,
                        &gdn_norm,
                        pack_cfg.linear_num_key_heads,
                        hv,
                        pack_cfg.linear_key_head_dim,
                        pack_cfg.linear_value_head_dim,
                        pack_cfg.linear_conv_kernel_dim,
                        eps,
                    );
                    for attn in &mut c_out {
                        if hadamard_blk > 1 {
                            fwht_blocks_inplace(attn, hadamard_blk);
                        }
                        if let Some(ref inv) = o_smooth_inv {
                            for (a, &s) in attn.iter_mut().zip(inv.iter()) {
                                *a *= s;
                            }
                        }
                    }
                    attns.extend(c_out);
                    cursor += clen;
                }
                let o_s = load_proj_shards(&format!("layer_{l:02}_gdn_out_proj"))?;
                let os = run_shards_batch(&o_s, &attns)?;
                for (hv_state, ov) in h_sim.iter_mut().zip(os.iter()) {
                    for (a, &b) in hv_state.iter_mut().zip(ov.iter()) {
                        *a += b;
                    }
                }
            } else {
                let q_bias = load_host_opt(&format!("layer_{l:02}_q_bias"))?;
                let k_bias = load_host_opt(&format!("layer_{l:02}_k_bias"))?;
                let v_bias = load_host_opt(&format!("layer_{l:02}_v_bias"))?;
                let q_norm = load_host_opt(&format!("layer_{l:02}_q_norm"))?;
                let k_norm = load_host_opt(&format!("layer_{l:02}_k_norm"))?;
                let head_gate = load_host_opt(&format!("layer_{l:02}_attn_head_gate"))?;
                let sw = pack_cfg.sliding_window_for_layer(l);
                let (qs, ks, vs) = if let Ok(qkv_s) =
                    load_proj_shards(&format!("layer_{l:02}_qkv_proj"))
                {
                    let qkvs = run_shards_batch(&qkv_s, &xns)?;
                    let mut qs = Vec::with_capacity(total_tok);
                    let mut ks = Vec::with_capacity(total_tok);
                    let mut vs = Vec::with_capacity(total_tok);
                    for qkv in qkvs {
                        qs.push(qkv[..pack_q_proj_dim].to_vec());
                        ks.push(qkv[pack_q_proj_dim..pack_q_proj_dim + kv_dim].to_vec());
                        vs.push(
                            qkv[pack_q_proj_dim + kv_dim..pack_q_proj_dim + 2 * kv_dim].to_vec(),
                        );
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

                let mut attns = Vec::with_capacity(total_tok);
                let mut cursor = 0usize;
                for &clen in &chunk_lens {
                    let mut k_cache: Vec<Vec<f32>> = Vec::with_capacity(clen);
                    let mut v_cache: Vec<Vec<f32>> = Vec::with_capacity(clen);
                    for pos in 0..clen {
                        let idx = cursor + pos;
                        let mut q_raw = qs[idx].clone();
                        let mut k = ks[idx].clone();
                        let mut v = vs[idx].clone();
                        add_bias_inplace(&mut q_raw, q_bias.as_deref());
                        add_bias_inplace(&mut k, k_bias.as_deref());
                        add_bias_inplace(&mut v, v_bias.as_deref());
                        let (mut q, gate_opt) = if pack_cfg.attn_output_gate {
                            let (qq, gg) = split_q_gate_f32(&q_raw, n_heads, head_dim);
                            (qq, Some(gg))
                        } else {
                            (q_raw, None)
                        };
                        if let Some(ref qn) = q_norm {
                            rms_norm_heads_inplace(&mut q, qn, eps);
                        }
                        if let Some(ref kn) = k_norm {
                            rms_norm_heads_inplace(&mut k, kn, eps);
                        }
                        rope_inplace_for_layer(&mut q, &pack_cfg, l, pos);
                        rope_inplace_for_layer(&mut k, &pack_cfg, l, pos);
                        k_cache.push(k);
                        v_cache.push(v);
                        let mut attn = attention_step_f32_windowed(
                            &q,
                            &k_cache,
                            &v_cache,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            pack_cfg.attn_scale(),
                            sw,
                        );
                        if let Some(ref gate) = gate_opt {
                            apply_sigmoid_gate_inplace(&mut attn, gate);
                        }
                        if let Some(ref hg) = head_gate {
                            apply_head_gate_inplace(
                                &mut attn,
                                &xns_raw[idx],
                                hg,
                                n_heads,
                                head_dim,
                            );
                        }
                        if hadamard_blk > 1 {
                            fwht_blocks_inplace(&mut attn, hadamard_blk);
                        }
                        if let Some(ref inv) = o_smooth_inv {
                            for (a, &s) in attn.iter_mut().zip(inv.iter()) {
                                *a *= s;
                            }
                        }
                        attns.push(attn);
                    }
                    cursor += clen;
                }
                let o_s = load_proj_shards(&format!("layer_{l:02}_o_proj"))?;
                let os = run_shards_batch(&o_s, &attns)?;
                add_post_norm_residual_rows(
                    &mut h_sim,
                    &os,
                    post_op_norm.as_deref(),
                    eps,
                    pack_cfg.residual_multiplier,
                );
            }

            let mut xn2s: Vec<Vec<f32>> = h_sim
                .iter()
                .map(|hv| rms_norm_f32(hv, &post_ln, eps))
                .collect();
            if hadamard_blk > 1 {
                for x in &mut xn2s {
                    fwht_blocks_inplace(x, hadamard_blk);
                }
            }
            let (gs, us) = if let Ok(gu_s) = load_proj_shards(&format!("layer_{l:02}_gate_up_proj"))
            {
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
            let mut sws: Vec<Vec<f32>> = gs
                .iter()
                .zip(us.iter())
                .map(|(g, u)| swiglu_f32(g, u))
                .collect();
            if hadamard_blk > 1 {
                for sw in &mut sws {
                    fwht_blocks_inplace(sw, hadamard_blk);
                }
            }
            if let Some(ref inv) = d_smooth_inv {
                for sw in &mut sws {
                    for (a, &s) in sw.iter_mut().zip(inv.iter()) {
                        *a *= s;
                    }
                }
            }
            let d_s = load_proj_shards(&format!("layer_{l:02}_down_proj"))?;
            let ds = run_shards_batch(&d_s, &sws)?;
            add_post_norm_residual_rows(
                &mut h_sim,
                &ds,
                post_ffn_norm.as_deref(),
                eps,
                pack_cfg.residual_multiplier,
            );
        }
        if loop_idx + 1 < sim_num_loops && !pack_cfg.skip_loop_final_norm {
            let lnorm = sim_loop_final_norm.as_deref().unwrap_or(&sim_final_norm);
            for hv in &mut h_sim {
                *hv = rms_norm_f32(hv, lnorm, eps);
            }
        }
    }

    // Final norm + streamed <=64-token lm_head scoring (FP32 vs packed PCIe NPU card hardware-sim)
    let (_, fp32_lm_w) = if cfg.tie_word_embeddings {
        src.read_tensor_f32(&cfg.tkey("embed_tokens.weight"))?
    } else {
        src.read_tensor_f32("lm_head.weight")?
    };
    let sim_lm_s = load_proj_shards("lm_head")?;

    let mut kl_sum = 0.0f64;
    let mut kl_max = 0.0f64;
    let mut cos_sum = 0.0f64;
    let mut cos_min = f64::INFINITY;
    let mut top1_matches = 0usize;
    let mut sq_err = 0.0f64;
    let mut elem_cnt = 0usize;
    let mut fp32_nll_sum = 0.0f64;
    let mut sim_nll_sum = 0.0f64;
    let mut nll_positions = 0usize;

    let mut cursor = 0usize;
    for ch in chunks {
        let clen = ch.len();
        let mut pos = 0usize;
        while pos < clen {
            let b_end = (pos + 64).min(clen);
            let fp32_xns: Vec<Vec<f32>> = (pos..b_end)
                .map(|p| rms_norm_f32(&h_fp32[cursor + p], &fp32_final_norm, cfg.rms_norm_eps))
                .collect();
            let mut sim_xns: Vec<Vec<f32>> = (pos..b_end)
                .map(|p| rms_norm_f32(&h_sim[cursor + p], &sim_final_norm, eps))
                .collect();
            if hadamard_blk > 1 {
                for x in &mut sim_xns {
                    fwht_blocks_inplace(x, hadamard_blk);
                }
            }
            let mut fp32_logits =
                matmul_batch_f32(&fp32_xns, &fp32_lm_w, cfg.vocab_size, cfg.hidden_size);
            scale_rows_inplace(&mut fp32_logits, cfg.logits_scaling.recip());
            let mut sim_logits = run_shards_batch(&sim_lm_s, &sim_xns)?;
            scale_rows_inplace(&mut sim_logits, pack_cfg.logits_scaling.recip());
            for (local_i, (ref_l, sim_l)) in fp32_logits.iter().zip(sim_logits.iter()).enumerate() {
                let p_idx = pos + local_i;
                let cos = cosine_f32(ref_l, sim_l);
                let kl = kl_divergence_logits(ref_l, sim_l);
                cos_sum += cos;
                cos_min = cos_min.min(cos);
                kl_sum += kl;
                kl_max = kl_max.max(kl);
                if argmax_f32(ref_l) == argmax_f32(sim_l) {
                    top1_matches += 1;
                }
                for (&a, &b) in ref_l.iter().zip(sim_l.iter()) {
                    let d = f64::from(a - b);
                    sq_err += d * d;
                    elem_cnt += 1;
                }
                if p_idx + 1 < clen {
                    let target = ch[p_idx + 1];
                    fp32_nll_sum += nll_for_target(ref_l, target);
                    sim_nll_sum += nll_for_target(sim_l, target);
                    nll_positions += 1;
                }
            }
            pos = b_end;
        }
        cursor += clen;
    }

    let denom = total_tok.max(1) as f64;
    let fp32_ppl = if nll_positions > 0 {
        (fp32_nll_sum / nll_positions as f64).p_exp()
    } else {
        0.0
    };
    let quant_ppl = if nll_positions > 0 {
        (sim_nll_sum / nll_positions as f64).p_exp()
    } else {
        0.0
    };
    let ppl_delta_pct = if fp32_ppl > 0.0 {
        ((quant_ppl - fp32_ppl) / fp32_ppl) * 100.0
    } else {
        0.0
    };
    Ok(LlmEvalReport {
        chunks_checked: chunks.len(),
        tokens_checked: total_tok,
        nll_positions,
        mean_kl_div: kl_sum / denom,
        max_kl_div: kl_max,
        fp32_ppl,
        quant_ppl,
        ppl_delta_pct,
        top1_matches,
        top1_pct: 100.0 * (top1_matches as f64) / denom,
        mean_logit_cosine: cos_sum / denom,
        min_logit_cosine: if total_tok > 0 { cos_min } else { 0.0 },
        rmse: (sq_err / (elem_cnt.max(1) as f64)).sqrt(),
    })
}

/// Execute a compiled `.n40pack` Llama/Qwen3 bundle end-to-end on CPU by running every NPU `.n40`
/// subgraph through `n40c_emit::simulate_n40` (exercising the real packed `0xFF4C` W2/W4/W8 weights
/// and `0xFF44` post-MAC stripes!) and comparing logits against the exact FP32 reference.
pub fn verify_llama_n40pack(
    src: &dyn LlamaWeightSource,
    pack_bytes: &[u8],
    token_ids: &[usize],
) -> Result<LlmVerifyReport> {
    use crate::sim::SimShard;

    let reader = N40PackReader::parse(pack_bytes).map_err(|e| EmitError::Other(e.to_string()))?;
    N40PackValidator::verify_all(&reader).map_err(|e| EmitError::Other(e.to_string()))?;

    let arch = reader
        .manifest
        .xylo_ext
        .xylo_arch
        .as_ref()
        .ok_or_else(|| EmitError::Other("n40pack missing xylo_arch".into()))?;
    let n_layers = arch.num_hidden_layers.unwrap_or(0) as usize;
    let h = arch.hidden_size.unwrap_or(0) as usize;
    let vocab = arch.vocab_size.unwrap_or(0) as usize;
    let load_host_opt = |name: &str| load_optional_pack_host_tensor(&reader, name);
    let load_host = |name: &str| -> Result<Vec<f32>> {
        load_host_opt(name)?
            .ok_or_else(|| EmitError::Other(format!("host tensor '{name}' missing")))
    };
    let hadamard_blk = load_pack_hadamard_max_block(&reader)?;
    let mut h_states = embed_token_rows(
        &load_host("embed_tokens")?,
        vocab,
        h,
        token_ids.iter().copied(),
    )?;

    let n_heads = arch.num_attention_heads.unwrap_or(1) as usize;
    let n_kv_heads = arch.num_key_value_heads.unwrap_or(n_heads as u32) as usize;
    let head_dim = arch.head_dim.unwrap_or((h / n_heads) as u32) as usize;
    let eps = arch.rms_norm_eps.unwrap_or(1e-5) as f32;

    let (ref_logits, _) = forward_llama_fp32_with_calib(src, token_ids, Some(n_layers))?;

    let load_shard = |name: &str| -> Result<SimShard> {
        let raw = reader
            .read_entry(name)
            .map_err(|e| EmitError::Other(e.to_string()))?;
        let n40 =
            N40File::parse(&raw).map_err(|e| EmitError::Other(format!("parsing {name}: {e}")))?;
        let check = Stage::ProgramCheck.start();
        let cached = CachedNpu40Linear::from_n40(&n40);
        check.finish_with(|| {
            n40.bundles
                .iter()
                .flat_map(|bundle| &bundle.blobs)
                .map(|blob| blob.data.len())
                .sum()
        });
        Ok(match cached {
            Ok(lin) => SimShard::Fast(lin),
            Err(_) => SimShard::Fallback(n40),
        })
    };
    let load_proj_shards = |base: &str| -> Result<Vec<SimShard>> {
        let single = format!("{base}.n40");
        if reader.manifest.entries.iter().any(|e| e.name == single) {
            return Ok(vec![load_shard(&single)?]);
        }
        let mut out = Vec::new();
        for si in 0..64 {
            let name = format!("{base}_s{si}.n40");
            if !reader.manifest.entries.iter().any(|e| e.name == name) {
                break;
            }
            out.push(load_shard(&name)?);
        }
        if out.is_empty() {
            return Err(EmitError::Other(format!("projection '{base}' missing")));
        }
        Ok(out)
    };

    // Per-token homogeneous dynamic activation scaling (supports A8/A16/O8/O16 via CachedNpu40Linear).
    let run_proj_dynamic = |shards: &[SimShard], inp: &[f32]| -> Result<Vec<f32>> {
        let mut combined = Vec::new();
        for shard in shards {
            let n40 = match shard {
                SimShard::Fast(lin) => {
                    let out = lin.run_batch_dynamic(&[inp.to_vec()]);
                    combined.extend_from_slice(&out[0]);
                    continue;
                }
                SimShard::Fallback(n40) => n40,
            };
            let in_scale = n40.bundles[0].inputs[0]
                .scales
                .first()
                .copied()
                .unwrap_or(1.0);
            let amax = inp.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let dyn_in = (amax / 127.0).max(1e-7);
            let ratio = in_scale / dyn_in;
            let scaled_in: Vec<f32> = inp.iter().map(|&v| v * ratio).collect();
            let t = TensorF32 {
                shape: vec![1, inp.len()],
                data: scaled_in,
            };
            let mut out = simulate_n40(n40, &t).map_err(EmitError::Other)?;
            let inv_ratio = dyn_in / in_scale.max(1e-12);
            for v in &mut out.data {
                *v *= inv_ratio;
            }
            combined.extend_from_slice(&out.data);
        }
        Ok(combined)
    };

    let pack_cfg: LlamaConfig = reader
        .read_entry("config.json")
        .ok()
        .and_then(|raw| std::str::from_utf8(&raw).ok().map(str::to_string))
        .and_then(|txt| LlamaConfig::from_hf_config_str(&txt, &src.config().model_name).ok())
        .unwrap_or_else(|| src.config().clone());
    scale_rows_inplace(&mut h_states, pack_cfg.embedding_multiplier);
    let q_proj_dim = pack_cfg.q_proj_out_dim();
    let kv_dim = n_kv_heads * head_dim;
    let final_norm = load_host("final_norm")?;
    let loop_final_norm = load_host_opt("loop_final_norm")?;
    let num_loops = pack_cfg.num_loops.max(1);
    for loop_idx in 0..num_loops {
        for l in 0..n_layers {
            let is_short_conv = pack_cfg.is_short_conv_layer(l);
            let is_gdn = pack_cfg.is_linear_attn_layer(l);
            let in_ln = load_host(&format!("layer_{l:02}_input_layernorm"))?;
            let post_op_norm = load_host_opt(&format!("layer_{l:02}_post_operator_norm"))?;
            let post_ln = load_host(&format!("layer_{l:02}_post_attention_layernorm"))?;
            let post_ffn_norm = load_host_opt(&format!("layer_{l:02}_post_ffn_norm"))?;
            let o_smooth_inv = load_host_opt(&format!("layer_{l:02}_o_in_smooth_inv"))?;
            let d_smooth_inv = load_host_opt(&format!("layer_{l:02}_down_in_smooth_inv"))?;

            if is_short_conv {
                let conv_k = pack_cfg.conv_l_cache.max(1);
                let conv_w = load_host(&format!("layer_{l:02}_conv_kernel"))?;
                let in_n40 = load_proj_shards(&format!("layer_{l:02}_conv_in_proj"))?;
                let out_n40 = load_proj_shards(&format!("layer_{l:02}_conv_out_proj"))?;
                let mut bcx = Vec::with_capacity(h_states.len());
                for h_vec in &h_states {
                    let mut xn = rms_norm_f32(h_vec, &in_ln, eps);
                    if hadamard_blk > 1 {
                        fwht_blocks_inplace(&mut xn, hadamard_blk);
                    }
                    bcx.push(run_proj_dynamic(&in_n40, &xn)?);
                }
                let attns = short_conv_chunk_f32(&bcx, &conv_w, h, conv_k);
                for (h_vec, mut attn) in h_states.iter_mut().zip(attns) {
                    if hadamard_blk > 1 {
                        fwht_blocks_inplace(&mut attn, hadamard_blk);
                    }
                    if let Some(ref inv) = o_smooth_inv {
                        for (a, &s) in attn.iter_mut().zip(inv.iter()) {
                            *a *= s;
                        }
                    }
                    let mut o_out = run_proj_dynamic(&out_n40, &attn)?;
                    if let Some(ref pn) = post_op_norm {
                        o_out = rms_norm_f32(&o_out, pn, eps);
                    }
                    for i in 0..h {
                        h_vec[i] += o_out[i] * pack_cfg.residual_multiplier;
                    }
                }
            } else if is_gdn {
                let conv_dim = pack_cfg.gdn_qkv_dim();
                let val_dim = pack_cfg.gdn_val_dim();
                let hv = pack_cfg.linear_num_value_heads;
                let a_w = load_host(&format!("layer_{l:02}_gdn_in_proj_a"))?;
                let b_w = load_host(&format!("layer_{l:02}_gdn_in_proj_b"))?;
                let conv_w = load_host(&format!("layer_{l:02}_gdn_conv1d"))?;
                let a_log = load_host(&format!("layer_{l:02}_gdn_a_log"))?;
                let dt_bias = load_host(&format!("layer_{l:02}_gdn_dt_bias"))?;
                let gdn_norm = load_host(&format!("layer_{l:02}_gdn_norm"))?;
                let gdn_in_n40 = load_proj_shards(&format!("layer_{l:02}_gdn_in_proj")).ok();
                let (gdn_qkv_n40, gdn_z_n40) = if gdn_in_n40.is_some() {
                    (Vec::new(), Vec::new())
                } else {
                    (
                        load_proj_shards(&format!("layer_{l:02}_gdn_qkv_proj"))?,
                        load_proj_shards(&format!("layer_{l:02}_gdn_z_proj"))?,
                    )
                };
                let gdn_o_n40 = load_proj_shards(&format!("layer_{l:02}_gdn_out_proj"))?;

                let mut qkv_raw = Vec::with_capacity(h_states.len());
                let mut zs = Vec::with_capacity(h_states.len());
                let mut as_ = Vec::with_capacity(h_states.len());
                let mut bs_ = Vec::with_capacity(h_states.len());
                for h_vec in &h_states {
                    let xn_raw = rms_norm_f32(h_vec, &in_ln, eps);
                    as_.push(matvec_f32(&xn_raw, &a_w, hv, h));
                    bs_.push(matvec_f32(&xn_raw, &b_w, hv, h));
                    let mut xn = xn_raw;
                    if hadamard_blk > 1 {
                        fwht_blocks_inplace(&mut xn, hadamard_blk);
                    }
                    if let Some(ref in_s) = gdn_in_n40 {
                        let row = run_proj_dynamic(in_s, &xn)?;
                        qkv_raw.push(row[..conv_dim].to_vec());
                        zs.push(row[conv_dim..conv_dim + val_dim].to_vec());
                    } else {
                        qkv_raw.push(run_proj_dynamic(&gdn_qkv_n40, &xn)?);
                        zs.push(run_proj_dynamic(&gdn_z_n40, &xn)?);
                    }
                }
                let attns = gdn_chunk_f32(
                    &qkv_raw,
                    &zs,
                    &as_,
                    &bs_,
                    &conv_w,
                    &a_log,
                    &dt_bias,
                    &gdn_norm,
                    pack_cfg.linear_num_key_heads,
                    hv,
                    pack_cfg.linear_key_head_dim,
                    pack_cfg.linear_value_head_dim,
                    pack_cfg.linear_conv_kernel_dim,
                    eps,
                );
                for (h_vec, mut attn) in h_states.iter_mut().zip(attns) {
                    if hadamard_blk > 1 {
                        fwht_blocks_inplace(&mut attn, hadamard_blk);
                    }
                    if let Some(ref inv) = o_smooth_inv {
                        for (a, &s) in attn.iter_mut().zip(inv.iter()) {
                            *a *= s;
                        }
                    }
                    let o_out = run_proj_dynamic(&gdn_o_n40, &attn)?;
                    for i in 0..h {
                        h_vec[i] += o_out[i];
                    }
                }
            } else {
                let q_bias = load_host_opt(&format!("layer_{l:02}_q_bias"))?;
                let k_bias = load_host_opt(&format!("layer_{l:02}_k_bias"))?;
                let v_bias = load_host_opt(&format!("layer_{l:02}_v_bias"))?;
                let q_norm = load_host_opt(&format!("layer_{l:02}_q_norm"))?;
                let k_norm = load_host_opt(&format!("layer_{l:02}_k_norm"))?;
                let head_gate = load_host_opt(&format!("layer_{l:02}_attn_head_gate"))?;
                let sw = pack_cfg.sliding_window_for_layer(l);
                let qkv_n40 = load_proj_shards(&format!("layer_{l:02}_qkv_proj")).ok();
                let (q_n40, k_n40, v_n40) = if qkv_n40.is_some() {
                    (Vec::new(), Vec::new(), Vec::new())
                } else {
                    (
                        load_proj_shards(&format!("layer_{l:02}_q_proj"))?,
                        load_proj_shards(&format!("layer_{l:02}_k_proj"))?,
                        load_proj_shards(&format!("layer_{l:02}_v_proj"))?,
                    )
                };
                let o_n40 = load_proj_shards(&format!("layer_{l:02}_o_proj"))?;

                let mut k_cache: Vec<Vec<f32>> = Vec::with_capacity(token_ids.len());
                let mut v_cache: Vec<Vec<f32>> = Vec::with_capacity(token_ids.len());

                for (pos, h_vec) in h_states.iter_mut().enumerate() {
                    let xn_raw = rms_norm_f32(h_vec, &in_ln, eps);
                    let mut xn = xn_raw.clone();
                    if hadamard_blk > 1 {
                        fwht_blocks_inplace(&mut xn, hadamard_blk);
                    }
                    let (mut q_raw, mut k, mut v) = if let Some(ref qkv_s) = qkv_n40 {
                        let qkv = run_proj_dynamic(qkv_s, &xn)?;
                        (
                            qkv[..q_proj_dim].to_vec(),
                            qkv[q_proj_dim..q_proj_dim + kv_dim].to_vec(),
                            qkv[q_proj_dim + kv_dim..q_proj_dim + 2 * kv_dim].to_vec(),
                        )
                    } else {
                        (
                            run_proj_dynamic(&q_n40, &xn)?,
                            run_proj_dynamic(&k_n40, &xn)?,
                            run_proj_dynamic(&v_n40, &xn)?,
                        )
                    };
                    add_bias_inplace(&mut q_raw, q_bias.as_deref());
                    add_bias_inplace(&mut k, k_bias.as_deref());
                    add_bias_inplace(&mut v, v_bias.as_deref());
                    let (mut q, gate_opt) = if pack_cfg.attn_output_gate {
                        let (qq, gg) = split_q_gate_f32(&q_raw, n_heads, head_dim);
                        (qq, Some(gg))
                    } else {
                        (q_raw, None)
                    };
                    if let Some(ref qn) = q_norm {
                        rms_norm_heads_inplace(&mut q, qn, eps);
                    }
                    if let Some(ref kn) = k_norm {
                        rms_norm_heads_inplace(&mut k, kn, eps);
                    }
                    rope_inplace_for_layer(&mut q, &pack_cfg, l, pos);
                    rope_inplace_for_layer(&mut k, &pack_cfg, l, pos);
                    k_cache.push(k);
                    v_cache.push(v);

                    let mut attn = attention_step_f32_windowed(
                        &q,
                        &k_cache,
                        &v_cache,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        pack_cfg.attn_scale(),
                        sw,
                    );
                    if let Some(ref gate) = gate_opt {
                        apply_sigmoid_gate_inplace(&mut attn, gate);
                    }
                    if let Some(ref hg) = head_gate {
                        apply_head_gate_inplace(&mut attn, &xn_raw, hg, n_heads, head_dim);
                    }
                    if hadamard_blk > 1 {
                        fwht_blocks_inplace(&mut attn, hadamard_blk);
                    }
                    if let Some(ref inv) = o_smooth_inv {
                        for (a, &s) in attn.iter_mut().zip(inv.iter()) {
                            *a *= s;
                        }
                    }
                    let mut o_out = run_proj_dynamic(&o_n40, &attn)?;
                    if let Some(ref pn) = post_op_norm {
                        o_out = rms_norm_f32(&o_out, pn, eps);
                    }
                    for i in 0..h {
                        h_vec[i] += o_out[i] * pack_cfg.residual_multiplier;
                    }
                }
            }

            let gu_n40 = load_proj_shards(&format!("layer_{l:02}_gate_up_proj")).ok();
            let (g_n40, u_n40) = if gu_n40.is_some() {
                (Vec::new(), Vec::new())
            } else {
                (
                    load_proj_shards(&format!("layer_{l:02}_gate_proj"))?,
                    load_proj_shards(&format!("layer_{l:02}_up_proj"))?,
                )
            };
            let d_n40 = load_proj_shards(&format!("layer_{l:02}_down_proj"))?;
            for h_vec in &mut h_states {
                let mut xn2 = rms_norm_f32(h_vec, &post_ln, eps);
                if hadamard_blk > 1 {
                    fwht_blocks_inplace(&mut xn2, hadamard_blk);
                }
                let (gate, up) = if let Some(ref gu_s) = gu_n40 {
                    let gu = run_proj_dynamic(gu_s, &xn2)?;
                    let half = gu.len() / 2;
                    (gu[..half].to_vec(), gu[half..].to_vec())
                } else {
                    (
                        run_proj_dynamic(&g_n40, &xn2)?,
                        run_proj_dynamic(&u_n40, &xn2)?,
                    )
                };
                let mut sw = swiglu_f32(&gate, &up);
                if hadamard_blk > 1 {
                    fwht_blocks_inplace(&mut sw, hadamard_blk);
                }
                if let Some(ref inv) = d_smooth_inv {
                    for (a, &s) in sw.iter_mut().zip(inv.iter()) {
                        *a *= s;
                    }
                }
                let mut down = run_proj_dynamic(&d_n40, &sw)?;
                if let Some(ref pn) = post_ffn_norm {
                    down = rms_norm_f32(&down, pn, eps);
                }
                for i in 0..h {
                    h_vec[i] += down[i] * pack_cfg.residual_multiplier;
                }
            }
        }
        if loop_idx + 1 < num_loops && !pack_cfg.skip_loop_final_norm {
            let lnorm = loop_final_norm.as_deref().unwrap_or(&final_norm);
            for h_vec in &mut h_states {
                *h_vec = rms_norm_f32(h_vec, lnorm, eps);
            }
        }
    }

    let lm_n40 = load_proj_shards("lm_head")?;
    let mut cosines = Vec::with_capacity(token_ids.len());
    let mut kls = Vec::with_capacity(token_ids.len());
    let mut top1_matches = 0usize;
    let mut sq_err = 0.0f64;
    let mut elem_cnt = 0usize;

    for (tok_i, h_vec) in h_states.iter().enumerate() {
        let mut xn = rms_norm_f32(h_vec, &final_norm, eps);
        if hadamard_blk > 1 {
            fwht_blocks_inplace(&mut xn, hadamard_blk);
        }
        let mut sim_logits = run_proj_dynamic(&lm_n40, &xn)?;
        if pack_cfg.logits_scaling != 1.0 {
            let inv = pack_cfg.logits_scaling.recip();
            for v in &mut sim_logits {
                *v *= inv;
            }
        }
        let ref_l = &ref_logits[tok_i];
        cosines.push(cosine_f32(ref_l, &sim_logits));
        kls.push(kl_divergence_logits(ref_l, &sim_logits));
        if argmax_f32(ref_l) == argmax_f32(&sim_logits) {
            top1_matches += 1;
        }
        for (&a, &b) in ref_l.iter().zip(sim_logits.iter()) {
            let d = f64::from(a - b);
            sq_err += d * d;
            elem_cnt += 1;
        }
    }

    let mean_cos = cosines.iter().sum::<f64>() / (cosines.len().max(1) as f64);
    let min_cos = cosines.iter().copied().fold(f64::INFINITY, f64::min);
    let mean_kl_div = kls.iter().sum::<f64>() / (kls.len().max(1) as f64);
    let rmse = (sq_err / (elem_cnt.max(1) as f64)).sqrt();

    Ok(LlmVerifyReport {
        tokens_checked: token_ids.len(),
        mean_logit_cosine: mean_cos,
        min_logit_cosine: min_cos,
        mean_kl_div,
        top1_matches,
        rmse,
    })
}

/// Export all 7 real Layer-0 projections (`q, k, v, o, gate, up, down`) from a compiled `.n40pack`
/// together with calibrated Layer-0 inputs and exact host-simulated `expected.i8` outputs
/// plus a `manifest.json` compatible with `n40c-probe-runner`.
pub fn export_layer0_silicon_probes(
    src: &dyn LlamaWeightSource,
    pack_bytes: &[u8],
    token_ids: &[usize],
    out_dir: &Path,
) -> Result<Vec<(String, f64)>> {
    std::fs::create_dir_all(out_dir)
        .map_err(|e| EmitError::Other(format!("creating {}: {e}", out_dir.display())))?;
    let cfg = src.config();
    let (_, embed) = src.read_tensor_f32(&cfg.tkey("embed_tokens.weight"))?;
    let mut h_states = embed_token_rows(
        &embed,
        cfg.vocab_size,
        cfg.hidden_size,
        token_ids.iter().copied(),
    )?;
    scale_rows_inplace(&mut h_states, cfg.embedding_multiplier);
    drop(embed);

    let in_ln = adjust_zero_centered(
        src.read_tensor_f32(&cfg.tkey("layers.0.input_layernorm.weight"))?
            .1,
        cfg.zero_centered_norm,
    );
    let (_, qw) = src.read_tensor_f32(&cfg.tkey("layers.0.self_attn.q_proj.weight"))?;
    let (_, kw) = src.read_tensor_f32(&cfg.tkey("layers.0.self_attn.k_proj.weight"))?;
    let (_, vw) = src.read_tensor_f32(&cfg.tkey("layers.0.self_attn.v_proj.weight"))?;
    let q_norm0 = src
        .read_optional_tensor_f32(&cfg.tkey("layers.0.self_attn.q_norm.weight"))?
        .map(|(_, v)| adjust_zero_centered(v, cfg.zero_centered_norm));
    let k_norm0 = src
        .read_optional_tensor_f32(&cfg.tkey("layers.0.self_attn.k_norm.weight"))?
        .map(|(_, v)| adjust_zero_centered(v, cfg.zero_centered_norm));
    let (_, ow) = src.read_tensor_f32(&cfg.tkey("layers.0.self_attn.o_proj.weight"))?;
    let post_ln = adjust_zero_centered(
        src.read_tensor_f32(&cfg.tkey("layers.0.post_attention_layernorm.weight"))?
            .1,
        cfg.zero_centered_norm,
    );
    let (_, gw) = src.read_tensor_f32(&cfg.tkey("layers.0.mlp.gate_proj.weight"))?;
    let (_, uw) = src.read_tensor_f32(&cfg.tkey("layers.0.mlp.up_proj.weight"))?;
    let (_, dw) = src.read_tensor_f32(&cfg.tkey("layers.0.mlp.down_proj.weight"))?;

    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let scaling = cfg.llama3_rope_scaling.as_ref();
    let mut k_cache = Vec::with_capacity(token_ids.len());
    let mut v_cache = Vec::with_capacity(token_ids.len());

    let mut last_xn1 = Vec::new();
    let mut last_q_ref = Vec::new();
    let mut last_k_ref = Vec::new();
    let mut last_v_ref = Vec::new();
    let mut last_attn = Vec::new();
    let mut last_o_ref = Vec::new();
    let mut last_xn2 = Vec::new();
    let mut last_gate_ref = Vec::new();
    let mut last_up_ref = Vec::new();
    let mut last_sw = Vec::new();
    let mut last_down_ref = Vec::new();

    for (pos, h_vec) in h_states.iter_mut().enumerate() {
        let xn1 = rms_norm_f32(h_vec, &in_ln, cfg.rms_norm_eps);
        let q_raw = matvec_f32(&xn1, &qw, q_dim, cfg.hidden_size);
        let k_raw = matvec_f32(&xn1, &kw, kv_dim, cfg.hidden_size);
        let v_raw = matvec_f32(&xn1, &vw, kv_dim, cfg.hidden_size);

        let mut q = q_raw.clone();
        let mut k = k_raw.clone();
        if let Some(ref qn) = q_norm0 {
            rms_norm_heads_inplace(&mut q, qn, cfg.rms_norm_eps);
        }
        if let Some(ref kn) = k_norm0 {
            rms_norm_heads_inplace(&mut k, kn, cfg.rms_norm_eps);
        }
        rope_inplace(&mut q, cfg.head_dim, pos, cfg.rope_theta, scaling);
        rope_inplace(&mut k, cfg.head_dim, pos, cfg.rope_theta, scaling);
        k_cache.push(k);
        v_cache.push(v_raw.clone());

        let attn = attention_step_f32(
            &q,
            &k_cache,
            &v_cache,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
        );
        let o_out = matvec_f32(&attn, &ow, cfg.hidden_size, q_dim);
        for i in 0..cfg.hidden_size {
            h_vec[i] += o_out[i];
        }
        let xn2 = rms_norm_f32(h_vec, &post_ln, cfg.rms_norm_eps);
        let gate = matvec_f32(&xn2, &gw, cfg.intermediate_size, cfg.hidden_size);
        let up = matvec_f32(&xn2, &uw, cfg.intermediate_size, cfg.hidden_size);
        let sw = swiglu_f32(&gate, &up);
        let down = matvec_f32(&sw, &dw, cfg.hidden_size, cfg.intermediate_size);

        last_xn1 = xn1;
        last_q_ref = q_raw;
        last_k_ref = k_raw;
        last_v_ref = v_raw;
        last_attn = attn;
        last_o_ref = o_out;
        last_xn2 = xn2;
        last_gate_ref = gate;
        last_up_ref = up;
        last_sw = sw;
        last_down_ref = down;
    }

    let reader = N40PackReader::parse(pack_bytes).map_err(|e| EmitError::Other(e.to_string()))?;
    let load_pack_host_opt = |name: &str| load_optional_pack_host_tensor(&reader, name);

    // Apply the compiled pack's folded layernorms / smooth_inv vectors so exported Layer-0 inputs
    // match what ax31-live-runner feeds into each compiled .n40 subgraph bit-for-bit.
    let pack_in_ln = load_pack_host_opt("layer_00_input_layernorm")?;
    let pack_post_ln = load_pack_host_opt("layer_00_post_attention_layernorm")?;
    let pack_o_sinv = load_pack_host_opt("layer_00_o_in_smooth_inv")?;
    let pack_d_sinv = load_pack_host_opt("layer_00_down_in_smooth_inv")?;
    let pack_hblk = load_pack_hadamard_max_block(&reader)?;

    let mut probe_xn1: Vec<f32> = if let Some(ref pln) = pack_in_ln {
        last_xn1
            .iter()
            .zip(in_ln.iter().zip(pln.iter()))
            .map(|(&x, (&orig_g, &fold_g))| {
                if orig_g.abs() > 1e-12 {
                    x * (fold_g / orig_g)
                } else {
                    x
                }
            })
            .collect()
    } else {
        last_xn1.clone()
    };
    let mut probe_attn: Vec<f32> = if let Some(ref inv) = pack_o_sinv {
        last_attn
            .iter()
            .zip(inv.iter())
            .map(|(&a, &s)| a * s)
            .collect()
    } else {
        last_attn.clone()
    };
    let mut probe_xn2: Vec<f32> = if let Some(ref pln) = pack_post_ln {
        last_xn2
            .iter()
            .zip(post_ln.iter().zip(pln.iter()))
            .map(|(&x, (&orig_g, &fold_g))| {
                if orig_g.abs() > 1e-12 {
                    x * (fold_g / orig_g)
                } else {
                    x
                }
            })
            .collect()
    } else {
        last_xn2.clone()
    };
    let mut probe_sw: Vec<f32> = if let Some(ref inv) = pack_d_sinv {
        last_sw
            .iter()
            .zip(inv.iter())
            .map(|(&a, &s)| a * s)
            .collect()
    } else {
        last_sw.clone()
    };
    if pack_hblk > 1 {
        fwht_blocks_inplace(&mut probe_xn1, pack_hblk);
        fwht_blocks_inplace(&mut probe_attn, pack_hblk);
        fwht_blocks_inplace(&mut probe_xn2, pack_hblk);
        fwht_blocks_inplace(&mut probe_sw, pack_hblk);
    }

    let specs: [(&str, &str, &[f32], &[f32]); 7] = [
        (
            "00_l00_q_proj",
            "layer_00_q_proj.n40",
            &probe_xn1,
            &last_q_ref,
        ),
        (
            "01_l00_k_proj",
            "layer_00_k_proj.n40",
            &probe_xn1,
            &last_k_ref,
        ),
        (
            "02_l00_v_proj",
            "layer_00_v_proj.n40",
            &probe_xn1,
            &last_v_ref,
        ),
        (
            "03_l00_o_proj",
            "layer_00_o_proj.n40",
            &probe_attn,
            &last_o_ref,
        ),
        (
            "04_l00_gate_proj",
            "layer_00_gate_proj.n40",
            &probe_xn2,
            &last_gate_ref,
        ),
        (
            "05_l00_up_proj",
            "layer_00_up_proj.n40",
            &probe_xn2,
            &last_up_ref,
        ),
        (
            "06_l00_down_proj",
            "layer_00_down_proj.n40",
            &probe_sw,
            &last_down_ref,
        ),
    ];

    let mut manifest = Vec::with_capacity(specs.len());
    let mut cosines = Vec::with_capacity(specs.len());

    for (probe_name, entry_name, inp_f32, ref_out_f32) in specs {
        let n40_bytes = reader
            .read_entry(entry_name)
            .map_err(|e| EmitError::Other(e.to_string()))?;
        let n40 = N40File::parse(&n40_bytes).map_err(|e| EmitError::Other(e.to_string()))?;
        let in_scale = n40.bundles[0].inputs[0]
            .scales
            .first()
            .copied()
            .unwrap_or(1.0);
        let out_scales = &n40.bundles[0].outputs[0].scales;
        let out_scale_scalar = out_scales.first().copied().unwrap_or(1.0);
        let k = inp_f32.len();
        let n = ref_out_f32.len();

        // Apply homogeneous dynamic normalization so in_i8 uses full [-127, +127] range and
        // matches the quantized NPU execution model bit-for-bit.
        let amax = inp_f32.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let dyn_in = (amax / 127.0).max(1e-7);
        let ratio = in_scale / dyn_in;
        let scaled_in: Vec<f32> = inp_f32.iter().map(|&v| v * ratio).collect();

        let sim_out = simulate_n40(
            &n40,
            &TensorF32 {
                shape: vec![1, k],
                data: scaled_in.clone(),
            },
        )
        .map_err(EmitError::Other)?;
        let cos = cosine_f32(ref_out_f32, &sim_out.data);
        cosines.push((probe_name.to_string(), cos));

        let in_i8: Vec<u8> = scaled_in
            .iter()
            .map(|&v| ((v / in_scale).round().clamp(-128.0, 127.0) as i8) as u8)
            .collect();
        let exp_i8: Vec<u8> = sim_out
            .data
            .iter()
            .enumerate()
            .map(|(o, &v)| {
                let os = out_scales.get(o).copied().unwrap_or(out_scale_scalar);
                ((v / os).round().clamp(-128.0, 127.0) as i8) as u8
            })
            .collect();

        let n40_file = format!("{probe_name}.n40");
        let in_i8_file = format!("{probe_name}.input.i8");
        let in_f32_file = format!("{probe_name}.input.f32");
        let exp_i8_file = format!("{probe_name}.expected.i8");
        let exp_f32_file = format!("{probe_name}.expected.f32");

        std::fs::write(out_dir.join(&n40_file), &n40_bytes)
            .map_err(|e| EmitError::Other(e.to_string()))?;
        std::fs::write(out_dir.join(&in_i8_file), &in_i8)
            .map_err(|e| EmitError::Other(e.to_string()))?;
        std::fs::write(
            out_dir.join(&in_f32_file),
            f32_slice_to_le_bytes(&scaled_in),
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
        std::fs::write(out_dir.join(&exp_i8_file), &exp_i8)
            .map_err(|e| EmitError::Other(e.to_string()))?;
        std::fs::write(
            out_dir.join(&exp_f32_file),
            f32_slice_to_le_bytes(&sim_out.data),
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;

        manifest.push(ProbeManifestEntry {
            name: probe_name.to_string(),
            description: format!(
                "Real {} {} ({}x{}, FP32-vs-sim cos={:.6})",
                cfg.model_name, entry_name, n, k, cos
            ),
            n40_file,
            input_i8_file: in_i8_file,
            input_f32_file: in_f32_file,
            expected_i8_file: exp_i8_file,
            expected_f32_file: exp_f32_file,
            input_shape: vec![1, k],
            output_shape: vec![1, n],
            n40_bytes: n40_bytes.len(),
            check_output: true,
        });
    }

    let manifest_json =
        serde_json::to_string_pretty(&manifest).map_err(|e| EmitError::Other(e.to_string()))?;
    std::fs::write(out_dir.join("manifest.json"), manifest_json)
        .map_err(|e| EmitError::Other(e.to_string()))?;
    Ok(cosines)
}

#[cfg(test)]
mod rope_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_group_reports_first_error_in_projection_order() {
        for jobs in [1, 4] {
            let opts = CompileLlmOptions {
                projection_jobs: std::num::NonZeroUsize::new(jobs),
                ..CompileLlmOptions::default()
            };
            let mut builder = N40PackBuilder::new("ordered");
            let mut acc = crate::qwen4_moe::CompileAcc::default();
            let err = compile_projection_group(
                &opts,
                &mut builder,
                &mut acc,
                &[0, 1, 2, 3],
                |&index| index,
                |index, _, _| -> Result<()> {
                    if index == 0 {
                        Ok(())
                    } else {
                        Err(EmitError::Other(format!("projection {index}")))
                    }
                },
            )
            .unwrap_err();
            assert!(matches!(err, EmitError::Other(message) if message == "projection 1"));
        }
    }

    /// Unit importance (`1.0`) for every input of `cfg`'s first `n_layers` layers.
    fn uniform_imatrix(cfg: &LlamaConfig, n_layers: usize) -> Imatrix {
        let mut imx = Imatrix::new(vec!["uniform".into()], 1, 2);
        for (input, width) in imatrix_inputs(cfg, n_layers) {
            for name in input.llama_cpp_names(cfg.tie_word_embeddings) {
                imx.entries.insert(
                    name,
                    ImatrixEntry {
                        sums: vec![2.0; width],
                        counts: vec![2],
                    },
                );
            }
        }
        imx
    }

    fn imatrix_opts(imatrix: Imatrix, weight: f64) -> ImatrixOptions {
        ImatrixOptions {
            imatrix,
            sha256: "0".repeat(64),
            weight,
            lambda: n40c_quant::IMATRIX_GPTQ_LAMBDA,
        }
    }

    /// `(name, bytes)` of every N40 subgraph entry of a pack.
    fn pack_subgraphs(pack: &[u8]) -> Vec<(String, Vec<u8>)> {
        let reader = N40PackReader::parse(pack).unwrap();
        reader
            .manifest
            .entries
            .iter()
            .filter(|e| e.name.ends_with(".n40"))
            .map(|e| (e.name.clone(), reader.read_entry(&e.name).unwrap()))
            .collect()
    }

    #[test]
    fn argmax_keeps_the_first_of_equal_maxima() {
        assert_eq!(argmax_f32(&[1.0, 19.25, -3.0, 19.25]), 1);
        assert_eq!(argmax_f32(&[2.0, 2.0]), 0);
        assert_eq!(argmax_f32(&[]), 0);
    }

    #[test]
    fn imatrix_weights_the_mse_clip_search_after_the_smoothquant_fold() {
        let (oc, ic) = (8usize, 64usize);
        let w: Vec<f32> = (0..oc * ic)
            .map(|i| {
                let j = i % ic;
                let base = ((i * 7919 % 101) as f32 - 50.0) / 50.0;
                if j % 16 == 3 { base * 6.0 } else { base }
            })
            .collect();
        let imp: Vec<f64> = (0..ic).map(|j| if j < 8 { 100.0 } else { 0.01 }).collect();
        let plain = quantize_projection(
            WeightQuantMethod::MseClip,
            W4GptqOptions::default(),
            &w,
            oc,
            ic,
            4,
            None,
            None,
            None,
        );
        let weighted_err = |q: &QuantizedWeight| -> f64 {
            (0..oc * ic)
                .map(|i| {
                    let d = f64::from(w[i]) - f64::from(q.qdata[i]) * f64::from(q.scales[i / ic]);
                    imp[i % ic] * d * d
                })
                .sum()
        };
        let columns = |v: &[f64]| ImatrixColumns {
            rotated: v.to_vec(),
            raw: v.to_vec(),
        };
        let proj = |c| ProjImatrix {
            cols: Some(c),
            calib: None,
            calib_raw: None,
            block: 1,
            weight: 1.0,
            lambda: 0.1,
        };
        let imp_cols = columns(&imp);
        let m = proj(&imp_cols);
        let with = quantize_projection(
            WeightQuantMethod::MseClip,
            W4GptqOptions::default(),
            &w,
            oc,
            ic,
            4,
            None,
            None,
            Some(&m),
        );
        // Both search the same clip grid, so the weighted search cannot do worse on its objective.
        assert!(weighted_err(&with) < weighted_err(&plain));

        // Unit importance reproduces the unweighted search bit for bit.
        let ones = columns(&vec![1.0f64; ic]);
        let unit = proj(&ones);
        let same = quantize_projection(
            WeightQuantMethod::MseClip,
            W4GptqOptions::default(),
            &w,
            oc,
            ic,
            4,
            None,
            None,
            Some(&unit),
        );
        assert_eq!(same.qdata, plain.qdata);
        assert_eq!(same.scales, plain.scales);
        // The fold divides importance by s^2: importance s^2 under SmoothQuant scales s is unit.
        let sv: Vec<f32> = (0..ic).map(|j| 0.5 + (j % 5) as f32 * 0.25).collect();
        let s2: Vec<f64> = sv.iter().map(|&s| f64::from(s) * f64::from(s)).collect();
        let s2 = columns(&s2);
        let folded = proj(&s2);
        let same = quantize_projection(
            WeightQuantMethod::MseClip,
            W4GptqOptions::default(),
            &w,
            oc,
            ic,
            4,
            Some(&sv),
            None,
            Some(&folded),
        );
        assert_eq!(same.qdata, plain.qdata);
        assert_eq!(same.scales, plain.scales);
        // MinMax ignores the imatrix.
        let mm = quantize_projection(
            WeightQuantMethod::MinMax,
            W4GptqOptions::default(),
            &w,
            oc,
            ic,
            4,
            None,
            None,
            Some(&m),
        );
        assert_eq!(mm.qdata, quantize_per_channel_minmax(&w, oc, ic, 4).qdata);
    }

    #[test]
    fn calibration_statistics_round_trip_as_a_llama_cpp_imatrix() {
        let model = SyntheticLlamaModel::generate(LlamaConfig::synthetic_tiny(), 7);
        let cfg = model.config.clone();
        let n_layers = cfg.num_hidden_layers;
        let toks: Vec<usize> = (0..24).map(|i| (i * 37 + 5) % cfg.vocab_size).collect();
        let chunks: Vec<&[usize]> = toks.chunks(8).collect();
        for hblk in [0usize, 64] {
            let (_, calib) =
                calibrate_llama_smooth_fp32_chunks_rot(&model, &chunks, None, 0.0, 8, true, hblk)
                    .unwrap();
            assert_eq!(calib.input_stats.len(), 4 * n_layers + 1);
            for (key, st) in &calib.input_stats {
                // `calib_inputs` holds the rows the quantizer sees (rotated when hblk > 1).
                let rows = &calib.calib_inputs[key];
                assert_eq!(st.rows as usize, rows.len(), "{key}");
                let width = rows[0].len();
                let direct: Vec<f64> = (0..width)
                    .map(|j| {
                        rows.iter()
                            .map(|r| f64::from(r[j]) * f64::from(r[j]))
                            .sum::<f64>()
                    })
                    .collect();
                if hblk > 1 {
                    assert_eq!(st.sum_sq_rot, direct, "{key}");
                    // H H = I: the unrotated sums are the squares of the rows rotated back.
                    for (j, &got) in st.sum_sq.iter().enumerate() {
                        let back: f64 = rows
                            .iter()
                            .map(|r| {
                                let mut x = r.clone();
                                fwht_blocks_inplace(&mut x, hblk);
                                f64::from(x[j]) * f64::from(x[j])
                            })
                            .sum();
                        assert!((got - back).abs() <= 1e-4 * back.max(1e-6), "{key} {j}");
                    }
                } else {
                    assert_eq!(st.sum_sq, direct, "{key}");
                    assert!(st.sum_sq_rot.is_empty());
                }
            }

            let imx = calib_to_imatrix(&cfg, &calib, n_layers, vec!["t.txt".into()], 3, 8).unwrap();
            assert_eq!(imx.entries.len(), 7 * n_layers + 1);
            let back = Imatrix::parse(&imx.to_gguf_bytes().unwrap()).unwrap();
            assert_eq!(back, imx);
            let r = back.resolve(&imatrix_inputs(&cfg, n_layers)).unwrap();
            assert!(r.missing.is_empty() && r.unused.is_empty());
            assert_eq!(r.used.len(), 7 * n_layers + 1);
            for (input, imp) in &r.inputs {
                let st = &calib.input_stats[&imatrix_group_key(*input)];
                for (j, &v) in imp.iter().enumerate() {
                    let want = st.sum_sq[j] / st.rows as f64;
                    assert!((v - want).abs() <= 1e-6 * want.max(1e-30), "{input} {j}");
                }
            }
        }
    }

    #[test]
    fn imatrix_compiles_change_codes_only_where_importance_is_not_uniform() {
        let model = SyntheticLlamaModel::generate(LlamaConfig::synthetic_tiny(), 11);
        let cfg = model.config.clone();
        let base = CompileLlmOptions {
            bits: 4,
            lm_head_bits: 4,
            core_mode: CoreMode::Global8,
            n40_version: 8,
            hadamard_max_block: 64,
            weight_method: WeightQuantMethod::MseClip,
            ..CompileLlmOptions::default()
        };
        let (plain, _) = compile_llama_to_n40pack_calibrated(&model, &base, None).unwrap();
        let uniform = CompileLlmOptions {
            imatrix: Some(imatrix_opts(
                uniform_imatrix(&cfg, cfg.num_hidden_layers),
                1.0,
            )),
            ..base.clone()
        };
        let (same, _) = compile_llama_to_n40pack_calibrated(&model, &uniform, None).unwrap();
        assert_eq!(pack_subgraphs(&same), pack_subgraphs(&plain));

        // A skewed imatrix on the layer-0 down_proj input changes that projection only. With
        // 64-column rotation blocks only differences between blocks survive the rotation.
        let mut skewed = uniform_imatrix(&cfg, cfg.num_hidden_layers);
        let e = skewed.entries.get_mut("blk.0.ffn_down.weight").unwrap();
        for (j, v) in e.sums.iter_mut().enumerate() {
            *v = if j < 64 { 2000.0 } else { 0.02 };
        }
        let skewed_opts = CompileLlmOptions {
            imatrix: Some(imatrix_opts(skewed, 1.0)),
            ..base.clone()
        };
        let (diff, _) = compile_llama_to_n40pack_calibrated(&model, &skewed_opts, None).unwrap();
        let changed: Vec<String> = pack_subgraphs(&diff)
            .into_iter()
            .zip(pack_subgraphs(&plain))
            .filter(|(a, b)| a != b)
            .map(|(a, _)| a.0)
            .collect();
        assert_eq!(changed, vec!["layer_00_down_proj.n40".to_string()]);

        // Wrong widths are refused.
        let mut bad = uniform_imatrix(&cfg, cfg.num_hidden_layers);
        bad.entries
            .get_mut("blk.1.ffn_down.weight")
            .unwrap()
            .sums
            .pop();
        let bad_opts = CompileLlmOptions {
            imatrix: Some(imatrix_opts(bad, 1.0)),
            ..base
        };
        let err = compile_llama_to_n40pack_calibrated(&model, &bad_opts, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("columns"), "{err}");
    }

    #[test]
    fn pack_records_imatrix_and_bits_map_only_with_the_flags() {
        let model = SyntheticLlamaModel::generate(LlamaConfig::synthetic_tiny(), 17);
        let cfg = model.config.clone();
        let base = CompileLlmOptions {
            bits: 4,
            lm_head_bits: 4,
            core_mode: CoreMode::Global8,
            n40_version: 8,
            weight_method: WeightQuantMethod::MseClip,
            ..CompileLlmOptions::default()
        };
        let quant_of = |pack: &[u8]| {
            let reader = N40PackReader::parse(pack).unwrap();
            let json = serde_json::to_string(&reader.manifest.xylo_ext).unwrap();
            (reader.manifest.xylo_ext.xylo_quant.unwrap(), json)
        };
        let (plain, _) = compile_llama_to_n40pack_calibrated(&model, &base, None).unwrap();
        let (q, json) = quant_of(&plain);
        assert!(q.imatrix.is_none() && q.bits_map.is_none());
        assert!(!json.contains("\"imatrix\"") && !json.contains("\"bits_map\""));

        let map = r#"{"rules": [{"layers": " * ", "role": "gate_up", "bits": 4},
                                {"layers": "0", "role": "down_proj", "bits": 8},
                                {"layers": "*", "role": "lm_head", "bits": 4}]}"#;
        let meta = bits_map_meta(map, cfg.num_hidden_layers, "ab".repeat(32)).unwrap();
        let roles: Vec<(&str, &str, u8)> = meta
            .rules
            .iter()
            .map(|r| (r.layers.as_str(), r.role.as_str(), r.bits))
            .collect();
        assert_eq!(
            roles,
            vec![
                ("*", "gate_up_proj", 4),
                ("0", "down_proj", 8),
                ("*", "lm_head", 4)
            ]
        );
        // The record is itself a valid map with the same rules.
        let again = serde_json::json!({ "rules": meta.rules }).to_string();
        assert_eq!(
            parse_bits_map(&again, cfg.num_hidden_layers).unwrap(),
            parse_bits_map(map, cfg.num_hidden_layers).unwrap()
        );
        assert!(
            bits_map_meta(
                r#"{"rules": [{"layers": "*", "role": "x", "bits": 4}]}"#,
                2,
                String::new()
            )
            .is_err()
        );

        let mut imx = uniform_imatrix(&cfg, cfg.num_hidden_layers);
        imx.entries
            .insert("blk.9.ffn_down.weight".into(), ImatrixEntry::default());
        let with = CompileLlmOptions {
            bits_map: parse_bits_map(map, cfg.num_hidden_layers).unwrap(),
            bits_map_meta: Some(meta.clone()),
            imatrix: Some(ImatrixOptions {
                weight: 0.75,
                lambda: 0.2,
                ..imatrix_opts(imx, 1.0)
            }),
            ..base
        };
        let (pack, _) = compile_llama_to_n40pack_calibrated(&model, &with, None).unwrap();
        let (q, _) = quant_of(&pack);
        assert_eq!(q.bits_map, Some(meta));
        let im = q.imatrix.unwrap();
        assert_eq!(im.sha256, "0".repeat(64));
        assert_eq!(im.format, "gguf");
        assert_eq!(im.datasets, vec!["uniform".to_string()]);
        assert_eq!((im.chunk_count, im.chunk_size), (1, 2));
        assert_eq!((im.weight, im.lambda), (0.75, 0.2));
        // Seven entries per layer and the head; the layer-9 entry is outside the model.
        assert_eq!(im.entries_used as usize, 7 * cfg.num_hidden_layers + 1);
    }

    #[test]
    fn imatrix_gptq_compile_uses_the_prior() {
        let model = SyntheticLlamaModel::generate(LlamaConfig::synthetic_tiny(), 13);
        let cfg = model.config.clone();
        let toks: Vec<usize> = (0..32).map(|i| (i * 53 + 1) % cfg.vocab_size).collect();
        let (_, calib) = calibrate_llama_smooth_fp32_chunks_rot(
            &model,
            &[toks.as_slice()],
            None,
            0.0,
            4,
            true,
            64,
        )
        .unwrap();
        let base = CompileLlmOptions {
            bits: 4,
            lm_head_bits: 4,
            core_mode: CoreMode::Global8,
            n40_version: 8,
            hadamard_max_block: 64,
            weight_method: WeightQuantMethod::Gptq {
                damp_percent: 0.01,
                actorder: true,
                block_size: 128,
            },
            ..CompileLlmOptions::default()
        };
        let (plain, _) = compile_llama_to_n40pack_calibrated(&model, &base, Some(&calib)).unwrap();
        let (again, _) = compile_llama_to_n40pack_calibrated(&model, &base, Some(&calib)).unwrap();
        assert_eq!(plain, again);
        // Only the down_proj inputs have entries.
        let mut skewed = uniform_imatrix(&cfg, cfg.num_hidden_layers);
        skewed
            .entries
            .retain(|name, _| name.ends_with("ffn_down.weight"));
        for e in skewed.entries.values_mut() {
            for (j, v) in e.sums.iter_mut().enumerate() {
                *v = if j < 64 { 2000.0 } else { 0.02 };
            }
        }
        let build = |weight: f64| {
            let opts = CompileLlmOptions {
                imatrix: Some(imatrix_opts(skewed.clone(), weight)),
                ..base.clone()
            };
            compile_llama_to_n40pack_calibrated(&model, &opts, Some(&calib))
                .unwrap()
                .0
        };
        let changed = |a: &[u8], b: &[u8]| -> Vec<String> {
            pack_subgraphs(a)
                .into_iter()
                .zip(pack_subgraphs(b))
                .filter(|(x, y)| x != y)
                .map(|(x, _)| x.0)
                .collect()
        };
        let (half, calib_only) = (build(0.5), build(0.0));
        // Inputs without an entry get the prior of the calibration's own mean square input.
        let vs_plain = changed(&half, &plain);
        assert!(
            vs_plain.contains(&"layer_00_q_proj.n40".to_string()),
            "{vs_plain:?}"
        );
        // W = 0 makes d the calibration diagonal everywhere: only the projections whose input
        // has an imatrix entry differ from the W = 0.5 build.
        let vs_calib = changed(&half, &calib_only);
        assert!(
            vs_calib.contains(&"layer_00_down_proj.n40".to_string()),
            "{vs_calib:?}"
        );
        assert!(
            vs_calib.iter().all(|n| n.ends_with("_down_proj.n40")),
            "{vs_calib:?}"
        );
    }

    #[test]
    fn calib_prior_lambda_uses_the_calibration_prior() {
        let model = SyntheticLlamaModel::generate(LlamaConfig::synthetic_tiny(), 13);
        let cfg = model.config.clone();
        let toks: Vec<usize> = (0..32).map(|i| (i * 53 + 1) % cfg.vocab_size).collect();
        let (_, calib) = calibrate_llama_smooth_fp32_chunks_rot(
            &model,
            &[toks.as_slice()],
            None,
            0.0,
            4,
            true,
            64,
        )
        .unwrap();
        let base = CompileLlmOptions {
            bits: 4,
            lm_head_bits: 4,
            core_mode: CoreMode::Global8,
            n40_version: 8,
            hadamard_max_block: 64,
            weight_method: WeightQuantMethod::Gptq {
                damp_percent: 0.01,
                actorder: true,
                block_size: 128,
            },
            ..CompileLlmOptions::default()
        };
        let build = |opts: &CompileLlmOptions| {
            compile_llama_to_n40pack_calibrated(&model, opts, Some(&calib))
                .unwrap()
                .0
        };
        let quant_of = |pack: &[u8]| {
            N40PackReader::parse(pack)
                .unwrap()
                .manifest
                .xylo_ext
                .xylo_quant
                .unwrap()
        };
        let with_lambda = |lambda: f64| CompileLlmOptions {
            calib_prior_lambda: Some(lambda),
            ..base.clone()
        };

        // d is the calibration's own unrotated mean square input, rotated like the weights.
        let group = imatrix_group_key(ImatrixInput::Qkv(0));
        let ic = cfg.hidden_size;
        let m = ProjImatrix::for_group(&with_lambda(1.0), None, Some(&calib), &group, ic).unwrap();
        assert!(m.cols.is_none() && m.weight == 0.0 && m.lambda == 1.0);
        let raw = calib.input_stats[&group].mean_sq().unwrap();
        let diag = m.hessian_prior(ic, None).unwrap().diag();
        for (a, b) in diag.iter().zip(rotate_importance(&raw, m.block)) {
            assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0));
        }
        assert!(ProjImatrix::for_group(&base, None, Some(&calib), &group, ic).is_none());

        let plain = build(&base);
        assert!(quant_of(&plain).gptq_prior.is_none());
        // The prior changes the GPTQ codes and the pack records its strength.
        let prior = build(&with_lambda(1.0));
        let changed: Vec<String> = pack_subgraphs(&prior)
            .into_iter()
            .zip(pack_subgraphs(&plain))
            .filter(|(a, b)| a != b)
            .map(|(a, _)| a.0)
            .collect();
        assert!(
            changed.contains(&"layer_00_q_proj.n40".to_string())
                && changed.contains(&"layer_00_down_proj.n40".to_string()),
            "{changed:?}"
        );
        let q = quant_of(&prior);
        assert!(q.imatrix.is_none());
        assert_eq!(q.gptq_prior.map(|g| g.lambda), Some(1.0));
        // Without calibration statistics there is no prior to build, and none is recorded.
        let uncalibrated = compile_llama_to_n40pack_calibrated(&model, &with_lambda(1.0), None)
            .unwrap()
            .0;
        assert!(quant_of(&uncalibrated).gptq_prior.is_none());
        // Strength 0 keeps the plain codes.
        assert_eq!(
            pack_subgraphs(&build(&with_lambda(0.0))),
            pack_subgraphs(&plain)
        );
        // --imatrix stays the optional blend: with it, its own weight and strength apply and the
        // pack records the imatrix, not the calibration prior.
        let imx = CompileLlmOptions {
            imatrix: Some(imatrix_opts(
                uniform_imatrix(&cfg, cfg.num_hidden_layers),
                0.5,
            )),
            ..with_lambda(0.0)
        };
        let q = quant_of(&build(&imx));
        assert!(q.gptq_prior.is_none());
        assert_eq!(q.imatrix.map(|i| (i.weight, i.lambda)), Some((0.5, 1.0)));
    }

    #[test]
    fn o16_out_headroom_scales_the_step_by_exactly_its_factor() {
        for &s in &[1e-9f32, 1e-7, 1e-3, 0.05, 2.5] {
            // Headroom 1 keeps the original O8-equivalent step, floor included.
            assert_eq!(
                o16_out_step(s, O16Headroom::X1),
                (s * (127.0f32 / 32_639.0f32)).max(1e-9)
            );
            for h in [O16Headroom::X2, O16Headroom::X4] {
                assert_eq!(
                    o16_out_step(s, h),
                    h.factor() * o16_out_step(s, O16Headroom::X1),
                    "{s} {h}"
                );
            }
        }
        for &r in &[0.0f32, 1e-6, 0.3] {
            assert_eq!(
                o16_fallback_step(r, O16Headroom::X1),
                (r * 3.0 / 32_639.0).max(1e-8)
            );
            assert_eq!(
                o16_fallback_step(r, O16Headroom::X4),
                4.0 * o16_fallback_step(r, O16Headroom::X1)
            );
        }
        assert_eq!(
            CompileLlmOptions::default().o16_out_headroom,
            O16Headroom::X1
        );
        for (s, h) in [
            ("1", O16Headroom::X1),
            ("2", O16Headroom::X2),
            ("4", O16Headroom::X4),
        ] {
            assert_eq!(s.parse::<O16Headroom>(), Ok(h));
            assert_eq!(h.to_string(), s);
        }
        for bad in ["0", "3", "8", "0.5", "-1", "nan", "inf", ""] {
            assert!(bad.parse::<O16Headroom>().is_err(), "{bad}");
        }
    }

    fn pack_with_embeddings(
        vocab: u32,
        hidden_size: u32,
        embed_len: usize,
        hadamard_block: Option<f32>,
    ) -> Vec<u8> {
        let arch = XyloArch {
            hidden_size: Some(hidden_size),
            vocab_size: Some(vocab),
            ..XyloArch::new(ArchFamily::Llama3)
        };
        let mut builder = N40PackBuilder::new("test-llama").with_xylo_ext(XyloExt {
            xylo_arch: Some(arch),
            ..XyloExt::default()
        });
        builder
            .add_host_tensor(
                "embed_tokens",
                HostTensorDtype::Fp32,
                vec![embed_len as u64],
                &vec![0; embed_len * 4],
            )
            .unwrap();
        if let Some(block) = hadamard_block {
            builder.require_hadamard_rotation();
            builder
                .add_host_tensor(
                    "hadamard_max_block",
                    HostTensorDtype::Fp32,
                    vec![1],
                    &block.to_le_bytes(),
                )
                .unwrap();
        }
        builder.build_bytes().unwrap()
    }

    fn assert_pack_input_error(
        src: &dyn LlamaWeightSource,
        pack: &[u8],
        ids: &[usize],
        expected: &str,
    ) {
        let eval_error = eval_llm_n40pack_chunks(src, pack, &[ids]).unwrap_err();
        let verify_error = verify_llama_n40pack(src, pack, ids).unwrap_err();
        for error in [eval_error, verify_error] {
            assert!(
                matches!(&error, EmitError::Other(message) if message.contains(expected)),
                "expected {expected:?}, got {error}"
            );
        }
    }

    #[test]
    fn pack_eval_and_verifier_reject_invalid_embedding_inputs() {
        let model = SyntheticLlamaModel::generate(LlamaConfig::synthetic_tiny(), 41);
        for (vocab, h, embed_len, tid, expected) in [
            (2, 4, 8, 2, "token id 2 out of range for vocab_size 2"),
            (
                0,
                4,
                4,
                0,
                "positive vocab_size and hidden_size, got 0 and 4",
            ),
            (
                2,
                0,
                4,
                0,
                "positive vocab_size and hidden_size, got 2 and 0",
            ),
            (2, 4, 7, 1, "embed_tokens has 7 values, expected 8"),
        ] {
            let pack = pack_with_embeddings(vocab, h, embed_len, None);
            assert_pack_input_error(&model, &pack, &[0, tid], expected);
        }
    }

    #[test]
    fn pack_eval_and_verifier_validate_hadamard_max_block() {
        let model = SyntheticLlamaModel::generate(LlamaConfig::synthetic_tiny(), 41);
        let max_block = 1 << 30;
        for block in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.25,
            max_block as f32 * 2.0,
        ] {
            let pack = pack_with_embeddings(2, 4, 8, Some(block));
            assert_pack_input_error(&model, &pack, &[0, 1], "invalid hadamard_max_block");
        }
        let pack = pack_with_embeddings(2, 4, 8, Some(max_block as f32));
        let reader = N40PackReader::parse(&pack).unwrap();
        assert_eq!(load_pack_hadamard_max_block(&reader).unwrap(), max_block);
    }

    #[test]
    fn calibration_rejects_out_of_range_tokens() {
        let model = SyntheticLlamaModel::generate(LlamaConfig::synthetic_tiny(), 41);
        let vocab = model.config.vocab_size;
        let ids = [0, vocab];
        let errors = [
            forward_llama_fp32_with_calib(&model, &ids, None).unwrap_err(),
            calibrate_llama_smooth_fp32_chunks(&model, &[&ids], None, 0.5, 8, false).unwrap_err(),
        ];
        for error in errors {
            assert!(matches!(error, EmitError::Other(message)
                if message == format!("token id {vocab} out of range for vocab_size {vocab}")));
        }
    }

    #[test]
    fn embedding_size_overflow_returns_an_error() {
        let error = embed_token_rows(&[], usize::MAX, 2, std::iter::empty()).unwrap_err();
        assert!(matches!(error, EmitError::Other(message)
            if message.starts_with("embed_tokens size overflows")));
    }

    #[test]
    fn wide_w4_hessian_requires_rotation_and_enough_calibration_rows() {
        let unrotated = CompileLlmOptions::default();
        let rotated = CompileLlmOptions {
            hadamard_max_block: 2048,
            ..Default::default()
        };
        assert!(!unrotated.w4_gptq_options(6144, 8192).wide_hessian);
        assert!(!rotated.w4_gptq_options(6144, 1024).wide_hessian);
        assert!(rotated.w4_gptq_options(6144, 8192).wide_hessian);
        assert!(!rotated.w4_gptq_options(2048, 8192).wide_hessian);

        let full_range = CompileLlmOptions {
            w4_full_range: true,
            ..rotated
        };
        assert!(full_range.w4_gptq_options(2048, 8192).wide_hessian);
    }

    #[test]
    fn hessian_prior_matches_the_weight_rotation() {
        // The GPTQ prior R diag(d) R^T must use the rotation the weights get: build R column by
        // column with fwht_blocks_inplace (R symmetric) and compare, for a single block and for
        // several blocks with a SmoothQuant fold.
        for (k, max_block) in [(64usize, 64usize), (96, 32)] {
            let block = hadamard_block_for_dim(k, max_block);
            let mut r = vec![0.0f64; k * k];
            for j in 0..k {
                let mut e = vec![0.0f32; k];
                e[j] = 1.0;
                fwht_blocks_inplace(&mut e, max_block);
                for (i, &v) in e.iter().enumerate() {
                    r[i * k + j] = f64::from(v);
                }
            }
            let d: Vec<f64> = (0..k).map(|j| 0.05 + ((j * 13) % 17) as f64).collect();
            let s: Vec<f32> = (0..k).map(|j| 0.5 + 0.03 * j as f32).collect();
            let imx = ProjImatrix {
                cols: None,
                calib: None,
                calib_raw: Some(d.clone()),
                block,
                weight: 1.0,
                lambda: 1.0,
            };
            let p = imx.hessian_prior(k, Some(&s)).unwrap();
            for i in 0..k {
                for j in 0..k {
                    let dense: f64 = (0..k).map(|t| r[i * k + t] * d[t] * r[j * k + t]).sum();
                    let want = dense / (f64::from(s[i]) * f64::from(s[j]));
                    assert!((p.get(i, j) - want).abs() < 1e-5, "k={k} ({i}, {j})");
                }
            }
        }
    }

    #[test]
    fn fwht_involution_l2_norm_orthogonality_and_weight_activation_equivalence() {
        // 1. Block-size selection edge cases
        assert_eq!(hadamard_block_for_dim(0, 2048), 1);
        assert_eq!(hadamard_block_for_dim(64, 0), 1);
        assert_eq!(hadamard_block_for_dim(64, 1), 1);
        assert_eq!(hadamard_block_for_dim(64, 2048), 64);
        assert_eq!(hadamard_block_for_dim(384, 2048), 128);
        assert_eq!(hadamard_block_for_dim(768, 2048), 256);
        assert_eq!(hadamard_block_for_dim(2048, 2048), 2048);
        assert_eq!(hadamard_block_for_dim(6144, 2048), 2048);
        assert_eq!(hadamard_block_for_dim(6144, 512), 512);

        // 2. Involution H(H(x)) == x and exact L2-norm preservation across diverse dims
        for &dim in &[64usize, 128, 256, 384, 512, 1024, 2048] {
            let orig: Vec<f32> = (0..dim)
                .map(|i| (((i as i32 * 37 + 11) % 97) - 48) as f32 * 0.125)
                .collect();
            let norm_orig: f64 = orig.iter().map(|&v| f64::from(v) * f64::from(v)).sum();

            let mut rot = orig.clone();
            fwht_blocks_inplace(&mut rot, 2048);
            let norm_rot: f64 = rot.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            assert!(
                (norm_rot - norm_orig).abs() / norm_orig.max(1e-9) < 1e-5,
                "L2 norm drift at dim={dim}: orig={norm_orig} rot={norm_rot}"
            );

            let mut back = rot.clone();
            fwht_blocks_inplace(&mut back, 2048);
            for (i, (&a, &b)) in orig.iter().zip(back.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-4,
                    "FWHT involution drift at dim={dim}[{i}]: {a} vs {b}"
                );
            }
        }

        // 3. Explicit 64x64 matrix orthogonality H^T H == I and symmetry H^T == H
        let n = 64usize;
        let mut h_cols = vec![vec![0.0f32; n]; n];
        for (j, col) in h_cols.iter_mut().enumerate() {
            col[j] = 1.0;
            fwht_blocks_inplace(col, n);
        }
        for i in 0..n {
            for j in 0..n {
                assert!((h_cols[i][j] - h_cols[j][i]).abs() < 1e-5);
                let dot: f64 = (0..n)
                    .map(|k| f64::from(h_cols[i][k]) * f64::from(h_cols[j][k]))
                    .sum();
                let exp = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (dot - exp).abs() < 1e-4,
                    "H^T H[{i},{j}] = {dot}, expected {exp}"
                );
            }
        }

        // 4. Weight-activation invariance: (x H^T) (W H^T)^T == x W^T
        let (oc, k) = (32usize, 384usize);
        let x: Vec<f32> = (0..k).map(|i| ((i as f32 * 0.13).p_sin()) * 2.5).collect();
        let w: Vec<f32> = (0..oc * k)
            .map(|i| ((i as f32 * 0.07 + 0.3).p_cos()) * 0.5)
            .collect();
        let mut x_rot = x.clone();
        fwht_blocks_inplace(&mut x_rot, 2048);
        let mut w_rot = w.clone();
        for row in w_rot.chunks_exact_mut(k) {
            fwht_blocks_inplace(row, 2048);
        }
        for o in 0..oc {
            let y_orig: f64 = (0..k)
                .map(|j| f64::from(x[j]) * f64::from(w[o * k + j]))
                .sum();
            let y_rot: f64 = (0..k)
                .map(|j| f64::from(x_rot[j]) * f64::from(w_rot[o * k + j]))
                .sum();
            assert!(
                (y_orig - y_rot).abs() < 1e-3,
                "rotated matmul mismatch row {o}: orig={y_orig} rot={y_rot}"
            );
        }
    }

    #[test]
    fn kl_divergence_logits_zero_on_identical_and_positive_on_shift() {
        let p = vec![1.5f32, -0.7, 2.3, 0.1, -1.9, 3.0, 0.4, -0.2];
        let self_kl = kl_divergence_logits(&p, &p);
        assert!(self_kl.abs() < 1e-12, "self-KL must be 0.0, got {self_kl}");

        let mut q = p.clone();
        q[5] -= 1.25;
        q[0] += 0.9;
        let shifted_kl = kl_divergence_logits(&p, &q);
        assert!(
            shifted_kl > 0.05,
            "perturbed logits must have strictly positive KL, got {shifted_kl}"
        );
    }

    #[test]
    fn default_llama_out_scales_preserve_main_headroom_and_floor_on_128plus_tokens() {
        // Verify compute_per_channel_out_scales keeps main's exact 1.85x headroom and tmax/256
        // floor even when calibrated on >= 128 tokens (no 1.25/1.60 headroom or 0.35x median floor).
        let oc = 64usize;
        let n_tok = 140usize;
        let smooth = vec![1.0f32; 8];
        let xs = vec![vec![1.0f32; 8]; n_tok];
        let mut y_row = vec![0.01f32; oc];
        y_row[0] = 10.0; // tmax = 10.0
        y_row[1] = 2.0; // tile median ~ 0.01; channel 2 sits below tmax/256
        y_row[2] = 0.001;
        let ys = vec![y_row; n_tok];

        let scales = compute_per_channel_out_scales(&xs, &ys, &smooth, oc);
        let exp0 = (10.0f32 * 1.85f32 / 127.0f32).max(1e-7);
        let exp1 = (2.0f32 * 1.85f32 / 127.0f32).max(1e-7);
        let exp2 = ((10.0f32 / 256.0f32) * 1.85f32 / 127.0f32).max(1e-7);
        assert_eq!(scales[0].to_bits(), exp0.to_bits());
        assert_eq!(scales[1].to_bits(), exp1.to_bits());
        assert_eq!(scales[2].to_bits(), exp2.to_bits());
    }

    #[test]
    fn hf_config_parses_qwen25_qwen3_and_nested_qwen35() {
        let q3_json = r#"{
            "model_type": "qwen3",
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_hidden_layers": 28,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 151936,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "tie_word_embeddings": true
        }"#;
        let q3 = LlamaConfig::from_hf_config_str(q3_json, "q3").expect("parse qwen3");
        assert!(q3.is_qwen3());
        assert!(!q3.is_qwen3_5());
        assert!(q3.tie_word_embeddings);
        assert_eq!(q3.q_proj_out_dim(), 16 * 128);

        let q35_json = r#"{
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 1024,
                "intermediate_size": 3584,
                "num_hidden_layers": 4,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "vocab_size": 248320,
                "partial_rotary_factor": 0.25,
                "linear_num_key_heads": 4,
                "linear_key_head_dim": 64,
                "linear_num_value_heads": 8,
                "linear_value_head_dim": 64,
                "linear_conv_kernel_dim": 4,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
            }
        }"#;
        let q35 = LlamaConfig::from_hf_config_str(q35_json, "q35").expect("parse qwen3.5");
        assert!(q35.is_qwen3_5());
        assert!(q35.zero_centered_norm);
        assert!(q35.attn_output_gate);
        assert_eq!(q35.rotary_dim(), 64);
        assert_eq!(q35.q_proj_out_dim(), 2 * 8 * 256);
        assert!(q35.is_linear_attn_layer(0));
        assert!(q35.is_linear_attn_layer(2));
        assert!(!q35.is_linear_attn_layer(3));
        assert_eq!(q35.gdn_qkv_dim(), 2 * 256 + 512);
    }

    /// The O16 packs whose bytes the default headroom must keep: calibrated and uncalibrated
    /// A16/O16 Qwen3 (Single, 4 OC shards), calibrated Qwen3 Global8 with an M32 prefill
    /// variant, and an uncalibrated Gemma 4 E2B Global8 M32 pack.
    fn o16_reference_packs() -> Vec<(&'static str, Vec<u8>)> {
        let model = SyntheticLlamaModel::generate(LlamaConfig::synthetic_qwen3_tiny(), 42);
        let tokens = [2usize, 7, 13, 29];
        let (_, calib) = calibrate_llama_smooth_fp32_chunks_rot(
            &model,
            &[tokens.as_slice()],
            Some(1),
            0.0,
            8,
            false,
            0,
        )
        .expect("calibrate tiny qwen3");
        let base = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            max_layers: Some(1),
            core_mode: CoreMode::Single,
            oc_shards: 4,
            weight_method: WeightQuantMethod::MseClip,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..CompileLlmOptions::default()
        };
        let (cal, _) = compile_llama_to_n40pack_calibrated(&model, &base, Some(&calib))
            .expect("calibrated A16/O16");
        let uncal_opts = CompileLlmOptions {
            allow_uncalibrated_a16: true,
            ..base.clone()
        };
        let (uncal, _) = compile_llama_to_n40pack_calibrated(&model, &uncal_opts, None)
            .expect("uncalibrated A16/O16");
        let g8_opts = CompileLlmOptions {
            core_mode: CoreMode::Global8,
            oc_shards: 1,
            fuse_qkv_mlp: true,
            n40_version: 8,
            prefill_batch: 32,
            ..base.clone()
        };
        let (cal_g8, _) = compile_llama_to_n40pack_calibrated(&model, &g8_opts, Some(&calib))
            .expect("calibrated A16/O16 Global8 M32");
        let gemma = crate::gemma4::SyntheticGemma4Model::generate(
            crate::gemma4::Gemma4Config::synthetic_e2b_tiny(),
            77,
        );
        let gemma_opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            core_mode: CoreMode::Global8,
            oc_shards: 1,
            fuse_qkv_mlp: true,
            n40_version: 8,
            prefill_batch: 32,
            weight_method: WeightQuantMethod::MseClip,
            allow_uncalibrated_a16: true,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..CompileLlmOptions::default()
        };
        let (gem, _) =
            crate::gemma4::compile_gemma4_to_n40pack_calibrated(&gemma, &gemma_opts, None)
                .expect("uncalibrated Gemma 4 E2B A16/O16");
        vec![
            ("qwen3_a16o16_calibrated", cal),
            ("qwen3_a16o16_uncalibrated", uncal),
            ("qwen3_a16o16_calibrated_g8_m32", cal_g8),
            ("gemma4_e2b_a16o16_g8_m32", gem),
        ]
    }

    /// The default headroom keeps O16 packs byte-identical.
    #[test]
    fn o16_default_headroom_keeps_packs_byte_identical() {
        n40c_sim::vm::rule5::allow_unproven_replays_in_tests();
        let golden = [
            (
                "qwen3_a16o16_calibrated",
                1_680_064,
                "11f9e15eb02a62da7c4fac5b9f37f652ece801a213c8eb15373decac5c49cd48",
            ),
            (
                "qwen3_a16o16_uncalibrated",
                1_680_064,
                "d02adb61101e453ec5fba550f43f1186fa77740bcc127bfb5f7396659de3093c",
            ),
            (
                "qwen3_a16o16_calibrated_g8_m32",
                1_712_832,
                "d224a9d69e0bbf2315578f75e864c9d5e08945c8018447ee36ec08dc2c30a1e3",
            ),
            (
                "gemma4_e2b_a16o16_g8_m32",
                4_285_367,
                "895e948608aa42aa4e1f5530e801b812bdd2e6e3d0edc704689b48dfd1697925",
            ),
        ];
        for ((name, pack), (want_name, want_len, want_sha)) in
            o16_reference_packs().into_iter().zip(golden)
        {
            assert_eq!(name, want_name);
            assert_eq!(pack.len(), want_len, "{name}");
            assert_eq!(
                n40c_ext::hex_encode(&n40c_ext::sha256_bytes(&pack)),
                want_sha,
                "{name} must stay byte-identical at the default headroom"
            );
        }
    }

    /// Check a pack built with headroom `2^log2` against the same pack at headroom 1: instruction,
    /// weight and LUT blobs and input scales identical; O16 subgraphs differ only in each
    /// post-MAC tile's base (`+k`, `k <= log2`) and, when `k < log2`, its multipliers
    /// (`/2^(log2 - k)`), and in output scales (exactly `2^log2` times); every other subgraph is
    /// byte-identical. Returns `(O16 tiles, tiles whose multipliers were divided)`.
    fn assert_widened_pack(x1: &[u8], xh: &[u8], log2: u8) -> (usize, usize) {
        let r1 = N40PackReader::parse(x1).expect("parse x1");
        let rh = N40PackReader::parse(xh).expect("parse xh");
        let factor = f32::from(1u8 << log2);
        let (mut tiles, mut folded) = (0usize, 0usize);
        for e in r1
            .manifest
            .entries
            .iter()
            .filter(|e| e.name.ends_with(".n40"))
        {
            let raw1 = r1.read_entry(&e.name).expect("entry x1");
            let rawh = rh.read_entry(&e.name).expect("entry xh");
            let m1 = N40File::parse(&raw1).expect("n40 x1");
            let mh = N40File::parse(&rawh).expect("n40 xh");
            let o16 = crate::sim::load_sim_plan(&m1).is_ok_and(|p| p.out_act_bits == 16);
            if !o16 {
                assert_eq!(raw1, rawh, "{}: non-O16 subgraph must not change", e.name);
                continue;
            }
            assert_eq!(m1.bundles.len(), mh.bundles.len());
            for (b1, bh) in m1.bundles.iter().zip(&mh.bundles) {
                for (t1, th) in b1.inputs.iter().zip(&bh.inputs) {
                    assert_eq!(t1.scales, th.scales, "{}: input scale", e.name);
                }
                for (t1, th) in b1.outputs.iter().zip(&bh.outputs) {
                    assert_eq!(t1.scales.len(), th.scales.len());
                    for (a, b) in t1.scales.iter().zip(&th.scales) {
                        assert_eq!(*b, factor * *a, "{}: output scale", e.name);
                    }
                }
                assert_eq!(b1.blobs.len(), bh.blobs.len());
                for (x, y) in b1.blobs.iter().zip(&bh.blobs) {
                    assert_eq!(x.kind, y.kind);
                    assert_eq!(x.data.len(), y.data.len(), "{}: blob length", e.name);
                    if x.kind != n40c_container::BlobKind::Params {
                        assert_eq!(x.data, y.data, "{}: {:?} blob", e.name, x.kind);
                        continue;
                    }
                    for (a, b) in x
                        .data
                        .as_chunks::<512>()
                        .0
                        .iter()
                        .zip(y.data.as_chunks::<512>().0)
                    {
                        if a == b && a.iter().all(|&v| v == 0) {
                            continue;
                        }
                        tiles += 1;
                        assert_eq!(a[..192], b[..192], "{}: bias", e.name);
                        assert_eq!(a[448..496], b[448..496], "{}: nibbles", e.name);
                        assert_eq!(a[497..], b[497..], "{}", e.name);
                        // The base takes k of the log2 and the multipliers the rest.
                        let k = b[496].checked_sub(a[496]).expect("the base never falls");
                        assert!(k <= log2, "{}: base +{k}", e.name);
                        let d = log2 - k;
                        if d == 0 {
                            assert_eq!(a[192..448], b[192..448], "{}: multipliers", e.name);
                        } else {
                            folded += 1;
                            for lane in 0..64 {
                                for (lo, hi) in [(192, 256), (320, 384)] {
                                    let m = |t: &[u8; 512]| {
                                        u32::from(t[lo + lane]) | (u32::from(t[hi + lane]) << 8)
                                    };
                                    let round = 1u32 << (d - 1);
                                    assert_eq!(m(b), (m(a) + round) >> d, "{}", e.name);
                                }
                            }
                        }
                    }
                }
            }
        }
        (tiles, folded)
    }

    /// An O16 tile outside the hardware limits (bit 6 of the base, or a lane shift above 48) is
    /// refused by the host simulator and by the static validator, also when no `@MMA` marks the
    /// file as O16 and only the output shape says so.
    #[test]
    fn o16_tiles_outside_the_limits_are_refused() {
        n40c_sim::vm::rule5::allow_unproven_replays_in_tests();
        let (_, pack) = o16_reference_packs()
            .into_iter()
            .next()
            .expect("reference pack");
        let reader = N40PackReader::parse(&pack).expect("parse");
        let entry = reader
            .manifest
            .entries
            .iter()
            .find(|e| e.name.ends_with(".n40"))
            .expect("a subgraph");
        let good = N40File::parse(&reader.read_entry(&entry.name).expect("entry")).expect("n40");
        assert!(crate::sim::CachedNpu40Linear::from_n40(&good).is_ok());
        assert_eq!(n40c_isa::validate_container(&good).errors().count(), 0);
        for (base, nib) in [(0x48u8, 0u8), (52, 0xff)] {
            let mut bad = good.clone();
            let params = bad.bundles[0]
                .blobs
                .iter_mut()
                .find(|b| b.kind == n40c_container::BlobKind::Params)
                .expect("params");
            params.data[496] = base;
            params.data[448] = nib;
            let sim = crate::sim::CachedNpu40Linear::from_n40(&bad)
                .map(|_| ())
                .unwrap_err();
            assert!(sim.contains("O16 tile 0"), "{sim}");
            let report = n40c_isa::validate_container(&bad);
            assert!(
                report.errors().any(|f| f.message.contains("O16 limits")),
                "validator must refuse base 0x{base:02x} nibble 0x{nib:02x}"
            );
            let mut no_mma = bad.clone();
            no_mma.mma.clear();
            assert!(
                n40c_isa::validate_container(&no_mma)
                    .errors()
                    .any(|f| f.message.contains("O16 limits")),
                "validator must infer O16 from the output shape (base 0x{base:02x})"
            );
        }
        let mut good_no_mma = good.clone();
        good_no_mma.mma.clear();
        assert!(
            !n40c_isa::validate_container(&good_no_mma)
                .errors()
                .any(|f| f.message.contains("O16 limits"))
        );
    }

    /// `n40c validate` warns about an active O16 lane whose exponent is below 0 (right-shift
    /// only applies no scale there) without refusing the file, and stays quiet on valid tiles.
    #[test]
    fn validate_warns_about_active_o16_lanes_below_zero() {
        n40c_sim::vm::rule5::allow_unproven_replays_in_tests();
        let (_, pack) = o16_reference_packs()
            .into_iter()
            .next()
            .expect("reference pack");
        let reader = N40PackReader::parse(&pack).expect("parse");
        let entry = reader
            .manifest
            .entries
            .iter()
            .find(|e| e.name.ends_with(".n40"))
            .expect("a subgraph");
        let good = N40File::parse(&reader.read_entry(&entry.name).expect("entry")).expect("n40");
        let below_zero =
            |r: &n40c_isa::ValidationReport| r.warnings().any(|f| f.message.contains("below 0"));
        assert!(!below_zero(&n40c_isa::validate_container(&good)));
        let mut bad = good.clone();
        let params = bad.bundles[0]
            .blobs
            .iter_mut()
            .find(|b| b.kind == n40c_container::BlobKind::Params)
            .expect("params");
        // Lane 0: base 0, nibble 0, multiplier 1 -> exponent -15.
        params.data[496] = 0;
        params.data[448] &= 0xf0;
        params.data[192] = 1;
        let report = n40c_isa::validate_container(&bad);
        assert!(below_zero(&report));
        assert_eq!(report.errors().count(), 0);
    }

    #[test]
    fn o16_headroom_4_changes_only_o16_scales_and_bases() {
        n40c_sim::vm::rule5::allow_unproven_replays_in_tests();
        let model = SyntheticLlamaModel::generate(LlamaConfig::synthetic_qwen3_tiny(), 42);
        let tokens = [2usize, 7, 13, 29];
        let (_, calib) = calibrate_llama_smooth_fp32_chunks_rot(
            &model,
            &[tokens.as_slice()],
            Some(1),
            0.0,
            8,
            false,
            0,
        )
        .expect("calibrate tiny qwen3");
        let base = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            max_layers: Some(1),
            core_mode: CoreMode::Global8,
            oc_shards: 1,
            fuse_qkv_mlp: true,
            n40_version: 8,
            prefill_batch: 32,
            weight_method: WeightQuantMethod::MseClip,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..CompileLlmOptions::default()
        };
        // Fully A16/O16, and A16/O16 only on down_proj and lm_head with A8/O8 elsewhere (decode
        // only on the mixed pack).
        let o16_roles = BTreeSet::from(["down_proj".to_string(), "lm_head".to_string()]);
        let mixed = CompileLlmOptions {
            knobs: Npu40GemmIsaKnobs::default(),
            a16_projs: o16_roles.clone(),
            o16_projs: o16_roles,
            prefill_batch: 0,
            ..base.clone()
        };
        for opts in [base, mixed] {
            let (x1, _) = compile_llama_to_n40pack_calibrated(&model, &opts, Some(&calib))
                .expect("headroom 1");
            let x4_opts = CompileLlmOptions {
                o16_out_headroom: O16Headroom::X4,
                ..opts.clone()
            };
            let (x4, _) = compile_llama_to_n40pack_calibrated(&model, &x4_opts, Some(&calib))
                .expect("headroom 4");
            assert_ne!(x1, x4);
            let (tiles, _) = assert_widened_pack(&x1, &x4, 2);
            assert!(tiles > 0, "the pack has O16 tiles");
        }
    }

    /// Smallest room any O16 post-MAC tile of `pack` has left: `min(63 - base, 48 - lane shift)`.
    fn o16_pack_room(pack: &[u8]) -> i32 {
        let r = N40PackReader::parse(pack).expect("parse");
        let mut room = i32::MAX;
        for e in r
            .manifest
            .entries
            .iter()
            .filter(|e| e.name.ends_with(".n40"))
        {
            let m = N40File::parse(&r.read_entry(&e.name).expect("entry")).expect("n40");
            if !crate::sim::load_sim_plan(&m).is_ok_and(|p| p.out_act_bits == 16) {
                continue;
            }
            for b in &m.bundles {
                for blob in b
                    .blobs
                    .iter()
                    .filter(|x| x.kind == n40c_container::BlobKind::Params)
                {
                    for t in blob.data.as_chunks::<512>().0 {
                        if t.iter().all(|&v| v == 0) {
                            continue;
                        }
                        room = room
                            .min(63 - i32::from(t[496]))
                            .min(n40c_quant::NPU40_O16_EXP_MAX - n40c_quant::o16_tile_max_exp(t));
                    }
                }
            }
        }
        room
    }

    /// A pack whose tightest O16 tile has no room left (every base raised by that room through
    /// `param_shift_offset`) takes the headroom in that tile's multipliers, and the widened pack
    /// still differs from the headroom-1 pack only as [`assert_widened_pack`] allows.
    #[test]
    fn o16_headroom_divides_the_multipliers_of_a_pack_tile_without_room() {
        let model = SyntheticLlamaModel::generate(LlamaConfig::synthetic_qwen3_tiny(), 42);
        let tokens = [2usize, 7, 13, 29];
        let (_, calib) = calibrate_llama_smooth_fp32_chunks_rot(
            &model,
            &[tokens.as_slice()],
            Some(1),
            0.0,
            8,
            false,
            0,
        )
        .expect("calibrate tiny qwen3");
        let base = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            max_layers: Some(1),
            core_mode: CoreMode::Global8,
            oc_shards: 1,
            fuse_qkv_mlp: true,
            n40_version: 8,
            prefill_batch: 32,
            weight_method: WeightQuantMethod::MseClip,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..CompileLlmOptions::default()
        };
        let (x1, _) =
            compile_llama_to_n40pack_calibrated(&model, &base, Some(&calib)).expect("headroom 1");
        let room = o16_pack_room(&x1);
        assert!((0..63).contains(&room), "room {room}");
        let tight = CompileLlmOptions {
            knobs: Npu40GemmIsaKnobs {
                param_shift_offset: base.knobs.param_shift_offset + room,
                ..base.knobs
            },
            ..base
        };
        let (y1, _) = compile_llama_to_n40pack_calibrated(&model, &tight, Some(&calib))
            .expect("headroom 1, no room");
        assert_eq!(o16_pack_room(&y1), 0);
        let y4_opts = CompileLlmOptions {
            o16_out_headroom: O16Headroom::X4,
            ..tight.clone()
        };
        let (y4, _) = compile_llama_to_n40pack_calibrated(&model, &y4_opts, Some(&calib))
            .expect("headroom 4, no room");
        let (tiles, folded) = assert_widened_pack(&y1, &y4, 2);
        assert!(tiles > 0, "the pack has O16 tiles");
        assert!(folded > 0, "a tile without room divides its multipliers");
    }

    #[test]
    fn single_unfused_qwen3_preserves_legacy_partition_when_under_budget() {
        let model = SyntheticLlamaModel::generate(LlamaConfig::synthetic_qwen3_tiny(), 42);
        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            max_layers: Some(1),
            core_mode: CoreMode::Single,
            oc_shards: 4,
            fuse_qkv_mlp: false,
            weight_method: WeightQuantMethod::MseClip,
            ..CompileLlmOptions::default()
        };
        let (pack, rep) = compile_llama_to_n40pack_calibrated(&model, &opts, None)
            .expect("compile single unfused qwen3");
        // K/V are 128x256 (2 OC tiles < 4 requested shards, 32 KiB packed <= 56 MiB):
        // legacy Single partition keeps 1 carrier each, yielding 26 subgraphs total
        // (q=4, k=1, v=1, o=4, gate=4, up=4, down=4, lm_head=4).
        assert_eq!(rep.subgraphs_emitted, 26);
        assert_eq!(pack.len(), 1_680_064);
        assert_eq!(
            n40c_ext::hex_encode(&n40c_ext::sha256_bytes(&pack)),
            "347aacbee5a468779859ee1cbe2e7cbcc4ff06cdcd87dbb6bd1f8c99f2bf3448",
            "Single unfused Qwen3 pack must stay byte-identical"
        );
        let reader = N40PackReader::parse(&pack).expect("parse single unfused qwen3 pack");
        let manifest = &reader.manifest;
        assert!(manifest.find_entry("layer_00_k_proj.n40").is_some());
        assert!(manifest.find_entry("layer_00_v_proj.n40").is_some());
        assert!(manifest.find_entry("layer_00_k_proj_s0.n40").is_none());
        assert!(manifest.find_entry("layer_00_v_proj_s0.n40").is_none());
        assert!(manifest.find_entry("layer_00_q_proj_s0.n40").is_some());
        assert!(manifest.find_entry("layer_00_q_proj_s3.n40").is_some());
    }

    #[test]
    fn llama_dual_variant_global8_prefill_m32_shares_weights_and_keeps_lm_head_decode_only() {
        let model = SyntheticLlamaModel::generate(LlamaConfig::synthetic_qwen3_tiny(), 42);
        let base_opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            max_layers: Some(1),
            core_mode: CoreMode::Global8,
            oc_shards: 1,
            fuse_qkv_mlp: true,
            weight_method: WeightQuantMethod::MseClip,
            allow_uncalibrated_a16: true,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..CompileLlmOptions::default()
        };
        let (base_pack, _) =
            compile_llama_to_n40pack_calibrated(&model, &base_opts, None).expect("base compile");
        let base_reader = N40PackReader::parse(&base_pack).expect("parse base pack");
        assert!(
            !base_reader
                .manifest
                .required_features
                .iter()
                .any(|f| f == n40c_ext::FEATURE_BATCHED_GEMM_V1),
            "default prefill_batch=0 must not set batched_gemm_v1"
        );

        let mut batched_opts = base_opts.clone();
        batched_opts.prefill_batch = 32;
        let (batched_pack, _) = compile_llama_to_n40pack_calibrated(&model, &batched_opts, None)
            .expect("batched compile");
        let reader = N40PackReader::parse(&batched_pack).expect("parse batched pack");
        assert!(
            reader
                .manifest
                .required_features
                .iter()
                .any(|f| f == n40c_ext::FEATURE_BATCHED_GEMM_V1),
            "prefill_batch=32 must require batched_gemm_v1"
        );
        assert_ne!(reader.header.flags & n40c_ext::FLAG_HAS_BATCHED_PREFILL, 0);

        // Body projection must expose both M=1 and M=32 PlanarTileMajor / PlanarPerOcTile variants.
        let gu_bytes = reader
            .read_entry("layer_00_gate_up_proj.n40")
            .expect("read gate_up");
        let gu_file = n40c_container::N40File::parse(&gu_bytes).expect("parse gate_up");
        assert!(n40c_sim::validate_container(&gu_file).is_ok());
        assert_eq!(gu_file.header.format_version, 8);
        let gu_mma = gu_file.mma[0].decode_json().expect("decode gate_up @MMA");
        let vars = gu_mma["n40c_sim"]["gemm_variants_v1"]["variants"]
            .as_array()
            .expect("variants array");
        assert_eq!(vars.len(), 2);
        assert_eq!(vars[0]["rows"], 1);
        assert_eq!(vars[1]["rows"], 32);
        assert_eq!(vars[1]["input_layout"], "planar_tile_major");
        assert_eq!(vars[1]["output_layout"], "planar_per_oc_tile");

        // lm_head stays decode-only (no gemm_variants_v1).
        let lm_bytes = reader.read_entry("lm_head.n40").expect("read lm_head");
        let lm_file = n40c_container::N40File::parse(&lm_bytes).expect("parse lm_head");
        let lm_mma = lm_file.mma[0].decode_json().expect("decode lm_head @MMA");
        assert!(
            lm_mma["n40c_sim"].get("gemm_variants_v1").is_none(),
            "lm_head must remain decode-only"
        );
    }

    #[test]
    fn llama_prefill_rows_by_role_share_plain_pack_payloads() {
        use n40c_container::{BlobKind, N40File};

        fn payloads<'a>(file: &'a N40File, kind: &BlobKind) -> Vec<&'a [u8]> {
            file.bundles
                .iter()
                .flat_map(|bundle| &bundle.blobs)
                .filter(|blob| &blob.kind == kind)
                .map(|blob| &blob.data[..])
                .collect()
        }

        fn assert_projection_rows(
            plain: &N40PackReader<'_>,
            mixed: &N40PackReader<'_>,
            entry: &str,
            rows: usize,
        ) {
            let plain = N40File::parse(&plain.read_entry(entry).unwrap()).unwrap();
            let mixed = N40File::parse(&mixed.read_entry(entry).unwrap()).unwrap();
            let mma = mixed.mma[0].decode_json().unwrap();
            let variants = mma["n40c_sim"]["gemm_variants_v1"]["variants"]
                .as_array()
                .unwrap();
            assert_eq!(variants.len(), 2, "{entry}");
            assert_eq!(variants[0]["rows"], 1, "{entry}");
            assert_eq!(variants[1]["rows"], rows, "{entry}");
            for kind in [BlobKind::Weights, BlobKind::Params] {
                let expected = payloads(&plain, &kind);
                assert!(!expected.is_empty(), "{entry}: {kind:?}");
                assert_eq!(payloads(&mixed, &kind), expected, "{entry}: {kind:?}");
            }
        }

        let model = SyntheticLlamaModel::generate(LlamaConfig::synthetic_qwen3_tiny(), 42);
        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            max_layers: Some(1),
            core_mode: CoreMode::Global8,
            oc_shards: 1,
            fuse_qkv_mlp: true,
            prefill_batch: 64,
            weight_method: WeightQuantMethod::MseClip,
            allow_uncalibrated_a16: true,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..CompileLlmOptions::default()
        };
        let compile = |opts: &CompileLlmOptions| {
            compile_llama_to_n40pack_calibrated(&model, opts, None)
                .unwrap()
                .0
        };
        let plain_pack = compile(&opts);
        assert_eq!(
            plain_pack,
            compile(&CompileLlmOptions {
                prefill_rows: BTreeMap::new(),
                ..opts.clone()
            })
        );
        let roles = [
            ("qkv_proj", 32usize),
            ("o_proj", 32),
            ("gate_up_proj", 32),
            ("down_proj", 64),
        ];
        assert_eq!(
            plain_pack,
            compile(&CompileLlmOptions {
                prefill_rows: roles
                    .iter()
                    .map(|&(role, _)| (role.to_string(), 64))
                    .collect(),
                ..opts.clone()
            })
        );
        let mixed_opts = CompileLlmOptions {
            prefill_rows: roles
                .iter()
                .filter(|&&(_, rows)| rows != 64)
                .map(|&(role, rows)| (role.to_string(), rows))
                .collect(),
            ..opts.clone()
        };
        let mixed_pack = compile(&mixed_opts);
        let plain = N40PackReader::parse(&plain_pack).unwrap();
        let mixed = N40PackReader::parse(&mixed_pack).unwrap();
        assert_eq!(
            plain.read_entry("lm_head.n40").unwrap(),
            mixed.read_entry("lm_head.n40").unwrap()
        );
        for (role, rows) in roles {
            assert_projection_rows(&plain, &mixed, &format!("layer_00_{role}.n40"), rows);
        }

        let plain_pack = compile(&CompileLlmOptions {
            oc_shards: 2,
            ..opts
        });
        let mixed_pack = compile(&CompileLlmOptions {
            oc_shards: 2,
            ..mixed_opts
        });
        let plain = N40PackReader::parse(&plain_pack).unwrap();
        let mixed = N40PackReader::parse(&mixed_pack).unwrap();
        for entry in [
            "layer_00_gate_up_proj_s0.n40",
            "layer_00_gate_up_proj_s1.n40",
        ] {
            assert_projection_rows(&plain, &mixed, entry, 32);
        }
        for reader in [&plain, &mixed] {
            assert!(
                reader
                    .manifest
                    .find_entry("layer_00_gate_up_proj.n40")
                    .is_none()
            );
            assert!(
                reader
                    .manifest
                    .find_entry("layer_00_gate_up_proj_s2.n40")
                    .is_none()
            );
        }
    }

    #[test]
    fn llama_prefill_rows_reject_invalid_overrides() {
        let model = SyntheticLlamaModel::generate(LlamaConfig::synthetic_qwen3_tiny(), 42);
        for (batch, role, rows, fused, layers, expected) in [
            (0, "o_proj", 32, true, 1, "requires --prefill-batch"),
            (64, "o_proj", 1, true, 1, "expected 2..=1024"),
            (64, "o_proj", 1025, true, 1, "expected 2..=1024"),
            (64, "bogus", 32, true, 1, "'bogus' is not a body projection"),
            (
                64,
                "lm_head",
                32,
                true,
                1,
                "'lm_head' is not a body projection",
            ),
            (
                64,
                "q_proj",
                32,
                true,
                1,
                "'q_proj' is not a body projection",
            ),
            (
                64,
                "gate_proj",
                32,
                true,
                1,
                "'gate_proj' is not a body projection",
            ),
            (
                64,
                "qkv_proj",
                32,
                false,
                1,
                "'qkv_proj' is not a body projection",
            ),
            (
                64,
                "gate_up_proj",
                32,
                false,
                1,
                "'gate_up_proj' is not a body projection",
            ),
            (
                64,
                "down_proj",
                32,
                true,
                0,
                "'down_proj' is not a body projection",
            ),
        ] {
            let opts = CompileLlmOptions {
                prefill_batch: batch,
                prefill_rows: BTreeMap::from([(role.to_string(), rows)]),
                fuse_qkv_mlp: fused,
                max_layers: Some(layers),
                ..CompileLlmOptions::default()
            };
            let err = compile_llama_to_n40pack_calibrated(&model, &opts, None)
                .unwrap_err()
                .to_string();
            assert!(err.contains(expected), "{err}");
        }
    }

    #[test]
    fn a16_o16_llama_refuses_uncalibrated_and_partial_calib_unless_allowed() {
        // Keep each projection shard at one output tile for every activation mode.
        let model = SyntheticLlamaModel::generate(
            LlamaConfig {
                num_attention_heads: 4,
                num_key_value_heads: 4,
                intermediate_size: 256,
                vocab_size: 256,
                ..LlamaConfig::synthetic_qwen3_tiny()
            },
            42,
        );
        let tokens = [2usize, 7, 13, 29];
        let base = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            max_layers: Some(1),
            core_mode: CoreMode::Single,
            oc_shards: 4,
            weight_method: WeightQuantMethod::MseClip,
            ..CompileLlmOptions::default()
        };

        // Default A8/O8 without calibration remains allowed.
        assert!(compile_llama_to_n40pack_calibrated(&model, &base, None).is_ok());

        let mut cases: Vec<(&str, CompileLlmOptions)> = vec![
            (
                "A16->O16",
                CompileLlmOptions {
                    knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
                    ..base.clone()
                },
            ),
            (
                "A16->O8",
                CompileLlmOptions {
                    knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 8),
                    ..base.clone()
                },
            ),
            (
                "A8->O16",
                CompileLlmOptions {
                    knobs: Npu40GemmIsaKnobs::default().with_act_bits(8, 16),
                    ..base.clone()
                },
            ),
            (
                "selective a16_projs",
                CompileLlmOptions {
                    a16_projs: BTreeSet::from(["down_proj".to_string()]),
                    ..base.clone()
                },
            ),
            (
                "selective o16_projs",
                CompileLlmOptions {
                    o16_projs: BTreeSet::from(["lm_head".to_string()]),
                    ..base.clone()
                },
            ),
        ];

        let empty_calib = LlamaCalibData::default();
        for (label, opts) in &mut cases {
            let err_none = compile_llama_to_n40pack_calibrated(&model, opts, None).unwrap_err();
            let msg = err_none.to_string();
            assert!(
                msg.contains("--calib-tokens-file") && msg.contains("--allow-uncalibrated-a16"),
                "{label}: unexpected entry error: {msg}"
            );

            let err_empty =
                compile_llama_to_n40pack_calibrated(&model, opts, Some(&empty_calib)).unwrap_err();
            assert!(
                err_empty.to_string().contains("no calibrated output scale"),
                "{label}: unexpected fallback-site error: {err_empty}"
            );

            let mut allowed = opts.clone();
            allowed.allow_uncalibrated_a16 = true;
            compile_llama_to_n40pack_calibrated(&model, &allowed, None).unwrap_or_else(|e| {
                panic!("{label}: allow_uncalibrated_a16=true must succeed: {e}")
            });
        }

        // Real calibration passes both unfused and fused, while missing or malformed projection
        // scales fail closed at the fallback site unless allow_uncalibrated_a16=true.
        let (_, full_calib) = calibrate_llama_smooth_fp32_chunks_rot(
            &model,
            &[tokens.as_slice()],
            Some(1),
            0.0,
            8,
            false,
            0,
        )
        .expect("calibrate tiny qwen3");

        let opts_unfused = CompileLlmOptions {
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            fuse_qkv_mlp: false,
            ..base.clone()
        };
        let opts_fused = CompileLlmOptions {
            fuse_qkv_mlp: true,
            ..opts_unfused.clone()
        };
        compile_llama_to_n40pack_calibrated(&model, &opts_unfused, Some(&full_calib))
            .expect("calibrated unfused A16->O16 must succeed");
        compile_llama_to_n40pack_calibrated(&model, &opts_fused, Some(&full_calib))
            .expect("calibrated fused A16->O16 must succeed");

        let mut missing_q = full_calib.clone();
        missing_q.out_scales.remove("layer_00_q_proj");
        assert!(
            compile_llama_to_n40pack_calibrated(&model, &opts_unfused, Some(&missing_q)).is_err(),
            "missing layer_00_q_proj scale must fail closed (unfused)"
        );
        assert!(
            compile_llama_to_n40pack_calibrated(&model, &opts_fused, Some(&missing_q)).is_err(),
            "missing layer_00_q_proj scale must fail closed (fused qkv_proj)"
        );

        let mut bad_len = full_calib.clone();
        bad_len
            .out_scales
            .insert("layer_00_o_proj".to_string(), vec![0.1, 0.2]);
        assert!(
            compile_llama_to_n40pack_calibrated(&model, &opts_unfused, Some(&bad_len)).is_err(),
            "malformed out_scales length (!= 1 and != oc) must fail closed"
        );

        let mut empty_vec = full_calib.clone();
        empty_vec
            .out_scales
            .insert("layer_00_o_proj".to_string(), Vec::new());
        assert!(
            compile_llama_to_n40pack_calibrated(&model, &opts_unfused, Some(&empty_vec)).is_err(),
            "empty out_scales vec must fail closed"
        );

        // Mixed-precision pack (only lm_head is O16, body is A8/O8): removing an A8/O8 body
        // projection scale must still fail closed rather than silently falling back to row-RMS.
        let opts_mixed_lm = CompileLlmOptions {
            o16_projs: BTreeSet::from(["lm_head".to_string()]),
            fuse_qkv_mlp: false,
            ..base.clone()
        };
        compile_llama_to_n40pack_calibrated(&model, &opts_mixed_lm, Some(&full_calib))
            .expect("fully calibrated mixed lm_head-O16 pack must succeed");
        let mut missing_body_a8 = full_calib;
        missing_body_a8.out_scales.remove("layer_00_q_proj");
        assert!(
            compile_llama_to_n40pack_calibrated(&model, &opts_mixed_lm, Some(&missing_body_a8))
                .is_err(),
            "mixed pack with O16 lm_head must refuse A8/O8 body row-RMS fallback"
        );
        let mut opts_mixed_lm_allow = opts_mixed_lm;
        opts_mixed_lm_allow.allow_uncalibrated_a16 = true;
        compile_llama_to_n40pack_calibrated(&model, &opts_mixed_lm_allow, Some(&missing_body_a8))
            .expect("mixed pack with allow_uncalibrated_a16=true must succeed");

        // Zero-token calibration must fail closed instead of manufacturing floor scales.
        assert!(
            calibrate_llama_smooth_fp32_chunks_rot(&model, &[], Some(1), 0.0, 8, false, 0).is_err()
        );
        assert!(
            calibrate_llama_smooth_fp32_chunks_rot(&model, &[&[], &[]], Some(1), 0.0, 8, false, 0)
                .is_err()
        );
        assert!(calibrate_llama_smooth_fp32(&model, &[], Some(1), 0.0, 8).is_err());

        // Unused 16-bit selectors on an A8/O8-only build must stay allowed and byte-identical.
        let (a8_plain, _) =
            compile_llama_to_n40pack_calibrated(&model, &base, None).expect("plain A8");
        let opts_unused_qkv = CompileLlmOptions {
            o16_projs: BTreeSet::from(["qkv_proj".to_string()]),
            fuse_qkv_mlp: false,
            ..base.clone()
        };
        assert!(!model.config.emits_any_a16(&opts_unused_qkv));
        let (a8_unused, _) = compile_llama_to_n40pack_calibrated(&model, &opts_unused_qkv, None)
            .expect("unused --o16-projs qkv_proj on unfused build must succeed");
        assert_eq!(
            a8_plain, a8_unused,
            "unused 16-bit selector must keep unfused A8/O8 pack byte-identical"
        );
        let opts_zero_layers = CompileLlmOptions {
            max_layers: Some(0),
            a16_projs: BTreeSet::from(["down_proj".to_string()]),
            ..base
        };
        assert!(!model.config.emits_any_a16(&opts_zero_layers));
        compile_llama_to_n40pack_calibrated(&model, &opts_zero_layers, None)
            .expect("unused layer selector with max_layers=0 must succeed");
    }

    #[test]
    fn kanana2_o_text_nested_config_and_unaligned_vocab_compile() {
        let cfg_json = r#"{
            "architectures": ["Kanana2OForConditionalGeneration"],
            "model_type": "kanana2_o",
            "text_config": {
                "model_type": "kanana2_o_text",
                "hidden_size": 256,
                "intermediate_size": 512,
                "num_hidden_layers": 2,
                "num_attention_heads": 6,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "vocab_size": 519,
                "max_position_embeddings": 32768,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000,
                "bos_token_id": 128000,
                "eos_token_id": 128010
            }
        }"#;
        let cfg = LlamaConfig::from_hf_config_str(cfg_json, "kanana2-o-synth").unwrap();
        assert!(cfg.is_qwen3());
        assert!(cfg.tie_word_embeddings);
        assert_eq!(cfg.tensor_prefix, "model.language_model");
        assert_eq!(cfg.vocab_size, 519);
        assert_eq!(cfg.num_loops, 1);

        let model = SyntheticLlamaModel::generate(cfg, 0xCA02);
        let tokens = [1usize, 5, 19, 123, 518];
        let (_logits, calib) = calibrate_llama_smooth_fp32(&model, &tokens, None, 0.0, 8).unwrap();
        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            core_mode: CoreMode::Global8,
            oc_shards: 1,
            fuse_qkv_mlp: true,
            n40_version: 8,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            prefill_batch: 32,
            ..Default::default()
        };
        let (pack, summary) =
            compile_llama_to_n40pack_calibrated(&model, &opts, Some(&calib)).unwrap();
        assert_eq!(summary.layers_compiled, 2);
        let rep = verify_llama_n40pack(&model, &pack, &tokens).unwrap();
        assert!(
            rep.mean_logit_cosine > 0.999,
            "unaligned-vocab kanana2_o_text cosine too low: {:.6}",
            rep.mean_logit_cosine
        );
    }

    #[test]
    fn nanbeige_looped_llama_calibrate_compile_and_verify() {
        let cfg_json = r#"{
            "architectures": ["NanbeigeForCausalLM"],
            "model_type": "nanbeige",
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": 512,
            "max_position_embeddings": 4096,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0,
            "num_loops": 2,
            "skip_loop_final_norm": false,
            "tie_word_embeddings": false
        }"#;
        let cfg = LlamaConfig::from_hf_config_str(cfg_json, "nanbeige-synth").unwrap();
        assert_eq!(cfg.num_loops, 2);
        assert!(!cfg.skip_loop_final_norm);
        assert!(!cfg.is_qwen3());

        let tokens = [1usize, 7, 23, 45, 99];
        for (skip_norm, smooth_alpha) in [(false, 0.5f32), (true, 0.0f32)] {
            let mut c = cfg.clone();
            c.skip_loop_final_norm = skip_norm;
            let model = SyntheticLlamaModel::generate(c.clone(), 0x4B02);
            let (ref2, _) = forward_llama_fp32_with_calib(&model, &tokens, None).unwrap();

            let mut c1 = c.clone();
            c1.num_loops = 1;
            let model1 = SyntheticLlamaModel::generate(c1, 0x4B02);
            let (ref1, _) = forward_llama_fp32_with_calib(&model1, &tokens, None).unwrap();
            let diff_1_vs_2 = cosine_f32(&ref1[4], &ref2[4]);
            assert!(
                diff_1_vs_2 < 0.99,
                "2-loop reference must differ from 1-loop reference (cos={diff_1_vs_2:.6})"
            );

            let (_logits, calib) =
                calibrate_llama_smooth_fp32(&model, &tokens, None, smooth_alpha, 8).unwrap();
            let opts = CompileLlmOptions {
                bits: 8,
                lm_head_bits: 8,
                core_mode: CoreMode::Global8,
                oc_shards: 1,
                fuse_qkv_mlp: true,
                n40_version: 8,
                knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
                prefill_batch: 32,
                ..Default::default()
            };
            let (pack, _) =
                compile_llama_to_n40pack_calibrated(&model, &opts, Some(&calib)).unwrap();
            let reader = N40PackReader::parse(&pack).unwrap();
            assert_eq!(
                reader
                    .manifest
                    .entries
                    .iter()
                    .any(|e| e.name == "loop_final_norm"),
                !skip_norm
            );
            let rep = verify_llama_n40pack(&model, &pack, &tokens).unwrap();
            assert!(
                rep.mean_logit_cosine > 0.999,
                "looped verify cosine too low (skip_norm={skip_norm}): {:.6}",
                rep.mean_logit_cosine
            );
            let eval = eval_llm_n40pack_chunks(&model, &pack, &[&tokens]).unwrap();
            assert!(
                eval.mean_kl_div < 0.01,
                "looped eval KL too high (skip_norm={skip_norm}): {:.6}",
                eval.mean_kl_div
            );
        }
    }

    #[test]
    fn granite_mup_multipliers_calibrate_compile_and_verify() {
        let cfg_json = r#"{
            "architectures": ["GraniteForCausalLM"],
            "model_type": "granite",
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 2,
            "num_attention_heads": 6,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": 512,
            "max_position_embeddings": 4096,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000000.0,
            "embedding_multiplier": 2.0,
            "residual_multiplier": 0.5,
            "attention_multiplier": 0.015625,
            "logits_scaling": 4.0,
            "tie_word_embeddings": false
        }"#;
        let cfg = LlamaConfig::from_hf_config_str(cfg_json, "granite-synth").unwrap();
        assert_eq!(cfg.embedding_multiplier, 2.0);
        assert_eq!(cfg.residual_multiplier, 0.5);
        assert_eq!(cfg.attention_multiplier, Some(0.015625));
        assert_eq!(cfg.logits_scaling, 4.0);

        let tokens = [1usize, 7, 23, 45, 99];
        let model = SyntheticLlamaModel::generate(cfg.clone(), 0x6A02);
        let (ref_mup, _) = forward_llama_fp32_with_calib(&model, &tokens, None).unwrap();

        let mut base_cfg = cfg;
        base_cfg.embedding_multiplier = 1.0;
        base_cfg.residual_multiplier = 1.0;
        base_cfg.attention_multiplier = None;
        base_cfg.logits_scaling = 1.0;
        let base_model = SyntheticLlamaModel::generate(base_cfg, 0x6A02);
        let (ref_base, _) = forward_llama_fp32_with_calib(&base_model, &tokens, None).unwrap();
        assert!(
            cosine_f32(&ref_mup[4], &ref_base[4]) < 0.995,
            "Granite muP multipliers must change reference logits"
        );

        let (_logits, calib) = calibrate_llama_smooth_fp32(&model, &tokens, None, 0.0, 8).unwrap();
        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            core_mode: CoreMode::Global8,
            oc_shards: 1,
            fuse_qkv_mlp: true,
            n40_version: 8,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            prefill_batch: 32,
            ..Default::default()
        };
        let (pack, _) = compile_llama_to_n40pack_calibrated(&model, &opts, Some(&calib)).unwrap();
        let rep = verify_llama_n40pack(&model, &pack, &tokens).unwrap();
        assert!(
            rep.mean_logit_cosine > 0.999,
            "Granite verify cosine too low: {:.6}",
            rep.mean_logit_cosine
        );
        let eval = eval_llm_n40pack_chunks(&model, &pack, &[&tokens]).unwrap();
        assert!(
            eval.mean_kl_div < 0.01,
            "Granite eval KL too high: {:.6}",
            eval.mean_kl_div
        );
    }

    #[test]
    fn bits_map_rules_take_precedence_and_fused_members_must_agree() {
        let parse = |json: &str| parse_bits_map(json, 4);
        let rules = parse(
            r#"{"rules": [
                {"layers": "*", "role": "down", "bits": 6},
                {"layers": "0", "role": "down_proj", "bits": 2},
                {"layers": "edges", "role": "o_proj", "bits": 8},
                {"layers": "-1", "role": "lm_head", "bits": 6}
            ]}"#,
        )
        .expect("parse");
        assert_eq!(rules[0].layers, (0..4).collect());
        assert_eq!(rules[1].layers, BTreeSet::from([0]));
        assert_eq!(rules[2].layers, BTreeSet::from([0, 1, 2, 3]));
        let opts = CompileLlmOptions {
            bits: 4,
            lm_head_bits: 8,
            mixed_w8_projs: BTreeSet::from(["down_proj".to_string()]),
            mixed_w8_layers: BTreeSet::from([3]),
            bits_map: rules,
            ..CompileLlmOptions::default()
        };
        // Later rules win, and the map beats --mixed-w8-projs / --mixed-w8-layers.
        assert_eq!(opts.effective_bits_for(Some(0), "down_proj"), 2);
        assert_eq!(opts.effective_bits_for(Some(1), "down_proj"), 6);
        assert_eq!(opts.effective_bits_for(Some(3), "down_proj"), 6);
        assert_eq!(opts.effective_bits_for(Some(2), "o_proj"), 8);
        // Roles without a rule keep the old resolution.
        assert_eq!(opts.effective_bits_for(Some(1), "q_proj"), 4);
        assert_eq!(opts.effective_bits_for(Some(3), "q_proj"), 8);
        // lm_head rules ignore layers.
        assert_eq!(opts.effective_bits_for(None, "lm_head"), 6);
        // No map: unchanged.
        let plain = CompileLlmOptions {
            bits_map: Vec::new(),
            ..opts.clone()
        };
        assert_eq!(plain.effective_bits_for(Some(1), "down_proj"), 8);
        assert_eq!(plain.effective_bits_for(None, "lm_head"), 8);

        // Fused groups: a member rule alone disagrees with the other members.
        let fused = |json: &str| CompileLlmOptions {
            bits: 8,
            fuse_qkv_mlp: true,
            bits_map: parse(json).unwrap(),
            ..CompileLlmOptions::default()
        };
        let lone_v = fused(r#"{"rules": [{"layers": "*", "role": "v_proj", "bits": 6}]}"#);
        let err = lone_v.validate_bits_map(4).unwrap_err().to_string();
        assert!(
            err.contains("qkv_proj") && err.contains("v_proj=6"),
            "{err}"
        );
        let all = fused(
            r#"{"rules": [{"layers": "*", "role": "q_proj", "bits": 6},
                          {"layers": "*", "role": "k_proj", "bits": 6},
                          {"layers": "*", "role": "v_proj", "bits": 6}]}"#,
        );
        all.validate_bits_map(4).unwrap();
        assert_eq!(all.effective_bits_for(Some(2), "qkv_proj"), 6);
        let group = fused(r#"{"rules": [{"layers": "1", "role": "gate_up", "bits": 6}]}"#);
        group.validate_bits_map(4).unwrap();
        assert_eq!(group.effective_bits_for(Some(1), "gate_up_proj"), 6);
        assert_eq!(group.effective_bits_for(Some(1), "up_proj"), 6);
        assert_eq!(group.effective_bits_for(Some(0), "gate_up_proj"), 8);
        // A later member rule splitting a fused group is refused.
        let split = fused(
            r#"{"rules": [{"layers": "*", "role": "gate_up_proj", "bits": 6},
                          {"layers": "2", "role": "up_proj", "bits": 4}]}"#,
        );
        let err = split.validate_bits_map(4).unwrap_err().to_string();
        assert!(
            err.contains("layer 2") && err.contains("gate_up_proj"),
            "{err}"
        );
        // Unfused builds resolve members on their own.
        let unfused = CompileLlmOptions {
            fuse_qkv_mlp: false,
            ..lone_v
        };
        unfused.validate_bits_map(4).unwrap();
        assert_eq!(unfused.effective_bits_for(Some(0), "v_proj"), 6);
        assert_eq!(unfused.effective_bits_for(Some(0), "q_proj"), 8);

        for bad in [
            r#"{"rules": [{"layers": "*", "role": "down_proj", "bits": 5}]}"#,
            r#"{"rules": [{"layers": "*", "role": "mlp", "bits": 6}]}"#,
            r#"{"rules": [{"layers": "*", "role": "q_proj,k_proj", "bits": 6}]}"#,
            r#"{"rules": [{"layers": "9", "role": "q_proj", "bits": 6}]}"#,
            r#"{"rules": [{"layers": "*", "role": "q_proj", "bits": 6, "x": 1}]}"#,
            r#"{"rule": []}"#,
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }

    /// A one-layer Qwen3-shaped model with `K = 2048` on every projection, matching the
    /// Qwen3-1.7B W6 build geometry (`K' = 4096`).
    fn w6_test_config() -> LlamaConfig {
        LlamaConfig {
            model_name: "synthetic-qwen3-1L-2048".to_string(),
            hidden_size: 2048,
            intermediate_size: 2048,
            num_hidden_layers: 1,
            num_attention_heads: 16,
            num_key_value_heads: 4,
            head_dim: 128,
            vocab_size: 256,
            ..LlamaConfig::synthetic_qwen3_tiny()
        }
    }

    #[test]
    fn w6_bits_map_pack_carries_plane_metadata_and_cached_sim_matches_vm() {
        n40c_sim::vm::rule5::allow_unproven_replays_in_tests();
        let model = SyntheticLlamaModel::generate(w6_test_config(), 7);
        let tokens = [2usize, 7, 13, 29];
        let (_, calib) = calibrate_llama_smooth_fp32_chunks_rot(
            &model,
            &[tokens.as_slice()],
            Some(1),
            0.0,
            8,
            false,
            0,
        )
        .expect("calibrate");
        let w8 = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            core_mode: CoreMode::Global8,
            fuse_qkv_mlp: true,
            n40_version: 8,
            prefill_batch: 64,
            weight_method: WeightQuantMethod::MseClip,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..CompileLlmOptions::default()
        };
        let w6 = CompileLlmOptions {
            bits_map: parse_bits_map(
                r#"{"rules": [{"layers": "*", "role": "qkv_proj", "bits": 6},
                              {"layers": "*", "role": "o_proj", "bits": 6},
                              {"layers": "*", "role": "gate_up_proj", "bits": 6},
                              {"layers": "*", "role": "down_proj", "bits": 6}]}"#,
                1,
            )
            .unwrap(),
            ..w8.clone()
        };
        let (w8_pack, _) = compile_llama_to_n40pack_calibrated(&model, &w8, Some(&calib)).unwrap();
        let (w6_pack, w6_sum) =
            compile_llama_to_n40pack_calibrated(&model, &w6, Some(&calib)).unwrap();
        assert_ne!(w8_pack, w6_pack);
        // NPU weights: 4 W6 projections of 2048 x {3072, 2048, 4096, 2048} plus a W8 head.
        let w6_bytes = (2048 * (3072 + 2048 + 4096 + 2048) * 6 / 8 + 256 * 2048) as u64;
        assert_eq!(w6_sum.total_npu_weight_bytes, w6_bytes);

        let w8_reader = N40PackReader::parse(&w8_pack).unwrap();
        assert!(
            !w8_reader
                .manifest
                .required_features
                .iter()
                .any(|f| f == n40c_ext::FEATURE_W6_PLANES_V1)
        );
        let reader = N40PackReader::parse(&w6_pack).unwrap();
        N40PackValidator::verify_all(&reader).unwrap();
        assert!(
            reader
                .manifest
                .required_features
                .iter()
                .any(|f| f == n40c_ext::FEATURE_W6_PLANES_V1)
        );
        let layers = &reader
            .manifest
            .xylo_ext
            .xylo_quant
            .as_ref()
            .expect("xylo_quant")
            .layers;
        for l in layers {
            let w6_proj = l.name != "lm_head";
            assert_eq!(l.weight_bits, if w6_proj { 6 } else { 8 }, "{}", l.name);
            assert_eq!(
                l.w6_planes,
                w6_proj.then_some(W6PlanesMeta {
                    k: 2048,
                    factor: 4,
                    a16_code_max: 8159
                }),
                "{}",
                l.name
            );
        }
        let read = |name: &str| N40File::parse(&reader.read_entry(name).unwrap()).unwrap();
        let head = read("lm_head.n40");
        assert!(head.mma[0].decode_json().unwrap()["n40c_sim"]["w6_planes_v1"].is_null());

        let o_proj = read("layer_00_o_proj.n40");
        let mma = o_proj.mma[0].decode_json().unwrap();
        assert_eq!(
            mma["n40c_sim"]["w6_planes_v1"],
            serde_json::json!({"k": 2048, "factor": 4, "a16_code_max": 8159})
        );
        let ipt = &o_proj.bundles[0].inputs[0];
        assert_eq!((ipt.logical_shape[2], ipt.padded_shape[2]), (4096, 8192));
        assert_eq!(ipt.scales, vec![1.0 / 8159.0]);

        // CachedNpu40Linear (the eval/verify simulator) vs Npu40Vm, bit for bit.
        let lin = CachedNpu40Linear::from_n40(&o_proj).expect("W6 cached linear");
        assert!(lin.w6 && lin.ic == 2048 && lin.in_act_bits == 16);
        let mut vm = n40c_sim::Npu40Vm::new(n40c_sim::VmConfig::default()).unwrap();
        let mut prog = vm.load_n40_variant(&o_proj, 1).unwrap();
        for seed in 0..3u32 {
            let x: Vec<f32> = (0..2048u32)
                .map(|i| {
                    let v = (i.wrapping_mul(2_654_435_761).wrapping_add(seed * 977) >> 8) as f32;
                    (v / 8_388_608.0 - 1.0) * if i % 97 == 0 { 9.0 } else { 1.0 }
                })
                .collect();
            let y = lin.run_batch_dynamic(std::slice::from_ref(&x)).remove(0);
            let amax = x.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let l2 = x
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt() as f32;
            let dyn_in = (amax / 8159.0)
                .max(l2 * lin.max_w_l2 / n40c_quant::NPU40_ACC_I30_GUARD_MAX)
                .max(1e-9);
            let q: Vec<i32> = x
                .iter()
                .map(|&v| (v * (1.0 / dyn_in)).round().clamp(-8159.0, 8159.0) as i32)
                .collect();
            let xp: Vec<i32> = q.iter().map(|&v| 4 * v).chain(q.iter().copied()).collect();
            let input: Vec<i8> = n40c_quant::encode_a16_s8s8_vec(&xp)
                .iter()
                .map(|&b| b as i8)
                .collect();
            let res = vm.execute_loaded(&mut prog, &[&input]).unwrap();
            let raw: Vec<u8> = res.outputs[0].data_i8.iter().map(|&b| b as u8).collect();
            let codes = n40c_quant::decode_a16_s8s8_vec(&raw, 2048);
            let inv_ratio = dyn_in / lin.in_scale;
            for (o, (&code, &got)) in codes.iter().zip(y.iter()).enumerate() {
                let want = (code as f32) * (lin.out_scales[o] * inv_ratio);
                assert_eq!(got.to_bits(), want.to_bits(), "seed {seed} ch {o}");
            }
        }

        // The host-simulated logits follow the W8 build closely.
        let rep8 = verify_llama_n40pack(&model, &w8_pack, &tokens).unwrap();
        let rep6 = verify_llama_n40pack(&model, &w6_pack, &tokens).unwrap();
        assert!(rep6.mean_kl_div.is_finite() && rep8.mean_kl_div.is_finite());
        assert!(rep6.min_logit_cosine > 0.99, "{rep6:?} vs {rep8:?}");
    }

    #[test]
    fn lfm3_short_conv_calibrate_compile_and_verify() {
        let cfg_json = r#"{
            "architectures": ["Lfm3ForCausalLM"],
            "model_type": "lfm3",
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": 512,
            "max_position_embeddings": 4096,
            "norm_eps": 1e-5,
            "conv_L_cache": 7,
            "sliding_window": 3,
            "use_sandwich_norm": true,
            "tie_word_embeddings": true,
            "layer_types": ["conv", "full_attention", "sliding_attention"],
            "rope_parameters": {
                "full_attention": {
                    "rope_type": "default",
                    "rope_theta": 1000000.0,
                    "partial_rotary_factor": 0.5
                },
                "sliding_attention": {
                    "rope_type": "default",
                    "rope_theta": 10000.0
                }
            }
        }"#;
        let cfg = LlamaConfig::from_hf_config_str(cfg_json, "lfm3-synth").unwrap();
        assert!(cfg.is_lfm());
        assert!(cfg.is_qwen3());
        assert!(cfg.is_short_conv_layer(0));
        assert!(!cfg.is_short_conv_layer(1));
        assert!(cfg.is_sliding_attn_layer(2));
        assert_eq!(cfg.conv_l_cache, 7);
        assert!(cfg.use_sandwich_norm);
        assert_eq!(cfg.sliding_window, Some(3));
        assert_eq!(cfg.rope_theta, 1_000_000.0);
        assert_eq!(cfg.partial_rotary_factor, 0.5);
        assert_eq!(cfg.sliding_rope_theta, Some(10_000.0));
        assert_eq!(cfg.sliding_partial_rotary_factor, 1.0);

        // Also check LFM2.5 block_auto_adjust_ff_dim + tie_embedding config parsing.
        let lfm2_json = r#"{
            "model_type": "lfm2",
            "hidden_size": 2048,
            "intermediate_size": 12288,
            "block_auto_adjust_ff_dim": true,
            "block_multiple_of": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "vocab_size": 65536,
            "norm_eps": 1e-5,
            "conv_L_cache": 3,
            "tie_embedding": true,
            "layer_types": ["conv", "full_attention"]
        }"#;
        let lfm2_cfg = LlamaConfig::from_hf_config_str(lfm2_json, "lfm25-synth").unwrap();
        assert_eq!(lfm2_cfg.intermediate_size, 8192);
        assert_eq!(lfm2_cfg.conv_l_cache, 3);
        assert!(lfm2_cfg.tie_word_embeddings);
        assert!(!lfm2_cfg.zero_tail_rope());

        let tokens = [1usize, 7, 23, 45, 99, 131];
        let model = SyntheticLlamaModel::generate(cfg, 0x1F30);
        let (_logits, calib) = calibrate_llama_smooth_fp32(&model, &tokens, None, 0.0, 8).unwrap();
        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            core_mode: CoreMode::Global8,
            oc_shards: 1,
            fuse_qkv_mlp: true,
            n40_version: 8,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            prefill_batch: 32,
            ..Default::default()
        };
        let (pack, summary) =
            compile_llama_to_n40pack_calibrated(&model, &opts, Some(&calib)).unwrap();
        assert_eq!(summary.layers_compiled, 3);
        let reader = N40PackReader::parse(&pack).unwrap();
        for req in [
            "layer_00_conv_in_proj.n40",
            "layer_00_conv_kernel",
            "layer_00_conv_out_proj.n40",
            "layer_00_post_operator_norm",
            "layer_00_post_ffn_norm",
            "layer_01_attn_head_gate",
            "layer_02_attn_head_gate",
        ] {
            assert!(
                reader.manifest.entries.iter().any(|e| e.name == req),
                "missing expected LFM3 pack entry '{req}'"
            );
        }
        let rep = verify_llama_n40pack(&model, &pack, &tokens).unwrap();
        assert!(
            rep.mean_logit_cosine > 0.999,
            "LFM3 verify cosine too low: {:.6}",
            rep.mean_logit_cosine
        );
        let eval = eval_llm_n40pack_chunks(&model, &pack, &[&tokens]).unwrap();
        assert!(
            eval.mean_kl_div < 0.01,
            "LFM3 eval KL too high: {:.6}",
            eval.mean_kl_div
        );
    }

    #[test]
    fn a16_and_o16_projs_reach_shared_gate_up_via_split_names() {
        for spec in [
            "shared_gate_proj",
            "shared_gate",
            "shared_up_proj",
            "shared_up",
        ] {
            let set = parse_a16_proj_spec(spec).unwrap();
            let a16_opts = CompileLlmOptions {
                a16_projs: set.clone(),
                ..Default::default()
            };
            assert_eq!(
                a16_opts.effective_act_bits_for("shared_gate_up_proj"),
                (16, 8),
                "--a16-projs {spec} must promote shared_gate_up_proj inputs"
            );
            assert_eq!(
                a16_opts.effective_act_bits_for("shared_down_proj"),
                (8, 8),
                "--a16-projs {spec} must not promote unrelated projections"
            );
            assert_eq!(
                a16_opts.effective_act_bits_for("gate_up_proj"),
                (8, 8),
                "--a16-projs {spec} must not promote dense gate_up_proj"
            );

            let o16_opts = CompileLlmOptions {
                o16_projs: set,
                ..Default::default()
            };
            assert_eq!(
                o16_opts.effective_act_bits_for("shared_gate_up_proj"),
                (8, 16),
                "--o16-projs {spec} must promote shared_gate_up_proj outputs"
            );
            assert_eq!(
                o16_opts.effective_act_bits_for("shared_down_proj"),
                (8, 8),
                "--o16-projs {spec} must not promote unrelated projections"
            );
        }
    }
}
