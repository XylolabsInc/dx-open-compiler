// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use n40c_ext::{
    ArchComponentRef, ArchFamily, EntryKind, FEATURE_HADAMARD_BLOCK_V1, HostTensorDtype,
    LayerQuantMeta, N40PackBuilder, N40PackReader, N40PackValidator, QuantMethodTag, QuantScheme,
    TensorLayout, W6PlanesMeta, XyloArch, XyloDynParams, XyloExt, XyloIoHints, XyloQuant,
};
use n40c_quant::{NPU40_W6_A16_CODE_MAX, NPU40_W6_PLANE_FACTOR, PortableMath, WeightQuantMethod};
use n40c_sim::validate_container;
use n40c_target::{Npu40GemmSpec, CoreMode, compile_npu40_gemm};
use rayon::prelude::*;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;

use crate::gemma4::{compute_shard_count_for_mode_resident_checked, shards_fit_resident_budget};
use crate::llm::{
    CompileLlmOptions, CompileLlmSummary, LlamaCalibData, LlmEvalReport, O16Headroom,
    SafetensorEntry, argmax_f32, check_a16_calib_entry, cosine_f32, embed_token_rows,
    f32_slice_to_le_bytes, fwht_blocks_inplace, fwht_vecs, index_safetensors_dir_checked,
    kl_divergence_logits, matrix_row_rms, matvec_f32, nll_for_target, o16_fallback_step,
    o16_out_step, parse_bits_map, partition_oc_shards, rms_norm_f32,
};
use crate::qwen4_moe::{
    CompileAcc, MoeLayerMeta, Qwen4MoEExpertBitsMap, check_shape, compile_moe_expert_bank,
    load_expert_bank, load_qwen4_ready_expert_bits, load_qwen4_ready_out_scales,
    load_qwen4_ready_static, pack_floats, pack_host_tensor, projection_input_scale,
    quantize_matrix_strict, quantize_rows_q8, read_projection, record_calib_proj,
    validate_gptq_calib_rows, validate_hadamard_block, validate_ready_expert_bank_header_padded,
    validate_ready_static_header,
};
use crate::sim::{CachedNpu40Linear, SimShard, run_shards_batch};
use crate::{EmitError, Result};

/// Returns `true` when `config_path` describes an `Inkling2Loop` checkpoint.
pub fn is_inkling2_loop_config_json(config_path: &Path) -> bool {
    let Ok(txt) = fs::read_to_string(config_path) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) else {
        return false;
    };
    n40c_ext::detect_arch_family(&v) == n40c_ext::ArchFamily::Inkling2Loop
}

fn config_value<T: DeserializeOwned>(value: Option<&Value>, key: &str) -> Result<Option<T>> {
    value
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|err| EmitError::Other(format!("invalid Inkling2Loop config '{key}': {err}")))
}

/// Parsed configuration for `Inkling-2-Mini` (`inkling2_loop` / `inkling2_loop_text`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Inkling2LoopConfig {
    pub model_name: String,
    pub model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub rms_norm_eps: f32,
    pub final_logit_softcapping: f32,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub sliding_window_size: usize,
    pub sconv_kernel_size: usize,
    pub local_layer_ids: Vec<usize>,
    pub qk_l2_clip_threshold: f32,
    pub rel_l2_clip_threshold: f32,
    pub use_value_norm_no_gamma: bool,
    pub log_scaling_n_floor: usize,
    pub log_scaling_alpha: f32,
    pub n_layers_per_attn_res_block: usize,
    pub attn_res_normalize_values: bool,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub n_shared_experts: usize,
    pub intermediate_size: usize,
    pub mlp_gate_softcap: f32,
    pub mlp_up_softcap: f32,
    pub route_scale: f32,
    pub use_gate_bias: bool,
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
    pub is_varloop: bool,
    pub max_position_embeddings: usize,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    pub tie_word_embeddings: bool,
}

impl Inkling2LoopConfig {
    /// Canonical production `Inkling-2-Mini` configuration (24 physical / 48 logical layers).
    pub fn inkling2_mini() -> Self {
        Self {
            model_name: "Inkling-2-Mini".to_string(),
            model_type: "inkling2_loop".to_string(),
            hidden_size: 2304,
            num_hidden_layers: 24,
            vocab_size: 201_024,
            unpadded_vocab_size: 200_058,
            rms_norm_eps: 1e-6,
            final_logit_softcapping: 30.0,
            num_attention_heads: 24,
            num_key_value_heads: 8,
            head_dim: 128,
            d_rel: 16,
            rel_extent: 1024,
            sliding_window_size: 1024,
            sconv_kernel_size: 4,
            local_layer_ids: (0..24).filter(|&i| i % 6 != 5).collect(),
            qk_l2_clip_threshold: 22.627_417,
            rel_l2_clip_threshold: 8.0,
            use_value_norm_no_gamma: true,
            log_scaling_n_floor: 8192,
            log_scaling_alpha: 0.1,
            n_layers_per_attn_res_block: 6,
            attn_res_normalize_values: true,
            n_routed_experts: 128,
            num_experts_per_tok: 8,
            n_shared_experts: 0,
            intermediate_size: 1152,
            mlp_gate_softcap: 4.0,
            mlp_up_softcap: 25.0,
            route_scale: 8.0,
            use_gate_bias: true,
            core_start: 6,
            core_end: 18,
            num_passes: 3,
            gate_rank: 64,
            is_varloop: false,
            max_position_embeddings: 131_072,
            bos_token_id: Some(0),
            eos_token_ids: vec![1],
            tie_word_embeddings: false,
        }
    }

    /// Tiny 4-physical-layer looped `Inkling2Loop` (`core = 1..3`, `num_passes = 2` -> 6 logical
    /// applications; `H = 256, I = 256, q_dim = 256`).
    pub fn synthetic_tiny() -> Self {
        Self {
            model_name: "synthetic-inkling2-loop-4L-256".to_string(),
            model_type: "inkling2_loop".to_string(),
            hidden_size: 256,
            num_hidden_layers: 4,
            vocab_size: 256,
            unpadded_vocab_size: 256,
            rms_norm_eps: 1e-6,
            final_logit_softcapping: 30.0,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            d_rel: 8,
            rel_extent: 16,
            sliding_window_size: 16,
            sconv_kernel_size: 4,
            local_layer_ids: vec![0, 2],
            qk_l2_clip_threshold: 22.627_417,
            rel_l2_clip_threshold: 8.0,
            use_value_norm_no_gamma: true,
            log_scaling_n_floor: 8192,
            log_scaling_alpha: 0.1,
            n_layers_per_attn_res_block: 2,
            attn_res_normalize_values: true,
            n_routed_experts: 4,
            num_experts_per_tok: 2,
            n_shared_experts: 0,
            intermediate_size: 256,
            mlp_gate_softcap: 4.0,
            mlp_up_softcap: 25.0,
            route_scale: 8.0,
            use_gate_bias: true,
            core_start: 1,
            core_end: 3,
            num_passes: 2,
            gate_rank: 16,
            is_varloop: false,
            max_position_embeddings: 4096,
            bos_token_id: Some(0),
            eos_token_ids: vec![1],
            tie_word_embeddings: false,
        }
    }

    /// Validate structural invariants of the parsed configuration.
    pub fn validate(&self) -> Result<()> {
        for (key, value) in [
            ("hidden_size", self.hidden_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("vocab_size", self.vocab_size),
            ("unpadded_vocab_size", self.unpadded_vocab_size),
            ("num_attention_heads", self.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads),
            ("head_dim", self.head_dim),
            ("intermediate_size", self.intermediate_size),
            ("n_routed_experts", self.n_routed_experts),
            ("num_experts_per_tok", self.num_experts_per_tok),
        ] {
            if value == 0 {
                return Err(EmitError::Other(format!(
                    "Inkling2Loop {key} must be positive"
                )));
            }
        }
        if self.unpadded_vocab_size > self.vocab_size {
            return Err(EmitError::Other(format!(
                "Inkling2Loop unpadded_vocab_size ({}) exceeds vocab_size ({})",
                self.unpadded_vocab_size, self.vocab_size
            )));
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(EmitError::Other(format!(
                "Inkling2Loop num_attention_heads ({}) must be a multiple of num_key_value_heads ({})",
                self.num_attention_heads, self.num_key_value_heads
            )));
        }
        if self.num_experts_per_tok > self.n_routed_experts {
            return Err(EmitError::Other(format!(
                "Inkling2Loop num_experts_per_tok ({}) exceeds n_routed_experts ({})",
                self.num_experts_per_tok, self.n_routed_experts
            )));
        }
        if self.core_start > self.core_end || self.core_end > self.num_hidden_layers {
            return Err(EmitError::Other(format!(
                "Inkling2Loop loop bounds core_start={}..core_end={} invalid for {} layers",
                self.core_start, self.core_end, self.num_hidden_layers
            )));
        }
        if self.num_passes == 0 {
            return Err(EmitError::Other(
                "Inkling2Loop num_passes must be at least 1".into(),
            ));
        }
        for (key, value) in [
            ("d_rel", self.d_rel),
            ("rel_extent", self.rel_extent),
            ("sliding_window_size", self.sliding_window_size),
            (
                "n_layers_per_attn_res_block",
                self.n_layers_per_attn_res_block,
            ),
            ("log_scaling_n_floor", self.log_scaling_n_floor),
            ("max_position_embeddings", self.max_position_embeddings),
        ] {
            if value == 0 {
                return Err(EmitError::Other(format!(
                    "Inkling2Loop {key} must be positive"
                )));
            }
        }
        for (key, enabled) in [
            ("is_varloop", self.is_varloop),
            ("n_shared_experts", self.n_shared_experts != 0),
            (
                "attn_res_normalize_values=false",
                !self.attn_res_normalize_values,
            ),
            (
                "sconv_kernel_size other than 4",
                self.sconv_kernel_size != 4,
            ),
            (
                "empty loop with multiple passes",
                self.num_passes > 1 && self.core_len() == 0,
            ),
            (
                "gate_rank=0 with a nonempty loop",
                self.core_len() > 0 && self.gate_rank == 0,
            ),
        ] {
            if enabled {
                return Err(EmitError::Other(format!(
                    "Inkling2Loop does not support {key}"
                )));
            }
        }
        for (key, value) in [
            ("rms_norm_eps", self.rms_norm_eps),
            ("final_logit_softcapping", self.final_logit_softcapping),
            ("qk_l2_clip_threshold", self.qk_l2_clip_threshold),
            ("rel_l2_clip_threshold", self.rel_l2_clip_threshold),
            ("mlp_gate_softcap", self.mlp_gate_softcap),
            ("mlp_up_softcap", self.mlp_up_softcap),
            ("route_scale", self.route_scale),
            ("log_scaling_alpha", self.log_scaling_alpha),
        ] {
            if !value.is_finite() || value < 0.0 || (key == "rms_norm_eps" && value == 0.0) {
                return Err(EmitError::Other(format!(
                    "invalid Inkling2Loop {key}: {value}"
                )));
            }
        }
        let mut local = BTreeSet::new();
        for &layer in &self.local_layer_ids {
            if layer >= self.num_hidden_layers || !local.insert(layer) {
                return Err(EmitError::Other(format!(
                    "invalid or duplicate Inkling2Loop local_layer_ids entry {layer}"
                )));
            }
        }
        for token in self.bos_token_id.iter().chain(&self.eos_token_ids) {
            if *token as usize >= self.unpadded_vocab_size {
                return Err(EmitError::Other(format!(
                    "Inkling2Loop BOS/EOS token {token} exceeds unpadded_vocab_size"
                )));
            }
        }

        let h = self.hidden_size;
        let heads = self.num_attention_heads;
        let kv = self.num_key_value_heads;
        let d = self.head_dim;
        let mi = self.intermediate_size;
        let rank = self.gate_rank;
        let experts = self.n_routed_experts;
        for (key, dims) in [
            ("vocab_size * hidden_size", &[self.vocab_size, h, 4][..]),
            ("qkv projection", &[heads, d, 3, h, 4]),
            (
                "relative position projection",
                &[heads, self.d_rel, self.rel_extent.max(h), 4],
            ),
            ("short convolution", &[kv, d.max(h), 4, 4]),
            ("sliding window", &[self.sliding_window_size, kv, d, 4]),
            ("expert bank", &[experts, mi, h, 8]),
            ("loop controllers", &[rank, h, 8]),
            ("cross-pass queries", &[self.core_len(), h, 16]),
            (
                "num_passes * num_hidden_layers",
                &[self.num_passes, self.num_hidden_layers, 16],
            ),
        ] {
            if dims
                .iter()
                .try_fold(1usize, |size, dim| size.checked_mul(*dim))
                .is_none_or(|size| size > isize::MAX as usize)
            {
                return Err(EmitError::Other(format!(
                    "Inkling2Loop {key} dimensions overflow"
                )));
            }
        }
        for (key, value) in [
            ("hidden_size", h),
            ("intermediate_size", mi),
            ("vocab_size", self.vocab_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("num_attention_heads", heads),
            ("num_key_value_heads", kv),
            ("head_dim", d),
            (
                "qkv projection output width",
                self.q_dim() + 2 * self.kv_dim(),
            ),
            ("expert projection output width", 2 * mi),
            ("n_routed_experts", experts),
            ("max_position_embeddings", self.max_position_embeddings),
            ("sliding_window_size", self.sliding_window_size),
        ] {
            if u32::try_from(value).is_err() {
                return Err(EmitError::Other(format!("Inkling2Loop {key} exceeds u32")));
            }
        }
        Ok(())
    }

    pub fn from_hf_config_str(text: &str, fallback_name: &str) -> Result<Self> {
        let top: serde_json::Value = serde_json::from_str(text)
            .map_err(|e| EmitError::Other(format!("parsing Inkling2Loop config: {e}")))?;
        let v = top
            .get("text_config")
            .filter(|x| x.is_object())
            .unwrap_or(&top);

        if !top.is_object() || top.get("text_config").is_some_and(|v| !v.is_object()) {
            return Err(EmitError::Other(
                "Inkling2Loop config and text_config must be objects".into(),
            ));
        }
        if n40c_ext::detect_arch_family(&top) != n40c_ext::ArchFamily::Inkling2Loop {
            return Err(EmitError::Other("expected an Inkling2Loop config".into()));
        }
        if let Some(mt) = config_value::<String>(v.get("model_type"), "model_type")?
            && !matches!(mt.as_str(), "inkling2_loop" | "inkling2_loop_text")
        {
            return Err(EmitError::Other(format!(
                "unsupported Inkling2Loop model_type '{mt}'"
            )));
        }
        let req_usize = |k: &str| -> Result<usize> {
            config_value(v.get(k), k)?
                .ok_or_else(|| EmitError::Other(format!("Inkling2Loop config missing '{k}'")))
        };
        let opt_usize = |k: &str, default| {
            Ok::<_, EmitError>(config_value::<usize>(v.get(k), k)?.unwrap_or(default))
        };
        let opt_f32 = |k: &str, default| {
            Ok::<_, EmitError>(config_value::<f32>(v.get(k), k)?.unwrap_or(default))
        };
        let opt_bool = |k: &str, default| {
            Ok::<_, EmitError>(config_value::<bool>(v.get(k), k)?.unwrap_or(default))
        };

        let hidden_size = req_usize("hidden_size")?;
        let num_hidden_layers = req_usize("num_hidden_layers")?;
        let vocab_size = req_usize("vocab_size")?;
        let unpadded_vocab_size = opt_usize("unpadded_vocab_size", vocab_size)?;
        let num_attention_heads = req_usize("num_attention_heads")?;
        let num_key_value_heads = opt_usize("num_key_value_heads", num_attention_heads)?;
        let head_dim = opt_usize("head_dim", hidden_size / num_attention_heads.max(1))?;
        if v.get("head_dim").is_none() && !hidden_size.is_multiple_of(num_attention_heads.max(1)) {
            return Err(EmitError::Other("Inkling2Loop config needs head_dim when hidden_size is not divisible by num_attention_heads".into()));
        }
        for (key, expected) in [
            ("swa_head_dim", head_dim),
            ("swa_num_attention_heads", num_attention_heads),
            ("swa_num_key_value_heads", num_key_value_heads),
        ] {
            check_shape(key, &[opt_usize(key, expected)?], &[expected])?;
        }
        for key in ["q_bias", "o_bias"] {
            if opt_bool(key, false)? {
                return Err(EmitError::Other(format!(
                    "Inkling2Loop does not support {key}"
                )));
            }
        }

        let loop_obj = v.get("loop_config");
        if loop_obj.is_some_and(|lo| !lo.is_object()) {
            return Err(EmitError::Other(
                "Inkling2Loop loop_config must be an object".into(),
            ));
        }
        let loop_field = |key| loop_obj.and_then(|lo| lo.get(key)).or_else(|| v.get(key));
        let loop_usize = |key, default| {
            Ok::<_, EmitError>(config_value::<usize>(loop_field(key), key)?.unwrap_or(default))
        };
        let local_layer_ids = config_value(v.get("local_layer_ids"), "local_layer_ids")?;
        let eos_field = v
            .get("eos_token_id")
            .or_else(|| top.get("eos_token_id"))
            .or_else(|| v.get("eos_token_ids"));
        let eos_token_ids = match eos_field {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(_)) => config_value(eos_field, "eos_token_id")?.unwrap_or_default(),
            _ => config_value::<u32>(eos_field, "eos_token_id")?
                .into_iter()
                .collect(),
        };
        let model_name = config_value::<String>(
            top.get("_name_or_path").or_else(|| top.get("model_name")),
            "model_name",
        )?
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| fallback_name.to_string());
        let mut cfg = Self {
            model_name,
            model_type: "inkling2_loop".to_string(),
            hidden_size,
            num_hidden_layers,
            vocab_size,
            unpadded_vocab_size,
            rms_norm_eps: opt_f32("rms_norm_eps", 1e-6)?,
            final_logit_softcapping: opt_f32("final_logit_softcapping", 30.0)?,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            d_rel: opt_usize("d_rel", 16)?,
            rel_extent: opt_usize("rel_extent", 1024)?,
            sliding_window_size: opt_usize("sliding_window_size", 1024)?,
            sconv_kernel_size: opt_usize("sconv_kernel_size", 4)?,
            local_layer_ids: Vec::new(),
            qk_l2_clip_threshold: opt_f32("qk_l2_clip_threshold", 22.627_417)?,
            rel_l2_clip_threshold: opt_f32("rel_l2_clip_threshold", 8.0)?,
            use_value_norm_no_gamma: opt_bool("use_value_norm_no_gamma", true)?,
            log_scaling_n_floor: opt_usize("log_scaling_n_floor", 8192)?,
            log_scaling_alpha: opt_f32("log_scaling_alpha", 0.1)?,
            n_layers_per_attn_res_block: opt_usize("n_layers_per_attn_res_block", 6)?,
            attn_res_normalize_values: opt_bool("attn_res_normalize_values", true)?,
            n_routed_experts: config_value(
                v.get("n_routed_experts").or_else(|| v.get("num_experts")),
                "n_routed_experts",
            )?
            .unwrap_or(128),
            num_experts_per_tok: opt_usize("num_experts_per_tok", 8)?,
            n_shared_experts: opt_usize("n_shared_experts", 0)?,
            intermediate_size: req_usize("intermediate_size")?,
            mlp_gate_softcap: opt_f32("mlp_gate_softcap", 4.0)?,
            mlp_up_softcap: opt_f32("mlp_up_softcap", 25.0)?,
            route_scale: opt_f32("route_scale", 8.0)?,
            use_gate_bias: opt_bool("use_gate_bias", true)?,
            core_start: loop_usize("core_start", 0)?,
            core_end: loop_usize("core_end", 0)?,
            num_passes: loop_usize("num_passes", 1)?,
            gate_rank: loop_usize("gate_rank", 64)?,
            is_varloop: config_value(loop_field("is_varloop"), "is_varloop")?.unwrap_or(false),
            max_position_embeddings: opt_usize(
                "max_position_embeddings",
                opt_usize("model_max_length", 131_072)?,
            )?,
            bos_token_id: config_value(
                v.get("bos_token_id")
                    .or_else(|| top.get("bos_token_id"))
                    .filter(|value| !value.is_null()),
                "bos_token_id",
            )?,
            eos_token_ids,
            tie_word_embeddings: opt_bool("tie_word_embeddings", false)?,
        };
        cfg.validate()?;
        cfg.local_layer_ids = local_layer_ids
            .unwrap_or_else(|| (0..num_hidden_layers).filter(|&i| i % 6 != 5).collect());
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_hf_config_json(path: &Path, fallback_name: &str) -> Result<Self> {
        let txt = fs::read_to_string(path)
            .map_err(|e| EmitError::Other(format!("reading {}: {e}", path.display())))?;
        Self::from_hf_config_str(&txt, fallback_name)
    }

    /// Unrolled `(physical_layer_idx, pass_idx)` execution schedule (`48` entries on 24L 3-pass).
    pub fn logical_layer_schedule(&self) -> Vec<(usize, usize)> {
        self.logical_layer_schedule_capped(self.num_hidden_layers)
    }

    pub fn logical_layer_schedule_capped(&self, n_layers: usize) -> Vec<(usize, usize)> {
        let lo = self.core_start.min(n_layers);
        let hi = self.core_end.min(n_layers);
        let mut out = Vec::new();
        if lo < hi {
            for i in 0..lo {
                out.push((i, 0));
            }
            for p in 0..self.num_passes.max(1) {
                for i in lo..hi {
                    out.push((i, p));
                }
            }
            for i in hi..n_layers {
                out.push((i, 0));
            }
        } else {
            for i in 0..n_layers {
                out.push((i, 0));
            }
        }
        out
    }

    pub fn is_local(&self, l: usize) -> bool {
        self.local_layer_ids.contains(&l)
    }

    pub fn is_global(&self, l: usize) -> bool {
        !self.is_local(l)
    }

    pub fn is_in_loop(&self, l: usize) -> bool {
        l >= self.core_start && l < self.core_end
    }

    pub fn core_len(&self) -> usize {
        self.core_end.saturating_sub(self.core_start)
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    /// Q/K/V share an identical input vector only on non-looped local layers (global layers have
    /// distinct Q/K/V attn_res queries & input norms, and looped layers apply distinct per-channel
    /// `attn`/`k`/`v` cross-pass gates on passes `p > 0`).
    pub fn can_fuse_qkv(&self, l: usize, fuse_qkv_mlp: bool) -> bool {
        fuse_qkv_mlp && self.is_local(l) && !self.is_in_loop(l)
    }

    pub fn emits_any_a16(&self, opts: &CompileLlmOptions) -> bool {
        for role in [
            "qkv_proj",
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "moe_gate_up_proj",
            "moe_down_proj",
            "lm_head",
        ] {
            let (in_b, out_b) = opts.effective_act_bits_for(role);
            if in_b == 16 || out_b == 16 {
                return true;
            }
        }
        false
    }
}

pub const INKLING2_PROMOTED_GATE_UP_W6_LAYERS: [usize; 4] = [6, 11, 12, 17];

/// Compile options for Inkling-2-Mini.
/// GPTQ, full-range `W4`, `O16Headroom::X4`, `A16/O16`, `Global4`, `N40v8`, `fuse_qkv_mlp = true`,
/// Hadamard max block `2048`, `W8` attention and `lm_head`, `W6` `moe_down_proj` across all 24
/// layers, and `W6` `moe_gate_up_proj` in the four looped layers `{6, 11, 12, 17}`.
pub fn inkling2_mini_chosen_options() -> Result<CompileLlmOptions> {
    let bits_map_json = r#"{
        "rules": [
            { "layers": "*", "role": "moe_down_proj", "bits": 6 },
            { "layers": "6,11,12,17", "role": "moe_gate_up_proj", "bits": 6 }
        ]
    }"#;
    let bits_map = parse_bits_map(bits_map_json, 24)?;
    Ok(CompileLlmOptions {
        bits: 4,
        lm_head_bits: 8,
        weight_method: WeightQuantMethod::Gptq {
            damp_percent: 0.01,
            actorder: true,
            block_size: 256,
        },
        w4_full_range: true,
        n40_version: 8,
        core_mode: CoreMode::Global4,
        fuse_qkv_mlp: true,
        mixed_w8_projs: BTreeSet::from([
            "q_proj".to_string(),
            "k_proj".to_string(),
            "v_proj".to_string(),
            "qkv_proj".to_string(),
            "o_proj".to_string(),
            "lm_head".to_string(),
        ]),
        bits_map,
        a16_projs: BTreeSet::from(["*".to_string()]),
        o16_projs: BTreeSet::from(["*".to_string()]),
        hadamard_max_block: 2048,
        o16_out_headroom: O16Headroom::X4,
        ..CompileLlmOptions::default()
    })
}

/// One distinct PCIe NPU card GEMM program form required by `Inkling-2-Mini`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Inkling2ProgramForm {
    /// Ordered probe name (`01_k_proj_w8` .. `08_lm_head_s0_w8`).
    pub probe_name: String,
    /// Human-readable projection label (notes identical sibling roles or shards).
    pub projection: String,
    /// Canonical compiler projection role.
    pub role: String,
    /// Logical input feature width `K`.
    pub k: usize,
    /// Effective MAC input width (`2 * K` for W6 dual-plane `[H | L]`, else `K`).
    pub mac_k: usize,
    /// Logical output feature width `N` of the probed shard.
    pub n: usize,
    /// 64-aligned output width `N_pad` (determines OC tiles and instruction stream).
    pub n_pad: usize,
    /// Batch / token row count (`1` for decode).
    pub m: usize,
    /// Weight bitwidth (`4`, `6`, or `8`).
    pub weight_bits: u8,
    /// Input activation width (`16` for `A16` `PL_HL_S8S8`).
    pub in_act_bits: u8,
    /// Output activation width (`16` for `O16` `PL_HL_S8S8`).
    pub out_act_bits: u8,
    /// Active compute cores (`4` for `Global4`, `8` for `Global8`, `1` for `Single`).
    pub cores: usize,
    /// Effective core mode.
    pub core_mode: CoreMode,
    /// Physical transformer layers (`0..24`) emitting this form (empty for `lm_head`).
    pub layers_with_form: Vec<usize>,
    /// Number of physical transformer layers with this form (`0` for `lm_head`).
    pub layer_count: usize,
    /// Total `.n40` subgraphs (or MoE template `.n40`s) of this form in the full pack.
    pub subgraph_instances: usize,
    /// `true` when this form is the output vocabulary projection (`lm_head`).
    pub is_lm_head: bool,
    /// Representative layer index (`None` for `lm_head`).
    pub sample_layer: Option<usize>,
}

impl Inkling2ProgramForm {
    /// Returns `true` when this form is a routed MoE expert projection (`moe_gate_up_proj` or
    /// `moe_down_proj`) that executes through banked multi-expert slabs and template relocation.
    pub fn is_moe_expert(&self) -> bool {
        matches!(self.role.as_str(), "moe_gate_up_proj" | "moe_down_proj")
    }
}

fn effective_cores_for_mode(mode: CoreMode, oc_tiles: usize) -> (CoreMode, usize) {
    match mode {
        CoreMode::Global8 if oc_tiles >= 8 => (CoreMode::Global8, 8),
        CoreMode::Global8 | CoreMode::Global4 if oc_tiles >= 4 => (CoreMode::Global4, 4),
        _ => (CoreMode::Single, 1),
    }
}

/// List the distinct PCIe NPU card GEMM program forms for the selected projections.
pub fn inkling2_mini_program_forms(
    cfg: &Inkling2LoopConfig,
    opts: &CompileLlmOptions,
) -> Result<Vec<Inkling2ProgramForm>> {
    cfg.validate()?;
    let n_layers = opts
        .max_layers
        .unwrap_or(cfg.num_hidden_layers)
        .min(cfg.num_hidden_layers);
    validate_inkling2_loop_options(opts)?;
    validate_fused_bits(cfg, opts, n_layers)?;
    let core_mode = if opts.decode_global4 {
        CoreMode::Global4
    } else {
        opts.core_mode
    };

    #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
    struct FormKey {
        k: usize,
        n_pad: usize,
        m: usize,
        weight_bits: u8,
        in_act_bits: u8,
        out_act_bits: u8,
        cores: usize,
        is_lm_head: bool,
    }

    struct FormAccum {
        roles: BTreeSet<String>,
        primary_role: String,
        k: usize,
        n: usize,
        n_pad: usize,
        m: usize,
        weight_bits: u8,
        in_act_bits: u8,
        out_act_bits: u8,
        cores: usize,
        core_mode: CoreMode,
        layers: BTreeSet<usize>,
        subgraph_instances: usize,
        is_lm_head: bool,
    }

    let mut groups: BTreeMap<FormKey, FormAccum> = BTreeMap::new();

    let mut record =
        |layer: Option<usize>, role: &str, k: usize, oc: usize, is_lm_head: bool| -> Result<()> {
            let weight_bits = opts.effective_bits_for(layer, role);
            let (in_act_bits, out_act_bits) = opts.effective_act_bits_for(role);
            let shard_ranges = projection_shards(layer, role, [oc, k], opts, core_mode)?;
            for &(_, shard_n) in &shard_ranges {
                let n_pad = shard_n.div_ceil(64) * 64;
                let oc_tiles = n_pad / 64;
                let (eff_mode, cores) = effective_cores_for_mode(core_mode, oc_tiles);
                let key = FormKey {
                    k,
                    n_pad,
                    m: 1,
                    weight_bits,
                    in_act_bits,
                    out_act_bits,
                    cores,
                    is_lm_head,
                };
                let entry = groups.entry(key).or_insert_with(|| FormAccum {
                    roles: BTreeSet::new(),
                    primary_role: role.to_string(),
                    k,
                    n: shard_n,
                    n_pad,
                    m: 1,
                    weight_bits,
                    in_act_bits,
                    out_act_bits,
                    cores,
                    core_mode: eff_mode,
                    layers: BTreeSet::new(),
                    subgraph_instances: 0,
                    is_lm_head,
                });
                entry.roles.insert(role.to_string());
                if shard_n > entry.n {
                    entry.n = shard_n;
                }
                if let Some(l) = layer {
                    entry.layers.insert(l);
                }
                entry.subgraph_instances += 1;
            }
            Ok(())
        };

    for l in 0..n_layers {
        for (role, [oc, ic]) in layer_projection_shapes(cfg, l, opts.fuse_qkv_mlp) {
            record(Some(l), role, ic, oc, false)?;
        }
        for (_, role, [oc, ic]) in expert_shapes(cfg) {
            record(Some(l), role, ic, oc, false)?;
        }
    }
    record(
        None,
        "lm_head",
        cfg.hidden_size,
        cfg.unpadded_vocab_size,
        true,
    )?;

    let mut raw_forms: Vec<FormAccum> = groups.into_values().collect();
    raw_forms.sort_by_key(|f| {
        let tier = if f.is_lm_head {
            3u8
        } else {
            match f.weight_bits {
                8 => 0,
                4 => 1,
                _ => 2,
            }
        };
        let tile_bytes: usize = match f.weight_bits {
            2 => 1024,
            4 => 2048,
            6 => 3072,
            _ => 4096,
        };
        let total_weg_bytes = (f.n_pad / 64) * f.k.div_ceil(64) * tile_bytes;
        let mac_k = if f.weight_bits == 6 { 2 * f.k } else { f.k };
        (tier, total_weg_bytes, mac_k, f.n_pad, f.k)
    });

    let forms = raw_forms
        .into_iter()
        .enumerate()
        .map(|(idx, f)| {
            let order = idx + 1;
            let mac_k = if f.weight_bits == 6 { 2 * f.k } else { f.k };
            let stem = match (f.primary_role.as_str(), f.weight_bits) {
                ("k_proj", 8) => "k_proj_w8".to_string(),
                ("q_proj", 8) => "q_proj_w8".to_string(),
                ("o_proj", 8) => "o_proj_w8".to_string(),
                ("qkv_proj", 8) => "qkv_proj_w8".to_string(),
                ("moe_gate_up_proj", 4) => "moe_gate_up_w4".to_string(),
                ("moe_gate_up_proj", 6) => "moe_gate_up_w6".to_string(),
                ("moe_down_proj", 6) => "moe_down_w6".to_string(),
                ("lm_head", b) => format!("lm_head_s0_w{b}"),
                (role, b) => format!("{role}_w{b}"),
            };
            let probe_name = format!("{order:02}_{stem}");
            let projection = if f.is_lm_head && f.subgraph_instances > 1 {
                format!(
                    "lm_head_s0 (and {} sibling shard(s))",
                    f.subgraph_instances - 1
                )
            } else if f.roles.len() > 1 {
                let others: Vec<&str> = f
                    .roles
                    .iter()
                    .map(String::as_str)
                    .filter(|&r| r != f.primary_role)
                    .collect();
                format!("{} (and {})", f.primary_role, others.join(", "))
            } else {
                f.primary_role.clone()
            };
            let layers_with_form: Vec<usize> = f.layers.into_iter().collect();
            let layer_count = layers_with_form.len();
            let sample_layer = layers_with_form.first().copied();
            Inkling2ProgramForm {
                probe_name,
                projection,
                role: f.primary_role,
                k: f.k,
                mac_k,
                n: f.n,
                n_pad: f.n_pad,
                m: f.m,
                weight_bits: f.weight_bits,
                in_act_bits: f.in_act_bits,
                out_act_bits: f.out_act_bits,
                cores: f.cores,
                core_mode: f.core_mode,
                layers_with_form,
                layer_count,
                subgraph_instances: f.subgraph_instances,
                is_lm_head: f.is_lm_head,
                sample_layer,
            }
        })
        .collect();

    Ok(forms)
}

/// Return the ordered card probe forms for the chosen `Inkling-2-Mini` format.
pub fn inkling2_mini_probe_forms() -> Result<Vec<Inkling2ProgramForm>> {
    let cfg = Inkling2LoopConfig::inkling2_mini();
    let opts = inkling2_mini_chosen_options()?;
    inkling2_mini_program_forms(&cfg, &opts)
}

const CTRL_NAMES: [&str; 4] = ["attn", "k", "v", "mlp"];
const FP4_E2M1_MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

type ExpertWeightsF32 = (Vec<f32>, Vec<f32>, Vec<f32>);
type CtrlTriplet = (Vec<f32>, Vec<f32>, Vec<f32>);
type CrossPassMsgs = Vec<Vec<[Vec<f32>; 4]>>;

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).p_exp())
}

#[inline]
fn softcap_f32(x: f32, cap: f32) -> f32 {
    if cap > 0.0 {
        (x / cap).p_tanh() * cap
    } else {
        x
    }
}

/// Exact `Inkling2Loop` MoE activation:
/// `softcap(gate, gate_cap) * sigmoid(gate) * softcap(up, up_cap)`.
/// Note that `sigmoid` is applied to the un-softcapped `gate` values.
fn softcap_swiglu_vec(gate: &[f32], up: &[f32], gate_cap: f32, up_cap: f32) -> Vec<f32> {
    gate.iter()
        .zip(up.iter())
        .map(|(&g, &u)| softcap_f32(g, gate_cap) * sigmoid_f32(g) * softcap_f32(u, up_cap))
        .collect()
}

fn rms_no_gamma_f32(x: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let mean_sq: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / (n as f64);
    let inv = (mean_sq + f64::from(eps)).sqrt().recip() as f32;
    x.iter().map(|&v| v * inv).collect()
}

fn rms_heads_no_gamma_inplace(x: &mut [f32], head_dim: usize, eps: f32) {
    if head_dim == 0 {
        return;
    }
    for head in x.chunks_exact_mut(head_dim) {
        let mean_sq: f64 = head
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / (head_dim as f64);
        let inv = (mean_sq + f64::from(eps)).sqrt().recip() as f32;
        for v in head.iter_mut() {
            *v *= inv;
        }
    }
}

fn l2clip_heads_inplace(x: &mut [f32], head_dim: usize, threshold: f32) {
    if head_dim == 0 || threshold <= 0.0 {
        return;
    }
    for head in x.chunks_exact_mut(head_dim) {
        let sq: f64 = head.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let norm = sq.sqrt() as f32;
        let scale = (threshold / (norm + 1e-6)).min(1.0);
        if scale < 1.0 {
            for v in head.iter_mut() {
                *v *= scale;
            }
        }
    }
}

/// Convert `f32` to IEEE-754 binary16 bits (round-to-nearest-even, finite clamp to +/-65504).
fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0xff {
        return if frac != 0 {
            sign | 0x7e00
        } else {
            sign | 0x7c00
        };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7bff; // clamp to max finite f16 (65504.0)
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let half = 1u32 << (shift - 1);
        let round_bit = mant & ((1u32 << shift) - 1);
        let mut sub = mant >> shift;
        if round_bit > half || (round_bit == half && (sub & 1) != 0) {
            sub += 1;
        }
        return sign | (sub as u16);
    }
    let round_bit = frac & 0x1fff;
    let mut mant = frac >> 13;
    if round_bit > 0x1000 || (round_bit == 0x1000 && (mant & 1) != 0) {
        mant += 1;
        if mant == 0x0400 {
            let bumped = new_exp + 1;
            if bumped >= 31 {
                return sign | 0x7bff;
            }
            return sign | ((bumped as u16) << 10);
        }
    }
    sign | ((new_exp as u16) << 10) | (mant as u16)
}

fn f32_slice_to_f16_le_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 2);
    for &v in xs {
        out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
    out
}

/// Decode IEEE FP8 E4M3FN byte (`S=1, E=4, M=3, bias=7`, `0x7f`/`0xff` = NaN -> 0.0).
#[inline]
fn fp8_e4m3fn_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 3) & 0x0f;
    let mant = b & 0x07;
    if exp == 0x0f && mant == 0x07 {
        return 0.0;
    }
    if exp == 0 {
        sign * (f32::from(mant) / 8.0) * 2.0f32.powi(-6)
    } else {
        sign * (1.0 + f32::from(mant) / 8.0) * 2.0f32.powi(i32::from(exp) - 7)
    }
}

/// Decode E8M0 unsigned power-of-two scale (`2^(b - 127)`, `0xff` -> 0.0).
#[inline]
fn e8m0_to_f32(b: u8) -> f32 {
    if b == 0xff {
        0.0
    } else {
        f32::from_bits(u32::from(b) << 23)
    }
}

/// Decode one signed FP4 E2M1 nibble (`0..16`).
#[inline]
fn fp4_e2m1_to_f32(nibble: u8) -> f32 {
    let mag = FP4_E2M1_MAG[(nibble & 0x07) as usize];
    if (nibble & 0x08) != 0 { -mag } else { mag }
}

/// Static causal depthwise `Conv4` with residual (`+1` on newest tap) and `1 / sqrt(K + 1)`
/// folded in.
struct Conv4State {
    channels: usize,
    kernel_size: usize,
    w_folded: Vec<f32>,   // [channels, kernel_size], oldest first
    state: Vec<Vec<f32>>, // [kernel_size - 1][channels], oldest first
}

impl Conv4State {
    fn new(raw_w: &[f32], channels: usize, kernel_size: usize, extra: f32) -> Self {
        let inv = ((kernel_size + 1) as f64).sqrt().recip() as f32;
        let mut w_folded = vec![0.0f32; channels * kernel_size];
        for c in 0..channels {
            for j in 0..kernel_size {
                let raw = raw_w[c * kernel_size + j];
                let res = if j + 1 == kernel_size { 1.0 } else { 0.0 };
                w_folded[c * kernel_size + j] = (raw + res) * inv * extra;
            }
        }
        Self {
            channels,
            kernel_size,
            w_folded,
            state: vec![vec![0.0f32; channels]; kernel_size.saturating_sub(1)],
        }
    }

    fn step(&mut self, x: &[f32]) -> Vec<f32> {
        let k = self.kernel_size;
        let mut out = vec![0.0f32; self.channels];
        for (c, out_c) in out.iter_mut().enumerate() {
            let base = c * k;
            let mut acc = 0.0f32;
            for (j, st) in self.state.iter().enumerate() {
                acc += st[c] * self.w_folded[base + j];
            }
            acc += x[c] * self.w_folded[base + k - 1];
            *out_c = acc;
        }
        if !self.state.is_empty() {
            self.state.rotate_left(1);
            if let Some(last) = self.state.last_mut() {
                last.copy_from_slice(x);
            }
        }
        out
    }
}

/// Global-layer dynamic K/V `DynConv4`: per-token taps `(static_w + W_p @ h)` shared across each
/// KV head in backward lag order (`lag 0` = current token, `lag 0 += 1`, all `/ 3.0`).
struct DynConv4State {
    channels: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kernel_size: usize,
    static_w: Vec<f32>,    // [kernel_size, channels] (lag 0..kernel_size)
    weight_proj: Vec<f32>, // [n_kv_heads * kernel_size, H]
    state: Vec<Vec<f32>>,  // [kernel_size - 1][channels], oldest first
}

impl DynConv4State {
    fn new(
        static_w: Vec<f32>,
        weight_proj: Vec<f32>,
        channels: usize,
        n_kv_heads: usize,
        kernel_size: usize,
    ) -> Self {
        let head_dim = channels / n_kv_heads.max(1);
        Self {
            channels,
            n_kv_heads,
            head_dim,
            kernel_size,
            static_w,
            weight_proj,
            state: vec![vec![0.0f32; channels]; kernel_size.saturating_sub(1)],
        }
    }

    fn step(&mut self, x: &[f32], h_in: &[f32]) -> Vec<f32> {
        let k = self.kernel_size;
        let dyn_taps = matvec_f32(h_in, &self.weight_proj, self.n_kv_heads * k, h_in.len());
        let mut out = vec![0.0f32; self.channels];
        for kv_h in 0..self.n_kv_heads {
            for d in 0..self.head_dim {
                let ch = kv_h * self.head_dim + d;
                let mut acc = 0.0f32;
                for lag in 0..k {
                    let s_w = self.static_w[lag * self.channels + ch];
                    let d_w = dyn_taps[kv_h * k + lag];
                    let res = if lag == 0 { 1.0 } else { 0.0 };
                    let tap = (s_w + d_w + res) / 3.0;
                    let src = if lag == 0 {
                        x[ch]
                    } else {
                        self.state[k - 1 - lag][ch]
                    };
                    acc += tap * src;
                }
                out[ch] = acc;
            }
        }
        if !self.state.is_empty() {
            self.state.rotate_left(1);
            if let Some(last) = self.state.last_mut() {
                last.copy_from_slice(x);
            }
        }
        out
    }
}

/// Per-(layer, pass) KV cache + attention with relative-position bias and per-head sink slot.
struct InklingAttnState {
    is_global: bool,
    window: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    rel_extent: usize,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
}

impl InklingAttnState {
    fn new(
        is_global: bool,
        window: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rel_extent: usize,
    ) -> Self {
        let (k_cache, v_cache) = if is_global {
            (Vec::new(), Vec::new())
        } else {
            let kv_dim = n_kv_heads * head_dim;
            (
                vec![vec![0.0f32; kv_dim]; window],
                vec![vec![0.0f32; kv_dim]; window],
            )
        };
        Self {
            is_global,
            window,
            n_heads,
            n_kv_heads,
            head_dim,
            rel_extent,
            k_cache,
            v_cache,
        }
    }

    fn step(
        &mut self,
        q: &[f32],
        k: Vec<f32>,
        v: Vec<f32>,
        rel: &[f32],  // [n_heads, rel_extent]
        sink: &[f32], // [n_heads]
        pos: usize,
    ) -> Vec<f32> {
        if self.is_global {
            if pos < self.k_cache.len() {
                self.k_cache[pos] = k;
                self.v_cache[pos] = v;
            } else {
                self.k_cache.push(k);
                self.v_cache.push(v);
            }
        } else {
            let slot = pos % self.window;
            self.k_cache[slot] = k;
            self.v_cache[slot] = v;
        }

        let active = if self.is_global {
            pos + 1
        } else {
            (pos + 1).min(self.window)
        };
        let scale = (self.head_dim as f64).sqrt().recip();
        let gqa = (self.n_heads / self.n_kv_heads.max(1)).max(1);
        let mut out = vec![0.0f32; self.n_heads * self.head_dim];
        let mut scores = Vec::with_capacity(active + 1);

        for h in 0..self.n_heads {
            let kv_h = h / gqa;
            let qh = &q[h * self.head_dim..(h + 1) * self.head_dim];
            let rel_h = &rel[h * self.rel_extent..(h + 1) * self.rel_extent];
            scores.clear();
            let mut max_s = f64::from(sink[h]);

            for s in 0..active {
                let d = if self.is_global {
                    pos - s
                } else {
                    ((pos % self.window) + self.window - s) % self.window
                };
                let kh = &self.k_cache[s][kv_h * self.head_dim..(kv_h + 1) * self.head_dim];
                let dot: f64 = qh
                    .iter()
                    .zip(kh.iter())
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();
                let bias = if d < self.rel_extent {
                    f64::from(rel_h[d])
                } else {
                    0.0
                };
                let sc = dot * scale + bias;
                max_s = max_s.max(sc);
                scores.push(sc);
            }
            // Extra sink slot with zero K and V.
            scores.push(f64::from(sink[h]));

            let mut sum_e = 0.0f64;
            for sc in &mut scores {
                *sc = (*sc - max_s).p_exp();
                sum_e += *sc;
            }
            let inv = 1.0 / sum_e.max(1e-30);
            let oh = &mut out[h * self.head_dim..(h + 1) * self.head_dim];
            for (s, &w) in scores[..active].iter().enumerate() {
                let p = (w * inv) as f32;
                let vh = &self.v_cache[s][kv_h * self.head_dim..(kv_h + 1) * self.head_dim];
                for (dst, &vv) in oh.iter_mut().zip(vh.iter()) {
                    *dst += p * vv;
                }
            }
        }
        out
    }
}

/// Block Attention Residuals:
/// `softmax((qs @ s^T) / sqrt(H)) @ s` where `s = [blocks..., rms(partial)]`.
fn attn_res_f32(
    qs: &[f32],
    n_q: usize,
    h: usize,
    blocks: &[Vec<f32>],
    partial: &[f32],
    eps: f32,
) -> Vec<Vec<f32>> {
    let p_norm = rms_no_gamma_f32(partial, eps);
    let n_src = blocks.len() + 1;
    let inv_sqrt_h = (h as f64).sqrt().recip();
    let mut outs = Vec::with_capacity(n_q);
    let mut scores = vec![0.0f64; n_src];

    for qi in 0..n_q {
        let q = &qs[qi * h..(qi + 1) * h];
        let mut max_s = f64::NEG_INFINITY;
        for (si, b) in blocks.iter().enumerate() {
            let dot: f64 = q
                .iter()
                .zip(b.iter())
                .map(|(&a, &c)| f64::from(a) * f64::from(c))
                .sum();
            let s = dot * inv_sqrt_h;
            scores[si] = s;
            max_s = max_s.max(s);
        }
        let last_dot: f64 = q
            .iter()
            .zip(p_norm.iter())
            .map(|(&a, &c)| f64::from(a) * f64::from(c))
            .sum();
        let last_s = last_dot * inv_sqrt_h;
        scores[blocks.len()] = last_s;
        max_s = max_s.max(last_s);

        let mut sum_e = 0.0f64;
        for sc in &mut scores {
            *sc = (*sc - max_s).p_exp();
            sum_e += *sc;
        }
        let inv = 1.0 / sum_e.max(1e-30);
        let mut out = vec![0.0f32; h];
        for (si, b) in blocks.iter().enumerate() {
            let p = (scores[si] * inv) as f32;
            for (dst, &bv) in out.iter_mut().zip(b.iter()) {
                *dst += p * bv;
            }
        }
        let p_last = (scores[blocks.len()] * inv) as f32;
        for (dst, &pv) in out.iter_mut().zip(p_norm.iter()) {
            *dst += p_last * pv;
        }
        outs.push(out);
    }
    outs
}

/// Cross-pass loop controller gate:
/// `z = down @ concat(rms(h), rms(m)); (1 - tanh(forget @ z)) * h + tanh(gain @ z) * m`.
fn loop_gate_f32(
    h_vec: &[f32],
    m_vec: &[f32],
    down: &[f32],
    forget: &[f32],
    gain: &[f32],
    gate_rank: usize,
    eps: f32,
) -> Vec<f32> {
    let h = h_vec.len();
    let mut cat = Vec::with_capacity(2 * h);
    cat.extend_from_slice(&rms_no_gamma_f32(h_vec, eps));
    cat.extend_from_slice(&rms_no_gamma_f32(m_vec, eps));
    let z = matvec_f32(&cat, down, gate_rank, 2 * h);
    let fg = matvec_f32(&z, forget, h, gate_rank);
    let gn = matvec_f32(&z, gain, h, gate_rank);
    (0..h)
        .map(|i| (1.0 - fg[i].p_tanh()) * h_vec[i] + gn[i].p_tanh() * m_vec[i])
        .collect()
}

/// Compute all `(core_len, 4)` cross-pass loop messages for one token from `prev = (b_mid, x_end)`.
fn compute_cross_pass_msgs_token(
    msg_q: &[f32], // [core_len * 4, H]
    core_len: usize,
    h: usize,
    prev_block: &[f32],
    prev_x: &[f32],
    eps: f32,
) -> Vec<[Vec<f32>; 4]> {
    let prev_x_norm = rms_no_gamma_f32(prev_x, eps);
    let inv_sqrt_h = (h as f64).sqrt().recip();
    let mut out = Vec::with_capacity(core_len);
    for j in 0..core_len {
        let mut slot_msgs: [Vec<f32>; 4] = Default::default();
        for (k, slot) in slot_msgs.iter_mut().enumerate() {
            let q = &msg_q[(j * 4 + k) * h..(j * 4 + k + 1) * h];
            let s0: f64 = q
                .iter()
                .zip(prev_block.iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum::<f64>()
                * inv_sqrt_h;
            let s1: f64 = q
                .iter()
                .zip(prev_x_norm.iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum::<f64>()
                * inv_sqrt_h;
            let m = s0.max(s1);
            let e0 = (s0 - m).p_exp();
            let e1 = (s1 - m).p_exp();
            let inv = 1.0 / (e0 + e1).max(1e-30);
            let p0 = (e0 * inv) as f32;
            let p1 = (e1 * inv) as f32;
            *slot = (0..h)
                .map(|d| p0 * prev_block[d] + p1 * prev_x_norm[d])
                .collect();
        }
        out.push(slot_msgs);
    }
    out
}

/// Deterministic top-k host router matching `Inkling2Loop` and
/// `npu40_ext::moe_dispatch::MoeRouter` (`RouterScoring::SigmoidWithBiasTopK`).
fn route_token_f32(
    x: &[f32],
    router_w: &[f32],
    router_bias: Option<&[f32]>,
    num_experts: usize,
    top_k: usize,
    route_scale: f32,
) -> Vec<(usize, f32)> {
    let h = x.len();
    let mut scored: Vec<(usize, f32, f32)> = Vec::with_capacity(num_experts);
    for e in 0..num_experts {
        let row = &router_w[e * h..(e + 1) * h];
        let dot: f32 = x.iter().zip(row.iter()).map(|(&a, &b)| a * b).sum();
        let s = sigmoid_f32(dot);
        let sel = s + router_bias.map_or(0.0, |b| b[e]);
        scored.push((e, sel, s));
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(top_k);
    let denom: f32 = scored.iter().map(|(_, _, w)| *w).sum::<f32>() + 1e-20;
    scored
        .into_iter()
        .map(|(eid, _, w)| (eid, (w / denom) * route_scale))
        .collect()
}

// ============================================================================
// Weight sources
// ============================================================================

pub trait Inkling2LoopWeightSource: Send + Sync {
    fn config(&self) -> &Inkling2LoopConfig;
    fn prefix(&self) -> &str;
    fn tensor_shape(&self, name: &str) -> Option<&[usize]>;
    fn tensor_names(&self) -> Vec<&str>;
    fn tensor_dtype(&self, _name: &str) -> Option<&str> {
        None
    }

    fn has_tensor(&self, name: &str) -> bool {
        self.tensor_shape(name).is_some()
    }
    fn validate_tensor(&self, name: &str, expected: &[usize], _dtypes: &[&str]) -> Result<()> {
        let shape = self
            .tensor_shape(name)
            .ok_or_else(|| EmitError::Other(format!("missing Inkling2Loop tensor '{name}'")))?;
        check_shape(name, shape, expected)
    }

    fn prefixed_key(&self, name: &str) -> String {
        let key = format!("{}{name}", self.prefix());
        if self.has_tensor(name) && !self.has_tensor(&key) {
            name.to_string()
        } else {
            key
        }
    }
    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)>;

    fn read_prefixed_f32(&self, rel: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let p = self.prefix();
        if !p.is_empty() {
            let full = format!("{p}{rel}");
            if self.has_tensor(&full) {
                return self.read_tensor_f32(&full);
            }
        }
        self.read_tensor_f32(rel)
    }

    fn read_optional_prefixed_f32(&self, rel: &str) -> Result<Option<(Vec<usize>, Vec<f32>)>> {
        let p = self.prefix();
        if !p.is_empty() {
            let full = format!("{p}{rel}");
            if self.has_tensor(&full) {
                return self.read_tensor_f32(&full).map(Some);
            }
        }
        if self.has_tensor(rel) {
            self.read_tensor_f32(rel).map(Some)
        } else {
            Ok(None)
        }
    }

    fn read_optional_file(&self, _filename: &str) -> Result<Option<Vec<u8>>> {
        Ok(None)
    }

    fn read_embed_weight(&self) -> Result<(Vec<usize>, Vec<f32>)> {
        for rel in ["embed.weight", "embed_tokens.weight"] {
            if let Some(t) = self.read_optional_prefixed_f32(rel)? {
                return Ok(t);
            }
        }
        Err(EmitError::Other(
            "Inkling2Loop missing embed.weight / embed_tokens.weight".into(),
        ))
    }

    fn read_final_norm_weight(&self) -> Result<Vec<f32>> {
        for rel in ["norm.weight", "final_norm.weight"] {
            if let Some((_, v)) = self.read_optional_prefixed_f32(rel)? {
                return Ok(v);
            }
        }
        Err(EmitError::Other(
            "Inkling2Loop missing norm.weight / final_norm.weight".into(),
        ))
    }

    fn read_unembed_weight(&self) -> Result<(Vec<usize>, Vec<f32>)> {
        let cfg = self.config();
        if cfg.tie_word_embeddings {
            return self.read_embed_weight();
        }
        for rel in ["unembed.weight", "lm_head.weight"] {
            if let Some(t) = self.read_optional_prefixed_f32(rel)? {
                return Ok(t);
            }
        }
        if self.has_tensor("lm_head.weight") {
            return self.read_tensor_f32("lm_head.weight");
        }
        Err(EmitError::Other(
            "Inkling2Loop missing unembed.weight / lm_head.weight".into(),
        ))
    }

    /// Read and interleave `middle_cycle_cross_pass_queries` (`[2*core_len, H]`, `(q, mlp)`) and
    /// `middle_cycle_cross_pass_kv_queries` (`[2*core_len, H]`, `(k, v)`) into `[core_len, 4, H]`
    /// in `(q, k, v, mlp)` order.
    fn read_msg_q(&self) -> Result<Vec<f32>> {
        let cfg = self.config();
        let h = cfg.hidden_size;
        let core_len = cfg.core_len();
        if core_len == 0 {
            return Ok(Vec::new());
        }
        let (_, q_raw) = self.read_prefixed_f32("middle_cycle_cross_pass_queries")?;
        let (_, kv_raw) = self.read_prefixed_f32("middle_cycle_cross_pass_kv_queries")?;
        let expected = 2 * core_len * h;
        if q_raw.len() != expected || kv_raw.len() != expected {
            return Err(EmitError::Other(format!(
                "middle_cycle_cross_pass queries len mismatch: got ({}, {}), expected {expected}",
                q_raw.len(),
                kv_raw.len()
            )));
        }
        let mut msg_q = Vec::with_capacity(4 * core_len * h);
        for j in 0..core_len {
            let q_base = j * 2 * h;
            let kv_base = j * 2 * h;
            msg_q.extend_from_slice(&q_raw[q_base..q_base + h]); // q
            msg_q.extend_from_slice(&kv_raw[kv_base..kv_base + h]); // k
            msg_q.extend_from_slice(&kv_raw[kv_base + h..kv_base + 2 * h]); // v
            msg_q.extend_from_slice(&q_raw[q_base + h..q_base + 2 * h]); // mlp
        }
        Ok(msg_q)
    }

    fn read_router_weights(&self, l: usize) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let (_, w) = self.read_prefixed_f32(&format!("layers.{l}.mlp.gate.weight"))?;
        let bias = self
            .read_optional_prefixed_f32(&format!("layers.{l}.mlp.gate.bias"))?
            .map(|(_, b)| b);
        Ok((w, bias))
    }

    fn read_controllers(&self, l: usize) -> Result<[CtrlTriplet; 4]> {
        let mut out: [CtrlTriplet; 4] = Default::default();
        for (idx, name) in CTRL_NAMES.iter().enumerate() {
            let (_, down) =
                self.read_prefixed_f32(&format!("layers.{l}.controllers.{name}.down_weight"))?;
            let (_, forget) =
                self.read_prefixed_f32(&format!("layers.{l}.controllers.{name}.forget_weight"))?;
            let (_, gain) =
                self.read_prefixed_f32(&format!("layers.{l}.controllers.{name}.gain_weight"))?;
            out[idx] = (down, forget, gain);
        }
        Ok(out)
    }

    /// Read `(gate [I, H], up [I, H], down [H, I])` for routed expert `e` of physical layer `l`.
    fn read_expert_weights(&self, l: usize, e: usize) -> Result<ExpertWeightsF32> {
        let cfg = self.config();
        let g_rel = format!("layers.{l}.mlp.experts.{e}.gate_proj.weight");
        let u_rel = format!("layers.{l}.mlp.experts.{e}.up_proj.weight");
        let d_rel = format!("layers.{l}.mlp.experts.{e}.down_proj.weight");
        if let (Some((_, gw)), Some((_, uw)), Some((_, dw))) = (
            self.read_optional_prefixed_f32(&g_rel)?,
            self.read_optional_prefixed_f32(&u_rel)?,
            self.read_optional_prefixed_f32(&d_rel)?,
        ) {
            return Ok((gw, uw, dw));
        }
        let h = cfg.hidden_size;
        let mi = cfg.intermediate_size;
        for (gu_rel, dn_rel, interleaved) in [
            (
                format!("layers.{l}.mlp.experts.w13_weight"),
                format!("layers.{l}.mlp.experts.w2_weight"),
                true,
            ),
            (
                format!("layers.{l}.mlp.experts.gate_up_proj"),
                format!("layers.{l}.mlp.experts.down_proj"),
                false,
            ),
        ] {
            if let (Some((_, gu_all)), Some((_, dn_all))) = (
                self.read_optional_prefixed_f32(&gu_rel)?,
                self.read_optional_prefixed_f32(&dn_rel)?,
            ) {
                let gu_stride = 2 * mi * h;
                let dn_stride = h * mi;
                let gu_e = &gu_all[e * gu_stride..(e + 1) * gu_stride];
                let (gw, uw) = if interleaved {
                    deinterleave_w13_rows(gu_e, mi, h)
                } else {
                    (gu_e[..mi * h].to_vec(), gu_e[mi * h..].to_vec())
                };
                let dw = dn_all[e * dn_stride..(e + 1) * dn_stride].to_vec();
                return Ok((gw, uw, dw));
            }
        }
        Err(EmitError::Other(format!(
            "layer {l} expert {e} weights missing from Inkling2Loop source"
        )))
    }
}

/// Split interleaved `[2 * mi, h]` `w13_weight` rows into contiguous `gate` (`2*r`) and `up` (`2*r+1`).
fn deinterleave_w13_rows(w13: &[f32], mi: usize, h: usize) -> (Vec<f32>, Vec<f32>) {
    let mut gw = Vec::with_capacity(mi * h);
    let mut uw = Vec::with_capacity(mi * h);
    for r in 0..mi {
        let g_off = (2 * r) * h;
        let u_off = (2 * r + 1) * h;
        gw.extend_from_slice(&w13[g_off..g_off + h]);
        uw.extend_from_slice(&w13[u_off..u_off + h]);
    }
    (gw, uw)
}

pub struct Inkling2LoopSafetensorsDir {
    dir: PathBuf,
    config: Inkling2LoopConfig,
    prefix: String,
    index: HashMap<String, SafetensorEntry>,
}

impl Inkling2LoopSafetensorsDir {
    pub fn open(dir: &Path) -> Result<Self> {
        let fallback = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("inkling2-loop");
        let config = Inkling2LoopConfig::from_hf_config_json(&dir.join("config.json"), fallback)?;
        let index = index_safetensors_dir_checked(dir)?;

        let mut prefix = "model.llm.".to_string();
        for cand in ["model.llm.", "model.language_model.", "model.", ""] {
            if index.contains_key(&format!("{cand}embed.weight"))
                || index.contains_key(&format!("{cand}embed_tokens.weight"))
                || index.contains_key(&format!("{cand}layers.0.attn.wq_du.weight"))
            {
                prefix = cand.to_string();
                break;
            }
        }

        Ok(Self {
            dir: dir.to_path_buf(),
            config,
            prefix,
            index,
        })
    }

    fn read_raw_slice(&self, name: &str, byte_offset: usize, byte_len: usize) -> Result<Vec<u8>> {
        let ent = self.index.get(name).ok_or_else(|| {
            EmitError::Other(format!(
                "tensor '{name}' missing from Inkling2Loop safetensors in {}",
                self.dir.display()
            ))
        })?;
        if byte_offset
            .checked_add(byte_len)
            .is_none_or(|end| end > ent.byte_len)
        {
            return Err(EmitError::Other(format!(
                "slice at {byte_offset} with length {byte_len} out of bounds for '{name}' ({} bytes)",
                ent.byte_len
            )));
        }
        let timer = n40c_container::compile_timing::Stage::Checkpoint.start();
        let mut f = File::open(&ent.file_path)
            .map_err(|e| EmitError::Other(format!("opening {}: {e}", ent.file_path.display())))?;
        f.seek(SeekFrom::Start(ent.data_start + byte_offset as u64))
            .map_err(|e| EmitError::Other(format!("seeking '{name}': {e}")))?;
        let mut raw = vec![0u8; byte_len];
        f.read_exact(&mut raw)
            .map_err(|e| EmitError::Other(format!("reading '{name}': {e}")))?;
        timer.finish(raw.len());
        Ok(raw)
    }

    /// Read a single expert matrix `[rows, cols]` from a stacked 3D `[E, rows, cols*]` tensor
    /// supporting FP32/BF16/F16, NVFP4 (`*_scale` + `*_amax` + `*_outer_scale_denominator`), and
    /// MXFP8 (`*_scale` E8M0) without loading the entire 3D tensor into host RAM.
    fn read_stacked_expert_matrix(
        &self,
        base_key: &str,
        e: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>> {
        let ent = self.index.get(base_key).ok_or_else(|| {
            EmitError::Other(format!("stacked expert tensor '{base_key}' missing"))
        })?;
        let scale_key = format!("{base_key}_scale");
        let amax_key = format!("{base_key}_amax");
        let denom_key = format!("{base_key}_outer_scale_denominator");

        if ent.dtype == "U8" {
            // NVFP4: packed U8 [E, rows, cols/2], F8_E4M3 scale [E, rows, cols/16], F32 amax [E].
            let row_packed = cols / 2;
            let row_scales = cols / 16;
            let w_bytes = rows * row_packed;
            let s_bytes = rows * row_scales;
            let w_raw = self.read_raw_slice(base_key, e * w_bytes, w_bytes)?;
            let s_raw = self.read_raw_slice(&scale_key, e * s_bytes, s_bytes)?;
            let (_, amax_all) = self.read_tensor_f32(&amax_key)?;
            let (_, denom) = self.read_tensor_f32(&denom_key)?;
            let denom = denom
                .first()
                .copied()
                .filter(|val| val.is_finite() && *val > 0.0)
                .ok_or_else(|| {
                    EmitError::Other(format!("{denom_key}: expected a positive finite scale"))
                })?;
            let amax = amax_all
                .get(e)
                .copied()
                .filter(|val| val.is_finite() && *val >= 0.0)
                .ok_or_else(|| {
                    EmitError::Other(format!(
                        "{amax_key}: missing or invalid value for expert {e}"
                    ))
                })?;
            let outer = amax / denom.max(1e-20);
            let mut out = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let w_row = &w_raw[r * row_packed..(r + 1) * row_packed];
                let s_row = &s_raw[r * row_scales..(r + 1) * row_scales];
                let dst = &mut out[r * cols..(r + 1) * cols];
                for (bi, &byte) in w_row.iter().enumerate() {
                    let c0 = bi * 2;
                    let sc = fp8_e4m3fn_to_f32(s_row[c0 / 16]) * outer;
                    dst[c0] = fp4_e2m1_to_f32(byte & 0x0f) * sc;
                    dst[c0 + 1] = fp4_e2m1_to_f32(byte >> 4) * sc;
                }
            }
            return Ok(out);
        }

        if ent.dtype == "F8_E4M3" {
            // MXFP8: F8_E4M3 [E, rows, cols], U8 E8M0 scale [E, rows, cols/32].
            let row_scales = cols / 32;
            let w_bytes = rows * cols;
            let s_bytes = rows * row_scales;
            let w_raw = self.read_raw_slice(base_key, e * w_bytes, w_bytes)?;
            let s_raw = self.read_raw_slice(&scale_key, e * s_bytes, s_bytes)?;
            let mut out = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let w_row = &w_raw[r * cols..(r + 1) * cols];
                let s_row = &s_raw[r * row_scales..(r + 1) * row_scales];
                let dst = &mut out[r * cols..(r + 1) * cols];
                for (c, (d, &wb)) in dst.iter_mut().zip(w_row.iter()).enumerate() {
                    let sc = e8m0_to_f32(s_row[c / 32]);
                    *d = fp8_e4m3fn_to_f32(wb) * sc;
                }
            }
            return Ok(out);
        }

        let elem_bytes = match ent.dtype.as_str() {
            "F32" => 4,
            "BF16" | "F16" => 2,
            other => {
                return Err(EmitError::Other(format!(
                    "unsupported stacked expert dtype '{other}' for '{base_key}'"
                )));
            }
        };
        let expert_bytes = rows * cols * elem_bytes;
        let mut expert = ent.clone();
        expert.data_start += (e * expert_bytes) as u64;
        expert.byte_len = expert_bytes;
        expert.shape = vec![rows, cols];
        expert.read_f32(base_key).map(|(_, values)| values)
    }
}

impl Inkling2LoopWeightSource for Inkling2LoopSafetensorsDir {
    fn config(&self) -> &Inkling2LoopConfig {
        &self.config
    }

    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn tensor_shape(&self, name: &str) -> Option<&[usize]> {
        self.index.get(name).map(|entry| entry.shape.as_slice())
    }

    fn tensor_dtype(&self, name: &str) -> Option<&str> {
        self.index.get(name).map(|entry| entry.dtype.as_str())
    }

    fn tensor_names(&self) -> Vec<&str> {
        self.index.keys().map(String::as_str).collect()
    }

    fn validate_tensor(&self, name: &str, expected: &[usize], dtypes: &[&str]) -> Result<()> {
        let ent = self
            .index
            .get(name)
            .ok_or_else(|| EmitError::Other(format!("missing Inkling2Loop tensor '{name}'")))?;
        check_shape(name, &ent.shape, expected)?;
        let element_bytes = match ent.dtype.as_str() {
            "F32" => 4,
            "F16" | "BF16" => 2,
            _ => 1,
        };
        if !dtypes.contains(&ent.dtype.as_str()) {
            return Err(EmitError::Other(format!(
                "{name}: unsupported dtype '{}', expected one of {dtypes:?}",
                ent.dtype
            )));
        }
        let bytes = expected
            .iter()
            .try_fold(element_bytes, |n: usize, d| n.checked_mul(*d))
            .ok_or_else(|| EmitError::Other(format!("{name}: tensor byte length overflow")))?;
        check_shape(name, &[ent.byte_len], &[bytes])
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let ent = self.index.get(name).ok_or_else(|| {
            EmitError::Other(format!(
                "tensor '{name}' missing from Inkling2Loop safetensors in {}",
                self.dir.display()
            ))
        })?;
        ent.read_f32(name)
    }

    fn read_optional_file(&self, filename: &str) -> Result<Option<Vec<u8>>> {
        let path = self.dir.join(filename);
        match fs::read(&path) {
            Ok(raw) => Ok(Some(raw)),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(err) => Err(EmitError::Other(format!(
                "reading {}: {err}",
                path.display()
            ))),
        }
    }

    fn read_expert_weights(&self, l: usize, e: usize) -> Result<ExpertWeightsF32> {
        let w13_key = self.prefixed_key(&format!("layers.{l}.mlp.experts.w13_weight"));
        let w2_key = self.prefixed_key(&format!("layers.{l}.mlp.experts.w2_weight"));
        if self.index.contains_key(&w13_key) && self.index.contains_key(&w2_key) {
            let h = self.config.hidden_size;
            let mi = self.config.intermediate_size;
            let w13 = self.read_stacked_expert_matrix(&w13_key, e, 2 * mi, h)?;
            let w2 = self.read_stacked_expert_matrix(&w2_key, e, h, mi)?;
            let (gw, uw) = deinterleave_w13_rows(&w13, mi, h);
            return Ok((gw, uw, w2));
        }
        // Fallback to per-expert or standard stacked float keys.
        let g_rel = format!("layers.{l}.mlp.experts.{e}.gate_proj.weight");
        let u_rel = format!("layers.{l}.mlp.experts.{e}.up_proj.weight");
        let d_rel = format!("layers.{l}.mlp.experts.{e}.down_proj.weight");
        if let (Some((_, gw)), Some((_, uw)), Some((_, dw))) = (
            self.read_optional_prefixed_f32(&g_rel)?,
            self.read_optional_prefixed_f32(&u_rel)?,
            self.read_optional_prefixed_f32(&d_rel)?,
        ) {
            return Ok((gw, uw, dw));
        }
        let gu_key = self.prefixed_key(&format!("layers.{l}.mlp.experts.gate_up_proj"));
        let dn_key = self.prefixed_key(&format!("layers.{l}.mlp.experts.down_proj"));
        if self.index.contains_key(&gu_key) && self.index.contains_key(&dn_key) {
            let h = self.config.hidden_size;
            let mi = self.config.intermediate_size;
            let gu = self.read_stacked_expert_matrix(&gu_key, e, 2 * mi, h)?;
            let dw = self.read_stacked_expert_matrix(&dn_key, e, h, mi)?;
            return Ok((gu[..mi * h].to_vec(), gu[mi * h..].to_vec(), dw));
        }
        Err(EmitError::Other(format!(
            "layer {l} expert {e} weights missing from {}",
            self.dir.display()
        )))
    }
}

/// Deterministic synthetic `Inkling2Loop` model for fast end-to-end compilation & accuracy tests.
pub struct SyntheticInkling2LoopModel {
    pub config: Inkling2LoopConfig,
    pub tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
}

impl SyntheticInkling2LoopModel {
    pub fn generate(config: Inkling2LoopConfig, seed: u64) -> Self {
        let mut st = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        fn next_norm(st: &mut u64) -> f32 {
            let mut acc = 0.0f32;
            for _ in 0..4 {
                *st = st
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = ((*st >> 40) as f32) / ((1u32 << 24) as f32);
                acc += u;
            }
            acc - 2.0
        }
        fn make_mat(st: &mut u64, rows: usize, cols: usize, scale: f32) -> (Vec<usize>, Vec<f32>) {
            let v: Vec<f32> = (0..rows * cols).map(|_| next_norm(st) * scale).collect();
            (vec![rows, cols], v)
        }
        fn make_vec(st: &mut u64, len: usize, bias: f32, scale: f32) -> (Vec<usize>, Vec<f32>) {
            let v: Vec<f32> = (0..len).map(|_| bias + next_norm(st) * scale).collect();
            (vec![len], v)
        }

        let p = "model.llm.";
        let h = config.hidden_size;
        let mi = config.intermediate_size;
        let q_dim = config.q_dim();
        let kv_dim = config.kv_dim();
        let n_heads = config.num_attention_heads;
        let n_kv = config.num_key_value_heads;
        let d_rel = config.d_rel;
        let rel_ext = config.rel_extent;
        let taps = config.sconv_kernel_size;
        let rank = config.gate_rank;
        let inv_h = (h as f32).sqrt().recip() * 0.45;
        let inv_q = (q_dim as f32).sqrt().recip() * 0.45;
        let inv_m = (mi as f32).sqrt().recip() * 0.35;
        let inv_r = (rank as f32).sqrt().recip() * 0.25;
        let mut tensors = BTreeMap::new();

        tensors.insert(
            format!("{p}embed.weight"),
            make_mat(&mut st, config.vocab_size, h, 0.25),
        );
        tensors.insert(
            format!("{p}embed_norm.weight"),
            make_vec(&mut st, h, 1.0, 0.05),
        );
        tensors.insert(format!("{p}norm.weight"), make_vec(&mut st, h, 1.0, 0.05));
        tensors.insert(
            format!("{p}attn_res.output_query"),
            make_vec(&mut st, h, 0.0, 0.2),
        );
        let core_len = config.core_len();
        if core_len > 0 {
            tensors.insert(
                format!("{p}middle_cycle_cross_pass_queries"),
                make_mat(&mut st, 2 * core_len, h, 0.2),
            );
            tensors.insert(
                format!("{p}middle_cycle_cross_pass_kv_queries"),
                make_mat(&mut st, 2 * core_len, h, 0.2),
            );
        }

        for l in 0..config.num_hidden_layers {
            let is_glob = config.is_global(l);
            if l > 0 {
                let nq = if is_glob { 3 } else { 1 };
                let (shape, data) = if is_glob {
                    make_mat(&mut st, 3, h, 0.2)
                } else {
                    make_vec(&mut st, h, 0.0, 0.2)
                };
                debug_assert_eq!(data.len(), nq * h);
                tensors.insert(format!("{p}attn_res.attn_queries.{}", l - 1), (shape, data));
            }
            tensors.insert(
                format!("{p}attn_res.mlp_queries.{l}"),
                make_vec(&mut st, h, 0.0, 0.2),
            );

            if config.is_in_loop(l) {
                for name in CTRL_NAMES {
                    tensors.insert(
                        format!("{p}layers.{l}.controllers.{name}.down_weight"),
                        make_mat(&mut st, rank, 2 * h, inv_h * 0.5),
                    );
                    tensors.insert(
                        format!("{p}layers.{l}.controllers.{name}.forget_weight"),
                        make_mat(&mut st, h, rank, inv_r),
                    );
                    tensors.insert(
                        format!("{p}layers.{l}.controllers.{name}.gain_weight"),
                        make_mat(&mut st, h, rank, inv_r),
                    );
                }
            }

            if is_glob {
                for ch in ["q", "k", "v"] {
                    tensors.insert(
                        format!("{p}layers.{l}.{ch}_input_norm.weight"),
                        make_vec(&mut st, h, 1.0, 0.05),
                    );
                }
                for ch in ["k", "v"] {
                    tensors.insert(
                        format!("{p}layers.{l}.attn.{ch}_sconv.static_w"),
                        make_mat(&mut st, taps, kv_dim, 0.15),
                    );
                    tensors.insert(
                        format!("{p}layers.{l}.attn.{ch}_sconv.weight_proj"),
                        make_mat(&mut st, n_kv * taps, h, inv_h * 0.5),
                    );
                }
            } else {
                tensors.insert(
                    format!("{p}layers.{l}.attn_norm.weight"),
                    make_vec(&mut st, h, 1.0, 0.05),
                );
                for ch in ["k", "v"] {
                    let (_, w) = make_mat(&mut st, kv_dim, taps, 0.15);
                    tensors.insert(
                        format!("{p}layers.{l}.attn.{ch}_sconv.weight"),
                        (vec![kv_dim, 1, taps], w),
                    );
                }
            }

            tensors.insert(
                format!("{p}layers.{l}.attn.wq_du.weight"),
                make_mat(&mut st, q_dim, h, inv_h),
            );
            tensors.insert(
                format!("{p}layers.{l}.attn.wk_dv.weight"),
                make_mat(&mut st, kv_dim, h, inv_h),
            );
            tensors.insert(
                format!("{p}layers.{l}.attn.wv_dv.weight"),
                make_mat(&mut st, kv_dim, h, inv_h),
            );
            tensors.insert(
                format!("{p}layers.{l}.attn.wo_ud.weight"),
                make_mat(&mut st, h, q_dim, inv_q),
            );
            tensors.insert(
                format!("{p}layers.{l}.attn.q_l2_clip.scale"),
                (
                    vec![n_heads, config.head_dim],
                    make_vec(&mut st, q_dim, 1.0, 0.05).1,
                ),
            );
            tensors.insert(
                format!("{p}layers.{l}.attn.rel_l2_clip.scale"),
                (
                    vec![n_heads, d_rel],
                    make_vec(&mut st, n_heads * d_rel, 1.0, 0.05).1,
                ),
            );
            tensors.insert(
                format!("{p}layers.{l}.attn.wr_du.weight"),
                make_mat(&mut st, n_heads * d_rel, h, inv_h * 0.5),
            );
            tensors.insert(
                format!("{p}layers.{l}.attn.rel_logits_proj.proj"),
                make_mat(&mut st, d_rel, rel_ext, 0.2),
            );
            tensors.insert(
                format!("{p}layers.{l}.attn.attn_sink_proj.weight"),
                make_mat(&mut st, n_heads, h, inv_h * 0.5),
            );
            tensors.insert(
                format!("{p}layers.{l}.attn.gate_attn.weight"),
                make_mat(&mut st, q_dim, h, inv_h),
            );
            let (_, ac_w) = make_mat(&mut st, h, taps, 0.15);
            tensors.insert(
                format!("{p}layers.{l}.attn_sconv.weight"),
                (vec![h, 1, taps], ac_w),
            );

            tensors.insert(
                format!("{p}layers.{l}.mlp_norm.weight"),
                make_vec(&mut st, h, 1.0, 0.05),
            );
            tensors.insert(
                format!("{p}layers.{l}.mlp.gate.weight"),
                make_mat(&mut st, config.n_routed_experts, h, inv_h),
            );
            if config.use_gate_bias {
                tensors.insert(
                    format!("{p}layers.{l}.mlp.gate.bias"),
                    make_vec(&mut st, config.n_routed_experts, 0.0, 0.05),
                );
            }
            for e in 0..config.n_routed_experts {
                tensors.insert(
                    format!("{p}layers.{l}.mlp.experts.{e}.gate_proj.weight"),
                    make_mat(&mut st, mi, h, inv_h),
                );
                tensors.insert(
                    format!("{p}layers.{l}.mlp.experts.{e}.up_proj.weight"),
                    make_mat(&mut st, mi, h, inv_h),
                );
                tensors.insert(
                    format!("{p}layers.{l}.mlp.experts.{e}.down_proj.weight"),
                    make_mat(&mut st, h, mi, inv_m * 0.35),
                );
            }
            let (_, mc_w) = make_mat(&mut st, h, taps, 0.15);
            tensors.insert(
                format!("{p}layers.{l}.mlp_sconv.weight"),
                (vec![h, 1, taps], mc_w),
            );
        }

        if !config.tie_word_embeddings {
            tensors.insert(
                format!("{p}unembed.weight"),
                make_mat(&mut st, config.vocab_size, h, inv_h),
            );
        }

        Self { config, tensors }
    }
}

impl Inkling2LoopWeightSource for SyntheticInkling2LoopModel {
    fn config(&self) -> &Inkling2LoopConfig {
        &self.config
    }

    fn prefix(&self) -> &str {
        "model.llm."
    }

    fn tensor_shape(&self, name: &str) -> Option<&[usize]> {
        self.tensors.get(name).map(|(shape, _)| shape.as_slice())
    }

    fn tensor_names(&self) -> Vec<&str> {
        self.tensors.keys().map(String::as_str).collect()
    }

    fn validate_tensor(&self, name: &str, expected: &[usize], _dtypes: &[&str]) -> Result<()> {
        let (shape, raw) = self
            .tensors
            .get(name)
            .ok_or_else(|| EmitError::Other(format!("missing Inkling2Loop tensor '{name}'")))?;
        check_shape(name, shape, expected)?;
        check_shape(name, &[raw.len()], &[expected.iter().product()])
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        self.tensors.get(name).cloned().ok_or_else(|| {
            EmitError::Other(format!("synthetic Inkling2Loop tensor '{name}' missing"))
        })
    }
}

// ============================================================================
// Exact FP32 Forward Pass & Multi-Pass Calibration Collector
// ============================================================================

/// Merge per-channel calibration `out_scales` (element-wise max) and optional `calib_inputs`
/// across multiple unrolled loop passes sharing the same physical layer `l`.
fn merge_calib_proj(
    calib: &mut LlamaCalibData,
    proj_name: &str,
    xs_raw: &[Vec<f32>],
    ys: &[Vec<f32>],
    oc: usize,
    collect_inputs: bool,
    hadamard_max_block: usize,
) {
    if xs_raw.is_empty() || ys.is_empty() {
        return;
    }
    let previous = calib.out_scales.remove(proj_name);
    record_calib_proj(
        calib,
        proj_name,
        xs_raw,
        ys,
        oc,
        collect_inputs,
        hadamard_max_block,
    );
    if let (Some(previous), Some(current)) = (previous, calib.out_scales.get_mut(proj_name)) {
        for (scale, prior) in current.iter_mut().zip(previous) {
            *scale = scale.max(prior);
        }
    }
}

/// Execute one physical layer `l` across all tokens in `chunks` in exact FP32, updating
/// `(x_states, block_states)` in place and optionally accumulating calibration statistics into
/// `calib`. Because physical layers `core_start..core_end` execute `num_passes` times, calling
/// this per `(layer, pass)` automatically merges calibration across all loop passes.
#[allow(clippy::too_many_arguments)]
fn run_fp32_layer_pass<S: Inkling2LoopWeightSource>(
    src: &S,
    l: usize,
    chunk_lens: &[usize],
    x_states: &mut [Vec<f32>],
    block_states: &mut [Vec<Vec<f32>>],
    pass_msgs: Option<&CrossPassMsgs>,
    msg_slot: usize,
    calib: Option<&mut LlamaCalibData>,
    collect_inputs: bool,
    hadamard_max_block: usize,
) -> Result<()> {
    let cfg = src.config();
    let h = cfg.hidden_size;
    let mi = cfg.intermediate_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let n_heads = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let head_dim = cfg.head_dim;
    let d_rel = cfg.d_rel;
    let rel_ext = cfg.rel_extent;
    let taps = cfg.sconv_kernel_size;
    let eps = cfg.rms_norm_eps;
    let is_glob = cfg.is_global(l);
    let total_tok = x_states.len();

    let attn_q = if l > 0 {
        Some(
            src.read_prefixed_f32(&format!("attn_res.attn_queries.{}", l - 1))?
                .1,
        )
    } else {
        None
    };
    let (_, mlp_q) = src.read_prefixed_f32(&format!("attn_res.mlp_queries.{l}"))?;
    let ctrls = if pass_msgs.is_some() {
        Some(src.read_controllers(l)?)
    } else {
        None
    };

    let (attn_norm, qkv_norms) = if is_glob {
        let (_, qn) = src.read_prefixed_f32(&format!("layers.{l}.q_input_norm.weight"))?;
        let (_, kn) = src.read_prefixed_f32(&format!("layers.{l}.k_input_norm.weight"))?;
        let (_, vn) = src.read_prefixed_f32(&format!("layers.{l}.v_input_norm.weight"))?;
        (None, Some([qn, kn, vn]))
    } else {
        let (_, an) = src.read_prefixed_f32(&format!("layers.{l}.attn_norm.weight"))?;
        (Some(an), None)
    };

    let (_, wq) = src.read_prefixed_f32(&format!("layers.{l}.attn.wq_du.weight"))?;
    let (_, wk) = src.read_prefixed_f32(&format!("layers.{l}.attn.wk_dv.weight"))?;
    let (_, wv) = src.read_prefixed_f32(&format!("layers.{l}.attn.wv_dv.weight"))?;
    let (_, wo) = src.read_prefixed_f32(&format!("layers.{l}.attn.wo_ud.weight"))?;
    let (_, q_clip_scale) = src.read_prefixed_f32(&format!("layers.{l}.attn.q_l2_clip.scale"))?;
    let (_, rel_clip_scale) =
        src.read_prefixed_f32(&format!("layers.{l}.attn.rel_l2_clip.scale"))?;
    let (_, wr) = src.read_prefixed_f32(&format!("layers.{l}.attn.wr_du.weight"))?;
    let (_, rel_proj) = src.read_prefixed_f32(&format!("layers.{l}.attn.rel_logits_proj.proj"))?;
    let (_, sink_w) = src.read_prefixed_f32(&format!("layers.{l}.attn.attn_sink_proj.weight"))?;
    let (_, gate_attn_w) = src.read_prefixed_f32(&format!("layers.{l}.attn.gate_attn.weight"))?;
    let (_, attn_sconv_w) = src.read_prefixed_f32(&format!("layers.{l}.attn_sconv.weight"))?;

    let (local_kv_sconv, global_kv_sconv) = if is_glob {
        let (_, ks) = src.read_prefixed_f32(&format!("layers.{l}.attn.k_sconv.static_w"))?;
        let (_, kp) = src.read_prefixed_f32(&format!("layers.{l}.attn.k_sconv.weight_proj"))?;
        let (_, vs) = src.read_prefixed_f32(&format!("layers.{l}.attn.v_sconv.static_w"))?;
        let (_, vp) = src.read_prefixed_f32(&format!("layers.{l}.attn.v_sconv.weight_proj"))?;
        (None, Some((ks, kp, vs, vp)))
    } else {
        let (_, kw_c) = src.read_prefixed_f32(&format!("layers.{l}.attn.k_sconv.weight"))?;
        let (_, vw_c) = src.read_prefixed_f32(&format!("layers.{l}.attn.v_sconv.weight"))?;
        (Some((kw_c, vw_c)), None)
    };

    let (_, mlp_norm) = src.read_prefixed_f32(&format!("layers.{l}.mlp_norm.weight"))?;
    let (router_w, router_bias) = src.read_router_weights(l)?;
    let (_, mlp_sconv_w) = src.read_prefixed_f32(&format!("layers.{l}.mlp_sconv.weight"))?;

    let mut q_xs = Vec::with_capacity(total_tok);
    let mut k_xs = Vec::with_capacity(total_tok);
    let mut v_xs = Vec::with_capacity(total_tok);
    let mut q_ys = Vec::with_capacity(total_tok);
    let mut k_ys = Vec::with_capacity(total_tok);
    let mut v_ys = Vec::with_capacity(total_tok);
    let mut o_xs = Vec::with_capacity(total_tok);
    let mut o_ys = Vec::with_capacity(total_tok);

    // Cache dequantized experts on demand within this layer pass.
    let mut expert_cache: HashMap<usize, ExpertWeightsF32> = HashMap::new();
    let mut exp_up_xs: Vec<Vec<Vec<f32>>> = vec![Vec::new(); cfg.n_routed_experts];
    let mut exp_up_ys: Vec<Vec<Vec<f32>>> = vec![Vec::new(); cfg.n_routed_experts];
    let mut exp_dn_xs: Vec<Vec<Vec<f32>>> = vec![Vec::new(); cfg.n_routed_experts];
    let mut exp_dn_ys: Vec<Vec<Vec<f32>>> = vec![Vec::new(); cfg.n_routed_experts];

    let boundary = l.is_multiple_of(cfg.n_layers_per_attn_res_block);
    let mut cursor = 0usize;

    for &clen in chunk_lens {
        let mut attn_st = InklingAttnState::new(
            is_glob,
            cfg.sliding_window_size,
            n_heads,
            n_kv,
            head_dim,
            rel_ext,
        );
        let mut k_conv_loc = local_kv_sconv
            .as_ref()
            .map(|(kw_c, _)| Conv4State::new(kw_c, kv_dim, taps, 1.0));
        let mut v_conv_loc = local_kv_sconv
            .as_ref()
            .map(|(_, vw_c)| Conv4State::new(vw_c, kv_dim, taps, 1.0));
        let mut k_conv_glob = global_kv_sconv
            .as_ref()
            .map(|(ks, kp, _, _)| DynConv4State::new(ks.clone(), kp.clone(), kv_dim, n_kv, taps));
        let mut v_conv_glob = global_kv_sconv
            .as_ref()
            .map(|(_, _, vs, vp)| DynConv4State::new(vs.clone(), vp.clone(), kv_dim, n_kv, taps));
        let mut ac = Conv4State::new(&attn_sconv_w, h, taps, 1.0);
        let mut mc = Conv4State::new(&mlp_sconv_w, h, taps, 1.0);

        for pos in 0..clen {
            let t = cursor + pos;
            let x = x_states[t].clone();
            let blocks = &block_states[t];

            let mut ins: [Vec<f32>; 3] = match &attn_q {
                None => [x.clone(), x.clone(), x.clone()],
                Some(aq) => {
                    if is_glob {
                        let mut r = attn_res_f32(aq, 3, h, blocks, &x, eps);
                        let v_in = r.remove(2);
                        let k_in = r.remove(1);
                        let q_in = r.remove(0);
                        [q_in, k_in, v_in]
                    } else {
                        let r0 = attn_res_f32(aq, 1, h, blocks, &x, eps).remove(0);
                        [r0.clone(), r0.clone(), r0]
                    }
                }
            };

            if let (Some(all_msgs), Some(c)) = (pass_msgs, &ctrls) {
                let m = &all_msgs[t][msg_slot];
                for (slot, (msg, ctrl)) in ins.iter_mut().zip(m.iter().zip(c.iter())) {
                    *slot = loop_gate_f32(slot, msg, &ctrl.0, &ctrl.1, &ctrl.2, cfg.gate_rank, eps);
                }
            }

            let (hq, hk, hv) = if let Some(norms) = &qkv_norms {
                (
                    rms_norm_f32(&ins[0], &norms[0], eps),
                    rms_norm_f32(&ins[1], &norms[1], eps),
                    rms_norm_f32(&ins[2], &norms[2], eps),
                )
            } else {
                let an = attn_norm.as_deref().unwrap_or(&[]);
                (
                    rms_norm_f32(&ins[0], an, eps),
                    rms_norm_f32(&ins[1], an, eps),
                    rms_norm_f32(&ins[2], an, eps),
                )
            };

            let tau = if is_glob {
                let ratio = ((pos + 1) as f64 / (cfg.log_scaling_n_floor.max(1) as f64)).max(1.0);
                1.0 + cfg.log_scaling_alpha * (ratio.p_ln() as f32)
            } else {
                1.0
            };

            let q_raw = matvec_f32(&hq, &wq, q_dim, h);
            let k_raw = matvec_f32(&hk, &wk, kv_dim, h);
            let v_raw = matvec_f32(&hv, &wv, kv_dim, h);

            if calib.is_some() {
                q_xs.push(hq.clone());
                k_xs.push(hk.clone());
                v_xs.push(hv.clone());
                q_ys.push(q_raw.clone());
                k_ys.push(k_raw.clone());
                v_ys.push(v_raw.clone());
            }

            let mut q: Vec<f32> = q_raw
                .iter()
                .zip(q_clip_scale.iter())
                .map(|(&a, &s)| a * s)
                .collect();
            l2clip_heads_inplace(&mut q, head_dim, cfg.qk_l2_clip_threshold);
            if tau != 1.0 {
                for v in &mut q {
                    *v *= tau;
                }
            }

            let mut k = if let Some(kc) = k_conv_glob.as_mut() {
                kc.step(&k_raw, &hk)
            } else {
                k_conv_loc
                    .as_mut()
                    .ok_or_else(|| EmitError::Other("missing layer short convolution".into()))?
                    .step(&k_raw)
            };
            let mut v = if let Some(vc) = v_conv_glob.as_mut() {
                vc.step(&v_raw, &hv)
            } else {
                v_conv_loc
                    .as_mut()
                    .ok_or_else(|| EmitError::Other("missing layer short convolution".into()))?
                    .step(&v_raw)
            };
            l2clip_heads_inplace(&mut k, head_dim, cfg.qk_l2_clip_threshold);
            if cfg.use_value_norm_no_gamma {
                rms_heads_no_gamma_inplace(&mut v, head_dim, eps);
            }

            let mut rs: Vec<f32> = matvec_f32(&hq, &wr, n_heads * d_rel, h)
                .iter()
                .zip(rel_clip_scale.iter())
                .map(|(&a, &s)| a * s)
                .collect();
            l2clip_heads_inplace(&mut rs, d_rel, cfg.rel_l2_clip_threshold);
            if tau != 1.0 {
                for rv in &mut rs {
                    *rv *= tau;
                }
            }
            let mut rel = vec![0.0f32; n_heads * rel_ext];
            for hi in 0..n_heads {
                let rsh = &rs[hi * d_rel..(hi + 1) * d_rel];
                let dst = &mut rel[hi * rel_ext..(hi + 1) * rel_ext];
                for (di, &rv) in rsh.iter().enumerate() {
                    let row = &rel_proj[di * rel_ext..(di + 1) * rel_ext];
                    for (d, &pv) in dst.iter_mut().zip(row.iter()) {
                        *d += rv * pv;
                    }
                }
            }
            let sink = matvec_f32(&hq, &sink_w, n_heads, h);

            let mut attn_out = attn_st.step(&q, k, v, &rel, &sink, pos);
            let gate_logits = matvec_f32(&hq, &gate_attn_w, q_dim, h);
            for (a, &g) in attn_out.iter_mut().zip(gate_logits.iter()) {
                *a *= sigmoid_f32(g);
            }
            let o_proj = matvec_f32(&attn_out, &wo, h, q_dim);
            if calib.is_some() {
                o_xs.push(attn_out);
                o_ys.push(o_proj.clone());
            }

            let c_out = ac.step(&o_proj);
            if boundary {
                block_states[t].push(rms_no_gamma_f32(&x, eps));
            }
            let res: Vec<f32> = if boundary {
                c_out
            } else {
                x.iter().zip(c_out.iter()).map(|(&a, &b)| a + b).collect()
            };

            let mut mi_in = attn_res_f32(&mlp_q, 1, h, &block_states[t], &res, eps).remove(0);
            if let (Some(all_msgs), Some(c)) = (pass_msgs, &ctrls) {
                let m3 = &all_msgs[t][msg_slot][3];
                mi_in = loop_gate_f32(&mi_in, m3, &c[3].0, &c[3].1, &c[3].2, cfg.gate_rank, eps);
            }

            let mlp_in = rms_norm_f32(&mi_in, &mlp_norm, eps);
            let routed = route_token_f32(
                &mlp_in,
                &router_w,
                router_bias.as_deref(),
                cfg.n_routed_experts,
                cfg.num_experts_per_tok,
                cfg.route_scale,
            );
            let mut moe_out = vec![0.0f32; h];
            for (eid, wt) in routed {
                if let std::collections::hash_map::Entry::Vacant(e) = expert_cache.entry(eid) {
                    e.insert(src.read_expert_weights(l, eid)?);
                }
                let (gw, uw, dw) = &expert_cache[&eid];
                let g = matvec_f32(&mlp_in, gw, mi, h);
                let u = matvec_f32(&mlp_in, uw, mi, h);
                let act = softcap_swiglu_vec(&g, &u, cfg.mlp_gate_softcap, cfg.mlp_up_softcap);
                let d = matvec_f32(&act, dw, h, mi);
                if calib.is_some() {
                    let mut gu = Vec::with_capacity(2 * mi);
                    gu.extend_from_slice(&g);
                    gu.extend_from_slice(&u);
                    exp_up_xs[eid].push(mlp_in.clone());
                    exp_up_ys[eid].push(gu);
                    exp_dn_xs[eid].push(act);
                    exp_dn_ys[eid].push(d.clone());
                }
                for (dst, &dv) in moe_out.iter_mut().zip(d.iter()) {
                    *dst += dv * wt;
                }
            }
            let mc_out = mc.step(&moe_out);
            x_states[t] = res
                .iter()
                .zip(mc_out.iter())
                .map(|(&a, &b)| a + b)
                .collect();
        }
        cursor += clen;
    }

    if let Some(cal) = calib {
        merge_calib_proj(
            cal,
            &format!("layer_{l:02}_q_proj"),
            &q_xs,
            &q_ys,
            q_dim,
            collect_inputs,
            hadamard_max_block,
        );
        merge_calib_proj(
            cal,
            &format!("layer_{l:02}_k_proj"),
            &k_xs,
            &k_ys,
            kv_dim,
            collect_inputs && (is_glob || cfg.is_in_loop(l)),
            hadamard_max_block,
        );
        merge_calib_proj(
            cal,
            &format!("layer_{l:02}_v_proj"),
            &v_xs,
            &v_ys,
            kv_dim,
            collect_inputs && (is_glob || cfg.is_in_loop(l)),
            hadamard_max_block,
        );
        merge_calib_proj(
            cal,
            &format!("layer_{l:02}_o_proj"),
            &o_xs,
            &o_ys,
            h,
            collect_inputs,
            hadamard_max_block,
        );
        for eid in 0..cfg.n_routed_experts {
            if !exp_up_xs[eid].is_empty() {
                merge_calib_proj(
                    cal,
                    &format!("layer_{l:02}_moe_e{eid:03}_gate_up"),
                    &exp_up_xs[eid],
                    &exp_up_ys[eid],
                    2 * mi,
                    collect_inputs,
                    hadamard_max_block,
                );
                merge_calib_proj(
                    cal,
                    &format!("layer_{l:02}_moe_e{eid:03}_down"),
                    &exp_dn_xs[eid],
                    &exp_dn_ys[eid],
                    h,
                    collect_inputs,
                    hadamard_max_block,
                );
            }
        }
    }

    Ok(())
}

/// Run the full unrolled `Inkling2Loop` FP32 forward pass over causal token chunks, returning
/// softcapped logits (retained when `total_tok <= 64`) and merged per-physical-layer calibration
/// data accumulated across ALL loop passes.
pub fn calibrate_inkling2_loop_fp32_chunks_rot<S: Inkling2LoopWeightSource>(
    src: &S,
    chunks: &[&[usize]],
    max_layers: Option<usize>,
    collect_inputs: bool,
    hadamard_max_block: usize,
) -> Result<(Vec<Vec<f32>>, LlamaCalibData)> {
    forward_inkling2_loop(
        src,
        chunks,
        max_layers,
        collect_inputs,
        hadamard_max_block,
        chunks.iter().map(|chunk| chunk.len()).sum::<usize>() <= 64,
        true,
    )
}

fn validate_chunks(cfg: &Inkling2LoopConfig, chunks: &[&[usize]]) -> Result<()> {
    if chunks.iter().all(|chunk| chunk.is_empty()) {
        return Err(EmitError::Other("empty Inkling2Loop token chunks".into()));
    }
    for (index, chunk) in chunks.iter().enumerate() {
        if chunk.len() > cfg.max_position_embeddings {
            return Err(EmitError::Other(format!(
                "Inkling2Loop chunk {index} has {} tokens, exceeding max_position_embeddings {}",
                chunk.len(),
                cfg.max_position_embeddings
            )));
        }
        if let Some(&tid) = chunk.iter().find(|&&tid| tid >= cfg.unpadded_vocab_size) {
            return Err(EmitError::Other(format!(
                "token id {tid} in Inkling2Loop chunk {index} exceeds unpadded_vocab_size {}",
                cfg.unpadded_vocab_size
            )));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn forward_inkling2_loop<S: Inkling2LoopWeightSource>(
    src: &S,
    chunks: &[&[usize]],
    max_layers: Option<usize>,
    collect_inputs: bool,
    hadamard_max_block: usize,
    retain_logits: bool,
    collect_scales: bool,
) -> Result<(Vec<Vec<f32>>, LlamaCalibData)> {
    let cfg = src.config();
    cfg.validate()?;
    validate_chunks(cfg, chunks)?;
    validate_hadamard_block(hadamard_max_block)?;
    if max_layers == Some(0) {
        return Err(EmitError::Other(
            "Inkling2Loop --max-layers must be positive".into(),
        ));
    }
    let n_layers = max_layers
        .unwrap_or(cfg.num_hidden_layers)
        .min(cfg.num_hidden_layers);
    validate_checkpoint_tensors(src)?;
    let h = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    let lo = cfg.core_start.min(n_layers);
    let hi = cfg.core_end.min(n_layers);

    let (_, embed) = src.read_embed_weight()?;
    let (_, embed_norm) = src.read_prefixed_f32("embed_norm.weight")?;
    let chunk_lens: Vec<usize> = chunks.iter().map(|c| c.len()).collect();
    let mut x_states: Vec<Vec<f32>> = embed_token_rows(
        &embed,
        cfg.vocab_size,
        h,
        chunks.iter().flat_map(|ch| ch.iter().copied()),
    )?
    .iter()
    .map(|row| rms_norm_f32(row, &embed_norm, eps))
    .collect();
    drop(embed);
    let total_tok = x_states.len();
    let mut block_states: Vec<Vec<Vec<f32>>> = vec![Vec::new(); total_tok];
    let mut calib = LlamaCalibData::default();

    if lo < hi {
        for l in 0..lo {
            run_fp32_layer_pass(
                src,
                l,
                &chunk_lens,
                &mut x_states,
                &mut block_states,
                None,
                0,
                collect_scales.then_some(&mut calib),
                collect_inputs,
                hadamard_max_block,
            )?;
        }
        let msg_q = src.read_msg_q()?;
        let core_len = hi - lo;
        let pre_x = x_states.clone();
        let pre_b = block_states.clone();
        let mut prev: Option<Vec<(Vec<f32>, Vec<f32>)>> = None;

        for _ in 0..cfg.num_passes {
            x_states = pre_x.clone();
            block_states = pre_b.clone();
            let msgs_opt: Option<CrossPassMsgs> = prev.as_ref().map(|pv| {
                pv.iter()
                    .map(|(pb, px)| compute_cross_pass_msgs_token(&msg_q, core_len, h, pb, px, eps))
                    .collect()
            });
            for (slot, l) in (lo..hi).enumerate() {
                run_fp32_layer_pass(
                    src,
                    l,
                    &chunk_lens,
                    &mut x_states,
                    &mut block_states,
                    msgs_opt.as_ref(),
                    slot,
                    collect_scales.then_some(&mut calib),
                    collect_inputs,
                    hadamard_max_block,
                )?;
            }
            prev = Some(
                (0..total_tok)
                    .map(|t| {
                        let mid_b = block_states[t]
                            .get(pre_b[t].len() + 1)
                            .or_else(|| block_states[t].last())
                            .cloned()
                            .unwrap_or_else(|| rms_no_gamma_f32(&pre_x[t], eps));
                        (mid_b, x_states[t].clone())
                    })
                    .collect(),
            );
        }
        for l in hi..n_layers {
            run_fp32_layer_pass(
                src,
                l,
                &chunk_lens,
                &mut x_states,
                &mut block_states,
                None,
                0,
                collect_scales.then_some(&mut calib),
                collect_inputs,
                hadamard_max_block,
            )?;
        }
    } else {
        for l in 0..n_layers {
            run_fp32_layer_pass(
                src,
                l,
                &chunk_lens,
                &mut x_states,
                &mut block_states,
                None,
                0,
                collect_scales.then_some(&mut calib),
                collect_inputs,
                hadamard_max_block,
            )?;
        }
    }

    let (_, final_q) = src.read_prefixed_f32("attn_res.output_query")?;
    let final_norm = src.read_final_norm_weight()?;
    let lm_xns: Vec<Vec<f32>> = (0..total_tok)
        .map(|t| {
            let ar = attn_res_f32(&final_q, 1, h, &block_states[t], &x_states[t], eps).remove(0);
            rms_norm_f32(&ar, &final_norm, eps)
        })
        .collect();

    let (_, lm_w_full) = src.read_unembed_weight()?;
    let vocab_out = cfg.unpadded_vocab_size;
    let lm_w = &lm_w_full[..vocab_out * h];

    let mut all_logits = if retain_logits {
        Vec::with_capacity(total_tok)
    } else {
        Vec::new()
    };
    let mut lm_gmax = 1e-6f32;
    for x in &lm_xns {
        let mut y = matvec_f32(x, lm_w, vocab_out, h);
        if collect_scales {
            // Measure the head's gain before rotating its GPTQ inputs.
            let x_peak = x.iter().fold(1e-7f32, |m, &v| m.max(v.abs()));
            let y_peak = y.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            lm_gmax = lm_gmax.max(y_peak / x_peak);
        }
        if retain_logits {
            for v in &mut y {
                *v = softcap_f32(*v, cfg.final_logit_softcapping);
            }
            all_logits.push(y);
        }
    }
    if collect_scales {
        calib
            .out_scales
            .insert("lm_head".into(), vec![(lm_gmax * 1.25 / 127.0).max(1e-7)]);
    }
    if collect_inputs {
        let lm_cal = if hadamard_max_block > 1 {
            fwht_vecs(&lm_xns, hadamard_max_block)
        } else {
            lm_xns
        };
        calib.calib_inputs.insert("lm_head".into(), lm_cal);
    }

    Ok((all_logits, calib))
}

const FLOAT_DTYPES: &[&str] = &["F32", "BF16", "F16"];

fn validate_checkpoint_tensors<S: Inkling2LoopWeightSource>(src: &S) -> Result<()> {
    let cfg = src.config();
    let h = cfg.hidden_size;
    let mi = cfg.intermediate_size;
    let q = cfg.q_dim();
    let kv = cfg.kv_dim();
    let heads = cfg.num_attention_heads;
    let taps = cfg.sconv_kernel_size;
    let rank = cfg.gate_rank;
    let experts = cfg.n_routed_experts;
    let mut used = BTreeSet::new();
    let checkpoint_key = |key: &str| {
        let name = src.prefixed_key(key);
        if key == "lm_head.weight" && !src.has_tensor(&name) && src.has_tensor(key) {
            key.to_string()
        } else {
            name
        }
    };
    let mut check = |key: &str, shape: &[usize], dtypes: &[&str]| {
        let name = checkpoint_key(key);
        src.validate_tensor(&name, shape, dtypes)?;
        used.insert(name);
        Ok::<_, EmitError>(())
    };
    let tensor_shape = |key: &str| src.tensor_shape(&src.prefixed_key(key));
    let single_query_shape = |key: &str| {
        if tensor_shape(key) == Some(&[1, h][..]) {
            vec![1, h]
        } else {
            vec![h]
        }
    };
    let conv_shape = |key: &str, channels| {
        if tensor_shape(key) == Some(&[channels, taps][..]) {
            vec![channels, taps]
        } else {
            vec![channels, 1, taps]
        }
    };
    let choose = |keys: &[&str]| -> String {
        keys.iter()
            .find(|key| src.has_tensor(&checkpoint_key(key)))
            .copied()
            .unwrap_or(keys[0])
            .to_string()
    };
    let embed = choose(&["embed.weight", "embed_tokens.weight"]);
    check(&embed, &[cfg.vocab_size, h], FLOAT_DTYPES)?;
    check(
        &choose(&["norm.weight", "final_norm.weight"]),
        &[h],
        FLOAT_DTYPES,
    )?;
    if !cfg.tie_word_embeddings {
        let head = choose(&["unembed.weight", "lm_head.weight"]);
        let name = checkpoint_key(&head);
        let rows = src.tensor_shape(&name).and_then(|s| s.first()).copied();
        let rows = if rows == Some(cfg.unpadded_vocab_size) {
            cfg.unpadded_vocab_size
        } else {
            cfg.vocab_size
        };
        check(&head, &[rows, h], FLOAT_DTYPES)?;
    }
    check("embed_norm.weight", &[h], FLOAT_DTYPES)?;
    check(
        "attn_res.output_query",
        &single_query_shape("attn_res.output_query"),
        FLOAT_DTYPES,
    )?;
    if cfg.core_len() > 0 {
        for key in [
            "middle_cycle_cross_pass_queries",
            "middle_cycle_cross_pass_kv_queries",
        ] {
            check(key, &[2 * cfg.core_len(), h], FLOAT_DTYPES)?;
        }
    }

    for l in 0..cfg.num_hidden_layers {
        if l > 0 {
            let key = format!("attn_res.attn_queries.{}", l - 1);
            let shape = if cfg.is_global(l) {
                vec![3, h]
            } else {
                single_query_shape(&key)
            };
            check(&key, &shape, FLOAT_DTYPES)?;
        }
        let key = format!("attn_res.mlp_queries.{l}");
        check(&key, &single_query_shape(&key), FLOAT_DTYPES)?;
        let mut layer =
            |key: &str, shape: &[usize], dtypes| check(&format!("layers.{l}.{key}"), shape, dtypes);
        if cfg.is_in_loop(l) {
            for name in CTRL_NAMES {
                for (leaf, shape) in [
                    ("down_weight", [rank, 2 * h]),
                    ("forget_weight", [h, rank]),
                    ("gain_weight", [h, rank]),
                ] {
                    layer(&format!("controllers.{name}.{leaf}"), &shape, FLOAT_DTYPES)?;
                }
            }
        }
        if cfg.is_global(l) {
            for ch in ["q", "k", "v"] {
                layer(&format!("{ch}_input_norm.weight"), &[h], FLOAT_DTYPES)?;
            }
            for ch in ["k", "v"] {
                layer(
                    &format!("attn.{ch}_sconv.static_w"),
                    &[taps, kv],
                    FLOAT_DTYPES,
                )?;
                layer(
                    &format!("attn.{ch}_sconv.weight_proj"),
                    &[cfg.num_key_value_heads * taps, h],
                    FLOAT_DTYPES,
                )?;
            }
        } else {
            layer("attn_norm.weight", &[h], FLOAT_DTYPES)?;
            for ch in ["k", "v"] {
                let key = format!("attn.{ch}_sconv.weight");
                layer(
                    &key,
                    &conv_shape(&format!("layers.{l}.{key}"), kv),
                    FLOAT_DTYPES,
                )?;
            }
        }
        for key in ["attn_sconv.weight", "mlp_sconv.weight"] {
            layer(
                key,
                &conv_shape(&format!("layers.{l}.{key}"), h),
                FLOAT_DTYPES,
            )?;
        }
        for (key, shape) in [
            ("attn.wq_du.weight", &[q, h][..]),
            ("attn.wk_dv.weight", &[kv, h]),
            ("attn.wv_dv.weight", &[kv, h]),
            ("attn.wo_ud.weight", &[h, q]),
            ("attn.q_l2_clip.scale", &[heads, cfg.head_dim]),
            ("attn.rel_l2_clip.scale", &[heads, cfg.d_rel]),
            ("attn.wr_du.weight", &[heads * cfg.d_rel, h]),
            ("attn.rel_logits_proj.proj", &[cfg.d_rel, cfg.rel_extent]),
            ("attn.attn_sink_proj.weight", &[heads, h]),
            ("attn.gate_attn.weight", &[q, h]),
            ("mlp_norm.weight", &[h]),
            ("mlp.gate.weight", &[experts, h]),
        ] {
            layer(key, shape, FLOAT_DTYPES)?;
        }
        if cfg.use_gate_bias {
            layer("mlp.gate.bias", &[experts], FLOAT_DTYPES)?;
        }
        let stacked = [
            [("w13_weight", 2 * mi, h), ("w2_weight", h, mi)],
            [("gate_up_proj", 2 * mi, h), ("down_proj", h, mi)],
        ];
        if let Some(pair) = stacked.into_iter().find(|pair| {
            pair.iter().any(|(leaf, _, _)| {
                src.has_tensor(&src.prefixed_key(&format!("layers.{l}.mlp.experts.{leaf}")))
            })
        }) {
            for (leaf, rows, cols) in pair {
                let key = format!("mlp.experts.{leaf}");
                let full = src.prefixed_key(&format!("layers.{l}.{key}"));
                match src.tensor_dtype(&full) {
                    Some("U8") if cols.is_multiple_of(16) => {
                        layer(&key, &[experts, rows, cols / 2], &["U8"])?;
                        layer(
                            &format!("{key}_scale"),
                            &[experts, rows, cols / 16],
                            &["F8_E4M3"],
                        )?;
                        layer(&format!("{key}_amax"), &[experts], FLOAT_DTYPES)?;
                        layer(
                            &format!("{key}_outer_scale_denominator"),
                            &[1],
                            FLOAT_DTYPES,
                        )?;
                    }
                    Some("F8_E4M3") if cols.is_multiple_of(32) => {
                        layer(&key, &[experts, rows, cols], &["F8_E4M3"])?;
                        layer(
                            &format!("{key}_scale"),
                            &[experts, rows, cols / 32],
                            &["U8", "F8_E8M0"],
                        )?;
                    }
                    Some("U8" | "F8_E4M3") => {
                        return Err(EmitError::Other(format!(
                            "{full}: invalid input width {cols} for packed experts"
                        )));
                    }
                    _ => layer(&key, &[experts, rows, cols], FLOAT_DTYPES)?,
                }
            }
        } else {
            for e in 0..experts {
                for (leaf, shape) in [
                    ("gate_proj", [mi, h]),
                    ("up_proj", [mi, h]),
                    ("down_proj", [h, mi]),
                ] {
                    layer(
                        &format!("mlp.experts.{e}.{leaf}.weight"),
                        &shape,
                        FLOAT_DTYPES,
                    )?;
                }
            }
        }
    }

    let mut names = src.tensor_names();
    names.sort_unstable();
    for name in names {
        // The text compiler does not consume the vision encoder or MTP model.
        let non_text = [
            "visual.",
            "vision.",
            "vision_tower.",
            "vision_adapter.",
            "mtp.",
            "mtp_model.",
        ]
        .iter()
        .any(|prefix| {
            name.strip_prefix("model.")
                .unwrap_or(name)
                .starts_with(prefix)
        });
        if !non_text && !used.contains(name) {
            return Err(EmitError::Other(format!(
                "unexpected Inkling2Loop tensor '{name}'"
            )));
        }
    }
    Ok(())
}

/// Compile an Inkling-2 Loop checkpoint with calibrated weights or a complete ready-code directory.
pub fn compile_inkling2_loop_to_n40pack_calibrated<S: Inkling2LoopWeightSource>(
    src: &S,
    opts: &CompileLlmOptions,
    calib: Option<&LlamaCalibData>,
    ready_dir: Option<&Path>,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    validate_inkling2_loop_plan(src, opts)?.compile(calib, ready_dir)
}

fn compile_inkling2_loop_pack<S: Inkling2LoopWeightSource>(
    plan: Inkling2LoopCompilePlan<'_, S>,
    calib: Option<&LlamaCalibData>,
    ready_dir: Option<&Path>,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    let Inkling2LoopCompilePlan {
        src,
        opts,
        n_layers,
        core_mode,
        projections,
    } = plan;
    let cfg = src.config();
    let ready = ready_dir
        .map(|dir| validate_ready_codes(dir, cfg, opts, n_layers, &projections))
        .transpose()?;
    if ready.is_some() && calib.is_some() {
        return Err(EmitError::Other(
            "Inkling2Loop ready codes supply their own calibration scales".into(),
        ));
    }
    let calib = ready.as_ref().map(|(scales, _)| scales).or(calib);
    let pack_uses_a16 = cfg.emits_any_a16(opts);
    check_a16_calib_entry(pack_uses_a16, opts.allow_uncalibrated_a16, calib)?;
    if ready.is_none() {
        validate_inkling_calibration(cfg, opts, n_layers, &projections, calib)?;
    }
    let h = cfg.hidden_size;
    let mi = cfg.intermediate_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let n_heads = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let d_rel = cfg.d_rel;
    let rel_ext = cfg.rel_extent;
    let taps = cfg.sconv_kernel_size;
    let rank = cfg.gate_rank;
    let mut builder = N40PackBuilder::new(&cfg.model_name)
        .with_chunk_bytes(opts.chunk_bytes)
        .map_err(|e| EmitError::Other(e.to_string()))?
        .with_compression(opts.compression);

    let mut acc = CompileAcc::default();

    // 1. Q8 host embeddings + embed_norm + attn_res output_query + cross-pass msg_q.
    let (_, embed_f32) = src.read_embed_weight()?;
    let (emb_q8, emb_scales) = quantize_rows_q8(&embed_f32, cfg.vocab_size, h);
    drop(embed_f32);
    builder
        .add_host_tensor(
            "embed_tokens",
            HostTensorDtype::Q8,
            vec![cfg.vocab_size as u64, h as u64],
            &emb_q8,
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    builder
        .add_host_tensor(
            "embed_tokens_scales",
            HostTensorDtype::Fp32,
            vec![cfg.vocab_size as u64],
            &f32_slice_to_le_bytes(&emb_scales),
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    let (_, embed_norm) = src.read_prefixed_f32("embed_norm.weight")?;
    builder
        .add_host_tensor(
            "embed_norm",
            HostTensorDtype::Fp32,
            vec![h as u64],
            &f32_slice_to_le_bytes(&embed_norm),
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    let (_, final_q) = src.read_prefixed_f32("attn_res.output_query")?;
    builder
        .add_host_tensor(
            "attn_res_output_query",
            HostTensorDtype::Fp32,
            vec![h as u64],
            &f32_slice_to_le_bytes(&final_q),
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    acc.host_tensors_emitted += 4;

    let core_len = cfg.core_len();
    if core_len > 0 {
        let msg_q = src.read_msg_q()?;
        builder
            .add_host_tensor(
                "middle_cycle_msg_q",
                HostTensorDtype::Fp32,
                vec![core_len as u64, 4, h as u64],
                &f32_slice_to_le_bytes(&msg_q),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        acc.host_tensors_emitted += 1;
    }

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
        acc.host_tensors_emitted += 1;
    }

    let method_tag = match opts.weight_method {
        WeightQuantMethod::MinMax => QuantMethodTag::MinMax,
        WeightQuantMethod::MseClip => QuantMethodTag::Mse,
        WeightQuantMethod::SmoothQuant { .. } => QuantMethodTag::SmoothQuant,
        WeightQuantMethod::Gptq { .. } => QuantMethodTag::Gptq,
    };

    let compile_static_proj = |builder: &mut N40PackBuilder,
                               acc: &mut CompileAcc,
                               projection: &StaticProjection,
                               read_weights: &dyn Fn() -> Result<Vec<f32>>|
     -> Result<()> {
        let StaticProjection {
            name: proj_name,
            role,
            calib_key,
            oc,
            ic,
            bits,
            shards,
            ..
        } = projection;
        let (oc, ic, bits) = (*oc, *ic, *bits);
        acc.observed_bits.insert(bits);
        let (in_act_bits, out_act_bits) = opts.effective_act_bits_for(role);
        if in_act_bits == 16 || out_act_bits == 16 {
            builder.require_a16_activations();
        }
        if bits == 6 {
            builder.require_w6_planes();
        }

        let fused_out = if *role == "qkv_proj" && ready_dir.is_none() {
            calib.and_then(|c| {
                let mut all = Vec::with_capacity(oc);
                for role in ["q_proj", "k_proj", "v_proj"] {
                    all.extend_from_slice(
                        c.out_scales
                            .get(&format!("layer_{:02}_{role}", projection.layer?))?,
                    );
                }
                Some(all)
            })
        } else {
            None
        };
        let per_ch_out = fused_out.as_deref().or_else(|| {
            calib
                .and_then(|c| c.out_scales.get(proj_name))
                .filter(|v| v.len() == oc)
                .map(Vec::as_slice)
        });
        let fallback_override = calib
            .and_then(|c| c.out_scales.get(proj_name))
            .and_then(|v| v.first().copied());
        let solved = if ready_dir.is_none() {
            let mut weights = read_weights()?;
            check_shape(proj_name, &[weights.len()], &[oc * ic])?;
            if opts.hadamard_max_block > 1 {
                weights
                    .par_chunks_mut(ic)
                    .for_each(|row| fwht_blocks_inplace(row, opts.hadamard_max_block));
            }
            let rms = matrix_row_rms(&weights, oc, ic);
            Some((
                quantize_matrix_strict(&weights, oc, ic, bits, calib_key, opts, calib)?,
                rms,
            ))
        } else {
            None
        };
        let w_row_rms = solved.as_ref().map_or(0.0, |(_, rms)| *rms);
        let in_scale = projection_input_scale(bits, in_act_bits);
        let scaled_per_ch: Option<Vec<f32>> = if out_act_bits == 16 {
            per_ch_out.map(|v| {
                v.iter()
                    .map(|&s| o16_out_step(s, opts.o16_out_headroom))
                    .collect()
            })
        } else {
            None
        };
        let eff_per_ch = scaled_per_ch.as_deref().or(per_ch_out);
        let fallback_out_scale = if out_act_bits == 16 {
            fallback_override
                .map(|s| o16_out_step(s, opts.o16_out_headroom))
                .or_else(|| eff_per_ch.and_then(|v| v.first().copied()))
                .unwrap_or_else(|| o16_fallback_step(w_row_rms, opts.o16_out_headroom))
        } else {
            fallback_override
                .or_else(|| per_ch_out.and_then(|v| v.first().copied()))
                .unwrap_or_else(|| (w_row_rms * 3.0 / 127.0).max(1e-6))
        };

        let proj_knobs = opts
            .knobs
            .with_act_bits(in_act_bits, out_act_bits)
            .with_o16_headroom_log2(opts.o16_out_headroom.log2());
        for (si, &(oc_start, oc_len)) in shards.iter().enumerate() {
            let shard_name = projection.shard_name(si);
            let ready_weights;
            let (w_q_slice, w_s_slice) = if let Some(dir) = ready_dir {
                ready_weights = load_qwen4_ready_static(dir, &shard_name, oc_len, ic, bits)?
                    .ok_or_else(|| {
                        EmitError::Other(format!("missing ready static projection '{shard_name}'"))
                    })?
                    .0;
                (
                    ready_weights.qdata.as_slice(),
                    ready_weights.scales.as_slice(),
                )
            } else {
                let (qw, _) = solved.as_ref().ok_or_else(|| {
                    EmitError::Other(format!("missing quantized projection '{proj_name}'"))
                })?;
                (
                    &qw.qdata[oc_start * ic..(oc_start + oc_len) * ic],
                    &qw.scales[oc_start..oc_start + oc_len],
                )
            };
            let out_s_slice = eff_per_ch.map(|v| &v[oc_start..oc_start + oc_len]);
            let scalar_out = out_s_slice
                .and_then(|v| v.first().copied())
                .unwrap_or(fallback_out_scale);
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
                n40_version: opts.n40_version,
                core_mode,
                knobs: proj_knobs,
            };
            let n40 = compile_npu40_gemm(&spec)?;
            let rep = validate_container(&n40);
            if !rep.is_ok() {
                return Err(EmitError::Other(format!(
                    "subgraph '{shard_name}' failed validation: {:?}",
                    rep.errors().collect::<Vec<_>>()
                )));
            }
            let entry_name = format!("{shard_name}.n40");
            acc.total_npu_weight_bytes += ((oc_len * ic) as u64 * u64::from(bits)) / 8;
            builder
                .add_n40_subgraph(&entry_name, &n40.to_bytes())
                .map_err(|e| EmitError::Other(e.to_string()))?;
            acc.subgraphs_emitted += 1;
            acc.components.push(ArchComponentRef {
                name: entry_name,
                role: (*role).to_string(),
                input_shape: vec![1, ic as i64],
                output_shape: vec![1, oc_len as i64],
            });
        }
        acc.quant_layers.push(LayerQuantMeta {
            name: proj_name.clone(),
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
        Ok(())
    };

    // 2. Compile each physical layer ONCE (`0..n_layers`).
    for l in 0..n_layers {
        let is_glob = cfg.is_global(l);

        // Block Attention Residuals queries.
        if l > 0 {
            let (_, aq) = src.read_prefixed_f32(&format!("attn_res.attn_queries.{}", l - 1))?;
            let shape = if is_glob {
                vec![3, h as u64]
            } else {
                vec![h as u64]
            };
            builder
                .add_host_tensor(
                    format!("layer_{l:02}_attn_res_attn_q"),
                    HostTensorDtype::Fp32,
                    shape,
                    &f32_slice_to_le_bytes(&aq),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            acc.host_tensors_emitted += 1;
        }
        let (_, mq) = src.read_prefixed_f32(&format!("attn_res.mlp_queries.{l}"))?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_attn_res_mlp_q"),
                HostTensorDtype::Fp32,
                vec![h as u64],
                &f32_slice_to_le_bytes(&mq),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        acc.host_tensors_emitted += 1;

        // Cross-pass loop controllers (compact FP16 host tensors on looped layers).
        if cfg.is_in_loop(l) {
            let ctrls = src.read_controllers(l)?;
            for (idx, cname) in CTRL_NAMES.iter().enumerate() {
                let (down, forget, gain) = &ctrls[idx];
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_ctrl_{cname}_down"),
                        HostTensorDtype::Fp16,
                        vec![rank as u64, (2 * h) as u64],
                        &f32_slice_to_f16_le_bytes(down),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_ctrl_{cname}_forget"),
                        HostTensorDtype::Fp16,
                        vec![h as u64, rank as u64],
                        &f32_slice_to_f16_le_bytes(forget),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_ctrl_{cname}_gain"),
                        HostTensorDtype::Fp16,
                        vec![h as u64, rank as u64],
                        &f32_slice_to_f16_le_bytes(gain),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                acc.host_tensors_emitted += 3;
            }
        }

        // Pre-attention RMSNorm(s).
        if is_glob {
            for ch in ["q", "k", "v"] {
                let (_, nw) =
                    src.read_prefixed_f32(&format!("layers.{l}.{ch}_input_norm.weight"))?;
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_{ch}_input_norm"),
                        HostTensorDtype::Fp32,
                        vec![h as u64],
                        &f32_slice_to_le_bytes(&nw),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                acc.host_tensors_emitted += 1;
            }
        } else {
            let (_, nw) = src.read_prefixed_f32(&format!("layers.{l}.attn_norm.weight"))?;
            builder
                .add_host_tensor(
                    format!("layer_{l:02}_attn_norm"),
                    HostTensorDtype::Fp32,
                    vec![h as u64],
                    &f32_slice_to_le_bytes(&nw),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            acc.host_tensors_emitted += 1;
        }

        for projection in projections
            .iter()
            .filter(|p| p.layer == Some(l) && p.role != "o_proj")
        {
            compile_static_proj(&mut builder, &mut acc, projection, &|| {
                let leaves = match projection.role {
                    "qkv_proj" => &["wq_du", "wk_dv", "wv_dv"][..],
                    "q_proj" => &["wq_du"],
                    "k_proj" => &["wk_dv"],
                    "v_proj" => &["wv_dv"],
                    _ => {
                        return Err(EmitError::Other(format!(
                            "unsupported projection '{}'",
                            projection.role
                        )));
                    }
                };
                let mut weights = Vec::with_capacity(projection.oc * h);
                for leaf in leaves {
                    let (_, values) =
                        src.read_prefixed_f32(&format!("layers.{l}.attn.{leaf}.weight"))?;
                    weights.extend(values);
                }
                Ok(weights)
            })?;
        }

        // Compact host attention auxiliaries (zero extra NPU DRAM).
        let (_, q_clip) = src.read_prefixed_f32(&format!("layers.{l}.attn.q_l2_clip.scale"))?;
        let (_, rel_clip) = src.read_prefixed_f32(&format!("layers.{l}.attn.rel_l2_clip.scale"))?;
        let (_, wr) = src.read_prefixed_f32(&format!("layers.{l}.attn.wr_du.weight"))?;
        let (_, rel_proj) =
            src.read_prefixed_f32(&format!("layers.{l}.attn.rel_logits_proj.proj"))?;
        let (_, sink_w) =
            src.read_prefixed_f32(&format!("layers.{l}.attn.attn_sink_proj.weight"))?;
        let (_, gate_w) = src.read_prefixed_f32(&format!("layers.{l}.attn.gate_attn.weight"))?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_q_l2_clip_scale"),
                HostTensorDtype::Fp32,
                vec![n_heads as u64, cfg.head_dim as u64],
                &f32_slice_to_le_bytes(&q_clip),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_rel_l2_clip_scale"),
                HostTensorDtype::Fp32,
                vec![n_heads as u64, d_rel as u64],
                &f32_slice_to_le_bytes(&rel_clip),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_wr_du"),
                HostTensorDtype::Fp16,
                vec![(n_heads * d_rel) as u64, h as u64],
                &f32_slice_to_f16_le_bytes(&wr),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_rel_logits_proj"),
                HostTensorDtype::Fp32,
                vec![d_rel as u64, rel_ext as u64],
                &f32_slice_to_le_bytes(&rel_proj),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_attn_sink_proj"),
                HostTensorDtype::Fp32,
                vec![n_heads as u64, h as u64],
                &f32_slice_to_le_bytes(&sink_w),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_gate_attn"),
                HostTensorDtype::Fp16,
                vec![q_dim as u64, h as u64],
                &f32_slice_to_f16_le_bytes(&gate_w),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        acc.host_tensors_emitted += 6;

        if is_glob {
            for ch in ["k", "v"] {
                let (_, sw) =
                    src.read_prefixed_f32(&format!("layers.{l}.attn.{ch}_sconv.static_w"))?;
                let (_, wp) =
                    src.read_prefixed_f32(&format!("layers.{l}.attn.{ch}_sconv.weight_proj"))?;
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_{ch}_sconv_static"),
                        HostTensorDtype::Fp32,
                        vec![taps as u64, kv_dim as u64],
                        &f32_slice_to_le_bytes(&sw),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_{ch}_sconv_proj"),
                        HostTensorDtype::Fp32,
                        vec![(n_kv * taps) as u64, h as u64],
                        &f32_slice_to_le_bytes(&wp),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                acc.host_tensors_emitted += 2;
            }
        } else {
            for ch in ["k", "v"] {
                let (_, w) =
                    src.read_prefixed_f32(&format!("layers.{l}.attn.{ch}_sconv.weight"))?;
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_{ch}_sconv"),
                        HostTensorDtype::Fp32,
                        vec![kv_dim as u64, taps as u64],
                        &f32_slice_to_le_bytes(&w),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                acc.host_tensors_emitted += 1;
            }
        }

        let output = projections
            .iter()
            .find(|p| p.layer == Some(l) && p.role == "o_proj")
            .ok_or_else(|| EmitError::Other(format!("missing layer {l} o_proj in compile plan")))?;
        compile_static_proj(&mut builder, &mut acc, output, &|| {
            src.read_prefixed_f32(&format!("layers.{l}.attn.wo_ud.weight"))
                .map(|(_, weights)| weights)
        })?;

        let (_, ac_w) = src.read_prefixed_f32(&format!("layers.{l}.attn_sconv.weight"))?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_attn_sconv"),
                HostTensorDtype::Fp32,
                vec![h as u64, taps as u64],
                &f32_slice_to_le_bytes(&ac_w),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        let (_, mlp_norm) = src.read_prefixed_f32(&format!("layers.{l}.mlp_norm.weight"))?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_mlp_norm"),
                HostTensorDtype::Fp32,
                vec![h as u64],
                &f32_slice_to_le_bytes(&mlp_norm),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        let (_, mc_w) = src.read_prefixed_f32(&format!("layers.{l}.mlp_sconv.weight"))?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_mlp_sconv"),
                HostTensorDtype::Fp32,
                vec![h as u64, taps as u64],
                &f32_slice_to_le_bytes(&mc_w),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        acc.host_tensors_emitted += 3;

        // MoE router + 4-bank DDR dynamic expert slabs (compiled once per physical layer!).
        let (router_w, router_bias) = src.read_router_weights(l)?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_moe_router_w"),
                HostTensorDtype::Fp32,
                vec![cfg.n_routed_experts as u64, h as u64],
                &f32_slice_to_le_bytes(&router_w),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        acc.host_tensors_emitted += 1;
        if let Some(bias) = &router_bias {
            builder
                .add_host_tensor(
                    format!("layer_{l:02}_moe_router_bias"),
                    HostTensorDtype::Fp32,
                    vec![cfg.n_routed_experts as u64],
                    &f32_slice_to_le_bytes(bias),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            acc.host_tensors_emitted += 1;
        }

        let up_bits = opts.effective_bits_for(Some(l), "moe_gate_up_proj");
        let dn_bits = opts.effective_bits_for(Some(l), "moe_down_proj");
        let widths = ready.as_ref().and_then(|(_, bits)| bits.get(&l));
        let expert_count = cfg.n_routed_experts;
        let default_up = vec![up_bits; expert_count];
        let default_down = vec![dn_bits; expert_count];
        let (gate_up_widths, down_widths) = widths
            .map_or((&default_up, &default_down), |(gate_up, down)| {
                (gate_up, down)
            });
        let (up_bank, _) = compile_moe_expert_bank(
            &mut builder,
            &mut acc,
            l,
            "gate_up",
            "moe_gate_up_proj",
            h,
            2 * mi,
            gate_up_widths,
            opts,
            calib,
            ready_dir,
            core_mode,
            |eid| {
                let (mut gate, up, _) = src.read_expert_weights(l, eid)?;
                gate.extend(up);
                Ok(gate)
            },
        )?;
        let (down_bank, _) = compile_moe_expert_bank(
            &mut builder,
            &mut acc,
            l,
            "down",
            "moe_down_proj",
            mi,
            h,
            down_widths,
            opts,
            calib,
            ready_dir,
            core_mode,
            |eid| src.read_expert_weights(l, eid).map(|(_, _, down)| down),
        )?;
        let (up_in_b, _) = opts.effective_act_bits_for("moe_gate_up_proj");
        let (dn_in_b, _) = opts.effective_act_bits_for("moe_down_proj");

        let moe_meta = MoeLayerMeta {
            version: 1,
            num_experts: cfg.n_routed_experts,
            top_k: cfg.num_experts_per_tok,
            moe_intermediate_size: mi,
            shared_intermediate_size: 0,
            routed_scaling_factor: cfg.route_scale,
            norm_topk_prob: true,
            scoring: "sigmoid_with_bias_top_k".to_string(),
            activation: serde_json::json!({
                "kind": "swiglu_softcap",
                "gate_softcap": cfg.mlp_gate_softcap,
                "up_softcap": cfg.mlp_up_softcap,
            }),
            up_bank,
            down_bank,
        };
        let meta_bytes = serde_json::to_vec_pretty(&moe_meta)
            .map_err(|e| EmitError::Other(format!("serializing MoE meta: {e}")))?;
        builder
            .add_config(format!("layer_{l:02}_moe_meta.json"), &meta_bytes)
            .map_err(|e| EmitError::Other(e.to_string()))?;

        acc.quant_layers.push(LayerQuantMeta {
            name: format!("layer_{l:02}_moe_gate_up_proj"),
            weight_bits: up_bits,
            act_bits: up_in_b,
            group_size: 0,
            method: method_tag,
            scales: Vec::new(),
            zero_points: Vec::new(),
            smooth_scales: Vec::new(),
            outlier_channels: Vec::new(),
            w6_planes: (up_bits == 6).then_some(W6PlanesMeta {
                k: h as u32,
                factor: NPU40_W6_PLANE_FACTOR as u32,
                a16_code_max: NPU40_W6_A16_CODE_MAX as u32,
            }),
        });
        acc.quant_layers.push(LayerQuantMeta {
            name: format!("layer_{l:02}_moe_down_proj"),
            weight_bits: dn_bits,
            act_bits: dn_in_b,
            group_size: 0,
            method: method_tag,
            scales: Vec::new(),
            zero_points: Vec::new(),
            smooth_scales: Vec::new(),
            outlier_channels: Vec::new(),
            w6_planes: (dn_bits == 6).then_some(W6PlanesMeta {
                k: mi as u32,
                factor: NPU40_W6_PLANE_FACTOR as u32,
                a16_code_max: NPU40_W6_A16_CODE_MAX as u32,
            }),
        });
    }

    // 3. Final norm + unpadded lm_head.
    let final_norm = src.read_final_norm_weight()?;
    builder
        .add_host_tensor(
            "final_norm",
            HostTensorDtype::Fp32,
            vec![h as u64],
            &f32_slice_to_le_bytes(&final_norm),
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    acc.host_tensors_emitted += 1;

    let vocab_out = cfg.unpadded_vocab_size;
    let head = projections
        .last()
        .ok_or_else(|| EmitError::Other("missing lm_head in compile plan".into()))?;
    compile_static_proj(&mut builder, &mut acc, head, &|| {
        let (_, mut weights) = src.read_unembed_weight()?;
        weights.truncate(vocab_out * h);
        Ok(weights)
    })?;

    if let Some(tok) = src.read_optional_file("tokenizer.json")? {
        builder
            .add_tokenizer("tokenizer.json", &tok)
            .map_err(|e| EmitError::Other(e.to_string()))?;
    }
    if let Some(cfg_raw) = src.read_optional_file("config.json")? {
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

    let mut arch = XyloArch::new(ArchFamily::Inkling2Loop);
    arch.model_name = Some(cfg.model_name.clone());
    arch.hidden_size = Some(h as u32);
    arch.intermediate_size = Some(mi as u32);
    arch.vocab_size = Some(vocab_out as u32);
    arch.num_hidden_layers = Some(n_layers as u32);
    arch.num_attention_heads = Some(n_heads as u32);
    arch.num_key_value_heads = Some(n_kv as u32);
    arch.head_dim = Some(cfg.head_dim as u32);
    arch.max_position_embeddings = Some(cfg.max_position_embeddings as u32);
    arch.rms_norm_eps = Some(f64::from(cfg.rms_norm_eps));
    arch.bos_token_id = cfg.bos_token_id;
    arch.eos_token_ids = cfg.eos_token_ids.clone();
    arch.tie_word_embeddings = cfg.tie_word_embeddings;
    arch.num_experts = Some(cfg.n_routed_experts as u32);
    arch.num_experts_per_tok = Some(cfg.num_experts_per_tok as u32);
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
            default_act_bits: if pack_uses_a16 { 16 } else { 8 },
            default_group_size: 0,
            layers: acc.quant_layers,
            gptq_prior: None,
            imatrix: None,
            bits_map: opts.bits_map_meta.clone(),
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
        host_tensors_emitted: acc.host_tensors_emitted,
        total_npu_weight_bytes: acc.total_npu_weight_bytes,
        n40pack_bytes: pack_bytes.len(),
        bits: opts.bits,
        lm_head_bits: opts.lm_head_bits,
    };
    let reader = N40PackReader::parse(&pack_bytes).map_err(|e| EmitError::Other(e.to_string()))?;
    N40PackValidator::verify_all(&reader).map_err(|e| EmitError::Other(e.to_string()))?;
    Ok((pack_bytes, summary))
}

fn has_projection(reader: &N40PackReader<'_>, base: &str) -> bool {
    reader.manifest.find_entry(&format!("{base}.n40")).is_some()
        || reader
            .manifest
            .find_entry(&format!("{base}_s0.n40"))
            .is_some()
}

fn load_pack_proj_shards(
    reader: &N40PackReader<'_>,
    base: &str,
    k: usize,
    n: usize,
) -> Result<Vec<SimShard>> {
    let mut names = Vec::new();
    let single = format!("{base}.n40");
    if reader.manifest.find_entry(&single).is_some() {
        names.push(single);
    } else {
        for si in 0..64 {
            let name = format!("{base}_s{si}.n40");
            if reader.manifest.find_entry(&name).is_none() {
                break;
            }
            names.push(name);
        }
    }
    let shard_prefix = format!("{base}_s");
    if let Some(entry) = reader.manifest.entries.iter().find(|entry| {
        entry.name.starts_with(&shard_prefix)
            && entry.name.ends_with(".n40")
            && !names.contains(&entry.name)
    }) {
        return Err(EmitError::Other(format!(
            "unexpected projection shard '{}'",
            entry.name
        )));
    }
    if names.is_empty() {
        return Err(EmitError::Other(format!("projection '{base}' missing")));
    }
    let mut width = 0usize;
    let mut shards = Vec::with_capacity(names.len());
    for name in names {
        let (n40, oc, _) = read_projection(reader, &name, k)?;
        width = width.checked_add(oc).ok_or_else(|| {
            EmitError::Other(format!("projection '{base}' output width overflows"))
        })?;
        shards.push(match CachedNpu40Linear::from_n40(&n40) {
            Ok(linear) => SimShard::Fast(linear),
            Err(_) => SimShard::Fallback(n40),
        });
    }
    check_shape(base, &[width], &[n])?;
    Ok(shards)
}

#[allow(clippy::too_many_arguments)]
fn run_sim_layer_pass(
    reader: &N40PackReader<'_>,
    cfg: &Inkling2LoopConfig,
    l: usize,
    chunk_lens: &[usize],
    x_states: &mut [Vec<f32>],
    block_states: &mut [Vec<Vec<f32>>],
    pass_msgs: Option<&CrossPassMsgs>,
    msg_slot: usize,
    hadamard_blk: usize,
) -> Result<()> {
    let h = cfg.hidden_size;
    let mi = cfg.intermediate_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let n_heads = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let head_dim = cfg.head_dim;
    let d_rel = cfg.d_rel;
    let rel_ext = cfg.rel_extent;
    let taps = cfg.sconv_kernel_size;
    let eps = cfg.rms_norm_eps;
    let is_glob = cfg.is_global(l);
    let total_tok = x_states.len();

    let read =
        |name: &str, shape: &[usize]| pack_floats(reader, &format!("layer_{l:02}_{name}"), shape);
    let attn_q = if l > 0 {
        let shape: &[usize] = if is_glob { &[3, h] } else { &[h] };
        Some(read("attn_res_attn_q", shape)?)
    } else {
        None
    };
    let mlp_q = read("attn_res_mlp_q", &[h])?;
    let ctrls: Option<[CtrlTriplet; 4]> = if pass_msgs.is_some() {
        let mut arr: [CtrlTriplet; 4] = Default::default();
        for (idx, cname) in CTRL_NAMES.iter().enumerate() {
            arr[idx] = (
                pack_floats(
                    reader,
                    &format!("layer_{l:02}_ctrl_{cname}_down"),
                    &[cfg.gate_rank, 2 * h],
                )?,
                pack_floats(
                    reader,
                    &format!("layer_{l:02}_ctrl_{cname}_forget"),
                    &[h, cfg.gate_rank],
                )?,
                pack_floats(
                    reader,
                    &format!("layer_{l:02}_ctrl_{cname}_gain"),
                    &[h, cfg.gate_rank],
                )?,
            );
        }
        Some(arr)
    } else {
        None
    };

    let (attn_norm, qkv_norms) = if is_glob {
        (
            None,
            Some([
                read("q_input_norm", &[h])?,
                read("k_input_norm", &[h])?,
                read("v_input_norm", &[h])?,
            ]),
        )
    } else {
        (Some(read("attn_norm", &[h])?), None)
    };

    // Build pre-attention normalized inputs across all tokens.
    let mut hq_raw = Vec::with_capacity(total_tok);
    let mut hk_raw = Vec::with_capacity(total_tok);
    let mut hv_raw = Vec::with_capacity(total_tok);
    for t in 0..total_tok {
        let x = &x_states[t];
        let blocks = &block_states[t];
        let mut ins: [Vec<f32>; 3] = match &attn_q {
            None => [x.clone(), x.clone(), x.clone()],
            Some(aq) => {
                if is_glob {
                    let mut r = attn_res_f32(aq, 3, h, blocks, x, eps);
                    let v_in = r.remove(2);
                    let k_in = r.remove(1);
                    let q_in = r.remove(0);
                    [q_in, k_in, v_in]
                } else {
                    let r0 = attn_res_f32(aq, 1, h, blocks, x, eps).remove(0);
                    [r0.clone(), r0.clone(), r0]
                }
            }
        };
        if let (Some(all_msgs), Some(c)) = (pass_msgs, &ctrls) {
            let m = &all_msgs[t][msg_slot];
            for (slot, (msg, ctrl)) in ins.iter_mut().zip(m.iter().zip(c.iter())) {
                *slot = loop_gate_f32(slot, msg, &ctrl.0, &ctrl.1, &ctrl.2, cfg.gate_rank, eps);
            }
        }
        let (hq, hk, hv) = if let Some(norms) = &qkv_norms {
            (
                rms_norm_f32(&ins[0], &norms[0], eps),
                rms_norm_f32(&ins[1], &norms[1], eps),
                rms_norm_f32(&ins[2], &norms[2], eps),
            )
        } else {
            let an = attn_norm.as_deref().unwrap_or(&[]);
            (
                rms_norm_f32(&ins[0], an, eps),
                rms_norm_f32(&ins[1], an, eps),
                rms_norm_f32(&ins[2], an, eps),
            )
        };
        hq_raw.push(hq);
        hk_raw.push(hk);
        hv_raw.push(hv);
    }

    let hq_rot = if hadamard_blk > 1 {
        fwht_vecs(&hq_raw, hadamard_blk)
    } else {
        hq_raw.clone()
    };
    let hk_rot = if hadamard_blk > 1 {
        fwht_vecs(&hk_raw, hadamard_blk)
    } else {
        hk_raw.clone()
    };
    let hv_rot = if hadamard_blk > 1 {
        fwht_vecs(&hv_raw, hadamard_blk)
    } else {
        hv_raw.clone()
    };

    let fused = format!("layer_{l:02}_qkv_proj");
    let (qs, ks, vs) = if has_projection(reader, &fused) {
        if !cfg.can_fuse_qkv(l, true)
            || ["q", "k", "v"]
                .iter()
                .any(|role| has_projection(reader, &format!("layer_{l:02}_{role}_proj")))
        {
            return Err(EmitError::Other(format!(
                "unexpected fused projection '{fused}'"
            )));
        }
        let qkv_s = load_pack_proj_shards(reader, &fused, h, q_dim + 2 * kv_dim)?;
        let qkvs = run_shards_batch(&qkv_s, &hq_rot)?;
        let mut qs = Vec::with_capacity(total_tok);
        let mut ks = Vec::with_capacity(total_tok);
        let mut vs = Vec::with_capacity(total_tok);
        for row in qkvs {
            qs.push(row[..q_dim].to_vec());
            ks.push(row[q_dim..q_dim + kv_dim].to_vec());
            vs.push(row[q_dim + kv_dim..q_dim + 2 * kv_dim].to_vec());
        }
        (qs, ks, vs)
    } else {
        (
            run_shards_batch(
                &load_pack_proj_shards(reader, &format!("layer_{l:02}_q_proj"), h, q_dim)?,
                &hq_rot,
            )?,
            run_shards_batch(
                &load_pack_proj_shards(reader, &format!("layer_{l:02}_k_proj"), h, kv_dim)?,
                &hk_rot,
            )?,
            run_shards_batch(
                &load_pack_proj_shards(reader, &format!("layer_{l:02}_v_proj"), h, kv_dim)?,
                &hv_rot,
            )?,
        )
    };

    let q_clip_scale = read("q_l2_clip_scale", &[n_heads, head_dim])?;
    let rel_clip_scale = read("rel_l2_clip_scale", &[n_heads, d_rel])?;
    let wr = read("wr_du", &[n_heads * d_rel, h])?;
    let rel_proj = read("rel_logits_proj", &[d_rel, rel_ext])?;
    let sink_w = read("attn_sink_proj", &[n_heads, h])?;
    let gate_attn_w = read("gate_attn", &[q_dim, h])?;
    let attn_sconv_w = read("attn_sconv", &[h, taps])?;

    let (local_kv_sconv, global_kv_sconv) = if is_glob {
        (
            None,
            Some((
                read("k_sconv_static", &[taps, kv_dim])?,
                read("k_sconv_proj", &[n_kv * taps, h])?,
                read("v_sconv_static", &[taps, kv_dim])?,
                read("v_sconv_proj", &[n_kv * taps, h])?,
            )),
        )
    } else {
        (
            Some((
                read("k_sconv", &[kv_dim, taps])?,
                read("v_sconv", &[kv_dim, taps])?,
            )),
            None,
        )
    };

    let mut attn_gated = Vec::with_capacity(total_tok);
    let mut cursor = 0usize;
    for &clen in chunk_lens {
        let mut attn_st = InklingAttnState::new(
            is_glob,
            cfg.sliding_window_size,
            n_heads,
            n_kv,
            head_dim,
            rel_ext,
        );
        let mut k_conv_loc = local_kv_sconv
            .as_ref()
            .map(|(kw_c, _)| Conv4State::new(kw_c, kv_dim, taps, 1.0));
        let mut v_conv_loc = local_kv_sconv
            .as_ref()
            .map(|(_, vw_c)| Conv4State::new(vw_c, kv_dim, taps, 1.0));
        let mut k_conv_glob = global_kv_sconv
            .as_ref()
            .map(|(ks, kp, _, _)| DynConv4State::new(ks.clone(), kp.clone(), kv_dim, n_kv, taps));
        let mut v_conv_glob = global_kv_sconv
            .as_ref()
            .map(|(_, _, vs, vp)| DynConv4State::new(vs.clone(), vp.clone(), kv_dim, n_kv, taps));

        for pos in 0..clen {
            let t = cursor + pos;
            let tau = if is_glob {
                let ratio = ((pos + 1) as f64 / (cfg.log_scaling_n_floor.max(1) as f64)).max(1.0);
                1.0 + cfg.log_scaling_alpha * (ratio.p_ln() as f32)
            } else {
                1.0
            };
            let mut q: Vec<f32> = qs[t]
                .iter()
                .zip(q_clip_scale.iter())
                .map(|(&a, &s)| a * s)
                .collect();
            l2clip_heads_inplace(&mut q, head_dim, cfg.qk_l2_clip_threshold);
            if tau != 1.0 {
                for v in &mut q {
                    *v *= tau;
                }
            }
            let mut k = if let Some(kc) = k_conv_glob.as_mut() {
                kc.step(&ks[t], &hk_raw[t])
            } else {
                k_conv_loc
                    .as_mut()
                    .ok_or_else(|| EmitError::Other("missing layer short convolution".into()))?
                    .step(&ks[t])
            };
            let mut v = if let Some(vc) = v_conv_glob.as_mut() {
                vc.step(&vs[t], &hv_raw[t])
            } else {
                v_conv_loc
                    .as_mut()
                    .ok_or_else(|| EmitError::Other("missing layer short convolution".into()))?
                    .step(&vs[t])
            };
            l2clip_heads_inplace(&mut k, head_dim, cfg.qk_l2_clip_threshold);
            if cfg.use_value_norm_no_gamma {
                rms_heads_no_gamma_inplace(&mut v, head_dim, eps);
            }

            let mut rs: Vec<f32> = matvec_f32(&hq_raw[t], &wr, n_heads * d_rel, h)
                .iter()
                .zip(rel_clip_scale.iter())
                .map(|(&a, &s)| a * s)
                .collect();
            l2clip_heads_inplace(&mut rs, d_rel, cfg.rel_l2_clip_threshold);
            if tau != 1.0 {
                for rv in &mut rs {
                    *rv *= tau;
                }
            }
            let mut rel = vec![0.0f32; n_heads * rel_ext];
            for hi in 0..n_heads {
                let rsh = &rs[hi * d_rel..(hi + 1) * d_rel];
                let dst = &mut rel[hi * rel_ext..(hi + 1) * rel_ext];
                for (di, &rv) in rsh.iter().enumerate() {
                    let row = &rel_proj[di * rel_ext..(di + 1) * rel_ext];
                    for (d, &pv) in dst.iter_mut().zip(row.iter()) {
                        *d += rv * pv;
                    }
                }
            }
            let sink = matvec_f32(&hq_raw[t], &sink_w, n_heads, h);
            let mut ao = attn_st.step(&q, k, v, &rel, &sink, pos);
            let gate_logits = matvec_f32(&hq_raw[t], &gate_attn_w, q_dim, h);
            for (a, &g) in ao.iter_mut().zip(gate_logits.iter()) {
                *a *= sigmoid_f32(g);
            }
            if hadamard_blk > 1 {
                fwht_blocks_inplace(&mut ao, hadamard_blk);
            }
            attn_gated.push(ao);
        }
        cursor += clen;
    }

    let o_projs = run_shards_batch(
        &load_pack_proj_shards(reader, &format!("layer_{l:02}_o_proj"), q_dim, h)?,
        &attn_gated,
    )?;

    let mlp_norm = read("mlp_norm", &[h])?;
    let mlp_sconv_w = read("mlp_sconv", &[h, taps])?;
    let router_w = read("moe_router_w", &[cfg.n_routed_experts, h])?;
    let router_bias = if cfg.use_gate_bias {
        Some(read("moe_router_bias", &[cfg.n_routed_experts])?)
    } else {
        let name = format!("layer_{l:02}_moe_router_bias");
        if reader.manifest.find_entry(&name).is_some() {
            return Err(EmitError::Other(format!("unexpected host tensor '{name}'")));
        }
        None
    };
    let meta_raw = reader
        .read_entry(&format!("layer_{l:02}_moe_meta.json"))
        .map_err(|e| EmitError::Other(e.to_string()))?;
    let meta: MoeLayerMeta = serde_json::from_slice(&meta_raw)
        .map_err(|e| EmitError::Other(format!("parsing moe meta: {e}")))?;
    if meta.version != 1
        || meta.num_experts != cfg.n_routed_experts
        || meta.top_k != cfg.num_experts_per_tok
        || meta.moe_intermediate_size != mi
        || meta.shared_intermediate_size != 0
        || meta.routed_scaling_factor != cfg.route_scale
        || !meta.norm_topk_prob
        || meta.scoring != "sigmoid_with_bias_top_k"
        || meta.activation["kind"] != "swiglu_softcap"
        || meta.activation["gate_softcap"].as_f64().map(|v| v as f32) != Some(cfg.mlp_gate_softcap)
        || meta.activation["up_softcap"].as_f64().map(|v| v as f32) != Some(cfg.mlp_up_softcap)
    {
        return Err(EmitError::Other(format!(
            "layer_{l:02}_moe_meta.json does not match the Inkling2Loop config"
        )));
    }
    let up_experts = load_expert_bank(reader, &meta.up_bank, [h, 2 * mi], cfg.n_routed_experts)?;
    let dn_experts = load_expert_bank(reader, &meta.down_bank, [mi, h], cfg.n_routed_experts)?;

    let boundary = l.is_multiple_of(cfg.n_layers_per_attn_res_block);
    let mut cursor = 0usize;
    for &clen in chunk_lens {
        let mut ac = Conv4State::new(&attn_sconv_w, h, taps, 1.0);
        let mut mc = Conv4State::new(&mlp_sconv_w, h, taps, 1.0);
        for pos in 0..clen {
            let t = cursor + pos;
            let c_out = ac.step(&o_projs[t]);
            if boundary {
                block_states[t].push(rms_no_gamma_f32(&x_states[t], eps));
            }
            let res: Vec<f32> = if boundary {
                c_out
            } else {
                x_states[t]
                    .iter()
                    .zip(c_out.iter())
                    .map(|(&a, &b)| a + b)
                    .collect()
            };
            let mut mi_in = attn_res_f32(&mlp_q, 1, h, &block_states[t], &res, eps).remove(0);
            if let (Some(all_msgs), Some(c)) = (pass_msgs, &ctrls) {
                let m3 = &all_msgs[t][msg_slot][3];
                mi_in = loop_gate_f32(&mi_in, m3, &c[3].0, &c[3].1, &c[3].2, cfg.gate_rank, eps);
            }
            let mlp_in_raw = rms_norm_f32(&mi_in, &mlp_norm, eps);
            let mut mlp_in_rot = mlp_in_raw.clone();
            if hadamard_blk > 1 {
                fwht_blocks_inplace(&mut mlp_in_rot, hadamard_blk);
            }
            let routed = route_token_f32(
                &mlp_in_raw,
                &router_w,
                router_bias.as_deref(),
                meta.num_experts,
                meta.top_k,
                meta.routed_scaling_factor,
            );
            let mut moe_out = vec![0.0f32; h];
            for (eid, wt) in routed {
                let gu = up_experts[eid]
                    .run_batch_dynamic(std::slice::from_ref(&mlp_in_rot))
                    .remove(0);
                let mut act = softcap_swiglu_vec(
                    &gu[..mi],
                    &gu[mi..2 * mi],
                    cfg.mlp_gate_softcap,
                    cfg.mlp_up_softcap,
                );
                if hadamard_blk > 1 {
                    fwht_blocks_inplace(&mut act, hadamard_blk);
                }
                let d = dn_experts[eid]
                    .run_batch_dynamic(std::slice::from_ref(&act))
                    .remove(0);
                for (dst, &dv) in moe_out.iter_mut().zip(d.iter()) {
                    *dst += dv * wt;
                }
            }
            let mc_out = mc.step(&moe_out);
            x_states[t] = res
                .iter()
                .zip(mc_out.iter())
                .map(|(&a, &b)| a + b)
                .collect();
        }
        cursor += clen;
    }

    Ok(())
}

/// Evaluate a compiled `Inkling2Loop` `.n40pack` against its exact FP32 reference across one or
/// more causal token chunks (running the full unrolled loop schedule on both sides).
pub fn eval_inkling2_loop_n40pack_chunks<S: Inkling2LoopWeightSource>(
    src: &S,
    pack_bytes: &[u8],
    chunks: &[&[usize]],
) -> Result<LlmEvalReport> {
    let reader = N40PackReader::parse(pack_bytes).map_err(|e| EmitError::Other(e.to_string()))?;
    N40PackValidator::verify_all(&reader).map_err(|e| EmitError::Other(e.to_string()))?;
    let cfg = src.config();
    let arch = reader
        .manifest
        .xylo_ext
        .xylo_arch
        .as_ref()
        .ok_or_else(|| EmitError::Other("n40pack missing xylo_arch".into()))?;
    let n_layers = arch.num_hidden_layers.unwrap_or(0) as usize;
    let h = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    let lo = cfg.core_start.min(n_layers);
    let hi = cfg.core_end.min(n_layers);
    if arch.family != ArchFamily::Inkling2Loop || n_layers == 0 || n_layers > cfg.num_hidden_layers
    {
        return Err(EmitError::Other(
            "pack has an incompatible Inkling2Loop architecture or layer count".into(),
        ));
    }
    if !reader
        .manifest
        .find_entry("config.json")
        .is_some_and(|entry| entry.kind == EntryKind::Config)
    {
        return Err(EmitError::Other(
            "pack requires a config.json config entry".into(),
        ));
    }
    let config_bytes = reader
        .read_entry("config.json")
        .map_err(|e| EmitError::Other(e.to_string()))?;
    let config_json = std::str::from_utf8(&config_bytes)
        .map_err(|e| EmitError::Other(format!("pack config.json: {e}")))?;
    let mut packed_cfg = Inkling2LoopConfig::from_hf_config_str(config_json, &cfg.model_name)
        .map_err(|e| EmitError::Other(format!("pack config.json: {e}")))?;
    packed_cfg.model_name.clone_from(&cfg.model_name);
    if &packed_cfg != cfg {
        return Err(EmitError::Other(
            "pack config.json does not match the Inkling2Loop checkpoint".into(),
        ));
    }
    let hadamard_blk = if reader.manifest.find_entry("hadamard_max_block").is_some() {
        let value = pack_floats(&reader, "hadamard_max_block", &[1])?[0];
        if !(0.0..=2048.0).contains(&value) || value.fract() != 0.0 {
            return Err(EmitError::Other(
                "pack hadamard_max_block must be an integer from 0 through 2048".into(),
            ));
        }
        value as usize
    } else {
        0
    };
    validate_hadamard_block(hadamard_blk)?;
    let has_rotation = reader
        .manifest
        .required_features
        .iter()
        .any(|feature| feature == FEATURE_HADAMARD_BLOCK_V1);
    if has_rotation != (hadamard_blk > 1) {
        return Err(EmitError::Other(
            "pack hadamard_block_v1 and hadamard_max_block > 1 must be declared together".into(),
        ));
    }

    let chunk_lens: Vec<usize> = chunks.iter().map(|c| c.len()).collect();
    let total_tok: usize = chunk_lens.iter().sum();

    let (fp32_logits_all, _) =
        forward_inkling2_loop(src, chunks, Some(n_layers), false, 0, true, false)?;

    let vocab = cfg.vocab_size;
    let emb_meta = pack_host_tensor(&reader, "embed_tokens", &[vocab, h])?;
    let embed_norm = pack_floats(&reader, "embed_norm", &[h])?;
    let token_ids = chunks.iter().flat_map(|ch| ch.iter().copied());
    let embed_rows = if emb_meta.dtype == Some(HostTensorDtype::Q8) {
        let raw = reader
            .read_entry("embed_tokens")
            .map_err(|e| EmitError::Other(e.to_string()))?;
        check_shape("embed_tokens", &[raw.len()], &[vocab * h])?;
        let scales = pack_floats(&reader, "embed_tokens_scales", &[vocab])?;
        token_ids
            .map(|tid| {
                let scale = scales[tid];
                if !scale.is_finite() || scale <= 0.0 {
                    return Err(EmitError::Other(format!(
                        "embed_tokens_scales has an invalid scale for token {tid}"
                    )));
                }
                Ok(raw[tid * h..(tid + 1) * h]
                    .iter()
                    .map(|&b| f32::from(b as i8) * scale)
                    .collect())
            })
            .collect::<Result<Vec<Vec<f32>>>>()?
    } else {
        let embed = pack_floats(&reader, "embed_tokens", &[vocab, h])?;
        embed_token_rows(&embed, vocab, h, token_ids)?
    };
    let mut x_sim: Vec<Vec<f32>> = embed_rows
        .iter()
        .map(|row| rms_norm_f32(row, &embed_norm, eps))
        .collect();
    let mut b_sim: Vec<Vec<Vec<f32>>> = vec![Vec::new(); total_tok];

    if lo < hi {
        for l in 0..lo {
            run_sim_layer_pass(
                &reader,
                cfg,
                l,
                &chunk_lens,
                &mut x_sim,
                &mut b_sim,
                None,
                0,
                hadamard_blk,
            )?;
        }
        let msg_q = pack_floats(&reader, "middle_cycle_msg_q", &[cfg.core_len(), 4, h])?;
        let core_len = hi - lo;
        let pre_x = x_sim.clone();
        let pre_b = b_sim.clone();
        let mut prev: Option<Vec<(Vec<f32>, Vec<f32>)>> = None;
        for _ in 0..cfg.num_passes {
            x_sim = pre_x.clone();
            b_sim = pre_b.clone();
            let msgs_opt: Option<CrossPassMsgs> = prev.as_ref().map(|pv| {
                pv.iter()
                    .map(|(pb, px)| compute_cross_pass_msgs_token(&msg_q, core_len, h, pb, px, eps))
                    .collect()
            });
            for (slot, l) in (lo..hi).enumerate() {
                run_sim_layer_pass(
                    &reader,
                    cfg,
                    l,
                    &chunk_lens,
                    &mut x_sim,
                    &mut b_sim,
                    msgs_opt.as_ref(),
                    slot,
                    hadamard_blk,
                )?;
            }
            prev = Some(
                (0..total_tok)
                    .map(|t| {
                        let mid_b = b_sim[t]
                            .get(pre_b[t].len() + 1)
                            .or_else(|| b_sim[t].last())
                            .cloned()
                            .unwrap_or_else(|| rms_no_gamma_f32(&pre_x[t], eps));
                        (mid_b, x_sim[t].clone())
                    })
                    .collect(),
            );
        }
        for l in hi..n_layers {
            run_sim_layer_pass(
                &reader,
                cfg,
                l,
                &chunk_lens,
                &mut x_sim,
                &mut b_sim,
                None,
                0,
                hadamard_blk,
            )?;
        }
    } else {
        for l in 0..n_layers {
            run_sim_layer_pass(
                &reader,
                cfg,
                l,
                &chunk_lens,
                &mut x_sim,
                &mut b_sim,
                None,
                0,
                hadamard_blk,
            )?;
        }
    }

    let final_q = pack_floats(&reader, "attn_res_output_query", &[h])?;
    let final_norm = pack_floats(&reader, "final_norm", &[h])?;
    let mut sim_xns: Vec<Vec<f32>> = (0..total_tok)
        .map(|t| {
            let ar = attn_res_f32(&final_q, 1, h, &b_sim[t], &x_sim[t], eps).remove(0);
            rms_norm_f32(&ar, &final_norm, eps)
        })
        .collect();
    if hadamard_blk > 1 {
        for x in &mut sim_xns {
            fwht_blocks_inplace(x, hadamard_blk);
        }
    }
    let head = load_pack_proj_shards(&reader, "lm_head", h, cfg.unpadded_vocab_size)?;
    let mut sim_logits_all = run_shards_batch(&head, &sim_xns)?;
    for row in &mut sim_logits_all {
        for v in row.iter_mut() {
            *v = softcap_f32(*v, cfg.final_logit_softcapping);
        }
    }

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
        for p_idx in 0..ch.len() {
            let ref_l = &fp32_logits_all[cursor + p_idx];
            let sim_l = &sim_logits_all[cursor + p_idx];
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
            if p_idx + 1 < ch.len() {
                let target = ch[p_idx + 1];
                fp32_nll_sum += nll_for_target(ref_l, target);
                sim_nll_sum += nll_for_target(sim_l, target);
                nll_positions += 1;
            }
        }
        cursor += ch.len();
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
        rmse: (sq_err / elem_cnt.max(1) as f64).sqrt(),
    })
}

struct StaticProjection {
    layer: Option<usize>,
    role: &'static str,
    name: String,
    calib_key: String,
    oc: usize,
    ic: usize,
    bits: u8,
    shards: Vec<(usize, usize)>,
}

impl StaticProjection {
    fn shard_name(&self, idx: usize) -> String {
        if self.shards.len() == 1 {
            self.name.clone()
        } else {
            format!("{}_s{idx}", self.name)
        }
    }
}

/// A checked checkpoint and its projection layout.
pub struct Inkling2LoopCompilePlan<'a, S> {
    src: &'a S,
    opts: &'a CompileLlmOptions,
    n_layers: usize,
    core_mode: CoreMode,
    projections: Vec<StaticProjection>,
}

impl<S: Inkling2LoopWeightSource> Inkling2LoopCompilePlan<'_, S> {
    pub fn compile(
        self,
        calib: Option<&LlamaCalibData>,
        ready_dir: Option<&Path>,
    ) -> Result<(Vec<u8>, CompileLlmSummary)> {
        compile_inkling2_loop_pack(self, calib, ready_dir)
    }
}

fn validate_inkling2_loop_options(opts: &CompileLlmOptions) -> Result<()> {
    opts.reject_prefill_rows("Inkling2Loop")?;
    if !matches!(opts.n40_version, 7 | 8) {
        return Err(EmitError::Other(
            "Inkling2Loop --n40-version must be 7 or 8".into(),
        ));
    }
    if !matches!(opts.knobs.in_act_bits, 8 | 16) || !matches!(opts.knobs.out_act_bits, 8 | 16) {
        return Err(EmitError::Other(
            "Inkling2Loop activation widths must be 8 or 16".into(),
        ));
    }
    if !(1..=64).contains(&opts.oc_shards) {
        return Err(EmitError::Other(
            "Inkling2Loop --oc-shards must be in 1..=64".into(),
        ));
    }
    if opts.max_layers == Some(0) {
        return Err(EmitError::Other(
            "Inkling2Loop --max-layers must be positive".into(),
        ));
    }
    if opts.prefill_batch != 0 {
        return Err(EmitError::Other(
            "Inkling2Loop emits single-row programs. Use --prefill-batch 0".into(),
        ));
    }
    if matches!(opts.weight_method, WeightQuantMethod::SmoothQuant { .. })
        || opts.smooth_alpha.is_some()
    {
        return Err(EmitError::Other(
            "Inkling2Loop does not support --weights smoothquant or --smooth-alpha".into(),
        ));
    }
    if opts.imatrix.is_some() || opts.calib_prior_lambda.is_some() {
        return Err(EmitError::Other(
            "Inkling2Loop does not support --imatrix or --imatrix-lambda".into(),
        ));
    }
    if matches!(opts.core_mode, CoreMode::Multi | CoreMode::All) {
        return Err(EmitError::Other(
            "Inkling2Loop --core-mode must be single, global4 or global8".into(),
        ));
    }
    if opts.decode_global4 && opts.core_mode != CoreMode::Global8 {
        return Err(EmitError::Other(
            "Inkling2Loop --decode-global4 requires --core-mode global8".into(),
        ));
    }
    if let WeightQuantMethod::Gptq {
        damp_percent,
        block_size,
        ..
    } = opts.weight_method
        && (!damp_percent.is_finite() || damp_percent < 0.0 || block_size == 0)
    {
        return Err(EmitError::Other(
            "Inkling2Loop GPTQ requires finite nonnegative damping and a positive block size"
                .into(),
        ));
    }
    if !(1..=n40c_ext::MAX_STREAM_CHUNK_BYTES).contains(&opts.chunk_bytes) {
        return Err(EmitError::Other(format!(
            "invalid Inkling2Loop chunk_bytes: {}",
            opts.chunk_bytes
        )));
    }
    if opts.hadamard_max_block > 2048 {
        return Err(EmitError::Other(
            "Inkling2Loop --hadamard-block must be at most 2048".into(),
        ));
    }
    validate_hadamard_block(opts.hadamard_max_block)
}

fn layer_projection_shapes(
    cfg: &Inkling2LoopConfig,
    l: usize,
    fuse: bool,
) -> Vec<(&'static str, [usize; 2])> {
    let h = cfg.hidden_size;
    let q = cfg.q_dim();
    let kv = cfg.kv_dim();
    let mut shapes = if cfg.can_fuse_qkv(l, fuse) {
        vec![("qkv_proj", [q + 2 * kv, h])]
    } else {
        vec![("q_proj", [q, h]), ("k_proj", [kv, h]), ("v_proj", [kv, h])]
    };
    shapes.push(("o_proj", [h, q]));
    shapes
}

fn projection_shards(
    layer: Option<usize>,
    role: &str,
    [oc, ic]: [usize; 2],
    opts: &CompileLlmOptions,
    core_mode: CoreMode,
) -> Result<Vec<(usize, usize)>> {
    let name = || layer.map_or_else(|| role.to_string(), |l| format!("{role} in layer {l}"));
    let bits = opts.effective_bits_for(layer, role);
    let (input, output) = opts.effective_act_bits_for(role);
    if !matches!(bits, 2 | 4 | 6 | 8) {
        return Err(EmitError::Other(format!(
            "{}: unsupported weight bitwidth {bits}",
            name()
        )));
    }
    if bits == 6 && (input != 16 || !ic.is_multiple_of(128)) {
        return Err(EmitError::Other(format!(
            "{}: W6 requires 16-bit input activations and K divisible by 128 (got {ic})",
            name()
        )));
    }
    let knobs = opts
        .knobs
        .with_act_bits(input, output)
        .with_o16_headroom_log2(opts.o16_out_headroom.log2());
    if matches!(role, "moe_gate_up_proj" | "moe_down_proj") {
        if !shards_fit_resident_budget(oc, ic, bits, 1, core_mode, &[], knobs) {
            return Err(EmitError::Other(format!(
                "{}: routed expert (W{bits}) exceeds the per-bank resident budget",
                name()
            )));
        }
        return Ok(vec![(0, oc)]);
    }
    let count = compute_shard_count_for_mode_resident_checked(
        oc,
        ic,
        bits,
        opts.oc_shards.max(1),
        role == "lm_head",
        core_mode,
        &[],
        knobs,
    )?;
    if count > 64 {
        return Err(EmitError::Other(format!(
            "{}: Inkling2Loop supports at most 64 projection shards",
            name()
        )));
    }
    Ok(partition_oc_shards(oc, count))
}

fn expert_shapes(cfg: &Inkling2LoopConfig) -> [(&'static str, &'static str, [usize; 2]); 2] {
    [
        (
            "gate_up",
            "moe_gate_up_proj",
            [2 * cfg.intermediate_size, cfg.hidden_size],
        ),
        (
            "down",
            "moe_down_proj",
            [cfg.hidden_size, cfg.intermediate_size],
        ),
    ]
}

fn validate_fused_bits(
    cfg: &Inkling2LoopConfig,
    opts: &CompileLlmOptions,
    n_layers: usize,
) -> Result<()> {
    opts.validate_bits_map_except(n_layers, |l, role| {
        role != "qkv_proj" || !cfg.can_fuse_qkv(l, opts.fuse_qkv_mlp)
    })
}

/// Check the checkpoint and complete projection layout before reading weights or calibrating.
pub fn validate_inkling2_loop_plan<'a, S: Inkling2LoopWeightSource>(
    src: &'a S,
    opts: &'a CompileLlmOptions,
) -> Result<Inkling2LoopCompilePlan<'a, S>> {
    let cfg = src.config();
    cfg.validate()?;
    validate_inkling2_loop_options(opts)?;
    let n_layers = opts
        .max_layers
        .unwrap_or(cfg.num_hidden_layers)
        .min(cfg.num_hidden_layers);
    validate_fused_bits(cfg, opts, n_layers)?;
    let core_mode = if opts.decode_global4 {
        CoreMode::Global4
    } else {
        opts.core_mode
    };
    let mut projections = Vec::new();
    let mut push = |layer: Option<usize>, role: &'static str, [oc, ic]: [usize; 2]| {
        let name = layer.map_or_else(|| role.to_string(), |l| format!("layer_{l:02}_{role}"));
        let calib_key = if let Some(l) = layer
            && (role == "qkv_proj"
                || matches!(role, "k_proj" | "v_proj") && cfg.is_local(l) && !cfg.is_in_loop(l))
        {
            format!("layer_{l:02}_q_proj")
        } else {
            name.clone()
        };
        projections.push(StaticProjection {
            layer,
            role,
            name,
            calib_key,
            oc,
            ic,
            bits: opts.effective_bits_for(layer, role),
            shards: projection_shards(layer, role, [oc, ic], opts, core_mode)?,
        });
        Ok::<_, EmitError>(())
    };
    for l in 0..n_layers {
        for (role, dims) in layer_projection_shapes(cfg, l, opts.fuse_qkv_mlp) {
            push(Some(l), role, dims)?;
        }
        for (_, role, dims) in expert_shapes(cfg) {
            projection_shards(Some(l), role, dims, opts, core_mode)?;
        }
    }
    push(None, "lm_head", [cfg.unpadded_vocab_size, cfg.hidden_size])?;
    validate_checkpoint_tensors(src)?;
    Ok(Inkling2LoopCompilePlan {
        src,
        opts,
        n_layers,
        core_mode,
        projections,
    })
}

fn check_scales(calib: &LlamaCalibData, key: &str, oc: usize) -> Result<()> {
    let scales = calib
        .out_scales
        .get(key)
        .ok_or_else(|| EmitError::Other(format!("missing output scales for '{key}'")))?;
    check_shape(key, &[scales.len()], &[oc])?;
    if scales.iter().any(|s| !s.is_finite() || *s <= 0.0) {
        return Err(EmitError::Other(format!(
            "{key}: expected positive finite output scales"
        )));
    }
    Ok(())
}

fn validate_inkling_calibration(
    cfg: &Inkling2LoopConfig,
    opts: &CompileLlmOptions,
    n_layers: usize,
    projections: &[StaticProjection],
    calib: Option<&LlamaCalibData>,
) -> Result<()> {
    let gptq = matches!(opts.weight_method, WeightQuantMethod::Gptq { .. });
    let check = |calib_key: &str, scale_key: &str, oc, ic| {
        if gptq {
            let rows = calib
                .and_then(|data| data.calib_inputs.get(calib_key))
                .filter(|rows| !rows.is_empty())
                .ok_or_else(|| {
                    EmitError::Other(format!(
                        "Inkling2Loop GPTQ requires calibration activations for '{calib_key}'"
                    ))
                })?;
            validate_gptq_calib_rows(rows, ic, calib_key)?;
        }
        if let Some(calib) = calib {
            check_scales(calib, scale_key, oc)?;
        }
        Ok::<_, EmitError>(())
    };
    for proj in projections {
        if proj.role == "qkv_proj" {
            let name = proj.name.trim_end_matches("qkv_proj");
            check(&proj.calib_key, &proj.calib_key, cfg.q_dim(), proj.ic)?;
            if let Some(calib) = calib {
                for role in ["k_proj", "v_proj"] {
                    check_scales(calib, &format!("{name}{role}"), cfg.kv_dim())?;
                }
            }
        } else {
            check(
                &proj.calib_key,
                &proj.name,
                if proj.role == "lm_head" { 1 } else { proj.oc },
                proj.ic,
            )?;
        }
    }
    for l in 0..n_layers {
        for (tag, _, [oc, ic]) in expert_shapes(cfg) {
            for eid in 0..cfg.n_routed_experts {
                let key = format!("layer_{l:02}_moe_e{eid:03}_{tag}");
                check(&key, &key, oc, ic)?;
            }
        }
    }
    Ok(())
}

fn check_ready_directory(dir: &Path, files: &BTreeSet<String>, root: bool) -> Result<()> {
    for entry in fs::read_dir(dir)
        .map_err(|e| EmitError::Other(format!("reading {}: {e}", dir.display())))?
    {
        let entry =
            entry.map_err(|e| EmitError::Other(format!("reading {}: {e}", dir.display())))?;
        let name = entry.file_name();
        let name = name.to_str().unwrap_or_default();
        let path = entry.path();
        let kind = fs::metadata(&path)
            .map_err(|e| EmitError::Other(format!("reading {}: {e}", path.display())))?;
        if !(kind.is_file() && files.contains(name)
            || root && kind.is_dir() && matches!(name, "static" | ".state"))
        {
            return Err(EmitError::Other(format!(
                "unexpected ready-code entry {}",
                path.display()
            )));
        }
    }
    Ok(())
}

fn validate_ready_codes(
    dir: &Path,
    cfg: &Inkling2LoopConfig,
    opts: &CompileLlmOptions,
    n_layers: usize,
    projections: &[StaticProjection],
) -> Result<(LlamaCalibData, Qwen4MoEExpertBitsMap)> {
    #[derive(Deserialize)]
    struct SolverStats {
        hadamard_max_block: usize,
    }

    let stats_path = dir.join("solver_stats.json");
    let stats = fs::read(&stats_path)
        .map_err(|e| EmitError::Other(format!("reading {}: {e}", stats_path.display())))?;
    let stats: SolverStats = serde_json::from_slice(&stats)
        .map_err(|e| EmitError::Other(format!("parsing {}: {e}", stats_path.display())))?;
    if stats.hadamard_max_block != opts.hadamard_max_block {
        return Err(EmitError::Other(format!(
            "solver_stats.json hadamard_max_block {} does not match build block {}",
            stats.hadamard_max_block, opts.hadamard_max_block
        )));
    }
    let scales = load_qwen4_ready_out_scales(dir)?.ok_or_else(|| {
        EmitError::Other(format!("missing {}", dir.join("out_scales.bin").display()))
    })?;
    let bits =
        load_qwen4_ready_expert_bits(dir, n_layers, cfg.n_routed_experts)?.ok_or_else(|| {
            EmitError::Other(format!("missing {}", dir.join("bit_plan.json").display()))
        })?;
    let mut root_files = BTreeSet::from([
        "out_scales.bin".into(),
        "bit_plan.json".into(),
        "solver_stats.json".into(),
    ]);
    let mut static_files = BTreeSet::new();
    let mut scale_keys = BTreeSet::new();
    let mut check_scale = |key: &str, len| {
        check_scales(&scales, key, len)?;
        scale_keys.insert(key.to_string());
        Ok::<_, EmitError>(())
    };
    for proj in projections {
        let is_head = proj.role == "lm_head";
        check_scale(&proj.name, if is_head { 1 } else { proj.oc })?;
        if proj.role == "qkv_proj" {
            let stem = proj.name.trim_end_matches("qkv_proj");
            let mut offset = 0;
            for (role, dim) in [
                ("q_proj", cfg.q_dim()),
                ("k_proj", cfg.kv_dim()),
                ("v_proj", cfg.kv_dim()),
            ] {
                let key = format!("{stem}{role}");
                check_scale(&key, dim)?;
                check_shape(
                    &key,
                    &scales.out_scales[&key],
                    &scales.out_scales[&proj.name][offset..offset + dim],
                )?;
                offset += dim;
            }
        }
        for (idx, &(_, oc)) in proj.shards.iter().enumerate() {
            let key = proj.shard_name(idx);
            if !validate_ready_static_header(dir, &key, oc, proj.ic, proj.bits)? {
                return Err(EmitError::Other(format!(
                    "missing ready static index for '{key}' in {}",
                    dir.display()
                )));
            }
            static_files.extend([format!("{key}.json"), format!("{key}.q")]);
            if is_head && key != proj.name {
                check_scale(&key, 1)?;
                check_shape(
                    &key,
                    &scales.out_scales[&key],
                    &scales.out_scales[&proj.name],
                )?;
            }
        }
    }
    for l in 0..n_layers {
        let (gate_up, down) = bits
            .get(&l)
            .ok_or_else(|| EmitError::Other(format!("bit_plan.json missing layer {l}")))?;
        for ((tag, role, [oc, ic]), widths) in expert_shapes(cfg).into_iter().zip([gate_up, down]) {
            let width = opts.effective_bits_for(Some(l), role);
            if let Some((eid, &bits)) = widths.iter().enumerate().find(|(_, bits)| **bits != width)
            {
                return Err(EmitError::Other(format!(
                    "bit_plan.json layer {l} {tag} expert {eid}: W{bits} != expected W{width}"
                )));
            }
            validate_ready_expert_bank_header_padded(dir, l, tag, oc, ic, ic, widths)?;
            root_files.extend([
                format!("layer_{l:02}_{tag}.json"),
                format!("layer_{l:02}_{tag}.q"),
            ]);
            for eid in 0..cfg.n_routed_experts {
                check_scale(&format!("layer_{l:02}_moe_e{eid:03}_{tag}"), oc)?;
            }
        }
    }
    if let Some(key) = scales
        .out_scales
        .keys()
        .find(|key| !scale_keys.contains(*key))
    {
        return Err(EmitError::Other(format!(
            "out_scales.bin: unexpected key '{key}'"
        )));
    }
    check_ready_directory(dir, &root_files, true)?;
    check_ready_directory(&dir.join("static"), &static_files, false)?;
    Ok((scales, bits))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::parse_bits_map;
    use n40c_target::Npu40GemmIsaKnobs;

    #[test]
    fn inkling2_parses_real_config_fields() {
        let raw = r#"{
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "model_type": "inkling2_loop",
            "eos_token_id": 200006,
            "text_config": {
                "model_type": "inkling2_loop_text",
                "hidden_size": 2304,
                "num_hidden_layers": 24,
                "vocab_size": 201024,
                "unpadded_vocab_size": 200058,
                "rms_norm_eps": 1e-6,
                "final_logit_softcapping": 30.0,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "d_rel": 16,
                "rel_extent": 1024,
                "sliding_window_size": 1024,
                "sconv_kernel_size": 4,
                "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
                "qk_l2_clip_threshold": 22.627416997969522,
                "rel_l2_clip_threshold": 8.0,
                "use_value_norm_no_gamma": true,
                "log_scaling_n_floor": 8192,
                "log_scaling_alpha": 0.1,
                "n_layers_per_attn_res_block": 6,
                "attn_res_normalize_values": true,
                "n_routed_experts": 128,
                "num_experts_per_tok": 8,
                "n_shared_experts": 0,
                "intermediate_size": 1152,
                "mlp_gate_softcap": 4.0,
                "mlp_up_softcap": 25.0,
                "route_scale": 8.0,
                "use_gate_bias": true,
                "loop_config": {
                    "core_start": 6,
                    "core_end": 18,
                    "num_passes": 3,
                    "gate_rank": 64,
                    "is_varloop": false
                }
            }
        }"#;
        let cfg = Inkling2LoopConfig::from_hf_config_str(raw, "Inkling-2-Mini").unwrap();
        assert_eq!(cfg.hidden_size, 2304);
        assert_eq!(cfg.num_hidden_layers, 24);
        assert_eq!(cfg.vocab_size, 201_024);
        assert_eq!(cfg.unpadded_vocab_size, 200_058);
        assert_eq!(cfg.num_attention_heads, 24);
        assert_eq!(cfg.num_key_value_heads, 8);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.q_dim(), 3072);
        assert_eq!(cfg.kv_dim(), 1024);
        assert_eq!(cfg.d_rel, 16);
        assert_eq!(cfg.rel_extent, 1024);
        assert_eq!(cfg.sliding_window_size, 1024);
        assert_eq!(cfg.sconv_kernel_size, 4);
        assert_eq!(cfg.n_routed_experts, 128);
        assert_eq!(cfg.num_experts_per_tok, 8);
        assert_eq!(cfg.intermediate_size, 1152);
        assert_eq!(cfg.core_start, 6);
        assert_eq!(cfg.core_end, 18);
        assert_eq!(cfg.num_passes, 3);
        assert_eq!(cfg.gate_rank, 64);
        assert!(!cfg.is_varloop);
        assert_eq!(cfg.eos_token_ids, vec![200_006]);
        assert!(cfg.is_global(5));
        assert!(cfg.is_global(11));
        assert!(cfg.is_global(17));
        assert!(cfg.is_global(23));
        assert!(cfg.is_local(0));
        assert!(cfg.can_fuse_qkv(0, true));
        assert!(!cfg.can_fuse_qkv(5, true));
        assert!(!cfg.can_fuse_qkv(6, true));
        let sched = cfg.logical_layer_schedule();
        assert_eq!(sched.len(), 48);
        assert_eq!(sched[0], (0, 0));
        assert_eq!(sched[6], (6, 0));
        assert_eq!(sched[18], (6, 1));
        assert_eq!(sched[30], (6, 2));
        assert_eq!(sched[42], (18, 0));
        assert_eq!(sched[47], (23, 0));
    }

    #[test]
    fn inkling2_loop_conv4_dynconv4_and_softcap_swiglu_math() {
        // 1. Static Conv4 with residual +1 on tap 3 and 1/sqrt(5) scale.
        let w = vec![0.1f32, 0.2, 0.3, 0.4, -0.5, 0.0, 0.25, 0.75];
        let mut c4 = Conv4State::new(&w, 2, 4, 1.0);
        let inv = 5.0f64.sqrt().recip() as f32;
        let y0 = c4.step(&[2.0, -4.0]);
        assert!((y0[0] - 2.0 * (0.4 + 1.0) * inv).abs() < 1e-6);
        assert!((y0[1] - (-4.0) * (0.75 + 1.0) * inv).abs() < 1e-6);
        let y1 = c4.step(&[1.0, 2.0]);
        let exp0 = (2.0 * 0.3 + 1.0 * (0.4 + 1.0)) * inv;
        let exp1 = ((-4.0) * 0.25 + 2.0 * (0.75 + 1.0)) * inv;
        assert!((y1[0] - exp0).abs() < 1e-6);
        assert!((y1[1] - exp1).abs() < 1e-6);

        // 2. Dynamic DynConv4 with backward lag order and (static + dyn + (lag==0)) / 3.
        let static_w = vec![
            0.3f32, 0.6, // lag 0
            0.2, 0.4, // lag 1
            0.1, 0.2, // lag 2
            0.0, 0.0, // lag 3
        ];
        // 1 KV head, 4 lags, H = 2
        let weight_proj = vec![
            0.5f32, 0.0, // lag 0
            0.25, 0.0, // lag 1
            0.0, 0.0, // lag 2
            0.0, 0.0, // lag 3
        ];
        let mut dc4 = DynConv4State::new(static_w, weight_proj, 2, 1, 4);
        let dy0 = dc4.step(&[3.0, 6.0], &[1.0, 0.0]);
        let tap0_c0 = (0.3 + 0.5 + 1.0) / 3.0;
        let tap0_c1 = (0.6 + 0.5 + 1.0) / 3.0;
        assert!((dy0[0] - 3.0 * tap0_c0).abs() < 1e-6);
        assert!((dy0[1] - 6.0 * tap0_c1).abs() < 1e-6);
        let dy1 = dc4.step(&[1.0, 2.0], &[2.0, 0.0]);
        let t0_c0 = (0.3 + 1.0 + 1.0) / 3.0;
        let t1_c0 = (0.2 + 0.5) / 3.0;
        assert!((dy1[0] - (1.0 * t0_c0 + 3.0 * t1_c0)).abs() < 1e-6);

        // 3. Softcapped SwiGLU: softcap(g, 4.0) * sigmoid(g) * softcap(u, 25.0).
        let g = vec![-2.0f32, 0.5, 10.0];
        let u = vec![1.0f32, -5.0, 100.0];
        let act = softcap_swiglu_vec(&g, &u, 4.0, 25.0);
        for ((&gv, &uv), &av) in g.iter().zip(&u).zip(&act) {
            let expected = ((gv / 4.0).p_tanh() * 4.0)
                * (1.0 / (1.0 + (-gv).p_exp()))
                * ((uv / 25.0).p_tanh() * 25.0);
            assert!((av - expected).abs() < 1e-6);
        }
        // Un-softcapped sigmoid differs noticeably from sigmoid(softcap(10.0, 4.0)).
        let wrong = ((10.0f32 / 4.0).p_tanh() * 4.0)
            * (1.0 / (1.0 + (-((10.0f32 / 4.0).p_tanh() * 4.0)).p_exp()))
            * ((100.0f32 / 25.0).p_tanh() * 25.0);
        assert!((act[2] - wrong).abs() > 1.0);
    }

    #[test]
    fn inkling2_loop_calibrate_compile_and_eval_matches_fp32() {
        let cfg = Inkling2LoopConfig::synthetic_tiny();
        assert_eq!(cfg.logical_layer_schedule().len(), 6);
        let model = SyntheticInkling2LoopModel::generate(cfg.clone(), 0x1421_0005);
        let tokens: Vec<usize> = (0..64).map(|i| (i * 31 + 3) % cfg.vocab_size).collect();
        let (_ref_logits, calib) =
            calibrate_inkling2_loop_fp32_chunks_rot(&model, &[&tokens], None, false, 64).unwrap();

        // Exercise mixed weight widths with A16/O16 across repeated layers.
        let bits_map = parse_bits_map(
            r#"{"rules": [
                {"layers": "*", "role": "moe_gate_up_proj", "bits": 4},
                {"layers": "*", "role": "moe_down_proj", "bits": 6},
                {"layers": "*", "role": "lm_head", "bits": 6}
            ]}"#,
            cfg.num_hidden_layers,
        )
        .unwrap();
        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            core_mode: CoreMode::Global8,
            oc_shards: 1,
            fuse_qkv_mlp: true,
            n40_version: 8,
            hadamard_max_block: 64,
            bits_map,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..Default::default()
        };
        let (pack, summary) =
            compile_inkling2_loop_to_n40pack_calibrated(&model, &opts, Some(&calib), None).unwrap();
        assert_eq!(summary.layers_compiled, 4);

        let reader = N40PackReader::parse(&pack).unwrap();
        N40PackValidator::verify_all(&reader).unwrap();
        let arch = reader.manifest.xylo_ext.xylo_arch.as_ref().unwrap();
        assert_eq!(arch.family, ArchFamily::Inkling2Loop);
        assert_eq!(arch.num_hidden_layers, Some(4));
        assert_eq!(arch.num_experts, Some(4));
        assert_eq!(arch.num_experts_per_tok, Some(2));

        // Verify physical-layer-once entries, fused QKV only on non-looped local L0,
        // separate Q/K/V on looped L1..L2 and global L3, controllers on L1..L2, and MoE slabs.
        for req in [
            "embed_tokens",
            "embed_norm",
            "attn_res_output_query",
            "middle_cycle_msg_q",
            "layer_00_qkv_proj.n40",
            "layer_00_k_sconv",
            "layer_01_q_proj.n40",
            "layer_01_k_proj.n40",
            "layer_01_v_proj.n40",
            "layer_01_k_sconv_static",
            "layer_01_k_sconv_proj",
            "layer_01_ctrl_attn_down",
            "layer_01_ctrl_mlp_gain",
            "layer_02_q_proj.n40",
            "layer_02_ctrl_k_forget",
            "layer_03_q_proj.n40",
            "layer_03_v_sconv_proj",
            "layer_01_moe_meta.json",
            "layer_01_moe_gate_up_g0_tmpl.n40",
            "layer_01_moe_down_g0_tmpl.n40",
            "lm_head.n40",
        ] {
            assert!(
                reader.manifest.entries.iter().any(|e| e.name == req),
                "missing expected Inkling2Loop pack entry '{req}'"
            );
        }
        assert!(
            !reader
                .manifest
                .entries
                .iter()
                .any(|e| e.name == "layer_01_qkv_proj.n40"),
            "looped layer 1 must keep separate Q/K/V subgraphs"
        );
        let meta_raw = reader.read_entry("layer_01_moe_meta.json").unwrap();
        let meta: MoeLayerMeta = serde_json::from_slice(&meta_raw).unwrap();
        assert_eq!(meta.scoring, "sigmoid_with_bias_top_k");
        assert_eq!(meta.activation["kind"], "swiglu_softcap");

        let eval = eval_inkling2_loop_n40pack_chunks(&model, &pack, &[&tokens]).unwrap();
        assert!(
            eval.mean_logit_cosine > 0.99,
            "Inkling2Loop eval cosine too low: {:.6}",
            eval.mean_logit_cosine
        );
        assert!(
            eval.mean_kl_div < 0.05,
            "Inkling2Loop eval KL too high: {:.6}",
            eval.mean_kl_div
        );
    }
    #[test]
    fn inkling2_mini_config_and_json_roundtrip() {
        let cfg = Inkling2LoopConfig::inkling2_mini();
        cfg.validate().expect("inkling2_mini config valid");
        assert_eq!(cfg.num_hidden_layers, 24);
        assert_eq!(cfg.logical_layer_schedule().len(), 48);
        assert_eq!(cfg.q_dim(), 3072);
        assert_eq!(cfg.kv_dim(), 1024);
        assert_eq!(cfg.core_len(), 12);

        let local_layers: Vec<usize> = (0..24).filter(|&l| cfg.is_local(l)).collect();
        let global_layers: Vec<usize> = (0..24).filter(|&l| cfg.is_global(l)).collect();
        let fused_qkv_layers: Vec<usize> = (0..24).filter(|&l| cfg.can_fuse_qkv(l, true)).collect();
        assert_eq!(local_layers.len(), 20);
        assert_eq!(global_layers, vec![5, 11, 17, 23]);
        assert_eq!(fused_qkv_layers, vec![0, 1, 2, 3, 4, 18, 19, 20, 21, 22]);

        let json = serde_json::to_string(&cfg).expect("serialize");
        let parsed = Inkling2LoopConfig::from_hf_config_str(&json, "fallback").expect("parse");
        assert_eq!(parsed.hidden_size, cfg.hidden_size);
        assert_eq!(parsed.unpadded_vocab_size, cfg.unpadded_vocab_size);
        assert_eq!(parsed.local_layer_ids, cfg.local_layer_ids);
        assert_eq!(parsed.core_start, 6);
        assert_eq!(parsed.core_end, 18);
        assert_eq!(parsed.num_passes, 3);
    }

    #[test]
    fn inkling2_program_form_census_matches_chosen_format() {
        let forms = inkling2_mini_probe_forms().expect("enumerate forms");
        assert_eq!(forms.len(), 8);

        struct ExpectedForm {
            name: &'static str,
            role: &'static str,
            k: usize,
            mac_k: usize,
            n: usize,
            w: u8,
            layers: usize,
            subgraphs: usize,
        }

        let expected = [
            ExpectedForm {
                name: "01_k_proj_w8",
                role: "k_proj",
                k: 2304,
                mac_k: 2304,
                n: 1024,
                w: 8,
                layers: 14,
                subgraphs: 28,
            },
            ExpectedForm {
                name: "02_q_proj_w8",
                role: "q_proj",
                k: 2304,
                mac_k: 2304,
                n: 3072,
                w: 8,
                layers: 14,
                subgraphs: 14,
            },
            ExpectedForm {
                name: "03_o_proj_w8",
                role: "o_proj",
                k: 3072,
                mac_k: 3072,
                n: 2304,
                w: 8,
                layers: 24,
                subgraphs: 24,
            },
            ExpectedForm {
                name: "04_qkv_proj_w8",
                role: "qkv_proj",
                k: 2304,
                mac_k: 2304,
                n: 5120,
                w: 8,
                layers: 10,
                subgraphs: 10,
            },
            ExpectedForm {
                name: "05_moe_gate_up_w4",
                role: "moe_gate_up_proj",
                k: 2304,
                mac_k: 2304,
                n: 2304,
                w: 4,
                layers: 20,
                subgraphs: 20,
            },
            ExpectedForm {
                name: "06_moe_down_w6",
                role: "moe_down_proj",
                k: 1152,
                mac_k: 2304,
                n: 2304,
                w: 6,
                layers: 24,
                subgraphs: 24,
            },
            ExpectedForm {
                name: "07_moe_gate_up_w6",
                role: "moe_gate_up_proj",
                k: 2304,
                mac_k: 4608,
                n: 2304,
                w: 6,
                layers: 4,
                subgraphs: 4,
            },
            ExpectedForm {
                name: "08_lm_head_s0_w8",
                role: "lm_head",
                k: 2304,
                mac_k: 2304,
                n: 100_032,
                w: 8,
                layers: 0,
                subgraphs: 2,
            },
        ];

        for (got, want) in forms.iter().zip(expected.iter()) {
            assert_eq!(got.probe_name, want.name);
            assert_eq!(got.role, want.role);
            assert_eq!(got.k, want.k);
            assert_eq!(got.mac_k, want.mac_k);
            assert_eq!(got.n, want.n);
            assert_eq!(got.n_pad, want.n);
            assert_eq!(got.m, 1);
            assert_eq!(got.weight_bits, want.w);
            assert_eq!(got.in_act_bits, 16);
            assert_eq!(got.out_act_bits, 16);
            assert_eq!(got.cores, 4);
            assert_eq!(got.core_mode, CoreMode::Global4);
            assert_eq!(got.layer_count, want.layers);
            assert_eq!(got.subgraph_instances, want.subgraphs);
        }

        // Exact layer split on moe_gate_up_proj: 20 W4 + 4 W6 = 24.
        assert_eq!(forms[6].layers_with_form, vec![6, 11, 12, 17]);
        assert_eq!(forms[4].layer_count + forms[6].layer_count, 24);
        // Full pack emits 126 .n40 subgraphs / templates (10 qkv + 14*3 q/k/v + 24 o + 24 gate_up + 24 down + 2 lm_head).
        let total_subgraphs: usize = forms.iter().map(|f| f.subgraph_instances).sum();
        assert_eq!(total_subgraphs, 126);
        let cfg = Inkling2LoopConfig::inkling2_mini();
        let opts = inkling2_mini_chosen_options().unwrap();
        let shards = projection_shards(
            None,
            "lm_head",
            [cfg.unpadded_vocab_size, cfg.hidden_size],
            &opts,
            opts.core_mode,
        )
        .unwrap();
        assert_eq!(shards, vec![(0, 100_032), (100_032, 100_026)]);
    }

    struct Scratch(std::path::PathBuf);

    impl Scratch {
        fn new() -> Self {
            static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let seq = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("n40c-inkling2-{}-{seq}", std::process::id()));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    #[test]
    fn inkling2_config_rejects_unsupported_values() {
        let cfg = Inkling2LoopConfig::synthetic_tiny();
        let original = serde_json::to_value(&cfg).unwrap();
        for (key, value, message) in [
            ("hidden_size", serde_json::json!("256"), "hidden_size"),
            ("hidden_size", serde_json::json!(0), "hidden_size"),
            ("hidden_size", serde_json::json!(usize::MAX), "overflow"),
            (
                "num_key_value_heads",
                serde_json::json!(3),
                "num_key_value_heads",
            ),
            (
                "unpadded_vocab_size",
                serde_json::json!(257),
                "unpadded_vocab_size",
            ),
            (
                "num_experts_per_tok",
                serde_json::json!(5),
                "num_experts_per_tok",
            ),
            (
                "local_layer_ids",
                serde_json::json!([1, 1]),
                "local_layer_ids",
            ),
            (
                "local_layer_ids",
                serde_json::json!([99]),
                "local_layer_ids",
            ),
            (
                "sconv_kernel_size",
                serde_json::json!(3),
                "sconv_kernel_size",
            ),
            ("swa_head_dim", serde_json::json!(128), "swa_head_dim"),
            (
                "swa_num_attention_heads",
                serde_json::json!(8),
                "swa_num_attention_heads",
            ),
            (
                "swa_num_key_value_heads",
                serde_json::json!(1),
                "swa_num_key_value_heads",
            ),
            ("q_bias", serde_json::json!(true), "q_bias"),
            ("o_bias", serde_json::json!(true), "o_bias"),
            ("num_passes", serde_json::json!(0), "num_passes"),
            ("core_end", serde_json::json!(5), "core_end"),
            ("loop_config", serde_json::json!(12), "loop_config"),
            ("is_varloop", serde_json::json!(true), "is_varloop"),
            (
                "attn_res_normalize_values",
                serde_json::json!(false),
                "attn_res_normalize_values",
            ),
            ("n_shared_experts", serde_json::json!(1), "n_shared_experts"),
            ("rms_norm_eps", serde_json::json!(0), "rms_norm_eps"),
            (
                "final_logit_softcapping",
                serde_json::json!(-1),
                "final_logit_softcapping",
            ),
            ("rel_extent", serde_json::json!(0), "rel_extent"),
            ("eos_token_ids", serde_json::json!([999]), "BOS/EOS"),
        ] {
            let mut invalid = original.clone();
            invalid[key] = value;
            let error =
                Inkling2LoopConfig::from_hf_config_str(&invalid.to_string(), "test").unwrap_err();
            assert!(error.to_string().contains(message), "{key}: {error}");
        }
    }

    fn small_model() -> SyntheticInkling2LoopModel {
        let cfg = Inkling2LoopConfig {
            num_hidden_layers: 1,
            vocab_size: 1024,
            unpadded_vocab_size: 1024,
            core_start: 0,
            core_end: 0,
            num_passes: 1,
            local_layer_ids: vec![0],
            ..Inkling2LoopConfig::synthetic_tiny()
        };
        SyntheticInkling2LoopModel::generate(cfg, 42)
    }

    fn small_options() -> CompileLlmOptions {
        CompileLlmOptions {
            core_mode: CoreMode::Global8,
            oc_shards: 2,
            ..inkling2_mini_chosen_options().unwrap()
        }
    }

    #[test]
    fn inkling2_rejects_oversized_sliding_windows() {
        let mut config = serde_json::to_value(Inkling2LoopConfig::synthetic_tiny()).unwrap();
        let cases = std::iter::once((usize::MAX, "sliding window dimensions overflow")).chain(
            usize::try_from(u64::from(u32::MAX) + 1)
                .ok()
                .map(|size| (size, "sliding_window_size exceeds u32")),
        );
        for (size, expected) in cases {
            config["sliding_window_size"] = size.into();
            let error =
                Inkling2LoopConfig::from_hf_config_str(&config.to_string(), "tiny").unwrap_err();
            assert!(error.to_string().contains(expected), "{error}");
        }
    }

    #[test]
    fn inkling2_unfused_local_kv_share_q_gptq_inputs() {
        let mut model = small_model();
        model.config.num_experts_per_tok = model.config.n_routed_experts;
        let opts = CompileLlmOptions {
            fuse_qkv_mlp: false,
            ..small_options()
        };
        let (_, calib) = calibrate_inkling2_loop_fp32_chunks_rot(
            &model,
            &[&[1, 2, 3]],
            None,
            true,
            opts.hadamard_max_block,
        )
        .unwrap();
        assert!(calib.calib_inputs.contains_key("layer_00_q_proj"));
        for name in ["layer_00_k_proj", "layer_00_v_proj"] {
            assert!(!calib.calib_inputs.contains_key(name));
            assert_eq!(calib.out_scales[name].len(), model.config.kv_dim());
        }
        let (bytes, _) =
            compile_inkling2_loop_to_n40pack_calibrated(&model, &opts, Some(&calib), None).unwrap();
        let reader = N40PackReader::parse(&bytes).unwrap();
        for role in ["q_proj", "k_proj", "v_proj"] {
            assert!(has_projection(&reader, &format!("layer_00_{role}")));
        }
    }

    #[test]
    fn inkling2_head_scale_uses_unrotated_calibration_peaks() {
        let mut model = small_model();
        model.config.final_logit_softcapping = 0.0;
        let chunks: &[&[usize]] = &[&[1, 2, 3]];
        let (logits, raw) =
            calibrate_inkling2_loop_fp32_chunks_rot(&model, chunks, None, true, 0).unwrap();
        let (_, rotated) =
            calibrate_inkling2_loop_fp32_chunks_rot(&model, chunks, None, true, 64).unwrap();
        let peak = |values: &[f32]| values.iter().map(|x| x.abs()).fold(0.0, f32::max);
        let scale = |rows: &[Vec<f32>]| {
            let gain = logits
                .iter()
                .zip(rows)
                .map(|(y, x)| peak(y) / peak(x).max(1e-7))
                .fold(1e-6, f32::max);
            (gain * 1.25 / 127.0).max(1e-7)
        };
        assert_eq!(
            rotated.out_scales["lm_head"],
            [scale(&raw.calib_inputs["lm_head"])]
        );
        assert_ne!(
            rotated.out_scales["lm_head"],
            [scale(&rotated.calib_inputs["lm_head"])]
        );
    }

    #[test]
    fn inkling2_checkpoint_reports_missing_extra_and_wrong_shape() {
        let mut model = small_model();
        let opts = small_options();
        let key = "model.llm.layers.0.attn.wq_du.weight";
        let assert_invalid = |model: &SyntheticInkling2LoopModel, expected| {
            let Err(error) = validate_inkling2_loop_plan(model, &opts) else {
                panic!("invalid checkpoint was accepted");
            };
            assert!(error.to_string().contains(expected), "{error}");
        };
        let (shape, values) = model.tensors.remove(key).unwrap();
        assert_invalid(&model, key);
        model
            .tensors
            .insert(key.into(), (vec![2, 32_768], values.clone()));
        assert_invalid(&model, key);
        model.tensors.insert(key.into(), (shape, values));
        model
            .tensors
            .insert("model.llm.unknown.weight".into(), (vec![1], vec![0.0]));
        assert_invalid(&model, "model.llm.unknown.weight");
    }

    #[test]
    fn inkling2_checkpoint_accepts_an_unprefixed_lm_head() {
        let mut model = small_model();
        let (shape, values) = model.tensors.remove("model.llm.unembed.weight").unwrap();
        model
            .tensors
            .insert("lm_head.weight".into(), (shape, values));
        validate_inkling2_loop_plan(&model, &small_options()).unwrap();
    }

    #[test]
    fn inkling2_checkpoint_may_hold_the_vision_part() {
        let mut model = small_model();
        for name in ["model.visual.proj_in", "model.visual.backbone.norm.weight"] {
            model.tensors.insert(name.into(), (vec![1], vec![0.0]));
        }
        validate_inkling2_loop_plan(&model, &small_options()).unwrap();
    }

    fn write_safetensors(path: &Path, header: &str, payload: &[u8]) {
        let mut data = (header.len() as u64).to_le_bytes().to_vec();
        data.extend(header.as_bytes());
        data.extend(payload);
        fs::write(path, data).unwrap();
    }

    #[test]
    fn inkling2_strict_safetensors_checks_preserve_other_readers() {
        let dir = Scratch::new();
        let legacy = crate::llm::index_safetensors_dir;
        let strict = index_safetensors_dir_checked;
        let header = r#"{"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let fallback = dir.0.join("model-00001-of-00001.safetensors");
        write_safetensors(&fallback, header, &[0; 4]);
        assert!(strict(&dir.0).is_ok());
        assert!(
            legacy(&dir.0)
                .unwrap_err()
                .to_string()
                .contains("no model.safetensors")
        );

        let single = dir.0.join("model.safetensors");
        write_safetensors(&single, header, &[0; 5]);
        assert_eq!(legacy(&dir.0).unwrap()["weight"].byte_len, 4);
        assert!(
            strict(&dir.0)
                .unwrap_err()
                .to_string()
                .contains("trailing data")
        );
        let gap = header.replace("[0,4]", "[1,5]");
        write_safetensors(&single, &gap, &[0; 5]);
        assert_eq!(
            legacy(&dir.0).unwrap()["weight"].data_start,
            9 + gap.len() as u64
        );
        assert!(
            strict(&dir.0)
                .unwrap_err()
                .to_string()
                .contains("noncontiguous")
        );

        let shard_index = dir.0.join("model.safetensors.index.json");
        fs::create_dir(dir.0.join("shards")).unwrap();
        write_safetensors(&dir.0.join("shards/part.safetensors"), header, &[0; 4]);
        fs::write(
            &shard_index,
            r#"{"weight_map":{"weight":"shards/part.safetensors"}}"#,
        )
        .unwrap();
        assert!(legacy(&dir.0).is_ok());
        assert!(
            strict(&dir.0)
                .unwrap_err()
                .to_string()
                .contains("invalid shard filename")
        );

        let part = dir.0.join("part.safetensors");
        write_safetensors(&part, header, &[0; 4]);
        fs::write(&shard_index, r#"{"weight_map":{"weight":"model-00001-of-00001.safetensors","other":"part.safetensors"}}"#)
            .unwrap();
        assert_eq!(legacy(&dir.0).unwrap()["weight"].file_path, part);
        assert!(
            strict(&dir.0)
                .unwrap_err()
                .to_string()
                .contains("duplicate tensor")
        );
    }

    #[test]
    fn inkling2_safetensors_names_invalid_metadata_and_payload() {
        let dir = Scratch::new();
        let path = dir.0.join("model.safetensors");
        for (header, len, expected) in [
            (r#"{"bad":{"shape":[2],"data_offsets":[0,8]}}"#, 8, "bad"),
            (
                r#"{"bad":{"dtype":"F32","shape":[2,"x"],"data_offsets":[0,8]}}"#,
                8,
                "bad",
            ),
            (
                r#"{"bad":{"dtype":"F32","shape":[2],"data_offsets":[8,0]}}"#,
                8,
                "bad",
            ),
            (
                r#"{"bad":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
                7,
                "bad",
            ),
            (
                r#"{"bad":{"dtype":"F32","shape":[2],"data_offsets":[1,9]}}"#,
                9,
                "bad",
            ),
            (
                r#"{"bad":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
                9,
                "trailing data",
            ),
            (r#"{"bad":{},"bad":{}}"#, 0, "duplicate tensor 'bad'"),
        ] {
            write_safetensors(&path, header, &vec![0; len]);
            let error = index_safetensors_dir_checked(&dir.0).unwrap_err();
            assert!(error.to_string().contains(expected), "{error}");
        }
        fs::write(&path, u64::MAX.to_le_bytes()).unwrap();
        assert!(
            index_safetensors_dir_checked(&dir.0)
                .unwrap_err()
                .to_string()
                .contains("header length")
        );
    }

    #[test]
    fn inkling2_checkpoint_rejects_wrong_dtype_and_tensor_byte_length() {
        let dir = Scratch::new();
        let model = small_model();
        let key = "model.llm.embed.weight";
        let h = model.config.hidden_size;
        let vocab = model.config.vocab_size;
        let path = dir.0.join("model-00001-of-00001.safetensors");
        let expected_bytes = (vocab * h * 4).to_string();
        for (dtype, length, expected) in [("U8", 8, "U8"), ("F32", 8, expected_bytes.as_str())] {
            let header = serde_json::json!({key: {
                "dtype": dtype, "shape": [vocab, h], "data_offsets": [0, length]
            }});
            write_safetensors(&path, &header.to_string(), &vec![0; length]);
            let source = Inkling2LoopSafetensorsDir {
                dir: dir.0.to_path_buf(),
                config: model.config.clone(),
                prefix: model.prefix().into(),
                index: index_safetensors_dir_checked(&dir.0).unwrap(),
            };
            let error = validate_checkpoint_tensors(&source)
                .unwrap_err()
                .to_string();
            assert!(error.contains(key) && error.contains(expected), "{error}");
        }
    }

    #[test]
    fn inkling2_plan_checks_compile_options_and_calibration() {
        let model = small_model();
        let mut opts = small_options();
        opts.hadamard_max_block = 4096;
        assert!(
            validate_inkling2_loop_options(&opts)
                .unwrap_err()
                .to_string()
                .contains("2048")
        );
        opts.hadamard_max_block = 3;
        assert!(validate_inkling2_loop_options(&opts).is_err());
        opts.hadamard_max_block = 64;
        opts.max_layers = Some(0);
        assert!(
            validate_inkling2_loop_options(&opts)
                .unwrap_err()
                .to_string()
                .contains("max-layers")
        );
        opts.max_layers = None;
        assert!(
            validate_inkling2_loop_plan(&model, &opts)
                .unwrap_or_else(|err| panic!("{err}"))
                .compile(None, None)
                .unwrap_err()
                .to_string()
                .contains("calibration")
        );
        let tokens: Vec<_> = (0..64).collect();
        let (_, mut calib) =
            calibrate_inkling2_loop_fp32_chunks_rot(&model, &[&tokens], None, true, 64).unwrap();
        let key = "layer_00_moe_e000_gate_up";
        let mut wrong = calib.calib_inputs.remove(key).unwrap();
        let error = validate_inkling2_loop_plan(&model, &opts)
            .unwrap_or_else(|err| panic!("{err}"))
            .compile(Some(&calib), None)
            .unwrap_err();
        assert!(error.to_string().contains(key), "{error}");
        wrong[0].pop();
        calib.calib_inputs.insert(key.into(), wrong);
        let error = validate_inkling2_loop_plan(&model, &opts)
            .unwrap_or_else(|err| panic!("{err}"))
            .compile(Some(&calib), None)
            .unwrap_err();
        assert!(error.to_string().contains(key), "{error}");
    }

    fn code_blob(oc: usize, ic: usize, bits: u8) -> Vec<u8> {
        let mut raw = if bits == 4 {
            vec![0x18; oc * ic / 2]
        } else {
            vec![1; oc * ic]
        };
        raw.extend((0..oc).flat_map(|_| 0.001_f32.to_le_bytes()));
        raw
    }

    fn write_ready_scales(dir: &Path, scales: &BTreeMap<String, Vec<f32>>) {
        let mut raw = b"Q4OS".to_vec();
        raw.extend(1_u32.to_le_bytes());
        raw.extend((scales.len() as u32).to_le_bytes());
        for (key, values) in scales {
            raw.extend((key.len() as u32).to_le_bytes());
            raw.extend(key.as_bytes());
            raw.extend((values.len() as u32).to_le_bytes());
            raw.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        }
        fs::write(dir.join("out_scales.bin"), raw).unwrap();
    }

    fn ready_fixture<S: Inkling2LoopWeightSource>(
        dir: &Path,
        plan: &Inkling2LoopCompilePlan<'_, S>,
    ) -> BTreeMap<String, Vec<f32>> {
        let cfg = plan.src.config();
        let static_dir = dir.join("static");
        fs::create_dir(&static_dir).unwrap();
        fs::create_dir(dir.join(".state")).unwrap();
        fs::write(dir.join(".state/opaque"), b"").unwrap();
        fs::write(
            dir.join("solver_stats.json"),
            serde_json::json!({"hadamard_max_block": plan.opts.hadamard_max_block}).to_string(),
        )
        .unwrap();
        let mut scales = BTreeMap::new();
        for projection in &plan.projections {
            let is_head = projection.role == "lm_head";
            scales.insert(
                projection.name.clone(),
                vec![0.01; if is_head { 1 } else { projection.oc }],
            );
            if projection.role == "qkv_proj" {
                for (role, n) in [
                    ("q_proj", cfg.q_dim()),
                    ("k_proj", cfg.kv_dim()),
                    ("v_proj", cfg.kv_dim()),
                ] {
                    scales.insert(projection.name.replace("qkv_proj", role), vec![0.01; n]);
                }
            }
            let (ic, bits) = (projection.ic, projection.bits);
            for (idx, &(_, oc)) in projection.shards.iter().enumerate() {
                let key = projection.shard_name(idx);
                let header = serde_json::json!({"oc": oc, "ic": ic, "bits": bits});
                fs::write(static_dir.join(format!("{key}.json")), header.to_string()).unwrap();
                fs::write(static_dir.join(format!("{key}.q")), code_blob(oc, ic, bits)).unwrap();
                if is_head {
                    scales.insert(key, vec![0.01]);
                }
            }
        }
        let mut layers = serde_json::Map::new();
        for l in 0..plan.n_layers {
            let mut widths = serde_json::Map::new();
            for (tag, role, [oc, ic]) in expert_shapes(cfg) {
                let bits = plan.opts.effective_bits_for(Some(l), role);
                widths.insert(
                    tag.into(),
                    serde_json::json!(vec![bits; cfg.n_routed_experts]),
                );
                let blob = code_blob(oc, ic, bits);
                let experts: Vec<_> = (0..cfg.n_routed_experts)
                    .map(|e| {
                        scales.insert(format!("layer_{l:02}_moe_e{e:03}_{tag}"), vec![0.01; oc]);
                        serde_json::json!({"offset": e * blob.len(), "bits": bits})
                    })
                    .collect();
                let header = serde_json::json!({"oc": oc, "ic": ic, "experts": experts});
                fs::write(
                    dir.join(format!("layer_{l:02}_{tag}.json")),
                    header.to_string(),
                )
                .unwrap();
                fs::write(
                    dir.join(format!("layer_{l:02}_{tag}.q")),
                    blob.repeat(cfg.n_routed_experts),
                )
                .unwrap();
            }
            layers.insert(l.to_string(), serde_json::Value::Object(widths));
        }
        fs::write(
            dir.join("bit_plan.json"),
            serde_json::Value::Object(layers).to_string(),
        )
        .unwrap();
        write_ready_scales(dir, &scales);
        scales
    }

    fn write_checkpoint(dir: &Path, model: &SyntheticInkling2LoopModel) {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, (shape, values)) in &model.tensors {
            let start = payload.len();
            payload.extend(values.iter().flat_map(|value| value.to_le_bytes()));
            header.insert(
                name.clone(),
                serde_json::json!({
                    "dtype": "F32", "shape": shape, "data_offsets": [start, payload.len()]
                }),
            );
        }
        fs::write(
            dir.join("config.json"),
            serde_json::to_vec(&model.config).unwrap(),
        )
        .unwrap();
        write_safetensors(
            &dir.join("model.safetensors"),
            &serde_json::Value::Object(header).to_string(),
            &payload,
        );
    }

    #[test]
    fn inkling2_token_chunks_reject_out_of_range_input() {
        let cfg = Inkling2LoopConfig {
            unpadded_vocab_size: 32,
            max_position_embeddings: 3,
            ..Inkling2LoopConfig::synthetic_tiny()
        };
        for (chunks, expected) in [
            (vec![&[][..]], "empty"),
            (vec![&[32][..]], "token id 32"),
            (vec![&[0, 0, 0, 0][..]], "max_position_embeddings"),
        ] {
            let error = validate_chunks(&cfg, &chunks).unwrap_err();
            assert!(error.to_string().contains(expected), "{error}");
        }
    }

    #[test]
    fn inkling2_ready_codes_compile_and_simulate_with_two_head_shards() {
        let checkpoint = Scratch::new();
        write_checkpoint(&checkpoint.0, &small_model());
        let model = Inkling2LoopSafetensorsDir::open(&checkpoint.0).unwrap();
        let opts = small_options();
        let dir = Scratch::new();
        let plan = validate_inkling2_loop_plan(&model, &opts).unwrap();
        ready_fixture(&dir.0, &plan);
        let (pack, summary) = plan.compile(None, Some(&dir.0)).unwrap();
        assert_eq!(summary.layers_compiled, 1);
        let reader = N40PackReader::parse(&pack).unwrap();
        N40PackValidator::verify_all(&reader).unwrap();
        for name in ["lm_head_s0.n40", "lm_head_s1.n40"] {
            assert!(reader.manifest.find_entry(name).is_some(), "{name}");
        }
        let report = eval_inkling2_loop_n40pack_chunks(&model, &pack, &[&[1, 2, 3]]).unwrap();
        assert_eq!(report.tokens_checked, 3);
        assert!(report.mean_kl_div.is_finite());
    }

    #[test]
    fn inkling2_ready_codes_require_matching_solver_block() {
        let model = small_model();
        let opts = small_options();
        let dir = Scratch::new();
        let compile = || {
            validate_inkling2_loop_plan(&model, &opts)
                .unwrap()
                .compile(None, Some(&dir.0))
                .unwrap_err()
                .to_string()
        };
        let error = compile();
        assert!(error.contains("solver_stats.json"), "{error}");
        let stats = dir.0.join("solver_stats.json");
        for (json, expected) in [
            ("{}", "hadamard_max_block"),
            (
                r#"{"hadamard_max_block":128}"#,
                "does not match build block 2048",
            ),
            (r#"{"hadamard_max_block":2048}"#, "out_scales.bin"),
        ] {
            fs::write(&stats, json).unwrap();
            let error = compile();
            assert!(error.contains(expected), "{error}");
        }
    }

    #[test]
    fn inkling2_eval_rejects_inconsistent_pack_metadata() {
        let model = small_model();
        let opts = small_options();
        let dir = Scratch::new();
        let plan = validate_inkling2_loop_plan(&model, &opts).unwrap();
        ready_fixture(&dir.0, &plan);
        let (bytes, _) = plan.compile(None, Some(&dir.0)).unwrap();
        let reader = N40PackReader::parse(&bytes).unwrap();
        let evaluate = |changed: &str, replacement: &[u8], rotation: bool| {
            let mut builder = N40PackBuilder::new(&model.config.model_name)
                .with_xylo_ext(reader.manifest.xylo_ext.clone());
            for feature in &reader.manifest.required_features {
                if rotation || feature != FEATURE_HADAMARD_BLOCK_V1 {
                    builder.require_feature(feature);
                }
            }
            for entry in &reader.manifest.entries {
                let data = if entry.name == changed {
                    replacement.to_vec()
                } else {
                    reader.read_entry(&entry.name).unwrap()
                };
                builder
                    .add_entry(
                        &entry.name,
                        entry.kind,
                        &data,
                        entry.dtype,
                        entry.shape.clone(),
                        Some(entry.compression),
                        entry.npu_ddr_addr,
                    )
                    .unwrap();
            }
            eval_inkling2_loop_n40pack_chunks(
                &model,
                &builder.build_bytes().unwrap(),
                &[&[1, 2, 3]],
            )
            .unwrap_err()
            .to_string()
        };

        let mut config = model.config.clone();
        config.sliding_window_size += 1;
        let error = evaluate("config.json", &serde_json::to_vec(&config).unwrap(), true);
        assert!(error.contains("pack config.json does not match"), "{error}");
        for (block, feature, expected) in [
            (0.0f32, true, "must be declared together"),
            (64.0, false, "must be declared together"),
            (64.5, true, "must be an integer"),
        ] {
            let error = evaluate("hadamard_max_block", &block.to_le_bytes(), feature);
            assert!(error.contains(expected), "{error}");
        }

        let name = "layer_00_moe_meta.json";
        let original: Value = serde_json::from_slice(&reader.read_entry(name).unwrap()).unwrap();
        for (field, value) in [
            ("routed_scaling_factor", serde_json::json!(1.0)),
            ("routed_scaling_factor", Value::Null),
            ("norm_topk_prob", serde_json::json!(false)),
            ("scoring", serde_json::json!("softmax")),
            ("shared_intermediate_size", serde_json::json!(1)),
            ("activation", serde_json::json!({"kind": "swi_glu"})),
            (
                "activation",
                serde_json::json!({
                    "kind": "swiglu_softcap", "gate_softcap": 1.0, "up_softcap": model.config.mlp_up_softcap,
                }),
            ),
            (
                "activation",
                serde_json::json!({
                    "kind": "swiglu_softcap", "gate_softcap": model.config.mlp_gate_softcap, "up_softcap": 1.0,
                }),
            ),
        ] {
            let mut meta = original.clone();
            meta[field] = value;
            let error = evaluate(name, &serde_json::to_vec(&meta).unwrap(), true);
            assert!(
                error.contains(name) || error.contains("parsing moe meta"),
                "{field}: {error}"
            );
        }
    }

    #[test]
    fn inkling2_ready_codes_validate_all_files_before_compiling() {
        let model = small_model();
        let opts = small_options();
        for (file, change, expected) in [
            ("static/lm_head_s1.json", "remove", "lm_head_s1"),
            ("static/lm_head_s0.q", "truncate", "lm_head_s0"),
            ("static/unknown.q", "extra", "unknown.q"),
            ("unknown.bin", "extra", "unknown.bin"),
            ("layer_00_gate_up.q", "truncate", "layer_00_moe"),
            ("layer_00_down.q", "extend", "layer_00_down"),
            ("bit_plan.json", "remove", "bit_plan.json"),
            ("out_scales.bin", "remove", "out_scales.bin"),
        ] {
            let dir = Scratch::new();
            let plan = validate_inkling2_loop_plan(&model, &opts).unwrap();
            ready_fixture(&dir.0, &plan);
            let path = dir.0.join(file);
            match change {
                "remove" => fs::remove_file(path).unwrap(),
                "truncate" | "extra" => fs::write(path, b"").unwrap(),
                "extend" => {
                    let mut payload = fs::read(&path).unwrap();
                    payload.push(0);
                    fs::write(path, payload).unwrap();
                }
                _ => unreachable!(),
            }
            let error = plan.compile(None, Some(&dir.0)).unwrap_err().to_string();
            assert!(error.contains(expected), "{file}: {error}");
        }
    }

    #[test]
    fn inkling2_ready_codes_reject_invalid_output_scales() {
        let model = small_model();
        let opts = small_options();
        for (key, replacement, expected) in [
            ("lm_head_s1", None, "lm_head_s1"),
            ("lm_head_s0", Some(vec![0.1]), "lm_head_s0"),
            ("layer_00_v_proj", Some(vec![0.1]), "layer_00_v_proj"),
            ("unknown", Some(vec![0.1]), "unknown"),
            ("lm_head", Some(vec![0.0]), "lm_head"),
        ] {
            let dir = Scratch::new();
            let plan = validate_inkling2_loop_plan(&model, &opts).unwrap();
            let mut scales = ready_fixture(&dir.0, &plan);
            if let Some(values) = replacement {
                scales.insert(key.into(), values);
            } else {
                scales.remove(key);
            }
            write_ready_scales(&dir.0, &scales);
            let error = plan.compile(None, Some(&dir.0)).unwrap_err().to_string();
            assert!(error.contains(expected), "{key}: {error}");
        }
    }
}
