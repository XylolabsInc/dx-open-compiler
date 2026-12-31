// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Calibrate, compile and evaluate Gemma 4 MoE (`gemma-4-26B-A4B-it` / `medgemma-2-26B-A4B-it`,
//! `ArchFamily::Gemma4MoE`).
//!
//! Attention, dense GeGLU MLP and `lm_head` projections use standalone PCIe NPU card `.n40`
//! subgraphs. Routed expert projections use template `.n40` programs with banked weight and
//! parameter slabs supporting heterogeneous bitwidth groups (W2/W4/W6/W8) in the same layer.
//! When a layer's expert bank uses W6 planes and its logical input width is not a multiple of 128
//! (such as `moe_intermediate_size = 704`), quantized rows are zero-padded to the next multiple of
//! 128 (`768`).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use n40c_container::N40File;
use n40c_ext::{
    ArchComponentRef, ArchFamily, BundleEntryMeta, EntryKind, FEATURE_HADAMARD_BLOCK_V1,
    HostOpKind, HostTensorDtype, HybridNode, HybridNodeKind, LayerQuantMeta, N40PackBuilder,
    N40PackReader, N40PackValidator, QuantMethodTag, QuantScheme, TensorLayout, W6PlanesMeta,
    XyloArch, XyloDynParams, XyloExt, XyloHybridGraph, XyloIoHints, XyloQuant,
};
use n40c_quant::{NPU40_W6_A16_CODE_MAX, NPU40_W6_PLANE_FACTOR, PortableMath, WeightQuantMethod};
use n40c_sim::{load_sim_plan, plan::SimOpKind, validate_container};
use n40c_target::{
    Npu40GemmSpec, BatchedGemmKnobs, CoreMode, compile_npu40_gemm, compile_npu40_gemm_variants,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::gemma4::{
    Gemma4Config, Gemma4ForwardOutput, compute_shard_count_for_mode_resident_checked,
    effective_bits_for_gemma4, geglu_f32, gemma4_attention_step_f32, gemma4_rope_inplace,
    gemma4_v_norm_heads_inplace, quantize_row_q8_groups, shards_fit_resident_budget,
    softcap_logits_inplace,
};
use crate::llm::{
    CompileLlmOptions, CompileLlmSummary, LlamaCalibData, LlmEvalReport, SafetensorEntry,
    argmax_f32, bf16_to_f32, check_a16_calib_entry, cosine_f32, embed_token_rows, f16_to_f32,
    f32_slice_to_le_bytes, fwht_blocks_inplace, fwht_vecs, index_safetensors_dir,
    kl_divergence_logits, load_optional_pack_host_tensor, load_pack_hadamard_max_block,
    matmul_batch_f32, matrix_row_rms, matvec_f32, nll_for_target, o16_fallback_step, o16_out_step,
    partition_oc_shards, rms_norm_f32, rms_norm_heads_inplace,
};
use crate::qwen4_moe::{
    CompileAcc, MoeBankMeta, MoeLayerMeta, Qwen4MoEExpertBitsMap, check_shape,
    compile_moe_expert_bank_padded, load_expert_bank, load_qwen4_ready_expert_bits_for_prefix,
    load_qwen4_ready_out_scales, projection_input_scale, quantize_matrix_strict, record_calib_proj,
    validate_gptq_calib_rows, validate_hadamard_block, validate_ready_expert_bank_header_padded,
    validate_ready_static_header,
};
use crate::ready_codes::{QWEN4_CODES_ENV, ReadyCodes, strict_from_env};
use crate::sim::{CachedNpu40Linear, SimShard, run_shards_batch};
use crate::{EmitError, Result};

const FEATURE_VARIANT_IO_V1: &str = "variant_io_v1";

/// Per-layer `(gate_up_bits_per_expert, down_bits_per_expert)` overrides for heterogeneous MoE
/// expert width groups (same format as `Qwen4MoEExpertBitsMap`).
pub type Gemma4MoEExpertBitsMap = Qwen4MoEExpertBitsMap;

// ============================================================================
// Configuration & Architecture Detection
// ============================================================================

/// Normalized Gemma 4 MoE text-decoder configuration (`gemma-4-26B-A4B-it`,
/// `medgemma-2-26B-A4B-it`, or synthetic).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gemma4MoEConfig {
    #[serde(flatten)]
    pub base: Gemma4Config,
    pub enable_moe_block: bool,
    pub num_experts: usize,
    pub top_k_experts: usize,
    pub moe_intermediate_size: usize,
}

fn checked_mul_usize(a: usize, b: usize, label: &str) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| EmitError::Other(format!("Gemma4-MoE config size overflow in {label}")))
}

fn checked_add_usize(a: usize, b: usize, label: &str) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| EmitError::Other(format!("Gemma4-MoE config size overflow in {label}")))
}

fn checked_u32(v: usize, label: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| {
        EmitError::Other(format!(
            "Gemma4-MoE config field '{label}' ({v}) exceeds u32::MAX"
        ))
    })
}

fn checked_next_multiple_of_128(v: usize, label: &str) -> Result<usize> {
    if v.is_multiple_of(128) {
        Ok(v)
    } else {
        v.checked_add(128 - (v % 128)).ok_or_else(|| {
            EmitError::Other(format!(
                "Gemma4-MoE config padded dimension overflow in {label}"
            ))
        })
    }
}

fn checked_numel(shape: &[usize], name: &str) -> Result<usize> {
    let mut total = 1usize;
    for &d in shape {
        total = total.checked_mul(d).ok_or_else(|| {
            EmitError::Other(format!(
                "{name}: element count overflow for shape {shape:?}"
            ))
        })?;
    }
    Ok(total)
}

fn parse_eos_token_ids(val: &Value, dst: &mut BTreeSet<u32>) -> Result<()> {
    match val {
        Value::Null => Ok(()),
        Value::Number(n) => {
            let u = n
                .as_u64()
                .and_then(|x| u32::try_from(x).ok())
                .ok_or_else(|| {
                    EmitError::Other(
                        "Gemma4-MoE config 'eos_token_id' must be a non-negative u32 integer"
                            .into(),
                    )
                })?;
            dst.insert(u);
            Ok(())
        }
        Value::Array(arr) => {
            for item in arr {
                let u = item
                    .as_u64()
                    .and_then(|x| u32::try_from(x).ok())
                    .ok_or_else(|| {
                        EmitError::Other(
                            "Gemma4-MoE config 'eos_token_id' array elements must be u32 integers"
                                .into(),
                        )
                    })?;
                dst.insert(u);
            }
            Ok(())
        }
        _ => Err(EmitError::Other(
            "Gemma4-MoE config 'eos_token_id' must be an integer or array of integers".into(),
        )),
    }
}

impl Gemma4MoEConfig {
    /// Parse a Hugging Face `config.json` string (nested `text_config` or flat) for a Gemma 4 MoE
    /// model and validate all supported fields and dimensions.
    pub fn from_hf_config_str(raw: &str, model_name_fallback: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(raw)
            .map_err(|e| EmitError::Other(format!("parsing Gemma4-MoE config.json: {e}")))?;
        if !root.is_object() {
            return Err(EmitError::Other(
                "Gemma4-MoE config.json must be a JSON object".into(),
            ));
        }
        let tc = match root.get("text_config") {
            Some(v) if v.is_object() => v,
            Some(_) => {
                return Err(EmitError::Other(
                    "Gemma4-MoE config.json 'text_config' must be a JSON object".into(),
                ));
            }
            None => &root,
        };

        let model_type = match tc.get("model_type").or_else(|| root.get("model_type")) {
            None | Some(Value::Null) => "gemma4_text".to_string(),
            Some(Value::String(s)) => s.clone(),
            Some(_) => {
                return Err(EmitError::Other(
                    "Gemma4-MoE config.json 'model_type' must be a string".into(),
                ));
            }
        };
        if !matches!(
            model_type.to_ascii_lowercase().as_str(),
            "gemma4" | "gemma4_text"
        ) {
            return Err(EmitError::Other(format!(
                "Gemma4-MoE config unsupported model_type '{model_type}' (expected 'gemma4' or 'gemma4_text')"
            )));
        }

        let req_usize = |obj: &Value, key: &str| -> Result<usize> {
            let val = obj
                .get(key)
                .ok_or_else(|| EmitError::Other(format!("Gemma4-MoE config missing '{key}'")))?;
            let u = val.as_u64().ok_or_else(|| {
                EmitError::Other(format!(
                    "Gemma4-MoE config '{key}' must be a non-negative integer"
                ))
            })?;
            usize::try_from(u).map_err(|_| {
                EmitError::Other(format!("Gemma4-MoE config '{key}' ({u}) exceeds usize"))
            })
        };
        let opt_usize = |obj: &Value, key: &str, default: usize| -> Result<usize> {
            match obj.get(key) {
                None | Some(Value::Null) => Ok(default),
                Some(v) => {
                    let u = v.as_u64().ok_or_else(|| {
                        EmitError::Other(format!(
                            "Gemma4-MoE config '{key}' must be a non-negative integer"
                        ))
                    })?;
                    usize::try_from(u).map_err(|_| {
                        EmitError::Other(format!("Gemma4-MoE config '{key}' ({u}) exceeds usize"))
                    })
                }
            }
        };
        let opt_bool =
            |obj: &Value, fallback: Option<&Value>, key: &str, default: bool| -> Result<bool> {
                let val = obj.get(key).or_else(|| fallback.and_then(|fb| fb.get(key)));
                match val {
                    None | Some(Value::Null) => Ok(default),
                    Some(Value::Bool(b)) => Ok(*b),
                    Some(_) => Err(EmitError::Other(format!(
                        "Gemma4-MoE config '{key}' must be a boolean"
                    ))),
                }
            };
        let opt_f64 = |obj: &Value, key: &str, default: f64| -> Result<f64> {
            match obj.get(key) {
                None | Some(Value::Null) => Ok(default),
                Some(v) => v.as_f64().filter(|x| x.is_finite()).ok_or_else(|| {
                    EmitError::Other(format!("Gemma4-MoE config '{key}' must be a finite number"))
                }),
            }
        };

        let enable_moe_block = opt_bool(tc, Some(&root), "enable_moe_block", false)?;
        if !enable_moe_block {
            return Err(EmitError::Other(
                "Gemma4-MoE config requires enable_moe_block = true".into(),
            ));
        }

        if opt_bool(tc, None, "attention_bias", false)? {
            return Err(EmitError::Other(
                "Gemma4-MoE does not support attention_bias = true".into(),
            ));
        }
        if opt_bool(tc, None, "mlp_bias", false)? {
            return Err(EmitError::Other(
                "Gemma4-MoE does not support mlp_bias = true".into(),
            ));
        }
        if let Some(sc) = tc.get("attn_logit_softcapping")
            && !sc.is_null()
        {
            let v = sc.as_f64().ok_or_else(|| {
                EmitError::Other(
                    "Gemma4-MoE config 'attn_logit_softcapping' must be null or a number".into(),
                )
            })?;
            if v != 0.0 {
                return Err(EmitError::Other(format!(
                    "Gemma4-MoE does not support attn_logit_softcapping ({v})"
                )));
            }
        }
        if let Some(rs) = tc.get("rope_scaling")
            && !rs.is_null()
        {
            return Err(EmitError::Other(
                "Gemma4-MoE does not support rope_scaling".into(),
            ));
        }

        for act_key in ["hidden_activation", "hidden_act"] {
            if let Some(v) = tc.get(act_key)
                && !v.is_null()
            {
                let act = v.as_str().ok_or_else(|| {
                    EmitError::Other(format!("Gemma4-MoE config '{act_key}' must be a string"))
                })?;
                if act != "gelu_pytorch_tanh" {
                    return Err(EmitError::Other(format!(
                        "Gemma4-MoE config unsupported {act_key} '{act}' (expected 'gelu_pytorch_tanh')"
                    )));
                }
            }
        }

        let hidden_size = req_usize(tc, "hidden_size")?;
        let intermediate_size = req_usize(tc, "intermediate_size")?;
        let num_hidden_layers = req_usize(tc, "num_hidden_layers")?;
        let num_attention_heads = req_usize(tc, "num_attention_heads")?;
        let num_key_value_heads = opt_usize(tc, "num_key_value_heads", num_attention_heads)?;
        let num_global_key_value_heads =
            opt_usize(tc, "num_global_key_value_heads", num_key_value_heads)?;
        let head_dim = opt_usize(tc, "head_dim", 256)?;
        let global_head_dim = opt_usize(tc, "global_head_dim", 512)?;
        let vocab_size = req_usize(tc, "vocab_size")?;
        let vocab_size_per_layer_input = opt_usize(tc, "vocab_size_per_layer_input", vocab_size)?;
        let hidden_size_per_layer_input = opt_usize(tc, "hidden_size_per_layer_input", 0)?;
        let num_kv_shared_layers = opt_usize(tc, "num_kv_shared_layers", 0)?;
        let sliding_window = opt_usize(tc, "sliding_window", 512)?;
        let max_position_embeddings = opt_usize(tc, "max_position_embeddings", 131_072)?;
        let use_double_wide_mlp = opt_bool(tc, None, "use_double_wide_mlp", false)?;
        let attention_k_eq_v = opt_bool(tc, None, "attention_k_eq_v", false)?;
        let rms_norm_eps = opt_f64(tc, "rms_norm_eps", 1e-6)? as f32;
        let final_logit_softcapping = opt_f64(tc, "final_logit_softcapping", 30.0)? as f32;

        let num_experts = req_usize(tc, "num_experts")?;
        let top_k_experts = if tc.get("top_k_experts").is_some() {
            req_usize(tc, "top_k_experts")?
        } else {
            req_usize(tc, "num_experts_per_tok")?
        };
        let moe_intermediate_size = req_usize(tc, "moe_intermediate_size")?;

        let layer_types: Vec<String> = match tc.get("layer_types") {
            None | Some(Value::Null) => vec!["full_attention".to_string(); num_hidden_layers],
            Some(Value::Array(arr)) => {
                let mut out = Vec::with_capacity(arr.len());
                for (idx, item) in arr.iter().enumerate() {
                    let s = item.as_str().ok_or_else(|| {
                        EmitError::Other(format!(
                            "Gemma4-MoE config layer_types[{idx}] must be a string"
                        ))
                    })?;
                    out.push(s.to_string());
                }
                out
            }
            Some(_) => {
                return Err(EmitError::Other(
                    "Gemma4-MoE config 'layer_types' must be an array of strings".into(),
                ));
            }
        };

        let mut sliding_rope_theta = 10_000.0;
        let mut full_rope_theta = 1_000_000.0;
        let mut full_partial_rotary_factor = 0.25;
        if let Some(rp) = tc.get("rope_parameters")
            && !rp.is_null()
        {
            if !rp.is_object() {
                return Err(EmitError::Other(
                    "Gemma4-MoE config 'rope_parameters' must be a JSON object".into(),
                ));
            }
            if let Some(sa) = rp.get("sliding_attention")
                && !sa.is_null()
            {
                if !sa.is_object() {
                    return Err(EmitError::Other(
                        "Gemma4-MoE config 'rope_parameters.sliding_attention' must be a JSON object"
                            .into(),
                    ));
                }
                if let Some(rt) = sa.get("rope_type")
                    && !rt.is_null()
                {
                    let rt_s = rt.as_str().ok_or_else(|| {
                        EmitError::Other(
                            "Gemma4-MoE config sliding_attention 'rope_type' must be a string"
                                .into(),
                        )
                    })?;
                    if rt_s != "default" {
                        return Err(EmitError::Other(format!(
                            "Gemma4-MoE config unsupported sliding_attention rope_type '{rt_s}' (expected 'default')"
                        )));
                    }
                }
                if let Some(pf) = sa.get("partial_rotary_factor")
                    && !pf.is_null()
                {
                    let f = pf.as_f64().ok_or_else(|| {
                        EmitError::Other(
                            "Gemma4-MoE config sliding_attention 'partial_rotary_factor' must be a number"
                                .into(),
                        )
                    })?;
                    if (f - 1.0).abs() > 1e-9 {
                        return Err(EmitError::Other(format!(
                            "Gemma4-MoE does not support sliding_attention partial_rotary_factor {f} != 1.0"
                        )));
                    }
                }
                sliding_rope_theta = opt_f64(sa, "rope_theta", 10_000.0)?;
            }
            if let Some(fa) = rp.get("full_attention")
                && !fa.is_null()
            {
                if !fa.is_object() {
                    return Err(EmitError::Other(
                        "Gemma4-MoE config 'rope_parameters.full_attention' must be a JSON object"
                            .into(),
                    ));
                }
                if let Some(rt) = fa.get("rope_type")
                    && !rt.is_null()
                {
                    let rt_s = rt.as_str().ok_or_else(|| {
                        EmitError::Other(
                            "Gemma4-MoE config full_attention 'rope_type' must be a string".into(),
                        )
                    })?;
                    if rt_s != "proportional" && rt_s != "default" {
                        return Err(EmitError::Other(format!(
                            "Gemma4-MoE config unsupported full_attention rope_type '{rt_s}' (expected 'proportional' or 'default')"
                        )));
                    }
                }
                full_rope_theta = opt_f64(fa, "rope_theta", 1_000_000.0)?;
                full_partial_rotary_factor = opt_f64(fa, "partial_rotary_factor", 0.25)?;
            }
        }

        let bos_token_id =
            match tc.get("bos_token_id").or_else(|| root.get("bos_token_id")) {
                None | Some(Value::Null) => None,
                Some(v) => Some(v.as_u64().and_then(|x| u32::try_from(x).ok()).ok_or_else(
                    || {
                        EmitError::Other(
                            "Gemma4-MoE config 'bos_token_id' must be a non-negative u32 integer"
                                .into(),
                        )
                    },
                )?),
            };

        let mut eos_set = BTreeSet::new();
        for v in [root.get("eos_token_id"), tc.get("eos_token_id")]
            .into_iter()
            .flatten()
        {
            parse_eos_token_ids(v, &mut eos_set)?;
        }
        let eos_token_ids: Vec<u32> = eos_set.into_iter().collect();

        let tie_word_embeddings = opt_bool(tc, Some(&root), "tie_word_embeddings", true)?;

        let model_name = root
            .get("_name_or_path")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(model_name_fallback)
            .to_string();

        let cfg = Self {
            base: Gemma4Config {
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
            },
            enable_moe_block,
            num_experts,
            top_k_experts,
            moe_intermediate_size,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Parse a Hugging Face `config.json` file (nested `text_config` or flat) for a Gemma 4 MoE
    /// model.
    pub fn from_hf_config_json(path: &Path, model_name_fallback: &str) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| EmitError::Other(format!("reading {}: {e}", path.display())))?;
        Self::from_hf_config_str(&raw, model_name_fallback)
    }

    /// Check that all dimensions, layer types, hyperparameters and derived sizes are valid and
    /// free of integer overflow.
    pub fn validate(&self) -> Result<()> {
        let b = &self.base;
        if !self.enable_moe_block {
            return Err(EmitError::Other(
                "Gemma4-MoE config requires enable_moe_block = true".into(),
            ));
        }
        if b.hidden_size_per_layer_input != 0 {
            return Err(EmitError::Other(format!(
                "Gemma4-MoE does not support per-layer input embeddings (hidden_size_per_layer_input={})",
                b.hidden_size_per_layer_input
            )));
        }
        if b.num_kv_shared_layers != 0 {
            return Err(EmitError::Other(format!(
                "Gemma4-MoE does not support KV-shared layers (num_kv_shared_layers={})",
                b.num_kv_shared_layers
            )));
        }
        if b.use_double_wide_mlp {
            return Err(EmitError::Other(
                "Gemma4-MoE does not support use_double_wide_mlp = true".into(),
            ));
        }
        if b.hidden_size == 0
            || b.intermediate_size == 0
            || b.num_hidden_layers == 0
            || b.num_attention_heads == 0
            || b.num_key_value_heads == 0
            || b.num_global_key_value_heads == 0
            || b.head_dim == 0
            || b.global_head_dim == 0
            || b.vocab_size == 0
            || b.max_position_embeddings == 0
            || self.num_experts == 0
            || self.top_k_experts == 0
            || self.moe_intermediate_size == 0
            || self.top_k_experts > self.num_experts
            || !b.num_attention_heads.is_multiple_of(b.num_key_value_heads)
            || !b
                .num_attention_heads
                .is_multiple_of(b.num_global_key_value_heads)
            || !b.head_dim.is_multiple_of(2)
            || !b.global_head_dim.is_multiple_of(2)
        {
            return Err(EmitError::Other(
                "invalid Gemma4-MoE model dimensions".into(),
            ));
        }
        if b.layer_types.len() != b.num_hidden_layers {
            return Err(EmitError::Other(format!(
                "Gemma4-MoE layer_types len {} != num_hidden_layers {}",
                b.layer_types.len(),
                b.num_hidden_layers
            )));
        }
        let mut has_sliding = false;
        for (l, kind) in b.layer_types.iter().enumerate() {
            match kind.as_str() {
                "sliding_attention" => has_sliding = true,
                "full_attention" => {}
                other => {
                    return Err(EmitError::Other(format!(
                        "Gemma4-MoE: unsupported layer_types[{l}] '{other}' (expected 'sliding_attention' or 'full_attention')"
                    )));
                }
            }
        }
        if has_sliding && b.sliding_window == 0 {
            return Err(EmitError::Other(
                "Gemma4-MoE: sliding_window must be positive when sliding_attention layers exist"
                    .into(),
            ));
        }
        for (name, value) in [
            ("sliding_rope_theta", b.sliding_rope_theta),
            ("full_rope_theta", b.full_rope_theta),
            ("rms_norm_eps", f64::from(b.rms_norm_eps)),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(EmitError::Other(format!(
                    "Gemma4-MoE: {name} must be finite and positive"
                )));
            }
        }
        if !b.full_partial_rotary_factor.is_finite()
            || b.full_partial_rotary_factor <= 0.0
            || b.full_partial_rotary_factor > 1.0
        {
            return Err(EmitError::Other(
                "Gemma4-MoE: full_partial_rotary_factor must be in (0, 1]".into(),
            ));
        }
        if !b.final_logit_softcapping.is_finite() || b.final_logit_softcapping < 0.0 {
            return Err(EmitError::Other(
                "Gemma4-MoE: final_logit_softcapping must be finite and nonnegative".into(),
            ));
        }

        // Checked arithmetic for every derived dimension and tensor size.
        checked_u32(b.hidden_size, "hidden_size")?;
        checked_u32(b.intermediate_size, "intermediate_size")?;
        checked_u32(b.vocab_size, "vocab_size")?;
        checked_u32(b.num_hidden_layers, "num_hidden_layers")?;
        checked_u32(b.num_attention_heads, "num_attention_heads")?;
        checked_u32(b.num_key_value_heads, "num_key_value_heads")?;
        checked_u32(b.num_global_key_value_heads, "num_global_key_value_heads")?;
        checked_u32(b.head_dim, "head_dim")?;
        checked_u32(b.global_head_dim, "global_head_dim")?;
        checked_u32(b.max_position_embeddings, "max_position_embeddings")?;
        checked_u32(self.num_experts, "num_experts")?;
        checked_u32(self.top_k_experts, "top_k_experts")?;
        checked_u32(self.moe_intermediate_size, "moe_intermediate_size")?;

        let vocab_h = checked_mul_usize(b.vocab_size, b.hidden_size, "embed_tokens")?;
        checked_mul_usize(vocab_h, 4, "embed_tokens f32 bytes")?;
        let inter_2 = checked_mul_usize(2, b.intermediate_size, "dense gate_up_proj")?;
        checked_mul_usize(inter_2, b.hidden_size, "dense gate_up_proj")?;
        let mi_2 = checked_mul_usize(2, self.moe_intermediate_size, "moe gate_up_proj")?;
        let gu_stride = checked_mul_usize(mi_2, b.hidden_size, "moe gate_up_proj")?;
        checked_mul_usize(self.num_experts, gu_stride, "experts.gate_up_proj")?;
        let dn_stride = checked_mul_usize(b.hidden_size, self.moe_intermediate_size, "moe down")?;
        checked_mul_usize(self.num_experts, dn_stride, "experts.down_proj")?;
        checked_mul_usize(self.num_experts, b.hidden_size, "router.proj")?;
        let up_k_pad = checked_next_multiple_of_128(b.hidden_size, "up_bank.k")?;
        let down_k_pad = checked_next_multiple_of_128(self.moe_intermediate_size, "down_bank.k")?;
        checked_u32(
            checked_mul_usize(2, up_k_pad, "W6 up_bank")?,
            "2 * up_bank.k",
        )?;
        checked_u32(
            checked_mul_usize(2, down_k_pad, "W6 down_bank")?,
            "2 * down_bank.k",
        )?;
        checked_mul_usize(mi_2, up_k_pad, "padded moe gate_up_proj")?;
        checked_mul_usize(b.hidden_size, down_k_pad, "padded moe down_proj")?;

        for (tag, hd, n_kv) in [
            ("sliding", b.head_dim, b.num_key_value_heads),
            ("full", b.global_head_dim, b.num_global_key_value_heads),
        ] {
            let q_dim = checked_mul_usize(b.num_attention_heads, hd, tag)?;
            let kv_dim = checked_mul_usize(n_kv, hd, tag)?;
            let two_kv = checked_mul_usize(2, kv_dim, tag)?;
            let qkv_dim = checked_add_usize(q_dim, two_kv, tag)?;
            checked_u32(qkv_dim, "qkv_dim")?;
            checked_mul_usize(qkv_dim, b.hidden_size, "qkv_proj")?;
        }
        Ok(())
    }

    fn layers_to_emit(&self, opts: &CompileLlmOptions) -> usize {
        opts.max_layers
            .unwrap_or(self.base.num_hidden_layers)
            .min(self.base.num_hidden_layers)
    }

    // Projection shapes are in [output channels, input channels] order.
    fn layer_projections(&self, l: usize, fused: bool) -> Vec<(&'static str, [usize; 2])> {
        let b = &self.base;
        let h = b.hidden_size;
        let q_dim = b.layer_q_dim(l);
        let kv_dim = b.layer_kv_dim(l);
        let inter = b.layer_intermediate_size(l);
        let mi = self.moe_intermediate_size;
        let mut projs = Vec::new();
        if b.layer_k_eq_v(l) {
            if fused {
                projs.push(("qk_proj", [q_dim + kv_dim, h]));
            } else {
                projs.extend([("q_proj", [q_dim, h]), ("k_proj", [kv_dim, h])]);
            }
        } else if fused {
            projs.push(("qkv_proj", [q_dim + 2 * kv_dim, h]));
        } else {
            projs.extend([
                ("q_proj", [q_dim, h]),
                ("k_proj", [kv_dim, h]),
                ("v_proj", [kv_dim, h]),
            ]);
        }
        projs.push(("o_proj", [h, q_dim]));
        if fused {
            projs.push(("gate_up_proj", [2 * inter, h]));
        } else {
            projs.extend([("gate_proj", [inter, h]), ("up_proj", [inter, h])]);
        }
        projs.extend([
            ("down_proj", [h, inter]),
            ("moe_gate_up_proj", [2 * mi, h]),
            ("moe_down_proj", [h, mi]),
        ]);
        projs
    }

    /// Returns `true` iff at least one projection emitted for this Gemma 4 MoE model under `opts`
    /// (honoring `max_layers`, `fuse_qkv_mlp`, and `attention_k_eq_v`) uses 16-bit input or output
    /// activations.
    pub fn emits_any_a16(&self, opts: &CompileLlmOptions) -> bool {
        let uses_a16 = |role| {
            let (input, output) = opts.effective_act_bits_for(role);
            input == 16 || output == 16
        };
        uses_a16("lm_head")
            || (0..self.layers_to_emit(opts)).any(|l| {
                self.layer_projections(l, opts.fuse_qkv_mlp)
                    .into_iter()
                    .any(|(role, _)| uses_a16(role))
            })
    }

    /// Tiny synthetic 2-layer Gemma 4 MoE (1 sliding + 1 full with `attention_k_eq_v = true`,
    /// `H = 256`, dense `I = 256`, 8 experts of `I_moe = 256` -> `up_bank` 512 x 256 and
    /// `down_bank` 256 x 256, top-2, tied embeddings, softcap 30).
    pub fn synthetic_tiny() -> Self {
        Self {
            base: Gemma4Config {
                model_name: "synthetic-gemma4-moe-tiny".to_string(),
                model_type: "gemma4_text".to_string(),
                weight_prefix: "model.language_model.".to_string(),
                hidden_size: 256,
                intermediate_size: 256,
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
                vocab_size: 256,
                vocab_size_per_layer_input: 256,
                max_position_embeddings: 2048,
                sliding_rope_theta: 10_000.0,
                full_rope_theta: 1_000_000.0,
                full_partial_rotary_factor: 0.25,
                rms_norm_eps: 1e-6,
                final_logit_softcapping: 30.0,
                bos_token_id: Some(2),
                eos_token_ids: vec![1, 106],
                tie_word_embeddings: true,
            },
            enable_moe_block: true,
            num_experts: 8,
            top_k_experts: 2,
            moe_intermediate_size: 256,
        }
    }
}

/// Detect whether a Hugging Face `config.json` describes a Gemma 4 MoE model (`model_type`
/// `"gemma4"` or `"gemma4_text"` with `enable_moe_block: true`).
pub fn is_gemma4_moe_config_json(path: &Path) -> bool {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return false;
    };
    let Ok(root) = serde_json::from_str::<Value>(&raw) else {
        return false;
    };
    let enable_moe_block = root
        .get("enable_moe_block")
        .filter(|v| !v.is_null())
        .or_else(|| {
            root.get("text_config")
                .and_then(|t| t.get("enable_moe_block"))
        })
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if !enable_moe_block {
        return false;
    }
    let mt_top = root
        .get("model_type")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let mt_txt = root
        .get("text_config")
        .and_then(|t| t.get("model_type"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    matches!(mt_top.as_str(), "gemma4" | "gemma4_text")
        || matches!(mt_txt.as_str(), "gemma4" | "gemma4_text")
}

// ============================================================================
// Weight Source Trait, Streaming Safetensors Reader, and Synthetic Model
// ============================================================================

#[derive(Clone, Copy)]
enum FloatDtype {
    Bf16,
    F16,
    F32,
}

impl FloatDtype {
    fn parse(dtype: &str, name: &str) -> Result<Self> {
        match dtype {
            "BF16" => Ok(Self::Bf16),
            "F16" => Ok(Self::F16),
            "F32" => Ok(Self::F32),
            other => Err(EmitError::Other(format!(
                "unsupported safetensors dtype '{other}' for tensor '{name}'"
            ))),
        }
    }

    const fn elem_bytes(self) -> usize {
        match self {
            Self::Bf16 | Self::F16 => 2,
            Self::F32 => 4,
        }
    }

    fn decode_slice(self, raw: &[u8], dst: &mut [f32], name: &str) -> Result<()> {
        let expected_bytes = dst
            .len()
            .checked_mul(self.elem_bytes())
            .ok_or_else(|| EmitError::Other(format!("{name}: byte length overflow")))?;
        if raw.len() != expected_bytes {
            return Err(EmitError::Other(format!(
                "{name}: raw byte len {} != expected {expected_bytes}",
                raw.len()
            )));
        }
        match self {
            Self::Bf16 => {
                for (d, b) in dst.iter_mut().zip(raw.as_chunks::<2>().0) {
                    *d = bf16_to_f32(u16::from_le_bytes(*b));
                }
            }
            Self::F16 => {
                for (d, b) in dst.iter_mut().zip(raw.as_chunks::<2>().0) {
                    *d = f16_to_f32(u16::from_le_bytes(*b));
                }
            }
            Self::F32 => {
                for (d, b) in dst.iter_mut().zip(raw.as_chunks::<4>().0) {
                    *d = f32::from_le_bytes(*b);
                }
            }
        }
        Ok(())
    }
}

/// Weight source abstraction for Gemma 4 MoE checkpoints (streaming safetensors or synthetic).
pub trait Gemma4MoEWeightSource: Send + Sync {
    fn config(&self) -> &Gemma4MoEConfig;
    fn tensor_shape(&self, rel_name: &str) -> Option<&[usize]>;
    fn read_tensor_f32(&self, rel_name: &str) -> Result<(Vec<usize>, Vec<f32>)>;

    fn has_tensor(&self, rel_name: &str) -> bool {
        self.tensor_shape(rel_name).is_some()
    }

    /// Validate dtype, byte length, and backing storage bounds without reading tensor values.
    fn check_tensor_metadata(&self, _rel_name: &str) -> Result<()> {
        Ok(())
    }

    /// Read a tensor and verify both its shape and element count.
    fn read_tensor_shaped(&self, rel_name: &str, expected: &[usize]) -> Result<Vec<f32>> {
        let (shape, data) = self.read_tensor_f32(rel_name)?;
        check_shape(rel_name, &shape, expected)?;
        let expected_len = checked_numel(expected, rel_name)?;
        check_shape(rel_name, &[data.len()], &[expected_len])?;
        Ok(data)
    }

    /// Read specific rows `[row_idx]` from a 2D `[n_rows, row_cols]` tensor.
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
        let expected_len = checked_numel(&shape, rel_name)?;
        check_shape(rel_name, &[data.len()], &[expected_len])?;
        let mut out = Vec::with_capacity(row_indices.len());
        for &r in row_indices {
            if r >= n_rows {
                return Err(EmitError::Other(format!(
                    "row index {r} out of range for '{rel_name}' with {n_rows} rows"
                )));
            }
            out.push(data[r * cols..(r + 1) * cols].to_vec());
        }
        Ok((cols, out))
    }

    /// Stream-quantize a 2D `[n_rows, full_cols]` tensor to symmetric `Q8` keeping the first
    /// `keep_cols` columns per row, with one `f32` scale per `group_cols` block.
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
        if group_cols == 0
            || keep_cols == 0
            || keep_cols > full_cols
            || !keep_cols.is_multiple_of(group_cols)
        {
            return Err(EmitError::Other(format!(
                "invalid keep_cols={keep_cols} / group_cols={group_cols} for '{rel_name}' shape {shape:?}"
            )));
        }
        let expected_len = checked_numel(&shape, rel_name)?;
        check_shape(rel_name, &[data.len()], &[expected_len])?;
        let groups_per_row = keep_cols / group_cols;
        let q8_len = checked_mul_usize(n_rows, keep_cols, rel_name)?;
        let sc_len = checked_mul_usize(n_rows, groups_per_row, rel_name)?;
        let mut q8 = vec![0u8; q8_len];
        let mut scales = vec![0.0f32; sc_len];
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

    /// Read `[2 * moe_intermediate_size, hidden_size]` row-major `gate_up` weight for expert `e`
    /// of layer `l` (first half `gate`, second half `up`).
    fn read_expert_gate_up(&self, l: usize, e: usize) -> Result<Vec<f32>> {
        let cfg = self.config();
        let h = cfg.base.hidden_size;
        let mi = cfg.moe_intermediate_size;
        let key = format!("layers.{l}.experts.gate_up_proj");
        if e >= cfg.num_experts {
            return Err(EmitError::Other(format!(
                "layer {l} expert {e} >= num_experts {}",
                cfg.num_experts
            )));
        }
        let (shape, all) = self.read_tensor_f32(&key)?;
        let stride = checked_mul_usize(2 * mi, h, &key)?;
        let total = checked_mul_usize(cfg.num_experts, stride, &key)?;
        check_shape(&key, &[all.len()], &[total])?;
        let slice = &all[e * stride..(e + 1) * stride];
        if shape == [cfg.num_experts, 2 * mi, h] {
            Ok(slice.to_vec())
        } else if shape == [cfg.num_experts, h, 2 * mi] {
            let mut out = vec![0.0f32; stride];
            for col in 0..h {
                for r in 0..(2 * mi) {
                    out[r * h + col] = slice[col * (2 * mi) + r];
                }
            }
            Ok(out)
        } else {
            Err(EmitError::Other(format!(
                "{key}: shape {shape:?}, expected [{}, {}, {h}] or [{}, {h}, {}]",
                cfg.num_experts,
                2 * mi,
                cfg.num_experts,
                2 * mi
            )))
        }
    }

    /// Read `[hidden_size, moe_intermediate_size]` row-major `down` weight for expert `e` of
    /// layer `l`.
    fn read_expert_down(&self, l: usize, e: usize) -> Result<Vec<f32>> {
        let cfg = self.config();
        let h = cfg.base.hidden_size;
        let mi = cfg.moe_intermediate_size;
        let key = format!("layers.{l}.experts.down_proj");
        if e >= cfg.num_experts {
            return Err(EmitError::Other(format!(
                "layer {l} expert {e} >= num_experts {}",
                cfg.num_experts
            )));
        }
        let (shape, all) = self.read_tensor_f32(&key)?;
        let stride = checked_mul_usize(h, mi, &key)?;
        let total = checked_mul_usize(cfg.num_experts, stride, &key)?;
        check_shape(&key, &[all.len()], &[total])?;
        let slice = &all[e * stride..(e + 1) * stride];
        if shape == [cfg.num_experts, h, mi] {
            Ok(slice.to_vec())
        } else if shape == [cfg.num_experts, mi, h] {
            let mut out = vec![0.0f32; stride];
            for col in 0..mi {
                for r in 0..h {
                    out[r * mi + col] = slice[col * h + r];
                }
            }
            Ok(out)
        } else {
            Err(EmitError::Other(format!(
                "{key}: shape {shape:?}, expected [{}, {h}, {mi}] or [{}, {mi}, {h}]",
                cfg.num_experts, cfg.num_experts
            )))
        }
    }

    fn read_optional_file(&self, _filename: &str) -> Result<Option<Vec<u8>>> {
        Ok(None)
    }
}

/// Streaming Hugging Face safetensors reader for Gemma 4 MoE checkpoints.
pub struct Gemma4MoESafetensorsDir {
    dir: PathBuf,
    config: Gemma4MoEConfig,
    index: HashMap<String, SafetensorEntry>,
    shard_lens: HashMap<PathBuf, u64>,
}

impl Gemma4MoESafetensorsDir {
    pub fn open(dir: &Path) -> Result<Self> {
        let fallback_name = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("gemma4-moe-model");
        let mut config =
            Gemma4MoEConfig::from_hf_config_json(&dir.join("config.json"), fallback_name)?;
        let index = index_safetensors_dir(dir)?;

        let mut shard_lens = HashMap::new();
        for ent in index.values() {
            if !shard_lens.contains_key(&ent.file_path) {
                let len = std::fs::metadata(&ent.file_path)
                    .map_err(|e| {
                        EmitError::Other(format!(
                            "reading metadata {}: {e}",
                            ent.file_path.display()
                        ))
                    })?
                    .len();
                shard_lens.insert(ent.file_path.clone(), len);
            }
        }

        if index.contains_key("model.language_model.embed_tokens.weight") {
            config.base.weight_prefix = "model.language_model.".to_string();
        } else if index.contains_key("model.embed_tokens.weight") {
            config.base.weight_prefix = "model.".to_string();
        }

        Ok(Self {
            dir: dir.to_path_buf(),
            config,
            index,
            shard_lens,
        })
    }

    fn resolve_entry(&self, rel_name: &str) -> Result<&SafetensorEntry> {
        if let Some(e) = self.index.get(rel_name) {
            return Ok(e);
        }
        let prefixed = format!("{}{rel_name}", self.config.base.weight_prefix);
        self.index.get(&prefixed).ok_or_else(|| {
            EmitError::Other(format!(
                "tensor '{rel_name}' (or '{prefixed}') not found in safetensors"
            ))
        })
    }

    fn validate_entry(&self, name: &str, ent: &SafetensorEntry) -> Result<FloatDtype> {
        let dtype = FloatDtype::parse(&ent.dtype, name)?;
        let numel = checked_numel(&ent.shape, name)?;
        let expected_bytes = checked_mul_usize(numel, dtype.elem_bytes(), name)?;
        if ent.byte_len != expected_bytes {
            return Err(EmitError::Other(format!(
                "{name}: safetensors byte_len {} != expected {expected_bytes} for shape {:?} ({})",
                ent.byte_len, ent.shape, ent.dtype
            )));
        }
        let shard_len = self
            .shard_lens
            .get(&ent.file_path)
            .copied()
            .ok_or_else(|| {
                EmitError::Other(format!(
                    "{name}: missing shard file metadata for {}",
                    ent.file_path.display()
                ))
            })?;
        let end = ent
            .data_start
            .checked_add(ent.byte_len as u64)
            .ok_or_else(|| EmitError::Other(format!("{name}: safetensors offset overflow")))?;
        if end > shard_len {
            return Err(EmitError::Other(format!(
                "{name}: safetensors slice {}..{end} exceeds truncated shard {} ({shard_len} bytes)",
                ent.data_start,
                ent.file_path.display()
            )));
        }
        Ok(dtype)
    }

    fn read_entry_slice_f32(
        &self,
        name: &str,
        ent: &SafetensorEntry,
        elem_offset: usize,
        elem_count: usize,
    ) -> Result<Vec<f32>> {
        let dtype = self.validate_entry(name, ent)?;
        let elem_bytes = dtype.elem_bytes();
        let byte_off = (elem_offset as u64)
            .checked_mul(elem_bytes as u64)
            .ok_or_else(|| EmitError::Other(format!("{name}: slice offset overflow")))?;
        let byte_len = checked_mul_usize(elem_count, elem_bytes, name)?;
        let slice_end = byte_off
            .checked_add(byte_len as u64)
            .ok_or_else(|| EmitError::Other(format!("{name}: slice end overflow")))?;
        if slice_end > ent.byte_len as u64 {
            return Err(EmitError::Other(format!(
                "{name}: slice {byte_off}..{slice_end} exceeds tensor byte_len {}",
                ent.byte_len
            )));
        }
        let file_off = ent
            .data_start
            .checked_add(byte_off)
            .ok_or_else(|| EmitError::Other(format!("{name}: file offset overflow")))?;
        let mut f = File::open(&ent.file_path)
            .map_err(|e| EmitError::Other(format!("opening {}: {e}", ent.file_path.display())))?;
        f.seek(SeekFrom::Start(file_off))
            .map_err(|e| EmitError::Other(format!("seeking tensor slice '{name}': {e}")))?;
        let mut raw = vec![0u8; byte_len];
        f.read_exact(&mut raw)
            .map_err(|e| EmitError::Other(format!("reading tensor slice '{name}': {e}")))?;
        let mut out = vec![0.0f32; elem_count];
        dtype.decode_slice(&raw, &mut out, name)?;
        Ok(out)
    }
}

impl Gemma4MoEWeightSource for Gemma4MoESafetensorsDir {
    fn config(&self) -> &Gemma4MoEConfig {
        &self.config
    }

    fn tensor_shape(&self, rel_name: &str) -> Option<&[usize]> {
        self.resolve_entry(rel_name)
            .ok()
            .map(|e| e.shape.as_slice())
    }

    fn check_tensor_metadata(&self, rel_name: &str) -> Result<()> {
        let ent = self.resolve_entry(rel_name)?;
        self.validate_entry(rel_name, ent)?;
        Ok(())
    }

    fn read_tensor_f32(&self, rel_name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let ent = self.resolve_entry(rel_name)?;
        self.validate_entry(rel_name, ent)?;
        ent.read_f32(rel_name)
    }

    fn read_rows_f32(
        &self,
        rel_name: &str,
        row_indices: &[usize],
    ) -> Result<(usize, Vec<Vec<f32>>)> {
        let ent = self.resolve_entry(rel_name)?;
        let dtype = self.validate_entry(rel_name, ent)?;
        if ent.shape.len() != 2 {
            return Err(EmitError::Other(format!(
                "expected 2D tensor for '{rel_name}', got {:?}",
                ent.shape
            )));
        }
        let n_rows = ent.shape[0];
        let cols = ent.shape[1];
        let row_bytes = checked_mul_usize(cols, dtype.elem_bytes(), rel_name)?;

        let mut f = File::open(&ent.file_path)
            .map_err(|e| EmitError::Other(format!("opening {}: {e}", ent.file_path.display())))?;
        let mut raw = vec![0u8; row_bytes];
        let mut out = Vec::with_capacity(row_indices.len());
        for &r in row_indices {
            if r >= n_rows {
                return Err(EmitError::Other(format!(
                    "row index {r} out of range for '{rel_name}' with {n_rows} rows"
                )));
            }
            let off = ent
                .data_start
                .checked_add((r as u64) * (row_bytes as u64))
                .ok_or_else(|| EmitError::Other(format!("{rel_name}: row offset overflow")))?;
            f.seek(SeekFrom::Start(off))
                .map_err(|e| EmitError::Other(format!("seeking row {r} of '{rel_name}': {e}")))?;
            f.read_exact(&mut raw)
                .map_err(|e| EmitError::Other(format!("reading row {r} of '{rel_name}': {e}")))?;
            let mut row = vec![0.0f32; cols];
            dtype.decode_slice(&raw, &mut row, rel_name)?;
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
        let ent = self.resolve_entry(rel_name)?;
        let dtype = self.validate_entry(rel_name, ent)?;
        if ent.shape.len() != 2 {
            return Err(EmitError::Other(format!(
                "expected 2D tensor for '{rel_name}', got {:?}",
                ent.shape
            )));
        }
        let n_rows = ent.shape[0];
        let full_cols = ent.shape[1];
        if group_cols == 0
            || keep_cols == 0
            || keep_cols > full_cols
            || !keep_cols.is_multiple_of(group_cols)
        {
            return Err(EmitError::Other(format!(
                "invalid keep_cols={keep_cols} / group_cols={group_cols} for '{rel_name}' shape {:?}",
                ent.shape
            )));
        }
        let elem_bytes = dtype.elem_bytes();
        let row_bytes = checked_mul_usize(full_cols, elem_bytes, rel_name)?;
        let keep_bytes = checked_mul_usize(keep_cols, elem_bytes, rel_name)?;
        let groups_per_row = keep_cols / group_cols;
        let q8_len = checked_mul_usize(n_rows, keep_cols, rel_name)?;
        let sc_len = checked_mul_usize(n_rows, groups_per_row, rel_name)?;

        let mut f = File::open(&ent.file_path)
            .map_err(|e| EmitError::Other(format!("opening {}: {e}", ent.file_path.display())))?;
        f.seek(SeekFrom::Start(ent.data_start))
            .map_err(|e| EmitError::Other(format!("seeking '{rel_name}': {e}")))?;

        let mut q8 = vec![0u8; q8_len];
        let mut scales = vec![0.0f32; sc_len];

        let batch_rows = 4096usize.min(n_rows.max(1));
        let mut raw_buf = vec![0u8; checked_mul_usize(batch_rows, row_bytes, rel_name)?];
        let mut row_cursor = 0usize;
        while row_cursor < n_rows {
            let take = (n_rows - row_cursor).min(batch_rows);
            let slice_bytes = take * row_bytes;
            f.read_exact(&mut raw_buf[..slice_bytes])
                .map_err(|e| EmitError::Other(format!("streaming '{rel_name}': {e}")))?;
            let q_slice = &mut q8[row_cursor * keep_cols..(row_cursor + take) * keep_cols];
            let s_slice =
                &mut scales[row_cursor * groups_per_row..(row_cursor + take) * groups_per_row];
            let raw_view = &raw_buf[..slice_bytes];
            q_slice
                .par_chunks_mut(keep_cols)
                .zip(s_slice.par_chunks_mut(groups_per_row))
                .enumerate()
                .try_for_each(|(bi, (q_dst, s_dst))| -> Result<()> {
                    let row_raw = &raw_view[bi * row_bytes..bi * row_bytes + keep_bytes];
                    let mut tmp = vec![0.0f32; keep_cols];
                    dtype.decode_slice(row_raw, &mut tmp, rel_name)?;
                    quantize_row_q8_groups(&tmp, group_cols, q_dst, s_dst);
                    Ok(())
                })?;
            row_cursor += take;
        }
        Ok((q8, scales, vec![n_rows as u64, keep_cols as u64]))
    }

    fn read_expert_gate_up(&self, l: usize, e: usize) -> Result<Vec<f32>> {
        let key = format!("layers.{l}.experts.gate_up_proj");
        let ent = self.resolve_entry(&key)?;
        let h = self.config.base.hidden_size;
        let mi = self.config.moe_intermediate_size;
        if e >= self.config.num_experts {
            return Err(EmitError::Other(format!(
                "layer {l} expert {e} >= num_experts {}",
                self.config.num_experts
            )));
        }
        let stride = checked_mul_usize(2 * mi, h, &key)?;
        let elem_off = checked_mul_usize(e, stride, &key)?;
        if ent.shape == [self.config.num_experts, 2 * mi, h] {
            self.read_entry_slice_f32(&key, ent, elem_off, stride)
        } else if ent.shape == [self.config.num_experts, h, 2 * mi] {
            let slice = self.read_entry_slice_f32(&key, ent, elem_off, stride)?;
            let mut out = vec![0.0f32; stride];
            for col in 0..h {
                for r in 0..(2 * mi) {
                    out[r * h + col] = slice[col * (2 * mi) + r];
                }
            }
            Ok(out)
        } else {
            Err(EmitError::Other(format!(
                "{key}: shape {:?}, expected [{}, {}, {h}] or [{}, {h}, {}]",
                ent.shape,
                self.config.num_experts,
                2 * mi,
                self.config.num_experts,
                2 * mi
            )))
        }
    }

    fn read_expert_down(&self, l: usize, e: usize) -> Result<Vec<f32>> {
        let key = format!("layers.{l}.experts.down_proj");
        let ent = self.resolve_entry(&key)?;
        let h = self.config.base.hidden_size;
        let mi = self.config.moe_intermediate_size;
        if e >= self.config.num_experts {
            return Err(EmitError::Other(format!(
                "layer {l} expert {e} >= num_experts {}",
                self.config.num_experts
            )));
        }
        let stride = checked_mul_usize(h, mi, &key)?;
        let elem_off = checked_mul_usize(e, stride, &key)?;
        if ent.shape == [self.config.num_experts, h, mi] {
            self.read_entry_slice_f32(&key, ent, elem_off, stride)
        } else if ent.shape == [self.config.num_experts, mi, h] {
            let slice = self.read_entry_slice_f32(&key, ent, elem_off, stride)?;
            let mut out = vec![0.0f32; stride];
            for col in 0..mi {
                for r in 0..h {
                    out[r * mi + col] = slice[col * h + r];
                }
            }
            Ok(out)
        } else {
            Err(EmitError::Other(format!(
                "{key}: shape {:?}, expected [{}, {h}, {mi}] or [{}, {mi}, {h}]",
                ent.shape, self.config.num_experts, self.config.num_experts
            )))
        }
    }

    fn read_optional_file(&self, filename: &str) -> Result<Option<Vec<u8>>> {
        let path = self.dir.join(filename);
        match std::fs::read(&path) {
            Ok(raw) => Ok(Some(raw)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(EmitError::Other(format!("reading {}: {e}", path.display()))),
        }
    }
}

/// Deterministic in-memory synthetic Gemma 4 MoE model for unit tests and parity verification.
pub struct SyntheticGemma4MoEModel {
    pub config: Gemma4MoEConfig,
    tensors: HashMap<String, (Vec<usize>, Vec<f32>)>,
    pub optional_files: BTreeMap<String, Vec<u8>>,
}

impl SyntheticGemma4MoEModel {
    pub fn generate(config: Gemma4MoEConfig, seed: u64) -> Self {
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

        let base = &config.base;
        let h = base.hidden_size;
        let l_cnt = base.num_hidden_layers;
        let e_cnt = config.num_experts;
        let mi = config.moe_intermediate_size;
        let mut tensors = HashMap::new();

        tensors.insert(
            "embed_tokens.weight".to_string(),
            make_mat_s(&mut state, base.vocab_size, h, 0.08),
        );
        tensors.insert("norm.weight".to_string(), make_norm_s(&mut state, h));
        if !base.tie_word_embeddings {
            tensors.insert(
                "lm_head.weight".to_string(),
                make_mat_s(&mut state, base.vocab_size, h, 0.08),
            );
        }

        let s_h = (1.0 / (h as f32).sqrt()) * 0.6;
        let s_mi = (1.0 / (mi as f32).sqrt()) * 0.5;
        for l in 0..l_cnt {
            let q_dim = base.layer_q_dim(l);
            let kv_dim = base.layer_kv_dim(l);
            let hd = base.layer_head_dim(l);
            let inter = base.layer_intermediate_size(l);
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
            tensors.insert(
                format!("layers.{l}.self_attn.k_proj.weight"),
                make_mat_s(&mut state, kv_dim, h, s_h),
            );
            tensors.insert(
                format!("layers.{l}.self_attn.k_norm.weight"),
                make_norm_s(&mut state, hd),
            );
            if !base.layer_k_eq_v(l) {
                tensors.insert(
                    format!("layers.{l}.self_attn.v_proj.weight"),
                    make_mat_s(&mut state, kv_dim, h, s_h),
                );
            }
            tensors.insert(
                format!("layers.{l}.self_attn.o_proj.weight"),
                make_mat_s(&mut state, h, q_dim, s_q),
            );
            tensors.insert(
                format!("layers.{l}.post_attention_layernorm.weight"),
                make_norm_s(&mut state, h),
            );

            // Dense MLP branch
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
                format!("layers.{l}.post_feedforward_layernorm_1.weight"),
                make_norm_s(&mut state, h),
            );

            // MoE branch
            tensors.insert(
                format!("layers.{l}.router.proj.weight"),
                make_mat_s(&mut state, e_cnt, h, s_h * 1.5),
            );
            tensors.insert(
                format!("layers.{l}.router.scale"),
                make_norm_s(&mut state, h),
            );
            tensors.insert(
                format!("layers.{l}.router.per_expert_scale"),
                make_norm_s(&mut state, e_cnt),
            );
            tensors.insert(
                format!("layers.{l}.pre_feedforward_layernorm_2.weight"),
                make_norm_s(&mut state, h),
            );
            let mut gu_3d = Vec::with_capacity(e_cnt * 2 * mi * h);
            for _ in 0..(e_cnt * 2 * mi * h) {
                gu_3d.push(next_f32(&mut state, s_h * 0.8));
            }
            tensors.insert(
                format!("layers.{l}.experts.gate_up_proj"),
                (vec![e_cnt, 2 * mi, h], gu_3d),
            );
            let mut dn_3d = Vec::with_capacity(e_cnt * h * mi);
            for _ in 0..(e_cnt * h * mi) {
                dn_3d.push(next_f32(&mut state, s_mi));
            }
            tensors.insert(
                format!("layers.{l}.experts.down_proj"),
                (vec![e_cnt, h, mi], dn_3d),
            );
            tensors.insert(
                format!("layers.{l}.post_feedforward_layernorm_2.weight"),
                make_norm_s(&mut state, h),
            );

            tensors.insert(
                format!("layers.{l}.post_feedforward_layernorm.weight"),
                make_norm_s(&mut state, h),
            );
            tensors.insert(format!("layers.{l}.layer_scalar"), (vec![1], vec![0.95]));
        }

        Self {
            config,
            tensors,
            optional_files: BTreeMap::new(),
        }
    }
}

impl Gemma4MoEWeightSource for SyntheticGemma4MoEModel {
    fn config(&self) -> &Gemma4MoEConfig {
        &self.config
    }

    fn tensor_shape(&self, rel_name: &str) -> Option<&[usize]> {
        self.tensors.get(rel_name).map(|(s, _)| s.as_slice())
    }

    fn read_tensor_f32(&self, rel_name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        self.tensors.get(rel_name).cloned().ok_or_else(|| {
            EmitError::Other(format!("synthetic Gemma4MoE tensor '{rel_name}' missing"))
        })
    }

    fn read_expert_gate_up(&self, l: usize, e: usize) -> Result<Vec<f32>> {
        let h = self.config.base.hidden_size;
        let mi = self.config.moe_intermediate_size;
        let key = format!("layers.{l}.experts.gate_up_proj");
        if e >= self.config.num_experts {
            return Err(EmitError::Other(format!(
                "layer {l} expert {e} >= num_experts {}",
                self.config.num_experts
            )));
        }
        let (shape, all) = self
            .tensors
            .get(&key)
            .ok_or_else(|| EmitError::Other(format!("synthetic tensor '{key}' missing")))?;
        let stride = checked_mul_usize(2 * mi, h, &key)?;
        let total = checked_mul_usize(self.config.num_experts, stride, &key)?;
        check_shape(&key, &[all.len()], &[total])?;
        let slice = &all[e * stride..(e + 1) * stride];
        if shape.as_slice() == [self.config.num_experts, 2 * mi, h] {
            Ok(slice.to_vec())
        } else if shape.as_slice() == [self.config.num_experts, h, 2 * mi] {
            let mut out = vec![0.0f32; stride];
            for col in 0..h {
                for r in 0..(2 * mi) {
                    out[r * h + col] = slice[col * (2 * mi) + r];
                }
            }
            Ok(out)
        } else {
            Err(EmitError::Other(format!(
                "{key}: shape {shape:?}, expected [{}, {}, {h}] or [{}, {h}, {}]",
                self.config.num_experts,
                2 * mi,
                self.config.num_experts,
                2 * mi
            )))
        }
    }

    fn read_expert_down(&self, l: usize, e: usize) -> Result<Vec<f32>> {
        let h = self.config.base.hidden_size;
        let mi = self.config.moe_intermediate_size;
        let key = format!("layers.{l}.experts.down_proj");
        if e >= self.config.num_experts {
            return Err(EmitError::Other(format!(
                "layer {l} expert {e} >= num_experts {}",
                self.config.num_experts
            )));
        }
        let (shape, all) = self
            .tensors
            .get(&key)
            .ok_or_else(|| EmitError::Other(format!("synthetic tensor '{key}' missing")))?;
        let stride = checked_mul_usize(h, mi, &key)?;
        let total = checked_mul_usize(self.config.num_experts, stride, &key)?;
        check_shape(&key, &[all.len()], &[total])?;
        let slice = &all[e * stride..(e + 1) * stride];
        if shape.as_slice() == [self.config.num_experts, h, mi] {
            Ok(slice.to_vec())
        } else if shape.as_slice() == [self.config.num_experts, mi, h] {
            let mut out = vec![0.0f32; stride];
            for col in 0..mi {
                for r in 0..h {
                    out[r * mi + col] = slice[col * h + r];
                }
            }
            Ok(out)
        } else {
            Err(EmitError::Other(format!(
                "{key}: shape {shape:?}, expected [{}, {h}, {mi}] or [{}, {mi}, {h}]",
                self.config.num_experts, self.config.num_experts
            )))
        }
    }

    fn read_optional_file(&self, filename: &str) -> Result<Option<Vec<u8>>> {
        Ok(self.optional_files.get(filename).cloned())
    }
}

// ============================================================================
// Option, Plan, and Checkpoint Validation
// ============================================================================

fn read_layer_scalar<S: Gemma4MoEWeightSource + ?Sized>(src: &S, l: usize) -> Result<f32> {
    let key = format!("layers.{l}.layer_scalar");
    let (shape, vals) = src.read_tensor_f32(&key)?;
    if shape != [1] && !shape.is_empty() {
        return Err(EmitError::Other(format!(
            "{key}: shape {shape:?}, expected [1] or []"
        )));
    }
    check_shape(&key, &[vals.len()], &[1])?;
    Ok(vals[0])
}

/// Check that the requested options can be applied to Gemma 4 MoE projections.
fn validate_gemma4_moe_options(opts: &CompileLlmOptions) -> Result<()> {
    opts.reject_prefill_rows("Gemma4-MoE")?;
    if !matches!(opts.n40_version, 7 | 8) {
        return Err(EmitError::Other(
            "Gemma4-MoE --n40-version must be 7 or 8".into(),
        ));
    }
    if !matches!(opts.knobs.in_act_bits, 8 | 16) || !matches!(opts.knobs.out_act_bits, 8 | 16) {
        return Err(EmitError::Other(
            "Gemma4-MoE activation widths must be 8 or 16".into(),
        ));
    }
    if opts.max_layers == Some(0) {
        return Err(EmitError::Other(
            "Gemma4-MoE --max-layers must be positive".into(),
        ));
    }
    if opts.prefill_batch == 1 || opts.prefill_batch > 1024 {
        return Err(EmitError::Other(format!(
            "Gemma4-MoE --prefill-batch {} must be 0 or in 2..=1024",
            opts.prefill_batch
        )));
    }
    if matches!(opts.weight_method, WeightQuantMethod::SmoothQuant { .. })
        || opts.smooth_alpha.is_some()
    {
        return Err(EmitError::Other(
            "Gemma4-MoE does not support --weights smoothquant or --smooth-alpha".into(),
        ));
    }
    if opts.imatrix.is_some() || opts.calib_prior_lambda.is_some() {
        return Err(EmitError::Other(
            "Gemma4-MoE does not support --imatrix or --imatrix-lambda".into(),
        ));
    }
    if matches!(opts.core_mode, CoreMode::Multi | CoreMode::All) {
        return Err(EmitError::Other(
            "Gemma4-MoE --core-mode must be single, global4 or global8".into(),
        ));
    }
    if opts.decode_global4 && opts.core_mode != CoreMode::Global8 {
        return Err(EmitError::Other(
            "Gemma4-MoE --decode-global4 requires --core-mode global8".into(),
        ));
    }
    if let WeightQuantMethod::Gptq { damp_percent, .. } = opts.weight_method
        && (!damp_percent.is_finite() || damp_percent < 0.0)
    {
        return Err(EmitError::Other(
            "Gemma4-MoE GPTQ damping must be finite and nonnegative".into(),
        ));
    }
    validate_hadamard_block(opts.hadamard_max_block)
}

/// The checkpoint and options validated before calibration, with static projection shard counts.
pub struct Gemma4MoECompilePlan<'a, S> {
    src: &'a S,
    opts: &'a CompileLlmOptions,
    expert_bits_map: Option<&'a Gemma4MoEExpertBitsMap>,
    n_layers: usize,
    moe_core_mode: CoreMode,
    static_shards: HashMap<(Option<usize>, &'static str), usize>,
}

impl<S: Gemma4MoEWeightSource> Gemma4MoECompilePlan<'_, S> {
    /// Returns `true` when `ready_dir` provides both files for every static
    /// projection in this plan (including `lm_head`).
    pub fn ready_static_covers_all(&self, ready_dir: Option<&Path>) -> bool {
        let Some(rd) = ready_dir else {
            return false;
        };
        let static_dir = rd.join("static");
        if !static_dir.is_dir() {
            return false;
        }
        static_projection_specs(self.src.config(), self.n_layers, self.opts.fuse_qkv_mlp)
            .iter()
            .all(|spec| {
                ["json", "q"].iter().all(|ext| {
                    static_dir
                        .join(format!("{}.{ext}", spec.proj_name))
                        .is_file()
                })
            })
    }

    /// Check that the ready-code folder covers the selected projections and banks.
    pub fn check_ready_codes<'a>(
        &self,
        ready_dir: Option<&'a Path>,
        strict_codes: bool,
    ) -> Result<ReadyCodes<'a>> {
        ReadyCodes::check(
            ready_dir,
            static_projection_specs(self.src.config(), self.n_layers, self.opts.fuse_qkv_mlp)
                .into_iter()
                .map(|spec| spec.proj_name),
            0..self.n_layers,
            strict_codes,
        )
    }

    pub fn compile(self, calib: Option<&LlamaCalibData>) -> Result<(Vec<u8>, CompileLlmSummary)> {
        let ready_dir: Option<PathBuf> = std::env::var_os(QWEN4_CODES_ENV).map(PathBuf::from);
        let strict_codes = strict_from_env();
        compile_gemma4_moe_pack_with_ready_dir(self, calib, ready_dir.as_deref(), strict_codes)
    }

    pub fn compile_with_ready_dir(
        self,
        calib: Option<&LlamaCalibData>,
        ready_dir: Option<&Path>,
    ) -> Result<(Vec<u8>, CompileLlmSummary)> {
        compile_gemma4_moe_pack_with_ready_dir(self, calib, ready_dir, true)
    }

    pub fn compile_with_ready_dir_strict(
        self,
        calib: Option<&LlamaCalibData>,
        ready_dir: Option<&Path>,
        strict_codes: bool,
    ) -> Result<(Vec<u8>, CompileLlmSummary)> {
        compile_gemma4_moe_pack_with_ready_dir(self, calib, ready_dir, strict_codes)
    }
}

/// Check the projections, bit plans, and required tensor headers without reading weight values.
///
/// For routed experts, this checks only the single-expert per-bank resident limit
/// (`MAX_BANK_WEIGHT_BYTES`), not multi-expert slab totals or whole-model 4-bank card DDR
/// allocation.
pub fn validate_gemma4_moe_plan<'a, S: Gemma4MoEWeightSource>(
    src: &'a S,
    opts: &'a CompileLlmOptions,
    expert_bits_map: Option<&'a Gemma4MoEExpertBitsMap>,
) -> Result<Gemma4MoECompilePlan<'a, S>> {
    let cfg = src.config();
    cfg.validate()?;
    validate_gemma4_moe_options(opts)?;
    let n_layers = cfg.layers_to_emit(opts);
    opts.validate_bits_map_except(n_layers, |l, role| {
        role == "qkv_proj" && cfg.base.layer_k_eq_v(l)
    })?;
    if let Some(map) = expert_bits_map {
        for &l in map.keys() {
            if l >= n_layers {
                return Err(EmitError::Other(format!(
                    "expert_bits_map layer {l} is out of range (expected 0..{n_layers}, model has {} layers)",
                    cfg.base.num_hidden_layers
                )));
            }
        }
    }
    let moe_core_mode = if opts.decode_global4 {
        CoreMode::Global4
    } else {
        opts.core_mode
    };

    let mut static_shards = HashMap::new();
    let mut check_projection = |layer: Option<usize>,
                                role: &'static str,
                                [oc, ic]: [usize; 2]|
     -> Result<()> {
        let name = || layer.map_or_else(|| role.to_string(), |l| format!("{role} in layer {l}"));
        let (input, output) = opts.effective_act_bits_for(role);
        let knobs = opts
            .knobs
            .with_act_bits(input, output)
            .with_o16_headroom_log2(opts.o16_out_headroom.log2());

        if matches!(role, "moe_gate_up_proj" | "moe_down_proj") {
            let l = layer.expect("routed expert belongs to a layer");
            let widths: Vec<u8> = match expert_bits_map.and_then(|m| m.get(&l)) {
                Some((gb, db)) => {
                    if gb.len() != cfg.num_experts || db.len() != cfg.num_experts {
                        return Err(EmitError::Other(format!(
                            "layer {l} expert_bits_map len ({}, {}) != num_experts {}",
                            gb.len(),
                            db.len(),
                            cfg.num_experts
                        )));
                    }
                    let src_vec = if role == "moe_gate_up_proj" { gb } else { db };
                    let mut distinct = Vec::new();
                    for &b in src_vec {
                        if !matches!(b, 2 | 4 | 6 | 8) {
                            return Err(EmitError::Other(format!(
                                "{}: unsupported weight bitwidth {b} (expected 2, 4, 6, or 8)",
                                name()
                            )));
                        }
                        if !distinct.contains(&b) {
                            distinct.push(b);
                        }
                    }
                    distinct
                }
                None => vec![opts.effective_bits_for(Some(l), role)],
            };
            let ic_padded = if widths.contains(&6) {
                checked_next_multiple_of_128(ic, role)?
            } else {
                ic
            };
            for bits in widths {
                if !matches!(bits, 2 | 4 | 6 | 8) {
                    return Err(EmitError::Other(format!(
                        "{}: unsupported weight bitwidth {bits} (expected 2, 4, 6, or 8)",
                        name()
                    )));
                }
                if bits == 6 && input != 16 {
                    return Err(EmitError::Other(format!(
                        "{}: W6 requires 16-bit input activations",
                        name()
                    )));
                }
                if !shards_fit_resident_budget(oc, ic_padded, bits, 1, moe_core_mode, &[], knobs) {
                    return Err(EmitError::Other(format!(
                        "{}: routed expert (W{bits}) exceeds the {} MiB per-bank resident budget",
                        name(),
                        n40c_target::MAX_BANK_WEIGHT_BYTES / (1024 * 1024),
                    )));
                }
            }
        } else {
            let bits = effective_bits_for_gemma4(opts, layer, role);
            if !matches!(bits, 2 | 4 | 6 | 8) {
                return Err(EmitError::Other(format!(
                    "{}: unsupported weight bitwidth {bits} (expected 2, 4, 6, or 8)",
                    name()
                )));
            }
            if bits == 6 && input != 16 {
                return Err(EmitError::Other(format!(
                    "{}: W6 requires 16-bit input activations",
                    name()
                )));
            }
            if bits == 6 && !ic.is_multiple_of(128) {
                return Err(EmitError::Other(format!(
                    "{}: W6 planes require input width ({ic}) divisible by 128",
                    name()
                )));
            }
            let is_lm_head = role == "lm_head";
            let emit_batched = opts.prefill_batch > 1 && !is_lm_head;
            let prefill_rows_slice: &[usize] = if emit_batched {
                std::slice::from_ref(&opts.prefill_batch)
            } else {
                &[]
            };
            let proj_core_mode =
                if !emit_batched && opts.decode_global4 && opts.core_mode == CoreMode::Global8 {
                    CoreMode::Global4
                } else {
                    opts.core_mode
                };
            let n_shards = compute_shard_count_for_mode_resident_checked(
                oc,
                ic,
                bits,
                opts.oc_shards.max(1),
                is_lm_head,
                proj_core_mode,
                prefill_rows_slice,
                knobs,
            )?;
            if n_shards > 64 {
                return Err(EmitError::Other(format!(
                    "{}: Gemma4-MoE supports at most 64 projection shards",
                    name()
                )));
            }
            static_shards.insert((layer, role), n_shards);
        }
        Ok(())
    };

    check_projection(None, "lm_head", [cfg.base.vocab_size, cfg.base.hidden_size])?;
    for l in 0..n_layers {
        for (role, shape) in cfg.layer_projections(l, opts.fuse_qkv_mlp) {
            check_projection(Some(l), role, shape)?;
        }
    }
    validate_checkpoint_tensors(src, n_layers)?;
    Ok(Gemma4MoECompilePlan {
        src,
        opts,
        expert_bits_map,
        n_layers,
        moe_core_mode,
        static_shards,
    })
}

fn validate_checkpoint_tensors<S: Gemma4MoEWeightSource>(src: &S, n_layers: usize) -> Result<()> {
    let cfg = src.config();
    let base = &cfg.base;
    let check = |name: &str, expected: &[usize]| -> Result<()> {
        let shape = src
            .tensor_shape(name)
            .ok_or_else(|| EmitError::Other(format!("missing Gemma4-MoE tensor '{name}'")))?;
        check_shape(name, shape, expected)?;
        src.check_tensor_metadata(name)
    };
    let refuse = |name: &str, reason: &str| -> Result<()> {
        if src.has_tensor(name) {
            return Err(EmitError::Other(format!(
                "unexpected Gemma4-MoE tensor '{name}': {reason}"
            )));
        }
        Ok(())
    };

    let h = base.hidden_size;
    let mi = cfg.moe_intermediate_size;
    let experts = cfg.num_experts;

    check("embed_tokens.weight", &[base.vocab_size, h])?;
    check("norm.weight", &[h])?;
    if !base.tie_word_embeddings {
        check("lm_head.weight", &[base.vocab_size, h])?;
    }
    refuse("lm_head.bias", "lm_head bias is not supported")?;
    for ple in [
        "embed_tokens_per_layer.weight",
        "per_layer_model_projection.weight",
        "per_layer_projection_norm.weight",
    ] {
        refuse(ple, "per-layer input embeddings are not supported")?;
    }

    for l in 0..n_layers {
        let q_dim = base.layer_q_dim(l);
        let kv_dim = base.layer_kv_dim(l);
        let hd = base.layer_head_dim(l);
        let inter = base.layer_intermediate_size(l);
        let k_eq_v = base.layer_k_eq_v(l);

        check(&format!("layers.{l}.input_layernorm.weight"), &[h])?;
        check(&format!("layers.{l}.self_attn.q_proj.weight"), &[q_dim, h])?;
        check(&format!("layers.{l}.self_attn.q_norm.weight"), &[hd])?;
        check(&format!("layers.{l}.self_attn.k_proj.weight"), &[kv_dim, h])?;
        check(&format!("layers.{l}.self_attn.k_norm.weight"), &[hd])?;
        let v_key = format!("layers.{l}.self_attn.v_proj.weight");
        if k_eq_v {
            refuse(&v_key, "attention_k_eq_v full layers share K as V")?;
        } else {
            check(&v_key, &[kv_dim, h])?;
        }
        check(&format!("layers.{l}.self_attn.o_proj.weight"), &[h, q_dim])?;
        check(&format!("layers.{l}.post_attention_layernorm.weight"), &[h])?;

        for bias in [
            format!("layers.{l}.self_attn.q_proj.bias"),
            format!("layers.{l}.self_attn.k_proj.bias"),
            format!("layers.{l}.self_attn.v_proj.bias"),
            format!("layers.{l}.self_attn.o_proj.bias"),
            format!("layers.{l}.mlp.gate_proj.bias"),
            format!("layers.{l}.mlp.up_proj.bias"),
            format!("layers.{l}.mlp.down_proj.bias"),
            format!("layers.{l}.router.proj.bias"),
        ] {
            refuse(&bias, "projection bias tensors are not supported")?;
        }
        for ple in [
            format!("layers.{l}.per_layer_input_gate.weight"),
            format!("layers.{l}.per_layer_projection.weight"),
            format!("layers.{l}.post_per_layer_input_norm.weight"),
        ] {
            refuse(&ple, "per-layer input embeddings are not supported")?;
        }

        check(
            &format!("layers.{l}.pre_feedforward_layernorm.weight"),
            &[h],
        )?;
        check(&format!("layers.{l}.mlp.gate_proj.weight"), &[inter, h])?;
        check(&format!("layers.{l}.mlp.up_proj.weight"), &[inter, h])?;
        check(&format!("layers.{l}.mlp.down_proj.weight"), &[h, inter])?;
        check(
            &format!("layers.{l}.post_feedforward_layernorm_1.weight"),
            &[h],
        )?;
        check(
            &format!("layers.{l}.pre_feedforward_layernorm_2.weight"),
            &[h],
        )?;
        check(&format!("layers.{l}.router.proj.weight"), &[experts, h])?;
        check(&format!("layers.{l}.router.scale"), &[h])?;
        check(&format!("layers.{l}.router.per_expert_scale"), &[experts])?;

        let gu_key = format!("layers.{l}.experts.gate_up_proj");
        let gu_shape = src
            .tensor_shape(&gu_key)
            .ok_or_else(|| EmitError::Other(format!("missing Gemma4-MoE tensor '{gu_key}'")))?;
        if gu_shape != [experts, 2 * mi, h] && gu_shape != [experts, h, 2 * mi] {
            return Err(EmitError::Other(format!(
                "{gu_key}: shape {gu_shape:?}, expected [{experts}, {}, {h}] or [{experts}, {h}, {}]",
                2 * mi,
                2 * mi
            )));
        }
        src.check_tensor_metadata(&gu_key)?;

        let dn_key = format!("layers.{l}.experts.down_proj");
        let dn_shape = src
            .tensor_shape(&dn_key)
            .ok_or_else(|| EmitError::Other(format!("missing Gemma4-MoE tensor '{dn_key}'")))?;
        if dn_shape != [experts, h, mi] && dn_shape != [experts, mi, h] {
            return Err(EmitError::Other(format!(
                "{dn_key}: shape {dn_shape:?}, expected [{experts}, {h}, {mi}] or [{experts}, {mi}, {h}]"
            )));
        }
        src.check_tensor_metadata(&dn_key)?;

        check(
            &format!("layers.{l}.post_feedforward_layernorm_2.weight"),
            &[h],
        )?;
        check(
            &format!("layers.{l}.post_feedforward_layernorm.weight"),
            &[h],
        )?;

        let ls_key = format!("layers.{l}.layer_scalar");
        let ls_shape = src
            .tensor_shape(&ls_key)
            .ok_or_else(|| EmitError::Other(format!("missing Gemma4-MoE tensor '{ls_key}'")))?;
        if ls_shape != [1] && !ls_shape.is_empty() {
            return Err(EmitError::Other(format!(
                "{ls_key}: shape {ls_shape:?}, expected [1] or []"
            )));
        }
        src.check_tensor_metadata(&ls_key)?;
    }

    Ok(())
}

// ============================================================================
// Exact Gemma 4 MoE Router & FP32 Forward / Calibration
// ============================================================================

/// Parameter-free RMSNorm -> `* router.scale * H^(-1/2)` -> `router.proj` -> FP32 softmax ->
/// top-k -> normalize top-k probabilities to sum to 1 -> multiply by `per_expert_scale[idx]`.
pub(crate) fn route_gemma4_softmax_topk_f32(
    x: &[f32],
    router_w: &[f32],
    router_scale: &[f32],
    per_expert_scale: &[f32],
    num_experts: usize,
    top_k: usize,
    eps: f32,
) -> Vec<(usize, f32)> {
    let h = x.len();
    let mean_sq: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / (h as f64);
    let inv_rms = (mean_sq + f64::from(eps)).sqrt().recip() as f32;
    let inv_sqrt_h = (h as f32).sqrt().recip();
    let mut scaled = vec![0.0f32; h];
    for ((dst, &xv), &rs) in scaled.iter_mut().zip(x.iter()).zip(router_scale.iter()) {
        *dst = xv * inv_rms * rs * inv_sqrt_h;
    }

    let mut logits = Vec::with_capacity(num_experts);
    let mut max_l = f32::NEG_INFINITY;
    for e in 0..num_experts {
        let row = &router_w[e * h..(e + 1) * h];
        let dot: f64 = scaled
            .iter()
            .zip(row.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let l = dot as f32;
        if l > max_l {
            max_l = l;
        }
        logits.push(l);
    }

    let mut sum_e = 0.0f64;
    let mut probs = Vec::with_capacity(num_experts);
    for &l in &logits {
        let p = f64::from(l - max_l).p_exp();
        sum_e += p;
        probs.push(p);
    }
    let inv_sum = 1.0 / sum_e.max(1e-30);
    let mut order: Vec<(usize, f32)> = probs
        .into_iter()
        .enumerate()
        .map(|(e, p)| (e, (p * inv_sum) as f32))
        .collect();
    order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    order.truncate(top_k);

    let topk_sum: f32 = order.iter().map(|&(_, w)| w).sum::<f32>().max(1e-20);
    order
        .into_iter()
        .map(|(e, w)| (e, (w / topk_sum) * per_expert_scale[e]))
        .collect()
}

/// Run exact streaming FP32 Gemma 4 MoE forward pass on a single prompt and capture selected layer
/// outputs + final softcapped logits.
pub fn forward_gemma4_moe_fp32_with_hooks<S: Gemma4MoEWeightSource + ?Sized>(
    src: &S,
    token_ids: &[usize],
    watch_layers: &[usize],
) -> Result<Gemma4ForwardOutput> {
    let cfg = src.config();
    cfg.validate()?;
    let base = &cfg.base;
    let n_layers = base.num_hidden_layers;
    let h = base.hidden_size;
    let mi = cfg.moe_intermediate_size;
    let eps = base.rms_norm_eps;
    let seq_len = token_ids.len();
    if seq_len == 0 {
        return Err(EmitError::Other("empty token_ids".into()));
    }
    let watch_set: BTreeSet<usize> = watch_layers.iter().copied().collect();
    let mut watched_last_hidden = BTreeMap::new();

    let (cols, mut h_states) = src.read_rows_f32("embed_tokens.weight", token_ids)?;
    check_shape("embed_tokens.weight", &[cols], &[h])?;
    let emb_scale = base.embed_scale();
    for hv in &mut h_states {
        for v in hv.iter_mut() {
            *v *= emb_scale;
        }
    }

    for l in 0..n_layers {
        let is_full = base.is_full_layer(l);
        let k_eq_v = base.layer_k_eq_v(l);
        let q_dim = base.layer_q_dim(l);
        let kv_dim = base.layer_kv_dim(l);
        let hd = base.layer_head_dim(l);
        let n_kv = base.layer_kv_heads(l);
        let inter = base.layer_intermediate_size(l);
        let rope_theta = if is_full {
            base.full_rope_theta
        } else {
            base.sliding_rope_theta
        };
        let partial_rot = if is_full {
            Some(base.full_partial_rotary_factor)
        } else {
            None
        };
        let sw = if is_full {
            None
        } else {
            Some(base.sliding_window)
        };

        let in_ln = src.read_tensor_shaped(&format!("layers.{l}.input_layernorm.weight"), &[h])?;
        let qw =
            src.read_tensor_shaped(&format!("layers.{l}.self_attn.q_proj.weight"), &[q_dim, h])?;
        let q_norm =
            src.read_tensor_shaped(&format!("layers.{l}.self_attn.q_norm.weight"), &[hd])?;
        let kw =
            src.read_tensor_shaped(&format!("layers.{l}.self_attn.k_proj.weight"), &[kv_dim, h])?;
        let k_norm =
            src.read_tensor_shaped(&format!("layers.{l}.self_attn.k_norm.weight"), &[hd])?;
        let ow =
            src.read_tensor_shaped(&format!("layers.{l}.self_attn.o_proj.weight"), &[h, q_dim])?;
        let post_attn_ln =
            src.read_tensor_shaped(&format!("layers.{l}.post_attention_layernorm.weight"), &[h])?;

        let xns: Vec<Vec<f32>> = h_states
            .iter()
            .map(|hv| rms_norm_f32(hv, &in_ln, eps))
            .collect();
        let mut qs = matmul_batch_f32(&xns, &qw, q_dim, h);
        let ks_raw = matmul_batch_f32(&xns, &kw, kv_dim, h);
        let mut vs = if k_eq_v {
            ks_raw.clone()
        } else {
            let vw = src
                .read_tensor_shaped(&format!("layers.{l}.self_attn.v_proj.weight"), &[kv_dim, h])?;
            matmul_batch_f32(&xns, &vw, kv_dim, h)
        };
        let mut ks = ks_raw;
        for pos in 0..seq_len {
            rms_norm_heads_inplace(&mut qs[pos], &q_norm, eps);
            rms_norm_heads_inplace(&mut ks[pos], &k_norm, eps);
            gemma4_rope_inplace(&mut qs[pos], hd, pos, rope_theta, partial_rot);
            gemma4_rope_inplace(&mut ks[pos], hd, pos, rope_theta, partial_rot);
            gemma4_v_norm_heads_inplace(&mut vs[pos], hd, eps);
        }
        let mut attns = Vec::with_capacity(seq_len);
        for (pos, q) in qs.iter().enumerate() {
            attns.push(gemma4_attention_step_f32(
                q,
                &ks[..=pos],
                &vs[..=pos],
                base.num_attention_heads,
                n_kv,
                hd,
                sw,
            ));
        }
        let os = matmul_batch_f32(&attns, &ow, h, q_dim);
        for (hv, ov) in h_states.iter_mut().zip(os.iter()) {
            let on = rms_norm_f32(ov, &post_attn_ln, eps);
            for (a, &b) in hv.iter_mut().zip(on.iter()) {
                *a += b;
            }
        }

        // Dense MLP branch
        let pre_ff_ln = src.read_tensor_shaped(
            &format!("layers.{l}.pre_feedforward_layernorm.weight"),
            &[h],
        )?;
        let gw =
            src.read_tensor_shaped(&format!("layers.{l}.mlp.gate_proj.weight"), &[inter, h])?;
        let uw = src.read_tensor_shaped(&format!("layers.{l}.mlp.up_proj.weight"), &[inter, h])?;
        let dw =
            src.read_tensor_shaped(&format!("layers.{l}.mlp.down_proj.weight"), &[h, inter])?;
        let post_ff_ln_1 = src.read_tensor_shaped(
            &format!("layers.{l}.post_feedforward_layernorm_1.weight"),
            &[h],
        )?;

        let mlp_xs: Vec<Vec<f32>> = h_states
            .iter()
            .map(|hv| rms_norm_f32(hv, &pre_ff_ln, eps))
            .collect();
        let gs = matmul_batch_f32(&mlp_xs, &gw, inter, h);
        let us = matmul_batch_f32(&mlp_xs, &uw, inter, h);
        let acts: Vec<Vec<f32>> = gs
            .iter()
            .zip(us.iter())
            .map(|(g, u)| geglu_f32(g, u))
            .collect();
        let ds = matmul_batch_f32(&acts, &dw, h, inter);
        let h1s: Vec<Vec<f32>> = ds
            .iter()
            .map(|dv| rms_norm_f32(dv, &post_ff_ln_1, eps))
            .collect();

        // Parallel MoE branch (reads post-attention residual `h_states`)
        let router_w = src.read_tensor_shaped(
            &format!("layers.{l}.router.proj.weight"),
            &[cfg.num_experts, h],
        )?;
        let router_scale = src.read_tensor_shaped(&format!("layers.{l}.router.scale"), &[h])?;
        let per_expert_scale = src.read_tensor_shaped(
            &format!("layers.{l}.router.per_expert_scale"),
            &[cfg.num_experts],
        )?;
        let pre_ff_ln_2 = src.read_tensor_shaped(
            &format!("layers.{l}.pre_feedforward_layernorm_2.weight"),
            &[h],
        )?;
        let post_ff_ln_2 = src.read_tensor_shaped(
            &format!("layers.{l}.post_feedforward_layernorm_2.weight"),
            &[h],
        )?;
        let post_ff_ln = src.read_tensor_shaped(
            &format!("layers.{l}.post_feedforward_layernorm.weight"),
            &[h],
        )?;
        let layer_scalar = read_layer_scalar(src, l)?;

        let moe_xs: Vec<Vec<f32>> = h_states
            .iter()
            .map(|hv| rms_norm_f32(hv, &pre_ff_ln_2, eps))
            .collect();
        let mut expert_tokens: Vec<Vec<(usize, f32)>> = vec![Vec::new(); cfg.num_experts];
        for (t, residual) in h_states.iter().enumerate() {
            let routed = route_gemma4_softmax_topk_f32(
                residual,
                &router_w,
                &router_scale,
                &per_expert_scale,
                cfg.num_experts,
                cfg.top_k_experts,
                eps,
            );
            for (eid, wt) in routed {
                expert_tokens[eid].push((t, wt));
            }
        }
        let mut moe_raw = vec![vec![0.0f32; h]; seq_len];
        for (e, toks) in expert_tokens.iter().enumerate() {
            if toks.is_empty() {
                continue;
            }
            let gu_w = src.read_expert_gate_up(l, e)?;
            let dn_w = src.read_expert_down(l, e)?;
            let ex_xs: Vec<Vec<f32>> = toks.iter().map(|&(t, _)| moe_xs[t].clone()).collect();
            let gus = matmul_batch_f32(&ex_xs, &gu_w, 2 * mi, h);
            let e_acts: Vec<Vec<f32>> = gus
                .iter()
                .map(|gu| geglu_f32(&gu[..mi], &gu[mi..2 * mi]))
                .collect();
            let e_ds = matmul_batch_f32(&e_acts, &dn_w, h, mi);
            for (&(t, wt), dv) in toks.iter().zip(e_ds.iter()) {
                for (a, &b) in moe_raw[t].iter_mut().zip(dv.iter()) {
                    *a += b * wt;
                }
            }
        }
        for ((hv, h1), mr) in h_states.iter_mut().zip(h1s.iter()).zip(moe_raw.iter()) {
            let h2 = rms_norm_f32(mr, &post_ff_ln_2, eps);
            let comb: Vec<f32> = h1.iter().zip(h2.iter()).map(|(&a, &b)| a + b).collect();
            let dn = rms_norm_f32(&comb, &post_ff_ln, eps);
            for (a, &b) in hv.iter_mut().zip(dn.iter()) {
                *a = (*a + b) * layer_scalar;
            }
        }

        if watch_set.contains(&l) {
            watched_last_hidden.insert(l, h_states[seq_len - 1].clone());
        }
    }

    let final_norm = src.read_tensor_shaped("norm.weight", &[h])?;
    let lm_w = if base.tie_word_embeddings {
        src.read_tensor_shaped("embed_tokens.weight", &[base.vocab_size, h])?
    } else {
        src.read_tensor_shaped("lm_head.weight", &[base.vocab_size, h])?
    };
    let last_xn = rms_norm_f32(&h_states[seq_len - 1], &final_norm, eps);
    let mut last_logits = matvec_f32(&last_xn, &lm_w, base.vocab_size, h);
    softcap_logits_inplace(&mut last_logits, base.final_logit_softcapping);

    Ok(Gemma4ForwardOutput {
        watched_last_hidden,
        last_logits,
    })
}

/// Exact FP32 forward pass over independent causal chunks for Gemma 4 MoE, collecting
/// per-channel hardware `0xFF44` `out_scales` for all static and per-expert projections and
/// optional rotated activation rows for GPTQ.
pub fn calibrate_gemma4_moe_fp32_chunks_rot<S: Gemma4MoEWeightSource + ?Sized>(
    src: &S,
    chunks: &[&[usize]],
    max_layers: Option<usize>,
    collect_inputs: bool,
    hadamard_max_block: usize,
) -> Result<LlamaCalibData> {
    let (_, calib) = forward_and_calibrate_gemma4_moe_fp32(
        src,
        chunks,
        max_layers,
        collect_inputs,
        hadamard_max_block,
        false,
    )?;
    Ok(calib)
}

fn forward_and_calibrate_gemma4_moe_fp32<S: Gemma4MoEWeightSource + ?Sized>(
    src: &S,
    chunks: &[&[usize]],
    max_layers: Option<usize>,
    collect_inputs: bool,
    hadamard_max_block: usize,
    force_retain_logits: bool,
) -> Result<(Vec<Vec<f32>>, LlamaCalibData)> {
    let cfg = src.config();
    cfg.validate()?;
    validate_hadamard_block(hadamard_max_block)?;
    let base = &cfg.base;
    if max_layers == Some(0) {
        return Err(EmitError::Other(
            "Gemma4-MoE --max-layers must be positive".into(),
        ));
    }
    let n_layers = max_layers
        .unwrap_or(base.num_hidden_layers)
        .min(base.num_hidden_layers);
    let h = base.hidden_size;
    let mi = cfg.moe_intermediate_size;
    let eps = base.rms_norm_eps;
    let verbose = std::env::var("N40C_LLM_PROGRESS").is_ok();

    let chunk_lens: Vec<usize> = chunks.iter().map(|c| c.len()).collect();
    let flat_ids: Vec<usize> = chunks.iter().flat_map(|c| c.iter().copied()).collect();
    let total_tok = flat_ids.len();
    if total_tok == 0 {
        return Err(EmitError::Other("empty calibration chunks".into()));
    }

    let (cols, mut h_states) = src.read_rows_f32("embed_tokens.weight", &flat_ids)?;
    check_shape("embed_tokens.weight", &[cols], &[h])?;
    let emb_scale = base.embed_scale();
    for hv in &mut h_states {
        for v in hv.iter_mut() {
            *v *= emb_scale;
        }
    }

    let mut calib = LlamaCalibData::default();

    for l in 0..n_layers {
        if verbose {
            eprintln!("  [gemma4-moe-calib] layer {l:02}/{n_layers:02} ({total_tok} tokens)...");
        }
        let is_full = base.is_full_layer(l);
        let k_eq_v = base.layer_k_eq_v(l);
        let q_dim = base.layer_q_dim(l);
        let kv_dim = base.layer_kv_dim(l);
        let hd = base.layer_head_dim(l);
        let n_kv = base.layer_kv_heads(l);
        let inter = base.layer_intermediate_size(l);
        let rope_theta = if is_full {
            base.full_rope_theta
        } else {
            base.sliding_rope_theta
        };
        let partial_rot = if is_full {
            Some(base.full_partial_rotary_factor)
        } else {
            None
        };
        let sw = if is_full {
            None
        } else {
            Some(base.sliding_window)
        };

        let in_ln = src.read_tensor_shaped(&format!("layers.{l}.input_layernorm.weight"), &[h])?;
        let qw =
            src.read_tensor_shaped(&format!("layers.{l}.self_attn.q_proj.weight"), &[q_dim, h])?;
        let q_norm =
            src.read_tensor_shaped(&format!("layers.{l}.self_attn.q_norm.weight"), &[hd])?;
        let kw =
            src.read_tensor_shaped(&format!("layers.{l}.self_attn.k_proj.weight"), &[kv_dim, h])?;
        let k_norm =
            src.read_tensor_shaped(&format!("layers.{l}.self_attn.k_norm.weight"), &[hd])?;
        let ow =
            src.read_tensor_shaped(&format!("layers.{l}.self_attn.o_proj.weight"), &[h, q_dim])?;
        let post_attn_ln =
            src.read_tensor_shaped(&format!("layers.{l}.post_attention_layernorm.weight"), &[h])?;

        let xns: Vec<Vec<f32>> = h_states
            .iter()
            .map(|hv| rms_norm_f32(hv, &in_ln, eps))
            .collect();
        let qs_raw = matmul_batch_f32(&xns, &qw, q_dim, h);
        let ks_raw = matmul_batch_f32(&xns, &kw, kv_dim, h);
        let vs_raw = if k_eq_v {
            ks_raw.clone()
        } else {
            let vw = src
                .read_tensor_shaped(&format!("layers.{l}.self_attn.v_proj.weight"), &[kv_dim, h])?;
            matmul_batch_f32(&xns, &vw, kv_dim, h)
        };

        record_calib_proj(
            &mut calib,
            &format!("layer_{l:02}_q_proj"),
            &xns,
            &qs_raw,
            q_dim,
            collect_inputs,
            hadamard_max_block,
        );
        record_calib_proj(
            &mut calib,
            &format!("layer_{l:02}_k_proj"),
            &xns,
            &ks_raw,
            kv_dim,
            false,
            hadamard_max_block,
        );
        if !k_eq_v {
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_v_proj"),
                &xns,
                &vs_raw,
                kv_dim,
                false,
                hadamard_max_block,
            );
        }

        let mut attns = Vec::with_capacity(total_tok);
        let mut cursor = 0usize;
        for &clen in &chunk_lens {
            let mut kc = Vec::with_capacity(clen);
            let mut vc = Vec::with_capacity(clen);
            for pos in 0..clen {
                let idx = cursor + pos;
                let mut q = qs_raw[idx].clone();
                let mut k = ks_raw[idx].clone();
                let mut v = vs_raw[idx].clone();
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
                    base.num_attention_heads,
                    n_kv,
                    hd,
                    sw,
                ));
            }
            cursor += clen;
        }
        let os = matmul_batch_f32(&attns, &ow, h, q_dim);
        record_calib_proj(
            &mut calib,
            &format!("layer_{l:02}_o_proj"),
            &attns,
            &os,
            h,
            collect_inputs,
            hadamard_max_block,
        );

        for (hv, ov) in h_states.iter_mut().zip(os.iter()) {
            let on = rms_norm_f32(ov, &post_attn_ln, eps);
            for (a, &b) in hv.iter_mut().zip(on.iter()) {
                *a += b;
            }
        }

        // Dense MLP branch
        let pre_ff_ln = src.read_tensor_shaped(
            &format!("layers.{l}.pre_feedforward_layernorm.weight"),
            &[h],
        )?;
        let gw =
            src.read_tensor_shaped(&format!("layers.{l}.mlp.gate_proj.weight"), &[inter, h])?;
        let uw = src.read_tensor_shaped(&format!("layers.{l}.mlp.up_proj.weight"), &[inter, h])?;
        let dw =
            src.read_tensor_shaped(&format!("layers.{l}.mlp.down_proj.weight"), &[h, inter])?;
        let post_ff_ln_1 = src.read_tensor_shaped(
            &format!("layers.{l}.post_feedforward_layernorm_1.weight"),
            &[h],
        )?;

        let mlp_xs: Vec<Vec<f32>> = h_states
            .iter()
            .map(|hv| rms_norm_f32(hv, &pre_ff_ln, eps))
            .collect();
        let gs = matmul_batch_f32(&mlp_xs, &gw, inter, h);
        let us = matmul_batch_f32(&mlp_xs, &uw, inter, h);
        let acts: Vec<Vec<f32>> = gs
            .iter()
            .zip(us.iter())
            .map(|(g, u)| geglu_f32(g, u))
            .collect();
        let ds = matmul_batch_f32(&acts, &dw, h, inter);

        record_calib_proj(
            &mut calib,
            &format!("layer_{l:02}_gate_proj"),
            &mlp_xs,
            &gs,
            inter,
            collect_inputs,
            hadamard_max_block,
        );
        record_calib_proj(
            &mut calib,
            &format!("layer_{l:02}_up_proj"),
            &mlp_xs,
            &us,
            inter,
            false,
            hadamard_max_block,
        );
        record_calib_proj(
            &mut calib,
            &format!("layer_{l:02}_down_proj"),
            &acts,
            &ds,
            h,
            collect_inputs,
            hadamard_max_block,
        );
        let h1s: Vec<Vec<f32>> = ds
            .iter()
            .map(|dv| rms_norm_f32(dv, &post_ff_ln_1, eps))
            .collect();

        // Parallel MoE branch
        let router_w = src.read_tensor_shaped(
            &format!("layers.{l}.router.proj.weight"),
            &[cfg.num_experts, h],
        )?;
        let router_scale = src.read_tensor_shaped(&format!("layers.{l}.router.scale"), &[h])?;
        let per_expert_scale = src.read_tensor_shaped(
            &format!("layers.{l}.router.per_expert_scale"),
            &[cfg.num_experts],
        )?;
        let pre_ff_ln_2 = src.read_tensor_shaped(
            &format!("layers.{l}.pre_feedforward_layernorm_2.weight"),
            &[h],
        )?;
        let post_ff_ln_2 = src.read_tensor_shaped(
            &format!("layers.{l}.post_feedforward_layernorm_2.weight"),
            &[h],
        )?;
        let post_ff_ln = src.read_tensor_shaped(
            &format!("layers.{l}.post_feedforward_layernorm.weight"),
            &[h],
        )?;
        let layer_scalar = read_layer_scalar(src, l)?;

        let moe_xs: Vec<Vec<f32>> = h_states
            .iter()
            .map(|hv| rms_norm_f32(hv, &pre_ff_ln_2, eps))
            .collect();
        let mut expert_tokens: Vec<Vec<(usize, f32)>> = vec![Vec::new(); cfg.num_experts];
        for (t, residual) in h_states.iter().enumerate() {
            let routed = route_gemma4_softmax_topk_f32(
                residual,
                &router_w,
                &router_scale,
                &per_expert_scale,
                cfg.num_experts,
                cfg.top_k_experts,
                eps,
            );
            for (eid, wt) in routed {
                expert_tokens[eid].push((t, wt));
            }
        }
        let mut moe_raw = vec![vec![0.0f32; h]; total_tok];
        for (e, toks) in expert_tokens.iter().enumerate() {
            let e_gu_key = format!("layer_{l:02}_moe_e{e:03}_gate_up");
            let e_dn_key = format!("layer_{l:02}_moe_e{e:03}_down");
            if toks.is_empty() {
                if collect_inputs {
                    calib.calib_inputs.insert(e_gu_key, Vec::new());
                    calib.calib_inputs.insert(e_dn_key, Vec::new());
                }
                continue;
            }
            let gu_w = src.read_expert_gate_up(l, e)?;
            let dn_w = src.read_expert_down(l, e)?;
            let ex_xs: Vec<Vec<f32>> = toks.iter().map(|&(t, _)| moe_xs[t].clone()).collect();
            let gus = matmul_batch_f32(&ex_xs, &gu_w, 2 * mi, h);
            let e_acts: Vec<Vec<f32>> = gus
                .iter()
                .map(|gu| geglu_f32(&gu[..mi], &gu[mi..2 * mi]))
                .collect();
            let e_ds = matmul_batch_f32(&e_acts, &dn_w, h, mi);

            record_calib_proj(
                &mut calib,
                &e_gu_key,
                &ex_xs,
                &gus,
                2 * mi,
                collect_inputs,
                hadamard_max_block,
            );
            record_calib_proj(
                &mut calib,
                &e_dn_key,
                &e_acts,
                &e_ds,
                h,
                collect_inputs,
                hadamard_max_block,
            );
            for (&(t, wt), dv) in toks.iter().zip(e_ds.iter()) {
                for (a, &b) in moe_raw[t].iter_mut().zip(dv.iter()) {
                    *a += b * wt;
                }
            }
        }

        for ((hv, h1), mr) in h_states.iter_mut().zip(h1s.iter()).zip(moe_raw.iter()) {
            let h2 = rms_norm_f32(mr, &post_ff_ln_2, eps);
            let comb: Vec<f32> = h1.iter().zip(h2.iter()).map(|(&a, &b)| a + b).collect();
            let dn = rms_norm_f32(&comb, &post_ff_ln, eps);
            for (a, &b) in hv.iter_mut().zip(dn.iter()) {
                *a = (*a + b) * layer_scalar;
            }
        }
    }

    // Final norm + softcap-aware lm_head calibration
    let final_norm = src.read_tensor_shaped("norm.weight", &[h])?;
    let lm_head_w = if base.tie_word_embeddings {
        src.read_tensor_shaped("embed_tokens.weight", &[base.vocab_size, h])?
    } else {
        src.read_tensor_shaped("lm_head.weight", &[base.vocab_size, h])?
    };

    let lm_xns: Vec<Vec<f32>> = h_states
        .iter()
        .map(|hv| rms_norm_f32(hv, &final_norm, eps))
        .collect();
    let lm_xns_cal = if hadamard_max_block > 1 {
        fwht_vecs(&lm_xns, hadamard_max_block)
    } else {
        lm_xns.clone()
    };

    let retain_logits = force_retain_logits || total_tok <= 64;
    let mut all_logits = if retain_logits {
        Vec::with_capacity(total_tok)
    } else {
        Vec::new()
    };
    let mut lm_ratios = Vec::with_capacity(total_tok);
    for (batch_raw, batch_cal) in lm_xns.chunks(64).zip(lm_xns_cal.chunks(64)) {
        let ys = matmul_batch_f32(batch_raw, &lm_head_w, base.vocab_size, h);
        for (x, mut y) in batch_cal.iter().zip(ys) {
            let x_peak = x.iter().fold(1e-7f32, |m, &xv| m.max(xv.abs()));
            let y_peak = y.iter().fold(0.0f32, |m, &yv| m.max(yv.abs()));
            let y_top = y.iter().fold(0.0f32, |m, &yv| m.max(yv));
            let y_eff = if base.final_logit_softcapping > 0.0 {
                y_top.max(1.9 * base.final_logit_softcapping).min(y_peak)
            } else {
                y_peak
            };
            lm_ratios.push(y_eff / x_peak);
            if retain_logits {
                softcap_logits_inplace(&mut y, base.final_logit_softcapping);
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
    let lm_headroom = if total_tok >= 128 { 1.10f32 } else { 1.25f32 };
    let lm_uniform = (lm_gmax * lm_headroom / 127.0).max(1e-7);
    calib
        .out_scales
        .insert("lm_head".to_string(), vec![lm_uniform]);
    if collect_inputs {
        calib.calib_inputs.insert("lm_head".to_string(), lm_xns_cal);
    }

    Ok((all_logits, calib))
}

// ============================================================================
// Compiler: Gemma4MoE -> .n40pack (Dense Gemma 4 + Banked MoE Expert Slabs)
// ============================================================================

struct StaticProjSpec {
    layer: Option<usize>,
    role: &'static str,
    proj_name: String,
    calib_key: String,
    oc: usize,
    ic: usize,
}

fn static_projection_specs(
    cfg: &Gemma4MoEConfig,
    n_layers: usize,
    fuse_qkv_mlp: bool,
) -> Vec<StaticProjSpec> {
    let base = &cfg.base;
    let h = base.hidden_size;
    let mut specs = Vec::new();
    for l in 0..n_layers {
        let q_dim = base.layer_q_dim(l);
        let kv_dim = base.layer_kv_dim(l);
        let inter = base.layer_intermediate_size(l);
        if base.layer_k_eq_v(l) {
            if fuse_qkv_mlp {
                specs.push(StaticProjSpec {
                    layer: Some(l),
                    role: "qk_proj",
                    proj_name: format!("layer_{l:02}_qk_proj"),
                    calib_key: format!("layer_{l:02}_q_proj"),
                    oc: q_dim + kv_dim,
                    ic: h,
                });
            } else {
                for (role, oc) in [("q_proj", q_dim), ("k_proj", kv_dim)] {
                    specs.push(StaticProjSpec {
                        layer: Some(l),
                        role,
                        proj_name: format!("layer_{l:02}_{role}"),
                        calib_key: format!("layer_{l:02}_q_proj"),
                        oc,
                        ic: h,
                    });
                }
            }
        } else if fuse_qkv_mlp {
            specs.push(StaticProjSpec {
                layer: Some(l),
                role: "qkv_proj",
                proj_name: format!("layer_{l:02}_qkv_proj"),
                calib_key: format!("layer_{l:02}_q_proj"),
                oc: q_dim + 2 * kv_dim,
                ic: h,
            });
        } else {
            for (role, oc) in [("q_proj", q_dim), ("k_proj", kv_dim), ("v_proj", kv_dim)] {
                specs.push(StaticProjSpec {
                    layer: Some(l),
                    role,
                    proj_name: format!("layer_{l:02}_{role}"),
                    calib_key: format!("layer_{l:02}_q_proj"),
                    oc,
                    ic: h,
                });
            }
        }
        specs.push(StaticProjSpec {
            layer: Some(l),
            role: "o_proj",
            proj_name: format!("layer_{l:02}_o_proj"),
            calib_key: format!("layer_{l:02}_o_proj"),
            oc: h,
            ic: q_dim,
        });
        if fuse_qkv_mlp {
            specs.push(StaticProjSpec {
                layer: Some(l),
                role: "gate_up_proj",
                proj_name: format!("layer_{l:02}_gate_up_proj"),
                calib_key: format!("layer_{l:02}_gate_proj"),
                oc: 2 * inter,
                ic: h,
            });
        } else {
            for role in ["gate_proj", "up_proj"] {
                specs.push(StaticProjSpec {
                    layer: Some(l),
                    role,
                    proj_name: format!("layer_{l:02}_{role}"),
                    calib_key: format!("layer_{l:02}_gate_proj"),
                    oc: inter,
                    ic: h,
                });
            }
        }
        specs.push(StaticProjSpec {
            layer: Some(l),
            role: "down_proj",
            proj_name: format!("layer_{l:02}_down_proj"),
            calib_key: format!("layer_{l:02}_down_proj"),
            oc: h,
            ic: inter,
        });
    }
    specs.push(StaticProjSpec {
        layer: None,
        role: "lm_head",
        proj_name: "lm_head".to_string(),
        calib_key: "lm_head".to_string(),
        oc: base.vocab_size,
        ic: h,
    });
    specs
}

fn static_proj_has_calib_out(
    cfg: &Gemma4MoEConfig,
    spec: &StaticProjSpec,
    calib: Option<&LlamaCalibData>,
) -> bool {
    let Some(c) = calib else {
        return false;
    };
    if c.out_scales
        .get(&spec.proj_name)
        .is_some_and(|v| v.len() == 1 || v.len() == spec.oc)
    {
        return true;
    }
    let Some(l) = spec.layer else {
        return false;
    };
    let base = &cfg.base;
    match spec.role {
        "qk_proj" => {
            let q_dim = base.layer_q_dim(l);
            let kv_dim = base.layer_kv_dim(l);
            c.out_scales
                .get(&format!("layer_{l:02}_q_proj"))
                .is_some_and(|v| v.len() == q_dim)
                && c.out_scales
                    .get(&format!("layer_{l:02}_k_proj"))
                    .is_some_and(|v| v.len() == kv_dim)
        }
        "qkv_proj" => {
            let q_dim = base.layer_q_dim(l);
            let kv_dim = base.layer_kv_dim(l);
            c.out_scales
                .get(&format!("layer_{l:02}_q_proj"))
                .is_some_and(|v| v.len() == q_dim)
                && c.out_scales
                    .get(&format!("layer_{l:02}_k_proj"))
                    .is_some_and(|v| v.len() == kv_dim)
                && c.out_scales
                    .get(&format!("layer_{l:02}_v_proj"))
                    .is_some_and(|v| v.len() == kv_dim)
        }
        "gate_up_proj" => {
            let inter = base.layer_intermediate_size(l);
            c.out_scales
                .get(&format!("layer_{l:02}_gate_proj"))
                .is_some_and(|v| v.len() == inter)
                && c.out_scales
                    .get(&format!("layer_{l:02}_up_proj"))
                    .is_some_and(|v| v.len() == inter)
        }
        _ => false,
    }
}

fn validate_gemma4_ready_and_gptq_inputs<S: Gemma4MoEWeightSource>(
    plan: &Gemma4MoECompilePlan<'_, S>,
    calib: Option<&LlamaCalibData>,
    ready_codes: &ReadyCodes<'_>,
    pack_uses_a16: bool,
) -> Result<()> {
    let cfg = plan.src.config();
    let opts = plan.opts;
    let is_gptq = matches!(opts.weight_method, WeightQuantMethod::Gptq { .. });
    if ready_codes.dir().is_none() && is_gptq && calib.is_none() {
        return Err(EmitError::Other(
            "Gemma4-MoE --weights gptq requires calibration tokens".into(),
        ));
    }

    for spec in static_projection_specs(cfg, plan.n_layers, opts.fuse_qkv_mlp) {
        let bits = effective_bits_for_gemma4(opts, spec.layer, spec.role);
        let has_ready = match ready_codes.static_dir(&spec.proj_name) {
            Some(rd) => validate_ready_static_header(rd, &spec.proj_name, spec.oc, spec.ic, bits)?,
            None => false,
        };
        if !has_ready {
            ready_codes.require_fallback_out_scale(opts, spec.role, &spec.proj_name, || {
                static_proj_has_calib_out(cfg, &spec, calib)
            })?;
        }
        if !has_ready && is_gptq {
            let xs = calib
                .and_then(|c| c.calib_inputs.get(&spec.calib_key))
                .filter(|xs| !xs.is_empty())
                .ok_or_else(|| match ready_codes.dir() {
                    Some(rd) => EmitError::Other(format!(
                        "Gemma4-MoE GPTQ requires calibration activations for '{}' (ready static '{}' is missing from '{}')",
                        spec.calib_key,
                        spec.proj_name,
                        rd.display()
                    )),
                    None => EmitError::Other(format!(
                        "Gemma4-MoE GPTQ requires calibration activations for '{}'. Supply calibration tokens that exercise this projection",
                        spec.calib_key
                    )),
                })?;
            validate_gptq_calib_rows(xs, spec.ic, &spec.calib_key)?;
        }
        if pack_uses_a16
            && (has_ready || ready_codes.dir().is_none())
            && calib.is_some()
            && !opts.allow_uncalibrated_a16
            && !static_proj_has_calib_out(cfg, &spec, calib)
        {
            let (in_act_bits, out_act_bits) = opts.effective_act_bits_for(spec.role);
            return Err(EmitError::Other(format!(
                "projection '{}' (role '{}', A{in_act_bits}->O{out_act_bits}) in an A16/O16 pack has no calibrated output scale; provide `--calib-tokens-file <path>` or `--calib-tokens <ids>` (or pass `--allow-uncalibrated-a16` / `allow_uncalibrated_a16 = true` to permit synthetic weight-RMS fallback scales)",
                spec.proj_name, spec.role
            )));
        }
    }

    let h = cfg.base.hidden_size;
    let mi = cfg.moe_intermediate_size;
    for l in 0..plan.n_layers {
        let default_gu_bits = opts.effective_bits_for(Some(l), "moe_gate_up_proj");
        let default_dn_bits = opts.effective_bits_for(Some(l), "moe_down_proj");
        let (gu_bits, dn_bits) = match plan.expert_bits_map.and_then(|m| m.get(&l)) {
            Some((gb, db)) => (gb.clone(), db.clone()),
            None => (
                vec![default_gu_bits; cfg.num_experts],
                vec![default_dn_bits; cfg.num_experts],
            ),
        };
        let up_k = if gu_bits.contains(&6) {
            h.next_multiple_of(128)
        } else {
            h
        };
        let down_k = if dn_bits.contains(&6) {
            mi.next_multiple_of(128)
        } else {
            mi
        };
        for (bank_tag, oc, ic, padded, bits) in [
            ("gate_up", 2 * mi, h, up_k, &gu_bits),
            ("down", h, mi, down_k, &dn_bits),
        ] {
            if let Some(rd) = ready_codes.bank_dir(l, bank_tag) {
                validate_ready_expert_bank_header_padded(rd, l, bank_tag, oc, ic, padded, bits)?;
                continue;
            }
            ready_codes.require_fallback_bank_out_scales(
                opts,
                calib,
                l,
                bank_tag,
                oc,
                cfg.num_experts,
            )?;
            if is_gptq {
                for eid in 0..cfg.num_experts {
                    let ckey = format!("layer_{l:02}_moe_e{eid:03}_{bank_tag}");
                    let xs = calib
                        .and_then(|c| c.calib_inputs.get(&ckey))
                        .ok_or_else(|| {
                            EmitError::Other(format!(
                                "Gemma4-MoE GPTQ requires calibration activations for '{ckey}'. Supply calibration tokens that exercise this projection"
                            ))
                        })?;
                    if !xs.is_empty() {
                        validate_gptq_calib_rows(xs, ic, &ckey)?;
                    }
                }
            }
        }
    }

    Ok(())
}

/// Compile a Gemma 4 MoE model (`gemma-4-26B-A4B-it`, `medgemma-2-26B-A4B-it`, or synthetic) into
/// a verified `.n40pack` bundle with `ArchFamily::Gemma4MoE`.
pub fn compile_gemma4_moe_to_n40pack_calibrated<S: Gemma4MoEWeightSource>(
    src: &S,
    opts: &CompileLlmOptions,
    calib: Option<&LlamaCalibData>,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    compile_gemma4_moe_to_n40pack_with_expert_bits(src, opts, calib, None)
}

/// Compile a Gemma 4 MoE model with optional per-layer, per-expert bitwidth overrides
/// (`expert_bits_map`, supporting groups of 2, 4, 6, and 8 bits per layer).
pub fn compile_gemma4_moe_to_n40pack_with_expert_bits<S: Gemma4MoEWeightSource>(
    src: &S,
    opts: &CompileLlmOptions,
    calib: Option<&LlamaCalibData>,
    expert_bits_map: Option<&Gemma4MoEExpertBitsMap>,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    let ready_dir: Option<PathBuf> = std::env::var_os(QWEN4_CODES_ENV).map(PathBuf::from);
    let strict_codes = strict_from_env();
    compile_gemma4_moe_to_n40pack_with_ready_dir(
        src,
        opts,
        calib,
        expert_bits_map,
        ready_dir.as_deref(),
        strict_codes,
    )
}

fn compile_gemma4_moe_to_n40pack_with_ready_dir<S: Gemma4MoEWeightSource>(
    src: &S,
    opts: &CompileLlmOptions,
    calib: Option<&LlamaCalibData>,
    expert_bits_map: Option<&Gemma4MoEExpertBitsMap>,
    ready_dir: Option<&Path>,
    strict_codes: bool,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    let cfg = src.config();
    cfg.validate()?;
    validate_gemma4_moe_options(opts)?;
    let n_layers = cfg.layers_to_emit(opts);
    let loaded_bit_plan = match (expert_bits_map, ready_dir) {
        (None, Some(rd)) => load_qwen4_ready_expert_bits_for_prefix(
            rd,
            n_layers,
            cfg.base.num_hidden_layers,
            cfg.num_experts,
        )?,
        _ => None,
    };
    let eff_expert_bits = expert_bits_map.or(loaded_bit_plan.as_ref());
    let plan = validate_gemma4_moe_plan(src, opts, eff_expert_bits)?;
    compile_gemma4_moe_pack_with_ready_dir(plan, calib, ready_dir, strict_codes)
}

fn n40_uses_variant_io(n40: &N40File) -> bool {
    n40.mma.first().is_some_and(|mma| {
        mma.decode_json().is_ok_and(|meta| {
            meta["n40c_sim"]["gemm_variants_v1"]["variants"]
                .as_array()
                .is_some_and(|variants| variants.iter().any(|v| !v["io_addrs"].is_null()))
        })
    })
}

fn compile_gemma4_moe_pack_with_ready_dir<S: Gemma4MoEWeightSource>(
    plan: Gemma4MoECompilePlan<'_, S>,
    calib: Option<&LlamaCalibData>,
    ready_dir: Option<&Path>,
    strict_codes: bool,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    let ready_codes = plan.check_ready_codes(ready_dir, strict_codes)?;
    let loaded_out_scales = match (calib, ready_dir) {
        (None, Some(rd)) => load_qwen4_ready_out_scales(rd)?,
        _ => None,
    };
    let eff_calib = calib.or(loaded_out_scales.as_ref());

    let cfg = plan.src.config();
    let opts = plan.opts;
    let pack_uses_a16 = cfg.emits_any_a16(opts);

    if let Some(rd) = ready_dir {
        eprintln!(
            "  [gemma4-moe-codes] loading pre-solved codes from {}",
            rd.display()
        );
    }
    validate_gemma4_ready_and_gptq_inputs(&plan, eff_calib, &ready_codes, pack_uses_a16)?;
    check_a16_calib_entry(pack_uses_a16, opts.allow_uncalibrated_a16, eff_calib)?;

    let Gemma4MoECompilePlan {
        src,
        opts,
        expert_bits_map,
        n_layers,
        moe_core_mode,
        static_shards,
    } = plan;
    let cfg = src.config();
    let base = &cfg.base;
    let h = base.hidden_size;
    let mi = cfg.moe_intermediate_size;
    let verbose = std::env::var("N40C_LLM_PROGRESS").is_ok();

    let mut eff_cfg = cfg.clone();
    eff_cfg.base.num_hidden_layers = n_layers;
    eff_cfg.base.layer_types.truncate(n_layers);

    let mut builder = N40PackBuilder::new(&base.model_name)
        .with_chunk_bytes(opts.chunk_bytes)
        .map_err(|e| EmitError::Other(e.to_string()))?
        .with_compression(opts.compression);
    let mut acc = CompileAcc {
        subgraphs_emitted: 0,
        host_tensors_emitted: 0,
        total_npu_weight_bytes: 0,
        components: Vec::new(),
        quant_layers: Vec::new(),
        observed_bits: BTreeSet::new(),
    };
    let mut hybrid_nodes: Vec<HybridNode> = Vec::new();

    // 1. Quantized Q8 host token embedding table + per-row Fp32 scales.
    let (emb_q8, emb_scales, emb_shape) = src.quantize_rows_q8("embed_tokens.weight", h, h)?;
    check_shape(
        "embed_tokens",
        &emb_shape,
        &[base.vocab_size as u64, h as u64],
    )?;
    check_shape(
        "embed_tokens_scales",
        &[emb_scales.len()],
        &[base.vocab_size],
    )?;
    builder
        .add_host_tensor("embed_tokens", HostTensorDtype::Q8, emb_shape, &emb_q8)
        .map_err(|e| EmitError::Other(e.to_string()))?;
    builder
        .add_host_tensor(
            "embed_tokens_scales",
            HostTensorDtype::Fp32,
            vec![base.vocab_size as u64],
            &f32_slice_to_le_bytes(&emb_scales),
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    drop((emb_q8, emb_scales));
    acc.host_tensors_emitted += 2;

    if opts.hadamard_max_block > 1 {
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
        acc.host_tensors_emitted += 1;
    }

    let method_tag = match opts.weight_method {
        WeightQuantMethod::MinMax => QuantMethodTag::MinMax,
        WeightQuantMethod::MseClip => QuantMethodTag::Mse,
        WeightQuantMethod::Gptq { .. } => QuantMethodTag::Gptq,
        WeightQuantMethod::SmoothQuant { .. } => {
            return Err(EmitError::Other(
                "Gemma4-MoE does not support --weights smoothquant or --smooth-alpha".into(),
            ));
        }
    };
    let core_mode_tag = match opts.core_mode {
        CoreMode::Global8 => "global8",
        CoreMode::Global4 => "global4",
        CoreMode::Multi => "multi",
        CoreMode::All => "all",
        CoreMode::Single => "single",
    };

    let add_host_fp32 = |builder: &mut N40PackBuilder,
                         acc: &mut CompileAcc,
                         name: String,
                         shape: Vec<u64>,
                         data: &[f32]|
     -> Result<()> {
        builder
            .add_host_tensor(
                name,
                HostTensorDtype::Fp32,
                shape,
                &f32_slice_to_le_bytes(data),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        acc.host_tensors_emitted += 1;
        Ok(())
    };

    #[allow(clippy::too_many_arguments)]
    let compile_static_proj = |builder: &mut N40PackBuilder,
                               acc: &mut CompileAcc,
                               proj_name: &str,
                               role: &'static str,
                               calib_acts_key: &str,
                               oc: usize,
                               ic: usize,
                               bits: u8,
                               explicit_out_scales: Option<&[f32]>,
                               layer: Option<usize>,
                               read_weights: &dyn Fn() -> Result<Vec<f32>>|
     -> Result<()> {
        acc.observed_bits.insert(bits);
        let ready_static = ready_codes.load_static(proj_name, oc, ic, bits)?;

        let (in_act_bits, out_act_bits) = opts.effective_act_bits_for(role);
        if in_act_bits == 16 || out_act_bits == 16 {
            builder.require_a16_activations();
        }
        if bits == 6 {
            builder.require_w6_planes();
        }

        let per_ch_out = explicit_out_scales.or_else(|| {
            eff_calib
                .and_then(|c| c.out_scales.get(proj_name))
                .filter(|v| v.len() == oc)
                .map(Vec::as_slice)
        });
        let fallback_out_override = eff_calib
            .and_then(|c| c.out_scales.get(proj_name))
            .filter(|v| v.len() == 1 || v.len() == oc)
            .and_then(|v| v.first().copied());

        let (qw, w_row_rms) = if let Some((rqw, rms)) = ready_static {
            (rqw, rms)
        } else {
            let mut w_f32 = read_weights()?;
            let expected_len = checked_mul_usize(oc, ic, proj_name)?;
            check_shape(proj_name, &[w_f32.len()], &[expected_len])?;
            if opts.hadamard_max_block > 1 {
                let hblk = opts.hadamard_max_block;
                w_f32.par_chunks_mut(ic).for_each(|row| {
                    fwht_blocks_inplace(row, hblk);
                });
            }
            let rms = matrix_row_rms(&w_f32, oc, ic);
            let q = quantize_matrix_strict(&w_f32, oc, ic, bits, calib_acts_key, opts, eff_calib)?;
            drop(w_f32);
            (q, rms)
        };

        let in_scale = projection_input_scale(bits, in_act_bits);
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

        let is_lm_head = layer.is_none();
        let emit_batched = opts.prefill_batch > 1 && !is_lm_head;
        let proj_knobs = opts
            .knobs
            .with_act_bits(in_act_bits, out_act_bits)
            .with_o16_headroom_log2(opts.o16_out_headroom.log2());
        let n_shards = static_shards[&(layer, role)];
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
                compile_npu40_gemm_variants(
                    &spec,
                    &[opts.prefill_batch],
                    BatchedGemmKnobs {
                        decode_global4: opts.decode_global4,
                        ..Default::default()
                    },
                )?
            } else {
                compile_npu40_gemm(&spec)?
            };
            if emit_batched && n40_uses_variant_io(&n40) {
                builder.require_feature(FEATURE_VARIANT_IO_V1);
            }
            let rep = validate_container(&n40);
            if !rep.is_ok() {
                return Err(EmitError::Other(format!(
                    "subgraph '{shard_name}' failed static validation: {:?}",
                    rep.errors().collect::<Vec<_>>()
                )));
            }

            let entry_name = format!("{shard_name}.n40");
            acc.total_npu_weight_bytes += ((oc_len as u64) * (ic as u64) * u64::from(bits)) / 8;
            builder
                .add_n40_subgraph(&entry_name, &n40.to_bytes())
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

    // 2. Per-layer decoder compilation
    for l in 0..n_layers {
        if verbose {
            eprintln!("  [gemma4-moe-compile] layer {l:02}/{n_layers:02}...");
        }
        let k_eq_v = base.layer_k_eq_v(l);
        let q_dim = base.layer_q_dim(l);
        let kv_dim = base.layer_kv_dim(l);
        let hd = base.layer_head_dim(l);
        let inter = base.layer_intermediate_size(l);

        let in_ln = src.read_tensor_shaped(&format!("layers.{l}.input_layernorm.weight"), &[h])?;
        add_host_fp32(
            &mut builder,
            &mut acc,
            format!("layer_{l:02}_input_layernorm"),
            vec![h as u64],
            &in_ln,
        )?;

        let qkv_ikey = format!("layer_{l:02}_q_proj");
        if k_eq_v {
            if opts.fuse_qkv_mlp {
                let fused_name = format!("layer_{l:02}_qk_proj");
                let fused_out: Option<Vec<f32>> = eff_calib.and_then(|c| {
                    if let Some(v) = c.out_scales.get(&fused_name)
                        && v.len() == q_dim + kv_dim
                    {
                        return Some(v.clone());
                    }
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
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &fused_name,
                    "qk_proj",
                    &qkv_ikey,
                    q_dim + kv_dim,
                    h,
                    effective_bits_for_gemma4(opts, Some(l), "qk_proj"),
                    fused_out.as_deref(),
                    Some(l),
                    &|| {
                        let qw = src.read_tensor_shaped(
                            &format!("layers.{l}.self_attn.q_proj.weight"),
                            &[q_dim, h],
                        )?;
                        let kw = src.read_tensor_shaped(
                            &format!("layers.{l}.self_attn.k_proj.weight"),
                            &[kv_dim, h],
                        )?;
                        let mut w_qk = Vec::with_capacity((q_dim + kv_dim) * h);
                        w_qk.extend_from_slice(&qw);
                        w_qk.extend_from_slice(&kw);
                        Ok(w_qk)
                    },
                )?;
            } else {
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_q_proj"),
                    "q_proj",
                    &qkv_ikey,
                    q_dim,
                    h,
                    effective_bits_for_gemma4(opts, Some(l), "q_proj"),
                    None,
                    Some(l),
                    &|| {
                        src.read_tensor_shaped(
                            &format!("layers.{l}.self_attn.q_proj.weight"),
                            &[q_dim, h],
                        )
                    },
                )?;
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_k_proj"),
                    "k_proj",
                    &qkv_ikey,
                    kv_dim,
                    h,
                    effective_bits_for_gemma4(opts, Some(l), "k_proj"),
                    None,
                    Some(l),
                    &|| {
                        src.read_tensor_shaped(
                            &format!("layers.{l}.self_attn.k_proj.weight"),
                            &[kv_dim, h],
                        )
                    },
                )?;
            }
        } else if opts.fuse_qkv_mlp {
            let fused_name = format!("layer_{l:02}_qkv_proj");
            let fused_out: Option<Vec<f32>> = eff_calib.and_then(|c| {
                if let Some(v) = c.out_scales.get(&fused_name)
                    && v.len() == q_dim + 2 * kv_dim
                {
                    return Some(v.clone());
                }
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
            compile_static_proj(
                &mut builder,
                &mut acc,
                &fused_name,
                "qkv_proj",
                &qkv_ikey,
                q_dim + 2 * kv_dim,
                h,
                effective_bits_for_gemma4(opts, Some(l), "qkv_proj"),
                fused_out.as_deref(),
                Some(l),
                &|| {
                    let qw = src.read_tensor_shaped(
                        &format!("layers.{l}.self_attn.q_proj.weight"),
                        &[q_dim, h],
                    )?;
                    let kw = src.read_tensor_shaped(
                        &format!("layers.{l}.self_attn.k_proj.weight"),
                        &[kv_dim, h],
                    )?;
                    let vw = src.read_tensor_shaped(
                        &format!("layers.{l}.self_attn.v_proj.weight"),
                        &[kv_dim, h],
                    )?;
                    let mut w_qkv = Vec::with_capacity((q_dim + 2 * kv_dim) * h);
                    w_qkv.extend_from_slice(&qw);
                    w_qkv.extend_from_slice(&kw);
                    w_qkv.extend_from_slice(&vw);
                    Ok(w_qkv)
                },
            )?;
        } else {
            for (proj, dim) in [("q_proj", q_dim), ("k_proj", kv_dim), ("v_proj", kv_dim)] {
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_{proj}"),
                    proj,
                    &qkv_ikey,
                    dim,
                    h,
                    effective_bits_for_gemma4(opts, Some(l), proj),
                    None,
                    Some(l),
                    &|| {
                        src.read_tensor_shaped(
                            &format!("layers.{l}.self_attn.{proj}.weight"),
                            &[dim, h],
                        )
                    },
                )?;
            }
        }

        let q_norm =
            src.read_tensor_shaped(&format!("layers.{l}.self_attn.q_norm.weight"), &[hd])?;
        add_host_fp32(
            &mut builder,
            &mut acc,
            format!("layer_{l:02}_q_norm"),
            vec![hd as u64],
            &q_norm,
        )?;
        let k_norm =
            src.read_tensor_shaped(&format!("layers.{l}.self_attn.k_norm.weight"), &[hd])?;
        add_host_fp32(
            &mut builder,
            &mut acc,
            format!("layer_{l:02}_k_norm"),
            vec![hd as u64],
            &k_norm,
        )?;

        compile_static_proj(
            &mut builder,
            &mut acc,
            &format!("layer_{l:02}_o_proj"),
            "o_proj",
            &format!("layer_{l:02}_o_proj"),
            h,
            q_dim,
            effective_bits_for_gemma4(opts, Some(l), "o_proj"),
            None,
            Some(l),
            &|| src.read_tensor_shaped(&format!("layers.{l}.self_attn.o_proj.weight"), &[h, q_dim]),
        )?;
        let post_attn_ln =
            src.read_tensor_shaped(&format!("layers.{l}.post_attention_layernorm.weight"), &[h])?;
        add_host_fp32(
            &mut builder,
            &mut acc,
            format!("layer_{l:02}_post_attention_layernorm"),
            vec![h as u64],
            &post_attn_ln,
        )?;

        // Dense MLP branch: pre_feedforward_layernorm -> gate/up -> down -> post_feedforward_layernorm_1
        let pre_ff_ln = src.read_tensor_shaped(
            &format!("layers.{l}.pre_feedforward_layernorm.weight"),
            &[h],
        )?;
        add_host_fp32(
            &mut builder,
            &mut acc,
            format!("layer_{l:02}_pre_feedforward_layernorm"),
            vec![h as u64],
            &pre_ff_ln,
        )?;
        let gu_ikey = format!("layer_{l:02}_gate_proj");
        if opts.fuse_qkv_mlp {
            let fused_name = format!("layer_{l:02}_gate_up_proj");
            let fused_out: Option<Vec<f32>> = eff_calib.and_then(|c| {
                if let Some(v) = c.out_scales.get(&fused_name)
                    && v.len() == 2 * inter
                {
                    return Some(v.clone());
                }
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
            compile_static_proj(
                &mut builder,
                &mut acc,
                &fused_name,
                "gate_up_proj",
                &gu_ikey,
                2 * inter,
                h,
                effective_bits_for_gemma4(opts, Some(l), "gate_up_proj"),
                fused_out.as_deref(),
                Some(l),
                &|| {
                    let gw = src.read_tensor_shaped(
                        &format!("layers.{l}.mlp.gate_proj.weight"),
                        &[inter, h],
                    )?;
                    let uw = src.read_tensor_shaped(
                        &format!("layers.{l}.mlp.up_proj.weight"),
                        &[inter, h],
                    )?;
                    let mut w_gu = Vec::with_capacity(2 * inter * h);
                    w_gu.extend_from_slice(&gw);
                    w_gu.extend_from_slice(&uw);
                    Ok(w_gu)
                },
            )?;
        } else {
            compile_static_proj(
                &mut builder,
                &mut acc,
                &format!("layer_{l:02}_gate_proj"),
                "gate_proj",
                &gu_ikey,
                inter,
                h,
                effective_bits_for_gemma4(opts, Some(l), "gate_proj"),
                None,
                Some(l),
                &|| {
                    src.read_tensor_shaped(&format!("layers.{l}.mlp.gate_proj.weight"), &[inter, h])
                },
            )?;
            compile_static_proj(
                &mut builder,
                &mut acc,
                &format!("layer_{l:02}_up_proj"),
                "up_proj",
                &gu_ikey,
                inter,
                h,
                effective_bits_for_gemma4(opts, Some(l), "up_proj"),
                None,
                Some(l),
                &|| src.read_tensor_shaped(&format!("layers.{l}.mlp.up_proj.weight"), &[inter, h]),
            )?;
        }
        compile_static_proj(
            &mut builder,
            &mut acc,
            &format!("layer_{l:02}_down_proj"),
            "down_proj",
            &format!("layer_{l:02}_down_proj"),
            h,
            inter,
            effective_bits_for_gemma4(opts, Some(l), "down_proj"),
            None,
            Some(l),
            &|| src.read_tensor_shaped(&format!("layers.{l}.mlp.down_proj.weight"), &[h, inter]),
        )?;

        let post_ff_ln_1 = src.read_tensor_shaped(
            &format!("layers.{l}.post_feedforward_layernorm_1.weight"),
            &[h],
        )?;
        add_host_fp32(
            &mut builder,
            &mut acc,
            format!("layer_{l:02}_post_feedforward_layernorm_1"),
            vec![h as u64],
            &post_ff_ln_1,
        )?;

        // MoE branch host tensors: pre_feedforward_layernorm_2, router, post_feedforward_layernorm_2
        let pre_ff_ln_2 = src.read_tensor_shaped(
            &format!("layers.{l}.pre_feedforward_layernorm_2.weight"),
            &[h],
        )?;
        add_host_fp32(
            &mut builder,
            &mut acc,
            format!("layer_{l:02}_pre_feedforward_layernorm_2"),
            vec![h as u64],
            &pre_ff_ln_2,
        )?;

        let router_w = src.read_tensor_shaped(
            &format!("layers.{l}.router.proj.weight"),
            &[cfg.num_experts, h],
        )?;
        add_host_fp32(
            &mut builder,
            &mut acc,
            format!("layer_{l:02}_moe_router_w"),
            vec![cfg.num_experts as u64, h as u64],
            &router_w,
        )?;
        let router_scale = src.read_tensor_shaped(&format!("layers.{l}.router.scale"), &[h])?;
        add_host_fp32(
            &mut builder,
            &mut acc,
            format!("layer_{l:02}_moe_router_scale"),
            vec![h as u64],
            &router_scale,
        )?;
        let per_expert_scale = src.read_tensor_shaped(
            &format!("layers.{l}.router.per_expert_scale"),
            &[cfg.num_experts],
        )?;
        add_host_fp32(
            &mut builder,
            &mut acc,
            format!("layer_{l:02}_moe_per_expert_scale"),
            vec![cfg.num_experts as u64],
            &per_expert_scale,
        )?;

        // MoE expert banks (zero-pad to multiple of 128 when W6 is present)
        let default_gu_bits = opts.effective_bits_for(Some(l), "moe_gate_up_proj");
        let default_dn_bits = opts.effective_bits_for(Some(l), "moe_down_proj");
        let (gu_bits_vec, dn_bits_vec) = match expert_bits_map.and_then(|m| m.get(&l)) {
            Some((gb, db)) => (gb.clone(), db.clone()),
            None => (
                vec![default_gu_bits; cfg.num_experts],
                vec![default_dn_bits; cfg.num_experts],
            ),
        };

        let up_k = if gu_bits_vec.contains(&6) {
            h.next_multiple_of(128)
        } else {
            h
        };
        let down_k = if dn_bits_vec.contains(&6) {
            mi.next_multiple_of(128)
        } else {
            mi
        };

        let (up_bank, up_unrouted) = compile_moe_expert_bank_padded(
            &mut builder,
            &mut acc,
            l,
            "gate_up",
            "moe_gate_up_proj",
            h,
            up_k,
            2 * mi,
            &gu_bits_vec,
            opts,
            eff_calib,
            ready_codes.bank_dir(l, "gate_up"),
            moe_core_mode,
            |eid| src.read_expert_gate_up(l, eid),
        )?;
        let (down_bank, dn_unrouted) = compile_moe_expert_bank_padded(
            &mut builder,
            &mut acc,
            l,
            "down",
            "moe_down_proj",
            mi,
            down_k,
            h,
            &dn_bits_vec,
            opts,
            eff_calib,
            ready_codes.bank_dir(l, "down"),
            moe_core_mode,
            |eid| src.read_expert_down(l, eid),
        )?;

        let moe_meta = MoeLayerMeta {
            version: 1,
            num_experts: cfg.num_experts,
            top_k: cfg.top_k_experts,
            moe_intermediate_size: mi,
            shared_intermediate_size: 0,
            routed_scaling_factor: 1.0,
            norm_topk_prob: true,
            scoring: "gemma4_softmax_topk".to_string(),
            activation: serde_json::json!({ "kind": "gelu_tanh" }),
            up_bank,
            down_bank,
        };
        let meta_bytes = serde_json::to_vec_pretty(&moe_meta)
            .map_err(|e| EmitError::Other(format!("serializing MoE meta: {e}")))?;
        builder
            .add_config(format!("layer_{l:02}_moe_meta.json"), &meta_bytes)
            .map_err(|e| EmitError::Other(e.to_string()))?;

        let routed_method = |unrouted, count| match unrouted {
            0 => method_tag,
            n if n == count => QuantMethodTag::Mse,
            _ => QuantMethodTag::Mixed,
        };
        let (gu_in_b, _) = opts.effective_act_bits_for("moe_gate_up_proj");
        let (dn_in_b, _) = opts.effective_act_bits_for("moe_down_proj");
        let mut push_bank_quant =
            |bank_tag: &str, bank: &MoeBankMeta, unrouted_by_group: &[usize], act_bits: u8| {
                let multi = bank.groups.len() > 1;
                for (g_idx, (group, &g_unrouted)) in
                    bank.groups.iter().zip(unrouted_by_group).enumerate()
                {
                    let name = if multi {
                        format!("layer_{l:02}_moe_{bank_tag}_g{g_idx}")
                    } else {
                        format!("layer_{l:02}_moe_{bank_tag}_proj")
                    };
                    acc.quant_layers.push(LayerQuantMeta {
                        name,
                        weight_bits: group.bits,
                        act_bits,
                        group_size: 0,
                        method: routed_method(g_unrouted, group.expert_ids.len()),
                        scales: Vec::new(),
                        zero_points: Vec::new(),
                        smooth_scales: Vec::new(),
                        outlier_channels: Vec::new(),
                        w6_planes: (group.bits == 6).then_some(W6PlanesMeta {
                            k: bank.k as u32,
                            factor: NPU40_W6_PLANE_FACTOR as u32,
                            a16_code_max: NPU40_W6_A16_CODE_MAX as u32,
                        }),
                    });
                }
            };
        push_bank_quant("gate_up", &moe_meta.up_bank, &up_unrouted, gu_in_b);
        push_bank_quant("down", &moe_meta.down_bank, &dn_unrouted, dn_in_b);

        let post_ff_ln_2 = src.read_tensor_shaped(
            &format!("layers.{l}.post_feedforward_layernorm_2.weight"),
            &[h],
        )?;
        add_host_fp32(
            &mut builder,
            &mut acc,
            format!("layer_{l:02}_post_feedforward_layernorm_2"),
            vec![h as u64],
            &post_ff_ln_2,
        )?;

        let post_ff_ln = src.read_tensor_shaped(
            &format!("layers.{l}.post_feedforward_layernorm.weight"),
            &[h],
        )?;
        add_host_fp32(
            &mut builder,
            &mut acc,
            format!("layer_{l:02}_post_feedforward_layernorm"),
            vec![h as u64],
            &post_ff_ln,
        )?;

        let layer_scalar = read_layer_scalar(src, l)?;
        add_host_fp32(
            &mut builder,
            &mut acc,
            format!("layer_{l:02}_layer_scalar"),
            vec![1],
            &[layer_scalar],
        )?;

        let mut ln_attrs = BTreeMap::new();
        ln_attrs.insert("eps".to_string(), serde_json::json!(base.rms_norm_eps));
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

        eprintln!(
            "  [gemma4-moe] layer {:02}/{n_layers} compiled (subgraphs={}, npu_w={:.2} GiB)",
            l + 1,
            acc.subgraphs_emitted,
            acc.total_npu_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );
    }

    // 3. Final RMSNorm + LM head
    let final_norm = src.read_tensor_shaped("norm.weight", &[h])?;
    add_host_fp32(
        &mut builder,
        &mut acc,
        "final_norm".to_string(),
        vec![h as u64],
        &final_norm,
    )?;

    let lm_tensor = if base.tie_word_embeddings {
        "embed_tokens.weight"
    } else {
        "lm_head.weight"
    };
    let lm_eff_bits = effective_bits_for_gemma4(opts, None, "lm_head");
    if verbose {
        eprintln!(
            "  [gemma4-moe-compile] lm_head ({}x{}, W{lm_eff_bits})...",
            base.vocab_size, h
        );
    }
    compile_static_proj(
        &mut builder,
        &mut acc,
        "lm_head",
        "lm_head",
        "lm_head",
        base.vocab_size,
        h,
        lm_eff_bits,
        None,
        None,
        &|| src.read_tensor_shaped(lm_tensor, &[base.vocab_size, h]),
    )?;

    // 4. Attach normalized gemma4_config.json + HF metadata files
    let g4_cfg_bytes = serde_json::to_vec_pretty(&eff_cfg)
        .map_err(|e| EmitError::Other(format!("serializing gemma4_config: {e}")))?;
    builder
        .add_config("gemma4_config.json", &g4_cfg_bytes)
        .map_err(|e| EmitError::Other(e.to_string()))?;
    if let Some(cfg_raw) = src.read_optional_file("config.json")? {
        builder
            .add_config("config.json", &cfg_raw)
            .map_err(|e| EmitError::Other(e.to_string()))?;
    } else {
        builder
            .add_config("config.json", &g4_cfg_bytes)
            .map_err(|e| EmitError::Other(e.to_string()))?;
    }
    if let Some(tok) = src.read_optional_file("tokenizer.json")? {
        builder
            .add_tokenizer("tokenizer.json", &tok)
            .map_err(|e| EmitError::Other(e.to_string()))?;
    }
    if let Some(tok_cfg) = src.read_optional_file("tokenizer_config.json")? {
        builder
            .add_config("tokenizer_config.json", &tok_cfg)
            .map_err(|e| EmitError::Other(e.to_string()))?;
    }
    if let Some(gen_cfg) = src.read_optional_file("generation_config.json")? {
        builder
            .add_config("generation_config.json", &gen_cfg)
            .map_err(|e| EmitError::Other(e.to_string()))?;
    }
    if let Some(ct_bytes) = src.read_optional_file("chat_template.jinja")? {
        let ct_str = String::from_utf8(ct_bytes)
            .map_err(|e| EmitError::Other(format!("chat_template.jinja: {e}")))?;
        builder
            .add_chat_template("chat_template.jinja", &ct_str)
            .map_err(|e| EmitError::Other(e.to_string()))?;
    }

    let mut arch = XyloArch::new(ArchFamily::Gemma4MoE);
    arch.model_name = Some(base.model_name.clone());
    arch.hidden_size = Some(h as u32);
    arch.intermediate_size = Some(base.intermediate_size as u32);
    arch.vocab_size = Some(base.vocab_size as u32);
    arch.num_hidden_layers = Some(n_layers as u32);
    arch.num_attention_heads = Some(base.num_attention_heads as u32);
    arch.num_key_value_heads = Some(base.num_key_value_heads as u32);
    arch.head_dim = Some(base.head_dim as u32);
    arch.max_position_embeddings = Some(base.max_position_embeddings as u32);
    arch.rope_theta = Some(base.sliding_rope_theta);
    arch.rms_norm_eps = Some(f64::from(base.rms_norm_eps));
    arch.bos_token_id = base.bos_token_id;
    arch.eos_token_ids = base.eos_token_ids.clone();
    arch.tie_word_embeddings = base.tie_word_embeddings;
    arch.num_experts = Some(cfg.num_experts as u32);
    arch.num_experts_per_tok = Some(cfg.top_k_experts as u32);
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
        model_name: base.model_name.clone(),
        layers_compiled: n_layers,
        subgraphs_emitted: acc.subgraphs_emitted,
        host_tensors_emitted: acc.host_tensors_emitted,
        total_npu_weight_bytes: acc.total_npu_weight_bytes,
        n40pack_bytes: pack_bytes.len(),
        bits: opts.bits,
        lm_head_bits: lm_eff_bits,
    };
    ready_codes.report_fallbacks();
    Ok((pack_bytes, summary))
}

// ============================================================================
// Evaluation: FP32 Reference vs Packed PCIe NPU card Hardware-Sim
// ============================================================================

fn pack_entry<'a>(
    reader: &'a N40PackReader<'_>,
    name: &str,
    kind: EntryKind,
) -> Result<&'a BundleEntryMeta> {
    let entry = reader
        .manifest
        .find_entry(name)
        .ok_or_else(|| EmitError::Other(format!("pack entry '{name}' missing")))?;
    if entry.kind != kind {
        return Err(EmitError::Other(format!(
            "{name}: expected a {kind:?} entry, got {:?}",
            entry.kind
        )));
    }
    Ok(entry)
}

fn read_pack_entry(reader: &N40PackReader<'_>, name: &str, kind: EntryKind) -> Result<Vec<u8>> {
    pack_entry(reader, name, kind)?;
    reader
        .read_entry(name)
        .map_err(|e| EmitError::Other(e.to_string()))
}

fn pack_host_tensor<'a>(
    reader: &'a N40PackReader<'_>,
    name: &str,
    shape: &[usize],
) -> Result<&'a BundleEntryMeta> {
    let entry = pack_entry(reader, name, EntryKind::HostTensor)?;
    let expected: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
    check_shape(name, &entry.shape, &expected)?;
    Ok(entry)
}

fn pack_floats(reader: &N40PackReader<'_>, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let entry = pack_host_tensor(reader, name, shape)?;
    let elements = checked_numel(shape, name)?;
    let elem_bytes = match entry.dtype.unwrap_or(HostTensorDtype::Fp32) {
        HostTensorDtype::Fp32 => 4,
        HostTensorDtype::Bf16 | HostTensorDtype::Fp16 => 2,
        _ => {
            return Err(EmitError::Other(format!(
                "{name}: expected a floating-point host tensor"
            )));
        }
    };
    let expected_bytes = checked_mul_usize(elements, elem_bytes, name)?;
    check_shape(name, &[entry.raw_len as usize], &[expected_bytes])?;
    load_optional_pack_host_tensor(reader, name)?
        .ok_or_else(|| EmitError::Other(format!("host tensor '{name}' missing")))
}

fn read_projection(
    reader: &N40PackReader<'_>,
    name: &str,
    k: usize,
) -> Result<(N40File, usize, u8)> {
    let raw = read_pack_entry(reader, name, EntryKind::N40Subgraph)?;
    let n40 = N40File::parse(&raw).map_err(|e| EmitError::Other(format!("parsing {name}: {e}")))?;
    let err = || EmitError::Other(format!("{name}: expected a linear projection"));
    let plan = load_sim_plan(&n40).map_err(|e| EmitError::Other(format!("{name}: {e}")))?;
    let [op] = plan.ops.as_slice() else {
        return Err(err());
    };
    let SimOpKind::Linear { ic, oc, bits, .. } = op.kind else {
        return Err(err());
    };
    let bundle = n40.bundles.first().ok_or_else(err)?;
    let ([input], [output]) = (bundle.inputs.as_slice(), bundle.outputs.as_slice()) else {
        return Err(err());
    };
    if ic != k || oc == 0 {
        return Err(EmitError::Other(format!(
            "{name}: invalid linear dimensions {ic}x{oc} for {k} inputs"
        )));
    }
    let input_channels = if bits == 6 { 2 * k } else { k };
    check_shape(name, &input.logical_shape, &[1, 1, input_channels as u32])?;
    check_shape(name, &output.logical_shape, &[1, 1, oc as u32])?;
    if !output.scales.is_empty() && output.scales.len() != 1 && output.scales.len() != oc {
        return Err(EmitError::Other(format!(
            "{name}: expected 1 or {oc} output scales"
        )));
    }
    Ok((n40, oc, bits))
}

/// Evaluate a compiled Gemma 4 MoE `.n40pack` against its exact FP32 reference over independent
/// causal chunks, returning KL divergence, PPL, top-1 match rate, cosine, and RMSE.
pub fn eval_gemma4_moe_n40pack_chunks<S: Gemma4MoEWeightSource + ?Sized>(
    src: &S,
    pack_bytes: &[u8],
    chunks: &[&[usize]],
) -> Result<LlmEvalReport> {
    let reader = N40PackReader::parse(pack_bytes).map_err(|e| EmitError::Other(e.to_string()))?;
    N40PackValidator::verify_all(&reader).map_err(|e| EmitError::Other(e.to_string()))?;

    let cfg = src.config();
    cfg.validate()?;
    let base = &cfg.base;

    let arch = reader
        .manifest
        .xylo_ext
        .xylo_arch
        .as_ref()
        .ok_or_else(|| EmitError::Other("n40pack missing xylo_arch".into()))?;
    let n_layers = arch.num_hidden_layers.unwrap_or(0) as usize;
    if arch.family != ArchFamily::Gemma4MoE || n_layers == 0 || n_layers > base.num_hidden_layers {
        return Err(EmitError::Other(
            "pack model or layer count does not match the Gemma4-MoE checkpoint".into(),
        ));
    }

    let g4_cfg_raw = read_pack_entry(&reader, "gemma4_config.json", EntryKind::Config)?;
    let pack_cfg: Gemma4MoEConfig = serde_json::from_slice(&g4_cfg_raw)
        .map_err(|e| EmitError::Other(format!("parsing gemma4_config.json: {e}")))?;
    pack_cfg.validate()?;
    let pack_base = &pack_cfg.base;
    let dims = |c: &Gemma4MoEConfig| {
        [
            c.base.hidden_size,
            c.base.intermediate_size,
            c.base.num_attention_heads,
            c.base.num_key_value_heads,
            c.base.num_global_key_value_heads,
            c.base.head_dim,
            c.base.global_head_dim,
            c.base.sliding_window,
            c.base.vocab_size,
            c.num_experts,
            c.top_k_experts,
            c.moe_intermediate_size,
        ]
    };
    if dims(&pack_cfg) != dims(cfg)
        || pack_base.num_hidden_layers != n_layers
        || pack_base.layer_types[..n_layers] != base.layer_types[..n_layers]
        || pack_base.attention_k_eq_v != base.attention_k_eq_v
        || pack_base.sliding_rope_theta != base.sliding_rope_theta
        || pack_base.full_rope_theta != base.full_rope_theta
        || pack_base.full_partial_rotary_factor != base.full_partial_rotary_factor
        || pack_base.rms_norm_eps != base.rms_norm_eps
        || pack_base.final_logit_softcapping != base.final_logit_softcapping
    {
        return Err(EmitError::Other(
            "pack gemma4_config.json does not match the Gemma4-MoE checkpoint".into(),
        ));
    }

    let h = base.hidden_size;
    let mi = cfg.moe_intermediate_size;
    let vocab = base.vocab_size;
    let eps = base.rms_norm_eps;
    let emb_scale = base.embed_scale();
    let softcap = base.final_logit_softcapping;
    let verbose = std::env::var("N40C_LLM_PROGRESS").is_ok();

    let has_entry = |name: &str| reader.manifest.find_entry(name).is_some();
    let hadamard_blk = load_pack_hadamard_max_block(&reader)?;
    if has_entry("hadamard_max_block") {
        let value = pack_floats(&reader, "hadamard_max_block", &[1])?[0];
        if !value.is_finite() || value.fract() != 0.0 || value < 0.0 {
            return Err(EmitError::Other(
                "hadamard_max_block must be a non-negative integer".into(),
            ));
        }
    }
    if hadamard_blk <= 1
        && reader
            .manifest
            .required_features
            .iter()
            .any(|f| f == FEATURE_HADAMARD_BLOCK_V1)
    {
        return Err(EmitError::Other(
            "hadamard_block_v1 requires hadamard_max_block > 1".into(),
        ));
    }
    validate_hadamard_block(hadamard_blk)?;

    let chunk_lens: Vec<usize> = chunks.iter().map(|c| c.len()).collect();
    let flat_ids: Vec<usize> = chunks.iter().flat_map(|c| c.iter().copied()).collect();
    let total_tok = flat_ids.len();
    if total_tok == 0 {
        return Err(EmitError::Other("empty evaluation chunks".into()));
    }
    for &tid in &flat_ids {
        if tid >= vocab {
            return Err(EmitError::Other(format!(
                "token id {tid} out of range for vocab_size {vocab}"
            )));
        }
    }

    // Pass 1: exact FP32 reference logits (retained for all tokens)
    let (fp32_logits_all, _) =
        forward_and_calibrate_gemma4_moe_fp32(src, chunks, Some(n_layers), false, 0, true)?;

    // Pass 2: Packed .n40pack PCIe NPU card hardware-sim forward pass
    let emb_shape = [vocab, h];
    let emb_meta = pack_host_tensor(&reader, "embed_tokens", &emb_shape)?;
    let mut h_sim: Vec<Vec<f32>> = if emb_meta.dtype == Some(HostTensorDtype::Q8) {
        let emb_raw = read_pack_entry(&reader, "embed_tokens", EntryKind::HostTensor)?;
        check_shape("embed_tokens", &[emb_raw.len()], &[vocab * h])?;
        let scales = pack_floats(&reader, "embed_tokens_scales", &[vocab])?;
        flat_ids
            .iter()
            .map(|&tid| {
                emb_raw[tid * h..(tid + 1) * h]
                    .iter()
                    .map(|&b| f32::from(b as i8) * scales[tid])
                    .collect()
            })
            .collect()
    } else {
        let embed = pack_floats(&reader, "embed_tokens", &emb_shape)?;
        embed_token_rows(&embed, vocab, h, flat_ids.iter().copied())?
    };
    for hv in &mut h_sim {
        for v in hv.iter_mut() {
            *v *= emb_scale;
        }
    }

    let shard_indices = |base_name: &str| {
        let prefix = format!("{base_name}_s");
        let mut ids: Vec<usize> = reader
            .manifest
            .entries
            .iter()
            .filter_map(|e| {
                e.name
                    .strip_prefix(&prefix)?
                    .strip_suffix(".n40")?
                    .parse()
                    .ok()
            })
            .collect();
        ids.sort_unstable();
        ids
    };
    let has_proj = |base_name: &str| {
        has_entry(&format!("{base_name}.n40")) || !shard_indices(base_name).is_empty()
    };
    let load_proj_shards = |base_name: &str, k: usize, n: usize| -> Result<Vec<SimShard>> {
        let mut names = Vec::new();
        let single = format!("{base_name}.n40");
        let ids = shard_indices(base_name);
        if has_entry(&single) && ids.is_empty() {
            names.push(single);
        } else if !has_entry(&single)
            && !ids.is_empty()
            && ids.len() <= 64
            && ids.iter().copied().eq(0..ids.len())
        {
            names.extend(ids.into_iter().map(|i| format!("{base_name}_s{i}.n40")));
        } else {
            return Err(EmitError::Other(format!(
                "{base_name}: missing or inconsistent projection entries"
            )));
        }
        let mut shards = Vec::with_capacity(names.len());
        let mut outputs = 0usize;
        for name in names {
            let (n40, oc, _) = read_projection(&reader, &name, k)?;
            outputs += oc;
            let cached = CachedNpu40Linear::from_n40(&n40)
                .map_err(|e| EmitError::Other(format!("{name}: {e}")))?;
            shards.push(SimShard::Fast(cached));
        }
        check_shape(base_name, &[outputs], &[n])?;
        Ok(shards)
    };
    let run_proj =
        |base_name: &str, k: usize, n: usize, xs: &[Vec<f32>]| -> Result<Vec<Vec<f32>>> {
            let shards = load_proj_shards(base_name, k, n)?;
            run_shards_batch(&shards, xs)
        };

    for l in 0..n_layers {
        if verbose {
            eprintln!("  [eval-sim ] layer {l:02}/{n_layers:02} ({total_tok} tokens)...");
        }
        let is_full = base.is_full_layer(l);
        let k_eq_v = base.layer_k_eq_v(l);
        let q_dim = base.layer_q_dim(l);
        let kv_dim = base.layer_kv_dim(l);
        let hd = base.layer_head_dim(l);
        let n_kv = base.layer_kv_heads(l);
        let inter = base.layer_intermediate_size(l);
        let rope_theta = if is_full {
            base.full_rope_theta
        } else {
            base.sliding_rope_theta
        };
        let partial_rot = if is_full {
            Some(base.full_partial_rotary_factor)
        } else {
            None
        };
        let sw = if is_full {
            None
        } else {
            Some(base.sliding_window)
        };

        let run =
            |role: &str, k, n, xs: &[Vec<f32>]| run_proj(&format!("layer_{l:02}_{role}"), k, n, xs);
        let has = |role: &str| has_proj(&format!("layer_{l:02}_{role}"));

        let in_ln = pack_floats(&reader, &format!("layer_{l:02}_input_layernorm"), &[h])?;
        let q_norm = pack_floats(&reader, &format!("layer_{l:02}_q_norm"), &[hd])?;
        let k_norm = pack_floats(&reader, &format!("layer_{l:02}_k_norm"), &[hd])?;
        let post_attn_ln = pack_floats(
            &reader,
            &format!("layer_{l:02}_post_attention_layernorm"),
            &[h],
        )?;
        let pre_ff_ln = pack_floats(
            &reader,
            &format!("layer_{l:02}_pre_feedforward_layernorm"),
            &[h],
        )?;
        let post_ff_ln_1 = pack_floats(
            &reader,
            &format!("layer_{l:02}_post_feedforward_layernorm_1"),
            &[h],
        )?;
        let pre_ff_ln_2 = pack_floats(
            &reader,
            &format!("layer_{l:02}_pre_feedforward_layernorm_2"),
            &[h],
        )?;
        let post_ff_ln_2 = pack_floats(
            &reader,
            &format!("layer_{l:02}_post_feedforward_layernorm_2"),
            &[h],
        )?;
        let post_ff_ln = pack_floats(
            &reader,
            &format!("layer_{l:02}_post_feedforward_layernorm"),
            &[h],
        )?;
        let router_w = pack_floats(
            &reader,
            &format!("layer_{l:02}_moe_router_w"),
            &[cfg.num_experts, h],
        )?;
        let router_scale = pack_floats(&reader, &format!("layer_{l:02}_moe_router_scale"), &[h])?;
        let per_expert_scale = pack_floats(
            &reader,
            &format!("layer_{l:02}_moe_per_expert_scale"),
            &[cfg.num_experts],
        )?;
        let layer_scalar = pack_floats(&reader, &format!("layer_{l:02}_layer_scalar"), &[1])?[0];

        let mut xns: Vec<Vec<f32>> = h_sim
            .iter()
            .map(|hv| rms_norm_f32(hv, &in_ln, eps))
            .collect();
        if hadamard_blk > 1 {
            for x in &mut xns {
                fwht_blocks_inplace(x, hadamard_blk);
            }
        }

        let (qs, ks, vs) = if k_eq_v {
            if has("qkv_proj") || has("v_proj") {
                return Err(EmitError::Other(format!(
                    "layer {l}: unexpected qkv_proj or v_proj in attention_k_eq_v full layer"
                )));
            }
            if has("qk_proj") {
                if has("q_proj") || has("k_proj") {
                    return Err(EmitError::Other(format!(
                        "layer {l}: pack contains both fused qk_proj and separate q_proj/k_proj"
                    )));
                }
                let qks = run("qk_proj", h, q_dim + kv_dim, &xns)?;
                let mut qs = Vec::with_capacity(total_tok);
                let mut ks = Vec::with_capacity(total_tok);
                for qk in qks {
                    qs.push(qk[..q_dim].to_vec());
                    ks.push(qk[q_dim..q_dim + kv_dim].to_vec());
                }
                let vs = ks.clone();
                (qs, ks, vs)
            } else {
                let qs = run("q_proj", h, q_dim, &xns)?;
                let ks = run("k_proj", h, kv_dim, &xns)?;
                let vs = ks.clone();
                (qs, ks, vs)
            }
        } else {
            if has("qk_proj") {
                return Err(EmitError::Other(format!(
                    "layer {l}: unexpected qk_proj in layer without attention_k_eq_v"
                )));
            }
            if has("qkv_proj") {
                if has("q_proj") || has("k_proj") || has("v_proj") {
                    return Err(EmitError::Other(format!(
                        "layer {l}: pack contains both fused qkv_proj and separate q/k/v projections"
                    )));
                }
                let qkvs = run("qkv_proj", h, q_dim + 2 * kv_dim, &xns)?;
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
                (
                    run("q_proj", h, q_dim, &xns)?,
                    run("k_proj", h, kv_dim, &xns)?,
                    run("v_proj", h, kv_dim, &xns)?,
                )
            }
        };

        let mut attns = Vec::with_capacity(total_tok);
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
                let mut a =
                    gemma4_attention_step_f32(&q, &kc, &vc, base.num_attention_heads, n_kv, hd, sw);
                if hadamard_blk > 1 {
                    fwht_blocks_inplace(&mut a, hadamard_blk);
                }
                attns.push(a);
            }
            cursor += clen;
        }
        let os = run("o_proj", q_dim, h, &attns)?;
        for (hv, ov) in h_sim.iter_mut().zip(os.iter()) {
            let on = rms_norm_f32(ov, &post_attn_ln, eps);
            for (a, &b) in hv.iter_mut().zip(on.iter()) {
                *a += b;
            }
        }

        // Dense MLP branch
        let mut mlp_xns: Vec<Vec<f32>> = h_sim
            .iter()
            .map(|hv| rms_norm_f32(hv, &pre_ff_ln, eps))
            .collect();
        if hadamard_blk > 1 {
            for x in &mut mlp_xns {
                fwht_blocks_inplace(x, hadamard_blk);
            }
        }
        let (gs, us) = if has("gate_up_proj") {
            if has("gate_proj") || has("up_proj") {
                return Err(EmitError::Other(format!(
                    "layer {l}: pack contains both fused gate_up_proj and separate gate/up projections"
                )));
            }
            let gus = run("gate_up_proj", h, 2 * inter, &mlp_xns)?;
            let mut gs = Vec::with_capacity(total_tok);
            let mut us = Vec::with_capacity(total_tok);
            for gu in gus {
                gs.push(gu[..inter].to_vec());
                us.push(gu[inter..2 * inter].to_vec());
            }
            (gs, us)
        } else {
            (
                run("gate_proj", h, inter, &mlp_xns)?,
                run("up_proj", h, inter, &mlp_xns)?,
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
        let ds = run("down_proj", inter, h, &acts)?;
        let h1s: Vec<Vec<f32>> = ds
            .iter()
            .map(|dv| rms_norm_f32(dv, &post_ff_ln_1, eps))
            .collect();

        // Parallel MoE branch
        let meta_name = format!("layer_{l:02}_moe_meta.json");
        let meta_raw = read_pack_entry(&reader, &meta_name, EntryKind::Config)?;
        let meta: MoeLayerMeta = serde_json::from_slice(&meta_raw)
            .map_err(|e| EmitError::Other(format!("parsing {meta_name}: {e}")))?;
        if meta.version != 1
            || meta.num_experts != cfg.num_experts
            || meta.top_k != cfg.top_k_experts
            || meta.moe_intermediate_size != mi
            || meta.shared_intermediate_size != 0
            || !meta.norm_topk_prob
            || meta.routed_scaling_factor != 1.0
            || meta.scoring != "gemma4_softmax_topk"
            || meta.activation != serde_json::json!({ "kind": "gelu_tanh" })
        {
            return Err(EmitError::Other(format!(
                "{meta_name}: MoE metadata does not match the Gemma4-MoE checkpoint"
            )));
        }
        let expected_up_k = if meta.up_bank.groups.iter().any(|g| g.bits == 6) {
            h.next_multiple_of(128)
        } else {
            h
        };
        let expected_down_k = if meta.down_bank.groups.iter().any(|g| g.bits == 6) {
            mi.next_multiple_of(128)
        } else {
            mi
        };
        let up_experts = load_expert_bank(
            &reader,
            &meta.up_bank,
            [expected_up_k, 2 * mi],
            cfg.num_experts,
        )?;
        let dn_experts = load_expert_bank(
            &reader,
            &meta.down_bank,
            [expected_down_k, h],
            cfg.num_experts,
        )?;

        let mut moe_rot: Vec<Vec<f32>> = h_sim
            .iter()
            .map(|hv| rms_norm_f32(hv, &pre_ff_ln_2, eps))
            .collect();
        if hadamard_blk > 1 {
            for x in &mut moe_rot {
                fwht_blocks_inplace(x, hadamard_blk);
            }
        }
        if meta.up_bank.k > h {
            for x in &mut moe_rot {
                x.resize(meta.up_bank.k, 0.0);
            }
        }

        let mut moe_raw = vec![vec![0.0f32; h]; total_tok];
        for ((residual, moe_in), out_row) in
            h_sim.iter().zip(moe_rot.iter()).zip(moe_raw.iter_mut())
        {
            let routed = route_gemma4_softmax_topk_f32(
                residual,
                &router_w,
                &router_scale,
                &per_expert_scale,
                meta.num_experts,
                meta.top_k,
                eps,
            );
            for (eid, wt) in routed {
                let gu = up_experts[eid]
                    .run_batch_dynamic(std::slice::from_ref(moe_in))
                    .remove(0);
                let mut act = geglu_f32(&gu[..mi], &gu[mi..2 * mi]);
                if hadamard_blk > 1 {
                    fwht_blocks_inplace(&mut act, hadamard_blk);
                }
                if meta.down_bank.k > mi {
                    act.resize(meta.down_bank.k, 0.0);
                }
                let d = dn_experts[eid]
                    .run_batch_dynamic(std::slice::from_ref(&act))
                    .remove(0);
                for (a, &b) in out_row.iter_mut().zip(d.iter()) {
                    *a += b * wt;
                }
            }
        }

        for ((hv, h1), mr) in h_sim.iter_mut().zip(h1s.iter()).zip(moe_raw.iter()) {
            let h2 = rms_norm_f32(mr, &post_ff_ln_2, eps);
            let comb: Vec<f32> = h1.iter().zip(h2.iter()).map(|(&a, &b)| a + b).collect();
            let dn = rms_norm_f32(&comb, &post_ff_ln, eps);
            for (a, &b) in hv.iter_mut().zip(dn.iter()) {
                *a = (*a + b) * layer_scalar;
            }
        }
    }

    // Pass 3: Final norm + streamed lm_head + softcap scoring
    let sim_final_norm = pack_floats(&reader, "final_norm", &[h])?;
    let sim_lm_s = load_proj_shards("lm_head", h, vocab)?;

    let mut target_next: Vec<Option<usize>> = Vec::with_capacity(total_tok);
    for ch in chunks {
        for &next_tok in ch.iter().skip(1) {
            target_next.push(Some(next_tok));
        }
        if !ch.is_empty() {
            target_next.push(None);
        }
    }

    let mut kl_sum = 0.0f64;
    let mut kl_max = 0.0f64;
    let mut cos_sum = 0.0f64;
    let mut cos_min = f64::INFINITY;
    let mut top1_matches = 0usize;
    let mut sq_err = 0.0f64;
    let mut fp32_nll_sum = 0.0f64;
    let mut quant_nll_sum = 0.0f64;
    let mut nll_positions = 0usize;

    let mut idx = 0usize;
    while idx < total_tok {
        let end = (idx + 64).min(total_tok);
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
        let fp32_slice = &fp32_logits_all[idx..end];
        let tgts = &target_next[idx..end];

        let stats: Vec<_> = fp32_slice
            .par_iter()
            .zip(sim_logits.par_iter_mut())
            .enumerate()
            .map(|(bi, (r, s))| {
                softcap_logits_inplace(s, softcap);
                let kl = kl_divergence_logits(r, s);
                let cos = cosine_f32(r, s);
                let t1 = argmax_f32(r) == argmax_f32(s);
                let mut sq = 0.0f64;
                for (&a, &b) in r.iter().zip(s.iter()) {
                    let d = f64::from(a - b);
                    sq += d * d;
                }
                let nll = tgts[bi].map(|tgt| (nll_for_target(r, tgt), nll_for_target(s, tgt)));
                (kl, cos, t1, sq, nll)
            })
            .collect();
        for (kl, cos, t1, sq, nll) in stats {
            kl_sum += kl;
            kl_max = kl_max.max(kl);
            cos_sum += cos;
            cos_min = cos_min.min(cos);
            if t1 {
                top1_matches += 1;
            }
            sq_err += sq;
            if let Some((fnll, qnll)) = nll {
                fp32_nll_sum += fnll;
                quant_nll_sum += qnll;
                nll_positions += 1;
            }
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

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    use super::*;
    use crate::gemma4::{
        SyntheticGemma4Model, calibrate_gemma4_fp32_chunks_rot,
        compile_gemma4_to_n40pack_calibrated, is_gemma4_config_json,
    };
    use n40c_container::BlobKind;
    use n40c_ext::{FEATURE_A16_S8S8_V1, FEATURE_W6_PLANES_V1};
    use n40c_quant::quantize_per_channel_mse;
    use n40c_target::Npu40GemmIsaKnobs;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(prefix: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("n40c_{prefix}_{}_{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    struct CountingSource<'a, S> {
        inner: &'a S,
        reads: AtomicUsize,
    }

    impl<'a, S> CountingSource<'a, S> {
        fn new(inner: &'a S) -> Self {
            Self {
                inner,
                reads: AtomicUsize::new(0),
            }
        }

        fn read_count(&self) -> usize {
            self.reads.load(Ordering::Relaxed)
        }
    }

    impl<S: Gemma4MoEWeightSource> Gemma4MoEWeightSource for CountingSource<'_, S> {
        fn config(&self) -> &Gemma4MoEConfig {
            self.inner.config()
        }

        fn tensor_shape(&self, rel_name: &str) -> Option<&[usize]> {
            self.inner.tensor_shape(rel_name)
        }

        fn check_tensor_metadata(&self, rel_name: &str) -> Result<()> {
            self.inner.check_tensor_metadata(rel_name)
        }

        fn read_tensor_f32(&self, rel_name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            self.inner.read_tensor_f32(rel_name)
        }

        fn quantize_rows_q8(
            &self,
            rel_name: &str,
            keep_cols: usize,
            group_cols: usize,
        ) -> Result<(Vec<u8>, Vec<f32>, Vec<u64>)> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            self.inner.quantize_rows_q8(rel_name, keep_cols, group_cols)
        }

        fn read_expert_gate_up(&self, l: usize, e: usize) -> Result<Vec<f32>> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            self.inner.read_expert_gate_up(l, e)
        }

        fn read_expert_down(&self, l: usize, e: usize) -> Result<Vec<f32>> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            self.inner.read_expert_down(l, e)
        }

        fn read_optional_file(&self, filename: &str) -> Result<Option<Vec<u8>>> {
            self.inner.read_optional_file(filename)
        }
    }

    fn write_safetensors_file(path: &Path, tensors: &[(String, &str, Vec<usize>, Vec<u8>)]) {
        let mut header_map = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, raw) in tensors {
            let start = data.len();
            data.extend_from_slice(raw);
            let end = data.len();
            header_map.insert(
                name.clone(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&Value::Object(header_map)).expect("header json");
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + data.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&data);
        std::fs::write(path, file_bytes).expect("write safetensors");
    }

    fn write_synthetic_checkpoint(dir: &Path, model: &SyntheticGemma4MoEModel) {
        let cfg = &model.config;
        let base = &cfg.base;
        let cfg_json = serde_json::json!({
            "model_type": "gemma4",
            "eos_token_id": base.eos_token_ids,
            "tie_word_embeddings": base.tie_word_embeddings,
            "text_config": {
                "model_type": "gemma4_text",
                "enable_moe_block": true,
                "attention_k_eq_v": base.attention_k_eq_v,
                "bos_token_id": base.bos_token_id,
                "final_logit_softcapping": base.final_logit_softcapping,
                "global_head_dim": base.global_head_dim,
                "head_dim": base.head_dim,
                "hidden_activation": "gelu_pytorch_tanh",
                "hidden_size": base.hidden_size,
                "hidden_size_per_layer_input": 0,
                "intermediate_size": base.intermediate_size,
                "layer_types": base.layer_types,
                "max_position_embeddings": base.max_position_embeddings,
                "moe_intermediate_size": cfg.moe_intermediate_size,
                "num_attention_heads": base.num_attention_heads,
                "num_experts": cfg.num_experts,
                "num_global_key_value_heads": base.num_global_key_value_heads,
                "num_hidden_layers": base.num_hidden_layers,
                "num_key_value_heads": base.num_key_value_heads,
                "num_kv_shared_layers": 0,
                "rms_norm_eps": base.rms_norm_eps,
                "rope_parameters": {
                    "full_attention": {
                        "partial_rotary_factor": base.full_partial_rotary_factor,
                        "rope_theta": base.full_rope_theta,
                        "rope_type": "proportional"
                    },
                    "sliding_attention": {
                        "rope_theta": base.sliding_rope_theta,
                        "rope_type": "default"
                    }
                },
                "sliding_window": base.sliding_window,
                "tie_word_embeddings": base.tie_word_embeddings,
                "top_k_experts": cfg.top_k_experts,
                "vocab_size": base.vocab_size
            }
        });
        std::fs::write(dir.join("config.json"), cfg_json.to_string()).expect("write config.json");

        let mut names: Vec<&String> = model.tensors.keys().collect();
        names.sort();
        let mut tensors = Vec::with_capacity(names.len());
        for name in names {
            let (shape, vals) = &model.tensors[name];
            tensors.push((
                format!("{}{name}", base.weight_prefix),
                "F32",
                shape.clone(),
                f32_slice_to_le_bytes(vals),
            ));
        }
        write_safetensors_file(&dir.join("model.safetensors"), &tensors);
    }

    fn write_ready_out_scales(path: &Path, calib: &LlamaCalibData) {
        let mut os_buf = Vec::new();
        os_buf.extend_from_slice(b"Q4OS");
        os_buf.extend_from_slice(&1u32.to_le_bytes());
        os_buf.extend_from_slice(&(calib.out_scales.len() as u32).to_le_bytes());
        for (k, vals) in &calib.out_scales {
            os_buf.extend_from_slice(&(k.len() as u32).to_le_bytes());
            os_buf.extend_from_slice(k.as_bytes());
            os_buf.extend_from_slice(&(vals.len() as u32).to_le_bytes());
            os_buf.extend_from_slice(&f32_slice_to_le_bytes(vals));
        }
        std::fs::write(path, &os_buf).expect("write out_scales.bin");
    }

    fn rebuild_pack_with_edits(
        pack: &[u8],
        edit_ext: impl FnOnce(&mut XyloExt),
        edit_entries: impl FnOnce(&mut N40PackBuilder),
        skip_entry: impl Fn(&str) -> bool,
    ) -> Vec<u8> {
        let reader = N40PackReader::parse(pack).expect("parse source pack");
        let mut ext = reader.manifest.xylo_ext.clone();
        edit_ext(&mut ext);
        let mut builder = N40PackBuilder::new(&reader.manifest.bundle_name);
        for feat in &reader.manifest.required_features {
            builder.require_feature(feat.clone());
        }
        for ent in &reader.manifest.entries {
            if skip_entry(&ent.name) {
                continue;
            }
            let raw = reader.read_entry(&ent.name).expect("read entry");
            builder
                .add_entry(
                    ent.name.clone(),
                    ent.kind,
                    &raw,
                    ent.dtype,
                    ent.shape.clone(),
                    None,
                    ent.npu_ddr_addr,
                )
                .expect("re-add entry");
        }
        edit_entries(&mut builder);
        builder
            .with_xylo_ext(ext)
            .build_bytes()
            .expect("rebuild pack")
    }

    #[test]
    fn gemma4_moe_synthetic_interface_entries_and_eval_matches_fp32() {
        let cfg = Gemma4MoEConfig::synthetic_tiny();
        let mut model = SyntheticGemma4MoEModel::generate(cfg.clone(), 0x6E04_26B0u64);
        model.optional_files.insert(
            "tokenizer.json".to_string(),
            br#"{"model":{"vocab":{}}}"#.to_vec(),
        );
        model.optional_files.insert(
            "tokenizer_config.json".to_string(),
            br#"{"bos_token":"<bos>"}"#.to_vec(),
        );
        model.optional_files.insert(
            "generation_config.json".to_string(),
            br#"{"eos_token_id":[1,106]}"#.to_vec(),
        );
        model.optional_files.insert(
            "chat_template.jinja".to_string(),
            b"{{ bos_token }}{{ prompt }}".to_vec(),
        );

        let tokens: [usize; 6] = [3, 11, 29, 47, 71, 103];
        let calib = calibrate_gemma4_moe_fp32_chunks_rot(&model, &[&tokens[..]], None, false, 64)
            .expect("calibrate gemma4 moe");

        let mut expert_bits = Gemma4MoEExpertBitsMap::new();
        expert_bits.insert(
            0,
            (vec![8, 8, 4, 4, 4, 4, 2, 2], vec![8, 8, 4, 4, 4, 4, 4, 4]),
        );
        expert_bits.insert(1, (vec![4; cfg.num_experts], vec![4; cfg.num_experts]));

        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            core_mode: CoreMode::Global8,
            oc_shards: 1,
            fuse_qkv_mlp: true,
            n40_version: 8,
            hadamard_max_block: 64,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..Default::default()
        };
        let (pack, summary) = validate_gemma4_moe_plan(&model, &opts, Some(&expert_bits))
            .expect("plan")
            .compile_with_ready_dir(Some(&calib), None)
            .expect("compile gemma4 moe");
        assert_eq!(summary.layers_compiled, 2);

        let reader = N40PackReader::parse(&pack).expect("parse pack");
        N40PackValidator::verify_all(&reader).expect("validate pack");

        let arch = reader
            .manifest
            .xylo_ext
            .xylo_arch
            .as_ref()
            .expect("xylo_arch");
        assert_eq!(arch.family, ArchFamily::Gemma4MoE);
        assert_eq!(arch.num_experts, Some(8));
        assert_eq!(arch.num_experts_per_tok, Some(2));
        assert!(arch.tie_word_embeddings);

        let got_names: BTreeSet<String> = reader
            .manifest
            .entries
            .iter()
            .map(|e| e.name.clone())
            .collect();
        let mut expected_names: BTreeSet<String> = [
            "embed_tokens",
            "embed_tokens_scales",
            "hadamard_max_block",
            // Layer 0 (sliding_attention: qkv_proj)
            "layer_00_input_layernorm",
            "layer_00_qkv_proj.n40",
            "layer_00_q_norm",
            "layer_00_k_norm",
            "layer_00_o_proj.n40",
            "layer_00_post_attention_layernorm",
            "layer_00_pre_feedforward_layernorm",
            "layer_00_gate_up_proj.n40",
            "layer_00_down_proj.n40",
            "layer_00_post_feedforward_layernorm_1",
            "layer_00_pre_feedforward_layernorm_2",
            "layer_00_moe_router_w",
            "layer_00_moe_router_scale",
            "layer_00_moe_per_expert_scale",
            "layer_00_moe_meta.json",
            "layer_00_post_feedforward_layernorm_2",
            "layer_00_post_feedforward_layernorm",
            "layer_00_layer_scalar",
            // Layer 1 (full_attention, attention_k_eq_v = true: qk_proj, no v_proj)
            "layer_01_input_layernorm",
            "layer_01_qk_proj.n40",
            "layer_01_q_norm",
            "layer_01_k_norm",
            "layer_01_o_proj.n40",
            "layer_01_post_attention_layernorm",
            "layer_01_pre_feedforward_layernorm",
            "layer_01_gate_up_proj.n40",
            "layer_01_down_proj.n40",
            "layer_01_post_feedforward_layernorm_1",
            "layer_01_pre_feedforward_layernorm_2",
            "layer_01_moe_router_w",
            "layer_01_moe_router_scale",
            "layer_01_moe_per_expert_scale",
            "layer_01_moe_meta.json",
            "layer_01_post_feedforward_layernorm_2",
            "layer_01_post_feedforward_layernorm",
            "layer_01_layer_scalar",
            // Final + metadata
            "final_norm",
            "lm_head.n40",
            "gemma4_config.json",
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "generation_config.json",
            "chat_template.jinja",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        for l in 0..2 {
            let meta_raw = reader
                .read_entry(&format!("layer_{l:02}_moe_meta.json"))
                .expect("read moe meta");
            let meta: MoeLayerMeta = serde_json::from_slice(&meta_raw).expect("parse moe meta");
            assert_eq!(meta.scoring, "gemma4_softmax_topk");
            assert_eq!(meta.activation, serde_json::json!({ "kind": "gelu_tanh" }));
            assert_eq!(meta.shared_intermediate_size, 0);
            assert_eq!(meta.moe_intermediate_size, 256);
            assert_eq!(meta.up_bank.k, 256);
            assert_eq!(meta.up_bank.n, 512);
            assert_eq!(meta.down_bank.k, 256);
            assert_eq!(meta.down_bank.n, 256);
            for bank in [&meta.up_bank, &meta.down_bank] {
                for g in &bank.groups {
                    expected_names.insert(g.template_n40.clone());
                    for ename in g.weg_entries.iter().flatten() {
                        expected_names.insert(ename.clone());
                    }
                    expected_names.insert(g.prm_entry.clone());
                    expected_names.insert(g.out_scales_entry.clone());
                    expected_names.insert(g.max_w_l2_entry.clone());
                }
            }
        }
        assert_eq!(got_names, expected_names);

        let check_entry_shape = |name: &str, want: &[u64]| {
            let ent = reader
                .manifest
                .find_entry(name)
                .unwrap_or_else(|| panic!("missing {name}"));
            assert_eq!(ent.dtype, Some(HostTensorDtype::Fp32), "{name}");
            assert_eq!(ent.shape, want, "{name}");
        };
        check_entry_shape("layer_00_pre_feedforward_layernorm_2", &[256]);
        check_entry_shape("layer_00_post_feedforward_layernorm_1", &[256]);
        check_entry_shape("layer_00_post_feedforward_layernorm_2", &[256]);
        check_entry_shape("layer_00_moe_router_w", &[8, 256]);
        check_entry_shape("layer_00_moe_router_scale", &[256]);
        check_entry_shape("layer_00_moe_per_expert_scale", &[8]);
        assert_eq!(
            reader
                .manifest
                .find_entry("chat_template.jinja")
                .expect("chat_template")
                .kind,
            EntryKind::ChatTemplate
        );
        assert_eq!(
            reader
                .manifest
                .find_entry("generation_config.json")
                .expect("generation_config")
                .kind,
            EntryKind::Config
        );

        let eval =
            eval_gemma4_moe_n40pack_chunks(&model, &pack, &[&tokens[..]]).expect("eval gemma4 moe");
        assert!(
            eval.mean_logit_cosine > 0.94 && eval.mean_kl_div < 0.05,
            "Gemma4MoE synthetic eval accuracy regression: cos={:.6} kl={:.6}",
            eval.mean_logit_cosine,
            eval.mean_kl_div
        );
    }

    #[test]
    fn gemma4_moe_w6_padded_down_group_and_ready_codes() {
        let cfg = Gemma4MoEConfig {
            moe_intermediate_size: 64,
            ..Gemma4MoEConfig::synthetic_tiny()
        };
        let model = SyntheticGemma4MoEModel::generate(cfg.clone(), 0x6E04_0006u64);
        let tokens: [usize; 6] = [2, 13, 37, 59, 83, 107];
        let calib = calibrate_gemma4_moe_fp32_chunks_rot(&model, &[&tokens[..]], None, false, 256)
            .expect("calibrate");

        // Exercise W6 zero-padding on `down` (K = 64 -> padded 128) with W8 `gate_up` (128 x 256).
        let mut expert_bits = Gemma4MoEExpertBitsMap::new();
        expert_bits.insert(0, (vec![8; cfg.num_experts], vec![6; cfg.num_experts]));
        expert_bits.insert(1, (vec![8; cfg.num_experts], vec![6; cfg.num_experts]));

        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            core_mode: CoreMode::Global8,
            oc_shards: 1,
            fuse_qkv_mlp: true,
            n40_version: 8,
            hadamard_max_block: 256,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..Default::default()
        };
        let (pack, _sum) = validate_gemma4_moe_plan(&model, &opts, Some(&expert_bits))
            .expect("plan")
            .compile_with_ready_dir(Some(&calib), None)
            .expect("compile padded W6 down");

        let reader = N40PackReader::parse(&pack).expect("parse w6 pack");
        N40PackValidator::verify_all(&reader).expect("validate w6 pack");
        assert!(
            reader
                .manifest
                .required_features
                .iter()
                .any(|f| f == FEATURE_W6_PLANES_V1)
        );
        assert!(
            reader
                .manifest
                .required_features
                .iter()
                .any(|f| f == FEATURE_A16_S8S8_V1)
        );
        assert!(
            reader
                .manifest
                .required_features
                .iter()
                .any(|f| f == FEATURE_HADAMARD_BLOCK_V1)
        );

        let meta_raw = reader
            .read_entry("layer_00_moe_meta.json")
            .expect("l0 moe meta");
        let meta: MoeLayerMeta = serde_json::from_slice(&meta_raw).expect("parse l0 moe meta");
        assert_eq!(meta.moe_intermediate_size, 64);
        assert_eq!(meta.down_bank.k, 128);
        assert_eq!(meta.down_bank.n, 256);
        let down_bits: Vec<u8> = meta.down_bank.groups.iter().map(|g| g.bits).collect();
        assert_eq!(down_bits, vec![6]);

        // Unpack W6 `down` template and confirm zero-padded trailing columns [64..128].
        let w6_tmpl_raw = reader
            .read_entry(&meta.down_bank.groups[0].template_n40)
            .expect("read w6 down tmpl");
        let w6_tmpl = N40File::parse(&w6_tmpl_raw).expect("parse w6 down tmpl");
        let mma = w6_tmpl.mma[0].decode_json().expect("decode mma");
        assert_eq!(
            mma["n40c_sim"]["w6_planes_v1"],
            serde_json::json!({"k": 128u32, "factor": 4u32, "a16_code_max": 8159u32})
        );
        let plan = load_sim_plan(&w6_tmpl).expect("sim plan");
        let SimOpKind::Linear {
            oc,
            ic,
            bank_interleaved,
            ..
        } = plan.ops[0].kind
        else {
            panic!("expected Linear op");
        };
        assert_eq!((oc, ic), (256, 128));
        let mut striped: Vec<(u64, &[u8])> = w6_tmpl.bundles[0]
            .blobs
            .iter()
            .filter(|b| b.kind == BlobKind::Weights)
            .map(|b| (b.locs.first().map_or(0, |l| l.npu_addr), b.data.as_slice()))
            .collect();
        striped.sort_by_key(|&(addr, _)| addr);
        let merged: Vec<u8> = striped
            .into_iter()
            .flat_map(|(_, s)| s.iter().copied())
            .collect();
        let (hp, lp) =
            n40c_quant::unpack_weights_npu40_w6_planes(&merged, oc, ic, bank_interleaved)
                .expect("unpack w6 planes");
        for r in 0..oc {
            for c in 64..128 {
                assert_eq!(hp[r * ic + c], 0i8, "non-zero W4 plane pad at ({r},{c})");
                assert_eq!(lp[r * ic + c], 0i8, "non-zero W2 plane pad at ({r},{c})");
            }
        }

        let eval =
            eval_gemma4_moe_n40pack_chunks(&model, &pack, &[&tokens[..]]).expect("eval w6 pack");
        assert!(
            eval.mean_logit_cosine > 0.94 && eval.mean_kl_div < 0.05,
            "padded W6 Gemma4MoE eval regression: cos={:.6} kl={:.6}",
            eval.mean_logit_cosine,
            eval.mean_kl_div
        );

        // Exercise external ready-codes layout (bit_plan.json + out_scales.bin + unpadded 64
        // down bank padded on load to 128 + strict mode rejecting missing static codes before
        // reading any weights).
        let tmp = TempDir::new("gemma4_moe_codes");
        write_ready_out_scales(&tmp.path().join("out_scales.bin"), &calib);
        std::fs::write(
            tmp.path().join("bit_plan.json"),
            serde_json::json!({
                "0": {"gate_up": vec![8u8; 8], "down": vec![6u8; 8]},
                "1": {"gate_up": vec![8u8; 8], "down": vec![6u8; 8]},
            })
            .to_string(),
        )
        .expect("write bit_plan.json");
        for l in 0..2 {
            for (tag, oc_b, ic_b, bits_b) in [
                ("gate_up", 128usize, 256usize, 8u8),
                ("down", 256usize, 64usize, 6u8),
            ] {
                let mut blob = Vec::new();
                let mut entries = Vec::new();
                for e in 0..8 {
                    let off = blob.len() as u64;
                    let mut w = if tag == "gate_up" {
                        model.read_expert_gate_up(l, e).expect("gu")
                    } else {
                        model.read_expert_down(l, e).expect("dn")
                    };
                    w.chunks_mut(ic_b)
                        .for_each(|row| fwht_blocks_inplace(row, 256));
                    let qw = quantize_per_channel_mse(&w, oc_b, ic_b, bits_b);
                    blob.extend(qw.qdata.iter().map(|&c| c as u8));
                    blob.extend_from_slice(&f32_slice_to_le_bytes(&qw.scales));
                    entries.push(serde_json::json!({"offset": off, "bits": bits_b}));
                }
                std::fs::write(tmp.path().join(format!("layer_{l:02}_{tag}.q")), &blob)
                    .expect("write bank q");
                std::fs::write(
                    tmp.path().join(format!("layer_{l:02}_{tag}.json")),
                    serde_json::json!({"oc": oc_b, "ic": ic_b, "experts": entries}).to_string(),
                )
                .expect("write bank json");
            }
        }
        let (pack_rc, _) = compile_gemma4_moe_to_n40pack_with_ready_dir(
            &model,
            &opts,
            None,
            None,
            Some(tmp.path()),
            false,
        )
        .expect("compile with external ready codes");
        let eval_rc = eval_gemma4_moe_n40pack_chunks(&model, &pack_rc, &[&tokens[..]])
            .expect("eval ready-codes pack");
        assert!(
            eval_rc.mean_logit_cosine > 0.98 && eval_rc.mean_kl_div < 0.05,
            "ready-codes pack eval regression: cos={:.6} kl={:.6}",
            eval_rc.mean_logit_cosine,
            eval_rc.mean_kl_div
        );

        let counting = CountingSource::new(&model);
        let err = compile_gemma4_moe_to_n40pack_with_ready_dir(
            &counting,
            &opts,
            None,
            None,
            Some(tmp.path()),
            true,
        )
        .expect_err("strict mode must fail when static codes are absent");
        assert!(err.to_string().contains("missing"), "unexpected err: {err}");
        assert_eq!(
            counting.read_count(),
            0,
            "strict ready-code check must fail before reading any weights"
        );

        std::fs::remove_file(tmp.path().join("layer_00_down.json")).unwrap();
        let mut partial = calib;
        partial
            .out_scales
            .retain(|key, _| !(key.starts_with("layer_00_moe_e") && key.ends_with("_down")));
        let plan = validate_gemma4_moe_plan(&counting, &opts, Some(&expert_bits)).unwrap();
        let err = plan
            .compile_with_ready_dir_strict(Some(&partial), Some(tmp.path()), false)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("layer_00_down") && err.contains("--calib-tokens-file"),
            "{err}"
        );
        assert_eq!(counting.read_count(), 0);
    }

    #[test]
    fn gemma4_dense_pack_bytes_unchanged_and_moe_detection_separate() {
        let dir = TempDir::new("gemma4_moe_cfg_sep");

        let layer_types: Vec<&str> = (0..30)
            .map(|i| {
                if i % 6 == 5 {
                    "full_attention"
                } else {
                    "sliding_attention"
                }
            })
            .collect();
        let moe_cfg_path = dir.path().join("moe_config.json");
        std::fs::write(
            &moe_cfg_path,
            serde_json::json!({
                "model_type": "gemma4",
                "eos_token_id": [1u32, 106u32],
                "tie_word_embeddings": true,
                "text_config": {
                    "model_type": "gemma4_text",
                    "enable_moe_block": true,
                    "attention_k_eq_v": true,
                    "bos_token_id": 2u32,
                    "eos_token_id": 1u32,
                    "final_logit_softcapping": 30.0f64,
                    "global_head_dim": 512usize,
                    "head_dim": 256usize,
                    "hidden_activation": "gelu_pytorch_tanh",
                    "hidden_size": 2816usize,
                    "hidden_size_per_layer_input": 0usize,
                    "intermediate_size": 2112usize,
                    "layer_types": layer_types,
                    "max_position_embeddings": 262_144usize,
                    "moe_intermediate_size": 704usize,
                    "num_attention_heads": 16usize,
                    "num_experts": 128usize,
                    "num_global_key_value_heads": 2usize,
                    "num_hidden_layers": 30usize,
                    "num_key_value_heads": 8usize,
                    "num_kv_shared_layers": 0usize,
                    "rms_norm_eps": 1e-6f64,
                    "rope_parameters": {
                        "full_attention": {"partial_rotary_factor": 0.25f64, "rope_theta": 1_000_000.0f64, "rope_type": "proportional"},
                        "sliding_attention": {"rope_theta": 10_000.0f64, "rope_type": "default"}
                    },
                    "sliding_window": 1024usize,
                    "tie_word_embeddings": true,
                    "top_k_experts": 8usize,
                    "vocab_size": 262_144usize,
                    "vocab_size_per_layer_input": 262_144usize
                }
            })
            .to_string(),
        )
        .expect("write moe config");
        assert!(is_gemma4_moe_config_json(&moe_cfg_path));
        assert!(!is_gemma4_config_json(&moe_cfg_path));
        let parsed = Gemma4MoEConfig::from_hf_config_json(&moe_cfg_path, "gemma-4-26B-A4B-it")
            .expect("parse 26B-A4B config");
        assert_eq!(parsed.base.hidden_size, 2816);
        assert_eq!(parsed.base.intermediate_size, 2112);
        assert_eq!(parsed.moe_intermediate_size, 704);
        assert_eq!(parsed.num_experts, 128);
        assert_eq!(parsed.top_k_experts, 8);
        assert!(parsed.base.layer_k_eq_v(5));
        assert!(!parsed.base.layer_k_eq_v(0));
        assert_eq!(parsed.base.layer_kv_heads(5), 2);
        assert_eq!(parsed.base.layer_kv_heads(0), 8);

        // Dense Gemma 4 pack keeps ArchFamily::Gemma4, zero MoE entries, and deterministic bytes.
        let dense_cfg_path = dir.path().join("dense_config.json");
        let dense_cfg_false_path = dir.path().join("dense_config_false.json");
        let dense_base_json = serde_json::json!({
            "model_type": "gemma4",
            "text_config": {
                "model_type": "gemma4_text",
                "hidden_size": 256usize,
                "intermediate_size": 512usize,
                "num_hidden_layers": 2usize,
                "num_attention_heads": 4usize,
                "num_key_value_heads": 2usize,
                "num_global_key_value_heads": 1usize,
                "head_dim": 64usize,
                "global_head_dim": 128usize,
                "attention_k_eq_v": true,
                "vocab_size": 512usize,
                "sliding_window": 4usize,
                "layer_types": ["sliding_attention", "full_attention"]
            }
        });
        let mut dense_false_json = dense_base_json.clone();
        dense_false_json["text_config"]["enable_moe_block"] = serde_json::json!(false);
        std::fs::write(&dense_cfg_path, dense_base_json.to_string()).expect("write dense");
        std::fs::write(&dense_cfg_false_path, dense_false_json.to_string())
            .expect("write dense false");
        assert!(is_gemma4_config_json(&dense_cfg_path));
        assert!(!is_gemma4_moe_config_json(&dense_cfg_path));
        assert!(is_gemma4_config_json(&dense_cfg_false_path));
        assert!(!is_gemma4_moe_config_json(&dense_cfg_false_path));

        let c_a = Gemma4Config::from_hf_config_json(&dense_cfg_path, "dense").expect("c_a");
        let c_b = Gemma4Config::from_hf_config_json(&dense_cfg_false_path, "dense").expect("c_b");
        let m_a = SyntheticGemma4Model::generate(c_a, 20261229);
        let m_b = SyntheticGemma4Model::generate(c_b, 20261229);
        let tokens: [usize; 4] = [3, 17, 42, 101];
        let (_, calib_a) =
            calibrate_gemma4_fp32_chunks_rot(&m_a, &[&tokens[..]], None, 0.0, 8, false, 64)
                .expect("calib a");
        let (_, calib_b) =
            calibrate_gemma4_fp32_chunks_rot(&m_b, &[&tokens[..]], None, 0.0, 8, false, 64)
                .expect("calib b");
        let opts = CompileLlmOptions {
            bits: 4,
            lm_head_bits: 8,
            core_mode: CoreMode::Single,
            oc_shards: 4,
            fuse_qkv_mlp: true,
            hadamard_max_block: 64,
            ..Default::default()
        };
        let (pack_a, _) = compile_gemma4_to_n40pack_calibrated(&m_a, &opts, Some(&calib_a))
            .expect("compile dense a");
        let (pack_b, _) = compile_gemma4_to_n40pack_calibrated(&m_b, &opts, Some(&calib_b))
            .expect("compile dense b");
        assert_eq!(pack_a, pack_b, "dense Gemma 4 pack bytes must be identical");

        let rdr = N40PackReader::parse(&pack_a).expect("parse dense pack");
        let arch = rdr.manifest.xylo_ext.xylo_arch.as_ref().expect("arch");
        assert_eq!(arch.family, ArchFamily::Gemma4);
        assert_eq!(arch.num_experts, None);
        assert_eq!(arch.num_experts_per_tok, None);
        assert!(!rdr.manifest.entries.iter().any(|e| e.name.contains("moe")
            || e.name.ends_with("_layernorm_1")
            || e.name.ends_with("_layernorm_2")));
        let g4_cfg_txt =
            String::from_utf8(rdr.read_entry("gemma4_config.json").expect("cfg")).expect("utf8");
        assert!(!g4_cfg_txt.contains("enable_moe_block"));
        assert!(!g4_cfg_txt.contains("num_experts"));
    }

    #[test]
    fn config_refuses_unsupported_fields_and_invalid_dimensions() {
        let base_json = serde_json::json!({
            "model_type": "gemma4",
            "text_config": {
                "model_type": "gemma4_text",
                "enable_moe_block": true,
                "attention_k_eq_v": true,
                "hidden_activation": "gelu_pytorch_tanh",
                "hidden_size": 256,
                "intermediate_size": 256,
                "moe_intermediate_size": 192,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "num_global_key_value_heads": 1,
                "head_dim": 64,
                "global_head_dim": 128,
                "num_hidden_layers": 2,
                "layer_types": ["sliding_attention", "full_attention"],
                "sliding_window": 4,
                "num_experts": 8,
                "top_k_experts": 2,
                "vocab_size": 256,
                "rms_norm_eps": 1e-6,
                "final_logit_softcapping": 30.0
            }
        });
        Gemma4MoEConfig::from_hf_config_str(&base_json.to_string(), "ok")
            .expect("baseline config must parse");

        type Change = fn(&mut Value);
        let cases: [(&str, Change); 16] = [
            ("enable_moe_block=false", |v| {
                v["text_config"]["enable_moe_block"] = serde_json::json!(false);
            }),
            ("hidden_size_per_layer_input>0", |v| {
                v["text_config"]["hidden_size_per_layer_input"] = serde_json::json!(64);
            }),
            ("num_kv_shared_layers>0", |v| {
                v["text_config"]["num_kv_shared_layers"] = serde_json::json!(1);
            }),
            ("use_double_wide_mlp=true", |v| {
                v["text_config"]["use_double_wide_mlp"] = serde_json::json!(true);
            }),
            ("attention_bias=true", |v| {
                v["text_config"]["attention_bias"] = serde_json::json!(true);
            }),
            ("mlp_bias=true", |v| {
                v["text_config"]["mlp_bias"] = serde_json::json!(true);
            }),
            ("attn_logit_softcapping", |v| {
                v["text_config"]["attn_logit_softcapping"] = serde_json::json!(50.0);
            }),
            ("rope_scaling", |v| {
                v["text_config"]["rope_scaling"] = serde_json::json!({"type": "linear"});
            }),
            ("unsupported hidden_activation", |v| {
                v["text_config"]["hidden_activation"] = serde_json::json!("silu");
            }),
            ("unsupported layer_type", |v| {
                v["text_config"]["layer_types"] =
                    serde_json::json!(["linear_attention", "full_attention"]);
            }),
            ("unsupported full rope_type", |v| {
                v["text_config"]["rope_parameters"] = serde_json::json!({
                    "full_attention": {"rope_type": "yarn", "rope_theta": 1_000_000.0}
                });
            }),
            ("sliding partial_rotary_factor != 1", |v| {
                v["text_config"]["rope_parameters"] = serde_json::json!({
                    "sliding_attention": {"partial_rotary_factor": 0.5}
                });
            }),
            ("top_k_experts > num_experts", |v| {
                v["text_config"]["top_k_experts"] = serde_json::json!(16);
            }),
            ("heads not divisible by kv heads", |v| {
                v["text_config"]["num_key_value_heads"] = serde_json::json!(3);
            }),
            ("odd head_dim", |v| {
                v["text_config"]["head_dim"] = serde_json::json!(63);
            }),
            ("wrong type for hidden_size", |v| {
                v["text_config"]["hidden_size"] = serde_json::json!("256");
            }),
        ];

        for (label, mutate) in cases {
            let mut j = base_json.clone();
            mutate(&mut j);
            assert!(
                Gemma4MoEConfig::from_hf_config_str(&j.to_string(), label).is_err(),
                "expected config error for {label}"
            );
        }

        // Checked arithmetic prevents overflow on huge config sizes.
        let mut overflow_cfg = Gemma4MoEConfig::synthetic_tiny();
        overflow_cfg.base.vocab_size = usize::MAX / 2;
        assert!(
            overflow_cfg.validate().is_err(),
            "overflowing vocab_size * hidden_size must fail"
        );
    }

    #[test]
    fn refuses_wrong_or_superfluous_tensors_and_unsupported_options() {
        let cfg = Gemma4MoEConfig::synthetic_tiny();
        let base_model = SyntheticGemma4MoEModel::generate(cfg.clone(), 0x1234);
        let good_opts = CompileLlmOptions {
            bits: 4,
            lm_head_bits: 8,
            core_mode: CoreMode::Global8,
            ..Default::default()
        };
        validate_gemma4_moe_plan(&base_model, &good_opts, None).expect("baseline plan");

        // Wrong tensor shape.
        let mut bad_shape = SyntheticGemma4MoEModel::generate(cfg.clone(), 0x1234);
        bad_shape
            .tensors
            .insert("norm.weight".to_string(), (vec![128], vec![1.0; 128]));
        assert!(validate_gemma4_moe_plan(&bad_shape, &good_opts, None).is_err());

        // Superfluous v_proj on attention_k_eq_v full layer (layer 1).
        let mut extra_v = SyntheticGemma4MoEModel::generate(cfg.clone(), 0x1234);
        extra_v.tensors.insert(
            "layers.1.self_attn.v_proj.weight".to_string(),
            (vec![128, 256], vec![0.0; 128 * 256]),
        );
        assert!(validate_gemma4_moe_plan(&extra_v, &good_opts, None).is_err());

        // Superfluous attention bias.
        let mut extra_bias = SyntheticGemma4MoEModel::generate(cfg.clone(), 0x1234);
        extra_bias.tensors.insert(
            "layers.0.self_attn.q_proj.bias".to_string(),
            (vec![256], vec![0.0; 256]),
        );
        assert!(validate_gemma4_moe_plan(&extra_bias, &good_opts, None).is_err());

        // Superfluous PLE tensor.
        let mut extra_ple = SyntheticGemma4MoEModel::generate(cfg.clone(), 0x1234);
        extra_ple.tensors.insert(
            "embed_tokens_per_layer.weight".to_string(),
            (vec![256, 64], vec![0.0; 256 * 64]),
        );
        assert!(validate_gemma4_moe_plan(&extra_ple, &good_opts, None).is_err());

        // Unsupported options rejected upfront.
        let bad_opts = [
            (
                "smoothquant",
                CompileLlmOptions {
                    weight_method: WeightQuantMethod::SmoothQuant { alpha: 0.5 },
                    ..good_opts.clone()
                },
            ),
            (
                "smooth_alpha",
                CompileLlmOptions {
                    smooth_alpha: Some(0.5),
                    ..good_opts.clone()
                },
            ),
            (
                "calib_prior_lambda",
                CompileLlmOptions {
                    calib_prior_lambda: Some(0.05),
                    ..good_opts.clone()
                },
            ),
            (
                "max_layers=0",
                CompileLlmOptions {
                    max_layers: Some(0),
                    ..good_opts.clone()
                },
            ),
            (
                "prefill_batch=1",
                CompileLlmOptions {
                    prefill_batch: 1,
                    ..good_opts.clone()
                },
            ),
            (
                "prefill_rows",
                CompileLlmOptions {
                    prefill_rows: BTreeMap::from([("q_proj".to_string(), 8usize)]),
                    ..good_opts.clone()
                },
            ),
            (
                "core_mode=Multi",
                CompileLlmOptions {
                    core_mode: CoreMode::Multi,
                    ..good_opts.clone()
                },
            ),
            (
                "decode_global4 without Global8",
                CompileLlmOptions {
                    core_mode: CoreMode::Single,
                    decode_global4: true,
                    ..good_opts.clone()
                },
            ),
            (
                "negative gptq damping",
                CompileLlmOptions {
                    weight_method: WeightQuantMethod::Gptq {
                        damp_percent: -0.01,
                        actorder: true,
                        block_size: 128,
                    },
                    ..good_opts.clone()
                },
            ),
            (
                "non-power-of-two hadamard_max_block",
                CompileLlmOptions {
                    hadamard_max_block: 96,
                    ..good_opts.clone()
                },
            ),
            (
                "W6 without A16",
                CompileLlmOptions {
                    bits: 6,
                    ..good_opts.clone()
                },
            ),
        ];
        for (label, o) in bad_opts {
            assert!(
                validate_gemma4_moe_plan(&base_model, &o, None).is_err(),
                "expected option rejection for {label}"
            );
        }

        // Out-of-range expert_bits_map layer.
        let mut oob_bits = Gemma4MoEExpertBitsMap::new();
        oob_bits.insert(2, (vec![4; cfg.num_experts], vec![4; cfg.num_experts]));
        assert!(validate_gemma4_moe_plan(&base_model, &good_opts, Some(&oob_bits)).is_err());
    }

    #[test]
    fn a16_requires_a_projection_in_selected_layers() {
        let cfg = Gemma4MoEConfig::synthetic_tiny();
        let model = SyntheticGemma4MoEModel::generate(cfg.clone(), 0xA160);

        // Layer 0 is sliding (qkv_proj), layer 1 is full with k_eq_v (qk_proj).
        let opts_l0_only = CompileLlmOptions {
            bits: 4,
            lm_head_bits: 8,
            core_mode: CoreMode::Global8,
            fuse_qkv_mlp: true,
            n40_version: 8,
            max_layers: Some(1),
            a16_projs: BTreeSet::from(["qk_proj".to_string()]),
            ..Default::default()
        };
        assert!(!cfg.emits_any_a16(&opts_l0_only));
        // Compiles cleanly without calibration since no A16 projection is emitted.
        validate_gemma4_moe_plan(&model, &opts_l0_only, None)
            .expect("plan")
            .compile_with_ready_dir(None, None)
            .expect("no A16 emitted in layer 0");

        let opts_all_layers = CompileLlmOptions {
            max_layers: None,
            ..opts_l0_only
        };
        assert!(cfg.emits_any_a16(&opts_all_layers));
        // Without calibration and without allow_uncalibrated_a16, must fail before reading weights.
        let counting = CountingSource::new(&model);
        assert!(
            validate_gemma4_moe_plan(&counting, &opts_all_layers, None)
                .expect("plan")
                .compile_with_ready_dir(None, None)
                .is_err()
        );
        assert_eq!(counting.read_count(), 0);
    }

    #[test]
    fn out_of_range_token_ids_and_truncated_safetensors_are_refused() {
        let cfg = Gemma4MoEConfig::synthetic_tiny();
        let model = SyntheticGemma4MoEModel::generate(cfg.clone(), 0x5AFE);
        let dir = TempDir::new("gemma4_moe_safetensors");
        write_synthetic_checkpoint(dir.path(), &model);

        let st_src = Gemma4MoESafetensorsDir::open(dir.path()).expect("open safetensors");
        let oob_tokens = [0usize, cfg.base.vocab_size];
        assert!(
            st_src
                .read_rows_f32("embed_tokens.weight", &oob_tokens)
                .is_err()
        );
        assert!(forward_gemma4_moe_fp32_with_hooks(&st_src, &oob_tokens, &[]).is_err());
        assert!(
            calibrate_gemma4_moe_fp32_chunks_rot(&st_src, &[&oob_tokens[..]], None, false, 0)
                .is_err()
        );

        // Valid safetensors roundtrip compile + eval, and eval refuses out-of-range tokens.
        let tokens = [1usize, 5, 19, 43];
        let calib = calibrate_gemma4_moe_fp32_chunks_rot(&st_src, &[&tokens[..]], None, false, 64)
            .expect("calib st");
        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            core_mode: CoreMode::Global8,
            n40_version: 8,
            hadamard_max_block: 64,
            ..Default::default()
        };
        let (pack, _) = validate_gemma4_moe_plan(&st_src, &opts, None)
            .expect("plan st")
            .compile_with_ready_dir(Some(&calib), None)
            .expect("compile st");
        let eval = eval_gemma4_moe_n40pack_chunks(&st_src, &pack, &[&tokens[..]]).expect("eval st");
        assert!(eval.mean_logit_cosine > 0.98);
        assert!(eval_gemma4_moe_n40pack_chunks(&st_src, &pack, &[&oob_tokens[..]]).is_err());

        // Truncated safetensors shard is rejected upfront during plan validation.
        let shard_path = dir.path().join("model.safetensors");
        let mut raw = std::fs::read(&shard_path).expect("read shard");
        raw.truncate(raw.len() - 16);
        std::fs::write(&shard_path, raw).expect("write truncated shard");
        let trunc_src = Gemma4MoESafetensorsDir::open(dir.path()).expect("open truncated header");
        assert!(
            validate_gemma4_moe_plan(&trunc_src, &opts, None).is_err(),
            "truncated safetensors shard must fail upfront in validate_gemma4_moe_plan"
        );

        // Unsupported dtype (I32) in safetensors is rejected upfront.
        let bad_dtype_dir = TempDir::new("gemma4_moe_bad_dtype");
        write_synthetic_checkpoint(bad_dtype_dir.path(), &model);
        let mut names: Vec<&String> = model.tensors.keys().collect();
        names.sort();
        let tensors: Vec<(String, &str, Vec<usize>, Vec<u8>)> = names
            .into_iter()
            .map(|name| {
                let (shape, vals) = &model.tensors[name];
                let dt = if name == "norm.weight" { "I32" } else { "F32" };
                (
                    format!("{}{name}", cfg.base.weight_prefix),
                    dt,
                    shape.clone(),
                    f32_slice_to_le_bytes(vals),
                )
            })
            .collect();
        write_safetensors_file(&bad_dtype_dir.path().join("model.safetensors"), &tensors);
        let bad_dt_src = Gemma4MoESafetensorsDir::open(bad_dtype_dir.path()).expect("open bad dt");
        assert!(
            validate_gemma4_moe_plan(&bad_dt_src, &opts, None).is_err(),
            "unsupported safetensors dtype must fail upfront"
        );
    }

    #[test]
    fn gptq_uses_shared_inputs_handles_unrouted_experts_and_refuses_bad_calibration() {
        let mut cfg = Gemma4MoEConfig::synthetic_tiny();
        cfg.base.global_head_dim = 64;
        cfg.base.num_global_key_value_heads = 2;
        let mut model = SyntheticGemma4MoEModel::generate(cfg.clone(), 0x6970);
        // Construct layer 0 router weights so at least two experts in 0..4 always score >= 0
        // and tie-break ahead of expert 7 (all-zero row), guaranteeing expert 7 is unrouted.
        let h = cfg.base.hidden_size;
        let rw = &mut model
            .tensors
            .get_mut("layers.0.router.proj.weight")
            .expect("router w")
            .1;
        rw.fill(0.0);
        rw[0] = 10.0;
        rw[h] = -10.0;
        rw[2 * h + 1] = 10.0;
        rw[3 * h + 1] = -10.0;

        let tokens = [1usize, 2, 3, 4];
        let calib = calibrate_gemma4_moe_fp32_chunks_rot(&model, &[&tokens[..]], None, true, 64)
            .expect("calibrate gptq");

        // Verify unrouted expert 7 in layer 0 was recorded as an empty calib_inputs entry.
        let unrouted_key = "layer_00_moe_e007_gate_up";
        assert!(
            calib
                .calib_inputs
                .get(unrouted_key)
                .is_some_and(Vec::is_empty),
            "expected layer 0 expert 7 to be unrouted and recorded as empty"
        );

        let gptq_opts = CompileLlmOptions {
            bits: 4,
            lm_head_bits: 8,
            core_mode: CoreMode::Global8,
            fuse_qkv_mlp: false,
            n40_version: 8,
            hadamard_max_block: 64,
            weight_method: WeightQuantMethod::Gptq {
                damp_percent: 0.01,
                actorder: true,
                block_size: 128,
            },
            ..Default::default()
        };

        let (pack, _) = validate_gemma4_moe_plan(&model, &gptq_opts, None)
            .expect("plan gptq")
            .compile_with_ready_dir(Some(&calib), None)
            .expect("compile gptq with unrouted expert");
        let reader = N40PackReader::parse(&pack).expect("parse gptq pack");
        let q_meta = reader
            .manifest
            .xylo_ext
            .xylo_quant
            .as_ref()
            .expect("xylo_quant");
        let l0_gu = q_meta
            .layers
            .iter()
            .find(|m| m.name == "layer_00_moe_gate_up_proj")
            .expect("l0 moe gate_up quant meta");
        assert_eq!(
            l0_gu.method,
            QuantMethodTag::Mixed,
            "layer with both routed GPTQ experts and unrouted MSE experts must be QuantMethodTag::Mixed"
        );

        // Missing calibration activation key must fail before reading weights.
        let mut missing_calib = calib.clone();
        missing_calib.calib_inputs.remove("layer_00_q_proj");
        let counting = CountingSource::new(&model);
        assert!(
            validate_gemma4_moe_plan(&counting, &gptq_opts, None)
                .expect("plan")
                .compile_with_ready_dir(Some(&missing_calib), None)
                .is_err()
        );
        assert_eq!(counting.read_count(), 0);

        // Wrong channel width must fail before reading weights.
        let mut bad_width = calib.clone();
        bad_width
            .calib_inputs
            .insert("layer_00_q_proj".to_string(), vec![vec![0.0; h - 1]]);
        assert!(
            validate_gemma4_moe_plan(&counting, &gptq_opts, None)
                .expect("plan")
                .compile_with_ready_dir(Some(&bad_width), None)
                .is_err()
        );
        assert_eq!(counting.read_count(), 0);

        // Non-finite calibration activation must fail before reading weights.
        let mut nan_calib = calib.clone();
        nan_calib
            .calib_inputs
            .get_mut("layer_00_q_proj")
            .expect("q_proj calib")[0][0] = f32::NAN;
        assert!(
            validate_gemma4_moe_plan(&counting, &gptq_opts, None)
                .expect("plan")
                .compile_with_ready_dir(Some(&nan_calib), None)
                .is_err()
        );
        assert_eq!(counting.read_count(), 0);
    }

    #[test]
    fn heterogeneous_expert_quant_meta_and_eval_rejects_corrupted_pack() {
        let cfg = Gemma4MoEConfig::synthetic_tiny();
        let model = SyntheticGemma4MoEModel::generate(cfg.clone(), 0xCAFE);
        let tokens = [2usize, 9, 21, 55];
        let calib = calibrate_gemma4_moe_fp32_chunks_rot(&model, &[&tokens[..]], None, false, 64)
            .expect("calib");

        // Exercise all four widths (6, 4, 8, 2) in layer 0 `gate_up` and put W4 first / W6 second
        // in layer 0 `down` so expert 0 is W4 while group 1 is W6.
        let mut expert_bits = Gemma4MoEExpertBitsMap::new();
        expert_bits.insert(
            0,
            (vec![6, 6, 4, 4, 8, 8, 2, 2], vec![4, 4, 4, 4, 6, 6, 6, 6]),
        );
        expert_bits.insert(1, (vec![4; cfg.num_experts], vec![4; cfg.num_experts]));
        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            core_mode: CoreMode::Global8,
            fuse_qkv_mlp: true,
            n40_version: 8,
            hadamard_max_block: 64,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..Default::default()
        };
        let (pack, _) = validate_gemma4_moe_plan(&model, &opts, Some(&expert_bits))
            .expect("plan")
            .compile_with_ready_dir(Some(&calib), None)
            .expect("compile");

        let reader = N40PackReader::parse(&pack).expect("parse");
        let q_meta = reader
            .manifest
            .xylo_ext
            .xylo_quant
            .as_ref()
            .expect("xylo_quant");
        let g0 = q_meta
            .layers
            .iter()
            .find(|m| m.name == "layer_00_moe_down_g0")
            .expect("g0 quant meta");
        let g1 = q_meta
            .layers
            .iter()
            .find(|m| m.name == "layer_00_moe_down_g1")
            .expect("g1 quant meta");
        assert_eq!(g0.weight_bits, 4);
        assert!(g0.w6_planes.is_none(), "W4 group must not carry w6_planes");
        assert_eq!(g1.weight_bits, 6);
        assert_eq!(
            g1.w6_planes.as_ref().map(|w| w.k),
            Some(256),
            "W6 group must carry padded w6_planes.k"
        );

        // 1. Wrong ArchFamily in xylo_arch is rejected.
        let bad_family = rebuild_pack_with_edits(
            &pack,
            |ext| {
                ext.xylo_arch.as_mut().expect("arch").family = ArchFamily::Gemma4;
            },
            |_| {},
            |_| false,
        );
        assert!(eval_gemma4_moe_n40pack_chunks(&model, &bad_family, &[&tokens[..]]).is_err());

        // 2. Missing hadamard_max_block with FEATURE_HADAMARD_BLOCK_V1 is rejected.
        let missing_had =
            rebuild_pack_with_edits(&pack, |_| {}, |_| {}, |name| name == "hadamard_max_block");
        assert!(eval_gemma4_moe_n40pack_chunks(&model, &missing_had, &[&tokens[..]]).is_err());

        // 3. Conflicting fused + unfused attention projections are rejected.
        let dummy_n40 = reader
            .read_entry("layer_00_o_proj.n40")
            .expect("read o_proj");
        let conflicting = rebuild_pack_with_edits(
            &pack,
            |_| {},
            |b| {
                b.add_n40_subgraph("layer_00_q_proj.n40", &dummy_n40)
                    .expect("add conflicting q_proj");
            },
            |_| false,
        );
        assert!(eval_gemma4_moe_n40pack_chunks(&model, &conflicting, &[&tokens[..]]).is_err());

        // 4. Corrupted MoeLayerMeta scoring is rejected.
        let mut meta: MoeLayerMeta = serde_json::from_slice(
            &reader
                .read_entry("layer_00_moe_meta.json")
                .expect("read meta"),
        )
        .expect("parse meta");
        meta.scoring = "softmax_top_k".to_string();
        let bad_meta_bytes = serde_json::to_vec(&meta).expect("ser meta");
        let bad_meta = rebuild_pack_with_edits(
            &pack,
            |_| {},
            |b| {
                b.add_config("layer_00_moe_meta.json", &bad_meta_bytes)
                    .expect("add bad meta");
            },
            |name| name == "layer_00_moe_meta.json",
        );
        assert!(eval_gemma4_moe_n40pack_chunks(&model, &bad_meta, &[&tokens[..]]).is_err());
    }
}
