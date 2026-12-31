// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Calibrate, compile and evaluate `GLM-4.7-Flash` (`Glm4MoeLiteForCausalLM`,
//! `model_type: "glm4_moe_lite"`).
//!
//! Multi-head Latent Attention (MLA), dense prefix MLP, shared expert and `lm_head` projections
//! use standalone PCIe NPU card `.n40` subgraphs. Routed expert projections use template `.n40`
//! programs with banked weight and parameter slabs supporting heterogeneous width groups
//! (W2/W4/W6/W8) and optional external solved codes. Multi-token prediction (MTP) layers at
//! `layer_idx >= num_hidden_layers` are ignored.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use n40c_container::N40File;
use n40c_ext::{
    ArchComponentRef, ArchFamily, BundleEntryMeta, EntryKind, FEATURE_HADAMARD_BLOCK_V1,
    HostTensorDtype, LayerQuantMeta, N40PackBuilder, N40PackReader, N40PackValidator,
    QuantMethodTag, QuantScheme, TensorLayout, W6PlanesMeta, XyloArch, XyloDynParams, XyloExt,
    XyloIoHints, XyloQuant,
};
use n40c_quant::{NPU40_W6_A16_CODE_MAX, NPU40_W6_PLANE_FACTOR, PortableMath, WeightQuantMethod};
use n40c_sim::{load_sim_plan, plan::SimOpKind, validate_container};
use n40c_target::{
    Npu40GemmSpec, BatchedGemmKnobs, CoreMode, compile_npu40_gemm, compile_npu40_gemm_variants,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::gemma4::{compute_shard_count_for_mode_resident_checked, shards_fit_resident_budget};
use crate::llm::{
    CompileLlmOptions, CompileLlmSummary, LlamaCalibData, LlmEvalReport, SafetensorEntry,
    argmax_f32, bf16_to_f32, check_a16_calib_entry, cosine_f32, embed_token_rows, f16_to_f32,
    f32_slice_to_le_bytes, fwht_blocks_inplace, fwht_vecs, index_safetensors_dir,
    kl_divergence_logits, load_optional_pack_host_tensor, load_pack_hadamard_max_block,
    matmul_batch_f32, matrix_row_rms, nll_for_target, o16_fallback_step, o16_out_step,
    partition_oc_shards, rms_norm_f32, silu_f32,
};
use crate::qwen4_moe::{
    CompileAcc, MoeBankMeta, MoeLayerMeta, Qwen4MoEExpertBitsMap, check_shape,
    compile_moe_expert_bank, load_expert_bank, load_qwen4_ready_out_scales, projection_input_scale,
    quantize_matrix_strict, record_calib_proj, validate_gptq_calib_rows, validate_hadamard_block,
};
use crate::ready_codes::{
    QWEN4_CODES_ENV, ReadyCodes, has_split_out_scales, has_static_out_scale, strict_from_env,
};
use crate::sim::{CachedNpu40Linear, SimShard, run_shards_batch};
use crate::{EmitError, Result};

/// Default epsilon of `Glm4MoeLiteRMSNorm` used for `q_a_layernorm` and `kv_a_layernorm`
/// (`modeling_glm4_moe_lite.py` constructs both without passing `config.rms_norm_eps`).
const MLA_LATENT_NORM_EPS: f32 = 1e-6;

type ExpertWeights = (Vec<f32>, Vec<f32>, Vec<f32>);

/// Per-layer `(gate_up_bits_per_expert, down_bits_per_expert)` overrides for heterogeneous MoE
/// expert width groups (2, 4, 6, or 8 bits per expert and per matrix).
pub type Glm4MoELiteExpertBitsMap = Qwen4MoEExpertBitsMap;

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).p_exp())
}

fn swiglu_vec(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up.iter())
        .map(|(&g, &u)| silu_f32(g) * u)
        .collect()
}

fn quantize_embed_rows_q8(embed: &[f32], vocab: usize, h: usize) -> (Vec<u8>, Vec<f32>) {
    let mut q8 = vec![0u8; vocab * h];
    let mut scales = vec![1.0f32; vocab];
    q8.par_chunks_mut(h)
        .zip(scales.par_iter_mut())
        .enumerate()
        .for_each(|(r, (dst, scale_out))| {
            let row = &embed[r * h..(r + 1) * h];
            let amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let sc = if amax > 0.0 { amax / 127.0 } else { 1.0 };
            let inv = 1.0 / sc;
            *scale_out = sc;
            for (d, &v) in dst.iter_mut().zip(row.iter()) {
                *d = (v * inv).round().clamp(-127.0, 127.0) as i8 as u8;
            }
        });
    (q8, scales)
}

fn mla_rope_cos_sin(
    rope_dim: usize,
    partial_rotary_factor: f64,
    pos: usize,
    rope_theta: f64,
) -> (Vec<f32>, Vec<f32>) {
    let dim = (((rope_dim as f64) * partial_rotary_factor).round() as usize).min(rope_dim) & !1;
    let half = dim / 2;
    let mut cos = Vec::with_capacity(half);
    let mut sin = Vec::with_capacity(half);
    for i in 0..half {
        let inv_freq = rope_theta.p_powf(2.0 * (i as f64) / (dim as f64)).recip();
        let angle = (pos as f64) * inv_freq;
        cos.push(angle.p_cos() as f32);
        sin.push(angle.p_sin() as f32);
    }
    (cos, sin)
}

/// Apply RoPE to one `qk_rope_head_dim` slice, matching either
/// `apply_rotary_pos_emb_interleave` (`interleaved = true`) or `apply_rotary_pos_emb`
/// (`interleaved = false`) in `modeling_glm4_moe_lite.py`.
fn apply_mla_rope_slice(x: &mut [f32], cos: &[f32], sin: &[f32], interleaved: bool) {
    let half = cos.len();
    if half == 0 {
        return;
    }
    if interleaved {
        let mut out = vec![0.0f32; 2 * half];
        for i in 0..half {
            let x1 = x[2 * i];
            let x2 = x[2 * i + 1];
            out[i] = x1 * cos[i] - x2 * sin[i];
            out[half + i] = x2 * cos[i] + x1 * sin[i];
        }
        x[..2 * half].copy_from_slice(&out);
    } else {
        for i in 0..half {
            let x1 = x[i];
            let x2 = x[half + i];
            x[i] = x1 * cos[i] - x2 * sin[i];
            x[half + i] = x2 * cos[i] + x1 * sin[i];
        }
    }
}

/// Exact FP32 causal Multi-head Latent Attention step for one query token against the cached
/// per-head `k_nope`, shared MQA `k_rot`, and per-head `v` states.
#[allow(clippy::too_many_arguments)]
fn causal_mla_step_f32(
    q_heads: &[f32],
    k_nope_cache: &[Vec<f32>],
    k_rot_cache: &[Vec<f32>],
    v_cache: &[Vec<f32>],
    n_heads: usize,
    qk_nope_dim: usize,
    qk_rope_dim: usize,
    v_head_dim: usize,
    scale: f64,
) -> Vec<f32> {
    let qk_hd = qk_nope_dim + qk_rope_dim;
    let seq_len = k_nope_cache.len();
    let mut out = vec![0.0f32; n_heads * v_head_dim];
    for h in 0..n_heads {
        let qp = &q_heads[h * qk_hd..h * qk_hd + qk_nope_dim];
        let qr = &q_heads[h * qk_hd + qk_nope_dim..(h + 1) * qk_hd];
        let mut scores = Vec::with_capacity(seq_len);
        let mut max_s = f64::NEG_INFINITY;
        for (kn_all, kr) in k_nope_cache.iter().zip(k_rot_cache.iter()) {
            let kn = &kn_all[h * qk_nope_dim..(h + 1) * qk_nope_dim];
            let dot_nope: f64 = qp
                .iter()
                .zip(kn.iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let dot_rope: f64 = qr
                .iter()
                .zip(kr.iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let s = (dot_nope + dot_rope) * scale;
            max_s = max_s.max(s);
            scores.push(s);
        }
        let mut sum_e = 0.0f64;
        for s in &mut scores {
            *s = (*s - max_s).p_exp();
            sum_e += *s;
        }
        let inv = 1.0 / sum_e.max(1e-30);
        let oh = &mut out[h * v_head_dim..(h + 1) * v_head_dim];
        for (&w, vt) in scores.iter().zip(v_cache.iter()) {
            let p = (w * inv) as f32;
            let vh = &vt[h * v_head_dim..(h + 1) * v_head_dim];
            for (d, &vv) in oh.iter_mut().zip(vh.iter()) {
                *d += p * vv;
            }
        }
    }
    out
}

/// Deterministic `Glm4MoeLiteTopkRouter` matching `modeling_glm4_moe_lite.py`: sigmoid scores,
/// `e_score_correction_bias` added only for top-k selection (with optional group filtering when
/// `n_group > 1`), optional top-k weight normalization (`+ 1e-20`), and `routed_scaling_factor`.
#[allow(clippy::too_many_arguments)]
fn route_glm4_token_f32(
    x: &[f32],
    router_w: &[f32],
    router_bias: Option<&[f32]>,
    num_experts: usize,
    top_k: usize,
    n_group: usize,
    topk_group: usize,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
) -> Vec<(usize, f32)> {
    let h = x.len();
    let mut scores = Vec::with_capacity(num_experts);
    let mut choices = Vec::with_capacity(num_experts);
    for e in 0..num_experts {
        let row = &router_w[e * h..(e + 1) * h];
        let dot: f32 = x.iter().zip(row.iter()).map(|(&a, &b)| a * b).sum();
        let s = sigmoid_f32(dot);
        let sel = s + router_bias.map_or(0.0, |b| b[e]);
        scores.push(s);
        choices.push(sel);
    }
    if n_group > 1 && topk_group < n_group && num_experts.is_multiple_of(n_group) {
        let per_group = num_experts / n_group;
        let mut group_scores: Vec<(usize, f32)> = (0..n_group)
            .map(|g| {
                let mut vals = choices[g * per_group..(g + 1) * per_group].to_vec();
                vals.sort_by(|a, b| b.total_cmp(a));
                let sum2: f32 = vals.into_iter().take(2).sum();
                (g, sum2)
            })
            .collect();
        group_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut keep = vec![false; n_group];
        for &(g, _) in group_scores.iter().take(topk_group) {
            keep[g] = true;
        }
        for (g, &ok) in keep.iter().enumerate() {
            if !ok {
                choices[g * per_group..(g + 1) * per_group].fill(f32::NEG_INFINITY);
            }
        }
    }
    let mut scored: Vec<(usize, f32, f32)> = (0..num_experts)
        .map(|e| (e, choices[e], scores[e]))
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(top_k);
    let denom: f32 = if norm_topk_prob {
        scored.iter().map(|(_, _, w)| *w).sum::<f32>() + 1e-20
    } else {
        1.0
    };
    scored
        .into_iter()
        .map(|(eid, _, w)| (eid, (w / denom) * routed_scaling_factor))
        .collect()
}

// ============================================================================
// Configuration & Detection
// ============================================================================

/// Returns `true` when `config_path` describes a `Glm4MoeLiteForCausalLM` (`glm4_moe_lite`)
/// checkpoint.
pub fn is_glm4_moe_lite_config_json(config_path: &Path) -> bool {
    let Ok(txt) = std::fs::read_to_string(config_path) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<Value>(&txt) else {
        return false;
    };
    let check_mt = |obj: &Value| {
        obj.get("model_type")
            .and_then(Value::as_str)
            .is_some_and(|s| s.eq_ignore_ascii_case("glm4_moe_lite"))
    };
    if check_mt(&v) || v.get("text_config").is_some_and(check_mt) {
        return true;
    }
    v.get("architectures")
        .and_then(Value::as_array)
        .is_some_and(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .any(|s| s.eq_ignore_ascii_case("Glm4MoeLiteForCausalLM"))
        })
}

fn default_true() -> bool {
    true
}

fn default_one_usize() -> usize {
    1
}

fn default_partial_rotary() -> f64 {
    1.0
}

/// Parsed configuration for `GLM-4.7-Flash` (`Glm4MoeLiteForCausalLM`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Glm4MoELiteConfig {
    pub model_name: String,
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub first_k_dense_replace: usize,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub routed_scaling_factor: f32,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    #[serde(default = "default_one_usize")]
    pub n_group: usize,
    #[serde(default = "default_one_usize")]
    pub topk_group: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rope_theta: f64,
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f64,
    #[serde(default = "default_true")]
    pub rope_interleave: bool,
    pub rms_norm_eps: f32,
    pub bos_token_id: Option<u32>,
    #[serde(rename = "eos_token_id")]
    pub eos_token_ids: Vec<u32>,
    pub tie_word_embeddings: bool,
}

impl Glm4MoELiteConfig {
    pub fn from_hf_config_str(text: &str, fallback_name: &str) -> Result<Self> {
        let top: Value = serde_json::from_str(text)
            .map_err(|e| EmitError::Other(format!("parsing GLM-4 MoE Lite config: {e}")))?;
        let v = top
            .get("text_config")
            .filter(|x| x.is_object())
            .unwrap_or(&top);

        let integer = |key: &str| -> Result<Option<usize>> {
            v.get(key)
                .filter(|val| !val.is_null())
                .map(|val| {
                    val.as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .ok_or_else(|| {
                            EmitError::Other(format!(
                                "GLM-4 MoE Lite config field '{key}' must be an unsigned integer"
                            ))
                        })
                })
                .transpose()
        };
        let required = |key: &str| -> Result<usize> {
            integer(key)?.ok_or_else(|| {
                EmitError::Other(format!(
                    "GLM-4 MoE Lite config missing required field '{key}'"
                ))
            })
        };
        let number = |obj: &Value, key: &str| -> Result<Option<f64>> {
            obj.get(key)
                .filter(|val| !val.is_null())
                .map(|val| {
                    val.as_f64().ok_or_else(|| {
                        EmitError::Other(format!(
                            "GLM-4 MoE Lite config field '{key}' must be a number"
                        ))
                    })
                })
                .transpose()
        };
        let flag = |obj: &Value, key: &str| -> Result<Option<bool>> {
            obj.get(key)
                .filter(|val| !val.is_null())
                .map(|val| {
                    val.as_bool().ok_or_else(|| {
                        EmitError::Other(format!(
                            "GLM-4 MoE Lite config field '{key}' must be a boolean"
                        ))
                    })
                })
                .transpose()
        };
        let set = |key: &str| v.get(key).filter(|x| !x.is_null());

        for (key, supported) in [
            ("hidden_act", serde_json::json!("silu")),
            ("attention_bias", serde_json::json!(false)),
            ("mlp_bias", serde_json::json!(false)),
            ("scoring_func", serde_json::json!("sigmoid")),
            ("topk_method", serde_json::json!("noaux_tc")),
            ("moe_layer_freq", serde_json::json!(1)),
        ] {
            if let Some(got) = set(key)
                && *got != supported
            {
                return Err(EmitError::Other(format!(
                    "GLM-4 MoE Lite: {key} {got} is not supported, only {supported}"
                )));
            }
        }
        if set("rope_scaling").is_some() {
            return Err(EmitError::Other(
                "GLM-4 MoE Lite: rope_scaling is not supported".into(),
            ));
        }
        let rope_parameters = set("rope_parameters").unwrap_or(&Value::Null);
        if !rope_parameters.is_null() && !rope_parameters.is_object() {
            return Err(EmitError::Other(
                "GLM-4 MoE Lite: rope_parameters must be a JSON object".into(),
            ));
        }
        if let Some(kind) = rope_parameters.get("rope_type").filter(|x| !x.is_null())
            && kind != "default"
        {
            return Err(EmitError::Other(format!(
                "GLM-4 MoE Lite: rope_type {kind} is not supported"
            )));
        }

        let hidden_size = required("hidden_size")?;
        let intermediate_size = required("intermediate_size")?;
        let moe_intermediate_size = required("moe_intermediate_size")?;
        let num_hidden_layers = required("num_hidden_layers")?;
        let first_k_dense_replace = integer("first_k_dense_replace")?.unwrap_or(1);
        let n_routed_experts = integer("n_routed_experts")?
            .or(integer("num_local_experts")?)
            .or(integer("num_experts")?)
            .ok_or_else(|| {
                EmitError::Other(
                    "GLM-4 MoE Lite config missing required field 'n_routed_experts'".into(),
                )
            })?;
        let n_shared_experts = integer("n_shared_experts")?.unwrap_or(1);
        let num_experts_per_tok = required("num_experts_per_tok")?;
        let routed_scaling_factor = number(v, "routed_scaling_factor")?.unwrap_or(1.0) as f32;
        let norm_topk_prob = flag(v, "norm_topk_prob")?.unwrap_or(true);
        let n_group = integer("n_group")?.unwrap_or(1);
        let topk_group = integer("topk_group")?.unwrap_or(1);
        let num_attention_heads = required("num_attention_heads")?;
        let num_key_value_heads = integer("num_key_value_heads")?.unwrap_or(num_attention_heads);
        let q_lora_rank = required("q_lora_rank")?;
        let kv_lora_rank = required("kv_lora_rank")?;
        let qk_nope_head_dim = required("qk_nope_head_dim")?;
        let qk_rope_head_dim = required("qk_rope_head_dim")?;
        let v_head_dim = required("v_head_dim")?;
        let vocab_size = required("vocab_size")?;
        let max_position_embeddings = integer("max_position_embeddings")?.unwrap_or(202_752);

        let rope_theta = number(rope_parameters, "rope_theta")?
            .or(number(v, "rope_theta")?)
            .unwrap_or(1_000_000.0);
        let partial_rotary_factor = number(rope_parameters, "partial_rotary_factor")?
            .or(number(v, "partial_rotary_factor")?)
            .unwrap_or(1.0);
        // `Glm4MoeLiteConfig` defaults `rope_interleave` to `true`.
        let rope_interleave = flag(v, "rope_interleave")?.unwrap_or(true);
        let rms_norm_eps = number(v, "rms_norm_eps")?.unwrap_or(1e-5) as f32;
        let bos_token_id = v
            .get("bos_token_id")
            .or_else(|| top.get("bos_token_id"))
            .filter(|val| !val.is_null())
            .map(|val| {
                val.as_u64()
                    .and_then(|x| u32::try_from(x).ok())
                    .ok_or_else(|| {
                        EmitError::Other(
                            "GLM-4 MoE Lite config field 'bos_token_id' must be a u32".into(),
                        )
                    })
            })
            .transpose()?;
        let mut eos_token_ids = Vec::new();
        let eos_val = v
            .get("eos_token_id")
            .or_else(|| top.get("eos_token_id"))
            .or_else(|| v.get("eos_token_ids"))
            .filter(|val| !val.is_null());
        match eos_val {
            Some(Value::Number(n)) => {
                let id = n
                    .as_u64()
                    .and_then(|x| u32::try_from(x).ok())
                    .ok_or_else(|| {
                        EmitError::Other(
                            "GLM-4 MoE Lite config field 'eos_token_id' must be a u32".into(),
                        )
                    })?;
                eos_token_ids.push(id);
            }
            Some(Value::Array(arr)) => {
                for item in arr {
                    let id = item
                        .as_u64()
                        .and_then(|x| u32::try_from(x).ok())
                        .ok_or_else(|| {
                            EmitError::Other(
                                "GLM-4 MoE Lite config 'eos_token_id' entries must be u32".into(),
                            )
                        })?;
                    if !eos_token_ids.contains(&id) {
                        eos_token_ids.push(id);
                    }
                }
            }
            Some(_) => {
                return Err(EmitError::Other(
                    "GLM-4 MoE Lite config field 'eos_token_id' must be a u32 or array of u32"
                        .into(),
                ));
            }
            None => {}
        }
        let tie_word_embeddings = match flag(v, "tie_word_embeddings")? {
            Some(b) => b,
            None => flag(&top, "tie_word_embeddings")?.unwrap_or(false),
        };
        let model_name = top
            .get("_name_or_path")
            .or_else(|| top.get("model_name"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(fallback_name)
            .to_string();

        let config = Self {
            model_name,
            model_type: "glm4_moe_lite".to_string(),
            hidden_size,
            intermediate_size,
            moe_intermediate_size,
            num_hidden_layers,
            first_k_dense_replace,
            n_routed_experts,
            n_shared_experts,
            num_experts_per_tok,
            routed_scaling_factor,
            norm_topk_prob,
            n_group,
            topk_group,
            num_attention_heads,
            num_key_value_heads,
            q_lora_rank,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            vocab_size,
            max_position_embeddings,
            rope_theta,
            partial_rotary_factor,
            rope_interleave,
            rms_norm_eps,
            bos_token_id,
            eos_token_ids,
            tie_word_embeddings,
        };
        config.validate()?;
        Ok(config)
    }

    pub fn from_hf_config_json(path: &Path, fallback_name: &str) -> Result<Self> {
        let txt = std::fs::read_to_string(path)
            .map_err(|e| EmitError::Other(format!("reading {}: {e}", path.display())))?;
        Self::from_hf_config_str(&txt, fallback_name)
    }

    fn validate(&self) -> Result<()> {
        if [
            self.hidden_size,
            self.intermediate_size,
            self.moe_intermediate_size,
            self.num_hidden_layers,
            self.n_routed_experts,
            self.num_experts_per_tok,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.q_lora_rank,
            self.kv_lora_rank,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self.v_head_dim,
            self.vocab_size,
        ]
        .contains(&0)
        {
            return Err(EmitError::Other(
                "invalid GLM-4 MoE Lite model dimensions".into(),
            ));
        }
        if self.first_k_dense_replace > self.num_hidden_layers {
            return Err(EmitError::Other(format!(
                "GLM-4 MoE Lite config: first_k_dense_replace ({}) > num_hidden_layers ({})",
                self.first_k_dense_replace, self.num_hidden_layers
            )));
        }
        if self.num_experts_per_tok > self.n_routed_experts {
            return Err(EmitError::Other(format!(
                "GLM-4 MoE Lite config: num_experts_per_tok ({}) > n_routed_experts ({})",
                self.num_experts_per_tok, self.n_routed_experts
            )));
        }
        if self.n_group != 1 || self.topk_group != 1 {
            return Err(EmitError::Other(format!(
                "GLM-4 MoE Lite config: n_group={}, topk_group={}; only 1 and 1 are supported",
                self.n_group, self.topk_group
            )));
        }
        if !self.qk_rope_head_dim.is_multiple_of(2) {
            return Err(EmitError::Other(format!(
                "GLM-4 MoE Lite config: qk_rope_head_dim ({}) must be even",
                self.qk_rope_head_dim
            )));
        }
        for (name, value) in [
            (
                "routed_scaling_factor",
                f64::from(self.routed_scaling_factor),
            ),
            ("rope_theta", self.rope_theta),
            ("rms_norm_eps", f64::from(self.rms_norm_eps)),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(EmitError::Other(format!(
                    "GLM-4 MoE Lite: {name} must be finite and positive"
                )));
            }
        }
        if !self.partial_rotary_factor.is_finite()
            || self.partial_rotary_factor <= 0.0
            || self.partial_rotary_factor > 1.0
        {
            return Err(EmitError::Other(
                "GLM-4 MoE Lite: partial_rotary_factor must be in (0, 1]".into(),
            ));
        }

        // Check all derived dimensions and element counts against integer overflow and metadata
        // field widths.
        let overflow = |label: &str| {
            EmitError::Other(format!("GLM-4 MoE Lite config: size overflow in {label}"))
        };
        let kv_a_dim = self
            .kv_lora_rank
            .checked_add(self.qk_rope_head_dim)
            .ok_or_else(|| overflow("kv_a_dim"))?;
        let qkv_a_dim = self
            .q_lora_rank
            .checked_add(kv_a_dim)
            .ok_or_else(|| overflow("qkv_a_dim"))?;
        let qk_hd = self
            .qk_nope_head_dim
            .checked_add(self.qk_rope_head_dim)
            .ok_or_else(|| overflow("qk_head_dim"))?;
        let q_b_dim = self
            .num_attention_heads
            .checked_mul(qk_hd)
            .ok_or_else(|| overflow("q_b_dim"))?;
        let kv_stride = self
            .qk_nope_head_dim
            .checked_add(self.v_head_dim)
            .ok_or_else(|| overflow("kv_head_stride"))?;
        let kv_b_dim = self
            .num_attention_heads
            .checked_mul(kv_stride)
            .ok_or_else(|| overflow("kv_b_dim"))?;
        let o_in_dim = self
            .num_attention_heads
            .checked_mul(self.v_head_dim)
            .ok_or_else(|| overflow("o_in_dim"))?;
        let shared_inter = self
            .moe_intermediate_size
            .checked_mul(self.n_shared_experts)
            .ok_or_else(|| overflow("shared_intermediate_size"))?;
        let dense_gu = self
            .intermediate_size
            .checked_mul(2)
            .ok_or_else(|| overflow("dense gate_up_proj"))?;
        let shared_gu = shared_inter
            .checked_mul(2)
            .ok_or_else(|| overflow("shared gate_up_proj"))?;
        let moe_gu = self
            .moe_intermediate_size
            .checked_mul(2)
            .ok_or_else(|| overflow("moe gate_up_proj"))?;

        for (label, dim) in [
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("moe_intermediate_size", self.moe_intermediate_size),
            ("shared_intermediate_size", shared_inter),
            ("num_hidden_layers", self.num_hidden_layers),
            ("n_routed_experts", self.n_routed_experts),
            ("num_experts_per_tok", self.num_experts_per_tok),
            ("num_attention_heads", self.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads),
            ("q_lora_rank", self.q_lora_rank),
            ("kv_lora_rank", self.kv_lora_rank),
            ("qk_head_dim", qk_hd),
            ("qkv_a_dim", qkv_a_dim),
            ("q_b_dim", q_b_dim),
            ("kv_b_dim", kv_b_dim),
            ("o_in_dim", o_in_dim),
            ("vocab_size", self.vocab_size),
            ("max_position_embeddings", self.max_position_embeddings),
            ("dense gate_up_proj", dense_gu),
            ("shared gate_up_proj", shared_gu),
            ("moe gate_up_proj", moe_gu),
        ] {
            if i32::try_from(dim).is_err() {
                return Err(overflow(label));
            }
        }

        let check_mat_bytes = |label: &str, rows: usize, cols: usize| -> Result<()> {
            rows.checked_mul(cols)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| overflow(label))?;
            Ok(())
        };
        check_mat_bytes("embed_tokens", self.vocab_size, self.hidden_size)?;
        check_mat_bytes("qkv_a_proj", qkv_a_dim, self.hidden_size)?;
        check_mat_bytes("q_b_proj", q_b_dim, self.q_lora_rank)?;
        check_mat_bytes("kv_b_proj", kv_b_dim, self.kv_lora_rank)?;
        check_mat_bytes("o_proj", self.hidden_size, o_in_dim)?;
        check_mat_bytes("gate_up_proj", dense_gu, self.hidden_size)?;
        check_mat_bytes("shared_gate_up_proj", shared_gu, self.hidden_size)?;
        check_mat_bytes("router", self.n_routed_experts, self.hidden_size)?;
        self.n_routed_experts
            .checked_mul(moe_gu)
            .and_then(|n| n.checked_mul(self.hidden_size))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| overflow("stacked moe gate_up_proj"))?;
        self.n_routed_experts
            .checked_mul(self.hidden_size)
            .and_then(|n| n.checked_mul(self.moe_intermediate_size))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| overflow("stacked moe down_proj"))?;
        Ok(())
    }

    #[cfg(test)]
    /// Tiny 2-layer synthetic GLM-4.7-Flash (`L0` dense + `L1` MoE with 6 routed experts, top-4,
    /// 1 shared expert, `routed_scaling_factor = 1.8`, asymmetric MLA dims `q_lora=384, kv_lora=256,
    /// qk_nope=64, qk_rope=64, v_head=128`).
    pub fn synthetic_tiny() -> Self {
        Self {
            model_name: "synthetic-glm4-moe-lite-2L-256".to_string(),
            model_type: "glm4_moe_lite".to_string(),
            hidden_size: 256,
            intermediate_size: 512,
            moe_intermediate_size: 256,
            num_hidden_layers: 2,
            first_k_dense_replace: 1,
            n_routed_experts: 6,
            n_shared_experts: 1,
            num_experts_per_tok: 4,
            routed_scaling_factor: 1.8,
            norm_topk_prob: true,
            n_group: 1,
            topk_group: 1,
            num_attention_heads: 4,
            num_key_value_heads: 4,
            q_lora_rank: 384,
            kv_lora_rank: 256,
            qk_nope_head_dim: 64,
            qk_rope_head_dim: 64,
            v_head_dim: 128,
            vocab_size: 256,
            max_position_embeddings: 4096,
            rope_theta: 1_000_000.0,
            partial_rotary_factor: 1.0,
            rope_interleave: true,
            rms_norm_eps: 1e-5,
            bos_token_id: None,
            eos_token_ids: vec![1, 2],
            tie_word_embeddings: false,
        }
    }

    pub fn is_dense_layer(&self, l: usize) -> bool {
        l < self.first_k_dense_replace
    }

    pub fn kv_a_dim(&self) -> usize {
        self.kv_lora_rank + self.qk_rope_head_dim
    }

    pub fn qkv_a_dim(&self) -> usize {
        self.q_lora_rank + self.kv_a_dim()
    }

    pub fn qk_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    pub fn q_b_dim(&self) -> usize {
        self.num_attention_heads * self.qk_head_dim()
    }

    pub fn kv_b_dim(&self) -> usize {
        self.num_attention_heads * (self.qk_nope_head_dim + self.v_head_dim)
    }

    pub fn o_in_dim(&self) -> usize {
        self.num_attention_heads * self.v_head_dim
    }

    pub fn shared_intermediate_size(&self) -> usize {
        self.moe_intermediate_size * self.n_shared_experts
    }

    pub fn attn_scale(&self) -> f64 {
        (self.qk_head_dim() as f64).sqrt().recip()
    }

    fn layers_to_emit(&self, opts: &CompileLlmOptions) -> usize {
        opts.max_layers
            .unwrap_or(self.num_hidden_layers)
            .min(self.num_hidden_layers)
    }

    // Projection shapes are in [output channels, input channels] order.
    fn layer_projections(&self, l: usize) -> Vec<(&'static str, [usize; 2])> {
        let h = self.hidden_size;
        let mut projections = vec![
            ("qkv_a_proj", [self.qkv_a_dim(), h]),
            ("q_b_proj", [self.q_b_dim(), self.q_lora_rank]),
            ("kv_b_proj", [self.kv_b_dim(), self.kv_lora_rank]),
            ("o_proj", [h, self.o_in_dim()]),
        ];
        if self.is_dense_layer(l) {
            let inter = self.intermediate_size;
            projections.extend([("gate_up_proj", [2 * inter, h]), ("down_proj", [h, inter])]);
        } else {
            let si = self.shared_intermediate_size();
            let mi = self.moe_intermediate_size;
            if si > 0 {
                projections.extend([
                    ("shared_gate_up_proj", [2 * si, h]),
                    ("shared_down_proj", [h, si]),
                ]);
            }
            projections.extend([
                ("moe_gate_up_proj", [2 * mi, h]),
                ("moe_down_proj", [h, mi]),
            ]);
        }
        projections
    }

    pub fn emits_any_a16(&self, opts: &CompileLlmOptions) -> bool {
        let uses_a16 = |role| {
            let (input, output) = opts.effective_act_bits_for(role);
            input == 16 || output == 16
        };
        uses_a16("lm_head")
            || (0..self.layers_to_emit(opts)).any(|l| {
                self.layer_projections(l)
                    .into_iter()
                    .any(|(role, _)| uses_a16(role))
            })
    }
}

// ============================================================================
// Weight Source Trait, Safetensors Loader, and Synthetic Model
// ============================================================================

pub trait Glm4MoELiteWeightSource: Send + Sync {
    fn config(&self) -> &Glm4MoELiteConfig;
    /// Return the tensor's shape without reading its values.
    fn tensor_shape(&self, name: &str) -> Option<&[usize]>;

    fn has_tensor(&self, name: &str) -> bool {
        self.tensor_shape(name).is_some()
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)>;

    fn read_tensor_shaped(&self, name: &str, expected: &[usize]) -> Result<Vec<f32>> {
        let (shape, data) = self.read_tensor_f32(name)?;
        check_shape(name, &shape, expected)?;
        check_shape(name, &[data.len()], &[expected.iter().product()])?;
        Ok(data)
    }

    fn read_optional_tensor_shaped(
        &self,
        name: &str,
        expected: &[usize],
    ) -> Result<Option<Vec<f32>>> {
        self.has_tensor(name)
            .then(|| self.read_tensor_shaped(name, expected))
            .transpose()
    }

    fn read_optional_file(&self, _filename: &str) -> Result<Option<Vec<u8>>> {
        Ok(None)
    }

    /// Read `(gate_w[I_moe, H], up_w[I_moe, H], down_w[H, I_moe])` for routed expert `e` of layer `l`.
    /// Supports both per-expert keys (`experts.{e}.{gate,up,down}_proj.weight`) and stacked 3D
    /// tensors (`experts.gate_up_proj` + `experts.down_proj`, handling both `[E, N, K]` and
    /// `[E, K, N]`).
    fn read_expert_weights(&self, l: usize, e: usize) -> Result<ExpertWeights> {
        let cfg = self.config();
        let h = cfg.hidden_size;
        let mi = cfg.moe_intermediate_size;
        if let Some([g_key, u_key, d_key]) =
            mlp_weight_keys(self, &format!("model.layers.{l}.mlp.experts.{e}"))
        {
            return Ok((
                self.read_tensor_shaped(&g_key, &[mi, h])?,
                self.read_tensor_shaped(&u_key, &[mi, h])?,
                self.read_tensor_shaped(&d_key, &[h, mi])?,
            ));
        }
        let gu_key = format!("model.layers.{l}.mlp.experts.gate_up_proj");
        let dn_key = format!("model.layers.{l}.mlp.experts.down_proj");
        let (gu_shape, gu_all) = self.read_tensor_f32(&gu_key)?;
        let (dn_shape, dn_all) = self.read_tensor_f32(&dn_key)?;
        let experts = cfg.n_routed_experts;
        let gu_transposed = if gu_shape == [experts, 2 * mi, h] {
            false
        } else if gu_shape == [experts, h, 2 * mi] {
            true
        } else {
            return Err(EmitError::Other(format!(
                "{gu_key}: shape {gu_shape:?}, expected [{experts}, {}, {h}] or [{experts}, {h}, {}]",
                2 * mi,
                2 * mi
            )));
        };
        let dn_transposed = if dn_shape == [experts, h, mi] {
            false
        } else if dn_shape == [experts, mi, h] {
            true
        } else {
            return Err(EmitError::Other(format!(
                "{dn_key}: shape {dn_shape:?}, expected [{experts}, {h}, {mi}] or [{experts}, {mi}, {h}]"
            )));
        };
        let gu_stride = 2 * mi * h;
        let dn_stride = h * mi;
        check_shape(&gu_key, &[gu_all.len()], &[experts * gu_stride])?;
        check_shape(&dn_key, &[dn_all.len()], &[experts * dn_stride])?;
        let gu_e = gu_all.chunks_exact(gu_stride).nth(e).ok_or_else(|| {
            EmitError::Other(format!("layer {l}: routed expert {e} is out of range"))
        })?;
        let dn_e = dn_all.chunks_exact(dn_stride).nth(e).ok_or_else(|| {
            EmitError::Other(format!("layer {l}: routed expert {e} is out of range"))
        })?;
        Ok(unpack_stacked_expert_slice(
            gu_e,
            dn_e,
            mi,
            h,
            gu_transposed,
            dn_transposed,
        ))
    }

    fn read_shared_expert_weights(&self, l: usize) -> Result<ExpertWeights> {
        let [g_key, u_key, d_key] = shared_expert_weight_keys(self, l)?;
        let cfg = self.config();
        let h = cfg.hidden_size;
        let si = cfg.shared_intermediate_size();
        Ok((
            self.read_tensor_shaped(&g_key, &[si, h])?,
            self.read_tensor_shaped(&u_key, &[si, h])?,
            self.read_tensor_shaped(&d_key, &[h, si])?,
        ))
    }

    fn read_router_weights(&self, l: usize) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let cfg = self.config();
        let experts = cfg.n_routed_experts;
        let w = self.read_tensor_shaped(
            &format!("model.layers.{l}.mlp.gate.weight"),
            &[experts, cfg.hidden_size],
        )?;
        let bias = match router_bias_key(self, l)? {
            Some(key) => Some(self.read_tensor_shaped(&key, &[experts])?),
            None => None,
        };
        Ok((w, bias))
    }
}

fn unpack_stacked_expert_slice(
    gu_e: &[f32],
    dn_e: &[f32],
    mi: usize,
    h: usize,
    gu_transposed: bool,
    dn_transposed: bool,
) -> ExpertWeights {
    let (gw, uw) = if gu_transposed {
        let mut g = vec![0.0f32; mi * h];
        let mut u = vec![0.0f32; mi * h];
        for col in 0..h {
            for r in 0..mi {
                g[r * h + col] = gu_e[col * (2 * mi) + r];
                u[r * h + col] = gu_e[col * (2 * mi) + mi + r];
            }
        }
        (g, u)
    } else {
        (gu_e[..mi * h].to_vec(), gu_e[mi * h..].to_vec())
    };
    let dw = if dn_transposed {
        let mut d = vec![0.0f32; h * mi];
        for col in 0..mi {
            for r in 0..h {
                d[r * mi + col] = dn_e[col * h + r];
            }
        }
        d
    } else {
        dn_e.to_vec()
    };
    (gw, uw, dw)
}

fn mlp_weight_keys<S: Glm4MoELiteWeightSource + ?Sized>(
    src: &S,
    stem: &str,
) -> Option<[String; 3]> {
    let keys = ["gate_proj", "up_proj", "down_proj"].map(|proj| format!("{stem}.{proj}.weight"));
    keys.iter().any(|key| src.has_tensor(key)).then_some(keys)
}

fn shared_expert_weight_keys<S: Glm4MoELiteWeightSource + ?Sized>(
    src: &S,
    l: usize,
) -> Result<[String; 3]> {
    let plural = mlp_weight_keys(src, &format!("model.layers.{l}.mlp.shared_experts"));
    let singular = mlp_weight_keys(src, &format!("model.layers.{l}.mlp.shared_expert"));
    match (plural, singular) {
        (Some(_), Some(_)) => Err(EmitError::Other(format!(
            "layer {l}: both shared_experts and shared_expert tensors are present"
        ))),
        (Some(keys), None) | (None, Some(keys)) => Ok(keys),
        (None, None) => Err(EmitError::Other(format!(
            "layer {l} missing shared_experts/shared_expert weights"
        ))),
    }
}

fn router_bias_key<S: Glm4MoELiteWeightSource + ?Sized>(
    src: &S,
    l: usize,
) -> Result<Option<String>> {
    let corr = format!("model.layers.{l}.mlp.gate.e_score_correction_bias");
    let plain = format!("model.layers.{l}.mlp.gate.bias");
    match (src.has_tensor(&corr), src.has_tensor(&plain)) {
        (true, true) => Err(EmitError::Other(format!(
            "layer {l}: both '{corr}' and '{plain}' are present"
        ))),
        (true, false) => Ok(Some(corr)),
        (false, true) => Ok(Some(plain)),
        (false, false) => Ok(None),
    }
}

/// Pure-Rust streaming Hugging Face safetensors reader for GLM-4.7-Flash.
///
/// Multi-token prediction (MTP) layers (`layer_idx >= config.num_hidden_layers`) are stripped
/// from the index on open and ignored everywhere.
pub struct Glm4MoELiteSafetensorsDir {
    dir: PathBuf,
    config: Glm4MoELiteConfig,
    config_json: String,
    index: HashMap<String, SafetensorEntry>,
}

fn is_mtp_layer_key(name: &str, num_hidden_layers: usize) -> bool {
    let Some(rest) = name.strip_prefix("model.layers.") else {
        return false;
    };
    let Some((idx_str, _)) = rest.split_once('.') else {
        return false;
    };
    idx_str
        .parse::<usize>()
        .is_ok_and(|idx| idx >= num_hidden_layers)
}

impl Glm4MoELiteSafetensorsDir {
    pub fn open(dir: &Path) -> Result<Self> {
        let fallback = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("glm4-moe-lite");
        let path = dir.join("config.json");
        let config_json = std::fs::read_to_string(&path)
            .map_err(|e| EmitError::Other(format!("reading {}: {e}", path.display())))?;
        let config = Glm4MoELiteConfig::from_hf_config_str(&config_json, fallback)?;
        let mut index = index_safetensors_dir(dir)?;
        index.retain(|k, _| !is_mtp_layer_key(k, config.num_hidden_layers));
        Ok(Self {
            dir: dir.to_path_buf(),
            config,
            config_json,
            index,
        })
    }

    fn read_entry_slice_f32(
        ent: &SafetensorEntry,
        name: &str,
        elem_offset: usize,
        elem_count: usize,
    ) -> Result<Vec<f32>> {
        let elem_bytes = match ent.dtype.as_str() {
            "BF16" | "F16" => 2usize,
            "F32" => 4usize,
            other => {
                return Err(EmitError::Other(format!(
                    "unsupported safetensors dtype '{other}' for tensor '{name}'"
                )));
            }
        };
        let byte_off = (elem_offset as u64)
            .checked_mul(elem_bytes as u64)
            .ok_or_else(|| EmitError::Other(format!("tensor '{name}': byte offset overflow")))?;
        let byte_len = elem_count
            .checked_mul(elem_bytes)
            .ok_or_else(|| EmitError::Other(format!("tensor '{name}': byte length overflow")))?;
        let byte_end = byte_off
            .checked_add(byte_len as u64)
            .ok_or_else(|| EmitError::Other(format!("tensor '{name}': byte end overflow")))?;
        if byte_end > ent.byte_len as u64 {
            return Err(EmitError::Other(format!(
                "tensor '{name}': slice {byte_off}..{byte_end} exceeds tensor length {}",
                ent.byte_len
            )));
        }
        let seek_pos = ent
            .data_start
            .checked_add(byte_off)
            .ok_or_else(|| EmitError::Other(format!("tensor '{name}': seek offset overflow")))?;
        let mut f = File::open(&ent.file_path)
            .map_err(|e| EmitError::Other(format!("opening {}: {e}", ent.file_path.display())))?;
        f.seek(SeekFrom::Start(seek_pos))
            .map_err(|e| EmitError::Other(format!("seeking tensor '{name}': {e}")))?;
        let mut raw = vec![0u8; byte_len];
        f.read_exact(&mut raw)
            .map_err(|e| EmitError::Other(format!("reading tensor '{name}': {e}")))?;
        Ok(match ent.dtype.as_str() {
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
            _ => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
        })
    }
}

impl Glm4MoELiteWeightSource for Glm4MoELiteSafetensorsDir {
    fn config(&self) -> &Glm4MoELiteConfig {
        &self.config
    }

    fn tensor_shape(&self, name: &str) -> Option<&[usize]> {
        self.index.get(name).map(|entry| entry.shape.as_slice())
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let ent = self.index.get(name).ok_or_else(|| {
            EmitError::Other(format!(
                "tensor '{name}' missing from GLM-4 MoE Lite safetensors in {}",
                self.dir.display()
            ))
        })?;
        ent.read_f32(name)
    }

    fn read_optional_file(&self, filename: &str) -> Result<Option<Vec<u8>>> {
        if filename == "config.json" {
            return Ok(Some(self.config_json.as_bytes().to_vec()));
        }
        let path = self.dir.join(filename);
        match std::fs::read(&path) {
            Ok(raw) => Ok(Some(raw)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(EmitError::Other(format!("reading {}: {e}", path.display()))),
        }
    }

    fn read_expert_weights(&self, l: usize, e: usize) -> Result<ExpertWeights> {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let mi = cfg.moe_intermediate_size;
        if let Some([g_key, u_key, d_key]) =
            mlp_weight_keys(self, &format!("model.layers.{l}.mlp.experts.{e}"))
        {
            return Ok((
                self.read_tensor_shaped(&g_key, &[mi, h])?,
                self.read_tensor_shaped(&u_key, &[mi, h])?,
                self.read_tensor_shaped(&d_key, &[h, mi])?,
            ));
        }
        let gu_key = format!("model.layers.{l}.mlp.experts.gate_up_proj");
        let dn_key = format!("model.layers.{l}.mlp.experts.down_proj");
        let gu_ent = self.index.get(&gu_key).ok_or_else(|| {
            EmitError::Other(format!(
                "tensor '{gu_key}' missing from GLM-4 MoE Lite safetensors"
            ))
        })?;
        let dn_ent = self.index.get(&dn_key).ok_or_else(|| {
            EmitError::Other(format!(
                "tensor '{dn_key}' missing from GLM-4 MoE Lite safetensors"
            ))
        })?;
        let experts = cfg.n_routed_experts;
        if e >= experts {
            return Err(EmitError::Other(format!(
                "layer {l}: routed expert {e} is out of range (n_routed_experts={experts})"
            )));
        }
        let gu_transposed = if gu_ent.shape == [experts, 2 * mi, h] {
            false
        } else if gu_ent.shape == [experts, h, 2 * mi] {
            true
        } else {
            return Err(EmitError::Other(format!(
                "{gu_key}: shape {:?}, expected [{experts}, {}, {h}] or [{experts}, {h}, {}]",
                gu_ent.shape,
                2 * mi,
                2 * mi
            )));
        };
        let dn_transposed = if dn_ent.shape == [experts, h, mi] {
            false
        } else if dn_ent.shape == [experts, mi, h] {
            true
        } else {
            return Err(EmitError::Other(format!(
                "{dn_key}: shape {:?}, expected [{experts}, {h}, {mi}] or [{experts}, {mi}, {h}]",
                dn_ent.shape
            )));
        };
        let gu_stride = 2 * mi * h;
        let dn_stride = h * mi;
        let gu_e = Self::read_entry_slice_f32(gu_ent, &gu_key, e * gu_stride, gu_stride)?;
        let dn_e = Self::read_entry_slice_f32(dn_ent, &dn_key, e * dn_stride, dn_stride)?;
        Ok(unpack_stacked_expert_slice(
            &gu_e,
            &dn_e,
            mi,
            h,
            gu_transposed,
            dn_transposed,
        ))
    }
}

/// Deterministic synthetic `Glm4MoELite` model for fast end-to-end compilation & accuracy tests.
#[cfg(test)]
struct SyntheticGlm4MoELiteModel {
    pub config: Glm4MoELiteConfig,
    pub tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    pub optional_files: BTreeMap<String, Vec<u8>>,
}

#[cfg(test)]
impl SyntheticGlm4MoELiteModel {
    pub fn generate(config: Glm4MoELiteConfig, seed: u64) -> Self {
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
        fn make_norm(st: &mut u64, dim: usize) -> (Vec<usize>, Vec<f32>) {
            let v: Vec<f32> = (0..dim).map(|_| 1.0 + next_norm(st) * 0.05).collect();
            (vec![dim], v)
        }

        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let mi = config.moe_intermediate_size;
        let si = config.shared_intermediate_size();
        let qa = config.q_lora_rank;
        let kva = config.kv_lora_rank;
        let kva_full = config.kv_a_dim();
        let qb = config.q_b_dim();
        let kvb = config.kv_b_dim();
        let o_in = config.o_in_dim();

        let inv_h = (h as f32).sqrt().recip() * 0.5;
        let inv_qa = (qa as f32).sqrt().recip() * 0.5;
        let inv_kva = (kva as f32).sqrt().recip() * 0.5;
        let inv_o = (o_in as f32).sqrt().recip() * 0.5;
        let inv_i = (inter as f32).sqrt().recip() * 0.5;
        let inv_m = (mi as f32).sqrt().recip() * 0.35;
        let mut tensors = BTreeMap::new();

        tensors.insert(
            "model.embed_tokens.weight".into(),
            make_mat(&mut st, config.vocab_size, h, 0.25),
        );
        for l in 0..config.num_hidden_layers {
            tensors.insert(
                format!("model.layers.{l}.input_layernorm.weight"),
                make_norm(&mut st, h),
            );
            tensors.insert(
                format!("model.layers.{l}.self_attn.q_a_proj.weight"),
                make_mat(&mut st, qa, h, inv_h),
            );
            tensors.insert(
                format!("model.layers.{l}.self_attn.q_a_layernorm.weight"),
                make_norm(&mut st, qa),
            );
            tensors.insert(
                format!("model.layers.{l}.self_attn.q_b_proj.weight"),
                make_mat(&mut st, qb, qa, inv_qa),
            );
            tensors.insert(
                format!("model.layers.{l}.self_attn.kv_a_proj_with_mqa.weight"),
                make_mat(&mut st, kva_full, h, inv_h),
            );
            tensors.insert(
                format!("model.layers.{l}.self_attn.kv_a_layernorm.weight"),
                make_norm(&mut st, kva),
            );
            tensors.insert(
                format!("model.layers.{l}.self_attn.kv_b_proj.weight"),
                make_mat(&mut st, kvb, kva, inv_kva),
            );
            tensors.insert(
                format!("model.layers.{l}.self_attn.o_proj.weight"),
                make_mat(&mut st, h, o_in, inv_o),
            );
            tensors.insert(
                format!("model.layers.{l}.post_attention_layernorm.weight"),
                make_norm(&mut st, h),
            );

            if config.is_dense_layer(l) {
                tensors.insert(
                    format!("model.layers.{l}.mlp.gate_proj.weight"),
                    make_mat(&mut st, inter, h, inv_h),
                );
                tensors.insert(
                    format!("model.layers.{l}.mlp.up_proj.weight"),
                    make_mat(&mut st, inter, h, inv_h),
                );
                tensors.insert(
                    format!("model.layers.{l}.mlp.down_proj.weight"),
                    make_mat(&mut st, h, inter, inv_i),
                );
            } else {
                tensors.insert(
                    format!("model.layers.{l}.mlp.gate.weight"),
                    make_mat(&mut st, config.n_routed_experts, h, inv_h * 3.0),
                );
                let bias: Vec<f32> = (0..config.n_routed_experts)
                    .map(|_| next_norm(&mut st) * 0.15)
                    .collect();
                tensors.insert(
                    format!("model.layers.{l}.mlp.gate.e_score_correction_bias"),
                    (vec![config.n_routed_experts], bias),
                );
                if si > 0 {
                    tensors.insert(
                        format!("model.layers.{l}.mlp.shared_experts.gate_proj.weight"),
                        make_mat(&mut st, si, h, inv_h),
                    );
                    tensors.insert(
                        format!("model.layers.{l}.mlp.shared_experts.up_proj.weight"),
                        make_mat(&mut st, si, h, inv_h),
                    );
                    tensors.insert(
                        format!("model.layers.{l}.mlp.shared_experts.down_proj.weight"),
                        make_mat(&mut st, h, si, inv_m),
                    );
                }
                for e in 0..config.n_routed_experts {
                    tensors.insert(
                        format!("model.layers.{l}.mlp.experts.{e}.gate_proj.weight"),
                        make_mat(&mut st, mi, h, inv_h),
                    );
                    tensors.insert(
                        format!("model.layers.{l}.mlp.experts.{e}.up_proj.weight"),
                        make_mat(&mut st, mi, h, inv_h),
                    );
                    tensors.insert(
                        format!("model.layers.{l}.mlp.experts.{e}.down_proj.weight"),
                        make_mat(&mut st, h, mi, inv_m * 0.8),
                    );
                }
            }
        }
        // Include extra MTP layer tensors (index `num_hidden_layers`) to verify they are ignored.
        let mtp = config.num_hidden_layers;
        tensors.insert(
            format!("model.layers.{mtp}.input_layernorm.weight"),
            make_norm(&mut st, h),
        );
        tensors.insert(
            format!("model.layers.{mtp}.eh_proj.weight"),
            make_mat(&mut st, h, 2 * h, inv_h),
        );
        tensors.insert("model.norm.weight".into(), make_norm(&mut st, h));
        if !config.tie_word_embeddings {
            tensors.insert(
                "lm_head.weight".into(),
                make_mat(&mut st, config.vocab_size, h, inv_h * 1.6),
            );
        }
        Self {
            config,
            tensors,
            optional_files: BTreeMap::new(),
        }
    }
}

#[cfg(test)]
impl Glm4MoELiteWeightSource for SyntheticGlm4MoELiteModel {
    fn config(&self) -> &Glm4MoELiteConfig {
        &self.config
    }

    fn tensor_shape(&self, name: &str) -> Option<&[usize]> {
        self.tensors.get(name).map(|(shape, _)| shape.as_slice())
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        self.tensors.get(name).cloned().ok_or_else(|| {
            EmitError::Other(format!("synthetic GLM-4 MoE Lite tensor '{name}' missing"))
        })
    }

    fn read_optional_file(&self, filename: &str) -> Result<Option<Vec<u8>>> {
        Ok(self.optional_files.get(filename).cloned())
    }
}

// ============================================================================
// Ready Expert Bit Plan & Ready Header Validation
// ============================================================================

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadyLayerBitPlan {
    gate_up: Vec<u8>,
    down: Vec<u8>,
}

/// Load heterogeneous per-layer, per-expert bitwidth overrides (`bit_plan.json`) from a
/// `QWEN4_CODES` directory for MoE layers `first_moe_layer..n_layers`.
pub fn load_glm4_ready_expert_bits(
    dir: &Path,
    first_moe_layer: usize,
    n_layers: usize,
    n_experts: usize,
) -> Result<Option<Glm4MoELiteExpertBitsMap>> {
    load_glm4_ready_expert_bits_for_prefix(dir, first_moe_layer, n_layers, n_layers, n_experts)
}

/// Load bit widths for selected layers, allowing entries for the rest of the checkpoint.
pub fn load_glm4_ready_expert_bits_for_prefix(
    dir: &Path,
    first_moe_layer: usize,
    n_layers: usize,
    model_layers: usize,
    n_experts: usize,
) -> Result<Option<Glm4MoELiteExpertBitsMap>> {
    let path = dir.join("bit_plan.json");
    if !path.exists() {
        return Ok(None);
    }
    let raw = std::fs::read(&path)
        .map_err(|e| EmitError::Other(format!("reading {}: {e}", path.display())))?;
    let parsed: BTreeMap<String, ReadyLayerBitPlan> = serde_json::from_slice(&raw)
        .map_err(|e| EmitError::Other(format!("parsing {}: {e}", path.display())))?;
    for key in parsed.keys() {
        let idx = key.parse::<usize>().map_err(|_| {
            EmitError::Other(format!(
                "bit_plan.json contains invalid layer key '{key}' (expected {first_moe_layer}..{model_layers})"
            ))
        })?;
        if idx < first_moe_layer || idx >= model_layers {
            return Err(EmitError::Other(format!(
                "bit_plan.json layer {idx} is out of range (expected {first_moe_layer}..{model_layers})"
            )));
        }
    }
    let mut map = Glm4MoELiteExpertBitsMap::new();
    for l in first_moe_layer..n_layers {
        let lp = parsed.get(&l.to_string()).ok_or_else(|| {
            EmitError::Other(format!(
                "bit_plan.json missing MoE layer {l} (expected {first_moe_layer}..{n_layers})"
            ))
        })?;
        if lp.gate_up.len() != n_experts || lp.down.len() != n_experts {
            return Err(EmitError::Other(format!(
                "bit_plan.json layer {l} len ({}, {}) != n_routed_experts {n_experts}",
                lp.gate_up.len(),
                lp.down.len()
            )));
        }
        for &b in lp.gate_up.iter().chain(lp.down.iter()) {
            if !matches!(b, 2 | 4 | 6 | 8) {
                return Err(EmitError::Other(format!(
                    "bit_plan.json layer {l}: unsupported bitwidth {b}"
                )));
            }
        }
        map.insert(l, (lp.gate_up.clone(), lp.down.clone()));
    }
    Ok(Some(map))
}

fn ready_code_blob_len(oc: usize, ic: usize, bits: u8, label: &str) -> Result<usize> {
    let oc_ic = oc
        .checked_mul(ic)
        .ok_or_else(|| EmitError::Other(format!("{label}: ready-code dimensions overflow")))?;
    let code_bytes = match bits {
        2 => {
            if !ic.is_multiple_of(4) {
                return Err(EmitError::Other(format!(
                    "{label}: W2 ready codes require ic ({ic}) divisible by 4"
                )));
            }
            oc_ic / 4
        }
        4 => {
            if !ic.is_multiple_of(2) {
                return Err(EmitError::Other(format!(
                    "{label}: W4 ready codes require ic ({ic}) divisible by 2"
                )));
            }
            oc_ic / 2
        }
        6 | 8 => oc_ic,
        other => {
            return Err(EmitError::Other(format!(
                "{label}: unsupported ready-code bitwidth {other}"
            )));
        }
    };
    let scale_bytes = oc
        .checked_mul(4)
        .ok_or_else(|| EmitError::Other(format!("{label}: ready-code scale size overflow")))?;
    code_bytes
        .checked_add(scale_bytes)
        .ok_or_else(|| EmitError::Other(format!("{label}: ready-code total size overflow")))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadyBankEntry {
    offset: u64,
    bits: u8,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadyBankIndex {
    oc: usize,
    ic: usize,
    experts: Vec<ReadyBankEntry>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadyStaticIndex {
    oc: usize,
    ic: usize,
    bits: u8,
}

fn validate_ready_static_header(
    dir: &Path,
    proj_name: &str,
    oc: usize,
    ic: usize,
    bits: u8,
) -> Result<bool> {
    let static_dir = dir.join("static");
    if !static_dir.is_dir() {
        return Ok(false);
    }
    let idx_path = static_dir.join(format!("{proj_name}.json"));
    if !idx_path.exists() {
        return Ok(false);
    }
    let idx_raw = std::fs::read(&idx_path).map_err(|e| {
        EmitError::Other(format!(
            "reading ready static index {}: {e}",
            idx_path.display()
        ))
    })?;
    let idx: ReadyStaticIndex = serde_json::from_slice(&idx_raw).map_err(|e| {
        EmitError::Other(format!(
            "parsing ready static index {}: {e}",
            idx_path.display()
        ))
    })?;
    if idx.oc != oc || idx.ic != ic || idx.bits != bits {
        return Err(EmitError::Other(format!(
            "ready static {proj_name}: ({}, {}, W{}) != expected ({oc}, {ic}, W{bits})",
            idx.oc, idx.ic, idx.bits
        )));
    }
    let expected_len = ready_code_blob_len(oc, ic, bits, proj_name)?;
    let q_path = static_dir.join(format!("{proj_name}.q"));
    let actual_len = std::fs::metadata(&q_path)
        .map_err(|e| {
            EmitError::Other(format!(
                "reading ready static blob {}: {e}",
                q_path.display()
            ))
        })?
        .len();
    if actual_len != expected_len as u64 {
        return Err(EmitError::Other(format!(
            "{proj_name}: ready-code blob len {actual_len} != expected {expected_len}"
        )));
    }
    Ok(true)
}

fn validate_ready_bank_header(
    dir: &Path,
    l: usize,
    bank_tag: &str,
    oc: usize,
    ic: usize,
    expected_bits: &[u8],
) -> Result<()> {
    let stem = format!("layer_{l:02}_{bank_tag}");
    let idx_path = dir.join(format!("{stem}.json"));
    let q_path = dir.join(format!("{stem}.q"));
    let idx_raw = std::fs::read(&idx_path).map_err(|e| {
        EmitError::Other(format!(
            "reading ready expert index {}: {e}",
            idx_path.display()
        ))
    })?;
    let index: ReadyBankIndex = serde_json::from_slice(&idx_raw).map_err(|e| {
        EmitError::Other(format!(
            "parsing ready expert index {}: {e}",
            idx_path.display()
        ))
    })?;
    if index.oc != oc || index.ic != ic {
        return Err(EmitError::Other(format!(
            "{stem}: ready bank shape ({}, {}) != expected ({oc}, {ic})",
            index.oc, index.ic
        )));
    }
    let blob_len = std::fs::metadata(&q_path)
        .map_err(|e| {
            EmitError::Other(format!(
                "reading ready expert blob {}: {e}",
                q_path.display()
            ))
        })?
        .len();
    for (eid, &bits) in expected_bits.iter().enumerate() {
        let label = format!("layer_{l:02}_moe_e{eid:03}_{bank_tag}");
        let ent = index.experts.get(eid).ok_or_else(|| {
            EmitError::Other(format!(
                "{label}: expert {eid} out of range (len={})",
                index.experts.len()
            ))
        })?;
        if ent.bits != bits {
            return Err(EmitError::Other(format!(
                "{label}: ready expert bits {} != expected {bits}",
                ent.bits
            )));
        }
        let len = ready_code_blob_len(oc, ic, bits, &label)?;
        let end = ent
            .offset
            .checked_add(len as u64)
            .ok_or_else(|| EmitError::Other(format!("{label}: ready expert offset overflow")))?;
        if end > blob_len {
            return Err(EmitError::Other(format!(
                "{label}: ready expert slice {}..{end} out of bounds (blob len {blob_len})",
                ent.offset
            )));
        }
    }
    Ok(())
}

// ============================================================================
// Option & Plan Validation
// ============================================================================

fn validate_glm4_moe_lite_options(opts: &CompileLlmOptions) -> Result<()> {
    opts.reject_prefill_rows("GLM-4 MoE Lite")?;
    if !matches!(opts.n40_version, 7 | 8) {
        return Err(EmitError::Other(
            "GLM-4 MoE Lite --n40-version must be 7 or 8".into(),
        ));
    }
    if !matches!(opts.knobs.in_act_bits, 8 | 16) || !matches!(opts.knobs.out_act_bits, 8 | 16) {
        return Err(EmitError::Other(
            "GLM-4 MoE Lite activation widths must be 8 or 16".into(),
        ));
    }
    if opts.max_layers == Some(0) {
        return Err(EmitError::Other(
            "GLM-4 MoE Lite --max-layers must be positive".into(),
        ));
    }
    if opts.prefill_batch == 1 || opts.prefill_batch > 1024 {
        return Err(EmitError::Other(format!(
            "GLM-4 MoE Lite --prefill-batch {} must be 0 or 2..=1024",
            opts.prefill_batch
        )));
    }
    if matches!(opts.weight_method, WeightQuantMethod::SmoothQuant { .. })
        || opts.smooth_alpha.is_some()
    {
        return Err(EmitError::Other(
            "GLM-4 MoE Lite does not support --weights smoothquant or --smooth-alpha".into(),
        ));
    }
    if opts.imatrix.is_some() || opts.calib_prior_lambda.is_some() {
        return Err(EmitError::Other(
            "GLM-4 MoE Lite does not support --imatrix or --imatrix-lambda".into(),
        ));
    }
    if matches!(opts.core_mode, CoreMode::Multi | CoreMode::All) {
        return Err(EmitError::Other(
            "GLM-4 MoE Lite --core-mode must be single, global4 or global8".into(),
        ));
    }
    if opts.decode_global4 && opts.core_mode != CoreMode::Global8 {
        return Err(EmitError::Other(
            "GLM-4 MoE Lite --decode-global4 requires --core-mode global8".into(),
        ));
    }
    if let WeightQuantMethod::Gptq { damp_percent, .. } = opts.weight_method
        && (!damp_percent.is_finite() || damp_percent < 0.0)
    {
        return Err(EmitError::Other(
            "GLM-4 MoE Lite GPTQ damping must be finite and nonnegative".into(),
        ));
    }
    validate_hadamard_block(opts.hadamard_max_block)
}

fn validate_expert_bits_for_layers(
    cfg: &Glm4MoELiteConfig,
    opts: &CompileLlmOptions,
    n_layers: usize,
    moe_core_mode: CoreMode,
    expert_bits_map: Option<&Glm4MoELiteExpertBitsMap>,
) -> Result<()> {
    if let Some(map) = expert_bits_map {
        for &l in map.keys() {
            if l >= n_layers || cfg.is_dense_layer(l) {
                return Err(EmitError::Other(format!(
                    "expert_bits_map layer {l} is out of range (expected MoE layer in {}..{n_layers}, model has {} layers)",
                    cfg.first_k_dense_replace, cfg.num_hidden_layers
                )));
            }
        }
    }
    let h = cfg.hidden_size;
    let mi = cfg.moe_intermediate_size;
    for l in 0..n_layers {
        if cfg.is_dense_layer(l) {
            continue;
        }
        for (role, [oc, ic]) in [
            ("moe_gate_up_proj", [2 * mi, h]),
            ("moe_down_proj", [h, mi]),
        ] {
            let name = || format!("{role} in layer {l}");
            let (input, output) = opts.effective_act_bits_for(role);
            let knobs = opts
                .knobs
                .with_act_bits(input, output)
                .with_o16_headroom_log2(opts.o16_out_headroom.log2());
            let widths: Vec<u8> = match expert_bits_map.and_then(|m| m.get(&l)) {
                Some((gb, db)) => {
                    if gb.len() != cfg.n_routed_experts || db.len() != cfg.n_routed_experts {
                        return Err(EmitError::Other(format!(
                            "layer {l} expert_bits_map len ({}, {}) != n_routed_experts {}",
                            gb.len(),
                            db.len(),
                            cfg.n_routed_experts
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
                if !shards_fit_resident_budget(oc, ic, bits, 1, moe_core_mode, &[], knobs) {
                    return Err(EmitError::Other(format!(
                        "{}: routed expert (W{bits}) exceeds the {} MiB per-bank resident budget",
                        name(),
                        n40c_target::MAX_BANK_WEIGHT_BYTES / (1024 * 1024),
                    )));
                }
            }
        }
    }
    Ok(())
}

/// The checkpoint and options validated before calibration, with static projection shard counts.
pub struct Glm4MoELiteCompilePlan<'a, S> {
    src: &'a S,
    opts: &'a CompileLlmOptions,
    expert_bits_map: Option<&'a Glm4MoELiteExpertBitsMap>,
    n_layers: usize,
    moe_core_mode: CoreMode,
    static_shards: HashMap<(Option<usize>, &'static str), usize>,
}

impl<S: Glm4MoELiteWeightSource> Glm4MoELiteCompilePlan<'_, S> {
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
        static_projection_specs(self.src.config(), self.n_layers)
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
            static_projection_specs(self.src.config(), self.n_layers)
                .into_iter()
                .map(|spec| spec.proj_name),
            self.src.config().first_k_dense_replace..self.n_layers,
            strict_codes,
        )
    }

    pub fn compile(self, calib: Option<&LlamaCalibData>) -> Result<(Vec<u8>, CompileLlmSummary)> {
        let ready_dir: Option<PathBuf> = std::env::var_os(QWEN4_CODES_ENV).map(PathBuf::from);
        let strict_codes = strict_from_env();
        self.compile_with_ready_dir_strict(calib, ready_dir.as_deref(), strict_codes)
    }

    pub fn compile_with_ready_dir(
        self,
        calib: Option<&LlamaCalibData>,
        ready_dir: Option<&Path>,
    ) -> Result<(Vec<u8>, CompileLlmSummary)> {
        self.compile_with_ready_dir_strict(calib, ready_dir, true)
    }

    pub fn compile_with_ready_dir_strict(
        self,
        calib: Option<&LlamaCalibData>,
        ready_dir: Option<&Path>,
        strict_codes: bool,
    ) -> Result<(Vec<u8>, CompileLlmSummary)> {
        compile_glm4_moe_lite_pack_with_ready_dir(self, calib, ready_dir, strict_codes)
    }
}

/// Check the projections, bit plans, and required tensor headers without reading weight values.
///
/// For routed experts, this checks only the single-expert per-bank resident limit
/// (`MAX_BANK_WEIGHT_BYTES`), not multi-expert slab totals or whole-model 4-bank card DDR
/// allocation.
pub fn validate_glm4_moe_lite_plan<'a, S: Glm4MoELiteWeightSource>(
    src: &'a S,
    opts: &'a CompileLlmOptions,
    expert_bits_map: Option<&'a Glm4MoELiteExpertBitsMap>,
) -> Result<Glm4MoELiteCompilePlan<'a, S>> {
    let cfg = src.config();
    cfg.validate()?;
    validate_glm4_moe_lite_options(opts)?;
    let n_layers = cfg.layers_to_emit(opts);
    // GLM-4 MoE Lite always emits fused gate_up_proj and shared_gate_up_proj, so validate
    // bits_map against fused role agreement even when opts.fuse_qkv_mlp is false.
    let mut fused_opts = opts.clone();
    fused_opts.fuse_qkv_mlp = true;
    fused_opts.validate_bits_map(n_layers)?;

    let moe_core_mode = if opts.decode_global4 {
        CoreMode::Global4
    } else {
        opts.core_mode
    };
    validate_expert_bits_for_layers(cfg, opts, n_layers, moe_core_mode, expert_bits_map)?;

    let mut static_shards = HashMap::new();
    let mut check_static_projection =
        |layer: Option<usize>, role: &'static str, [oc, ic]: [usize; 2]| -> Result<()> {
            let name =
                || layer.map_or_else(|| role.to_string(), |l| format!("{role} in layer {l}"));
            let bits = opts.effective_bits_for(layer, role);
            if !matches!(bits, 2 | 4 | 6 | 8) {
                return Err(EmitError::Other(format!(
                    "{}: unsupported weight bitwidth {bits} (expected 2, 4, 6, or 8)",
                    name()
                )));
            }
            let (input, output) = opts.effective_act_bits_for(role);
            if bits == 6 && input != 16 {
                return Err(EmitError::Other(format!(
                    "{}: W6 requires 16-bit input activations",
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
            let proj_core_mode = if !emit_batched && opts.decode_global4 {
                CoreMode::Global4
            } else {
                opts.core_mode
            };
            let knobs = opts
                .knobs
                .with_act_bits(input, output)
                .with_o16_headroom_log2(opts.o16_out_headroom.log2());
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
                    "{}: GLM-4 MoE Lite supports at most 64 projection shards",
                    name()
                )));
            }
            static_shards.insert((layer, role), n_shards);
            Ok(())
        };

    check_static_projection(None, "lm_head", [cfg.vocab_size, cfg.hidden_size])?;
    for l in 0..n_layers {
        for (role, shape) in cfg.layer_projections(l) {
            if !matches!(role, "moe_gate_up_proj" | "moe_down_proj") {
                check_static_projection(Some(l), role, shape)?;
            }
        }
    }
    validate_checkpoint_tensors(src, n_layers)?;
    Ok(Glm4MoELiteCompilePlan {
        src,
        opts,
        expert_bits_map,
        n_layers,
        moe_core_mode,
        static_shards,
    })
}

fn validate_checkpoint_tensors<S: Glm4MoELiteWeightSource>(src: &S, n_layers: usize) -> Result<()> {
    let cfg = src.config();
    let check = |name: &str, expected: &[usize]| -> Result<()> {
        let shape = src
            .tensor_shape(name)
            .ok_or_else(|| EmitError::Other(format!("missing GLM-4 MoE Lite tensor '{name}'")))?;
        check_shape(name, shape, expected)
    };
    let reject = |name: &str, reason: &str| -> Result<()> {
        if src.has_tensor(name) {
            return Err(EmitError::Other(format!(
                "unexpected GLM-4 MoE Lite tensor '{name}': {reason}"
            )));
        }
        Ok(())
    };
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let mi = cfg.moe_intermediate_size;
    let si = cfg.shared_intermediate_size();
    let qa = cfg.q_lora_rank;
    let kva = cfg.kv_lora_rank;
    let kva_full = cfg.kv_a_dim();
    let qb_dim = cfg.q_b_dim();
    let kvb_dim = cfg.kv_b_dim();
    let o_in_dim = cfg.o_in_dim();
    let experts = cfg.n_routed_experts;
    let check_mlp = |keys: [String; 3], width: usize| -> Result<()> {
        for (name, shape) in keys.iter().zip([[width, h], [width, h], [h, width]]) {
            check(name, &shape)?;
        }
        Ok(())
    };

    check("model.embed_tokens.weight", &[cfg.vocab_size, h])?;
    check("model.norm.weight", &[h])?;
    if !cfg.tie_word_embeddings {
        check("lm_head.weight", &[cfg.vocab_size, h])?;
    }

    for l in 0..n_layers {
        let layer = format!("model.layers.{l}");
        check(&format!("{layer}.input_layernorm.weight"), &[h])?;
        check(&format!("{layer}.self_attn.q_a_proj.weight"), &[qa, h])?;
        check(&format!("{layer}.self_attn.q_a_layernorm.weight"), &[qa])?;
        check(&format!("{layer}.self_attn.q_b_proj.weight"), &[qb_dim, qa])?;
        check(
            &format!("{layer}.self_attn.kv_a_proj_with_mqa.weight"),
            &[kva_full, h],
        )?;
        check(&format!("{layer}.self_attn.kv_a_layernorm.weight"), &[kva])?;
        check(
            &format!("{layer}.self_attn.kv_b_proj.weight"),
            &[kvb_dim, kva],
        )?;
        check(&format!("{layer}.self_attn.o_proj.weight"), &[h, o_in_dim])?;
        for proj in [
            "q_a_proj",
            "kv_a_proj_with_mqa",
            "q_b_proj",
            "kv_b_proj",
            "o_proj",
        ] {
            reject(
                &format!("{layer}.self_attn.{proj}.bias"),
                "attention_bias is not supported",
            )?;
        }
        check(&format!("{layer}.post_attention_layernorm.weight"), &[h])?;

        if cfg.is_dense_layer(l) {
            let keys =
                ["gate_proj", "up_proj", "down_proj"].map(|p| format!("{layer}.mlp.{p}.weight"));
            check_mlp(keys, inter)?;
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                reject(
                    &format!("{layer}.mlp.{proj}.bias"),
                    "mlp_bias is not supported",
                )?;
            }
            for extra in [
                format!("{layer}.mlp.gate.weight"),
                format!("{layer}.mlp.gate.e_score_correction_bias"),
                format!("{layer}.mlp.gate.bias"),
                format!("{layer}.mlp.experts.gate_up_proj"),
                format!("{layer}.mlp.experts.down_proj"),
            ] {
                reject(&extra, "layer is dense")?;
            }
            for stem in ["shared_experts", "shared_expert"] {
                if let Some(keys) = mlp_weight_keys(src, &format!("{layer}.mlp.{stem}")) {
                    return Err(EmitError::Other(format!(
                        "unexpected GLM-4 MoE Lite tensor '{}': layer {l} is dense",
                        keys[0]
                    )));
                }
            }
            for e in 0..experts {
                if let Some(keys) = mlp_weight_keys(src, &format!("{layer}.mlp.experts.{e}")) {
                    return Err(EmitError::Other(format!(
                        "unexpected GLM-4 MoE Lite tensor '{}': layer {l} is dense",
                        keys[0]
                    )));
                }
            }
        } else {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                reject(
                    &format!("{layer}.mlp.{proj}.weight"),
                    "layer is MoE, not dense",
                )?;
            }
            check(&format!("{layer}.mlp.gate.weight"), &[experts, h])?;
            if let Some(bias_key) = router_bias_key(src, l)? {
                check(&bias_key, &[experts])?;
            }
            if si > 0 {
                check_mlp(shared_expert_weight_keys(src, l)?, si)?;
            } else {
                for stem in ["shared_experts", "shared_expert"] {
                    if let Some(keys) = mlp_weight_keys(src, &format!("{layer}.mlp.{stem}")) {
                        return Err(EmitError::Other(format!(
                            "unexpected GLM-4 MoE Lite tensor '{}': n_shared_experts is 0",
                            keys[0]
                        )));
                    }
                }
            }

            let mut any_per_expert = false;
            let mut first_missing_expert = None;
            for e in 0..experts {
                if let Some(keys) = mlp_weight_keys(src, &format!("{layer}.mlp.experts.{e}")) {
                    any_per_expert = true;
                    check_mlp(keys, mi)?;
                } else if first_missing_expert.is_none() {
                    first_missing_expert = Some(e);
                }
            }
            let gu_key = format!("{layer}.mlp.experts.gate_up_proj");
            let dn_key = format!("{layer}.mlp.experts.down_proj");
            let any_stacked = src.has_tensor(&gu_key) || src.has_tensor(&dn_key);
            if any_per_expert && any_stacked {
                return Err(EmitError::Other(format!(
                    "layer {l}: both per-expert and stacked expert tensors are present"
                )));
            }
            if let Some(missing_e) = first_missing_expert {
                if any_per_expert {
                    return Err(EmitError::Other(format!(
                        "missing GLM-4 MoE Lite tensor '{layer}.mlp.experts.{missing_e}.gate_proj.weight'"
                    )));
                }
                let gu_shape = src.tensor_shape(&gu_key).ok_or_else(|| {
                    EmitError::Other(format!("missing GLM-4 MoE Lite tensor '{gu_key}'"))
                })?;
                if gu_shape != [experts, 2 * mi, h] && gu_shape != [experts, h, 2 * mi] {
                    return Err(EmitError::Other(format!(
                        "{gu_key}: shape {gu_shape:?}, expected [{experts}, {}, {h}] or [{experts}, {h}, {}]",
                        2 * mi,
                        2 * mi
                    )));
                }
                let dn_shape = src.tensor_shape(&dn_key).ok_or_else(|| {
                    EmitError::Other(format!("missing GLM-4 MoE Lite tensor '{dn_key}'"))
                })?;
                if dn_shape != [experts, h, mi] && dn_shape != [experts, mi, h] {
                    return Err(EmitError::Other(format!(
                        "{dn_key}: shape {dn_shape:?}, expected [{experts}, {h}, {mi}] or [{experts}, {mi}, {h}]"
                    )));
                }
            }
        }
    }
    Ok(())
}

// ============================================================================
// FP32 Forward Pass + Per-Projection & Per-Expert Calibration
// ============================================================================

/// Collect per-projection output scales and, for GPTQ, the projection inputs.
pub fn calibrate_glm4_moe_lite_fp32_chunks_rot<S: Glm4MoELiteWeightSource>(
    src: &S,
    chunks: &[&[usize]],
    max_layers: Option<usize>,
    collect_inputs: bool,
    hadamard_max_block: usize,
) -> Result<LlamaCalibData> {
    let (_, calib) = forward_fp32(
        src,
        chunks,
        max_layers,
        collect_inputs,
        hadamard_max_block,
        false,
    )?;
    Ok(calib)
}

fn forward_fp32<S: Glm4MoELiteWeightSource>(
    src: &S,
    chunks: &[&[usize]],
    max_layers: Option<usize>,
    collect_inputs: bool,
    hadamard_max_block: usize,
    retain_logits: bool,
) -> Result<(Vec<Vec<f32>>, LlamaCalibData)> {
    if chunks.iter().all(|c| c.is_empty()) {
        return Err(EmitError::Other("empty calibration chunks".into()));
    }
    let cfg = src.config();
    cfg.validate()?;
    validate_hadamard_block(hadamard_max_block)?;
    let n_layers = max_layers
        .unwrap_or(cfg.num_hidden_layers)
        .min(cfg.num_hidden_layers);
    if n_layers == 0 {
        return Err(EmitError::Other(
            "GLM-4 MoE Lite --max-layers must be positive".into(),
        ));
    }
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let mi = cfg.moe_intermediate_size;
    let si = cfg.shared_intermediate_size();
    let qa = cfg.q_lora_rank;
    let kva = cfg.kv_lora_rank;
    let kva_full = cfg.kv_a_dim();
    let qkv_a_dim = cfg.qkv_a_dim();
    let qb_dim = cfg.q_b_dim();
    let kvb_dim = cfg.kv_b_dim();
    let o_in_dim = cfg.o_in_dim();
    let n_heads = cfg.num_attention_heads;
    let qk_nope = cfg.qk_nope_head_dim;
    let qk_rope = cfg.qk_rope_head_dim;
    let qk_hd = cfg.qk_head_dim();
    let v_hd = cfg.v_head_dim;
    let kv_head_stride = qk_nope + v_hd;
    let attn_scale = cfg.attn_scale();

    let embed = src.read_tensor_shaped("model.embed_tokens.weight", &[cfg.vocab_size, h])?;
    let chunk_lens: Vec<usize> = chunks.iter().map(|c| c.len()).collect();
    let mut h_states = embed_token_rows(
        &embed,
        cfg.vocab_size,
        h,
        chunks.iter().flat_map(|c| c.iter().copied()),
    )?;
    drop(embed);
    let total_tok = h_states.len();

    let mut calib = LlamaCalibData::default();

    for l in 0..n_layers {
        let in_ln =
            src.read_tensor_shaped(&format!("model.layers.{l}.input_layernorm.weight"), &[h])?;
        let q_a_w = src.read_tensor_shaped(
            &format!("model.layers.{l}.self_attn.q_a_proj.weight"),
            &[qa, h],
        )?;
        let q_a_ln = src.read_tensor_shaped(
            &format!("model.layers.{l}.self_attn.q_a_layernorm.weight"),
            &[qa],
        )?;
        let q_b_w = src.read_tensor_shaped(
            &format!("model.layers.{l}.self_attn.q_b_proj.weight"),
            &[qb_dim, qa],
        )?;
        let kv_a_w = src.read_tensor_shaped(
            &format!("model.layers.{l}.self_attn.kv_a_proj_with_mqa.weight"),
            &[kva_full, h],
        )?;
        let kv_a_ln = src.read_tensor_shaped(
            &format!("model.layers.{l}.self_attn.kv_a_layernorm.weight"),
            &[kva],
        )?;
        let kv_b_w = src.read_tensor_shaped(
            &format!("model.layers.{l}.self_attn.kv_b_proj.weight"),
            &[kvb_dim, kva],
        )?;
        let o_w = src.read_tensor_shaped(
            &format!("model.layers.{l}.self_attn.o_proj.weight"),
            &[h, o_in_dim],
        )?;

        let xns: Vec<Vec<f32>> = h_states
            .iter()
            .map(|hv| rms_norm_f32(hv, &in_ln, cfg.rms_norm_eps))
            .collect();
        let q_as = matmul_batch_f32(&xns, &q_a_w, qa, h);
        let kv_as = matmul_batch_f32(&xns, &kv_a_w, kva_full, h);

        let mut qkv_as = Vec::with_capacity(total_tok);
        let mut q_a_normed = Vec::with_capacity(total_tok);
        let mut kv_nope_normed = Vec::with_capacity(total_tok);
        let mut k_rots_raw = Vec::with_capacity(total_tok);
        for (q_a_row, kv_a_row) in q_as.iter().zip(kv_as.iter()) {
            let mut fused = Vec::with_capacity(qkv_a_dim);
            fused.extend_from_slice(q_a_row);
            fused.extend_from_slice(kv_a_row);
            qkv_as.push(fused);
            q_a_normed.push(rms_norm_f32(q_a_row, &q_a_ln, MLA_LATENT_NORM_EPS));
            kv_nope_normed.push(rms_norm_f32(
                &kv_a_row[..kva],
                &kv_a_ln,
                MLA_LATENT_NORM_EPS,
            ));
            k_rots_raw.push(kv_a_row[kva..kva_full].to_vec());
        }
        record_calib_proj(
            &mut calib,
            &format!("layer_{l:02}_qkv_a_proj"),
            &xns,
            &qkv_as,
            qkv_a_dim,
            collect_inputs,
            hadamard_max_block,
        );

        let q_bs = matmul_batch_f32(&q_a_normed, &q_b_w, qb_dim, qa);
        record_calib_proj(
            &mut calib,
            &format!("layer_{l:02}_q_b_proj"),
            &q_a_normed,
            &q_bs,
            qb_dim,
            collect_inputs,
            hadamard_max_block,
        );

        let kv_bs = matmul_batch_f32(&kv_nope_normed, &kv_b_w, kvb_dim, kva);
        record_calib_proj(
            &mut calib,
            &format!("layer_{l:02}_kv_b_proj"),
            &kv_nope_normed,
            &kv_bs,
            kvb_dim,
            collect_inputs,
            hadamard_max_block,
        );

        let mut attns = Vec::with_capacity(total_tok);
        let mut cursor = 0usize;
        for &clen in &chunk_lens {
            let mut k_nope_cache: Vec<Vec<f32>> = Vec::with_capacity(clen);
            let mut k_rot_cache: Vec<Vec<f32>> = Vec::with_capacity(clen);
            let mut v_cache: Vec<Vec<f32>> = Vec::with_capacity(clen);
            for pos in 0..clen {
                let idx = cursor + pos;
                let (cos, sin) =
                    mla_rope_cos_sin(qk_rope, cfg.partial_rotary_factor, pos, cfg.rope_theta);
                let mut q_h = q_bs[idx].clone();
                for head in q_h.chunks_exact_mut(qk_hd) {
                    apply_mla_rope_slice(&mut head[qk_nope..], &cos, &sin, cfg.rope_interleave);
                }
                let mut k_rot = k_rots_raw[idx].clone();
                apply_mla_rope_slice(&mut k_rot, &cos, &sin, cfg.rope_interleave);

                let kv_row = &kv_bs[idx];
                let mut k_nope = Vec::with_capacity(n_heads * qk_nope);
                let mut v_row = Vec::with_capacity(n_heads * v_hd);
                for head in kv_row.chunks_exact(kv_head_stride) {
                    k_nope.extend_from_slice(&head[..qk_nope]);
                    v_row.extend_from_slice(&head[qk_nope..]);
                }
                k_nope_cache.push(k_nope);
                k_rot_cache.push(k_rot);
                v_cache.push(v_row);

                let attn = causal_mla_step_f32(
                    &q_h,
                    &k_nope_cache,
                    &k_rot_cache,
                    &v_cache,
                    n_heads,
                    qk_nope,
                    qk_rope,
                    v_hd,
                    attn_scale,
                );
                attns.push(attn);
            }
            cursor += clen;
        }

        let os = matmul_batch_f32(&attns, &o_w, h, o_in_dim);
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
            for (a, &b) in hv.iter_mut().zip(ov.iter()) {
                *a += b;
            }
        }

        let post_ln = src.read_tensor_shaped(
            &format!("model.layers.{l}.post_attention_layernorm.weight"),
            &[h],
        )?;
        let xn2s: Vec<Vec<f32>> = h_states
            .iter()
            .map(|hv| rms_norm_f32(hv, &post_ln, cfg.rms_norm_eps))
            .collect();

        if cfg.is_dense_layer(l) {
            let gw = src.read_tensor_shaped(
                &format!("model.layers.{l}.mlp.gate_proj.weight"),
                &[inter, h],
            )?;
            let uw = src
                .read_tensor_shaped(&format!("model.layers.{l}.mlp.up_proj.weight"), &[inter, h])?;
            let dw = src.read_tensor_shaped(
                &format!("model.layers.{l}.mlp.down_proj.weight"),
                &[h, inter],
            )?;
            let gs = matmul_batch_f32(&xn2s, &gw, inter, h);
            let us = matmul_batch_f32(&xn2s, &uw, inter, h);
            let mut gus = Vec::with_capacity(total_tok);
            let mut sws = Vec::with_capacity(total_tok);
            for (g, u) in gs.iter().zip(us.iter()) {
                let mut gu = Vec::with_capacity(2 * inter);
                gu.extend_from_slice(g);
                gu.extend_from_slice(u);
                gus.push(gu);
                sws.push(swiglu_vec(g, u));
            }
            let ds = matmul_batch_f32(&sws, &dw, h, inter);
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_gate_up_proj"),
                &xn2s,
                &gus,
                2 * inter,
                collect_inputs,
                hadamard_max_block,
            );
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_down_proj"),
                &sws,
                &ds,
                h,
                collect_inputs,
                hadamard_max_block,
            );
            for (hv, dv) in h_states.iter_mut().zip(ds.iter()) {
                for (a, &b) in hv.iter_mut().zip(dv.iter()) {
                    *a += b;
                }
            }
        } else {
            let (router_w, router_bias) = src.read_router_weights(l)?;
            let mut ffn_outs = vec![vec![0.0f32; h]; total_tok];

            if si > 0 {
                let (sgw, suw, sdw) = src.read_shared_expert_weights(l)?;
                let sgs = matmul_batch_f32(&xn2s, &sgw, si, h);
                let sus = matmul_batch_f32(&xn2s, &suw, si, h);
                let mut sgus = Vec::with_capacity(total_tok);
                let mut ssws = Vec::with_capacity(total_tok);
                for (g, u) in sgs.iter().zip(sus.iter()) {
                    let mut gu = Vec::with_capacity(2 * si);
                    gu.extend_from_slice(g);
                    gu.extend_from_slice(u);
                    sgus.push(gu);
                    ssws.push(swiglu_vec(g, u));
                }
                let sds = matmul_batch_f32(&ssws, &sdw, h, si);
                record_calib_proj(
                    &mut calib,
                    &format!("layer_{l:02}_shared_gate_up_proj"),
                    &xn2s,
                    &sgus,
                    2 * si,
                    collect_inputs,
                    hadamard_max_block,
                );
                record_calib_proj(
                    &mut calib,
                    &format!("layer_{l:02}_shared_down_proj"),
                    &ssws,
                    &sds,
                    h,
                    collect_inputs,
                    hadamard_max_block,
                );
                for (fo, sd) in ffn_outs.iter_mut().zip(sds.iter()) {
                    for (a, &b) in fo.iter_mut().zip(sd.iter()) {
                        *a += b;
                    }
                }
            }

            let mut expert_tokens: Vec<Vec<(usize, f32)>> = vec![Vec::new(); cfg.n_routed_experts];
            for (t, xn) in xn2s.iter().enumerate() {
                let routed = route_glm4_token_f32(
                    xn,
                    &router_w,
                    router_bias.as_deref(),
                    cfg.n_routed_experts,
                    cfg.num_experts_per_tok,
                    cfg.n_group,
                    cfg.topk_group,
                    cfg.norm_topk_prob,
                    cfg.routed_scaling_factor,
                );
                for (eid, wt) in routed {
                    expert_tokens[eid].push((t, wt));
                }
            }

            for (e, toks) in expert_tokens.iter().enumerate() {
                let gate_up_key = format!("layer_{l:02}_moe_e{e:03}_gate_up");
                let down_key = format!("layer_{l:02}_moe_e{e:03}_down");
                if toks.is_empty() {
                    // An empty entry records a routed expert with zero calibration tokens.
                    if collect_inputs {
                        calib.calib_inputs.insert(gate_up_key, Vec::new());
                        calib.calib_inputs.insert(down_key, Vec::new());
                    }
                    continue;
                }
                let (gw, uw, dw) = src.read_expert_weights(l, e)?;
                let ex_xs: Vec<Vec<f32>> = toks.iter().map(|&(t, _)| xn2s[t].clone()).collect();
                let gs = matmul_batch_f32(&ex_xs, &gw, mi, h);
                let us = matmul_batch_f32(&ex_xs, &uw, mi, h);
                let mut gus = Vec::with_capacity(gs.len());
                let mut sws = Vec::with_capacity(gs.len());
                for (g, u) in gs.iter().zip(us.iter()) {
                    let mut gu = Vec::with_capacity(2 * mi);
                    gu.extend_from_slice(g);
                    gu.extend_from_slice(u);
                    gus.push(gu);
                    sws.push(swiglu_vec(g, u));
                }
                let ds = matmul_batch_f32(&sws, &dw, h, mi);
                record_calib_proj(
                    &mut calib,
                    &gate_up_key,
                    &ex_xs,
                    &gus,
                    2 * mi,
                    collect_inputs,
                    hadamard_max_block,
                );
                record_calib_proj(
                    &mut calib,
                    &down_key,
                    &sws,
                    &ds,
                    h,
                    collect_inputs,
                    hadamard_max_block,
                );
                for (&(t, wt), dv) in toks.iter().zip(ds.iter()) {
                    for (a, &b) in ffn_outs[t].iter_mut().zip(dv.iter()) {
                        *a += b * wt;
                    }
                }
            }

            for (hv, fo) in h_states.iter_mut().zip(ffn_outs.iter()) {
                for (a, &b) in hv.iter_mut().zip(fo.iter()) {
                    *a += b;
                }
            }
        }
    }

    let final_norm = src.read_tensor_shaped("model.norm.weight", &[h])?;
    let lm_w = if cfg.tie_word_embeddings {
        src.read_tensor_shaped("model.embed_tokens.weight", &[cfg.vocab_size, h])?
    } else {
        src.read_tensor_shaped("lm_head.weight", &[cfg.vocab_size, h])?
    };
    let lm_xns: Vec<Vec<f32>> = h_states
        .iter()
        .map(|hv| rms_norm_f32(hv, &final_norm, cfg.rms_norm_eps))
        .collect();
    let mut all_logits = if retain_logits {
        Vec::with_capacity(total_tok)
    } else {
        Vec::new()
    };
    let lm_rot = (hadamard_max_block > 1).then(|| fwht_vecs(&lm_xns, hadamard_max_block));
    let lm_xns_cal = lm_rot.as_deref().unwrap_or(&lm_xns);
    let mut lm_gmax = 1e-6f32;
    for (batch_raw, batch_cal) in lm_xns.chunks(64).zip(lm_xns_cal.chunks(64)) {
        let ys = matmul_batch_f32(batch_raw, &lm_w, cfg.vocab_size, h);
        for (x, y) in batch_cal.iter().zip(ys) {
            let x_peak = x.iter().fold(1e-7f32, |m, &v| m.max(v.abs()));
            let y_peak = y.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            lm_gmax = lm_gmax.max(y_peak / x_peak);
            if retain_logits {
                all_logits.push(y);
            }
        }
    }
    calib
        .out_scales
        .insert("lm_head".into(), vec![(lm_gmax * 1.25 / 127.0).max(1e-7)]);
    if collect_inputs {
        calib
            .calib_inputs
            .insert("lm_head".into(), lm_rot.unwrap_or(lm_xns));
    }

    Ok((all_logits, calib))
}

// ============================================================================
// Compiler: Glm4MoELite -> .n40pack (MLA + Dense Prefix + 4-Bank DDR MoE)
// ============================================================================

struct StaticProjSpec {
    layer: Option<usize>,
    role: &'static str,
    proj_name: String,
    calib_key: String,
    oc: usize,
    ic: usize,
}

fn static_projection_specs(cfg: &Glm4MoELiteConfig, n_layers: usize) -> Vec<StaticProjSpec> {
    let mut specs = Vec::new();
    for l in 0..n_layers {
        for (role, [oc, ic]) in cfg.layer_projections(l) {
            if matches!(role, "moe_gate_up_proj" | "moe_down_proj") {
                continue;
            }
            let proj_name = format!("layer_{l:02}_{role}");
            specs.push(StaticProjSpec {
                layer: Some(l),
                role,
                calib_key: proj_name.clone(),
                proj_name,
                oc,
                ic,
            });
        }
    }
    specs.push(StaticProjSpec {
        layer: None,
        role: "lm_head",
        proj_name: "lm_head".to_string(),
        calib_key: "lm_head".to_string(),
        oc: cfg.vocab_size,
        ic: cfg.hidden_size,
    });
    specs
}

fn validate_glm4_ready_and_gptq_inputs<S: Glm4MoELiteWeightSource>(
    plan: &Glm4MoELiteCompilePlan<'_, S>,
    calib: Option<&LlamaCalibData>,
    expert_bits_map: Option<&Glm4MoELiteExpertBitsMap>,
    ready_codes: &ReadyCodes<'_>,
) -> Result<()> {
    let cfg = plan.src.config();
    let opts = plan.opts;
    let is_gptq = matches!(opts.weight_method, WeightQuantMethod::Gptq { .. });
    if ready_codes.dir().is_none() && is_gptq && calib.is_none() {
        return Err(EmitError::Other(
            "GLM-4 MoE Lite --weights gptq requires calibration tokens".into(),
        ));
    }

    for spec in static_projection_specs(cfg, plan.n_layers) {
        let bits = opts.effective_bits_for(spec.layer, spec.role);
        let has_ready = match ready_codes.static_dir(&spec.proj_name) {
            Some(rd) => validate_ready_static_header(rd, &spec.proj_name, spec.oc, spec.ic, bits)?,
            None => false,
        };
        if !has_ready {
            ready_codes.require_fallback_out_scale(opts, spec.role, &spec.proj_name, || {
                calib.is_some_and(|c| {
                    has_static_out_scale(c, &spec.proj_name, spec.oc)
                        || spec.layer.is_some_and(|l| match spec.role {
                            "qkv_a_proj" => has_split_out_scales(
                                c,
                                l,
                                &[
                                    ("q_a_proj", cfg.q_lora_rank),
                                    ("kv_a_proj_with_mqa", cfg.kv_a_dim()),
                                ],
                            ),
                            "gate_up_proj" => has_split_out_scales(
                                c,
                                l,
                                &[("gate_proj", spec.oc / 2), ("up_proj", spec.oc / 2)],
                            ),
                            "shared_gate_up_proj" => has_split_out_scales(
                                c,
                                l,
                                &[
                                    ("shared_gate_proj", spec.oc / 2),
                                    ("shared_up_proj", spec.oc / 2),
                                ],
                            ),
                            _ => false,
                        })
                })
            })?;
        }
        if !has_ready && is_gptq {
            let xs = calib
                .and_then(|c| c.calib_inputs.get(&spec.calib_key))
                .filter(|xs| !xs.is_empty())
                .ok_or_else(|| match ready_codes.dir() {
                    Some(rd) => EmitError::Other(format!(
                        "GLM-4 MoE Lite GPTQ requires calibration activations for '{}' (ready static '{}' is missing from '{}')",
                        spec.calib_key,
                        spec.proj_name,
                        rd.display()
                    )),
                    None => EmitError::Other(format!(
                        "GLM-4 MoE Lite GPTQ requires calibration activations for '{}'. Supply calibration tokens that exercise this projection",
                        spec.calib_key
                    )),
                })?;
            validate_gptq_calib_rows(xs, spec.ic, &spec.calib_key)?;
        }
    }

    let h = cfg.hidden_size;
    let mi = cfg.moe_intermediate_size;
    for l in 0..plan.n_layers {
        if cfg.is_dense_layer(l) {
            continue;
        }
        let default_gu_bits = opts.effective_bits_for(Some(l), "moe_gate_up_proj");
        let default_dn_bits = opts.effective_bits_for(Some(l), "moe_down_proj");
        let (gu_bits, dn_bits) = match expert_bits_map.and_then(|m| m.get(&l)) {
            Some((gb, db)) => (gb.clone(), db.clone()),
            None => (
                vec![default_gu_bits; cfg.n_routed_experts],
                vec![default_dn_bits; cfg.n_routed_experts],
            ),
        };
        for (bank_tag, oc, ic, bits) in
            [("gate_up", 2 * mi, h, &gu_bits), ("down", h, mi, &dn_bits)]
        {
            if let Some(rd) = ready_codes.bank_dir(l, bank_tag) {
                validate_ready_bank_header(rd, l, bank_tag, oc, ic, bits)?;
                continue;
            }
            ready_codes.require_fallback_bank_out_scales(
                opts,
                calib,
                l,
                bank_tag,
                oc,
                cfg.n_routed_experts,
            )?;
            if is_gptq {
                for eid in 0..cfg.n_routed_experts {
                    let ckey = format!("layer_{l:02}_moe_e{eid:03}_{bank_tag}");
                    let xs = calib
                        .and_then(|c| c.calib_inputs.get(&ckey))
                        .ok_or_else(|| {
                            EmitError::Other(format!(
                                "GLM-4 MoE Lite GPTQ requires calibration activations for '{ckey}'. Supply calibration tokens that exercise this projection"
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

fn program_needs_variant_io(program: &N40File) -> bool {
    program.mma.first().is_some_and(|mma| {
        mma.decode_json().is_ok_and(|meta| {
            meta["n40c_sim"]["gemm_variants_v1"]["variants"]
                .as_array()
                .is_some_and(|variants| variants.iter().any(|v| !v["io_addrs"].is_null()))
        })
    })
}

/// Compile a `Glm4MoELite` model into a verified `.n40pack` bundle using uniform per-layer
/// expert widths (or `bit_plan.json` if `QWEN4_CODES` is set).
pub fn compile_glm4_moe_lite_to_n40pack_calibrated<S: Glm4MoELiteWeightSource>(
    src: &S,
    opts: &CompileLlmOptions,
    calib: Option<&LlamaCalibData>,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    validate_glm4_moe_lite_plan(src, opts, None)?.compile(calib)
}

/// Compile a `Glm4MoELite` model with optional per-layer, per-expert bitwidth overrides
/// (`expert_bits_map`, supporting groups of 2, 4, 6, and 8 bits per layer and per matrix).
///
/// Reads `QWEN4_CODES` and `QWEN4_CODES_STRICT` from the environment when present.
pub fn compile_glm4_moe_lite_to_n40pack_with_expert_bits<S: Glm4MoELiteWeightSource>(
    src: &S,
    opts: &CompileLlmOptions,
    calib: Option<&LlamaCalibData>,
    expert_bits_map: Option<&Glm4MoELiteExpertBitsMap>,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    validate_glm4_moe_lite_plan(src, opts, expert_bits_map)?.compile(calib)
}

fn compile_glm4_moe_lite_pack_with_ready_dir<S: Glm4MoELiteWeightSource>(
    plan: Glm4MoELiteCompilePlan<'_, S>,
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

    let loaded_bit_plan = match (plan.expert_bits_map, ready_dir) {
        (None, Some(rd)) => load_glm4_ready_expert_bits_for_prefix(
            rd,
            plan.src.config().first_k_dense_replace,
            plan.n_layers,
            plan.src.config().num_hidden_layers,
            plan.src.config().n_routed_experts,
        )?,
        _ => None,
    };
    if let Some(ref bp) = loaded_bit_plan {
        validate_expert_bits_for_layers(
            plan.src.config(),
            plan.opts,
            plan.n_layers,
            plan.moe_core_mode,
            Some(bp),
        )?;
    }
    let eff_expert_bits = plan.expert_bits_map.or(loaded_bit_plan.as_ref());

    if let Some(rd) = ready_dir {
        eprintln!(
            "  [glm4-codes] loading pre-solved codes from {}",
            rd.display()
        );
    }
    let pack_uses_a16 = plan.src.config().emits_any_a16(plan.opts);
    validate_glm4_ready_and_gptq_inputs(&plan, eff_calib, eff_expert_bits, &ready_codes)?;
    check_a16_calib_entry(pack_uses_a16, plan.opts.allow_uncalibrated_a16, eff_calib)?;

    let Glm4MoELiteCompilePlan {
        src,
        opts,
        n_layers,
        moe_core_mode,
        static_shards,
        ..
    } = plan;
    let cfg = src.config();
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let mi = cfg.moe_intermediate_size;
    let si = cfg.shared_intermediate_size();
    let qa = cfg.q_lora_rank;
    let kva = cfg.kv_lora_rank;
    let kva_full = cfg.kv_a_dim();
    let qkv_a_dim = cfg.qkv_a_dim();
    let qb_dim = cfg.q_b_dim();
    let kvb_dim = cfg.kv_b_dim();
    let o_in_dim = cfg.o_in_dim();

    let mut builder = N40PackBuilder::new(&cfg.model_name)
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

    // 1. Q8 host embed_tokens + per-row FP32 scales.
    let embed_f32 = src.read_tensor_shaped("model.embed_tokens.weight", &[cfg.vocab_size, h])?;
    let (emb_q8, emb_scales) = quantize_embed_rows_q8(&embed_f32, cfg.vocab_size, h);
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
    acc.host_tensors_emitted += 2;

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
        WeightQuantMethod::Gptq { .. } => QuantMethodTag::Gptq,
        WeightQuantMethod::SmoothQuant { .. } => {
            return Err(EmitError::Other(
                "GLM-4 MoE Lite does not support --weights smoothquant or --smooth-alpha".into(),
            ));
        }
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
                               calib_key: &str,
                               oc: usize,
                               ic: usize,
                               bits: u8,
                               explicit_out_scales: Option<&[f32]>,
                               layer: Option<usize>,
                               read_weights: &dyn Fn() -> Result<Vec<f32>>|
     -> Result<()> {
        let is_lm_head = role == "lm_head";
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
        let fallback_override = eff_calib
            .and_then(|c| c.out_scales.get(proj_name))
            .filter(|v| v.len() == 1 || v.len() == oc)
            .and_then(|v| v.first().copied());

        if (in_act_bits == 16 || out_act_bits == 16)
            && per_ch_out.is_none()
            && fallback_override.is_none()
            && !opts.allow_uncalibrated_a16
        {
            return Err(EmitError::Other(format!(
                "projection '{proj_name}' (role '{role}', A{in_act_bits}->O{out_act_bits}) has no calibrated output scale"
            )));
        }

        let (qw, w_row_rms) = if let Some((rqw, rms)) = ready_static {
            (rqw, rms)
        } else {
            let mut w_f32 = read_weights()?;
            if w_f32.len() != oc * ic {
                return Err(EmitError::Other(format!(
                    "projection '{proj_name}' weight len {} != {oc} x {ic}",
                    w_f32.len()
                )));
            }
            if opts.hadamard_max_block > 1 {
                let hblk = opts.hadamard_max_block;
                w_f32.par_chunks_mut(ic).for_each(|row| {
                    fwht_blocks_inplace(row, hblk);
                });
            }
            let rms = matrix_row_rms(&w_f32, oc, ic);
            let q = quantize_matrix_strict(&w_f32, oc, ic, bits, calib_key, opts, eff_calib)?;
            drop(w_f32);
            (q, rms)
        };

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

        let emit_batched = opts.prefill_batch > 1 && !is_lm_head;
        let proj_knobs = opts
            .knobs
            .with_act_bits(in_act_bits, out_act_bits)
            .with_o16_headroom_log2(opts.o16_out_headroom.log2());
        let n_shards = static_shards.get(&(layer, role)).ok_or_else(|| {
            EmitError::Other(format!(
                "{proj_name}: missing projection from GLM-4 MoE Lite compile plan"
            ))
        })?;
        let shard_ranges = partition_oc_shards(oc, *n_shards);
        let is_sharded = shard_ranges.len() > 1;
        for (si_idx, &(oc_start, oc_len)) in shard_ranges.iter().enumerate() {
            let shard_name = if is_sharded {
                format!("{proj_name}_s{si_idx}")
            } else {
                proj_name.to_string()
            };
            let w_q_slice = &qw.qdata[oc_start * ic..(oc_start + oc_len) * ic];
            let w_s_slice = &qw.scales[oc_start..oc_start + oc_len];
            let out_s_slice = eff_per_ch.map(|v| &v[oc_start..oc_start + oc_len]);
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
                core_mode: if !emit_batched && opts.decode_global4 {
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
            if emit_batched && program_needs_variant_io(&n40) {
                builder.require_feature("variant_io_v1");
            }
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

    // 2. Compile layers 0..n_layers (MTP layers are excluded).
    for l in 0..n_layers {
        let in_ln =
            src.read_tensor_shaped(&format!("model.layers.{l}.input_layernorm.weight"), &[h])?;
        add_host_fp32(
            &mut builder,
            &mut acc,
            format!("layer_{l:02}_input_layernorm"),
            vec![h as u64],
            &in_ln,
        )?;

        // Fused qkv_a_proj: rows of q_a_proj first, then kv_a_proj_with_mqa.
        let qkv_a_name = format!("layer_{l:02}_qkv_a_proj");
        let qkv_a_out_scales: Option<Vec<f32>> = eff_calib.and_then(|c| {
            if let Some(v) = c.out_scales.get(&qkv_a_name)
                && v.len() == qkv_a_dim
            {
                return Some(v.clone());
            }
            let qo = c.out_scales.get(&format!("layer_{l:02}_q_a_proj"))?;
            let kvo = c
                .out_scales
                .get(&format!("layer_{l:02}_kv_a_proj_with_mqa"))?;
            if qo.len() == qa && kvo.len() == kva_full {
                let mut all = Vec::with_capacity(qkv_a_dim);
                all.extend_from_slice(qo);
                all.extend_from_slice(kvo);
                Some(all)
            } else {
                None
            }
        });
        compile_static_proj(
            &mut builder,
            &mut acc,
            &qkv_a_name,
            "qkv_a_proj",
            &qkv_a_name,
            qkv_a_dim,
            h,
            opts.effective_bits_for(Some(l), "qkv_a_proj"),
            qkv_a_out_scales.as_deref(),
            Some(l),
            &|| {
                let qw = src.read_tensor_shaped(
                    &format!("model.layers.{l}.self_attn.q_a_proj.weight"),
                    &[qa, h],
                )?;
                let kvw = src.read_tensor_shaped(
                    &format!("model.layers.{l}.self_attn.kv_a_proj_with_mqa.weight"),
                    &[kva_full, h],
                )?;
                let mut w = Vec::with_capacity(qkv_a_dim * h);
                w.extend_from_slice(&qw);
                w.extend_from_slice(&kvw);
                Ok(w)
            },
        )?;

        let q_a_ln = src.read_tensor_shaped(
            &format!("model.layers.{l}.self_attn.q_a_layernorm.weight"),
            &[qa],
        )?;
        add_host_fp32(
            &mut builder,
            &mut acc,
            format!("layer_{l:02}_q_a_layernorm"),
            vec![qa as u64],
            &q_a_ln,
        )?;
        let kv_a_ln = src.read_tensor_shaped(
            &format!("model.layers.{l}.self_attn.kv_a_layernorm.weight"),
            &[kva],
        )?;
        add_host_fp32(
            &mut builder,
            &mut acc,
            format!("layer_{l:02}_kv_a_layernorm"),
            vec![kva as u64],
            &kv_a_ln,
        )?;

        let q_b_name = format!("layer_{l:02}_q_b_proj");
        compile_static_proj(
            &mut builder,
            &mut acc,
            &q_b_name,
            "q_b_proj",
            &q_b_name,
            qb_dim,
            qa,
            opts.effective_bits_for(Some(l), "q_b_proj"),
            None,
            Some(l),
            &|| {
                src.read_tensor_shaped(
                    &format!("model.layers.{l}.self_attn.q_b_proj.weight"),
                    &[qb_dim, qa],
                )
            },
        )?;

        let kv_b_name = format!("layer_{l:02}_kv_b_proj");
        compile_static_proj(
            &mut builder,
            &mut acc,
            &kv_b_name,
            "kv_b_proj",
            &kv_b_name,
            kvb_dim,
            kva,
            opts.effective_bits_for(Some(l), "kv_b_proj"),
            None,
            Some(l),
            &|| {
                src.read_tensor_shaped(
                    &format!("model.layers.{l}.self_attn.kv_b_proj.weight"),
                    &[kvb_dim, kva],
                )
            },
        )?;

        let o_name = format!("layer_{l:02}_o_proj");
        compile_static_proj(
            &mut builder,
            &mut acc,
            &o_name,
            "o_proj",
            &o_name,
            h,
            o_in_dim,
            opts.effective_bits_for(Some(l), "o_proj"),
            None,
            Some(l),
            &|| {
                src.read_tensor_shaped(
                    &format!("model.layers.{l}.self_attn.o_proj.weight"),
                    &[h, o_in_dim],
                )
            },
        )?;

        let post_ln = src.read_tensor_shaped(
            &format!("model.layers.{l}.post_attention_layernorm.weight"),
            &[h],
        )?;
        add_host_fp32(
            &mut builder,
            &mut acc,
            format!("layer_{l:02}_post_attention_layernorm"),
            vec![h as u64],
            &post_ln,
        )?;

        if cfg.is_dense_layer(l) {
            let gu_name = format!("layer_{l:02}_gate_up_proj");
            let gu_out_scales: Option<Vec<f32>> = eff_calib.and_then(|c| {
                if let Some(v) = c.out_scales.get(&gu_name)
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
                &gu_name,
                "gate_up_proj",
                &gu_name,
                2 * inter,
                h,
                opts.effective_bits_for(Some(l), "gate_up_proj"),
                gu_out_scales.as_deref(),
                Some(l),
                &|| {
                    let gw = src.read_tensor_shaped(
                        &format!("model.layers.{l}.mlp.gate_proj.weight"),
                        &[inter, h],
                    )?;
                    let uw = src.read_tensor_shaped(
                        &format!("model.layers.{l}.mlp.up_proj.weight"),
                        &[inter, h],
                    )?;
                    let mut w_gu = Vec::with_capacity(2 * inter * h);
                    w_gu.extend_from_slice(&gw);
                    w_gu.extend_from_slice(&uw);
                    Ok(w_gu)
                },
            )?;
            let dn_name = format!("layer_{l:02}_down_proj");
            compile_static_proj(
                &mut builder,
                &mut acc,
                &dn_name,
                "down_proj",
                &dn_name,
                h,
                inter,
                opts.effective_bits_for(Some(l), "down_proj"),
                None,
                Some(l),
                &|| {
                    src.read_tensor_shaped(
                        &format!("model.layers.{l}.mlp.down_proj.weight"),
                        &[h, inter],
                    )
                },
            )?;
        } else {
            let (router_w, router_bias) = src.read_router_weights(l)?;
            add_host_fp32(
                &mut builder,
                &mut acc,
                format!("layer_{l:02}_moe_router_w"),
                vec![cfg.n_routed_experts as u64, h as u64],
                &router_w,
            )?;
            if let Some(ref bias) = router_bias {
                add_host_fp32(
                    &mut builder,
                    &mut acc,
                    format!("layer_{l:02}_moe_router_bias"),
                    vec![cfg.n_routed_experts as u64],
                    bias,
                )?;
            }

            if si > 0 {
                let sgu_name = format!("layer_{l:02}_shared_gate_up_proj");
                let sgu_out_scales: Option<Vec<f32>> = eff_calib.and_then(|c| {
                    if let Some(v) = c.out_scales.get(&sgu_name)
                        && v.len() == 2 * si
                    {
                        return Some(v.clone());
                    }
                    let go = c
                        .out_scales
                        .get(&format!("layer_{l:02}_shared_gate_proj"))?;
                    let uo = c.out_scales.get(&format!("layer_{l:02}_shared_up_proj"))?;
                    if go.len() == si && uo.len() == si {
                        let mut all = Vec::with_capacity(2 * si);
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
                    &sgu_name,
                    "shared_gate_up_proj",
                    &sgu_name,
                    2 * si,
                    h,
                    opts.effective_bits_for(Some(l), "shared_gate_up_proj"),
                    sgu_out_scales.as_deref(),
                    Some(l),
                    &|| {
                        let (sgw, suw, _) = src.read_shared_expert_weights(l)?;
                        let mut s_gu = Vec::with_capacity(2 * si * h);
                        s_gu.extend_from_slice(&sgw);
                        s_gu.extend_from_slice(&suw);
                        Ok(s_gu)
                    },
                )?;
                let sdn_name = format!("layer_{l:02}_shared_down_proj");
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &sdn_name,
                    "shared_down_proj",
                    &sdn_name,
                    h,
                    si,
                    opts.effective_bits_for(Some(l), "shared_down_proj"),
                    None,
                    Some(l),
                    &|| Ok(src.read_shared_expert_weights(l)?.2),
                )?;
            }

            let default_gu_bits = opts.effective_bits_for(Some(l), "moe_gate_up_proj");
            let default_dn_bits = opts.effective_bits_for(Some(l), "moe_down_proj");
            let (gu_bits_vec, dn_bits_vec) = match eff_expert_bits.and_then(|m| m.get(&l)) {
                Some((gb, db)) => (gb.clone(), db.clone()),
                None => (
                    vec![default_gu_bits; cfg.n_routed_experts],
                    vec![default_dn_bits; cfg.n_routed_experts],
                ),
            };

            let (up_bank, up_unrouted) = compile_moe_expert_bank(
                &mut builder,
                &mut acc,
                l,
                "gate_up",
                "moe_gate_up_proj",
                h,
                2 * mi,
                &gu_bits_vec,
                opts,
                eff_calib,
                ready_codes.bank_dir(l, "gate_up"),
                moe_core_mode,
                |eid| {
                    let (gw, uw, _) = src.read_expert_weights(l, eid)?;
                    let mut gu = Vec::with_capacity(2 * mi * h);
                    gu.extend_from_slice(&gw);
                    gu.extend_from_slice(&uw);
                    Ok(gu)
                },
            )?;
            let (down_bank, dn_unrouted) = compile_moe_expert_bank(
                &mut builder,
                &mut acc,
                l,
                "down",
                "moe_down_proj",
                mi,
                h,
                &dn_bits_vec,
                opts,
                eff_calib,
                ready_codes.bank_dir(l, "down"),
                moe_core_mode,
                |eid| src.read_expert_weights(l, eid).map(|(_, _, dw)| dw),
            )?;

            let moe_meta = MoeLayerMeta {
                version: 1,
                num_experts: cfg.n_routed_experts,
                top_k: cfg.num_experts_per_tok,
                moe_intermediate_size: mi,
                shared_intermediate_size: si,
                routed_scaling_factor: cfg.routed_scaling_factor,
                norm_topk_prob: cfg.norm_topk_prob,
                scoring: "sigmoid_with_bias_top_k".to_string(),
                activation: serde_json::json!({ "kind": "swiglu" }),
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
        }
    }

    // 3. Final norm + lm_head.
    let final_norm = src.read_tensor_shaped("model.norm.weight", &[h])?;
    add_host_fp32(
        &mut builder,
        &mut acc,
        "final_norm".to_string(),
        vec![h as u64],
        &final_norm,
    )?;

    let lm_eff_bits = opts.effective_bits_for(None, "lm_head");
    compile_static_proj(
        &mut builder,
        &mut acc,
        "lm_head",
        "lm_head",
        "lm_head",
        cfg.vocab_size,
        h,
        lm_eff_bits,
        None,
        None,
        &|| {
            if cfg.tie_word_embeddings {
                src.read_tensor_shaped("model.embed_tokens.weight", &[cfg.vocab_size, h])
            } else {
                src.read_tensor_shaped("lm_head.weight", &[cfg.vocab_size, h])
            }
        },
    )?;

    // 4. Metadata files.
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
    if let Some(generation) = src.read_optional_file("generation_config.json")? {
        builder
            .add_config("generation_config.json", &generation)
            .map_err(|e| EmitError::Other(e.to_string()))?;
    }
    if let Some(template) = src.read_optional_file("chat_template.jinja")? {
        let template = String::from_utf8(template)
            .map_err(|e| EmitError::Other(format!("chat_template.jinja: {e}")))?;
        builder
            .add_chat_template("chat_template.jinja", &template)
            .map_err(|e| EmitError::Other(e.to_string()))?;
    }

    let mut arch = XyloArch::new(ArchFamily::Glm4MoELite);
    arch.model_name = Some(cfg.model_name.clone());
    arch.hidden_size = Some(h as u32);
    arch.intermediate_size = Some(inter as u32);
    arch.vocab_size = Some(cfg.vocab_size as u32);
    arch.num_hidden_layers = Some(n_layers as u32);
    arch.num_attention_heads = Some(cfg.num_attention_heads as u32);
    arch.num_key_value_heads = Some(cfg.num_key_value_heads as u32);
    arch.head_dim = Some(cfg.qk_head_dim() as u32);
    arch.max_position_embeddings = Some(cfg.max_position_embeddings as u32);
    arch.rope_theta = Some(cfg.rope_theta);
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
            default_act_bits: 8,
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
    let elements = shape.iter().product::<usize>();
    let elem_bytes = match entry.dtype.unwrap_or(HostTensorDtype::Fp32) {
        HostTensorDtype::Fp32 => 4,
        HostTensorDtype::Bf16 | HostTensorDtype::Fp16 => 2,
        _ => {
            return Err(EmitError::Other(format!(
                "{name}: expected a floating-point host tensor"
            )));
        }
    };
    check_shape(name, &[entry.raw_len as usize], &[elements * elem_bytes])?;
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
    let err = || EmitError::Other(format!("{name}: expected a single-row linear projection"));
    let plan = load_sim_plan(&n40).map_err(|e| EmitError::Other(format!("{name}: {e}")))?;
    let [op] = plan.ops.as_slice() else {
        return Err(err());
    };
    let SimOpKind::Linear { ic, oc, bits, .. } = op.kind else {
        return Err(err());
    };
    let [bundle] = n40.bundles.as_slice() else {
        return Err(err());
    };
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

/// Evaluate a compiled `Glm4MoELite` `.n40pack` against its exact FP32 reference across one or
/// more causal token chunks.
pub fn eval_glm4_moe_lite_n40pack_chunks<S: Glm4MoELiteWeightSource>(
    src: &S,
    pack_bytes: &[u8],
    chunks: &[&[usize]],
) -> Result<LlmEvalReport> {
    let reader = N40PackReader::parse(pack_bytes).map_err(|e| EmitError::Other(e.to_string()))?;
    N40PackValidator::verify_all(&reader).map_err(|e| EmitError::Other(e.to_string()))?;
    let cfg = src.config();
    cfg.validate()?;
    let arch = reader
        .manifest
        .xylo_ext
        .xylo_arch
        .as_ref()
        .ok_or_else(|| EmitError::Other("n40pack missing xylo_arch".into()))?;
    let n_layers = arch.num_hidden_layers.unwrap_or(0) as usize;
    if arch.family != ArchFamily::Glm4MoELite || n_layers == 0 || n_layers > cfg.num_hidden_layers {
        return Err(EmitError::Other(
            "pack model or layer count does not match the GLM-4 MoE Lite checkpoint".into(),
        ));
    }
    let config_bytes = read_pack_entry(&reader, "config.json", EntryKind::Config)?;
    let config_json = std::str::from_utf8(&config_bytes)
        .map_err(|e| EmitError::Other(format!("pack config.json: {e}")))?;
    let packed_cfg = Glm4MoELiteConfig::from_hf_config_str(config_json, &cfg.model_name)?;
    let dimensions = |c: &Glm4MoELiteConfig| {
        [
            c.hidden_size,
            c.intermediate_size,
            c.moe_intermediate_size,
            c.first_k_dense_replace,
            c.n_routed_experts,
            c.n_shared_experts,
            c.num_experts_per_tok,
            c.n_group,
            c.topk_group,
            c.num_attention_heads,
            c.num_key_value_heads,
            c.q_lora_rank,
            c.kv_lora_rank,
            c.qk_nope_head_dim,
            c.qk_rope_head_dim,
            c.v_head_dim,
            c.vocab_size,
        ]
    };
    if dimensions(&packed_cfg) != dimensions(cfg)
        || packed_cfg.num_hidden_layers < n_layers
        || packed_cfg.routed_scaling_factor != cfg.routed_scaling_factor
        || packed_cfg.norm_topk_prob != cfg.norm_topk_prob
        || packed_cfg.rope_theta != cfg.rope_theta
        || packed_cfg.partial_rotary_factor != cfg.partial_rotary_factor
        || packed_cfg.rope_interleave != cfg.rope_interleave
        || packed_cfg.rms_norm_eps != cfg.rms_norm_eps
    {
        return Err(EmitError::Other(
            "pack config.json does not match the GLM-4 MoE Lite checkpoint".into(),
        ));
    }

    for entry in &reader.manifest.entries {
        if let Some(rest) = entry.name.strip_prefix("layer_")
            && let Some((idx_str, _)) = rest.split_once('_')
            && let Ok(idx) = idx_str.parse::<usize>()
            && idx >= n_layers
        {
            return Err(EmitError::Other(format!(
                "unexpected pack entry '{}' beyond num_hidden_layers={n_layers}",
                entry.name
            )));
        }
    }

    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let mi = cfg.moe_intermediate_size;
    let si = cfg.shared_intermediate_size();
    let qa = cfg.q_lora_rank;
    let kva = cfg.kv_lora_rank;
    let kva_full = cfg.kv_a_dim();
    let qkv_a_dim = cfg.qkv_a_dim();
    let qb_dim = cfg.q_b_dim();
    let kvb_dim = cfg.kv_b_dim();
    let o_in_dim = cfg.o_in_dim();
    let n_heads = cfg.num_attention_heads;
    let qk_nope = cfg.qk_nope_head_dim;
    let qk_rope = cfg.qk_rope_head_dim;
    let qk_hd = cfg.qk_head_dim();
    let v_hd = cfg.v_head_dim;
    let kv_head_stride = qk_nope + v_hd;
    let attn_scale = cfg.attn_scale();
    let eps = cfg.rms_norm_eps;

    let has_entry = |name: &str| reader.manifest.find_entry(name).is_some();
    let hadamard_blk = load_pack_hadamard_max_block(&reader)?;
    if has_entry("hadamard_max_block") {
        let value = pack_floats(&reader, "hadamard_max_block", &[1])?[0];
        if value.fract() != 0.0 {
            return Err(EmitError::Other(
                "hadamard_max_block must be an integer".into(),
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
    let total_tok: usize = chunk_lens.iter().sum();

    // Pass 1: exact FP32 reference logits (retained for all tokens).
    let (fp32_logits_all, _) = forward_fp32(src, chunks, Some(n_layers), false, 0, true)?;

    // Pass 2: Packed .n40pack PCIe NPU card hardware-sim forward pass.
    let embed_shape = [cfg.vocab_size, h];
    let emb_meta = pack_host_tensor(&reader, "embed_tokens", &embed_shape)?;
    let token_ids = || chunks.iter().flat_map(|c| c.iter().copied());
    let mut h_sim: Vec<Vec<f32>> = if emb_meta.dtype == Some(HostTensorDtype::Q8) {
        let emb_raw = read_pack_entry(&reader, "embed_tokens", EntryKind::HostTensor)?;
        check_shape("embed_tokens", &[emb_raw.len()], &[cfg.vocab_size * h])?;
        let scales = pack_floats(&reader, "embed_tokens_scales", &[cfg.vocab_size])?;
        token_ids()
            .map(|tid| {
                emb_raw[tid * h..(tid + 1) * h]
                    .iter()
                    .map(|&b| f32::from(b as i8) * scales[tid])
                    .collect()
            })
            .collect()
    } else {
        let embed = pack_floats(&reader, "embed_tokens", &embed_shape)?;
        embed_token_rows(&embed, cfg.vocab_size, h, token_ids())?
    };

    let shard_indices = |base: &str| {
        let prefix = format!("{base}_s");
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
    let has_proj =
        |base: &str| has_entry(&format!("{base}.n40")) || !shard_indices(base).is_empty();
    let run_proj = |base: &str, k, n, xs: &[Vec<f32>]| -> Result<Vec<Vec<f32>>> {
        let mut names = Vec::new();
        let single = format!("{base}.n40");
        let ids = shard_indices(base);
        if has_entry(&single) && ids.is_empty() {
            names.push(single);
        } else if !has_entry(&single)
            && !ids.is_empty()
            && ids.len() <= 64
            && ids.iter().copied().eq(0..ids.len())
        {
            names.extend(ids.into_iter().map(|i| format!("{base}_s{i}.n40")));
        } else {
            return Err(EmitError::Other(format!(
                "{base}: missing or inconsistent projection entries"
            )));
        }
        let mut shards = Vec::new();
        let mut outputs = 0;
        for name in names {
            let (n40, oc, _) = read_projection(&reader, &name, k)?;
            outputs += oc;
            let cached = CachedNpu40Linear::from_n40(&n40)
                .map_err(|e| EmitError::Other(format!("{name}: {e}")))?;
            shards.push(SimShard::Fast(cached));
        }
        check_shape(base, &[outputs], &[n])?;
        run_shards_batch(&shards, xs)
    };

    for l in 0..n_layers {
        let run =
            |role: &str, k, n, xs: &[Vec<f32>]| run_proj(&format!("layer_{l:02}_{role}"), k, n, xs);
        let has = |role: &str| has_proj(&format!("layer_{l:02}_{role}"));

        let in_ln = pack_floats(&reader, &format!("layer_{l:02}_input_layernorm"), &[h])?;
        let mut xns: Vec<Vec<f32>> = h_sim
            .iter()
            .map(|hv| rms_norm_f32(hv, &in_ln, eps))
            .collect();
        if hadamard_blk > 1 {
            for x in &mut xns {
                fwht_blocks_inplace(x, hadamard_blk);
            }
        }

        let qkv_as = run("qkv_a_proj", h, qkv_a_dim, &xns)?;
        let q_a_ln = pack_floats(&reader, &format!("layer_{l:02}_q_a_layernorm"), &[qa])?;
        let kv_a_ln = pack_floats(&reader, &format!("layer_{l:02}_kv_a_layernorm"), &[kva])?;

        let mut q_a_normed = Vec::with_capacity(total_tok);
        let mut kv_nope_normed = Vec::with_capacity(total_tok);
        let mut k_rots_raw = Vec::with_capacity(total_tok);
        for row in &qkv_as {
            let mut qn = rms_norm_f32(&row[..qa], &q_a_ln, MLA_LATENT_NORM_EPS);
            let mut kvn = rms_norm_f32(&row[qa..qa + kva], &kv_a_ln, MLA_LATENT_NORM_EPS);
            if hadamard_blk > 1 {
                fwht_blocks_inplace(&mut qn, hadamard_blk);
                fwht_blocks_inplace(&mut kvn, hadamard_blk);
            }
            q_a_normed.push(qn);
            kv_nope_normed.push(kvn);
            k_rots_raw.push(row[qa + kva..qa + kva_full].to_vec());
        }

        let q_bs = run("q_b_proj", qa, qb_dim, &q_a_normed)?;
        let kv_bs = run("kv_b_proj", kva, kvb_dim, &kv_nope_normed)?;

        let mut attns = Vec::with_capacity(total_tok);
        let mut cursor = 0usize;
        for &clen in &chunk_lens {
            let mut k_nope_cache: Vec<Vec<f32>> = Vec::with_capacity(clen);
            let mut k_rot_cache: Vec<Vec<f32>> = Vec::with_capacity(clen);
            let mut v_cache: Vec<Vec<f32>> = Vec::with_capacity(clen);
            for pos in 0..clen {
                let idx = cursor + pos;
                let (cos, sin) =
                    mla_rope_cos_sin(qk_rope, cfg.partial_rotary_factor, pos, cfg.rope_theta);
                let mut q_h = q_bs[idx].clone();
                for head in q_h.chunks_exact_mut(qk_hd) {
                    apply_mla_rope_slice(&mut head[qk_nope..], &cos, &sin, cfg.rope_interleave);
                }
                let mut k_rot = k_rots_raw[idx].clone();
                apply_mla_rope_slice(&mut k_rot, &cos, &sin, cfg.rope_interleave);

                let kv_row = &kv_bs[idx];
                let mut k_nope = Vec::with_capacity(n_heads * qk_nope);
                let mut v_row = Vec::with_capacity(n_heads * v_hd);
                for head in kv_row.chunks_exact(kv_head_stride) {
                    k_nope.extend_from_slice(&head[..qk_nope]);
                    v_row.extend_from_slice(&head[qk_nope..]);
                }
                k_nope_cache.push(k_nope);
                k_rot_cache.push(k_rot);
                v_cache.push(v_row);

                let mut attn = causal_mla_step_f32(
                    &q_h,
                    &k_nope_cache,
                    &k_rot_cache,
                    &v_cache,
                    n_heads,
                    qk_nope,
                    qk_rope,
                    v_hd,
                    attn_scale,
                );
                if hadamard_blk > 1 {
                    fwht_blocks_inplace(&mut attn, hadamard_blk);
                }
                attns.push(attn);
            }
            cursor += clen;
        }

        let os = run("o_proj", o_in_dim, h, &attns)?;
        for (hv, ov) in h_sim.iter_mut().zip(os.iter()) {
            for (a, &b) in hv.iter_mut().zip(ov.iter()) {
                *a += b;
            }
        }

        let post_ln = pack_floats(
            &reader,
            &format!("layer_{l:02}_post_attention_layernorm"),
            &[h],
        )?;
        let xn2_raw: Vec<Vec<f32>> = h_sim
            .iter()
            .map(|hv| rms_norm_f32(hv, &post_ln, eps))
            .collect();
        let mut xn2_rot = xn2_raw.clone();
        if hadamard_blk > 1 {
            for x in &mut xn2_rot {
                fwht_blocks_inplace(x, hadamard_blk);
            }
        }

        let meta_name = format!("layer_{l:02}_moe_meta.json");
        if cfg.is_dense_layer(l) {
            if has_entry(&meta_name) {
                return Err(EmitError::Other(format!(
                    "layer {l}: unexpected MoE metadata '{meta_name}' on dense layer"
                )));
            }
            let gus = run("gate_up_proj", h, 2 * inter, &xn2_rot)?;
            let mut sws: Vec<Vec<f32>> = gus
                .iter()
                .map(|gu| swiglu_vec(&gu[..inter], &gu[inter..2 * inter]))
                .collect();
            if hadamard_blk > 1 {
                for sw in &mut sws {
                    fwht_blocks_inplace(sw, hadamard_blk);
                }
            }
            let ds = run("down_proj", inter, h, &sws)?;
            for (hv, dv) in h_sim.iter_mut().zip(ds.iter()) {
                for (a, &b) in hv.iter_mut().zip(dv.iter()) {
                    *a += b;
                }
            }
        } else {
            if has("gate_up_proj") || has("down_proj") {
                return Err(EmitError::Other(format!(
                    "layer {l}: unexpected dense MLP entries on MoE layer"
                )));
            }
            let meta_raw = read_pack_entry(&reader, &meta_name, EntryKind::Config)?;
            let meta: MoeLayerMeta = serde_json::from_slice(&meta_raw)
                .map_err(|e| EmitError::Other(format!("parsing {meta_name}: {e}")))?;
            check_shape(
                &meta_name,
                &[
                    meta.num_experts,
                    meta.top_k,
                    meta.moe_intermediate_size,
                    meta.shared_intermediate_size,
                ],
                &[cfg.n_routed_experts, cfg.num_experts_per_tok, mi, si],
            )?;
            if meta.version != 1
                || meta.scoring != "sigmoid_with_bias_top_k"
                || meta.activation != serde_json::json!({"kind": "swiglu"})
                || meta.routed_scaling_factor != cfg.routed_scaling_factor
                || meta.norm_topk_prob != cfg.norm_topk_prob
            {
                return Err(EmitError::Other(format!(
                    "{meta_name}: unsupported version, scoring or activation, or routing does not match the checkpoint"
                )));
            }
            let router_w = pack_floats(
                &reader,
                &format!("layer_{l:02}_moe_router_w"),
                &[meta.num_experts, h],
            )?;
            let bias_name = format!("layer_{l:02}_moe_router_bias");
            let router_bias = has_entry(&bias_name)
                .then(|| pack_floats(&reader, &bias_name, &[meta.num_experts]))
                .transpose()?;
            let mut ffn_outs = vec![vec![0.0f32; h]; total_tok];

            if meta.shared_intermediate_size > 0 {
                let sgu = run("shared_gate_up_proj", h, 2 * si, &xn2_rot)?;
                let mut ssw: Vec<Vec<f32>> = sgu
                    .iter()
                    .map(|row| swiglu_vec(&row[..si], &row[si..2 * si]))
                    .collect();
                if hadamard_blk > 1 {
                    for sw in &mut ssw {
                        fwht_blocks_inplace(sw, hadamard_blk);
                    }
                }
                let sds = run("shared_down_proj", si, h, &ssw)?;
                for (fo, sd) in ffn_outs.iter_mut().zip(sds.iter()) {
                    for (a, &b) in fo.iter_mut().zip(sd.iter()) {
                        *a += b;
                    }
                }
            } else if has("shared_gate_up_proj") || has("shared_down_proj") {
                return Err(EmitError::Other(format!(
                    "layer {l}: unexpected shared expert entries when n_shared_experts is 0"
                )));
            }

            let up_experts =
                load_expert_bank(&reader, &meta.up_bank, [h, 2 * mi], meta.num_experts)?;
            let dn_experts = load_expert_bank(&reader, &meta.down_bank, [mi, h], meta.num_experts)?;

            for ((xn_raw, xn_rot), out_row) in
                xn2_raw.iter().zip(xn2_rot.iter()).zip(ffn_outs.iter_mut())
            {
                let routed = route_glm4_token_f32(
                    xn_raw,
                    &router_w,
                    router_bias.as_deref(),
                    meta.num_experts,
                    meta.top_k,
                    cfg.n_group,
                    cfg.topk_group,
                    meta.norm_topk_prob,
                    meta.routed_scaling_factor,
                );
                for (eid, wt) in routed {
                    let gu = up_experts[eid]
                        .run_batch_dynamic(std::slice::from_ref(xn_rot))
                        .remove(0);
                    let mut sw = swiglu_vec(&gu[..mi], &gu[mi..2 * mi]);
                    if hadamard_blk > 1 {
                        fwht_blocks_inplace(&mut sw, hadamard_blk);
                    }
                    let d = dn_experts[eid]
                        .run_batch_dynamic(std::slice::from_ref(&sw))
                        .remove(0);
                    for (a, &b) in out_row.iter_mut().zip(d.iter()) {
                        *a += b * wt;
                    }
                }
            }
            for (hv, fo) in h_sim.iter_mut().zip(ffn_outs.iter()) {
                for (a, &b) in hv.iter_mut().zip(fo.iter()) {
                    *a += b;
                }
            }
        }
    }

    let final_norm = pack_floats(&reader, "final_norm", &[h])?;
    let mut sim_xns: Vec<Vec<f32>> = h_sim
        .iter()
        .map(|hv| rms_norm_f32(hv, &final_norm, eps))
        .collect();
    if hadamard_blk > 1 {
        for x in &mut sim_xns {
            fwht_blocks_inplace(x, hadamard_blk);
        }
    }
    let sim_logits_all = run_proj("lm_head", h, cfg.vocab_size, &sim_xns)?;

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::parse_bits_map;
    use n40c_container::BlobKind;
    use n40c_ext::{
        CompressionKind, FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1, FEATURE_W6_PLANES_V1,
    };
    use n40c_quant::quantize_per_channel_mse;
    use n40c_target::Npu40GemmIsaKnobs;
    use serde_json::json;
    use std::io::{BufWriter, Write};
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    struct TempPath(PathBuf);

    impl TempPath {
        fn new(tag: &str, ext: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let name = format!("n40c_glm4_{tag}_{}_{n}{ext}", std::process::id());
            Self(std::env::temp_dir().join(name))
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempPath {
        fn drop(&mut self) {
            if self.0.is_dir() {
                let _ = std::fs::remove_dir_all(&self.0);
            } else {
                let _ = std::fs::remove_file(&self.0);
            }
        }
    }

    fn write_safetensors(
        path: &Path,
        tensors: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
        extra_raw: &[(&str, &str, &[usize], &[u8])],
    ) {
        let mut header = BTreeMap::new();
        let mut payload = Vec::new();
        for (name, (shape, data)) in tensors {
            let start = payload.len();
            payload.extend_from_slice(&f32_slice_to_le_bytes(data));
            header.insert(
                name.clone(),
                json!({"shape": shape, "dtype": "F32", "data_offsets": [start, payload.len()]}),
            );
        }
        for &(name, dtype, shape, bytes) in extra_raw {
            let start = payload.len();
            payload.extend_from_slice(bytes);
            header.insert(
                name.to_string(),
                json!({"shape": shape, "dtype": dtype, "data_offsets": [start, payload.len()]}),
            );
        }
        let mut header_bytes = serde_json::to_vec(&header).unwrap();
        header_bytes.resize(header_bytes.len().next_multiple_of(8), b' ');
        let mut file = BufWriter::new(File::create(path).unwrap());
        file.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header_bytes).unwrap();
        file.write_all(&payload).unwrap();
        file.flush().unwrap();
    }

    #[test]
    fn parses_real_glm4_7_flash_config_fields() {
        let raw = r#"{
            "architectures": ["Glm4MoeLiteForCausalLM"],
            "attention_bias": false,
            "attention_dropout": 0.0,
            "pad_token_id": 154820,
            "eos_token_id": [154820, 154827, 154829],
            "hidden_act": "silu",
            "hidden_size": 2048,
            "intermediate_size": 10240,
            "max_position_embeddings": 202752,
            "model_type": "glm4_moe_lite",
            "moe_intermediate_size": 1536,
            "topk_method": "noaux_tc",
            "norm_topk_prob": true,
            "num_attention_heads": 20,
            "n_group": 1,
            "topk_group": 1,
            "n_routed_experts": 64,
            "n_shared_experts": 1,
            "routed_scaling_factor": 1.8,
            "num_experts_per_tok": 4,
            "first_k_dense_replace": 1,
            "num_hidden_layers": 47,
            "num_key_value_heads": 20,
            "num_nextn_predict_layers": 1,
            "partial_rotary_factor": 1.0,
            "rms_norm_eps": 1e-05,
            "rope_scaling": null,
            "rope_theta": 1000000,
            "tie_word_embeddings": false,
            "dtype": "bfloat16",
            "transformers_version": "5.0.0rc0",
            "q_lora_rank": 768,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "vocab_size": 154880
        }"#;
        let cfg = Glm4MoELiteConfig::from_hf_config_str(raw, "GLM-4.7-Flash").unwrap();
        assert_eq!(cfg.model_name, "GLM-4.7-Flash");
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.intermediate_size, 10_240);
        assert_eq!(cfg.moe_intermediate_size, 1536);
        assert_eq!(cfg.num_hidden_layers, 47);
        assert_eq!(cfg.first_k_dense_replace, 1);
        assert_eq!(cfg.n_routed_experts, 64);
        assert_eq!(cfg.n_shared_experts, 1);
        assert_eq!(cfg.num_experts_per_tok, 4);
        assert!((cfg.routed_scaling_factor - 1.8f32).abs() < 1e-6);
        assert!(cfg.norm_topk_prob);
        assert!(cfg.rope_interleave);
        assert!(!cfg.tie_word_embeddings);
        assert!(cfg.is_dense_layer(0));
        assert!(!cfg.is_dense_layer(1));
        assert_eq!(cfg.qkv_a_dim(), 1344);
        assert_eq!(cfg.q_b_dim(), 5120);
        assert_eq!(cfg.kv_b_dim(), 8960);
        assert_eq!(cfg.o_in_dim(), 5120);
        assert_eq!(cfg.shared_intermediate_size(), 1536);
        assert_eq!(cfg.vocab_size, 154_880);
        assert_eq!(cfg.eos_token_ids, [154_820, 154_827, 154_829]);
        assert!((cfg.attn_scale() - 0.0625f64).abs() < 1e-12);
        assert!(is_mtp_layer_key("model.layers.47.eh_proj.weight", 47));
        assert!(!is_mtp_layer_key(
            "model.layers.46.input_layernorm.weight",
            47
        ));

        let tmp = TempPath::new("cfg", ".json");
        std::fs::write(tmp.path(), raw).unwrap();
        assert!(is_glm4_moe_lite_config_json(tmp.path()));
    }

    #[test]
    fn config_reads_nested_rope_and_refuses_unsupported_or_overflowing_fields() {
        let mut config = serde_json::to_value(Glm4MoELiteConfig::synthetic_tiny()).unwrap();
        config.as_object_mut().unwrap().remove("rope_theta");
        config["rope_parameters"] = json!({
            "rope_type": "default",
            "rope_theta": 12_345.0,
            "partial_rotary_factor": 0.5
        });
        let cfg = Glm4MoELiteConfig::from_hf_config_str(&config.to_string(), "glm4").unwrap();
        assert_eq!(cfg.rope_theta, 12_345.0);
        assert_eq!(cfg.partial_rotary_factor, 0.5);

        let check_err = |mutated: Value, expected: &str| {
            let err =
                Glm4MoELiteConfig::from_hf_config_str(&mutated.to_string(), "glm4").unwrap_err();
            assert!(
                err.to_string().contains(expected),
                "expected '{expected}' in '{err}'"
            );
        };

        let mut c = config.clone();
        c["rope_scaling"] = json!({"factor": 2.0});
        check_err(c, "rope_scaling");

        let mut c = config.clone();
        c["rope_parameters"]["rope_type"] = json!("yarn");
        check_err(c, "rope_type");

        let mut c = config.clone();
        c["rope_parameters"] = json!("invalid");
        check_err(c, "rope_parameters");

        let mut c = config.clone();
        c["attention_bias"] = json!(true);
        check_err(c, "attention_bias");

        let mut c = config.clone();
        c["mlp_bias"] = json!(true);
        check_err(c, "mlp_bias");

        let mut c = config.clone();
        c["hidden_act"] = json!("gelu");
        check_err(c, "hidden_act");

        let mut c = config.clone();
        c["scoring_func"] = json!("softmax");
        check_err(c, "scoring_func");

        let mut c = config.clone();
        c["topk_method"] = json!("greedy");
        check_err(c, "topk_method");

        let mut c = config.clone();
        c["moe_layer_freq"] = json!(2);
        check_err(c, "moe_layer_freq");

        let mut c = config.clone();
        c["first_k_dense_replace"] = json!("one");
        check_err(c, "first_k_dense_replace");

        let mut c = config.clone();
        c["first_k_dense_replace"] = json!(5);
        check_err(c, "first_k_dense_replace");

        let mut c = config.clone();
        c["num_experts_per_tok"] = json!(99);
        check_err(c, "num_experts_per_tok");

        let mut c = config.clone();
        c["n_group"] = json!(4);
        c["topk_group"] = json!(2);
        check_err(c, "n_group");

        let mut c = config.clone();
        c["qk_rope_head_dim"] = json!(63);
        check_err(c, "qk_rope_head_dim");

        let mut c = config.clone();
        c["routed_scaling_factor"] = json!(0.0);
        check_err(c, "routed_scaling_factor");

        let mut c = config.clone();
        c["rope_parameters"]["partial_rotary_factor"] = json!(1.5);
        check_err(c, "partial_rotary_factor");

        let mut c = config.clone();
        c.as_object_mut().unwrap().remove("rope_parameters");
        c["partial_rotary_factor"] = json!(1.5);
        check_err(c, "partial_rotary_factor");

        let mut c = config.clone();
        c["vocab_size"] = json!(u64::MAX);
        check_err(c, "overflow");

        let mut c = config;
        c["num_attention_heads"] = json!(1_000_000_000u64);
        c["v_head_dim"] = json!(1_000_000_000u64);
        check_err(c, "overflow");
    }

    #[test]
    fn refuses_wrong_or_superfluous_tensors_and_unsupported_options() {
        let base_model =
            SyntheticGlm4MoELiteModel::generate(Glm4MoELiteConfig::synthetic_tiny(), 23);

        // Wrong tensor shape.
        let mut wrong_shape =
            SyntheticGlm4MoELiteModel::generate(Glm4MoELiteConfig::synthetic_tiny(), 23);
        let name = "model.layers.0.self_attn.q_a_layernorm.weight";
        wrong_shape
            .tensors
            .insert(name.into(), (vec![1, 384], vec![1.0; 384]));
        let err = validate_glm4_moe_lite_plan(&wrong_shape, &CompileLlmOptions::default(), None)
            .err()
            .unwrap();
        assert!(err.to_string().contains(name), "{err}");

        // Missing tensor.
        let mut missing =
            SyntheticGlm4MoELiteModel::generate(Glm4MoELiteConfig::synthetic_tiny(), 23);
        let miss_name = "model.layers.0.self_attn.kv_a_layernorm.weight";
        missing.tensors.remove(miss_name);
        let err = validate_glm4_moe_lite_plan(&missing, &CompileLlmOptions::default(), None)
            .err()
            .unwrap();
        assert!(err.to_string().contains(miss_name), "{err}");

        // Superfluous attention bias.
        let mut attn_bias =
            SyntheticGlm4MoELiteModel::generate(Glm4MoELiteConfig::synthetic_tiny(), 23);
        let ab_name = "model.layers.0.self_attn.q_a_proj.bias";
        attn_bias
            .tensors
            .insert(ab_name.into(), (vec![384], vec![0.0; 384]));
        let err = validate_glm4_moe_lite_plan(&attn_bias, &CompileLlmOptions::default(), None)
            .err()
            .unwrap();
        assert!(err.to_string().contains(ab_name), "{err}");

        // Superfluous MoE tensor on dense layer 0.
        let mut dense_moe =
            SyntheticGlm4MoELiteModel::generate(Glm4MoELiteConfig::synthetic_tiny(), 23);
        let dm_name = "model.layers.0.mlp.gate.weight";
        dense_moe
            .tensors
            .insert(dm_name.into(), (vec![6, 256], vec![0.0; 6 * 256]));
        let err = validate_glm4_moe_lite_plan(&dense_moe, &CompileLlmOptions::default(), None)
            .err()
            .unwrap();
        assert!(err.to_string().contains(dm_name), "{err}");

        // Superfluous dense tensor on MoE layer 1.
        let mut moe_dense =
            SyntheticGlm4MoELiteModel::generate(Glm4MoELiteConfig::synthetic_tiny(), 23);
        let md_name = "model.layers.1.mlp.gate_proj.weight";
        moe_dense
            .tensors
            .insert(md_name.into(), (vec![512, 256], vec![0.0; 512 * 256]));
        let err = validate_glm4_moe_lite_plan(&moe_dense, &CompileLlmOptions::default(), None)
            .err()
            .unwrap();
        assert!(err.to_string().contains(md_name), "{err}");

        // Duplicate router bias keys.
        let mut dup_bias =
            SyntheticGlm4MoELiteModel::generate(Glm4MoELiteConfig::synthetic_tiny(), 23);
        dup_bias.tensors.insert(
            "model.layers.1.mlp.gate.bias".into(),
            (vec![6], vec![0.0; 6]),
        );
        let err = validate_glm4_moe_lite_plan(&dup_bias, &CompileLlmOptions::default(), None)
            .err()
            .unwrap();
        assert!(err.to_string().contains("mlp.gate.bias"), "{err}");

        // Superfluous shared expert when n_shared_experts == 0.
        let mut no_shared_cfg = Glm4MoELiteConfig::synthetic_tiny();
        no_shared_cfg.n_shared_experts = 0;
        let mut extra_shared = SyntheticGlm4MoELiteModel::generate(no_shared_cfg, 23);
        extra_shared.tensors.insert(
            "model.layers.1.mlp.shared_experts.gate_proj.weight".into(),
            (vec![256, 256], vec![0.0; 256 * 256]),
        );
        let err = validate_glm4_moe_lite_plan(&extra_shared, &CompileLlmOptions::default(), None)
            .err()
            .unwrap();
        assert!(err.to_string().contains("n_shared_experts is 0"), "{err}");

        // Unsupported options.
        let check_opt = |opts: CompileLlmOptions, expected: &str| {
            let err = validate_glm4_moe_lite_plan(&base_model, &opts, None)
                .err()
                .unwrap();
            assert!(
                err.to_string().contains(expected),
                "expected '{expected}' in '{err}'"
            );
        };
        check_opt(
            CompileLlmOptions {
                n40_version: 6,
                ..Default::default()
            },
            "--n40-version",
        );
        check_opt(
            CompileLlmOptions {
                max_layers: Some(0),
                ..Default::default()
            },
            "--max-layers",
        );
        check_opt(
            CompileLlmOptions {
                prefill_batch: 1,
                ..Default::default()
            },
            "--prefill-batch",
        );
        check_opt(
            CompileLlmOptions {
                prefill_batch: 2048,
                ..Default::default()
            },
            "--prefill-batch",
        );
        check_opt(
            CompileLlmOptions {
                prefill_rows: BTreeMap::from([("o_proj".to_string(), 32)]),
                ..Default::default()
            },
            "--prefill-rows",
        );
        check_opt(
            CompileLlmOptions {
                weight_method: WeightQuantMethod::SmoothQuant { alpha: 0.5 },
                ..Default::default()
            },
            "smoothquant",
        );
        check_opt(
            CompileLlmOptions {
                smooth_alpha: Some(0.5),
                ..Default::default()
            },
            "--smooth-alpha",
        );
        check_opt(
            CompileLlmOptions {
                calib_prior_lambda: Some(1.0),
                ..Default::default()
            },
            "--imatrix",
        );
        check_opt(
            CompileLlmOptions {
                core_mode: CoreMode::All,
                ..Default::default()
            },
            "--core-mode",
        );
        check_opt(
            CompileLlmOptions {
                decode_global4: true,
                core_mode: CoreMode::Single,
                ..Default::default()
            },
            "--decode-global4",
        );
        check_opt(
            CompileLlmOptions {
                hadamard_max_block: 3,
                ..Default::default()
            },
            "--hadamard-block",
        );
        check_opt(
            CompileLlmOptions {
                bits: 6,
                ..Default::default()
            },
            "W6 requires 16-bit input activations",
        );
        // Disagreeing fused bits_map members must be refused even when fuse_qkv_mlp is false.
        check_opt(
            CompileLlmOptions {
                fuse_qkv_mlp: false,
                bits_map: parse_bits_map(
                    r#"{"rules": [{"layers": "*", "role": "gate_proj", "bits": 8}]}"#,
                    2,
                )
                .unwrap(),
                ..Default::default()
            },
            "gate_up_proj",
        );

        // expert_bits_map rejects dense layer 0 and out-of-range layers.
        let dense_eb = BTreeMap::from([(0usize, (vec![4; 6], vec![4; 6]))]);
        let err = validate_glm4_moe_lite_plan(
            &base_model,
            &CompileLlmOptions::default(),
            Some(&dense_eb),
        )
        .err()
        .unwrap();
        assert!(err.to_string().contains("expert_bits_map layer 0"), "{err}");

        let oob_eb = BTreeMap::from([(2usize, (vec![4; 6], vec![4; 6]))]);
        let err =
            validate_glm4_moe_lite_plan(&base_model, &CompileLlmOptions::default(), Some(&oob_eb))
                .err()
                .unwrap();
        assert!(err.to_string().contains("expert_bits_map layer 2"), "{err}");
    }

    #[test]
    fn a16_requires_a_projection_in_the_selected_layers() {
        let mut cfg = Glm4MoELiteConfig::synthetic_tiny();
        let mut opts = CompileLlmOptions {
            max_layers: Some(1),
            a16_projs: BTreeSet::from(["moe_down_proj".to_string()]),
            ..Default::default()
        };
        assert!(!cfg.emits_any_a16(&opts));
        opts.max_layers = None;
        assert!(cfg.emits_any_a16(&opts));

        opts.a16_projs.clear();
        opts.o16_projs.insert("shared_gate_up_proj".to_string());
        assert!(cfg.emits_any_a16(&opts));
        cfg.n_shared_experts = 0;
        assert!(!cfg.emits_any_a16(&opts));

        opts.o16_projs = BTreeSet::from(["gate_up_proj".to_string()]);
        assert!(cfg.emits_any_a16(&opts));
        cfg.first_k_dense_replace = 0;
        assert!(!cfg.emits_any_a16(&opts));
    }

    #[test]
    fn lm_head_output_scale_uses_rotated_peak() {
        let mut cfg = Glm4MoELiteConfig::synthetic_tiny();
        cfg.num_hidden_layers = 1;
        let mut model = SyntheticGlm4MoELiteModel::generate(cfg, 23);
        for name in [
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
        ] {
            model.tensors.get_mut(name).unwrap().1.fill(0.0);
        }
        let embed = &mut model
            .tensors
            .get_mut("model.embed_tokens.weight")
            .unwrap()
            .1;
        embed[..256].fill(0.0);
        embed[0] = 2.0;
        model
            .tensors
            .get_mut("model.norm.weight")
            .unwrap()
            .1
            .fill(1.0);
        let head = &mut model.tensors.get_mut("lm_head.weight").unwrap().1;
        head.fill(0.0);
        head[0] = 1.0;

        let calib =
            calibrate_glm4_moe_lite_fp32_chunks_rot(&model, &[&[0]], None, false, 4).unwrap();
        let expected = 2.5 / 127.0;
        assert_eq!(calib.out_scales["lm_head"], [expected]);

        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 6,
            core_mode: CoreMode::Global8,
            n40_version: 8,
            hadamard_max_block: 4,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..Default::default()
        };
        let (pack, _) =
            compile_glm4_moe_lite_to_n40pack_calibrated(&model, &opts, Some(&calib)).unwrap();
        let reader = N40PackReader::parse(&pack).unwrap();
        let head = N40File::parse(&reader.read_entry("lm_head.n40").unwrap()).unwrap();
        assert_eq!(head.bundles[0].inputs[0].logical_shape, [1, 1, 512]);
        let actual = head.bundles[0].outputs[0].scales[0];
        assert!((actual - 2.5 / 32_639.0).abs() < 1e-11, "{actual}");
    }

    #[test]
    fn gptq_refuses_bad_calibration_and_distinguishes_unrouted_experts() {
        let cfg = Glm4MoELiteConfig {
            n_routed_experts: 2,
            num_experts_per_tok: 1,
            ..Glm4MoELiteConfig::synthetic_tiny()
        };
        let mut model = SyntheticGlm4MoELiteModel::generate(cfg, 23);
        model.tensors.insert(
            "model.layers.1.mlp.gate.e_score_correction_bias".into(),
            (vec![2], vec![5.0, -5.0]),
        );
        let tokens = [2usize, 7, 13, 29];
        let mut calib =
            calibrate_glm4_moe_lite_fp32_chunks_rot(&model, &[&tokens], None, true, 0).unwrap();
        let unrouted = "layer_01_moe_e001_gate_up";
        assert!(calib.calib_inputs[unrouted].is_empty());

        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            weight_method: WeightQuantMethod::Gptq {
                damp_percent: 0.01,
                actorder: true,
                block_size: 256,
            },
            core_mode: CoreMode::Global8,
            n40_version: 8,
            allow_uncalibrated_a16: true,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..Default::default()
        };

        // Missing calibration completely.
        let err = compile_glm4_moe_lite_to_n40pack_calibrated(&model, &opts, None).unwrap_err();
        assert!(err.to_string().contains("calibration tokens"), "{err}");

        // Unrouted expert -> Mixed; all unrouted -> Mse.
        let methods = |cal: &LlamaCalibData| {
            let (pack, _) =
                compile_glm4_moe_lite_to_n40pack_calibrated(&model, &opts, Some(cal)).unwrap();
            let reader = N40PackReader::parse(&pack).unwrap();
            reader
                .manifest
                .xylo_ext
                .xylo_quant
                .unwrap()
                .layers
                .into_iter()
                .filter(|layer| layer.name.starts_with("layer_01_moe_"))
                .map(|layer| layer.method)
                .collect::<Vec<_>>()
        };
        assert_eq!(methods(&calib), [QuantMethodTag::Mixed; 2]);

        let mut all_unrouted = calib.clone();
        for proj in ["gate_up", "down"] {
            let key = format!("layer_01_moe_e000_{proj}");
            all_unrouted.calib_inputs.get_mut(&key).unwrap().clear();
            all_unrouted.out_scales.remove(&key);
        }
        assert_eq!(methods(&all_unrouted), [QuantMethodTag::Mse; 2]);

        // Missing expert key (not empty) must fail loudly.
        let mut missing_exp = calib.clone();
        missing_exp.calib_inputs.remove(unrouted);
        let err = compile_glm4_moe_lite_to_n40pack_calibrated(&model, &opts, Some(&missing_exp))
            .unwrap_err();
        assert!(err.to_string().contains(unrouted), "{err}");

        // Wrong channel width row in static projection calibration.
        let mut bad_width = calib.clone();
        bad_width
            .calib_inputs
            .get_mut("layer_00_qkv_a_proj")
            .unwrap()[0]
            .pop();
        let err = compile_glm4_moe_lite_to_n40pack_calibrated(&model, &opts, Some(&bad_width))
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("expected calibration rows with 256 channels"),
            "{err}"
        );

        // Non-finite calibration activation.
        calib.calib_inputs.get_mut("layer_00_qkv_a_proj").unwrap()[0][0] = f32::NAN;
        let err =
            compile_glm4_moe_lite_to_n40pack_calibrated(&model, &opts, Some(&calib)).unwrap_err();
        assert!(
            err.to_string()
                .contains("expected finite calibration activations"),
            "{err}"
        );
    }

    #[test]
    fn host_mla_attention_rope_and_grouped_router_match_fixed_reference() {
        let (cos, sin) = mla_rope_cos_sin(4, 1.0, 1, 10_000.0);
        let mut inter = [1.0f32, 2.0, 3.0, 4.0];
        apply_mla_rope_slice(&mut inter, &cos, &sin, true);
        assert!((inter[0] - (cos[0] - 2.0 * sin[0])).abs() < 1e-6);
        assert!((inter[2] - (2.0 * cos[0] + sin[0])).abs() < 1e-6);

        let mut neox = [1.0f32, 2.0, 3.0, 4.0];
        apply_mla_rope_slice(&mut neox, &cos, &sin, false);
        assert!((neox[0] - (cos[0] - 3.0 * sin[0])).abs() < 1e-6);
        assert!((neox[2] - (3.0 * cos[0] + sin[0])).abs() < 1e-6);

        // Single-head MLA causal step with 2 tokens.
        let q = [1.0f32, 0.0, 1.0, 0.0];
        let k_nope = [vec![1.0, 0.0], vec![0.0, 1.0]];
        let k_rot = [vec![1.0, 0.0], vec![0.0, 1.0]];
        let v = [vec![2.0, 4.0], vec![6.0, 8.0]];
        let attn = causal_mla_step_f32(&q, &k_nope, &k_rot, &v, 1, 2, 2, 2, 0.5);
        let e1 = 1.0f64.p_exp();
        let w0 = (e1 / (e1 + 1.0)) as f32;
        let w1 = (1.0 / (e1 + 1.0)) as f32;
        assert!((attn[0] - (w0 * 2.0 + w1 * 6.0)).abs() < 1e-5);
        assert!((attn[1] - (w0 * 4.0 + w1 * 8.0)).abs() < 1e-5);

        // Grouped sigmoid-with-bias router: 4 experts in 2 groups, topk_group=1, top_k=2.
        // Group 0: [e0=10, e1=-10] -> sigmoid [~1.0, ~0.0] -> sum2 ~1.0.
        // Group 1: [e2=0, e3=0] with bias [0.6, 0.6] -> choices [1.1, 1.1] -> sum2 = 2.2.
        // Group 1 wins topk_group=1 despite e0 having the single highest logit.
        let routed = route_glm4_token_f32(
            &[1.0],
            &[10.0, -10.0, 0.0, 0.0],
            Some(&[0.0, 0.0, 0.6, 0.6]),
            4,
            2,
            2,
            1,
            true,
            1.8,
        );
        assert_eq!([routed[0].0, routed[1].0], [2, 3]);
        assert!((routed[0].1 - 0.9).abs() < 1e-5);
        assert!((routed[1].1 - 0.9).abs() < 1e-5);

        let unnorm = route_glm4_token_f32(
            &[1.0],
            &[10.0, -10.0, 0.0, 0.0],
            Some(&[0.0, 0.0, 0.6, 0.6]),
            4,
            2,
            2,
            1,
            false,
            1.8,
        );
        assert!((unnorm[0].1 - 0.9).abs() < 1e-5);
    }

    #[test]
    fn glm4_moe_lite_synthetic_interface_entries_and_eval_matches_fp32() {
        let cfg = Glm4MoELiteConfig::synthetic_tiny();
        let mut model = SyntheticGlm4MoELiteModel::generate(cfg.clone(), 0x6147_0001);
        model.optional_files.insert(
            "tokenizer.json".to_string(),
            br#"{"model":{"vocab":{}}}"#.to_vec(),
        );
        model.optional_files.insert(
            "generation_config.json".to_string(),
            br#"{"eos_token_id":[1,2]}"#.to_vec(),
        );
        model.optional_files.insert(
            "chat_template.jinja".to_string(),
            b"[gMASK]<sop>{{ prompt }}".to_vec(),
        );

        let tokens = [3usize, 11, 29, 47, 71, 103];
        let calib =
            calibrate_glm4_moe_lite_fp32_chunks_rot(&model, &[&tokens[..]], None, false, 64)
                .unwrap();

        let bits_map = parse_bits_map(
            r#"{"rules": [
                {"layers": "*", "role": "moe_gate_up_proj", "bits": 4},
                {"layers": "*", "role": "moe_down_proj", "bits": 4}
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
            compile_glm4_moe_lite_to_n40pack_calibrated(&model, &opts, Some(&calib)).unwrap();
        assert_eq!(summary.layers_compiled, 2);

        let reader = N40PackReader::parse(&pack).unwrap();
        N40PackValidator::verify_all(&reader).unwrap();
        let arch = reader.manifest.xylo_ext.xylo_arch.as_ref().unwrap();
        assert_eq!(arch.family, ArchFamily::Glm4MoELite);
        assert_eq!(arch.num_hidden_layers, Some(2));
        assert_eq!(arch.num_experts, Some(6));
        assert_eq!(arch.num_experts_per_tok, Some(4));
        assert!(!arch.tie_word_embeddings);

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
            // Layer 0 (MLA + dense MLP)
            "layer_00_input_layernorm",
            "layer_00_qkv_a_proj.n40",
            "layer_00_q_a_layernorm",
            "layer_00_kv_a_layernorm",
            "layer_00_q_b_proj.n40",
            "layer_00_kv_b_proj.n40",
            "layer_00_o_proj.n40",
            "layer_00_post_attention_layernorm",
            "layer_00_gate_up_proj.n40",
            "layer_00_down_proj.n40",
            // Layer 1 (MLA + MoE)
            "layer_01_input_layernorm",
            "layer_01_qkv_a_proj.n40",
            "layer_01_q_a_layernorm",
            "layer_01_kv_a_layernorm",
            "layer_01_q_b_proj.n40",
            "layer_01_kv_b_proj.n40",
            "layer_01_o_proj.n40",
            "layer_01_post_attention_layernorm",
            "layer_01_moe_router_w",
            "layer_01_moe_router_bias",
            "layer_01_shared_gate_up_proj.n40",
            "layer_01_shared_down_proj.n40",
            "layer_01_moe_meta.json",
            // Top-level
            "final_norm",
            "lm_head.n40",
            "tokenizer.json",
            "config.json",
            "generation_config.json",
            "chat_template.jinja",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        let meta_raw = reader.read_entry("layer_01_moe_meta.json").unwrap();
        let meta: MoeLayerMeta = serde_json::from_slice(&meta_raw).unwrap();
        assert_eq!(meta.num_experts, 6);
        assert_eq!(meta.top_k, 4);
        assert_eq!(meta.moe_intermediate_size, 256);
        assert_eq!(meta.shared_intermediate_size, 256);
        assert!((meta.routed_scaling_factor - 1.8f32).abs() < 1e-6);
        assert!(meta.norm_topk_prob);
        assert_eq!(meta.scoring, "sigmoid_with_bias_top_k");
        assert_eq!(meta.activation, json!({ "kind": "swiglu" }));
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
        assert_eq!(got_names, expected_names);
        assert!(!got_names.iter().any(|n| n.starts_with("layer_02_")));

        let check_fp32 = |name: &str, want: &[u64]| {
            let ent = reader
                .manifest
                .find_entry(name)
                .unwrap_or_else(|| panic!("missing {name}"));
            assert_eq!(ent.dtype, Some(HostTensorDtype::Fp32), "{name}");
            assert_eq!(ent.shape, want, "{name}");
        };
        check_fp32("layer_00_input_layernorm", &[256]);
        check_fp32("layer_00_q_a_layernorm", &[384]);
        check_fp32("layer_00_kv_a_layernorm", &[256]);
        check_fp32("layer_00_post_attention_layernorm", &[256]);
        check_fp32("layer_01_moe_router_w", &[6, 256]);
        check_fp32("layer_01_moe_router_bias", &[6]);
        check_fp32("final_norm", &[256]);
        assert_eq!(
            reader
                .manifest
                .find_entry("chat_template.jinja")
                .unwrap()
                .kind,
            EntryKind::ChatTemplate
        );
        assert_eq!(
            reader
                .manifest
                .find_entry("generation_config.json")
                .unwrap()
                .kind,
            EntryKind::Config
        );

        let eval = eval_glm4_moe_lite_n40pack_chunks(&model, &pack, &[&tokens[..]]).unwrap();
        assert!(
            eval.mean_logit_cosine > 0.93,
            "GLM-4 MoE Lite synthetic eval cosine too low: {:.6}",
            eval.mean_logit_cosine
        );
    }

    #[test]
    fn heterogeneous_expert_quant_meta_records_all_groups_and_w6_planes() {
        let cfg = Glm4MoELiteConfig::synthetic_tiny();
        let model = SyntheticGlm4MoELiteModel::generate(cfg, 0x6147_0056);
        let tokens = [3usize, 11, 29, 47];
        let calib =
            calibrate_glm4_moe_lite_fp32_chunks_rot(&model, &[&tokens], None, false, 0).unwrap();

        let expert_bits = BTreeMap::from([(1usize, (vec![4, 2, 6, 4, 2, 6], vec![4; 6]))]);
        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            weight_method: WeightQuantMethod::MinMax,
            core_mode: CoreMode::Global8,
            n40_version: 8,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..Default::default()
        };
        let (pack, _) = compile_glm4_moe_lite_to_n40pack_with_expert_bits(
            &model,
            &opts,
            Some(&calib),
            Some(&expert_bits),
        )
        .unwrap();
        let reader = N40PackReader::parse(&pack).unwrap();
        N40PackValidator::verify_all(&reader).unwrap();
        let xq = reader
            .manifest
            .xylo_ext
            .xylo_quant
            .as_ref()
            .expect("xylo_quant");
        assert_eq!(xq.scheme, QuantScheme::MixedBit);
        let find_q = |name: &str| {
            xq.layers
                .iter()
                .find(|l| l.name == name)
                .unwrap_or_else(|| panic!("missing LayerQuantMeta '{name}'"))
        };
        let expected_w6 = Some(W6PlanesMeta {
            k: 256,
            factor: NPU40_W6_PLANE_FACTOR as u32,
            a16_code_max: NPU40_W6_A16_CODE_MAX as u32,
        });
        assert_eq!(find_q("layer_01_moe_gate_up_g0").weight_bits, 4);
        assert_eq!(find_q("layer_01_moe_gate_up_g0").w6_planes, None);
        assert_eq!(find_q("layer_01_moe_gate_up_g1").weight_bits, 2);
        assert_eq!(find_q("layer_01_moe_gate_up_g1").w6_planes, None);
        assert_eq!(find_q("layer_01_moe_gate_up_g2").weight_bits, 6);
        assert_eq!(find_q("layer_01_moe_gate_up_g2").w6_planes, expected_w6);
        assert_eq!(find_q("layer_01_moe_down_proj").weight_bits, 4);
        assert_eq!(find_q("layer_01_moe_down_proj").w6_planes, None);
    }

    #[test]
    fn glm4_moe_lite_ready_codes_w2_w4_w6_experts_and_strict_mode() {
        let cfg = Glm4MoELiteConfig::synthetic_tiny();
        let model = SyntheticGlm4MoELiteModel::generate(cfg, 0x6147_0246);
        let tokens = [5usize, 17, 31, 59, 89, 113];
        let calib =
            calibrate_glm4_moe_lite_fp32_chunks_rot(&model, &[&tokens[..]], None, false, 64)
                .unwrap();

        let tmp = TempPath::new("codes", "");
        std::fs::create_dir_all(tmp.path().join("static")).unwrap();

        // Write out_scales.bin (Q4OS v1).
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
        std::fs::write(tmp.path().join("out_scales.bin"), os_buf).unwrap();

        // Layer 1 bit_plan.json with per-expert and per-matrix widths of 2, 4, and 6 bits.
        let gu_plan: [u8; 6] = [2, 2, 4, 4, 6, 6];
        let dn_plan: [u8; 6] = [6, 4, 2, 6, 4, 2];
        std::fs::write(
            tmp.path().join("bit_plan.json"),
            json!({
                "1": {"gate_up": gu_plan, "down": dn_plan}
            })
            .to_string(),
        )
        .unwrap();

        let pack_ready_codes = |qdata: &[i8], scales: &[f32], bits: u8, dst: &mut Vec<u8>| {
            match bits {
                2 => {
                    for ch in qdata.as_chunks::<4>().0 {
                        let b = ((ch[0] + 2) as u8)
                            | (((ch[1] + 2) as u8) << 2)
                            | (((ch[2] + 2) as u8) << 4)
                            | (((ch[3] + 2) as u8) << 6);
                        dst.push(b);
                    }
                }
                4 => {
                    for ch in qdata.as_chunks::<2>().0 {
                        let b = ((ch[0] as u8) & 0x0f) | (((ch[1] as u8) & 0x0f) << 4);
                        dst.push(b);
                    }
                }
                _ => dst.extend(qdata.iter().map(|&c| c as u8)),
            }
            dst.extend_from_slice(&f32_slice_to_le_bytes(scales));
        };

        for (tag, plan, oc_b, ic_b) in [
            ("gate_up", &gu_plan[..], 512usize, 256usize),
            ("down", &dn_plan[..], 256usize, 256usize),
        ] {
            let mut blob = Vec::new();
            let mut entries = Vec::new();
            for (e, &bits) in plan.iter().enumerate() {
                let off = blob.len() as u64;
                let (gw, uw, dw) = model.read_expert_weights(1, e).unwrap();
                let mut w = if tag == "gate_up" {
                    let mut gu = Vec::with_capacity(oc_b * ic_b);
                    gu.extend_from_slice(&gw);
                    gu.extend_from_slice(&uw);
                    gu
                } else {
                    dw
                };
                w.chunks_mut(ic_b)
                    .for_each(|row| fwht_blocks_inplace(row, 64));
                let qw = quantize_per_channel_mse(&w, oc_b, ic_b, bits);
                pack_ready_codes(&qw.qdata, &qw.scales, bits, &mut blob);
                entries.push(json!({"offset": off, "bits": bits}));
            }
            std::fs::write(tmp.path().join(format!("layer_01_{tag}.q")), blob).unwrap();
            std::fs::write(
                tmp.path().join(format!("layer_01_{tag}.json")),
                json!({"oc": oc_b, "ic": ic_b, "experts": entries}).to_string(),
            )
            .unwrap();
        }

        // Also provide one ready static matrix (lm_head at W8).
        let (_, mut lm_w) = model.read_tensor_f32("lm_head.weight").unwrap();
        lm_w.chunks_mut(256)
            .for_each(|row| fwht_blocks_inplace(row, 64));
        let lm_qw = quantize_per_channel_mse(&lm_w, 256, 256, 8);
        let mut lm_blob = Vec::new();
        pack_ready_codes(&lm_qw.qdata, &lm_qw.scales, 8, &mut lm_blob);
        std::fs::write(tmp.path().join("static/lm_head.q"), lm_blob).unwrap();
        std::fs::write(
            tmp.path().join("static/lm_head.json"),
            json!({"oc": 256, "ic": 256, "bits": 8}).to_string(),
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
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..Default::default()
        };
        let (pack, _sum) = validate_glm4_moe_lite_plan(&model, &opts, None)
            .unwrap()
            .compile_with_ready_dir_strict(None, Some(tmp.path()), false)
            .unwrap();

        let reader = N40PackReader::parse(&pack).unwrap();
        N40PackValidator::verify_all(&reader).unwrap();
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

        let meta_raw = reader.read_entry("layer_01_moe_meta.json").unwrap();
        let meta: MoeLayerMeta = serde_json::from_slice(&meta_raw).unwrap();
        let up_bits: Vec<u8> = meta.up_bank.groups.iter().map(|g| g.bits).collect();
        let up_ids: Vec<Vec<usize>> = meta
            .up_bank
            .groups
            .iter()
            .map(|g| g.expert_ids.clone())
            .collect();
        assert_eq!(up_bits, [2, 4, 6]);
        assert_eq!(up_ids, [vec![0, 1], vec![2, 3], vec![4, 5]]);
        let dn_bits: Vec<u8> = meta.down_bank.groups.iter().map(|g| g.bits).collect();
        let dn_ids: Vec<Vec<usize>> = meta
            .down_bank
            .groups
            .iter()
            .map(|g| g.expert_ids.clone())
            .collect();
        assert_eq!(dn_bits, [6, 4, 2]);
        assert_eq!(dn_ids, [vec![0, 3], vec![1, 4], vec![2, 5]]);

        let eval = eval_glm4_moe_lite_n40pack_chunks(&model, &pack, &[&tokens[..]]).unwrap();
        assert!(
            eval.mean_logit_cosine > 0.93,
            "GLM-4 MoE Lite W2/W4/W6 ready-codes eval cosine too low: {:.6}",
            eval.mean_logit_cosine
        );

        // strict_codes must reject missing static codes.
        assert!(
            validate_glm4_moe_lite_plan(&model, &opts, None)
                .unwrap()
                .compile_with_ready_dir_strict(None, Some(tmp.path()), true)
                .is_err()
        );
    }

    #[test]
    fn ready_codes_and_gptq_errors_fail_before_reading_layer_zero() {
        struct CountingGlm4Source {
            inner: SyntheticGlm4MoELiteModel,
            reads: AtomicUsize,
        }
        impl Glm4MoELiteWeightSource for CountingGlm4Source {
            fn config(&self) -> &Glm4MoELiteConfig {
                self.inner.config()
            }
            fn tensor_shape(&self, name: &str) -> Option<&[usize]> {
                self.inner.tensor_shape(name)
            }
            fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
                self.reads.fetch_add(1, Ordering::Relaxed);
                self.inner.read_tensor_f32(name)
            }
        }

        let cfg = Glm4MoELiteConfig {
            n_routed_experts: 2,
            num_experts_per_tok: 1,
            ..Glm4MoELiteConfig::synthetic_tiny()
        };
        let model = SyntheticGlm4MoELiteModel::generate(cfg.clone(), 0x6147_0466);
        let ready_dir = TempPath::new("ready_gptq", "");
        let static_dir = ready_dir.path().join("static");
        std::fs::create_dir_all(&static_dir).unwrap();

        let make_w8_blob = |oc: usize, ic: usize| -> Vec<u8> {
            let mut blob = vec![0u8; oc * ic + oc * 4];
            for r in 0..oc {
                blob[r * ic] = 1;
                blob[oc * ic + r * 4..oc * ic + (r + 1) * 4]
                    .copy_from_slice(&0.05f32.to_le_bytes());
            }
            blob
        };

        // Write valid W8 expert banks for layer 1.
        for (bank_tag, oc, ic) in [
            ("gate_up", 2 * cfg.moe_intermediate_size, cfg.hidden_size),
            ("down", cfg.hidden_size, cfg.moe_intermediate_size),
        ] {
            let single = make_w8_blob(oc, ic);
            let mut q_all = Vec::with_capacity(single.len() * cfg.n_routed_experts);
            let mut experts = Vec::with_capacity(cfg.n_routed_experts);
            for eid in 0..cfg.n_routed_experts {
                experts.push(json!({"offset": (eid * single.len()) as u64, "bits": 8}));
                q_all.extend_from_slice(&single);
            }
            let stem = format!("layer_01_{bank_tag}");
            std::fs::write(
                ready_dir.path().join(format!("{stem}.json")),
                serde_json::to_vec(&json!({"oc": oc, "ic": ic, "experts": experts})).unwrap(),
            )
            .unwrap();
            std::fs::write(ready_dir.path().join(format!("{stem}.q")), q_all).unwrap();
        }

        let write_static = |name: &str, oc: usize, ic: usize| {
            std::fs::write(
                static_dir.join(format!("{name}.json")),
                serde_json::to_vec(&json!({"oc": oc, "ic": ic, "bits": 8})).unwrap(),
            )
            .unwrap();
            std::fs::write(static_dir.join(format!("{name}.q")), make_w8_blob(oc, ic)).unwrap();
        };
        for spec in static_projection_specs(&cfg, cfg.num_hidden_layers) {
            if spec.proj_name != "lm_head" {
                write_static(&spec.proj_name, spec.oc, spec.ic);
            }
        }

        // Empty Q4OS v1 out_scales.bin.
        let mut os_buf = Vec::new();
        os_buf.extend_from_slice(b"Q4OS");
        os_buf.extend_from_slice(&1u32.to_le_bytes());
        os_buf.extend_from_slice(&0u32.to_le_bytes());
        std::fs::write(ready_dir.path().join("out_scales.bin"), os_buf).unwrap();
        let ready_os = load_qwen4_ready_out_scales(ready_dir.path())
            .unwrap()
            .unwrap();

        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            weight_method: WeightQuantMethod::Gptq {
                damp_percent: 0.01,
                actorder: true,
                block_size: 256,
            },
            core_mode: CoreMode::Global8,
            // out_scales.bin is empty here.
            allow_uncalibrated_a16: true,
            n40_version: 8,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..Default::default()
        };

        let counting = CountingGlm4Source {
            inner: model,
            reads: AtomicUsize::new(0),
        };
        // Missing lm_head under GPTQ must fail before reading any tensor.
        let plan = validate_glm4_moe_lite_plan(&counting, &opts, None).unwrap();
        assert!(!plan.ready_static_covers_all(Some(ready_dir.path())));
        let err = plan
            .compile_with_ready_dir_strict(Some(&ready_os), Some(ready_dir.path()), false)
            .unwrap_err();
        assert!(
            err.to_string().contains("lm_head") && err.to_string().contains("GPTQ"),
            "{err}"
        );
        assert_eq!(counting.reads.load(Ordering::Relaxed), 0);

        // Missing lm_head under strict_codes must also fail before reading layer 0.
        let plan = validate_glm4_moe_lite_plan(&counting, &opts, None).unwrap();
        let err = plan
            .compile_with_ready_dir_strict(Some(&ready_os), Some(ready_dir.path()), true)
            .unwrap_err();
        assert!(err.to_string().contains("lm_head"), "{err}");
        assert_eq!(counting.reads.load(Ordering::Relaxed), 0);

        // Adding lm_head static code lets GPTQ succeed without calib_inputs.
        write_static("lm_head", cfg.vocab_size, cfg.hidden_size);
        let plan = validate_glm4_moe_lite_plan(&counting.inner, &opts, None).unwrap();
        assert!(plan.ready_static_covers_all(Some(ready_dir.path())));
        let (_, sum) = plan
            .compile_with_ready_dir(Some(&ready_os), Some(ready_dir.path()))
            .unwrap();
        assert_eq!(sum.layers_compiled, 2);

        // Truncated ready expert blob fails before reading layer 0.
        std::fs::write(ready_dir.path().join("layer_01_down.q"), [0u8; 4]).unwrap();
        counting.reads.store(0, Ordering::Relaxed);
        let err = validate_glm4_moe_lite_plan(&counting, &opts, None)
            .unwrap()
            .compile_with_ready_dir(Some(&ready_os), Some(ready_dir.path()))
            .unwrap_err();
        assert!(err.to_string().contains("out of bounds"), "{err}");
        assert_eq!(counting.reads.load(Ordering::Relaxed), 0);

        std::fs::remove_file(ready_dir.path().join("layer_01_down.json")).unwrap();
        let fallback_opts = CompileLlmOptions {
            weight_method: WeightQuantMethod::MseClip,
            allow_uncalibrated_a16: false,
            knobs: Npu40GemmIsaKnobs::default(),
            o16_projs: BTreeSet::from(["moe_down_proj".into()]),
            ..opts.clone()
        };
        let plan = validate_glm4_moe_lite_plan(&counting, &fallback_opts, None).unwrap();
        let err = plan
            .compile_with_ready_dir_strict(Some(&ready_os), Some(ready_dir.path()), false)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("layer_01_down") && err.contains("has no calibrated output scale"),
            "{err}"
        );
        assert_eq!(counting.reads.load(Ordering::Relaxed), 0);

        // bit_plan.json rejects dense layer 0, out-of-range layer 2, invalid key, and unknown fields.
        let bp_dir = TempPath::new("bit_plan", "");
        std::fs::create_dir_all(bp_dir.path()).unwrap();
        for (doc, expected) in [
            (
                r#"{"0": {"gate_up": [4, 4], "down": [4, 4]}, "1": {"gate_up": [4, 4], "down": [4, 4]}}"#,
                "out of range",
            ),
            (
                r#"{"1": {"gate_up": [4, 4], "down": [4, 4]}, "2": {"gate_up": [4, 4], "down": [4, 4]}}"#,
                "out of range",
            ),
            (
                r#"{"bad": {"gate_up": [4, 4], "down": [4, 4]}}"#,
                "invalid layer key",
            ),
            (
                r#"{"1": {"gate_up": [4, 4], "down": [4, 4], "extra": 1}}"#,
                "parsing",
            ),
            (
                r#"{"1": {"gate_up": [3, 4], "down": [4, 4]}}"#,
                "unsupported bitwidth",
            ),
        ] {
            std::fs::write(bp_dir.path().join("bit_plan.json"), doc).unwrap();
            let err = load_glm4_ready_expert_bits(bp_dir.path(), 1, 2, 2).unwrap_err();
            assert!(
                err.to_string().contains(expected),
                "doc={doc}: expected '{expected}' in '{err}'"
            );
        }
    }

    #[test]
    fn safetensors_dir_ignores_mtp_and_rejects_bad_dtype_or_truncated_file() {
        let cfg = Glm4MoELiteConfig::synthetic_tiny();
        let model = SyntheticGlm4MoELiteModel::generate(cfg, 0x6147_0505);
        let dir = TempPath::new("st_dir", "");
        std::fs::create_dir_all(dir.path()).unwrap();
        let config_bytes = serde_json::to_vec(&model.config).unwrap();
        std::fs::write(dir.path().join("config.json"), &config_bytes).unwrap();
        write_safetensors(&dir.path().join("model.safetensors"), &model.tensors, &[]);

        assert!(is_glm4_moe_lite_config_json(
            &dir.path().join("config.json")
        ));
        let src = Glm4MoELiteSafetensorsDir::open(dir.path()).unwrap();
        // MTP layer 2 tensors must be stripped on open.
        assert!(!src.has_tensor("model.layers.2.eh_proj.weight"));
        assert!(!src.has_tensor("model.layers.2.input_layernorm.weight"));

        let tokens = [2usize, 7, 13, 29];
        let calib =
            calibrate_glm4_moe_lite_fp32_chunks_rot(&src, &[&tokens], None, false, 0).unwrap();
        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            weight_method: WeightQuantMethod::MinMax,
            core_mode: CoreMode::Global8,
            n40_version: 8,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..Default::default()
        };
        let (pack, _) =
            compile_glm4_moe_lite_to_n40pack_calibrated(&src, &opts, Some(&calib)).unwrap();
        let eval = eval_glm4_moe_lite_n40pack_chunks(&src, &pack, &[&tokens]).unwrap();
        assert!(eval.mean_logit_cosine > 0.98, "{eval:?}");

        let reader = N40PackReader::parse(&pack).unwrap();
        assert_eq!(reader.read_entry("config.json").unwrap(), config_bytes);
        let emb = reader.manifest.find_entry("embed_tokens").unwrap();
        assert_eq!(emb.dtype, Some(HostTensorDtype::Q8));
        assert_eq!(emb.compression, CompressionKind::None);

        // Unsupported dtype fails with tensor name.
        let bad_dtype_dir = TempPath::new("st_dtype", "");
        std::fs::create_dir_all(bad_dtype_dir.path()).unwrap();
        std::fs::write(bad_dtype_dir.path().join("config.json"), config_bytes).unwrap();
        let mut tensors_no_norm = model.tensors;
        tensors_no_norm.remove("model.norm.weight");
        let i32_bytes = vec![0u8; 256 * 4];
        write_safetensors(
            &bad_dtype_dir.path().join("model.safetensors"),
            &tensors_no_norm,
            &[("model.norm.weight", "I32", &[256], &i32_bytes)],
        );
        let bad_src = Glm4MoELiteSafetensorsDir::open(bad_dtype_dir.path()).unwrap();
        let err = bad_src.read_tensor_f32("model.norm.weight").unwrap_err();
        assert!(
            err.to_string().contains("model.norm.weight") && err.to_string().contains("I32"),
            "{err}"
        );

        // Truncated safetensors file fails loudly.
        let st_path = bad_dtype_dir.path().join("model.safetensors");
        let full = std::fs::read(&st_path).unwrap();
        std::fs::write(st_path, &full[..full.len() - 16]).unwrap();
        let trunc_src = Glm4MoELiteSafetensorsDir::open(bad_dtype_dir.path()).unwrap();
        let err = trunc_src.read_tensor_f32("model.norm.weight").unwrap_err();
        assert!(err.to_string().contains("model.norm.weight"), "{err}");
    }

    #[test]
    fn eval_refuses_corrupt_or_mismatched_pack_entries() {
        let cfg = Glm4MoELiteConfig::synthetic_tiny();
        let model = SyntheticGlm4MoELiteModel::generate(cfg, 0x6147_0606);
        let tokens = [3usize, 11, 29, 47];
        let calib =
            calibrate_glm4_moe_lite_fp32_chunks_rot(&model, &[&tokens], None, false, 64).unwrap();
        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            weight_method: WeightQuantMethod::MinMax,
            core_mode: CoreMode::Global8,
            n40_version: 8,
            hadamard_max_block: 64,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..Default::default()
        };
        let (pack, _) =
            compile_glm4_moe_lite_to_n40pack_calibrated(&model, &opts, Some(&calib)).unwrap();
        let reader = N40PackReader::parse(&pack).unwrap();

        struct PackEntryOverride<'a> {
            name: &'a str,
            kind: EntryKind,
            data: Vec<u8>,
            dtype: Option<HostTensorDtype>,
            shape: Vec<u64>,
        }

        let rebuild_with = |drop_name: Option<&str>,
                            replace: Option<PackEntryOverride<'_>>,
                            extra: Option<(&str, EntryKind, Vec<u8>)>| {
            let mut b = N40PackBuilder::new(&reader.manifest.bundle_name)
                .with_xylo_ext(reader.manifest.xylo_ext.clone());
            for feature in &reader.manifest.required_features {
                b.require_feature(feature);
            }
            for entry in &reader.manifest.entries {
                if drop_name == Some(entry.name.as_str()) {
                    continue;
                }
                if let Some(ref ov) = replace
                    && entry.name == ov.name
                {
                    b.add_entry(
                        ov.name,
                        ov.kind,
                        &ov.data,
                        ov.dtype,
                        ov.shape.clone(),
                        Some(entry.compression),
                        entry.npu_ddr_addr,
                    )
                    .unwrap();
                    continue;
                }
                b.add_entry(
                    &entry.name,
                    entry.kind,
                    &reader.read_entry(&entry.name).unwrap(),
                    entry.dtype,
                    entry.shape.clone(),
                    Some(entry.compression),
                    entry.npu_ddr_addr,
                )
                .unwrap();
            }
            if let Some((ename, ekind, edata)) = extra {
                b.add_entry(ename, ekind, &edata, None, Vec::new(), None, None)
                    .unwrap();
            }
            b.build_bytes().unwrap()
        };

        // Missing layer_01_moe_meta.json.
        let broken = rebuild_with(Some("layer_01_moe_meta.json"), None, None);
        let err = eval_glm4_moe_lite_n40pack_chunks(&model, &broken, &[&tokens]).unwrap_err();
        assert!(err.to_string().contains("layer_01_moe_meta.json"), "{err}");

        // Missing embed_tokens_scales on Q8 embed_tokens.
        let broken = rebuild_with(Some("embed_tokens_scales"), None, None);
        let err = eval_glm4_moe_lite_n40pack_chunks(&model, &broken, &[&tokens]).unwrap_err();
        assert!(err.to_string().contains("embed_tokens_scales"), "{err}");

        // Mismatched config.json in pack.
        let mut bad_cfg = model.config.clone();
        bad_cfg.routed_scaling_factor = 2.5;
        let broken = rebuild_with(
            None,
            Some(PackEntryOverride {
                name: "config.json",
                kind: EntryKind::Config,
                data: serde_json::to_vec(&bad_cfg).unwrap(),
                dtype: None,
                shape: Vec::new(),
            }),
            None,
        );
        let err = eval_glm4_moe_lite_n40pack_chunks(&model, &broken, &[&tokens]).unwrap_err();
        assert!(err.to_string().contains("config.json"), "{err}");

        // Superfluous MoE metadata on dense layer 0.
        let broken = rebuild_with(
            None,
            None,
            Some(("layer_00_moe_meta.json", EntryKind::Config, b"{}".to_vec())),
        );
        let err = eval_glm4_moe_lite_n40pack_chunks(&model, &broken, &[&tokens]).unwrap_err();
        assert!(err.to_string().contains("layer_00_moe_meta.json"), "{err}");

        // hadamard_block_v1 without hadamard_max_block > 1.
        let broken = rebuild_with(
            None,
            Some(PackEntryOverride {
                name: "hadamard_max_block",
                kind: EntryKind::HostTensor,
                data: 1.0f32.to_le_bytes().to_vec(),
                dtype: Some(HostTensorDtype::Fp32),
                shape: vec![1],
            }),
            None,
        );
        let err = eval_glm4_moe_lite_n40pack_chunks(&model, &broken, &[&tokens]).unwrap_err();
        assert!(err.to_string().contains("hadamard_block_v1"), "{err}");
    }

    #[test]
    fn batched_prefill_compiles_valid_variants_and_evaluates() {
        let cfg = Glm4MoELiteConfig::synthetic_tiny();
        let model = SyntheticGlm4MoELiteModel::generate(cfg, 0x6147_0707);
        let tokens = [3usize, 11, 29, 47];
        let calib =
            calibrate_glm4_moe_lite_fp32_chunks_rot(&model, &[&tokens], None, false, 0).unwrap();
        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            weight_method: WeightQuantMethod::MinMax,
            core_mode: CoreMode::Global8,
            n40_version: 8,
            prefill_batch: 32,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..Default::default()
        };
        let (pack, _) =
            compile_glm4_moe_lite_to_n40pack_calibrated(&model, &opts, Some(&calib)).unwrap();
        let reader = N40PackReader::parse(&pack).unwrap();
        N40PackValidator::verify_all(&reader).unwrap();
        assert!(
            reader
                .manifest
                .required_features
                .iter()
                .any(|f| f == FEATURE_BATCHED_GEMM_V1)
        );
        let eval = eval_glm4_moe_lite_n40pack_chunks(&model, &pack, &[&tokens]).unwrap();
        assert!(eval.mean_logit_cosine > 0.98, "{eval:?}");
        // Verify BlobKind import is exercised in verifying weight blobs exist.
        let qkv = N40File::parse(&reader.read_entry("layer_00_qkv_a_proj.n40").unwrap()).unwrap();
        assert!(
            qkv.bundles[0]
                .blobs
                .iter()
                .any(|b| b.kind == BlobKind::Weights)
        );
    }
}
