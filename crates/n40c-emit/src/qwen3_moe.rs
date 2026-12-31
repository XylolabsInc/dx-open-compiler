// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Calibrate, compile and evaluate `Qwen3-30B-A3B` (`qwen3_moe`).
//!
//! Full GQA attention (`qkv_proj`, `o_proj`) and `lm_head` use standalone PCIe NPU card `.n40`
//! subgraphs. Routed expert projections use template `.n40` programs with banked weight and
//! parameter slabs supporting heterogeneous per-expert bitwidth groups (`2`, `4`, `6`, and `8`
//! bits), and optional external pre-solved codes (`QWEN4_CODES`, `QWEN4_CODES_STRICT`,
//! `bit_plan.json`, `out_scales.bin`).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use n40c_container::N40File;
use n40c_ext::{
    ArchComponentRef, ArchFamily, BundleEntryMeta, EntryKind, FEATURE_HADAMARD_BLOCK_V1,
    FEATURE_VARIANT_IO_V1, HostTensorDtype, LayerQuantMeta, MAX_STREAM_CHUNK_BYTES, N40PackBuilder,
    N40PackReader, N40PackValidator, QuantMethodTag, QuantScheme, TensorLayout, W6PlanesMeta,
    XyloArch, XyloDynParams, XyloExt, XyloIoHints, XyloQuant,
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
    argmax_f32, attention_step_f32, check_a16_calib_entry, cosine_f32, embed_token_rows,
    f32_slice_to_le_bytes, fwht_blocks_inplace, fwht_vecs, index_safetensors_dir,
    kl_divergence_logits, load_optional_pack_host_tensor, load_pack_hadamard_max_block,
    matmul_batch_f32, matrix_row_rms, nll_for_target, o16_fallback_step, o16_out_step,
    partition_oc_shards, rms_norm_f32, rms_norm_heads_inplace, silu_f32,
};
use crate::qwen4_moe::{
    CompileAcc, MoeBankMeta, MoeLayerMeta, Qwen4MoEExpertBitsMap, check_shape,
    compile_moe_expert_bank, load_expert_bank, load_qwen4_ready_expert_bits_for_prefix,
    load_qwen4_ready_out_scales, projection_input_scale, quantize_matrix_strict, record_calib_proj,
    validate_gptq_calib_rows, validate_hadamard_block,
};
use crate::ready_codes::{
    QWEN4_CODES_ENV, ReadyCodes, has_split_out_scales, has_static_out_scale, strict_from_env,
};
use crate::sim::{CachedNpu40Linear, SimShard, run_shards_batch};
use crate::{EmitError, Result};

type ExpertWeights = (Vec<f32>, Vec<f32>, Vec<f32>);

/// Per-layer `(gate_up_bits_per_expert, down_bits_per_expert)` overrides for heterogeneous MoE
/// expert width groups (2, 4, 6, or 8 bits per expert and per matrix).
pub type Qwen3MoEExpertBitsMap = Qwen4MoEExpertBitsMap;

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

/// Apply full-head half-split RoPE (`rotate_half`), matching `Qwen3MoeRotaryEmbedding`.
fn rope_inplace_full(x: &mut [f32], head_dim: usize, pos: usize, rope_theta: f64) {
    let half = head_dim / 2;
    if half == 0 {
        return;
    }
    let mut cos = Vec::with_capacity(half);
    let mut sin = Vec::with_capacity(half);
    for i in 0..half {
        let inv_freq = rope_theta
            .p_powf(2.0 * (i as f64) / (head_dim as f64))
            .recip();
        let angle = (pos as f64) * inv_freq;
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

fn attention_chunks(
    cfg: &Qwen3MoEConfig,
    chunk_lens: &[usize],
    [q_raws, k_raws, v_raws]: [&[Vec<f32>]; 3],
    [q_norm, k_norm]: [&[f32]; 2],
) -> Vec<Vec<f32>> {
    let hd = cfg.head_dim;
    let eps = cfg.rms_norm_eps;
    let mut attns = Vec::with_capacity(q_raws.len());
    let mut cursor = 0usize;
    for &clen in chunk_lens {
        let mut kc = Vec::with_capacity(clen);
        let mut vc = Vec::with_capacity(clen);
        for pos in 0..clen {
            let idx = cursor + pos;
            let mut q = q_raws[idx].clone();
            let mut k = k_raws[idx].clone();
            rms_norm_heads_inplace(&mut q, q_norm, eps);
            rms_norm_heads_inplace(&mut k, k_norm, eps);
            rope_inplace_full(&mut q, hd, pos, cfg.rope_theta);
            rope_inplace_full(&mut k, hd, pos, cfg.rope_theta);
            kc.push(k);
            vc.push(v_raws[idx].clone());
            attns.push(attention_step_f32(
                &q,
                &kc,
                &vc,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                hd,
            ));
        }
        cursor += clen;
    }
    attns
}

/// Deterministic `Qwen3MoeTopKRouter`:
/// 1. `router_logits = x @ router_w.T`
/// 2. `router_probs = softmax(router_logits)` over all `num_experts` in FP32
/// 3. Select `top_k` entries by probability (tie-breaking by lower expert index)
/// 4. Renormalize the selected `top_k` probabilities when `norm_topk_prob` is `true`.
fn route_qwen3_moe_token_f32(
    x: &[f32],
    router_w: &[f32],
    num_experts: usize,
    top_k: usize,
    norm_topk_prob: bool,
) -> Vec<(usize, f32)> {
    let h = x.len();
    let mut logits = Vec::with_capacity(num_experts);
    let mut max_l = f32::NEG_INFINITY;
    for e in 0..num_experts {
        let row = &router_w[e * h..(e + 1) * h];
        let dot: f32 = x.iter().zip(row.iter()).map(|(&a, &b)| a * b).sum();
        max_l = max_l.max(dot);
        logits.push(dot);
    }
    let mut sum_e = 0.0f64;
    let mut probs = Vec::with_capacity(num_experts);
    for &l in &logits {
        let p = (l - max_l).p_exp();
        sum_e += f64::from(p);
        probs.push(p);
    }
    let inv_sum = (1.0 / sum_e.max(1e-30)) as f32;
    for p in &mut probs {
        *p *= inv_sum;
    }
    let mut order: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
    order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    order.truncate(top_k);
    let denom: f32 = if norm_topk_prob {
        order.iter().map(|(_, w)| *w).sum::<f32>().max(1e-20)
    } else {
        1.0
    };
    order.into_iter().map(|(e, w)| (e, w / denom)).collect()
}

// ============================================================================
// Configuration & Detection
// ============================================================================

/// Returns `true` when `config_path` describes a `Qwen3MoeForCausalLM` (`qwen3_moe`) checkpoint.
pub fn is_qwen3_moe_config_json(config_path: &Path) -> bool {
    let Ok(txt) = std::fs::read_to_string(config_path) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<Value>(&txt) else {
        return false;
    };
    if let Some(mt) = v.get("model_type").and_then(Value::as_str) {
        return mt.eq_ignore_ascii_case("qwen3_moe");
    }
    v.get("architectures")
        .and_then(Value::as_array)
        .is_some_and(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .any(|s| s.eq_ignore_ascii_case("Qwen3MoeForCausalLM"))
        })
}

/// Parsed configuration for `Qwen3-30B-A3B` and `Qwen3-30B-A3B-Instruct-2507`
/// (`Qwen3MoeForCausalLM`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen3MoEConfig {
    pub model_name: String,
    pub model_type: String,
    pub hidden_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub norm_topk_prob: bool,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rope_theta: f64,
    pub rms_norm_eps: f32,
    pub bos_token_id: Option<u32>,
    #[serde(rename = "eos_token_id")]
    pub eos_token_ids: Vec<u32>,
    pub tie_word_embeddings: bool,
}

impl Qwen3MoEConfig {
    pub fn from_hf_config_str(text: &str, fallback_name: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(text)
            .map_err(|e| EmitError::Other(format!("parsing Qwen3-MoE config: {e}")))?;

        let set = |key: &str| v.get(key).filter(|x| !x.is_null());

        if let Some(mt) = set("model_type")
            && !mt
                .as_str()
                .is_some_and(|s| s.eq_ignore_ascii_case("qwen3_moe"))
        {
            return Err(EmitError::Other(format!(
                "Qwen3-MoE config: unsupported model_type ({mt}) (expected 'qwen3_moe')"
            )));
        }

        if let Some(mol) = set("mlp_only_layers")
            && !mol.as_array().is_some_and(Vec::is_empty)
        {
            return Err(EmitError::Other(format!(
                "Qwen3-MoE config: mlp_only_layers ({mol}) is not supported (must be empty)"
            )));
        }
        if let Some(step) = set("decoder_sparse_step")
            && step.as_u64() != Some(1)
        {
            return Err(EmitError::Other(format!(
                "Qwen3-MoE config: decoder_sparse_step ({step}) is not supported (only 1)"
            )));
        }
        if let Some(use_sw) = set("use_sliding_window")
            && use_sw.as_bool() != Some(false)
        {
            return Err(EmitError::Other(format!(
                "Qwen3-MoE config: use_sliding_window ({use_sw}) is not supported (must be false)"
            )));
        }
        if let Some(sw) = set("sliding_window") {
            return Err(EmitError::Other(format!(
                "Qwen3-MoE config: sliding_window ({sw}) is not supported"
            )));
        }
        if let Some(rs) = set("rope_scaling") {
            return Err(EmitError::Other(format!(
                "Qwen3-MoE config: rope_scaling ({rs}) is not supported"
            )));
        }
        let rope_parameters = set("rope_parameters").unwrap_or(&Value::Null);
        if !rope_parameters.is_null() {
            if !rope_parameters.is_object() {
                return Err(EmitError::Other(
                    "Qwen3-MoE config: rope_parameters must be a JSON object".into(),
                ));
            }
            if let Some(rt) = ["rope_type", "type"]
                .iter()
                .filter_map(|key| rope_parameters.get(*key))
                .find(|x| !x.is_null() && **x != "default")
            {
                return Err(EmitError::Other(format!(
                    "Qwen3-MoE config: rope_parameters.rope_type ({rt}) is not supported (only 'default')"
                )));
            }
            if let Some(prf) = rope_parameters
                .get("partial_rotary_factor")
                .filter(|x| !x.is_null())
                && prf.as_f64() != Some(1.0)
            {
                return Err(EmitError::Other(format!(
                    "Qwen3-MoE config: partial_rotary_factor ({prf}) is not supported (only 1.0)"
                )));
            }
        }
        if let Some(prf) = set("partial_rotary_factor")
            && prf.as_f64() != Some(1.0)
        {
            return Err(EmitError::Other(format!(
                "Qwen3-MoE config: partial_rotary_factor ({prf}) is not supported (only 1.0)"
            )));
        }
        for (key, supported) in [
            ("attention_bias", serde_json::json!(false)),
            ("mlp_bias", serde_json::json!(false)),
            ("hidden_act", serde_json::json!("silu")),
            ("tie_word_embeddings", serde_json::json!(false)),
            ("norm_topk_prob", serde_json::json!(true)),
        ] {
            if let Some(got) = set(key)
                && *got != supported
            {
                return Err(EmitError::Other(format!(
                    "Qwen3-MoE config: {key} ({got}) is not supported (expected {supported})"
                )));
            }
        }
        for key in ["shared_expert_intermediate_size", "n_shared_experts"] {
            if let Some(got) = set(key)
                && got.as_u64() != Some(0)
            {
                return Err(EmitError::Other(format!(
                    "Qwen3-MoE config: {key} ({got}) is not supported (no shared expert)"
                )));
            }
        }

        let integer = |key: &str| -> Result<Option<usize>> {
            set(key)
                .map(|val| {
                    val.as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .ok_or_else(|| {
                            EmitError::Other(format!(
                                "Qwen3-MoE config field '{key}' must be an unsigned integer"
                            ))
                        })
                })
                .transpose()
        };
        let req_pos = |key: &str| -> Result<usize> {
            integer(key)?.filter(|&x| x > 0).ok_or_else(|| {
                EmitError::Other(format!("Qwen3-MoE config missing positive integer '{key}'"))
            })
        };
        let number = |obj: &Value, key: &str| -> Result<Option<f64>> {
            obj.get(key)
                .filter(|val| !val.is_null())
                .map(|val| {
                    val.as_f64().ok_or_else(|| {
                        EmitError::Other(format!("Qwen3-MoE config field '{key}' must be a number"))
                    })
                })
                .transpose()
        };

        let hidden_size = req_pos("hidden_size")?;
        let moe_intermediate_size = req_pos("moe_intermediate_size")?;
        let num_hidden_layers = req_pos("num_hidden_layers")?;
        let num_attention_heads = req_pos("num_attention_heads")?;
        let num_key_value_heads = req_pos("num_key_value_heads")?;
        let head_dim = match integer("head_dim")? {
            Some(hd) if hd > 0 => hd,
            Some(_) => {
                return Err(EmitError::Other(
                    "Qwen3-MoE config: 'head_dim' must be a positive integer".into(),
                ));
            }
            None => {
                if !hidden_size.is_multiple_of(num_attention_heads) {
                    return Err(EmitError::Other(format!(
                        "Qwen3-MoE config: hidden_size ({hidden_size}) not divisible by num_attention_heads ({num_attention_heads})"
                    )));
                }
                hidden_size / num_attention_heads
            }
        };
        let num_experts = req_pos("num_experts")?;
        let num_experts_per_tok = req_pos("num_experts_per_tok")?;
        let vocab_size = req_pos("vocab_size")?;
        let max_position_embeddings = req_pos("max_position_embeddings")?;

        if let Some(layer_types) = set("layer_types") {
            let arr = layer_types.as_array().ok_or_else(|| {
                EmitError::Other("Qwen3-MoE config: layer_types must be an array of strings".into())
            })?;
            if arr.len() != num_hidden_layers {
                return Err(EmitError::Other(format!(
                    "Qwen3-MoE config: layer_types len {} != num_hidden_layers {num_hidden_layers}",
                    arr.len()
                )));
            }
            for (l, item) in arr.iter().enumerate() {
                if item.as_str() != Some("full_attention") {
                    return Err(EmitError::Other(format!(
                        "Qwen3-MoE config: unsupported layer_types[{l}] ({item}) (only 'full_attention')"
                    )));
                }
            }
        }

        let rope_theta = number(rope_parameters, "rope_theta")?
            .or(number(&v, "rope_theta")?)
            .filter(|&x| x.is_finite() && x > 0.0)
            .ok_or_else(|| {
                EmitError::Other("Qwen3-MoE config missing positive number 'rope_theta'".into())
            })?;
        let rms_norm_eps = number(&v, "rms_norm_eps")?.unwrap_or(1e-6) as f32;

        let bos_token_id = set("bos_token_id")
            .map(|val| {
                val.as_u64()
                    .and_then(|x| u32::try_from(x).ok())
                    .ok_or_else(|| {
                        EmitError::Other("Qwen3-MoE config: bos_token_id must be a u32".into())
                    })
            })
            .transpose()?;
        let mut eos_token_ids = Vec::new();
        let mut push_eos = |id: u32| {
            if !eos_token_ids.contains(&id) {
                eos_token_ids.push(id);
            }
        };
        if let Some(eos_val) = set("eos_token_id").or_else(|| set("eos_token_ids")) {
            match eos_val {
                Value::Number(n) => {
                    let id = n
                        .as_u64()
                        .and_then(|x| u32::try_from(x).ok())
                        .ok_or_else(|| {
                            EmitError::Other("Qwen3-MoE config: eos_token_id must be a u32".into())
                        })?;
                    push_eos(id);
                }
                Value::Array(arr) => {
                    for item in arr {
                        let id = item
                            .as_u64()
                            .and_then(|x| u32::try_from(x).ok())
                            .ok_or_else(|| {
                                EmitError::Other(
                                    "Qwen3-MoE config: eos_token_id entries must be u32".into(),
                                )
                            })?;
                        push_eos(id);
                    }
                }
                other => {
                    return Err(EmitError::Other(format!(
                        "Qwen3-MoE config: invalid eos_token_id ({other})"
                    )));
                }
            }
        }
        let model_name = v
            .get("_name_or_path")
            .or_else(|| v.get("model_name"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(fallback_name)
            .to_string();

        let config = Self {
            model_name,
            model_type: "qwen3_moe".to_string(),
            hidden_size,
            moe_intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            num_experts,
            num_experts_per_tok,
            norm_topk_prob: true,
            vocab_size,
            max_position_embeddings,
            rope_theta,
            rms_norm_eps,
            bos_token_id,
            eos_token_ids,
            tie_word_embeddings: false,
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
            self.moe_intermediate_size,
            self.num_hidden_layers,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.num_experts,
            self.num_experts_per_tok,
            self.vocab_size,
            self.max_position_embeddings,
        ]
        .contains(&0)
        {
            return Err(EmitError::Other(
                "invalid Qwen3-MoE model dimensions: all sizes must be positive".into(),
            ));
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(EmitError::Other(format!(
                "Qwen3-MoE config: num_attention_heads ({}) not divisible by num_key_value_heads ({})",
                self.num_attention_heads, self.num_key_value_heads
            )));
        }
        if !self.head_dim.is_multiple_of(2) {
            return Err(EmitError::Other(format!(
                "Qwen3-MoE config: head_dim ({}) must be a positive even integer",
                self.head_dim
            )));
        }
        if self.num_experts_per_tok > self.num_experts {
            return Err(EmitError::Other(format!(
                "Qwen3-MoE config: num_experts_per_tok ({}) > num_experts ({})",
                self.num_experts_per_tok, self.num_experts
            )));
        }
        if !self.norm_topk_prob {
            return Err(EmitError::Other(
                "Qwen3-MoE config: norm_topk_prob must be true".into(),
            ));
        }
        if self.tie_word_embeddings {
            return Err(EmitError::Other(
                "Qwen3-MoE config: tie_word_embeddings must be false".into(),
            ));
        }
        for (name, value) in [
            ("rope_theta", self.rope_theta),
            ("rms_norm_eps", f64::from(self.rms_norm_eps)),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(EmitError::Other(format!(
                    "Qwen3-MoE config: {name} must be finite and positive"
                )));
            }
        }

        let overflow = |label: &str| {
            EmitError::Other(format!("Qwen3-MoE config: {label} overflows size limits"))
        };
        let q_dim = self
            .num_attention_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| overflow("q_dim"))?;
        let kv_dim = self
            .num_key_value_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| overflow("kv_dim"))?;
        let two_kv = kv_dim
            .checked_mul(2)
            .ok_or_else(|| overflow("2 * kv_dim"))?;
        let qkv_dim = q_dim
            .checked_add(two_kv)
            .ok_or_else(|| overflow("qkv_dim"))?;
        let two_mi = self
            .moe_intermediate_size
            .checked_mul(2)
            .ok_or_else(|| overflow("2 * moe_intermediate_size"))?;
        let two_h = self
            .hidden_size
            .checked_mul(2)
            .ok_or_else(|| overflow("2 * hidden_size"))?;
        let two_q = q_dim.checked_mul(2).ok_or_else(|| overflow("2 * q_dim"))?;

        for (label, val) in [
            ("hidden_size", self.hidden_size),
            ("moe_intermediate_size", self.moe_intermediate_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("num_attention_heads", self.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads),
            ("head_dim", self.head_dim),
            ("num_experts", self.num_experts),
            ("num_experts_per_tok", self.num_experts_per_tok),
            ("vocab_size", self.vocab_size),
            ("max_position_embeddings", self.max_position_embeddings),
            ("qkv_dim", qkv_dim),
            ("2 * moe_intermediate_size", two_mi),
            ("2 * hidden_size", two_h),
            ("2 * q_dim", two_q),
        ] {
            u32::try_from(val).map_err(|_| overflow(label))?;
        }

        for (label, rows, cols) in [
            ("embed_tokens", self.vocab_size, self.hidden_size),
            ("qkv_proj", qkv_dim, self.hidden_size),
            ("o_proj", self.hidden_size, q_dim),
            ("moe_gate_up_proj", two_mi, self.hidden_size),
            (
                "moe_down_proj",
                self.hidden_size,
                self.moe_intermediate_size,
            ),
            ("moe_router", self.num_experts, self.hidden_size),
        ] {
            let elems = rows.checked_mul(cols).ok_or_else(|| overflow(label))?;
            elems.checked_mul(4).ok_or_else(|| overflow(label))?;
            (elems as u64)
                .checked_mul(8)
                .ok_or_else(|| overflow(label))?;
        }
        Ok(())
    }

    /// Tiny 2-layer synthetic Qwen3-MoE (`H = 256`, `4` Q heads / `2` KV heads, `head_dim = 64`,
    /// `6` experts of `256`, top-`2`, untied `lm_head`).
    pub fn synthetic_tiny() -> Self {
        Self {
            model_name: "synthetic-qwen3-moe-2L-256".to_string(),
            model_type: "qwen3_moe".to_string(),
            hidden_size: 256,
            moe_intermediate_size: 256,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            num_experts: 6,
            num_experts_per_tok: 2,
            norm_topk_prob: true,
            vocab_size: 256,
            max_position_embeddings: 4096,
            rope_theta: 1_000_000.0,
            rms_norm_eps: 1e-6,
            bos_token_id: Some(151_643),
            eos_token_ids: vec![151_645],
            tie_word_embeddings: false,
        }
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub fn qkv_dim(&self) -> usize {
        self.q_dim() + 2 * self.kv_dim()
    }

    fn layers_to_emit(&self, opts: &CompileLlmOptions) -> usize {
        opts.max_layers
            .unwrap_or(self.num_hidden_layers)
            .min(self.num_hidden_layers)
    }

    // Projection shapes are in [output channels, input channels] order.
    fn layer_projections(&self) -> [(&'static str, [usize; 2]); 4] {
        let h = self.hidden_size;
        let mi = self.moe_intermediate_size;
        [
            ("qkv_proj", [self.qkv_dim(), h]),
            ("o_proj", [h, self.q_dim()]),
            ("moe_gate_up_proj", [2 * mi, h]),
            ("moe_down_proj", [h, mi]),
        ]
    }

    pub fn emits_any_a16(&self, opts: &CompileLlmOptions) -> bool {
        let uses_a16 = |role| {
            let (in_b, out_b) = opts.effective_act_bits_for(role);
            in_b == 16 || out_b == 16
        };
        uses_a16("lm_head")
            || (self.layers_to_emit(opts) > 0
                && self
                    .layer_projections()
                    .into_iter()
                    .any(|(role, _)| uses_a16(role)))
    }
}

// ============================================================================
// Weight Source Trait, Safetensors Loader, and Synthetic Model
// ============================================================================

pub trait Qwen3MoEWeightSource: Send + Sync {
    fn config(&self) -> &Qwen3MoEConfig;

    /// Return the tensor's shape without reading its values.
    fn tensor_shape(&self, name: &str) -> Option<&[usize]>;

    fn has_tensor(&self, name: &str) -> bool {
        self.tensor_shape(name).is_some()
    }

    /// Return all tensor names present in the checkpoint for superfluous-tensor checks.
    fn tensor_names(&self) -> Vec<&str> {
        Vec::new()
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)>;

    fn read_tensor_shaped(&self, name: &str, expected: &[usize]) -> Result<Vec<f32>> {
        let (shape, data) = self.read_tensor_f32(name)?;
        check_shape(name, &shape, expected)?;
        let expected_len = expected
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| EmitError::Other(format!("{name}: shape {expected:?} overflows")))?;
        check_shape(name, &[data.len()], &[expected_len])?;
        if data.iter().any(|v| !v.is_finite()) {
            return Err(EmitError::Other(format!(
                "tensor '{name}' contains non-finite values"
            )));
        }
        Ok(data)
    }

    fn read_optional_file(&self, _filename: &str) -> Result<Option<Vec<u8>>> {
        Ok(None)
    }

    /// Read `(gate_w[mi, H], up_w[mi, H], down_w[H, mi])` for expert `e` of layer `l`.
    fn read_expert_weights(&self, l: usize, e: usize) -> Result<ExpertWeights> {
        let cfg = self.config();
        let h = cfg.hidden_size;
        let mi = cfg.moe_intermediate_size;
        let gw = self.read_tensor_shaped(
            &format!("model.layers.{l}.mlp.experts.{e}.gate_proj.weight"),
            &[mi, h],
        )?;
        let uw = self.read_tensor_shaped(
            &format!("model.layers.{l}.mlp.experts.{e}.up_proj.weight"),
            &[mi, h],
        )?;
        let dw = self.read_tensor_shaped(
            &format!("model.layers.{l}.mlp.experts.{e}.down_proj.weight"),
            &[h, mi],
        )?;
        Ok((gw, uw, dw))
    }
}

fn parse_canonical_index(s: &str, limit: usize) -> Option<usize> {
    let digits = !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    if !digits || (s.len() > 1 && s.starts_with('0')) {
        return None;
    }
    s.parse::<usize>().ok().filter(|&v| v < limit)
}

fn is_expected_qwen3_moe_tensor(name: &str, num_layers: usize, num_experts: usize) -> bool {
    if matches!(
        name,
        "model.embed_tokens.weight" | "model.norm.weight" | "lm_head.weight"
    ) {
        return true;
    }
    let Some(after_layers) = name.strip_prefix("model.layers.") else {
        return false;
    };
    let Some((l_str, rest)) = after_layers.split_once('.') else {
        return false;
    };
    if parse_canonical_index(l_str, num_layers).is_none() {
        return false;
    }
    if matches!(
        rest,
        "input_layernorm.weight"
            | "self_attn.q_proj.weight"
            | "self_attn.k_proj.weight"
            | "self_attn.v_proj.weight"
            | "self_attn.q_norm.weight"
            | "self_attn.k_norm.weight"
            | "self_attn.o_proj.weight"
            | "post_attention_layernorm.weight"
            | "mlp.gate.weight"
    ) {
        return true;
    }
    let Some(after_experts) = rest.strip_prefix("mlp.experts.") else {
        return false;
    };
    let Some((e_str, exp_rest)) = after_experts.split_once('.') else {
        return false;
    };
    parse_canonical_index(e_str, num_experts).is_some()
        && matches!(
            exp_rest,
            "gate_proj.weight" | "up_proj.weight" | "down_proj.weight"
        )
}

/// Streaming Hugging Face safetensors reader for `Qwen3-30B-A3B` checkpoints.
pub struct Qwen3MoESafetensorsDir {
    dir: PathBuf,
    config: Qwen3MoEConfig,
    config_json: String,
    index: HashMap<String, SafetensorEntry>,
}

impl Qwen3MoESafetensorsDir {
    pub fn open(dir: &Path) -> Result<Self> {
        let fallback = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("qwen3-moe");
        let path = dir.join("config.json");
        let config_json = std::fs::read_to_string(&path)
            .map_err(|e| EmitError::Other(format!("reading {}: {e}", path.display())))?;
        let config = Qwen3MoEConfig::from_hf_config_str(&config_json, fallback)?;
        let index = index_safetensors_dir(dir)?;

        let mut file_lens: HashMap<PathBuf, u64> = HashMap::new();
        for (name, ent) in &index {
            let elem_bytes = match ent.dtype.as_str() {
                "BF16" | "F16" => 2usize,
                "F32" => 4usize,
                other => {
                    return Err(EmitError::Other(format!(
                        "unsupported safetensors dtype '{other}' for tensor '{name}'"
                    )));
                }
            };
            let numel = ent
                .shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| {
                    EmitError::Other(format!("tensor '{name}' shape {:?} overflows", ent.shape))
                })?;
            let expected_bytes = numel.checked_mul(elem_bytes).ok_or_else(|| {
                EmitError::Other(format!(
                    "tensor '{name}' byte length overflows for shape {:?}",
                    ent.shape
                ))
            })?;
            if ent.byte_len != expected_bytes {
                return Err(EmitError::Other(format!(
                    "tensor '{name}' byte length {} != expected {expected_bytes} for dtype {} shape {:?}",
                    ent.byte_len, ent.dtype, ent.shape
                )));
            }
            let file_len = match file_lens.get(&ent.file_path) {
                Some(&len) => len,
                None => {
                    let len = std::fs::metadata(&ent.file_path)
                        .map_err(|e| {
                            EmitError::Other(format!("stat {}: {e}", ent.file_path.display()))
                        })?
                        .len();
                    file_lens.insert(ent.file_path.clone(), len);
                    len
                }
            };
            let end = ent
                .data_start
                .checked_add(ent.byte_len as u64)
                .ok_or_else(|| EmitError::Other(format!("tensor '{name}' data range overflows")))?;
            if end > file_len {
                return Err(EmitError::Other(format!(
                    "tensor '{name}' exceeds truncated safetensors file {} ({end} > {file_len})",
                    ent.file_path.display()
                )));
            }
        }

        Ok(Self {
            dir: dir.to_path_buf(),
            config,
            config_json,
            index,
        })
    }
}

impl Qwen3MoEWeightSource for Qwen3MoESafetensorsDir {
    fn config(&self) -> &Qwen3MoEConfig {
        &self.config
    }

    fn tensor_shape(&self, name: &str) -> Option<&[usize]> {
        self.index.get(name).map(|entry| entry.shape.as_slice())
    }

    fn tensor_names(&self) -> Vec<&str> {
        self.index.keys().map(String::as_str).collect()
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let ent = self.index.get(name).ok_or_else(|| {
            EmitError::Other(format!(
                "tensor '{name}' missing from Qwen3-MoE safetensors in {}",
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
}

/// Deterministic synthetic `Qwen3MoE` model for fast end-to-end compilation & accuracy tests.
pub struct SyntheticQwen3MoEModel {
    pub config: Qwen3MoEConfig,
    pub tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    pub optional_files: BTreeMap<String, Vec<u8>>,
}

impl SyntheticQwen3MoEModel {
    pub fn generate(config: Qwen3MoEConfig, seed: u64) -> Self {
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
        let mi = config.moe_intermediate_size;
        let q_dim = config.q_dim();
        let kv_dim = config.kv_dim();
        let hd = config.head_dim;

        let inv_h = (h as f32).sqrt().recip() * 0.5;
        let inv_q = (q_dim as f32).sqrt().recip() * 0.5;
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
                format!("model.layers.{l}.self_attn.q_proj.weight"),
                make_mat(&mut st, q_dim, h, inv_h),
            );
            tensors.insert(
                format!("model.layers.{l}.self_attn.k_proj.weight"),
                make_mat(&mut st, kv_dim, h, inv_h),
            );
            tensors.insert(
                format!("model.layers.{l}.self_attn.v_proj.weight"),
                make_mat(&mut st, kv_dim, h, inv_h),
            );
            tensors.insert(
                format!("model.layers.{l}.self_attn.q_norm.weight"),
                make_norm(&mut st, hd),
            );
            tensors.insert(
                format!("model.layers.{l}.self_attn.k_norm.weight"),
                make_norm(&mut st, hd),
            );
            tensors.insert(
                format!("model.layers.{l}.self_attn.o_proj.weight"),
                make_mat(&mut st, h, q_dim, inv_q),
            );
            tensors.insert(
                format!("model.layers.{l}.post_attention_layernorm.weight"),
                make_norm(&mut st, h),
            );
            tensors.insert(
                format!("model.layers.{l}.mlp.gate.weight"),
                make_mat(&mut st, config.num_experts, h, inv_h * 3.0),
            );
            for e in 0..config.num_experts {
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
        tensors.insert("model.norm.weight".into(), make_norm(&mut st, h));
        tensors.insert(
            "lm_head.weight".into(),
            make_mat(&mut st, config.vocab_size, h, inv_h * 1.6),
        );

        Self {
            config,
            tensors,
            optional_files: BTreeMap::new(),
        }
    }
}

impl Qwen3MoEWeightSource for SyntheticQwen3MoEModel {
    fn config(&self) -> &Qwen3MoEConfig {
        &self.config
    }

    fn tensor_shape(&self, name: &str) -> Option<&[usize]> {
        self.tensors.get(name).map(|(shape, _)| shape.as_slice())
    }

    fn tensor_names(&self) -> Vec<&str> {
        self.tensors.keys().map(String::as_str).collect()
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        self.tensors
            .get(name)
            .cloned()
            .ok_or_else(|| EmitError::Other(format!("synthetic Qwen3-MoE tensor '{name}' missing")))
    }

    fn read_optional_file(&self, filename: &str) -> Result<Option<Vec<u8>>> {
        Ok(self.optional_files.get(filename).cloned())
    }
}

// ============================================================================
// Option & Plan Validation
// ============================================================================

fn validate_qwen3_moe_options(opts: &CompileLlmOptions) -> Result<()> {
    opts.reject_prefill_rows("Qwen3-MoE")?;
    if !matches!(opts.n40_version, 7 | 8) {
        return Err(EmitError::Other(
            "Qwen3-MoE --n40-version must be 7 or 8".into(),
        ));
    }
    if !matches!(opts.bits, 2 | 4 | 6 | 8) {
        return Err(EmitError::Other(format!(
            "Qwen3-MoE: unsupported --bits {} (expected 2, 4, 6, or 8)",
            opts.bits
        )));
    }
    if !matches!(opts.lm_head_bits, 2 | 4 | 6 | 8) {
        return Err(EmitError::Other(format!(
            "Qwen3-MoE: unsupported --lm-head-bits {} (expected 2, 4, 6, or 8)",
            opts.lm_head_bits
        )));
    }
    if !matches!(opts.knobs.in_act_bits, 8 | 16) || !matches!(opts.knobs.out_act_bits, 8 | 16) {
        return Err(EmitError::Other(
            "Qwen3-MoE activation widths must be 8 or 16".into(),
        ));
    }
    if opts.max_layers == Some(0) {
        return Err(EmitError::Other(
            "Qwen3-MoE --max-layers must be positive".into(),
        ));
    }
    if opts.prefill_batch == 1 || opts.prefill_batch > 1024 {
        return Err(EmitError::Other(format!(
            "Qwen3-MoE --prefill-batch {} must be 0 or in 2..=1024",
            opts.prefill_batch
        )));
    }
    if opts.chunk_bytes == 0 || opts.chunk_bytes > MAX_STREAM_CHUNK_BYTES {
        return Err(EmitError::Other(format!(
            "Qwen3-MoE --chunk-bytes {} must be in 1..={MAX_STREAM_CHUNK_BYTES}",
            opts.chunk_bytes
        )));
    }
    if matches!(opts.weight_method, WeightQuantMethod::SmoothQuant { .. })
        || opts.smooth_alpha.is_some()
    {
        return Err(EmitError::Other(
            "Qwen3-MoE does not support --weights smoothquant or --smooth-alpha".into(),
        ));
    }
    if opts.imatrix.is_some() || opts.calib_prior_lambda.is_some() {
        return Err(EmitError::Other(
            "Qwen3-MoE does not support --imatrix or --imatrix-lambda".into(),
        ));
    }
    if matches!(opts.core_mode, CoreMode::Multi | CoreMode::All) {
        return Err(EmitError::Other(
            "Qwen3-MoE --core-mode must be single, global4 or global8".into(),
        ));
    }
    if opts.decode_global4 && opts.core_mode != CoreMode::Global8 {
        return Err(EmitError::Other(
            "Qwen3-MoE --decode-global4 requires --core-mode global8".into(),
        ));
    }
    if let WeightQuantMethod::Gptq {
        damp_percent,
        block_size,
        ..
    } = opts.weight_method
    {
        if !damp_percent.is_finite() || damp_percent < 0.0 {
            return Err(EmitError::Other(
                "Qwen3-MoE GPTQ damping must be finite and nonnegative".into(),
            ));
        }
        if block_size == 0 {
            return Err(EmitError::Other(
                "Qwen3-MoE GPTQ block_size must be positive".into(),
            ));
        }
    }
    validate_hadamard_block(opts.hadamard_max_block)
}

/// The checkpoint and options validated before calibration, with static projection shard counts.
pub struct Qwen3MoECompilePlan<'a, S> {
    src: &'a S,
    opts: &'a CompileLlmOptions,
    expert_bits_map: Option<&'a Qwen3MoEExpertBitsMap>,
    n_layers: usize,
    core_mode: CoreMode,
    static_shards: HashMap<(Option<usize>, &'static str), usize>,
}

impl<S: Qwen3MoEWeightSource> Qwen3MoECompilePlan<'_, S> {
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
            0..self.n_layers,
            strict_codes,
        )
    }

    pub fn compile(self, calib: Option<&LlamaCalibData>) -> Result<(Vec<u8>, CompileLlmSummary)> {
        let ready_dir = std::env::var_os(QWEN4_CODES_ENV).map(PathBuf::from);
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
        compile_qwen3_moe_pack_with_ready_dir(self, calib, ready_dir, strict_codes)
    }
}

/// Check the projections, bit plans, and required tensor headers without reading weight values.
///
/// For routed experts, this checks only the single-expert per-bank resident limit
/// (`MAX_BANK_WEIGHT_BYTES`), not multi-expert slab totals or whole-model 4-bank card DDR
/// allocation.
pub fn validate_qwen3_moe_plan<'a, S: Qwen3MoEWeightSource>(
    src: &'a S,
    opts: &'a CompileLlmOptions,
    expert_bits_map: Option<&'a Qwen3MoEExpertBitsMap>,
) -> Result<Qwen3MoECompilePlan<'a, S>> {
    let cfg = src.config();
    cfg.validate()?;
    validate_qwen3_moe_options(opts)?;
    let n_layers = cfg.layers_to_emit(opts);
    opts.validate_bits_map(n_layers)?;
    // Qwen3-MoE always fuses q/k/v into qkv_proj, so reject conflicting member widths even when
    // fuse_qkv_mlp is false.
    if !opts.bits_map.is_empty() && !opts.fuse_qkv_mlp {
        for l in 0..n_layers {
            let on_qkv = |role: &str| {
                matches!(
                    role,
                    "qkv_proj" | "qk_proj" | "q_proj" | "k_proj" | "v_proj"
                )
            };
            let mut rules = opts.bits_map.iter();
            if !rules.any(|r| r.layers.contains(&l) && on_qkv(&r.role)) {
                continue;
            }
            let qb = opts.effective_bits_for(Some(l), "q_proj");
            let kb = opts.effective_bits_for(Some(l), "k_proj");
            let vb = opts.effective_bits_for(Some(l), "v_proj");
            if qb != kb || qb != vb {
                return Err(EmitError::Other(format!(
                    "--bits-map: fused qkv_proj in layer {l} needs one width for all members, got q_proj={qb}, k_proj={kb}, v_proj={vb} (set every member, or put the rule on qkv_proj)"
                )));
            }
        }
    }
    if let Some(map) = expert_bits_map {
        for &l in map.keys() {
            if l >= n_layers {
                return Err(EmitError::Other(format!(
                    "expert_bits_map layer {l} is out of range (expected 0..{n_layers}, model has {} layers)",
                    cfg.num_hidden_layers
                )));
            }
        }
    }
    let core_mode = if opts.decode_global4 {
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
                if !shards_fit_resident_budget(oc, ic, bits, 1, core_mode, &[], knobs) {
                    return Err(EmitError::Other(format!(
                        "{}: routed expert (W{bits}) exceeds the {} MiB per-bank resident budget",
                        name(),
                        n40c_target::MAX_BANK_WEIGHT_BYTES / (1024 * 1024),
                    )));
                }
            }
        } else {
            let bits = opts.effective_bits_for(layer, role);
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
            let emit_batched = opts.prefill_batch > 1 && role != "lm_head";
            let prefill_rows_slice: &[usize] = if emit_batched {
                std::slice::from_ref(&opts.prefill_batch)
            } else {
                &[]
            };
            let proj_core_mode = if emit_batched {
                opts.core_mode
            } else {
                core_mode
            };
            let n_shards = compute_shard_count_for_mode_resident_checked(
                oc,
                ic,
                bits,
                opts.oc_shards.max(1),
                role == "lm_head",
                proj_core_mode,
                prefill_rows_slice,
                knobs,
            )?;
            if n_shards > 64 {
                return Err(EmitError::Other(format!(
                    "{}: Qwen3-MoE supports at most 64 projection shards",
                    name()
                )));
            }
            static_shards.insert((layer, role), n_shards);
        }
        Ok(())
    };

    check_projection(None, "lm_head", [cfg.vocab_size, cfg.hidden_size])?;
    for l in 0..n_layers {
        for (role, shape) in cfg.layer_projections() {
            check_projection(Some(l), role, shape)?;
        }
    }
    validate_checkpoint_tensors(src, n_layers)?;
    Ok(Qwen3MoECompilePlan {
        src,
        opts,
        expert_bits_map,
        n_layers,
        core_mode,
        static_shards,
    })
}

fn validate_checkpoint_tensors<S: Qwen3MoEWeightSource>(src: &S, n_layers: usize) -> Result<()> {
    let cfg = src.config();
    let check = |name: &str, expected: &[usize]| -> Result<()> {
        let shape = src
            .tensor_shape(name)
            .ok_or_else(|| EmitError::Other(format!("missing Qwen3-MoE tensor '{name}'")))?;
        check_shape(name, shape, expected)
    };
    let h = cfg.hidden_size;
    let mi = cfg.moe_intermediate_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let hd = cfg.head_dim;

    check("model.embed_tokens.weight", &[cfg.vocab_size, h])?;
    check("model.norm.weight", &[h])?;
    check("lm_head.weight", &[cfg.vocab_size, h])?;

    for l in 0..n_layers {
        let layer = format!("model.layers.{l}");
        check(&format!("{layer}.input_layernorm.weight"), &[h])?;
        check(&format!("{layer}.self_attn.q_proj.weight"), &[q_dim, h])?;
        check(&format!("{layer}.self_attn.k_proj.weight"), &[kv_dim, h])?;
        check(&format!("{layer}.self_attn.v_proj.weight"), &[kv_dim, h])?;
        check(&format!("{layer}.self_attn.q_norm.weight"), &[hd])?;
        check(&format!("{layer}.self_attn.k_norm.weight"), &[hd])?;
        check(&format!("{layer}.self_attn.o_proj.weight"), &[h, q_dim])?;
        check(&format!("{layer}.post_attention_layernorm.weight"), &[h])?;
        check(&format!("{layer}.mlp.gate.weight"), &[cfg.num_experts, h])?;
        for e in 0..cfg.num_experts {
            check(
                &format!("{layer}.mlp.experts.{e}.gate_proj.weight"),
                &[mi, h],
            )?;
            check(&format!("{layer}.mlp.experts.{e}.up_proj.weight"), &[mi, h])?;
            check(
                &format!("{layer}.mlp.experts.{e}.down_proj.weight"),
                &[h, mi],
            )?;
        }
    }

    for name in src.tensor_names() {
        if !is_expected_qwen3_moe_tensor(name, cfg.num_hidden_layers, cfg.num_experts) {
            return Err(EmitError::Other(format!(
                "unexpected Qwen3-MoE tensor '{name}'"
            )));
        }
    }
    Ok(())
}

// ============================================================================
// FP32 Forward Pass + Per-Projection & Per-Expert Calibration
// ============================================================================

/// Collect per-projection and per-expert output scales and, for GPTQ, rotated activation rows.
pub fn calibrate_qwen3_moe_fp32_chunks_rot<S: Qwen3MoEWeightSource>(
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

fn forward_fp32<S: Qwen3MoEWeightSource>(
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
            "Qwen3-MoE --max-layers must be positive".into(),
        ));
    }
    validate_checkpoint_tensors(src, n_layers)?;

    let h = cfg.hidden_size;
    let mi = cfg.moe_intermediate_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let qkv_dim = cfg.qkv_dim();
    let hd = cfg.head_dim;
    let eps = cfg.rms_norm_eps;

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
        let qw = src.read_tensor_shaped(
            &format!("model.layers.{l}.self_attn.q_proj.weight"),
            &[q_dim, h],
        )?;
        let kw = src.read_tensor_shaped(
            &format!("model.layers.{l}.self_attn.k_proj.weight"),
            &[kv_dim, h],
        )?;
        let vw = src.read_tensor_shaped(
            &format!("model.layers.{l}.self_attn.v_proj.weight"),
            &[kv_dim, h],
        )?;
        let q_norm =
            src.read_tensor_shaped(&format!("model.layers.{l}.self_attn.q_norm.weight"), &[hd])?;
        let k_norm =
            src.read_tensor_shaped(&format!("model.layers.{l}.self_attn.k_norm.weight"), &[hd])?;
        let ow = src.read_tensor_shaped(
            &format!("model.layers.{l}.self_attn.o_proj.weight"),
            &[h, q_dim],
        )?;

        let xns: Vec<Vec<f32>> = h_states
            .iter()
            .map(|hv| rms_norm_f32(hv, &in_ln, eps))
            .collect();
        let q_raws = matmul_batch_f32(&xns, &qw, q_dim, h);
        let k_raws = matmul_batch_f32(&xns, &kw, kv_dim, h);
        let v_raws = matmul_batch_f32(&xns, &vw, kv_dim, h);
        let mut qkv_rows = Vec::with_capacity(total_tok);
        for ((q, k), v) in q_raws.iter().zip(k_raws.iter()).zip(v_raws.iter()) {
            let mut row = Vec::with_capacity(qkv_dim);
            row.extend_from_slice(q);
            row.extend_from_slice(k);
            row.extend_from_slice(v);
            qkv_rows.push(row);
        }
        record_calib_proj(
            &mut calib,
            &format!("layer_{l:02}_qkv_proj"),
            &xns,
            &qkv_rows,
            qkv_dim,
            collect_inputs,
            hadamard_max_block,
        );

        let attns = attention_chunks(
            cfg,
            &chunk_lens,
            [&q_raws, &k_raws, &v_raws],
            [&q_norm, &k_norm],
        );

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
            .map(|hv| rms_norm_f32(hv, &post_ln, eps))
            .collect();
        let router_w = src.read_tensor_shaped(
            &format!("model.layers.{l}.mlp.gate.weight"),
            &[cfg.num_experts, h],
        )?;

        let mut expert_tokens: Vec<Vec<(usize, f32)>> = vec![Vec::new(); cfg.num_experts];
        for (t, xn) in xn2s.iter().enumerate() {
            let routed = route_qwen3_moe_token_f32(
                xn,
                &router_w,
                cfg.num_experts,
                cfg.num_experts_per_tok,
                cfg.norm_topk_prob,
            );
            for (eid, wt) in routed {
                expert_tokens[eid].push((t, wt));
            }
        }

        let mut moe_outs = vec![vec![0.0f32; h]; total_tok];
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
                for (a, &b) in moe_outs[t].iter_mut().zip(dv.iter()) {
                    *a += b * wt;
                }
            }
        }

        for (hv, mo) in h_states.iter_mut().zip(moe_outs.iter()) {
            for (a, &b) in hv.iter_mut().zip(mo.iter()) {
                *a += b;
            }
        }
    }

    let final_norm = src.read_tensor_shaped("model.norm.weight", &[h])?;
    let lm_w = src.read_tensor_shaped("lm_head.weight", &[cfg.vocab_size, h])?;
    let lm_xns: Vec<Vec<f32>> = h_states
        .iter()
        .map(|hv| rms_norm_f32(hv, &final_norm, eps))
        .collect();
    let lm_rot = (hadamard_max_block > 1).then(|| fwht_vecs(&lm_xns, hadamard_max_block));
    let lm_xns_cal = lm_rot.as_deref().unwrap_or(&lm_xns);
    let mut all_logits = if retain_logits {
        Vec::with_capacity(total_tok)
    } else {
        Vec::new()
    };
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
// Ready-Code Header & Calibration Pre-Flight Validation
// ============================================================================

struct StaticProjSpec {
    layer: Option<usize>,
    role: &'static str,
    proj_name: String,
    calib_key: String,
    oc: usize,
    ic: usize,
}

fn static_projection_specs(cfg: &Qwen3MoEConfig, n_layers: usize) -> Vec<StaticProjSpec> {
    let h = cfg.hidden_size;
    let q_dim = cfg.q_dim();
    let qkv_dim = cfg.qkv_dim();
    let mut specs = Vec::with_capacity(2 * n_layers + 1);
    for l in 0..n_layers {
        let qkv_name = format!("layer_{l:02}_qkv_proj");
        specs.push(StaticProjSpec {
            layer: Some(l),
            role: "qkv_proj",
            proj_name: qkv_name.clone(),
            calib_key: qkv_name,
            oc: qkv_dim,
            ic: h,
        });
        let o_name = format!("layer_{l:02}_o_proj");
        specs.push(StaticProjSpec {
            layer: Some(l),
            role: "o_proj",
            proj_name: o_name.clone(),
            calib_key: o_name,
            oc: h,
            ic: q_dim,
        });
    }
    specs.push(StaticProjSpec {
        layer: None,
        role: "lm_head",
        proj_name: "lm_head".to_string(),
        calib_key: "lm_head".to_string(),
        oc: cfg.vocab_size,
        ic: h,
    });
    specs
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
    let q_path = static_dir.join(format!("{proj_name}.q"));
    if !idx_path.exists() {
        if q_path.exists() {
            return Err(EmitError::Other(format!(
                "ready static blob {} exists without index {}",
                q_path.display(),
                idx_path.display()
            )));
        }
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

fn validate_ready_expert_bank_header(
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
    if index.experts.len() != expected_bits.len() {
        return Err(EmitError::Other(format!(
            "{stem}: ready expert count {} != expected {}",
            index.experts.len(),
            expected_bits.len()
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
        let ent = &index.experts[eid];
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

fn check_out_scales_vec(name: &str, vals: &[f32], oc: usize) -> Result<()> {
    if vals.len() != oc && vals.len() != 1 {
        return Err(EmitError::Other(format!(
            "{name}: calibrated out_scales len {}, expected {oc} or 1",
            vals.len()
        )));
    }
    if !vals.iter().all(|v| v.is_finite() && *v > 0.0) {
        return Err(EmitError::Other(format!(
            "{name}: calibrated out_scales must be finite and positive"
        )));
    }
    Ok(())
}

fn validate_qwen3_ready_and_gptq_inputs<S: Qwen3MoEWeightSource>(
    plan: &Qwen3MoECompilePlan<'_, S>,
    calib: Option<&LlamaCalibData>,
    ready_codes: &ReadyCodes<'_>,
) -> Result<()> {
    let cfg = plan.src.config();
    let opts = plan.opts;
    let is_gptq = matches!(opts.weight_method, WeightQuantMethod::Gptq { .. });
    if ready_codes.dir().is_none() && is_gptq && calib.is_none() {
        return Err(EmitError::Other(
            "Qwen3-MoE --weights gptq requires calibration tokens".into(),
        ));
    }

    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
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
                        || spec.role == "qkv_proj"
                            && spec.layer.is_some_and(|l| {
                                has_split_out_scales(
                                    c,
                                    l,
                                    &[("q_proj", q_dim), ("k_proj", kv_dim), ("v_proj", kv_dim)],
                                )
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
                        "Qwen3-MoE GPTQ requires calibration activations for '{}' (ready static '{}' is missing from '{}')",
                        spec.calib_key,
                        spec.proj_name,
                        rd.display()
                    )),
                    None => EmitError::Other(format!(
                        "Qwen3-MoE GPTQ requires calibration activations for '{}'. Supply calibration tokens that exercise this projection",
                        spec.calib_key
                    )),
                })?;
            validate_gptq_calib_rows(xs, spec.ic, &spec.calib_key)?;
        }
        if let Some(c) = calib {
            if let Some(vals) = c.out_scales.get(&spec.proj_name) {
                check_out_scales_vec(&spec.proj_name, vals, spec.oc)?;
            } else if spec.role == "qkv_proj"
                && let Some(l) = spec.layer
            {
                let qk = format!("layer_{l:02}_q_proj");
                let kk = format!("layer_{l:02}_k_proj");
                let vk = format!("layer_{l:02}_v_proj");
                let any = c.out_scales.contains_key(&qk)
                    || c.out_scales.contains_key(&kk)
                    || c.out_scales.contains_key(&vk);
                if any {
                    for (k, dim) in [(&qk, q_dim), (&kk, kv_dim), (&vk, kv_dim)] {
                        let vals = c.out_scales.get(k).ok_or_else(|| {
                            EmitError::Other(format!(
                                "{}: partial split QKV out_scales missing '{k}'",
                                spec.proj_name
                            ))
                        })?;
                        if vals.len() != dim || !vals.iter().all(|v| v.is_finite() && *v > 0.0) {
                            return Err(EmitError::Other(format!(
                                "{k}: expected {dim} finite positive out_scales, got len {}",
                                vals.len()
                            )));
                        }
                    }
                }
            }
        }
    }

    let h = cfg.hidden_size;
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
        for (bank_tag, oc, ic, bits) in
            [("gate_up", 2 * mi, h, &gu_bits), ("down", h, mi, &dn_bits)]
        {
            if let Some(rd) = ready_codes.bank_dir(l, bank_tag) {
                validate_ready_expert_bank_header(rd, l, bank_tag, oc, ic, bits)?;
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
                                "Qwen3-MoE GPTQ requires calibration activations for '{ckey}'. Supply calibration tokens that exercise this projection"
                            ))
                        })?;
                    if !xs.is_empty() {
                        validate_gptq_calib_rows(xs, ic, &ckey)?;
                    }
                }
            }
        }
        if let Some(c) = calib {
            for (bank_tag, oc) in [("gate_up", 2 * mi), ("down", h)] {
                for eid in 0..cfg.num_experts {
                    let ckey = format!("layer_{l:02}_moe_e{eid:03}_{bank_tag}");
                    if let Some(vals) = c.out_scales.get(&ckey)
                        && (vals.len() != oc || !vals.iter().all(|v| v.is_finite() && *v > 0.0))
                    {
                        return Err(EmitError::Other(format!(
                            "{ckey}: expected {oc} finite positive out_scales, got len {}",
                            vals.len()
                        )));
                    }
                }
            }
        }
    }

    Ok(())
}

// ============================================================================
// Compiler: Qwen3MoE -> .n40pack (Full GQA + Q/K Norm + 4-Bank DDR MoE)
// ============================================================================

/// Resolve the Jinja chat template from `chat_template.jinja`, falling back to the
/// `"chat_template"` string inside `tokenizer_config.json`.
fn resolve_chat_template<S: Qwen3MoEWeightSource>(src: &S) -> Result<Option<String>> {
    if let Some(raw) = src.read_optional_file("chat_template.jinja")? {
        let template = String::from_utf8(raw)
            .map_err(|e| EmitError::Other(format!("chat_template.jinja: {e}")))?;
        return Ok(Some(template));
    }
    if let Some(raw) = src.read_optional_file("tokenizer_config.json")? {
        let val: Value = serde_json::from_slice(&raw)
            .map_err(|e| EmitError::Other(format!("parsing tokenizer_config.json: {e}")))?;
        if let Some(tpl) = val
            .get("chat_template")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            return Ok(Some(tpl.to_string()));
        }
    }
    Ok(None)
}

fn n40_has_variant_io(program: &N40File) -> bool {
    program.mma.first().is_some_and(|mma| {
        mma.decode_json().is_ok_and(|meta| {
            meta["n40c_sim"]["gemm_variants_v1"]["variants"]
                .as_array()
                .is_some_and(|variants| variants.iter().any(|v| !v["io_addrs"].is_null()))
        })
    })
}

/// Compile a `Qwen3MoE` model into a verified `.n40pack` bundle using uniform per-layer expert
/// widths (or `bit_plan.json` when `QWEN4_CODES` is set).
pub fn compile_qwen3_moe_to_n40pack_calibrated<S: Qwen3MoEWeightSource>(
    src: &S,
    opts: &CompileLlmOptions,
    calib: Option<&LlamaCalibData>,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    compile_qwen3_moe_to_n40pack_with_expert_bits(src, opts, calib, None)
}

/// Compile a `Qwen3MoE` model with optional per-layer, per-expert bitwidth overrides
/// (`expert_bits_map`, supporting groups of 2, 4, 6, and 8 bits per layer and per matrix).
///
/// Reads `QWEN4_CODES` and `QWEN4_CODES_STRICT` from the environment when present.
pub fn compile_qwen3_moe_to_n40pack_with_expert_bits<S: Qwen3MoEWeightSource>(
    src: &S,
    opts: &CompileLlmOptions,
    calib: Option<&LlamaCalibData>,
    expert_bits_map: Option<&Qwen3MoEExpertBitsMap>,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    let ready_dir = std::env::var_os(QWEN4_CODES_ENV).map(PathBuf::from);
    let strict_codes = strict_from_env();
    compile_qwen3_moe_with_ready_dir(
        src,
        opts,
        calib,
        expert_bits_map,
        ready_dir.as_deref(),
        strict_codes,
    )
}

fn compile_qwen3_moe_with_ready_dir<S: Qwen3MoEWeightSource>(
    src: &S,
    opts: &CompileLlmOptions,
    calib: Option<&LlamaCalibData>,
    expert_bits_map: Option<&Qwen3MoEExpertBitsMap>,
    ready_dir: Option<&Path>,
    strict_codes: bool,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    let cfg = src.config();
    cfg.validate()?;
    validate_qwen3_moe_options(opts)?;
    let n_layers = cfg.layers_to_emit(opts);

    let loaded_bit_plan = match (expert_bits_map, ready_dir) {
        (None, Some(rd)) => load_qwen4_ready_expert_bits_for_prefix(
            rd,
            n_layers,
            cfg.num_hidden_layers,
            cfg.num_experts,
        )?,
        _ => None,
    };
    let eff_expert_bits = expert_bits_map.or(loaded_bit_plan.as_ref());

    validate_qwen3_moe_plan(src, opts, eff_expert_bits)?.compile_with_ready_dir_strict(
        calib,
        ready_dir,
        strict_codes,
    )
}

fn compile_qwen3_moe_pack_with_ready_dir<S: Qwen3MoEWeightSource>(
    plan: Qwen3MoECompilePlan<'_, S>,
    calib: Option<&LlamaCalibData>,
    ready_dir: Option<&Path>,
    strict_codes: bool,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    let ready_codes = plan.check_ready_codes(ready_dir, strict_codes)?;
    let cfg = plan.src.config();
    let opts = plan.opts;
    let loaded_out_scales = match (calib, ready_dir) {
        (None, Some(rd)) => load_qwen4_ready_out_scales(rd)?,
        _ => None,
    };
    let calib = calib.or(loaded_out_scales.as_ref());
    let pack_uses_a16 = cfg.emits_any_a16(opts);
    validate_qwen3_ready_and_gptq_inputs(&plan, calib, &ready_codes)?;
    check_a16_calib_entry(pack_uses_a16, opts.allow_uncalibrated_a16, calib)?;

    if let Some(rd) = ready_dir {
        eprintln!(
            "  [qwen3-moe-codes] loading pre-solved codes from {}",
            rd.display()
        );
    }

    let Qwen3MoECompilePlan {
        src,
        opts,
        expert_bits_map,
        n_layers,
        core_mode,
        static_shards,
    } = plan;
    let cfg = src.config();
    let h = cfg.hidden_size;
    let mi = cfg.moe_intermediate_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let qkv_dim = cfg.qkv_dim();
    let hd = cfg.head_dim;

    let mut eff_cfg = cfg.clone();
    eff_cfg.num_hidden_layers = n_layers;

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
                "Qwen3-MoE does not support --weights smoothquant or --smooth-alpha".into(),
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
            calib
                .and_then(|c| c.out_scales.get(proj_name))
                .filter(|v| v.len() == oc)
                .map(Vec::as_slice)
        });
        let fallback_override = calib
            .and_then(|c| c.out_scales.get(proj_name))
            .filter(|v| v.len() == 1 || v.len() == oc)
            .and_then(|v| v.first().copied());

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
            let q = quantize_matrix_strict(&w_f32, oc, ic, bits, calib_key, opts, calib)?;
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

        let emit_batched = opts.prefill_batch > 1 && role != "lm_head";
        let proj_knobs = opts
            .knobs
            .with_act_bits(in_act_bits, out_act_bits)
            .with_o16_headroom_log2(opts.o16_out_headroom.log2());
        let n_shards = static_shards.get(&(layer, role)).ok_or_else(|| {
            EmitError::Other(format!(
                "{proj_name}: missing projection from Qwen3-MoE compile plan"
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
                core_mode: if emit_batched {
                    opts.core_mode
                } else {
                    core_mode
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
            let rep = validate_container(&n40);
            if !rep.is_ok() {
                return Err(EmitError::Other(format!(
                    "subgraph '{shard_name}' failed validation: {:?}",
                    rep.errors().collect::<Vec<_>>()
                )));
            }
            if emit_batched && n40_has_variant_io(&n40) {
                builder.require_feature(FEATURE_VARIANT_IO_V1);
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

    // 2. Compile layers 0..n_layers (every layer is full attention + MoE).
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

        // Fused qkv_proj: rows of q_proj, k_proj, v_proj in that order.
        let qkv_name = format!("layer_{l:02}_qkv_proj");
        let qkv_out_scales: Option<Vec<f32>> = calib.and_then(|c| {
            if let Some(v) = c.out_scales.get(&qkv_name)
                && v.len() == qkv_dim
            {
                return Some(v.clone());
            }
            let qo = c.out_scales.get(&format!("layer_{l:02}_q_proj"))?;
            let ko = c.out_scales.get(&format!("layer_{l:02}_k_proj"))?;
            let vo = c.out_scales.get(&format!("layer_{l:02}_v_proj"))?;
            if qo.len() == q_dim && ko.len() == kv_dim && vo.len() == kv_dim {
                let mut all = Vec::with_capacity(qkv_dim);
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
            &qkv_name,
            "qkv_proj",
            &qkv_name,
            qkv_dim,
            h,
            opts.effective_bits_for(Some(l), "qkv_proj"),
            qkv_out_scales.as_deref(),
            Some(l),
            &|| {
                let qw = src.read_tensor_shaped(
                    &format!("model.layers.{l}.self_attn.q_proj.weight"),
                    &[q_dim, h],
                )?;
                let kw = src.read_tensor_shaped(
                    &format!("model.layers.{l}.self_attn.k_proj.weight"),
                    &[kv_dim, h],
                )?;
                let vw = src.read_tensor_shaped(
                    &format!("model.layers.{l}.self_attn.v_proj.weight"),
                    &[kv_dim, h],
                )?;
                let mut w = Vec::with_capacity(qkv_dim * h);
                w.extend_from_slice(&qw);
                w.extend_from_slice(&kw);
                w.extend_from_slice(&vw);
                Ok(w)
            },
        )?;

        // Per-head Q/K RMSNorm weights (one-centered FP32 [head_dim]).
        let q_norm =
            src.read_tensor_shaped(&format!("model.layers.{l}.self_attn.q_norm.weight"), &[hd])?;
        add_host_fp32(
            &mut builder,
            &mut acc,
            format!("layer_{l:02}_q_norm"),
            vec![hd as u64],
            &q_norm,
        )?;
        let k_norm =
            src.read_tensor_shaped(&format!("model.layers.{l}.self_attn.k_norm.weight"), &[hd])?;
        add_host_fp32(
            &mut builder,
            &mut acc,
            format!("layer_{l:02}_k_norm"),
            vec![hd as u64],
            &k_norm,
        )?;

        let o_name = format!("layer_{l:02}_o_proj");
        compile_static_proj(
            &mut builder,
            &mut acc,
            &o_name,
            "o_proj",
            &o_name,
            h,
            q_dim,
            opts.effective_bits_for(Some(l), "o_proj"),
            None,
            Some(l),
            &|| {
                src.read_tensor_shaped(
                    &format!("model.layers.{l}.self_attn.o_proj.weight"),
                    &[h, q_dim],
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

        // Bias-free router + heterogeneous 4-bank DDR MoE expert banks.
        let router_w = src.read_tensor_shaped(
            &format!("model.layers.{l}.mlp.gate.weight"),
            &[cfg.num_experts, h],
        )?;
        add_host_fp32(
            &mut builder,
            &mut acc,
            format!("layer_{l:02}_moe_router_w"),
            vec![cfg.num_experts as u64, h as u64],
            &router_w,
        )?;

        let default_gu_bits = opts.effective_bits_for(Some(l), "moe_gate_up_proj");
        let default_dn_bits = opts.effective_bits_for(Some(l), "moe_down_proj");
        let (gu_bits_vec, dn_bits_vec) = match expert_bits_map.and_then(|m| m.get(&l)) {
            Some((gb, db)) => (gb.clone(), db.clone()),
            None => (
                vec![default_gu_bits; cfg.num_experts],
                vec![default_dn_bits; cfg.num_experts],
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
            calib,
            ready_codes.bank_dir(l, "gate_up"),
            core_mode,
            |eid| {
                let mut gu = Vec::with_capacity(2 * mi * h);
                for proj in ["gate_proj", "up_proj"] {
                    let name = format!("model.layers.{l}.mlp.experts.{eid}.{proj}.weight");
                    gu.extend_from_slice(&src.read_tensor_shaped(&name, &[mi, h])?);
                }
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
            calib,
            ready_codes.bank_dir(l, "down"),
            core_mode,
            |eid| {
                src.read_tensor_shaped(
                    &format!("model.layers.{l}.mlp.experts.{eid}.down_proj.weight"),
                    &[h, mi],
                )
            },
        )?;

        let moe_meta = MoeLayerMeta {
            version: 1,
            num_experts: cfg.num_experts,
            top_k: cfg.num_experts_per_tok,
            moe_intermediate_size: mi,
            shared_intermediate_size: 0,
            routed_scaling_factor: 1.0,
            norm_topk_prob: cfg.norm_topk_prob,
            scoring: "softmax_top_k".to_string(),
            activation: serde_json::json!({ "kind": "swi_glu" }),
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

    // 3. Final norm + untied lm_head.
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
        &|| src.read_tensor_shaped("lm_head.weight", &[cfg.vocab_size, h]),
    )?;

    // 4. Optional tokenizer, config, generation config, and chat template.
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
        let cfg_bytes = serde_json::to_vec_pretty(&eff_cfg)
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
    if let Some(template) = resolve_chat_template(src)? {
        builder
            .add_chat_template("chat_template.jinja", &template)
            .map_err(|e| EmitError::Other(e.to_string()))?;
    }

    let mut arch = XyloArch::new(ArchFamily::Qwen3MoE);
    arch.model_name = Some(cfg.model_name.clone());
    arch.hidden_size = Some(h as u32);
    arch.intermediate_size = Some(mi as u32);
    arch.vocab_size = Some(cfg.vocab_size as u32);
    arch.num_hidden_layers = Some(n_layers as u32);
    arch.num_attention_heads = Some(cfg.num_attention_heads as u32);
    arch.num_key_value_heads = Some(cfg.num_key_value_heads as u32);
    arch.head_dim = Some(hd as u32);
    arch.max_position_embeddings = Some(cfg.max_position_embeddings as u32);
    arch.rope_theta = Some(cfg.rope_theta);
    arch.rms_norm_eps = Some(f64::from(cfg.rms_norm_eps));
    arch.bos_token_id = cfg.bos_token_id;
    arch.eos_token_ids = cfg.eos_token_ids.clone();
    arch.tie_word_embeddings = false;
    arch.num_experts = Some(cfg.num_experts as u32);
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
    let elements = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| EmitError::Other(format!("{name}: shape {shape:?} overflows")))?;
    let elem_bytes = match entry.dtype.unwrap_or(HostTensorDtype::Fp32) {
        HostTensorDtype::Fp32 => 4,
        HostTensorDtype::Bf16 | HostTensorDtype::Fp16 => 2,
        _ => {
            return Err(EmitError::Other(format!(
                "{name}: expected a floating-point host tensor"
            )));
        }
    };
    let expected_bytes = elements
        .checked_mul(elem_bytes)
        .ok_or_else(|| EmitError::Other(format!("{name}: byte length overflows")))?;
    let raw_len = usize::try_from(entry.raw_len)
        .map_err(|_| EmitError::Other(format!("{name}: raw_len overflows")))?;
    check_shape(name, &[raw_len], &[expected_bytes])?;
    let vals = load_optional_pack_host_tensor(reader, name)?
        .ok_or_else(|| EmitError::Other(format!("host tensor '{name}' missing")))?;
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(EmitError::Other(format!(
            "{name}: host tensor contains non-finite values"
        )));
    }
    Ok(vals)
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

/// Evaluate a compiled `Qwen3MoE` `.n40pack` against its exact FP32 reference across one or
/// more causal token chunks.
pub fn eval_qwen3_moe_n40pack_chunks<S: Qwen3MoEWeightSource>(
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
    if arch.family != ArchFamily::Qwen3MoE || n_layers == 0 || n_layers > cfg.num_hidden_layers {
        return Err(EmitError::Other(
            "pack model or layer count does not match the Qwen3-MoE checkpoint".into(),
        ));
    }
    let config_bytes = read_pack_entry(&reader, "config.json", EntryKind::Config)?;
    let config_json = std::str::from_utf8(&config_bytes)
        .map_err(|e| EmitError::Other(format!("pack config.json: {e}")))?;
    let packed_cfg = Qwen3MoEConfig::from_hf_config_str(config_json, &cfg.model_name)?;
    let dimensions = |c: &Qwen3MoEConfig| {
        [
            c.hidden_size,
            c.moe_intermediate_size,
            c.num_attention_heads,
            c.num_key_value_heads,
            c.head_dim,
            c.num_experts,
            c.num_experts_per_tok,
            c.vocab_size,
        ]
    };
    if dimensions(&packed_cfg) != dimensions(cfg)
        || packed_cfg.num_hidden_layers < n_layers
        || packed_cfg.num_hidden_layers > cfg.num_hidden_layers
        || packed_cfg.rope_theta != cfg.rope_theta
        || packed_cfg.rms_norm_eps != cfg.rms_norm_eps
        || packed_cfg.norm_topk_prob != cfg.norm_topk_prob
        || packed_cfg.tie_word_embeddings != cfg.tie_word_embeddings
    {
        return Err(EmitError::Other(
            "pack config.json does not match the Qwen3-MoE checkpoint".into(),
        ));
    }

    let h = cfg.hidden_size;
    let mi = cfg.moe_intermediate_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let qkv_dim = cfg.qkv_dim();
    let hd = cfg.head_dim;
    let eps = cfg.rms_norm_eps;

    let has_entry = |name: &str| reader.manifest.find_entry(name).is_some();
    let mut expected_entries = BTreeSet::from(["config.json".to_string()]);
    for (opt_name, opt_kind) in [
        ("tokenizer.json", EntryKind::Tokenizer),
        ("generation_config.json", EntryKind::Config),
        ("chat_template.jinja", EntryKind::ChatTemplate),
    ] {
        if has_entry(opt_name) {
            pack_entry(&reader, opt_name, opt_kind)?;
            expected_entries.insert(opt_name.to_string());
        }
    }

    let hadamard_blk = load_pack_hadamard_max_block(&reader)?;
    if has_entry("hadamard_max_block") {
        let value = pack_floats(&reader, "hadamard_max_block", &[1])?[0];
        if value.fract() != 0.0 {
            return Err(EmitError::Other(
                "hadamard_max_block must be an integer".into(),
            ));
        }
        expected_entries.insert("hadamard_max_block".to_string());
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
    expected_entries.insert("embed_tokens".to_string());
    let token_ids = || chunks.iter().flat_map(|c| c.iter().copied());
    let mut h_sim: Vec<Vec<f32>> = if emb_meta.dtype == Some(HostTensorDtype::Q8) {
        let emb_raw = read_pack_entry(&reader, "embed_tokens", EntryKind::HostTensor)?;
        check_shape("embed_tokens", &[emb_raw.len()], &[cfg.vocab_size * h])?;
        let scales = pack_floats(&reader, "embed_tokens_scales", &[cfg.vocab_size])?;
        expected_entries.insert("embed_tokens_scales".to_string());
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
    let mut projection_entries = BTreeSet::new();
    let mut run_proj = |base: &str, k, n, xs: &[Vec<f32>]| -> Result<Vec<Vec<f32>>> {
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
        let mut outputs = 0usize;
        for name in names {
            let (n40, oc, _) = read_projection(&reader, &name, k)?;
            projection_entries.insert(name.clone());
            outputs = outputs
                .checked_add(oc)
                .ok_or_else(|| EmitError::Other(format!("{base}: shard output count overflow")))?;
            let cached = CachedNpu40Linear::from_n40(&n40)
                .map_err(|e| EmitError::Other(format!("{name}: {e}")))?;
            shards.push(SimShard::Fast(cached));
        }
        check_shape(base, &[outputs], &[n])?;
        run_shards_batch(&shards, xs)
    };

    for l in 0..n_layers {
        let in_ln_name = format!("layer_{l:02}_input_layernorm");
        let in_ln = pack_floats(&reader, &in_ln_name, &[h])?;
        expected_entries.insert(in_ln_name);
        let mut xns: Vec<Vec<f32>> = h_sim
            .iter()
            .map(|hv| rms_norm_f32(hv, &in_ln, eps))
            .collect();
        if hadamard_blk > 1 {
            for x in &mut xns {
                fwht_blocks_inplace(x, hadamard_blk);
            }
        }

        let qkvs = run_proj(&format!("layer_{l:02}_qkv_proj"), h, qkv_dim, &xns)?;
        let q_norm_name = format!("layer_{l:02}_q_norm");
        let k_norm_name = format!("layer_{l:02}_k_norm");
        let q_norm = pack_floats(&reader, &q_norm_name, &[hd])?;
        let k_norm = pack_floats(&reader, &k_norm_name, &[hd])?;
        expected_entries.insert(q_norm_name);
        expected_entries.insert(k_norm_name);

        let mut q_raws = Vec::with_capacity(total_tok);
        let mut k_raws = Vec::with_capacity(total_tok);
        let mut v_raws = Vec::with_capacity(total_tok);
        for row in qkvs {
            q_raws.push(row[..q_dim].to_vec());
            k_raws.push(row[q_dim..q_dim + kv_dim].to_vec());
            v_raws.push(row[q_dim + kv_dim..q_dim + 2 * kv_dim].to_vec());
        }
        let mut attns = attention_chunks(
            cfg,
            &chunk_lens,
            [&q_raws, &k_raws, &v_raws],
            [&q_norm, &k_norm],
        );
        if hadamard_blk > 1 {
            for row in &mut attns {
                fwht_blocks_inplace(row, hadamard_blk);
            }
        }

        let os = run_proj(&format!("layer_{l:02}_o_proj"), q_dim, h, &attns)?;
        for (hv, ov) in h_sim.iter_mut().zip(os.iter()) {
            for (a, &b) in hv.iter_mut().zip(ov.iter()) {
                *a += b;
            }
        }

        let post_ln_name = format!("layer_{l:02}_post_attention_layernorm");
        let post_ln = pack_floats(&reader, &post_ln_name, &[h])?;
        expected_entries.insert(post_ln_name);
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
            &[cfg.num_experts, cfg.num_experts_per_tok, mi, 0],
        )?;
        if meta.version != 1
            || meta.scoring != "softmax_top_k"
            || meta.activation != serde_json::json!({ "kind": "swi_glu" })
            || meta.routed_scaling_factor != 1.0
            || meta.norm_topk_prob != cfg.norm_topk_prob
        {
            return Err(EmitError::Other(format!(
                "{meta_name}: unsupported version, scoring or activation, or routing does not match the checkpoint"
            )));
        }
        expected_entries.insert(meta_name);
        for bank in [&meta.up_bank, &meta.down_bank] {
            for g in &bank.groups {
                expected_entries.insert(g.template_n40.clone());
                for ename in g.weg_entries.iter().flatten() {
                    expected_entries.insert(ename.clone());
                }
                expected_entries.insert(g.prm_entry.clone());
                expected_entries.insert(g.out_scales_entry.clone());
                expected_entries.insert(g.max_w_l2_entry.clone());
            }
        }

        let router_name = format!("layer_{l:02}_moe_router_w");
        let router_w = pack_floats(&reader, &router_name, &[meta.num_experts, h])?;
        expected_entries.insert(router_name);

        let up_experts = load_expert_bank(&reader, &meta.up_bank, [h, 2 * mi], meta.num_experts)?;
        let dn_experts = load_expert_bank(&reader, &meta.down_bank, [mi, h], meta.num_experts)?;
        let mut moe_outs = vec![vec![0.0f32; h]; total_tok];

        for ((xn_raw, xn_rot), out_row) in
            xn2_raw.iter().zip(xn2_rot.iter()).zip(moe_outs.iter_mut())
        {
            let routed = route_qwen3_moe_token_f32(
                xn_raw,
                &router_w,
                meta.num_experts,
                meta.top_k,
                meta.norm_topk_prob,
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
        for (hv, mo) in h_sim.iter_mut().zip(moe_outs.iter()) {
            for (a, &b) in hv.iter_mut().zip(mo.iter()) {
                *a += b;
            }
        }
    }

    let final_norm = pack_floats(&reader, "final_norm", &[h])?;
    expected_entries.insert("final_norm".to_string());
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

    for entry in &reader.manifest.entries {
        if !expected_entries.contains(&entry.name) && !projection_entries.contains(&entry.name) {
            return Err(EmitError::Other(format!(
                "unexpected Qwen3-MoE pack entry '{}'",
                entry.name
            )));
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::{BufWriter, Write};
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::llm::parse_bits_map;
    use n40c_ext::{CompressionKind, FEATURE_A16_S8S8_V1, FEATURE_W6_PLANES_V1};
    use n40c_quant::quantize_per_channel_mse;
    use n40c_target::Npu40GemmIsaKnobs;
    use serde_json::json;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicUsize = AtomicUsize::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("n40c_qwen3_moe_{tag}_{}_{id}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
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

    struct CountingQwen3Source {
        inner: SyntheticQwen3MoEModel,
        reads: AtomicUsize,
    }

    impl Qwen3MoEWeightSource for CountingQwen3Source {
        fn config(&self) -> &Qwen3MoEConfig {
            self.inner.config()
        }

        fn tensor_shape(&self, name: &str) -> Option<&[usize]> {
            self.inner.tensor_shape(name)
        }

        fn tensor_names(&self) -> Vec<&str> {
            self.inner.tensor_names()
        }

        fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            self.inner.read_tensor_f32(name)
        }

        fn read_optional_file(&self, filename: &str) -> Result<Option<Vec<u8>>> {
            self.inner.read_optional_file(filename)
        }
    }

    fn write_safetensors_checkpoint(dir: &Path, model: &SyntheticQwen3MoEModel) {
        let config = serde_json::to_vec(&model.config).unwrap();
        std::fs::write(dir.join("config.json"), &config).unwrap();

        let mut header = BTreeMap::new();
        let mut payload = Vec::new();
        for (name, (shape, data)) in &model.tensors {
            let start = payload.len();
            payload.extend_from_slice(&f32_slice_to_le_bytes(data));
            header.insert(
                name.clone(),
                json!({"shape": shape, "dtype": "F32", "data_offsets": [start, payload.len()]}),
            );
        }
        let mut header_bytes = serde_json::to_vec(&header).unwrap();
        header_bytes.resize(header_bytes.len().next_multiple_of(8), b' ');
        let mut file = BufWriter::new(File::create(dir.join("model.safetensors")).unwrap());
        file.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header_bytes).unwrap();
        file.write_all(&payload).unwrap();
        file.flush().unwrap();
    }

    #[test]
    fn parses_real_qwen3_30b_a3b_and_instruct_2507_configs_and_refuses_unsupported() {
        let base_cfg = r#"{
            "architectures": ["Qwen3MoeForCausalLM"],
            "attention_bias": false,
            "attention_dropout": 0.0,
            "bos_token_id": 151643,
            "decoder_sparse_step": 1,
            "eos_token_id": 151645,
            "head_dim": 128,
            "hidden_act": "silu",
            "hidden_size": 2048,
            "initializer_range": 0.02,
            "intermediate_size": 6144,
            "max_position_embeddings": 40960,
            "max_window_layers": 48,
            "mlp_only_layers": [],
            "model_type": "qwen3_moe",
            "moe_intermediate_size": 768,
            "norm_topk_prob": true,
            "num_attention_heads": 32,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "num_hidden_layers": 48,
            "num_key_value_heads": 4,
            "output_router_logits": false,
            "rms_norm_eps": 1e-06,
            "rope_scaling": null,
            "rope_theta": 1000000.0,
            "router_aux_loss_coef": 0.001,
            "sliding_window": null,
            "tie_word_embeddings": false,
            "torch_dtype": "bfloat16",
            "transformers_version": "4.51.0",
            "use_cache": true,
            "use_sliding_window": false,
            "vocab_size": 151936
        }"#;
        let cfg = Qwen3MoEConfig::from_hf_config_str(base_cfg, "Qwen3-30B-A3B").unwrap();
        assert_eq!(cfg.model_name, "Qwen3-30B-A3B");
        assert_eq!(cfg.hidden_size, 2048usize);
        assert_eq!(cfg.moe_intermediate_size, 768usize);
        assert_eq!(cfg.num_hidden_layers, 48usize);
        assert_eq!(cfg.num_attention_heads, 32usize);
        assert_eq!(cfg.num_key_value_heads, 4usize);
        assert_eq!(cfg.head_dim, 128usize);
        assert_eq!(cfg.q_dim(), 4096usize);
        assert_eq!(cfg.kv_dim(), 512usize);
        assert_eq!(cfg.qkv_dim(), 5120usize);
        assert_eq!(cfg.num_experts, 128usize);
        assert_eq!(cfg.num_experts_per_tok, 8usize);
        assert!(cfg.norm_topk_prob);
        assert_eq!(cfg.vocab_size, 151_936usize);
        assert_eq!(cfg.max_position_embeddings, 40_960usize);
        assert!((cfg.rope_theta - 1_000_000.0f64).abs() < 1e-6f64);
        assert_eq!(cfg.bos_token_id, Some(151_643u32));
        assert_eq!(cfg.eos_token_ids, vec![151_645u32]);
        assert!(!cfg.tie_word_embeddings);

        let instruct_cfg = base_cfg
            .replace("40960", "262144")
            .replace("1000000.0", "10000000");
        let instruct =
            Qwen3MoEConfig::from_hf_config_str(&instruct_cfg, "Qwen3-30B-A3B-Instruct-2507")
                .unwrap();
        assert_eq!(instruct.max_position_embeddings, 262_144usize);
        assert!((instruct.rope_theta - 10_000_000.0f64).abs() < 1e-6f64);

        for (from, to) in [
            ("\"mlp_only_layers\": []", "\"mlp_only_layers\": [0]"),
            ("\"decoder_sparse_step\": 1", "\"decoder_sparse_step\": 2"),
            (
                "\"use_sliding_window\": false",
                "\"use_sliding_window\": true",
            ),
            ("\"sliding_window\": null", "\"sliding_window\": 4096"),
            (
                "\"rope_scaling\": null",
                "\"rope_scaling\": {\"type\": \"yarn\", \"factor\": 4.0}",
            ),
            ("\"attention_bias\": false", "\"attention_bias\": true"),
            ("\"hidden_act\": \"silu\"", "\"hidden_act\": \"gelu\""),
            (
                "\"tie_word_embeddings\": false",
                "\"tie_word_embeddings\": true",
            ),
            ("\"norm_topk_prob\": true", "\"norm_topk_prob\": false"),
            ("\"num_experts_per_tok\": 8", "\"num_experts_per_tok\": 129"),
            ("\"rms_norm_eps\": 1e-06", "\"rms_norm_eps\": \"bad\""),
            ("\"model_type\": \"qwen3_moe\"", "\"model_type\": 42"),
        ] {
            let bad = base_cfg.replace(from, to);
            assert!(
                Qwen3MoEConfig::from_hf_config_str(&bad, "bad").is_err(),
                "expected refusal for {to}"
            );
        }

        // Additional unsupported config values and size-overflow checks.
        let mut parsed: Value = serde_json::from_str(base_cfg).unwrap();
        for mutate in [
            |v: &mut Value| v["mlp_bias"] = json!(true),
            |v: &mut Value| v["rope_parameters"] = json!("invalid"),
            |v: &mut Value| v["rope_parameters"] = json!({"rope_type": "yarn"}),
            |v: &mut Value| v["rope_parameters"] = json!({"partial_rotary_factor": 0.5}),
            |v: &mut Value| v["shared_expert_intermediate_size"] = json!(512),
            |v: &mut Value| v["layer_types"] = json!(vec!["sliding_attention"; 48]),
            |v: &mut Value| {
                v.as_object_mut().unwrap().remove("head_dim");
                v["hidden_size"] = json!(2050);
            },
            |v: &mut Value| v["vocab_size"] = json!(u64::from(u32::MAX) + 1),
            |v: &mut Value| {
                v["hidden_size"] = json!(2_000_000_000u64);
                v["vocab_size"] = json!(2_000_000_000u64);
            },
        ] {
            let mut bad = parsed.clone();
            mutate(&mut bad);
            assert!(
                Qwen3MoEConfig::from_hf_config_str(&bad.to_string(), "bad").is_err(),
                "expected refusal for {bad}"
            );
        }
        parsed["rope_parameters"] = json!({"rope_type": "default", "rope_theta": 12345.0});
        parsed.as_object_mut().unwrap().remove("rope_theta");
        let nested_rope =
            Qwen3MoEConfig::from_hf_config_str(&parsed.to_string(), "nested").unwrap();
        assert_eq!(nested_rope.rope_theta, 12345.0);

        let tmp = TempDir::new("cfg");
        let moe_path = tmp.path().join("qwen3_moe.json");
        let dense_path = tmp.path().join("qwen3_dense.json");
        std::fs::write(&moe_path, base_cfg).unwrap();
        std::fs::write(&dense_path, r#"{"model_type":"qwen3"}"#).unwrap();
        assert!(is_qwen3_moe_config_json(&moe_path));
        assert!(!is_qwen3_moe_config_json(&dense_path));
    }

    #[test]
    fn qwen3_moe_router_applies_full_softmax_then_topk_normalized() {
        let x: [f32; 2] = [1.0f32, 0.0f32];
        let router_w: [f32; 8] = [
            0.5f32, 0.0f32, 2.0f32, 0.0f32, 1.0f32, 0.0f32, -1.0f32, 0.0f32,
        ];
        let routed = route_qwen3_moe_token_f32(&x, &router_w, 4usize, 2usize, true);
        assert_eq!(routed.len(), 2usize);
        assert_eq!(routed[0].0, 1usize);
        assert_eq!(routed[1].0, 2usize);
        let sum_w = routed[0].1 + routed[1].1;
        assert!((sum_w - 1.0f32).abs() < 1e-6f32);
        let e2 = 2.0f32.p_exp();
        let e1 = 1.0f32.p_exp();
        let want0 = e2 / (e2 + e1);
        assert!((routed[0].1 - want0).abs() < 1e-6f32);
    }

    #[test]
    fn qwen3_moe_synthetic_interface_entries_and_eval_matches_fp32() {
        let cfg = Qwen3MoEConfig::synthetic_tiny();
        let mut model = SyntheticQwen3MoEModel::generate(cfg.clone(), 0x0330_A3B0u64);
        model.optional_files.insert(
            "tokenizer.json".to_string(),
            br#"{"model":{"vocab":{}}}"#.to_vec(),
        );
        model.optional_files.insert(
            "generation_config.json".to_string(),
            br#"{"eos_token_id":151645}"#.to_vec(),
        );
        let expected_tpl = "<|im_start|>user\n{{ content }}<|im_end|>\n";
        model.optional_files.insert(
            "tokenizer_config.json".to_string(),
            json!({"chat_template": expected_tpl})
                .to_string()
                .into_bytes(),
        );

        let tokens: [usize; 6] = [3usize, 11usize, 29usize, 47usize, 71usize, 103usize];
        let calib =
            calibrate_qwen3_moe_fp32_chunks_rot(&model, &[&tokens[..]], None, false, 64usize)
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
            bits: 8u8,
            lm_head_bits: 8u8,
            core_mode: CoreMode::Global8,
            oc_shards: 1usize,
            fuse_qkv_mlp: true,
            n40_version: 8u16,
            hadamard_max_block: 64usize,
            bits_map,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16u8, 16u8),
            ..Default::default()
        };
        let (pack, summary) =
            compile_qwen3_moe_to_n40pack_calibrated(&model, &opts, Some(&calib)).unwrap();
        assert_eq!(summary.layers_compiled, 2usize);

        let reader = N40PackReader::parse(&pack).unwrap();
        N40PackValidator::verify_all(&reader).unwrap();
        let arch = reader.manifest.xylo_ext.xylo_arch.as_ref().unwrap();
        assert_eq!(arch.family, ArchFamily::Qwen3MoE);
        assert_eq!(serde_json::to_string(&arch.family).unwrap(), "\"Qwen3MoE\"");
        assert_eq!(arch.num_hidden_layers, Some(2u32));
        assert_eq!(arch.num_experts, Some(6u32));
        assert_eq!(arch.num_experts_per_tok, Some(2u32));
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

        for l in 0..2usize {
            expected_names.insert(format!("layer_{l:02}_input_layernorm"));
            expected_names.insert(format!("layer_{l:02}_qkv_proj.n40"));
            expected_names.insert(format!("layer_{l:02}_q_norm"));
            expected_names.insert(format!("layer_{l:02}_k_norm"));
            expected_names.insert(format!("layer_{l:02}_o_proj.n40"));
            expected_names.insert(format!("layer_{l:02}_post_attention_layernorm"));
            expected_names.insert(format!("layer_{l:02}_moe_router_w"));
            expected_names.insert(format!("layer_{l:02}_moe_meta.json"));

            let meta_raw = reader
                .read_entry(&format!("layer_{l:02}_moe_meta.json"))
                .unwrap();
            let meta: MoeLayerMeta = serde_json::from_slice(&meta_raw).unwrap();
            assert_eq!(meta.num_experts, 6usize);
            assert_eq!(meta.top_k, 2usize);
            assert_eq!(meta.moe_intermediate_size, 256usize);
            assert_eq!(meta.shared_intermediate_size, 0usize);
            assert!((meta.routed_scaling_factor - 1.0f32).abs() < 1e-6f32);
            assert!(meta.norm_topk_prob);
            assert_eq!(meta.scoring, "softmax_top_k");
            assert_eq!(meta.activation, json!({ "kind": "swi_glu" }));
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

        let check_fp32 = |name: &str, want: &[u64]| {
            let ent = reader
                .manifest
                .find_entry(name)
                .unwrap_or_else(|| panic!("missing {name}"));
            assert_eq!(ent.dtype, Some(HostTensorDtype::Fp32), "{name}");
            assert_eq!(ent.shape, want, "{name}");
        };
        check_fp32("layer_00_input_layernorm", &[256u64]);
        check_fp32("layer_00_q_norm", &[64u64]);
        check_fp32("layer_00_k_norm", &[64u64]);
        check_fp32("layer_00_post_attention_layernorm", &[256u64]);
        check_fp32("layer_00_moe_router_w", &[6u64, 256u64]);
        check_fp32("final_norm", &[256u64]);

        let tpl_entry = reader.manifest.find_entry("chat_template.jinja").unwrap();
        assert_eq!(tpl_entry.kind, EntryKind::ChatTemplate);
        assert_eq!(
            String::from_utf8(reader.read_entry("chat_template.jinja").unwrap()).unwrap(),
            expected_tpl
        );
        assert_eq!(
            reader
                .manifest
                .find_entry("generation_config.json")
                .unwrap()
                .kind,
            EntryKind::Config
        );

        let eval = eval_qwen3_moe_n40pack_chunks(&model, &pack, &[&tokens[..]]).unwrap();
        assert!(
            eval.mean_logit_cosine > 0.93f64,
            "Qwen3-MoE synthetic eval cosine too low: {:.6}",
            eval.mean_logit_cosine
        );

        // Verify max_layers compiles a 1-layer prefix and evaluates against the 1-layer FP32 pass.
        let mut opts_1l = opts.clone();
        opts_1l.max_layers = Some(1usize);
        let (pack_1l, sum_1l) =
            compile_qwen3_moe_to_n40pack_calibrated(&model, &opts_1l, Some(&calib)).unwrap();
        assert_eq!(sum_1l.layers_compiled, 1usize);
        let reader_1l = N40PackReader::parse(&pack_1l).unwrap();
        assert!(
            reader_1l
                .manifest
                .find_entry("layer_01_qkv_proj.n40")
                .is_none()
        );
        let eval_1l = eval_qwen3_moe_n40pack_chunks(&model, &pack_1l, &[&tokens[..]]).unwrap();
        assert!(
            eval_1l.mean_logit_cosine > 0.93f64,
            "Qwen3-MoE 1-layer eval cosine too low: {:.6}",
            eval_1l.mean_logit_cosine
        );
    }

    #[test]
    fn qwen3_moe_ready_codes_w2_w4_w6_experts_and_strict_mode() {
        let cfg = Qwen3MoEConfig::synthetic_tiny();
        let model = SyntheticQwen3MoEModel::generate(cfg.clone(), 0x0330_0246u64);
        let tokens: [usize; 6] = [5usize, 17usize, 31usize, 59usize, 89usize, 113usize];
        let calib =
            calibrate_qwen3_moe_fp32_chunks_rot(&model, &[&tokens[..]], None, false, 64usize)
                .unwrap();

        let tmp = TempDir::new("codes");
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
        std::fs::write(tmp.path().join("out_scales.bin"), &os_buf).unwrap();

        // Heterogeneous 2-, 4-, and 6-bit expert plans per layer and per matrix.
        let gu_plan: [u8; 6] = [2u8, 2u8, 4u8, 4u8, 6u8, 6u8];
        let dn_plan: [u8; 6] = [6u8, 4u8, 2u8, 6u8, 4u8, 2u8];
        std::fs::write(
            tmp.path().join("bit_plan.json"),
            json!({
                "0": {"gate_up": gu_plan, "down": dn_plan},
                "1": {"gate_up": gu_plan, "down": dn_plan}
            })
            .to_string(),
        )
        .unwrap();

        let pack_ready_codes = |qdata: &[i8], scales: &[f32], bits: u8, dst: &mut Vec<u8>| {
            match bits {
                2u8 => {
                    for ch in qdata.as_chunks::<4>().0 {
                        let b = ((ch[0] + 2i8) as u8)
                            | (((ch[1] + 2i8) as u8) << 2u8)
                            | (((ch[2] + 2i8) as u8) << 4u8)
                            | (((ch[3] + 2i8) as u8) << 6u8);
                        dst.push(b);
                    }
                }
                4u8 => {
                    for ch in qdata.as_chunks::<2>().0 {
                        let b = ((ch[0] as u8) & 0x0fu8) | (((ch[1] as u8) & 0x0fu8) << 4u8);
                        dst.push(b);
                    }
                }
                _ => dst.extend(qdata.iter().map(|&c| c as u8)),
            }
            dst.extend_from_slice(&f32_slice_to_le_bytes(scales));
        };

        for l in 0..cfg.num_hidden_layers {
            for (tag, plan, oc_b, ic_b) in [
                ("gate_up", &gu_plan[..], 512usize, 256usize),
                ("down", &dn_plan[..], 256usize, 256usize),
            ] {
                let mut blob = Vec::new();
                let mut entries = Vec::new();
                for (e, &bits) in plan.iter().enumerate() {
                    let off = blob.len() as u64;
                    let (gw, uw, dw) = model.read_expert_weights(l, e).unwrap();
                    let mut w = if tag == "gate_up" {
                        let mut gu = Vec::with_capacity(oc_b * ic_b);
                        gu.extend_from_slice(&gw);
                        gu.extend_from_slice(&uw);
                        gu
                    } else {
                        dw
                    };
                    w.chunks_mut(ic_b)
                        .for_each(|row| fwht_blocks_inplace(row, 64usize));
                    let qw = quantize_per_channel_mse(&w, oc_b, ic_b, bits);
                    pack_ready_codes(&qw.qdata, &qw.scales, bits, &mut blob);
                    entries.push(json!({"offset": off, "bits": bits}));
                }
                std::fs::write(tmp.path().join(format!("layer_{l:02}_{tag}.q")), &blob).unwrap();
                std::fs::write(
                    tmp.path().join(format!("layer_{l:02}_{tag}.json")),
                    json!({"oc": oc_b, "ic": ic_b, "experts": entries}).to_string(),
                )
                .unwrap();
            }
        }

        // Also provide one ready static matrix (lm_head at W8).
        let mut lm_w = model
            .read_tensor_shaped("lm_head.weight", &[256usize, 256usize])
            .unwrap();
        lm_w.chunks_mut(256usize)
            .for_each(|row| fwht_blocks_inplace(row, 64usize));
        let lm_qw = quantize_per_channel_mse(&lm_w, 256usize, 256usize, 8u8);
        let mut lm_blob = Vec::new();
        pack_ready_codes(&lm_qw.qdata, &lm_qw.scales, 8u8, &mut lm_blob);
        std::fs::write(tmp.path().join("static/lm_head.q"), &lm_blob).unwrap();
        std::fs::write(
            tmp.path().join("static/lm_head.json"),
            json!({"oc": 256usize, "ic": 256usize, "bits": 8u8}).to_string(),
        )
        .unwrap();

        let opts = CompileLlmOptions {
            bits: 8u8,
            lm_head_bits: 8u8,
            core_mode: CoreMode::Global8,
            oc_shards: 1usize,
            fuse_qkv_mlp: true,
            n40_version: 8u16,
            hadamard_max_block: 64usize,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16u8, 16u8),
            ..Default::default()
        };
        let (pack, _sum) =
            compile_qwen3_moe_with_ready_dir(&model, &opts, None, None, Some(tmp.path()), false)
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

        let xq = reader
            .manifest
            .xylo_ext
            .xylo_quant
            .as_ref()
            .expect("xylo_quant");
        let expected_w6 = Some(W6PlanesMeta {
            k: 256,
            factor: NPU40_W6_PLANE_FACTOR as u32,
            a16_code_max: NPU40_W6_A16_CODE_MAX as u32,
        });
        let find_q = |name: &str| {
            xq.layers
                .iter()
                .find(|l| l.name == name)
                .unwrap_or_else(|| panic!("missing LayerQuantMeta '{name}'"))
        };
        assert_eq!(find_q("layer_00_moe_gate_up_g0").weight_bits, 2);
        assert_eq!(find_q("layer_00_moe_gate_up_g0").w6_planes, None);
        assert_eq!(find_q("layer_00_moe_gate_up_g1").weight_bits, 4);
        assert_eq!(find_q("layer_00_moe_gate_up_g1").w6_planes, None);
        assert_eq!(find_q("layer_00_moe_gate_up_g2").weight_bits, 6);
        assert_eq!(find_q("layer_00_moe_gate_up_g2").w6_planes, expected_w6);
        assert_eq!(find_q("layer_00_moe_down_g0").weight_bits, 6);
        assert_eq!(find_q("layer_00_moe_down_g0").w6_planes, expected_w6);
        assert_eq!(find_q("layer_00_moe_down_g1").weight_bits, 4);
        assert_eq!(find_q("layer_00_moe_down_g1").w6_planes, None);
        assert_eq!(find_q("layer_00_moe_down_g2").weight_bits, 2);
        assert_eq!(find_q("layer_00_moe_down_g2").w6_planes, None);

        for l in 0..cfg.num_hidden_layers {
            let meta_raw = reader
                .read_entry(&format!("layer_{l:02}_moe_meta.json"))
                .unwrap();
            let meta: MoeLayerMeta = serde_json::from_slice(&meta_raw).unwrap();
            let up_bits: Vec<u8> = meta.up_bank.groups.iter().map(|g| g.bits).collect();
            let up_ids: Vec<Vec<usize>> = meta
                .up_bank
                .groups
                .iter()
                .map(|g| g.expert_ids.clone())
                .collect();
            assert_eq!(up_bits, vec![2u8, 4u8, 6u8]);
            assert_eq!(
                up_ids,
                vec![
                    vec![0usize, 1usize],
                    vec![2usize, 3usize],
                    vec![4usize, 5usize],
                ]
            );
            let dn_bits: Vec<u8> = meta.down_bank.groups.iter().map(|g| g.bits).collect();
            let dn_ids: Vec<Vec<usize>> = meta
                .down_bank
                .groups
                .iter()
                .map(|g| g.expert_ids.clone())
                .collect();
            assert_eq!(dn_bits, vec![6u8, 4u8, 2u8]);
            assert_eq!(
                dn_ids,
                vec![
                    vec![0usize, 3usize],
                    vec![1usize, 4usize],
                    vec![2usize, 5usize],
                ]
            );
        }

        let eval = eval_qwen3_moe_n40pack_chunks(&model, &pack, &[&tokens[..]]).unwrap();
        assert!(
            eval.mean_logit_cosine > 0.93f64,
            "Qwen3-MoE W2/W4/W6 ready-codes eval cosine too low: {:.6}",
            eval.mean_logit_cosine
        );

        // QWEN4_CODES_STRICT must reject missing static codes before reading any tensor.
        let counting = CountingQwen3Source {
            inner: model,
            reads: AtomicUsize::new(0),
        };
        let err =
            compile_qwen3_moe_with_ready_dir(&counting, &opts, None, None, Some(tmp.path()), true)
                .unwrap_err();
        assert!(err.to_string().contains("layer_00_qkv_proj"), "{err}");
        assert_eq!(counting.reads.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn refuses_unsupported_options_and_invalid_plans() {
        let model = SyntheticQwen3MoEModel::generate(Qwen3MoEConfig::synthetic_tiny(), 23);
        let check =
            |opts: CompileLlmOptions, expert_bits: Option<&Qwen3MoEExpertBitsMap>, pat: &str| {
                let err = validate_qwen3_moe_plan(&model, &opts, expert_bits)
                    .err()
                    .unwrap_or_else(|| panic!("expected error matching '{pat}'"));
                assert!(err.to_string().contains(pat), "{err}");
            };

        check(
            CompileLlmOptions {
                n40_version: 6,
                ..Default::default()
            },
            None,
            "--n40-version",
        );
        check(
            CompileLlmOptions {
                max_layers: Some(0),
                ..Default::default()
            },
            None,
            "--max-layers",
        );
        check(
            CompileLlmOptions {
                prefill_batch: 1,
                ..Default::default()
            },
            None,
            "--prefill-batch",
        );
        check(
            CompileLlmOptions {
                prefill_batch: 2048,
                ..Default::default()
            },
            None,
            "--prefill-batch",
        );
        check(
            CompileLlmOptions {
                prefill_batch: 32,
                prefill_rows: BTreeMap::from([("qkv_proj".to_string(), 16)]),
                ..Default::default()
            },
            None,
            "--prefill-rows",
        );
        check(
            CompileLlmOptions {
                weight_method: WeightQuantMethod::SmoothQuant { alpha: 0.5 },
                ..Default::default()
            },
            None,
            "smoothquant",
        );
        check(
            CompileLlmOptions {
                smooth_alpha: Some(0.5),
                ..Default::default()
            },
            None,
            "--smooth-alpha",
        );
        check(
            CompileLlmOptions {
                calib_prior_lambda: Some(1.0),
                ..Default::default()
            },
            None,
            "--imatrix",
        );
        check(
            CompileLlmOptions {
                core_mode: CoreMode::Multi,
                ..Default::default()
            },
            None,
            "--core-mode",
        );
        check(
            CompileLlmOptions {
                decode_global4: true,
                core_mode: CoreMode::Single,
                ..Default::default()
            },
            None,
            "--decode-global4",
        );
        check(
            CompileLlmOptions {
                weight_method: WeightQuantMethod::Gptq {
                    damp_percent: -0.01,
                    actorder: true,
                    block_size: 128,
                },
                ..Default::default()
            },
            None,
            "damping",
        );
        check(
            CompileLlmOptions {
                hadamard_max_block: 3,
                ..Default::default()
            },
            None,
            "--hadamard-block",
        );
        check(
            CompileLlmOptions {
                bits: 6,
                ..Default::default()
            },
            None,
            "W6 requires 16-bit input activations",
        );

        let split_qkv = CompileLlmOptions {
            fuse_qkv_mlp: false,
            bits_map: parse_bits_map(
                r#"{"rules": [{"layers": "*", "role": "q_proj", "bits": 8}]}"#,
                2,
            )
            .unwrap(),
            ..Default::default()
        };
        check(split_qkv, None, "fused qkv_proj");

        let mut oob_expert_bits = Qwen3MoEExpertBitsMap::new();
        oob_expert_bits.insert(2, (vec![4; 6], vec![4; 6]));
        check(
            CompileLlmOptions::default(),
            Some(&oob_expert_bits),
            "expert_bits_map layer 2",
        );

        let mut beyond_max_layers = Qwen3MoEExpertBitsMap::new();
        beyond_max_layers.insert(1, (vec![4; 6], vec![4; 6]));
        check(
            CompileLlmOptions {
                max_layers: Some(1),
                ..Default::default()
            },
            Some(&beyond_max_layers),
            "expert_bits_map layer 1",
        );

        let mut bad_width = Qwen3MoEExpertBitsMap::new();
        bad_width.insert(0, (vec![3; 6], vec![4; 6]));
        check(
            CompileLlmOptions::default(),
            Some(&bad_width),
            "unsupported weight bitwidth 3",
        );
    }

    #[test]
    fn refuses_missing_superfluous_and_wrong_shape_checkpoint_tensors() {
        let base = SyntheticQwen3MoEModel::generate(Qwen3MoEConfig::synthetic_tiny(), 31);

        // Wrong shape.
        let mut wrong_shape =
            SyntheticQwen3MoEModel::generate(Qwen3MoEConfig::synthetic_tiny(), 31);
        let qnorm = "model.layers.0.self_attn.q_norm.weight";
        wrong_shape
            .tensors
            .insert(qnorm.into(), (vec![1, 64], vec![1.0; 64]));
        let counting = CountingQwen3Source {
            inner: wrong_shape,
            reads: AtomicUsize::new(0),
        };
        let err = validate_qwen3_moe_plan(&counting, &CompileLlmOptions::default(), None)
            .err()
            .expect("wrong shape must fail");
        assert!(err.to_string().contains(qnorm), "{err}");
        assert_eq!(counting.reads.load(Ordering::Relaxed), 0);

        // Missing required tensor.
        let mut missing = SyntheticQwen3MoEModel::generate(Qwen3MoEConfig::synthetic_tiny(), 31);
        let missing_key = "model.layers.1.mlp.experts.5.down_proj.weight";
        missing.tensors.remove(missing_key);
        let err = validate_qwen3_moe_plan(&missing, &CompileLlmOptions::default(), None)
            .err()
            .expect("missing tensor must fail");
        assert!(err.to_string().contains(missing_key), "{err}");

        // Superfluous tensor (e.g. attention bias or shared expert).
        for extra in [
            "model.layers.0.self_attn.q_proj.bias",
            "model.layers.0.mlp.shared_expert.gate_proj.weight",
            "model.layers.0.mlp.gate.bias",
        ] {
            let mut extra_model = SyntheticQwen3MoEModel {
                config: base.config.clone(),
                tensors: base.tensors.clone(),
                optional_files: BTreeMap::new(),
            };
            extra_model
                .tensors
                .insert(extra.into(), (vec![256], vec![0.0; 256]));
            let err = validate_qwen3_moe_plan(&extra_model, &CompileLlmOptions::default(), None)
                .err()
                .unwrap_or_else(|| panic!("expected refusal for extra tensor '{extra}'"));
            assert!(err.to_string().contains(extra), "{err}");
        }
    }

    #[test]
    fn safetensors_dir_validates_dtype_truncation_and_evaluates_pack() {
        let cfg = Qwen3MoEConfig {
            num_hidden_layers: 1,
            num_experts: 4,
            num_experts_per_tok: 2,
            ..Qwen3MoEConfig::synthetic_tiny()
        };
        let mut model = SyntheticQwen3MoEModel::generate(cfg, 0x0306);
        // Zero out expert 1 down_proj to verify positive A16 max_w_l2 clamping.
        model
            .tensors
            .get_mut("model.layers.0.mlp.experts.1.down_proj.weight")
            .unwrap()
            .1
            .fill(0.0);

        let dir = TempDir::new("st_layout");
        write_safetensors_checkpoint(dir.path(), &model);
        assert!(is_qwen3_moe_config_json(&dir.path().join("config.json")));

        let src = Qwen3MoESafetensorsDir::open(dir.path()).unwrap();
        let tokens = [2usize, 7, 13, 29, 53, 97];
        let calib = calibrate_qwen3_moe_fp32_chunks_rot(&src, &[&tokens], None, false, 0).unwrap();

        let mut expert_bits = Qwen3MoEExpertBitsMap::new();
        expert_bits.insert(0, (vec![8, 8, 8, 8], vec![6, 6, 4, 4]));
        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 6,
            weight_method: WeightQuantMethod::MinMax,
            core_mode: CoreMode::Global8,
            fuse_qkv_mlp: true,
            n40_version: 8,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..Default::default()
        };
        let (pack, _) = compile_qwen3_moe_to_n40pack_with_expert_bits(
            &src,
            &opts,
            Some(&calib),
            Some(&expert_bits),
        )
        .unwrap();
        let eval = eval_qwen3_moe_n40pack_chunks(&src, &pack, &[&tokens]).unwrap();
        assert_eq!(eval.tokens_checked, tokens.len());
        assert!(eval.mean_logit_cosine > 0.98, "{eval:?}");
        assert!(eval.mean_kl_div < 0.10, "{eval:?}");

        // Truncated safetensors file must be refused at open().
        let st_path = dir.path().join("model.safetensors");
        let full = std::fs::read(&st_path).unwrap();
        std::fs::write(&st_path, &full[..full.len() - 16]).unwrap();
        let err = Qwen3MoESafetensorsDir::open(dir.path())
            .err()
            .expect("truncated safetensors must fail");
        assert!(err.to_string().contains("truncated"), "{err}");

        // Unsupported safetensors dtype must be refused at open().
        let bad_dir = TempDir::new("st_dtype");
        std::fs::write(
            bad_dir.path().join("config.json"),
            serde_json::to_vec(&model.config).unwrap(),
        )
        .unwrap();
        let hdr = json!({
            "model.norm.weight": {"shape": [256], "dtype": "I32", "data_offsets": [0, 1024]}
        });
        let mut hdr_bytes = serde_json::to_vec(&hdr).unwrap();
        hdr_bytes.resize(hdr_bytes.len().next_multiple_of(8), b' ');
        let mut buf = Vec::new();
        buf.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        buf.extend_from_slice(&hdr_bytes);
        buf.extend_from_slice(&vec![0u8; 1024]);
        std::fs::write(bad_dir.path().join("model.safetensors"), &buf).unwrap();
        let err = Qwen3MoESafetensorsDir::open(bad_dir.path())
            .err()
            .expect("unsupported dtype must fail");
        assert!(
            err.to_string().contains("I32") && err.to_string().contains("model.norm.weight"),
            "{err}"
        );
    }

    #[test]
    fn gptq_distinguishes_unrouted_expert_from_missing_calibration_and_refuses_bad_rows() {
        let cfg = Qwen3MoEConfig {
            num_hidden_layers: 1,
            num_experts: 2,
            num_experts_per_tok: 1,
            ..Qwen3MoEConfig::synthetic_tiny()
        };
        let mut model = SyntheticQwen3MoEModel::generate(cfg, 41);
        // Make attention residual zero and force router to always select expert 0.
        model
            .tensors
            .get_mut("model.layers.0.self_attn.o_proj.weight")
            .unwrap()
            .1
            .fill(0.0);
        let embed = &mut model
            .tensors
            .get_mut("model.embed_tokens.weight")
            .unwrap()
            .1;
        for row in embed.as_chunks_mut::<256>().0 {
            row.fill(0.0);
            row[0] = 1.0;
        }
        model
            .tensors
            .get_mut("model.layers.0.post_attention_layernorm.weight")
            .unwrap()
            .1
            .fill(1.0);
        let router = &mut model
            .tensors
            .get_mut("model.layers.0.mlp.gate.weight")
            .unwrap()
            .1;
        router.fill(0.0);
        router[0] = 10.0;
        router[256] = -10.0;

        let mut calib =
            calibrate_qwen3_moe_fp32_chunks_rot(&model, &[&[2, 7, 13, 29]], None, true, 0).unwrap();
        let unrouted = "layer_00_moe_e001_gate_up";
        assert!(calib.calib_inputs[unrouted].is_empty());

        let opts = CompileLlmOptions {
            weight_method: WeightQuantMethod::Gptq {
                damp_percent: 0.01,
                actorder: true,
                block_size: 256,
            },
            ..Default::default()
        };
        let methods = |calib: &LlamaCalibData| {
            let (pack, _) =
                compile_qwen3_moe_to_n40pack_calibrated(&model, &opts, Some(calib)).unwrap();
            let reader = N40PackReader::parse(&pack).unwrap();
            reader
                .manifest
                .xylo_ext
                .xylo_quant
                .unwrap()
                .layers
                .into_iter()
                .filter(|layer| layer.name.starts_with("layer_00_moe_"))
                .map(|layer| layer.method)
                .collect::<Vec<_>>()
        };
        assert_eq!(methods(&calib), [QuantMethodTag::Mixed; 2]);

        let mut all_unrouted = calib.clone();
        for proj in ["gate_up", "down"] {
            let key = format!("layer_00_moe_e000_{proj}");
            all_unrouted.calib_inputs.get_mut(&key).unwrap().clear();
            all_unrouted.out_scales.remove(&key);
        }
        assert_eq!(methods(&all_unrouted), [QuantMethodTag::Mse; 2]);

        // Removing the unrouted expert's key completely must fail as missing calibration.
        let mut missing_expert = calib.clone();
        missing_expert.calib_inputs.remove(unrouted);
        let err = compile_qwen3_moe_to_n40pack_calibrated(&model, &opts, Some(&missing_expert))
            .unwrap_err();
        assert!(err.to_string().contains(unrouted), "{err}");

        // Bad channel width on a static projection must fail.
        let mut bad_width = calib.clone();
        bad_width.calib_inputs.get_mut("layer_00_qkv_proj").unwrap()[0].pop();
        let err =
            compile_qwen3_moe_to_n40pack_calibrated(&model, &opts, Some(&bad_width)).unwrap_err();
        assert!(
            err.to_string()
                .contains("expected calibration rows with 256 channels"),
            "{err}"
        );

        // NaN activation must fail.
        let mut nan_act = calib.clone();
        nan_act.calib_inputs.get_mut("layer_00_qkv_proj").unwrap()[0][0] = f32::NAN;
        let err =
            compile_qwen3_moe_to_n40pack_calibrated(&model, &opts, Some(&nan_act)).unwrap_err();
        assert!(
            err.to_string()
                .contains("expected finite calibration activations"),
            "{err}"
        );

        // Missing static projection calibration must fail.
        calib.calib_inputs.remove("layer_00_qkv_proj");
        let err = compile_qwen3_moe_to_n40pack_calibrated(&model, &opts, Some(&calib)).unwrap_err();
        assert!(err.to_string().contains("layer_00_qkv_proj"), "{err}");
    }

    #[test]
    fn gptq_with_ready_codes_refuses_missing_inputs_and_truncated_files_before_layer_zero() {
        let cfg = Qwen3MoEConfig {
            num_hidden_layers: 2,
            num_experts: 2,
            num_experts_per_tok: 1,
            ..Qwen3MoEConfig::synthetic_tiny()
        };
        let model = SyntheticQwen3MoEModel::generate(cfg.clone(), 0x0366);
        let ready = TempDir::new("ready_gptq");
        let static_dir = ready.path().join("static");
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

        for l in 0..cfg.num_hidden_layers {
            for (bank_tag, oc, ic) in [
                ("gate_up", 2 * cfg.moe_intermediate_size, cfg.hidden_size),
                ("down", cfg.hidden_size, cfg.moe_intermediate_size),
            ] {
                let single = make_w8_blob(oc, ic);
                let mut q_all = Vec::with_capacity(single.len() * cfg.num_experts);
                let mut experts = Vec::with_capacity(cfg.num_experts);
                for eid in 0..cfg.num_experts {
                    experts.push(json!({"offset": (eid * single.len()) as u64, "bits": 8}));
                    q_all.extend_from_slice(&single);
                }
                let stem = format!("layer_{l:02}_{bank_tag}");
                std::fs::write(
                    ready.path().join(format!("{stem}.json")),
                    serde_json::to_vec(&json!({"oc": oc, "ic": ic, "experts": experts})).unwrap(),
                )
                .unwrap();
                std::fs::write(ready.path().join(format!("{stem}.q")), &q_all).unwrap();
            }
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

        let mut os_buf = Vec::new();
        os_buf.extend_from_slice(b"Q4OS");
        os_buf.extend_from_slice(&1u32.to_le_bytes());
        os_buf.extend_from_slice(&0u32.to_le_bytes());
        std::fs::write(ready.path().join("out_scales.bin"), &os_buf).unwrap();
        let ready_os = load_qwen4_ready_out_scales(ready.path()).unwrap().unwrap();

        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            weight_method: WeightQuantMethod::Gptq {
                damp_percent: 0.01,
                actorder: true,
                block_size: 256,
            },
            core_mode: CoreMode::Single,
            fuse_qkv_mlp: true,
            n40_version: 7,
            ..Default::default()
        };

        let counting = CountingQwen3Source {
            inner: model,
            reads: AtomicUsize::new(0),
        };
        let plan = validate_qwen3_moe_plan(&counting, &opts, None).unwrap();
        assert!(!plan.ready_static_covers_all(Some(ready.path())));
        let err = plan
            .compile_with_ready_dir_strict(Some(&ready_os), Some(ready.path()), false)
            .unwrap_err();
        assert!(
            err.to_string().contains("lm_head") && err.to_string().contains("GPTQ"),
            "{err}"
        );
        assert_eq!(counting.reads.load(Ordering::Relaxed), 0);

        // Once lm_head is also present in static/, empty calib_inputs succeeds without calibration.
        write_static("lm_head", cfg.vocab_size, cfg.hidden_size);
        let plan = validate_qwen3_moe_plan(&counting.inner, &opts, None).unwrap();
        assert!(plan.ready_static_covers_all(Some(ready.path())));
        let (_, sum) = plan
            .compile_with_ready_dir(Some(&ready_os), Some(ready.path()))
            .unwrap();
        assert_eq!(sum.layers_compiled, 2);

        // Truncated expert bank blob must be refused before reading layer 0.
        let l1_down_q = ready.path().join("layer_01_down.q");
        let orig_q = std::fs::read(&l1_down_q).unwrap();
        std::fs::write(&l1_down_q, &orig_q[..orig_q.len() - 4]).unwrap();
        counting.reads.store(0, Ordering::Relaxed);
        let err = validate_qwen3_moe_plan(&counting, &opts, None)
            .unwrap()
            .compile_with_ready_dir(Some(&ready_os), Some(ready.path()))
            .unwrap_err();
        assert!(err.to_string().contains("out of bounds"), "{err}");
        assert_eq!(counting.reads.load(Ordering::Relaxed), 0);
        std::fs::write(&l1_down_q, &orig_q).unwrap();

        // Missing expert bank index must also be refused before reading layer 0.
        std::fs::remove_file(ready.path().join("layer_01_down.json")).unwrap();
        counting.reads.store(0, Ordering::Relaxed);
        let err = validate_qwen3_moe_plan(&counting, &opts, None)
            .unwrap()
            .compile_with_ready_dir(Some(&ready_os), Some(ready.path()))
            .unwrap_err();
        assert!(err.to_string().contains("layer_01_down.json"), "{err}");
        assert_eq!(counting.reads.load(Ordering::Relaxed), 0);

        std::fs::remove_file(static_dir.join("layer_00_qkv_proj.json")).unwrap();
        let fallback_opts = CompileLlmOptions {
            weight_method: WeightQuantMethod::MseClip,
            core_mode: CoreMode::Global8,
            n40_version: 8,
            a16_projs: BTreeSet::from(["qkv_proj".into(), "moe_down_proj".into()]),
            ..opts
        };
        let compile = |calib: &LlamaCalibData| {
            validate_qwen3_moe_plan(&counting, &fallback_opts, None)
                .unwrap()
                .compile_with_ready_dir_strict(Some(calib), Some(ready.path()), false)
        };
        let mut partial = ready_os;
        let err = compile(&partial).unwrap_err().to_string();
        assert!(
            err.contains("layer_00_qkv_proj") && err.contains("has no calibrated output scale"),
            "{err}"
        );
        assert_eq!(counting.reads.load(Ordering::Relaxed), 0);

        for (role, rows) in [
            ("q_proj", cfg.q_dim()),
            ("k_proj", cfg.kv_dim()),
            ("v_proj", cfg.kv_dim()),
        ] {
            partial
                .out_scales
                .insert(format!("layer_00_{role}"), vec![0.05; rows]);
        }
        let err = compile(&partial).unwrap_err().to_string();
        assert!(
            err.contains("layer_01_down") && err.contains("--allow-uncalibrated-a16"),
            "{err}"
        );
        assert_eq!(counting.reads.load(Ordering::Relaxed), 0);

        partial
            .out_scales
            .insert("layer_01_moe_e000_down".into(), vec![0.05; cfg.hidden_size]);
        let (pack, _) = compile(&partial).expect("fall back with one calibrated expert");
        N40PackValidator::verify_all(&N40PackReader::parse(&pack).unwrap()).unwrap();
    }

    #[test]
    fn eval_refuses_corrupted_mismatched_and_superfluous_pack_entries() {
        let cfg = Qwen3MoEConfig {
            num_hidden_layers: 1,
            num_experts: 2,
            num_experts_per_tok: 1,
            ..Qwen3MoEConfig::synthetic_tiny()
        };
        let model = SyntheticQwen3MoEModel::generate(cfg, 0x0377);
        let tokens = [2usize, 7, 13, 29];
        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            weight_method: WeightQuantMethod::MinMax,
            core_mode: CoreMode::Single,
            n40_version: 7,
            ..Default::default()
        };
        let (pack, _) = compile_qwen3_moe_to_n40pack_calibrated(&model, &opts, None).unwrap();
        let reader = N40PackReader::parse(&pack).unwrap();

        struct ExtraEntry<'a> {
            name: &'a str,
            kind: EntryKind,
            dtype: Option<HostTensorDtype>,
            shape: Vec<u64>,
            data: Vec<u8>,
        }

        let rebuild_pack = |skip: Option<&str>,
                            replace: Option<(&str, Vec<u8>)>,
                            extra: Option<ExtraEntry<'_>>|
         -> Vec<u8> {
            let mut b = N40PackBuilder::new(&reader.manifest.bundle_name)
                .with_xylo_ext(reader.manifest.xylo_ext.clone());
            for feat in &reader.manifest.required_features {
                b.require_feature(feat);
            }
            for entry in &reader.manifest.entries {
                if skip == Some(entry.name.as_str()) {
                    continue;
                }
                let data = match &replace {
                    Some((name, bytes)) if *name == entry.name => bytes.clone(),
                    _ => reader.read_entry(&entry.name).unwrap(),
                };
                b.add_entry(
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
            if let Some(ex) = extra {
                b.add_entry(
                    ex.name,
                    ex.kind,
                    &ex.data,
                    ex.dtype,
                    ex.shape,
                    Some(CompressionKind::None),
                    None,
                )
                .unwrap();
            }
            b.build_bytes().unwrap()
        };

        // Missing required entry.
        let missing = rebuild_pack(Some("layer_00_q_norm"), None, None);
        let err = eval_qwen3_moe_n40pack_chunks(&model, &missing, &[&tokens]).unwrap_err();
        assert!(err.to_string().contains("layer_00_q_norm"), "{err}");

        // Superfluous pack entry.
        let superfluous = rebuild_pack(
            None,
            None,
            Some(ExtraEntry {
                name: "layer_00_moe_router_bias",
                kind: EntryKind::HostTensor,
                dtype: Some(HostTensorDtype::Fp32),
                shape: vec![2],
                data: f32_slice_to_le_bytes(&[0.0, 0.0]),
            }),
        );
        let err = eval_qwen3_moe_n40pack_chunks(&model, &superfluous, &[&tokens]).unwrap_err();
        assert!(
            err.to_string().contains("layer_00_moe_router_bias"),
            "{err}"
        );

        // Mismatched config.json.
        let mut bad_cfg = model.config.clone();
        bad_cfg.rope_theta = 500_000.0;
        let bad_cfg_pack = rebuild_pack(
            None,
            Some(("config.json", serde_json::to_vec(&bad_cfg).unwrap())),
            None,
        );
        let err = eval_qwen3_moe_n40pack_chunks(&model, &bad_cfg_pack, &[&tokens]).unwrap_err();
        assert!(err.to_string().contains("config.json"), "{err}");

        // Corrupted moe_meta.json (non-zero shared_intermediate_size).
        let mut meta_val: Value =
            serde_json::from_slice(&reader.read_entry("layer_00_moe_meta.json").unwrap()).unwrap();
        meta_val["shared_intermediate_size"] = json!(64);
        let bad_meta_pack = rebuild_pack(
            None,
            Some((
                "layer_00_moe_meta.json",
                serde_json::to_vec(&meta_val).unwrap(),
            )),
            None,
        );
        let err = eval_qwen3_moe_n40pack_chunks(&model, &bad_meta_pack, &[&tokens]).unwrap_err();
        assert!(err.to_string().contains("layer_00_moe_meta.json"), "{err}");
    }

    #[test]
    fn a16_detection_and_lm_head_output_scale_uses_rotated_peak() {
        let mut cfg = Qwen3MoEConfig::synthetic_tiny();
        cfg.num_hidden_layers = 1;
        cfg.num_experts = 2;
        cfg.num_experts_per_tok = 1;

        let mut opts = CompileLlmOptions {
            a16_projs: BTreeSet::from(["q_proj".to_string()]),
            ..Default::default()
        };
        assert!(cfg.emits_any_a16(&opts));
        opts.a16_projs = BTreeSet::from(["shared_down_proj".to_string()]);
        assert!(!cfg.emits_any_a16(&opts));
        opts.o16_projs = BTreeSet::from(["moe_down_proj".to_string()]);
        assert!(cfg.emits_any_a16(&opts));

        let mut model = SyntheticQwen3MoEModel::generate(cfg, 23);
        model
            .tensors
            .get_mut("model.layers.0.self_attn.o_proj.weight")
            .unwrap()
            .1
            .fill(0.0);
        for e in 0..2 {
            model
                .tensors
                .get_mut(&format!("model.layers.0.mlp.experts.{e}.down_proj.weight"))
                .unwrap()
                .1
                .fill(0.0);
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

        let calib = calibrate_qwen3_moe_fp32_chunks_rot(&model, &[&[0]], None, false, 4).unwrap();
        let expected = 2.5 / 127.0;
        assert_eq!(calib.out_scales["lm_head"], [expected]);

        let opts = CompileLlmOptions {
            bits: 6,
            lm_head_bits: 6,
            core_mode: CoreMode::Global8,
            fuse_qkv_mlp: true,
            hadamard_max_block: 4,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..Default::default()
        };
        let (pack, _) =
            compile_qwen3_moe_to_n40pack_calibrated(&model, &opts, Some(&calib)).unwrap();
        let reader = N40PackReader::parse(&pack).unwrap();
        let head = N40File::parse(&reader.read_entry("lm_head.n40").unwrap()).unwrap();
        assert_eq!(head.bundles[0].inputs[0].logical_shape, [1, 1, 512]);
        let actual = head.bundles[0].outputs[0].scales[0];
        assert!((actual - 2.5 / 32_639.0).abs() < 1e-11, "{actual}");
    }
}
