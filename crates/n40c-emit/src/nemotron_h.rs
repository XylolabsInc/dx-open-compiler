// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Calibrate, compile and evaluate `NemotronHForCausalLM` (`model_type: "nemotron_h"`).
//!
//! Hybrid layers follow `hybrid_override_pattern`: Mamba-2 (`'M'`), NoPE GQA attention (`'*'`),
//! 2-projection `ReLU^2` MoE (`'E'`), and dense 2-projection `ReLU^2` MLP (`'-'`). Static
//! projections use standalone PCIe NPU card `.n40` subgraphs, and routed MoE experts use the
//! shared template `.n40` plus 4-bank DDR weight and parameter slab layout.

use std::collections::{BTreeMap, BTreeSet, HashMap};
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
use n40c_target::{Npu40GemmSpec, CoreMode, compile_npu40_gemm};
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
    partition_oc_shards, rms_norm_f32, silu_f32,
};
use crate::qwen4_moe::{
    CompileAcc, MoeBankMeta, MoeLayerMeta, check_shape, compile_moe_expert_bank, load_expert_bank,
    projection_input_scale, quantize_matrix_strict, record_calib_proj, validate_gptq_calib_rows,
    validate_hadamard_block,
};
use crate::sim::{CachedNpu40Linear, SimShard, run_shards_batch};
use crate::{EmitError, Result};

/// Per-layer `(up_bits_per_expert, down_bits_per_expert)` overrides for heterogeneous MoE expert
/// width groups (e.g., keeping hot experts at W4 and cold experts at W2).
pub type NemotronHExpertBitsMap = BTreeMap<usize, (Vec<u8>, Vec<u8>)>;

/// Host FP32 vectors for one Mamba-2 `'M'` layer.
struct MambaHostWeights {
    conv_w: Vec<f32>,
    conv_b: Option<Vec<f32>>,
    a_log: Vec<f32>,
    d: Vec<f32>,
    dt_bias: Vec<f32>,
    norm_w: Vec<f32>,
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

fn relu2_vec(x: &[f32]) -> Vec<f32> {
    x.iter()
        .map(|&v| {
            let r = v.max(0.0);
            r * r
        })
        .collect()
}

/// Exact single-token Mamba-2 recurrence (`conv1d` + SiLU + SSM state update + gated group
/// RMSNorm with `norm_before_gate = false`), returning the `[d_inner]` vector fed to `out_proj`.
fn mamba2_step_f32(
    in_proj_out: &[f32],
    host: &MambaHostWeights,
    conv_state: &mut [f32],
    ssm_state: &mut [f32],
    cfg: &NemotronHConfig,
) -> Vec<f32> {
    let d_inner = cfg.d_inner();
    let n_heads = cfg.mamba_num_heads;
    let head_dim = cfg.mamba_head_dim;
    let n_groups = cfg.n_groups;
    let d_state = cfg.ssm_state_size;
    let conv_k = cfg.conv_kernel;
    let conv_dim = cfg.conv_dim();

    let z = &in_proj_out[..d_inner];
    let xbc = &in_proj_out[d_inner..d_inner + conv_dim];
    let dt_raw = &in_proj_out[d_inner + conv_dim..d_inner + conv_dim + n_heads];

    // 1. Causal depthwise conv1d over [x | B | C] + optional bias + SiLU.
    let km1 = conv_k.saturating_sub(1);
    let mut conv_out = vec![0.0f32; conv_dim];
    for (c, out_c) in conv_out.iter_mut().enumerate() {
        let mut acc = host.conv_b.as_deref().map_or(0.0, |b| b[c]);
        let w = &host.conv_w[c * conv_k..(c + 1) * conv_k];
        if km1 > 0 {
            let st = &mut conv_state[c * km1..(c + 1) * km1];
            for (&s_val, &w_val) in st.iter().zip(w[..km1].iter()) {
                acc += s_val * w_val;
            }
            acc += xbc[c] * w[km1];
            if km1 > 1 {
                st.copy_within(1..km1, 0);
            }
            st[km1 - 1] = xbc[c];
        } else {
            acc += xbc[c] * w[0];
        }
        *out_c = silu_f32(acc);
    }

    // 2. Split conv_out into x [n_heads, head_dim], B [n_groups, d_state], C [n_groups, d_state].
    let x_c = &conv_out[..d_inner];
    let b_c = &conv_out[d_inner..d_inner + n_groups * d_state];
    let c_c = &conv_out[d_inner + n_groups * d_state..conv_dim];

    // 3. Per-head SSM recurrence.
    let heads_per_group = n_heads / n_groups;
    let dt_min = cfg.effective_dt_min();
    let dt_max = cfg.effective_dt_max();
    let mut y = vec![0.0f32; d_inner];
    for h_idx in 0..n_heads {
        let g = h_idx / heads_per_group;
        let mut dt = softplus_f32(dt_raw[h_idx] + host.dt_bias[h_idx]).max(dt_min);
        if let Some(hi) = dt_max {
            dt = dt.min(hi);
        }
        let a_val = -host.a_log[h_idx].p_exp();
        let d_a = (a_val * dt).p_exp();
        let d_h = host.d[h_idx];
        let b_g = &b_c[g * d_state..(g + 1) * d_state];
        let c_g = &c_c[g * d_state..(g + 1) * d_state];
        for p in 0..head_dim {
            let hp = h_idx * head_dim + p;
            let x_hp = x_c[hp];
            let dt_x = dt * x_hp;
            let st_row = &mut ssm_state[hp * d_state..(hp + 1) * d_state];
            let mut acc = 0.0f32;
            for ((st_s, &b_s), &c_s) in st_row.iter_mut().zip(b_g.iter()).zip(c_g.iter()) {
                let next = d_a * *st_s + dt_x * b_s;
                *st_s = next;
                acc += next * c_s;
            }
            y[hp] = acc + d_h * x_hp;
        }
    }

    // 4. Gated group RMSNorm (`norm_before_gate = false`): gate first (`y * silu(z)`), then
    //    group-wise RMSNorm across `n_groups` groups of `d_inner / n_groups` channels.
    for (yv, &zv) in y.iter_mut().zip(z.iter()) {
        *yv *= silu_f32(zv);
    }
    let group_ch = d_inner / n_groups;
    let mut yn = vec![0.0f32; d_inner];
    for g in 0..n_groups {
        let s = g * group_ch;
        let e = s + group_ch;
        let normed = rms_norm_f32(&y[s..e], &host.norm_w[s..e], cfg.layer_norm_epsilon);
        yn[s..e].copy_from_slice(&normed);
    }
    yn
}

/// Causal NoPE GQA attention across independent chunks (`scale = 1 / sqrt(head_dim)`).
fn attention_chunks(
    cfg: &NemotronHConfig,
    chunk_lens: &[usize],
    [qs, ks, vs]: [&[Vec<f32>]; 3],
) -> Vec<Vec<f32>> {
    let mut attns = Vec::with_capacity(qs.len());
    let mut cursor = 0usize;
    for &clen in chunk_lens {
        let mut kc = Vec::with_capacity(clen);
        let mut vc = Vec::with_capacity(clen);
        for pos in 0..clen {
            let idx = cursor + pos;
            kc.push(ks[idx].clone());
            vc.push(vs[idx].clone());
            attns.push(attention_step_f32(
                &qs[idx],
                &kc,
                &vc,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
            ));
        }
        cursor += clen;
    }
    attns
}

/// Deterministic top-k host router (`SigmoidWithBiasTopK`).
fn route_token_f32(
    x: &[f32],
    router_w: &[f32],
    router_bias: Option<&[f32]>,
    num_experts: usize,
    top_k: usize,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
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
    let denom: f32 = if norm_topk_prob {
        scored.iter().map(|(_, _, w)| *w).sum::<f32>().max(1e-20)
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

/// Hybrid layer kind decoded from `hybrid_override_pattern`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NemotronHBlockKind {
    /// `'M'` — Mamba-2 state-space mixer.
    Mamba,
    /// `'*'` — NoPE causal GQA self-attention.
    Attention,
    /// `'E'` — `ReLU^2` MoE (routed + optional shared expert).
    Moe,
    /// `'-'` — Dense 2-projection `ReLU^2` MLP.
    Mlp,
}

impl NemotronHBlockKind {
    pub fn from_pattern_char(ch: char) -> Result<Self> {
        match ch {
            'M' => Ok(Self::Mamba),
            '*' => Ok(Self::Attention),
            'E' => Ok(Self::Moe),
            '-' => Ok(Self::Mlp),
            other => Err(EmitError::Other(format!(
                "unsupported Nemotron-H hybrid_override_pattern symbol '{other}' (expected M, *, E, or -)"
            ))),
        }
    }
}

/// Returns `true` when `config_path` describes a `NemotronHForCausalLM` (`nemotron_h`) checkpoint.
pub fn is_nemotron_h_config_json(config_path: &Path) -> bool {
    let Ok(txt) = std::fs::read_to_string(config_path) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<Value>(&txt) else {
        return false;
    };
    n40c_ext::detect_arch_family(&v) == ArchFamily::NemotronH
}

fn parse_time_step_limit(val: Option<&Value>) -> Result<Option<(f32, Option<f32>)>> {
    let Some(v) = val.filter(|x| !x.is_null()) else {
        return Ok(None);
    };
    let arr = v.as_array().ok_or_else(|| {
        EmitError::Other("Nemotron-H config 'time_step_limit' must be a 2-element array".into())
    })?;
    if arr.len() != 2 {
        return Err(EmitError::Other(format!(
            "Nemotron-H config 'time_step_limit' must have 2 elements, got {}",
            arr.len()
        )));
    }
    let lo = arr[0].as_f64().ok_or_else(|| {
        EmitError::Other("Nemotron-H config 'time_step_limit[0]' must be a number".into())
    })? as f32;
    if !lo.is_finite() || lo < 0.0 {
        return Err(EmitError::Other(format!(
            "Nemotron-H config 'time_step_limit[0]' must be finite and nonnegative, got {lo}"
        )));
    }
    let hi = match &arr[1] {
        Value::Null => None,
        Value::Number(n) => {
            let x = n.as_f64().ok_or_else(|| {
                EmitError::Other("Nemotron-H config 'time_step_limit[1]' must be a number".into())
            })? as f32;
            if !x.is_finite() || x < lo {
                return Err(EmitError::Other(format!(
                    "Nemotron-H config 'time_step_limit[1]' must be finite and >= {lo}, got {x}"
                )));
            }
            Some(x)
        }
        Value::String(s)
            if matches!(
                s.trim().to_ascii_lowercase().as_str(),
                "inf" | "+inf" | "infinity" | "+infinity"
            ) =>
        {
            None
        }
        other => {
            return Err(EmitError::Other(format!(
                "Nemotron-H config 'time_step_limit[1]' invalid value {other}"
            )));
        }
    };
    Ok(Some((lo, hi)))
}

/// Parsed configuration for `NemotronHForCausalLM`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NemotronHConfig {
    pub model_name: String,
    pub model_type: String,
    pub hybrid_override_pattern: String,
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub layer_norm_epsilon: f32,
    pub tie_word_embeddings: bool,
    pub bos_token_id: Option<u32>,
    #[serde(rename = "eos_token_id")]
    pub eos_token_ids: Vec<u32>,
    // Attention ('*')
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub attention_bias: bool,
    // Mamba-2 ('M')
    pub mamba_num_heads: usize,
    pub mamba_head_dim: usize,
    pub n_groups: usize,
    pub ssm_state_size: usize,
    pub conv_kernel: usize,
    pub use_conv_bias: bool,
    pub mamba_hidden_act: String,
    pub time_step_min: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_step_limit: Option<(f32, Option<f32>)>,
    // MoE ('E')
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub n_shared_experts: usize,
    pub moe_shared_expert_intermediate_size: usize,
    pub mlp_hidden_act: String,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,
}

impl NemotronHConfig {
    pub fn from_hf_config_str(text: &str, fallback_name: &str) -> Result<Self> {
        let top: Value = serde_json::from_str(text)
            .map_err(|e| EmitError::Other(format!("parsing Nemotron-H config: {e}")))?;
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
                                "Nemotron-H config field '{key}' must be an unsigned integer"
                            ))
                        })
                })
                .transpose()
        };
        let required = |key: &str| -> Result<usize> {
            integer(key)?.ok_or_else(|| {
                EmitError::Other(format!("Nemotron-H config missing integer '{key}'"))
            })
        };
        let number = |obj: &Value, key: &str| -> Result<Option<f64>> {
            obj.get(key)
                .filter(|val| !val.is_null())
                .map(|val| {
                    val.as_f64().ok_or_else(|| {
                        EmitError::Other(format!(
                            "Nemotron-H config field '{key}' must be a number"
                        ))
                    })
                })
                .transpose()
        };
        let boolean = |obj: &Value, key: &str| -> Result<Option<bool>> {
            obj.get(key)
                .filter(|val| !val.is_null())
                .map(|val| {
                    val.as_bool().ok_or_else(|| {
                        EmitError::Other(format!(
                            "Nemotron-H config field '{key}' must be a boolean"
                        ))
                    })
                })
                .transpose()
        };
        let string = |key: &str| -> Result<Option<String>> {
            v.get(key)
                .filter(|val| !val.is_null())
                .map(|val| {
                    val.as_str().map(str::to_string).ok_or_else(|| {
                        EmitError::Other(format!(
                            "Nemotron-H config field '{key}' must be a string"
                        ))
                    })
                })
                .transpose()
        };
        let set = |key: &str| v.get(key).filter(|x| !x.is_null());

        for (key, supported) in [
            ("attention_bias", serde_json::json!(false)),
            ("mamba_proj_bias", serde_json::json!(false)),
            ("mlp_bias", serde_json::json!(false)),
            ("use_bias", serde_json::json!(false)),
            ("norm_before_gate", serde_json::json!(false)),
            ("n_group", serde_json::json!(1)),
            ("topk_group", serde_json::json!(1)),
        ] {
            if let Some(got) = set(key)
                && *got != supported
            {
                return Err(EmitError::Other(format!(
                    "Nemotron-H: {key} {got} is not supported, only {supported}"
                )));
            }
        }
        if set("rope_scaling").is_some() {
            return Err(EmitError::Other(
                "Nemotron-H: rope_scaling is not supported".into(),
            ));
        }

        let hidden_size = required("hidden_size")?;
        let num_hidden_layers = required("num_hidden_layers")?;
        let vocab_size = required("vocab_size")?;
        let hybrid_override_pattern = string("hybrid_override_pattern")?.ok_or_else(|| {
            EmitError::Other("Nemotron-H config missing 'hybrid_override_pattern'".into())
        })?;

        let intermediate_size = integer("intermediate_size")?.unwrap_or(1856);
        let max_position_embeddings = integer("max_position_embeddings")?.unwrap_or(1_048_576);
        let layer_norm_epsilon = number(v, "layer_norm_epsilon")?
            .or(number(v, "norm_eps")?)
            .or(number(v, "rms_norm_eps")?)
            .unwrap_or(1e-5) as f32;
        let tie_word_embeddings = boolean(v, "tie_word_embeddings")?
            .or(boolean(&top, "tie_word_embeddings")?)
            .unwrap_or(false);
        let bos_token_id = v
            .get("bos_token_id")
            .or_else(|| top.get("bos_token_id"))
            .filter(|val| !val.is_null())
            .map(|val| {
                val.as_u64()
                    .and_then(|x| u32::try_from(x).ok())
                    .ok_or_else(|| {
                        EmitError::Other(
                            "Nemotron-H config field 'bos_token_id' must be a u32".into(),
                        )
                    })
            })
            .transpose()?;
        let mut eos_token_ids = Vec::new();
        let mut push_eos = |id: u32| {
            if !eos_token_ids.contains(&id) {
                eos_token_ids.push(id);
            }
        };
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
                            "Nemotron-H config field 'eos_token_id' must be a u32".into(),
                        )
                    })?;
                push_eos(id);
            }
            Some(Value::Array(arr)) => {
                for item in arr {
                    let id = item
                        .as_u64()
                        .and_then(|x| u32::try_from(x).ok())
                        .ok_or_else(|| {
                            EmitError::Other(
                                "Nemotron-H config 'eos_token_id' entries must be u32".into(),
                            )
                        })?;
                    push_eos(id);
                }
            }
            Some(_) => {
                return Err(EmitError::Other(
                    "Nemotron-H config field 'eos_token_id' must be a u32 or array of u32".into(),
                ));
            }
            None => {}
        }

        let num_attention_heads = integer("num_attention_heads")?.unwrap_or(32);
        let num_key_value_heads = integer("num_key_value_heads")?.unwrap_or(num_attention_heads);
        let head_dim = integer("head_dim")?
            .unwrap_or_else(|| hidden_size.checked_div(num_attention_heads).unwrap_or(0));
        let attention_bias = boolean(v, "attention_bias")?.unwrap_or(false);

        let mamba_num_heads = integer("mamba_num_heads")?.unwrap_or(64);
        let mamba_head_dim = integer("mamba_head_dim")?.unwrap_or(64);
        let n_groups = integer("n_groups")?.unwrap_or(8);
        let ssm_state_size = integer("ssm_state_size")?.unwrap_or(128);
        let conv_kernel = integer("conv_kernel")?.unwrap_or(4);
        let use_conv_bias = boolean(v, "use_conv_bias")?.unwrap_or(true);
        let mamba_hidden_act = string("mamba_hidden_act")?.unwrap_or_else(|| "silu".to_string());
        let time_step_min = number(v, "time_step_min")?.unwrap_or(0.001) as f32;
        let time_step_limit = parse_time_step_limit(v.get("time_step_limit"))?;

        let n_routed_experts = integer("n_routed_experts")?
            .or(integer("num_experts")?)
            .unwrap_or(0);
        let num_experts_per_tok = integer("num_experts_per_tok")?.unwrap_or(6);
        let moe_intermediate_size = integer("moe_intermediate_size")?.unwrap_or(intermediate_size);
        let n_shared_experts = integer("n_shared_experts")?.unwrap_or(1);
        let moe_shared_expert_intermediate_size =
            match integer("moe_shared_expert_intermediate_size")? {
                Some(sz) => sz,
                None => moe_intermediate_size
                    .checked_mul(n_shared_experts)
                    .ok_or_else(|| {
                        EmitError::Other(
                            "Nemotron-H config 'moe_shared_expert_intermediate_size' overflows"
                                .into(),
                        )
                    })?,
            };
        let mlp_hidden_act = string("mlp_hidden_act")?.unwrap_or_else(|| "relu2".to_string());
        let norm_topk_prob = boolean(v, "norm_topk_prob")?.unwrap_or(true);
        let routed_scaling_factor = number(v, "routed_scaling_factor")?.unwrap_or(2.5) as f32;

        let model_name = top
            .get("_name_or_path")
            .or_else(|| top.get("model_name"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(fallback_name)
            .to_string();

        let config = Self {
            model_name,
            model_type: "nemotron_h".to_string(),
            hybrid_override_pattern,
            num_hidden_layers,
            hidden_size,
            intermediate_size,
            vocab_size,
            max_position_embeddings,
            layer_norm_epsilon,
            tie_word_embeddings,
            bos_token_id,
            eos_token_ids,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            attention_bias,
            mamba_num_heads,
            mamba_head_dim,
            n_groups,
            ssm_state_size,
            conv_kernel,
            use_conv_bias,
            mamba_hidden_act,
            time_step_min,
            time_step_limit,
            n_routed_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            n_shared_experts,
            moe_shared_expert_intermediate_size,
            mlp_hidden_act,
            norm_topk_prob,
            routed_scaling_factor,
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
        let check_u32 = |name: &str, value: usize| -> Result<()> {
            u32::try_from(value).map_err(|_| {
                EmitError::Other(format!("Nemotron-H: {name} ({value}) exceeds u32::MAX"))
            })?;
            Ok(())
        };
        let mul = |a: usize, b: usize, what: &str| -> Result<usize> {
            a.checked_mul(b)
                .ok_or_else(|| EmitError::Other(format!("Nemotron-H: {what} overflows")))
        };
        let add = |a: usize, b: usize, what: &str| -> Result<usize> {
            a.checked_add(b)
                .ok_or_else(|| EmitError::Other(format!("Nemotron-H: {what} overflows")))
        };

        if [self.hidden_size, self.num_hidden_layers, self.vocab_size].contains(&0) {
            return Err(EmitError::Other(
                "invalid Nemotron-H model dimensions".into(),
            ));
        }
        for (name, val) in [
            ("hidden_size", self.hidden_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("vocab_size", self.vocab_size),
            ("intermediate_size", self.intermediate_size),
            ("max_position_embeddings", self.max_position_embeddings),
            ("num_attention_heads", self.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads),
            ("head_dim", self.head_dim),
            ("n_routed_experts", self.n_routed_experts),
            ("num_experts_per_tok", self.num_experts_per_tok),
        ] {
            check_u32(name, val)?;
        }
        mul(
            self.vocab_size,
            self.hidden_size,
            "vocab_size * hidden_size",
        )?;

        if !self.layer_norm_epsilon.is_finite() || self.layer_norm_epsilon <= 0.0 {
            return Err(EmitError::Other(
                "Nemotron-H: layer_norm_epsilon must be finite and positive".into(),
            ));
        }

        let pattern_len = self.hybrid_override_pattern.chars().count();
        if pattern_len != self.num_hidden_layers {
            return Err(EmitError::Other(format!(
                "Nemotron-H hybrid_override_pattern length {pattern_len} != num_hidden_layers {}",
                self.num_hidden_layers
            )));
        }

        let mut has_mamba = false;
        let mut has_attn = false;
        let mut has_moe = false;
        let mut has_mlp = false;
        for ch in self.hybrid_override_pattern.chars() {
            match NemotronHBlockKind::from_pattern_char(ch)? {
                NemotronHBlockKind::Mamba => has_mamba = true,
                NemotronHBlockKind::Attention => has_attn = true,
                NemotronHBlockKind::Moe => has_moe = true,
                NemotronHBlockKind::Mlp => has_mlp = true,
            }
        }

        if self.attention_bias {
            return Err(EmitError::Other(
                "Nemotron-H: attention_bias true is not supported, only false".into(),
            ));
        }
        if !self.mamba_hidden_act.eq_ignore_ascii_case("silu") {
            return Err(EmitError::Other(format!(
                "Nemotron-H: mamba_hidden_act '{}' is not supported, only 'silu'",
                self.mamba_hidden_act
            )));
        }
        if !self.mlp_hidden_act.eq_ignore_ascii_case("relu2") {
            return Err(EmitError::Other(format!(
                "Nemotron-H: mlp_hidden_act '{}' is not supported, only 'relu2'",
                self.mlp_hidden_act
            )));
        }

        if has_mamba {
            if [
                self.mamba_num_heads,
                self.mamba_head_dim,
                self.n_groups,
                self.ssm_state_size,
                self.conv_kernel,
            ]
            .contains(&0)
                || !self.mamba_num_heads.is_multiple_of(self.n_groups)
            {
                return Err(EmitError::Other(
                    "invalid Nemotron-H Mamba-2 dimensions".into(),
                ));
            }
            let d_inner = mul(self.mamba_num_heads, self.mamba_head_dim, "d_inner")?;
            check_u32("d_inner", d_inner)?;
            let bc_dim = mul(
                2,
                mul(
                    self.n_groups,
                    self.ssm_state_size,
                    "n_groups * ssm_state_size",
                )?,
                "2 * n_groups * ssm_state_size",
            )?;
            let conv_dim = add(d_inner, bc_dim, "conv_dim")?;
            let in_proj_dim = add(
                add(d_inner, conv_dim, "d_inner + conv_dim")?,
                self.mamba_num_heads,
                "in_proj_dim",
            )?;
            check_u32("in_proj_dim", in_proj_dim)?;
            mul(conv_dim, self.conv_kernel, "conv_dim * conv_kernel")?;
            mul(d_inner, self.ssm_state_size, "d_inner * ssm_state_size")?;
            mul(in_proj_dim, self.hidden_size, "in_proj_dim * hidden_size")?;
            mul(d_inner, self.hidden_size, "d_inner * hidden_size")?;
            if !self.time_step_min.is_finite() || self.time_step_min < 0.0 {
                return Err(EmitError::Other(
                    "Nemotron-H: time_step_min must be finite and nonnegative".into(),
                ));
            }
            if let Some((lo, hi)) = self.time_step_limit {
                if !lo.is_finite() || lo < 0.0 {
                    return Err(EmitError::Other(
                        "Nemotron-H: time_step_limit[0] must be finite and nonnegative".into(),
                    ));
                }
                if let Some(upper) = hi
                    && (!upper.is_finite() || upper < lo)
                {
                    return Err(EmitError::Other(
                        "Nemotron-H: time_step_limit[1] must be finite and >= time_step_limit[0]"
                            .into(),
                    ));
                }
            }
        }

        if has_attn {
            if [
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim,
            ]
            .contains(&0)
                || !self
                    .num_attention_heads
                    .is_multiple_of(self.num_key_value_heads)
            {
                return Err(EmitError::Other(
                    "invalid Nemotron-H attention dimensions".into(),
                ));
            }
            let q_dim = mul(self.num_attention_heads, self.head_dim, "q_dim")?;
            let kv_dim = mul(self.num_key_value_heads, self.head_dim, "kv_dim")?;
            check_u32("q_dim", q_dim)?;
            let qkv_dim = add(q_dim, mul(2, kv_dim, "2 * kv_dim")?, "qkv_dim")?;
            check_u32("qkv_dim", qkv_dim)?;
            mul(qkv_dim, self.hidden_size, "qkv_dim * hidden_size")?;
        }

        if has_moe {
            if [
                self.n_routed_experts,
                self.num_experts_per_tok,
                self.moe_intermediate_size,
            ]
            .contains(&0)
                || self.num_experts_per_tok > self.n_routed_experts
            {
                return Err(EmitError::Other("invalid Nemotron-H MoE dimensions".into()));
            }
            if !self.routed_scaling_factor.is_finite() || self.routed_scaling_factor <= 0.0 {
                return Err(EmitError::Other(
                    "Nemotron-H: routed_scaling_factor must be finite and positive".into(),
                ));
            }
            check_u32("moe_intermediate_size", self.moe_intermediate_size)?;
            mul(
                self.n_routed_experts,
                self.hidden_size,
                "n_routed_experts * hidden_size",
            )?;
            let expert_elems = mul(
                self.moe_intermediate_size,
                self.hidden_size,
                "moe_intermediate_size * hidden_size",
            )?;
            mul(
                self.n_routed_experts,
                expert_elems,
                "n_routed_experts * moe_intermediate_size * hidden_size",
            )?;
            if self.n_shared_experts > 0 {
                if self.moe_shared_expert_intermediate_size == 0 {
                    return Err(EmitError::Other(
                        "Nemotron-H: moe_shared_expert_intermediate_size must be positive when n_shared_experts > 0"
                            .into(),
                    ));
                }
                check_u32(
                    "moe_shared_expert_intermediate_size",
                    self.moe_shared_expert_intermediate_size,
                )?;
                mul(
                    self.moe_shared_expert_intermediate_size,
                    self.hidden_size,
                    "shared_intermediate_size * hidden_size",
                )?;
            }
        }

        if has_mlp {
            if self.intermediate_size == 0 {
                return Err(EmitError::Other(
                    "Nemotron-H: intermediate_size must be positive for '-' MLP layers".into(),
                ));
            }
            mul(
                self.intermediate_size,
                self.hidden_size,
                "intermediate_size * hidden_size",
            )?;
        }

        Ok(())
    }

    #[cfg(test)]
    /// Tiny 3-layer `"M*E"` synthetic Nemotron-H model (`L0 = Mamba-2`, `L1 = NoPE Attention`,
    /// `L2 = ReLU^2` MoE with 8 experts / top-2 + 1 shared expert) using the standard 256-channel
    /// test geometry.
    pub fn synthetic_tiny() -> Self {
        Self {
            model_name: "synthetic-nemotron-h-3L-256".to_string(),
            model_type: "nemotron_h".to_string(),
            hybrid_override_pattern: "M*E".to_string(),
            num_hidden_layers: 3,
            hidden_size: 256,
            intermediate_size: 256,
            vocab_size: 256,
            max_position_embeddings: 4096,
            layer_norm_epsilon: 1e-5,
            tie_word_embeddings: false,
            bos_token_id: Some(1),
            eos_token_ids: vec![11],
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            attention_bias: false,
            mamba_num_heads: 8,
            mamba_head_dim: 32,
            n_groups: 2,
            ssm_state_size: 16,
            conv_kernel: 4,
            use_conv_bias: true,
            mamba_hidden_act: "silu".to_string(),
            time_step_min: 0.001,
            time_step_limit: Some((0.0, None)),
            n_routed_experts: 8,
            num_experts_per_tok: 2,
            moe_intermediate_size: 256,
            n_shared_experts: 1,
            moe_shared_expert_intermediate_size: 256,
            mlp_hidden_act: "relu2".to_string(),
            norm_topk_prob: true,
            routed_scaling_factor: 2.5,
        }
    }

    pub fn block_kind(&self, l: usize) -> Result<NemotronHBlockKind> {
        let ch = self.hybrid_override_pattern.chars().nth(l).ok_or_else(|| {
            EmitError::Other(format!(
                "layer index {l} out of range for pattern '{}'",
                self.hybrid_override_pattern
            ))
        })?;
        NemotronHBlockKind::from_pattern_char(ch)
    }

    #[inline]
    pub fn d_inner(&self) -> usize {
        self.mamba_num_heads * self.mamba_head_dim
    }

    #[inline]
    pub fn conv_dim(&self) -> usize {
        self.d_inner() + 2 * self.n_groups * self.ssm_state_size
    }

    #[inline]
    pub fn in_proj_dim(&self) -> usize {
        self.d_inner() + self.conv_dim() + self.mamba_num_heads
    }

    #[inline]
    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    #[inline]
    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    #[inline]
    pub fn shared_intermediate_size(&self) -> usize {
        if self.n_shared_experts == 0 {
            0
        } else {
            self.moe_shared_expert_intermediate_size
        }
    }

    /// Effective Mamba-2 `dt` floor: `time_step_limit[0]` when present, otherwise zero.
    /// `time_step_min` only sets the initial `dt_bias` before training.
    #[inline]
    pub fn effective_dt_min(&self) -> f32 {
        self.time_step_limit.map_or(0.0, |(lo, _)| lo)
    }

    /// Effective Mamba-2 `dt` ceiling: `time_step_limit[1]` when present and finite, else `None`.
    #[inline]
    pub fn effective_dt_max(&self) -> Option<f32> {
        self.time_step_limit
            .and_then(|(_, hi)| hi)
            .filter(|v| v.is_finite())
    }

    fn layers_to_emit(&self, opts: &CompileLlmOptions) -> usize {
        opts.max_layers
            .unwrap_or(self.num_hidden_layers)
            .min(self.num_hidden_layers)
    }

    // Projection shapes are in [output channels, input channels] order.
    fn layer_projections(&self, l: usize, fused: bool) -> Result<Vec<(&'static str, [usize; 2])>> {
        let h = self.hidden_size;
        let mut projections = Vec::new();
        match self.block_kind(l)? {
            NemotronHBlockKind::Mamba => {
                projections.extend([
                    ("mamba_in_proj", [self.in_proj_dim(), h]),
                    ("mamba_out_proj", [h, self.d_inner()]),
                ]);
            }
            NemotronHBlockKind::Attention => {
                let q = self.q_dim();
                let kv = self.kv_dim();
                if fused {
                    projections.push(("qkv_proj", [q + 2 * kv, h]));
                } else {
                    projections.extend([
                        ("q_proj", [q, h]),
                        ("k_proj", [kv, h]),
                        ("v_proj", [kv, h]),
                    ]);
                }
                projections.push(("o_proj", [h, q]));
            }
            NemotronHBlockKind::Moe => {
                let si = self.shared_intermediate_size();
                if si > 0 {
                    projections
                        .extend([("shared_up_proj", [si, h]), ("shared_down_proj", [h, si])]);
                }
                let mi = self.moe_intermediate_size;
                projections.extend([("moe_up_proj", [mi, h]), ("moe_down_proj", [h, mi])]);
            }
            NemotronHBlockKind::Mlp => {
                let inter = self.intermediate_size;
                projections.extend([("mlp_up_proj", [inter, h]), ("mlp_down_proj", [h, inter])]);
            }
        }
        Ok(projections)
    }

    pub fn emits_any_a16(&self, opts: &CompileLlmOptions) -> bool {
        let uses_a16 = |role: &str| {
            let (input, output) = opts.effective_act_bits_for(role);
            input == 16 || output == 16
        };
        if uses_a16("lm_head") {
            return true;
        }
        for l in 0..self.layers_to_emit(opts) {
            let Ok(projs) = self.layer_projections(l, opts.fuse_qkv_mlp) else {
                continue;
            };
            if projs.into_iter().any(|(role, _)| uses_a16(role)) {
                return true;
            }
        }
        false
    }
}

// ============================================================================
// Weight Source Trait, Safetensors Loader, and Synthetic Model
// ============================================================================

fn check_conv1d_shape(name: &str, shape: &[usize], channels: usize, kernel: usize) -> Result<()> {
    if shape == [channels, 1, kernel] || shape == [channels, kernel] {
        Ok(())
    } else {
        Err(EmitError::Other(format!(
            "{name}: shape {shape:?}, expected [{channels}, 1, {kernel}] or [{channels}, {kernel}]"
        )))
    }
}

pub trait NemotronHWeightSource: Send + Sync {
    fn config(&self) -> &NemotronHConfig;
    /// Return the tensor's shape without reading its values.
    fn tensor_shape(&self, name: &str) -> Option<&[usize]>;

    fn has_tensor(&self, name: &str) -> bool {
        self.tensor_shape(name).is_some()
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

    /// Read `(up_w[I_moe, H], down_w[H, I_moe])` for routed `ReLU^2` expert `e` of layer `l`.
    /// Supports both per-expert keys (`backbone.layers.{l}.mixer.experts.{e}.{up,down}_proj.weight`)
    /// and stacked 3D fallback (`experts.up_proj` + `experts.down_proj`).
    fn read_expert_weights(&self, l: usize, e: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let cfg = self.config();
        let h = cfg.hidden_size;
        let mi = cfg.moe_intermediate_size;
        if let Some([u_key, d_key]) =
            expert_pair_keys(self, &format!("backbone.layers.{l}.mixer.experts.{e}"))
        {
            return Ok((
                self.read_tensor_shaped(&u_key, &[mi, h])?,
                self.read_tensor_shaped(&d_key, &[h, mi])?,
            ));
        }
        let u_all_key = format!("backbone.layers.{l}.mixer.experts.up_proj");
        let d_all_key = format!("backbone.layers.{l}.mixer.experts.down_proj");
        let experts = cfg.n_routed_experts;
        let u_all = self.read_tensor_shaped(&u_all_key, &[experts, mi, h])?;
        let d_all = self.read_tensor_shaped(&d_all_key, &[experts, h, mi])?;
        let stride = mi
            .checked_mul(h)
            .ok_or_else(|| EmitError::Other("expert weight stride overflow".into()))?;
        let uw = u_all
            .chunks_exact(stride)
            .nth(e)
            .ok_or_else(|| {
                EmitError::Other(format!("layer {l}: routed expert {e} is out of range"))
            })?
            .to_vec();
        let dw = d_all
            .chunks_exact(stride)
            .nth(e)
            .ok_or_else(|| {
                EmitError::Other(format!("layer {l}: routed expert {e} is out of range"))
            })?
            .to_vec();
        Ok((uw, dw))
    }

    /// Read `(up_w[I_shared, H], down_w[H, I_shared])` for the shared `ReLU^2` expert of layer `l`.
    fn read_shared_expert_weights(&self, l: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let cfg = self.config();
        let h = cfg.hidden_size;
        let si = cfg.shared_intermediate_size();
        let [u_key, d_key] = shared_expert_weight_keys(self, l)?;
        Ok((
            self.read_tensor_shaped(&u_key, &[si, h])?,
            self.read_tensor_shaped(&d_key, &[h, si])?,
        ))
    }

    /// Read `(router_w[E, H], optional router_bias[E])` for MoE layer `l`.
    fn read_router_weights(&self, l: usize) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let cfg = self.config();
        let e = cfg.n_routed_experts;
        let w = self.read_tensor_shaped(
            &format!("backbone.layers.{l}.mixer.gate.weight"),
            &[e, cfg.hidden_size],
        )?;
        let corr_key = format!("backbone.layers.{l}.mixer.gate.e_score_correction_bias");
        let bias_key = format!("backbone.layers.{l}.mixer.gate.bias");
        if self.has_tensor(&corr_key) && self.has_tensor(&bias_key) {
            return Err(EmitError::Other(format!(
                "layer {l}: superfluous router bias tensor '{bias_key}' alongside '{corr_key}'"
            )));
        }
        let bias = self
            .read_optional_tensor_shaped(&corr_key, &[e])?
            .or(self.read_optional_tensor_shaped(&bias_key, &[e])?);
        Ok((w, bias))
    }
}

fn expert_pair_keys<S: NemotronHWeightSource + ?Sized>(src: &S, stem: &str) -> Option<[String; 2]> {
    let keys = ["up_proj", "down_proj"].map(|proj| format!("{stem}.{proj}.weight"));
    keys.iter().any(|key| src.has_tensor(key)).then_some(keys)
}

fn shared_expert_weight_keys<S: NemotronHWeightSource + ?Sized>(
    src: &S,
    l: usize,
) -> Result<[String; 2]> {
    let plural = expert_pair_keys(src, &format!("backbone.layers.{l}.mixer.shared_experts"));
    let singular = expert_pair_keys(src, &format!("backbone.layers.{l}.mixer.shared_expert"));
    match (plural, singular) {
        (Some(_), Some(_)) => Err(EmitError::Other(format!(
            "layer {l}: both shared_experts and shared_expert weights are present"
        ))),
        (Some(keys), None) | (None, Some(keys)) => Ok(keys),
        (None, None) => Err(EmitError::Other(format!(
            "layer {l} missing shared_experts/shared_expert up_proj/down_proj weights"
        ))),
    }
}

fn read_mamba_host_weights<S: NemotronHWeightSource>(
    src: &S,
    l: usize,
) -> Result<MambaHostWeights> {
    let cfg = src.config();
    let conv_dim = cfg.conv_dim();
    let d_inner = cfg.d_inner();
    let n_heads = cfg.mamba_num_heads;
    let conv_k = cfg.conv_kernel;
    let mixer = format!("backbone.layers.{l}.mixer");

    let conv_name = format!("{mixer}.conv1d.weight");
    let (conv_shape, conv_w) = src.read_tensor_f32(&conv_name)?;
    check_conv1d_shape(&conv_name, &conv_shape, conv_dim, conv_k)?;
    check_shape(&conv_name, &[conv_w.len()], &[conv_dim * conv_k])?;

    let conv_b_name = format!("{mixer}.conv1d.bias");
    let conv_b = if cfg.use_conv_bias {
        Some(src.read_tensor_shaped(&conv_b_name, &[conv_dim])?)
    } else {
        if src.has_tensor(&conv_b_name) {
            return Err(EmitError::Other(format!(
                "unexpected tensor '{conv_b_name}' with use_conv_bias = false"
            )));
        }
        None
    };

    let a_log = src.read_tensor_shaped(&format!("{mixer}.A_log"), &[n_heads])?;
    let d = src.read_tensor_shaped(&format!("{mixer}.D"), &[n_heads])?;
    let dt_bias = src.read_tensor_shaped(&format!("{mixer}.dt_bias"), &[n_heads])?;
    let norm_w = src.read_tensor_shaped(&format!("{mixer}.norm.weight"), &[d_inner])?;
    Ok(MambaHostWeights {
        conv_w,
        conv_b,
        a_log,
        d,
        dt_bias,
        norm_w,
    })
}

pub struct NemotronHSafetensorsDir {
    dir: PathBuf,
    config: NemotronHConfig,
    config_json: String,
    index: HashMap<String, SafetensorEntry>,
}

impl NemotronHSafetensorsDir {
    pub fn open(dir: &Path) -> Result<Self> {
        let fallback = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("nemotron-h");
        let path = dir.join("config.json");
        let config_json = std::fs::read_to_string(&path)
            .map_err(|e| EmitError::Other(format!("reading {}: {e}", path.display())))?;
        let config = NemotronHConfig::from_hf_config_str(&config_json, fallback)?;
        let index = index_safetensors_dir(dir)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            config,
            config_json,
            index,
        })
    }
}

impl NemotronHWeightSource for NemotronHSafetensorsDir {
    fn config(&self) -> &NemotronHConfig {
        &self.config
    }

    fn tensor_shape(&self, name: &str) -> Option<&[usize]> {
        self.index.get(name).map(|entry| entry.shape.as_slice())
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let ent = self.index.get(name).ok_or_else(|| {
            EmitError::Other(format!(
                "tensor '{name}' missing from Nemotron-H safetensors in {}",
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

/// Deterministic synthetic `NemotronH` model for fast end-to-end compilation & accuracy tests.
#[cfg(test)]
struct SyntheticNemotronHModel {
    pub config: NemotronHConfig,
    pub tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
}

#[cfg(test)]
impl SyntheticNemotronHModel {
    pub fn generate(config: NemotronHConfig, seed: u64) -> Self {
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
        fn make_vec(st: &mut u64, len: usize, base: f32, scale: f32) -> (Vec<usize>, Vec<f32>) {
            let v: Vec<f32> = (0..len).map(|_| base + next_norm(st) * scale).collect();
            (vec![len], v)
        }

        let h = config.hidden_size;
        let d_inner = config.d_inner();
        let conv_dim = config.conv_dim();
        let in_proj_dim = config.in_proj_dim();
        let q_dim = config.q_dim();
        let kv_dim = config.kv_dim();
        let mi = config.moe_intermediate_size;
        let si = config.shared_intermediate_size();
        let inter = config.intermediate_size;

        let inv_h = (h as f32).sqrt().recip() * 0.5;
        let inv_d = (d_inner.max(1) as f32).sqrt().recip() * 0.5;
        let inv_q = (q_dim.max(1) as f32).sqrt().recip() * 0.5;
        let inv_m = (mi.max(1) as f32).sqrt().recip() * 0.35;
        let inv_s = (si.max(1) as f32).sqrt().recip() * 0.35;
        let inv_i = (inter.max(1) as f32).sqrt().recip() * 0.35;

        let mut tensors = BTreeMap::new();
        tensors.insert(
            "backbone.embeddings.weight".into(),
            make_mat(&mut st, config.vocab_size, h, 0.25),
        );

        for l in 0..config.num_hidden_layers {
            tensors.insert(
                format!("backbone.layers.{l}.norm.weight"),
                make_vec(&mut st, h, 1.0, 0.05),
            );
            let kind = config
                .block_kind(l)
                .expect("synthetic config pattern must be valid");
            match kind {
                NemotronHBlockKind::Mamba => {
                    tensors.insert(
                        format!("backbone.layers.{l}.mixer.in_proj.weight"),
                        make_mat(&mut st, in_proj_dim, h, inv_h),
                    );
                    tensors.insert(
                        format!("backbone.layers.{l}.mixer.out_proj.weight"),
                        make_mat(&mut st, h, d_inner, inv_d),
                    );
                    let conv_vals: Vec<f32> = (0..conv_dim * config.conv_kernel)
                        .map(|_| next_norm(&mut st) * 0.25)
                        .collect();
                    tensors.insert(
                        format!("backbone.layers.{l}.mixer.conv1d.weight"),
                        (vec![conv_dim, 1, config.conv_kernel], conv_vals),
                    );
                    if config.use_conv_bias {
                        tensors.insert(
                            format!("backbone.layers.{l}.mixer.conv1d.bias"),
                            make_vec(&mut st, conv_dim, 0.0, 0.05),
                        );
                    }
                    tensors.insert(
                        format!("backbone.layers.{l}.mixer.A_log"),
                        make_vec(&mut st, config.mamba_num_heads, -1.0, 0.25),
                    );
                    tensors.insert(
                        format!("backbone.layers.{l}.mixer.D"),
                        make_vec(&mut st, config.mamba_num_heads, 1.0, 0.1),
                    );
                    tensors.insert(
                        format!("backbone.layers.{l}.mixer.dt_bias"),
                        make_vec(&mut st, config.mamba_num_heads, -2.0, 0.2),
                    );
                    tensors.insert(
                        format!("backbone.layers.{l}.mixer.norm.weight"),
                        make_vec(&mut st, d_inner, 1.0, 0.05),
                    );
                }
                NemotronHBlockKind::Attention => {
                    tensors.insert(
                        format!("backbone.layers.{l}.mixer.q_proj.weight"),
                        make_mat(&mut st, q_dim, h, inv_h),
                    );
                    tensors.insert(
                        format!("backbone.layers.{l}.mixer.k_proj.weight"),
                        make_mat(&mut st, kv_dim, h, inv_h),
                    );
                    tensors.insert(
                        format!("backbone.layers.{l}.mixer.v_proj.weight"),
                        make_mat(&mut st, kv_dim, h, inv_h),
                    );
                    tensors.insert(
                        format!("backbone.layers.{l}.mixer.o_proj.weight"),
                        make_mat(&mut st, h, q_dim, inv_q),
                    );
                }
                NemotronHBlockKind::Moe => {
                    tensors.insert(
                        format!("backbone.layers.{l}.mixer.gate.weight"),
                        make_mat(&mut st, config.n_routed_experts, h, inv_h),
                    );
                    tensors.insert(
                        format!("backbone.layers.{l}.mixer.gate.e_score_correction_bias"),
                        make_vec(&mut st, config.n_routed_experts, 0.0, 0.05),
                    );
                    if si > 0 {
                        tensors.insert(
                            format!("backbone.layers.{l}.mixer.shared_experts.up_proj.weight"),
                            make_mat(&mut st, si, h, inv_h),
                        );
                        tensors.insert(
                            format!("backbone.layers.{l}.mixer.shared_experts.down_proj.weight"),
                            make_mat(&mut st, h, si, inv_s),
                        );
                    }
                    for e in 0..config.n_routed_experts {
                        tensors.insert(
                            format!("backbone.layers.{l}.mixer.experts.{e}.up_proj.weight"),
                            make_mat(&mut st, mi, h, inv_h),
                        );
                        tensors.insert(
                            format!("backbone.layers.{l}.mixer.experts.{e}.down_proj.weight"),
                            make_mat(&mut st, h, mi, inv_m),
                        );
                    }
                }
                NemotronHBlockKind::Mlp => {
                    tensors.insert(
                        format!("backbone.layers.{l}.mixer.up_proj.weight"),
                        make_mat(&mut st, inter, h, inv_h),
                    );
                    tensors.insert(
                        format!("backbone.layers.{l}.mixer.down_proj.weight"),
                        make_mat(&mut st, h, inter, inv_i),
                    );
                }
            }
        }

        tensors.insert(
            "backbone.norm_f.weight".into(),
            make_vec(&mut st, h, 1.0, 0.05),
        );
        if !config.tie_word_embeddings {
            tensors.insert(
                "lm_head.weight".into(),
                make_mat(&mut st, config.vocab_size, h, inv_h),
            );
        }
        Self { config, tensors }
    }
}

#[cfg(test)]
impl NemotronHWeightSource for SyntheticNemotronHModel {
    fn config(&self) -> &NemotronHConfig {
        &self.config
    }

    fn tensor_shape(&self, name: &str) -> Option<&[usize]> {
        self.tensors.get(name).map(|(shape, _)| shape.as_slice())
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        self.tensors.get(name).cloned().ok_or_else(|| {
            EmitError::Other(format!("synthetic Nemotron-H tensor '{name}' missing"))
        })
    }
}

// ============================================================================
// Option & Plan Validation
// ============================================================================

/// Check that the requested options can be applied to Nemotron-H projections.
fn validate_nemotron_h_options(opts: &CompileLlmOptions) -> Result<()> {
    opts.reject_prefill_rows("Nemotron-H")?;
    if !matches!(opts.n40_version, 7 | 8) {
        return Err(EmitError::Other(
            "Nemotron-H --n40-version must be 7 or 8".into(),
        ));
    }
    if !matches!(opts.knobs.in_act_bits, 8 | 16) || !matches!(opts.knobs.out_act_bits, 8 | 16) {
        return Err(EmitError::Other(
            "Nemotron-H activation widths must be 8 or 16".into(),
        ));
    }
    if opts.max_layers == Some(0) {
        return Err(EmitError::Other(
            "Nemotron-H --max-layers must be positive".into(),
        ));
    }
    if opts.prefill_batch != 0 {
        return Err(EmitError::Other(
            "Nemotron-H emits single-row programs. Use --prefill-batch 0".into(),
        ));
    }
    if matches!(opts.weight_method, WeightQuantMethod::SmoothQuant { .. })
        || opts.smooth_alpha.is_some()
    {
        return Err(EmitError::Other(
            "Nemotron-H does not support --weights smoothquant or --smooth-alpha".into(),
        ));
    }
    if opts.imatrix.is_some() || opts.calib_prior_lambda.is_some() {
        return Err(EmitError::Other(
            "Nemotron-H does not support --imatrix or --imatrix-lambda".into(),
        ));
    }
    if matches!(opts.core_mode, CoreMode::Multi | CoreMode::All) {
        return Err(EmitError::Other(
            "Nemotron-H --core-mode must be single, global4 or global8".into(),
        ));
    }
    if opts.decode_global4 && opts.core_mode != CoreMode::Global8 {
        return Err(EmitError::Other(
            "Nemotron-H --decode-global4 requires --core-mode global8".into(),
        ));
    }
    if let WeightQuantMethod::Gptq { damp_percent, .. } = opts.weight_method
        && (!damp_percent.is_finite() || damp_percent < 0.0)
    {
        return Err(EmitError::Other(
            "Nemotron-H GPTQ damping must be finite and nonnegative".into(),
        ));
    }
    validate_hadamard_block(opts.hadamard_max_block)
}

/// The checkpoint and options validated before calibration, with static projection shard counts.
pub struct NemotronHCompilePlan<'a, S> {
    src: &'a S,
    opts: &'a CompileLlmOptions,
    expert_bits_map: Option<&'a NemotronHExpertBitsMap>,
    n_layers: usize,
    core_mode: CoreMode,
    static_shards: HashMap<(Option<usize>, &'static str), usize>,
}

impl<S: NemotronHWeightSource> NemotronHCompilePlan<'_, S> {
    pub fn compile(self, calib: Option<&LlamaCalibData>) -> Result<(Vec<u8>, CompileLlmSummary)> {
        compile_nemotron_h_pack(self, calib)
    }
}

/// Refuse `bits_map` rules that match no projection, and rules that give members of Nemotron-H's
/// fused `qkv_proj` different widths.
///
/// Nemotron-H uses 2-projection `ReLU^2` MLPs and shared experts (`shared_up_proj`, `mlp_up_proj`)
/// with no `shared_gate_up_proj`, `gate_up_proj`, or `gdn_in_proj`, so `CompileLlmOptions::validate_bits_map`
/// would falsely reject standalone rules on `shared_up_proj`.
fn validate_nemotron_h_bits_map(
    cfg: &NemotronHConfig,
    opts: &CompileLlmOptions,
    n_layers: usize,
) -> Result<()> {
    // A rule has to name a projection the model has. A map for the first layers only (`max_layers`)
    // may name roles of later ones.
    for rule in &opts.bits_map {
        let mut rule = rule.clone();
        if n_layers < cfg.num_hidden_layers {
            rule.layers = (0..cfg.num_hidden_layers).collect();
        }
        let mut used = rule.role == "lm_head";
        for l in 0..cfg.num_hidden_layers {
            used = used
                || cfg
                    .layer_projections(l, false)?
                    .iter()
                    .any(|(role, _)| CompileLlmOptions::bits_rule_matches(&rule, Some(l), role));
        }
        if !used {
            return Err(EmitError::Other(format!(
                "--bits-map: no Nemotron-H projection matches role '{}' in the rule's layers",
                rule.role
            )));
        }
    }
    if opts.bits_map.is_empty() || !opts.fuse_qkv_mlp {
        return Ok(());
    }
    for l in 0..n_layers {
        if cfg.block_kind(l)? != NemotronHBlockKind::Attention {
            continue;
        }
        let touches_qkv = opts.bits_map.iter().any(|rule| {
            rule.layers.contains(&l)
                && matches!(
                    rule.role.as_str(),
                    "qkv_proj" | "qk_proj" | "q_proj" | "k_proj" | "v_proj"
                )
        });
        if !touches_qkv {
            continue;
        }
        let q = opts.effective_bits_for(Some(l), "q_proj");
        let k = opts.effective_bits_for(Some(l), "k_proj");
        let v = opts.effective_bits_for(Some(l), "v_proj");
        if q != k || k != v {
            return Err(EmitError::Other(format!(
                "--bits-map: fused qkv_proj in layer {l} needs one width for all members, got q_proj={q}, k_proj={k}, v_proj={v} (set every member, or put the rule on qkv_proj)"
            )));
        }
    }
    Ok(())
}

/// Check the projections, bit plans, and required tensor headers without reading weight values.
///
/// For routed experts, this checks only the single-expert per-bank resident limit
/// (`MAX_BANK_WEIGHT_BYTES`), not multi-expert slab totals or whole-model 4-bank card DDR
/// allocation.
pub fn validate_nemotron_h_plan<'a, S: NemotronHWeightSource>(
    src: &'a S,
    opts: &'a CompileLlmOptions,
    expert_bits_map: Option<&'a NemotronHExpertBitsMap>,
) -> Result<NemotronHCompilePlan<'a, S>> {
    let cfg = src.config();
    cfg.validate()?;
    validate_nemotron_h_options(opts)?;
    let n_layers = cfg.layers_to_emit(opts);
    validate_nemotron_h_bits_map(cfg, opts, n_layers)?;
    if let Some(map) = expert_bits_map {
        for (&l, (ub, db)) in map {
            if l >= n_layers {
                return Err(EmitError::Other(format!(
                    "expert_bits_map layer {l} is out of range (expected 0..{n_layers}, model has {} layers)",
                    cfg.num_hidden_layers
                )));
            }
            if cfg.block_kind(l)? != NemotronHBlockKind::Moe {
                return Err(EmitError::Other(format!(
                    "expert_bits_map layer {l} is not an MoE layer"
                )));
            }
            if ub.len() != cfg.n_routed_experts || db.len() != cfg.n_routed_experts {
                return Err(EmitError::Other(format!(
                    "layer {l} expert_bits_map len ({}, {}) != n_routed_experts {}",
                    ub.len(),
                    db.len(),
                    cfg.n_routed_experts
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

        if matches!(role, "moe_up_proj" | "moe_down_proj") {
            let l = layer.expect("routed expert belongs to a layer");
            let widths: Vec<u8> = match expert_bits_map.and_then(|m| m.get(&l)) {
                Some((ub, db)) => {
                    let src_vec = if role == "moe_up_proj" { ub } else { db };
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
                if bits == 6 && !ic.is_multiple_of(128) {
                    return Err(EmitError::Other(format!(
                        "{}: W6 planes require input width ({ic}) divisible by 128",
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
            if bits == 6 && !ic.is_multiple_of(128) {
                return Err(EmitError::Other(format!(
                    "{}: W6 planes require input width ({ic}) divisible by 128",
                    name()
                )));
            }
            let n_shards = compute_shard_count_for_mode_resident_checked(
                oc,
                ic,
                bits,
                opts.oc_shards.max(1),
                role == "lm_head",
                core_mode,
                &[],
                knobs,
            )?;
            if n_shards > 64 {
                return Err(EmitError::Other(format!(
                    "{}: Nemotron-H supports at most 64 projection shards",
                    name()
                )));
            }
            static_shards.insert((layer, role), n_shards);
        }
        Ok(())
    };

    check_projection(None, "lm_head", [cfg.vocab_size, cfg.hidden_size])?;
    for l in 0..n_layers {
        for (role, shape) in cfg.layer_projections(l, opts.fuse_qkv_mlp)? {
            check_projection(Some(l), role, shape)?;
        }
    }
    validate_checkpoint_tensors(src, n_layers)?;
    Ok(NemotronHCompilePlan {
        src,
        opts,
        expert_bits_map,
        n_layers,
        core_mode,
        static_shards,
    })
}

fn validate_checkpoint_tensors<S: NemotronHWeightSource>(src: &S, n_layers: usize) -> Result<()> {
    let cfg = src.config();
    let check = |name: &str, expected: &[usize]| -> Result<()> {
        let shape = src
            .tensor_shape(name)
            .ok_or_else(|| EmitError::Other(format!("missing Nemotron-H tensor '{name}'")))?;
        check_shape(name, shape, expected)
    };
    let refuse_if_present = |name: &str, reason: &str| -> Result<()> {
        if src.has_tensor(name) {
            return Err(EmitError::Other(format!(
                "unexpected Nemotron-H tensor '{name}' ({reason})"
            )));
        }
        Ok(())
    };

    let h = cfg.hidden_size;
    let si = cfg.shared_intermediate_size();
    let mi = cfg.moe_intermediate_size;
    let inter = cfg.intermediate_size;

    check("backbone.embeddings.weight", &[cfg.vocab_size, h])?;
    check("backbone.norm_f.weight", &[h])?;
    if !cfg.tie_word_embeddings {
        check("lm_head.weight", &[cfg.vocab_size, h])?;
    }

    for l in 0..n_layers {
        check(&format!("backbone.layers.{l}.norm.weight"), &[h])?;
        let mixer = format!("backbone.layers.{l}.mixer");
        match cfg.block_kind(l)? {
            NemotronHBlockKind::Mamba => {
                let d_inner = cfg.d_inner();
                let conv_dim = cfg.conv_dim();
                let in_proj_dim = cfg.in_proj_dim();
                check(&format!("{mixer}.in_proj.weight"), &[in_proj_dim, h])?;
                check(&format!("{mixer}.out_proj.weight"), &[h, d_inner])?;
                refuse_if_present(&format!("{mixer}.in_proj.bias"), "mamba_proj_bias = false")?;
                refuse_if_present(&format!("{mixer}.out_proj.bias"), "mamba_proj_bias = false")?;
                let conv_name = format!("{mixer}.conv1d.weight");
                let conv_shape = src.tensor_shape(&conv_name).ok_or_else(|| {
                    EmitError::Other(format!("missing Nemotron-H tensor '{conv_name}'"))
                })?;
                check_conv1d_shape(&conv_name, conv_shape, conv_dim, cfg.conv_kernel)?;
                let conv_b = format!("{mixer}.conv1d.bias");
                if cfg.use_conv_bias {
                    check(&conv_b, &[conv_dim])?;
                } else {
                    refuse_if_present(&conv_b, "use_conv_bias = false")?;
                }
                check(&format!("{mixer}.A_log"), &[cfg.mamba_num_heads])?;
                check(&format!("{mixer}.D"), &[cfg.mamba_num_heads])?;
                check(&format!("{mixer}.dt_bias"), &[cfg.mamba_num_heads])?;
                check(&format!("{mixer}.norm.weight"), &[d_inner])?;
            }
            NemotronHBlockKind::Attention => {
                let q_dim = cfg.q_dim();
                let kv_dim = cfg.kv_dim();
                for (proj, shape) in [
                    ("q_proj", [q_dim, h]),
                    ("k_proj", [kv_dim, h]),
                    ("v_proj", [kv_dim, h]),
                    ("o_proj", [h, q_dim]),
                ] {
                    check(&format!("{mixer}.{proj}.weight"), &shape)?;
                    refuse_if_present(&format!("{mixer}.{proj}.bias"), "attention_bias = false")?;
                }
            }
            NemotronHBlockKind::Moe => {
                let experts = cfg.n_routed_experts;
                check(&format!("{mixer}.gate.weight"), &[experts, h])?;
                let corr_key = format!("{mixer}.gate.e_score_correction_bias");
                let bias_key = format!("{mixer}.gate.bias");
                if src.has_tensor(&corr_key) && src.has_tensor(&bias_key) {
                    return Err(EmitError::Other(format!(
                        "layer {l}: superfluous router bias tensor '{bias_key}' alongside '{corr_key}'"
                    )));
                }
                if src.has_tensor(&corr_key) {
                    check(&corr_key, &[experts])?;
                } else if src.has_tensor(&bias_key) {
                    check(&bias_key, &[experts])?;
                }

                if si > 0 {
                    let [su_key, sd_key] = shared_expert_weight_keys(src, l)?;
                    check(&su_key, &[si, h])?;
                    check(&sd_key, &[h, si])?;
                    for stem in ["shared_experts", "shared_expert"] {
                        refuse_if_present(
                            &format!("{mixer}.{stem}.gate_proj.weight"),
                            "Nemotron-H uses 2-projection ReLU^2",
                        )?;
                        refuse_if_present(
                            &format!("{mixer}.{stem}.up_proj.bias"),
                            "mlp_bias = false",
                        )?;
                        refuse_if_present(
                            &format!("{mixer}.{stem}.down_proj.bias"),
                            "mlp_bias = false",
                        )?;
                    }
                } else {
                    for stem in ["shared_experts", "shared_expert"] {
                        for proj in ["up_proj", "down_proj", "gate_proj"] {
                            refuse_if_present(
                                &format!("{mixer}.{stem}.{proj}.weight"),
                                "n_shared_experts = 0",
                            )?;
                        }
                    }
                }

                let mut per_expert_found = 0usize;
                let mut first_missing: Option<usize> = None;
                for e in 0..experts {
                    let stem = format!("{mixer}.experts.{e}");
                    refuse_if_present(
                        &format!("{stem}.gate_proj.weight"),
                        "Nemotron-H uses 2-projection ReLU^2",
                    )?;
                    refuse_if_present(&format!("{stem}.up_proj.bias"), "mlp_bias = false")?;
                    refuse_if_present(&format!("{stem}.down_proj.bias"), "mlp_bias = false")?;
                    if let Some([u_key, d_key]) = expert_pair_keys(src, &stem) {
                        check(&u_key, &[mi, h])?;
                        check(&d_key, &[h, mi])?;
                        per_expert_found += 1;
                    } else if first_missing.is_none() {
                        first_missing = Some(e);
                    }
                }
                let u_all_key = format!("{mixer}.experts.up_proj");
                let d_all_key = format!("{mixer}.experts.down_proj");
                let has_stacked = src.has_tensor(&u_all_key) || src.has_tensor(&d_all_key);
                if per_expert_found == experts {
                    if has_stacked {
                        return Err(EmitError::Other(format!(
                            "layer {l}: superfluous stacked expert weights alongside per-expert weights"
                        )));
                    }
                } else if per_expert_found == 0 {
                    check(&u_all_key, &[experts, mi, h])?;
                    check(&d_all_key, &[experts, h, mi])?;
                } else if let Some(missing_e) = first_missing {
                    return Err(EmitError::Other(format!(
                        "missing Nemotron-H tensor '{mixer}.experts.{missing_e}.up_proj.weight'"
                    )));
                }
            }
            NemotronHBlockKind::Mlp => {
                check(&format!("{mixer}.up_proj.weight"), &[inter, h])?;
                check(&format!("{mixer}.down_proj.weight"), &[h, inter])?;
                refuse_if_present(
                    &format!("{mixer}.gate_proj.weight"),
                    "Nemotron-H uses 2-projection ReLU^2",
                )?;
                refuse_if_present(&format!("{mixer}.up_proj.bias"), "mlp_bias = false")?;
                refuse_if_present(&format!("{mixer}.down_proj.bias"), "mlp_bias = false")?;
            }
        }
    }
    Ok(())
}

fn validate_nemotron_h_gptq_inputs<S: NemotronHWeightSource>(
    plan: &NemotronHCompilePlan<'_, S>,
    calib: Option<&LlamaCalibData>,
) -> Result<()> {
    if !matches!(plan.opts.weight_method, WeightQuantMethod::Gptq { .. }) {
        return Ok(());
    }
    let Some(calib) = calib else {
        return Err(EmitError::Other(
            "Nemotron-H --weights gptq requires calibration tokens".into(),
        ));
    };
    let cfg = plan.src.config();
    let h = cfg.hidden_size;
    let si = cfg.shared_intermediate_size();
    let mi = cfg.moe_intermediate_size;
    let inter = cfg.intermediate_size;

    let check_static = |calib_key: &str, ic: usize| -> Result<()> {
        let xs = calib
            .calib_inputs
            .get(calib_key)
            .filter(|xs| !xs.is_empty())
            .ok_or_else(|| {
                EmitError::Other(format!(
                    "Nemotron-H GPTQ requires calibration activations for '{calib_key}'. Supply calibration tokens that exercise this projection"
                ))
            })?;
        validate_gptq_calib_rows(xs, ic, calib_key)
    };

    for l in 0..plan.n_layers {
        match cfg.block_kind(l)? {
            NemotronHBlockKind::Mamba => {
                check_static(&format!("layer_{l:02}_mamba_in_proj"), h)?;
                check_static(&format!("layer_{l:02}_mamba_out_proj"), cfg.d_inner())?;
            }
            NemotronHBlockKind::Attention => {
                check_static(&format!("layer_{l:02}_q_proj"), h)?;
                check_static(&format!("layer_{l:02}_o_proj"), cfg.q_dim())?;
            }
            NemotronHBlockKind::Moe => {
                if si > 0 {
                    check_static(&format!("layer_{l:02}_shared_up_proj"), h)?;
                    check_static(&format!("layer_{l:02}_shared_down_proj"), si)?;
                }
                for (bank_tag, ic) in [("up", h), ("down", mi)] {
                    for eid in 0..cfg.n_routed_experts {
                        let ckey = format!("layer_{l:02}_moe_e{eid:03}_{bank_tag}");
                        let xs = calib.calib_inputs.get(&ckey).ok_or_else(|| {
                            EmitError::Other(format!(
                                "Nemotron-H GPTQ requires calibration activations for '{ckey}'. Supply calibration tokens that exercise this projection"
                            ))
                        })?;
                        if !xs.is_empty() {
                            validate_gptq_calib_rows(xs, ic, &ckey)?;
                        }
                    }
                }
            }
            NemotronHBlockKind::Mlp => {
                check_static(&format!("layer_{l:02}_mlp_up_proj"), h)?;
                check_static(&format!("layer_{l:02}_mlp_down_proj"), inter)?;
            }
        }
    }
    check_static("lm_head", h)
}

// ============================================================================
// FP32 Forward Pass + Per-Role & Per-Expert Calibration
// ============================================================================

fn quantize_embed_rows_q8(embed: &[f32], vocab: usize, h: usize) -> (Vec<u8>, Vec<f32>) {
    let mut q8 = vec![0u8; vocab * h];
    let mut scales = vec![1.0f32; vocab];
    for (r, scale_out) in scales.iter_mut().enumerate() {
        let row = &embed[r * h..(r + 1) * h];
        let amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let sc = if amax > 0.0 { amax / 127.0 } else { 1.0 };
        let inv = 1.0 / sc;
        *scale_out = sc;
        let dst = &mut q8[r * h..(r + 1) * h];
        for (d, &v) in dst.iter_mut().zip(row.iter()) {
            *d = (v * inv).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
    (q8, scales)
}

/// Collect per-projection output scales and, for GPTQ, the projection inputs.
pub fn calibrate_nemotron_h_fp32_chunks_rot<S: NemotronHWeightSource>(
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

fn forward_fp32<S: NemotronHWeightSource>(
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
            "Nemotron-H --max-layers must be positive".into(),
        ));
    }
    let h = cfg.hidden_size;
    let mi = cfg.moe_intermediate_size;
    let si = cfg.shared_intermediate_size();
    let inter = cfg.intermediate_size;
    let eps = cfg.layer_norm_epsilon;

    let embed = src.read_tensor_shaped("backbone.embeddings.weight", &[cfg.vocab_size, h])?;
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
        let norm_w = src.read_tensor_shaped(&format!("backbone.layers.{l}.norm.weight"), &[h])?;
        let xns: Vec<Vec<f32>> = h_states
            .iter()
            .map(|hv| rms_norm_f32(hv, &norm_w, eps))
            .collect();

        match cfg.block_kind(l)? {
            NemotronHBlockKind::Mamba => {
                let d_inner = cfg.d_inner();
                let conv_dim = cfg.conv_dim();
                let in_proj_dim = cfg.in_proj_dim();
                let in_w = src.read_tensor_shaped(
                    &format!("backbone.layers.{l}.mixer.in_proj.weight"),
                    &[in_proj_dim, h],
                )?;
                let out_w = src.read_tensor_shaped(
                    &format!("backbone.layers.{l}.mixer.out_proj.weight"),
                    &[h, d_inner],
                )?;
                let host = read_mamba_host_weights(src, l)?;

                let proj_outs = matmul_batch_f32(&xns, &in_w, in_proj_dim, h);
                record_calib_proj(
                    &mut calib,
                    &format!("layer_{l:02}_mamba_in_proj"),
                    &xns,
                    &proj_outs,
                    in_proj_dim,
                    collect_inputs,
                    hadamard_max_block,
                );

                let km1 = cfg.conv_kernel.saturating_sub(1);
                let mut yns = Vec::with_capacity(total_tok);
                let mut cursor = 0usize;
                for &clen in &chunk_lens {
                    let mut conv_state = vec![0.0f32; conv_dim * km1];
                    let mut ssm_state = vec![0.0f32; d_inner * cfg.ssm_state_size];
                    for pos in 0..clen {
                        let yn = mamba2_step_f32(
                            &proj_outs[cursor + pos],
                            &host,
                            &mut conv_state,
                            &mut ssm_state,
                            cfg,
                        );
                        yns.push(yn);
                    }
                    cursor += clen;
                }
                let outs = matmul_batch_f32(&yns, &out_w, h, d_inner);
                record_calib_proj(
                    &mut calib,
                    &format!("layer_{l:02}_mamba_out_proj"),
                    &yns,
                    &outs,
                    h,
                    collect_inputs,
                    hadamard_max_block,
                );
                for (hv, ov) in h_states.iter_mut().zip(outs.iter()) {
                    for (a, &b) in hv.iter_mut().zip(ov.iter()) {
                        *a += b;
                    }
                }
            }
            NemotronHBlockKind::Attention => {
                let q_dim = cfg.q_dim();
                let kv_dim = cfg.kv_dim();
                let qw = src.read_tensor_shaped(
                    &format!("backbone.layers.{l}.mixer.q_proj.weight"),
                    &[q_dim, h],
                )?;
                let kw = src.read_tensor_shaped(
                    &format!("backbone.layers.{l}.mixer.k_proj.weight"),
                    &[kv_dim, h],
                )?;
                let vw = src.read_tensor_shaped(
                    &format!("backbone.layers.{l}.mixer.v_proj.weight"),
                    &[kv_dim, h],
                )?;
                let ow = src.read_tensor_shaped(
                    &format!("backbone.layers.{l}.mixer.o_proj.weight"),
                    &[h, q_dim],
                )?;

                let qs = matmul_batch_f32(&xns, &qw, q_dim, h);
                let ks = matmul_batch_f32(&xns, &kw, kv_dim, h);
                let vs = matmul_batch_f32(&xns, &vw, kv_dim, h);
                record_calib_proj(
                    &mut calib,
                    &format!("layer_{l:02}_q_proj"),
                    &xns,
                    &qs,
                    q_dim,
                    collect_inputs,
                    hadamard_max_block,
                );
                record_calib_proj(
                    &mut calib,
                    &format!("layer_{l:02}_k_proj"),
                    &xns,
                    &ks,
                    kv_dim,
                    false,
                    hadamard_max_block,
                );
                record_calib_proj(
                    &mut calib,
                    &format!("layer_{l:02}_v_proj"),
                    &xns,
                    &vs,
                    kv_dim,
                    false,
                    hadamard_max_block,
                );

                let attns = attention_chunks(cfg, &chunk_lens, [&qs, &ks, &vs]);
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
            }
            NemotronHBlockKind::Moe => {
                let (router_w, router_bias) = src.read_router_weights(l)?;
                let mut ffn_outs = vec![vec![0.0f32; h]; total_tok];

                if si > 0 {
                    let (suw, sdw) = src.read_shared_expert_weights(l)?;
                    let sus = matmul_batch_f32(&xns, &suw, si, h);
                    let sacts: Vec<Vec<f32>> = sus.iter().map(|u| relu2_vec(u)).collect();
                    let sds = matmul_batch_f32(&sacts, &sdw, h, si);
                    record_calib_proj(
                        &mut calib,
                        &format!("layer_{l:02}_shared_up_proj"),
                        &xns,
                        &sus,
                        si,
                        collect_inputs,
                        hadamard_max_block,
                    );
                    record_calib_proj(
                        &mut calib,
                        &format!("layer_{l:02}_shared_down_proj"),
                        &sacts,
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

                let mut expert_tokens: Vec<Vec<(usize, f32)>> =
                    vec![Vec::new(); cfg.n_routed_experts];
                for (t, xn) in xns.iter().enumerate() {
                    let routed = route_token_f32(
                        xn,
                        &router_w,
                        router_bias.as_deref(),
                        cfg.n_routed_experts,
                        cfg.num_experts_per_tok,
                        cfg.norm_topk_prob,
                        cfg.routed_scaling_factor,
                    );
                    for (eid, wt) in routed {
                        expert_tokens[eid].push((t, wt));
                    }
                }
                for (e, toks) in expert_tokens.iter().enumerate() {
                    let up_key = format!("layer_{l:02}_moe_e{e:03}_up");
                    let down_key = format!("layer_{l:02}_moe_e{e:03}_down");
                    if toks.is_empty() {
                        // An empty entry records a routed expert with zero calibration tokens.
                        if collect_inputs {
                            calib.calib_inputs.insert(up_key, Vec::new());
                            calib.calib_inputs.insert(down_key, Vec::new());
                        }
                        continue;
                    }
                    let (uw, dw) = src.read_expert_weights(l, e)?;
                    let ex_xs: Vec<Vec<f32>> = toks.iter().map(|&(t, _)| xns[t].clone()).collect();
                    let us = matmul_batch_f32(&ex_xs, &uw, mi, h);
                    let acts: Vec<Vec<f32>> = us.iter().map(|u| relu2_vec(u)).collect();
                    let ds = matmul_batch_f32(&acts, &dw, h, mi);
                    record_calib_proj(
                        &mut calib,
                        &up_key,
                        &ex_xs,
                        &us,
                        mi,
                        collect_inputs,
                        hadamard_max_block,
                    );
                    record_calib_proj(
                        &mut calib,
                        &down_key,
                        &acts,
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
            NemotronHBlockKind::Mlp => {
                let uw = src.read_tensor_shaped(
                    &format!("backbone.layers.{l}.mixer.up_proj.weight"),
                    &[inter, h],
                )?;
                let dw = src.read_tensor_shaped(
                    &format!("backbone.layers.{l}.mixer.down_proj.weight"),
                    &[h, inter],
                )?;
                let us = matmul_batch_f32(&xns, &uw, inter, h);
                let acts: Vec<Vec<f32>> = us.iter().map(|u| relu2_vec(u)).collect();
                let ds = matmul_batch_f32(&acts, &dw, h, inter);
                record_calib_proj(
                    &mut calib,
                    &format!("layer_{l:02}_mlp_up_proj"),
                    &xns,
                    &us,
                    inter,
                    collect_inputs,
                    hadamard_max_block,
                );
                record_calib_proj(
                    &mut calib,
                    &format!("layer_{l:02}_mlp_down_proj"),
                    &acts,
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
            }
        }
    }

    let final_norm = src.read_tensor_shaped("backbone.norm_f.weight", &[h])?;
    let lm_w = if cfg.tie_word_embeddings {
        src.read_tensor_shaped("backbone.embeddings.weight", &[cfg.vocab_size, h])?
    } else {
        src.read_tensor_shaped("lm_head.weight", &[cfg.vocab_size, h])?
    };
    let lm_xns: Vec<Vec<f32>> = h_states
        .iter()
        .map(|hv| rms_norm_f32(hv, &final_norm, eps))
        .collect();
    let mut all_logits = if retain_logits {
        Vec::with_capacity(total_tok)
    } else {
        Vec::new()
    };
    let lm_rot = (hadamard_max_block > 1).then(|| fwht_vecs(&lm_xns, hadamard_max_block));
    let lm_xns_cal = lm_rot.as_deref().unwrap_or(&lm_xns);
    let mut lm_gmax = 1e-6f32;
    for (batch, batch_cal) in lm_xns.chunks(64).zip(lm_xns_cal.chunks(64)) {
        let ys = matmul_batch_f32(batch, &lm_w, cfg.vocab_size, h);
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
// Compiler: NemotronH -> .n40pack (with Dynamic 4-Bank DDR MoE Expert Slabs)
// ============================================================================

/// Compile a `NemotronHForCausalLM` model into a verified `.n40pack` bundle with compact 4-bank
/// DDR dynamic MoE expert slabs.
pub fn compile_nemotron_h_to_n40pack_calibrated<S: NemotronHWeightSource>(
    src: &S,
    opts: &CompileLlmOptions,
    calib: Option<&LlamaCalibData>,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    validate_nemotron_h_plan(src, opts, None)?.compile(calib)
}

/// Variant of [`compile_nemotron_h_to_n40pack_calibrated`] accepting optional per-layer,
/// per-expert bitwidth overrides (`expert_bits_map`) so colder experts can be packed into
/// narrower width groups alongside wider hot-expert groups.
pub fn compile_nemotron_h_to_n40pack_with_expert_bits<S: NemotronHWeightSource>(
    src: &S,
    opts: &CompileLlmOptions,
    calib: Option<&LlamaCalibData>,
    expert_bits_map: Option<&NemotronHExpertBitsMap>,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    validate_nemotron_h_plan(src, opts, expert_bits_map)?.compile(calib)
}

fn check_out_scales(name: &str, scales: &[f32], oc: usize) -> Result<()> {
    if scales.is_empty() || (scales.len() != oc && scales.len() != 1) {
        return Err(EmitError::Other(format!(
            "calibrated out_scales for '{name}' has len {}, expected 1 or {oc}",
            scales.len()
        )));
    }
    if scales.iter().any(|s| !s.is_finite() || *s <= 0.0) {
        return Err(EmitError::Other(format!(
            "calibrated out_scales for '{name}' contains non-finite or non-positive values"
        )));
    }
    Ok(())
}

fn compile_nemotron_h_pack<S: NemotronHWeightSource>(
    plan: NemotronHCompilePlan<'_, S>,
    calib: Option<&LlamaCalibData>,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    let cfg = plan.src.config();
    let pack_uses_a16 = cfg.emits_any_a16(plan.opts);
    check_a16_calib_entry(pack_uses_a16, plan.opts.allow_uncalibrated_a16, calib)?;
    validate_nemotron_h_gptq_inputs(&plan, calib)?;

    let NemotronHCompilePlan {
        src,
        opts,
        expert_bits_map,
        n_layers,
        core_mode,
        static_shards,
    } = plan;
    let h = cfg.hidden_size;
    let mi = cfg.moe_intermediate_size;
    let si = cfg.shared_intermediate_size();
    let inter = cfg.intermediate_size;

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

    // 1. Q8 host embed_tokens.
    let embed_f32 = src.read_tensor_shaped("backbone.embeddings.weight", &[cfg.vocab_size, h])?;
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
                "Nemotron-H does not support --weights smoothquant or --smooth-alpha".into(),
            ));
        }
    };

    #[allow(clippy::too_many_arguments)]
    let compile_static_proj = |builder: &mut N40PackBuilder,
                               acc: &mut CompileAcc,
                               proj_name: &str,
                               role: &'static str,
                               (scales_key, shared_inputs_key): (&str, Option<&str>),
                               mut w_f32: Vec<f32>,
                               oc: usize,
                               ic: usize,
                               bits: u8,
                               explicit_out_scales: Option<&[f32]>,
                               layer: Option<usize>|
     -> Result<()> {
        acc.observed_bits.insert(bits);
        if opts.hadamard_max_block > 1 {
            let hblk = opts.hadamard_max_block;
            w_f32.par_chunks_mut(ic).for_each(|row| {
                fwht_blocks_inplace(row, hblk);
            });
        }
        let (in_act_bits, out_act_bits) = opts.effective_act_bits_for(role);
        if in_act_bits == 16 || out_act_bits == 16 {
            builder.require_a16_activations();
        }
        if bits == 6 {
            builder.require_w6_planes();
        }

        let (per_ch_out, fallback_override) = if let Some(explicit) = explicit_out_scales {
            check_out_scales(proj_name, explicit, oc)?;
            if explicit.len() == oc {
                (Some(explicit), Some(explicit[0]))
            } else {
                (None, Some(explicit[0]))
            }
        } else if let Some(v) = calib.and_then(|c| c.out_scales.get(scales_key)) {
            check_out_scales(scales_key, v, oc)?;
            if v.len() == oc {
                (Some(v.as_slice()), Some(v[0]))
            } else {
                (None, Some(v[0]))
            }
        } else {
            (None, None)
        };
        if pack_uses_a16
            && per_ch_out.is_none()
            && fallback_override.is_none()
            && !opts.allow_uncalibrated_a16
        {
            return Err(EmitError::Other(format!(
                "projection '{proj_name}' (role '{role}', A{in_act_bits}->O{out_act_bits}) in an A16/O16 pack has no calibrated output scale"
            )));
        }

        let w_row_rms = matrix_row_rms(&w_f32, oc, ic);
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

        let qw = quantize_matrix_strict(
            &w_f32,
            oc,
            ic,
            bits,
            shared_inputs_key.unwrap_or(scales_key),
            opts,
            calib,
        )?;
        drop(w_f32);

        let proj_knobs = opts
            .knobs
            .with_act_bits(in_act_bits, out_act_bits)
            .with_o16_headroom_log2(opts.o16_out_headroom.log2());
        let n_shards = static_shards.get(&(layer, role)).ok_or_else(|| {
            EmitError::Other(format!(
                "{proj_name}: missing projection from Nemotron-H compile plan"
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

    // 2. Compile each hybrid layer 0..n_layers.
    for l in 0..n_layers {
        let norm_w = src.read_tensor_shaped(&format!("backbone.layers.{l}.norm.weight"), &[h])?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_norm"),
                HostTensorDtype::Fp32,
                vec![h as u64],
                &f32_slice_to_le_bytes(&norm_w),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        acc.host_tensors_emitted += 1;

        match cfg.block_kind(l)? {
            NemotronHBlockKind::Mamba => {
                let d_inner = cfg.d_inner();
                let conv_dim = cfg.conv_dim();
                let in_proj_dim = cfg.in_proj_dim();
                let in_w = src.read_tensor_shaped(
                    &format!("backbone.layers.{l}.mixer.in_proj.weight"),
                    &[in_proj_dim, h],
                )?;
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_mamba_in_proj"),
                    "mamba_in_proj",
                    (&format!("layer_{l:02}_mamba_in_proj"), None),
                    in_w,
                    in_proj_dim,
                    h,
                    opts.effective_bits_for(Some(l), "mamba_in_proj"),
                    None,
                    Some(l),
                )?;

                let host = read_mamba_host_weights(src, l)?;
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_mamba_conv_w"),
                        HostTensorDtype::Fp32,
                        vec![conv_dim as u64, cfg.conv_kernel as u64],
                        &f32_slice_to_le_bytes(&host.conv_w),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                acc.host_tensors_emitted += 1;
                if let Some(ref cb) = host.conv_b {
                    builder
                        .add_host_tensor(
                            format!("layer_{l:02}_mamba_conv_b"),
                            HostTensorDtype::Fp32,
                            vec![conv_dim as u64],
                            &f32_slice_to_le_bytes(cb),
                        )
                        .map_err(|e| EmitError::Other(e.to_string()))?;
                    acc.host_tensors_emitted += 1;
                }
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_mamba_a_log"),
                        HostTensorDtype::Fp32,
                        vec![cfg.mamba_num_heads as u64],
                        &f32_slice_to_le_bytes(&host.a_log),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_mamba_d"),
                        HostTensorDtype::Fp32,
                        vec![cfg.mamba_num_heads as u64],
                        &f32_slice_to_le_bytes(&host.d),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_mamba_dt_bias"),
                        HostTensorDtype::Fp32,
                        vec![cfg.mamba_num_heads as u64],
                        &f32_slice_to_le_bytes(&host.dt_bias),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_mamba_norm"),
                        HostTensorDtype::Fp32,
                        vec![d_inner as u64],
                        &f32_slice_to_le_bytes(&host.norm_w),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                acc.host_tensors_emitted += 4;

                let out_w = src.read_tensor_shaped(
                    &format!("backbone.layers.{l}.mixer.out_proj.weight"),
                    &[h, d_inner],
                )?;
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_mamba_out_proj"),
                    "mamba_out_proj",
                    (&format!("layer_{l:02}_mamba_out_proj"), None),
                    out_w,
                    h,
                    d_inner,
                    opts.effective_bits_for(Some(l), "mamba_out_proj"),
                    None,
                    Some(l),
                )?;
            }
            NemotronHBlockKind::Attention => {
                let q_dim = cfg.q_dim();
                let kv_dim = cfg.kv_dim();
                if opts.fuse_qkv_mlp {
                    let qw = src.read_tensor_shaped(
                        &format!("backbone.layers.{l}.mixer.q_proj.weight"),
                        &[q_dim, h],
                    )?;
                    let kw = src.read_tensor_shaped(
                        &format!("backbone.layers.{l}.mixer.k_proj.weight"),
                        &[kv_dim, h],
                    )?;
                    let vw = src.read_tensor_shaped(
                        &format!("backbone.layers.{l}.mixer.v_proj.weight"),
                        &[kv_dim, h],
                    )?;
                    let mut w_qkv = Vec::with_capacity((q_dim + 2 * kv_dim) * h);
                    w_qkv.extend_from_slice(&qw);
                    w_qkv.extend_from_slice(&kw);
                    w_qkv.extend_from_slice(&vw);
                    let fused_out: Option<Vec<f32>> = match calib {
                        Some(c) => {
                            let qk = format!("layer_{l:02}_q_proj");
                            let kk = format!("layer_{l:02}_k_proj");
                            let vk = format!("layer_{l:02}_v_proj");
                            match (
                                c.out_scales.get(&qk),
                                c.out_scales.get(&kk),
                                c.out_scales.get(&vk),
                            ) {
                                (Some(qo), Some(ko), Some(vo)) => {
                                    check_shape(&qk, &[qo.len()], &[q_dim])?;
                                    check_shape(&kk, &[ko.len()], &[kv_dim])?;
                                    check_shape(&vk, &[vo.len()], &[kv_dim])?;
                                    let mut all = Vec::with_capacity(q_dim + 2 * kv_dim);
                                    all.extend_from_slice(qo);
                                    all.extend_from_slice(ko);
                                    all.extend_from_slice(vo);
                                    Some(all)
                                }
                                (None, None, None) => None,
                                _ => {
                                    return Err(EmitError::Other(format!(
                                        "layer_{l:02}_qkv_proj: incomplete calibrated out_scales for q/k/v"
                                    )));
                                }
                            }
                        }
                        None => None,
                    };
                    compile_static_proj(
                        &mut builder,
                        &mut acc,
                        &format!("layer_{l:02}_qkv_proj"),
                        "qkv_proj",
                        (
                            &format!("layer_{l:02}_qkv_proj"),
                            Some(&format!("layer_{l:02}_q_proj")),
                        ),
                        w_qkv,
                        q_dim + 2 * kv_dim,
                        h,
                        opts.effective_bits_for(Some(l), "qkv_proj"),
                        fused_out.as_deref(),
                        Some(l),
                    )?;
                } else {
                    for (proj, dim) in [("q_proj", q_dim), ("k_proj", kv_dim), ("v_proj", kv_dim)] {
                        let w = src.read_tensor_shaped(
                            &format!("backbone.layers.{l}.mixer.{proj}.weight"),
                            &[dim, h],
                        )?;
                        compile_static_proj(
                            &mut builder,
                            &mut acc,
                            &format!("layer_{l:02}_{proj}"),
                            proj,
                            (
                                &format!("layer_{l:02}_{proj}"),
                                Some(&format!("layer_{l:02}_q_proj")),
                            ),
                            w,
                            dim,
                            h,
                            opts.effective_bits_for(Some(l), proj),
                            None,
                            Some(l),
                        )?;
                    }
                }
                let ow = src.read_tensor_shaped(
                    &format!("backbone.layers.{l}.mixer.o_proj.weight"),
                    &[h, q_dim],
                )?;
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_o_proj"),
                    "o_proj",
                    (&format!("layer_{l:02}_o_proj"), None),
                    ow,
                    h,
                    q_dim,
                    opts.effective_bits_for(Some(l), "o_proj"),
                    None,
                    Some(l),
                )?;
            }
            NemotronHBlockKind::Moe => {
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
                if let Some(ref bias) = router_bias {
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

                if si > 0 {
                    let (suw, sdw) = src.read_shared_expert_weights(l)?;
                    compile_static_proj(
                        &mut builder,
                        &mut acc,
                        &format!("layer_{l:02}_shared_up_proj"),
                        "shared_up_proj",
                        (&format!("layer_{l:02}_shared_up_proj"), None),
                        suw,
                        si,
                        h,
                        opts.effective_bits_for(Some(l), "shared_up_proj"),
                        None,
                        Some(l),
                    )?;
                    compile_static_proj(
                        &mut builder,
                        &mut acc,
                        &format!("layer_{l:02}_shared_down_proj"),
                        "shared_down_proj",
                        (&format!("layer_{l:02}_shared_down_proj"), None),
                        sdw,
                        h,
                        si,
                        opts.effective_bits_for(Some(l), "shared_down_proj"),
                        None,
                        Some(l),
                    )?;
                }

                let default_up_bits = opts.effective_bits_for(Some(l), "moe_up_proj");
                let default_dn_bits = opts.effective_bits_for(Some(l), "moe_down_proj");
                let (up_bits_vec, dn_bits_vec) = match expert_bits_map.and_then(|m| m.get(&l)) {
                    Some((ub, db)) => (ub.clone(), db.clone()),
                    None => (
                        vec![default_up_bits; cfg.n_routed_experts],
                        vec![default_dn_bits; cfg.n_routed_experts],
                    ),
                };

                let (up_bank, up_unrouted) = compile_moe_expert_bank(
                    &mut builder,
                    &mut acc,
                    l,
                    "up",
                    "moe_up_proj",
                    h,
                    mi,
                    &up_bits_vec,
                    opts,
                    calib,
                    None,
                    core_mode,
                    |eid| src.read_expert_weights(l, eid).map(|(uw, _)| uw),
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
                    None,
                    core_mode,
                    |eid| src.read_expert_weights(l, eid).map(|(_, dw)| dw),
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
                    activation: serde_json::json!({ "kind": "relu2" }),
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
                let (up_in_b, _) = opts.effective_act_bits_for("moe_up_proj");
                let (dn_in_b, _) = opts.effective_act_bits_for("moe_down_proj");
                let mut push_bank_quant = |bank_tag: &str,
                                           bank: &MoeBankMeta,
                                           unrouted_by_group: &[usize],
                                           act_bits: u8| {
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
                push_bank_quant("up", &moe_meta.up_bank, &up_unrouted, up_in_b);
                push_bank_quant("down", &moe_meta.down_bank, &dn_unrouted, dn_in_b);
            }
            NemotronHBlockKind::Mlp => {
                let uw = src.read_tensor_shaped(
                    &format!("backbone.layers.{l}.mixer.up_proj.weight"),
                    &[inter, h],
                )?;
                let dw = src.read_tensor_shaped(
                    &format!("backbone.layers.{l}.mixer.down_proj.weight"),
                    &[h, inter],
                )?;
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_mlp_up_proj"),
                    "mlp_up_proj",
                    (&format!("layer_{l:02}_mlp_up_proj"), None),
                    uw,
                    inter,
                    h,
                    opts.effective_bits_for(Some(l), "mlp_up_proj"),
                    None,
                    Some(l),
                )?;
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_mlp_down_proj"),
                    "mlp_down_proj",
                    (&format!("layer_{l:02}_mlp_down_proj"), None),
                    dw,
                    h,
                    inter,
                    opts.effective_bits_for(Some(l), "mlp_down_proj"),
                    None,
                    Some(l),
                )?;
            }
        }
    }

    // 3. Final norm + lm_head.
    let final_norm = src.read_tensor_shaped("backbone.norm_f.weight", &[h])?;
    builder
        .add_host_tensor(
            "final_norm",
            HostTensorDtype::Fp32,
            vec![h as u64],
            &f32_slice_to_le_bytes(&final_norm),
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    acc.host_tensors_emitted += 1;

    let lm_w = if cfg.tie_word_embeddings {
        src.read_tensor_shaped("backbone.embeddings.weight", &[cfg.vocab_size, h])?
    } else {
        src.read_tensor_shaped("lm_head.weight", &[cfg.vocab_size, h])?
    };
    compile_static_proj(
        &mut builder,
        &mut acc,
        "lm_head",
        "lm_head",
        ("lm_head", None),
        lm_w,
        cfg.vocab_size,
        h,
        opts.effective_bits_for(None, "lm_head"),
        None,
        None,
    )?;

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

    let mut arch = XyloArch::new(ArchFamily::NemotronH);
    arch.model_name = Some(cfg.model_name.clone());
    arch.hidden_size = Some(h as u32);
    arch.intermediate_size = Some(inter as u32);
    arch.vocab_size = Some(cfg.vocab_size as u32);
    arch.num_hidden_layers = Some(n_layers as u32);
    arch.num_attention_heads = Some(cfg.num_attention_heads as u32);
    arch.num_key_value_heads = Some(cfg.num_key_value_heads as u32);
    arch.head_dim = Some(cfg.head_dim as u32);
    arch.max_position_embeddings = Some(cfg.max_position_embeddings as u32);
    arch.rms_norm_eps = Some(f64::from(cfg.layer_norm_epsilon));
    arch.bos_token_id = cfg.bos_token_id;
    arch.eos_token_ids = cfg.eos_token_ids.clone();
    arch.tie_word_embeddings = cfg.tie_word_embeddings;
    if cfg.n_routed_experts > 0 {
        arch.num_experts = Some(cfg.n_routed_experts as u32);
        arch.num_experts_per_tok = Some(cfg.num_experts_per_tok as u32);
    }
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
        lm_head_bits: opts.lm_head_bits,
    };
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
        HostTensorDtype::Fp32 => 4usize,
        HostTensorDtype::Bf16 | HostTensorDtype::Fp16 => 2usize,
        _ => {
            return Err(EmitError::Other(format!(
                "{name}: expected a floating-point host tensor"
            )));
        }
    };
    let expected_bytes = elements
        .checked_mul(elem_bytes)
        .ok_or_else(|| EmitError::Other(format!("{name}: byte size overflows")))?;
    let raw_len = usize::try_from(entry.raw_len)
        .map_err(|_| EmitError::Other(format!("{name}: raw_len overflows usize")))?;
    check_shape(name, &[raw_len], &[expected_bytes])?;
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
    let input_channels = if bits == 6 {
        k.checked_mul(2)
            .ok_or_else(|| EmitError::Other(format!("{name}: W6 input channels overflow")))?
    } else {
        k
    };
    check_shape(name, &input.logical_shape, &[1, 1, input_channels as u32])?;
    check_shape(name, &output.logical_shape, &[1, 1, oc as u32])?;
    if !output.scales.is_empty() && output.scales.len() != 1 && output.scales.len() != oc {
        return Err(EmitError::Other(format!(
            "{name}: expected 1 or {oc} output scales"
        )));
    }
    Ok((n40, oc, bits))
}

/// Evaluate a compiled `NemotronH` `.n40pack` against its exact FP32 reference across one or more
/// causal token chunks.
pub fn eval_nemotron_h_n40pack_chunks<S: NemotronHWeightSource>(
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
    if arch.family != ArchFamily::NemotronH || n_layers == 0 || n_layers > cfg.num_hidden_layers {
        return Err(EmitError::Other(
            "pack model or layer count does not match the Nemotron-H checkpoint".into(),
        ));
    }
    let config_bytes = read_pack_entry(&reader, "config.json", EntryKind::Config)?;
    let config_json = std::str::from_utf8(&config_bytes)
        .map_err(|e| EmitError::Other(format!("pack config.json: {e}")))?;
    let packed_cfg = NemotronHConfig::from_hf_config_str(config_json, &cfg.model_name)?;
    let pattern_matches = packed_cfg
        .hybrid_override_pattern
        .chars()
        .take(n_layers)
        .eq(cfg.hybrid_override_pattern.chars().take(n_layers));
    if packed_cfg.hidden_size != cfg.hidden_size
        || packed_cfg.vocab_size != cfg.vocab_size
        || packed_cfg.num_hidden_layers < n_layers
        || !pattern_matches
        || packed_cfg.layer_norm_epsilon != cfg.layer_norm_epsilon
    {
        return Err(EmitError::Other(
            "pack config.json does not match the Nemotron-H checkpoint".into(),
        ));
    }
    for l in 0..n_layers {
        let mismatch = match cfg.block_kind(l)? {
            NemotronHBlockKind::Mamba => {
                packed_cfg.mamba_num_heads != cfg.mamba_num_heads
                    || packed_cfg.mamba_head_dim != cfg.mamba_head_dim
                    || packed_cfg.n_groups != cfg.n_groups
                    || packed_cfg.ssm_state_size != cfg.ssm_state_size
                    || packed_cfg.conv_kernel != cfg.conv_kernel
                    || packed_cfg.use_conv_bias != cfg.use_conv_bias
                    || packed_cfg.effective_dt_min() != cfg.effective_dt_min()
                    || packed_cfg.effective_dt_max() != cfg.effective_dt_max()
            }
            NemotronHBlockKind::Attention => {
                packed_cfg.num_attention_heads != cfg.num_attention_heads
                    || packed_cfg.num_key_value_heads != cfg.num_key_value_heads
                    || packed_cfg.head_dim != cfg.head_dim
            }
            NemotronHBlockKind::Moe => {
                packed_cfg.n_routed_experts != cfg.n_routed_experts
                    || packed_cfg.num_experts_per_tok != cfg.num_experts_per_tok
                    || packed_cfg.moe_intermediate_size != cfg.moe_intermediate_size
                    || packed_cfg.shared_intermediate_size() != cfg.shared_intermediate_size()
                    || packed_cfg.norm_topk_prob != cfg.norm_topk_prob
                    || packed_cfg.routed_scaling_factor != cfg.routed_scaling_factor
            }
            NemotronHBlockKind::Mlp => packed_cfg.intermediate_size != cfg.intermediate_size,
        };
        if mismatch {
            return Err(EmitError::Other(
                "pack config.json does not match the Nemotron-H checkpoint".into(),
            ));
        }
    }

    let h = cfg.hidden_size;
    let mi = cfg.moe_intermediate_size;
    let si = cfg.shared_intermediate_size();
    let inter = cfg.intermediate_size;
    let eps = cfg.layer_norm_epsilon;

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

    // Pass 1: exact FP32 reference logits.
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
        let norm_w = pack_floats(&reader, &format!("layer_{l:02}_norm"), &[h])?;
        let xn_raw: Vec<Vec<f32>> = h_sim
            .iter()
            .map(|hv| rms_norm_f32(hv, &norm_w, eps))
            .collect();
        let mut xn_rot = xn_raw.clone();
        if hadamard_blk > 1 {
            for x in &mut xn_rot {
                fwht_blocks_inplace(x, hadamard_blk);
            }
        }

        match cfg.block_kind(l)? {
            NemotronHBlockKind::Mamba => {
                let d_inner = cfg.d_inner();
                let conv_dim = cfg.conv_dim();
                let in_proj_dim = cfg.in_proj_dim();
                let proj_outs = run("mamba_in_proj", h, in_proj_dim, &xn_rot)?;
                let conv_b_name = format!("layer_{l:02}_mamba_conv_b");
                let conv_b = if cfg.use_conv_bias {
                    Some(pack_floats(&reader, &conv_b_name, &[conv_dim])?)
                } else {
                    if has_entry(&conv_b_name) {
                        return Err(EmitError::Other(format!(
                            "layer {l}: unexpected entry '{conv_b_name}' with use_conv_bias = false"
                        )));
                    }
                    None
                };
                let host = MambaHostWeights {
                    conv_w: pack_floats(
                        &reader,
                        &format!("layer_{l:02}_mamba_conv_w"),
                        &[conv_dim, cfg.conv_kernel],
                    )?,
                    conv_b,
                    a_log: pack_floats(
                        &reader,
                        &format!("layer_{l:02}_mamba_a_log"),
                        &[cfg.mamba_num_heads],
                    )?,
                    d: pack_floats(
                        &reader,
                        &format!("layer_{l:02}_mamba_d"),
                        &[cfg.mamba_num_heads],
                    )?,
                    dt_bias: pack_floats(
                        &reader,
                        &format!("layer_{l:02}_mamba_dt_bias"),
                        &[cfg.mamba_num_heads],
                    )?,
                    norm_w: pack_floats(&reader, &format!("layer_{l:02}_mamba_norm"), &[d_inner])?,
                };
                let km1 = cfg.conv_kernel.saturating_sub(1);
                let mut yns = Vec::with_capacity(total_tok);
                let mut cursor = 0usize;
                for &clen in &chunk_lens {
                    let mut conv_state = vec![0.0f32; conv_dim * km1];
                    let mut ssm_state = vec![0.0f32; d_inner * cfg.ssm_state_size];
                    for pos in 0..clen {
                        let mut yn = mamba2_step_f32(
                            &proj_outs[cursor + pos],
                            &host,
                            &mut conv_state,
                            &mut ssm_state,
                            cfg,
                        );
                        if hadamard_blk > 1 {
                            fwht_blocks_inplace(&mut yn, hadamard_blk);
                        }
                        yns.push(yn);
                    }
                    cursor += clen;
                }
                let outs = run("mamba_out_proj", d_inner, h, &yns)?;
                for (hv, ov) in h_sim.iter_mut().zip(outs.iter()) {
                    for (a, &b) in hv.iter_mut().zip(ov.iter()) {
                        *a += b;
                    }
                }
            }
            NemotronHBlockKind::Attention => {
                let q_dim = cfg.q_dim();
                let kv_dim = cfg.kv_dim();
                let (qs, ks, vs) = if has("qkv_proj") {
                    if has("q_proj") || has("k_proj") || has("v_proj") {
                        return Err(EmitError::Other(format!(
                            "layer {l}: superfluous unfused q/k/v projections alongside qkv_proj"
                        )));
                    }
                    let qkvs = run("qkv_proj", h, q_dim + 2 * kv_dim, &xn_rot)?;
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
                        run("q_proj", h, q_dim, &xn_rot)?,
                        run("k_proj", h, kv_dim, &xn_rot)?,
                        run("v_proj", h, kv_dim, &xn_rot)?,
                    )
                };
                let mut attns = attention_chunks(cfg, &chunk_lens, [&qs, &ks, &vs]);
                if hadamard_blk > 1 {
                    for attn in &mut attns {
                        fwht_blocks_inplace(attn, hadamard_blk);
                    }
                }
                let os = run("o_proj", q_dim, h, &attns)?;
                for (hv, ov) in h_sim.iter_mut().zip(os.iter()) {
                    for (a, &b) in hv.iter_mut().zip(ov.iter()) {
                        *a += b;
                    }
                }
            }
            NemotronHBlockKind::Moe => {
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
                    &[cfg.n_routed_experts, cfg.num_experts_per_tok, mi, si],
                )?;
                if meta.version != 1
                    || meta.scoring != "sigmoid_with_bias_top_k"
                    || meta.activation != serde_json::json!({ "kind": "relu2" })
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
                let router_bias_name = format!("layer_{l:02}_moe_router_bias");
                let router_bias = has_entry(&router_bias_name)
                    .then(|| pack_floats(&reader, &router_bias_name, &[meta.num_experts]))
                    .transpose()?;
                let mut ffn_outs = vec![vec![0.0f32; h]; total_tok];

                if meta.shared_intermediate_size > 0 {
                    let si_eff = meta.shared_intermediate_size;
                    let sus = run("shared_up_proj", h, si_eff, &xn_rot)?;
                    let mut sacts: Vec<Vec<f32>> = sus.iter().map(|u| relu2_vec(u)).collect();
                    if hadamard_blk > 1 {
                        for a in &mut sacts {
                            fwht_blocks_inplace(a, hadamard_blk);
                        }
                    }
                    let sds = run("shared_down_proj", si_eff, h, &sacts)?;
                    for (fo, sd) in ffn_outs.iter_mut().zip(sds.iter()) {
                        for (a, &b) in fo.iter_mut().zip(sd.iter()) {
                            *a += b;
                        }
                    }
                } else if has("shared_up_proj") || has("shared_down_proj") {
                    return Err(EmitError::Other(format!(
                        "layer {l}: unexpected shared expert entries with shared_intermediate_size = 0"
                    )));
                }

                let up_experts =
                    load_expert_bank(&reader, &meta.up_bank, [h, mi], meta.num_experts)?;
                let dn_experts =
                    load_expert_bank(&reader, &meta.down_bank, [mi, h], meta.num_experts)?;

                for ((xn_r, xn_q), ffn_out) in
                    xn_raw.iter().zip(xn_rot.iter()).zip(ffn_outs.iter_mut())
                {
                    let routed = route_token_f32(
                        xn_r,
                        &router_w,
                        router_bias.as_deref(),
                        meta.num_experts,
                        meta.top_k,
                        meta.norm_topk_prob,
                        meta.routed_scaling_factor,
                    );
                    for (eid, wt) in routed {
                        let u = up_experts[eid]
                            .run_batch_dynamic(std::slice::from_ref(xn_q))
                            .remove(0);
                        let mut act = relu2_vec(&u);
                        if hadamard_blk > 1 {
                            fwht_blocks_inplace(&mut act, hadamard_blk);
                        }
                        let d = dn_experts[eid]
                            .run_batch_dynamic(std::slice::from_ref(&act))
                            .remove(0);
                        for (a, &b) in ffn_out.iter_mut().zip(d.iter()) {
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
            NemotronHBlockKind::Mlp => {
                let us = run("mlp_up_proj", h, inter, &xn_rot)?;
                let mut acts: Vec<Vec<f32>> = us.iter().map(|u| relu2_vec(u)).collect();
                if hadamard_blk > 1 {
                    for a in &mut acts {
                        fwht_blocks_inplace(a, hadamard_blk);
                    }
                }
                let ds = run("mlp_down_proj", inter, h, &acts)?;
                for (hv, dv) in h_sim.iter_mut().zip(ds.iter()) {
                    for (a, &b) in hv.iter_mut().zip(dv.iter()) {
                        *a += b;
                    }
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
    use std::fs::File;
    use std::io::{BufWriter, Write};
    use std::sync::atomic::{AtomicUsize, Ordering};

    use n40c_container::{NPU40_DRAM_BASE_ADDR, BlobKind};
    use n40c_ext::CompressionKind;
    use n40c_quant::quantize_per_channel_minmax;
    use n40c_target::Npu40GemmIsaKnobs;
    use serde_json::json;

    use super::*;
    use crate::llm::parse_bits_map;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicUsize = AtomicUsize::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir()
                .join(format!("n40c-nemotron-h-{tag}-{}-{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// 256-wide synthetic Nemotron-H config matching the standard 256-channel test geometry.
    fn synthetic_256(
        pattern: &str,
        n_routed_experts: usize,
        num_experts_per_tok: usize,
    ) -> NemotronHConfig {
        NemotronHConfig {
            model_name: "synthetic-nemotron-h-256".to_string(),
            hybrid_override_pattern: pattern.to_string(),
            num_hidden_layers: pattern.chars().count(),
            hidden_size: 256,
            intermediate_size: 256,
            vocab_size: 256,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            mamba_num_heads: 8,
            mamba_head_dim: 32,
            n_groups: 2,
            ssm_state_size: 16,
            n_routed_experts,
            num_experts_per_tok,
            moe_intermediate_size: 256,
            n_shared_experts: 1,
            moe_shared_expert_intermediate_size: 256,
            ..NemotronHConfig::synthetic_tiny()
        }
    }

    #[test]
    fn parses_real_cascade3_30b_config_fields() {
        // Without time_step_limit, dt has no floor. time_step_min (0.001) is for initialization.
        let nano_raw = r#"{
            "architectures": ["NemotronHForCausalLM"],
            "attention_bias": false,
            "attention_dropout": 0.0,
            "bos_token_id": 1,
            "chunk_size": 128,
            "conv_kernel": 4,
            "eos_token_id": 11,
            "expand": 2,
            "head_dim": 128,
            "hidden_size": 2688,
            "hybrid_override_pattern": "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
            "intermediate_size": 1856,
            "layer_norm_epsilon": 1e-05,
            "mamba_head_dim": 64,
            "mamba_hidden_act": "silu",
            "mamba_num_heads": 64,
            "mamba_proj_bias": false,
            "max_position_embeddings": 1048576,
            "mlp_bias": false,
            "mlp_hidden_act": "relu2",
            "model_type": "nemotron_h",
            "moe_intermediate_size": 1856,
            "moe_shared_expert_intermediate_size": 3712,
            "n_group": 1,
            "n_groups": 8,
            "n_routed_experts": 128,
            "n_shared_experts": 1,
            "norm_eps": 1e-05,
            "norm_topk_prob": true,
            "num_attention_heads": 32,
            "num_experts_per_tok": 6,
            "num_hidden_layers": 52,
            "num_key_value_heads": 2,
            "routed_scaling_factor": 2.5,
            "ssm_state_size": 128,
            "tie_word_embeddings": false,
            "time_step_floor": 0.0001,
            "time_step_max": 0.1,
            "time_step_min": 0.001,
            "topk_group": 1,
            "use_conv_bias": true,
            "vocab_size": 131072
        }"#;
        let nano_cfg =
            NemotronHConfig::from_hf_config_str(nano_raw, "Nemotron-3-Nano-30B").unwrap();
        assert_eq!(nano_cfg.hidden_size, 2688);
        assert_eq!(nano_cfg.vocab_size, 131_072);
        assert_eq!(nano_cfg.num_hidden_layers, 52);
        assert_eq!(nano_cfg.d_inner(), 4096);
        assert_eq!(nano_cfg.conv_dim(), 6144);
        assert_eq!(nano_cfg.in_proj_dim(), 10_304);
        assert_eq!(nano_cfg.q_dim(), 4096);
        assert_eq!(nano_cfg.kv_dim(), 256);
        assert_eq!(nano_cfg.n_groups, 8);
        assert_eq!(nano_cfg.ssm_state_size, 128);
        assert_eq!(nano_cfg.conv_kernel, 4);
        assert_eq!(nano_cfg.n_routed_experts, 128);
        assert_eq!(nano_cfg.num_experts_per_tok, 6);
        assert_eq!(nano_cfg.moe_intermediate_size, 1856);
        assert_eq!(nano_cfg.shared_intermediate_size(), 3712);
        assert!((nano_cfg.routed_scaling_factor - 2.5).abs() < 1e-6);
        assert!((nano_cfg.layer_norm_epsilon - 1e-5).abs() < 1e-10);
        assert_eq!(nano_cfg.bos_token_id, Some(1));
        assert_eq!(nano_cfg.eos_token_ids, vec![11]);
        assert!(!nano_cfg.tie_word_embeddings);

        // Verify 52-layer block counts: 23 Mamba, 6 Attention, 23 MoE.
        let mut n_m = 0usize;
        let mut n_a = 0usize;
        let mut n_e = 0usize;
        for l in 0..nano_cfg.num_hidden_layers {
            match nano_cfg.block_kind(l).unwrap() {
                NemotronHBlockKind::Mamba => n_m += 1,
                NemotronHBlockKind::Attention => n_a += 1,
                NemotronHBlockKind::Moe => n_e += 1,
                NemotronHBlockKind::Mlp => {}
            }
        }
        assert_eq!((n_m, n_a, n_e), (23, 6, 23));

        // No time_step_limit -> dt_min = 0.0, dt_max = None.
        assert_eq!(nano_cfg.effective_dt_min(), 0.0);
        assert_eq!(nano_cfg.effective_dt_max(), None);

        // `time_step_limit = [0.0, null]` -> dt_min = 0.0, dt_max = None.
        let cascade_raw = nano_raw.replace(
            "\"time_step_min\": 0.001,",
            "\"time_step_min\": 0.001, \"time_step_limit\": [0.0, null],",
        );
        let cascade_cfg =
            NemotronHConfig::from_hf_config_str(&cascade_raw, "Nemotron-Labs-Cascade-3-30B-A3B")
                .unwrap();
        assert_eq!(cascade_cfg.effective_dt_min(), 0.0);
        assert_eq!(cascade_cfg.effective_dt_max(), None);

        // Finite upper bound `[0.0, 100.0]` is preserved.
        let bounded_raw = nano_raw.replace(
            "\"time_step_min\": 0.001,",
            "\"time_step_min\": 0.001, \"time_step_limit\": [0.0, 100.0],",
        );
        let bounded_cfg = NemotronHConfig::from_hf_config_str(&bounded_raw, "bounded").unwrap();
        assert_eq!(bounded_cfg.effective_dt_min(), 0.0);
        assert_eq!(bounded_cfg.effective_dt_max(), Some(100.0));
    }

    #[test]
    fn config_refuses_unsupported_and_invalid_fields() {
        let base = serde_json::to_value(NemotronHConfig::synthetic_tiny()).unwrap();
        let parse = |v: &Value| NemotronHConfig::from_hf_config_str(&v.to_string(), "nemotron");
        parse(&base).unwrap();

        for (key, val, expected) in [
            ("attention_bias", json!(true), "attention_bias"),
            ("mamba_proj_bias", json!(true), "mamba_proj_bias"),
            ("mlp_bias", json!(true), "mlp_bias"),
            ("norm_before_gate", json!(true), "norm_before_gate"),
            ("n_group", json!(2), "n_group"),
            ("topk_group", json!(2), "topk_group"),
            ("rope_scaling", json!({"factor": 2.0}), "rope_scaling"),
            ("mamba_hidden_act", json!("gelu"), "mamba_hidden_act"),
            ("mlp_hidden_act", json!("silu"), "mlp_hidden_act"),
            ("hybrid_override_pattern", json!("M?E"), "symbol '?'"),
            (
                "hybrid_override_pattern",
                json!("M*"),
                "length 2 != num_hidden_layers",
            ),
            ("n_groups", json!(3), "Mamba-2 dimensions"),
            ("num_key_value_heads", json!(3), "attention dimensions"),
            ("num_experts_per_tok", json!(9), "MoE dimensions"),
            ("time_step_limit", json!([-1.0, null]), "time_step_limit[0]"),
            ("time_step_limit", json!([2.0, 1.0]), "time_step_limit[1]"),
            ("time_step_limit", json!([0.0]), "2 elements"),
            ("num_attention_heads", json!("four"), "unsigned integer"),
            ("layer_norm_epsilon", json!(0.0), "layer_norm_epsilon"),
            ("routed_scaling_factor", json!(0.0), "routed_scaling_factor"),
            ("mamba_num_heads", json!(-1), "unsigned integer"),
            ("mamba_num_heads", json!(u64::MAX - 1), "d_inner overflows"),
            (
                "vocab_size",
                json!(u64::from(u32::MAX) + 1),
                "exceeds u32::MAX",
            ),
        ] {
            let mut bad = base.clone();
            bad[key] = val;
            let err = parse(&bad).unwrap_err();
            assert!(
                err.to_string().contains(expected),
                "field {key}: expected '{expected}' in '{err}'"
            );
        }

        // Direct struct overflow checks via validate().
        let mut overflow_cfg = NemotronHConfig::synthetic_tiny();
        overflow_cfg.mamba_num_heads = usize::MAX - 1;
        assert!(overflow_cfg.validate().is_err());

        let mut overflow_vocab = NemotronHConfig::synthetic_tiny();
        overflow_vocab.vocab_size = usize::MAX;
        assert!(overflow_vocab.validate().is_err());
    }

    #[test]
    fn refuses_wrong_tensor_shape_superfluous_tensor_and_unsupported_option() {
        let base_model = SyntheticNemotronHModel::generate(synthetic_256("M*E", 4, 2), 23);

        // Wrong shape on Mamba A_log.
        let mut bad_shape = SyntheticNemotronHModel::generate(synthetic_256("M*E", 4, 2), 23);
        let name = "backbone.layers.0.mixer.A_log";
        bad_shape
            .tensors
            .insert(name.into(), (vec![1, 8], vec![0.0; 8]));
        let err = validate_nemotron_h_plan(&bad_shape, &CompileLlmOptions::default(), None)
            .err()
            .expect("wrong shape must fail");
        assert!(err.to_string().contains(name), "{err}");

        // Missing conv1d.bias when use_conv_bias = true.
        let mut missing_cb = SyntheticNemotronHModel::generate(synthetic_256("M*E", 4, 2), 23);
        let cb_name = "backbone.layers.0.mixer.conv1d.bias";
        missing_cb.tensors.remove(cb_name);
        let err = validate_nemotron_h_plan(&missing_cb, &CompileLlmOptions::default(), None)
            .err()
            .expect("missing conv1d.bias must fail");
        assert!(err.to_string().contains(cb_name), "{err}");

        // Superfluous conv1d.bias when use_conv_bias = false.
        let mut no_cb_cfg = synthetic_256("M*E", 4, 2);
        no_cb_cfg.use_conv_bias = false;
        let mut extra_cb = SyntheticNemotronHModel::generate(no_cb_cfg, 23);
        let conv_dim = extra_cb.config.conv_dim();
        extra_cb
            .tensors
            .insert(cb_name.into(), (vec![conv_dim], vec![0.0; conv_dim]));
        let err = validate_nemotron_h_plan(&extra_cb, &CompileLlmOptions::default(), None)
            .err()
            .expect("superfluous conv1d.bias must fail");
        assert!(err.to_string().contains(cb_name), "{err}");

        // Superfluous attention bias.
        let mut extra_bias = SyntheticNemotronHModel::generate(synthetic_256("M*E", 4, 2), 23);
        let q_bias = "backbone.layers.1.mixer.q_proj.bias";
        extra_bias
            .tensors
            .insert(q_bias.into(), (vec![256], vec![0.0; 256]));
        let err = validate_nemotron_h_plan(&extra_bias, &CompileLlmOptions::default(), None)
            .err()
            .expect("superfluous q_proj.bias must fail");
        assert!(err.to_string().contains(q_bias), "{err}");

        // Superfluous shared expert when n_shared_experts = 0.
        let mut no_sh_cfg = synthetic_256("M*E", 4, 2);
        no_sh_cfg.n_shared_experts = 0;
        let mut extra_sh = SyntheticNemotronHModel::generate(no_sh_cfg, 23);
        let sh_up = "backbone.layers.2.mixer.shared_experts.up_proj.weight";
        extra_sh
            .tensors
            .insert(sh_up.into(), (vec![256, 256], vec![0.0; 256 * 256]));
        let err = validate_nemotron_h_plan(&extra_sh, &CompileLlmOptions::default(), None)
            .err()
            .expect("superfluous shared_experts must fail");
        assert!(err.to_string().contains(sh_up), "{err}");

        // Unsupported options.
        let compile = |opts: &CompileLlmOptions| {
            compile_nemotron_h_to_n40pack_calibrated(&base_model, opts, None)
        };
        let err = compile(&CompileLlmOptions {
            prefill_batch: 32,
            ..Default::default()
        })
        .unwrap_err();
        assert!(err.to_string().contains("--prefill-batch 0"), "{err}");

        let err = compile(&CompileLlmOptions {
            prefill_rows: BTreeMap::from([("o_proj".to_string(), 32)]),
            ..Default::default()
        })
        .unwrap_err();
        assert!(err.to_string().contains("--prefill-rows"), "{err}");

        let err = compile(&CompileLlmOptions {
            weight_method: WeightQuantMethod::SmoothQuant { alpha: 0.5 },
            ..Default::default()
        })
        .unwrap_err();
        assert!(err.to_string().contains("smoothquant"), "{err}");

        let err = compile(&CompileLlmOptions {
            decode_global4: true,
            core_mode: CoreMode::Single,
            ..Default::default()
        })
        .unwrap_err();
        assert!(err.to_string().contains("--decode-global4"), "{err}");

        let err = compile(&CompileLlmOptions {
            core_mode: CoreMode::Multi,
            ..Default::default()
        })
        .unwrap_err();
        assert!(err.to_string().contains("--core-mode"), "{err}");

        let err = compile(&CompileLlmOptions {
            n40_version: 6,
            ..Default::default()
        })
        .unwrap_err();
        assert!(err.to_string().contains("--n40-version"), "{err}");

        let err = compile(&CompileLlmOptions {
            max_layers: Some(0),
            ..Default::default()
        })
        .unwrap_err();
        assert!(err.to_string().contains("--max-layers"), "{err}");

        let err = compile(&CompileLlmOptions {
            hadamard_max_block: 96,
            ..Default::default()
        })
        .unwrap_err();
        assert!(err.to_string().contains("--hadamard-block"), "{err}");

        let err = compile(&CompileLlmOptions {
            bits: 6,
            ..Default::default()
        })
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("W6 requires 16-bit input activations"),
            "{err}"
        );

        let split_qkv = CompileLlmOptions {
            fuse_qkv_mlp: true,
            bits_map: parse_bits_map(
                r#"{"rules": [{"layers": "*", "role": "q_proj", "bits": 8}]}"#,
                3,
            )
            .unwrap(),
            ..Default::default()
        };
        let err = compile(&split_qkv).unwrap_err();
        assert!(err.to_string().contains("qkv_proj"), "{err}");

        let split_qkv_override = CompileLlmOptions {
            fuse_qkv_mlp: true,
            bits_map: parse_bits_map(
                r#"{"rules": [
                    {"layers": "*", "role": "qkv_proj", "bits": 8},
                    {"layers": "1", "role": "v_proj", "bits": 4}
                ]}"#,
                3,
            )
            .unwrap(),
            ..Default::default()
        };
        let err = compile(&split_qkv_override).unwrap_err();
        assert!(err.to_string().contains("qkv_proj"), "{err}");

        let shared_up_only = CompileLlmOptions {
            bits: 4,
            lm_head_bits: 6,
            core_mode: CoreMode::Global8,
            fuse_qkv_mlp: true,
            bits_map: parse_bits_map(
                r#"{"rules": [{"layers": "*", "role": "shared_up_proj", "bits": 6}]}"#,
                3,
            )
            .unwrap(),
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..Default::default()
        };
        validate_nemotron_h_plan(&base_model, &shared_up_only, None).unwrap();

        // A rule on a role the model does not have is refused, also without fusion.
        for fuse_qkv_mlp in [false, true] {
            let unused_rule = CompileLlmOptions {
                fuse_qkv_mlp,
                bits_map: parse_bits_map(
                    r#"{"rules": [{"layers": "*", "role": "down_proj", "bits": 8}]}"#,
                    3,
                )
                .unwrap(),
                ..Default::default()
            };
            let err = compile(&unused_rule).unwrap_err();
            assert!(err.to_string().contains("'down_proj'"), "{err}");
        }
        // Layer 2 holds the experts. A map for the first two layers still builds.
        let first_layers = CompileLlmOptions {
            max_layers: Some(2),
            bits_map: parse_bits_map(
                r#"{"rules": [{"layers": "*", "role": "moe_down_proj", "bits": 8}]}"#,
                2,
            )
            .unwrap(),
            ..Default::default()
        };
        validate_nemotron_h_plan(&base_model, &first_layers, None).unwrap();

        // expert_bits_map checks: out of range, beyond max_layers, non-MoE layer, bad width.
        let mut oob = NemotronHExpertBitsMap::new();
        oob.insert(3, (vec![4; 4], vec![4; 4]));
        let err = validate_nemotron_h_plan(&base_model, &CompileLlmOptions::default(), Some(&oob))
            .err()
            .expect("out-of-range expert_bits_map layer must fail");
        assert!(err.to_string().contains("expert_bits_map layer 3"), "{err}");

        let mut beyond_max = NemotronHExpertBitsMap::new();
        beyond_max.insert(2, (vec![4; 4], vec![4; 4]));
        let err = validate_nemotron_h_plan(
            &base_model,
            &CompileLlmOptions {
                max_layers: Some(2),
                ..Default::default()
            },
            Some(&beyond_max),
        )
        .err()
        .expect("layer >= max_layers must fail");
        assert!(err.to_string().contains("expert_bits_map layer 2"), "{err}");

        let mut non_moe = NemotronHExpertBitsMap::new();
        non_moe.insert(0, (vec![4; 4], vec![4; 4]));
        let err =
            validate_nemotron_h_plan(&base_model, &CompileLlmOptions::default(), Some(&non_moe))
                .err()
                .expect("non-MoE layer in expert_bits_map must fail");
        assert!(err.to_string().contains("not an MoE layer"), "{err}");

        let mut bad_bits = NemotronHExpertBitsMap::new();
        bad_bits.insert(2, (vec![5, 4, 4, 4], vec![4; 4]));
        let err =
            validate_nemotron_h_plan(&base_model, &CompileLlmOptions::default(), Some(&bad_bits))
                .err()
                .expect("unsupported expert bitwidth must fail");
        assert!(
            err.to_string().contains("unsupported weight bitwidth 5"),
            "{err}"
        );
    }

    #[test]
    fn a16_requires_a_projection_in_the_selected_layers() {
        let mut cfg = synthetic_256("M*E", 4, 2);
        // Layer 0 is Mamba, layer 1 is Attention, layer 2 is MoE.
        let mut opts = CompileLlmOptions {
            max_layers: Some(1),
            a16_projs: BTreeSet::from(["q_proj".to_string()]),
            ..Default::default()
        };
        assert!(!cfg.emits_any_a16(&opts));
        opts.max_layers = Some(2);
        assert!(cfg.emits_any_a16(&opts));

        opts.a16_projs.clear();
        opts.o16_projs.insert("qkv_proj".into());
        assert!(!cfg.emits_any_a16(&opts));
        opts.fuse_qkv_mlp = true;
        assert!(cfg.emits_any_a16(&opts));

        opts.max_layers = None;
        opts.o16_projs = BTreeSet::from(["shared_up_proj".to_string()]);
        assert!(cfg.emits_any_a16(&opts));
        cfg.n_shared_experts = 0;
        assert!(!cfg.emits_any_a16(&opts));

        // Uncalibrated A16 build must fail closed unless allow_uncalibrated_a16 = true.
        let model = SyntheticNemotronHModel::generate(synthetic_256("M", 0, 0), 77);
        let a16_opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            core_mode: CoreMode::Global8,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..Default::default()
        };
        assert!(compile_nemotron_h_to_n40pack_calibrated(&model, &a16_opts, None).is_err());
        let partial_calib = LlamaCalibData::default();
        let err = compile_nemotron_h_to_n40pack_calibrated(&model, &a16_opts, Some(&partial_calib))
            .unwrap_err();
        assert!(
            err.to_string().contains("no calibrated output scale"),
            "{err}"
        );
        let mut allowed = a16_opts;
        allowed.allow_uncalibrated_a16 = true;
        compile_nemotron_h_to_n40pack_calibrated(&model, &allowed, None).unwrap();
    }

    #[test]
    fn lm_head_output_scale_uses_rotated_peak() {
        let cfg = synthetic_256("-", 0, 0);
        let mut model = SyntheticNemotronHModel::generate(cfg, 23);
        model
            .tensors
            .get_mut("backbone.layers.0.mixer.down_proj.weight")
            .unwrap()
            .1
            .fill(0.0);
        let embed = &mut model
            .tensors
            .get_mut("backbone.embeddings.weight")
            .unwrap()
            .1;
        embed[..256].fill(0.0);
        embed[0] = 2.0;
        model
            .tensors
            .get_mut("backbone.norm_f.weight")
            .unwrap()
            .1
            .fill(1.0);
        let head = &mut model.tensors.get_mut("lm_head.weight").unwrap().1;
        head.fill(0.0);
        head[0] = 1.0;

        let calib = calibrate_nemotron_h_fp32_chunks_rot(&model, &[&[0]], None, false, 4).unwrap();
        // A four-wide orthogonal Hadamard spreads the single nonzero entry into four entries
        // at half its original magnitude, doubling y_peak / x_peak.
        let expected = 2.5 / 127.0;
        assert_eq!(calib.out_scales["lm_head"], [expected]);

        let opts = CompileLlmOptions {
            bits: 6,
            lm_head_bits: 6,
            core_mode: CoreMode::Global8,
            fuse_qkv_mlp: false,
            hadamard_max_block: 4,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..Default::default()
        };
        let (pack, _) =
            compile_nemotron_h_to_n40pack_calibrated(&model, &opts, Some(&calib)).unwrap();
        let reader = N40PackReader::parse(&pack).unwrap();
        let head_n40 = N40File::parse(&reader.read_entry("lm_head.n40").unwrap()).unwrap();
        assert_eq!(head_n40.bundles[0].inputs[0].logical_shape, [1, 1, 512]);
        let actual = head_n40.bundles[0].outputs[0].scales[0];
        assert!((actual - 2.5 / 32_639.0).abs() < 1e-11, "{actual}");
    }

    #[test]
    fn unfused_gptq_uses_shared_inputs_and_refuses_bad_calibration() {
        struct CountingSource {
            inner: SyntheticNemotronHModel,
            reads: AtomicUsize,
        }
        impl NemotronHWeightSource for CountingSource {
            fn config(&self) -> &NemotronHConfig {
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

        let cfg = synthetic_256("*", 0, 0);
        let model = SyntheticNemotronHModel::generate(cfg, 71);
        let tokens = [2, 7, 13, 29, 53, 97, 163, 251];
        let mut calib =
            calibrate_nemotron_h_fp32_chunks_rot(&model, &[&tokens], None, true, 0).unwrap();

        let shared_keys = ["layer_00_k_proj", "layer_00_v_proj"];
        assert!(
            shared_keys
                .iter()
                .all(|&key| !calib.calib_inputs.contains_key(key))
        );

        let mut opts = CompileLlmOptions::default();
        let (mse, _) =
            compile_nemotron_h_to_n40pack_calibrated(&model, &opts, Some(&calib)).unwrap();
        opts.weight_method = WeightQuantMethod::Gptq {
            damp_percent: 0.01,
            actorder: true,
            block_size: 256,
        };
        let (gptq, _) =
            compile_nemotron_h_to_n40pack_calibrated(&model, &opts, Some(&calib)).unwrap();
        let weights = |pack: &[u8], key: &str| {
            let reader = N40PackReader::parse(pack).unwrap();
            let n40 = N40File::parse(&reader.read_entry(&format!("{key}.n40")).unwrap()).unwrap();
            n40.bundles[0]
                .blobs
                .iter()
                .find(|b| b.kind == BlobKind::Weights)
                .unwrap()
                .data
                .clone()
        };
        for key in shared_keys {
            assert_ne!(weights(&mse, key), weights(&gptq, key), "{key}");
        }

        // Bad channel width, non-finite values, and missing activations must fail before reading
        // any checkpoint weights.
        let counting = CountingSource {
            inner: model,
            reads: AtomicUsize::new(0),
        };
        calib.calib_inputs.get_mut("layer_00_q_proj").unwrap()[0].pop();
        let err =
            compile_nemotron_h_to_n40pack_calibrated(&counting, &opts, Some(&calib)).unwrap_err();
        assert!(
            err.to_string()
                .contains("expected calibration rows with 256 channels"),
            "{err}"
        );
        assert_eq!(counting.reads.load(Ordering::Relaxed), 0);

        calib.calib_inputs.get_mut("layer_00_q_proj").unwrap()[0].push(f32::NAN);
        let err =
            compile_nemotron_h_to_n40pack_calibrated(&counting, &opts, Some(&calib)).unwrap_err();
        assert!(
            err.to_string()
                .contains("expected finite calibration activations"),
            "{err}"
        );
        assert_eq!(counting.reads.load(Ordering::Relaxed), 0);

        calib.calib_inputs.remove("layer_00_q_proj");
        let err =
            compile_nemotron_h_to_n40pack_calibrated(&counting, &opts, Some(&calib)).unwrap_err();
        assert!(
            err.to_string()
                .contains("GPTQ requires calibration activations"),
            "{err}"
        );
        assert_eq!(counting.reads.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn gptq_distinguishes_unrouted_expert_from_missing_calibration() {
        let cfg = synthetic_256("E", 2, 1);
        let mut model = SyntheticNemotronHModel::generate(cfg, 23);
        model.tensors.insert(
            "backbone.layers.0.mixer.gate.e_score_correction_bias".into(),
            (vec![2], vec![2.0, 0.0]),
        );
        let mut calib =
            calibrate_nemotron_h_fp32_chunks_rot(&model, &[&[2, 7, 13, 29]], None, true, 0)
                .unwrap();
        let unrouted = "layer_00_moe_e001_up";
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
                compile_nemotron_h_to_n40pack_calibrated(&model, &opts, Some(calib)).unwrap();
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
        for proj in ["up", "down"] {
            let key = format!("layer_00_moe_e000_{proj}");
            calib.calib_inputs.get_mut(&key).unwrap().clear();
            calib.out_scales.remove(&key);
        }
        assert_eq!(methods(&calib), [QuantMethodTag::Mse; 2]);

        calib.calib_inputs.remove(unrouted);
        let err =
            compile_nemotron_h_to_n40pack_calibrated(&model, &opts, Some(&calib)).unwrap_err();
        assert!(err.to_string().contains(unrouted), "{err}");
    }

    #[test]
    fn host_mamba2_and_router_match_fixed_reference() {
        let log3 = n40c_quant::PortableMath::p_ln(3.0_f32);

        // 1. SigmoidWithBiasTopK router (normalized and unnormalized).
        let routed = route_token_f32(
            &[1.0],
            &[0.0, log3, -log3],
            Some(&[0.35, 0.0, 1.0]),
            3,
            2,
            true,
            2.5,
        );
        assert_eq!([routed[0].0, routed[1].0], [2, 0]);
        assert!((routed[0].1 - 2.5 / 3.0).abs() < 1e-6);
        assert!((routed[1].1 - 5.0 / 3.0).abs() < 1e-6);
        let unnorm = route_token_f32(
            &[1.0],
            &[0.0, log3, -log3],
            Some(&[0.35, 0.0, 1.0]),
            3,
            2,
            false,
            2.5,
        );
        assert!((unnorm[0].1 - 0.625).abs() < 1e-6);
        assert!((unnorm[1].1 - 1.25).abs() < 1e-6);

        // 2. Single-head Mamba-2 step (d_inner=1, conv_k=2, d_state=1, dt clamped to 1.0).
        let cfg = NemotronHConfig {
            hybrid_override_pattern: "M".to_string(),
            num_hidden_layers: 1,
            hidden_size: 1,
            mamba_num_heads: 1,
            mamba_head_dim: 1,
            n_groups: 1,
            ssm_state_size: 1,
            conv_kernel: 2,
            use_conv_bias: true,
            layer_norm_epsilon: 0.0,
            time_step_min: 1.0,
            time_step_limit: Some((1.0, Some(1.0))),
            ..NemotronHConfig::synthetic_tiny()
        };
        let host = MambaHostWeights {
            conv_w: vec![0.5, 1.0, 0.0, 1.0, 0.0, 1.0],
            conv_b: Some(vec![0.0, 0.0, 0.0]),
            a_log: vec![0.0],
            d: vec![0.5],
            dt_bias: vec![0.0],
            norm_w: vec![2.0],
        };
        let mut conv_state = vec![0.0f32; 3];
        let mut ssm_state = vec![0.0f32; 1];
        // in_proj_out = [z=1.0, x=2.0, B=1.0, C=1.0, dt_raw=0.0]
        let out = mamba2_step_f32(
            &[1.0, 2.0, 1.0, 1.0, 0.0],
            &host,
            &mut conv_state,
            &mut ssm_state,
            &cfg,
        );
        // Single positive gated channel RMSNorm -> sign(y * silu(z)) * norm_w = 2.0.
        assert!((out[0] - 2.0).abs() < 1e-5, "{out:?}");
        assert_eq!(conv_state, vec![2.0, 1.0, 1.0]);
        let expected_state = silu_f32(2.0) * silu_f32(1.0);
        assert!((ssm_state[0] - expected_state).abs() < 1e-6);
    }

    #[test]
    fn nemotron_h_calibrate_compile_mixed_w6_w4_and_eval_matches_fp32() {
        let cfg = NemotronHConfig::synthetic_tiny();
        let model = SyntheticNemotronHModel::generate(cfg.clone(), 0xCA5C_AD33);
        let tokens = [2usize, 7, 13, 29, 53, 97];
        let calib =
            calibrate_nemotron_h_fp32_chunks_rot(&model, &[&tokens], None, false, 64).unwrap();

        // Mixed W6+W4 recipe:
        // - W8 on Mamba in, W6 on Mamba out, Attn qkv/o, Shared up/down, and lm_head
        // - W4 on routed MoE up/down experts
        let bits_map = parse_bits_map(
            r#"{"rules": [
                {"layers": "*", "role": "mamba_in_proj", "bits": 8},
                {"layers": "*", "role": "mamba_out_proj", "bits": 6},
                {"layers": "*", "role": "qkv_proj", "bits": 6},
                {"layers": "*", "role": "o_proj", "bits": 6},
                {"layers": "*", "role": "shared_up_proj", "bits": 6},
                {"layers": "*", "role": "shared_down_proj", "bits": 6},
                {"layers": "*", "role": "moe_up_proj", "bits": 4},
                {"layers": "*", "role": "moe_down_proj", "bits": 4},
                {"layers": "*", "role": "lm_head", "bits": 6}
            ]}"#,
            cfg.num_hidden_layers,
        )
        .unwrap();
        let opts = CompileLlmOptions {
            bits: 4,
            lm_head_bits: 6,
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
            compile_nemotron_h_to_n40pack_calibrated(&model, &opts, Some(&calib)).unwrap();
        assert_eq!(summary.layers_compiled, 3);

        let reader = N40PackReader::parse(&pack).unwrap();
        N40PackValidator::verify_all(&reader).unwrap();
        let arch = reader.manifest.xylo_ext.xylo_arch.as_ref().unwrap();
        assert_eq!(arch.family, ArchFamily::NemotronH);
        assert_eq!(arch.num_experts, Some(8));
        assert_eq!(arch.num_experts_per_tok, Some(2));

        // Verify Mamba (L0), NoPE Attention (L1), and ReLU^2 MoE (L2) entries exist.
        for req in [
            "layer_00_norm",
            "layer_00_mamba_in_proj.n40",
            "layer_00_mamba_conv_w",
            "layer_00_mamba_conv_b",
            "layer_00_mamba_a_log",
            "layer_00_mamba_d",
            "layer_00_mamba_dt_bias",
            "layer_00_mamba_norm",
            "layer_00_mamba_out_proj.n40",
            "layer_01_norm",
            "layer_01_qkv_proj.n40",
            "layer_01_o_proj.n40",
            "layer_02_norm",
            "layer_02_moe_meta.json",
            "layer_02_moe_router_w",
            "layer_02_moe_router_bias",
            "layer_02_shared_up_proj.n40",
            "layer_02_shared_down_proj.n40",
            "layer_02_moe_up_g0_tmpl.n40",
            "layer_02_moe_up_g0_prm",
            "layer_02_moe_up_g0_out_scales",
            "layer_02_moe_up_g0_max_w_l2",
            "layer_02_moe_down_g0_tmpl.n40",
            "layer_02_moe_down_g0_prm",
            "layer_02_moe_down_g0_out_scales",
            "layer_02_moe_down_g0_max_w_l2",
            "final_norm",
            "lm_head.n40",
        ] {
            assert!(
                reader.manifest.entries.iter().any(|e| e.name == req),
                "missing expected Nemotron-H pack entry '{req}'"
            );
        }

        let meta_raw = reader.read_entry("layer_02_moe_meta.json").unwrap();
        let meta: MoeLayerMeta = serde_json::from_slice(&meta_raw).unwrap();
        assert_eq!(meta.scoring, "sigmoid_with_bias_top_k");
        assert_eq!(meta.activation, serde_json::json!({ "kind": "relu2" }));
        assert_eq!(meta.up_bank.k, 256);
        assert_eq!(meta.up_bank.n, 256);
        assert_eq!(meta.down_bank.k, 256);
        assert_eq!(meta.down_bank.n, 256);

        let eval = eval_nemotron_h_n40pack_chunks(&model, &pack, &[&tokens]).unwrap();
        assert!(
            eval.mean_logit_cosine > 0.99,
            "Nemotron-H eval cosine too low: {:.6}",
            eval.mean_logit_cosine
        );
        assert!(
            eval.mean_kl_div < 0.05,
            "Nemotron-H eval KL too high: {:.6}",
            eval.mean_kl_div
        );
        assert!(
            eval.top1_matches >= tokens.len() - 1,
            "Nemotron-H top1_matches {}/{} too low",
            eval.top1_matches,
            eval.tokens_checked
        );

        // Removing a required entry must fail evaluation loudly.
        let mut missing_conv = N40PackBuilder::new(&reader.manifest.bundle_name)
            .with_xylo_ext(reader.manifest.xylo_ext.clone());
        for feature in &reader.manifest.required_features {
            missing_conv.require_feature(feature);
        }
        for entry in &reader.manifest.entries {
            if entry.name != "layer_00_mamba_conv_b" {
                missing_conv
                    .add_entry(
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
        }
        let broken = missing_conv.build_bytes().unwrap();
        let err = eval_nemotron_h_n40pack_chunks(&model, &broken, &[&tokens]).unwrap_err();
        assert!(err.to_string().contains("layer_00_mamba_conv_b"), "{err}");
    }

    #[test]
    fn safetensors_dir_heterogeneous_experts_mlp_block_and_runtime_layout() {
        let cfg = synthetic_256("M*E-", 4, 2);
        let mut model = SyntheticNemotronHModel::generate(cfg, 0xC5E4);
        // Set up expert 0 with known W6 max_w_l2 and expert 1 all-zero to check the A16 guard.
        for e in 0..2 {
            let w = &mut model
                .tensors
                .get_mut(&format!(
                    "backbone.layers.2.mixer.experts.{e}.down_proj.weight"
                ))
                .unwrap()
                .1;
            w.fill(0.0);
            if e == 0 {
                w[..2].copy_from_slice(&[1.0, -1.0]);
            }
        }

        let dir = TempDir::new("layout");
        let config = serde_json::to_vec(&model.config).unwrap();
        std::fs::write(dir.path().join("config.json"), &config).unwrap();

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
        let st_path = dir.path().join("model.safetensors");
        {
            let mut file = BufWriter::new(File::create(&st_path).unwrap());
            file.write_all(&(header_bytes.len() as u64).to_le_bytes())
                .unwrap();
            file.write_all(&header_bytes).unwrap();
            file.write_all(&payload).unwrap();
            file.flush().unwrap();
        }

        assert!(is_nemotron_h_config_json(&dir.path().join("config.json")));
        let src = NemotronHSafetensorsDir::open(dir.path()).unwrap();

        let mut expert_bits = NemotronHExpertBitsMap::new();
        // Mix W4+W2 on up_bank and W6+W4 (with W6 on non-zero/zero experts) on down_bank.
        expert_bits.insert(2, (vec![4, 2, 4, 2], vec![6, 6, 4, 4]));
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
        let tokens = [2, 7, 13, 29, 53, 97];
        let calib = calibrate_nemotron_h_fp32_chunks_rot(&src, &[&tokens], None, false, 0).unwrap();
        let (pack, summary) = compile_nemotron_h_to_n40pack_with_expert_bits(
            &src,
            &opts,
            Some(&calib),
            Some(&expert_bits),
        )
        .unwrap();
        assert_eq!(summary.layers_compiled, 4);

        let eval = eval_nemotron_h_n40pack_chunks(&src, &pack, &[&tokens]).unwrap();
        assert_eq!(eval.tokens_checked, tokens.len());
        assert!(eval.mean_logit_cosine > 0.95, "{eval:?}");
        assert!(eval.mean_kl_div < 0.15, "{eval:?}");

        let reader = N40PackReader::parse(&pack).unwrap();
        N40PackValidator::verify_all(&reader).unwrap();
        assert!(
            reader
                .manifest
                .required_features
                .iter()
                .any(|f| f == n40c_ext::FEATURE_W6_PLANES_V1)
        );
        assert_eq!(reader.read_entry("config.json").unwrap(), config);
        assert!(
            reader
                .manifest
                .find_entry("layer_03_mlp_up_proj.n40")
                .is_some()
        );
        assert!(
            reader
                .manifest
                .find_entry("layer_03_mlp_down_proj.n40")
                .is_some()
        );

        let xq = reader.manifest.xylo_ext.xylo_quant.as_ref().unwrap();
        assert_eq!(xq.scheme, QuantScheme::MixedBit);
        let find_q = |name: &str| {
            xq.layers
                .iter()
                .find(|l| l.name == name)
                .unwrap_or_else(|| panic!("missing LayerQuantMeta '{name}'"))
        };
        assert_eq!(find_q("layer_02_moe_up_g0").weight_bits, 4);
        assert_eq!(find_q("layer_02_moe_up_g1").weight_bits, 2);
        assert_eq!(find_q("layer_02_moe_down_g0").weight_bits, 6);
        assert_eq!(
            find_q("layer_02_moe_down_g0").w6_planes,
            Some(W6PlanesMeta {
                k: 256,
                factor: NPU40_W6_PLANE_FACTOR as u32,
                a16_code_max: NPU40_W6_A16_CODE_MAX as u32,
            })
        );
        assert_eq!(find_q("layer_02_moe_down_g1").weight_bits, 4);
        assert_eq!(find_q("layer_02_moe_down_g1").w6_planes, None);

        let tensor = |name: &str, dtype, shape: &[u64]| {
            let entry = reader.manifest.find_entry(name).unwrap();
            assert_eq!(entry.kind, EntryKind::HostTensor, "{name}");
            assert_eq!(entry.dtype, Some(dtype), "{name}");
            assert_eq!(entry.shape, shape, "{name}");
            assert_eq!(entry.compression, CompressionKind::None, "{name}");
            reader.read_entry(name).unwrap()
        };

        let group =
            |bank_tag: &str, g_idx: usize, k: u32, n: u32, bits: u8, expert_ids: &[usize]| {
                let slots = expert_ids.len();
                let stem = format!("layer_02_moe_{bank_tag}_g{g_idx}");
                let template = format!("{stem}_tmpl.n40");
                let tmpl_name = format!("{stem}_tmpl");
                let n40 = N40File::parse(&reader.read_entry(&template).unwrap()).unwrap();
                let bundle = &n40.bundles[0];
                let expert_one = (slots >= 2).then(|| {
                    let eid = expert_ids[1];
                    let (uw, dw) = model.read_expert_weights(2, eid).unwrap();
                    let w = if bank_tag == "up" { uw } else { dw };
                    let qw = quantize_per_channel_minmax(&w, n as usize, k as usize, bits);
                    let w_rms = matrix_row_rms(&w, n as usize, k as usize);
                    let ckey = format!("layer_02_moe_e{eid:03}_{bank_tag}");
                    let out_scales = match calib
                        .out_scales
                        .get(&ckey)
                        .filter(|v| v.len() == n as usize)
                    {
                        Some(v) => v
                            .iter()
                            .map(|&scale| o16_out_step(scale, opts.o16_out_headroom))
                            .collect::<Vec<_>>(),
                        None => vec![o16_fallback_step(w_rms, opts.o16_out_headroom); n as usize],
                    };
                    compile_npu40_gemm(&Npu40GemmSpec {
                        name: &tmpl_name,
                        m: 1,
                        k: k as usize,
                        n: n as usize,
                        bits,
                        w_q: &qw.qdata,
                        w_scales: &qw.scales,
                        bias: None,
                        in_scale: projection_input_scale(bits, 16),
                        out_scale: out_scales[0],
                        out_scales: Some(&out_scales),
                        n40_version: opts.n40_version,
                        core_mode: opts.core_mode,
                        knobs: opts
                            .knobs
                            .with_act_bits(16, 16)
                            .with_o16_headroom_log2(opts.o16_out_headroom.log2()),
                    })
                    .unwrap()
                });
                assert_eq!(
                    bundle.inputs[0].logical_shape[2],
                    if bits == 6 { 2 * k } else { k }
                );
                assert_eq!(bundle.outputs[0].logical_shape[2], n);
                let mut weights = [const { None }; 4];
                let mut weight_strides = [0usize; 4];
                for blob in bundle.blobs.iter().filter(|b| b.kind == BlobKind::Weights) {
                    let addr = blob.locs[0].npu_addr;
                    let bank = ((addr - NPU40_DRAM_BASE_ADDR) >> 32) as usize;
                    assert!(weights[bank].is_none());
                    let name = format!("{stem}_weg_b{bank}");
                    let stride = blob.data.len();
                    let slab = tensor(&name, HostTensorDtype::RawBytes, &[(slots * stride) as u64]);
                    assert_eq!(slab.len(), slots * stride);
                    assert_eq!(slab[..stride], blob.data);
                    if let Some(expert) = &expert_one {
                        let slot = expert.bundles[0]
                            .blobs
                            .iter()
                            .find(|b| {
                                b.kind == BlobKind::Weights
                                    && (((b.locs[0].npu_addr - NPU40_DRAM_BASE_ADDR) >> 32)
                                        as usize)
                                        == bank
                            })
                            .unwrap();
                        assert_eq!(slab[stride..2 * stride], slot.data);
                    }
                    weights[bank] = Some(name);
                    weight_strides[bank] = stride;
                }
                assert_eq!(
                    weight_strides.iter().sum::<usize>(),
                    (k * n * u32::from(bits) / 8) as usize
                );
                let param_blob = bundle
                    .blobs
                    .iter()
                    .find(|b| b.kind == BlobKind::Params)
                    .unwrap();
                let param_stride = param_blob.data.len();
                let params = format!("{stem}_prm");
                let slab = tensor(
                    &params,
                    HostTensorDtype::RawBytes,
                    &[(slots * param_stride) as u64],
                );
                assert_eq!(slab.len(), slots * param_stride);
                assert_eq!(slab[..param_stride], param_blob.data);
                let scales = format!("{stem}_out_scales");
                let scales_raw = tensor(
                    &scales,
                    HostTensorDtype::Fp32,
                    &[(slots as u64) * u64::from(n)],
                );
                assert_eq!(scales_raw.len(), slots * 4 * n as usize);
                assert_eq!(
                    scales_raw[..4 * n as usize],
                    f32_slice_to_le_bytes(&bundle.outputs[0].scales)
                );
                if let Some(expert) = &expert_one {
                    let slot = &expert.bundles[0];
                    let slot_params = slot
                        .blobs
                        .iter()
                        .find(|b| b.kind == BlobKind::Params)
                        .unwrap();
                    assert_eq!(slab[param_stride..2 * param_stride], slot_params.data);
                    let scale_stride = 4 * n as usize;
                    assert_eq!(
                        scales_raw[scale_stride..2 * scale_stride],
                        f32_slice_to_le_bytes(&slot.outputs[0].scales)
                    );
                }
                let max_w_l2 = format!("{stem}_max_w_l2");
                let norms_raw = tensor(&max_w_l2, HostTensorDtype::Fp32, &[slots as u64]);
                let norms: Vec<f32> = norms_raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect();
                assert!(norms.iter().all(|x| x.is_finite() && *x > 0.0));
                if bits == 6 {
                    assert_eq!(norms[0], 1682.0f32.sqrt());
                    assert_eq!(norms[1], 1.0);
                }
                json!({
                    "bits": bits,
                    "template_n40": template,
                    "expert_ids": expert_ids,
                    "weg_entries": weights,
                    "weg_per_expert_bytes": weight_strides,
                    "prm_entry": params,
                    "prm_per_expert_bytes": param_stride,
                    "out_scales_entry": scales,
                    "out_scales_per_expert": n,
                    "max_w_l2_entry": max_w_l2,
                })
            };

        let meta: Value =
            serde_json::from_slice(&reader.read_entry("layer_02_moe_meta.json").unwrap()).unwrap();
        assert_eq!(
            meta,
            json!({
                "version": 1,
                "num_experts": 4,
                "top_k": 2,
                "moe_intermediate_size": 256,
                "shared_intermediate_size": 256,
                "routed_scaling_factor": 2.5,
                "norm_topk_prob": true,
                "scoring": "sigmoid_with_bias_top_k",
                "activation": {"kind": "relu2"},
                "up_bank": {
                    "k": 256,
                    "n": 256,
                    "groups": [
                        group("up", 0, 256, 256, 4, &[0, 2]),
                        group("up", 1, 256, 256, 2, &[1, 3]),
                    ],
                },
                "down_bank": {
                    "k": 256,
                    "n": 256,
                    "groups": [
                        group("down", 0, 256, 256, 6, &[0, 1]),
                        group("down", 1, 256, 256, 4, &[2, 3]),
                    ],
                },
            })
        );

        // Truncated safetensors payload must fail loudly on read.
        let orig_len = std::fs::metadata(&st_path).unwrap().len();
        File::options()
            .write(true)
            .open(&st_path)
            .unwrap()
            .set_len(orig_len - 16)
            .unwrap();
        let trunc_src = NemotronHSafetensorsDir::open(dir.path()).unwrap();
        let err = calibrate_nemotron_h_fp32_chunks_rot(&trunc_src, &[&tokens], None, false, 0)
            .unwrap_err();
        assert!(err.to_string().contains("lm_head.weight"), "{err}");
    }
}
