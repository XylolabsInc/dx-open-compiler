// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Calibrate, compile and evaluate MiniCPM5-15B-A2.5B.
//!
//! Attention and shared projections use standalone N40 subgraphs. Each routed expert
//! projection uses a template N40 with banked weight and parameter slabs. The runtime
//! selects the expert by offset in those slabs.

#[cfg(test)]
use std::collections::BTreeMap;
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use n40c_container::compile_timing::Stage;
use n40c_container::{NPU40_DRAM_BASE_ADDR, BinBlob, BlobKind, N40File};
use n40c_ext::{
    ArchComponentRef, ArchFamily, BundleEntryMeta, EntryKind, FEATURE_HADAMARD_BLOCK_V1,
    HostTensorDtype, LayerQuantMeta, N40PackBuilder, N40PackReader, N40PackValidator,
    QuantMethodTag, QuantScheme, TensorLayout, W6PlanesMeta, XyloArch, XyloDynParams, XyloExt,
    XyloIoHints, XyloQuant,
};
use n40c_quant::{
    NPU40_W6_A16_CODE_MAX, NPU40_W6_PLANE_FACTOR, PortableMath, QuantizedWeight, WeightQuantMethod,
    quantize_gptq_from_activations_with_options, quantize_per_channel_minmax,
    quantize_per_channel_mse,
};
use n40c_sim::{load_sim_plan, plan::SimOpKind, validate_container};
use n40c_target::{Npu40GemmSpec, CoreMode, compile_npu40_gemm};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::gemma4::{compute_shard_count_for_mode_resident_checked, shards_fit_resident_budget};
use crate::llm::{
    CompileLlmOptions, CompileLlmSummary, LlamaCalibData, LlmEvalReport, SafetensorEntry,
    add_bias_inplace, apply_sigmoid_gate_inplace, argmax_f32, attention_step_f32,
    check_a16_calib_entry, compute_per_channel_out_scales, cosine_f32, embed_token_rows,
    f32_slice_to_le_bytes, fwht_blocks_inplace, fwht_vecs, index_safetensors_dir,
    kl_divergence_logits, load_optional_pack_host_tensor, load_pack_hadamard_max_block,
    matmul_batch_f32, matrix_row_rms, nll_for_target, o16_fallback_step, o16_out_step,
    partition_oc_shards, rms_norm_f32, rms_norm_heads_inplace, silu_f32, split_q_gate_f32,
};
use crate::qwen4_moe::ExpertPayload;
use crate::sim::{CachedNpu40Linear, SimShard, run_shards_batch};
use crate::{EmitError, Result};

const BANK_STRIDE: u64 = 0x1_0000_0000;
const MAX_DDR_BANKS: usize = 4;
const ATTN_GATE_STEMS: [&str; 4] = ["att_gate", "attn_gate", "g_proj", "gate_proj"];

fn check_shape<T: PartialEq + std::fmt::Debug>(
    name: &str,
    got: &[T],
    expected: &[T],
) -> Result<()> {
    if got != expected {
        return Err(EmitError::Other(format!(
            "{name}: shape {got:?}, expected {expected:?}"
        )));
    }
    Ok(())
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).p_exp())
}

// Divide the gate by the sigmoid denominator before multiplying by the up projection.
fn swiglu_div_f32(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up)
        .map(|(&g, &u)| silu_f32(g) * u)
        .collect()
}

// MiniCPM5 takes the reciprocal after computing the power for each RoPE frequency.
fn rope_inplace_simple(x: &mut [f32], head_dim: usize, pos: usize, rope_theta: f64) {
    let half = head_dim / 2;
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
    cfg: &MiniCpm5MoEConfig,
    chunk_lens: &[usize],
    [qs, ks, vs]: [&[Vec<f32>]; 3],
    [q_norm, k_norm]: [Option<&[f32]>; 2],
    att_gates: Option<&[Vec<f32>]>,
) -> Vec<Vec<f32>> {
    let mut attns = Vec::with_capacity(qs.len());
    let mut cursor = 0usize;
    for &clen in chunk_lens {
        let mut k_cache = Vec::with_capacity(clen);
        let mut v_cache = Vec::with_capacity(clen);
        for pos in 0..clen {
            let idx = cursor + pos;
            let (mut q, gate_opt) = if cfg.q_proj_has_gate {
                let (qq, gg) = split_q_gate_f32(&qs[idx], cfg.num_attention_heads, cfg.head_dim);
                (qq, Some(gg))
            } else {
                (qs[idx].clone(), None)
            };
            let mut k = ks[idx].clone();
            let v = vs[idx].clone();
            if let Some(qn) = q_norm {
                rms_norm_heads_inplace(&mut q, qn, cfg.rms_norm_eps);
            }
            if let Some(kn) = k_norm {
                rms_norm_heads_inplace(&mut k, kn, cfg.rms_norm_eps);
            }
            rope_inplace_simple(&mut q, cfg.head_dim, pos, cfg.rope_theta);
            rope_inplace_simple(&mut k, cfg.head_dim, pos, cfg.rope_theta);
            k_cache.push(k);
            v_cache.push(v);
            let mut attn = attention_step_f32(
                &q,
                &k_cache,
                &v_cache,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
            );
            if let Some(gate) = att_gates
                .map(|rows| rows[idx].as_slice())
                .or(gate_opt.as_deref())
            {
                apply_sigmoid_gate_inplace(&mut attn, gate);
            }
            attns.push(attn);
        }
        cursor += clen;
    }
    attns
}

/// Deterministic top-k host router matching `npu40_ext::moe_dispatch::MoeRouter`
/// (`RouterScoring::SigmoidWithBiasTopK`: `sigmoid(x @ gate.weight.T)`, optional bias for
/// top-k selection, normalized sigmoid weights scaled by `routed_scaling_factor`).
fn route_token_f32(
    x: &[f32],
    router_w: &[f32],
    router_bias: Option<&[f32]>,
    num_experts: usize,
    top_k: usize,
    routing: (f32, bool),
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
    let (routed_scaling_factor, normalize) = routing;
    let denom = if normalize {
        scored.iter().map(|(_, _, w)| *w).sum::<f32>().max(1e-20)
    } else {
        1.0
    };
    scored
        .into_iter()
        .map(|(eid, _, w)| (eid, (w / denom) * routed_scaling_factor))
        .collect()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MoeGroupMeta {
    bits: u8,
    template_n40: String,
    expert_ids: Vec<usize>,
    weg_entries: [Option<String>; MAX_DDR_BANKS],
    weg_per_expert_bytes: [usize; MAX_DDR_BANKS],
    prm_entry: String,
    prm_per_expert_bytes: usize,
    out_scales_entry: String,
    out_scales_per_expert: usize,
    max_w_l2_entry: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MoeBankMeta {
    k: usize,
    n: usize,
    groups: Vec<MoeGroupMeta>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MoeLayerMeta {
    version: u32,
    num_experts: usize,
    top_k: usize,
    moe_intermediate_size: usize,
    shared_intermediate_size: usize,
    routed_scaling_factor: f32,
    norm_topk_prob: bool,
    scoring: String,
    activation: serde_json::Value,
    up_bank: MoeBankMeta,
    down_bank: MoeBankMeta,
}

/// Returns `true` when `config_path` describes a `MiniCPM5MoEForCausalLM` checkpoint.
pub fn is_minicpm5_moe_config_json(config_path: &Path) -> bool {
    let Ok(txt) = std::fs::read_to_string(config_path) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) else {
        return false;
    };
    n40c_ext::detect_arch_family(&v) == ArchFamily::MiniCpm5MoE
}

/// Parsed configuration for `openbmb/MiniCPM5-15B-A2.5B` (`MiniCPM5MoEForCausalLM`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MiniCpm5MoEConfig {
    pub model_name: String,
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub first_k_dense_replace: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub n_shared_experts: usize,
    pub routed_scaling_factor: f32,
    pub norm_topk_prob: bool,
    pub use_gated_attention: bool,
    #[serde(default)]
    pub q_proj_has_gate: bool,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rope_theta: f64,
    pub rms_norm_eps: f32,
    pub bos_token_id: Option<u32>,
    #[serde(rename = "eos_token_id")]
    pub eos_token_ids: Vec<u32>,
    pub tie_word_embeddings: bool,
}

impl MiniCpm5MoEConfig {
    pub fn from_hf_config_str(text: &str, fallback_name: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(text)
            .map_err(|e| EmitError::Other(format!("parsing MiniCPM5 config: {e}")))?;
        let integer = |key: &str| -> Result<Option<usize>> {
            v.get(key)
                .map(|val| {
                    val.as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .ok_or_else(|| {
                            EmitError::Other(format!(
                                "config field '{key}' must be an unsigned integer"
                            ))
                        })
                })
                .transpose()
        };
        let required = |key: &str| {
            integer(key)?
                .ok_or_else(|| EmitError::Other(format!("missing required config field '{key}'")))
        };
        let number = |obj: &Value, key: &str| -> Result<Option<f64>> {
            obj.get(key)
                .map(|val| {
                    val.as_f64().ok_or_else(|| {
                        EmitError::Other(format!("config field '{key}' must be a number"))
                    })
                })
                .transpose()
        };
        let hidden_size = required("hidden_size")?;
        let intermediate_size = required("intermediate_size")?;
        let moe_intermediate_size = required("moe_intermediate_size")?;
        let num_hidden_layers = required("num_hidden_layers")?;
        let first_k_dense_replace = required("first_k_dense_replace")?;
        let n_routed_experts = required("n_routed_experts")?;
        let num_experts_per_tok = required("num_experts_per_tok")?;
        let n_shared_experts = required("n_shared_experts")?;
        let num_attention_heads = required("num_attention_heads")?;
        let num_key_value_heads = integer("num_key_value_heads")?.unwrap_or(num_attention_heads);
        let head_dim = integer("head_dim")?
            .unwrap_or_else(|| hidden_size.checked_div(num_attention_heads).unwrap_or(0));
        let vocab_size = required("vocab_size")?;

        let set = |key| v.get(key).filter(|x| !x.is_null());
        for (key, supported) in [
            ("hidden_act", serde_json::json!("silu")),
            ("attention_bias", serde_json::json!(false)),
            ("mlp_bias", serde_json::json!(false)),
            ("n_group", serde_json::json!(1)),
            ("topk_group", serde_json::json!(1)),
        ] {
            if let Some(got) = set(key)
                && *got != supported
            {
                return Err(EmitError::Other(format!(
                    "MiniCPM5: {key} {got} is not supported, only {supported}"
                )));
            }
        }
        if set("rope_scaling").is_some() {
            return Err(EmitError::Other(
                "MiniCPM5: rope_scaling is not supported".into(),
            ));
        }
        let rope_parameters = set("rope_parameters").unwrap_or(&Value::Null);
        if let Some(kind) = rope_parameters.get("rope_type").filter(|x| !x.is_null())
            && kind != "default"
        {
            return Err(EmitError::Other(format!(
                "MiniCPM5: rope_type {kind} is not supported"
            )));
        }
        if let Some(types) = set("mlp_layer_types") {
            let got = types.as_array().map_or(&[][..], Vec::as_slice);
            if got.len() < num_hidden_layers
                || got
                    .iter()
                    .take(num_hidden_layers)
                    .enumerate()
                    .any(|(l, kind)| {
                        kind != if l < first_k_dense_replace {
                            "dense"
                        } else {
                            "sparse"
                        }
                    })
            {
                return Err(EmitError::Other(
                    "MiniCPM5: mlp_layer_types does not match first_k_dense_replace".into(),
                ));
            }
        }
        let rope_theta = number(&v, "rope_theta")?
            .or(number(rope_parameters, "rope_theta")?)
            .unwrap_or(5_000_000.0);
        let rms_norm_eps = number(&v, "rms_norm_eps")?.unwrap_or(1e-6) as f32;
        let routed_scaling_factor = number(&v, "routed_scaling_factor")?.unwrap_or(1.0) as f32;
        let norm_topk_prob = v
            .get("norm_topk_prob")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let use_gated_attention = v
            .get("use_gated_attention")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let max_position_embeddings = integer("max_position_embeddings")?.unwrap_or(524_288);
        let bos_token_id = v
            .get("bos_token_id")
            .and_then(Value::as_u64)
            .map(|id| id as u32);
        let mut eos_token_ids = Vec::new();
        let mut push_eos = |id: u64| {
            let id = id as u32;
            if !eos_token_ids.contains(&id) {
                eos_token_ids.push(id);
            }
        };
        match v.get("eos_token_id") {
            Some(Value::Number(id)) => id.as_u64().into_iter().for_each(&mut push_eos),
            Some(Value::Array(ids)) => ids.iter().filter_map(Value::as_u64).for_each(push_eos),
            _ => {}
        }
        let tie_word_embeddings = v
            .get("tie_word_embeddings")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let model_name = v
            .get("_name_or_path")
            .or_else(|| v.get("model_name"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(fallback_name)
            .to_string();

        let config = Self {
            model_name,
            model_type: "minicpm5_moe".to_string(),
            hidden_size,
            intermediate_size,
            moe_intermediate_size,
            num_hidden_layers,
            first_k_dense_replace,
            n_routed_experts,
            num_experts_per_tok,
            n_shared_experts,
            routed_scaling_factor,
            norm_topk_prob,
            use_gated_attention,
            q_proj_has_gate: use_gated_attention,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            max_position_embeddings,
            rope_theta,
            rms_norm_eps,
            bos_token_id,
            eos_token_ids,
            tie_word_embeddings,
        };
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<()> {
        if [
            self.hidden_size,
            self.intermediate_size,
            self.moe_intermediate_size,
            self.num_hidden_layers,
            self.n_routed_experts,
            self.n_shared_experts,
            self.num_experts_per_tok,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.vocab_size,
        ]
        .contains(&0)
            || !self
                .num_attention_heads
                .is_multiple_of(self.num_key_value_heads)
            || !self.head_dim.is_multiple_of(2)
            || self.num_experts_per_tok > self.n_routed_experts
        {
            return Err(EmitError::Other("invalid MiniCPM5 model dimensions".into()));
        }
        if self.q_proj_has_gate && !self.use_gated_attention {
            return Err(EmitError::Other(
                "MiniCPM5: q_proj contains a gate with use_gated_attention off".into(),
            ));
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
                    "MiniCPM5: {name} must be finite and positive"
                )));
            }
        }
        Ok(())
    }

    #[cfg(test)]
    /// Tiny 2-layer synthetic MiniCPM5-MoE (`L0` dense + `L1` MoE with 4 experts / top-2 +
    /// 1 shared expert and gated attention).
    pub fn synthetic_tiny() -> Self {
        Self {
            model_name: "synthetic-minicpm5-moe-2L-256".to_string(),
            model_type: "minicpm5_moe".to_string(),
            hidden_size: 256,
            intermediate_size: 256,
            moe_intermediate_size: 256,
            num_hidden_layers: 2,
            first_k_dense_replace: 1,
            n_routed_experts: 4,
            num_experts_per_tok: 2,
            n_shared_experts: 1,
            routed_scaling_factor: 3.66,
            norm_topk_prob: true,
            use_gated_attention: true,
            q_proj_has_gate: false,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            vocab_size: 256,
            max_position_embeddings: 4096,
            rope_theta: 5_000_000.0,
            rms_norm_eps: 1e-6,
            bos_token_id: Some(0),
            eos_token_ids: vec![1],
            tie_word_embeddings: false,
        }
    }

    pub fn is_dense_layer(&self, l: usize) -> bool {
        l < self.first_k_dense_replace
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn q_proj_out_dim(&self) -> usize {
        if self.q_proj_has_gate {
            2 * self.q_dim()
        } else {
            self.q_dim()
        }
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub fn shared_intermediate_size(&self) -> usize {
        self.moe_intermediate_size * self.n_shared_experts
    }

    fn has_separate_attention_gate(&self) -> bool {
        self.use_gated_attention && !self.q_proj_has_gate
    }

    fn layers_to_emit(&self, opts: &CompileLlmOptions) -> usize {
        opts.max_layers
            .unwrap_or(self.num_hidden_layers)
            .min(self.num_hidden_layers)
    }

    // Projection shapes are in [output channels, input channels] order.
    fn layer_projections(&self, l: usize, fused: bool) -> Vec<(&'static str, [usize; 2])> {
        let h = self.hidden_size;
        let q = self.q_dim();
        let q_out = self.q_proj_out_dim();
        let kv = self.kv_dim();
        let mut projections = vec![("o_proj", [h, q])];
        if fused {
            projections.push(("qkv_proj", [q_out + 2 * kv, h]));
        } else {
            projections.extend([
                ("q_proj", [q_out, h]),
                ("k_proj", [kv, h]),
                ("v_proj", [kv, h]),
            ]);
        }
        if self.has_separate_attention_gate() {
            projections.push(("attn_gate_proj", [q, h]));
        }
        if self.is_dense_layer(l) {
            let inter = self.intermediate_size;
            if fused {
                projections.push(("gate_up_proj", [2 * inter, h]));
            } else {
                projections.extend([("gate_proj", [inter, h]), ("up_proj", [inter, h])]);
            }
            projections.push(("down_proj", [h, inter]));
        } else {
            let mi = self.moe_intermediate_size;
            let si = self.shared_intermediate_size();
            projections.extend([
                ("shared_gate_up_proj", [2 * si, h]),
                ("shared_down_proj", [h, si]),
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
                self.layer_projections(l, opts.fuse_qkv_mlp)
                    .into_iter()
                    .any(|(role, _)| uses_a16(role))
            })
    }
}

type AttentionGate = (Vec<f32>, Option<Vec<f32>>);

pub trait MiniCpm5MoEWeightSource: Send + Sync {
    fn config(&self) -> &MiniCpm5MoEConfig;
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
    /// tensors (`experts.gate_up_proj` + `experts.down_proj`).
    fn read_expert_weights(&self, l: usize, e: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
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
        // Fallback: stacked 3D `[E, 2*I_moe, H]` and `[E, H, I_moe]` tensors.
        let gu_key = format!("model.layers.{l}.mlp.experts.gate_up_proj");
        let dn_key = format!("model.layers.{l}.mlp.experts.down_proj");
        let gu_all = self.read_tensor_shaped(&gu_key, &[cfg.n_routed_experts, 2 * mi, h])?;
        let dn_all = self.read_tensor_shaped(&dn_key, &[cfg.n_routed_experts, h, mi])?;
        let gu_stride = 2 * mi * h;
        let dn_stride = h * mi;
        let gu_e = gu_all.chunks_exact(gu_stride).nth(e).ok_or_else(|| {
            EmitError::Other(format!("layer {l}: routed expert {e} is out of range"))
        })?;
        let gw = gu_e[..mi * h].to_vec();
        let uw = gu_e[mi * h..].to_vec();
        let dw = dn_all[e * dn_stride..(e + 1) * dn_stride].to_vec();
        Ok((gw, uw, dw))
    }

    fn read_shared_expert_weights(&self, l: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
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
        let e = cfg.n_routed_experts;
        let w = self.read_tensor_shaped(
            &format!("model.layers.{l}.mlp.gate.weight"),
            &[e, cfg.hidden_size],
        )?;
        let bias = self.read_optional_tensor_shaped(
            &format!("model.layers.{l}.mlp.gate.e_score_correction_bias"), &[e],
        )?.or(self.read_optional_tensor_shaped(&format!("model.layers.{l}.mlp.gate.bias"), &[e])?);
        Ok((w, bias))
    }

    fn read_attention_gate(&self, l: usize) -> Result<Option<AttentionGate>> {
        let cfg = self.config();
        let Some(name) = attention_gate_stem(self, l)? else {
            return Ok(None);
        };
        let weight =
            self.read_tensor_shaped(&format!("{name}.weight"), &[cfg.q_dim(), cfg.hidden_size])?;
        let bias = self.read_optional_tensor_shaped(&format!("{name}.bias"), &[cfg.q_dim()])?;
        Ok(Some((weight, bias)))
    }
}

fn mlp_weight_keys<S: MiniCpm5MoEWeightSource + ?Sized>(
    src: &S,
    stem: &str,
) -> Option<[String; 3]> {
    let keys = ["gate_proj", "up_proj", "down_proj"].map(|proj| format!("{stem}.{proj}.weight"));
    keys.iter().any(|key| src.has_tensor(key)).then_some(keys)
}

fn shared_expert_weight_keys<S: MiniCpm5MoEWeightSource + ?Sized>(
    src: &S,
    l: usize,
) -> Result<[String; 3]> {
    ["shared_experts", "shared_expert"]
        .into_iter()
        .find_map(|stem| mlp_weight_keys(src, &format!("model.layers.{l}.mlp.{stem}")))
        .ok_or_else(|| {
            EmitError::Other(format!(
                "layer {l} missing shared_experts/shared_expert weights"
            ))
        })
}

fn attention_gate_stem<S: MiniCpm5MoEWeightSource + ?Sized>(
    src: &S,
    l: usize,
) -> Result<Option<String>> {
    let separate_gate = src.config().has_separate_attention_gate();
    let mut gate = None;
    for stem in ATTN_GATE_STEMS {
        let name = format!("model.layers.{l}.self_attn.{stem}");
        if src.has_tensor(&format!("{name}.weight")) {
            if !separate_gate || gate.is_some() {
                return Err(EmitError::Other(format!(
                    "layer {l}: unexpected attention gate '{name}'"
                )));
            }
            gate = Some(name);
        } else if src.has_tensor(&format!("{name}.bias")) {
            return Err(EmitError::Other(format!(
                "{name}.bias requires {name}.weight"
            )));
        }
    }
    if separate_gate && gate.is_none() {
        return Err(EmitError::Other(format!(
            "layer {l}: missing separate attention gate weights"
        )));
    }
    Ok(gate)
}

pub struct MiniCpm5MoESafetensorsDir {
    dir: PathBuf,
    config: MiniCpm5MoEConfig,
    config_json: String,
    index: HashMap<String, SafetensorEntry>,
}

impl MiniCpm5MoESafetensorsDir {
    pub fn open(dir: &Path) -> Result<Self> {
        let fallback = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("minicpm5-moe");
        let path = dir.join("config.json");
        let config_json = std::fs::read_to_string(&path)
            .map_err(|e| EmitError::Other(format!("reading {}: {e}", path.display())))?;
        let mut config = MiniCpm5MoEConfig::from_hf_config_str(&config_json, fallback)?;
        let index = index_safetensors_dir(dir)?;
        let q_name = "model.layers.0.self_attn.q_proj.weight";
        let q_ent = index
            .get(q_name)
            .ok_or_else(|| EmitError::Other(format!("missing tensor '{q_name}'")))?;
        config.q_proj_has_gate =
            config.use_gated_attention && q_ent.shape == [2 * config.q_dim(), config.hidden_size];
        check_shape(
            q_name,
            &q_ent.shape,
            &[config.q_proj_out_dim(), config.hidden_size],
        )?;
        Ok(Self {
            dir: dir.to_path_buf(),
            config,
            config_json,
            index,
        })
    }
}

impl MiniCpm5MoEWeightSource for MiniCpm5MoESafetensorsDir {
    fn config(&self) -> &MiniCpm5MoEConfig {
        &self.config
    }

    fn tensor_shape(&self, name: &str) -> Option<&[usize]> {
        self.index.get(name).map(|entry| entry.shape.as_slice())
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let ent = self.index.get(name).ok_or_else(|| {
            EmitError::Other(format!(
                "tensor '{name}' missing from MiniCPM5 safetensors in {}",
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

/// Deterministic synthetic `MiniCPM5MoE` model for fast end-to-end compilation & accuracy tests.
#[cfg(test)]
struct SyntheticMiniCpm5MoEModel {
    pub config: MiniCpm5MoEConfig,
    pub tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
}

#[cfg(test)]
impl SyntheticMiniCpm5MoEModel {
    pub fn generate(config: MiniCpm5MoEConfig, seed: u64) -> Self {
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
        let q_proj = config.q_proj_out_dim();
        let q_dim = config.q_dim();
        let kv_dim = config.kv_dim();
        let inv_h = (h as f32).sqrt().recip() * 0.5;
        let inv_i = (inter as f32).sqrt().recip() * 0.5;
        let inv_m = (mi as f32).sqrt().recip() * 0.5;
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
                make_mat(&mut st, q_proj, h, inv_h),
            );
            tensors.insert(
                format!("model.layers.{l}.self_attn.k_proj.weight"),
                make_mat(&mut st, kv_dim, h, inv_h),
            );
            tensors.insert(
                format!("model.layers.{l}.self_attn.v_proj.weight"),
                make_mat(&mut st, kv_dim, h, inv_h),
            );
            if config.use_gated_attention && !config.q_proj_has_gate {
                tensors.insert(
                    format!("model.layers.{l}.self_attn.att_gate.weight"),
                    make_mat(&mut st, q_dim, h, inv_h),
                );
            }
            tensors.insert(
                format!("model.layers.{l}.self_attn.o_proj.weight"),
                make_mat(&mut st, h, q_dim, inv_h),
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
                    make_mat(&mut st, config.n_routed_experts, h, inv_h),
                );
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
                        make_mat(&mut st, h, mi, inv_m * 0.5),
                    );
                }
            }
        }
        tensors.insert("model.norm.weight".into(), make_norm(&mut st, h));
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
impl MiniCpm5MoEWeightSource for SyntheticMiniCpm5MoEModel {
    fn config(&self) -> &MiniCpm5MoEConfig {
        &self.config
    }

    fn tensor_shape(&self, name: &str) -> Option<&[usize]> {
        self.tensors.get(name).map(|(shape, _)| shape.as_slice())
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        self.tensors
            .get(name)
            .cloned()
            .ok_or_else(|| EmitError::Other(format!("synthetic MiniCPM5 tensor '{name}' missing")))
    }
}

fn quantize_embed_rows_q8(embed: &[f32], vocab: usize, h: usize) -> (Vec<u8>, Vec<f32>) {
    let mut q8 = vec![0u8; vocab * h];
    let mut scales = vec![1.0f32; vocab];
    for r in 0..vocab {
        let row = &embed[r * h..(r + 1) * h];
        let amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let sc = if amax > 0.0 { amax / 127.0 } else { 1.0 };
        let inv = 1.0 / sc;
        scales[r] = sc;
        let dst = &mut q8[r * h..(r + 1) * h];
        for (d, &v) in dst.iter_mut().zip(row.iter()) {
            *d = (v * inv).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
    (q8, scales)
}

fn record_calib_proj(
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
    let xs_cal = if hadamard_max_block > 1 {
        fwht_vecs(xs_raw, hadamard_max_block)
    } else {
        xs_raw.to_vec()
    };
    let smooth = vec![1.0f32; xs_cal[0].len()];
    let scales = compute_per_channel_out_scales(&xs_cal, ys, &smooth, oc);
    calib.out_scales.insert(proj_name.to_string(), scales);
    if collect_inputs {
        calib
            .calib_inputs
            .entry(proj_name.to_string())
            .or_default()
            .extend(xs_cal);
    }
}

fn validate_hadamard_block(block: usize) -> Result<()> {
    if block > 1 && (!block.is_power_of_two() || block > (1 << 30)) {
        return Err(EmitError::Other(format!(
            "--hadamard-block {block} must be 0 or a power of two up to 2^30"
        )));
    }
    Ok(())
}

/// Check that the requested options can be applied to MiniCPM5 projections.
fn validate_minicpm5_moe_options(opts: &CompileLlmOptions) -> Result<()> {
    if !matches!(opts.n40_version, 7 | 8) {
        return Err(EmitError::Other(
            "MiniCPM5 --n40-version must be 7 or 8".into(),
        ));
    }
    if !matches!(opts.knobs.in_act_bits, 8 | 16) || !matches!(opts.knobs.out_act_bits, 8 | 16) {
        return Err(EmitError::Other(
            "MiniCPM5 activation widths must be 8 or 16".into(),
        ));
    }
    if opts.max_layers == Some(0) {
        return Err(EmitError::Other(
            "MiniCPM5 --max-layers must be positive".into(),
        ));
    }
    if opts.prefill_batch != 0 {
        return Err(EmitError::Other(
            "MiniCPM5 emits single-row programs. Use --prefill-batch 0".into(),
        ));
    }
    if matches!(opts.weight_method, WeightQuantMethod::SmoothQuant { .. })
        || opts.smooth_alpha.is_some()
    {
        return Err(EmitError::Other(
            "MiniCPM5 does not support --weights smoothquant or --smooth-alpha".into(),
        ));
    }
    if opts.imatrix.is_some() || opts.calib_prior_lambda.is_some() {
        return Err(EmitError::Other(
            "MiniCPM5 does not support --imatrix or --imatrix-lambda".into(),
        ));
    }
    if matches!(opts.core_mode, CoreMode::Multi | CoreMode::All) {
        return Err(EmitError::Other(
            "MiniCPM5 --core-mode must be single, global4 or global8".into(),
        ));
    }
    if opts.decode_global4 && opts.core_mode != CoreMode::Global8 {
        return Err(EmitError::Other(
            "MiniCPM5 --decode-global4 requires --core-mode global8".into(),
        ));
    }
    if let WeightQuantMethod::Gptq { damp_percent, .. } = opts.weight_method
        && (!damp_percent.is_finite() || damp_percent < 0.0)
    {
        return Err(EmitError::Other(
            "MiniCPM5 GPTQ damping must be finite and nonnegative".into(),
        ));
    }
    validate_hadamard_block(opts.hadamard_max_block)
}

/// The checkpoint and options validated before calibration, with static projection shard counts.
pub struct MiniCpm5MoECompilePlan<'a, S> {
    src: &'a S,
    opts: &'a CompileLlmOptions,
    n_layers: usize,
    core_mode: CoreMode,
    static_shards: HashMap<(Option<usize>, &'static str), usize>,
}

impl<S: MiniCpm5MoEWeightSource> MiniCpm5MoECompilePlan<'_, S> {
    pub fn compile(self, calib: Option<&LlamaCalibData>) -> Result<(Vec<u8>, CompileLlmSummary)> {
        compile_minicpm5_moe_pack(self, calib)
    }
}

/// Check the projections and required tensor headers without reading weight values.
pub fn validate_minicpm5_moe_plan<'a, S: MiniCpm5MoEWeightSource>(
    src: &'a S,
    opts: &'a CompileLlmOptions,
) -> Result<MiniCpm5MoECompilePlan<'a, S>> {
    opts.reject_prefill_rows("MiniCPM5")?;
    let cfg = src.config();
    cfg.validate()?;
    validate_minicpm5_moe_options(opts)?;
    let n_layers = cfg.layers_to_emit(opts);
    opts.validate_bits_map(n_layers)?;
    let core_mode = if opts.decode_global4 {
        CoreMode::Global4
    } else {
        opts.core_mode
    };
    let mut static_shards = HashMap::new();
    let mut check_projection =
        |layer: Option<usize>, role: &'static str, [oc, ic]: [usize; 2]| -> Result<()> {
            let name =
                || layer.map_or_else(|| role.to_string(), |l| format!("{role} in layer {l}"));
            let bits = opts.effective_bits_for(layer, role);
            let (input, output) = opts.effective_act_bits_for(role);
            if bits == 6 && input != 16 {
                return Err(EmitError::Other(format!(
                    "{}: W6 requires 16-bit input activations",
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
                        "{}: routed expert exceeds the {} MiB per-bank resident budget",
                        name(),
                        n40c_target::MAX_BANK_WEIGHT_BYTES / (1024 * 1024),
                    )));
                }
            } else {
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
                        "{}: MiniCPM5 supports at most 64 projection shards",
                        name()
                    )));
                }
                static_shards.insert((layer, role), n_shards);
            }
            Ok(())
        };
    check_projection(None, "lm_head", [cfg.vocab_size, cfg.hidden_size])?;
    for l in 0..n_layers {
        for (role, shape) in cfg.layer_projections(l, opts.fuse_qkv_mlp) {
            check_projection(Some(l), role, shape)?;
        }
    }
    validate_checkpoint_tensors(src, n_layers)?;
    Ok(MiniCpm5MoECompilePlan {
        src,
        opts,
        n_layers,
        core_mode,
        static_shards,
    })
}

fn validate_checkpoint_tensors<S: MiniCpm5MoEWeightSource>(src: &S, n_layers: usize) -> Result<()> {
    let cfg = src.config();
    let check = |name: &str, expected: &[usize]| {
        let shape = src
            .tensor_shape(name)
            .ok_or_else(|| EmitError::Other(format!("missing MiniCPM5 tensor '{name}'")))?;
        check_shape(name, shape, expected)
    };
    let h = cfg.hidden_size;
    let mi = cfg.moe_intermediate_size;
    let si = cfg.shared_intermediate_size();
    let q = cfg.q_dim();
    let kv = cfg.kv_dim();
    let experts = cfg.n_routed_experts;
    let check_mlp = |keys: [String; 3], width| -> Result<()> {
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
        for norm in ["input_layernorm", "post_attention_layernorm"] {
            check(&format!("{layer}.{norm}.weight"), &[h])?;
        }
        for (proj, shape) in [
            ("q_proj", [cfg.q_proj_out_dim(), h]),
            ("k_proj", [kv, h]),
            ("v_proj", [kv, h]),
            ("o_proj", [h, q]),
        ] {
            check(&format!("{layer}.self_attn.{proj}.weight"), &shape)?;
        }
        for norm in ["q_norm", "k_norm"] {
            let name = format!("{layer}.self_attn.{norm}.weight");
            if src.has_tensor(&name) {
                check(&name, &[cfg.head_dim])?;
            }
        }
        if let Some(gate) = attention_gate_stem(src, l)? {
            check(&format!("{gate}.weight"), &[q, h])?;
            let bias = format!("{gate}.bias");
            if src.has_tensor(&bias) {
                check(&bias, &[q])?;
            }
        }
        if cfg.is_dense_layer(l) {
            let keys =
                ["gate_proj", "up_proj", "down_proj"].map(|p| format!("{layer}.mlp.{p}.weight"));
            check_mlp(keys, cfg.intermediate_size)?;
        } else {
            check(&format!("{layer}.mlp.gate.weight"), &[experts, h])?;
            for bias in ["e_score_correction_bias", "bias"] {
                let name = format!("{layer}.mlp.gate.{bias}");
                if src.has_tensor(&name) {
                    check(&name, &[experts])?;
                }
            }
            check_mlp(shared_expert_weight_keys(src, l)?, si)?;
            let mut stacked = false;
            for e in 0..experts {
                if let Some(keys) = mlp_weight_keys(src, &format!("{layer}.mlp.experts.{e}")) {
                    check_mlp(keys, mi)?;
                } else {
                    stacked = true;
                }
            }
            if stacked {
                check(
                    &format!("{layer}.mlp.experts.gate_up_proj"),
                    &[experts, 2 * mi, h],
                )?;
                check(&format!("{layer}.mlp.experts.down_proj"), &[experts, h, mi])?;
            }
        }
    }
    Ok(())
}

/// Collect per-projection output scales and, for GPTQ, the projection inputs.
pub fn calibrate_minicpm5_moe_fp32_chunks_rot<S: MiniCpm5MoEWeightSource>(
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

fn forward_fp32<S: MiniCpm5MoEWeightSource>(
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
            "MiniCPM5 --max-layers must be positive".into(),
        ));
    }
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let mi = cfg.moe_intermediate_size;
    let si = cfg.shared_intermediate_size();
    let q_proj_dim = cfg.q_proj_out_dim();
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();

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
            &[q_proj_dim, h],
        )?;
        let kw = src.read_tensor_shaped(
            &format!("model.layers.{l}.self_attn.k_proj.weight"),
            &[kv_dim, h],
        )?;
        let vw = src.read_tensor_shaped(
            &format!("model.layers.{l}.self_attn.v_proj.weight"),
            &[kv_dim, h],
        )?;
        let q_norm = src.read_optional_tensor_shaped(
            &format!("model.layers.{l}.self_attn.q_norm.weight"),
            &[cfg.head_dim],
        )?;
        let k_norm = src.read_optional_tensor_shaped(
            &format!("model.layers.{l}.self_attn.k_norm.weight"),
            &[cfg.head_dim],
        )?;
        let ow = src.read_tensor_shaped(
            &format!("model.layers.{l}.self_attn.o_proj.weight"),
            &[h, q_dim],
        )?;

        let xns: Vec<Vec<f32>> = h_states
            .iter()
            .map(|hv| rms_norm_f32(hv, &in_ln, cfg.rms_norm_eps))
            .collect();
        let qs = matmul_batch_f32(&xns, &qw, q_proj_dim, h);
        let ks = matmul_batch_f32(&xns, &kw, kv_dim, h);
        let vs = matmul_batch_f32(&xns, &vw, kv_dim, h);
        let att_gates = src.read_attention_gate(l)?.map(|(weight, bias)| {
            let mut ags = matmul_batch_f32(&xns, &weight, q_dim, h);
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_att_gate"),
                &xns,
                &ags,
                q_dim,
                false,
                hadamard_max_block,
            );
            for row in &mut ags {
                add_bias_inplace(row, bias.as_deref());
            }
            ags
        });
        record_calib_proj(
            &mut calib,
            &format!("layer_{l:02}_q_proj"),
            &xns,
            &qs,
            q_proj_dim,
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

        let attns = attention_chunks(
            cfg,
            &chunk_lens,
            [&qs, &ks, &vs],
            [q_norm.as_deref(), k_norm.as_deref()],
            att_gates.as_deref(),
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
            let sws: Vec<Vec<f32>> = gs
                .iter()
                .zip(us.iter())
                .map(|(g, u)| swiglu_div_f32(g, u))
                .collect();
            let ds = matmul_batch_f32(&sws, &dw, h, inter);
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_gate_proj"),
                &xn2s,
                &gs,
                inter,
                collect_inputs,
                hadamard_max_block,
            );
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_up_proj"),
                &xn2s,
                &us,
                inter,
                false,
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

            let (sgw, suw, sdw) = src.read_shared_expert_weights(l)?;
            let sgs = matmul_batch_f32(&xn2s, &sgw, si, h);
            let sus = matmul_batch_f32(&xn2s, &suw, si, h);
            let ssws: Vec<Vec<f32>> = sgs
                .iter()
                .zip(sus.iter())
                .map(|(g, u)| swiglu_div_f32(g, u))
                .collect();
            let sds = matmul_batch_f32(&ssws, &sdw, h, si);
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_shared_gate_proj"),
                &xn2s,
                &sgs,
                si,
                collect_inputs,
                hadamard_max_block,
            );
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_shared_up_proj"),
                &xn2s,
                &sus,
                si,
                false,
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

            // Route every token and group active tokens by expert_id for batched calibration.
            let mut expert_tokens: Vec<Vec<(usize, f32)>> = vec![Vec::new(); cfg.n_routed_experts];
            for (t, xn) in xn2s.iter().enumerate() {
                let routed = route_token_f32(
                    xn,
                    &router_w,
                    router_bias.as_deref(),
                    cfg.n_routed_experts,
                    cfg.num_experts_per_tok,
                    (cfg.routed_scaling_factor, cfg.norm_topk_prob),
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
                    sws.push(swiglu_div_f32(g, u));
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

fn projection_input_scale(weight_bits: u8, act_bits: u8) -> f32 {
    if weight_bits == 6 {
        1.0 / NPU40_W6_A16_CODE_MAX as f32
    } else if act_bits == 16 {
        1.0 / 32_639.0
    } else {
        1.0 / 127.0
    }
}

fn expert_weight_bank(blob: &BinBlob) -> Result<usize> {
    blob.locs
        .first()
        .and_then(|loc| loc.npu_addr.checked_sub(NPU40_DRAM_BASE_ADDR))
        .map(|offset| (offset / BANK_STRIDE) as usize)
        .filter(|&bank| bank < MAX_DDR_BANKS)
        .ok_or_else(|| EmitError::Other("expert weight blob has an invalid DDR bank".into()))
}

#[derive(Default)]
struct ExpertSlabs {
    template: Option<Vec<u8>>,
    weights: [Vec<u8>; MAX_DDR_BANKS],
    weight_strides: [usize; MAX_DDR_BANKS],
    params: Vec<u8>,
    param_stride: usize,
    out_scales: Vec<f32>,
    max_w_l2: Vec<f32>,
}

impl ExpertSlabs {
    fn append(&mut self, name: &str, n40: &N40File, scales: &[f32]) -> Result<()> {
        let expert = self.max_w_l2.len();
        let bundle = n40
            .bundles
            .first()
            .ok_or_else(|| EmitError::Other(format!("{name}: expert N40 has no bundle")))?;
        let mut weights = [None; MAX_DDR_BANKS];
        let mut params = None;
        for blob in &bundle.blobs {
            match blob.kind {
                BlobKind::Weights => {
                    let bank = expert_weight_bank(blob)?;
                    if weights[bank].replace(blob.data.as_slice()).is_some() {
                        return Err(EmitError::Other(format!(
                            "{name}: multiple weight blobs in bank {bank}"
                        )));
                    }
                }
                BlobKind::Params if params.is_none() => params = Some(blob.data.as_slice()),
                BlobKind::Params => {
                    return Err(EmitError::Other(format!(
                        "{name}: multiple parameter blobs"
                    )));
                }
                _ => {}
            }
        }
        let params =
            params.ok_or_else(|| EmitError::Other(format!("{name}: missing parameter blob")))?;
        let weight_strides = weights.map(|slot| slot.map_or(0, <[u8]>::len));
        if expert == 0 {
            let report = validate_container(n40);
            if !report.is_ok() {
                return Err(EmitError::Other(format!(
                    "MoE template '{name}' failed validation: {:?}",
                    report.errors().collect::<Vec<_>>()
                )));
            }
            self.template = Some(n40.to_bytes_with_checksums());
            self.weight_strides = weight_strides;
            self.param_stride = params.len();
        } else if self.weight_strides != weight_strides || self.param_stride != params.len() {
            return Err(EmitError::Other(format!(
                "{name}: expert {expert} differs from the template's slab strides"
            )));
        }

        let timer = Stage::ProgramCheck.start();
        let linear = CachedNpu40Linear::from_n40(n40)
            .map_err(|err| EmitError::Other(format!("{name}: expert {expert}: {err}")))?;
        timer.finish_with(|| params.len() + weight_strides.into_iter().sum::<usize>());
        // The runtime requires a positive A16 guard. A zero matrix needs no extra headroom.
        let max_w_l2 = if linear.in_act_bits == 16 {
            linear.max_w_l2.max(1.0)
        } else {
            linear.max_w_l2
        };
        self.append_data(
            name,
            weights.map(|w| w.unwrap_or_default()),
            params,
            scales,
            max_w_l2,
        )
    }

    fn append_data(
        &mut self,
        name: &str,
        weights: [&[u8]; MAX_DDR_BANKS],
        params: &[u8],
        scales: &[f32],
        max_w_l2: f32,
    ) -> Result<()> {
        if weights.map(<[u8]>::len) != self.weight_strides || params.len() != self.param_stride {
            let expert = self.max_w_l2.len();
            return Err(EmitError::Other(format!(
                "{name}: expert {expert} differs from the template's slab strides"
            )));
        }
        for (slab, weight) in self.weights.iter_mut().zip(weights) {
            slab.extend_from_slice(weight);
        }
        self.params.extend_from_slice(params);
        self.out_scales.extend_from_slice(scales);
        self.max_w_l2.push(max_w_l2);
        Ok(())
    }

    fn append_payload(
        &mut self,
        name: &str,
        payload: Result<(ExpertPayload, Vec<f32>, bool)>,
    ) -> Result<usize> {
        let (payload, scales, unrouted) = payload?;
        match payload {
            ExpertPayload::Program(n40) => self.append(name, &n40, &scales)?,
            ExpertPayload::Replacement {
                weights,
                params,
                max_w_l2,
            } => {
                self.append_data(
                    name,
                    weights.each_ref().map(Vec::as_slice),
                    &params,
                    &scales,
                    max_w_l2,
                )?;
            }
        }
        Ok(usize::from(unrouted))
    }

    fn write(
        self,
        builder: &mut N40PackBuilder,
        stem: &str,
        k: usize,
        n: usize,
        bits: u8,
    ) -> Result<(MoeBankMeta, usize)> {
        let template_n40 = format!("{stem}_tmpl.n40");
        let template = self
            .template
            .ok_or_else(|| EmitError::Other(format!("{stem}: missing expert template")))?;
        builder
            .add_n40_subgraph(&template_n40, &template)
            .map_err(|e| EmitError::Other(e.to_string()))?;

        let mut write_tensor =
            |name: String, dtype, elements: usize, data: &[u8]| -> Result<String> {
                builder
                    .add_host_tensor(&name, dtype, vec![elements as u64], data)
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                Ok(name)
            };
        let mut weg_entries = [const { None }; MAX_DDR_BANKS];
        let mut tensors = 3;
        for (bank, weights) in self.weights.iter().enumerate() {
            if !weights.is_empty() {
                weg_entries[bank] = Some(write_tensor(
                    format!("{stem}_weg_b{bank}"),
                    HostTensorDtype::RawBytes,
                    weights.len(),
                    weights,
                )?);
                tensors += 1;
            }
        }
        let prm_entry = write_tensor(
            format!("{stem}_prm"),
            HostTensorDtype::RawBytes,
            self.params.len(),
            &self.params,
        )?;
        let out_scales_entry = write_tensor(
            format!("{stem}_out_scales"),
            HostTensorDtype::Fp32,
            self.out_scales.len(),
            &f32_slice_to_le_bytes(&self.out_scales),
        )?;
        let max_w_l2_entry = write_tensor(
            format!("{stem}_max_w_l2"),
            HostTensorDtype::Fp32,
            self.max_w_l2.len(),
            &f32_slice_to_le_bytes(&self.max_w_l2),
        )?;

        let group = MoeGroupMeta {
            bits,
            template_n40,
            expert_ids: (0..self.max_w_l2.len()).collect(),
            weg_entries,
            weg_per_expert_bytes: self.weight_strides,
            prm_entry,
            prm_per_expert_bytes: self.param_stride,
            out_scales_entry,
            out_scales_per_expert: n,
            max_w_l2_entry,
        };
        Ok((
            MoeBankMeta {
                k,
                n,
                groups: vec![group],
            },
            tensors,
        ))
    }
}

/// Compile a `MiniCPM5MoEForCausalLM` model into a `.n40pack` bundle with validated
/// projection programs and banked expert slabs.
pub fn compile_minicpm5_moe_to_n40pack_calibrated<S: MiniCpm5MoEWeightSource>(
    src: &S,
    opts: &CompileLlmOptions,
    calib: Option<&LlamaCalibData>,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    validate_minicpm5_moe_plan(src, opts)?.compile(calib)
}

fn compile_minicpm5_moe_pack<S: MiniCpm5MoEWeightSource>(
    plan: MiniCpm5MoECompilePlan<'_, S>,
    calib: Option<&LlamaCalibData>,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    let MiniCpm5MoECompilePlan {
        src,
        opts,
        n_layers,
        core_mode,
        static_shards,
    } = plan;
    let cfg = src.config();
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let mi = cfg.moe_intermediate_size;
    let si = cfg.shared_intermediate_size();
    let q_proj_dim = cfg.q_proj_out_dim();
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    if matches!(opts.weight_method, WeightQuantMethod::Gptq { .. }) && calib.is_none() {
        return Err(EmitError::Other(
            "MiniCPM5 --weights gptq requires calibration tokens".into(),
        ));
    }

    let pack_uses_a16 = cfg.emits_any_a16(opts);
    check_a16_calib_entry(pack_uses_a16, opts.allow_uncalibrated_a16, calib)?;

    let mut builder = N40PackBuilder::new(&cfg.model_name)
        .with_chunk_bytes(opts.chunk_bytes)
        .map_err(|e| EmitError::Other(e.to_string()))?
        .with_compression(opts.compression);
    struct CompileAcc {
        subgraphs_emitted: usize,
        total_npu_weight_bytes: u64,
        components: Vec<ArchComponentRef>,
        quant_layers: Vec<LayerQuantMeta>,
        observed_bits: BTreeSet<u8>,
    }
    let mut acc = CompileAcc {
        subgraphs_emitted: 0,
        total_npu_weight_bytes: 0,
        components: Vec::new(),
        quant_layers: Vec::new(),
        observed_bits: BTreeSet::new(),
    };
    let mut host_tensors_emitted = 0usize;

    // 1. Q8 host embed_tokens.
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

    let unsupported_smoothquant = || {
        EmitError::Other("MiniCPM5 does not support --weights smoothquant or --smooth-alpha".into())
    };
    let method_tag = match opts.weight_method {
        WeightQuantMethod::MinMax => QuantMethodTag::MinMax,
        WeightQuantMethod::MseClip => QuantMethodTag::Mse,
        WeightQuantMethod::Gptq { .. } => QuantMethodTag::Gptq,
        WeightQuantMethod::SmoothQuant { .. } => return Err(unsupported_smoothquant()),
    };

    let quantize_w = |w_f32: &[f32],
                      oc: usize,
                      ic: usize,
                      bits: u8,
                      calib_key: &str|
     -> Result<QuantizedWeight> {
        Ok(match opts.weight_method {
            WeightQuantMethod::MinMax => quantize_per_channel_minmax(w_f32, oc, ic, bits),
            WeightQuantMethod::MseClip => quantize_per_channel_mse(w_f32, oc, ic, bits),
            WeightQuantMethod::Gptq {
                damp_percent,
                actorder,
                block_size,
            } => {
                let xs = calib.and_then(|c| c.calib_inputs.get(calib_key))
                    .filter(|xs| !xs.is_empty())
                    .ok_or_else(|| EmitError::Other(format!(
                        "MiniCPM5 GPTQ requires calibration activations for '{calib_key}'. Supply calibration tokens that exercise this projection"
                    )))?;
                if xs.iter().any(|row| row.len() != ic) {
                    return Err(EmitError::Other(format!(
                        "MiniCPM5 GPTQ for '{calib_key}': expected calibration rows with {ic} channels"
                    )));
                }
                if xs.iter().flatten().any(|x| !x.is_finite()) {
                    return Err(EmitError::Other(format!(
                        "MiniCPM5 GPTQ for '{calib_key}': expected finite calibration activations"
                    )));
                }
                quantize_gptq_from_activations_with_options(
                    w_f32,
                    oc,
                    ic,
                    xs,
                    bits,
                    damp_percent,
                    actorder,
                    block_size,
                    opts.w4_gptq_options(ic, xs.len()),
                    None,
                )
            }
            WeightQuantMethod::SmoothQuant { .. } => return Err(unsupported_smoothquant()),
        })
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
        let per_ch_out = explicit_out_scales.or_else(|| {
            calib
                .and_then(|c| c.out_scales.get(scales_key))
                .filter(|v| v.len() == oc)
                .map(Vec::as_slice)
        });
        let fallback_override = calib
            .and_then(|c| c.out_scales.get(scales_key))
            .and_then(|v| v.first().copied());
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

        let qw = quantize_w(
            &w_f32,
            oc,
            ic,
            bits,
            shared_inputs_key.unwrap_or(scales_key),
        )?;
        drop(w_f32);

        let proj_knobs = opts
            .knobs
            .with_act_bits(in_act_bits, out_act_bits)
            .with_o16_headroom_log2(opts.o16_out_headroom.log2());
        let n_shards = static_shards.get(&(layer, role)).ok_or_else(|| {
            EmitError::Other(format!(
                "{proj_name}: missing projection from MiniCPM5 compile plan"
            ))
        })?;
        let shard_ranges = partition_oc_shards(oc, *n_shards);
        let is_sharded = shard_ranges.len() > 1;
        for (si, &(oc_start, oc_len)) in shard_ranges.iter().enumerate() {
            let shard_name = if is_sharded {
                format!("{proj_name}_s{si}")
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

    // Compile all layers (0..n_layers).
    for l in 0..n_layers {
        let in_ln =
            src.read_tensor_shaped(&format!("model.layers.{l}.input_layernorm.weight"), &[h])?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_input_layernorm"),
                HostTensorDtype::Fp32,
                vec![h as u64],
                &f32_slice_to_le_bytes(&in_ln),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        host_tensors_emitted += 1;

        if opts.fuse_qkv_mlp {
            let qw = src.read_tensor_shaped(
                &format!("model.layers.{l}.self_attn.q_proj.weight"),
                &[q_proj_dim, h],
            )?;
            let kw = src.read_tensor_shaped(
                &format!("model.layers.{l}.self_attn.k_proj.weight"),
                &[kv_dim, h],
            )?;
            let vw = src.read_tensor_shaped(
                &format!("model.layers.{l}.self_attn.v_proj.weight"),
                &[kv_dim, h],
            )?;
            let mut w_qkv = Vec::with_capacity((q_proj_dim + 2 * kv_dim) * h);
            w_qkv.extend_from_slice(&qw);
            w_qkv.extend_from_slice(&kw);
            w_qkv.extend_from_slice(&vw);
            let fused_out: Option<Vec<f32>> = calib.and_then(|c| {
                let qo = c.out_scales.get(&format!("layer_{l:02}_q_proj"))?;
                let ko = c.out_scales.get(&format!("layer_{l:02}_k_proj"))?;
                let vo = c.out_scales.get(&format!("layer_{l:02}_v_proj"))?;
                if qo.len() == q_proj_dim && ko.len() == kv_dim && vo.len() == kv_dim {
                    let mut all = Vec::with_capacity(q_proj_dim + 2 * kv_dim);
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
                &format!("layer_{l:02}_qkv_proj"),
                "qkv_proj",
                (&format!("layer_{l:02}_q_proj"), None),
                w_qkv,
                q_proj_dim + 2 * kv_dim,
                h,
                opts.effective_bits_for(Some(l), "qkv_proj"),
                fused_out.as_deref(),
                Some(l),
            )?;
        } else {
            for (proj, dim) in [
                ("q_proj", q_proj_dim),
                ("k_proj", kv_dim),
                ("v_proj", kv_dim),
            ] {
                let w = src.read_tensor_shaped(
                    &format!("model.layers.{l}.self_attn.{proj}.weight"),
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
        if let Some((ag_w, bias)) = src.read_attention_gate(l)? {
            compile_static_proj(
                &mut builder,
                &mut acc,
                &format!("layer_{l:02}_att_gate"),
                "attn_gate_proj",
                (
                    &format!("layer_{l:02}_att_gate"),
                    Some(&format!("layer_{l:02}_q_proj")),
                ),
                ag_w,
                q_dim,
                h,
                opts.effective_bits_for(Some(l), "attn_gate_proj"),
                None,
                Some(l),
            )?;
            if let Some(ag_b) = bias {
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_att_gate_bias"),
                        HostTensorDtype::Fp32,
                        vec![ag_b.len() as u64],
                        &f32_slice_to_le_bytes(&ag_b),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                host_tensors_emitted += 1;
            }
        }
        for (src_k, dst_k) in [
            (
                format!("model.layers.{l}.self_attn.q_norm.weight"),
                format!("layer_{l:02}_q_norm"),
            ),
            (
                format!("model.layers.{l}.self_attn.k_norm.weight"),
                format!("layer_{l:02}_k_norm"),
            ),
        ] {
            if let Some(norm_w) = src.read_optional_tensor_shaped(&src_k, &[cfg.head_dim])? {
                builder
                    .add_host_tensor(
                        dst_k,
                        HostTensorDtype::Fp32,
                        vec![norm_w.len() as u64],
                        &f32_slice_to_le_bytes(&norm_w),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                host_tensors_emitted += 1;
            }
        }
        let ow = src.read_tensor_shaped(
            &format!("model.layers.{l}.self_attn.o_proj.weight"),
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

        let post_ln = src.read_tensor_shaped(
            &format!("model.layers.{l}.post_attention_layernorm.weight"),
            &[h],
        )?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_post_attention_layernorm"),
                HostTensorDtype::Fp32,
                vec![h as u64],
                &f32_slice_to_le_bytes(&post_ln),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        host_tensors_emitted += 1;

        if cfg.is_dense_layer(l) {
            let gw = src.read_tensor_shaped(
                &format!("model.layers.{l}.mlp.gate_proj.weight"),
                &[inter, h],
            )?;
            let uw = src
                .read_tensor_shaped(&format!("model.layers.{l}.mlp.up_proj.weight"), &[inter, h])?;
            if opts.fuse_qkv_mlp {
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
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_gate_up_proj"),
                    "gate_up_proj",
                    (&format!("layer_{l:02}_gate_proj"), None),
                    w_gu,
                    2 * inter,
                    h,
                    opts.effective_bits_for(Some(l), "gate_up_proj"),
                    fused_out.as_deref(),
                    Some(l),
                )?;
            } else {
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_gate_proj"),
                    "gate_proj",
                    (&format!("layer_{l:02}_gate_proj"), None),
                    gw,
                    inter,
                    h,
                    opts.effective_bits_for(Some(l), "gate_proj"),
                    None,
                    Some(l),
                )?;
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_up_proj"),
                    "up_proj",
                    (
                        &format!("layer_{l:02}_up_proj"),
                        Some(&format!("layer_{l:02}_gate_proj")),
                    ),
                    uw,
                    inter,
                    h,
                    opts.effective_bits_for(Some(l), "up_proj"),
                    None,
                    Some(l),
                )?;
            }
            let dw = src.read_tensor_shaped(
                &format!("model.layers.{l}.mlp.down_proj.weight"),
                &[h, inter],
            )?;
            compile_static_proj(
                &mut builder,
                &mut acc,
                &format!("layer_{l:02}_down_proj"),
                "down_proj",
                (&format!("layer_{l:02}_down_proj"), None),
                dw,
                h,
                inter,
                opts.effective_bits_for(Some(l), "down_proj"),
                None,
                Some(l),
            )?;
        } else {
            // MoE layer: host router, shared expert and routed expert slabs.
            let (router_w, router_bias) = src.read_router_weights(l)?;
            builder
                .add_host_tensor(
                    format!("layer_{l:02}_moe_router_w"),
                    HostTensorDtype::Fp32,
                    vec![cfg.n_routed_experts as u64, h as u64],
                    &f32_slice_to_le_bytes(&router_w),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            host_tensors_emitted += 1;
            if let Some(ref bias) = router_bias {
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_moe_router_bias"),
                        HostTensorDtype::Fp32,
                        vec![cfg.n_routed_experts as u64],
                        &f32_slice_to_le_bytes(bias),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                host_tensors_emitted += 1;
            }
            let scoring = "sigmoid_with_bias_top_k".to_string();

            let (sgw, suw, sdw) = src.read_shared_expert_weights(l)?;
            let mut s_gu = Vec::with_capacity(2 * si * h);
            s_gu.extend_from_slice(&sgw);
            s_gu.extend_from_slice(&suw);
            let fused_out: Option<Vec<f32>> = calib.and_then(|c| {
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
                &format!("layer_{l:02}_shared_gate_up_proj"),
                "shared_gate_up_proj",
                (&format!("layer_{l:02}_shared_gate_proj"), None),
                s_gu,
                2 * si,
                h,
                opts.effective_bits_for(Some(l), "shared_gate_up_proj"),
                fused_out.as_deref(),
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

            // Compile one template and its banked slabs for each routed projection.
            let up_bits = opts.effective_bits_for(Some(l), "moe_gate_up_proj");
            let dn_bits = opts.effective_bits_for(Some(l), "moe_down_proj");
            acc.observed_bits.insert(up_bits);
            acc.observed_bits.insert(dn_bits);

            let (up_in_b, up_out_b) = opts.effective_act_bits_for("moe_gate_up_proj");
            let (dn_in_b, dn_out_b) = opts.effective_act_bits_for("moe_down_proj");
            if up_in_b == 16 || up_out_b == 16 || dn_in_b == 16 || dn_out_b == 16 {
                builder.require_a16_activations();
            }
            if up_bits == 6 || dn_bits == 6 {
                builder.require_w6_planes();
            }

            let up_knobs = opts
                .knobs
                .with_act_bits(up_in_b, up_out_b)
                .with_o16_headroom_log2(opts.o16_out_headroom.log2());
            let dn_knobs = opts
                .knobs
                .with_act_bits(dn_in_b, dn_out_b)
                .with_o16_headroom_log2(opts.o16_out_headroom.log2());

            let up_stem = format!("layer_{l:02}_moe_gate_up_g0");
            let down_stem = format!("layer_{l:02}_moe_down_g0");
            let up_name = format!("{up_stem}_tmpl");
            let down_name = format!("{down_stem}_tmpl");
            let mut up_slabs = ExpertSlabs::default();
            let mut down_slabs = ExpertSlabs::default();

            let compile_expert = |name: &str,
                                  key: &str,
                                  mut weights: Vec<f32>,
                                  [k, n]: [usize; 2],
                                  bits,
                                  knobs: n40c_target::Npu40GemmIsaKnobs,
                                  reuse: bool,
                                  warn: &mut dyn FnMut(String)|
             -> Result<(ExpertPayload, Vec<f32>, bool)> {
                let timer = Stage::Quantize.start();
                if opts.hadamard_max_block > 1 {
                    weights.par_chunks_mut(k).for_each(|row| {
                        fwht_blocks_inplace(row, opts.hadamard_max_block);
                    });
                }
                let unrouted = matches!(opts.weight_method, WeightQuantMethod::Gptq { .. })
                    && calib
                        .and_then(|c| c.calib_inputs.get(key))
                        .is_some_and(Vec::is_empty);
                let quantized = if unrouted {
                    warn(format!(
                        "warning: {key}: the router selected no calibration tokens. Using MSE weights for this projection"
                    ));
                    quantize_per_channel_mse(&weights, n, k, bits)
                } else {
                    quantize_w(&weights, n, k, bits, key)?
                };
                let row_rms = matrix_row_rms(&weights, n, k);
                timer.finish(weights.len() * size_of::<f32>());
                drop(weights);
                let in_scale = projection_input_scale(bits, knobs.in_act_bits);
                let raw_scales = calib
                    .and_then(|c| c.out_scales.get(key))
                    .filter(|v| v.len() == n);
                let out_scales = match raw_scales {
                    Some(scales) if knobs.out_act_bits == 16 => scales
                        .iter()
                        .map(|&s| o16_out_step(s, opts.o16_out_headroom))
                        .collect(),
                    Some(scales) => scales.clone(),
                    None if knobs.out_act_bits == 16 => {
                        vec![o16_fallback_step(row_rms, opts.o16_out_headroom); n]
                    }
                    None => vec![(row_rms * 3.0 / 127.0).max(1e-6); n],
                };
                let spec = Npu40GemmSpec {
                    name,
                    m: 1,
                    k,
                    n,
                    bits,
                    w_q: &quantized.qdata,
                    w_scales: &quantized.scales,
                    bias: None,
                    in_scale,
                    out_scale: out_scales[0],
                    out_scales: Some(&out_scales),
                    n40_version: opts.n40_version,
                    core_mode,
                    knobs,
                };
                Ok((ExpertPayload::compile(&spec, reuse)?, out_scales, unrouted))
            };

            let weight_bytes = ((2 * mi * h) as u64 * u64::from(up_bits)) / 8
                + ((h * mi) as u64 * u64::from(dn_bits)) / 8;
            let compile_up = |e, gate: Vec<f32>, up: Vec<f32>, warn: &mut dyn FnMut(String)| {
                let mut gate_up = gate;
                gate_up.extend(up);
                compile_expert(
                    &up_name,
                    &format!("layer_{l:02}_moe_e{e:03}_gate_up"),
                    gate_up,
                    [h, 2 * mi],
                    up_bits,
                    up_knobs,
                    opts.projection_jobs.is_some() && e != 0,
                    warn,
                )
            };
            let compile_down = |e, down, warn: &mut dyn FnMut(String)| {
                compile_expert(
                    &down_name,
                    &format!("layer_{l:02}_moe_e{e:03}_down"),
                    down,
                    [mi, h],
                    dn_bits,
                    dn_knobs,
                    opts.projection_jobs.is_some() && e != 0,
                    warn,
                )
            };
            let mut up_unrouted = 0;
            let mut down_unrouted = 0;
            let jobs = opts.projection_jobs.map_or(1, std::num::NonZeroUsize::get);
            if jobs == 1 {
                for e in 0..cfg.n_routed_experts {
                    let (gate, up, down) = src.read_expert_weights(l, e)?;
                    let mut warn = |message| eprintln!("{message}");
                    up_unrouted +=
                        up_slabs.append_payload(&up_name, compile_up(e, gate, up, &mut warn))?;
                    down_unrouted +=
                        down_slabs.append_payload(&down_name, compile_down(e, down, &mut warn))?;
                    acc.total_npu_weight_bytes += weight_bytes;
                }
            } else {
                let experts_per_batch = jobs / 2;
                for first in (0..cfg.n_routed_experts).step_by(experts_per_batch) {
                    let end = first + experts_per_batch.min(cfg.n_routed_experts - first);
                    let weights: Vec<_> = (first..end)
                        .map(|e| src.read_expert_weights(l, e))
                        .collect();
                    let results: Vec<_> = weights
                        .into_par_iter()
                        .enumerate()
                        .map(|(slot, weights)| {
                            let e = first + slot;
                            let (gate, up, down) = weights?;
                            let mut up_messages = Vec::new();
                            let mut down_messages = Vec::new();
                            let (up, down) = rayon::join(
                                || compile_up(e, gate, up, &mut |m| up_messages.push(m)),
                                || compile_down(e, down, &mut |m| down_messages.push(m)),
                            );
                            Ok::<_, EmitError>((up, up_messages, down, down_messages))
                        })
                        .collect();
                    for result in results {
                        let (up, up_messages, down, down_messages) = result?;
                        for message in up_messages {
                            eprintln!("{message}");
                        }
                        up_unrouted += up_slabs.append_payload(&up_name, up)?;
                        for message in down_messages {
                            eprintln!("{message}");
                        }
                        down_unrouted += down_slabs.append_payload(&down_name, down)?;
                        acc.total_npu_weight_bytes += weight_bytes;
                    }
                }
            }

            let (up_bank, up_tensors) =
                up_slabs.write(&mut builder, &up_stem, h, 2 * mi, up_bits)?;
            let (down_bank, down_tensors) =
                down_slabs.write(&mut builder, &down_stem, mi, h, dn_bits)?;
            acc.subgraphs_emitted += 2;
            host_tensors_emitted += up_tensors + down_tensors;

            let moe_meta = MoeLayerMeta {
                version: 1,
                num_experts: cfg.n_routed_experts,
                top_k: cfg.num_experts_per_tok,
                moe_intermediate_size: mi,
                shared_intermediate_size: si,
                routed_scaling_factor: cfg.routed_scaling_factor,
                norm_topk_prob: cfg.norm_topk_prob,
                scoring,
                activation: serde_json::json!({ "kind": "swiglu" }),
                up_bank,
                down_bank,
            };
            let meta_bytes = serde_json::to_vec_pretty(&moe_meta)
                .map_err(|e| EmitError::Other(format!("serializing MoE meta: {e}")))?;
            builder
                .add_config(format!("layer_{l:02}_moe_meta.json"), &meta_bytes)
                .map_err(|e| EmitError::Other(e.to_string()))?;

            let routed_method = |unrouted| match unrouted {
                0 => method_tag,
                n if n == cfg.n_routed_experts => QuantMethodTag::Mse,
                _ => QuantMethodTag::Mixed,
            };
            acc.quant_layers.push(LayerQuantMeta {
                name: format!("layer_{l:02}_moe_gate_up_proj"),
                weight_bits: up_bits,
                act_bits: up_in_b,
                group_size: 0,
                method: routed_method(up_unrouted),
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
                method: routed_method(down_unrouted),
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
    }

    // Final norm + lm_head.
    let final_norm = src.read_tensor_shaped("model.norm.weight", &[h])?;
    builder
        .add_host_tensor(
            "final_norm",
            HostTensorDtype::Fp32,
            vec![h as u64],
            &f32_slice_to_le_bytes(&final_norm),
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    host_tensors_emitted += 1;

    let lm_w = if cfg.tie_word_embeddings {
        src.read_tensor_shaped("model.embed_tokens.weight", &[cfg.vocab_size, h])?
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

    let mut arch = XyloArch::new(ArchFamily::MiniCpm5MoE);
    arch.model_name = Some(cfg.model_name.clone());
    arch.hidden_size = Some(h as u32);
    arch.intermediate_size = Some(inter as u32);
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
        host_tensors_emitted,
        total_npu_weight_bytes: acc.total_npu_weight_bytes,
        n40pack_bytes: pack_bytes.len(),
        bits: opts.bits,
        lm_head_bits: opts.lm_head_bits,
    };
    Ok((pack_bytes, summary))
}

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

/// Load one expert into the evaluator by replacing its template's weight banks and parameter page.
fn build_expert_sim_linear(
    tmpl: &N40File,
    mut weg_by_bank: [Option<&[u8]>; MAX_DDR_BANKS],
    prm_slice: &[u8],
    out_scales: &[f32],
    max_w_l2: f32,
) -> Result<CachedNpu40Linear> {
    let mut patched = tmpl.clone();
    let bundle = &mut patched.bundles[0];
    let mut params = Some(prm_slice);
    for blob in &mut bundle.blobs {
        let slice = match blob.kind {
            BlobKind::Weights => {
                let bank = expert_weight_bank(blob)?;
                weg_by_bank[bank].take().ok_or_else(|| {
                    EmitError::Other(format!("missing expert weights for template bank {bank}"))
                })?
            }
            BlobKind::Params => params.take().ok_or_else(|| {
                EmitError::Other("multiple parameter blobs in expert template".into())
            })?,
            _ => continue,
        };
        check_shape("expert slab slot", &[slice.len()], &[blob.data.len()])?;
        blob.data.copy_from_slice(slice);
    }
    if params.is_some() || weg_by_bank.iter().any(Option::is_some) {
        return Err(EmitError::Other(
            "expert slabs do not match the template blobs".into(),
        ));
    }
    bundle.outputs[0].scales = out_scales.to_vec();
    let mut linear = CachedNpu40Linear::from_n40(&patched).map_err(EmitError::Other)?;
    if linear.in_act_bits == 16 && max_w_l2 == 0.0 {
        return Err(EmitError::Other(
            "A16 expert max_w_l2 must be positive".into(),
        ));
    }
    linear.max_w_l2 = max_w_l2;
    Ok(linear)
}

fn load_expert_bank(
    reader: &N40PackReader<'_>,
    bank: &MoeBankMeta,
    [k, n]: [usize; 2],
    count: usize,
) -> Result<Vec<CachedNpu40Linear>> {
    check_shape("expert bank", &[bank.k, bank.n], &[k, n])?;
    let mut experts: Vec<Option<CachedNpu40Linear>> = (0..count).map(|_| None).collect();
    let slab = |name: &str, len| {
        let entry = pack_host_tensor(reader, name, &[len])?;
        if entry.dtype != Some(HostTensorDtype::RawBytes) {
            return Err(EmitError::Other(format!(
                "{name}: expected a raw byte slab"
            )));
        }
        let raw = read_pack_entry(reader, name, EntryKind::HostTensor)?;
        check_shape(name, &[raw.len()], &[len])?;
        Ok(raw)
    };
    for g in &bank.groups {
        let slots = g.expert_ids.len();
        let (tmpl, oc, bits) = read_projection(reader, &g.template_n40, k)?;
        if slots == 0
            || oc != n
            || bits != g.bits
            || (g.out_scales_per_expert != 1 && g.out_scales_per_expert != n)
        {
            return Err(EmitError::Other(format!(
                "{}: invalid expert group",
                g.template_n40
            )));
        }
        let mut weights: [Option<Vec<u8>>; MAX_DDR_BANKS] = [const { None }; MAX_DDR_BANKS];
        for ((buf, name), stride) in weights
            .iter_mut()
            .zip(&g.weg_entries)
            .zip(g.weg_per_expert_bytes)
        {
            match (name, stride) {
                (Some(name), 1..) => *buf = Some(slab(name, stride * slots)?),
                (None, 0) => {}
                _ => {
                    return Err(EmitError::Other(format!(
                        "{}: invalid expert weight slab",
                        g.template_n40
                    )));
                }
            }
        }
        let params = slab(&g.prm_entry, slots * g.prm_per_expert_bytes)?;
        let scales = pack_floats(
            reader,
            &g.out_scales_entry,
            &[slots * g.out_scales_per_expert],
        )?;
        let norms = pack_floats(reader, &g.max_w_l2_entry, &[slots])?;
        if scales
            .iter()
            .chain(&norms)
            .any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(EmitError::Other(format!(
                "{}: expert scales and norms must be finite and nonnegative",
                g.template_n40
            )));
        }
        for (slot, &eid) in g.expert_ids.iter().enumerate() {
            let entry = experts
                .get_mut(eid)
                .filter(|e| e.is_none())
                .ok_or_else(|| {
                    EmitError::Other(format!(
                        "{}: invalid or duplicate expert {eid}",
                        g.template_n40
                    ))
                })?;
            let slices = std::array::from_fn(|b| {
                let per = g.weg_per_expert_bytes[b];
                weights[b]
                    .as_ref()
                    .map(|buf| &buf[slot * per..(slot + 1) * per])
            });
            let prm = g.prm_per_expert_bytes;
            let out = g.out_scales_per_expert;
            *entry = Some(build_expert_sim_linear(
                &tmpl,
                slices,
                &params[slot * prm..(slot + 1) * prm],
                &scales[slot * out..(slot + 1) * out],
                norms[slot],
            )?);
        }
    }
    experts
        .into_iter()
        .enumerate()
        .map(|(eid, e)| e.ok_or_else(|| EmitError::Other(format!("missing expert {eid}"))))
        .collect()
}

/// Evaluate a compiled `MiniCPM5MoE` `.n40pack` against its exact FP32 reference across one or
/// more causal token chunks.
pub fn eval_minicpm5_moe_n40pack_chunks<S: MiniCpm5MoEWeightSource>(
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
    if arch.family != ArchFamily::MiniCpm5MoE || n_layers == 0 || n_layers > cfg.num_hidden_layers {
        return Err(EmitError::Other(
            "pack model or layer count does not match the MiniCPM5 checkpoint".into(),
        ));
    }
    let config_bytes = read_pack_entry(&reader, "config.json", EntryKind::Config)?;
    let config_json = std::str::from_utf8(&config_bytes)
        .map_err(|e| EmitError::Other(format!("pack config.json: {e}")))?;
    let packed_cfg = MiniCpm5MoEConfig::from_hf_config_str(config_json, &cfg.model_name)?;
    let dimensions = |c: &MiniCpm5MoEConfig| {
        [
            c.hidden_size,
            c.intermediate_size,
            c.moe_intermediate_size,
            c.first_k_dense_replace,
            c.n_routed_experts,
            c.num_experts_per_tok,
            c.n_shared_experts,
            c.num_attention_heads,
            c.num_key_value_heads,
            c.head_dim,
            c.vocab_size,
        ]
    };
    if dimensions(&packed_cfg) != dimensions(cfg)
        || packed_cfg.num_hidden_layers < n_layers
        || packed_cfg.rope_theta != cfg.rope_theta
        || packed_cfg.rms_norm_eps != cfg.rms_norm_eps
        || packed_cfg.use_gated_attention != cfg.use_gated_attention
        || packed_cfg.routed_scaling_factor != cfg.routed_scaling_factor
        || packed_cfg.norm_topk_prob != cfg.norm_topk_prob
    {
        return Err(EmitError::Other(
            "pack config.json does not match the MiniCPM5 checkpoint".into(),
        ));
    }
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let mi = cfg.moe_intermediate_size;
    let si = cfg.shared_intermediate_size();
    let q_proj_dim = cfg.q_proj_out_dim();
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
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
    let (fp32_logits_all, _) = forward_fp32(src, chunks, Some(n_layers), false, 0, true)?;

    let embed_shape = [cfg.vocab_size, h];
    let emb_meta = pack_host_tensor(&reader, "embed_tokens", &embed_shape)?;
    let token_ids = || chunks.iter().flat_map(|c| c.iter().copied());
    let mut h_sim = if emb_meta.dtype == Some(HostTensorDtype::Q8) {
        let emb_raw = read_pack_entry(&reader, "embed_tokens", EntryKind::HostTensor)?;
        check_shape("embed_tokens", &[emb_raw.len()], &[cfg.vocab_size * h])?;
        let scales = pack_floats(&reader, "embed_tokens_scales", &[cfg.vocab_size])?;
        // The reference pass already checked the token IDs.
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
        let opt = |role: &str, len| {
            let name = format!("layer_{l:02}_{role}");
            has_entry(&name)
                .then(|| pack_floats(&reader, &name, &[len]))
                .transpose()
        };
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
        let (qs, ks, vs) = if has("qkv_proj") {
            let qkvs = run("qkv_proj", h, q_proj_dim + 2 * kv_dim, &xns)?;
            let mut qs = Vec::with_capacity(total_tok);
            let mut ks = Vec::with_capacity(total_tok);
            let mut vs = Vec::with_capacity(total_tok);
            for row in qkvs {
                qs.push(row[..q_proj_dim].to_vec());
                ks.push(row[q_proj_dim..q_proj_dim + kv_dim].to_vec());
                vs.push(row[q_proj_dim + kv_dim..q_proj_dim + 2 * kv_dim].to_vec());
            }
            (qs, ks, vs)
        } else {
            (
                run("q_proj", h, q_proj_dim, &xns)?,
                run("k_proj", h, kv_dim, &xns)?,
                run("v_proj", h, kv_dim, &xns)?,
            )
        };
        let att_gate_bias = opt("att_gate_bias", q_dim)?;
        let att_gates = if cfg.use_gated_attention && !cfg.q_proj_has_gate {
            let mut ags = run("att_gate", h, q_dim, &xns)?;
            for row in &mut ags {
                add_bias_inplace(row, att_gate_bias.as_deref());
            }
            Some(ags)
        } else {
            if has("att_gate") || att_gate_bias.is_some() {
                return Err(EmitError::Other(format!(
                    "layer {l}: unexpected separate attention gate entry"
                )));
            }
            None
        };
        let q_norm = opt("q_norm", cfg.head_dim)?;
        let k_norm = opt("k_norm", cfg.head_dim)?;
        let mut attns = attention_chunks(
            cfg,
            &chunk_lens,
            [&qs, &ks, &vs],
            [q_norm.as_deref(), k_norm.as_deref()],
            att_gates.as_deref(),
        );
        if hadamard_blk > 1 {
            for row in &mut attns {
                fwht_blocks_inplace(row, hadamard_blk);
            }
        }
        let os = run("o_proj", q_dim, h, &attns)?;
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

        if cfg.is_dense_layer(l) {
            let (gs, us) = if has("gate_up_proj") {
                let gus = run("gate_up_proj", h, 2 * inter, &xn2_rot)?;
                let mut gs = Vec::with_capacity(total_tok);
                let mut us = Vec::with_capacity(total_tok);
                for gu in gus {
                    let half = gu.len() / 2;
                    gs.push(gu[..half].to_vec());
                    us.push(gu[half..].to_vec());
                }
                (gs, us)
            } else {
                (
                    run("gate_proj", h, inter, &xn2_rot)?,
                    run("up_proj", h, inter, &xn2_rot)?,
                )
            };
            let mut sws: Vec<Vec<f32>> = gs
                .iter()
                .zip(us.iter())
                .map(|(g, u)| swiglu_div_f32(g, u))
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
            let name = format!("layer_{l:02}_moe_meta.json");
            let meta_raw = read_pack_entry(&reader, &name, EntryKind::Config)?;
            let meta: MoeLayerMeta = serde_json::from_slice(&meta_raw)
                .map_err(|e| EmitError::Other(format!("parsing {name}: {e}")))?;
            check_shape(
                &name,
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
                    "{name}: unsupported version, scoring or activation, or routing does not match the checkpoint"
                )));
            }
            let router_w = pack_floats(
                &reader,
                &format!("layer_{l:02}_moe_router_w"),
                &[meta.num_experts, h],
            )?;
            let router_bias = opt("moe_router_bias", meta.num_experts)?;
            let mut ffn_outs = vec![vec![0.0f32; h]; total_tok];

            let sgu = run("shared_gate_up_proj", h, 2 * si, &xn2_rot)?;
            let mut ssw: Vec<Vec<f32>> = sgu
                .iter()
                .map(|row| {
                    let half = row.len() / 2;
                    swiglu_div_f32(&row[..half], &row[half..])
                })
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

            let up_experts =
                load_expert_bank(&reader, &meta.up_bank, [h, 2 * mi], meta.num_experts)?;
            let dn_experts = load_expert_bank(&reader, &meta.down_bank, [mi, h], meta.num_experts)?;

            for t in 0..total_tok {
                let routed = route_token_f32(
                    &xn2_raw[t],
                    &router_w,
                    router_bias.as_deref(),
                    meta.num_experts,
                    meta.top_k,
                    (meta.routed_scaling_factor, meta.norm_topk_prob),
                );
                for (eid, wt) in routed {
                    let gu = up_experts[eid]
                        .run_batch_dynamic(std::slice::from_ref(&xn2_rot[t]))
                        .remove(0);
                    let mut sw = swiglu_div_f32(&gu[..mi], &gu[mi..2 * mi]);
                    if hadamard_blk > 1 {
                        fwht_blocks_inplace(&mut sw, hadamard_blk);
                    }
                    let d = dn_experts[eid]
                        .run_batch_dynamic(std::slice::from_ref(&sw))
                        .remove(0);
                    for (a, &b) in ffn_outs[t].iter_mut().zip(d.iter()) {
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
    use n40c_ext::{CompressionKind, EntryKind};
    use n40c_target::Npu40GemmIsaKnobs;
    use serde_json::json;

    #[test]
    fn parses_real_minicpm5_15b_a2_5b_config_fields() {
        let raw = r#"{
            "_name_or_path": "openbmb/MiniCPM5-15B-A2.5B",
            "architectures": ["MiniCPM5MoEForCausalLM"],
            "bos_token_id": 0,
            "eos_token_id": [1, 130073],
            "hidden_size": 2048,
            "intermediate_size": 8192,
            "max_position_embeddings": 524288,
            "model_type": "minicpm5_moe",
            "num_attention_heads": 32,
            "num_hidden_layers": 28,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6,
            "rope_theta": 5000000,
            "tie_word_embeddings": false,
            "vocab_size": 130560,
            "head_dim": 128,
            "moe_intermediate_size": 512,
            "n_routed_experts": 160,
            "n_shared_experts": 1,
            "num_experts_per_tok": 16,
            "first_k_dense_replace": 1,
            "routed_scaling_factor": 3.66,
            "use_gated_attention": true
        }"#;
        let cfg = MiniCpm5MoEConfig::from_hf_config_str(raw, "fallback").unwrap();
        assert_eq!(cfg.model_name, "openbmb/MiniCPM5-15B-A2.5B");
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.intermediate_size, 8192);
        assert_eq!(cfg.moe_intermediate_size, 512);
        assert_eq!(cfg.num_hidden_layers, 28);
        assert_eq!(cfg.n_routed_experts, 160);
        assert_eq!(cfg.num_experts_per_tok, 16);
        assert_eq!(cfg.n_shared_experts, 1);
        assert!(cfg.is_dense_layer(0));
        assert!(!cfg.is_dense_layer(1));
        assert!(cfg.use_gated_attention);
        assert!(cfg.q_proj_has_gate);
        assert_eq!(cfg.q_proj_out_dim(), 8192);
        assert_eq!(cfg.kv_dim(), 256);
        assert!((cfg.routed_scaling_factor - 3.66).abs() < 1e-5);
        assert_eq!(cfg.eos_token_ids, vec![1, 130073]);
    }

    #[test]
    fn config_reads_nested_rope_and_refuses_unsupported_scaling() {
        let mut config = serde_json::to_value(MiniCpm5MoEConfig::synthetic_tiny()).unwrap();
        config.as_object_mut().unwrap().remove("rope_theta");
        config["rope_parameters"] = json!({"rope_type": "default", "rope_theta": 12345.0});
        config["attn_output_gate"] = json!(false);
        config
            .as_object_mut()
            .unwrap()
            .remove("use_gated_attention");
        let cfg = MiniCpm5MoEConfig::from_hf_config_str(&config.to_string(), "mini").unwrap();
        assert_eq!(cfg.rope_theta, 12345.0);
        assert!(cfg.use_gated_attention);
        config["rope_scaling"] = json!({"factor": 2.0});
        let error = MiniCpm5MoEConfig::from_hf_config_str(&config.to_string(), "mini").unwrap_err();
        assert!(error.to_string().contains("rope_scaling"));
    }

    #[test]
    fn refuses_wrong_tensor_shape_and_unsupported_option() {
        let mut model =
            SyntheticMiniCpm5MoEModel::generate(MiniCpm5MoEConfig::synthetic_tiny(), 23);
        let name = "model.layers.0.self_attn.q_norm.weight";
        model
            .tensors
            .insert(name.into(), (vec![1, 64], vec![1.0; 64]));
        let compile = |opts: &CompileLlmOptions| {
            compile_minicpm5_moe_to_n40pack_calibrated(&model, opts, None)
        };
        let err = compile(&CompileLlmOptions::default()).unwrap_err();
        assert!(err.to_string().contains(name));
        let err = compile(&CompileLlmOptions {
            prefill_batch: 32,
            ..Default::default()
        })
        .unwrap_err();
        assert!(err.to_string().contains("--prefill-batch 0"));
    }

    #[test]
    fn a16_requires_a_projection_in_the_selected_layers() {
        let mut cfg = MiniCpm5MoEConfig::synthetic_tiny();
        let mut opts = CompileLlmOptions {
            max_layers: Some(1),
            a16_projs: BTreeSet::from(["moe_down_proj".to_string()]),
            ..Default::default()
        };
        assert!(!cfg.emits_any_a16(&opts));
        opts.max_layers = None;
        assert!(cfg.emits_any_a16(&opts));

        opts.a16_projs.clear();
        opts.o16_projs.insert("attn_gate_proj".into());
        assert!(cfg.emits_any_a16(&opts));
        cfg.q_proj_has_gate = true;
        assert!(!cfg.emits_any_a16(&opts));

        opts.o16_projs = BTreeSet::from(["qkv_proj".to_string()]);
        assert!(!cfg.emits_any_a16(&opts));
        opts.fuse_qkv_mlp = true;
        assert!(cfg.emits_any_a16(&opts));
    }

    #[test]
    fn lm_head_output_scale_uses_rotated_peak() {
        let mut cfg = MiniCpm5MoEConfig::synthetic_tiny();
        cfg.num_hidden_layers = 1;
        let mut model = SyntheticMiniCpm5MoEModel::generate(cfg, 23);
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
            calibrate_minicpm5_moe_fp32_chunks_rot(&model, &[&[0]], None, false, 4).unwrap();
        // The unrotated logit equals the single nonzero input. A four-wide orthogonal
        // Hadamard spreads that input into four entries at half of its original magnitude.
        let expected = 2.5 / 127.0;
        assert_eq!(calib.out_scales["lm_head"], [expected]);
        let opts = CompileLlmOptions {
            hadamard_max_block: 4,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..Default::default()
        };
        let (pack, _) =
            compile_minicpm5_moe_to_n40pack_calibrated(&model, &opts, Some(&calib)).unwrap();
        let reader = N40PackReader::parse(&pack).unwrap();
        let head = N40File::parse(&reader.read_entry("lm_head.n40").unwrap()).unwrap();
        let actual = head.bundles[0].outputs[0].scales[0];
        assert!((actual - 2.5 / 32_639.0).abs() < 1e-11);
    }

    #[test]
    fn unfused_gptq_uses_shared_inputs_and_gate_scales_exclude_bias() {
        let mut model =
            SyntheticMiniCpm5MoEModel::generate(MiniCpm5MoEConfig::synthetic_tiny(), 71);
        let tokens = [2, 7, 13, 29, 53, 97, 163, 251];
        let calibrate = |model: &SyntheticMiniCpm5MoEModel| {
            calibrate_minicpm5_moe_fp32_chunks_rot(model, &[&tokens], Some(1), true, 0).unwrap()
        };
        let unbiased = calibrate(&model);
        model.tensors.insert(
            "model.layers.0.self_attn.att_gate.bias".into(),
            (vec![256], vec![17.0; 256]),
        );
        let mut calib = calibrate(&model);
        assert_eq!(
            calib.out_scales["layer_00_att_gate"],
            unbiased.out_scales["layer_00_att_gate"]
        );
        let keys = [
            "layer_00_k_proj",
            "layer_00_v_proj",
            "layer_00_att_gate",
            "layer_00_up_proj",
        ];
        assert!(
            keys.iter()
                .all(|&key| !calib.calib_inputs.contains_key(key))
        );
        let mut opts = CompileLlmOptions {
            max_layers: Some(1),
            ..Default::default()
        };
        let (mse, _) =
            compile_minicpm5_moe_to_n40pack_calibrated(&model, &opts, Some(&calib)).unwrap();
        opts.weight_method = WeightQuantMethod::Gptq {
            damp_percent: 0.01,
            actorder: true,
            block_size: 256,
        };
        let (gptq, _) =
            compile_minicpm5_moe_to_n40pack_calibrated(&model, &opts, Some(&calib)).unwrap();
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
        for key in keys {
            assert_ne!(weights(&mse, key), weights(&gptq, key), "{key}");
        }
        let inputs = calib.calib_inputs.get_mut("layer_00_q_proj").unwrap();
        inputs[0].pop();
        let err =
            compile_minicpm5_moe_to_n40pack_calibrated(&model, &opts, Some(&calib)).unwrap_err();
        assert!(
            err.to_string()
                .contains("expected calibration rows with 256 channels")
        );
        calib.calib_inputs.get_mut("layer_00_q_proj").unwrap()[0].push(f32::NAN);
        let err =
            compile_minicpm5_moe_to_n40pack_calibrated(&model, &opts, Some(&calib)).unwrap_err();
        assert!(
            err.to_string()
                .contains("expected finite calibration activations")
        );

        // Large finite rows make the inverse Hessian pivot fall below the factorization threshold.
        // The pack can still be compiled using the quantizer's normal fallback.
        for row in calib.calib_inputs.get_mut("layer_00_q_proj").unwrap() {
            row.fill(0.0);
            row[0] = 1e8;
        }
        compile_minicpm5_moe_to_n40pack_calibrated(&model, &opts, Some(&calib)).unwrap();

        calib.calib_inputs.remove("layer_00_q_proj");
        let err =
            compile_minicpm5_moe_to_n40pack_calibrated(&model, &opts, Some(&calib)).unwrap_err();
        assert!(
            err.to_string()
                .contains("GPTQ requires calibration activations")
        );
    }

    #[test]
    fn gptq_distinguishes_unrouted_expert_from_missing_calibration() {
        let cfg = MiniCpm5MoEConfig {
            n_routed_experts: 2,
            num_experts_per_tok: 1,
            ..MiniCpm5MoEConfig::synthetic_tiny()
        };
        let mut model = SyntheticMiniCpm5MoEModel::generate(cfg, 23);
        model.tensors.insert(
            "model.layers.1.mlp.gate.e_score_correction_bias".into(),
            (vec![2], vec![2.0, 0.0]),
        );
        let mut calib =
            calibrate_minicpm5_moe_fp32_chunks_rot(&model, &[&[2, 7, 13, 29]], None, true, 0)
                .unwrap();
        let unrouted = "layer_01_moe_e001_gate_up";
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
                compile_minicpm5_moe_to_n40pack_calibrated(&model, &opts, Some(calib)).unwrap();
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
        for proj in ["gate_up", "down"] {
            let key = format!("layer_01_moe_e000_{proj}");
            calib.calib_inputs.get_mut(&key).unwrap().clear();
            calib.out_scales.remove(&key);
        }
        assert_eq!(methods(&calib), [QuantMethodTag::Mse; 2]);
        calib.calib_inputs.remove(unrouted);
        let err =
            compile_minicpm5_moe_to_n40pack_calibrated(&model, &opts, Some(&calib)).unwrap_err();
        assert!(err.to_string().contains(unrouted));
    }

    #[test]
    fn host_attention_and_router_match_fixed_reference() {
        let cfg = MiniCpm5MoEConfig {
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 4,
            q_proj_has_gate: true,
            rms_norm_eps: 0.25,
            rope_theta: 4.0,
            ..MiniCpm5MoEConfig::synthetic_tiny()
        };
        let log3 = 1.098_612_3_f32;
        let qs = [
            vec![
                2.0, 1.0, -0.5, 1.5, 0.0, 0.0, 0.0, 0.0, -1.0, 2.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0,
            ],
            vec![
                2.0, -1.0, 0.5, 1.5, 0.0, log3, 0.0, -log3, -1.0, -3.0, -1.0, 2.0, -log3, 0.0,
                log3, 0.0,
            ],
        ];
        let ks = [vec![1.0, 2.0, 0.5, -1.0], vec![-2.0, 1.0, 1.5, 0.5]];
        let vs = [vec![2.0, -1.0, 4.0, 1.0], vec![4.0, 3.0, -2.0, 5.0]];
        let actual = attention_chunks(
            &cfg,
            &[2],
            [&qs, &ks, &vs],
            [Some(&[1.0, 0.5, 1.5, 0.75]), Some(&[0.75, 1.25, 0.5, 1.5])],
            None,
        );
        // With one shared KV head, the two RoPE pairs at position 1 rotate by 1 and
        // 1/sqrt(theta) radians. The sigmoid gate factors are 1/2, 3/4 and 1/4.
        let expected = [
            [1.0, -0.5, 2.0, 0.5, 1.0, -0.5, 2.0, 0.5],
            [
                1.541_838_9,
                0.875_516_65,
                0.374_483_38,
                0.791_838_9,
                0.867_793_3,
                0.971_173_2,
                -0.310_139_8,
                1.971_173_3,
            ],
        ];
        assert_eq!(actual.len(), expected.len());
        for (row, reference) in actual.iter().zip(expected) {
            assert_eq!(row.len(), reference.len());
            for (a, b) in row.iter().zip(reference) {
                assert!((a - b).abs() < 1e-6, "{a} != {b}");
            }
        }
        let routed = route_token_f32(
            &[1.0],
            &[0.0, log3, -log3],
            Some(&[0.35, 0.0, 1.0]),
            3,
            2,
            (2.0, true),
        );
        assert_eq!([routed[0].0, routed[1].0], [2, 0]);
        assert!((routed[0].1 - 2.0 / 3.0).abs() < 1e-6);
        assert!((routed[1].1 - 4.0 / 3.0).abs() < 1e-6);
        let unnormalized = route_token_f32(
            &[1.0],
            &[0.0, log3, -log3],
            Some(&[0.35, 0.0, 1.0]),
            3,
            2,
            (2.0, false),
        );
        assert!((unnormalized[0].1 - 0.5).abs() < 1e-6);
        assert!((unnormalized[1].1 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn minicpm5_moe_calibrate_compile_mixed_w8_w4_and_eval_matches_fp32() {
        let cfg = MiniCpm5MoEConfig::synthetic_tiny();
        let model = SyntheticMiniCpm5MoEModel::generate(cfg.clone(), 0xC505);
        let tokens = [2usize, 7, 13, 29, 53, 97];
        let calib =
            calibrate_minicpm5_moe_fp32_chunks_rot(&model, &[&tokens], None, false, 64).unwrap();

        // Exercise mixed-precision MoE recipe: W8 body/shared/head + W4 routed experts via --bits-map.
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
            compile_minicpm5_moe_to_n40pack_calibrated(&model, &opts, Some(&calib)).unwrap();
        assert_eq!(summary.layers_compiled, 2);

        let reader = N40PackReader::parse(&pack).unwrap();
        N40PackValidator::verify_all(&reader).unwrap();
        let arch = reader.manifest.xylo_ext.xylo_arch.as_ref().unwrap();
        assert_eq!(arch.family, ArchFamily::MiniCpm5MoE);
        assert_eq!(arch.num_experts, Some(4));
        assert_eq!(arch.num_experts_per_tok, Some(2));

        // Verify dense L0 + att_gate + dynamic MoE L1 slab entries exist.
        for req in [
            "layer_00_att_gate.n40",
            "layer_00_gate_up_proj.n40",
            "layer_00_down_proj.n40",
            "layer_01_att_gate.n40",
            "layer_01_moe_meta.json",
            "layer_01_moe_router_w",
            "layer_01_shared_gate_up_proj.n40",
            "layer_01_shared_down_proj.n40",
            "layer_01_moe_gate_up_g0_tmpl.n40",
            "layer_01_moe_gate_up_g0_prm",
            "layer_01_moe_gate_up_g0_out_scales",
            "layer_01_moe_gate_up_g0_max_w_l2",
            "layer_01_moe_down_g0_tmpl.n40",
            "layer_01_moe_down_g0_prm",
            "layer_01_moe_down_g0_out_scales",
            "layer_01_moe_down_g0_max_w_l2",
        ] {
            assert!(
                reader.manifest.entries.iter().any(|e| e.name == req),
                "missing expected MiniCPM5-MoE pack entry '{req}'"
            );
        }
        let meta_raw = reader.read_entry("layer_01_moe_meta.json").unwrap();
        let meta: MoeLayerMeta = serde_json::from_slice(&meta_raw).unwrap();
        assert_eq!(meta.scoring, "sigmoid_with_bias_top_k");

        let eval = eval_minicpm5_moe_n40pack_chunks(&model, &pack, &[&tokens]).unwrap();
        assert!(
            eval.mean_logit_cosine > 0.99,
            "MiniCPM5-MoE eval cosine too low: {:.6}",
            eval.mean_logit_cosine
        );
        assert!(
            eval.mean_kl_div < 0.05,
            "MiniCPM5-MoE eval KL too high: {:.6}",
            eval.mean_kl_div
        );

        let mut missing_gate = N40PackBuilder::new(&reader.manifest.bundle_name)
            .with_xylo_ext(reader.manifest.xylo_ext.clone());
        for feature in &reader.manifest.required_features {
            missing_gate.require_feature(feature);
        }
        for entry in &reader.manifest.entries {
            if entry.name != "layer_00_att_gate.n40" {
                missing_gate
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
        let broken = missing_gate.build_bytes().unwrap();
        let err = eval_minicpm5_moe_n40pack_chunks(&model, &broken, &[&tokens]).unwrap_err();
        assert!(err.to_string().contains("layer_00_att_gate"));
    }

    #[test]
    fn fused_attention_and_w6_expert_slabs_match_runtime_layout() {
        use std::io::Write;

        let cfg = MiniCpm5MoEConfig {
            q_proj_has_gate: true,
            ..MiniCpm5MoEConfig::synthetic_tiny()
        };
        let mut model = SyntheticMiniCpm5MoEModel::generate(cfg, 0xC505);
        for l in 0..2 {
            model.tensors.insert(
                format!("model.layers.{l}.self_attn.q_norm.weight"),
                (vec![64], vec![0.75; 64]),
            );
            model.tensors.insert(
                format!("model.layers.{l}.self_attn.k_norm.weight"),
                (vec![64], vec![1.25; 64]),
            );
        }
        let bias = [2.0, 1.5, -2.0, -1.5];
        model.tensors.insert(
            "model.layers.1.mlp.gate.e_score_correction_bias".into(),
            (vec![4], bias.to_vec()),
        );
        for e in 0..2 {
            let w = &mut model
                .tensors
                .get_mut(&format!("model.layers.1.mlp.experts.{e}.down_proj.weight"))
                .unwrap()
                .1;
            w.fill(0.0);
            if e == 0 {
                w[..2].copy_from_slice(&[1.0, -1.0]);
            }
        }
        let dir = std::env::temp_dir().join(format!("n40c-minicpm5-layout-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let config = serde_json::to_vec(&model.config).unwrap();
        std::fs::write(dir.join("config.json"), &config).unwrap();
        let mut header = BTreeMap::new();
        let mut offset = 0;
        for (name, (shape, data)) in &model.tensors {
            let end = offset + 4 * data.len();
            header.insert(
                name,
                json!({"shape": shape, "dtype": "F32", "data_offsets": [offset, end]}),
            );
            offset = end;
        }
        let mut header = serde_json::to_vec(&header).unwrap();
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut file =
            std::io::BufWriter::new(std::fs::File::create(dir.join("model.safetensors")).unwrap());
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header).unwrap();
        for (_, data) in model.tensors.values() {
            file.write_all(&f32_slice_to_le_bytes(data)).unwrap();
        }
        file.flush().unwrap();
        let src = MiniCpm5MoESafetensorsDir::open(&dir).unwrap();
        assert!(src.config().q_proj_has_gate);
        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            weight_method: WeightQuantMethod::MinMax,
            core_mode: CoreMode::Global8,
            fuse_qkv_mlp: true,
            n40_version: 8,
            bits_map: parse_bits_map(
                r#"{"rules":[{"layers":"1","role":"moe_down_proj","bits":6}]}"#,
                2,
            )
            .unwrap(),
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..Default::default()
        };
        let tokens = [2, 7, 13, 29, 53, 97];
        let calib =
            calibrate_minicpm5_moe_fp32_chunks_rot(&src, &[&tokens], None, false, 0).unwrap();
        let (pack, _) =
            compile_minicpm5_moe_to_n40pack_calibrated(&src, &opts, Some(&calib)).unwrap();
        for count in [1, 4] {
            let jobs = std::num::NonZeroUsize::new(count).unwrap();
            let parallel = CompileLlmOptions {
                projection_jobs: Some(jobs),
                ..opts.clone()
            };
            let (compiled, _) = crate::with_projection_pool(jobs, || {
                compile_minicpm5_moe_to_n40pack_calibrated(&src, &parallel, Some(&calib))
            })
            .unwrap()
            .unwrap();
            assert_eq!(pack, compiled, "{count} jobs");
        }
        let eval = eval_minicpm5_moe_n40pack_chunks(&src, &pack, &[&tokens]).unwrap();
        assert_eq!(eval.tokens_checked, tokens.len());
        assert!(eval.mean_logit_cosine > 0.99, "{eval:?}");
        assert!(eval.mean_kl_div < 0.05, "{eval:?}");
        std::fs::remove_dir_all(&dir).unwrap();
        let reader = N40PackReader::parse(&pack).unwrap();
        N40PackValidator::verify_all(&reader).unwrap();
        let tensor = |name: &str, dtype, shape: &[u64]| {
            let entry = reader.manifest.find_entry(name).unwrap();
            assert_eq!(entry.kind, EntryKind::HostTensor, "{name}");
            assert_eq!(entry.dtype, Some(dtype), "{name}");
            assert_eq!(entry.shape, shape, "{name}");
            assert_eq!(entry.compression, CompressionKind::None, "{name}");
            reader.read_entry(name).unwrap()
        };
        assert_eq!(reader.read_entry("config.json").unwrap(), config);
        let qkv = N40File::parse(&reader.read_entry("layer_00_qkv_proj.n40").unwrap()).unwrap();
        assert_eq!(qkv.bundles[0].outputs[0].logical_shape, [1, 1, 768]);
        assert!(
            reader
                .manifest
                .find_entry("layer_00_att_gate.n40")
                .is_none()
        );
        assert_eq!(
            tensor("layer_00_q_norm", HostTensorDtype::Fp32, &[64]),
            f32_slice_to_le_bytes(&[0.75; 64])
        );
        assert_eq!(
            tensor("layer_00_k_norm", HostTensorDtype::Fp32, &[64]),
            f32_slice_to_le_bytes(&[1.25; 64])
        );
        assert_eq!(
            tensor("layer_01_moe_router_bias", HostTensorDtype::Fp32, &[4]),
            f32_slice_to_le_bytes(&bias)
        );
        tensor("embed_tokens", HostTensorDtype::Q8, &[256, 256]);
        tensor("embed_tokens_scales", HostTensorDtype::Fp32, &[256]);
        tensor("layer_01_moe_router_w", HostTensorDtype::Fp32, &[4, 256]);
        tensor("final_norm", HostTensorDtype::Fp32, &[256]);

        // The runtime addresses each expert as a slot in the banks used by its template.
        let bank = |role: &str, k, n, bits| {
            let stem = format!("layer_01_moe_{role}_g0");
            let template = format!("{stem}_tmpl.n40");
            let n40 = N40File::parse(&reader.read_entry(&template).unwrap()).unwrap();
            let bundle = &n40.bundles[0];
            let expert_one = (bits == 6).then(|| {
                let qw = quantize_per_channel_minmax(
                    &vec![0.0; (n * k) as usize],
                    n as usize,
                    k as usize,
                    bits,
                );
                let out_scales = calib.out_scales["layer_01_moe_e001_down"]
                    .iter()
                    .map(|&scale| o16_out_step(scale, opts.o16_out_headroom))
                    .collect::<Vec<_>>();
                compile_npu40_gemm(&Npu40GemmSpec {
                    name: &stem,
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
            let mut weight_strides = [0; 4];
            for blob in bundle.blobs.iter().filter(|b| b.kind == BlobKind::Weights) {
                let addr = blob.locs[0].npu_addr;
                let bank = ((addr - NPU40_DRAM_BASE_ADDR) >> 32) as usize;
                assert!(weights[bank].is_none());
                let name = format!("{stem}_weg_b{bank}");
                let stride = blob.data.len();
                let slab = tensor(&name, HostTensorDtype::RawBytes, &[(4 * stride) as u64]);
                assert_eq!(slab.len(), 4 * stride);
                assert_eq!(slab[..stride], blob.data);
                if let Some(expert) = &expert_one {
                    let slot = expert.bundles[0]
                        .blobs
                        .iter()
                        .find(|b| {
                            b.kind == BlobKind::Weights && expert_weight_bank(b).unwrap() == bank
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
                &[(4 * param_stride) as u64],
            );
            assert_eq!(slab.len(), 4 * param_stride);
            assert_eq!(slab[..param_stride], param_blob.data);
            let scales = format!("{stem}_out_scales");
            let scales_raw = tensor(&scales, HostTensorDtype::Fp32, &[4 * u64::from(n)]);
            assert_eq!(scales_raw.len(), 16 * n as usize);
            assert_eq!(
                scales_raw[..4 * n as usize],
                f32_slice_to_le_bytes(&bundle.outputs[0].scales)
            );
            if let Some(expert) = &expert_one {
                let slot = &expert.bundles[0];
                let params = slot
                    .blobs
                    .iter()
                    .find(|b| b.kind == BlobKind::Params)
                    .unwrap();
                assert_eq!(slab[param_stride..2 * param_stride], params.data);
                let scale_stride = 4 * n as usize;
                assert_eq!(
                    scales_raw[scale_stride..2 * scale_stride],
                    f32_slice_to_le_bytes(&slot.outputs[0].scales)
                );
            }
            let max_w_l2 = format!("{stem}_max_w_l2");
            let norms = tensor(&max_w_l2, HostTensorDtype::Fp32, &[4]);
            let norms: Vec<f32> = norms
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            assert!(norms.iter().all(|x| x.is_finite() && *x > 0.0));
            if bits == 6 {
                // Codes +29 and -29 give the largest sum of squared plane bounds: 2 × 29².
                assert_eq!(norms[0], 1682.0f32.sqrt());
                assert_eq!(norms[1], 1.0);
            }
            json!({"k": k, "n": n, "groups": [{
                "bits": bits,
                "template_n40": template,
                "expert_ids": [0, 1, 2, 3],
                "weg_entries": weights,
                "weg_per_expert_bytes": weight_strides,
                "prm_entry": params,
                "prm_per_expert_bytes": param_stride,
                "out_scales_entry": scales,
                "out_scales_per_expert": n,
                "max_w_l2_entry": max_w_l2,
            }]})
        };
        let meta: serde_json::Value =
            serde_json::from_slice(&reader.read_entry("layer_01_moe_meta.json").unwrap()).unwrap();
        assert_eq!(
            meta,
            json!({
                "version": 1,
                "num_experts": 4,
                "top_k": 2,
                "moe_intermediate_size": 256,
                "shared_intermediate_size": 256,
                "routed_scaling_factor": 3.66,
                "norm_topk_prob": true,
                "scoring": "sigmoid_with_bias_top_k",
                "activation": {"kind": "swiglu"},
                "up_bank": bank("gate_up", 256, 512, 8),
                "down_bank": bank("down", 256, 256, 6),
            })
        );
    }

    #[test]
    fn prompt_programs_fit_dense_and_expert_layers() {
        let model = SyntheticMiniCpm5MoEModel::generate(MiniCpm5MoEConfig::synthetic_tiny(), 23);
        let opts = CompileLlmOptions {
            core_mode: CoreMode::Global8,
            fuse_qkv_mlp: true,
            n40_version: 8,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            allow_uncalibrated_a16: true,
            ..Default::default()
        };
        let (pack, _) = compile_minicpm5_moe_to_n40pack_calibrated(&model, &opts, None).unwrap();
        let roles = [
            "qkv_proj",
            "attn_gate_proj",
            "o_proj",
            "gate_up_proj",
            "down_proj",
            "shared_gate_up_proj",
            "shared_down_proj",
            "moe_gate_up_proj",
            "moe_down_proj",
        ];
        crate::prompt_programs::tests::check_pack("n40c-minicpm5-rows", &pack, &roles);
    }
}
