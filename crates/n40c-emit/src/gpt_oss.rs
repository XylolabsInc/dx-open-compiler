// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! `gpt-oss` (`GptOssForCausalLM`) compiler (`n40c compile-llm`): `.n40pack` with
//! `ArchFamily::GptOss`.
//!
//! Every layer is a mixture of experts without a shared expert. Weights can come either from the
//! checkpoint directly (BF16 static weights and MXFP4 packed experts decoded to `f32` and
//! quantized into `.n40` subgraphs and banked expert slabs) or from a directory of pre-solved
//! codes (`N40C_READY_CODES=DIR`, the layout of [`crate::qwen4_moe`]).
//!
//! The checkpoint interleaves the gate and up rows of an expert. The pack holds all gate rows,
//! then all up rows; the bias and decoded expert weights are reordered here, and pre-solved codes
//! must already use that order.

use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use n40c_ext::{
    ArchComponentRef, ArchFamily, HostTensorDtype, LayerQuantMeta, N40PackBuilder, QuantMethodTag,
    QuantScheme, TensorLayout, W6PlanesMeta, XyloArch, XyloDynParams, XyloExt, XyloIoHints,
    XyloQuant,
};
use n40c_quant::{NPU40_W6_A16_CODE_MAX, NPU40_W6_PLANE_FACTOR, WeightQuantMethod};
use n40c_sim::validate_container;
use n40c_target::{Npu40GemmSpec, CoreMode, compile_npu40_gemm};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::gemma4::{compute_shard_count_for_mode_resident_checked, shards_fit_resident_budget};
use crate::llm::{
    CompileLlmOptions, CompileLlmSummary, LlamaCalibData, SafetensorEntry, check_a16_calib_entry,
    f32_slice_to_le_bytes, fwht_blocks_inplace, index_safetensors_dir, matrix_row_rms,
    o16_fallback_step, o16_out_step, partition_oc_shards,
};
use crate::qwen4_moe::{
    CompileAcc, MoeBankMeta, MoeLayerMeta, check_shape, compile_moe_expert_bank_padded,
    projection_input_scale, quantize_matrix_strict, validate_gptq_calib_rows,
    validate_hadamard_block,
};
use crate::ready_codes::{ReadyCodes, strict_from_env};
use crate::{EmitError, Result};

/// Environment variable naming a directory of pre-solved codes.
pub const READY_CODES_ENV: &str = "N40C_READY_CODES";

/// The expert activation, `(min(g, 7) * sigmoid(1.702 * min(g, 7))) * (clamp(u, -7, 7) + 1)`.
const GLU_ALPHA: f64 = 1.702;
const GLU_LIMIT: f64 = 7.0;

const MXFP4_BLOCK_VALUES: usize = 32;
const MXFP4_BLOCK_BYTES: usize = 16;

/// FP4 E2M1 magnitude-and-sign lookup table indexed by a 4-bit nibble (`0..16`).
const FP4_E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

fn err(msg: impl Into<String>) -> EmitError {
    EmitError::Other(msg.into())
}

fn checked_round_up_128(n: usize, label: &str) -> Result<usize> {
    n.checked_add(127).map(|x| x & !127).ok_or_else(|| {
        err(format!(
            "gpt-oss config: {label} overflows when rounded to 128"
        ))
    })
}

fn checked_numel(name: &str, shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| err(format!("{name}: tensor shape {shape:?} overflows usize")))
    })
}

fn dtype_byte_size(dtype: &str, name: &str) -> Result<usize> {
    match dtype {
        "U8" | "I8" | "BOOL" => Ok(1),
        "BF16" | "F16" | "I16" | "U16" => Ok(2),
        "F32" | "I32" | "U32" => Ok(4),
        "F64" | "I64" | "U64" => Ok(8),
        other => Err(err(format!("dtype '{other}' of '{name}' is not supported"))),
    }
}

fn is_supported_float_dtype(dtype: &str) -> bool {
    matches!(dtype, "BF16" | "F16" | "F32")
}

/// Decode one 32-value MXFP4 block (`16` bytes of packed FP4 E2M1 nibbles, low nibble first,
/// scaled by `2^(scale_exp - 127)`) into `out`.
pub fn decode_mxfp4_block(
    block: &[u8; MXFP4_BLOCK_BYTES],
    scale_exp: u8,
    out: &mut [f32; MXFP4_BLOCK_VALUES],
) -> Result<()> {
    if scale_exp == u8::MAX {
        return Err(err("MXFP4 block has reserved NaN exponent 255"));
    }
    let scale = if scale_exp == 0 {
        f32::from_bits(1 << 22)
    } else {
        f32::from_bits(u32::from(scale_exp) << 23)
    };
    for (j, &byte) in block.iter().enumerate() {
        let lo = FP4_E2M1_LUT[usize::from(byte & 0x0f)] * scale;
        let hi = FP4_E2M1_LUT[usize::from(byte >> 4)] * scale;
        if !lo.is_finite() || !hi.is_finite() {
            return Err(err(format!(
                "MXFP4 value overflowed f32 with scale exponent {scale_exp}"
            )));
        }
        out[2 * j] = lo;
        out[2 * j + 1] = hi;
    }
    Ok(())
}

fn decode_mxfp4_matrix(
    blocks: &[u8],
    scales: &[u8],
    oc: usize,
    ic: usize,
    padded_k: usize,
    deinterleave_gate_up: bool,
    label: &str,
) -> Result<Vec<f32>> {
    if !ic.is_multiple_of(MXFP4_BLOCK_VALUES) {
        return Err(err(format!(
            "{label}: MXFP4 input width {ic} must be a multiple of {MXFP4_BLOCK_VALUES}"
        )));
    }
    if padded_k < ic {
        return Err(err(format!(
            "{label}: padded width {padded_k} < input width {ic}"
        )));
    }
    if deinterleave_gate_up && !oc.is_multiple_of(2) {
        return Err(err(format!(
            "{label}: interleaved gate/up output rows {oc} must be even"
        )));
    }
    let blocks_per_row = ic / MXFP4_BLOCK_VALUES;
    let row_block_bytes = blocks_per_row
        .checked_mul(MXFP4_BLOCK_BYTES)
        .ok_or_else(|| err(format!("{label}: MXFP4 block stride overflow")))?;
    let expected_blocks = oc
        .checked_mul(row_block_bytes)
        .ok_or_else(|| err(format!("{label}: MXFP4 block length overflow")))?;
    let expected_scales = oc
        .checked_mul(blocks_per_row)
        .ok_or_else(|| err(format!("{label}: MXFP4 scale length overflow")))?;
    check_shape(
        &format!("{label} blocks"),
        &[blocks.len()],
        &[expected_blocks],
    )?;
    check_shape(
        &format!("{label} scales"),
        &[scales.len()],
        &[expected_scales],
    )?;
    let total_out = oc
        .checked_mul(padded_k)
        .ok_or_else(|| err(format!("{label}: output matrix size overflow")))?;
    let mut out = vec![0.0f32; total_out];
    let half = oc / 2;
    let mut decoded = [0.0f32; MXFP4_BLOCK_VALUES];
    for r in 0..oc {
        let dst_row = if deinterleave_gate_up {
            if r.is_multiple_of(2) {
                r / 2
            } else {
                half + r / 2
            }
        } else {
            r
        };
        let row_blocks = &blocks[r * row_block_bytes..(r + 1) * row_block_bytes];
        let row_scales = &scales[r * blocks_per_row..(r + 1) * blocks_per_row];
        let dst = &mut out[dst_row * padded_k..dst_row * padded_k + ic];
        for (b, (blk_bytes, &scale_exp)) in row_blocks
            .as_chunks::<MXFP4_BLOCK_BYTES>()
            .0
            .iter()
            .zip(row_scales.iter())
            .enumerate()
        {
            decode_mxfp4_block(blk_bytes, scale_exp, &mut decoded)
                .map_err(|e| err(format!("{label} row {r} block {b}: {e}")))?;
            dst[b * MXFP4_BLOCK_VALUES..(b + 1) * MXFP4_BLOCK_VALUES].copy_from_slice(&decoded);
        }
    }
    Ok(out)
}

/// Returns `true` when `config_path` describes a `GptOssForCausalLM` checkpoint.
pub fn is_gpt_oss_config_json(config_path: &Path) -> bool {
    let Ok(txt) = std::fs::read_to_string(config_path) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<Value>(&txt) else {
        return false;
    };
    n40c_ext::detect_arch_family(&v) == ArchFamily::GptOss
}

/// The fields of `config.json` the compiler needs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GptOssConfig {
    pub model_name: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rope_theta: f64,
    pub rms_norm_eps: f64,
    pub eos_token_ids: Vec<u32>,
}

impl GptOssConfig {
    pub fn from_hf_config_str(text: &str, model_name: &str) -> Result<Self> {
        let v: Value =
            serde_json::from_str(text).map_err(|e| err(format!("parsing gpt-oss config: {e}")))?;
        let obj = v
            .as_object()
            .ok_or_else(|| err("gpt-oss config: top-level value must be a JSON object"))?;
        let int = |k: &str| -> Result<usize> {
            obj.get(k)
                .and_then(Value::as_u64)
                .and_then(|x| usize::try_from(x).ok())
                .filter(|&x| x > 0)
                .ok_or_else(|| err(format!("gpt-oss config: '{k}' must be a positive integer")))
        };
        let float = |k: &str| -> Result<f64> {
            obj.get(k)
                .and_then(Value::as_f64)
                .ok_or_else(|| err(format!("gpt-oss config: '{k}' must be a number")))
        };
        for (key, want) in [
            ("model_type", Value::from("gpt_oss")),
            ("hidden_act", Value::from("silu")),
            ("attention_bias", Value::from(true)),
            ("tie_word_embeddings", Value::from(false)),
        ] {
            match obj.get(key) {
                Some(got) if *got == want => {}
                Some(got) => {
                    return Err(err(format!(
                        "gpt-oss config: {key} must be {want}, got {got}"
                    )));
                }
                None => {
                    return Err(err(format!(
                        "gpt-oss config: missing required field '{key}'"
                    )));
                }
            }
        }
        if let Some(lim) = obj.get("swiglu_limit").filter(|x| !x.is_null()) {
            let Some(x) = lim.as_f64() else {
                return Err(err(format!(
                    "gpt-oss config: swiglu_limit must be a number, got {lim}"
                )));
            };
            if x != GLU_LIMIT {
                return Err(err(format!(
                    "gpt-oss config: swiglu_limit {x} is not supported, only {GLU_LIMIT}"
                )));
            }
        }
        if let Some(qcfg) = obj.get("quantization_config").filter(|x| !x.is_null()) {
            let Some(qobj) = qcfg.as_object() else {
                return Err(err(
                    "gpt-oss config: quantization_config must be a JSON object",
                ));
            };
            if let Some(qm) = qobj.get("quant_method").filter(|x| !x.is_null())
                && qm != "mxfp4"
            {
                return Err(err(format!(
                    "gpt-oss config: quantization_config.quant_method {qm} is not supported, only \"mxfp4\""
                )));
            }
        }

        let num_experts_per_tok = int("num_experts_per_tok")?;
        if let Some(ept) = obj.get("experts_per_token").filter(|x| !x.is_null()) {
            let parsed = ept
                .as_u64()
                .and_then(|x| usize::try_from(x).ok())
                .filter(|&x| x > 0)
                .ok_or_else(|| {
                    err("gpt-oss config: 'experts_per_token' must be a positive integer")
                })?;
            if parsed != num_experts_per_tok {
                return Err(err(format!(
                    "gpt-oss config: experts_per_token ({parsed}) != num_experts_per_tok ({num_experts_per_tok})"
                )));
            }
        }

        let mut eos_token_ids = Vec::new();
        let mut push_eos = |val: &Value| -> Result<()> {
            let id = val
                .as_u64()
                .and_then(|x| u32::try_from(x).ok())
                .ok_or_else(|| err(format!("gpt-oss config: invalid eos_token_id {val}")))?;
            if !eos_token_ids.contains(&id) {
                eos_token_ids.push(id);
            }
            Ok(())
        };
        match obj.get("eos_token_id") {
            None | Some(Value::Null) => {}
            Some(Value::Array(arr)) => {
                for item in arr {
                    push_eos(item)?;
                }
            }
            Some(val) => push_eos(val)?,
        }

        let cfg = Self {
            model_name: model_name.to_string(),
            hidden_size: int("hidden_size")?,
            intermediate_size: int("intermediate_size")?,
            num_hidden_layers: int("num_hidden_layers")?,
            num_attention_heads: int("num_attention_heads")?,
            num_key_value_heads: int("num_key_value_heads")?,
            head_dim: int("head_dim")?,
            num_experts: int("num_local_experts")?,
            num_experts_per_tok,
            vocab_size: int("vocab_size")?,
            max_position_embeddings: int("max_position_embeddings")?,
            rope_theta: float("rope_theta")?,
            rms_norm_eps: float("rms_norm_eps")?,
            eos_token_ids,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_hf_config_json(path: &Path, model_name: &str) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| err(format!("reading {}: {e}", path.display())))?;
        Self::from_hf_config_str(&text, model_name)
    }

    fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("num_attention_heads", self.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads),
            ("head_dim", self.head_dim),
            ("num_local_experts", self.num_experts),
            ("num_experts_per_tok", self.num_experts_per_tok),
            ("vocab_size", self.vocab_size),
            ("max_position_embeddings", self.max_position_embeddings),
        ] {
            if value == 0 || u32::try_from(value).is_err() {
                return Err(err(format!(
                    "gpt-oss config: '{name}' ({value}) must be in 1..={}",
                    u32::MAX
                )));
            }
        }
        if self.num_experts_per_tok > self.num_experts
            || !self
                .num_attention_heads
                .is_multiple_of(self.num_key_value_heads)
            || !self.head_dim.is_multiple_of(2)
        {
            return Err(err("gpt-oss config: inconsistent expert or head counts"));
        }
        for (name, value) in [
            ("rope_theta", self.rope_theta),
            ("rms_norm_eps", self.rms_norm_eps),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(err(format!(
                    "gpt-oss config: '{name}' must be finite and positive"
                )));
            }
        }

        let q_dim = self
            .num_attention_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| err("gpt-oss config: q_dim overflows usize"))?;
        let kv_dim = self
            .num_key_value_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| err("gpt-oss config: kv_dim overflows usize"))?;
        let qkv_dim = kv_dim
            .checked_mul(2)
            .and_then(|two_kv| q_dim.checked_add(two_kv))
            .ok_or_else(|| err("gpt-oss config: qkv_dim overflows usize"))?;
        let gate_up_n = self
            .intermediate_size
            .checked_mul(2)
            .ok_or_else(|| err("gpt-oss config: 2 * intermediate_size overflows usize"))?;
        let up_k = checked_round_up_128(self.hidden_size, "hidden_size")?;
        let down_k = checked_round_up_128(self.intermediate_size, "intermediate_size")?;

        for (label, dims) in [
            ("embed_tokens", &[self.vocab_size, self.hidden_size, 2][..]),
            ("qkv_proj", &[qkv_dim, self.hidden_size][..]),
            ("o_proj", &[self.hidden_size, q_dim][..]),
            ("moe_gate_up", &[self.num_experts, gate_up_n, up_k][..]),
            (
                "moe_down",
                &[self.num_experts, self.hidden_size, down_k][..],
            ),
        ] {
            checked_numel(label, dims)?;
        }
        for (label, dim) in [
            ("q_dim", q_dim),
            ("qkv_dim", qkv_dim),
            ("gate_up_n", gate_up_n),
            ("up_k", up_k),
            ("down_k", down_k),
        ] {
            if u32::try_from(dim).is_err() || i64::try_from(dim).is_err() {
                return Err(err(format!(
                    "gpt-oss config: {label} ({dim}) overflows u32"
                )));
            }
        }
        Ok(())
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

    pub fn up_k(&self) -> usize {
        (self.hidden_size + 127) & !127
    }

    pub fn down_k(&self) -> usize {
        (self.intermediate_size + 127) & !127
    }

    fn layers_to_emit(&self, opts: &CompileLlmOptions) -> usize {
        opts.max_layers
            .unwrap_or(self.num_hidden_layers)
            .min(self.num_hidden_layers)
    }

    pub fn emits_any_a16(&self, opts: &CompileLlmOptions) -> bool {
        [
            "qkv_proj",
            "o_proj",
            "moe_gate_up_proj",
            "moe_down_proj",
            "lm_head",
        ]
        .iter()
        .any(|role| {
            let (i, o) = opts.effective_act_bits_for(role);
            i == 16 || o == 16
        })
    }
}

fn expert_mxfp4_key_pairs(l: usize, proj: &str) -> [(String, String); 2] {
    let base = format!("model.layers.{l}.mlp.experts.{proj}");
    [
        (format!("{base}_blocks"), format!("{base}_scales")),
        (
            format!("{base}.weight.blocks"),
            format!("{base}.weight.scales"),
        ),
    ]
}

fn resolve_expert_mxfp4_keys<S: GptOssWeightSource + ?Sized>(
    src: &S,
    l: usize,
    proj: &str,
) -> Result<(String, String)> {
    let pairs = expert_mxfp4_key_pairs(l, proj);
    let mut matched: Option<(String, String)> = None;
    for (blocks, scales) in pairs {
        let has_b = src.has_tensor(&blocks);
        let has_s = src.has_tensor(&scales);
        if has_b || has_s {
            if !has_b {
                return Err(err(format!(
                    "missing gpt-oss MXFP4 tensor '{blocks}' paired with '{scales}'"
                )));
            }
            if !has_s {
                return Err(err(format!(
                    "missing gpt-oss MXFP4 tensor '{scales}' paired with '{blocks}'"
                )));
            }
            if matched.is_some() {
                return Err(err(format!(
                    "layer {l}: duplicate MXFP4 expert weight tensors for '{proj}' ('{blocks}')"
                )));
            }
            matched = Some((blocks, scales));
        }
    }
    matched.ok_or_else(|| {
        let base = format!("model.layers.{l}.mlp.experts.{proj}");
        err(format!(
            "missing gpt-oss MXFP4 expert tensors '{base}_blocks'/'{base}_scales' (or '{base}.weight.blocks'/'{base}.weight.scales')"
        ))
    })
}

fn check_mxfp4_blocks_shape(
    name: &str,
    shape: &[usize],
    experts: usize,
    oc: usize,
    ic: usize,
) -> Result<()> {
    let blocks_per_row = ic / MXFP4_BLOCK_VALUES;
    let half_ic = ic / 2;
    if shape == [experts, oc, blocks_per_row, MXFP4_BLOCK_BYTES] || shape == [experts, oc, half_ic]
    {
        Ok(())
    } else {
        Err(err(format!(
            "{name}: shape {shape:?}, expected [{experts}, {oc}, {blocks_per_row}, {MXFP4_BLOCK_BYTES}] or [{experts}, {oc}, {half_ic}]"
        )))
    }
}

/// Weight source abstraction for `gpt-oss` checkpoints (streaming safetensors or in-memory test
/// models).
pub trait GptOssWeightSource: Send + Sync {
    fn config(&self) -> &GptOssConfig;
    fn tensor_shape(&self, name: &str) -> Option<&[usize]>;
    fn tensor_dtype(&self, name: &str) -> Option<&str>;
    fn tensor_names(&self) -> Vec<&str>;

    fn has_tensor(&self, name: &str) -> bool {
        self.tensor_shape(name).is_some()
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)>;
    fn read_tensor_u8(&self, name: &str) -> Result<(Vec<usize>, Vec<u8>)>;

    fn read_tensor_shaped(&self, name: &str, expected: &[usize]) -> Result<Vec<f32>> {
        let (shape, data) = self.read_tensor_f32(name)?;
        check_shape(name, &shape, expected)?;
        let expected_len = checked_numel(name, expected)?;
        check_shape(name, &[data.len()], &[expected_len])?;
        Ok(data)
    }

    /// Decode routed expert `e` of layer `l`'s `gate_up` projection into `[2 * inter, padded_k]`
    /// with all gate rows before all up rows and trailing zero columns up to `padded_k`.
    fn read_expert_gate_up_f32(&self, l: usize, e: usize, padded_k: usize) -> Result<Vec<f32>> {
        let cfg = self.config();
        let (blocks_key, scales_key) = resolve_expert_mxfp4_keys(self, l, "gate_up_proj")?;
        read_expert_from_full_mxfp4(
            self,
            (&blocks_key, &scales_key),
            (e, 2 * cfg.intermediate_size, cfg.hidden_size, padded_k),
            true,
        )
    }

    /// Decode routed expert `e` of layer `l`'s `down` projection into `[h, padded_k]` with
    /// trailing zero columns up to `padded_k`.
    fn read_expert_down_f32(&self, l: usize, e: usize, padded_k: usize) -> Result<Vec<f32>> {
        let cfg = self.config();
        let (blocks_key, scales_key) = resolve_expert_mxfp4_keys(self, l, "down_proj")?;
        read_expert_from_full_mxfp4(
            self,
            (&blocks_key, &scales_key),
            (e, cfg.hidden_size, cfg.intermediate_size, padded_k),
            false,
        )
    }

    fn read_optional_file(&self, _filename: &str) -> Result<Option<Vec<u8>>> {
        Ok(None)
    }
}

fn read_expert_from_full_mxfp4<S: GptOssWeightSource + ?Sized>(
    src: &S,
    (blocks_key, scales_key): (&str, &str),
    (e, oc, ic, padded_k): (usize, usize, usize, usize),
    deinterleave_gate_up: bool,
) -> Result<Vec<f32>> {
    let experts = src.config().num_experts;
    if e >= experts {
        return Err(err(format!(
            "{blocks_key}: expert {e} out of range (num_experts={experts})"
        )));
    }
    if !ic.is_multiple_of(MXFP4_BLOCK_VALUES) {
        return Err(err(format!(
            "{blocks_key}: MXFP4 input width {ic} must be a multiple of {MXFP4_BLOCK_VALUES}"
        )));
    }
    let (b_shape, b_all) = src.read_tensor_u8(blocks_key)?;
    check_mxfp4_blocks_shape(blocks_key, &b_shape, experts, oc, ic)?;
    let (s_shape, s_all) = src.read_tensor_u8(scales_key)?;
    let blocks_per_row = ic / MXFP4_BLOCK_VALUES;
    check_shape(scales_key, &s_shape, &[experts, oc, blocks_per_row])?;
    let b_stride = oc
        .checked_mul(blocks_per_row)
        .and_then(|v| v.checked_mul(MXFP4_BLOCK_BYTES))
        .ok_or_else(|| err(format!("{blocks_key}: MXFP4 block stride overflow")))?;
    let s_stride = oc
        .checked_mul(blocks_per_row)
        .ok_or_else(|| err(format!("{scales_key}: MXFP4 scale stride overflow")))?;
    let b_total = experts
        .checked_mul(b_stride)
        .ok_or_else(|| err(format!("{blocks_key}: MXFP4 block size overflow")))?;
    let s_total = experts
        .checked_mul(s_stride)
        .ok_or_else(|| err(format!("{scales_key}: MXFP4 scale size overflow")))?;
    check_shape(blocks_key, &[b_all.len()], &[b_total])?;
    check_shape(scales_key, &[s_all.len()], &[s_total])?;
    let b_off = e
        .checked_mul(b_stride)
        .ok_or_else(|| err(format!("{blocks_key}: expert {e} offset overflow")))?;
    let s_off = e
        .checked_mul(s_stride)
        .ok_or_else(|| err(format!("{scales_key}: expert {e} offset overflow")))?;
    decode_mxfp4_matrix(
        &b_all[b_off..b_off + b_stride],
        &s_all[s_off..s_off + s_stride],
        oc,
        ic,
        padded_k,
        deinterleave_gate_up,
        blocks_key,
    )
}

/// A `gpt-oss` checkpoint directory; one tensor (or expert slice) is read at a time.
pub struct GptOssSafetensorsDir {
    dir: PathBuf,
    config: GptOssConfig,
    config_json: String,
    index: HashMap<String, SafetensorEntry>,
}

impl GptOssSafetensorsDir {
    pub fn open(dir: &Path, model_name: &str) -> Result<Self> {
        let cfg_path = dir.join("config.json");
        let config_json = std::fs::read_to_string(&cfg_path)
            .map_err(|e| err(format!("reading {}: {e}", cfg_path.display())))?;
        let config = GptOssConfig::from_hf_config_str(&config_json, model_name)?;
        let index = index_safetensors_dir(dir)?;
        if index.is_empty() {
            return Err(err(format!(
                "no tensors found in safetensors directory {}",
                dir.display()
            )));
        }

        let mut file_lens: HashMap<PathBuf, u64> = HashMap::new();
        for (name, ent) in &index {
            let elem_bytes = dtype_byte_size(&ent.dtype, name)?;
            let numel = checked_numel(name, &ent.shape)?;
            let expected_bytes = numel
                .checked_mul(elem_bytes)
                .ok_or_else(|| err(format!("{name}: byte length overflows usize")))?;
            if ent.byte_len != expected_bytes {
                return Err(err(format!(
                    "tensor '{name}' byte length {} != expected {expected_bytes} for shape {:?} dtype {}",
                    ent.byte_len, ent.shape, ent.dtype
                )));
            }
            let file_len = if let Some(&len) = file_lens.get(&ent.file_path) {
                len
            } else {
                let len = std::fs::metadata(&ent.file_path)
                    .map_err(|e| err(format!("reading {}: {e}", ent.file_path.display())))?
                    .len();
                file_lens.insert(ent.file_path.clone(), len);
                len
            };
            let end = ent
                .data_start
                .checked_add(ent.byte_len as u64)
                .ok_or_else(|| err(format!("tensor '{name}' data offset overflows u64")))?;
            if end > file_len {
                return Err(err(format!(
                    "tensor '{name}' in {} is truncated (span {}..{end} > file length {file_len})",
                    ent.file_path.display(),
                    ent.data_start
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

    pub fn config(&self) -> &GptOssConfig {
        &self.config
    }

    fn read_entry_bytes(
        ent: &SafetensorEntry,
        byte_off: u64,
        byte_len: usize,
        name: &str,
    ) -> Result<Vec<u8>> {
        let end = byte_off
            .checked_add(byte_len as u64)
            .ok_or_else(|| err(format!("tensor '{name}' slice offset overflow")))?;
        if end > ent.byte_len as u64 {
            return Err(err(format!(
                "tensor '{name}' slice {byte_off}..{end} exceeds tensor length {}",
                ent.byte_len
            )));
        }
        let timer = n40c_container::compile_timing::Stage::Checkpoint.start();
        let io = |e: std::io::Error| err(format!("reading '{name}': {e}"));
        let mut f = File::open(&ent.file_path).map_err(io)?;
        f.seek(SeekFrom::Start(ent.data_start + byte_off))
            .map_err(io)?;
        let mut raw = vec![0u8; byte_len];
        f.read_exact(&mut raw).map_err(io)?;
        timer.finish(raw.len());
        Ok(raw)
    }

    fn read_expert_mxfp4_slice(
        &self,
        l: usize,
        proj: &str,
        (e, oc, ic, padded_k): (usize, usize, usize, usize),
        deinterleave_gate_up: bool,
    ) -> Result<Vec<f32>> {
        let experts = self.config.num_experts;
        if e >= experts {
            return Err(err(format!(
                "layer {l} {proj}: expert {e} out of range (num_experts={experts})"
            )));
        }
        if !ic.is_multiple_of(MXFP4_BLOCK_VALUES) {
            return Err(err(format!(
                "layer {l} {proj}: MXFP4 input width {ic} must be a multiple of {MXFP4_BLOCK_VALUES}"
            )));
        }
        let (blocks_key, scales_key) = resolve_expert_mxfp4_keys(self, l, proj)?;
        let b_ent = self
            .index
            .get(&blocks_key)
            .ok_or_else(|| err(format!("tensor '{blocks_key}' missing")))?;
        let s_ent = self
            .index
            .get(&scales_key)
            .ok_or_else(|| err(format!("tensor '{scales_key}' missing")))?;
        if b_ent.dtype != "U8" {
            return Err(err(format!(
                "{blocks_key}: expected dtype U8, got {}",
                b_ent.dtype
            )));
        }
        if s_ent.dtype != "U8" {
            return Err(err(format!(
                "{scales_key}: expected dtype U8, got {}",
                s_ent.dtype
            )));
        }
        check_mxfp4_blocks_shape(&blocks_key, &b_ent.shape, experts, oc, ic)?;
        let blocks_per_row = ic / MXFP4_BLOCK_VALUES;
        check_shape(&scales_key, &s_ent.shape, &[experts, oc, blocks_per_row])?;

        let b_stride = oc
            .checked_mul(blocks_per_row)
            .and_then(|v| v.checked_mul(MXFP4_BLOCK_BYTES))
            .ok_or_else(|| err(format!("{blocks_key}: MXFP4 block stride overflow")))?;
        let s_stride = oc
            .checked_mul(blocks_per_row)
            .ok_or_else(|| err(format!("{scales_key}: MXFP4 scale stride overflow")))?;
        let b_off = (e as u64)
            .checked_mul(b_stride as u64)
            .ok_or_else(|| err(format!("{blocks_key}: expert {e} offset overflow")))?;
        let s_off = (e as u64)
            .checked_mul(s_stride as u64)
            .ok_or_else(|| err(format!("{scales_key}: expert {e} offset overflow")))?;
        let b_raw = Self::read_entry_bytes(b_ent, b_off, b_stride, &blocks_key)?;
        let s_raw = Self::read_entry_bytes(s_ent, s_off, s_stride, &scales_key)?;
        decode_mxfp4_matrix(
            &b_raw,
            &s_raw,
            oc,
            ic,
            padded_k,
            deinterleave_gate_up,
            &blocks_key,
        )
    }
}

impl GptOssWeightSource for GptOssSafetensorsDir {
    fn config(&self) -> &GptOssConfig {
        &self.config
    }

    fn tensor_shape(&self, name: &str) -> Option<&[usize]> {
        self.index.get(name).map(|e| e.shape.as_slice())
    }

    fn tensor_dtype(&self, name: &str) -> Option<&str> {
        self.index.get(name).map(|e| e.dtype.as_str())
    }

    fn tensor_names(&self) -> Vec<&str> {
        self.index.keys().map(String::as_str).collect()
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let ent = self
            .index
            .get(name)
            .ok_or_else(|| err(format!("tensor '{name}' missing in {}", self.dir.display())))?;
        ent.read_f32(name)
    }

    fn read_tensor_u8(&self, name: &str) -> Result<(Vec<usize>, Vec<u8>)> {
        let ent = self
            .index
            .get(name)
            .ok_or_else(|| err(format!("tensor '{name}' missing in {}", self.dir.display())))?;
        if ent.dtype != "U8" {
            return Err(err(format!("{name}: expected dtype U8, got {}", ent.dtype)));
        }
        let raw = Self::read_entry_bytes(ent, 0, ent.byte_len, name)?;
        Ok((ent.shape.clone(), raw))
    }

    fn read_expert_gate_up_f32(&self, l: usize, e: usize, padded_k: usize) -> Result<Vec<f32>> {
        self.read_expert_mxfp4_slice(
            l,
            "gate_up_proj",
            (
                e,
                2 * self.config.intermediate_size,
                self.config.hidden_size,
                padded_k,
            ),
            true,
        )
    }

    fn read_expert_down_f32(&self, l: usize, e: usize, padded_k: usize) -> Result<Vec<f32>> {
        self.read_expert_mxfp4_slice(
            l,
            "down_proj",
            (
                e,
                self.config.hidden_size,
                self.config.intermediate_size,
                padded_k,
            ),
            false,
        )
    }

    fn read_optional_file(&self, filename: &str) -> Result<Option<Vec<u8>>> {
        if filename == "config.json" {
            return Ok(Some(self.config_json.as_bytes().to_vec()));
        }
        let path = self.dir.join(filename);
        match std::fs::read(&path) {
            Ok(raw) => Ok(Some(raw)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(err(format!("reading {}: {e}", path.display()))),
        }
    }
}

/// `[E, 2 * I]` with alternating gate and up values to all gate, then all up values per expert.
fn split_gate_up(interleaved: &[f32], experts: usize) -> Vec<f32> {
    let per = interleaved.len() / experts;
    interleaved
        .chunks_exact(per)
        .flat_map(|e| {
            let gate = e.iter().step_by(2);
            gate.chain(e.iter().skip(1).step_by(2)).copied()
        })
        .collect()
}

// ============================================================================
// Option, Checkpoint & Ready-Code Validation
// ============================================================================

fn validate_gpt_oss_options(opts: &CompileLlmOptions) -> Result<()> {
    opts.reject_prefill_rows("gpt-oss")?;
    if !matches!(opts.n40_version, 7 | 8) {
        return Err(err("gpt-oss --n40-version must be 7 or 8"));
    }
    if !matches!(opts.knobs.in_act_bits, 8 | 16) || !matches!(opts.knobs.out_act_bits, 8 | 16) {
        return Err(err("gpt-oss activation widths must be 8 or 16"));
    }
    if opts.max_layers == Some(0) {
        return Err(err("gpt-oss --max-layers must be positive"));
    }
    if opts.prefill_batch != 0 {
        return Err(err(
            "gpt-oss emits single-row programs. Use --prefill-batch 0",
        ));
    }
    if matches!(opts.weight_method, WeightQuantMethod::SmoothQuant { .. })
        || opts.smooth_alpha.is_some()
    {
        return Err(err(
            "gpt-oss does not support --weights smoothquant or --smooth-alpha",
        ));
    }
    if opts.imatrix.is_some() || opts.calib_prior_lambda.is_some() {
        return Err(err(
            "gpt-oss does not support --imatrix or --imatrix-lambda",
        ));
    }
    if matches!(opts.core_mode, CoreMode::Multi | CoreMode::All) {
        return Err(err(
            "gpt-oss --core-mode must be single, global4 or global8",
        ));
    }
    if opts.decode_global4 && opts.core_mode != CoreMode::Global8 {
        return Err(err("gpt-oss --decode-global4 requires --core-mode global8"));
    }
    if let WeightQuantMethod::Gptq { damp_percent, .. } = opts.weight_method
        && (!damp_percent.is_finite() || damp_percent < 0.0)
    {
        return Err(err("gpt-oss GPTQ damping must be finite and nonnegative"));
    }
    validate_hadamard_block(opts.hadamard_max_block)
}

/// The checkpoint and options validated before compilation, with static projection shard counts.
pub struct GptOssCompilePlan<'a, S> {
    src: &'a S,
    opts: &'a CompileLlmOptions,
    n_layers: usize,
    core_mode: CoreMode,
    static_shards: HashMap<(Option<usize>, &'static str), usize>,
}

impl<S: GptOssWeightSource> GptOssCompilePlan<'_, S> {
    /// Compile using `N40C_READY_CODES` if set in the environment, or the checkpoint weights
    /// otherwise.
    pub fn compile(self, calib: Option<&LlamaCalibData>) -> Result<(Vec<u8>, CompileLlmSummary)> {
        let ready_dir = std::env::var_os(READY_CODES_ENV).map(PathBuf::from);
        self.compile_with_ready_dir_strict(calib, ready_dir.as_deref(), strict_from_env())
    }

    /// Compile using `ready_dir` when `Some`, or quantizing the checkpoint weights when `None`.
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
        compile_gpt_oss_pack(self, calib, ready_dir, strict_codes)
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
                .map(|(_, _, name, _, _)| name),
            0..self.n_layers,
            strict_codes,
        )
    }
}

/// Check the config, options, projection shard plan and checkpoint tensor headers without reading
/// weight payloads.
pub fn validate_gpt_oss_plan<'a, S: GptOssWeightSource>(
    src: &'a S,
    opts: &'a CompileLlmOptions,
) -> Result<GptOssCompilePlan<'a, S>> {
    let cfg = src.config();
    cfg.validate()?;
    validate_gpt_oss_options(opts)?;
    let n_layers = cfg.layers_to_emit(opts);
    if !opts.bits_map.is_empty() {
        // gpt-oss always fuses Q, K and V into `qkv_proj`.
        let mut fused_check = opts.clone();
        fused_check.fuse_qkv_mlp = true;
        fused_check.validate_bits_map(n_layers)?;
    }
    let core_mode = if opts.decode_global4 {
        CoreMode::Global4
    } else {
        opts.core_mode
    };

    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let q_dim = cfg.q_dim();
    let qkv_dim = cfg.qkv_dim();
    let up_k = cfg.up_k();
    let down_k = cfg.down_k();

    let mut static_shards = HashMap::new();
    let mut check_projection =
        |layer: Option<usize>, role: &'static str, [oc, ic]: [usize; 2]| -> Result<()> {
            let name =
                || layer.map_or_else(|| role.to_string(), |l| format!("{role} in layer {l}"));
            let bits = opts.effective_bits_for(layer, role);
            if !matches!(bits, 2 | 4 | 6 | 8) {
                return Err(err(format!(
                    "{}: unsupported weight bitwidth {bits} (expected 2, 4, 6, or 8)",
                    name()
                )));
            }
            let (in_b, out_b) = opts.effective_act_bits_for(role);
            if in_b != 16 || out_b != 16 {
                return Err(err(format!(
                    "{}: gpt-oss packs need 16-bit activations (got A{in_b}/O{out_b})",
                    name()
                )));
            }
            if bits == 6 && !ic.is_multiple_of(128) {
                return Err(err(format!(
                    "{}: W6 planes require input width ({ic}) divisible by 128",
                    name()
                )));
            }
            let knobs = opts
                .knobs
                .with_act_bits(in_b, out_b)
                .with_o16_headroom_log2(opts.o16_out_headroom.log2());
            if matches!(role, "moe_gate_up_proj" | "moe_down_proj") {
                if !shards_fit_resident_budget(oc, ic, bits, 1, core_mode, &[], knobs) {
                    return Err(err(format!(
                        "{}: routed expert (W{bits}) exceeds the {} MiB per-bank resident budget",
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
                    return Err(err(format!(
                        "{}: gpt-oss supports at most 64 projection shards",
                        name()
                    )));
                }
                static_shards.insert((layer, role), n_shards);
            }
            Ok(())
        };

    check_projection(None, "lm_head", [cfg.vocab_size, h])?;
    for l in 0..n_layers {
        for (role, shape) in [
            ("qkv_proj", [qkv_dim, h]),
            ("o_proj", [h, q_dim]),
            ("moe_gate_up_proj", [2 * inter, up_k]),
            ("moe_down_proj", [h, down_k]),
        ] {
            check_projection(Some(l), role, shape)?;
        }
    }

    validate_checkpoint_tensors(src, n_layers)?;
    Ok(GptOssCompilePlan {
        src,
        opts,
        n_layers,
        core_mode,
        static_shards,
    })
}

fn validate_checkpoint_tensors<S: GptOssWeightSource>(src: &S, n_layers: usize) -> Result<()> {
    let cfg = src.config();
    if src.read_optional_file("tokenizer.json")?.is_none() {
        return Err(err("tokenizer.json is missing"));
    }

    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let experts = cfg.num_experts;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let heads = cfg.num_attention_heads;

    let mut allowed = BTreeSet::new();
    let mut floats = BTreeSet::new();
    let mut check_float = |name: String, expected: &[usize], require_bf16: bool| -> Result<()> {
        let shape = src
            .tensor_shape(&name)
            .ok_or_else(|| err(format!("missing gpt-oss tensor '{name}'")))?;
        check_shape(&name, shape, expected)?;
        let dtype = src
            .tensor_dtype(&name)
            .ok_or_else(|| err(format!("missing dtype for gpt-oss tensor '{name}'")))?;
        if require_bf16 {
            if dtype != "BF16" {
                return Err(err(format!("{name}: expected dtype BF16, got '{dtype}'")));
            }
        } else if !is_supported_float_dtype(dtype) {
            return Err(err(format!(
                "{name}: unsupported float dtype '{dtype}' (expected BF16, F16, or F32)"
            )));
        }
        floats.insert(name);
        Ok(())
    };

    check_float(
        "model.embed_tokens.weight".into(),
        &[cfg.vocab_size, h],
        true,
    )?;
    check_float("model.norm.weight".into(), &[h], false)?;
    check_float("lm_head.weight".into(), &[cfg.vocab_size, h], false)?;

    for l in 0..n_layers {
        let key = |s: &str| format!("model.layers.{l}.{s}");
        check_float(key("input_layernorm.weight"), &[h], false)?;
        check_float(key("post_attention_layernorm.weight"), &[h], false)?;
        check_float(key("self_attn.q_proj.weight"), &[q_dim, h], false)?;
        check_float(key("self_attn.q_proj.bias"), &[q_dim], false)?;
        check_float(key("self_attn.k_proj.weight"), &[kv_dim, h], false)?;
        check_float(key("self_attn.k_proj.bias"), &[kv_dim], false)?;
        check_float(key("self_attn.v_proj.weight"), &[kv_dim, h], false)?;
        check_float(key("self_attn.v_proj.bias"), &[kv_dim], false)?;
        check_float(key("self_attn.o_proj.weight"), &[h, q_dim], false)?;
        check_float(key("self_attn.o_proj.bias"), &[h], false)?;
        check_float(key("self_attn.sinks"), &[heads], false)?;
        check_float(key("mlp.router.weight"), &[experts, h], false)?;
        check_float(key("mlp.router.bias"), &[experts], false)?;
        check_float(
            key("mlp.experts.gate_up_proj_bias"),
            &[experts, 2 * inter],
            false,
        )?;
        check_float(key("mlp.experts.down_proj_bias"), &[experts, h], false)?;

        for (proj, oc, ic) in [("gate_up_proj", 2 * inter, h), ("down_proj", h, inter)] {
            if !ic.is_multiple_of(MXFP4_BLOCK_VALUES) {
                return Err(err(format!(
                    "layer {l} {proj}: MXFP4 input width {ic} must be a multiple of {MXFP4_BLOCK_VALUES}"
                )));
            }
            let (blocks_key, scales_key) = resolve_expert_mxfp4_keys(src, l, proj)?;
            let b_shape = src
                .tensor_shape(&blocks_key)
                .ok_or_else(|| err(format!("missing gpt-oss tensor '{blocks_key}'")))?;
            check_mxfp4_blocks_shape(&blocks_key, b_shape, experts, oc, ic)?;
            let b_dtype = src
                .tensor_dtype(&blocks_key)
                .ok_or_else(|| err(format!("missing dtype for gpt-oss tensor '{blocks_key}'")))?;
            if b_dtype != "U8" {
                return Err(err(format!(
                    "{blocks_key}: expected dtype U8, got '{b_dtype}'"
                )));
            }
            let s_shape = src
                .tensor_shape(&scales_key)
                .ok_or_else(|| err(format!("missing gpt-oss tensor '{scales_key}'")))?;
            check_shape(
                &scales_key,
                s_shape,
                &[experts, oc, ic / MXFP4_BLOCK_VALUES],
            )?;
            let s_dtype = src
                .tensor_dtype(&scales_key)
                .ok_or_else(|| err(format!("missing dtype for gpt-oss tensor '{scales_key}'")))?;
            if s_dtype != "U8" {
                return Err(err(format!(
                    "{scales_key}: expected dtype U8, got '{s_dtype}'"
                )));
            }
            allowed.insert(blocks_key);
            allowed.insert(scales_key);
        }
    }

    allowed.append(&mut floats);

    // Layers beyond `--max-layers` belong to the checkpoint and are not superfluous.
    for l in n_layers..cfg.num_hidden_layers {
        let key = |s: &str| format!("model.layers.{l}.{s}");
        for suffix in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_proj.weight",
            "self_attn.q_proj.bias",
            "self_attn.k_proj.weight",
            "self_attn.k_proj.bias",
            "self_attn.v_proj.weight",
            "self_attn.v_proj.bias",
            "self_attn.o_proj.weight",
            "self_attn.o_proj.bias",
            "self_attn.sinks",
            "mlp.router.weight",
            "mlp.router.bias",
            "mlp.experts.gate_up_proj_bias",
            "mlp.experts.down_proj_bias",
        ] {
            allowed.insert(key(suffix));
        }
        for proj in ["gate_up_proj", "down_proj"] {
            for (blocks, scales) in expert_mxfp4_key_pairs(l, proj) {
                allowed.insert(blocks);
                allowed.insert(scales);
            }
        }
    }

    let mut names = src.tensor_names();
    names.sort_unstable();
    for name in names {
        if !allowed.contains(name) {
            return Err(err(format!("unexpected gpt-oss tensor '{name}'")));
        }
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadyStaticIndex {
    oc: usize,
    ic: usize,
    bits: u8,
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

fn ready_code_blob_len(oc: usize, ic: usize, bits: u8, label: &str) -> Result<usize> {
    let oc_ic = oc
        .checked_mul(ic)
        .ok_or_else(|| err(format!("{label}: ready-code dimensions overflow")))?;
    let code_bytes = match bits {
        2 => {
            if !ic.is_multiple_of(4) {
                return Err(err(format!(
                    "{label}: W2 ready codes require ic ({ic}) divisible by 4"
                )));
            }
            oc_ic / 4
        }
        4 => {
            if !ic.is_multiple_of(2) {
                return Err(err(format!(
                    "{label}: W4 ready codes require ic ({ic}) divisible by 2"
                )));
            }
            oc_ic / 2
        }
        6 | 8 => oc_ic,
        other => {
            return Err(err(format!(
                "{label}: unsupported ready-code bitwidth {other}"
            )));
        }
    };
    let scale_bytes = oc
        .checked_mul(4)
        .ok_or_else(|| err(format!("{label}: ready-code scale size overflow")))?;
    code_bytes
        .checked_add(scale_bytes)
        .ok_or_else(|| err(format!("{label}: ready-code total size overflow")))
}

fn validate_ready_static_required(
    dir: &Path,
    proj_name: &str,
    oc: usize,
    ic: usize,
    bits: u8,
) -> Result<()> {
    let static_dir = dir.join("static");
    let idx_path = static_dir.join(format!("{proj_name}.json"));
    let idx_raw = std::fs::read(&idx_path).map_err(|e| {
        err(format!(
            "{proj_name}: reading ready static index {}: {e}",
            idx_path.display()
        ))
    })?;
    let idx: ReadyStaticIndex = serde_json::from_slice(&idx_raw).map_err(|e| {
        err(format!(
            "{proj_name}: parsing ready static index {}: {e}",
            idx_path.display()
        ))
    })?;
    if idx.oc != oc || idx.ic != ic || idx.bits != bits {
        return Err(err(format!(
            "ready static {proj_name}: ({}, {}, W{}) != expected ({oc}, {ic}, W{bits})",
            idx.oc, idx.ic, idx.bits
        )));
    }
    let expected_len = ready_code_blob_len(oc, ic, bits, proj_name)?;
    let q_path = static_dir.join(format!("{proj_name}.q"));
    let actual_len = std::fs::metadata(&q_path)
        .map_err(|e| {
            err(format!(
                "{proj_name}: reading ready static blob {}: {e}",
                q_path.display()
            ))
        })?
        .len();
    if actual_len != expected_len as u64 {
        return Err(err(format!(
            "{proj_name}: ready-code blob len {actual_len} != expected {expected_len}"
        )));
    }
    Ok(())
}

fn validate_ready_bank_required(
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
        err(format!(
            "{stem}: reading ready expert index {}: {e}",
            idx_path.display()
        ))
    })?;
    let index: ReadyBankIndex = serde_json::from_slice(&idx_raw).map_err(|e| {
        err(format!(
            "{stem}: parsing ready expert index {}: {e}",
            idx_path.display()
        ))
    })?;
    if index.oc != oc || index.ic != ic {
        return Err(err(format!(
            "{stem}: ready bank shape ({}, {}) != expected ({oc}, {ic})",
            index.oc, index.ic
        )));
    }
    if index.experts.len() != expected_bits.len() {
        return Err(err(format!(
            "{stem}: ready bank has {} experts, expected {}",
            index.experts.len(),
            expected_bits.len()
        )));
    }
    let blob_len = std::fs::metadata(&q_path)
        .map_err(|e| {
            err(format!(
                "{stem}: reading ready expert blob {}: {e}",
                q_path.display()
            ))
        })?
        .len();
    for (eid, (ent, &bits)) in index.experts.iter().zip(expected_bits.iter()).enumerate() {
        let label = format!("layer_{l:02}_moe_e{eid:03}_{bank_tag}");
        if ent.bits != bits {
            return Err(err(format!(
                "{label}: ready expert bits {} != expected {bits}",
                ent.bits
            )));
        }
        let len = ready_code_blob_len(oc, ic, bits, &label)?;
        let end = ent
            .offset
            .checked_add(len as u64)
            .ok_or_else(|| err(format!("{label}: ready expert offset overflow")))?;
        if end > blob_len {
            return Err(err(format!(
                "{label}: ready expert slice {}..{end} out of bounds (blob len {blob_len})",
                ent.offset
            )));
        }
    }
    Ok(())
}

fn validate_out_scale_entry(
    calib: &LlamaCalibData,
    name: &str,
    expected_len: usize,
    allow_missing: bool,
) -> Result<()> {
    match calib.out_scales.get(name) {
        Some(vals) => {
            if vals.len() != expected_len {
                return Err(err(format!(
                    "{name}: {} output scales, expected {expected_len}",
                    vals.len()
                )));
            }
            if !vals.iter().all(|v| v.is_finite() && *v > 0.0) {
                return Err(err(format!(
                    "{name}: output scales must be finite and positive"
                )));
            }
            Ok(())
        }
        None if allow_missing => Ok(()),
        None => Err(err(format!(
            "{name}: missing calibrated output scales for {expected_len} rows"
        ))),
    }
}

fn static_projection_specs(
    cfg: &GptOssConfig,
    n_layers: usize,
) -> Vec<(Option<usize>, &'static str, String, usize, usize)> {
    let h = cfg.hidden_size;
    let q_dim = cfg.q_dim();
    let qkv_dim = cfg.qkv_dim();
    let mut static_specs = Vec::with_capacity(n_layers * 2 + 1);
    for l in 0..n_layers {
        static_specs.push((
            Some(l),
            "qkv_proj",
            format!("layer_{l:02}_qkv_proj"),
            qkv_dim,
            h,
        ));
        static_specs.push((Some(l), "o_proj", format!("layer_{l:02}_o_proj"), h, q_dim));
    }
    static_specs.push((None, "lm_head", "lm_head".to_string(), cfg.vocab_size, h));
    static_specs
}

fn validate_gpt_oss_inputs<S: GptOssWeightSource>(
    plan: &GptOssCompilePlan<'_, S>,
    calib: Option<&LlamaCalibData>,
    ready_codes: &ReadyCodes<'_>,
) -> Result<()> {
    let cfg = plan.src.config();
    let opts = plan.opts;
    check_a16_calib_entry(cfg.emits_any_a16(opts), opts.allow_uncalibrated_a16, calib)?;

    let is_gptq = matches!(opts.weight_method, WeightQuantMethod::Gptq { .. });
    if ready_codes.dir().is_none() && is_gptq && calib.is_none() {
        return Err(err(
            "gpt-oss --weights gptq requires calibration activations",
        ));
    }

    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let up_k = cfg.up_k();
    let down_k = cfg.down_k();

    for (layer, role, name, oc, ic) in static_projection_specs(cfg, plan.n_layers) {
        let bits = opts.effective_bits_for(layer, role);
        let expected_scales = if role == "lm_head" { 1 } else { oc };
        if let Some(rd) = ready_codes.static_dir(&name) {
            validate_ready_static_required(rd, &name, oc, ic, bits)?;
            if let Some(c) = calib {
                validate_out_scale_entry(c, &name, expected_scales, false)?;
            }
        } else {
            if let Some(c) = calib {
                validate_out_scale_entry(c, &name, expected_scales, opts.allow_uncalibrated_a16)?;
            }
            if is_gptq {
                let xs = calib
                    .and_then(|c| c.calib_inputs.get(&name))
                    .filter(|xs| !xs.is_empty())
                    .ok_or_else(|| {
                        err(format!(
                            "gpt-oss GPTQ requires calibration activations for '{name}'"
                        ))
                    })?;
                validate_gptq_calib_rows(xs, ic, &name)?;
            }
        }
    }

    for l in 0..plan.n_layers {
        for (bank_tag, role, oc, ic, ic_logical) in [
            ("gate_up", "moe_gate_up_proj", 2 * inter, up_k, h),
            ("down", "moe_down_proj", h, down_k, inter),
        ] {
            let bits = opts.effective_bits_for(Some(l), role);
            if let Some(rd) = ready_codes.bank_dir(l, bank_tag) {
                let expected_bits = vec![bits; cfg.num_experts];
                validate_ready_bank_required(rd, l, bank_tag, oc, ic, &expected_bits)?;
                if let Some(c) = calib {
                    for eid in 0..cfg.num_experts {
                        let ckey = format!("layer_{l:02}_moe_e{eid:03}_{bank_tag}");
                        validate_out_scale_entry(c, &ckey, oc, false)?;
                    }
                }
            } else {
                for eid in 0..cfg.num_experts {
                    let ckey = format!("layer_{l:02}_moe_e{eid:03}_{bank_tag}");
                    let is_unrouted = is_gptq
                        && calib
                            .and_then(|c| c.calib_inputs.get(&ckey))
                            .is_some_and(Vec::is_empty);
                    if is_gptq {
                        let xs =
                            calib
                                .and_then(|c| c.calib_inputs.get(&ckey))
                                .ok_or_else(|| {
                                    err(format!(
                                        "gpt-oss GPTQ requires calibration activations for '{ckey}'"
                                    ))
                                })?;
                        if !xs.is_empty() {
                            validate_gptq_calib_rows(xs, ic_logical, &ckey)?;
                        }
                    }
                    if let Some(c) = calib {
                        validate_out_scale_entry(
                            c,
                            &ckey,
                            oc,
                            is_unrouted || opts.allow_uncalibrated_a16,
                        )?;
                    }
                }
            }
        }
    }
    Ok(())
}

// ============================================================================
// Compiler: GptOss -> .n40pack
// ============================================================================

struct StaticCompileCtx<'a> {
    opts: &'a CompileLlmOptions,
    ready_codes: &'a ReadyCodes<'a>,
    calib: Option<&'a LlamaCalibData>,
    core_mode: CoreMode,
    static_shards: &'a HashMap<(Option<usize>, &'static str), usize>,
    method_tag: QuantMethodTag,
}

fn compile_static<F>(
    builder: &mut N40PackBuilder,
    acc: &mut CompileAcc,
    ctx: &StaticCompileCtx<'_>,
    layer: Option<usize>,
    role: &'static str,
    (k, n): (usize, usize),
    read_weight: F,
) -> Result<()>
where
    F: FnOnce() -> Result<Vec<f32>>,
{
    let name = layer.map_or_else(|| role.to_string(), |l| format!("layer_{l:02}_{role}"));
    let bits = ctx.opts.effective_bits_for(layer, role);
    let (in_b, out_b) = ctx.opts.effective_act_bits_for(role);
    acc.observed_bits.insert(bits);
    if bits == 6 {
        builder.require_w6_planes();
    }

    let (qw, w_rms, layer_method) =
        if let Some((q, rms)) = ctx.ready_codes.load_static(&name, n, k, bits)? {
            (q, rms, QuantMethodTag::Gptq)
        } else {
            let mut w_f32 = read_weight()?;
            if ctx.opts.hadamard_max_block > 1 {
                let hblk = ctx.opts.hadamard_max_block;
                w_f32.par_chunks_mut(k).for_each(|row| {
                    fwht_blocks_inplace(row, hblk);
                });
            }
            let rms = matrix_row_rms(&w_f32, n, k);
            let q = quantize_matrix_strict(&w_f32, n, k, bits, &name, ctx.opts, ctx.calib)?;
            drop(w_f32);
            (q, rms, ctx.method_tag)
        };

    let is_head = role == "lm_head";
    let expected_scales = if is_head { 1 } else { n };
    let calibrated_scales: Option<Vec<f32>> = ctx
        .calib
        .and_then(|c| c.out_scales.get(&name))
        .map(|raw| {
            if raw.len() != expected_scales {
                return Err(err(format!(
                    "{name}: {} output scales for {expected_scales} expected",
                    raw.len()
                )));
            }
            Ok(raw
                .iter()
                .map(|&s| o16_out_step(s, ctx.opts.o16_out_headroom))
                .collect())
        })
        .transpose()?;
    let fallback_out_scale = o16_fallback_step(w_rms, ctx.opts.o16_out_headroom);
    let in_scale = projection_input_scale(bits, in_b);
    let knobs = ctx
        .opts
        .knobs
        .with_act_bits(in_b, out_b)
        .with_o16_headroom_log2(ctx.opts.o16_out_headroom.log2());
    let n_shards = *ctx.static_shards.get(&(layer, role)).ok_or_else(|| {
        err(format!(
            "{name}: missing projection from gpt-oss compile plan"
        ))
    })?;
    let ranges = partition_oc_shards(n, n_shards);
    for (i, &(at, len)) in ranges.iter().enumerate() {
        let shard = if ranges.len() > 1 {
            format!("{name}_s{i}")
        } else {
            name.clone()
        };
        let row_scales = (!is_head)
            .then(|| calibrated_scales.as_deref().map(|s| &s[at..at + len]))
            .flatten();
        let scalar_out = row_scales
            .and_then(|s| s.first().copied())
            .or_else(|| {
                calibrated_scales
                    .as_deref()
                    .and_then(|s| s.first().copied())
            })
            .unwrap_or(fallback_out_scale);
        let n40 = compile_npu40_gemm(&Npu40GemmSpec {
            name: &shard,
            m: 1,
            k,
            n: len,
            bits,
            w_q: &qw.qdata[at * k..(at + len) * k],
            w_scales: &qw.scales[at..at + len],
            bias: None,
            in_scale,
            out_scale: scalar_out,
            out_scales: row_scales,
            n40_version: ctx.opts.n40_version,
            core_mode: ctx.core_mode,
            knobs,
        })?;
        let rep = validate_container(&n40);
        if !rep.is_ok() {
            return Err(err(format!(
                "subgraph '{shard}' failed validation: {:?}",
                rep.errors().collect::<Vec<_>>()
            )));
        }
        let entry = format!("{shard}.n40");
        builder
            .add_n40_subgraph(&entry, &n40.to_bytes())
            .map_err(|e| err(e.to_string()))?;
        acc.total_npu_weight_bytes += ((len * k) as u64 * u64::from(bits)) / 8;
        acc.subgraphs_emitted += 1;
        acc.components.push(ArchComponentRef {
            name: entry,
            role: role.to_string(),
            input_shape: vec![1, k as i64],
            output_shape: vec![1, len as i64],
        });
    }
    let meta_out_scale = calibrated_scales
        .as_deref()
        .and_then(|s| s.first().copied())
        .unwrap_or(fallback_out_scale);
    acc.quant_layers.push(quant_meta(
        name,
        bits,
        k,
        layer_method,
        vec![in_scale, meta_out_scale],
    ));
    Ok(())
}

fn quant_meta(
    name: String,
    bits: u8,
    k: usize,
    method: QuantMethodTag,
    scales: Vec<f32>,
) -> LayerQuantMeta {
    LayerQuantMeta {
        name,
        weight_bits: bits,
        act_bits: 16,
        group_size: 0,
        method,
        scales,
        zero_points: Vec::new(),
        smooth_scales: Vec::new(),
        outlier_channels: Vec::new(),
        w6_planes: (bits == 6).then_some(W6PlanesMeta {
            k: k as u32,
            factor: NPU40_W6_PLANE_FACTOR as u32,
            a16_code_max: NPU40_W6_A16_CODE_MAX as u32,
        }),
    }
}

/// Compile a `gpt-oss` checkpoint into a `.n40pack`. When `ready_dir` is `Some`, weights are
/// loaded from pre-solved codes in that directory; when `None`, the checkpoint's BF16 and MXFP4
/// weights are decoded and quantized directly.
pub fn compile_gpt_oss_to_n40pack<S: GptOssWeightSource>(
    src: &S,
    opts: &CompileLlmOptions,
    ready_dir: Option<&Path>,
    calib: Option<&LlamaCalibData>,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    validate_gpt_oss_plan(src, opts)?.compile_with_ready_dir(calib, ready_dir)
}

fn compile_gpt_oss_pack<S: GptOssWeightSource>(
    plan: GptOssCompilePlan<'_, S>,
    calib: Option<&LlamaCalibData>,
    ready_dir: Option<&Path>,
    strict_codes: bool,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    let ready_codes = plan.check_ready_codes(ready_dir, strict_codes)?;
    validate_gpt_oss_inputs(&plan, calib, &ready_codes)?;

    let GptOssCompilePlan {
        src,
        opts,
        n_layers,
        core_mode,
        static_shards,
    } = plan;
    let cfg = src.config();
    let (h, inter, experts) = (cfg.hidden_size, cfg.intermediate_size, cfg.num_experts);
    let (q_dim, kv_dim, qkv_dim) = (cfg.q_dim(), cfg.kv_dim(), cfg.qkv_dim());
    let (up_k, down_k) = (cfg.up_k(), cfg.down_k());

    let method_tag = match opts.weight_method {
        WeightQuantMethod::MinMax => QuantMethodTag::MinMax,
        WeightQuantMethod::MseClip => QuantMethodTag::Mse,
        WeightQuantMethod::Gptq { .. } => QuantMethodTag::Gptq,
        WeightQuantMethod::SmoothQuant { .. } => {
            return Err(err(
                "gpt-oss does not support --weights smoothquant or --smooth-alpha",
            ));
        }
    };

    let mut builder = N40PackBuilder::new(&cfg.model_name)
        .with_chunk_bytes(opts.chunk_bytes)
        .map_err(|e| err(e.to_string()))?
        .with_compression(opts.compression);
    builder.require_a16_activations();
    let mut acc = CompileAcc {
        subgraphs_emitted: 0,
        host_tensors_emitted: 0,
        total_npu_weight_bytes: 0,
        components: Vec::new(),
        quant_layers: Vec::new(),
        observed_bits: BTreeSet::new(),
    };
    let host = |builder: &mut N40PackBuilder,
                acc: &mut CompileAcc,
                name: &str,
                shape: &[usize],
                data: &[f32]|
     -> Result<()> {
        builder
            .add_host_tensor(
                name,
                HostTensorDtype::Fp32,
                shape.iter().map(|&d| d as u64).collect(),
                &f32_slice_to_le_bytes(data),
            )
            .map_err(|e| err(e.to_string()))?;
        acc.host_tensors_emitted += 1;
        Ok(())
    };

    let ctx = StaticCompileCtx {
        opts,
        ready_codes: &ready_codes,
        calib,
        core_mode,
        static_shards: &static_shards,
        method_tag,
    };

    // Keep the checkpoint's BF16 embeddings directly so outlier values are not degraded by Q8.
    let embed = src.read_tensor_shaped("model.embed_tokens.weight", &[cfg.vocab_size, h])?;
    if embed.iter().any(|v| v.to_bits() & 0xffff != 0) {
        return Err(err("model.embed_tokens.weight is not BF16"));
    }
    let raw: Vec<u8> = embed
        .iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    builder
        .add_host_tensor(
            "embed_tokens",
            HostTensorDtype::Bf16,
            vec![cfg.vocab_size as u64, h as u64],
            &raw,
        )
        .map_err(|e| err(e.to_string()))?;
    acc.host_tensors_emitted += 1;
    drop(embed);

    if opts.hadamard_max_block > 1 {
        builder.require_hadamard_rotation();
        host(
            &mut builder,
            &mut acc,
            "hadamard_max_block",
            &[1],
            &[opts.hadamard_max_block as f32],
        )?;
    }

    for l in 0..n_layers {
        let key = |s: &str| format!("model.layers.{l}.{s}");
        let out = |s: &str| format!("layer_{l:02}_{s}");
        for ln in ["input_layernorm", "post_attention_layernorm"] {
            let w = src.read_tensor_shaped(&key(&format!("{ln}.weight")), &[h])?;
            host(&mut builder, &mut acc, &out(ln), &[h], &w)?;
        }
        let mut qkv_bias = Vec::with_capacity(qkv_dim);
        for (p, dim) in [("q", q_dim), ("k", kv_dim), ("v", kv_dim)] {
            let b = src.read_tensor_shaped(&key(&format!("self_attn.{p}_proj.bias")), &[dim])?;
            qkv_bias.extend(b);
        }
        host(
            &mut builder,
            &mut acc,
            &out("qkv_bias"),
            &[qkv_bias.len()],
            &qkv_bias,
        )?;
        let o_bias = src.read_tensor_shaped(&key("self_attn.o_proj.bias"), &[h])?;
        host(&mut builder, &mut acc, &out("o_bias"), &[h], &o_bias)?;
        let heads = cfg.num_attention_heads;
        let sinks = src.read_tensor_shaped(&key("self_attn.sinks"), &[heads])?;
        host(&mut builder, &mut acc, &out("attn_sinks"), &[heads], &sinks)?;

        compile_static(
            &mut builder,
            &mut acc,
            &ctx,
            Some(l),
            "qkv_proj",
            (h, qkv_dim),
            || {
                let mut w = Vec::with_capacity(qkv_dim * h);
                for (p, dim) in [("q", q_dim), ("k", kv_dim), ("v", kv_dim)] {
                    w.extend(src.read_tensor_shaped(
                        &key(&format!("self_attn.{p}_proj.weight")),
                        &[dim, h],
                    )?);
                }
                Ok(w)
            },
        )?;
        compile_static(
            &mut builder,
            &mut acc,
            &ctx,
            Some(l),
            "o_proj",
            (q_dim, h),
            || src.read_tensor_shaped(&key("self_attn.o_proj.weight"), &[h, q_dim]),
        )?;

        let router = src.read_tensor_shaped(&key("mlp.router.weight"), &[experts, h])?;
        host(
            &mut builder,
            &mut acc,
            &out("moe_router_w"),
            &[experts, h],
            &router,
        )?;
        let router_bias = src.read_tensor_shaped(&key("mlp.router.bias"), &[experts])?;
        host(
            &mut builder,
            &mut acc,
            &out("moe_router_bias"),
            &[experts],
            &router_bias,
        )?;
        let gu_shape = [experts, 2 * inter];
        let gu_bias = src.read_tensor_shaped(&key("mlp.experts.gate_up_proj_bias"), &gu_shape)?;
        let gu_bias = split_gate_up(&gu_bias, experts);
        host(
            &mut builder,
            &mut acc,
            &out("moe_gate_up_bias"),
            &gu_shape,
            &gu_bias,
        )?;
        let dn_shape = [experts, h];
        let dn_bias = src.read_tensor_shaped(&key("mlp.experts.down_proj_bias"), &dn_shape)?;
        host(
            &mut builder,
            &mut acc,
            &out("moe_down_bias"),
            &dn_shape,
            &dn_bias,
        )?;

        let up_bits = opts.effective_bits_for(Some(l), "moe_gate_up_proj");
        let (up_bank, up_unrouted) = compile_moe_expert_bank_padded(
            &mut builder,
            &mut acc,
            l,
            "gate_up",
            "moe_gate_up_proj",
            h,
            up_k,
            2 * inter,
            &vec![up_bits; experts],
            opts,
            calib,
            ready_codes.bank_dir(l, "gate_up"),
            core_mode,
            |eid| src.read_expert_gate_up_f32(l, eid, h),
        )?;
        let dn_bits = opts.effective_bits_for(Some(l), "moe_down_proj");
        let (down_bank, dn_unrouted) = compile_moe_expert_bank_padded(
            &mut builder,
            &mut acc,
            l,
            "down",
            "moe_down_proj",
            inter,
            down_k,
            h,
            &vec![dn_bits; experts],
            opts,
            calib,
            ready_codes.bank_dir(l, "down"),
            core_mode,
            |eid| src.read_expert_down_f32(l, eid, inter),
        )?;

        let routed_method = |bank_tag, unrouted, count| match unrouted {
            0 if ready_codes.bank_dir(l, bank_tag).is_some() => QuantMethodTag::Gptq,
            0 => method_tag,
            n if n == count => QuantMethodTag::Mse,
            _ => QuantMethodTag::Mixed,
        };
        let mut push_bank_quant =
            |bank_tag: &'static str, bank: &MoeBankMeta, unrouted_by_group: &[usize]| {
                let multi = bank.groups.len() > 1;
                for (g_idx, (group, &g_unrouted)) in
                    bank.groups.iter().zip(unrouted_by_group).enumerate()
                {
                    let name = if multi {
                        format!("layer_{l:02}_moe_{bank_tag}_g{g_idx}")
                    } else {
                        format!("layer_{l:02}_moe_{bank_tag}_proj")
                    };
                    acc.quant_layers.push(quant_meta(
                        name,
                        group.bits,
                        bank.k,
                        routed_method(bank_tag, g_unrouted, group.expert_ids.len()),
                        Vec::new(),
                    ));
                }
            };
        push_bank_quant("gate_up", &up_bank, &up_unrouted);
        push_bank_quant("down", &down_bank, &dn_unrouted);

        let meta = MoeLayerMeta {
            version: 1,
            num_experts: experts,
            top_k: cfg.num_experts_per_tok,
            moe_intermediate_size: inter,
            shared_intermediate_size: 0,
            routed_scaling_factor: 1.0,
            norm_topk_prob: true,
            scoring: "softmax_top_k".into(),
            activation: serde_json::json!({
                "kind": "clamped_glu", "alpha": GLU_ALPHA, "limit": GLU_LIMIT,
            }),
            up_bank,
            down_bank,
        };
        let meta = serde_json::to_vec_pretty(&meta)
            .map_err(|e| err(format!("serializing MoE meta: {e}")))?;
        builder
            .add_config(out("moe_meta.json"), &meta)
            .map_err(|e| err(e.to_string()))?;
        eprintln!("  [gpt-oss] layer {l} compiled");
    }

    let norm = src.read_tensor_shaped("model.norm.weight", &[h])?;
    host(&mut builder, &mut acc, "final_norm", &[h], &norm)?;
    compile_static(
        &mut builder,
        &mut acc,
        &ctx,
        None,
        "lm_head",
        (h, cfg.vocab_size),
        || src.read_tensor_shaped("lm_head.weight", &[cfg.vocab_size, h]),
    )?;

    let tok = src
        .read_optional_file("tokenizer.json")?
        .ok_or_else(|| err("tokenizer.json is missing"))?;
    builder
        .add_tokenizer("tokenizer.json", &tok)
        .map_err(|e| err(e.to_string()))?;
    for name in [
        "config.json",
        "generation_config.json",
        "chat_template.jinja",
    ] {
        if let Some(raw) = src.read_optional_file(name)? {
            builder
                .add_config(name, &raw)
                .map_err(|e| err(e.to_string()))?;
        }
    }

    let mut arch = XyloArch::new(ArchFamily::GptOss);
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
    arch.rms_norm_eps = Some(cfg.rms_norm_eps);
    arch.eos_token_ids = cfg.eos_token_ids.clone();
    arch.num_experts = Some(experts as u32);
    arch.num_experts_per_tok = Some(cfg.num_experts_per_tok as u32);
    arch.components = acc.components;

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
            scheme: QuantScheme::MixedBit,
            default_weight_bits: opts.bits,
            default_act_bits: 16,
            default_group_size: 0,
            layers: acc.quant_layers,
            gptq_prior: None,
            imatrix: None,
            bits_map: opts.bits_map_meta.clone(),
        }),
        ..XyloExt::default()
    };
    let pack = builder
        .with_xylo_ext(xylo_ext)
        .build_bytes()
        .map_err(|e| err(e.to_string()))?;
    let summary = CompileLlmSummary {
        model_name: cfg.model_name.clone(),
        layers_compiled: n_layers,
        subgraphs_emitted: acc.subgraphs_emitted,
        host_tensors_emitted: acc.host_tensors_emitted,
        total_npu_weight_bytes: acc.total_npu_weight_bytes,
        n40pack_bytes: pack.len(),
        bits: opts.bits,
        lm_head_bits: opts.lm_head_bits,
    };
    ready_codes.report_fallbacks();
    Ok((pack, summary))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::io::{BufWriter, Write};
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    use n40c_ext::{EntryKind, N40PackReader, N40PackValidator};
    use n40c_target::Npu40GemmIsaKnobs;
    use serde_json::json;

    use super::*;
    use crate::llm::{bf16_to_f32, parse_bits_map};
    use crate::qwen4_moe::load_qwen4_ready_out_scales;

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let id = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let name = format!("n40c-gpt-oss-{tag}-{}-{id}", std::process::id());
            let dir = std::env::temp_dir().join(name);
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

    fn synthetic_config(num_hidden_layers: usize) -> GptOssConfig {
        GptOssConfig {
            model_name: "synthetic-gpt-oss".to_string(),
            hidden_size: 256,
            intermediate_size: 256,
            num_hidden_layers,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            num_experts: 2,
            num_experts_per_tok: 1,
            vocab_size: 256,
            max_position_embeddings: 4096,
            rope_theta: 150_000.0,
            rms_norm_eps: 1e-5,
            eos_token_ids: vec![200_002],
        }
    }

    fn config_to_hf_json(cfg: &GptOssConfig) -> Value {
        json!({
            "model_type": "gpt_oss",
            "hidden_size": cfg.hidden_size,
            "intermediate_size": cfg.intermediate_size,
            "num_hidden_layers": cfg.num_hidden_layers,
            "num_attention_heads": cfg.num_attention_heads,
            "num_key_value_heads": cfg.num_key_value_heads,
            "head_dim": cfg.head_dim,
            "num_local_experts": cfg.num_experts,
            "num_experts_per_tok": cfg.num_experts_per_tok,
            "vocab_size": cfg.vocab_size,
            "max_position_embeddings": cfg.max_position_embeddings,
            "rope_theta": cfg.rope_theta,
            "rms_norm_eps": cfg.rms_norm_eps,
            "eos_token_id": cfg.eos_token_ids,
            "hidden_act": "silu",
            "attention_bias": true,
            "tie_word_embeddings": false,
            "swiglu_limit": GLU_LIMIT,
            "quantization_config": { "quant_method": "mxfp4" }
        })
    }

    struct SyntheticGptOssModel {
        config: GptOssConfig,
        float_tensors: BTreeMap<String, (String, Vec<usize>, Vec<f32>)>,
        u8_tensors: BTreeMap<String, (Vec<usize>, Vec<u8>)>,
        files: BTreeMap<String, Vec<u8>>,
    }

    impl SyntheticGptOssModel {
        fn generate(config: GptOssConfig, weight_dot_blocks: bool) -> Self {
            let mut st = 0x517c_c1b7_2722_0a95u64;
            let mut next_bf16 = || -> f32 {
                st = st
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = ((st >> 40) as f32) / ((1u32 << 24) as f32) - 0.5;
                bf16_to_f32((u.to_bits() >> 16) as u16)
            };
            let mut make_f = |shape: Vec<usize>, scale: f32| -> (String, Vec<usize>, Vec<f32>) {
                let n: usize = shape.iter().product();
                let data: Vec<f32> = (0..n)
                    .map(|_| {
                        let v = next_bf16() * scale;
                        bf16_to_f32((v.to_bits() >> 16) as u16)
                    })
                    .collect();
                ("BF16".to_string(), shape, data)
            };

            let h = config.hidden_size;
            let inter = config.intermediate_size;
            let q_dim = config.q_dim();
            let kv_dim = config.kv_dim();
            let heads = config.num_attention_heads;
            let experts = config.num_experts;

            let mut float_tensors = BTreeMap::new();
            let mut u8_tensors = BTreeMap::new();
            float_tensors.insert(
                "model.embed_tokens.weight".into(),
                make_f(vec![config.vocab_size, h], 0.25),
            );
            float_tensors.insert("model.norm.weight".into(), make_f(vec![h], 1.0));
            float_tensors.insert(
                "lm_head.weight".into(),
                make_f(vec![config.vocab_size, h], 0.2),
            );

            for l in 0..config.num_hidden_layers {
                let key = |s: &str| format!("model.layers.{l}.{s}");
                float_tensors.insert(key("input_layernorm.weight"), make_f(vec![h], 1.0));
                float_tensors.insert(key("post_attention_layernorm.weight"), make_f(vec![h], 1.0));
                float_tensors.insert(key("self_attn.q_proj.weight"), make_f(vec![q_dim, h], 0.2));
                float_tensors.insert(key("self_attn.q_proj.bias"), make_f(vec![q_dim], 0.05));
                float_tensors.insert(key("self_attn.k_proj.weight"), make_f(vec![kv_dim, h], 0.2));
                float_tensors.insert(key("self_attn.k_proj.bias"), make_f(vec![kv_dim], 0.05));
                float_tensors.insert(key("self_attn.v_proj.weight"), make_f(vec![kv_dim, h], 0.2));
                float_tensors.insert(key("self_attn.v_proj.bias"), make_f(vec![kv_dim], 0.05));
                float_tensors.insert(key("self_attn.o_proj.weight"), make_f(vec![h, q_dim], 0.2));
                float_tensors.insert(key("self_attn.o_proj.bias"), make_f(vec![h], 0.05));
                float_tensors.insert(key("self_attn.sinks"), make_f(vec![heads], 0.5));
                float_tensors.insert(key("mlp.router.weight"), make_f(vec![experts, h], 0.2));
                float_tensors.insert(key("mlp.router.bias"), make_f(vec![experts], 0.05));
                float_tensors.insert(
                    key("mlp.experts.gate_up_proj_bias"),
                    make_f(vec![experts, 2 * inter], 0.05),
                );
                float_tensors.insert(
                    key("mlp.experts.down_proj_bias"),
                    make_f(vec![experts, h], 0.05),
                );

                for (proj, oc, ic) in [("gate_up_proj", 2 * inter, h), ("down_proj", h, inter)] {
                    let bpr = ic / MXFP4_BLOCK_VALUES;
                    let (b_key, s_key) = if weight_dot_blocks {
                        (
                            key(&format!("mlp.experts.{proj}.weight.blocks")),
                            key(&format!("mlp.experts.{proj}.weight.scales")),
                        )
                    } else {
                        (
                            key(&format!("mlp.experts.{proj}_blocks")),
                            key(&format!("mlp.experts.{proj}_scales")),
                        )
                    };
                    let n_blocks = experts * oc * bpr;
                    let mut blocks = vec![0u8; n_blocks * MXFP4_BLOCK_BYTES];
                    for (i, byte) in blocks.iter_mut().enumerate() {
                        *byte = (((i * 7 + l * 3 + 1) & 0x0f) as u8)
                            | ((((i * 11 + 5) & 0x0f) as u8) << 4);
                    }
                    let scales = vec![123u8; n_blocks];
                    u8_tensors.insert(b_key, (vec![experts, oc, bpr, MXFP4_BLOCK_BYTES], blocks));
                    u8_tensors.insert(s_key, (vec![experts, oc, bpr], scales));
                }
            }

            let mut files = BTreeMap::new();
            files.insert("tokenizer.json".into(), b"{}".to_vec());
            files.insert(
                "config.json".into(),
                serde_json::to_vec(&config_to_hf_json(&config)).unwrap(),
            );
            Self {
                config,
                float_tensors,
                u8_tensors,
                files,
            }
        }

        fn write_safetensors_dir(&self, dir: &Path) {
            std::fs::write(dir.join("config.json"), &self.files["config.json"]).unwrap();
            std::fs::write(dir.join("tokenizer.json"), &self.files["tokenizer.json"]).unwrap();
            let mut header = BTreeMap::new();
            let mut payload = Vec::new();
            for (name, (dtype, shape, data)) in &self.float_tensors {
                let start = payload.len();
                match dtype.as_str() {
                    "BF16" => {
                        for &v in data {
                            payload.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
                        }
                    }
                    _ => payload.extend_from_slice(&f32_slice_to_le_bytes(data)),
                }
                header.insert(
                    name.clone(),
                    json!({"shape": shape, "dtype": dtype, "data_offsets": [start, payload.len()]}),
                );
            }
            for (name, (shape, data)) in &self.u8_tensors {
                let start = payload.len();
                payload.extend_from_slice(data);
                header.insert(
                    name.clone(),
                    json!({"shape": shape, "dtype": "U8", "data_offsets": [start, payload.len()]}),
                );
            }
            let mut hdr_bytes = serde_json::to_vec(&header).unwrap();
            hdr_bytes.resize(hdr_bytes.len().next_multiple_of(8), b' ');
            let mut f = BufWriter::new(File::create(dir.join("model.safetensors")).unwrap());
            f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
                .unwrap();
            f.write_all(&hdr_bytes).unwrap();
            f.write_all(&payload).unwrap();
            f.flush().unwrap();
        }
    }

    impl GptOssWeightSource for SyntheticGptOssModel {
        fn config(&self) -> &GptOssConfig {
            &self.config
        }

        fn tensor_shape(&self, name: &str) -> Option<&[usize]> {
            self.float_tensors
                .get(name)
                .map(|(_, s, _)| s.as_slice())
                .or_else(|| self.u8_tensors.get(name).map(|(s, _)| s.as_slice()))
        }

        fn tensor_dtype(&self, name: &str) -> Option<&str> {
            self.float_tensors
                .get(name)
                .map(|(d, _, _)| d.as_str())
                .or_else(|| self.u8_tensors.contains_key(name).then_some("U8"))
        }

        fn tensor_names(&self) -> Vec<&str> {
            self.float_tensors
                .keys()
                .chain(self.u8_tensors.keys())
                .map(String::as_str)
                .collect()
        }

        fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
            self.float_tensors
                .get(name)
                .map(|(_, s, d)| (s.clone(), d.clone()))
                .ok_or_else(|| err(format!("synthetic float tensor '{name}' missing")))
        }

        fn read_tensor_u8(&self, name: &str) -> Result<(Vec<usize>, Vec<u8>)> {
            self.u8_tensors
                .get(name)
                .cloned()
                .ok_or_else(|| err(format!("synthetic u8 tensor '{name}' missing")))
        }

        fn read_optional_file(&self, filename: &str) -> Result<Option<Vec<u8>>> {
            Ok(self.files.get(filename).cloned())
        }
    }

    struct CountingSource {
        inner: SyntheticGptOssModel,
        reads: AtomicUsize,
    }

    impl GptOssWeightSource for CountingSource {
        fn config(&self) -> &GptOssConfig {
            self.inner.config()
        }

        fn tensor_shape(&self, name: &str) -> Option<&[usize]> {
            self.inner.tensor_shape(name)
        }

        fn tensor_dtype(&self, name: &str) -> Option<&str> {
            self.inner.tensor_dtype(name)
        }

        fn tensor_names(&self) -> Vec<&str> {
            self.inner.tensor_names()
        }

        fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            self.inner.read_tensor_f32(name)
        }

        fn read_tensor_u8(&self, name: &str) -> Result<(Vec<usize>, Vec<u8>)> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            self.inner.read_tensor_u8(name)
        }

        fn read_optional_file(&self, filename: &str) -> Result<Option<Vec<u8>>> {
            self.inner.read_optional_file(filename)
        }
    }

    fn a16_global8_opts(bits: u8, lm_head_bits: u8) -> CompileLlmOptions {
        CompileLlmOptions {
            bits,
            lm_head_bits,
            weight_method: WeightQuantMethod::MinMax,
            core_mode: CoreMode::Global8,
            n40_version: 8,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..Default::default()
        }
    }

    #[test]
    fn gate_and_up_rows_are_split_per_expert() {
        let got = split_gate_up(&[1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0], 2);
        assert_eq!(got, [1.0, 2.0, -1.0, -2.0, 3.0, 4.0, -3.0, -4.0]);
    }

    #[test]
    fn config_refuses_what_the_pack_cannot_say() {
        let good = r#"{"model_type":"gpt_oss","hidden_size":2880,"intermediate_size":2880,
            "num_hidden_layers":24,"num_attention_heads":64,"num_key_value_heads":8,"head_dim":64,
            "num_local_experts":32,"num_experts_per_tok":4,"vocab_size":201088,
            "max_position_embeddings":131072,"rope_theta":150000,"rms_norm_eps":1e-05,
            "eos_token_id":200002,"hidden_act":"silu","attention_bias":true,
            "tie_word_embeddings":false,"swiglu_limit":7.0}"#;
        let cfg = GptOssConfig::from_hf_config_str(good, "gpt-oss-20b").unwrap();
        assert_eq!(
            (cfg.q_dim(), cfg.kv_dim(), cfg.qkv_dim()),
            (4096, 512, 5120)
        );
        assert_eq!((cfg.up_k(), cfg.down_k()), (2944, 2944));
        assert_eq!(cfg.eos_token_ids, vec![200_002]);

        let multi_eos = good.replace(
            "\"eos_token_id\":200002",
            "\"eos_token_id\":[200002,199999,200002]",
        );
        let cfg_multi = GptOssConfig::from_hf_config_str(&multi_eos, "gpt-oss-20b").unwrap();
        assert_eq!(cfg_multi.eos_token_ids, vec![200_002, 199_999]);

        for (from, to) in [
            ("\"model_type\":\"gpt_oss\"", "\"model_type\":\"llama\""),
            ("\"swiglu_limit\":7.0", "\"swiglu_limit\":6.0"),
            ("\"swiglu_limit\":7.0", "\"swiglu_limit\":\"7.0\""),
            ("\"attention_bias\":true", "\"attention_bias\":false"),
            (
                "\"tie_word_embeddings\":false",
                "\"tie_word_embeddings\":true",
            ),
            ("\"num_experts_per_tok\":4", "\"num_experts_per_tok\":33"),
            ("\"head_dim\":64", "\"head_dim\":0"),
            ("\"head_dim\":64", "\"head_dim\":63"),
            ("\"rope_theta\":150000", "\"rope_theta\":0"),
            ("\"rms_norm_eps\":1e-05", "\"rms_norm_eps\":-1e-05"),
            ("\"eos_token_id\":200002", "\"eos_token_id\":\"bad\""),
            (
                "\"swiglu_limit\":7.0",
                "\"swiglu_limit\":7.0,\"quantization_config\":{\"quant_method\":\"fp8\"}",
            ),
            (
                "\"swiglu_limit\":7.0",
                "\"swiglu_limit\":7.0,\"experts_per_token\":2",
            ),
            ("\"hidden_size\":2880", "\"hidden_size\":4294967295"),
        ] {
            let bad = good.replace(from, to);
            assert!(GptOssConfig::from_hf_config_str(&bad, "x").is_err(), "{to}");
        }
    }

    #[test]
    fn mxfp4_decoder_matches_hand_worked_block_and_rejects_bad_exponent() {
        // Pack all 16 E2M1 nibbles twice (low nibble first) with scale_exp = 125 (2^-2 = 0.25).
        // Byte j holds low nibble (2*j mod 16) and high nibble ((2*j + 1) mod 16).
        let block: [u8; 16] = [
            0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe, 0x01, 0x23, 0x45, 0x67, 0x89, 0xab,
            0xcd, 0xef,
        ];
        let mut out = [0.0f32; 32];
        decode_mxfp4_block(&block, 125, &mut out).unwrap();
        let expected: [f32; 32] = [
            // Bytes 0..4: positive nibbles 0..8 times 0.25
            0.0, 0.125, 0.25, 0.375, 0.5, 0.75, 1.0, 1.5,
            // Bytes 4..8: negative nibbles 8..16 times 0.25
            -0.0, -0.125, -0.25, -0.375, -0.5, -0.75, -1.0, -1.5,
            // Bytes 8..12: swapped positive nibbles times 0.25
            0.125, 0.0, 0.375, 0.25, 0.75, 0.5, 1.5, 1.0,
            // Bytes 12..16: swapped negative nibbles times 0.25
            -0.125, -0.0, -0.375, -0.25, -0.75, -0.5, -1.5, -1.0,
        ];
        for (i, (&got, &want)) in out.iter().zip(expected.iter()).enumerate() {
            assert_eq!(got.to_bits(), want.to_bits(), "lane {i}: {got} != {want}");
        }

        // Subnormal scale_exp = 0 represents 2^-127 exactly.
        let mut sub_out = [0.0f32; 32];
        let mut sub_blk = [0u8; 16];
        sub_blk[0] = 0x21; // lo = +0.5 -> 2^-128, hi = +1.0 -> 2^-127
        sub_blk[1] = 0xe6; // lo = +4.0 -> 2^-125, hi = -4.0 -> -2^-125
        decode_mxfp4_block(&sub_blk, 0, &mut sub_out).unwrap();
        assert_eq!(sub_out[0].to_bits(), 1 << 21);
        assert_eq!(sub_out[1].to_bits(), 1 << 22);
        assert_eq!(sub_out[2].to_bits(), 2 << 23);
        assert_eq!(sub_out[3].to_bits(), (1 << 31) | (2 << 23));

        // Reserved NaN exponent 255 and f32 overflow at exponent 254 must fail.
        let err = decode_mxfp4_block(&block, 255, &mut out).unwrap_err();
        assert!(err.to_string().contains("255"), "{err}");
        let mut ovf_blk = [0u8; 16];
        ovf_blk[0] = 0x07; // 6.0 * 2^127 overflows f32
        let err = decode_mxfp4_block(&ovf_blk, 254, &mut out).unwrap_err();
        assert!(err.to_string().contains("overflow"), "{err}");

        // Matrix decode de-interleaves gate/up rows and pads non-128 widths with zeros.
        // 4 interleaved rows (gate0, up0, gate1, up1), ic = 64 (2 blocks/row), padded_k = 128.
        let mut mat_blocks = vec![0u8; 4 * 2 * 16];
        let mat_scales = vec![127u8; 4 * 2]; // scale = 1.0
        mat_blocks[0] = 0x02; // row 0 (gate 0), col 0 = +1.0
        mat_blocks[32] = 0x0a; // row 1 (up 0), col 0 = -1.0
        mat_blocks[64] = 0x04; // row 2 (gate 1), col 0 = +2.0
        mat_blocks[96 + 16] = 0x0c; // row 3 (up 1), col 32 = -2.0
        let decoded =
            decode_mxfp4_matrix(&mat_blocks, &mat_scales, 4, 64, 128, true, "gu").unwrap();
        assert_eq!(decoded.len(), 4 * 128);
        assert_eq!(decoded[0], 1.0); // gate 0, col 0
        assert_eq!(decoded[128], 2.0); // gate 1, col 0
        assert_eq!(decoded[2 * 128], -1.0); // up 0, col 0
        assert_eq!(decoded[3 * 128 + 32], -2.0); // up 1, col 32
        for r in 0..4 {
            assert!(
                decoded[r * 128 + 64..(r + 1) * 128]
                    .iter()
                    .all(|&v| v == 0.0)
            );
        }
    }

    #[test]
    fn prompt_programs_are_added_to_a_finished_pack() {
        use crate::prompt_programs::{PromptRows, Reproduced, add_prompt_programs};

        n40c_sim::vm::rule5::allow_unproven_replays_in_tests();
        let tmp = TempDir::new("prompt-programs");
        let syn = SyntheticGptOssModel::generate(synthetic_config(2), false);
        let mut opts = a16_global8_opts(8, 8);
        opts.allow_uncalibrated_a16 = true;
        opts.bits_map = parse_bits_map(
            r#"{"rules": [{"layers": "*", "role": "moe_gate_up_proj", "bits": 6},
                          {"layers": "*", "role": "moe_down_proj", "bits": 6}]}"#,
            2,
        )
        .unwrap();
        let (pack, _) = compile_gpt_oss_to_n40pack(&syn, &opts, None, None).unwrap();
        let (input, output) = (
            tmp.path().join("in.n40pack"),
            tmp.path().join("out.n40pack"),
        );
        std::fs::write(&input, &pack).unwrap();
        let rows = PromptRows {
            dense: vec![64],
            expert: vec![4, 8],
        };
        let added = add_prompt_programs(&input, Some(&output), &rows, true).unwrap();
        let summary: Vec<_> = added
            .iter()
            .map(|a| {
                let rows: Vec<_> = a.programs.iter().map(|p| p.rows).collect();
                (a.role.as_str(), a.shape.bits, a.entries.len(), rows)
            })
            .collect();
        assert_eq!(
            summary,
            [
                ("qkv_proj", 8, 2, vec![64]),
                ("o_proj", 8, 2, vec![64]),
                ("moe_gate_up_proj", 6, 2, vec![4, 8]),
                ("moe_down_proj", 6, 2, vec![4, 8]),
            ]
        );
        assert!(
            added
                .iter()
                .all(|a| a.reproduced == Reproduced::Bytes && a.compared > 0)
        );

        let raw = std::fs::read(&output).unwrap();
        let (old, new) = (
            N40PackReader::parse(&pack).unwrap(),
            N40PackReader::parse(&raw).unwrap(),
        );
        for feature in ["batched_gemm_v1", "variant_io_v1"] {
            assert!(new.manifest.required_features.iter().any(|f| f == feature));
        }
        let changed: BTreeSet<_> = old
            .manifest
            .entries
            .iter()
            .filter(|e| old.read_entry(&e.name).unwrap() != new.read_entry(&e.name).unwrap())
            .map(|e| &e.name)
            .collect();
        assert_eq!(changed, added.iter().flat_map(|a| &a.entries).collect());
        // Nothing but the result stays behind.
        assert_eq!(std::fs::read_dir(tmp.path()).unwrap().count(), 2);

        let error = add_prompt_programs(&input, Some(&output), &rows, false).unwrap_err();
        assert!(error.to_string().contains("already exists"), "{error}");
        let error = add_prompt_programs(&output, None, &rows, false).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("layer_00_qkv_proj.n40: the projection already has prompt programs"),
            "{error}"
        );
    }

    #[test]
    fn safetensors_dir_compiles_mxfp4_checkpoint_in_both_naming_styles() {
        let mut packs = Vec::new();
        for (tag, weight_dot_blocks) in [("underscore", false), ("weight-dot", true)] {
            let tmp = TempDir::new(tag);
            let syn = SyntheticGptOssModel::generate(synthetic_config(1), weight_dot_blocks);
            syn.write_safetensors_dir(tmp.path());
            assert!(is_gpt_oss_config_json(&tmp.path().join("config.json")));

            let src = GptOssSafetensorsDir::open(tmp.path(), "synthetic-gpt-oss").unwrap();
            let mut opts = a16_global8_opts(4, 8);
            // Without calibration data, uncalibrated A16 must be explicitly opted into.
            let err = compile_gpt_oss_to_n40pack(&src, &opts, None, None).unwrap_err();
            assert!(
                err.to_string().contains("--allow-uncalibrated-a16"),
                "{err}"
            );

            opts.allow_uncalibrated_a16 = true;
            let (pack, summary) = compile_gpt_oss_to_n40pack(&src, &opts, None, None).unwrap();
            assert_eq!(summary.layers_compiled, 1);
            let reader = N40PackReader::parse(&pack).unwrap();
            N40PackValidator::verify_all(&reader).unwrap();
            let arch = reader.manifest.xylo_ext.xylo_arch.as_ref().unwrap();
            assert_eq!(arch.family, ArchFamily::GptOss);
            assert_eq!(arch.num_experts, Some(2));
            assert_eq!(arch.num_experts_per_tok, Some(1));
            let emb = reader.manifest.find_entry("embed_tokens").unwrap();
            assert_eq!(emb.dtype, Some(HostTensorDtype::Bf16));
            for required in [
                "layer_00_input_layernorm",
                "layer_00_post_attention_layernorm",
                "layer_00_qkv_bias",
                "layer_00_o_bias",
                "layer_00_attn_sinks",
                "layer_00_qkv_proj.n40",
                "layer_00_o_proj.n40",
                "layer_00_moe_router_w",
                "layer_00_moe_router_bias",
                "layer_00_moe_gate_up_bias",
                "layer_00_moe_down_bias",
                "layer_00_moe_meta.json",
                "final_norm",
                "lm_head.n40",
                "tokenizer.json",
                "config.json",
            ] {
                assert!(
                    reader.manifest.find_entry(required).is_some(),
                    "missing entry '{required}'"
                );
            }
            let meta: MoeLayerMeta =
                serde_json::from_slice(&reader.read_entry("layer_00_moe_meta.json").unwrap())
                    .unwrap();
            assert_eq!(meta.up_bank.k, 256);
            assert_eq!(meta.up_bank.n, 512);
            assert_eq!(meta.down_bank.k, 256);
            assert_eq!(meta.down_bank.n, 256);
            assert_eq!(meta.scoring, "softmax_top_k");
            assert_eq!(meta.activation["kind"], "clamped_glu");
            packs.push(pack);
        }
        assert_eq!(packs[0], packs[1]);
    }

    #[test]
    fn expert_rotation_uses_the_width_before_padding() {
        // 192 inputs are padded to 256. Blocks of 64 and of 256 both rotate 192 inputs by 64.
        let mut cfg = synthetic_config(1);
        (cfg.hidden_size, cfg.intermediate_size) = (192, 192);
        assert_eq!((cfg.up_k(), cfg.down_k()), (256, 256));
        let src = SyntheticGptOssModel::generate(cfg, false);
        let banks = [64, 256, 0].map(|hadamard_max_block| {
            let opts = CompileLlmOptions {
                allow_uncalibrated_a16: true,
                hadamard_max_block,
                ..a16_global8_opts(8, 8)
            };
            let (pack, _) = compile_gpt_oss_to_n40pack(&src, &opts, None, None).unwrap();
            let reader = N40PackReader::parse(&pack).unwrap();
            let names = reader.manifest.entries.iter().map(|e| e.name.clone());
            names
                .filter(|name| name.starts_with("layer_00_moe_") && !name.ends_with(".json"))
                .map(|name| (reader.read_entry(&name).unwrap(), name))
                .collect::<Vec<_>>()
        });
        assert!(banks[0].len() > 6);
        assert!(banks[0] == banks[1]);
        assert!(banks[0] != banks[2]);
    }

    #[test]
    fn safetensors_dir_rejects_truncated_file() {
        let tmp = TempDir::new("truncated");
        let syn = SyntheticGptOssModel::generate(synthetic_config(1), false);
        syn.write_safetensors_dir(tmp.path());
        let st_path = tmp.path().join("model.safetensors");
        let mut raw = std::fs::read(&st_path).unwrap();
        raw.pop();
        std::fs::write(&st_path, &raw).unwrap();

        let err = GptOssSafetensorsDir::open(tmp.path(), "synthetic-gpt-oss")
            .err()
            .expect("truncated safetensors must fail");
        assert!(err.to_string().contains("truncated"), "{err}");
    }

    #[test]
    fn ready_codes_compile_and_reject_invalid_files_before_reading_weights() {
        let tmp = TempDir::new("ready-codes");
        let ready = tmp.path();
        let static_dir = ready.join("static");
        std::fs::create_dir_all(&static_dir).unwrap();

        let cfg = synthetic_config(1);
        let model = SyntheticGptOssModel::generate(cfg.clone(), false);
        let counting = CountingSource {
            inner: model,
            reads: AtomicUsize::new(0),
        };

        let make_blob = |oc: usize, ic: usize, bits: u8| -> Vec<u8> {
            let code_bytes = match bits {
                4 => oc * ic / 2,
                6 | 8 => oc * ic,
                _ => unreachable!(),
            };
            let mut blob = vec![0u8; code_bytes + oc * 4];
            for r in 0..oc {
                blob[code_bytes + r * 4..code_bytes + (r + 1) * 4]
                    .copy_from_slice(&0.05f32.to_le_bytes());
            }
            blob
        };
        let write_static = |name: &str, oc: usize, ic: usize, bits: u8| {
            std::fs::write(
                static_dir.join(format!("{name}.json")),
                serde_json::to_vec(&json!({"oc": oc, "ic": ic, "bits": bits})).unwrap(),
            )
            .unwrap();
            std::fs::write(
                static_dir.join(format!("{name}.q")),
                make_blob(oc, ic, bits),
            )
            .unwrap();
        };
        let write_bank = |tag: &str, oc: usize, ic: usize, bits: u8, n_experts: usize| {
            let single = make_blob(oc, ic, bits);
            let mut q_all = Vec::with_capacity(single.len() * n_experts);
            let mut experts = Vec::with_capacity(n_experts);
            for eid in 0..n_experts {
                experts.push(json!({"offset": (eid * single.len()) as u64, "bits": bits}));
                q_all.extend_from_slice(&single);
            }
            std::fs::write(
                ready.join(format!("layer_00_{tag}.json")),
                serde_json::to_vec(&json!({"oc": oc, "ic": ic, "experts": experts})).unwrap(),
            )
            .unwrap();
            std::fs::write(ready.join(format!("layer_00_{tag}.q")), &q_all).unwrap();
        };

        write_static("layer_00_qkv_proj", cfg.qkv_dim(), cfg.hidden_size, 8);
        write_static("layer_00_o_proj", cfg.hidden_size, cfg.q_dim(), 8);
        write_static("lm_head", cfg.vocab_size, cfg.hidden_size, 8);
        write_bank(
            "gate_up",
            2 * cfg.intermediate_size,
            cfg.up_k(),
            6,
            cfg.num_experts,
        );
        write_bank("down", cfg.hidden_size, cfg.down_k(), 6, cfg.num_experts);

        // Write Q4OS out_scales.bin and load through the shared loader.
        let scale_entries: Vec<(String, usize)> = vec![
            ("layer_00_qkv_proj".into(), cfg.qkv_dim()),
            ("layer_00_o_proj".into(), cfg.hidden_size),
            ("lm_head".into(), 1),
            (
                "layer_00_moe_e000_gate_up".into(),
                2 * cfg.intermediate_size,
            ),
            (
                "layer_00_moe_e001_gate_up".into(),
                2 * cfg.intermediate_size,
            ),
            ("layer_00_moe_e000_down".into(), cfg.hidden_size),
            ("layer_00_moe_e001_down".into(), cfg.hidden_size),
        ];
        let mut os_buf = Vec::new();
        os_buf.extend_from_slice(b"Q4OS");
        os_buf.extend_from_slice(&1u32.to_le_bytes());
        os_buf.extend_from_slice(&(scale_entries.len() as u32).to_le_bytes());
        for (key, len) in &scale_entries {
            os_buf.extend_from_slice(&(key.len() as u32).to_le_bytes());
            os_buf.extend_from_slice(key.as_bytes());
            os_buf.extend_from_slice(&(*len as u32).to_le_bytes());
            for _ in 0..*len {
                os_buf.extend_from_slice(&0.02f32.to_le_bytes());
            }
        }
        std::fs::write(ready.join("out_scales.bin"), &os_buf).unwrap();
        let calib = load_qwen4_ready_out_scales(ready).unwrap().unwrap();

        let mut opts = a16_global8_opts(6, 8);
        opts.mixed_w8_projs = BTreeSet::from(["qkv_proj".to_string(), "o_proj".to_string()]);
        let (pack, summary) =
            compile_gpt_oss_to_n40pack(&counting, &opts, Some(ready), Some(&calib)).unwrap();
        assert_eq!(summary.layers_compiled, 1);
        let reader = N40PackReader::parse(&pack).unwrap();
        N40PackValidator::verify_all(&reader).unwrap();
        assert!(
            reader
                .manifest
                .required_features
                .iter()
                .any(|f| f == n40c_ext::FEATURE_W6_PLANES_V1)
        );
        let q = reader.manifest.xylo_ext.xylo_quant.as_ref().unwrap();
        assert!(q.layers.iter().all(|l| l.method == QuantMethodTag::Gptq));
        assert_eq!(
            reader
                .manifest
                .find_entry("layer_00_qkv_proj.n40")
                .unwrap()
                .kind,
            EntryKind::N40Subgraph
        );

        // Missing out_scales entry must fail before reading any weight tensor.
        let mut missing_scale = calib.clone();
        missing_scale.out_scales.remove("layer_00_moe_e001_down");
        counting.reads.store(0, Ordering::Relaxed);
        let err = compile_gpt_oss_to_n40pack(&counting, &opts, Some(ready), Some(&missing_scale))
            .unwrap_err();
        assert!(err.to_string().contains("layer_00_moe_e001_down"), "{err}");
        assert_eq!(counting.reads.load(Ordering::Relaxed), 0);

        // Wrong static width must fail before reading any weight tensor.
        write_static("lm_head", cfg.vocab_size, cfg.hidden_size, 4);
        counting.reads.store(0, Ordering::Relaxed);
        let err =
            compile_gpt_oss_to_n40pack(&counting, &opts, Some(ready), Some(&calib)).unwrap_err();
        assert!(err.to_string().contains("lm_head"), "{err}");
        assert_eq!(counting.reads.load(Ordering::Relaxed), 0);
        write_static("lm_head", cfg.vocab_size, cfg.hidden_size, 8);

        // Truncated static .q file must fail before reading any weight tensor.
        let q_path = static_dir.join("layer_00_o_proj.q");
        let mut q_raw = std::fs::read(&q_path).unwrap();
        q_raw.pop();
        std::fs::write(&q_path, &q_raw).unwrap();
        counting.reads.store(0, Ordering::Relaxed);
        let err =
            compile_gpt_oss_to_n40pack(&counting, &opts, Some(ready), Some(&calib)).unwrap_err();
        assert!(err.to_string().contains("layer_00_o_proj"), "{err}");
        assert_eq!(counting.reads.load(Ordering::Relaxed), 0);
        write_static("layer_00_o_proj", cfg.hidden_size, cfg.q_dim(), 8);

        // Superfluous expert entry in expert bank must fail before reading weights.
        write_bank(
            "down",
            cfg.hidden_size,
            cfg.down_k(),
            6,
            cfg.num_experts + 1,
        );
        counting.reads.store(0, Ordering::Relaxed);
        let err =
            compile_gpt_oss_to_n40pack(&counting, &opts, Some(ready), Some(&calib)).unwrap_err();
        assert!(err.to_string().contains("layer_00_down"), "{err}");
        assert_eq!(counting.reads.load(Ordering::Relaxed), 0);
        write_bank("down", cfg.hidden_size, cfg.down_k(), 6, cfg.num_experts);

        // Missing static blob and bank index must both be counted before reading weights.
        std::fs::remove_file(static_dir.join("lm_head.q")).unwrap();
        std::fs::remove_file(ready.join("layer_00_down.json")).unwrap();
        counting.reads.store(0, Ordering::Relaxed);
        let err =
            compile_gpt_oss_to_n40pack(&counting, &opts, Some(ready), Some(&calib)).unwrap_err();
        assert!(
            err.to_string()
                .contains("2 required ready-code file(s) missing"),
            "{err}"
        );
        assert!(err.to_string().contains("static/lm_head.q"), "{err}");
        assert_eq!(counting.reads.load(Ordering::Relaxed), 0);

        write_static("lm_head", cfg.vocab_size, cfg.hidden_size, 8);
        let err =
            compile_gpt_oss_to_n40pack(&counting, &opts, Some(ready), Some(&calib)).unwrap_err();
        assert!(err.to_string().contains("layer_00_down.json"), "{err}");
        assert_eq!(counting.reads.load(Ordering::Relaxed), 0);

        std::fs::remove_file(static_dir.join("lm_head.q")).unwrap();
        let (mixed, _) = validate_gpt_oss_plan(&counting, &opts)
            .unwrap()
            .compile_with_ready_dir_strict(Some(&calib), Some(ready), false)
            .unwrap();
        let reader = N40PackReader::parse(&mixed).unwrap();
        N40PackValidator::verify_all(&reader).unwrap();
        let q = reader.manifest.xylo_ext.xylo_quant.as_ref().unwrap();
        for (name, method) in [
            ("lm_head", QuantMethodTag::MinMax),
            ("layer_00_moe_down_proj", QuantMethodTag::MinMax),
            ("layer_00_moe_gate_up_proj", QuantMethodTag::Gptq),
        ] {
            assert_eq!(
                q.layers.iter().find(|l| l.name == name).unwrap().method,
                method
            );
        }
    }

    #[test]
    fn plan_refuses_missing_superfluous_wrong_shape_and_wrong_dtype_tensors() {
        let opts = a16_global8_opts(4, 8);

        // --max-layers 1 on a 2-layer checkpoint accepts layer 1's standard tensors.
        let two_layer = SyntheticGptOssModel::generate(synthetic_config(2), false);
        let one_layer_opts = CompileLlmOptions {
            max_layers: Some(1),
            ..opts.clone()
        };
        assert!(validate_gpt_oss_plan(&two_layer, &one_layer_opts).is_ok());

        // Superfluous tensor is refused.
        let mut extra = SyntheticGptOssModel::generate(synthetic_config(1), false);
        extra.float_tensors.insert(
            "model.layers.0.self_attn.q_norm.weight".into(),
            ("BF16".into(), vec![64], vec![1.0; 64]),
        );
        let err = validate_gpt_oss_plan(&extra, &opts).err().unwrap();
        assert!(err.to_string().contains("q_norm"), "{err}");

        // Missing tensor is refused.
        let mut missing = SyntheticGptOssModel::generate(synthetic_config(1), false);
        missing
            .float_tensors
            .remove("model.layers.0.self_attn.sinks");
        let err = validate_gpt_oss_plan(&missing, &opts).err().unwrap();
        assert!(err.to_string().contains("self_attn.sinks"), "{err}");

        // Wrong shape is refused.
        let mut bad_shape = SyntheticGptOssModel::generate(synthetic_config(1), false);
        bad_shape.float_tensors.insert(
            "model.layers.0.self_attn.sinks".into(),
            ("BF16".into(), vec![2], vec![0.0; 2]),
        );
        let err = validate_gpt_oss_plan(&bad_shape, &opts).err().unwrap();
        assert!(err.to_string().contains("self_attn.sinks"), "{err}");

        // Non-BF16 embed_tokens dtype is refused.
        let mut bad_embed = SyntheticGptOssModel::generate(synthetic_config(1), false);
        bad_embed
            .float_tensors
            .get_mut("model.embed_tokens.weight")
            .unwrap()
            .0 = "F32".into();
        let err = validate_gpt_oss_plan(&bad_embed, &opts).err().unwrap();
        assert!(err.to_string().contains("embed_tokens"), "{err}");

        // Missing MXFP4 scales paired with blocks is refused.
        let mut missing_scales = SyntheticGptOssModel::generate(synthetic_config(1), false);
        missing_scales
            .u8_tensors
            .remove("model.layers.0.mlp.experts.down_proj_scales");
        let err = validate_gpt_oss_plan(&missing_scales, &opts).err().unwrap();
        assert!(err.to_string().contains("down_proj_scales"), "{err}");

        // Duplicate MXFP4 naming styles in the same layer are refused.
        let mut dup_mxfp4 = SyntheticGptOssModel::generate(synthetic_config(1), false);
        let blk = dup_mxfp4.u8_tensors["model.layers.0.mlp.experts.down_proj_blocks"].clone();
        let scl = dup_mxfp4.u8_tensors["model.layers.0.mlp.experts.down_proj_scales"].clone();
        dup_mxfp4.u8_tensors.insert(
            "model.layers.0.mlp.experts.down_proj.weight.blocks".into(),
            blk,
        );
        dup_mxfp4.u8_tensors.insert(
            "model.layers.0.mlp.experts.down_proj.weight.scales".into(),
            scl,
        );
        let err = validate_gpt_oss_plan(&dup_mxfp4, &opts).err().unwrap();
        assert!(err.to_string().contains("duplicate MXFP4"), "{err}");

        // Missing tokenizer.json is refused up front.
        let mut no_tok = SyntheticGptOssModel::generate(synthetic_config(1), false);
        no_tok.files.remove("tokenizer.json");
        let err = validate_gpt_oss_plan(&no_tok, &opts).err().unwrap();
        assert!(err.to_string().contains("tokenizer.json"), "{err}");
    }

    #[test]
    fn plan_refuses_unsupported_options_and_checks_gptq_calibration() {
        let model = SyntheticGptOssModel::generate(synthetic_config(1), false);
        let base = a16_global8_opts(4, 8);

        for (label, bad_opts) in [
            (
                "prefill_batch",
                CompileLlmOptions {
                    prefill_batch: 32,
                    ..base.clone()
                },
            ),
            (
                "smoothquant",
                CompileLlmOptions {
                    weight_method: WeightQuantMethod::SmoothQuant { alpha: 0.5 },
                    ..base.clone()
                },
            ),
            (
                "calib_prior_lambda",
                CompileLlmOptions {
                    calib_prior_lambda: Some(1.0),
                    ..base.clone()
                },
            ),
            (
                "core_mode_multi",
                CompileLlmOptions {
                    core_mode: CoreMode::Multi,
                    ..base.clone()
                },
            ),
            (
                "decode_global4_single",
                CompileLlmOptions {
                    decode_global4: true,
                    core_mode: CoreMode::Single,
                    ..base.clone()
                },
            ),
            (
                "max_layers_zero",
                CompileLlmOptions {
                    max_layers: Some(0),
                    ..base.clone()
                },
            ),
            (
                "a8_activations",
                CompileLlmOptions {
                    knobs: Npu40GemmIsaKnobs::default().with_act_bits(8, 16),
                    ..base.clone()
                },
            ),
            (
                "o8_only_on_experts",
                CompileLlmOptions {
                    knobs: Npu40GemmIsaKnobs::default().with_act_bits(8, 8),
                    a16_projs: BTreeSet::from([
                        "qkv_proj".into(),
                        "o_proj".into(),
                        "lm_head".into(),
                    ]),
                    o16_projs: BTreeSet::from([
                        "qkv_proj".into(),
                        "o_proj".into(),
                        "lm_head".into(),
                    ]),
                    ..base.clone()
                },
            ),
            (
                "conflicting_qkv_bits_map",
                CompileLlmOptions {
                    fuse_qkv_mlp: false,
                    bits_map: parse_bits_map(
                        r#"{"rules": [{"layers": "*", "role": "q_proj", "bits": 8}]}"#,
                        1,
                    )
                    .unwrap(),
                    ..base.clone()
                },
            ),
        ] {
            assert!(
                validate_gpt_oss_plan(&model, &bad_opts).is_err(),
                "expected option '{label}' to be refused"
            );
        }

        // W6 on non-128-multiple hidden_size is refused on static projections.
        let mut cfg_odd_tile = synthetic_config(1);
        cfg_odd_tile.hidden_size = 192;
        let model_odd = SyntheticGptOssModel::generate(cfg_odd_tile, false);
        let w6_opts = a16_global8_opts(6, 6);
        let err = validate_gpt_oss_plan(&model_odd, &w6_opts).err().unwrap();
        assert!(err.to_string().contains("divisible by 128"), "{err}");

        // GPTQ checks missing calibration, wrong row width, NaN, and unrouted fallback.
        let gptq_opts = CompileLlmOptions {
            weight_method: WeightQuantMethod::Gptq {
                damp_percent: 0.01,
                actorder: true,
                block_size: 128,
            },
            allow_uncalibrated_a16: true,
            ..base
        };
        let counting = CountingSource {
            inner: SyntheticGptOssModel::generate(synthetic_config(1), false),
            reads: AtomicUsize::new(0),
        };
        let err = compile_gpt_oss_to_n40pack(&counting, &gptq_opts, None, None).unwrap_err();
        assert!(
            err.to_string().contains("requires calibration activations"),
            "{err}"
        );
        assert_eq!(counting.reads.load(Ordering::Relaxed), 0);

        let mut calib = LlamaCalibData::default();
        let make_rows = |width: usize| -> Vec<Vec<f32>> {
            (0..4)
                .map(|r| {
                    (0..width)
                        .map(|c| (((r * 17 + c * 5) % 29) as f32 - 14.0) * 0.05)
                        .collect()
                })
                .collect()
        };
        calib
            .calib_inputs
            .insert("layer_00_qkv_proj".into(), make_rows(256));
        calib
            .calib_inputs
            .insert("layer_00_o_proj".into(), make_rows(256));
        calib.calib_inputs.insert("lm_head".into(), make_rows(256));
        calib
            .calib_inputs
            .insert("layer_00_moe_e000_gate_up".into(), make_rows(256));
        calib
            .calib_inputs
            .insert("layer_00_moe_e000_down".into(), make_rows(256));
        // Expert 1 has no entry yet -> must fail before reading weights.
        counting.reads.store(0, Ordering::Relaxed);
        let err =
            compile_gpt_oss_to_n40pack(&counting, &gptq_opts, None, Some(&calib)).unwrap_err();
        assert!(
            err.to_string().contains("layer_00_moe_e001_gate_up"),
            "{err}"
        );
        assert_eq!(counting.reads.load(Ordering::Relaxed), 0);

        // Record expert 1 as unrouted (empty rows) -> compiles cleanly with Mixed method.
        calib
            .calib_inputs
            .insert("layer_00_moe_e001_gate_up".into(), Vec::new());
        calib
            .calib_inputs
            .insert("layer_00_moe_e001_down".into(), Vec::new());
        let (pack, _) =
            compile_gpt_oss_to_n40pack(&counting, &gptq_opts, None, Some(&calib)).unwrap();
        let reader = N40PackReader::parse(&pack).unwrap();
        let q = reader.manifest.xylo_ext.xylo_quant.as_ref().unwrap();
        let moe_methods: Vec<QuantMethodTag> = q
            .layers
            .iter()
            .filter(|l| l.name.starts_with("layer_00_moe_"))
            .map(|l| l.method)
            .collect();
        assert_eq!(moe_methods, [QuantMethodTag::Mixed; 2]);

        // Bad calibration row width or NaN must be refused before reading weights.
        calib.calib_inputs.get_mut("layer_00_o_proj").unwrap()[0].pop();
        counting.reads.store(0, Ordering::Relaxed);
        let err =
            compile_gpt_oss_to_n40pack(&counting, &gptq_opts, None, Some(&calib)).unwrap_err();
        assert!(err.to_string().contains("256 channels"), "{err}");
        assert_eq!(counting.reads.load(Ordering::Relaxed), 0);

        calib.calib_inputs.get_mut("layer_00_o_proj").unwrap()[0].push(f32::NAN);
        counting.reads.store(0, Ordering::Relaxed);
        let err =
            compile_gpt_oss_to_n40pack(&counting, &gptq_opts, None, Some(&calib)).unwrap_err();
        assert!(err.to_string().contains("finite"), "{err}");
        assert_eq!(counting.reads.load(Ordering::Relaxed), 0);
    }
}
