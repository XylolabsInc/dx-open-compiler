// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Converter from Hugging Face `vendor/*-npu40-rb` directories into unified `.n40pack` bundles.

use std::path::Path;

use serde_json::Value;

use crate::error::{ExtError, Result};
use crate::mma::attach_xylo_ext;
use crate::n40pack::{CompressionKind, HostTensorDtype, MAX_STREAM_CHUNK_BYTES, N40PackBuilder};
use crate::schema::{ArchComponentRef, ArchFamily, XyloArch, XyloDynParams, XyloExt};

/// Options controlling `pack_hf_bundle_dir`.
#[derive(Debug, Clone, Copy)]
pub struct PackHfOptions {
    pub chunk_bytes: u64,
    pub compression: CompressionKind,
    /// When true, also attach the auto-populated `xylo_ext` inside each packaged `.n40`'s `@MMA`.
    pub enrich_n40_mma: bool,
}

impl Default for PackHfOptions {
    fn default() -> Self {
        Self {
            chunk_bytes: MAX_STREAM_CHUNK_BYTES,
            compression: CompressionKind::None,
            enrich_n40_mma: true,
        }
    }
}

/// Summary returned by `pack_hf_bundle_dir`.
#[derive(Debug, Clone)]
pub struct PackHfSummary {
    pub bundle_name: String,
    pub family: ArchFamily,
    pub n40_components: Vec<String>,
    pub host_files: Vec<String>,
    pub output_bytes: usize,
}

/// Infer `ArchFamily` from Hugging Face `config.json` `model_type` and `architectures`.
pub fn detect_arch_family(cfg: &Value) -> ArchFamily {
    let model_type = cfg
        .get("model_type")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let arch_joined = cfg
        .get("architectures")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join(" ")
                .to_ascii_lowercase()
        })
        .unwrap_or_default();
    let text_config = cfg.get("text_config");
    let text_model_type = text_config
        .and_then(|t| t.get("model_type"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let combined = format!("{model_type} {text_model_type} {arch_joined}");
    let gemma4_moe = [&model_type, &text_model_type]
        .iter()
        .any(|t| matches!(t.as_str(), "gemma4" | "gemma4_text"))
        && cfg
            .get("enable_moe_block")
            .filter(|v| !v.is_null())
            .or_else(|| text_config.and_then(|t| t.get("enable_moe_block")))
            .and_then(Value::as_bool)
            .unwrap_or(false);

    if matches!(model_type.as_str(), "inkling2_loop" | "inkling2_loop_text")
        || matches!(
            text_model_type.as_str(),
            "inkling2_loop" | "inkling2_loop_text"
        )
        || arch_joined
            .split_whitespace()
            .any(|arch| arch.contains("inkling2loop") || arch.contains("inkling2_loop"))
    {
        return ArchFamily::Inkling2Loop;
    }
    if combined.contains("qwen4") || combined.contains("qwen2_moe") {
        ArchFamily::Qwen4MoE
    } else if combined.contains("qwen3_5_moe") || combined.contains("qwen3_5moe") {
        ArchFamily::Qwen35MoE
    } else if combined.contains("qwen3_moe") || combined.contains("qwen3moe") {
        ArchFamily::Qwen3MoE
    } else if combined.contains("qwen3_5") || combined.contains("qwen3.5") {
        ArchFamily::Qwen3_5
    } else if combined.contains("qwen3_vl")
        || combined.contains("qwen2_vl")
        || combined.contains("qwen2_5_vl")
        || combined.contains("llava")
        || combined.contains("internvl")
    {
        ArchFamily::Vlm
    } else if combined.contains("qwen3") {
        ArchFamily::Qwen3
    } else if combined.contains("qwen2") {
        ArchFamily::Qwen2_5
    } else if combined.contains("llama") {
        ArchFamily::Llama3
    } else if gemma4_moe {
        ArchFamily::Gemma4MoE
    } else if combined.contains("gemma") {
        ArchFamily::Gemma4
    } else if combined.contains("raon1_nano") || combined.contains("raon1nano") {
        ArchFamily::Raon1Nano
    } else if model_type == "minicpm5_moe"
        || arch_joined
            .split_whitespace()
            .any(|arch| arch == "minicpm5moeforcausallm")
    {
        ArchFamily::MiniCpm5MoE
    } else if combined.contains("nemotron_h") || combined.contains("nemotronh") {
        ArchFamily::NemotronH
    } else if combined.contains("gpt_oss") || combined.contains("gptoss") {
        ArchFamily::GptOss
    } else if combined.contains("glm4_moe_lite") || combined.contains("glm4moelite") {
        ArchFamily::Glm4MoELite
    } else if combined.contains("mistral") {
        ArchFamily::Mistral
    } else if combined.contains("whisper") {
        ArchFamily::Whisper
    } else if combined.contains("sensevoice") {
        ArchFamily::SenseVoice
    } else if combined.contains("yolo") {
        ArchFamily::Yolo
    } else if combined.contains("depth_anything") || combined.contains("depthanything") {
        ArchFamily::DepthAnything
    } else if combined.contains("dinov2") {
        ArchFamily::DinoV2
    } else {
        ArchFamily::Classifier
    }
}

fn json_u32(v: &Value, key: &str) -> Option<u32> {
    v.get(key)
        .and_then(Value::as_u64)
        .and_then(|x| u32::try_from(x).ok())
}

fn json_eos_ids(v: &Value) -> Vec<u32> {
    match v.get("eos_token_id") {
        Some(Value::Number(n)) => n
            .as_u64()
            .and_then(|x| u32::try_from(x).ok())
            .into_iter()
            .collect(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|item| item.as_u64().and_then(|x| u32::try_from(x).ok()))
            .collect(),
        _ => Vec::new(),
    }
}

/// Pack a Hugging Face `vendor/*-npu40-rb` directory containing `decoder.n40` (or other `.n40`
/// subgraphs), `HF_RUNTIME_MANIFEST.json`, `config.json`, `tokenizer.json`, and `.safetensors`
/// weights directly into one self-contained `.n40pack` file with auto-populated `xylo_dyn_params`
/// and `xylo_arch`.
pub fn pack_hf_bundle_dir(
    hf_dir: &Path,
    out_path: &Path,
    opts: PackHfOptions,
) -> Result<PackHfSummary> {
    if !hf_dir.is_dir() {
        return Err(ExtError::InvalidHfBundle(format!(
            "{} is not a directory",
            hf_dir.display()
        )));
    }

    let bundle_name = hf_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("npu40-bundle")
        .to_owned();

    // Load optional config.json and tokenizer_config.json.
    let config_path = hf_dir.join("config.json");
    let config_raw = if config_path.is_file() {
        Some(std::fs::read(&config_path)?)
    } else {
        None
    };
    let config_json: Value = match &config_raw {
        Some(raw) => serde_json::from_slice(raw)?,
        None => Value::Object(Default::default()),
    };

    let tok_cfg_path = hf_dir.join("tokenizer_config.json");
    let chat_template = if tok_cfg_path.is_file() {
        let raw = std::fs::read(&tok_cfg_path)?;
        let val: Value = serde_json::from_slice(&raw)?;
        val.get("chat_template")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned)
    } else {
        None
    };

    let family = detect_arch_family(&config_json);
    let mut arch = XyloArch::new(family);
    arch.model_name = Some(bundle_name.clone());
    arch.hidden_size = json_u32(&config_json, "hidden_size");
    arch.intermediate_size = json_u32(&config_json, "intermediate_size");
    arch.vocab_size = json_u32(&config_json, "vocab_size");
    arch.num_hidden_layers = json_u32(&config_json, "num_hidden_layers");
    arch.num_attention_heads = json_u32(&config_json, "num_attention_heads");
    arch.num_key_value_heads = json_u32(&config_json, "num_key_value_heads");
    arch.head_dim = json_u32(&config_json, "head_dim");
    arch.max_position_embeddings = json_u32(&config_json, "max_position_embeddings");
    arch.rope_theta = config_json.get("rope_theta").and_then(Value::as_f64);
    arch.rms_norm_eps = config_json.get("rms_norm_eps").and_then(Value::as_f64);
    arch.bos_token_id = json_u32(&config_json, "bos_token_id");
    arch.eos_token_ids = json_eos_ids(&config_json);
    arch.tie_word_embeddings = config_json
        .get("tie_word_embeddings")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    arch.num_experts = json_u32(&config_json, "num_experts")
        .or_else(|| json_u32(&config_json, "num_local_experts"))
        .or_else(|| json_u32(&config_json, "n_routed_experts"));
    arch.num_experts_per_tok = json_u32(&config_json, "num_experts_per_tok");
    arch.prefill_chunk_size = config_json
        .get("npu_prefill_chunk_size")
        .and_then(Value::as_object)
        .and_then(|m| m.get("global8").or_else(|| m.values().next()))
        .and_then(Value::as_u64)
        .and_then(|x| u32::try_from(x).ok());
    arch.chat_template = chat_template.clone();

    // Collect files deterministically (sorted by filename).
    let mut dir_entries: Vec<std::path::PathBuf> = std::fs::read_dir(hf_dir)?
        .filter_map(|e| e.ok().map(|de| de.path()))
        .filter(|p| p.is_file())
        .collect();
    dir_entries.sort();

    let mut n40_files = Vec::new();
    let mut safetensors_files = Vec::new();
    for p in &dir_entries {
        match p.extension().and_then(|e| e.to_str()) {
            Some("n40") => n40_files.push(p.clone()),
            Some("safetensors") => safetensors_files.push(p.clone()),
            _ => {}
        }
    }
    if n40_files.is_empty() {
        return Err(ExtError::InvalidHfBundle(format!(
            "no .n40 files found in {}",
            hf_dir.display()
        )));
    }

    for p in &n40_files {
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.n40")
            .to_owned();
        let role = if name.contains("vision") {
            "vision_encoder"
        } else if name.contains("audio") {
            "audio_encoder"
        } else if name.contains("decoder") {
            "decoder"
        } else {
            "subgraph"
        };
        arch.components.push(ArchComponentRef {
            name,
            role: role.to_owned(),
            input_shape: Vec::new(),
            output_shape: Vec::new(),
        });
    }

    let xylo_ext = XyloExt {
        xylo_dyn_params: Some(XyloDynParams::npu40_pciecard_default()),
        xylo_arch: Some(arch),
        ..XyloExt::default()
    };

    let mut builder = N40PackBuilder::new(bundle_name.clone())
        .with_chunk_bytes(opts.chunk_bytes)?
        .with_compression(opts.compression)
        .with_xylo_ext(xylo_ext.clone());

    let mut n40_components = Vec::new();
    for p in &n40_files {
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.n40")
            .to_owned();
        let raw = std::fs::read(p)?;
        let packaged = if opts.enrich_n40_mma {
            attach_xylo_ext(&raw, &xylo_ext)?
        } else {
            raw
        };
        builder.add_n40_subgraph(name.clone(), &packaged)?;
        n40_components.push(name);
    }

    let mut host_files = Vec::new();
    for p in &safetensors_files {
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("weights.safetensors")
            .to_owned();
        let raw = std::fs::read(p)?;
        builder.add_host_tensor(
            name.clone(),
            HostTensorDtype::RawBytes,
            vec![raw.len() as u64],
            &raw,
        )?;
        host_files.push(name);
    }

    let manifest_path = hf_dir.join("HF_RUNTIME_MANIFEST.json");
    if manifest_path.is_file() {
        let raw = std::fs::read(&manifest_path)?;
        builder.add_config("HF_RUNTIME_MANIFEST.json", &raw)?;
        host_files.push("HF_RUNTIME_MANIFEST.json".to_owned());
    }

    if let Some(raw) = config_raw {
        builder.add_config("config.json", &raw)?;
        host_files.push("config.json".to_owned());
    }

    let tok_path = hf_dir.join("tokenizer.json");
    if tok_path.is_file() {
        let raw = std::fs::read(&tok_path)?;
        builder.add_tokenizer("tokenizer.json", &raw)?;
        host_files.push("tokenizer.json".to_owned());
    }

    if let Some(tpl) = chat_template {
        builder.add_chat_template("chat_template.jinja", &tpl)?;
        host_files.push("chat_template.jinja".to_owned());
    }

    let output_bytes = builder.write_to_file(out_path)?;
    Ok(PackHfSummary {
        bundle_name,
        family,
        n40_components,
        host_files,
        output_bytes,
    })
}
