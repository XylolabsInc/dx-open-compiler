// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
//! Convert existing `pack/ + graphs/` DX-M1 directory layouts into a single `.dxpack` bundle.

use crate::bundle::{BuildReport, DxPackBuilder};
use crate::format::Compression;
use crate::schema::{ActivationKind, ArchFamily, ArchSpec, GraphRole, HostDType, HostTensorRole, LayerKind, NormKind};
use crate::{Error, Result};
use std::path::{Path, PathBuf};

/// Options controlling [`convert_dir_to_dxpack`].
#[derive(Clone, Debug, Default)]
pub struct ConvertOptions {
    pub bundle_name: Option<String>,
    pub arch_override: Option<ArchSpec>,
    pub compression: Compression,
}

/// Convert a model directory (`pack/` + `graphs/`, `runtime/` + `build/baseline/`, or flat dir)
/// into a single unified `.dxpack` (`DXPK` v1) file with automatic weight-pool deduplication.
pub fn convert_dir_to_dxpack(dir: impl AsRef<Path>, output: impl AsRef<Path>, opts: &ConvertOptions) -> Result<BuildReport> {
    let dir = dir.as_ref();
    if !dir.is_dir() {
        return Err(Error::Invalid(format!("not a directory: {}", dir.display())));
    }

    let pack_dir = find_pack_dir(dir);
    let graphs_dir = find_graphs_dir(dir);

    let bundle_name = opts.bundle_name.clone().unwrap_or_else(|| {
        dir.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "model".to_string())
    });

    let arch = match &opts.arch_override {
        Some(a) => a.clone(),
        None => infer_arch(dir, &pack_dir, &bundle_name)?,
    };

    let mut builder = DxPackBuilder::new(&bundle_name, arch).compression(opts.compression);
    builder.set_metadata("source_layout", "pack_and_graphs");

    // 1. Collect and bundle every .dxnn graph in deterministic sorted order.
    let mut dxnn_files = collect_dxnn_files(&graphs_dir)?;
    if dxnn_files.is_empty() && graphs_dir != dir {
        dxnn_files = collect_dxnn_files(dir)?;
    }
    if dxnn_files.is_empty() {
        return Err(Error::Invalid(format!("no .dxnn files found under {}", dir.display())));
    }

    for path in &dxnn_files {
        let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "graph".into());
        let role = infer_graph_role(&stem);
        builder.add_dxnn_file(stem, role, path)?;
    }

    // 2. Collect host tensors, tokenizer, and chat template from pack_dir.
    let mut pack_entries: Vec<PathBuf> = std::fs::read_dir(&pack_dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file())
        .collect();
    pack_entries.sort();

    for path in pack_entries {
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if fname.ends_with(".dxnn") {
            continue;
        }
        if fname == "tokenizer.json" {
            builder.set_tokenizer(std::fs::read(&path)?);
            continue;
        }
        if fname == "chat_template.jinja" || fname == "chat_template.txt" {
            builder.set_chat_template(std::fs::read(&path)?);
            continue;
        }
        if matches!(fname, "dims.txt" | "zoo.txt" | "layout.txt" | "arch.json" | "config.json" | "pffn_manifest.json") {
            let text = std::fs::read_to_string(&path)?;
            builder.set_metadata(format!("source_{fname}"), text.trim().to_string());
            continue;
        }
        if let Some((dtype, role)) = classify_host_file(fname) {
            let bytes = std::fs::read(&path)?;
            let count = bytes.len() / dtype.elem_size().max(1);
            builder.add_host_tensor(fname.to_string(), dtype, vec![count], role, bytes)?;
        }
    }

    builder.write_to_file(output)
}

fn find_pack_dir(dir: &Path) -> PathBuf {
    for sub in ["pack", "runtime"] {
        let p = dir.join(sub);
        if p.is_dir() {
            return p;
        }
    }
    dir.to_path_buf()
}

fn find_graphs_dir(dir: &Path) -> PathBuf {
    for sub in ["graphs", "build/baseline", "build"] {
        let p = dir.join(sub);
        if p.is_dir() {
            return p;
        }
    }
    dir.to_path_buf()
}

fn collect_dxnn_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| e == "dxnn"))
        .collect();
    files.sort();
    Ok(files)
}

/// Infer [`GraphRole`] from standard DX-M1 graph filename conventions.
pub fn infer_graph_role(stem: &str) -> GraphRole {
    let lower = stem.to_ascii_lowercase();
    if let Some(rest) = lower.strip_prefix("head") {
        let shard = rest.chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().unwrap_or(0);
        return GraphRole::LmHead { shard };
    }
    if lower.starts_with("lm_head") {
        let shard = lower
            .rsplit('_')
            .next()
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(0);
        return GraphRole::LmHead { shard };
    }
    if let Some(rest) = lower.strip_prefix("prefill_") {
        let seq_len = rest.split('_').next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(128);
        return GraphRole::Prefill { seq_len };
    }
    if lower.starts_with('p') && lower.len() >= 3 && lower.as_bytes()[1].is_ascii_digit() {
        return GraphRole::Prefill { seq_len: 128 };
    }
    if lower.starts_with("decode") || (lower.starts_with('l') && lower.len() >= 3 && lower.as_bytes()[1].is_ascii_digit()) {
        return GraphRole::Decode;
    }
    if lower.contains("vision") || lower.contains("vit") {
        return GraphRole::VisionEncoder;
    }
    if lower.contains("audio") || lower.contains("whisper") || lower.contains("mel") {
        return GraphRole::AudioEncoder;
    }
    if lower.contains("proj") || lower.contains("mm_") {
        return GraphRole::Projector;
    }
    GraphRole::Generic
}

fn classify_host_file(fname: &str) -> Option<(HostDType, HostTensorRole)> {
    let dtype = if fname.ends_with(".bf16") {
        HostDType::Bf16
    } else if fname.ends_with(".f16") {
        HostDType::F16
    } else if fname.ends_with(".f32") {
        HostDType::F32
    } else if fname.ends_with(".i8") {
        HostDType::I8
    } else if fname.ends_with(".u8") || fname.ends_with(".bin") {
        HostDType::Raw
    } else {
        return None;
    };
    let lower = fname.to_ascii_lowercase();
    let role = if lower.contains("embed") {
        HostTensorRole::Embedding
    } else if lower.contains("norm") {
        HostTensorRole::Norm
    } else if lower.contains("rotary") || lower.contains("rope") {
        HostTensorRole::RopeTable
    } else if lower.contains("outlier") {
        HostTensorRole::OutlierWeights
    } else if lower.contains("head") && !lower.contains("scale") {
        HostTensorRole::LmHeadShard
    } else if lower.contains("scale") || lower.contains("balanced") {
        HostTensorRole::Scales
    } else if lower.contains("bias") {
        HostTensorRole::Bias
    } else if lower.contains("conv") {
        HostTensorRole::ShortConv
    } else {
        HostTensorRole::Generic
    };
    Some((dtype, role))
}

fn infer_arch(root: &Path, pack_dir: &Path, fallback_name: &str) -> Result<ArchSpec> {
    // 1. Explicit arch.json in root or pack_dir
    for candidate in [root.join("arch.json"), pack_dir.join("arch.json")] {
        if candidate.is_file() {
            let arch: ArchSpec = serde_json::from_slice(&std::fs::read(&candidate)?)?;
            return Ok(arch);
        }
    }

    // 2. LFM3 layout.txt
    let layout_txt = pack_dir.join("layout.txt");
    if layout_txt.is_file() {
        let text = std::fs::read_to_string(&layout_txt)?;
        let words: Vec<&str> = text.split_whitespace().collect();
        if words.first() == Some(&"lfm3") {
            let mut layer_kinds = Vec::with_capacity(24);
            for l in 0..24 {
                if l % 4 == 2 {
                    layer_kinds.push(LayerKind::Attention);
                } else if l > 0 && l % 4 == 0 {
                    layer_kinds.push(LayerKind::SlidingAttention);
                } else {
                    layer_kinds.push(LayerKind::ShortConv);
                }
            }
            let mut spec = ArchSpec::minimal(ArchFamily::Lfm3, fallback_name);
            spec.num_layers = 24;
            spec.hidden_size = 2048;
            spec.intermediate_size = 7680;
            spec.num_attention_heads = 16;
            spec.num_kv_heads = 4;
            spec.head_dim = 128;
            spec.rope_theta = 1_000_000.0;
            spec.norm_eps = 1e-5;
            spec.norm_type = NormKind::RmsNorm;
            spec.activation = ActivationKind::SwiGLU;
            spec.vocab_size = 128_000;
            spec.max_position_embeddings = 262_144;
            spec.eos_token_ids = vec![124_900];
            spec.layer_kinds = layer_kinds;
            spec.short_conv_kernel = Some(7);
            spec.qk_norm = true;
            spec.sliding_window = Some(256);
            return Ok(spec);
        }
    }

    // 3. dims.txt (+ optional zoo.txt)
    let dims_txt = pack_dir.join("dims.txt");
    if dims_txt.is_file() {
        return parse_dims_txt(&dims_txt, &pack_dir.join("zoo.txt"), fallback_name);
    }

    // 4. Generic fallback
    Ok(ArchSpec::minimal(ArchFamily::Vision, fallback_name))
}

fn parse_dims_txt(dims_path: &Path, zoo_path: &Path, model_name: &str) -> Result<ArchSpec> {
    let text = std::fs::read_to_string(dims_path)?;
    let w: Vec<&str> = text.split_whitespace().collect();
    if w.len() < 12 {
        return Err(Error::Invalid(format!("invalid dims.txt at {}", dims_path.display())));
    }
    let u = |i: usize| -> Result<u32> {
        w.get(i)
            .and_then(|s| s.parse::<u32>().ok())
            .ok_or_else(|| Error::Invalid(format!("dims.txt field {i} invalid")))
    };
    let num_layers = u(0)?;
    let hidden_size = u(1)?;
    let intermediate_size = u(2)?;
    let num_attention_heads = u(3)?;
    let num_kv_heads = u(4)?;
    let head_dim = u(5)?;
    let vocab_size = u(6)?;
    let rotary_rows = u(8)?;
    let qk_norm = u(9)? != 0;
    let norm_eps: f64 = w[10].parse().map_err(|_| Error::Invalid("dims.txt epsilon invalid".into()))?;
    let n_eos = u(11)? as usize;
    let mut eos = Vec::with_capacity(n_eos);
    for i in 0..n_eos {
        eos.push(u(12 + i)?);
    }

    let mut layer_kinds = vec![LayerKind::Attention; num_layers as usize];
    let mut short_conv_kernel = None;
    let mut has_short_conv = false;
    if zoo_path.is_file() {
        let ztext = std::fs::read_to_string(zoo_path)?;
        let zw: Vec<&str> = ztext.split_whitespace().collect();
        if let Some(first) = zw.first().and_then(|s| s.parse::<u32>().ok()) {
            if first > 0 {
                short_conv_kernel = Some(first);
            }
            for (lk, tok) in layer_kinds.iter_mut().zip(zw.iter().skip(1)) {
                if *tok == "1" {
                    *lk = LayerKind::ShortConv;
                    has_short_conv = true;
                }
            }
        }
    }

    let lower = model_name.to_ascii_lowercase();
    let family = if has_short_conv || lower.contains("lfm2.5") || lower.contains("lfm2_5") {
        ArchFamily::Lfm2_5
    } else if lower.contains("qwen4") {
        ArchFamily::Qwen4
    } else if lower.contains("qwen3.5") || lower.contains("qwen3_5") {
        ArchFamily::Qwen3_5
    } else if lower.contains("qwen3") || (qk_norm && vocab_size == 151_936) {
        ArchFamily::Qwen3
    } else if lower.contains("qwen2") {
        ArchFamily::Qwen2
    } else if lower.contains("minicpm") {
        ArchFamily::MiniCpm5
    } else if lower.contains("gemma") {
        ArchFamily::Gemma4
    } else if lower.contains("mistral") {
        ArchFamily::Mistral
    } else {
        ArchFamily::Llama
    };

    let mut spec = ArchSpec::minimal(family, model_name);
    spec.num_layers = num_layers;
    spec.hidden_size = hidden_size;
    spec.intermediate_size = intermediate_size;
    spec.num_attention_heads = num_attention_heads;
    spec.num_kv_heads = num_kv_heads;
    spec.head_dim = head_dim;
    spec.vocab_size = vocab_size;
    spec.max_position_embeddings = rotary_rows;
    spec.qk_norm = qk_norm;
    spec.norm_eps = norm_eps;
    spec.eos_token_ids = eos;
    spec.layer_kinds = layer_kinds;
    spec.short_conv_kernel = short_conv_kernel;
    spec.rope_theta = if family == ArchFamily::Qwen3 { 1_000_000.0 } else { 10_000.0 };
    Ok(spec)
}
