// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! `n40c`: PCIe NPU card (`npu40-rb`) open compiler CLI.

mod census;
mod coco;
mod probe_suite_char;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::{ArgMatches, CommandFactory, FromArgMatches, Parser, Subcommand, parser::ValueSource};
use n40c_calib::{TensorF32, generate_synthetic_calib, read_npy_f32, write_npy_f32};
use n40c_container::{BinBlob, BlobKind, N40File, TailSection, TargetProfile};
use n40c_emit::gemma4_moe::{
    Gemma4MoESafetensorsDir, Gemma4MoEWeightSource, calibrate_gemma4_moe_fp32_chunks_rot,
    eval_gemma4_moe_n40pack_chunks, is_gemma4_moe_config_json, validate_gemma4_moe_plan,
};
use n40c_emit::glm4_moe_lite::{
    Glm4MoELiteSafetensorsDir, Glm4MoELiteWeightSource, calibrate_glm4_moe_lite_fp32_chunks_rot,
    eval_glm4_moe_lite_n40pack_chunks, is_glm4_moe_lite_config_json,
    load_glm4_ready_expert_bits_for_prefix, validate_glm4_moe_lite_plan,
};
use n40c_emit::gpt_oss::{
    GptOssSafetensorsDir, READY_CODES_ENV, is_gpt_oss_config_json, validate_gpt_oss_plan,
};
use n40c_emit::inkling2_loop::{
    Inkling2LoopSafetensorsDir, Inkling2LoopWeightSource, calibrate_inkling2_loop_fp32_chunks_rot,
    eval_inkling2_loop_n40pack_chunks, inkling2_mini_chosen_options, is_inkling2_loop_config_json,
    validate_inkling2_loop_plan,
};
use n40c_emit::minicpm5_moe::{
    MiniCpm5MoESafetensorsDir, MiniCpm5MoEWeightSource, calibrate_minicpm5_moe_fp32_chunks_rot,
    eval_minicpm5_moe_n40pack_chunks, is_minicpm5_moe_config_json, validate_minicpm5_moe_plan,
};
use n40c_emit::nemotron_h::{
    NemotronHSafetensorsDir, NemotronHWeightSource, calibrate_nemotron_h_fp32_chunks_rot,
    eval_nemotron_h_n40pack_chunks, is_nemotron_h_config_json, validate_nemotron_h_plan,
};
use n40c_emit::prompt_programs::{
    Added, PromptOptions, PromptRows, Reproduced, write_with_prompt_reuse,
};
use n40c_emit::qwen3_moe::{
    Qwen3MoESafetensorsDir, Qwen3MoEWeightSource, calibrate_qwen3_moe_fp32_chunks_rot,
    eval_qwen3_moe_n40pack_chunks, is_qwen3_moe_config_json, validate_qwen3_moe_plan,
};
use n40c_emit::qwen4_moe::{
    Qwen4MoESafetensorsDir, Qwen4MoEWeightSource, calibrate_qwen4_moe_fp32_chunks_rot,
    eval_qwen4_moe_n40pack_chunks, is_qwen4_moe_config_json, is_qwen35_moe_config_json,
    load_qwen4_ready_expert_bits_for_prefix, load_qwen4_ready_out_scales, validate_qwen4_moe_plan,
};
use n40c_emit::ready_codes::{QWEN4_CODES_ENV, check_directory, strict_from_env};
use n40c_emit::{
    BitsSearchOptions, BitsSearchReport, CompileGemma4MmOptions, CompileLlmOptions,
    CompileOnnxPackOptions, ExternalSensitivity, Gemma4AudioConfig, Gemma4SafetensorsDir,
    Gemma4UnifiedMmConfig, Gemma4VisionConfig, Gemma4WeightSource, ImatrixOptions, LlamaCalibData,
    LlamaConfig, LlamaWeightSource, O16Headroom, Raon1NanoSafetensorsDir, Raon1NanoWeightSource,
    SafetensorsDir, SyntheticLlamaModel, bits_map_meta, calib_to_imatrix,
    calibrate_gemma4_fp32_chunks_rot, calibrate_llama_smooth_fp32_chunks_rot,
    calibrate_raon_fp32_chunks_rot, check_accuracy_multi, compile_file_multi,
    compile_gemma4_mm_dir, compile_gemma4_to_n40pack_calibrated,
    compile_llama_to_n40pack_calibrated, compile_onnx_file_to_n40pack,
    compile_raon_to_n40pack_calibrated, eval_gemma4_n40pack_chunks, eval_llm_n40pack_chunks,
    eval_onnx_pack_bytes, eval_raon_n40pack_chunks, export_gemma4_layer0_probes,
    export_layer0_silicon_probes, forward_gemma4_audio_fp32, forward_gemma4_fp32_with_hooks,
    forward_gemma4_unified_audio_fp32, forward_gemma4_unified_vision_fp32,
    forward_gemma4_vision_fp32, is_gemma4_config_json, is_raon1_nano_config_json,
    load_calibration_samples_multi, load_sim_plan, parse_a16_proj_spec, parse_bits_map,
    parse_layer_spec, parse_proj_spec, runtime_order, search_llama_bits, simulate_outputs_multi,
    verify_llama_n40pack,
};

/// Parse `--o16-out-headroom` (1, 2 or 4).
fn parse_o16_headroom(s: &str) -> Result<O16Headroom, String> {
    s.parse::<O16Headroom>()
}

fn check_bits_search_supported(config_path: &Path) -> Result<()> {
    // Check Gemma 4 MoE before dense Gemma 4.
    if is_gemma4_moe_config_json(config_path) {
        bail!("Gemma 4 MoE does not support --bits-search-budget");
    }
    if is_gemma4_config_json(config_path) {
        bail!("--bits-search-budget supports Llama and Qwen models, not Gemma 4");
    }
    if is_glm4_moe_lite_config_json(config_path) {
        bail!("GLM-4 MoE Lite does not support --bits-search-budget");
    }
    if is_gpt_oss_config_json(config_path) {
        bail!("gpt-oss does not support --bits-search-budget");
    }
    if is_inkling2_loop_config_json(config_path) {
        bail!("Inkling2Loop does not support --bits-search-budget");
    }
    if is_minicpm5_moe_config_json(config_path) {
        bail!("MiniCPM5 does not support --bits-search-budget");
    }
    if is_nemotron_h_config_json(config_path) {
        bail!("Nemotron-H does not support --bits-search-budget");
    }
    if is_qwen3_moe_config_json(config_path) {
        bail!("Qwen3-MoE does not support --bits-search-budget");
    }
    if is_qwen4_moe_config_json(config_path) || is_qwen35_moe_config_json(config_path) {
        bail!("Qwen4 does not support --bits-search-budget");
    }
    Ok(())
}

fn reject_unsupported_model_opts(
    label: &str,
    opts: &CompileLlmOptions,
    ple_out: Option<&Path>,
    reject_imatrix: bool,
    export_layer0_probes: Option<&Path>,
) -> Result<()> {
    opts.reject_prefill_rows(label)?;
    if ple_out.is_some() {
        bail!("--ple-out is only supported for Qwen4-MoE models");
    }
    if reject_imatrix {
        bail!("{label} does not support --imatrix, --imatrix-lambda or --imatrix-out");
    }
    if export_layer0_probes.is_some() {
        bail!("{label} does not support --export-layer0-probes");
    }
    if opts.prefill_batch != 0 {
        bail!("{label} does not support --prefill-batch; use --prefill-batch 0");
    }
    Ok(())
}

/// Whether `compile-llm` adds the prompt programs of this model to the finished pack.
fn has_prompt_programs(config: &Path) -> bool {
    [
        is_gemma4_moe_config_json,
        is_glm4_moe_lite_config_json,
        is_gpt_oss_config_json,
        is_minicpm5_moe_config_json,
        is_qwen3_moe_config_json,
        is_qwen35_moe_config_json,
        is_qwen4_moe_config_json,
    ]
    .iter()
    .any(|is_config| is_config(config))
}

enum ReadyCodesTarget<'a> {
    Checkpoint(&'a Path),
    SyntheticLlama,
    BitsSearch,
}

fn validate_ready_codes_env(
    target: ReadyCodesTarget<'_>,
    gpt_oss_dir: Option<&Path>,
    qwen4_dir: Option<&Path>,
) -> Result<()> {
    if gpt_oss_dir.is_none() && qwen4_dir.is_none() {
        return Ok(());
    }
    let (accepted, target, hint) = match target {
        ReadyCodesTarget::SyntheticLlama => (None, "--synthetic-llama".to_string(), String::new()),
        ReadyCodesTarget::BitsSearch => (None, "--bits-search-budget".to_string(), String::new()),
        ReadyCodesTarget::Checkpoint(config) => {
            let (accepted, hint) = if is_inkling2_loop_config_json(config) {
                (
                    None,
                    " and use --ready-codes for Inkling-2-Mini".to_string(),
                )
            } else if is_gpt_oss_config_json(config) {
                (
                    Some(READY_CODES_ENV),
                    format!(" and set {READY_CODES_ENV} for gpt-oss"),
                )
            } else if [
                is_gemma4_moe_config_json,
                is_glm4_moe_lite_config_json,
                is_qwen3_moe_config_json,
                is_qwen35_moe_config_json,
                is_qwen4_moe_config_json,
            ]
            .iter()
            .any(|is_config| is_config(config))
            {
                (
                    Some(QWEN4_CODES_ENV),
                    format!(" and set {QWEN4_CODES_ENV} for this model"),
                )
            } else {
                (None, String::new())
            };
            (accepted, format!("the model at {}", config.display()), hint)
        }
    };
    for (var, dir) in [(READY_CODES_ENV, gpt_oss_dir), (QWEN4_CODES_ENV, qwen4_dir)] {
        if let Some(dir) = dir
            && Some(var) != accepted
        {
            bail!(
                "{target} does not read {var}='{}'. Unset {var}{hint}",
                dir.display()
            );
        }
    }
    if let Some((var, dir)) = [(READY_CODES_ENV, gpt_oss_dir), (QWEN4_CODES_ENV, qwen4_dir)]
        .into_iter()
        .find_map(|(var, dir)| dir.map(|dir| (var, dir)))
    {
        check_directory(dir).map_err(|e| anyhow::anyhow!("{var}: {e}"))?;
    }
    Ok(())
}

/// Take the row counts out of the options, so that the pack is first built without them.
fn take_prompt_rows(opts: &mut CompileLlmOptions, expert_rows: &[usize]) -> Result<PromptRows> {
    let dense = std::mem::take(&mut opts.prefill_batch);
    let rows = PromptRows {
        dense: (dense != 0).then_some(dense).into_iter().collect(),
        expert: expert_rows.to_vec(),
    };
    if rows != PromptRows::default() {
        rows.check()?;
        if opts.n40_version != 8 || opts.core_mode == CoreMode::Single {
            bail!("prompt programs need --n40-version 8 and --core-mode global4 or global8");
        }
    }
    Ok(rows)
}

fn apply_layer_and_bits_map(
    opts: &mut CompileLlmOptions,
    n_layers_eff: usize,
    mixed_w8_layers: Option<&str>,
    bits_map_json: Option<&str>,
) -> Result<()> {
    if let Some(spec) = mixed_w8_layers {
        opts.mixed_w8_layers = parse_layer_spec(spec, n_layers_eff)?;
    }
    if let Some(json) = bits_map_json {
        opts.bits_map = parse_bits_map(json, n_layers_eff)?;
        opts.bits_map_meta = Some(bits_map_meta(
            json,
            n_layers_eff,
            hex_encode(&sha256_bytes(json.as_bytes())),
        )?);
    }
    Ok(())
}

fn inkling_compile_recipe(bits: Option<u8>, has_bits_map: bool) -> Result<CompileLlmOptions> {
    let mut recipe = inkling2_mini_chosen_options()?;
    if let Some(bits) = bits {
        recipe.bits = bits;
        if !has_bits_map {
            recipe.bits_map.clear();
        }
    }
    Ok(recipe)
}

fn load_gpt_oss_calib(
    ready_dir: Option<&Path>,
    allow_uncalibrated_a16: bool,
) -> Result<Option<LlamaCalibData>> {
    if let Some(codes) = ready_dir {
        let calib = load_qwen4_ready_out_scales(codes)?
            .with_context(|| format!("no out_scales.bin in {}", codes.display()))?;
        return Ok(Some(calib));
    }
    if allow_uncalibrated_a16 {
        eprintln!(
            "warning: compiling uncalibrated A16/O16 gpt-oss with synthetic weight-RMS fallback scales (--allow-uncalibrated-a16)"
        );
        return Ok(None);
    }
    bail!(
        "gpt-oss has no calibration run: set `{READY_CODES_ENV}` to a directory of solved codes with `out_scales.bin`, or pass `--allow-uncalibrated-a16` to quantize directly from the checkpoint with synthetic weight-RMS fallback scales"
    );
}

fn calibrate_with_ready_codes(
    ready: Option<LlamaCalibData>,
    codes_complete: bool,
    tokens: Option<&[usize]>,
    chunk_len: usize,
    collect_gptq_inputs: bool,
    calibrate: impl FnOnce(&[&[usize]], bool) -> n40c_emit::Result<LlamaCalibData>,
) -> Result<Option<LlamaCalibData>> {
    let Some(tokens) = tokens.filter(|_| !codes_complete || ready.is_none()) else {
        return Ok(ready);
    };
    let chunks: Vec<_> = tokens.chunks(chunk_len).collect();
    let mut measured = calibrate(&chunks, collect_gptq_inputs)?;
    if let Some(ready) = ready {
        measured.out_scales.extend(ready.out_scales);
    }
    Ok(Some(measured))
}

fn require_a16_calib(
    pack_uses_a16: bool,
    has_calib_tokens: bool,
    has_ready_out_scales: bool,
    allow_uncalibrated_a16: bool,
    qwen4_codes_hint: bool,
) -> Result<()> {
    if !pack_uses_a16 || has_calib_tokens || has_ready_out_scales {
        return Ok(());
    }
    if allow_uncalibrated_a16 {
        eprintln!(
            "warning: compiling uncalibrated A16/O16 LLM with synthetic weight-RMS fallback scales (--allow-uncalibrated-a16)"
        );
        return Ok(());
    }
    if qwen4_codes_hint {
        bail!(
            "A16/O16 LLM compilation requires calibration tokens (`--calib-tokens-file <path>` or `--calib-tokens <ids>`) or `QWEN4_CODES` with `out_scales.bin`; pass `--allow-uncalibrated-a16` to explicitly allow synthetic weight-RMS fallback scales"
        );
    }
    bail!(
        "A16/O16 LLM compilation requires calibration tokens (`--calib-tokens-file <path>` or `--calib-tokens <ids>`); pass `--allow-uncalibrated-a16` to explicitly allow synthetic weight-RMS fallback scales"
    );
}

fn eval_to_verify(er: n40c_emit::LlmEvalReport) -> n40c_emit::LlmVerifyReport {
    n40c_emit::LlmVerifyReport {
        tokens_checked: er.tokens_checked,
        mean_logit_cosine: er.mean_logit_cosine,
        min_logit_cosine: er.min_logit_cosine,
        mean_kl_div: er.mean_kl_div,
        top1_matches: er.top1_matches,
        rmse: er.rmse,
    }
}

fn parse_prefill_rows(prefill_batch: usize, entries: &[String]) -> Result<BTreeMap<String, usize>> {
    if prefill_batch == 0 && !entries.is_empty() {
        bail!("--prefill-rows requires --prefill-batch");
    }
    let mut overrides = BTreeMap::new();
    for entry in entries {
        let (role, rows) = entry
            .split_once('=')
            .with_context(|| format!("invalid --prefill-rows {entry:?}; expected ROLE=ROWS"))?;
        let roles = parse_proj_spec(role)
            .map_err(|_| anyhow::anyhow!("unknown --prefill-rows projection role {role:?}"))?;
        if role.contains(',') || roles.len() != 1 {
            bail!("invalid --prefill-rows {entry:?}; expected one projection role");
        }
        let role = roles.into_iter().next().expect("one projection role");
        let rows = rows
            .trim()
            .parse::<usize>()
            .ok()
            .filter(|rows| (2..=1024).contains(rows))
            .with_context(|| format!("invalid --prefill-rows {entry:?}; expected 2..=1024 rows"))?;
        if overrides.insert(role.clone(), rows).is_some() {
            bail!("duplicate --prefill-rows projection role {role:?}");
        }
    }
    Ok(overrides)
}

use n40c_ext::{
    CompressionKind, EntryKind, HostTensorDtype, MAX_STREAM_CHUNK_BYTES, N40PackBuilder,
    N40PackReader, N40PackValidator, PackHfOptions, XyloArch, XyloDynParams, XyloExt,
    attach_xylo_ext_file, extract_xylo_ext_from_n40, hex_encode, is_xyloq_path, pack_hf_bundle_dir,
    sha256_bytes, write_n40pack_bytes_to_xyloq,
};
use n40c_isa::{Severity, decode_stream, diff_containers, first_difference};
use n40c_onnx::{generate_synthetic_onnx, load_file};
use n40c_quant::imatrix::Imatrix;
use n40c_quant::{
    ActQuantMethod, IMATRIX_GPTQ_LAMBDA, QuantConfig, WeightQuantMethod, decode_a16_s8s8_vec,
};
use n40c_sim::timing;
use n40c_sim::validate_container;
use n40c_sim::vm::rule5::Census;
use n40c_sim::{
    APPROXIMATE_LATENCY_NOTICE, Npu40Vm, LoadedTensor, VmConfig, VmMode, checked_tensor_len,
    load_input_for_desc, write_chrome_trace, write_npy_i8, write_npy_i16,
};
use n40c_target::{
    A16CarrierManifest, A16FamilyManifest, A16SuiteManifest, CompileTargetOptions, CoreMode,
    G2ManifestEntry, G2SuiteManifest, Phase2ManifestEntry, ProbeManifestEntry,
    generate_a16_probe_suite, generate_g2_probe_suite, generate_phase2_wave1_probes,
    generate_silicon_probe_suite, verify_global_cluster_contract, verify_probe_scoreboard,
};

#[derive(Parser)]
#[command(
    name = "n40c",
    version,
    about = "Rust compiler and container toolkit for PCIe NPU card (PCIe NPU card / npu40-rb) NPUs"
)]
struct Cli {
    /// Artifact profile for compilation and execution. Defaults to npu40-rb.
    #[arg(long, global = true)]
    target: Option<TargetProfile>,
    /// Enable the host SIMD kernels for integer simulation.
    #[arg(long, global = true)]
    simd: bool,
    #[command(subcommand)]
    cmd: Command,
}

/// `probe-suite-char --arch-gap` suite names.
#[derive(Clone, Copy, clap::ValueEnum)]
enum ArchGapArg {
    Dma,
    Mac,
    O8,
    Page,
    /// Loops of VEC 0x10, 0x12 and 0x38 and of SFU fills
    Vec,
    /// Do scalar registers keep their values from one call to the next?
    Registers,
}

/// `compile-llm` importance-matrix and mixed-precision search options.
#[derive(clap::Args)]
struct LlmQuantArgs {
    /// llama.cpp importance matrix (`llama-imatrix` output, GGUF or legacy .dat). Its
    /// per-column mean square inputs weight the MSE clip search (with --hadamard, averaged over
    /// each rotation block), and GPTQ adds a Hessian prior built from them (see
    /// --imatrix-lambda). Entries map by llama.cpp tensor name (attn_q/k/v, attn_output,
    /// ffn_gate/up, ffn_down, output). Llama and Qwen models only.
    #[arg(long)]
    imatrix: Option<PathBuf>,
    /// Weight W in [0, 1] of the --imatrix importance against the calibration's own mean square
    /// input (each normalized to mean 1, then (1 - W) * calib + W * imatrix), in the clip search
    /// and in the GPTQ prior's d. Needs --imatrix. Default 1.
    #[arg(long)]
    imatrix_weight: Option<f64>,
    /// Strength lambda of the GPTQ Hessian prior: H + c * R^T diag(d) R before damping, where d
    /// is a per-column importance in the unrotated basis, R the --hadamard rotation (one
    /// Walsh-Hadamard transform per projection) and c sets the prior's mean diagonal to
    /// lambda * mean(diag(H)). With --imatrix, d is the --imatrix-weight blend (inputs without
    /// an entry use the calibration alone). Without --imatrix (--weights gptq only), d is the
    /// calibration's own mean square input. Default 1 for calibrated --weights gptq builds, with
    /// or without --imatrix (Gemma 4 and Raon-1-nano go without the prior); 0 disables the prior
    /// and gives the codes and pack bytes of builds without it.
    #[arg(long)]
    imatrix_lambda: Option<f64>,
    /// Write the calibration input statistics as a llama.cpp GGUF importance matrix
    /// (unrotated, llama.cpp tensor names; needs calibration tokens).
    #[arg(long)]
    imatrix_out: Option<PathBuf>,
    /// Search one weight width per projection for this budget, in bits per NPU weight
    /// averaged over every projection (lm_head included), and write it as a --bits-map JSON
    /// to --bits-search-out instead of building a pack. Sensitivity is the relative output
    /// error tr(dW H dW^T) / tr(W H W^T) of each projection quantized at each width with
    /// --weights (and --imatrix) over the calibration inputs, unless
    /// --bits-search-sensitivity gives it. Llama and Qwen models only.
    #[arg(long)]
    bits_search_budget: Option<f64>,
    /// Candidate widths for --bits-search-budget, from 2, 4, 6 and 8 (default 8,6,4). W6 is a
    /// candidate only for projections with 16-bit inputs.
    #[arg(long)]
    bits_search_widths: Option<String>,
    /// Where --bits-search-budget writes the --bits-map JSON.
    #[arg(long)]
    bits_search_out: Option<PathBuf>,
    /// External sensitivity for --bits-search-budget in place of the proxy: a JSON array of
    /// {"layer", "role", "bits", "kl"} rows (layer -1 or absent for lm_head), or a llama.cpp
    /// imatrix GGUF with a degrade-one dKL probe block.
    #[arg(long)]
    bits_search_sensitivity: Option<PathBuf>,
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)] // parsed once per run
enum Command {
    /// Compile an ONNX model for the host simulator (`n40c sim`, `n40c check`). The file holds no
    /// card program, and npu40-rt refuses it; use `compile-onnx-pack` for the card.
    Compile {
        /// Input ONNX model file.
        model: PathBuf,
        /// Output .n40 file path.
        #[arg(short, long)]
        output: PathBuf,
        /// Optional float32 .npy calibration samples (batch on axis 0; repeatable or comma-separated for multi-input ONNX).
        #[arg(long, value_delimiter = ',')]
        calib: Vec<PathBuf>,
        /// Number of synthetic calibration samples if --calib is omitted.
        #[arg(long, default_value_t = 4)]
        calib_samples: usize,
        /// Weight quantization method: minmax, mse, smoothquant, gptq.
        #[arg(long, default_value = "mse")]
        weights: String,
        /// Weight bitwidth: 8 or 4.
        #[arg(long, default_value_t = 8)]
        bits: u8,
        /// Activation calibration mode: minmax, mse, p99.9, p99.99.
        #[arg(long, default_value = "p99.99")]
        act: String,
        /// Core allocation mode: single, multi, global4, global8, all.
        #[arg(long, default_value = "single")]
        mode: String,
        /// N40 container version: 7 or 8.
        #[arg(long, default_value_t = 7)]
        n40_version: u16,
        /// Export three pairs of raw YOLOv8 DFL/class logits for host decoding.
        #[arg(long)]
        yolo_heads: bool,
        /// Disable per-channel bias correction.
        #[arg(long)]
        no_bias_correction: bool,
    },

    /// Compile a USB NPU stick USB signed linear or convolution kernel for the functional VM.
    CompileKernel {
        /// JSON geometry and precision. Weights are raw signed OIHW or N×K bytes.
        spec: PathBuf,
        weights: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
    },

    /// Inspect an .n40 container header, sections, tensors, blobs, and 64-bit ISA streams.
    Inspect {
        file: PathBuf,
        /// JSON ledger with program hashes, locations and relocation sites.
        #[arg(long)]
        census: bool,
        /// Dump decoded @MMA MsgPack metadata as JSON.
        #[arg(long)]
        mma: bool,
        /// Disassemble 64-bit PCIe NPU card instruction streams (up to --isa-limit words per stream).
        #[arg(long)]
        isa: bool,
        #[arg(long, default_value_t = 32)]
        isa_limit: usize,
        /// Print @RLC / @INB relocation details.
        #[arg(long)]
        relocs: bool,
    },

    /// Parse and re-serialize .n40 files, verifying 100% byte-identical round-trip equality.
    Roundtrip {
        #[arg(required = true)]
        files: Vec<PathBuf>,
    },

    /// Run static container, address-space, relocation, and 64-bit ISA validation checks. PCIe NPU card
    /// programs also run twice in the simulator, for the check of their memory order. Of an
    /// .n40pack, every program is checked without that run, and only errors are printed.
    Validate {
        #[arg(required = true)]
        files: Vec<PathBuf>,
    },

    /// Compare all sections of two .n40 files, programs included. Exit code 0: the files are
    /// identical; 1: they differ; 2: a file cannot be read.
    Diff {
        a: PathBuf,
        b: PathBuf,
        /// List the first 16 instruction words that differ in each program.
        #[arg(long)]
        isa: bool,
    },

    /// Execute an .n40 container on the host using the PCIe NPU card functional simulator.
    Sim {
        /// Compiled .n40 model file.
        file: PathBuf,
        /// Input tensor file(s) (.npy, raw .bin/.i8/.i16/.f32, or `-` for stdin), comma-separated or repeatable.
        #[arg(long = "inputs", value_delimiter = ',')]
        inputs: Vec<String>,
        /// Optional input tensor file (legacy alias for --inputs).
        #[arg(long)]
        input: Option<PathBuf>,
        /// Output directory (writes `<name>.npy`, `<name>.bin`, and `<name>.i8.npy` or `<name>.i16.npy` per @OPT tensor).
        #[arg(long = "outputs")]
        outputs_dir: Option<PathBuf>,
        /// Write the input in runtime logical order (unpacked little-endian f32).
        #[arg(long)]
        runtime_input: Option<PathBuf>,
        /// Write signed bytes in runtime logical order, concatenated in @OPT order.
        #[arg(long)]
        raw_output: Option<PathBuf>,
        /// Optional output .npy path (one tensor, in ONNX order).
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Interpret raw inputs as quantized INT8 or pre-packed A16 bytes.
        #[arg(long)]
        raw_i8: bool,
        /// Core execution mode: auto, single, global4, global8.
        #[arg(long, default_value = "auto")]
        mode: String,
        /// Simulation engine: auto (ISA VM for runnable streams, SimPlan for host-reference-only), vm, or plan.
        #[arg(long, default_value = "auto")]
        engine: String,
        /// Compatibility flag; all structurally valid E8 products are supported by default.
        #[arg(long)]
        experimental_e8: bool,
        /// Print the legacy approximate latency estimate.
        #[arg(long)]
        latency: bool,
        /// Replay device execution with a cycle calibration: `default`, another built-in one by name
        /// (`nominal`, the default, or `unit`), or a calibration JSON file path.
        #[arg(long, value_name = "CAL")]
        cycle: Option<PathBuf>,
        /// Write the cycle execution timeline as Perfetto-compatible JSON.
        #[arg(long, requires = "cycle", value_name = "OUT.json")]
        cycle_trace: Option<PathBuf>,
        /// Set the constant clock for cycle-to-ns conversion. Defaults to clock.mhz in the calibration.
        #[arg(long, requires = "cycle")]
        cycle_clock_mhz: Option<f64>,
        /// Expected platform identity JSON for a calibration file. Defaults to the nominal simulator
        /// device-only identity. Built-in calibrations bring their own.
        #[arg(long, requires = "cycle")]
        cycle_platform: Option<PathBuf>,
        /// Emit structured JSON summary on stdout.
        #[arg(long)]
        json: bool,
        /// Export approximate per-engine timeline in Chrome Trace / Perfetto JSON format.
        #[arg(long)]
        trace: Option<PathBuf>,
        /// Also execute a second warm re-entry pass after cold boot (VM mode only).
        #[arg(long)]
        warm: bool,
    },

    /// Compare FP32 ONNX output against n40c INT8/INT4 simulation on the compiled .n40 file.
    Check {
        model: PathBuf,
        n40: PathBuf,
        /// Optional float32 .npy evaluation input(s), comma-separated or repeatable for multi-input models.
        #[arg(long = "inputs", value_delimiter = ',')]
        inputs: Vec<PathBuf>,
        #[arg(long)]
        input: Option<PathBuf>,
        #[arg(long, default_value_t = 2)]
        samples: usize,
        /// Fail if mean cosine similarity falls below this threshold.
        #[arg(long, default_value_t = 0.99)]
        min_cosine: f64,
    },

    /// Measure COCO bounding-box AP on a manifest of captured YOLOv8n heads.
    ScoreYolo(coco::Options),

    /// Decode gathered YOLOv8n 64/80-channel INT8 head pairs to [1,84,N] FP32.
    DecodeYolo {
        file: PathBuf,
        raw: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
    },

    /// Generate synthetic ONNX models (linear, conv, conv-bn-relu, mlp, transformer, residual, inverted, se, pyramid).
    Testgen {
        kind: String,
        #[arg(short, long)]
        output: PathBuf,
    },

    /// Attach or update @MMA xylo_ext metadata on an .n40 v7/v8 file while preserving @BDY bytes.
    ExtAttach {
        /// Input .n40 file.
        input: PathBuf,
        /// Path to xylo_ext JSON file.
        #[arg(long)]
        ext: PathBuf,
        /// Output .n40 file path.
        #[arg(short, long)]
        output: PathBuf,
    },

    /// Inspect @MMA xylo_ext metadata embedded inside an .n40 v7/v8 file.
    ExtInspect { file: PathBuf },

    /// Build a unified .n40pack (N40P v1) bundle from subgraphs, host tensors, and tokenizer.
    Bundle {
        /// Output .n40pack file path.
        #[arg(short, long)]
        out: PathBuf,
        /// Optional XyloArch or full XyloExt JSON file.
        #[arg(long)]
        arch: Option<PathBuf>,
        /// Optional full XyloExt JSON file.
        #[arg(long)]
        ext: Option<PathBuf>,
        /// Packaged .n40 subgraphs in `name=path` form (repeatable).
        #[arg(long = "n40", required = true)]
        n40s: Vec<String>,
        /// Packaged host tensors in `name=path` form (repeatable).
        #[arg(long = "host-tensor")]
        host_tensors: Vec<String>,
        /// Optional tokenizer.json file.
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        /// Optional chat template file.
        #[arg(long)]
        chat_template: Option<PathBuf>,
        /// Maximum streaming chunk size in MiB (1..=64).
        #[arg(long, default_value_t = 64)]
        chunk_mib: u64,
        /// Chunk compression codec: none, lz4, zstd.
        #[arg(long, default_value = "none")]
        compress: String,
    },

    /// Pack a Hugging Face vendor/*-npu40-rb directory into a single .n40pack bundle.
    PackHfBundle {
        /// Hugging Face bundle directory containing decoder.n40, config.json, tokenizer.json, etc.
        hf_dir: PathBuf,
        /// Output .n40pack file path.
        #[arg(short, long)]
        output: PathBuf,
        /// Maximum streaming chunk size in MiB (1..=64).
        #[arg(long, default_value_t = 64)]
        chunk_mib: u64,
        /// Chunk compression codec: none, lz4, zstd.
        #[arg(long, default_value = "none")]
        compress: String,
    },

    /// Add prompt programs to a finished pack or replace existing prompt programs.
    /// Weights, scales, parameters, one-row programs and their addresses stay as they are.
    AddPromptPrograms {
        input: PathBuf,
        /// New .n40pack file. Without it, the command only checks that the input can be extended.
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Maximum concurrent projections and compression jobs (default: up to eight available CPUs).
        #[arg(long, value_name = "N")]
        jobs: Option<std::num::NonZeroUsize>,
        /// Replace existing prompt variants on dense projections. Keep the row counts
        /// of each projection unless --rows is given. The output file must still be new.
        #[arg(long, conflicts_with = "expert_rows")]
        replace: bool,
        /// Keep A16 inputs in local SRAM where this saves reads on dense Global4/8 projections.
        /// With --replace and explicit --rows, also add rows to eligible decode-only projections.
        #[arg(long)]
        reuse_prompt_inputs: bool,
        /// Rows per program for the dense projections, for example 64.
        #[arg(long, value_delimiter = ',')]
        rows: Vec<usize>,
        /// Rows per program for the expert projections, for example 4,8.
        #[arg(long, value_delimiter = ',')]
        expert_rows: Vec<usize>,
        /// Simulate the first projection of each shape. Replace with reuse compares the original
        /// prompt at matching rows if present. Other comparisons use decode or the old M128 prompt.
        #[arg(long)]
        simulate: bool,
    },

    /// Inspect and optionally verify a .n40pack (N40P v3/v4) unified bundle.
    InspectBundle {
        file: PathBuf,
        /// Verify header, manifest, TOC, chunk, and entry CRC-32 + SHA-256 digests, and that the
        /// manifest names variant_io_v1 if a program needs it.
        #[arg(long)]
        verify: bool,
        /// Only list replayed multiplies that fail structural replay validation, over all
        /// programs in the bundle. Reads the programs, not the weights.
        #[arg(long, conflicts_with = "verify")]
        new_shapes: bool,
        /// Write one JSON record per dispatch variant, with replay keys and warm DDR traffic.
        #[arg(long, requires = "new_shapes", conflicts_with = "ran")]
        shape_report: bool,
        /// Reference bundles to compare against. --new-shapes then also lists every matrix size
        /// that none of them has: bits, inputs, outputs, core mode and rows.
        #[arg(long, value_name = "FILE", num_args = 1.., requires = "new_shapes")]
        ran: Vec<PathBuf>,
    },

    /// Generate the PCIe NPU card micro-probe suite (.n40 + reference vectors).
    ProbeSuite {
        /// Output directory for generated .n40 probes, .i8/.f32 vectors, and manifest.json.
        #[arg(short, long)]
        out: PathBuf,
        /// Also emit full-scale skt/A.X-3.1-Light projection shape probes (08..11: 4096x4096, 10880x4096, 4096x10880).
        #[arg(long)]
        ax31: bool,
    },

    /// Generate the 30-probe `P2-01..P2-20` PCIe NPU card ISA micro-probe suite (all < 32 KiB, risk-ordered).
    ProbeSuiteP2 {
        /// Output directory for generated P2 .n40 probes, vectors, and manifest.json.
        #[arg(short, long)]
        out: PathBuf,
    },

    /// Generate the PCIe NPU card A16/O16 activation behaviour-and-timing micro-probe suite.
    ProbeSuiteA16 {
        /// Output directory for generated A16 .n40 probes, raw vectors, and a16_manifest.json.
        #[arg(short, long)]
        out: PathBuf,
    },

    /// Generate the Phase G2.0 batched prefill (`M > 1`) PCIe NPU card micro-probe suite.
    ProbeSuiteG2 {
        /// Output directory for generated G2.0 .n40 probes, raw vectors, and g2_manifest.json.
        #[arg(short, long)]
        out: PathBuf,
    },

    /// Generate VM-qualified PCIe NPU card timing and numerics characterization probes.
    ProbeSuiteChar {
        /// Directory for .n40 carriers, raw vectors, and char_manifest.json.
        #[arg(short, long)]
        out: PathBuf,
        /// Comma-separated family selection (C1–C8, N1–N12). Defaults to all families.
        #[arg(long, alias = "families", value_delimiter = ',')]
        family: Vec<n40c_target::CharFamily>,
        /// Generate the rounding and accumulation order follow-up probes only.
        #[arg(long, conflicts_with = "family")]
        w4b: bool,
        /// Generate only probes distinguishing A16 tile positions.
        #[arg(long, conflicts_with_all = ["family", "w4b"])]
        w4c: bool,
        /// Generate only the arch-mac resident MAC rate-by-width probes.
        #[arg(long, conflicts_with_all = ["family", "w4b", "w4c"])]
        arch_mac: bool,
        /// Generate only the arch-dma unit concurrency and SRAM placement probes.
        #[arg(long, conflicts_with_all = ["family", "w4b", "w4c", "arch_mac"])]
        arch_dma: bool,
        /// Generate only the arch-spm cluster L2 window copy probes.
        #[arg(long, conflicts_with_all = ["family", "w4b", "w4c", "arch_mac", "arch_dma"])]
        arch_spm: bool,
        /// Generate only one arch-gap follow-up suite: dma (u0/u5 overlap at 384-768 B), mac
        /// (resident MAC loops at M = 32 and 64 with several K tiles per pass) or o8 (one O8
        /// shape with 16 K tiles per pass).
        #[arg(long, value_enum, conflicts_with_all = ["family", "w4b", "w4c", "arch_mac", "arch_dma", "arch_spm", "offload_cmax", "offload_vec"])]
        arch_gap: Option<ArchGapArg>,
        /// Generate only the NPU-offload column-max (softmax row max) MaxPool probes.
        #[arg(long, conflicts_with_all = ["family", "w4b", "w4c", "arch_mac", "arch_dma", "arch_spm"])]
        offload_cmax: bool,
        /// Generate only the NPU-offload attention VEC characterization carriers for one
        /// operation (`v10` Kᵀ insert, `v12` Kᵀ new tile, `v38` row max, `e0r`/`e8r` multi-row SFU: no
        /// expected outputs; `qkt`: q·Kᵀ on the GEMM generator, with Npu40Vm expected outputs).
        #[arg(long, conflicts_with_all = ["family", "w4b", "w4c", "arch_mac", "arch_dma", "arch_spm", "offload_cmax"])]
        offload_vec: Option<String>,
        /// Generate only one phase of the replay grid (GEMMs over core modes, widths, rows and K):
        /// `decode`, `batched`, `served`, `long`, `unchecked`, `widths`, `rows`, `wide`, `ladder`, `reload` or
        /// `reload-global`.
        #[arg(long, conflicts_with_all = ["family", "w4b", "w4c", "arch_mac", "arch_dma", "arch_spm", "arch_gap", "offload_cmax", "offload_vec"])]
        replay_grid: Option<String>,
        /// Stop after at most this many qualified programs.
        #[arg(long)]
        max_programs: Option<usize>,
    },

    /// Compile a Llama-family LLM (e.g., skt/A.X-3.1-Light) into a native PCIe NPU card .n40pack bundle.
    CompileLlm {
        /// Local Hugging Face model directory (config.json + *.safetensors).
        #[arg(long)]
        model_dir: Option<PathBuf>,
        /// Hugging Face repo ID in local HF cache (e.g., skt/A.X-3.1-Light).
        #[arg(long)]
        hf: Option<String>,
        /// Compile a deterministic synthetic 2-layer Llama (h=256, int=512, kv_heads=4) for testing.
        #[arg(long)]
        synthetic_llama: bool,
        /// Output .n40pack bundle path (required unless --bits-search-budget is given).
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Bound the number of in-flight projections and enable reuse of MoE bank programs.
        /// Each job can hold decoded weights, packed output and quantization scratch.
        /// The input expert bank and accumulated output pack are outside this bound.
        #[arg(long)]
        jobs: Option<std::num::NonZeroUsize>,
        /// Print elapsed seconds and bytes by build stage.
        #[arg(long)]
        timings: bool,
        /// Weight bitwidth for transformer projections: 2 (W2xA8), 4 (W4xA8 OC_pair_B32), 6 (W6 planes, A16 input), or 8 (W8xA8).
        #[arg(long, default_value_t = 4)]
        bits: u8,
        /// Weight bitwidth for lm_head: 2, 4, 6 (W6 planes, A16 input), or 8.
        #[arg(long, default_value_t = 4)]
        lm_head_bits: u8,
        /// Input activation bitwidth across all projections: 8 (INT8, default) or 16 (two signed 8-bit planes, high then low).
        /// Emits N40P v2 (`required_features: ["a16_s8s8_v1"]`) when set to 16.
        #[arg(long, default_value_t = 8)]
        act_bits: u8,
        /// Output activation bitwidth across all projections: 8 (INT8, default) or 16 (two signed 8-bit planes, high then low).
        /// Emits N40P v2 (`required_features: ["a16_s8s8_v1"]`) when set to 16.
        #[arg(long, default_value_t = 8)]
        out_bits: u8,
        /// Promote selected projections to 16-bit input activations (`none`, `all`, `sensitive`, or CSV roles).
        #[arg(long)]
        a16_projs: Option<String>,
        /// Promote selected projections to 16-bit output activations (`none`, `all`, `sensitive`, or CSV roles).
        #[arg(long)]
        o16_projs: Option<String>,
        /// Weight quantization method: mse, minmax, smoothquant, or gptq (activation Hessian).
        #[arg(long, default_value = "mse")]
        weights: String,
        /// Fit W4 GPTQ weights on [-8, 7]: code -8 and both signed extrema in the scale search.
        /// Default for --weights gptq on Llama-family and Qwen models; Gemma 4 builds use it only
        /// with this flag, and Raon-1-nano builds stay on [-7, 7].
        #[arg(long, conflicts_with = "no_w4_full_range")]
        w4_full_range: bool,
        /// Keep W4 GPTQ weights on [-7, 7]: the codes and pack bytes of GPTQ builds made before
        /// [-8, 7] became the default. Other --weights methods always use [-7, 7].
        #[arg(long)]
        no_w4_full_range: bool,
        /// Core dispatch mode: single, global4 (1-doorbell 4-core), or global8 (2-doorbell 8-core).
        /// Defaults to single, or global8 with --synthetic-llama.
        #[arg(long)]
        core_mode: Option<String>,
        /// Promote selected layers to W8xA8 (e.g., `edges`, `first2`, `last2`, `0,1,-1`, `0..2`).
        #[arg(long)]
        mixed_w8_layers: Option<String>,
        /// Promote selected projections to W8xA8 across all layers (e.g., `down_proj,o_proj,lm_head`).
        #[arg(long)]
        mixed_w8_projs: Option<String>,
        /// Per-projection weight widths from a JSON file:
        /// `{"rules": [{"layers": "*", "role": "gate_up_proj", "bits": 6}, ...]}`. `layers` takes
        /// `*` or the --mixed-w8-layers syntax, `role` the --mixed-w8-projs role names, `bits`
        /// 2, 4, 6 (W6 planes, 16-bit input only) or 8. Later rules override earlier ones, and
        /// the map takes precedence over --bits, --lm-head-bits and the --mixed-w8-* options.
        #[arg(long)]
        bits_map: Option<PathBuf>,
        #[command(flatten)]
        quant: Box<LlmQuantArgs>,
        /// N40 container version for each projection subgraph: 7 or 8.
        #[arg(long, default_value_t = 7)]
        n40_version: u16,
        /// Maximum streaming chunk size in MiB (1..=64).
        #[arg(long, default_value_t = 64)]
        chunk_mib: u64,
        /// Chunk compression codec: none, lz4, zstd.
        #[arg(long, default_value = "none")]
        compress: String,
        /// Optional limit on number of transformer layers compiled.
        #[arg(long)]
        max_layers: Option<usize>,
        /// Optional comma-separated calibration token IDs (runs exact FP32 SmoothQuant + per-channel calibration).
        #[arg(long)]
        calib_tokens: Option<String>,
        /// Optional file of whitespace/comma-separated calibration token IDs (chunked by --calib-seq-len).
        #[arg(long)]
        calib_tokens_file: Option<PathBuf>,
        /// Directory containing Inkling-2-Mini solver codes and output scales.
        #[arg(long, conflicts_with_all = ["synthetic_llama", "bits_search_budget"])]
        ready_codes: Option<PathBuf>,
        /// Causal chunk length when reading --calib-tokens-file (default 256).
        #[arg(long, default_value_t = 256)]
        calib_seq_len: usize,
        /// Explicitly allow A16/O16 compilation without calibration data (permits synthetic
        /// weight-RMS fallback output scales; for diagnostics/tests only).
        #[arg(long)]
        allow_uncalibrated_a16: bool,
        /// Output range of 16-bit-output projections relative to the calibrated range: 1, 2 or
        /// 4 (1 = the calibrated O8 range). 4 keeps tokens outside the calibration set from
        /// clipping at about 13-bit resolution
        #[arg(long, default_value_t = O16Headroom::X1, value_parser = parse_o16_headroom)]
        o16_out_headroom: O16Headroom,
        /// Optional SmoothQuant migration exponent (default: auto 0.85 for W8, 0.50 for W4, 0.0 with --hadamard).
        #[arg(long)]
        smooth_alpha: Option<f32>,
        /// Enable orthogonal block Walsh-Hadamard weight+activation rotation (`H^2 = I`, default max block 2048).
        /// Emits N40P v2 (`required_features: ["hadamard_block_v1"]`), which N40P v1-only runtimes reject loudly.
        #[arg(long)]
        hadamard: bool,
        /// Override max power-of-2 Walsh-Hadamard block size (implies --hadamard / N40P v2 when > 1, default 2048).
        #[arg(long)]
        hadamard_block: Option<usize>,
        /// Output-channel shard count per projection for multi-core parallel dispatch (1, 2, 4, or 8).
        #[arg(long, default_value_t = 1)]
        oc_shards: usize,
        /// Vertically fuse Q/K/V and Gate/Up projections per layer (cuts host-NPU sync waves by 43%).
        #[arg(long)]
        fuse_qkv_mlp: bool,
        /// Opt-in batched prefill row count (`0`/`1` = disabled; e.g. `32` or `64`). Emits dual-variant
        /// N40v8 (`decode_m1` + `prefill_m{M}`) body carriers sharing resident weights (`batched_gemm_v1`).
        #[arg(long, default_value_t = 0)]
        prefill_batch: usize,
        /// Rows per prompt program of the expert projections, for example 4,8. Only for
        /// mixture-of-experts models.
        #[arg(long, value_delimiter = ',')]
        expert_rows: Vec<usize>,
        /// Override the prefill row count for a body projection (repeatable).
        #[arg(long, value_name = "ROLE=ROWS")]
        prefill_rows: Vec<String>,
        /// Keep A16 input passes in local SRAM across Global8 prompt output groups.
        #[arg(long)]
        reuse_prompt_inputs: bool,
        /// Hybrid mode: emit M=1 decode (and lm_head) in 1-doorbell 4-core Global4 reading all 4
        /// DDR banks while keeping batched prefill in full 8-core Global8 (0 B extra weights).
        #[arg(long)]
        decode_global4: bool,
        /// Export all 7 real Layer-0 projections + calibrated inputs + expected.i8 probes into DIR.
        #[arg(long)]
        export_layer0_probes: Option<PathBuf>,
        /// Verify compiled .n40pack logits against exact FP32 reference on CPU (best for synthetic/small models).
        #[arg(long)]
        verify: bool,
        /// Request NPU attention offload (currently unimplemented; returns an error listing pending
        /// ops). Without the flag the build is unchanged.
        #[arg(long)]
        npu_offload: bool,
        /// Optional external Host PLE INT2-b32 sidecar output path for `qwen4_moe` models.
        #[arg(long)]
        ple_out: Option<PathBuf>,
    },

    /// Evaluate host-simulated WikiText/held-out KL and PPL of a .n40pack LLM vs FP32 safetensors.
    EvalLlmKl {
        /// Local Hugging Face model directory (config.json + *.safetensors).
        #[arg(long)]
        model_dir: Option<PathBuf>,
        /// Hugging Face repo ID in local HF cache (e.g., Qwen/Qwen3-1.7B).
        #[arg(long)]
        hf: Option<String>,
        /// Compiled .n40pack bundle to evaluate.
        #[arg(long)]
        pack: PathBuf,
        /// File of whitespace/comma-separated held-out token IDs.
        #[arg(long)]
        tokens_file: PathBuf,
        /// Independent causal sequence length per chunk (default 512).
        #[arg(long, default_value_t = 512)]
        seq_len: usize,
        /// Maximum number of chunks to evaluate (default 4 -> 2048 tokens).
        #[arg(long, default_value_t = 4)]
        max_chunks: usize,
        /// Optional external Host PLE INT2-b32 sidecar file for `qwen4_moe` packs.
        #[arg(long)]
        ple_file: Option<PathBuf>,
        /// Optional JSON summary output path.
        #[arg(long)]
        json_out: Option<PathBuf>,
    },

    /// Verify exact FP32 Gemma 4 forward pass against a Hugging Face PyTorch golden JSON.
    CheckGemma4Golden {
        /// Local Hugging Face Gemma 4 model directory.
        #[arg(long)]
        model_dir: PathBuf,
        /// Golden JSON file produced by Hugging Face transformers FP32 reference.
        #[arg(long)]
        golden_json: PathBuf,
    },

    /// Compile a Gemma 4 multimodal encoder sidecar (`vision`, `audio`, or `unified`) to .n40pack.
    CompileGemma4Mm {
        /// Local Hugging Face Gemma 4 model directory.
        #[arg(long)]
        model_dir: PathBuf,
        /// Modality to compile: `vision` (E2B/E4B), `audio` (E2B/E4B), or `unified` (12B).
        #[arg(long)]
        modality: String,
        /// Output .n40pack bundle path.
        #[arg(short, long)]
        output: PathBuf,
        /// OC shards per projection (default 4 for 4-core gang dispatch).
        #[arg(long, default_value_t = 4)]
        oc_shards: usize,
        /// Enable orthogonal block Walsh-Hadamard rotation on inputs and weights.
        #[arg(long)]
        hadamard: bool,
        /// Core dispatch mode: single, global4, or global8.
        #[arg(long, default_value = "single")]
        core_mode: String,
        /// Optional batched GEMM row count (e.g. 64 or 128) to emit N40v8 dual-variant subgraphs
        /// for multi-patch vision / multi-frame audio acceleration (`0` = M=1 only).
        #[arg(long, default_value_t = 0)]
        prefill_batch: usize,
    },

    /// Compile any single- or multi-input ONNX model into an NPU-executable .n40pack bundle.
    ///
    /// Dense `Conv2d` (`1x1` and `kxk` via tiled `im2col`) and `Linear`/`Gemm` layers compile to
    /// PCIe NPU card GEMM `.n40` subgraphs, while depthwise convolutions,
    /// elementwise ops, normalizations, and N-D spatial ops (`Concat`, `Split`, `Slice`, `Resize`)
    /// run in the structured host graph plan.
    CompileOnnxPack {
        /// Input ONNX model file.
        model: PathBuf,
        /// Output .n40pack file path.
        #[arg(short, long)]
        output: PathBuf,
        /// Optional float32 .npy calibration samples (batch on axis 0; repeatable or comma-separated for multi-input ONNX).
        #[arg(long, value_delimiter = ',')]
        calib: Vec<PathBuf>,
        /// Number of synthetic calibration samples if --calib is omitted.
        #[arg(long, default_value_t = 4)]
        calib_samples: usize,
        /// Weight quantization method: minmax, mse.
        #[arg(long, default_value = "mse")]
        weights: String,
        /// Weight bitwidth: 8 or 4.
        #[arg(long, default_value_t = 8)]
        bits: u8,
        /// Target PCIe NPU card core mode: single, global4, global8.
        #[arg(long, default_value = "global8")]
        mode: String,
        /// Maximum spatial/batch rows per batched NPU GEMM dispatch.
        #[arg(long, default_value_t = 512)]
        max_m_chunk: usize,
        /// Minimum MAC count required to offload a dense Conv2d/Linear node to the NPU (0 = all).
        #[arg(long, default_value_t = 0)]
        min_npu_macs: u64,
        /// Headroom multiplier on calibrated per-channel output scales.
        #[arg(long, default_value_t = 1.35)]
        out_headroom: f32,
        /// Use A16->O16 (two signed 8-bit planes, high then low) for M=1 NPU Linear layers.
        #[arg(long)]
        a16_linear: bool,
        /// Optional JSON summary output path.
        #[arg(long)]
        json_out: Option<PathBuf>,
    },

    /// Compare FP32 ONNX output against simulated execution of an ONNX .n40pack bundle.
    CheckOnnxPack {
        /// Reference ONNX model file.
        model: PathBuf,
        /// Compiled .n40pack file.
        pack: PathBuf,
        /// Optional float32 .npy evaluation input(s), comma-separated or repeatable for multi-input models.
        #[arg(long = "inputs", value_delimiter = ',')]
        inputs: Vec<PathBuf>,
        /// Number of synthetic samples if --inputs is omitted.
        #[arg(long, default_value_t = 2)]
        samples: usize,
        /// Fail if mean cosine similarity falls below this threshold.
        #[arg(long, default_value_t = 0.99)]
        min_cosine: f64,
    },

    /// Verify exact FP32 Gemma 4 multimodal encoder output against a PyTorch golden JSON.
    CheckGemma4MmGolden {
        /// Local Hugging Face Gemma 4 model directory.
        #[arg(long)]
        model_dir: PathBuf,
        /// Modality: `vision`, `audio`, `unified_vision`, or `unified_audio`.
        #[arg(long)]
        modality: String,
        /// Golden JSON file produced by Hugging Face transformers FP32 reference.
        #[arg(long)]
        golden_json: PathBuf,
    },
}

/// Read `--imatrix` and check `--imatrix-weight` (`[0, 1]`, default 1) and `--imatrix-lambda`
/// (`>= 0`, default [`IMATRIX_GPTQ_LAMBDA`]).
fn load_imatrix_options(
    path: &Path,
    weight: Option<f64>,
    lambda: Option<f64>,
) -> Result<ImatrixOptions> {
    let weight = weight.unwrap_or(1.0);
    if !(0.0..=1.0).contains(&weight) {
        bail!("--imatrix-weight {weight} is outside [0, 1]");
    }
    let lambda = check_imatrix_lambda(lambda.unwrap_or(IMATRIX_GPTQ_LAMBDA))?;
    let raw =
        std::fs::read(path).with_context(|| format!("reading --imatrix {}", path.display()))?;
    let imatrix =
        Imatrix::parse(&raw).with_context(|| format!("parsing --imatrix {}", path.display()))?;
    Ok(ImatrixOptions {
        imatrix,
        sha256: hex_encode(&sha256_bytes(&raw)),
        weight,
        lambda,
    })
}

/// Check an `--imatrix-lambda` value: finite and `>= 0`.
fn check_imatrix_lambda(lambda: f64) -> Result<f64> {
    if !lambda.is_finite() || lambda < 0.0 {
        bail!("--imatrix-lambda {lambda} must be finite and >= 0");
    }
    Ok(lambda)
}

/// Parse `--bits-search-widths` (`8,6,4`): widths from 2, 4, 6 and 8.
fn parse_bits_widths(s: &str) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    for tok in s.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        let w: u8 = tok
            .parse()
            .with_context(|| format!("invalid --bits-search-widths entry {tok:?}"))?;
        if !matches!(w, 2 | 4 | 6 | 8) {
            bail!("--bits-search-widths: {w} is not 2, 4, 6 or 8");
        }
        if !out.contains(&w) {
            out.push(w);
        }
    }
    if out.is_empty() {
        bail!("--bits-search-widths is empty");
    }
    Ok(out)
}

fn print_bits_search(report: &BitsSearchReport, search: &BitsSearchOptions, out: &Path) {
    let mib = |b: f64| b / (1024.0 * 1024.0);
    let source = match search.sensitivity {
        None => "proxy relative output error",
        Some(ExternalSensitivity::Table(_)) => "external table",
        Some(ExternalSensitivity::Probe(_)) => "imatrix dKL probe",
    };
    let mut counts: std::collections::BTreeMap<u8, usize> = std::collections::BTreeMap::new();
    for &w in &report.choice.widths {
        *counts.entry(w).or_default() += 1;
    }
    let counts: Vec<String> = counts
        .iter()
        .rev()
        .map(|(w, n)| format!("W{w} x{n}"))
        .collect();
    println!(
        "Bits search: {} projections, budget {:.3} bpw ({:.2} MiB), chose {:.2} MiB ({:.3} bpw): {}; summed sensitivity {:.6e} ({source})",
        report.projections.len(),
        search.budget_bpw,
        mib(report.budget_bytes),
        mib(report.choice.bytes),
        report.choice.bytes * 8.0 / report.total_params.max(1) as f64,
        counts.join(", "),
        report.choice.objective,
    );
    if report.w6_skipped > 0 {
        println!(
            "  {} projections have 8-bit inputs, so W6 was no candidate for them",
            report.w6_skipped
        );
    }
    if report.without_data > 0 {
        println!(
            "  {} projections had no external sensitivity and keep the widest width",
            report.without_data
        );
    }
    println!("  --bits-search-out: {}", out.display());
}

/// `imatrix.datasets` entry for the calibration tokens: the file name of `--calib-tokens-file`,
/// or `calib-tokens` for an inline `--calib-tokens` list.
fn calib_dataset_name(file: Option<&Path>) -> String {
    file.and_then(Path::file_name)
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "calib-tokens".to_string())
}

/// Write `--imatrix-out`: the calibration statistics as a GGUF importance matrix with
/// `chunks = (chunk_count, chunk_size)`.
fn write_calib_imatrix(
    path: &Path,
    cfg: &LlamaConfig,
    calib: &LlamaCalibData,
    n_layers: usize,
    dataset: String,
    chunks: (usize, usize),
) -> Result<()> {
    let to_u32 = |v: usize| u32::try_from(v).unwrap_or(u32::MAX);
    let imx = calib_to_imatrix(
        cfg,
        calib,
        n_layers,
        vec![dataset],
        to_u32(chunks.0),
        to_u32(chunks.1),
    )?;
    let bytes = imx.to_gguf_bytes()?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, &bytes).with_context(|| format!("writing {}", path.display()))?;
    println!(
        "  --imatrix-out: {} ({} entries, {} chunks of {} tokens, {} bytes)",
        path.display(),
        imx.entries.len(),
        chunks.0,
        chunks.1,
        bytes.len()
    );
    Ok(())
}

fn parse_weight_method(s: &str) -> Result<WeightQuantMethod> {
    match s.to_ascii_lowercase().as_str() {
        "minmax" => Ok(WeightQuantMethod::MinMax),
        "mse" => Ok(WeightQuantMethod::MseClip),
        "smoothquant" => Ok(WeightQuantMethod::SmoothQuant { alpha: 0.5 }),
        "gptq" => Ok(WeightQuantMethod::Gptq {
            damp_percent: 0.01,
            actorder: true,
            block_size: 256,
        }),
        other => {
            bail!("unknown --weights method {other:?} (expected: minmax, mse, smoothquant, gptq)")
        }
    }
}

fn parse_act_method(s: &str) -> Result<ActQuantMethod> {
    let low = s.to_ascii_lowercase();
    if low == "minmax" {
        Ok(ActQuantMethod::MinMax)
    } else if low == "mse" {
        Ok(ActQuantMethod::Mse)
    } else if let Some(rest) = low.strip_prefix('p') {
        let p: f32 = rest
            .parse()
            .with_context(|| format!("invalid percentile {s:?}"))?;
        if !(50.0..=100.0).contains(&p) {
            bail!("percentile must be between 50 and 100");
        }
        Ok(ActQuantMethod::Percentile(p))
    } else {
        bail!("unknown --act method {s:?} (expected: minmax, mse, p99.99)")
    }
}

fn parse_core_mode(s: &str) -> Result<CoreMode> {
    match s.to_ascii_lowercase().as_str() {
        "single" => Ok(CoreMode::Single),
        "multi" => Ok(CoreMode::Multi),
        "global4" => Ok(CoreMode::Global4),
        "global8" => Ok(CoreMode::Global8),
        "all" => Ok(CoreMode::All),
        other => bail!("unknown --mode {other:?} (expected: single, multi, global4, global8, all)"),
    }
}

/// Read a file. With a `target`, a file for another one is refused.
fn load_n40(path: &Path, target: Option<TargetProfile>) -> Result<(Vec<u8>, N40File)> {
    let raw = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let n40 = N40File::parse(&raw).with_context(|| format!("parsing {}", path.display()))?;
    if let Some(target) = target {
        target
            .require(n40.header.target_arch, n40.header.format_version)
            .with_context(|| format!("reading {}", path.display()))?;
    }
    Ok((raw, n40))
}

fn load_target_n40(path: &Path, target: TargetProfile) -> Result<N40File> {
    use std::io::Read;
    let mut file =
        std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut prefix = [0; 12];
    file.read_exact(&mut prefix)
        .with_context(|| format!("reading header from {}", path.display()))?;
    target.require_prefix(&prefix)?;
    let mut raw = Vec::from(prefix);
    file.read_to_end(&mut raw)?;
    let n40 = N40File::parse(&raw)?;
    target.require(n40.header.target_arch, n40.header.format_version)?;
    Ok(n40)
}

/// What a check of the memory order found. Both parts are empty if it found nothing.
#[derive(Default)]
struct OrderNote {
    /// The accesses without a guaranteed order.
    open: Vec<String>,
    /// Why a run could not be checked.
    unchecked: Option<String>,
}

impl OrderNote {
    /// Check one run. The first run with a finding is the one reported.
    fn add(&mut self, trace: &timing::NativeTrace) {
        if !self.open.is_empty() {
            return;
        }
        let open = match timing::unordered(trace) {
            Ok(open) if open.is_empty() => return,
            Ok(open) => open,
            Err(e) => return self.failed(&e),
        };
        self.open.push(format!(
            "order not guaranteed for {} pair(s) of memory accesses; \
             if execution reorders them, outputs can be wrong without an error",
            open.len()
        ));
        for gap in [
            timing::OrderGap::Reload,
            timing::OrderGap::EarlyRead,
            timing::OrderGap::Overwrite,
        ] {
            let mut pairs = open.iter().filter(|(g, _)| *g == gap).map(|(_, c)| c);
            if let Some(first) = pairs.next() {
                self.open.push(format!(
                    "{} x {gap}, for example {} PC {:#x} and {} PC {:#x}",
                    pairs.count() + 1,
                    first.earlier.core.label(),
                    first.earlier_pc,
                    first.later.core.label(),
                    first.later_pc
                ));
            }
        }
    }

    /// Keep the first line of the reason. A deadlock lists every waiting step after it.
    fn failed(&mut self, why: &dyn std::fmt::Display) {
        let why = why.to_string();
        let line = why.lines().next().unwrap_or_default();
        self.unchecked
            .get_or_insert(format!("memory order not checked: {line}"));
    }

    fn lines(&self) -> impl Iterator<Item = &String> {
        self.open.iter().chain(&self.unchecked)
    }
}

/// The memory order in the first and the second run of a program on inputs of zeros.
fn program_order_note(n40: &N40File) -> OrderNote {
    let mut note = OrderNote::default();
    let mut run = || -> Result<()> {
        let mut vm = Npu40Vm::new(VmConfig::default())?;
        let mut prog = vm.load_n40(n40)?;
        let inputs = prog
            .inputs
            .iter()
            .map(|(desc, _)| Ok(vec![0i8; checked_tensor_len(desc.padded_shape, "input")?]))
            .collect::<Result<Vec<_>>>()?;
        let inputs: Vec<&[i8]> = inputs.iter().map(Vec::as_slice).collect();
        for id in 0..2 {
            let dispatch = timing::Dispatch { id };
            note.add(&timing::capture(&mut vm, &mut prog, &inputs, &dispatch)?.1);
        }
        Ok(())
    };
    if let Err(e) = run() {
        note.failed(&e);
    }
    note
}

fn is_n40pack(path: &Path) -> Result<bool> {
    use std::io::Read;
    let mut magic = [0; 4];
    let mut file =
        std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    Ok(file.read(&mut magic)? == magic.len() && magic == n40c_ext::N40P_MAGIC)
}

/// Check every program of a bundle, and that the bundle names the features they need.
fn validate_pack(path: &Path, target: Option<TargetProfile>) -> Result<bool> {
    let pack = N40PackReader::from_file(std::fs::File::open(path)?)
        .with_context(|| format!("parsing {}", path.display()))?;
    let (mut programs, mut failed) = (0usize, 0usize);
    let entries = pack.manifest.entries.iter();
    for entry in entries.filter(|e| e.kind == EntryKind::N40Subgraph) {
        programs += 1;
        let check = || -> Result<Vec<String>> {
            let n40 = N40File::parse(&pack.read_entry(&entry.name)?)?;
            if let Some(target) = target {
                target.require(n40.header.target_arch, n40.header.format_version)?;
            }
            let rep = validate_container(&n40);
            let mut errors: Vec<String> = rep
                .errors()
                .map(|f| format!("{}: {}", f.location, f.message))
                .collect();
            if let Err(e) = pack.check_program_features(&entry.name, &n40) {
                errors.push(e.to_string());
            }
            Ok(errors)
        };
        let errors = check().unwrap_or_else(|e| vec![format!("{e:#}")]);
        failed += usize::from(!errors.is_empty());
        for error in errors.iter().take(20) {
            println!("  [ERROR] {}: {error}", entry.name);
        }
    }
    println!(
        "{} {} (programs={programs}, failed={failed})",
        if failed == 0 { "PASS" } else { "FAIL" },
        path.display()
    );
    Ok(failed == 0)
}

fn sanitize_tensor_filename(name: &str, idx: usize) -> String {
    let clean: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if clean.is_empty() || clean == "." || clean == ".." {
        format!("output_{idx}")
    } else {
        clean
    }
}

fn write_npu40u_output(
    kernel: &n40c_target::npu40u_kernel::Npu40uKernel,
    result: &n40c_sim::VmRunResult,
    output: Option<&Path>,
    raw_output: Option<&Path>,
    dir: Option<&Path>,
    json: bool,
) -> Result<()> {
    let [tensor] = result.outputs.as_slice() else {
        bail!("USB NPU stick kernels require one output tensor");
    };
    let (shape, values) = kernel.output_values(&tensor.data_i8)?;
    let fp = || values.iter().map(|&v| f32::from(v)).collect::<Vec<_>>();
    let signed_bytes = || values.iter().map(|&v| v as i8).collect::<Vec<_>>();
    let raw = || {
        if kernel.output_bits == 16 {
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        } else {
            values.iter().map(|&v| v as u8).collect()
        }
    };
    if let Some(path) = output {
        write_npy_f32(path, &shape, &fp())?;
    }
    if let Some(path) = raw_output {
        std::fs::write(path, raw())?;
    }
    if let Some(dir) = dir {
        std::fs::create_dir_all(dir)?;
        write_npy_f32(dir.join("output.npy"), &shape, &fp())?;
        if kernel.output_bits == 16 {
            write_npy_i16(dir.join("output.i16.npy"), &shape, &values)?;
        } else {
            write_npy_i8(dir.join("output.i8.npy"), &shape, &signed_bytes())?;
        }
        std::fs::write(dir.join("output.bin"), raw())?;
    }
    if json {
        println!(
            "{}",
            serde_json::json!({
                "target": "npu40u-rb-usb",
                "execution": "simulator-only",
                "shape": shape,
                "output_bits": kernel.output_bits,
                "first_values": &values[..values.len().min(16)],
            })
        );
    } else {
        println!(
            "USB NPU stick USB simulator output {shape:?} O{}",
            kernel.output_bits
        );
    }
    Ok(())
}

/// List the replayed multiplies of a finished bundle that fail structural replay validation.
fn print_new_shapes(path: &Path) -> Result<()> {
    let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let pack = N40PackReader::from_file(file)?;
    let (mut rows, mut first) = (BTreeSet::new(), BTreeSet::new());
    let mut shapes = BTreeSet::new();
    let mut new = BTreeMap::new();
    let (mut entries, mut programs) = (0, 0);
    for entry in &pack.manifest.entries {
        if entry.kind != EntryKind::N40Subgraph {
            continue;
        }
        let n40 = pack.read_programs(&entry.name)?;
        entries += 1;
        let meta = n40c_emit::prompt_programs::metadata(&n40)?;
        match meta["n40c_sim"]["gemm_variants_v1"]["variants"].as_array() {
            Some(variants) => rows.extend(variants.iter().filter_map(|v| v["rows"].as_u64())),
            None => _ = rows.insert(1),
        }
        for bundle in &n40.bundles {
            let is_program = |blob: &&BinBlob| blob.kind == BlobKind::Instructions;
            programs += bundle.blobs.iter().filter(is_program).count();
            if let TailSection::V8InbIvg { inb, .. } = &bundle.tail {
                programs += inb.iter().map(|e| &e.blob).filter(is_program).count();
            }
        }
        let mut census = Census::default();
        census
            .inspect(&n40)
            .map_err(|e| anyhow::anyhow!("{}: {e}", entry.name))?;
        for (widths, geometry, replayed) in census.multiplies() {
            if !replayed {
                first.insert((widths, geometry));
            }
        }
        shapes.extend(census.replays().iter().copied());
        for key in census.replays_without_precedent() {
            new.entry(*key).or_insert(&entry.name);
        }
    }
    for (key, name) in &new {
        let [w, a, o] = key.widths;
        let [_, m, k, r52, r53, r56, r60, r61] = key.geometry;
        println!(
            "{:?} W{w} A{a} O{o} M={m} K={k} r52={r52} r53={r53} r56={r56} r60={r60} r61={r61} {name}",
            key.mode
        );
    }
    println!(
        "{programs} programs in {entries} entries read, for {rows:?} rows, {} first-pass multiply shapes (never checked), {} replayed shapes, {} failing structural replay validation",
        first.len(),
        shapes.len(),
        new.len()
    );
    Ok(())
}

fn print_shape_report(path: &Path) -> Result<()> {
    use n40c_sim::vm::rule5::{ReplayMode, instruction_blobs_variant};
    use serde_json::{Value, json};

    let pack = N40PackReader::from_file(std::fs::File::open(path)?)?;
    let arch = pack.manifest.xylo_ext.xylo_arch.as_ref();
    let components: BTreeMap<_, _> = arch
        .into_iter()
        .flat_map(|arch| &arch.components)
        .map(|c| (c.name.as_str(), c.role.as_str()))
        .collect();
    println!(
        "{}",
        json!({
            "type": "pack",
            "version": 1,
            "pack": pack.manifest.bundle_name,
            "family": arch.map(|arch| arch.family),
            "moe": pack.manifest.expert_table.is_some()
                || arch.and_then(|arch| arch.num_experts).is_some_and(|n| n > 0),
            "experts_per_token": arch.and_then(|arch| arch.num_experts_per_tok),
            "prefill_chunk": arch.and_then(|arch| arch.prefill_chunk_size),
        })
    );
    for entry in &pack.manifest.entries {
        if entry.kind != EntryKind::N40Subgraph {
            continue;
        }
        let n40 = pack.read_programs(&entry.name)?;
        let role = components.get(entry.name.as_str());
        let matrix = load_sim_plan(&n40).ok().and_then(|plan| {
            if let ([op], &[rows, k], &[_, n]) = (
                plan.ops.as_slice(),
                plan.input_shape.as_slice(),
                plan.output_shape.as_slice(),
            ) && let n40c_sim::plan::SimOpKind::Linear { bits, .. } = op.kind
            {
                Some((rows, k, n, [bits, plan.in_act_bits, plan.out_act_bits]))
            } else {
                None
            }
        });
        let null = Value::Null;
        let meta = if n40.mma.is_empty() {
            Value::Null
        } else {
            n40c_emit::prompt_programs::metadata(&n40)?
        };
        let records = meta["n40c_sim"]["gemm_variants_v1"]["variants"].as_array();
        let mut variants = Vec::new();
        if let Some(records) = records {
            if records.is_empty() {
                bail!("{}: empty dispatch table", entry.name);
            }
            for record in records {
                let id = record["id"].as_u64().and_then(|id| u32::try_from(id).ok());
                let rows = record["rows"].as_u64().filter(|&rows| rows > 0);
                let (Some(id), Some(rows)) = (id, rows) else {
                    bail!("{}: invalid dispatch record {record}", entry.name);
                };
                variants.push((Some(id), Some(rows), record));
            }
        } else {
            variants.push((None, matrix.map(|(rows, ..)| rows as u64), &null));
        }
        for (id, rows, record) in variants {
            let mut census = Census::default();
            census
                .inspect_variant(&n40, id)
                .map_err(|e| anyhow::anyhow!("{} variant {id:?}: {e}", entry.name))?;
            let modes: BTreeSet<_> = instruction_blobs_variant(&n40, id)
                .flat_map(|blob| blob.locs.iter().map(|loc| loc.mode_mask & 0xf))
                .collect();
            // A Global4 decode in a Global8 file keeps the file's location mask.
            let decode_global4 = record["core_mode"] == "global4";
            let mode = match (decode_global4, modes.len(), modes.first()) {
                (true, _, _) | (_, 1, Some(3)) => Some("global4"),
                (_, 1, Some(4)) => Some("global8"),
                (_, 1, Some(0)) => Some("single"),
                _ => None,
            };
            let replays: BTreeSet<_> = census
                .replays()
                .iter()
                .copied()
                .map(|mut key| {
                    if decode_global4 {
                        key.mode = ReplayMode::Global4;
                    }
                    key
                })
                .filter(|key| !key.has_precedent())
                .collect();
            let traffic = matrix.map(|_| n40c_emit::prompt_programs::warm_ddr_bytes(&n40, id));
            let (ddr, ddr_error) = match traffic {
                Some(Ok(bytes)) => (Some(bytes), None),
                Some(Err(error)) => (None, Some(error.to_string())),
                None => (None, None),
            };
            println!(
                "{}",
                json!({
                    "type": "variant",
                    "name": entry.name,
                    "role": role,
                    "rows": rows,
                    "mode": mode,
                    "row_splits": record["row_splits"].as_u64().unwrap_or(1),
                    "matrix": matrix.map(|(_, k, n, bits)| (bits, k, n)),
                    "replays": replays,
                    "ddr": ddr,
                    "ddr_error": ddr_error,
                })
            );
        }
    }
    println!("{}", json!({"type": "end"}));
    Ok(())
}

/// A matrix as one program multiplies it.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct MatrixSize {
    /// Weight, input and output bits.
    widths: [u8; 3],
    inputs: usize,
    outputs: usize,
    mode: u32,
    rows: u64,
}

/// The matrix sizes in a bundle, each with the first entry that has it, and the entries that this
/// can't compare. An entry with several core modes or bit widths gives every combination, or with
/// `ran` none, because not every combination has to be in it.
fn matrix_sizes(path: &Path, ran: bool) -> Result<(BTreeMap<MatrixSize, String>, Vec<String>)> {
    let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let pack = N40PackReader::from_file(file)?;
    let (mut sizes, mut others) = (BTreeMap::new(), Vec::new());
    for entry in &pack.manifest.entries {
        if entry.kind != EntryKind::N40Subgraph {
            continue;
        }
        let n40 = pack.read_programs(&entry.name)?;
        let plan = load_sim_plan(&n40).ok().filter(|plan| {
            plan.ops.len() == 1 && plan.input_shape.len() == 2 && plan.output_shape.len() == 2
        });
        // The bits of the whole matrix. A 6-bit matrix is multiplied in a 4-bit and a 2-bit part.
        let plan = plan.and_then(|plan| match plan.ops[0].kind {
            n40c_sim::plan::SimOpKind::Linear { bits, .. } => Some((plan, bits)),
            _ => None,
        });
        let Some((plan, bits)) = plan else {
            others.push(entry.name.clone());
            continue;
        };
        let meta = n40c_emit::prompt_programs::metadata(&n40)?;
        let rows: Vec<u64> = match meta["n40c_sim"]["gemm_variants_v1"]["variants"].as_array() {
            Some(variants) => variants.iter().filter_map(|v| v["rows"].as_u64()).collect(),
            None => vec![plan.input_shape[0] as u64],
        };
        let mut census = Census::default();
        census
            .inspect(&n40)
            .map_err(|e| anyhow::anyhow!("{}: {e}", entry.name))?;
        // A multiply without inputs is a step of the weight fill.
        let widths: BTreeSet<_> = census
            .multiplies()
            .into_iter()
            .filter(|(_, [_, _, inputs, ..], _)| *inputs != 0)
            .map(|([_, a, o], ..)| [bits, a, o])
            .collect();
        let modes: BTreeSet<_> = n40c_sim::vm::rule5::instruction_blobs(&n40)
            .flat_map(|blob| blob.locs.iter().map(|loc| loc.mode_mask & 0xf))
            .collect();
        let combinations = widths.len() * modes.len();
        if combinations == 0 || rows.is_empty() || ran && combinations > 1 {
            others.push(entry.name.clone());
            continue;
        }
        for &widths in &widths {
            for &mode in &modes {
                for &rows in &rows {
                    let size = MatrixSize {
                        widths,
                        inputs: plan.input_shape[1],
                        outputs: plan.output_shape[1],
                        mode,
                        rows,
                    };
                    sizes.entry(size).or_insert_with(|| entry.name.clone());
                }
            }
        }
    }
    Ok((sizes, others))
}

/// List the matrix sizes of a bundle that none of the bundles in `ran` has.
fn print_new_sizes(path: &Path, ran: &[PathBuf]) -> Result<()> {
    let (sizes, others) = matrix_sizes(path, false)?;
    let mut known = BTreeSet::new();
    for path in ran {
        let (sizes, others) = matrix_sizes(path, true)?;
        known.extend(sizes.into_keys());
        for name in others {
            println!("not counted in baseline: {name} in {}", path.display());
        }
    }
    let mut new = 0;
    for (size, name) in sizes.iter().filter(|(size, _)| !known.contains(size)) {
        let [w, a, o] = size.widths;
        let mode = match size.mode {
            0 => "single".into(),
            3 => "global4".into(),
            4 => "global8".into(),
            other => format!("mode {other}"),
        };
        println!(
            "W{w} A{a} O{o} {}x{} {mode} rows={} {name}",
            size.inputs, size.outputs, size.rows
        );
        new += 1;
    }
    for name in &others {
        println!("not a single matrix or without a multiply, not compared: {name}");
    }
    println!(
        "{} matrix sizes, {new} not present in --ran bundles, {} entries not compared",
        sizes.len(),
        others.len()
    );
    Ok(())
}

fn print_added_programs(added: &[Added]) {
    let mut unproven = std::collections::BTreeSet::new();
    for a in added {
        let knobs = &a.shape.knobs;
        println!(
            "{} K={} N={} W{} A{} O{} {:?}: {} projections, one-row programs reproduced {}",
            a.role,
            a.shape.k,
            a.shape.n,
            a.shape.bits,
            knobs.in_act_bits,
            knobs.out_act_bits,
            a.shape.prompt,
            a.entries.len(),
            match a.reproduced {
                Reproduced::Bytes => "byte for byte",
                Reproduced::Commands => "command by command",
            }
        );
        for p in &a.programs {
            println!(
                "  {} rows: {} program bytes each, input {}, output {}",
                p.rows, p.program_bytes, p.input_bytes, p.output_bytes
            );
        }
        if let Some(differences) = &a.prompt_differences {
            println!(
                "  original prompt programs reproduced byte for byte in {}/{} projections, {} changed in output",
                a.entries.len() - differences.len(),
                a.entries.len(),
                a.changed
            );
            for difference in differences {
                println!("  {difference}");
            }
        }
        if a.compared > 0 {
            println!("  simulator: {} output bytes matched", a.compared);
        }
        unproven.extend(a.unproven.iter().copied());
    }
    if !unproven.is_empty() {
        println!("Multiplies failing structural replay validation:");
        for key in unproven {
            println!("  {}", serde_json::to_string(&key).unwrap_or_default());
        }
    }
}

fn main() -> Result<()> {
    let matches = Cli::command().get_matches();
    let cli = Cli::from_arg_matches(&matches).unwrap_or_else(|err| err.exit());
    let compile_args = matches.subcommand_matches("compile-llm");
    if let Command::CompileLlm { jobs, timings, .. } = &cli.cmd {
        if *timings {
            n40c_container::compile_timing::enable();
        }
        let start = std::time::Instant::now();
        let show_timings = *timings;
        let result = if let Some(jobs) = *jobs {
            n40c_emit::with_projection_pool(jobs, || run_cli(cli, compile_args))?
        } else {
            run_cli(cli, compile_args)
        };
        if show_timings {
            n40c_container::compile_timing::report(start.elapsed());
        }
        result
    } else {
        run_cli(cli, compile_args)
    }
}

fn run_cli(cli: Cli, compile_args: Option<&ArgMatches>) -> Result<()> {
    if cli.simd {
        n40c_sim::numerics::enable_simd();
    }
    let target = cli.target.unwrap_or_default();
    if target == TargetProfile::Npu40uRbUsb
        && !matches!(
            &cli.cmd,
            Command::Compile { .. }
                | Command::CompileKernel { .. }
                | Command::Sim { .. }
                | Command::Check { .. }
                | Command::Inspect { .. }
                | Command::Validate { .. }
                | Command::Roundtrip { .. }
                | Command::Diff { .. }
        )
    {
        bail!("this command does not support --target {target}");
    }
    match cli.cmd {
        Command::Compile {
            model,
            output,
            calib,
            calib_samples,
            weights,
            bits,
            act,
            mode,
            n40_version,
            yolo_heads,
            no_bias_correction,
        } => {
            if bits != 8 && bits != 4 {
                bail!("unsupported --bits {bits}; expected 8 or 4");
            }
            if n40_version != 7 && n40_version != 8 {
                bail!("unsupported --n40-version {n40_version}; expected 7 or 8");
            }
            let qcfg = QuantConfig {
                weight_method: parse_weight_method(&weights)?,
                bits,
                act_method: parse_act_method(&act)?,
                bias_correction: !no_bias_correction,
            };
            let opts = CompileTargetOptions {
                target,
                core_mode: if target == TargetProfile::Npu40uRbUsb
                    && mode.eq_ignore_ascii_case("auto")
                {
                    CoreMode::Single
                } else {
                    parse_core_mode(&mode)?
                },
                n40_version,
                ..Default::default()
            }
            .checked()?;
            let calib_refs: Vec<&Path> = calib.iter().map(PathBuf::as_path).collect();
            let res =
                compile_file_multi(&model, &calib_refs, calib_samples, &qcfg, &opts, yolo_heads)?;
            let bytes = res.n40.to_bytes();
            if let Some(parent) = output.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&output, &bytes)
                .with_context(|| format!("writing {}", output.display()))?;

            println!(
                "Compiled {} -> {} ({} bytes, N40v{}, INT{}, mode={:?})",
                model.display(),
                output.display(),
                bytes.len(),
                res.n40.header.format_version,
                bits,
                opts.core_mode,
            );
            if res.input_shapes.len() > 1 || res.output_shapes.len() > 1 {
                println!(
                    "  Inputs {:?} -> Outputs {:?} | Fusions: conv+bn={}, rmsnorm={}, swiglu={}, gqa={}, act={}",
                    res.input_shapes,
                    res.output_shapes,
                    res.opt_summary.conv_bn_fused,
                    res.opt_summary.rmsnorm_fused,
                    res.opt_summary.swiglu_fused,
                    res.opt_summary.gqa_fused,
                    res.opt_summary.activations_fused,
                );
            } else {
                println!(
                    "  Input {:?} -> Output {:?} | Fusions: conv+bn={}, rmsnorm={}, swiglu={}, gqa={}, act={}",
                    res.input_shape,
                    res.output_shape,
                    res.opt_summary.conv_bn_fused,
                    res.opt_summary.rmsnorm_fused,
                    res.opt_summary.swiglu_fused,
                    res.opt_summary.gqa_fused,
                    res.opt_summary.activations_fused,
                );
            }
            if yolo_heads {
                println!(
                    "  Raw detection outputs {:?}",
                    res.n40.bundles[0]
                        .outputs
                        .iter()
                        .map(|d| d.logical_shape)
                        .collect::<Vec<_>>()
                );
            }
            println!(
                "  Static check: {} errors, {} warnings ({} streams, {} words, {} relocs)",
                res.validation.errors().count(),
                res.validation.warnings().count(),
                res.validation.streams_checked,
                res.validation.instructions_checked,
                res.validation.relocations_checked,
            );
            if !res.validation.is_ok() {
                for e in res.validation.errors() {
                    eprintln!("  ERROR {}: {}", e.location, e.message);
                }
                bail!("compiled output failed static validation");
            }
        }

        Command::CompileKernel {
            spec,
            weights,
            output,
        } => {
            if target != TargetProfile::Npu40uRbUsb {
                bail!("compile-kernel requires --target npu40u-rb-usb");
            }
            let spec: n40c_target::npu40u_kernel::Npu40uKernel =
                serde_json::from_slice(&std::fs::read(spec)?)?;
            let weights = std::fs::read(weights)?
                .into_iter()
                .map(|b| b as i8)
                .collect::<Vec<_>>();
            let file = spec.compile(&weights)?;
            let report = validate_container(&file);
            if !report.is_ok() {
                for error in report.errors() {
                    eprintln!("{}: {}", error.location, error.message);
                }
                bail!("USB NPU stick USB kernel failed validation");
            }
            std::fs::write(output, file.to_bytes())?;
            println!(
                "USB NPU stick USB simulator only, {} validation warnings",
                report.warnings().count()
            );
        }

        Command::Inspect {
            file,
            census,
            mma,
            isa,
            isa_limit,
            relocs,
        } => {
            if census {
                let raw = std::fs::read(&file)?;
                let (n40, offsets) = N40File::parse_with_blob_offsets(&raw)?;
                if let Some(target) = cli.target {
                    target.require(n40.header.target_arch, n40.header.format_version)?;
                }
                return census::print(&n40, &offsets);
            }
            let (raw, n40) = load_n40(&file, cli.target)?;
            println!("File: {}", file.display());
            println!(
                "  Size: {} bytes | Format: N40v{} | Arch: {} | Compiler: {} | Flags: 0x{:08x} | Checksum: 0x{:08x} (OK)",
                raw.len(),
                n40.header.format_version,
                n40.header.target_arch,
                n40.header.compiler_version_string(),
                n40.header.flags,
                n40.header.file_checksum,
            );
            println!(
                "  Components: {} | @MMA entries: {} | @GCX: {} | @BDY bundles: {}",
                n40.header.components.len(),
                n40.mma.len(),
                if n40.gcx.is_some() {
                    "present(20B)"
                } else {
                    "none"
                },
                n40.bundles.len(),
            );
            if mma {
                for (i, entry) in n40.mma.iter().enumerate() {
                    let val = entry.decode_json()?;
                    println!(
                        "  @MMA[{i}] (flags=0x{:04x}, {}B):\n{}",
                        entry.schema_flags,
                        entry.payload.len(),
                        serde_json::to_string_pretty(&val)?
                    );
                }
            }
            for (bi, b) in n40.bundles.iter().enumerate() {
                println!(
                    "  Bundle[{bi}]: @CRE={} @IPT={} @OPT={} @SQL={} @BIN={} @RMI={} @CAD={}",
                    b.cores.len(),
                    b.inputs.len(),
                    b.outputs.len(),
                    b.sql.len(),
                    b.blobs.len(),
                    b.rmi.len(),
                    b.cad.len(),
                );
                for t in &b.inputs {
                    println!(
                        "    IPT {:?}: orig={:?} pad={:?} flags=0x{:04x} scales={} zp={} map={}",
                        t.name,
                        t.orig_shape,
                        t.padded_shape,
                        t.tensor_flags,
                        t.scales.len(),
                        t.zero_points.len(),
                        t.copy_map
                            .as_ref()
                            .map(|m| m.src_offsets.len())
                            .unwrap_or(0),
                    );
                }
                for t in &b.outputs {
                    println!(
                        "    OPT {:?}: orig={:?} pad={:?} flags=0x{:04x} scales={} zp={} map={}",
                        t.name,
                        t.orig_shape,
                        t.padded_shape,
                        t.tensor_flags,
                        t.scales.len(),
                        t.zero_points.len(),
                        t.copy_map
                            .as_ref()
                            .map(|m| m.src_offsets.len())
                            .unwrap_or(0),
                    );
                }
                let mut by_kind: std::collections::BTreeMap<&'static str, (usize, usize)> =
                    std::collections::BTreeMap::new();
                for blob in &b.blobs {
                    let e = by_kind.entry(blob.kind.label()).or_default();
                    e.0 += 1;
                    e.1 += blob.data.len();
                }
                println!("    @BIN summary: {:?}", by_kind);

                if isa {
                    for (idx, blob) in b.blobs.iter().enumerate() {
                        if matches!(blob.kind, BlobKind::Instructions | BlobKind::Bootstrap) {
                            let words = decode_stream(&blob.data).map_err(anyhow::Error::msg)?;
                            println!(
                                "    Disasm @BIN[{idx}] {} ({} words, addr=0x{:010x}):",
                                blob.kind.label(),
                                words.len(),
                                blob.locs.first().map(|l| l.npu_addr).unwrap_or(0),
                            );
                            for (wi, w) in words.iter().take(isa_limit).enumerate() {
                                println!(
                                    "      [0x{wi:04x}] {:08x}_{:08x}  {}",
                                    w.hi,
                                    w.lo,
                                    w.decode()
                                );
                            }
                            if words.len() > isa_limit {
                                println!("      ... (+{} more words)", words.len() - isa_limit);
                            }
                        }
                    }
                }

                match &b.tail {
                    TailSection::V7Rlc(groups) => {
                        println!("    @RLC: {} relocation groups", groups.len());
                        if relocs {
                            for (gi, g) in groups.iter().take(8).enumerate() {
                                println!(
                                    "      RLC[{gi}]: regions={} patches={} targets={:?}",
                                    g.regions.len(),
                                    g.patches.len(),
                                    g.target_blobs
                                        .iter()
                                        .map(|t| format!("0x{:x}", t.blob_addr))
                                        .collect::<Vec<_>>()
                                );
                            }
                        }
                    }
                    TailSection::V8InbIvg { inb, ivg } => {
                        let total_inb: usize = inb.iter().map(|e| e.blob.data.len()).sum();
                        println!(
                            "    @INB: {} entries ({} bytes) | @IVG: {} modes",
                            inb.len(),
                            total_inb,
                            ivg.len()
                        );
                        for m in ivg {
                            let names: Vec<&str> =
                                m.variants.iter().map(|v| v.name.as_str()).collect();
                            println!("      IVG mode 0x{:02x}: {:?}", m.mode_id, names);
                        }
                    }
                }
            }
        }

        Command::Roundtrip { files } => {
            for path in &files {
                let (raw, n40) = load_n40(path, cli.target)?;
                let reencoded = n40.to_bytes();
                if raw != reencoded {
                    let first_diff = raw
                        .iter()
                        .zip(&reencoded)
                        .position(|(a, b)| a != b)
                        .unwrap_or_else(|| raw.len().min(reencoded.len()));
                    bail!(
                        "ROUNDTRIP MISMATCH on {}: orig={} bytes, reencoded={} bytes, first diff at 0x{:x}",
                        path.display(),
                        raw.len(),
                        reencoded.len(),
                        first_diff
                    );
                }
                println!(
                    "PASS roundtrip {} (N40v{}, {} bytes, 100% byte-identical)",
                    path.display(),
                    n40.header.format_version,
                    raw.len()
                );
            }
        }

        Command::Validate { files } => {
            let mut any_err = false;
            for path in &files {
                if is_n40pack(path)? {
                    any_err |= !validate_pack(path, cli.target)?;
                    continue;
                }
                let (_raw, n40) = load_n40(path, cli.target)?;
                let rep = validate_container(&n40);
                let n_err = rep.errors().count();
                let n_warn = rep.warnings().count();
                println!(
                    "{} {} (N40v{}, streams={}, words={}, relocs={}, errors={}, warnings={})",
                    if rep.is_ok() { "PASS" } else { "FAIL" },
                    path.display(),
                    n40.header.format_version,
                    rep.streams_checked,
                    rep.instructions_checked,
                    rep.relocations_checked,
                    n_err,
                    n_warn,
                );
                for f in rep.findings.iter().take(20) {
                    let sev = match f.severity {
                        Severity::Error => "ERROR",
                        Severity::Warning => "WARN ",
                    };
                    println!("  [{sev}] {}: {}", f.location, f.message);
                }
                let on_pciecard = TargetProfile::Npu40Rb
                    .require(n40.header.target_arch, n40.header.format_version)
                    .is_ok();
                if rep.is_ok() && on_pciecard && !Npu40Vm::is_host_reference_only(&n40) {
                    for line in program_order_note(&n40).lines() {
                        println!("  [NOTE ] {line}");
                    }
                }
                if !rep.is_ok() {
                    any_err = true;
                }
            }
            if any_err {
                bail!("one or more files failed static validation");
            }
        }

        Command::Diff { a, b, isa } => {
            // 1 means "differ", so a file that cannot be read needs a code of its own.
            let load = |path: &Path| {
                load_n40(path, cli.target).unwrap_or_else(|e| {
                    eprintln!("Error: {e:?}");
                    std::process::exit(2)
                })
            };
            let ((raw_a, ma), (raw_b, mb)) = (load(&a), load(&b));
            use std::fmt::Write as _;
            use std::io::Write as _;
            let mut text = String::new();
            let code = if let Some(offset) = first_difference(&raw_a, &raw_b) {
                let diffs = diff_containers(&ma, &mb, isa);
                if diffs.is_empty() {
                    writeln!(
                        text,
                        "SAME CONTENTS, DIFFERENT BYTES: {} ({} bytes) and {} ({} bytes), first at offset 0x{offset:x}",
                        a.display(),
                        raw_a.len(),
                        b.display(),
                        raw_b.len(),
                    )?;
                } else {
                    writeln!(text, "Found {} difference(s):", diffs.len())?;
                    for d in diffs {
                        writeln!(text, "  {}: {}", d.path, d.detail)?;
                    }
                }
                1
            } else {
                writeln!(text, "IDENTICAL: {} and {}", a.display(), b.display())?;
                0
            };
            // `n40c diff a b | head` may stop reading early; the exit code still holds.
            let mut out = std::io::stdout();
            match out.write_all(text.as_bytes()).and_then(|()| out.flush()) {
                Err(e) if e.kind() != std::io::ErrorKind::BrokenPipe => {
                    eprintln!("Error: writing the result: {e}");
                    std::process::exit(2);
                }
                _ => std::process::exit(code),
            }
        }

        Command::Sim {
            file,
            inputs,
            input,
            outputs_dir,
            runtime_input,
            raw_output,
            output,
            raw_i8,
            mode,
            engine,
            experimental_e8,
            latency,
            cycle,
            cycle_trace,
            cycle_clock_mhz,
            cycle_platform,
            json,
            trace,
            warm,
        } => {
            let n40 = load_target_n40(&file, target)?;
            let vm_mode = match mode.to_ascii_lowercase().as_str() {
                "auto" => VmMode::Auto,
                "single" => VmMode::Single,
                "global4" => VmMode::Global4,
                "global8" => VmMode::Global8,
                "multi" if cycle.is_some() => {
                    return Err(timing::TimingError::UnsupportedMode("Multi").into());
                }
                other => {
                    bail!("unknown --mode {other:?} (expected: auto, single, global4, global8)")
                }
            };
            if target == TargetProfile::Npu40uRbUsb
                && (!matches!(vm_mode, VmMode::Single | VmMode::Auto)
                    || cycle.is_some()
                    || latency
                    || experimental_e8)
            {
                bail!("USB NPU stick USB supports Single functional simulation only");
            }
            let use_vm = match engine.to_ascii_lowercase().as_str() {
                "vm" => true,
                "plan" => false,
                "auto" => !Npu40Vm::is_host_reference_only(&n40),
                other => bail!("unknown --engine {other:?} (expected: auto, vm, plan)"),
            };

            let usb_kernel = n40c_target::npu40u_kernel::Npu40uKernel::from_n40(&n40)?;
            if usb_kernel.is_some() && !use_vm {
                bail!("USB NPU stick USB kernels require the functional ISA VM");
            }
            if experimental_e8 && !use_vm {
                bail!("--experimental-e8 requires the VM engine");
            }

            let calibration = if let Some(path) = &cycle {
                if !use_vm {
                    bail!("--cycle requires a runnable ISA stream and the VM engine");
                }
                timing::check_container_mode(&n40)?;
                let built_in = path.to_str().and_then(timing::Calibration::built_in);
                let mut cal = if let Some(cal) = built_in {
                    if cycle_platform.is_some() {
                        bail!("--cycle-platform needs a calibration file, not a built-in name");
                    }
                    cal
                } else {
                    let platform = match cycle_platform {
                        Some(ref p) => serde_json::from_slice(&std::fs::read(p)?)?,
                        None => timing::Platform::simulator_default(),
                    };
                    let json = std::fs::read(path).with_context(|| {
                        format!(
                            "reading cycle calibration {} (built in: default, {})",
                            path.display(),
                            timing::Calibration::BUILT_IN.join(", ")
                        )
                    })?;
                    timing::load(&json, &platform)
                        .with_context(|| format!("loading cycle calibration {}", path.display()))?
                };
                if let Some(mhz) = cycle_clock_mhz {
                    cal.set_clock_mhz(mhz)?;
                }
                if cal.clock_mhz.is_none() {
                    bail!(
                        "cycle timing requires clock.mhz in the calibration or --cycle-clock-mhz"
                    );
                }
                Some(cal)
            } else {
                None
            };

            let mut input_specs = inputs;
            if input_specs.is_empty()
                && let Some(p) = &input
            {
                input_specs.push(p.to_string_lossy().into_owned());
            }

            if use_vm {
                let cfg = VmConfig {
                    mode: vm_mode,
                    record_trace: trace.is_some(),
                    allow_experimental_e8: experimental_e8,
                    ..VmConfig::for_target(target)
                };
                let mut vm = Npu40Vm::new(cfg)?;
                let mut prog = vm.load_n40(&n40)?;
                if !input_specs.is_empty() && input_specs.len() != prog.inputs.len() {
                    bail!(
                        "expected {} input(s) matching @IPT, got {}",
                        prog.inputs.len(),
                        input_specs.len()
                    );
                }

                let mut owned_i8: Vec<Vec<i8>> = Vec::with_capacity(prog.inputs.len());
                let mut first_f32_for_dump: Option<(Vec<usize>, Vec<f32>)> = None;

                if usb_kernel.is_some()
                    && (!raw_i8 || input_specs.len() != 1 || runtime_input.is_some())
                {
                    bail!("USB NPU stick kernels require one raw logical input file and --raw-i8");
                }
                for (idx, (desc, _)) in prog.inputs.iter().enumerate() {
                    if let Some(kernel) = &usb_kernel {
                        owned_i8.push(kernel.pack_input(&std::fs::read(&input_specs[idx])?)?);
                        continue;
                    }
                    let scale = desc.scales.first().copied().unwrap_or(1.0);
                    let logical_shape = desc.logical_shape.map(|dim| dim as usize);
                    let k = checked_tensor_len(desc.logical_shape, "input logical shape")?;
                    let loaded = if let Some(spec) = input_specs.get(idx) {
                        load_input_for_desc(spec, desc, raw_i8)?
                    } else {
                        checked_tensor_len(desc.padded_shape, "input padded shape")?;
                        let syn = generate_synthetic_calib(&logical_shape, 1, 101 + idx as u64)
                            .pop()
                            .expect("sample");
                        LoadedTensor::F32 {
                            shape: syn.shape,
                            data: syn.data,
                        }
                    };
                    let quantized = if prog.in_act_bits == 16 {
                        loaded.to_a16_s8s8(scale, k)?
                    } else {
                        loaded.to_i8(scale)
                    };
                    if idx == 0 && runtime_input.is_some() {
                        first_f32_for_dump = Some(
                            if prog.in_act_bits == 16 && matches!(loaded, LoadedTensor::I8 { .. }) {
                                let packed: Vec<u8> = quantized.iter().map(|&v| v as u8).collect();
                                let values = decode_a16_s8s8_vec(&packed, k)
                                    .into_iter()
                                    .map(|v| v as f32 * scale)
                                    .collect();
                                (logical_shape.to_vec(), values)
                            } else {
                                (loaded.shape().to_vec(), loaded.to_f32(scale))
                            },
                        );
                    }
                    owned_i8.push(quantized);
                }

                if let (Some(p), Some((sh, f32s))) = (&runtime_input, &first_f32_for_dump) {
                    let bytes: Vec<u8> = runtime_order(sh, f32s)
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect();
                    std::fs::write(p, bytes)?;
                }

                let in_refs: Vec<&[i8]> = owned_i8.iter().map(Vec::as_slice).collect();
                let mut cycle_reports = Vec::new();
                let mut order_note = OrderNote::default();
                let mut execute = |dispatch| -> Result<_> {
                    if target == TargetProfile::Npu40uRbUsb {
                        return Ok(vm.execute_loaded(&mut prog, &in_refs)?);
                    }
                    let (result, trace) = timing::capture(
                        &mut vm,
                        &mut prog,
                        &in_refs,
                        &timing::Dispatch { id: dispatch },
                    )?;
                    order_note.add(&trace);
                    if let Some(cal) = &calibration {
                        cycle_reports.push(timing::replay(&trace, cal)?);
                    }
                    Ok(result)
                };
                let cold_res = execute(0)?;
                let warm_res = if warm { Some(execute(1)?) } else { None };
                for line in order_note.lines() {
                    eprintln!("{line}");
                }
                if let Some(path) = &cycle_trace {
                    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
                        std::fs::create_dir_all(parent)?;
                    }
                    let file = std::io::BufWriter::new(std::fs::File::create(path)?);
                    timing::write_perfetto(file, &cycle_reports.iter().collect::<Vec<_>>())?;
                }
                let active_res = warm_res.as_ref().unwrap_or(&cold_res);
                let extrapolated_e8 = cold_res.extrapolated_e8 || active_res.extrapolated_e8;
                if extrapolated_e8 {
                    eprintln!("Output includes extrapolated E8 products.");
                }

                if let Some(tpath) = &trace {
                    if let Some(parent) = tpath.parent()
                        && !parent.as_os_str().is_empty()
                    {
                        std::fs::create_dir_all(parent)?;
                    }
                    write_chrome_trace(
                        tpath,
                        &active_res.timelines,
                        &active_res.trace_events,
                        &active_res.latency,
                    )?;
                }

                if let Some(kernel) = &usb_kernel {
                    return write_npu40u_output(
                        kernel,
                        active_res,
                        output.as_deref(),
                        raw_output.as_deref(),
                        outputs_dir.as_deref(),
                        json,
                    );
                }

                if let Some(dir) = &outputs_dir {
                    std::fs::create_dir_all(dir)?;
                    for (i, out_t) in active_res.outputs.iter().enumerate() {
                        let safe_name = sanitize_tensor_filename(&out_t.name, i);
                        let shape = vec![
                            out_t.logical_shape[0] as usize,
                            out_t.logical_shape[1] as usize,
                            out_t.logical_shape[2] as usize,
                        ];
                        write_npy_f32(
                            dir.join(format!("{safe_name}.npy")),
                            &shape,
                            &out_t.to_f32(),
                        )?;
                        if out_t.out_act_bits == 16 {
                            let values = out_t.to_i16().context("invalid O16 output layout")?;
                            write_npy_i16(
                                dir.join(format!("{safe_name}.i16.npy")),
                                &shape,
                                &values,
                            )?;
                        } else {
                            write_npy_i8(
                                dir.join(format!("{safe_name}.i8.npy")),
                                &shape,
                                &out_t.data_i8,
                            )?;
                        }
                        let raw_bytes: Vec<u8> = out_t.data_i8.iter().map(|&v| v as u8).collect();
                        std::fs::write(dir.join(format!("{safe_name}.bin")), raw_bytes)?;
                    }
                }

                let mut raw = Vec::new();
                for out_t in &active_res.outputs {
                    raw.extend(out_t.data_i8.iter().map(|&v| v as u8));
                }
                if let Some(p) = &raw_output {
                    std::fs::write(p, &raw)?;
                }
                if let Some(p) = &output {
                    let [single] = active_res.outputs.as_slice() else {
                        bail!("use --outputs DIR or --raw-output for multiple outputs");
                    };
                    let shape = vec![
                        single.logical_shape[0] as usize,
                        single.logical_shape[1] as usize,
                        single.logical_shape[2] as usize,
                    ];
                    write_npy_f32(p, &shape, &single.to_f32())?;
                }

                if json {
                    let outs_json: Vec<serde_json::Value> = active_res
                        .outputs
                        .iter()
                        .map(|o| {
                            serde_json::json!({
                                "name": o.name,
                                "logical_shape": o.logical_shape,
                                "padded_shape": o.padded_shape,
                                "scales_len": o.scales.len(),
                                "first_scale": o.scales.first().copied().unwrap_or(1.0),
                                "min_i8": o.data_i8.iter().copied().min(),
                                "max_i8": o.data_i8.iter().copied().max(),
                                "first_16_i8": &o.data_i8[..o.data_i8.len().min(16)],
                            })
                        })
                        .collect();
                    let mut obj = serde_json::json!({
                        "file": file.display().to_string(),
                        "engine": "npu40-isa-vm",
                        "mode": format!("{:?}", active_res.mode),
                        "ddr_allocated_pages": active_res.ddr_allocated_pages,
                        "ddr_resident_bytes": active_res.ddr_resident_bytes,
                        "outputs": outs_json,
                        "extrapolated_e8": extrapolated_e8,
                    });
                    if latency || warm {
                        obj["latency_estimator"] = "legacy".into();
                        obj["approximate_latency"] = serde_json::to_value(&cold_res.latency)?;
                        if let Some(wr) = &warm_res {
                            obj["approximate_latency_warm"] = serde_json::to_value(&wr.latency)?;
                        }
                    }
                    if !cycle_reports.is_empty() {
                        obj["cycle"] = serde_json::to_value(&cycle_reports)?;
                    }
                    if !order_note.open.is_empty() {
                        obj["order_not_guaranteed"] = serde_json::to_value(&order_note.open)?;
                    }
                    if let Some(why) = &order_note.unchecked {
                        obj["order_not_checked"] = why.as_str().into();
                    }
                    println!("{}", serde_json::to_string_pretty(&obj)?);
                } else {
                    for (i, t) in active_res.outputs.iter().enumerate() {
                        println!(
                            "Output[{i}] ({:?}) logical={:?} scales={} first_scale={} first 8 i8 {:?}",
                            t.name,
                            t.logical_shape,
                            t.scales.len(),
                            t.scales.first().copied().unwrap_or(1.0),
                            &t.data_i8[..t.data_i8.len().min(8)]
                        );
                    }
                    if let Some(p) = &output {
                        println!("Wrote {}", p.display());
                    }
                    if let Some(dir) = &outputs_dir {
                        println!(
                            "Wrote {} output(s) to {}",
                            active_res.outputs.len(),
                            dir.display()
                        );
                    }
                    if let Some(tpath) = &trace {
                        println!(
                            "Wrote approximate Chrome Trace ({} events) to {}",
                            active_res.trace_events.len(),
                            tpath.display()
                        );
                    }
                    for report in &cycle_reports {
                        print!("\n{report}");
                    }
                    if let Some(path) = &cycle_trace {
                        println!("Wrote cycle trace to {}", path.display());
                    }
                    if latency {
                        let est = &cold_res.latency;
                        println!("\nLegacy approximate latency estimate:");
                        println!("  Notice:           {APPROXIMATE_LATENCY_NOTICE}");
                        println!("  Mode:             {:?}", est.mode);
                        println!(
                            "  Cold total:       {:.2} us (launch {:.2} us + active {:.2} us)",
                            est.total_us, est.launch_overhead_us, est.device_active_us
                        );
                        if let Some(wr) = &warm_res {
                            println!(
                                "  Warm total:       {:.2} us (launch {:.2} us + active {:.2} us)",
                                wr.latency.total_us,
                                wr.latency.launch_overhead_us,
                                wr.latency.device_active_us
                            );
                        }
                        println!(
                            "  Engine sums:      DMA_load={:.2} us, DMA_store={:.2} us, MAC={:.2} us, VEC={:.2} us, SFU={:.2} us, scalar+barrier={:.2} us",
                            est.dma_load_us,
                            est.dma_store_us,
                            est.mac_compute_us,
                            est.vec_compute_us,
                            est.sfu_compute_us,
                            est.scalar_and_barrier_us
                        );
                        println!(
                            "  Traffic & ops:    DDR_read={} B, DDR_write={} B, MAC_tiles_64x64={}, insts={}",
                            est.ddr_read_bytes,
                            est.ddr_write_bytes,
                            est.mac_tile_ops,
                            est.instructions_retired
                        );
                    }
                }
            } else {
                // Graph-level SimPlan fallback for host-reference-only containers or --engine plan
                let plan = load_sim_plan(&n40).map_err(anyhow::Error::msg)?;
                let bundle = n40
                    .bundles
                    .first()
                    .ok_or_else(|| anyhow::anyhow!("N40 has no bundles"))?;
                let in_shapes: Vec<Vec<usize>> = if plan.input_shapes.is_empty() {
                    vec![plan.input_shape.clone()]
                } else {
                    plan.input_shapes.clone()
                };
                if !input_specs.is_empty() && input_specs.len() != in_shapes.len() {
                    bail!(
                        "expected {} input(s) matching model inputs, got {}",
                        in_shapes.len(),
                        input_specs.len()
                    );
                }
                let mut inp_tensors: Vec<TensorF32> = Vec::with_capacity(in_shapes.len());
                for (idx, sh) in in_shapes.iter().enumerate() {
                    let t = if let Some(spec) = input_specs.get(idx) {
                        if let Some(desc) = bundle.inputs.get(idx) {
                            let loaded = load_input_for_desc(spec, desc, raw_i8)?;
                            let scale = desc
                                .scales
                                .first()
                                .copied()
                                .or_else(|| plan.input_scales.get(idx).copied())
                                .unwrap_or(plan.input_scale);
                            TensorF32 {
                                shape: sh.clone(),
                                data: loaded.to_f32(scale),
                            }
                        } else {
                            let arr = read_npy_f32(spec)?;
                            TensorF32 {
                                shape: arr.shape,
                                data: arr.data,
                            }
                        }
                    } else {
                        generate_synthetic_calib(sh, 1, 101 + idx as u64)
                            .pop()
                            .expect("sample")
                    };
                    inp_tensors.push(t);
                }
                let results =
                    simulate_outputs_multi(&n40, &inp_tensors).map_err(anyhow::Error::msg)?;
                if let Some(p) = &runtime_input {
                    let inp0 = &inp_tensors[0];
                    let bytes: Vec<_> = runtime_order(&inp0.shape, &inp0.data)
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect();
                    std::fs::write(p, bytes)?;
                }
                if let Some(dir) = &outputs_dir {
                    std::fs::create_dir_all(dir)?;
                    let bundle = &n40.bundles[0];
                    for (i, t) in results.iter().enumerate() {
                        let name = bundle
                            .outputs
                            .get(i)
                            .map(|d| d.name.as_str())
                            .unwrap_or("output");
                        let safe = sanitize_tensor_filename(name, i);
                        let out_f32 = t.to_f32();
                        write_npy_f32(
                            dir.join(format!("{safe}.npy")),
                            &out_f32.shape,
                            &out_f32.data,
                        )?;
                        let q_rt = runtime_order(&t.shape, &t.q);
                        write_npy_i8(dir.join(format!("{safe}.i8.npy")), &t.shape, &t.q)?;
                        let raw_b: Vec<u8> = q_rt.into_iter().map(|v| v as u8).collect();
                        std::fs::write(dir.join(format!("{safe}.bin")), raw_b)?;
                    }
                }
                let mut raw = Vec::new();
                for t in &results {
                    let q = runtime_order(&t.shape, &t.q);
                    raw.extend(q.into_iter().map(|v| v as u8));
                }
                if let Some(p) = &raw_output {
                    std::fs::write(p, &raw)?;
                }
                if let Some(p) = &output {
                    let [single] = results.as_slice() else {
                        bail!("use --outputs DIR or --raw-output for multiple outputs");
                    };
                    let out = single.to_f32();
                    write_npy_f32(p, &out.shape, &out.data)?;
                }
                if json {
                    let outs_json: Vec<serde_json::Value> = results
                        .iter()
                        .enumerate()
                        .map(|(i, t)| {
                            let q = runtime_order(&t.shape, &t.q);
                            serde_json::json!({
                                "index": i,
                                "shape": t.shape,
                                "scales_len": t.scales.len(),
                                "first_scale": t.scales.first().copied().unwrap_or(1.0),
                                "first_16_i8": &q[..q.len().min(16)],
                            })
                        })
                        .collect();
                    let obj = serde_json::json!({
                        "file": file.display().to_string(),
                        "engine": "sim-plan (host-reference-only)",
                        "outputs": outs_json,
                        "approximate_latency": serde_json::Value::Null,
                    });
                    println!("{}", serde_json::to_string_pretty(&obj)?);
                } else {
                    for (i, t) in results.iter().enumerate() {
                        let q = runtime_order(&t.shape, &t.q);
                        println!(
                            "Output[{i}] {:?} scales={} first_scale={} first 8 logical i8 {:?}",
                            t.shape,
                            t.scales.len(),
                            t.scales[0],
                            &q[..q.len().min(8)]
                        );
                    }
                    if let Some(p) = &output {
                        println!("Wrote {}", p.display());
                    }
                    if latency {
                        println!(
                            "Note: --latency requires a runnable ISA stream (this container is host-reference-only; pass --engine vm to inspect ISA failures)."
                        );
                    }
                }
            }
        }

        Command::Check {
            model,
            n40,
            inputs,
            input,
            samples,
            min_cosine,
        } => {
            if !(-1.0..=1.0).contains(&min_cosine) || samples == 0 {
                bail!("expected at least one sample and a cosine threshold in [-1, 1]");
            }
            let n40_file = load_target_n40(&n40, target)?;
            let mut onnx_model = load_file(&model)?;
            let plan = load_sim_plan(&n40_file).map_err(anyhow::Error::msg)?;
            if plan.output_vids.len() == 6 && onnx_model.outputs.len() == 1 {
                n40c_onnx::select_yolo_heads(&mut onnx_model).map_err(anyhow::Error::msg)?;
            }
            let in_shapes: Vec<Vec<usize>> = if plan.input_shapes.is_empty() {
                vec![plan.input_shape.clone()]
            } else {
                plan.input_shapes.clone()
            };
            let mut input_paths = inputs;
            if input_paths.is_empty()
                && let Some(p) = input
            {
                input_paths.push(p);
            }
            let test_samples: Vec<Vec<TensorF32>> = if !input_paths.is_empty() {
                if input_paths.len() != in_shapes.len() {
                    bail!(
                        "expected {} evaluation input(s), got {}",
                        in_shapes.len(),
                        input_paths.len()
                    );
                }
                let mut one = Vec::with_capacity(input_paths.len());
                for p in &input_paths {
                    let arr = read_npy_f32(p)?;
                    one.push(TensorF32 {
                        shape: arr.shape,
                        data: arr.data,
                    });
                }
                vec![one]
            } else {
                let per_input: Vec<Vec<TensorF32>> = in_shapes
                    .iter()
                    .enumerate()
                    .map(|(i, sh)| generate_synthetic_calib(sh, samples, 2026 + i as u64 * 31))
                    .collect();
                (0..samples)
                    .map(|s| per_input.iter().map(|v| v[s].clone()).collect())
                    .collect()
            };
            let rep = check_accuracy_multi(&onnx_model, &n40_file, &test_samples)?;
            println!(
                "Check {} vs {} ({} sample(s)): mean_cos={:.6}, min_cos={:.6}, rmse={:.6}, max_abs={:.6}, argmax_matches={}/{}",
                model.display(),
                n40.display(),
                rep.samples,
                rep.mean_cosine,
                rep.min_cosine,
                rep.rmse,
                rep.max_abs_diff,
                rep.top1_matches,
                rep.samples,
            );
            if rep.mean_cosine < min_cosine {
                bail!(
                    "accuracy check failed: mean_cosine {:.6} < {:.6}",
                    rep.mean_cosine,
                    min_cosine
                );
            }
        }

        Command::ScoreYolo(options) => coco::run(options)?,
        Command::DecodeYolo { file, raw, output } => {
            let (_, n40) = load_n40(&file, Some(target))?;
            let y = n40c_emit::yolo::decode_yolo(&n40, &std::fs::read(raw)?)
                .map_err(anyhow::Error::msg)?;
            write_npy_f32(output, &y.shape, &y.data)?;
            println!("Decoded YOLOv8n predictions {:?}", y.shape);
        }

        Command::Testgen { kind, output } => {
            let bytes = generate_synthetic_onnx(&kind).map_err(anyhow::Error::msg)?;
            if let Some(parent) = output.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&output, &bytes)?;
            println!(
                "Generated synthetic ONNX model ({kind}) -> {} ({} bytes)",
                output.display(),
                bytes.len()
            );
        }

        Command::ExtAttach { input, ext, output } => {
            let ext_raw = std::fs::read_to_string(&ext)
                .with_context(|| format!("reading {}", ext.display()))?;
            let xylo_ext: XyloExt = serde_json::from_str(&ext_raw)
                .with_context(|| format!("parsing xylo_ext JSON {}", ext.display()))?;
            load_n40(&input, Some(target))?;
            let summary = attach_xylo_ext_file(&input, &output, &xylo_ext)?;
            println!(
                "Attached xylo_ext {} -> {} (N40v{}, {} -> {} bytes, @MMA={}B csum=0x{:08x}, file_csum=0x{:08x}, @BDY tail={}B preserved)",
                input.display(),
                output.display(),
                summary.format_version,
                summary.original_size,
                summary.output_size,
                summary.mma_payload_bytes,
                summary.mma_checksum,
                summary.file_checksum,
                summary.body_tail_bytes,
            );
        }

        Command::ExtInspect { file } => {
            let (_raw, n40) = load_n40(&file, Some(target))?;
            match extract_xylo_ext_from_n40(&n40)? {
                Some(ext) => {
                    println!("{}", serde_json::to_string_pretty(&ext)?);
                }
                None => {
                    println!("No @MMA xylo_ext namespace found in {}", file.display());
                }
            }
        }

        Command::Bundle {
            out,
            arch,
            ext,
            n40s,
            host_tensors,
            tokenizer,
            chat_template,
            chunk_mib,
            compress,
        } => {
            let chunk_bytes = parse_chunk_mib(chunk_mib)?;
            let compression = CompressionKind::from_str_name(&compress)?;

            let mut xylo_ext = if let Some(ext_path) = ext {
                let raw = std::fs::read_to_string(&ext_path)
                    .with_context(|| format!("reading {}", ext_path.display()))?;
                serde_json::from_str::<XyloExt>(&raw)
                    .with_context(|| format!("parsing {}", ext_path.display()))?
            } else {
                XyloExt::default()
            };

            if let Some(arch_path) = arch {
                let raw = std::fs::read_to_string(&arch_path)
                    .with_context(|| format!("reading {}", arch_path.display()))?;
                if let Ok(parsed_arch) = serde_json::from_str::<XyloArch>(&raw) {
                    xylo_ext.xylo_arch = Some(parsed_arch);
                } else {
                    let parsed_ext: XyloExt = serde_json::from_str(&raw).with_context(|| {
                        format!(
                            "parsing {} as XyloArch or XyloExt JSON",
                            arch_path.display()
                        )
                    })?;
                    xylo_ext = parsed_ext;
                }
            }
            if xylo_ext.xylo_dyn_params.is_none() {
                xylo_ext.xylo_dyn_params = Some(XyloDynParams::npu40_pciecard_default());
            }

            let bundle_name = out
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("model")
                .to_owned();
            let mut builder = N40PackBuilder::new(bundle_name)
                .with_chunk_bytes(chunk_bytes)?
                .with_compression(compression)
                .with_xylo_ext(xylo_ext);

            for spec in &n40s {
                let (name, path) = parse_name_path(spec)?;
                let raw =
                    std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
                builder.add_n40_subgraph(name, &raw)?;
            }
            for spec in &host_tensors {
                let (name, path) = parse_name_path(spec)?;
                let raw =
                    std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
                builder.add_host_tensor(
                    name,
                    HostTensorDtype::RawBytes,
                    vec![raw.len() as u64],
                    &raw,
                )?;
            }
            if let Some(tok_path) = tokenizer {
                let raw = std::fs::read(&tok_path)
                    .with_context(|| format!("reading {}", tok_path.display()))?;
                builder.add_tokenizer("tokenizer.json", &raw)?;
            }
            if let Some(tpl_path) = chat_template {
                let text = std::fs::read_to_string(&tpl_path)
                    .with_context(|| format!("reading {}", tpl_path.display()))?;
                builder.add_chat_template("chat_template.jinja", &text)?;
            }

            let written = builder.write_to_file(&out)?;
            let kind_label = if is_xyloq_path(&out) {
                ".xyloq"
            } else {
                ".n40pack"
            };
            println!(
                "Built {kind_label} {} ({written} bytes, chunk={} MiB, compress={compress})",
                out.display(),
                chunk_mib
            );
        }

        Command::PackHfBundle {
            hf_dir,
            output,
            chunk_mib,
            compress,
        } => {
            let chunk_bytes = parse_chunk_mib(chunk_mib)?;
            let compression = CompressionKind::from_str_name(&compress)?;
            let summary = pack_hf_bundle_dir(
                &hf_dir,
                &output,
                PackHfOptions {
                    chunk_bytes,
                    compression,
                    enrich_n40_mma: true,
                },
            )?;
            println!(
                "Packed HF bundle {} -> {} ({} bytes, family={:?}, n40={:?}, host_files={})",
                hf_dir.display(),
                output.display(),
                summary.output_bytes,
                summary.family,
                summary.n40_components,
                summary.host_files.len(),
            );
        }

        Command::AddPromptPrograms {
            input,
            output,
            jobs,
            replace,
            reuse_prompt_inputs,
            rows,
            expert_rows,
            simulate,
        } => {
            let rows = PromptRows {
                dense: rows,
                expert: expert_rows,
            };
            let options = PromptOptions {
                replace,
                reuse_prompt_inputs,
                simulate,
            };
            let added = options.run_with_jobs(&input, output.as_deref(), &rows, jobs)?;
            print_added_programs(&added);
            if let Some(output) = output {
                println!("Wrote {}", output.display());
            }
        }

        Command::InspectBundle {
            file,
            verify,
            new_shapes,
            shape_report,
            ran,
        } => {
            if shape_report {
                return print_shape_report(&file);
            }
            if new_shapes {
                print_new_shapes(&file)?;
                return if ran.is_empty() {
                    Ok(())
                } else {
                    print_new_sizes(&file, &ran)
                };
            }
            let raw =
                std::fs::read(&file).with_context(|| format!("reading {}", file.display()))?;
            let reader = N40PackReader::parse(&raw)?;
            println!("Bundle:   {} ({} bytes)", file.display(), raw.len());
            println!(
                "Header:   N40P v{} | flags=0x{:04x} | toc={} | payload_off=0x{:x} | hdr_crc32=0x{:08x}",
                reader.header.version,
                reader.header.flags,
                reader.header.toc_count,
                reader.header.payload_offset,
                reader.header.header_crc32,
            );
            if !reader.manifest.required_features.is_empty() {
                println!("Requires: {:?}", reader.manifest.required_features);
            }
            println!(
                "Manifest: name={:?} | max_chunk={} MiB | entries={} | chunks={} | experts={}",
                reader.manifest.bundle_name,
                reader.manifest.stream_chunks.max_chunk_bytes / (1024 * 1024),
                reader.manifest.entries.len(),
                reader.manifest.stream_chunks.chunks.len(),
                reader
                    .manifest
                    .expert_table
                    .as_ref()
                    .map(|e| e.experts.len())
                    .unwrap_or(0),
            );
            if let Some(arch) = &reader.manifest.xylo_ext.xylo_arch {
                println!(
                    "Arch:     {:?} (model={:?}, layers={:?}, hidden={:?}, vocab={:?})",
                    arch.family,
                    arch.model_name,
                    arch.num_hidden_layers,
                    arch.hidden_size,
                    arch.vocab_size,
                );
            }
            for ent in &reader.manifest.entries {
                println!(
                    "  Entry {:?}: kind={:?} compress={:?} raw={}B stored={}B crc32=0x{:08x}",
                    ent.name, ent.kind, ent.compression, ent.raw_len, ent.stored_len, ent.crc32
                );
            }
            if verify {
                let rep = N40PackValidator::verify_all(&reader)?;
                println!(
                    "Verify:   PASS (toc={}, chunks={}, experts={}, entries={}, raw={}B, stored={}B)",
                    rep.toc_entries_verified,
                    rep.chunks_verified,
                    rep.experts_verified,
                    rep.entries_verified,
                    rep.total_raw_bytes,
                    rep.total_stored_bytes,
                );
            }
        }

        Command::ProbeSuite { out, ax31 } => {
            std::fs::create_dir_all(&out)
                .with_context(|| format!("creating probe output dir {}", out.display()))?;
            let mut probes = generate_silicon_probe_suite();
            if ax31 {
                probes.extend(n40c_target::emit_ax31_shape_probes());
            }
            let mut manifest = Vec::with_capacity(probes.len());
            for p in &probes {
                let n40_bytes = p.n40.to_bytes();
                let rep = validate_container(&p.n40);
                if !rep.is_ok() {
                    bail!(
                        "probe {} failed static validation: {:?}",
                        p.name,
                        rep.errors().collect::<Vec<_>>()
                    );
                }
                let n40_file = format!("{}.n40", p.name);
                let input_i8_file = format!("{}.input.i8", p.name);
                let input_f32_file = format!("{}.input.f32", p.name);
                let expected_i8_file = format!("{}.expected.i8", p.name);
                let expected_f32_file = format!("{}.expected.f32", p.name);

                std::fs::write(out.join(&n40_file), &n40_bytes)?;
                let in_u8: Vec<u8> = p.input_i8.iter().map(|&v| v as u8).collect();
                let exp_u8: Vec<u8> = p.expected_i8.iter().map(|&v| v as u8).collect();
                std::fs::write(out.join(&input_i8_file), &in_u8)?;
                std::fs::write(out.join(&expected_i8_file), &exp_u8)?;

                let mut in_f32_bytes = Vec::with_capacity(p.input_i8.len() * 4);
                for &v in &p.input_i8 {
                    in_f32_bytes.extend_from_slice(&f32::from(v).to_le_bytes());
                }
                std::fs::write(out.join(&input_f32_file), &in_f32_bytes)?;

                let mut exp_f32_bytes = Vec::with_capacity(p.expected_i8.len() * 4);
                for &v in &p.expected_i8 {
                    exp_f32_bytes.extend_from_slice(&f32::from(v).to_le_bytes());
                }
                std::fs::write(out.join(&expected_f32_file), &exp_f32_bytes)?;

                println!(
                    "  {:<28} {:>6} B  in={:?} out={:?}  {}",
                    n40_file,
                    n40_bytes.len(),
                    p.input_shape,
                    p.output_shape,
                    p.description
                );
                manifest.push(ProbeManifestEntry {
                    name: p.name.clone(),
                    description: p.description.clone(),
                    n40_file,
                    input_i8_file,
                    input_f32_file,
                    expected_i8_file,
                    expected_f32_file,
                    input_shape: p.input_shape.clone(),
                    output_shape: p.output_shape.clone(),
                    n40_bytes: n40_bytes.len(),
                    check_output: p.check_output,
                });
            }
            let manifest_path = out.join("manifest.json");
            std::fs::write(&manifest_path, serde_json::to_string_pretty(&manifest)?)?;
            println!(
                "Generated {} PCIe NPU card probes in {} (manifest: {})",
                manifest.len(),
                out.display(),
                manifest_path.display()
            );
        }

        Command::ProbeSuiteP2 { out } => {
            std::fs::create_dir_all(&out)
                .with_context(|| format!("creating P2 probe dir {}", out.display()))?;
            let probes = generate_phase2_wave1_probes();
            let mut manifest = Vec::with_capacity(probes.len());
            for item in &probes {
                let p = &item.probe;
                let n40_bytes = p.n40.to_bytes();
                let size_cap = if item.core_mode == "global4" || item.core_mode == "global8" {
                    64 * 1024
                } else {
                    32 * 1024
                };
                if n40_bytes.len() >= size_cap {
                    bail!(
                        "P2 probe {} is {} bytes (>= {} B cap)",
                        p.name,
                        n40_bytes.len(),
                        size_cap
                    );
                }
                let rep = validate_container(&p.n40);
                if !rep.is_ok() {
                    bail!(
                        "P2 probe {} failed static validation: {:?}",
                        p.name,
                        rep.errors().collect::<Vec<_>>()
                    );
                }
                verify_global_cluster_contract(&p.n40).map_err(|e| {
                    anyhow::anyhow!("P2 probe {} global cluster contract: {e}", p.name)
                })?;
                let isa_blobs: Vec<_> = p.n40.bundles[0]
                    .blobs
                    .iter()
                    .filter(|b| b.kind == BlobKind::Instructions)
                    .collect();
                if isa_blobs.is_empty() {
                    bail!("{} missing instructions blob", p.name);
                }
                for (bi, isa_blob) in isa_blobs.iter().enumerate() {
                    let insts = decode_stream(&isa_blob.data).map_err(anyhow::Error::msg)?;
                    let is_global = insts
                        .iter()
                        .any(|w| w.major_opcode() == 0x0c && w.lo == 0x0101_0801);
                    verify_probe_scoreboard(&insts, 8, false, is_global).map_err(|e| {
                        anyhow::anyhow!("{} blob#{bi} cold-start scoreboard: {e}", p.name)
                    })?;
                    verify_probe_scoreboard(&insts, 0, true, is_global).map_err(|e| {
                        anyhow::anyhow!("{} blob#{bi} re-entry scoreboard: {e}", p.name)
                    })?;
                }

                let n40_file = format!("{}.n40", p.name);
                let input_i8_file = format!("{}.input.i8", p.name);
                let input_f32_file = format!("{}.input.f32", p.name);
                let expected_i8_file = format!("{}.expected.i8", p.name);
                let expected_f32_file = format!("{}.expected.f32", p.name);

                std::fs::write(out.join(&n40_file), &n40_bytes)?;
                let in_u8: Vec<u8> = p.input_i8.iter().map(|&v| v as u8).collect();
                let exp_u8: Vec<u8> = p.expected_i8.iter().map(|&v| v as u8).collect();
                std::fs::write(out.join(&input_i8_file), &in_u8)?;
                std::fs::write(out.join(&expected_i8_file), &exp_u8)?;

                let mut in_f32_bytes = Vec::with_capacity(p.input_i8.len() * 4);
                for &v in &p.input_i8 {
                    in_f32_bytes.extend_from_slice(&f32::from(v).to_le_bytes());
                }
                std::fs::write(out.join(&input_f32_file), &in_f32_bytes)?;

                let mut exp_f32_bytes = Vec::with_capacity(p.expected_i8.len() * 4);
                for &v in &p.expected_i8 {
                    exp_f32_bytes.extend_from_slice(&f32::from(v).to_le_bytes());
                }
                std::fs::write(out.join(&expected_f32_file), &exp_f32_bytes)?;

                println!(
                    "  [{}] {:<32} {:>6} B  mode={:<7} diag={:<5} in={:?} out={:?}",
                    item.batch,
                    n40_file,
                    n40_bytes.len(),
                    item.core_mode,
                    item.diagnostic,
                    p.input_shape,
                    p.output_shape,
                );
                manifest.push(Phase2ManifestEntry {
                    name: p.name.clone(),
                    description: p.description.clone(),
                    batch: item.batch.to_string(),
                    core_mode: item.core_mode.to_string(),
                    diagnostic: item.diagnostic,
                    timeout_ms: item.timeout_ms,
                    n40_file,
                    input_i8_file,
                    input_f32_file,
                    expected_i8_file,
                    expected_f32_file,
                    input_shape: p.input_shape.clone(),
                    output_shape: p.output_shape.clone(),
                    n40_bytes: n40_bytes.len(),
                    check_output: p.check_output,
                });
            }
            let manifest_path = out.join("manifest.json");
            std::fs::write(&manifest_path, serde_json::to_string_pretty(&manifest)?)?;
            println!(
                "Generated {} P2 PCIe NPU card ISA probes in {} (manifest: {})",
                manifest.len(),
                out.display(),
                manifest_path.display()
            );
        }

        Command::ProbeSuiteA16 { out } => {
            let mut families = generate_a16_probe_suite();
            // Check every carrier before writing anything. Withhold carriers that fail
            // rule 5b validation; any other fault refuses the export.
            let mut refused = Vec::new();
            for family in &mut families {
                let mut kept = Vec::with_capacity(family.carriers.len());
                for carrier in std::mem::take(&mut family.carriers) {
                    match n40c_target::a16_probe_export_check(
                        &carrier.n40,
                        family.mode,
                        family.weight_bits,
                        family.k_dim,
                        family.n_dim,
                    )
                    .map_err(|e| anyhow::anyhow!("{}: {e}", carrier.file_name))?
                    {
                        None => kept.push(carrier),
                        Some(reason) => refused.push((carrier.file_name, reason)),
                    }
                }
                family.carriers = kept;
            }
            families.retain(|family| !family.carriers.is_empty());
            std::fs::create_dir_all(&out)
                .with_context(|| format!("creating A16 probe dir {}", out.display()))?;
            let mut total_carriers = 0usize;
            let mut total_n40_bytes = 0usize;
            let mut fam_manifests = Vec::with_capacity(families.len());

            for fam in &families {
                let mut carrier_manifests = Vec::with_capacity(fam.carriers.len());
                for c in &fam.carriers {
                    std::fs::write(out.join(&c.file_name), &c.n40_bytes)
                        .with_context(|| format!("writing {}", c.file_name))?;
                    total_carriers += 1;
                    total_n40_bytes += c.n40_bytes.len();
                    carrier_manifests.push(A16CarrierManifest {
                        file_name: c.file_name.clone(),
                        shift_delta: c.shift_delta,
                        b496_base: c.b496_base,
                        n40_bytes: c.n40_bytes.len(),
                    });
                }

                let raw_input_file = if let Some(ref raw) = fam.raw_input {
                    let f = format!("{}.in.bin", fam.id);
                    std::fs::write(out.join(&f), raw)?;
                    Some(f)
                } else {
                    None
                };
                let raw_expected_file = if let Some(ref raw) = fam.raw_expected {
                    let f = format!("{}.exp.bin", fam.id);
                    std::fs::write(out.join(&f), raw)?;
                    Some(f)
                } else {
                    None
                };

                let shift_axis = fam
                    .mode
                    .map(|m| m.shift_axis())
                    .unwrap_or("none")
                    .to_string();

                println!(
                    "  [G{}] {:<22} carriers={}  in={}B out={}B  diag={:<5} iters={}",
                    fam.group,
                    fam.id,
                    fam.carriers.len(),
                    fam.in_bytes,
                    fam.out_bytes,
                    fam.diagnostic,
                    fam.iters,
                );

                fam_manifests.push(A16FamilyManifest {
                    id: fam.id.clone(),
                    group: fam.group,
                    description: fam.description.clone(),
                    mode: fam.mode,
                    shift_axis,
                    weight_bits: fam.weight_bits,
                    k_dim: fam.k_dim,
                    n_dim: fam.n_dim,
                    diagnostic: fam.diagnostic,
                    iters: fam.iters,
                    in_bytes: fam.in_bytes,
                    out_bytes: fam.out_bytes,
                    carriers: carrier_manifests,
                    raw_input_file,
                    raw_expected_file,
                    logical_input: fam.logical_input.clone(),
                    logical_expected: fam.logical_expected.clone(),
                });
            }

            if total_n40_bytes > 15_000_000 {
                bail!(
                    "A16 probe suite total N40 bytes {} exceeds 15 MB target",
                    total_n40_bytes
                );
            }

            let manifest = A16SuiteManifest {
                version: 1,
                compiler_rev: "bc693569+a16-probes".to_string(),
                total_carriers,
                total_n40_bytes,
                families: fam_manifests,
            };
            let manifest_path = out.join("a16_manifest.json");
            std::fs::write(&manifest_path, serde_json::to_string_pretty(&manifest)?)?;
            println!(
                "Generated {} A16 probe families ({} .n40 carriers, {:.2} MiB) in {} (manifest: {})",
                manifest.families.len(),
                total_carriers,
                (total_n40_bytes as f64) / (1024.0 * 1024.0),
                out.display(),
                manifest_path.display()
            );
            if !refused.is_empty() {
                println!(
                    "Refused {} carriers failing rule 5b validation:",
                    refused.len()
                );
                for (file_name, reason) in &refused {
                    println!("  {file_name}: {reason}");
                }
            }
        }

        Command::ProbeSuiteG2 { out } => {
            std::fs::create_dir_all(&out)
                .with_context(|| format!("creating G2 probe dir {}", out.display()))?;
            let probes = generate_g2_probe_suite();
            let mut entries = Vec::with_capacity(probes.len());
            let mut total_n40_bytes = 0usize;

            for p in &probes {
                let rep = validate_container(&p.n40);
                if !rep.is_ok() {
                    bail!(
                        "G2 probe {} failed static validation: {:?}",
                        p.id,
                        rep.errors().collect::<Vec<_>>()
                    );
                }
                let n40_bytes = p.n40.to_bytes();
                total_n40_bytes += n40_bytes.len();
                let n40_file = format!("{}.n40", p.id);
                let input_file = format!("{}.in.bin", p.id);
                let expected_file = format!("{}.exp.bin", p.id);
                std::fs::write(out.join(&n40_file), &n40_bytes)?;
                std::fs::write(out.join(&input_file), &p.raw_input)?;
                std::fs::write(out.join(&expected_file), &p.raw_expected)?;

                let mode_str = match p.mode {
                    CoreMode::Single => "single",
                    CoreMode::Multi => "multi",
                    CoreMode::Global4 => "global4",
                    CoreMode::Global8 => "global8",
                    CoreMode::All => "all",
                };
                println!(
                    "  [G{}] {:<26} mode={:<7} W{}A{}O{} M={:<3} K={:<4} N={:<4} r60={:#x} r61={:#x} in={}B out={}B n40={}B diag={}",
                    p.group,
                    p.id,
                    mode_str,
                    p.weight_bits,
                    p.in_act_bits,
                    p.out_act_bits,
                    p.m_rows,
                    p.k_dim,
                    p.n_dim,
                    p.r60,
                    p.r61,
                    p.raw_input.len(),
                    p.raw_expected.len(),
                    n40_bytes.len(),
                    p.diagnostic,
                );
                entries.push(G2ManifestEntry {
                    id: p.id.clone(),
                    group: p.group,
                    description: p.description.clone(),
                    n40_file,
                    input_file,
                    expected_file,
                    mode: mode_str.to_string(),
                    in_act_bits: p.in_act_bits,
                    out_act_bits: p.out_act_bits,
                    weight_bits: p.weight_bits,
                    m_rows: p.m_rows,
                    k_dim: p.k_dim,
                    n_dim: p.n_dim,
                    act_layout: p.act_layout.clone(),
                    r60: p.r60,
                    r61: p.r61,
                    in_bytes: p.raw_input.len(),
                    out_bytes: p.raw_expected.len(),
                    iters: p.iters,
                    stream_bytes: p.stream_bytes,
                    diagnostic: p.diagnostic,
                });
            }

            let manifest = G2SuiteManifest {
                suite: "phase-g2.0-r2-batched-prefill".to_string(),
                num_probes: entries.len(),
                probes: entries,
            };
            let manifest_path = out.join("g2_manifest.json");
            std::fs::write(&manifest_path, serde_json::to_string_pretty(&manifest)?)?;
            println!(
                "Generated {} Phase G2.0 batched prefill probes ({:.2} MiB total N40) in {} (manifest: {})",
                manifest.num_probes,
                (total_n40_bytes as f64) / (1024.0 * 1024.0),
                out.display(),
                manifest_path.display()
            );
        }

        Command::ProbeSuiteChar {
            out,
            family,
            w4b,
            w4c,
            arch_mac,
            arch_dma,
            arch_spm,
            offload_cmax,
            offload_vec,
            arch_gap,
            replay_grid,
            max_programs,
        } => {
            if let Some(phase) = replay_grid {
                let grid = n40c_target::ReplayGrid::ALL
                    .into_iter()
                    .find(|g| g.label() == phase)
                    .with_context(|| format!("unsupported --replay-grid {phase}"))?;
                probe_suite_char::run_replay_grid(&out, grid, max_programs)?;
            } else if let Some(op) = offload_vec {
                let op = match op.as_str() {
                    "v10" => n40c_target::OffloadVecOp::KtInsert,
                    "v12" => n40c_target::OffloadVecOp::KtNewTile,
                    "v38" => n40c_target::OffloadVecOp::RowMax,
                    "e0r" => n40c_target::OffloadVecOp::E0Rows,
                    "e8r" => n40c_target::OffloadVecOp::E8Rows,
                    "qkt" => n40c_target::OffloadVecOp::QkT,
                    "l38" => n40c_target::OffloadVecOp::RowMaxLadder,
                    other => bail!(
                        "unsupported --offload-vec {other}; expected v10, v12, v38, e0r, e8r, qkt or l38"
                    ),
                };
                probe_suite_char::run_offload_vec(&out, op)?;
            } else {
                let arch = (arch_mac, arch_dma, arch_spm, offload_cmax);
                let gap = arch_gap.map(|g| match g {
                    ArchGapArg::Dma => n40c_target::ArchGap::Dma,
                    ArchGapArg::Mac => n40c_target::ArchGap::Mac,
                    ArchGapArg::O8 => n40c_target::ArchGap::O8,
                    ArchGapArg::Page => n40c_target::ArchGap::Page,
                    ArchGapArg::Vec => n40c_target::ArchGap::Vec,
                    ArchGapArg::Registers => n40c_target::ArchGap::Registers,
                });
                probe_suite_char::run(&out, &family, w4b, w4c, arch, gap, max_programs)?;
            }
        }

        Command::CompileLlm {
            model_dir,
            hf,
            synthetic_llama,
            output,
            jobs,
            timings: _,
            bits,
            lm_head_bits,
            act_bits,
            out_bits,
            a16_projs,
            o16_projs,
            weights,
            w4_full_range,
            no_w4_full_range,
            core_mode,
            mixed_w8_layers,
            mixed_w8_projs,
            bits_map,
            quant,
            n40_version,
            chunk_mib,
            compress,
            max_layers,
            calib_tokens,
            calib_tokens_file,
            ready_codes,
            calib_seq_len,
            allow_uncalibrated_a16,
            o16_out_headroom,
            smooth_alpha,
            hadamard,
            hadamard_block,
            oc_shards,
            fuse_qkv_mlp,
            prefill_batch,
            expert_rows,
            prefill_rows,
            reuse_prompt_inputs,
            decode_global4,
            export_layer0_probes,
            verify,
            npu_offload,
            ple_out,
        } => {
            let codes_dir = std::env::var_os(READY_CODES_ENV).map(PathBuf::from);
            let qwen4_codes_dir = std::env::var_os(QWEN4_CODES_ENV).map(PathBuf::from);
            let strict_codes = strict_from_env();
            if let Some(target) = if quant.bits_search_budget.is_some() {
                Some(ReadyCodesTarget::BitsSearch)
            } else if synthetic_llama {
                Some(ReadyCodesTarget::SyntheticLlama)
            } else {
                None
            } {
                validate_ready_codes_env(target, codes_dir.as_deref(), qwen4_codes_dir.as_deref())?;
            }
            if npu_offload && let Some(refusal) = n40c_target::offload::npu_offload_refusal() {
                bail!("{refusal}");
            }
            if !matches!(bits, 2 | 4 | 6 | 8) {
                bail!("unsupported --bits {bits}; expected 2, 4, 6, or 8");
            }
            if !matches!(lm_head_bits, 2 | 4 | 6 | 8) {
                bail!("unsupported --lm-head-bits {lm_head_bits}; expected 2, 4, 6, or 8");
            }
            if !matches!(act_bits, 8 | 16) {
                bail!("unsupported --act-bits {act_bits}; expected 8 or 16");
            }
            if !matches!(out_bits, 8 | 16) {
                bail!("unsupported --out-bits {out_bits}; expected 8 or 16");
            }
            if n40_version != 7 && n40_version != 8 {
                bail!("unsupported --n40-version {n40_version}; expected 7 or 8");
            }
            if prefill_batch == 1 || prefill_batch > 1024 {
                bail!(
                    "unsupported --prefill-batch {prefill_batch}; expected 0 (disabled) or 2..=1024"
                );
            }
            let parsed_prefill_rows = parse_prefill_rows(prefill_batch, &prefill_rows)?;
            // Prompt programs to add once the pack is built.
            let mut added_rows = PromptRows::default();
            let parsed_calib_tokens: Option<Vec<usize>> = if let Some(ref path) = calib_tokens_file
            {
                let raw = std::fs::read_to_string(path)
                    .with_context(|| format!("reading calib tokens {}", path.display()))?;
                let mut out = Vec::new();
                for tok in raw.split(|c: char| c == ',' || c.is_ascii_whitespace()) {
                    if !tok.is_empty() {
                        out.push(
                            tok.parse::<usize>()
                                .with_context(|| format!("invalid token id {tok:?}"))?,
                        );
                    }
                }
                if out.is_empty() {
                    bail!(
                        "--calib-tokens-file {} contains no token IDs",
                        path.display()
                    );
                }
                Some(out)
            } else {
                match calib_tokens {
                    Some(ref s) => {
                        let mut out = Vec::new();
                        for tok in s.split(',') {
                            let t = tok.trim();
                            if !t.is_empty() {
                                out.push(
                                    t.parse::<usize>()
                                        .with_context(|| format!("invalid token id {t:?}"))?,
                                );
                            }
                        }
                        if out.is_empty() {
                            bail!("--calib-tokens contains no token IDs");
                        }
                        Some(out)
                    }
                    None => None,
                }
            };
            let calib_chunk_len = if calib_tokens_file.is_some() {
                calib_seq_len.max(1)
            } else {
                usize::MAX
            };
            let explicit = |arg| {
                compile_args.and_then(|args| args.value_source(arg))
                    == Some(ValueSource::CommandLine)
            };
            let weight_method = parse_weight_method(&weights)?;
            if w4_full_range
                && explicit("weights")
                && !matches!(weight_method, WeightQuantMethod::Gptq { .. })
            {
                bail!("--w4-full-range requires --weights gptq");
            }
            // W4 GPTQ uses code -8 unless --no-w4-full-range; the other methods stay on [-7, 7].
            // Gemma 4 builds take it only when asked for (below).
            let w4_full_range_flag = w4_full_range;
            let w4_full_range =
                matches!(weight_method, WeightQuantMethod::Gptq { .. }) && !no_w4_full_range;
            let core_mode = core_mode
                .unwrap_or_else(|| if synthetic_llama { "global8" } else { "single" }.to_string());
            let parsed_core_mode = parse_core_mode(&core_mode)?;
            let bits_map_json = match bits_map {
                Some(ref path) => Some(
                    std::fs::read_to_string(path)
                        .with_context(|| format!("reading --bits-map {}", path.display()))?,
                ),
                None => None,
            };
            let parsed_w8_projs = match mixed_w8_projs {
                Some(ref s) => parse_proj_spec(s)?,
                None => Default::default(),
            };
            let parsed_a16_projs = match a16_projs {
                Some(ref s) => parse_a16_proj_spec(s)?,
                None => Default::default(),
            };
            let parsed_o16_projs = match o16_projs {
                Some(ref s) => parse_a16_proj_spec(s)?,
                None => Default::default(),
            };
            let LlmQuantArgs {
                imatrix,
                imatrix_weight,
                imatrix_lambda,
                imatrix_out,
                bits_search_budget,
                bits_search_widths,
                bits_search_out,
                bits_search_sensitivity,
            } = *quant;
            if imatrix.is_none() && imatrix_weight.is_some() {
                bail!("--imatrix-weight needs --imatrix");
            }
            // Without --imatrix, GPTQ adds the prior of the calibration's own mean square input:
            // strength --imatrix-lambda, default IMATRIX_GPTQ_LAMBDA, and 0 leaves it out (the
            // codes and pack bytes of builds without the prior). The default needs calibration
            // tokens (the synthetic Llama always has some); Gemma 4 and Raon builds drop it.
            let gptq = matches!(weight_method, WeightQuantMethod::Gptq { .. });
            let has_calib = parsed_calib_tokens.is_some() || synthetic_llama;
            let explicit_calib_prior = imatrix.is_none() && imatrix_lambda.is_some();
            let calib_prior_lambda = match (&imatrix, imatrix_lambda) {
                (None, Some(lambda)) => {
                    if !gptq {
                        bail!("--imatrix-lambda without --imatrix needs --weights gptq");
                    }
                    Some(check_imatrix_lambda(lambda)?).filter(|&l| l > 0.0)
                }
                (None, None) if gptq && has_calib => Some(IMATRIX_GPTQ_LAMBDA),
                _ => None,
            };
            if imatrix.is_some() && matches!(weight_method, WeightQuantMethod::MinMax) {
                bail!(
                    "--imatrix has no effect with --weights minmax (use mse, smoothquant or gptq)"
                );
            }
            let imatrix_opts = match imatrix {
                Some(ref path) => Some(load_imatrix_options(path, imatrix_weight, imatrix_lambda)?),
                None => None,
            };
            let collect_gptq_inputs = matches!(weight_method, WeightQuantMethod::Gptq { .. });
            let hadamard_max_block = match hadamard_block {
                Some(b) => b,
                None if hadamard => 2048,
                None => 0,
            };
            let mut opts = CompileLlmOptions {
                projection_jobs: jobs,
                bits,
                lm_head_bits,
                weight_method,
                w4_full_range,
                n40_version,
                core_mode: parsed_core_mode,
                chunk_bytes: parse_chunk_mib(chunk_mib)?,
                compression: CompressionKind::from_str_name(&compress)?,
                max_layers,
                smooth_alpha,
                oc_shards: oc_shards.max(1),
                fuse_qkv_mlp,
                prefill_batch,
                prefill_rows: parsed_prefill_rows,
                decode_global4,
                allow_uncalibrated_a16,
                o16_out_headroom,
                mixed_w8_projs: parsed_w8_projs,
                a16_projs: parsed_a16_projs,
                o16_projs: parsed_o16_projs,
                hadamard_max_block,
                knobs: n40c_target::Npu40GemmIsaKnobs {
                    reuse_prompt_inputs,
                    ..n40c_target::Npu40GemmIsaKnobs::default().with_act_bits(act_bits, out_bits)
                },
                imatrix: imatrix_opts,
                calib_prior_lambda,
                ..Default::default()
            };
            let eff_alpha = opts.effective_smooth_alpha();

            if w4_full_range_flag && !gptq && (synthetic_llama || bits_search_budget.is_some()) {
                bail!("--w4-full-range requires --weights gptq");
            }
            if bits_search_budget.is_none()
                && (bits_search_widths.is_some()
                    || bits_search_out.is_some()
                    || bits_search_sensitivity.is_some())
            {
                bail!(
                    "--bits-search-widths, --bits-search-out and --bits-search-sensitivity need --bits-search-budget"
                );
            }
            if !expert_rows.is_empty() && (synthetic_llama || bits_search_budget.is_some()) {
                bail!("--expert-rows needs a mixture-of-experts model");
            }
            if let Some(budget_bpw) = bits_search_budget {
                opts.reject_prefill_rows("--bits-search-budget")?;
                if !budget_bpw.is_finite() || budget_bpw <= 0.0 {
                    bail!(
                        "--bits-search-budget {budget_bpw} must be a positive number of bits per weight"
                    );
                }
                if bits_map_json.is_some() {
                    bail!("--bits-search-budget writes a --bits-map; it does not take one");
                }
                if verify || export_layer0_probes.is_some() || ple_out.is_some() {
                    bail!(
                        "--bits-search-budget builds no pack: drop --verify, --export-layer0-probes and --ple-out"
                    );
                }
                let out_path = bits_search_out
                    .clone()
                    .context("--bits-search-budget needs --bits-search-out FILE")?;
                let sensitivity = match bits_search_sensitivity {
                    Some(ref path) => {
                        let raw = std::fs::read(path).with_context(|| {
                            format!("reading --bits-search-sensitivity {}", path.display())
                        })?;
                        Some(ExternalSensitivity::parse(&raw)?)
                    }
                    None => None,
                };
                let search = BitsSearchOptions {
                    budget_bpw,
                    widths: parse_bits_widths(bits_search_widths.as_deref().unwrap_or("8,6,4"))?,
                    sensitivity,
                };
                // The proxy measures over calibration inputs; external sensitivity needs none.
                let calibrate = search.sensitivity.is_none() || imatrix_out.is_some();
                let report = if synthetic_llama {
                    let model =
                        SyntheticLlamaModel::generate(LlamaConfig::synthetic_tiny(), 20261215);
                    let n_layers_eff = max_layers
                        .unwrap_or(model.config.num_hidden_layers)
                        .min(model.config.num_hidden_layers);
                    if let Some(ref spec) = mixed_w8_layers {
                        opts.mixed_w8_layers = parse_layer_spec(spec, n_layers_eff)?;
                    }
                    let calib_name = if parsed_calib_tokens.is_some() {
                        calib_dataset_name(calib_tokens_file.as_deref())
                    } else {
                        "synthetic".to_string()
                    };
                    let calib_toks = parsed_calib_tokens
                        .clone()
                        .unwrap_or_else(|| vec![3, 17, 42, 101]);
                    let calib_data = if calibrate {
                        let timer = n40c_container::compile_timing::Stage::Calibration.start();
                        let (_, cd) = calibrate_llama_smooth_fp32_chunks_rot(
                            &model,
                            &[calib_toks.as_slice()],
                            max_layers,
                            eff_alpha,
                            opts.effective_bits_for(None, "lm_head"),
                            true,
                            opts.hadamard_max_block,
                        )?;
                        timer.finish(0);
                        if let Some(ref path) = imatrix_out {
                            write_calib_imatrix(
                                path,
                                &model.config,
                                &cd,
                                n_layers_eff,
                                calib_name,
                                (1, calib_toks.len()),
                            )?;
                        }
                        Some(cd)
                    } else {
                        None
                    };
                    search_llama_bits(&model, &opts, calib_data.as_ref(), &search)?
                } else {
                    let dir = if let Some(ref d) = model_dir {
                        d.clone()
                    } else if let Some(ref repo) = hf {
                        SafetensorsDir::resolve_hf_cache_dir(repo)?
                    } else {
                        bail!(
                            "specify one of --model-dir <dir>, --hf <repo>, or --synthetic-llama"
                        );
                    };
                    check_bits_search_supported(&dir.join("config.json"))?;
                    let src = SafetensorsDir::open(&dir)?;
                    let n_layers_eff = max_layers
                        .unwrap_or(src.config().num_hidden_layers)
                        .min(src.config().num_hidden_layers);
                    if let Some(ref spec) = mixed_w8_layers {
                        opts.mixed_w8_layers = parse_layer_spec(spec, n_layers_eff)?;
                    }
                    let calib_data = match parsed_calib_tokens {
                        Some(ref toks) if calibrate => {
                            let chunk_slices: Vec<&[usize]> =
                                toks.chunks(calib_chunk_len).collect();
                            let timer = n40c_container::compile_timing::Stage::Calibration.start();
                            let (_, cd) = calibrate_llama_smooth_fp32_chunks_rot(
                                &src,
                                &chunk_slices,
                                max_layers,
                                eff_alpha,
                                opts.effective_bits_for(None, "lm_head"),
                                true,
                                opts.hadamard_max_block,
                            )?;
                            timer.finish(0);
                            if let Some(ref path) = imatrix_out {
                                write_calib_imatrix(
                                    path,
                                    src.config(),
                                    &cd,
                                    n_layers_eff,
                                    calib_dataset_name(calib_tokens_file.as_deref()),
                                    (chunk_slices.len(), calib_chunk_len.min(toks.len())),
                                )?;
                            }
                            Some(cd)
                        }
                        _ if imatrix_out.is_some() => bail!(
                            "--imatrix-out needs calibration tokens (--calib-tokens-file or --calib-tokens)"
                        ),
                        _ => None,
                    };
                    search_llama_bits(&src, &opts, calib_data.as_ref(), &search)?
                };
                if let Some(parent) = out_path.parent()
                    && !parent.as_os_str().is_empty()
                {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(&out_path, &report.bits_map_json)
                    .with_context(|| format!("writing {}", out_path.display()))?;
                print_bits_search(&report, &search, &out_path);
                return Ok(());
            }
            let output =
                output.context("--output (-o) is required unless --bits-search-budget is given")?;

            let (pack_bytes, summary, verify_rep, layer0_cos) = if synthetic_llama {
                if ple_out.is_some() {
                    bail!("--ple-out is only supported for Qwen4-MoE models");
                }
                let model = SyntheticLlamaModel::generate(LlamaConfig::synthetic_tiny(), 20261215);
                let n_layers_eff = max_layers
                    .unwrap_or(model.config.num_hidden_layers)
                    .min(model.config.num_hidden_layers);
                opts.validate_prefill_rows(&model.config, n_layers_eff)?;
                if let Some(ref spec) = mixed_w8_layers {
                    opts.mixed_w8_layers = parse_layer_spec(spec, n_layers_eff)?;
                }
                if let Some(ref json) = bits_map_json {
                    opts.bits_map = parse_bits_map(json, n_layers_eff)?;
                    opts.bits_map_meta = Some(bits_map_meta(
                        json,
                        n_layers_eff,
                        hex_encode(&sha256_bytes(json.as_bytes())),
                    )?);
                    opts.validate_bits_map(n_layers_eff)?;
                }
                let calib_name = if parsed_calib_tokens.is_some() {
                    calib_dataset_name(calib_tokens_file.as_deref())
                } else {
                    "synthetic".to_string()
                };
                let calib_toks = parsed_calib_tokens.unwrap_or_else(|| vec![3, 17, 42, 101]);
                let timer = n40c_container::compile_timing::Stage::Calibration.start();
                let (_, calib_data) = calibrate_llama_smooth_fp32_chunks_rot(
                    &model,
                    &[calib_toks.as_slice()],
                    max_layers,
                    eff_alpha,
                    opts.effective_bits_for(None, "lm_head"),
                    collect_gptq_inputs,
                    opts.hadamard_max_block,
                )?;
                timer.finish(0);
                if let Some(ref path) = imatrix_out {
                    write_calib_imatrix(
                        path,
                        &model.config,
                        &calib_data,
                        n_layers_eff,
                        calib_name,
                        (1, calib_toks.len()),
                    )?;
                }
                let (bytes, sum) =
                    compile_llama_to_n40pack_calibrated(&model, &opts, Some(&calib_data))?;
                let l0 = if let Some(ref pdir) = export_layer0_probes {
                    Some(export_layer0_silicon_probes(
                        &model,
                        &bytes,
                        &calib_toks,
                        pdir,
                    )?)
                } else {
                    None
                };
                let vrep = if verify {
                    Some(verify_llama_n40pack(&model, &bytes, &calib_toks)?)
                } else {
                    None
                };
                (bytes, sum, vrep, l0)
            } else {
                let dir = if let Some(d) = model_dir {
                    d
                } else if let Some(repo) = hf {
                    SafetensorsDir::resolve_hf_cache_dir(&repo)?
                } else {
                    bail!("specify one of --model-dir <dir>, --hf <repo>, or --synthetic-llama");
                };
                let cfg_path = dir.join("config.json");
                validate_ready_codes_env(
                    ReadyCodesTarget::Checkpoint(&cfg_path),
                    codes_dir.as_deref(),
                    qwen4_codes_dir.as_deref(),
                )?;
                let reject_imatrix =
                    opts.imatrix.is_some() || explicit_calib_prior || imatrix_out.is_some();
                if has_prompt_programs(&cfg_path) {
                    added_rows = take_prompt_rows(&mut opts, &expert_rows)?;
                } else if !expert_rows.is_empty() {
                    bail!("--expert-rows is not supported for this model");
                }
                let inkling = is_inkling2_loop_config_json(&cfg_path);
                if !inkling && ready_codes.is_some() {
                    bail!("--ready-codes is only supported for Inkling2Loop");
                }
                if !inkling && w4_full_range_flag && !gptq {
                    bail!("--w4-full-range requires --weights gptq");
                }
                if inkling {
                    if ready_codes.is_some() && (hadamard || hadamard_block.is_some()) {
                        bail!(
                            "Inkling2Loop --ready-codes conflicts with --hadamard and --hadamard-block"
                        );
                    }
                    reject_unsupported_model_opts(
                        "Inkling2Loop",
                        &opts,
                        ple_out.as_deref(),
                        reject_imatrix,
                        export_layer0_probes.as_deref(),
                    )?;
                    let mut recipe = inkling_compile_recipe(
                        explicit("bits").then_some(opts.bits),
                        bits_map_json.is_some(),
                    )?;
                    if explicit("lm_head_bits") {
                        recipe.lm_head_bits = opts.lm_head_bits;
                    }
                    if explicit("weights") {
                        recipe.weight_method = opts.weight_method;
                    }
                    recipe.w4_full_range =
                        matches!(recipe.weight_method, WeightQuantMethod::Gptq { .. })
                            && !no_w4_full_range;
                    if explicit("n40_version") {
                        recipe.n40_version = opts.n40_version;
                    }
                    if explicit("core_mode") {
                        recipe.core_mode = opts.core_mode;
                    }
                    if explicit("o16_out_headroom") {
                        recipe.o16_out_headroom = opts.o16_out_headroom;
                    }
                    if explicit("hadamard_block") || hadamard {
                        recipe.hadamard_max_block = opts.hadamard_max_block;
                    }
                    if explicit("mixed_w8_projs") {
                        recipe.mixed_w8_projs.clone_from(&opts.mixed_w8_projs);
                    } else if explicit("lm_head_bits") {
                        recipe.mixed_w8_projs.remove("lm_head");
                    }
                    if explicit("a16_projs") || explicit("act_bits") {
                        recipe.a16_projs.clone_from(&opts.a16_projs);
                        recipe.knobs.in_act_bits = opts.knobs.in_act_bits;
                    }
                    if explicit("o16_projs") || explicit("out_bits") {
                        recipe.o16_projs.clone_from(&opts.o16_projs);
                        recipe.knobs.out_act_bits = opts.knobs.out_act_bits;
                    }
                    recipe.projection_jobs = opts.projection_jobs;
                    recipe.chunk_bytes = opts.chunk_bytes;
                    recipe.compression = opts.compression;
                    recipe.max_layers = opts.max_layers;
                    recipe.oc_shards = oc_shards;
                    recipe.decode_global4 = opts.decode_global4;
                    recipe.allow_uncalibrated_a16 = opts.allow_uncalibrated_a16;
                    recipe.smooth_alpha = opts.smooth_alpha;

                    let src = Inkling2LoopSafetensorsDir::open(&dir)?;
                    let n_layers_eff = max_layers
                        .unwrap_or(src.config().num_hidden_layers)
                        .min(src.config().num_hidden_layers);
                    apply_layer_and_bits_map(
                        &mut recipe,
                        n_layers_eff,
                        mixed_w8_layers.as_deref(),
                        bits_map_json.as_deref(),
                    )?;
                    let plan = validate_inkling2_loop_plan(&src, &recipe)?;
                    let calib_toks = parsed_calib_tokens.as_deref();
                    let calib_data = if ready_codes.is_some() {
                        if calib_toks.is_some() && !verify {
                            bail!(
                                "--calib-tokens and --calib-tokens-file need --verify with --ready-codes"
                            );
                        }
                        None
                    } else if let Some(toks) = calib_toks {
                        let chunks: Vec<&[usize]> = toks.chunks(calib_chunk_len).collect();
                        let timer = n40c_container::compile_timing::Stage::Calibration.start();
                        let (_, data) = calibrate_inkling2_loop_fp32_chunks_rot(
                            &src,
                            &chunks,
                            max_layers,
                            matches!(recipe.weight_method, WeightQuantMethod::Gptq { .. }),
                            recipe.hadamard_max_block,
                        )?;
                        timer.finish(0);
                        Some(data)
                    } else {
                        None
                    };
                    let (bytes, sum) = plan.compile(calib_data.as_ref(), ready_codes.as_deref())?;
                    let vrep = if verify {
                        let toks = calib_toks.unwrap_or(&[2, 818, 5279]);
                        let report = eval_inkling2_loop_n40pack_chunks(
                            &src,
                            &bytes,
                            &[&toks[..toks.len().min(4)]],
                        )?;
                        Some(eval_to_verify(report))
                    } else {
                        None
                    };
                    opts = recipe;
                    (bytes, sum, vrep, None)
                } else if is_gemma4_moe_config_json(&cfg_path) {
                    reject_unsupported_model_opts(
                        "Gemma 4 MoE",
                        &opts,
                        ple_out.as_deref(),
                        reject_imatrix,
                        export_layer0_probes.as_deref(),
                    )?;
                    opts.calib_prior_lambda = None;
                    // Gemma 4 builds keep symmetric [-7, 7] by default unless --w4-full-range
                    // is given.
                    opts.w4_full_range &= w4_full_range_flag;
                    let src = Gemma4MoESafetensorsDir::open(&dir)?;
                    let n_layers_eff = max_layers
                        .unwrap_or(src.config().base.num_hidden_layers)
                        .min(src.config().base.num_hidden_layers);
                    apply_layer_and_bits_map(
                        &mut opts,
                        n_layers_eff,
                        mixed_w8_layers.as_deref(),
                        bits_map_json.as_deref(),
                    )?;
                    let expert_bits_map = match qwen4_codes_dir.as_deref() {
                        Some(d) => load_qwen4_ready_expert_bits_for_prefix(
                            d,
                            n_layers_eff,
                            src.config().base.num_hidden_layers,
                            src.config().num_experts,
                        )?,
                        None => None,
                    };
                    let plan = validate_gemma4_moe_plan(&src, &opts, expert_bits_map.as_ref())?;
                    let codes_complete = plan
                        .check_ready_codes(qwen4_codes_dir.as_deref(), strict_codes)?
                        .is_complete();
                    let ready_out_scales = match qwen4_codes_dir.as_deref() {
                        Some(d) => load_qwen4_ready_out_scales(d)?,
                        None => None,
                    };
                    if qwen4_codes_dir.is_none() || codes_complete {
                        require_a16_calib(
                            src.config().emits_any_a16(&opts),
                            parsed_calib_tokens.is_some(),
                            ready_out_scales.is_some(),
                            allow_uncalibrated_a16,
                            true,
                        )?;
                    }
                    let calib_toks = parsed_calib_tokens.as_deref();
                    let timer = n40c_container::compile_timing::Stage::Calibration.start();
                    let calib_data = calibrate_with_ready_codes(
                        ready_out_scales,
                        codes_complete,
                        calib_toks,
                        calib_chunk_len,
                        collect_gptq_inputs,
                        |chunks, collect_inputs| {
                            calibrate_gemma4_moe_fp32_chunks_rot(
                                &src,
                                chunks,
                                max_layers,
                                collect_inputs,
                                opts.hadamard_max_block,
                            )
                        },
                    )?;
                    timer.finish(0);
                    let (bytes, sum) = plan.compile_with_ready_dir_strict(
                        calib_data.as_ref(),
                        qwen4_codes_dir.as_deref(),
                        strict_codes,
                    )?;
                    let vrep = if verify {
                        let vtoks = calib_toks.unwrap_or(&[2, 818, 5279]);
                        let check_slice = &vtoks[..vtoks.len().min(4)];
                        let er = eval_gemma4_moe_n40pack_chunks(&src, &bytes, &[check_slice])?;
                        Some(eval_to_verify(er))
                    } else {
                        None
                    };
                    (bytes, sum, vrep, None)
                } else if is_gemma4_config_json(&cfg_path) {
                    opts.reject_prefill_rows("Gemma 4")?;
                    if ple_out.is_some() {
                        bail!("--ple-out is only supported for Qwen4-MoE models");
                    }
                    if reject_imatrix {
                        bail!(
                            "--imatrix, --imatrix-lambda and --imatrix-out support Llama and Qwen models, not Gemma 4"
                        );
                    }
                    opts.calib_prior_lambda = None;
                    // Gemma 4 builds keep symmetric [-7, 7] by default unless --w4-full-range
                    // is given.
                    opts.w4_full_range &= w4_full_range_flag;
                    let src = Gemma4SafetensorsDir::open(&dir)?;
                    let pack_uses_a16 = src.config().emits_any_a16(&opts);
                    if pack_uses_a16 && parsed_calib_tokens.is_none() && !allow_uncalibrated_a16 {
                        bail!(
                            "A16/O16 LLM compilation requires calibration tokens (`--calib-tokens-file <path>` or `--calib-tokens <ids>`); pass `--allow-uncalibrated-a16` to explicitly allow synthetic weight-RMS fallback scales"
                        );
                    }
                    if pack_uses_a16 && parsed_calib_tokens.is_none() && allow_uncalibrated_a16 {
                        eprintln!(
                            "warning: compiling uncalibrated A16/O16 LLM with synthetic weight-RMS fallback scales (--allow-uncalibrated-a16)"
                        );
                    }
                    let n_layers_eff = max_layers
                        .unwrap_or(src.config().num_hidden_layers)
                        .min(src.config().num_hidden_layers);
                    if let Some(ref spec) = mixed_w8_layers {
                        opts.mixed_w8_layers = parse_layer_spec(spec, n_layers_eff)?;
                    }
                    if let Some(ref json) = bits_map_json {
                        opts.bits_map = parse_bits_map(json, n_layers_eff)?;
                        opts.bits_map_meta = Some(bits_map_meta(
                            json,
                            n_layers_eff,
                            hex_encode(&sha256_bytes(json.as_bytes())),
                        )?);
                        opts.validate_bits_map_except(n_layers_eff, |l, role| {
                            role == "qkv_proj" && src.config().layer_k_eq_v(l)
                        })?;
                    }
                    let calib_toks_ref = parsed_calib_tokens.clone();
                    let calib_data = if let Some(ref toks) = calib_toks_ref {
                        let chunk_slices: Vec<&[usize]> = toks.chunks(calib_chunk_len).collect();
                        let timer = n40c_container::compile_timing::Stage::Calibration.start();
                        let (_, cd) = calibrate_gemma4_fp32_chunks_rot(
                            &src,
                            &chunk_slices,
                            max_layers,
                            eff_alpha,
                            opts.effective_bits_for(None, "lm_head"),
                            collect_gptq_inputs,
                            opts.hadamard_max_block,
                        )?;
                        timer.finish(0);
                        Some(cd)
                    } else {
                        None
                    };
                    let (bytes, sum) =
                        compile_gemma4_to_n40pack_calibrated(&src, &opts, calib_data.as_ref())?;
                    let l0 = if let Some(ref pdir) = export_layer0_probes {
                        let toks = calib_toks_ref.as_deref().unwrap_or(&[2, 818, 5279]);
                        Some(export_gemma4_layer0_probes(&src, &bytes, toks, pdir)?)
                    } else {
                        None
                    };
                    let vrep = if verify {
                        let vtoks = calib_toks_ref.as_deref().unwrap_or(&[2, 818, 5279]);
                        let check_slice = &vtoks[..vtoks.len().min(4)];
                        let er = eval_gemma4_n40pack_chunks(&src, &bytes, &[check_slice])?;
                        Some(eval_to_verify(er))
                    } else {
                        None
                    };
                    (bytes, sum, vrep, l0)
                } else if is_raon1_nano_config_json(&cfg_path) {
                    opts.reject_prefill_rows("Raon1 Nano")?;
                    if ple_out.is_some() {
                        bail!("--ple-out is only supported for Qwen4-MoE models");
                    }
                    // Raon quantizes without the calibration prior and records none.
                    opts.calib_prior_lambda = None;
                    let src = Raon1NanoSafetensorsDir::open(&dir)?;
                    let pack_uses_a16 = src.config().emits_any_a16(&opts);
                    if pack_uses_a16 && parsed_calib_tokens.is_none() && !allow_uncalibrated_a16 {
                        bail!(
                            "A16/O16 LLM compilation requires calibration tokens (`--calib-tokens-file <path>` or `--calib-tokens <ids>`); pass `--allow-uncalibrated-a16` to explicitly allow synthetic weight-RMS fallback scales"
                        );
                    }
                    let n_layers_eff = max_layers
                        .unwrap_or(src.config().num_hidden_layers)
                        .min(src.config().num_hidden_layers);
                    if let Some(ref spec) = mixed_w8_layers {
                        opts.mixed_w8_layers = parse_layer_spec(spec, n_layers_eff)?;
                    }
                    if let Some(ref json) = bits_map_json {
                        opts.bits_map = parse_bits_map(json, n_layers_eff)?;
                        opts.validate_bits_map(n_layers_eff)?;
                    }
                    let calib_toks_ref = parsed_calib_tokens.clone();
                    let calib_data = if let Some(ref toks) = calib_toks_ref {
                        let chunk_slices: Vec<&[usize]> = toks.chunks(calib_chunk_len).collect();
                        let timer = n40c_container::compile_timing::Stage::Calibration.start();
                        let (_, cd) = calibrate_raon_fp32_chunks_rot(
                            &src,
                            &chunk_slices,
                            max_layers,
                            collect_gptq_inputs,
                            opts.hadamard_max_block,
                        )?;
                        timer.finish(0);
                        Some(cd)
                    } else {
                        None
                    };
                    let (bytes, sum) =
                        compile_raon_to_n40pack_calibrated(&src, &opts, calib_data.as_ref())?;
                    let vrep = if verify {
                        let vtoks = calib_toks_ref.as_deref().unwrap_or(&[1, 7, 19, 43]);
                        let check_slice = &vtoks[..vtoks.len().min(4)];
                        let er = eval_raon_n40pack_chunks(&src, &bytes, &[check_slice])?;
                        Some(eval_to_verify(er))
                    } else {
                        None
                    };
                    (bytes, sum, vrep, None)
                } else if is_glm4_moe_lite_config_json(&cfg_path) {
                    reject_unsupported_model_opts(
                        "GLM-4 MoE Lite",
                        &opts,
                        ple_out.as_deref(),
                        reject_imatrix,
                        export_layer0_probes.as_deref(),
                    )?;
                    opts.calib_prior_lambda = None;
                    let src = Glm4MoELiteSafetensorsDir::open(&dir)?;
                    let n_layers_eff = max_layers
                        .unwrap_or(src.config().num_hidden_layers)
                        .min(src.config().num_hidden_layers);
                    apply_layer_and_bits_map(
                        &mut opts,
                        n_layers_eff,
                        mixed_w8_layers.as_deref(),
                        bits_map_json.as_deref(),
                    )?;
                    let expert_bits_map = match qwen4_codes_dir.as_deref() {
                        Some(d) => load_glm4_ready_expert_bits_for_prefix(
                            d,
                            src.config().first_k_dense_replace,
                            n_layers_eff,
                            src.config().num_hidden_layers,
                            src.config().n_routed_experts,
                        )?,
                        None => None,
                    };
                    let plan = validate_glm4_moe_lite_plan(&src, &opts, expert_bits_map.as_ref())?;
                    let codes_complete = plan
                        .check_ready_codes(qwen4_codes_dir.as_deref(), strict_codes)?
                        .is_complete();
                    let ready_out_scales = match qwen4_codes_dir.as_deref() {
                        Some(d) => load_qwen4_ready_out_scales(d)?,
                        None => None,
                    };
                    if qwen4_codes_dir.is_none() || codes_complete {
                        require_a16_calib(
                            src.config().emits_any_a16(&opts),
                            parsed_calib_tokens.is_some(),
                            ready_out_scales.is_some(),
                            allow_uncalibrated_a16,
                            true,
                        )?;
                    }
                    let calib_toks = parsed_calib_tokens.as_deref();
                    let timer = n40c_container::compile_timing::Stage::Calibration.start();
                    let calib_data = calibrate_with_ready_codes(
                        ready_out_scales,
                        codes_complete,
                        calib_toks,
                        calib_chunk_len,
                        collect_gptq_inputs,
                        |chunks, collect_inputs| {
                            calibrate_glm4_moe_lite_fp32_chunks_rot(
                                &src,
                                chunks,
                                max_layers,
                                collect_inputs,
                                opts.hadamard_max_block,
                            )
                        },
                    )?;
                    timer.finish(0);
                    let (bytes, sum) = plan.compile_with_ready_dir_strict(
                        calib_data.as_ref(),
                        qwen4_codes_dir.as_deref(),
                        strict_codes,
                    )?;
                    let vrep = if verify {
                        let vtoks = calib_toks.unwrap_or(&[1, 7, 19, 43]);
                        let check_slice = &vtoks[..vtoks.len().min(4)];
                        let er = eval_glm4_moe_lite_n40pack_chunks(&src, &bytes, &[check_slice])?;
                        Some(eval_to_verify(er))
                    } else {
                        None
                    };
                    (bytes, sum, vrep, None)
                } else if is_gpt_oss_config_json(&cfg_path) {
                    reject_unsupported_model_opts(
                        "gpt-oss",
                        &opts,
                        ple_out.as_deref(),
                        reject_imatrix,
                        export_layer0_probes.as_deref(),
                    )?;
                    if parsed_calib_tokens.is_some() {
                        bail!("gpt-oss does not support --calib-tokens or --calib-tokens-file");
                    }
                    if verify {
                        bail!("gpt-oss does not support --verify");
                    }
                    opts.calib_prior_lambda = None;
                    let model_name = dir
                        .file_name()
                        .and_then(|s| s.to_str())
                        .filter(|s| !s.is_empty())
                        .unwrap_or("gpt-oss");
                    let src = GptOssSafetensorsDir::open(&dir, model_name)?;
                    let n_layers_eff = max_layers
                        .unwrap_or(src.config().num_hidden_layers)
                        .min(src.config().num_hidden_layers);
                    apply_layer_and_bits_map(
                        &mut opts,
                        n_layers_eff,
                        mixed_w8_layers.as_deref(),
                        bits_map_json.as_deref(),
                    )?;
                    let plan = validate_gpt_oss_plan(&src, &opts)?;
                    plan.check_ready_codes(codes_dir.as_deref(), strict_codes)?;
                    let calib = load_gpt_oss_calib(codes_dir.as_deref(), allow_uncalibrated_a16)?;
                    let (bytes, sum) = plan.compile_with_ready_dir_strict(
                        calib.as_ref(),
                        codes_dir.as_deref(),
                        strict_codes,
                    )?;
                    (bytes, sum, None, None)
                } else if is_minicpm5_moe_config_json(&cfg_path) {
                    opts.reject_prefill_rows("MiniCPM5")?;
                    if ple_out.is_some() {
                        bail!("--ple-out is only supported for Qwen4-MoE models");
                    }
                    if reject_imatrix {
                        bail!(
                            "MiniCPM5 does not support --imatrix, --imatrix-lambda or --imatrix-out"
                        );
                    }
                    opts.calib_prior_lambda = None;
                    if export_layer0_probes.is_some() {
                        bail!("MiniCPM5 does not support --export-layer0-probes");
                    }
                    let src = MiniCpm5MoESafetensorsDir::open(&dir)?;
                    let n_layers_eff = max_layers
                        .unwrap_or(src.config().num_hidden_layers)
                        .min(src.config().num_hidden_layers);
                    if let Some(ref spec) = mixed_w8_layers {
                        opts.mixed_w8_layers = parse_layer_spec(spec, n_layers_eff)?;
                    }
                    if let Some(ref json) = bits_map_json {
                        opts.bits_map = parse_bits_map(json, n_layers_eff)?;
                        opts.bits_map_meta = Some(bits_map_meta(
                            json,
                            n_layers_eff,
                            hex_encode(&sha256_bytes(json.as_bytes())),
                        )?);
                    }
                    let plan = validate_minicpm5_moe_plan(&src, &opts)?;
                    if parsed_calib_tokens.is_none()
                        && !allow_uncalibrated_a16
                        && src.config().emits_any_a16(&opts)
                    {
                        bail!(
                            "A16/O16 LLM compilation requires calibration tokens (`--calib-tokens-file <path>` or `--calib-tokens <ids>`); pass `--allow-uncalibrated-a16` to explicitly allow synthetic weight-RMS fallback scales"
                        );
                    }
                    let calib_toks = parsed_calib_tokens.as_deref();
                    let calib_data = if let Some(toks) = calib_toks {
                        let chunk_slices: Vec<&[usize]> = toks.chunks(calib_chunk_len).collect();
                        let timer = n40c_container::compile_timing::Stage::Calibration.start();
                        let cd = calibrate_minicpm5_moe_fp32_chunks_rot(
                            &src,
                            &chunk_slices,
                            max_layers,
                            collect_gptq_inputs,
                            opts.hadamard_max_block,
                        )?;
                        timer.finish(0);
                        Some(cd)
                    } else {
                        None
                    };
                    let (bytes, sum) = plan.compile(calib_data.as_ref())?;
                    let vrep = if verify {
                        let vtoks = calib_toks.unwrap_or(&[0, 7, 19, 43]);
                        let check_slice = &vtoks[..vtoks.len().min(4)];
                        let er = eval_minicpm5_moe_n40pack_chunks(&src, &bytes, &[check_slice])?;
                        Some(eval_to_verify(er))
                    } else {
                        None
                    };
                    (bytes, sum, vrep, None)
                } else if is_nemotron_h_config_json(&cfg_path) {
                    reject_unsupported_model_opts(
                        "Nemotron-H",
                        &opts,
                        ple_out.as_deref(),
                        reject_imatrix,
                        export_layer0_probes.as_deref(),
                    )?;
                    opts.calib_prior_lambda = None;
                    let src = NemotronHSafetensorsDir::open(&dir)?;
                    let n_layers_eff = max_layers
                        .unwrap_or(src.config().num_hidden_layers)
                        .min(src.config().num_hidden_layers);
                    apply_layer_and_bits_map(
                        &mut opts,
                        n_layers_eff,
                        mixed_w8_layers.as_deref(),
                        bits_map_json.as_deref(),
                    )?;
                    let plan = validate_nemotron_h_plan(&src, &opts, None)?;
                    require_a16_calib(
                        src.config().emits_any_a16(&opts),
                        parsed_calib_tokens.is_some(),
                        false,
                        allow_uncalibrated_a16,
                        false,
                    )?;
                    let calib_toks = parsed_calib_tokens.as_deref();
                    let calib_data = if let Some(toks) = calib_toks {
                        let chunk_slices: Vec<&[usize]> = toks.chunks(calib_chunk_len).collect();
                        let timer = n40c_container::compile_timing::Stage::Calibration.start();
                        let cd = calibrate_nemotron_h_fp32_chunks_rot(
                            &src,
                            &chunk_slices,
                            max_layers,
                            collect_gptq_inputs,
                            opts.hadamard_max_block,
                        )?;
                        timer.finish(0);
                        Some(cd)
                    } else {
                        None
                    };
                    let (bytes, sum) = plan.compile(calib_data.as_ref())?;
                    let vrep = if verify {
                        let vtoks = calib_toks.unwrap_or(&[1, 7, 19, 43]);
                        let check_slice = &vtoks[..vtoks.len().min(4)];
                        let er = eval_nemotron_h_n40pack_chunks(&src, &bytes, &[check_slice])?;
                        Some(eval_to_verify(er))
                    } else {
                        None
                    };
                    (bytes, sum, vrep, None)
                } else if is_qwen3_moe_config_json(&cfg_path) {
                    reject_unsupported_model_opts(
                        "Qwen3-MoE",
                        &opts,
                        ple_out.as_deref(),
                        reject_imatrix,
                        export_layer0_probes.as_deref(),
                    )?;
                    opts.calib_prior_lambda = None;
                    let src = Qwen3MoESafetensorsDir::open(&dir)?;
                    let n_layers_eff = max_layers
                        .unwrap_or(src.config().num_hidden_layers)
                        .min(src.config().num_hidden_layers);
                    apply_layer_and_bits_map(
                        &mut opts,
                        n_layers_eff,
                        mixed_w8_layers.as_deref(),
                        bits_map_json.as_deref(),
                    )?;
                    let expert_bits_map = match qwen4_codes_dir.as_deref() {
                        Some(d) => load_qwen4_ready_expert_bits_for_prefix(
                            d,
                            n_layers_eff,
                            src.config().num_hidden_layers,
                            src.config().num_experts,
                        )?,
                        None => None,
                    };
                    let plan = validate_qwen3_moe_plan(&src, &opts, expert_bits_map.as_ref())?;
                    let codes_complete = plan
                        .check_ready_codes(qwen4_codes_dir.as_deref(), strict_codes)?
                        .is_complete();
                    let ready_out_scales = match qwen4_codes_dir.as_deref() {
                        Some(d) => load_qwen4_ready_out_scales(d)?,
                        None => None,
                    };
                    if qwen4_codes_dir.is_none() || codes_complete {
                        require_a16_calib(
                            src.config().emits_any_a16(&opts),
                            parsed_calib_tokens.is_some(),
                            ready_out_scales.is_some(),
                            allow_uncalibrated_a16,
                            true,
                        )?;
                    }
                    let calib_toks = parsed_calib_tokens.as_deref();
                    let timer = n40c_container::compile_timing::Stage::Calibration.start();
                    let calib_data = calibrate_with_ready_codes(
                        ready_out_scales,
                        codes_complete,
                        calib_toks,
                        calib_chunk_len,
                        collect_gptq_inputs,
                        |chunks, collect_inputs| {
                            calibrate_qwen3_moe_fp32_chunks_rot(
                                &src,
                                chunks,
                                max_layers,
                                collect_inputs,
                                opts.hadamard_max_block,
                            )
                        },
                    )?;
                    timer.finish(0);
                    let (bytes, sum) = plan.compile_with_ready_dir_strict(
                        calib_data.as_ref(),
                        qwen4_codes_dir.as_deref(),
                        strict_codes,
                    )?;
                    let vrep = if verify {
                        let vtoks = calib_toks.unwrap_or(&[1, 7, 19, 43]);
                        let check_slice = &vtoks[..vtoks.len().min(4)];
                        let er = eval_qwen3_moe_n40pack_chunks(&src, &bytes, &[check_slice])?;
                        Some(eval_to_verify(er))
                    } else {
                        None
                    };
                    (bytes, sum, vrep, None)
                } else if is_qwen4_moe_config_json(&cfg_path)
                    || is_qwen35_moe_config_json(&cfg_path)
                {
                    let is_qwen35 = is_qwen35_moe_config_json(&cfg_path);
                    let model_label = if is_qwen35 {
                        "Qwen3.5/3.6-MoE"
                    } else {
                        "Qwen4-MoE"
                    };
                    if is_qwen35 && ple_out.is_some() {
                        bail!("--ple-out is only supported for Qwen4-MoE models");
                    }
                    if reject_imatrix {
                        bail!(
                            "{model_label} does not support --imatrix, --imatrix-lambda or --imatrix-out"
                        );
                    }
                    opts.calib_prior_lambda = None;
                    if export_layer0_probes.is_some() {
                        bail!("{model_label} does not support --export-layer0-probes");
                    }
                    let src = Qwen4MoESafetensorsDir::open(&dir)?;
                    let n_layers_eff = max_layers
                        .unwrap_or(src.config().num_hidden_layers)
                        .min(src.config().num_hidden_layers);
                    if let Some(ref spec) = mixed_w8_layers {
                        opts.mixed_w8_layers = parse_layer_spec(spec, n_layers_eff)?;
                    }
                    if let Some(ref json) = bits_map_json {
                        opts.bits_map = parse_bits_map(json, n_layers_eff)?;
                        opts.bits_map_meta = Some(bits_map_meta(
                            json,
                            n_layers_eff,
                            hex_encode(&sha256_bytes(json.as_bytes())),
                        )?);
                    }
                    let expert_bits_map = match qwen4_codes_dir.as_deref() {
                        Some(d) => load_qwen4_ready_expert_bits_for_prefix(
                            d,
                            n_layers_eff,
                            src.config().num_hidden_layers,
                            src.config().num_experts,
                        )?,
                        None => None,
                    };
                    let plan = validate_qwen4_moe_plan(&src, &opts, expert_bits_map.as_ref())?;
                    let codes_complete = plan
                        .check_ready_codes(qwen4_codes_dir.as_deref(), strict_codes)?
                        .is_complete();
                    let ready_out_scales = match qwen4_codes_dir.as_deref() {
                        Some(d) => load_qwen4_ready_out_scales(d)?,
                        None => None,
                    };
                    if qwen4_codes_dir.is_none() || codes_complete {
                        require_a16_calib(
                            src.config().emits_any_a16(&opts),
                            parsed_calib_tokens.is_some(),
                            ready_out_scales.is_some(),
                            allow_uncalibrated_a16,
                            true,
                        )?;
                    }
                    let calib_toks = parsed_calib_tokens.as_deref();
                    let timer = n40c_container::compile_timing::Stage::Calibration.start();
                    let calib_data = calibrate_with_ready_codes(
                        ready_out_scales,
                        codes_complete,
                        calib_toks,
                        calib_chunk_len,
                        collect_gptq_inputs,
                        |chunks, collect_inputs| {
                            calibrate_qwen4_moe_fp32_chunks_rot(
                                &src,
                                chunks,
                                max_layers,
                                collect_inputs,
                                opts.hadamard_max_block,
                            )
                        },
                    )?;
                    timer.finish(0);
                    let (bytes, sum) = plan.compile_with_ready_dir_strict(
                        calib_data.as_ref(),
                        ple_out.as_deref(),
                        qwen4_codes_dir.as_deref(),
                        strict_codes,
                    )?;
                    let vrep = if verify {
                        let vtoks = calib_toks.unwrap_or(&[1, 7, 19, 43]);
                        let check_slice = &vtoks[..vtoks.len().min(4)];
                        let er = eval_qwen4_moe_n40pack_chunks(
                            &src,
                            &bytes,
                            &[check_slice],
                            ple_out.as_deref(),
                        )?;
                        Some(eval_to_verify(er))
                    } else {
                        None
                    };
                    (bytes, sum, vrep, None)
                } else {
                    if ple_out.is_some() {
                        bail!("--ple-out is only supported for Qwen4-MoE models");
                    }
                    let src = SafetensorsDir::open(&dir)?;
                    let n_layers_eff = max_layers
                        .unwrap_or(src.config().num_hidden_layers)
                        .min(src.config().num_hidden_layers);
                    opts.validate_prefill_rows(src.config(), n_layers_eff)?;
                    let pack_uses_a16 = src.config().emits_any_a16(&opts);
                    if pack_uses_a16 && parsed_calib_tokens.is_none() && !allow_uncalibrated_a16 {
                        bail!(
                            "A16/O16 LLM compilation requires calibration tokens (`--calib-tokens-file <path>` or `--calib-tokens <ids>`); pass `--allow-uncalibrated-a16` to explicitly allow synthetic weight-RMS fallback scales"
                        );
                    }
                    if pack_uses_a16 && parsed_calib_tokens.is_none() && allow_uncalibrated_a16 {
                        eprintln!(
                            "warning: compiling uncalibrated A16/O16 LLM with synthetic weight-RMS fallback scales (--allow-uncalibrated-a16)"
                        );
                    }
                    if let Some(ref spec) = mixed_w8_layers {
                        opts.mixed_w8_layers = parse_layer_spec(spec, n_layers_eff)?;
                    }
                    if let Some(ref json) = bits_map_json {
                        opts.bits_map = parse_bits_map(json, n_layers_eff)?;
                        opts.bits_map_meta = Some(bits_map_meta(
                            json,
                            n_layers_eff,
                            hex_encode(&sha256_bytes(json.as_bytes())),
                        )?);
                        opts.validate_bits_map(n_layers_eff)?;
                    }
                    let calib_toks_ref = parsed_calib_tokens.clone();
                    let calib_data = if let Some(ref toks) = calib_toks_ref {
                        let chunk_slices: Vec<&[usize]> = toks.chunks(calib_chunk_len).collect();
                        let timer = n40c_container::compile_timing::Stage::Calibration.start();
                        let (_, cd) = calibrate_llama_smooth_fp32_chunks_rot(
                            &src,
                            &chunk_slices,
                            max_layers,
                            eff_alpha,
                            opts.effective_bits_for(None, "lm_head"),
                            collect_gptq_inputs,
                            opts.hadamard_max_block,
                        )?;
                        timer.finish(0);
                        if let Some(ref path) = imatrix_out {
                            write_calib_imatrix(
                                path,
                                src.config(),
                                &cd,
                                n_layers_eff,
                                calib_dataset_name(calib_tokens_file.as_deref()),
                                (chunk_slices.len(), calib_chunk_len.min(toks.len())),
                            )?;
                        }
                        Some(cd)
                    } else {
                        if imatrix_out.is_some() {
                            bail!(
                                "--imatrix-out needs calibration tokens (--calib-tokens-file or --calib-tokens)"
                            );
                        }
                        None
                    };
                    let (bytes, sum) =
                        compile_llama_to_n40pack_calibrated(&src, &opts, calib_data.as_ref())?;
                    let l0 = if let Some(ref pdir) = export_layer0_probes {
                        let toks = calib_toks_ref.as_deref().unwrap_or(&[0, 1, 2, 3]);
                        Some(export_layer0_silicon_probes(&src, &bytes, toks, pdir)?)
                    } else {
                        None
                    };
                    let vrep = if verify {
                        let vtoks = calib_toks_ref.as_deref().unwrap_or(&[1, 2]);
                        let check_slice = &vtoks[..vtoks.len().min(4)];
                        Some(verify_llama_n40pack(&src, &bytes, check_slice)?)
                    } else {
                        None
                    };
                    (bytes, sum, vrep, l0)
                }
            };

            if let Some(parent) = output.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            let mut summary = summary;
            if added_rows == PromptRows::default() {
                let timer = n40c_container::compile_timing::Stage::WritePack.start();
                if is_xyloq_path(&output) {
                    let written = write_n40pack_bytes_to_xyloq(&pack_bytes, &output)
                        .with_context(|| format!("writing {}", output.display()))?;
                    summary.n40pack_bytes = written;
                    timer.finish(written);
                } else {
                    std::fs::write(&output, &pack_bytes)
                        .with_context(|| format!("writing {}", output.display()))?;
                    timer.finish(pack_bytes.len());
                }
            } else {
                let added = write_with_prompt_reuse(
                    &pack_bytes,
                    &output,
                    &added_rows,
                    reuse_prompt_inputs,
                )?;
                print_added_programs(&added);
                summary.n40pack_bytes = usize::try_from(std::fs::metadata(&output)?.len())?;
            }
            let (def_a, def_o) = opts.effective_act_bits_for("q_proj");
            let (lm_a, lm_o) = opts.effective_act_bits_for("lm_head");
            println!(
                "Compiled LLM {} -> {} ({} bytes, layers={}, subgraphs={}, host_tensors={}, npu_weights={:.2} MiB, W{}A{}/O{} | lm_head=W{}A{}/O{}, mode={:?}, w8_layers={}, w8_projs={}, a16_projs={}, o16_projs={})",
                summary.model_name,
                output.display(),
                summary.n40pack_bytes,
                summary.layers_compiled,
                summary.subgraphs_emitted,
                summary.host_tensors_emitted,
                summary.total_npu_weight_bytes as f64 / (1024.0 * 1024.0),
                summary.bits,
                def_a,
                def_o,
                summary.lm_head_bits,
                lm_a,
                lm_o,
                opts.core_mode,
                opts.mixed_w8_layers.len(),
                opts.mixed_w8_projs.len(),
                opts.a16_projs.len(),
                opts.o16_projs.len(),
            );
            if !opts.bits_map.is_empty() {
                println!(
                    "  --bits-map: {} rules; per-projection widths are in xylo_quant.layers",
                    opts.bits_map.len()
                );
            }
            if let Some(ref o) = opts.imatrix {
                println!(
                    "  --imatrix: {} entries ({}), W={}, lambda={}, sha256 {}",
                    o.imatrix.entries.len(),
                    o.imatrix.format.as_str(),
                    o.weight,
                    o.lambda,
                    o.sha256
                );
            } else if let Some(lambda) = opts.calib_prior_lambda {
                println!(
                    "  GPTQ prior of the calibration's own mean square input, lambda {lambda} (--imatrix-lambda 0 drops it)"
                );
            }
            if o16_out_headroom != O16Headroom::X1 {
                let (tiles, folded) = n40c_target::o16_tile_stats();
                if tiles == 0 {
                    eprintln!(
                        "warning: --o16-out-headroom {o16_out_headroom} had no effect: the pack has no 16-bit-output projection"
                    );
                } else {
                    println!(
                        "  O16 headroom {o16_out_headroom}: {folded} of {tiles} O16 post-MAC tiles took part or all of it in their multipliers"
                    );
                }
            }
            if let Some(cos_list) = layer0_cos {
                println!("  Exported Layer-0 probes:");
                for (name, cos) in cos_list {
                    println!("    {name:<20} FP32-vs-sim cos={cos:.6}");
                }
            }
            if let Some(vr) = verify_rep {
                println!(
                    "  Verify ({} tokens): mean_logit_cos={:.6}, min_logit_cos={:.6}, mean_kl={:.6}, top1={}/{}, rmse={:.5}",
                    vr.tokens_checked,
                    vr.mean_logit_cosine,
                    vr.min_logit_cosine,
                    vr.mean_kl_div,
                    vr.top1_matches,
                    vr.tokens_checked,
                    vr.rmse,
                );
            }
        }

        Command::EvalLlmKl {
            model_dir,
            hf,
            pack,
            tokens_file,
            seq_len,
            max_chunks,
            ple_file,
            json_out,
        } => {
            let dir = if let Some(d) = model_dir {
                d
            } else if let Some(repo) = hf {
                SafetensorsDir::resolve_hf_cache_dir(&repo)?
            } else {
                bail!("specify one of --model-dir <dir> or --hf <repo>");
            };
            let pack_bytes =
                std::fs::read(&pack).with_context(|| format!("reading {}", pack.display()))?;
            let raw_toks = std::fs::read_to_string(&tokens_file)
                .with_context(|| format!("reading {}", tokens_file.display()))?;
            let mut toks = Vec::new();
            for tok in raw_toks.split(|c: char| c == ',' || c.is_ascii_whitespace()) {
                if !tok.is_empty() {
                    toks.push(
                        tok.parse::<usize>()
                            .with_context(|| format!("invalid token id {tok:?}"))?,
                    );
                }
            }
            if toks.len() < 2 {
                bail!("tokens file needs at least 2 token IDs");
            }
            let clen = seq_len.max(2);
            let chunks_owned: Vec<&[usize]> = toks
                .chunks(clen)
                .filter(|c| c.len() >= 2)
                .take(max_chunks.max(1))
                .collect();
            let cfg_path = dir.join("config.json");
            let (model_name, rep) = if is_qwen4_moe_config_json(&cfg_path)
                || is_qwen35_moe_config_json(&cfg_path)
            {
                if is_qwen35_moe_config_json(&cfg_path) && ple_file.is_some() {
                    bail!("--ple-file is only supported for Qwen4-MoE models");
                }
                let src = Qwen4MoESafetensorsDir::open(&dir)?;
                let mname = src.config().model_name.clone();
                let r = eval_qwen4_moe_n40pack_chunks(
                    &src,
                    &pack_bytes,
                    &chunks_owned,
                    ple_file.as_deref(),
                )?;
                (mname, r)
            } else {
                if ple_file.is_some() {
                    bail!("--ple-file is only supported for Qwen4-MoE models");
                }
                if is_gemma4_moe_config_json(&cfg_path) {
                    let src = Gemma4MoESafetensorsDir::open(&dir)?;
                    let mname = src.config().base.model_name.clone();
                    let r = eval_gemma4_moe_n40pack_chunks(&src, &pack_bytes, &chunks_owned)?;
                    (mname, r)
                } else if is_gemma4_config_json(&cfg_path) {
                    let src = Gemma4SafetensorsDir::open(&dir)?;
                    let mname = src.config().model_name.clone();
                    let r = eval_gemma4_n40pack_chunks(&src, &pack_bytes, &chunks_owned)?;
                    (mname, r)
                } else if is_raon1_nano_config_json(&cfg_path) {
                    let src = Raon1NanoSafetensorsDir::open(&dir)?;
                    let mname = src.config().model_name.clone();
                    let r = eval_raon_n40pack_chunks(&src, &pack_bytes, &chunks_owned)?;
                    (mname, r)
                } else if is_glm4_moe_lite_config_json(&cfg_path) {
                    let src = Glm4MoELiteSafetensorsDir::open(&dir)?;
                    let mname = src.config().model_name.clone();
                    let r = eval_glm4_moe_lite_n40pack_chunks(&src, &pack_bytes, &chunks_owned)?;
                    (mname, r)
                } else if is_inkling2_loop_config_json(&cfg_path) {
                    let src = Inkling2LoopSafetensorsDir::open(&dir)?;
                    let mname = src.config().model_name.clone();
                    let r = eval_inkling2_loop_n40pack_chunks(&src, &pack_bytes, &chunks_owned)?;
                    (mname, r)
                } else if is_gpt_oss_config_json(&cfg_path) {
                    bail!("gpt-oss does not support eval-llm-kl");
                } else if is_minicpm5_moe_config_json(&cfg_path) {
                    let src = MiniCpm5MoESafetensorsDir::open(&dir)?;
                    let mname = src.config().model_name.clone();
                    let r = eval_minicpm5_moe_n40pack_chunks(&src, &pack_bytes, &chunks_owned)?;
                    (mname, r)
                } else if is_nemotron_h_config_json(&cfg_path) {
                    let src = NemotronHSafetensorsDir::open(&dir)?;
                    let mname = src.config().model_name.clone();
                    let r = eval_nemotron_h_n40pack_chunks(&src, &pack_bytes, &chunks_owned)?;
                    (mname, r)
                } else if is_qwen3_moe_config_json(&cfg_path) {
                    let src = Qwen3MoESafetensorsDir::open(&dir)?;
                    let mname = src.config().model_name.clone();
                    let r = eval_qwen3_moe_n40pack_chunks(&src, &pack_bytes, &chunks_owned)?;
                    (mname, r)
                } else {
                    let src = SafetensorsDir::open(&dir)?;
                    let mname = src.config().model_name.clone();
                    let r = eval_llm_n40pack_chunks(&src, &pack_bytes, &chunks_owned)?;
                    (mname, r)
                }
            };
            println!(
                "Eval {} vs {} ({} chunks x {} = {} tokens, {} NLL pos):",
                pack.display(),
                model_name,
                rep.chunks_checked,
                clen,
                rep.tokens_checked,
                rep.nll_positions,
            );
            println!(
                "  mean_kl={:.6}  max_kl={:.6}  fp32_ppl={:.4}  quant_ppl={:.4} ({:+.2}%)  top1={:.2}% ({}/{})  mean_cos={:.6}  min_cos={:.6}  rmse={:.5}",
                rep.mean_kl_div,
                rep.max_kl_div,
                rep.fp32_ppl,
                rep.quant_ppl,
                rep.ppl_delta_pct,
                rep.top1_pct,
                rep.top1_matches,
                rep.tokens_checked,
                rep.mean_logit_cosine,
                rep.min_logit_cosine,
                rep.rmse,
            );
            if let Some(jpath) = json_out {
                std::fs::write(&jpath, serde_json::to_string_pretty(&rep)?)?;
            }
        }

        Command::CheckGemma4Golden {
            model_dir,
            golden_json,
        } => {
            let src = Gemma4SafetensorsDir::open(&model_dir)?;
            let raw = std::fs::read_to_string(&golden_json)
                .with_context(|| format!("reading {}", golden_json.display()))?;
            let g: serde_json::Value = serde_json::from_str(&raw)?;
            let ids: Vec<usize> = g["input_ids"]
                .as_array()
                .context("missing input_ids")?
                .iter()
                .filter_map(|v| v.as_u64().map(|x| x as usize))
                .collect();
            let watch: Vec<usize> = g["layers_last_first16"]
                .as_object()
                .map(|m| m.keys().filter_map(|k| k.parse::<usize>().ok()).collect())
                .unwrap_or_default();
            let out = forward_gemma4_fp32_with_hooks(&src, &ids, &watch)?;
            println!(
                "=== Gemma4 FP32 Golden Check: {} ===",
                src.config().model_name
            );
            if let Some(obj) = g["layers_last_first16"].as_object() {
                for (k, val) in obj {
                    let l: usize = k.parse()?;
                    let ref_v: Vec<f32> = val
                        .as_array()
                        .context("layer array")?
                        .iter()
                        .filter_map(|x| x.as_f64().map(|f| f as f32))
                        .collect();
                    let got = &out.watched_last_hidden[&l][..ref_v.len()];
                    let max_d = got
                        .iter()
                        .zip(ref_v.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    println!(
                        "  layer {l:02}: max_abs_diff={max_d:.6e}  got[0..3]={:?}  ref[0..3]={:?}",
                        &got[..3],
                        &ref_v[..3]
                    );
                }
            }
            let ref_l64: Vec<f32> = g["logits_last_first64"]
                .as_array()
                .context("logits_last_first64")?
                .iter()
                .filter_map(|x| x.as_f64().map(|f| f as f32))
                .collect();
            let got_l64 = &out.last_logits[..ref_l64.len()];
            let max_l = got_l64
                .iter()
                .zip(ref_l64.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&a, &b) in got_l64.iter().zip(ref_l64.iter()) {
                dot += f64::from(a) * f64::from(b);
                na += f64::from(a) * f64::from(a);
                nb += f64::from(b) * f64::from(b);
            }
            let cos64 = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
            let mut ranked: Vec<(usize, f32)> =
                out.last_logits.iter().copied().enumerate().collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            let top5: Vec<(usize, f32)> = ranked.into_iter().take(5).collect();
            println!("  logits[0..64]: max_abs_diff={max_l:.6e}  cos={cos64:.8}");
            println!("  top5 got: {top5:?}");
            if let Some(tref) = g["top16"].as_array() {
                let r5: Vec<(u64, f64)> = tref
                    .iter()
                    .take(5)
                    .map(|x| (x[0].as_u64().unwrap_or(0), x[1].as_f64().unwrap_or(0.0)))
                    .collect();
                println!("  top5 ref: {r5:?}");
            }
            if let Some(chat_arr) = g.get("chat_ids").and_then(|v| v.as_array()) {
                let cids: Vec<usize> = chat_arr
                    .iter()
                    .filter_map(|v| v.as_u64().map(|x| x as usize))
                    .collect();
                let cout = forward_gemma4_fp32_with_hooks(&src, &cids, &[])?;
                let mut cranked: Vec<(usize, f32)> =
                    cout.last_logits.iter().copied().enumerate().collect();
                cranked.sort_by(|a, b| b.1.total_cmp(&a.1));
                let ctop5: Vec<(usize, f32)> = cranked.into_iter().take(5).collect();
                println!("  chat top5 got: {ctop5:?}");
            }
        }

        Command::CompileGemma4Mm {
            model_dir,
            modality,
            output,
            oc_shards,
            hadamard,
            core_mode,
            prefill_batch,
        } => {
            let opts = CompileGemma4MmOptions {
                oc_shards: oc_shards.max(1),
                hadamard_max_block: if hadamard { 2048 } else { 0 },
                core_mode: parse_core_mode(&core_mode)?,
                prefill_batch,
            };
            let (bytes, mut summary) = compile_gemma4_mm_dir(&model_dir, &modality, &opts)?;
            if let Some(parent) = output.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            if is_xyloq_path(&output) {
                summary.bundle_bytes = write_n40pack_bytes_to_xyloq(&bytes, &output)
                    .with_context(|| format!("writing {}", output.display()))?;
            } else {
                std::fs::write(&output, &bytes)
                    .with_context(|| format!("writing {}", output.display()))?;
            }
            println!(
                "Compiled Gemma4 MM ({:?}) -> {} ({} bytes, subgraphs={}, host_tensors={}, npu_weights={:.2} MiB, sim_vs_fp32_cos={:.6})",
                summary.kind,
                output.display(),
                summary.bundle_bytes,
                summary.subgraphs,
                summary.host_tensors,
                (summary.npu_weight_bytes as f64) / (1024.0 * 1024.0),
                summary.sim_vs_fp32_cosine,
            );
        }

        Command::CompileOnnxPack {
            model,
            output,
            calib,
            calib_samples,
            weights,
            bits,
            mode,
            max_m_chunk,
            min_npu_macs,
            out_headroom,
            a16_linear,
            json_out,
        } => {
            if bits != 8 && bits != 4 {
                bail!("unsupported --bits {bits}; expected 8 or 4");
            }
            let weight_method = parse_weight_method(&weights)?;
            let core_mode = match parse_core_mode(&mode)? {
                CoreMode::Single => CoreMode::Single,
                CoreMode::Global4 => CoreMode::Global4,
                CoreMode::Global8 | CoreMode::Multi | CoreMode::All => CoreMode::Global8,
            };
            let opts = CompileOnnxPackOptions {
                bits,
                weight_method,
                core_mode,
                max_m_chunk,
                min_npu_macs,
                out_headroom,
                a16_linear,
            };
            let calib_refs: Vec<&Path> = calib.iter().map(PathBuf::as_path).collect();
            let (bytes, mut summary) =
                compile_onnx_file_to_n40pack(&model, &calib_refs, calib_samples, &opts)?;
            if let Some(parent) = output.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            let written_bytes = if is_xyloq_path(&output) {
                let written = write_n40pack_bytes_to_xyloq(&bytes, &output)
                    .with_context(|| format!("writing {}", output.display()))?;
                summary.bundle_bytes = written;
                written
            } else {
                std::fs::write(&output, &bytes)
                    .with_context(|| format!("writing {}", output.display()))?;
                bytes.len()
            };
            println!(
                "Compiled ONNX pack {} -> {} ({:.2} MiB, INT{}, mode={:?})",
                model.display(),
                output.display(),
                written_bytes as f64 / (1024.0 * 1024.0),
                bits,
                core_mode,
            );
            println!(
                "  Inputs {:?} -> Outputs {:?}",
                summary.input_shapes, summary.output_shapes
            );
            println!(
                "  NPU subgraphs: {} | Host ops: {} | NPU MACs: {:.2}M / {:.2}M ({:.2}%)",
                summary.npu_subgraphs,
                summary.host_ops,
                summary.npu_macs as f64 / 1e6,
                summary.total_macs as f64 / 1e6,
                summary.npu_mac_pct,
            );
            println!(
                "  Calib check (sample 0 vs FP32): cosine={:.6} (max_m_chunk={}, min_npu_macs={}, out_headroom={:.2})",
                summary.sim_vs_fp32_cosine, max_m_chunk, min_npu_macs, out_headroom,
            );
            if let Some(jp) = json_out {
                let val = serde_json::json!({
                    "model": model.display().to_string(),
                    "output": output.display().to_string(),
                    "bundle_bytes": summary.bundle_bytes,
                    "bits": bits,
                    "core_mode": format!("{core_mode:?}"),
                    "input_shapes": summary.input_shapes,
                    "output_shapes": summary.output_shapes,
                    "npu_subgraphs": summary.npu_subgraphs,
                    "host_ops": summary.host_ops,
                    "npu_macs": summary.npu_macs,
                    "total_macs": summary.total_macs,
                    "npu_mac_pct": summary.npu_mac_pct,
                    "sim_vs_fp32_cosine": summary.sim_vs_fp32_cosine,
                });
                std::fs::write(&jp, serde_json::to_string_pretty(&val)?)
                    .with_context(|| format!("writing {}", jp.display()))?;
            }
        }

        Command::CheckOnnxPack {
            model,
            pack,
            inputs,
            samples,
            min_cosine,
        } => {
            let onnx = load_file(&model)?;
            let mut graph = n40c_ir::from_onnx(&onnx)?;
            n40c_ir::passes::fuse_conv_bn(&mut graph);
            n40c_ir::passes::eliminate_identities_and_dce(&mut graph);
            n40c_ir::infer_shapes(&mut graph)?;
            let input_shapes: Vec<Vec<usize>> = graph
                .inputs
                .iter()
                .map(|&vid| graph.value(vid).ty.shape.clone())
                .collect();
            let input_refs: Vec<&Path> = inputs.iter().map(PathBuf::as_path).collect();
            let eval_samples = load_calibration_samples_multi(&input_refs, &input_shapes, samples)?;
            let pack_bytes =
                std::fs::read(&pack).with_context(|| format!("reading {}", pack.display()))?;
            let mut cos_sum = 0.0f64;
            let mut cos_min = 1.0f64;
            let mut pcc_sum = 0.0f64;
            let mut pcc_min = 1.0f64;
            for (si, sample) in eval_samples.iter().enumerate() {
                let mut feed = std::collections::HashMap::with_capacity(graph.inputs.len());
                for (&vid, tensor) in graph.inputs.iter().zip(sample.iter()) {
                    feed.insert(vid, tensor.clone());
                }
                let fp32 = n40c_calib::eval_graph_f32(&graph, &feed).map_err(anyhow::Error::msg)?;
                let pack_outs = eval_onnx_pack_bytes(&pack_bytes, sample)?;
                let mut ref_flat = Vec::new();
                let mut got_flat = Vec::new();
                for &vid in &graph.outputs {
                    ref_flat.extend_from_slice(&fp32[&vid].data);
                }
                for out in &pack_outs {
                    got_flat.extend_from_slice(&out.data);
                }
                if ref_flat.len() != got_flat.len() {
                    bail!(
                        "sample {si}: output length mismatch (fp32={} vs pack={})",
                        ref_flat.len(),
                        got_flat.len()
                    );
                }
                let n = ref_flat.len() as f64;
                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                let mut ma = 0.0f64;
                let mut mb = 0.0f64;
                for (&a, &b) in ref_flat.iter().zip(got_flat.iter()) {
                    let fa = f64::from(a);
                    let fb = f64::from(b);
                    dot += fa * fb;
                    na += fa * fa;
                    nb += fb * fb;
                    ma += fa;
                    mb += fb;
                }
                let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
                ma /= n.max(1.0);
                mb /= n.max(1.0);
                let mut cov = 0.0f64;
                let mut va = 0.0f64;
                let mut vb = 0.0f64;
                for (&a, &b) in ref_flat.iter().zip(got_flat.iter()) {
                    let da = f64::from(a) - ma;
                    let db = f64::from(b) - mb;
                    cov += da * db;
                    va += da * da;
                    vb += db * db;
                }
                let pcc = cov / (va.sqrt() * vb.sqrt()).max(1e-30);
                cos_sum += cos;
                cos_min = cos_min.min(cos);
                pcc_sum += pcc;
                pcc_min = pcc_min.min(pcc);
            }
            let mean_cos = cos_sum / eval_samples.len() as f64;
            let mean_pcc = pcc_sum / eval_samples.len() as f64;
            println!(
                "CheckOnnxPack ({} sample(s)): mean_cos={mean_cos:.6} min_cos={cos_min:.6} mean_pcc={mean_pcc:.6} min_pcc={pcc_min:.6}",
                eval_samples.len()
            );
            if mean_cos < min_cosine {
                bail!("mean cosine {mean_cos:.6} < required {min_cosine:.6}");
            }
        }

        Command::CheckGemma4MmGolden {
            model_dir,
            modality,
            golden_json,
        } => {
            let src = Gemma4SafetensorsDir::open(&model_dir)?;
            let raw = std::fs::read_to_string(&golden_json)
                .with_context(|| format!("reading {}", golden_json.display()))?;
            let g: serde_json::Value = serde_json::from_str(&raw)?;
            let cfg_path = model_dir.join("config.json");
            let fallback = model_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("gemma4");
            let parse_2d = |val: &serde_json::Value| -> Result<Vec<Vec<f32>>> {
                val.as_array()
                    .context("expected 2D array")?
                    .iter()
                    .map(|row| {
                        Ok(row
                            .as_array()
                            .context("expected inner array")?
                            .iter()
                            .filter_map(|x| x.as_f64().map(|f| f as f32))
                            .collect())
                    })
                    .collect()
            };
            let parse_pos = |val: &serde_json::Value| -> Result<Vec<(i32, i32)>> {
                val.as_array()
                    .context("expected positions array")?
                    .iter()
                    .map(|pair| {
                        let a = pair.as_array().context("expected [x,y]")?;
                        Ok((
                            a[0].as_i64().unwrap_or(-1) as i32,
                            a[1].as_i64().unwrap_or(-1) as i32,
                        ))
                    })
                    .collect()
            };
            let got: Vec<Vec<f32>> = match modality.as_str() {
                "vision" => {
                    let vcfg = Gemma4VisionConfig::from_hf_config_json(&cfg_path, fallback)?;
                    let px = parse_2d(&g["pixel_values"])?;
                    let pos = parse_pos(&g["positions"])?;
                    forward_gemma4_vision_fp32(&src, &vcfg, &px, &pos)?
                }
                "audio" => {
                    let acfg = Gemma4AudioConfig::from_hf_config_json(&cfg_path, fallback)?;
                    let mel_rows = parse_2d(&g["mel"])?;
                    let t_frames = mel_rows.len();
                    let mask: Vec<bool> = g["mask"]
                        .as_array()
                        .context("mask array")?
                        .iter()
                        .map(|v| v.as_bool().unwrap_or(true))
                        .collect();
                    let mel_flat: Vec<f32> = mel_rows.into_iter().flatten().collect();
                    let (out, _om) =
                        forward_gemma4_audio_fp32(&src, &acfg, &mel_flat, t_frames, &mask)?;
                    out
                }
                "unified_vision" => {
                    let ucfg = Gemma4UnifiedMmConfig::from_hf_config_json(&cfg_path, fallback)?;
                    let px = parse_2d(&g["pixel_values"])?;
                    let pos = parse_pos(&g["positions"])?;
                    forward_gemma4_unified_vision_fp32(&src, &ucfg, &px, &pos)?
                }
                "unified_audio" => {
                    let ucfg = Gemma4UnifiedMmConfig::from_hf_config_json(&cfg_path, fallback)?;
                    let frames = parse_2d(&g["audio_frames"])?;
                    forward_gemma4_unified_audio_fp32(&src, &ucfg, &frames)?
                }
                other => bail!("unknown modality {other:?}"),
            };
            let ref_out = parse_2d(&g["ref_out"])?;
            let flat_got: Vec<f32> = got.into_iter().flatten().collect();
            let flat_ref: Vec<f32> = ref_out.into_iter().flatten().collect();
            let n = flat_got.len().min(flat_ref.len());
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            let mut max_d = 0.0f32;
            for i in 0..n {
                let a = flat_got[i];
                let b = flat_ref[i];
                dot += f64::from(a) * f64::from(b);
                na += f64::from(a) * f64::from(a);
                nb += f64::from(b) * f64::from(b);
                max_d = max_d.max((a - b).abs());
            }
            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
            println!(
                "Gemma4 MM Golden ({modality}): len={n} (got={} ref={}) cos={cos:.8} max_abs_diff={max_d:.6e}",
                flat_got.len(),
                flat_ref.len()
            );
        }
    }
    Ok(())
}

fn parse_chunk_mib(chunk_mib: u64) -> Result<u64> {
    let bytes = chunk_mib.saturating_mul(1024 * 1024);
    if bytes == 0 || bytes > MAX_STREAM_CHUNK_BYTES {
        bail!("--chunk-mib must be between 1 and 64 (got {chunk_mib})");
    }
    Ok(bytes)
}

fn parse_name_path(spec: &str) -> Result<(String, PathBuf)> {
    let Some((name, path)) = spec.split_once('=') else {
        bail!("expected `name=path` argument, got {spec:?}");
    };
    if name.is_empty() || path.is_empty() {
        bail!("invalid `name=path` argument {spec:?}");
    }
    Ok((name.to_owned(), PathBuf::from(path)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inkling2_ready_codes_cli_accepts_a_path_and_rejects_incompatible_flags() {
        let args = ["n40c", "compile-llm", "--ready-codes", "codes"];
        let cli = Cli::try_parse_from(args).unwrap();
        let Command::CompileLlm { ready_codes, .. } = cli.cmd else {
            panic!("expected compile-llm");
        };
        assert_eq!(ready_codes.as_deref(), Some(Path::new("codes")));
        for extra in [vec!["--synthetic-llama"], vec!["--bits-search-budget", "4"]] {
            let result = Cli::try_parse_from(args.into_iter().chain(extra));
            assert!(
                matches!(result, Err(e) if e.kind() == clap::error::ErrorKind::ArgumentConflict)
            );
        }
    }

    #[test]
    fn prefill_rows_cli_accepts_repeated_roles_and_rejects_invalid_values() {
        let parse = |args: &[&str]| {
            let cli = Cli::try_parse_from(
                ["n40c", "compile-llm", "--synthetic-llama"]
                    .into_iter()
                    .chain(args.iter().copied()),
            )
            .unwrap();
            let Command::CompileLlm {
                prefill_batch,
                prefill_rows,
                ..
            } = cli.cmd
            else {
                panic!("expected compile-llm");
            };
            parse_prefill_rows(prefill_batch, &prefill_rows)
        };
        assert_eq!(
            parse(&[
                "--prefill-batch",
                "64",
                "--prefill-rows",
                "qkv=32",
                "--prefill-rows",
                "gate_up_proj=16",
            ])
            .unwrap(),
            BTreeMap::from([("qkv_proj".into(), 32), ("gate_up_proj".into(), 16)])
        );
        let err = parse(&["--prefill-rows", "qkv=32"])
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("--prefill-rows requires --prefill-batch"),
            "{err}"
        );

        for (entry, expected) in [
            ("qkv_proj=64", "duplicate"),
            ("bogus=32", "unknown"),
            ("q,k=32", "one projection role"),
            ("o", "ROLE=ROWS"),
            ("o=1", "2..=1024"),
            ("o=1025", "2..=1024"),
        ] {
            let err = parse(&[
                "--prefill-batch",
                "64",
                "--prefill-rows",
                "qkv=32",
                "--prefill-rows",
                entry,
            ])
            .unwrap_err();
            let detail = format!("{err:#}");
            assert!(
                detail.contains("--prefill-rows") && detail.contains(expected),
                "{detail}"
            );
            assert!(!detail.contains("--mixed-w8-projs"), "{detail}");
        }
    }

    #[test]
    fn prefill_rows_cli_rejects_absent_role_before_calibration() {
        let cli = Cli::try_parse_from([
            "n40c",
            "compile-llm",
            "--synthetic-llama",
            "-o",
            "unused.n40pack",
            "--fuse-qkv-mlp",
            "--prefill-batch",
            "64",
            "--prefill-rows",
            "q=32",
            "--calib-tokens",
            "999999",
        ])
        .unwrap();
        let err = run_cli(cli, None).unwrap_err().to_string();
        assert!(
            err.contains("--prefill-rows") && err.contains("'q_proj'"),
            "{err}"
        );
    }

    #[test]
    fn o16_out_headroom_accepts_only_1_2_and_4() {
        for (arg, want) in [
            ("1", O16Headroom::X1),
            ("2", O16Headroom::X2),
            ("4", O16Headroom::X4),
        ] {
            assert_eq!(parse_o16_headroom(arg), Ok(want));
        }
        for bad in ["0", "-1", "nan", "inf", "0.5", "3", "8", "4.0", ""] {
            let err = parse_o16_headroom(bad).unwrap_err();
            assert!(err.contains("must be 1, 2 or 4"), "{bad}: {err}");
        }
        let parse = |h: &str| {
            Cli::try_parse_from([
                "n40c",
                "compile-llm",
                "--synthetic-llama",
                "-o",
                "x.n40pack",
                "--o16-out-headroom",
                h,
            ])
        };
        for ok in ["1", "2", "4"] {
            assert!(parse(ok).is_ok(), "clap must accept {ok}");
        }
        for bad in ["0", "-1", "nan", "inf", "0.5", "3", "8", "4.0"] {
            assert!(parse(bad).is_err(), "clap must refuse {bad}");
        }
    }

    #[test]
    fn compile_llm_and_eval_cli_accept_qwen4_recipe_options() {
        let cli = Cli::try_parse_from([
            "n40c",
            "compile-llm",
            "--model-dir",
            "/tmp/qwen4",
            "-o",
            "/tmp/qwen4.n40pack",
            "--bits",
            "6",
            "--lm-head-bits",
            "6",
            "--act-bits",
            "16",
            "--out-bits",
            "16",
            "--core-mode",
            "global8",
            "--fuse-qkv-mlp",
            "--n40-version",
            "8",
            "--hadamard",
            "--ple-out",
            "/tmp/qwen4.ple",
        ])
        .expect("compile-llm must accept Qwen4 recipe options including --bits 6 and --ple-out");
        match cli.cmd {
            Command::CompileLlm {
                bits,
                lm_head_bits,
                act_bits,
                out_bits,
                fuse_qkv_mlp,
                n40_version,
                hadamard,
                ple_out,
                ..
            } => {
                assert_eq!(bits, 6);
                assert_eq!(lm_head_bits, 6);
                assert_eq!(act_bits, 16);
                assert_eq!(out_bits, 16);
                assert!(fuse_qkv_mlp);
                assert_eq!(n40_version, 8);
                assert!(hadamard);
                assert_eq!(ple_out, Some(PathBuf::from("/tmp/qwen4.ple")));
            }
            _ => panic!("expected CompileLlm"),
        }

        let eval_cli = Cli::try_parse_from([
            "n40c",
            "eval-llm-kl",
            "--model-dir",
            "/tmp/qwen4",
            "--pack",
            "/tmp/qwen4.n40pack",
            "--tokens-file",
            "/tmp/tokens.txt",
            "--ple-file",
            "/tmp/qwen4.ple",
        ])
        .expect("eval-llm-kl must accept --ple-file");
        match eval_cli.cmd {
            Command::EvalLlmKl { ple_file, .. } => {
                assert_eq!(ple_file, Some(PathBuf::from("/tmp/qwen4.ple")));
            }
            _ => panic!("expected EvalLlmKl"),
        }
    }

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir()
                .join(format!("n40c-cli-test-{tag}-{}-{id}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }

        fn write(&self, name: &str, contents: &str) -> PathBuf {
            let path = self.0.join(name);
            std::fs::write(&path, contents).expect("write temp file");
            path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn ready_codes_env_refuses_unused_folders() {
        let tmp = TempDir::new("unused-ready-codes");
        let config = tmp.write("config.json", r#"{"model_type":"qwen3_8"}"#);
        let dir = tmp.0.join("codes");
        for (var, gpt_oss, qwen4) in [
            (READY_CODES_ENV, Some(dir.as_path()), None),
            (QWEN4_CODES_ENV, None, Some(dir.as_path())),
        ] {
            for target in [
                ReadyCodesTarget::Checkpoint(&config),
                ReadyCodesTarget::SyntheticLlama,
                ReadyCodesTarget::BitsSearch,
            ] {
                let err = validate_ready_codes_env(target, gpt_oss, qwen4)
                    .unwrap_err()
                    .to_string();
                assert!(err.contains(&dir.display().to_string()), "{err}");
                assert!(err.contains(&format!("Unset {var}")), "{err}");
            }
        }
    }

    #[test]
    fn ready_codes_env_refuses_wrong_variable_and_missing_folder() {
        let tmp = TempDir::new("wrong-ready-codes");
        let dir = tmp.0.join("codes");
        for (kind, wrong, right) in [
            ("qwen3_moe", READY_CODES_ENV, QWEN4_CODES_ENV),
            ("gpt_oss", QWEN4_CODES_ENV, READY_CODES_ENV),
            ("inkling2_loop", QWEN4_CODES_ENV, "--ready-codes"),
        ] {
            let config = tmp.write("config.json", &format!(r#"{{"model_type":"{kind}"}}"#));
            let err = validate_ready_codes_env(
                ReadyCodesTarget::Checkpoint(&config),
                (wrong == READY_CODES_ENV).then_some(dir.as_path()),
                (wrong == QWEN4_CODES_ENV).then_some(dir.as_path()),
            )
            .unwrap_err()
            .to_string();
            assert!(
                err.contains(&format!("Unset {wrong}")) && err.contains(right),
                "{err}"
            );
        }

        let config = tmp.write("config.json", r#"{"model_type":"gpt_oss"}"#);
        let err = validate_ready_codes_env(ReadyCodesTarget::Checkpoint(&config), Some(&dir), None)
            .unwrap_err()
            .to_string();
        assert!(err.contains(READY_CODES_ENV), "{err}");
        assert!(
            err.contains("does not exist") && err.contains(&dir.display().to_string()),
            "{err}"
        );
    }

    #[test]
    fn inkling_ready_codes_reject_hadamard_overrides() {
        let tmp = TempDir::new("inkling-ready");
        tmp.write("config.json", r#"{"model_type":"inkling2_loop"}"#);
        for flags in [&["--hadamard"][..], &["--hadamard-block", "0"]] {
            let matches = Cli::command()
                .try_get_matches_from(
                    [
                        "n40c",
                        "compile-llm",
                        "--model-dir",
                        tmp.0.to_str().unwrap(),
                        "--ready-codes",
                        "codes",
                        "-o",
                        "unused.n40pack",
                    ]
                    .into_iter()
                    .chain(flags.iter().copied()),
                )
                .unwrap();
            let cli = Cli::from_arg_matches(&matches).unwrap();
            let error = run_cli(cli, matches.subcommand_matches("compile-llm"))
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("--ready-codes") && error.contains(flags[0]),
                "{error}"
            );
        }
    }

    #[test]
    fn inkling_explicit_bits_replace_default_expert_rules() {
        let bits_map = r#"{"rules":[{"layers":"*","role":"moe_down_proj","bits":4}]}"#;
        for (bits, json, down, gate_up) in [
            (None, None, 6, 6),
            (Some(8), None, 8, 8),
            (Some(8), Some(bits_map), 4, 8),
        ] {
            let mut recipe = inkling_compile_recipe(bits, json.is_some()).unwrap();
            apply_layer_and_bits_map(&mut recipe, 24, None, json).unwrap();
            assert_eq!(recipe.effective_bits_for(Some(6), "moe_down_proj"), down);
            assert_eq!(
                recipe.effective_bits_for(Some(6), "moe_gate_up_proj"),
                gate_up
            );
        }
    }

    #[test]
    fn bits_search_rejects_unsupported_models_and_checks_gemma4_moe_first() {
        let cases = [
            (
                r#"{"model_type":"gemma4","text_config":{"model_type":"gemma4_text","enable_moe_block":true}}"#,
                "Gemma 4 MoE",
            ),
            (
                r#"{"model_type":"gemma4","text_config":{"model_type":"gemma4_text"}}"#,
                "Gemma 4",
            ),
            (r#"{"model_type":"glm4_moe_lite"}"#, "GLM-4 MoE Lite"),
            (r#"{"model_type":"gpt_oss"}"#, "gpt-oss"),
            (r#"{"model_type":"minicpm5_moe"}"#, "MiniCPM5"),
            (r#"{"model_type":"nemotron_h"}"#, "Nemotron-H"),
            (r#"{"model_type":"qwen3_moe"}"#, "Qwen3-MoE"),
            (r#"{"model_type":"qwen4_moe"}"#, "Qwen4"),
            (r#"{"model_type":"qwen3_5_moe"}"#, "Qwen4"),
        ];
        for (idx, (json, needle)) in cases.iter().enumerate() {
            let tmp = TempDir::new(&format!("bits-search-{idx}"));
            let cfg = tmp.write("config.json", json);
            let err = check_bits_search_supported(&cfg).unwrap_err().to_string();
            assert!(
                err.contains(needle) && err.contains("--bits-search-budget"),
                "{json}: {err}"
            );
            if *needle == "Gemma 4 MoE" {
                assert!(is_gemma4_moe_config_json(&cfg));
                assert!(!is_gemma4_config_json(&cfg));
            }
        }
        let tmp = TempDir::new("bits-search-llama");
        let llama = tmp.write("config.json", r#"{"model_type":"llama"}"#);
        assert!(check_bits_search_supported(&llama).is_ok());
    }

    #[test]
    fn reject_unsupported_model_opts_checks_every_flag() {
        let mut opts = CompileLlmOptions::default();
        assert!(reject_unsupported_model_opts("X", &opts, None, false, None).is_ok());

        let ple = Path::new("model.ple");
        let probes = Path::new("probes");
        assert!(
            reject_unsupported_model_opts("X", &opts, Some(ple), false, None)
                .unwrap_err()
                .to_string()
                .contains("--ple-out")
        );
        assert!(
            reject_unsupported_model_opts("X", &opts, None, true, None)
                .unwrap_err()
                .to_string()
                .contains("--imatrix")
        );
        assert!(
            reject_unsupported_model_opts("X", &opts, None, false, Some(probes))
                .unwrap_err()
                .to_string()
                .contains("--export-layer0-probes")
        );
        opts.prefill_batch = 32;
        let err = reject_unsupported_model_opts("X", &opts, None, false, None)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("X") && err.contains("--prefill-batch") && err.contains("0"),
            "{err}"
        );

        opts.prefill_rows.insert("q_proj".into(), 16);
        assert!(
            reject_unsupported_model_opts("X", &opts, None, false, None)
                .unwrap_err()
                .to_string()
                .contains("--prefill-rows")
        );
    }

    #[test]
    fn partial_ready_codes_measure_scales_without_gptq_inputs() {
        let mut ready = LlamaCalibData::default();
        ready.out_scales.insert("ready_proj".into(), vec![0.25]);
        let tokens = [1, 2, 3];
        let merged = calibrate_with_ready_codes(
            Some(ready.clone()),
            false,
            Some(&tokens),
            2,
            false,
            |chunks, collect_inputs| {
                assert_eq!(chunks, &[&tokens[..2], &tokens[2..]]);
                assert!(!collect_inputs);
                let mut measured = LlamaCalibData::default();
                measured.out_scales.insert("ready_proj".into(), vec![0.5]);
                measured
                    .out_scales
                    .insert("fallback_proj".into(), vec![0.75]);
                Ok(measured)
            },
        )
        .unwrap()
        .unwrap();
        assert_eq!(merged.out_scales["ready_proj"], vec![0.25]);
        assert_eq!(merged.out_scales["fallback_proj"], vec![0.75]);

        let complete = calibrate_with_ready_codes(
            Some(ready.clone()),
            true,
            Some(&tokens),
            2,
            false,
            |_, _| panic!("a complete ready-code folder with scales should skip calibration"),
        )
        .unwrap()
        .unwrap();
        assert_eq!(complete.out_scales, ready.out_scales);
    }

    #[test]
    fn require_a16_calib_enforces_tokens_ready_scales_or_flag() {
        assert!(require_a16_calib(false, false, false, false, false).is_ok());
        assert!(require_a16_calib(true, true, false, false, false).is_ok());
        assert!(require_a16_calib(true, false, true, false, true).is_ok());
        assert!(require_a16_calib(true, false, false, true, false).is_ok());

        let err = require_a16_calib(true, false, false, false, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("--allow-uncalibrated-a16"), "{err}");
        assert!(!err.contains("QWEN4_CODES"), "{err}");

        let err_codes = require_a16_calib(true, false, false, false, true)
            .unwrap_err()
            .to_string();
        assert!(err_codes.contains("QWEN4_CODES"), "{err_codes}");
    }

    #[test]
    fn load_gpt_oss_calib_requires_ready_codes_or_uncalibrated_flag() {
        let err = load_gpt_oss_calib(None, false).unwrap_err().to_string();
        assert!(
            err.contains(READY_CODES_ENV)
                && err.contains("out_scales.bin")
                && err.contains("--allow-uncalibrated-a16"),
            "{err}"
        );
        assert!(load_gpt_oss_calib(None, true).unwrap().is_none());

        let empty = TempDir::new("gpt-oss-codes-empty");
        let missing = load_gpt_oss_calib(Some(&empty.0), true)
            .unwrap_err()
            .to_string();
        assert!(missing.contains("out_scales.bin"), "{missing}");

        let valid = TempDir::new("gpt-oss-codes-valid");
        let key = b"lm_head";
        let mut raw = Vec::new();
        raw.extend_from_slice(b"Q4OS");
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&(key.len() as u32).to_le_bytes());
        raw.extend_from_slice(key);
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&0.25f32.to_le_bytes());
        std::fs::write(valid.0.join("out_scales.bin"), raw).expect("write out_scales.bin");
        let calib = load_gpt_oss_calib(Some(&valid.0), false)
            .unwrap()
            .expect("loaded out_scales.bin");
        assert_eq!(calib.out_scales.get("lm_head"), Some(&vec![0.25f32]));
    }

    fn write_stub_safetensors(dir: &Path) {
        let hdr = br#"{"dummy":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#;
        let mut raw = Vec::with_capacity(8 + hdr.len() + 2);
        raw.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        raw.extend_from_slice(hdr);
        raw.extend_from_slice(&[0u8; 2]);
        std::fs::write(dir.join("model.safetensors"), raw).expect("write stub safetensors");
    }

    #[test]
    fn compile_llm_and_eval_reject_model_specific_unsupported_options() {
        let run = |args: &[&str]| {
            let cli = Cli::try_parse_from(["n40c"].into_iter().chain(args.iter().copied()))
                .expect("parse cli");
            run_cli(cli, None).unwrap_err().to_string()
        };

        // The MoE families refuse row counts that the runtime doesn't read before the plan, and
        // Nemotron-H refuses all.
        let rows =
            "Pipeline error: the runtime reads only [64] rows for dense projections, not [32]";
        let moe_prefill_cases = [
            (
                "g4-moe-pb",
                r#"{"model_type":"gemma4","text_config":{"model_type":"gemma4_text","enable_moe_block":true}}"#,
                rows,
            ),
            ("glm4-pb", r#"{"model_type":"glm4_moe_lite"}"#, rows),
            ("gpt-oss-pb", r#"{"model_type":"gpt_oss"}"#, rows),
            (
                "nemotron-pb",
                r#"{"model_type":"nemotron_h"}"#,
                "Nemotron-H does not support --prefill-batch; use --prefill-batch 0",
            ),
            ("qwen3-moe-pb", r#"{"model_type":"qwen3_moe"}"#, rows),
        ];
        for (tag, cfg, message) in moe_prefill_cases {
            let tmp = TempDir::new(tag);
            tmp.write("config.json", cfg);
            let err = run(&[
                "compile-llm",
                "--model-dir",
                tmp.0.to_str().unwrap(),
                "-o",
                "unused.n40pack",
                "--prefill-batch",
                "32",
            ]);
            assert_eq!(err, message);
        }

        // Gemma 4 MoE must hit the MoE branch before dense Gemma 4.
        let g4_moe = TempDir::new("g4-moe");
        g4_moe.write(
            "config.json",
            r#"{"model_type":"gemma4","text_config":{"model_type":"gemma4_text","enable_moe_block":true}}"#,
        );
        let g4_dir = g4_moe.0.to_str().unwrap();
        let err = run(&[
            "compile-llm",
            "--model-dir",
            g4_dir,
            "-o",
            "unused.n40pack",
            "--export-layer0-probes",
            "probes",
        ]);
        assert!(
            err.contains("Gemma 4 MoE") && err.contains("--export-layer0-probes"),
            "{err}"
        );

        // gpt-oss rejects calibration tokens and --verify in compile-llm and rejects eval-llm-kl.
        let gpt_oss = TempDir::new("gpt-oss");
        gpt_oss.write("config.json", r#"{"model_type":"gpt_oss"}"#);
        let pack = gpt_oss.write("model.n40pack", "stub");
        let toks = gpt_oss.write("tokens.txt", "1 2 3 4");
        let go_dir = gpt_oss.0.to_str().unwrap();
        let err = run(&[
            "compile-llm",
            "--model-dir",
            go_dir,
            "-o",
            "unused.n40pack",
            "--calib-tokens",
            "1,2,3",
        ]);
        assert!(
            err.contains("gpt-oss") && err.contains("--calib-tokens"),
            "{err}"
        );
        let err = run(&[
            "compile-llm",
            "--model-dir",
            go_dir,
            "-o",
            "unused.n40pack",
            "--calib-tokens-file",
            toks.to_str().unwrap(),
        ]);
        assert!(
            err.contains("gpt-oss") && err.contains("--calib-tokens-file"),
            "{err}"
        );
        let err = run(&[
            "compile-llm",
            "--model-dir",
            go_dir,
            "-o",
            "unused.n40pack",
            "--verify",
        ]);
        assert!(err.contains("gpt-oss") && err.contains("--verify"), "{err}");
        let err = run(&[
            "eval-llm-kl",
            "--model-dir",
            go_dir,
            "--pack",
            pack.to_str().unwrap(),
            "--tokens-file",
            toks.to_str().unwrap(),
        ]);
        assert!(err.contains("gpt-oss"), "{err}");

        // Qwen3.5/3.6-MoE rejects --ple-out in compile-llm and --ple-file in eval-llm-kl.
        let q35 = TempDir::new("qwen35");
        q35.write("config.json", r#"{"model_type":"qwen3_5_moe"}"#);
        let q35_pack = q35.write("model.n40pack", "stub");
        let q35_toks = q35.write("tokens.txt", "1 2 3 4");
        let q35_dir = q35.0.to_str().unwrap();
        let err = run(&[
            "compile-llm",
            "--model-dir",
            q35_dir,
            "-o",
            "unused.n40pack",
            "--ple-out",
            "x.ple",
        ]);
        assert!(err.contains("--ple-out"), "{err}");
        let err = run(&[
            "eval-llm-kl",
            "--model-dir",
            q35_dir,
            "--pack",
            q35_pack.to_str().unwrap(),
            "--tokens-file",
            q35_toks.to_str().unwrap(),
            "--ple-file",
            "x.ple",
        ]);
        assert!(err.contains("--ple-file"), "{err}");
    }

    #[test]
    fn compile_llm_validates_moe_plans_before_calibration() {
        let run = |args: &[&str]| {
            let cli = Cli::try_parse_from(["n40c"].into_iter().chain(args.iter().copied()))
                .expect("parse cli");
            run_cli(cli, None).unwrap_err().to_string()
        };

        let cases = [
            (
                "g4-moe-plan",
                r#"{"model_type":"gemma4_text","enable_moe_block":true,"hidden_size":256,"intermediate_size":256,"num_hidden_layers":1,"layer_types":["full_attention"],"num_attention_heads":4,"num_key_value_heads":2,"num_global_key_value_heads":1,"head_dim":64,"global_head_dim":128,"vocab_size":256,"num_experts":4,"top_k_experts":2,"moe_intermediate_size":128}"#,
                true,
            ),
            (
                "glm4-plan",
                r#"{"model_type":"glm4_moe_lite","hidden_size":256,"intermediate_size":512,"moe_intermediate_size":256,"num_hidden_layers":2,"first_k_dense_replace":1,"n_routed_experts":4,"num_experts_per_tok":2,"num_attention_heads":4,"q_lora_rank":128,"kv_lora_rank":128,"qk_nope_head_dim":64,"qk_rope_head_dim":64,"v_head_dim":64,"vocab_size":256}"#,
                true,
            ),
            (
                "gpt-oss-plan",
                r#"{"model_type":"gpt_oss","hidden_act":"silu","attention_bias":true,"tie_word_embeddings":false,"hidden_size":256,"intermediate_size":256,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"num_local_experts":2,"num_experts_per_tok":1,"vocab_size":256,"max_position_embeddings":4096,"rope_theta":150000.0,"rms_norm_eps":1e-5}"#,
                false,
            ),
            (
                "nemotron-plan",
                r#"{"model_type":"nemotron_h","hidden_size":128,"num_hidden_layers":1,"vocab_size":256,"hybrid_override_pattern":"-"}"#,
                true,
            ),
            (
                "qwen3-moe-plan",
                r#"{"model_type":"qwen3_moe","hidden_size":256,"moe_intermediate_size":256,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"num_experts":4,"num_experts_per_tok":2,"vocab_size":256,"max_position_embeddings":4096,"rope_theta":1000000.0}"#,
                true,
            ),
        ];

        for (tag, cfg, supports_calib_tokens) in cases {
            let tmp = TempDir::new(tag);
            tmp.write("config.json", cfg);
            write_stub_safetensors(&tmp.0);
            let dir = tmp.0.to_str().unwrap();

            // Plan validation (--max-layers 0) must reject before A16 calibration checks.
            let err = run(&[
                "compile-llm",
                "--model-dir",
                dir,
                "-o",
                "unused.n40pack",
                "--act-bits",
                "16",
                "--out-bits",
                "16",
                "--max-layers",
                "0",
            ]);
            assert!(
                err.contains("--max-layers must be positive"),
                "{tag}: {err}"
            );

            if supports_calib_tokens {
                // Plan validation must also reject before calibration runs on out-of-range tokens.
                let err = run(&[
                    "compile-llm",
                    "--model-dir",
                    dir,
                    "-o",
                    "unused.n40pack",
                    "--max-layers",
                    "0",
                    "--calib-tokens",
                    "999999",
                ]);
                assert!(
                    err.contains("--max-layers must be positive"),
                    "{tag}: {err}"
                );
            }
        }
    }
}
