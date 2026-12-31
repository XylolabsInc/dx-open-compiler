// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! End-to-end compilation pipeline (`ONNX -> IR -> Calib -> Quant -> PCIe NPU card -> .n40`) and accuracy checker.

pub mod bits_search;
pub mod gemma4;
pub mod gemma4_mm;
pub mod gemma4_moe;
pub mod glm4_moe_lite;
pub mod gpt_oss;
pub mod inkling2_loop;
pub mod llm;
pub mod minicpm5_moe;
pub mod nemotron_h;
pub mod onnx_pack;
pub mod prompt_programs;
pub mod qwen3_moe;
pub mod qwen4_moe;
pub mod raon;
pub mod ready_codes;
pub mod sim;
pub mod yolo;

use std::collections::HashMap;
use std::path::Path;

use n40c_calib::{
    TensorF32, calibrate_multi, eval_graph_f32, generate_synthetic_calib, read_npy_f32,
};
use n40c_container::N40File;
use n40c_ir::{OptSummary, from_onnx, optimize};
use n40c_isa::ValidationReport;
use n40c_onnx::{OnnxModel, load_bytes, load_file};
use n40c_quant::{QuantConfig, WeightQuantMethod};
use n40c_sim::validate_container;
use n40c_target::{Npu40pciecard, CompileTargetOptions};
use thiserror::Error;

/// Run the CLI's projection work and its nested quantizers in the same bounded worker pool.
pub fn with_projection_pool<T: Send>(
    jobs: std::num::NonZeroUsize,
    compile: impl FnOnce() -> T + Send,
) -> Result<T> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(jobs.get())
        .build()
        .map_err(|err| EmitError::Other(format!("creating projection worker pool: {err}")))?;
    Ok(pool.install(compile))
}

pub use bits_search::{
    BitsChoice, BitsSearchOptions, BitsSearchReport, ExternalSensitivity, SearchProjection,
    SensitivityRow, apply_external_sensitivity, bits_map_json, search_llama_bits,
    solve_bits_budget, weight_bytes,
};
pub use gemma4::{
    Gemma4Config, Gemma4ForwardOutput, Gemma4SafetensorsDir, Gemma4WeightSource,
    SyntheticGemma4Model, calibrate_gemma4_fp32_chunks_rot, compile_gemma4_to_n40pack_calibrated,
    eval_gemma4_n40pack_chunks, export_gemma4_layer0_probes, forward_gemma4_fp32_with_hooks,
    is_gemma4_config_json,
};
pub use gemma4_mm::{
    CompileGemma4MmOptions, CompileGemma4MmSummary, Gemma4AudioConfig, Gemma4MmKind,
    Gemma4UnifiedMmConfig, Gemma4VisionConfig, compile_gemma4_audio_to_n40pack,
    compile_gemma4_mm_dir, compile_gemma4_unified_mm_to_n40pack, compile_gemma4_vision_to_n40pack,
    forward_gemma4_audio_fp32, forward_gemma4_unified_audio_fp32,
    forward_gemma4_unified_vision_fp32, forward_gemma4_vision_fp32,
};
pub use gemma4_moe::{
    Gemma4MoECompilePlan, Gemma4MoEConfig, Gemma4MoEExpertBitsMap, Gemma4MoESafetensorsDir,
    Gemma4MoEWeightSource, SyntheticGemma4MoEModel, calibrate_gemma4_moe_fp32_chunks_rot,
    compile_gemma4_moe_to_n40pack_calibrated, compile_gemma4_moe_to_n40pack_with_expert_bits,
    eval_gemma4_moe_n40pack_chunks, forward_gemma4_moe_fp32_with_hooks, is_gemma4_moe_config_json,
    validate_gemma4_moe_plan,
};
pub use glm4_moe_lite::{
    Glm4MoELiteCompilePlan, Glm4MoELiteConfig, Glm4MoELiteExpertBitsMap, Glm4MoELiteSafetensorsDir,
    Glm4MoELiteWeightSource, calibrate_glm4_moe_lite_fp32_chunks_rot,
    compile_glm4_moe_lite_to_n40pack_calibrated, compile_glm4_moe_lite_to_n40pack_with_expert_bits,
    eval_glm4_moe_lite_n40pack_chunks, is_glm4_moe_lite_config_json, load_glm4_ready_expert_bits,
    validate_glm4_moe_lite_plan,
};
pub use gpt_oss::{
    GptOssCompilePlan, GptOssConfig, GptOssSafetensorsDir, GptOssWeightSource, READY_CODES_ENV,
    compile_gpt_oss_to_n40pack, decode_mxfp4_block, is_gpt_oss_config_json, validate_gpt_oss_plan,
};
pub use inkling2_loop::{
    INKLING2_PROMOTED_GATE_UP_W6_LAYERS, Inkling2LoopCompilePlan, Inkling2LoopConfig,
    Inkling2LoopSafetensorsDir, Inkling2LoopWeightSource, Inkling2ProgramForm,
    calibrate_inkling2_loop_fp32_chunks_rot, compile_inkling2_loop_to_n40pack_calibrated,
    eval_inkling2_loop_n40pack_chunks, inkling2_mini_chosen_options, inkling2_mini_probe_forms,
    inkling2_mini_program_forms, is_inkling2_loop_config_json, validate_inkling2_loop_plan,
};
pub use llm::{
    BitsRule, CalibInputStats, CompileLlmOptions, CompileLlmSummary, ImatrixColumns,
    ImatrixOptions, LlamaCalibData, LlamaCalibResult, LlamaConfig, LlamaWeightSource,
    LlmEvalReport, LlmVerifyReport, O16Headroom, SafetensorsDir, SyntheticLlamaModel,
    bits_map_meta, calib_to_imatrix, calibrate_llama_smooth_fp32,
    calibrate_llama_smooth_fp32_chunks, calibrate_llama_smooth_fp32_chunks_rot,
    calibrate_llama_smooth_fp32_with_opts, compile_llama_to_n40pack,
    compile_llama_to_n40pack_calibrated, eval_llm_n40pack_chunks, export_layer0_silicon_probes,
    forward_llama_fp32_with_calib, fwht_blocks_inplace, hadamard_block_for_dim, imatrix_group_key,
    imatrix_inputs, parse_a16_proj_spec, parse_bits_map, parse_layer_spec, parse_proj_spec,
    resolve_imatrix_columns, verify_llama_n40pack,
};
pub use nemotron_h::{
    NemotronHBlockKind, NemotronHCompilePlan, NemotronHConfig, NemotronHExpertBitsMap,
    NemotronHSafetensorsDir, NemotronHWeightSource, calibrate_nemotron_h_fp32_chunks_rot,
    compile_nemotron_h_to_n40pack_calibrated, compile_nemotron_h_to_n40pack_with_expert_bits,
    eval_nemotron_h_n40pack_chunks, is_nemotron_h_config_json, validate_nemotron_h_plan,
};
pub use onnx_pack::{
    CompileOnnxPackOptions, CompileOnnxPackSummary, ONNX_PACK_PLAN_ENTRY, ONNX_PACK_PLAN_VERSION,
    OnnxPackOp, OnnxPackOpKind, OnnxPackPlan, compile_onnx_file_to_n40pack,
    compile_onnx_to_n40pack, eval_onnx_pack_bytes,
};
pub use qwen3_moe::{
    Qwen3MoECompilePlan, Qwen3MoEConfig, Qwen3MoEExpertBitsMap, Qwen3MoESafetensorsDir,
    Qwen3MoEWeightSource, SyntheticQwen3MoEModel, calibrate_qwen3_moe_fp32_chunks_rot,
    compile_qwen3_moe_to_n40pack_calibrated, compile_qwen3_moe_to_n40pack_with_expert_bits,
    eval_qwen3_moe_n40pack_chunks, is_qwen3_moe_config_json, validate_qwen3_moe_plan,
};
pub use raon::{
    Raon1NanoConfig, Raon1NanoSafetensorsDir, Raon1NanoWeightSource, SyntheticRaon1NanoModel,
    calibrate_raon_fp32_chunks_rot, compile_raon_to_n40pack_calibrated, eval_raon_n40pack_chunks,
    forward_raon_fp32_chunks, is_raon1_nano_config_json,
};
pub use sim::{
    load_sim_plan, runtime_order, simulate_n40, simulate_outputs, simulate_outputs_multi,
};

#[derive(Debug, Error)]
pub enum EmitError {
    #[error("ONNX error: {0}")]
    Onnx(#[from] n40c_onnx::OnnxError),
    #[error("IR error: {0}")]
    Ir(#[from] n40c_ir::IrError),
    #[error("Target lowering error: {0}")]
    Target(#[from] n40c_target::TargetError),
    #[error("NPY calibration error: {0}")]
    Npy(#[from] n40c_calib::NpyError),
    #[error("Pipeline error: {0}")]
    Other(String),
}

pub type Result<T> = std::result::Result<T, EmitError>;

#[derive(Debug)]
pub struct CompileResult {
    pub n40: N40File,
    pub opt_summary: OptSummary,
    pub validation: ValidationReport,
    pub input_shape: Vec<usize>,
    pub input_shapes: Vec<Vec<usize>>,
    pub output_shape: Vec<usize>,
    pub output_shapes: Vec<Vec<usize>>,
}

pub fn load_calibration_samples_multi(
    calib_paths: &[&Path],
    input_shapes: &[Vec<usize>],
    num_synthetic: usize,
) -> Result<Vec<Vec<TensorF32>>> {
    if input_shapes.is_empty() {
        return Err(EmitError::Other("model has no inputs".into()));
    }
    if !calib_paths.is_empty() {
        if calib_paths.len() != input_shapes.len() {
            return Err(EmitError::Other(format!(
                "expected {} calibration .npy file(s) matching model inputs, got {}",
                input_shapes.len(),
                calib_paths.len()
            )));
        }
        let mut per_input: Vec<Vec<TensorF32>> = Vec::with_capacity(input_shapes.len());
        for (&p, sh) in calib_paths.iter().zip(input_shapes.iter()) {
            per_input.push(load_calibration_samples(Some(p), sh, num_synthetic)?);
        }
        let n = per_input[0].len();
        if per_input.iter().any(|v| v.len() != n) {
            return Err(EmitError::Other(
                "all multi-input calibration .npy files must contain the same sample count".into(),
            ));
        }
        let mut samples = Vec::with_capacity(n);
        for s_idx in 0..n {
            samples.push(per_input.iter().map(|v| v[s_idx].clone()).collect());
        }
        return Ok(samples);
    }
    if num_synthetic == 0 {
        return Err(EmitError::Other("empty calibration set".into()));
    }
    let per_input: Vec<Vec<TensorF32>> = input_shapes
        .iter()
        .enumerate()
        .map(|(i, sh)| generate_synthetic_calib(sh, num_synthetic, 42 + i as u64 * 17))
        .collect();
    let mut samples = Vec::with_capacity(num_synthetic);
    for s_idx in 0..num_synthetic {
        samples.push(per_input.iter().map(|v| v[s_idx].clone()).collect());
    }
    Ok(samples)
}

pub fn load_calibration_samples(
    calib_path: Option<&Path>,
    input_shape: &[usize],
    num_synthetic: usize,
) -> Result<Vec<TensorF32>> {
    if let Some(p) = calib_path {
        let arr = read_npy_f32(p)?;
        let per_sample: usize = input_shape.iter().product();
        if arr.shape != input_shape
            && !(arr.shape.len() == input_shape.len() + 1 && arr.shape[1..] == *input_shape)
            && !(input_shape.first() == Some(&1)
                && arr.shape.len() == input_shape.len()
                && arr.shape[1..] == input_shape[1..])
        {
            return Err(EmitError::Other(format!(
                "expected calibration samples of shape {input_shape:?}, got {:?}",
                arr.shape
            )));
        }
        return Ok(arr
            .data
            .chunks_exact(per_sample)
            .map(|chunk| TensorF32 {
                shape: input_shape.to_vec(),
                data: chunk.to_vec(),
            })
            .collect());
    }
    if num_synthetic == 0 {
        return Err(EmitError::Other("empty calibration set".into()));
    }
    Ok(generate_synthetic_calib(input_shape, num_synthetic, 42))
}

/// Compile an in-memory ONNX model to an PCIe NPU card `.n40` container (single-input convenience API).
pub fn compile_onnx_model(
    model: &OnnxModel,
    calib_samples: Option<&[TensorF32]>,
    qcfg: &QuantConfig,
    opts: &CompileTargetOptions,
) -> Result<CompileResult> {
    let multi: Option<Vec<Vec<TensorF32>>> =
        calib_samples.map(|s| s.iter().map(|t| vec![t.clone()]).collect());
    compile_graph(from_onnx(model)?, multi.as_deref(), qcfg, opts)
}

/// Compile an in-memory single- or multi-input ONNX model to an PCIe NPU card `.n40` container.
pub fn compile_onnx_model_multi(
    model: &OnnxModel,
    calib_samples: Option<&[Vec<TensorF32>]>,
    qcfg: &QuantConfig,
    opts: &CompileTargetOptions,
) -> Result<CompileResult> {
    compile_graph(from_onnx(model)?, calib_samples, qcfg, opts)
}

fn compile_graph(
    mut graph: n40c_ir::Graph,
    calib_samples: Option<&[Vec<TensorF32>]>,
    qcfg: &QuantConfig,
    opts: &CompileTargetOptions,
) -> Result<CompileResult> {
    let opts = opts.checked()?;
    let opt_summary = optimize(&mut graph)?;

    let input_shapes: Vec<Vec<usize>> = graph
        .inputs
        .iter()
        .map(|&v| graph.value(v).ty.shape.clone())
        .collect();
    let output_shapes: Vec<Vec<usize>> = graph
        .outputs
        .iter()
        .map(|&v| graph.value(v).ty.shape.clone())
        .collect();
    let inp_shape = input_shapes[0].clone();
    let out_shape = output_shapes[0].clone();

    let owned_samples;
    let samples = match calib_samples {
        Some(s) => s,
        None => {
            owned_samples = load_calibration_samples_multi(&[], &input_shapes, 4)?;
            &owned_samples
        }
    };

    let need_hessians = matches!(qcfg.weight_method, WeightQuantMethod::Gptq { .. });
    let stats = calibrate_multi(&graph, samples, qcfg.act_method, need_hessians)
        .map_err(EmitError::Other)?;

    let n40 = Npu40pciecard::compile_reference(&graph, &stats, qcfg, &opts)?;
    let validation = validate_container(&n40);

    Ok(CompileResult {
        n40,
        opt_summary,
        validation,
        input_shape: inp_shape,
        input_shapes,
        output_shape: out_shape,
        output_shapes,
    })
}

pub fn compile_onnx_file(
    onnx_path: &Path,
    calib_path: Option<&Path>,
    num_synthetic_calib: usize,
    qcfg: &QuantConfig,
    opts: &CompileTargetOptions,
) -> Result<CompileResult> {
    compile_file_with_outputs(
        onnx_path,
        calib_path,
        num_synthetic_calib,
        qcfg,
        opts,
        false,
    )
}

pub fn compile_file_with_outputs(
    onnx_path: &Path,
    calib_path: Option<&Path>,
    num_synthetic_calib: usize,
    qcfg: &QuantConfig,
    opts: &CompileTargetOptions,
    yolo_heads: bool,
) -> Result<CompileResult> {
    let paths: Vec<&Path> = calib_path.into_iter().collect();
    compile_file_multi(
        onnx_path,
        &paths,
        num_synthetic_calib,
        qcfg,
        opts,
        yolo_heads,
    )
}

pub fn compile_file_multi(
    onnx_path: &Path,
    calib_paths: &[&Path],
    num_synthetic_calib: usize,
    qcfg: &QuantConfig,
    opts: &CompileTargetOptions,
    yolo_heads: bool,
) -> Result<CompileResult> {
    let opts = opts.checked()?;
    let mut model = load_file(onnx_path)?;
    if yolo_heads {
        n40c_onnx::select_yolo_heads(&mut model).map_err(EmitError::Other)?;
    }
    let g = from_onnx(&model)?;
    let input_shapes: Vec<Vec<usize>> = g
        .inputs
        .iter()
        .map(|&v| g.value(v).ty.shape.clone())
        .collect();
    drop(model);
    let samples = load_calibration_samples_multi(calib_paths, &input_shapes, num_synthetic_calib)?;
    compile_graph(g, Some(&samples), qcfg, &opts)
}

pub fn compile_onnx_bytes(
    bytes: &[u8],
    qcfg: &QuantConfig,
    opts: &CompileTargetOptions,
) -> Result<CompileResult> {
    let model = load_bytes(bytes)?;
    compile_onnx_model(&model, None, qcfg, opts)
}

#[derive(Debug, Clone)]
pub struct AccuracyReport {
    pub samples: usize,
    pub mean_cosine: f64,
    pub min_cosine: f64,
    pub rmse: f64,
    pub max_abs_diff: f32,
    pub top1_matches: usize,
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0. {
        f64::from(na == nb)
    } else {
        dot / denom
    }
}

fn argmax(v: &[f32]) -> usize {
    (1..v.len()).fold(0, |a, b| if v[b] > v[a] { b } else { a })
}

/// Compare FP32 ONNX reference output against `n40c sim` INT8/INT4 execution on the compiled `.n40`.
pub fn check_accuracy(
    model: &OnnxModel,
    n40: &N40File,
    samples: &[TensorF32],
) -> Result<AccuracyReport> {
    let multi: Vec<Vec<TensorF32>> = samples.iter().map(|s| vec![s.clone()]).collect();
    check_accuracy_multi(model, n40, &multi)
}

/// Compare FP32 ONNX reference output against `n40c sim` for single- or multi-input ONNX models.
pub fn check_accuracy_multi(
    model: &OnnxModel,
    n40: &N40File,
    samples: &[Vec<TensorF32>],
) -> Result<AccuracyReport> {
    let graph = from_onnx(model)?;
    if samples.is_empty() {
        return Err(EmitError::Other("empty evaluation set".into()));
    }

    let mut sum_cos = 0.0f64;
    let mut min_cos = 1.0f64;
    let mut sum_sq = 0.0f64;
    let mut total_elems = 0usize;
    let mut max_abs = 0.0f32;
    let mut top1_matches = 0usize;

    for sample_inputs in samples {
        if sample_inputs.len() != graph.inputs.len() {
            return Err(EmitError::Other(format!(
                "expected {} evaluation input(s), got {}",
                graph.inputs.len(),
                sample_inputs.len()
            )));
        }
        let mut feed = HashMap::with_capacity(graph.inputs.len());
        for (&inp_vid, s) in graph.inputs.iter().zip(sample_inputs.iter()) {
            if s.shape != graph.value(inp_vid).ty.shape
                || s.data.len() != graph.value(inp_vid).ty.numel()
                || s.data.iter().any(|x| !x.is_finite())
            {
                return Err(EmitError::Other("invalid evaluation input".into()));
            }
            feed.insert(inp_vid, s.clone());
        }
        let env = eval_graph_f32(&graph, &feed).map_err(EmitError::Other)?;
        let outputs = simulate_outputs_multi(n40, sample_inputs).map_err(EmitError::Other)?;
        if graph.outputs.len() != outputs.len() {
            return Err(EmitError::Other("output count mismatch".into()));
        }
        let mut reference = Vec::new();
        let mut simulated = Vec::new();
        for (&id, q) in graph.outputs.iter().zip(outputs) {
            if q.shape != env[&id].shape {
                return Err(EmitError::Other(format!(
                    "shape mismatch for {}",
                    graph.value(id).name
                )));
            }
            reference.extend_from_slice(&env[&id].data);
            simulated.extend(q.to_f32().data);
        }
        if reference.len() != simulated.len() {
            return Err(EmitError::Other(format!(
                "output size mismatch: fp32={} vs sim={}",
                reference.len(),
                simulated.len()
            )));
        }
        if reference.iter().chain(&simulated).any(|v| !v.is_finite()) {
            return Err(EmitError::Other("non-finite evaluation output".into()));
        }
        let cos = cosine_similarity(&reference, &simulated);
        sum_cos += cos;
        min_cos = min_cos.min(cos);
        for (&a, &b) in reference.iter().zip(&simulated) {
            let d = (a - b).abs();
            max_abs = max_abs.max(d);
            sum_sq += f64::from(d) * f64::from(d);
        }
        total_elems += reference.len();
        if argmax(&reference) == argmax(&simulated) {
            top1_matches += 1;
        }
    }

    let n = samples.len().max(1);
    Ok(AccuracyReport {
        samples: samples.len(),
        mean_cosine: sum_cos / n as f64,
        min_cosine: min_cos,
        rmse: (sum_sq / total_elems.max(1) as f64).sqrt(),
        max_abs_diff: max_abs,
        top1_matches,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use n40c_onnx::generate_synthetic_onnx;
    use n40c_quant::ActQuantMethod;
    use n40c_quant::PortableMath;
    use n40c_target::CoreMode;

    #[test]
    fn end_to_end_compile_validate_roundtrip_sim_accuracy() {
        for kind in ["linear", "conv", "conv-bn-relu", "mlp", "transformer"] {
            let onnx_bytes = generate_synthetic_onnx(kind).expect("testgen");
            let model = load_bytes(&onnx_bytes).expect("parse onnx");
            let qcfg = QuantConfig {
                weight_method: if kind == "linear" {
                    WeightQuantMethod::Gptq {
                        damp_percent: 0.01,
                        actorder: true,
                        block_size: 32,
                    }
                } else {
                    WeightQuantMethod::MseClip
                },
                bits: 8,
                act_method: ActQuantMethod::Percentile(99.99),
                bias_correction: true,
            };
            let opts = CompileTargetOptions {
                core_mode: CoreMode::Single,
                n40_version: 7,
                ..Default::default()
            };
            let res = compile_onnx_model(&model, None, &qcfg, &opts).expect("compile");
            assert!(
                res.validation.is_ok(),
                "{kind} validation errors: {:?}",
                res.validation.errors().collect::<Vec<_>>()
            );

            // Round-trip binary container
            let raw = res.n40.to_bytes();
            let parsed = N40File::parse(&raw).expect("parse emitted n40");
            assert_eq!(parsed.to_bytes(), raw);

            // Accuracy check vs FP32 reference
            let samples = generate_synthetic_calib(&res.input_shape, 2, 777);
            let acc = check_accuracy(&model, &parsed, &samples).expect("check");
            assert!(
                acc.mean_cosine >= 0.995,
                "{kind} cosine too low: {:.6}",
                acc.mean_cosine
            );
        }
    }

    #[test]
    fn n40_v8_emission_and_validation() {
        let onnx_bytes = generate_synthetic_onnx("linear").expect("gen");
        let opts = CompileTargetOptions {
            core_mode: CoreMode::Global8,
            n40_version: 8,
            ..Default::default()
        };
        let res = compile_onnx_bytes(&onnx_bytes, &QuantConfig::default(), &opts).expect("v8");
        assert_eq!(res.n40.header.format_version, 8);
        assert!(res.validation.is_ok());
        let raw = res.n40.to_bytes();
        let parsed = N40File::parse(&raw).expect("parse v8");
        assert_eq!(parsed.to_bytes(), raw);
    }

    #[test]
    fn vision_golden_bytes_survive_all_modes_and_both_containers() {
        use n40c_container::{BlobKind, TailSection};
        for (kind, golden) in [
            ("residual", [18, 70, 73]),
            ("inverted", [-12, -42, 54]),
            ("se", [49, -104, -7]),
        ] {
            let bytes = generate_synthetic_onnx(kind).unwrap();
            for version in [7, 8] {
                let opts = CompileTargetOptions {
                    core_mode: CoreMode::All,
                    n40_version: version,
                    ..Default::default()
                };
                let res = compile_onnx_bytes(&bytes, &QuantConfig::default(), &opts).unwrap();
                assert!(res.validation.is_ok());
                let input = &generate_synthetic_calib(&res.input_shape, 1, 101)[0];
                let before = simulate_outputs(&res.n40, input).unwrap();
                assert_eq!(before[0].q, golden, "{kind}");
                let raw = res.n40.to_bytes();
                let mut parsed = N40File::parse(&raw).unwrap();
                assert_eq!(parsed.to_bytes(), raw);
                assert_eq!(simulate_outputs(&parsed, input).unwrap()[0].q, golden);
                let b = &parsed.bundles[0];
                for blob in &b.blobs {
                    if matches!(
                        blob.kind,
                        BlobKind::Weights | BlobKind::Params | BlobKind::Lut
                    ) {
                        assert_eq!(
                            blob.locs
                                .iter()
                                .map(|l| l.mode_mask & 15)
                                .collect::<Vec<_>>(),
                            [0, 1, 3, 4]
                        );
                    }
                }
                let plan = load_sim_plan(&parsed).unwrap();
                let add = plan
                    .ops
                    .iter()
                    .find(|op| matches!(op.kind, n40c_target::SimOpKind::Add))
                    .unwrap();
                let (a, b_addr) = (plan.addresses[add.inputs[0]], plan.addresses[add.inputs[1]]);
                assert_ne!(a, b_addr);
                assert!(![a, b_addr].contains(&plan.addresses[add.output]));
                // For the host simulator only: no programs, no loaders, no relocations.
                assert_eq!(raw[..4], n40c_container::N40_SIM_MAGIC);
                assert!(
                    !b.blobs
                        .iter()
                        .any(|x| matches!(x.kind, BlobKind::Instructions | BlobKind::Bootstrap))
                );
                match &b.tail {
                    TailSection::V7Rlc(groups) => assert!(groups.is_empty()),
                    TailSection::V8InbIvg { inb, ivg } => {
                        assert!(inb.is_empty() && ivg.is_empty());
                    }
                }
                if kind == "inverted" {
                    let idx = plan.lut_blob_idx.unwrap();
                    let orig = parsed.bundles[0].blobs[idx].data.clone();
                    assert_eq!(orig.len(), 1088 + 256);
                    parsed.bundles[0].blobs[idx].data[496] ^= 1;
                    assert!(simulate_outputs(&parsed, input).is_err());
                    parsed.bundles[0].blobs[idx].data = orig.clone();
                    parsed.bundles[0].blobs[idx].data[512..1088].fill(0);
                    assert_ne!(simulate_outputs(&parsed, input).unwrap()[0].q, golden);
                    parsed.bundles[0].blobs[idx].data = orig;
                    parsed.bundles[0].blobs[idx].data[1088..].fill(0);
                    assert_ne!(simulate_outputs(&parsed, input).unwrap()[0].q, golden);
                    parsed.bundles[0].blobs[idx].data.clear();
                    assert!(simulate_outputs(&parsed, input).is_err());
                }
            }
        }
    }

    #[test]
    fn file_calibration_reaches_the_container_and_rejects_nhwc() {
        let path = std::env::temp_dir().join(format!("n40c-calib-{}.npy", std::process::id()));
        let model = load_bytes(&generate_synthetic_onnx("inverted").unwrap()).unwrap();
        let input = [1, 2, 4, 4];
        let mut v = vec![0.125; 64];
        v[63] = -12.7;
        n40c_calib::write_npy_f32(&path, &[2, 4, 4, 2], &v).unwrap();
        assert!(load_calibration_samples(Some(&path), &input, 1).is_err());
        n40c_calib::write_npy_f32(&path, &[2, 2, 4, 4], &v).unwrap();
        let samples = load_calibration_samples(Some(&path), &input, 1).unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(samples.len(), 2);
        let cfg = QuantConfig {
            act_method: ActQuantMethod::MinMax,
            ..Default::default()
        };
        let opts = CompileTargetOptions::default();
        assert!(compile_onnx_model(&model, Some(&[]), &cfg, &opts).is_err());
        let result = compile_onnx_model(&model, Some(&samples), &cfg, &opts).unwrap();
        let parsed = N40File::parse(&result.n40.to_bytes()).unwrap();
        assert_eq!(parsed.bundles[0].inputs[0].scales, [12.7 / 127.]);
        assert_eq!(
            simulate_outputs(&parsed, &samples[1]).unwrap()[0].q.len(),
            3
        );
    }

    #[test]
    fn zero_predictions_do_not_pass_cosine_check() {
        assert_eq!(cosine_similarity(&[1., 0.], &[0., 0.]), 0.);
        assert_eq!(cosine_similarity(&[0., 0.], &[0., 0.]), 1.);
        assert_eq!(argmax(&[1., 1., 0.]), 0);
    }

    #[test]
    fn runtime_input_is_channel_last() {
        assert_eq!(
            runtime_order(&[1, 2, 1, 3], &[1, 2, 3, 4, 5, 6]),
            [1, 4, 2, 5, 3, 6]
        );
    }

    #[test]
    fn detection_heads_gather_and_decode() {
        let mut model = load_bytes(&generate_synthetic_onnx("pyramid").unwrap()).unwrap();
        let raw_graph = from_onnx(&model).expect("general N-D Concat/Split lowers pyramid");
        assert_eq!(raw_graph.outputs.len(), 2);
        n40c_onnx::select_yolo_heads(&mut model).unwrap();
        let result = compile_onnx_model(
            &model,
            None,
            &QuantConfig {
                bias_correction: false,
                ..Default::default()
            },
            &CompileTargetOptions::default(),
        )
        .unwrap();
        assert!(result.validation.is_ok());
        let n40 = N40File::parse(&result.n40.to_bytes()).unwrap();
        let b = &n40.bundles[0];
        assert_eq!(b.outputs.len(), 6);
        assert_eq!(b.outputs[0].scales.len(), 64);
        assert_eq!(b.outputs[1].scales.len(), 80);
        assert_eq!(b.outputs[1].logical_shape, [4, 4, 80]);
        assert_eq!(b.outputs[1].padded_shape, [4, 8, 64]);
        let gather = b.outputs[1].copy_map.as_ref().unwrap();
        assert_eq!(gather.src_offsets[1], 128);
        assert_eq!(gather.dst_offsets[1], 80);
        assert_eq!(gather.lengths[1], 80);
        let z = TensorF32 {
            shape: result.input_shape,
            data: vec![0.; 2048],
        };
        let mut sample = z.clone();
        sample.data.fill(1.);
        let nonzero = simulate_outputs(&n40, &sample).unwrap();
        let fp = nonzero[1].to_f32();
        for ch in 0..80 {
            assert_eq!(
                fp.data[ch * 16],
                f32::from(nonzero[1].q[ch * 16]) * b.outputs[1].scales[ch]
            );
        }
        let outputs = simulate_outputs(&n40, &z).unwrap();
        let raw: Vec<_> = outputs
            .iter()
            .flat_map(|t| runtime_order(&t.shape, &t.q))
            .map(|v| v as u8)
            .collect();
        assert_eq!(raw.len(), 21 * 144);
        assert!(raw.iter().all(|&v| v == 0));
        let y = yolo::decode_yolo(&n40, &raw).unwrap();
        assert_eq!(y.shape, [1, 84, 21]);
        // Uniform 16-bin logits give distances of 7.5 cells on all sides.
        assert_eq!(&y.data[..4], &[4., 12., 20., 28.]);
        assert_eq!(y.data[2 * 21], 120.);
        assert_eq!(y.data[2 * 21 + 20], 480.);
        assert!(y.data[4 * 21..].iter().all(|&v| v == 0.5));
        assert!(yolo::decode_yolo(&n40, &raw[144..]).is_err());
    }

    #[test]
    fn probe_suite_validates_roundtrips_and_matches_host_sim() {
        let probes = n40c_target::generate_silicon_probe_suite();
        assert_eq!(probes.len(), 13);
        for p in &probes {
            let rep = validate_container(&p.n40);
            assert!(
                rep.is_ok(),
                "probe {} validation errors: {:?}",
                p.name,
                rep.errors().collect::<Vec<_>>()
            );
            let raw = p.n40.to_bytes();
            let parsed = N40File::parse(&raw).expect("parse probe n40");
            assert_eq!(
                parsed.to_bytes(),
                raw,
                "probe {} roundtrip mismatch",
                p.name
            );

            if p.check_output {
                let inp = TensorF32 {
                    shape: p.input_shape.clone(),
                    data: p.input_i8.iter().map(|&v| f32::from(v)).collect(),
                };
                let sim_out = simulate_n40(&parsed, &inp).expect("simulate probe");
                let got_i8: Vec<i8> = sim_out
                    .data
                    .iter()
                    .map(|&v| v.round().clamp(-128.0, 127.0) as i8)
                    .collect();
                assert_eq!(
                    got_i8, p.expected_i8,
                    "probe {} host sim output != exact CPU fixed-point reference",
                    p.name
                );
            }
        }
    }

    #[test]
    fn compile_llm_synthetic_2layer_llama_w8_and_w4_matches_fp32_reference() {
        n40c_sim::vm::rule5::allow_unproven_replays_in_tests();
        let model = SyntheticLlamaModel::generate(LlamaConfig::synthetic_tiny(), 20261215);
        let calib_tokens = [3usize, 17, 42, 101];
        let (_, calib_scales) =
            forward_llama_fp32_with_calib(&model, &calib_tokens, None).expect("calib fp32");

        for &(bits, min_cos) in &[(8u8, 0.995f64), (4u8, 0.96f64)] {
            let opts = CompileLlmOptions {
                bits,
                lm_head_bits: bits,
                core_mode: CoreMode::Global4,
                ..Default::default()
            };
            let (pack_bytes, summary) =
                compile_llama_to_n40pack(&model, &opts, Some(&calib_scales)).expect("compile llm");
            assert_eq!(summary.layers_compiled, 2);
            assert_eq!(summary.subgraphs_emitted, 15);
            assert_eq!(summary.host_tensors_emitted, 6);

            let ver = verify_llama_n40pack(&model, &pack_bytes, &calib_tokens).expect("verify");
            assert!(
                ver.mean_logit_cosine >= min_cos,
                "W{bits}A8 synthetic Llama mean logit cosine {:.6} < {min_cos}",
                ver.mean_logit_cosine
            );
            assert!(
                ver.top1_matches >= 3,
                "W{bits}A8 synthetic Llama top1_matches {}/{} too low",
                ver.top1_matches,
                ver.tokens_checked
            );
        }
    }

    #[test]
    fn compile_gemm_ax31_light_shapes_compact_imem_and_valid() {
        for &(name, n, k) in &[
            ("ax31_q_proj", 4096usize, 4096usize),
            ("ax31_gate_proj", 10880usize, 4096usize),
            ("ax31_down_proj", 4096usize, 10880usize),
        ] {
            let w_q = vec![1i8; n * k];
            let w_scales = vec![0.01f32; n];
            let spec = n40c_target::Npu40GemmSpec {
                name,
                m: 1,
                k,
                n,
                bits: 4,
                w_q: &w_q,
                w_scales: &w_scales,
                bias: None,
                in_scale: 0.05,
                out_scale: 0.05,
                out_scales: None,
                n40_version: 7,
                core_mode: CoreMode::Single,
                knobs: n40c_target::Npu40GemmIsaKnobs::default(),
            };
            let n40 = n40c_target::compile_npu40_gemm(&spec).expect("compile ax31 proj");
            let rep = validate_container(&n40);
            assert!(
                rep.is_ok(),
                "{name} validation errors: {:?}",
                rep.errors().collect::<Vec<_>>()
            );
            let isa_blob = n40.bundles[0]
                .blobs
                .iter()
                .find(|b| b.kind == n40c_container::BlobKind::Instructions)
                .expect("isa blob");
            assert!(
                isa_blob.data.len() <= 16384,
                "{name} IMEM too large: {} bytes",
                isa_blob.data.len()
            );
        }
    }

    #[test]
    fn safetensors_sharded_bf16_dir_compiles_and_verifies() {
        // Keep the two-shard projection at K=256.
        let cfg = LlamaConfig {
            intermediate_size: 256,
            ..LlamaConfig::synthetic_tiny()
        };
        let model = SyntheticLlamaModel::generate(cfg, 424242);
        let dir =
            std::env::temp_dir().join(format!("n40c_sharded_bf16_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        let cfg = &model.config;
        let cfg_json = format!(
            "{{\"model_type\":\"llama\",\"architectures\":[\"LlamaForCausalLM\"],\
             \"hidden_size\":{},\"intermediate_size\":{},\"num_hidden_layers\":{},\
             \"num_attention_heads\":{},\"num_key_value_heads\":{},\"head_dim\":{},\
             \"vocab_size\":{},\"rope_theta\":{},\"rms_norm_eps\":{},\
             \"tie_word_embeddings\":false}}",
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.num_hidden_layers,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.vocab_size,
            cfg.rope_theta,
            cfg.rms_norm_eps
        );
        std::fs::write(dir.join("config.json"), cfg_json).expect("write config.json");

        let all_names: Vec<String> = model.tensors.keys().cloned().collect();
        let mid = all_names.len() / 2;
        let shard_files = [
            ("model-00001-of-00002.safetensors", &all_names[..mid]),
            ("model-00002-of-00002.safetensors", &all_names[mid..]),
        ];
        let mut weight_map = serde_json::Map::new();
        for (fname, names) in shard_files {
            let mut header = serde_json::Map::new();
            let mut payload = Vec::<u8>::new();
            for name in names {
                let (shape, data) = &model.tensors[name];
                let start = payload.len();
                for &v in data {
                    let bits = v.to_bits();
                    let bf16 = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16;
                    payload.extend_from_slice(&bf16.to_le_bytes());
                }
                let end = payload.len();
                header.insert(
                    name.clone(),
                    serde_json::json!({
                        "dtype": "BF16",
                        "shape": shape,
                        "data_offsets": [start, end]
                    }),
                );
                weight_map.insert(name.clone(), serde_json::Value::String(fname.to_string()));
            }
            let hdr_bytes = serde_json::to_vec(&header).expect("hdr json");
            let mut shard_bytes = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
            shard_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
            shard_bytes.extend_from_slice(&hdr_bytes);
            shard_bytes.extend_from_slice(&payload);
            std::fs::write(dir.join(fname), shard_bytes).expect("write shard");
        }
        let idx_json = serde_json::json!({
            "metadata": { "total_size": 0 },
            "weight_map": weight_map
        });
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec_pretty(&idx_json).expect("idx json"),
        )
        .expect("write index");

        let st_dir = SafetensorsDir::open(&dir).expect("open sharded safetensors dir");
        assert_eq!(st_dir.config().hidden_size, cfg.hidden_size);
        let opts = CompileLlmOptions {
            bits: 4,
            lm_head_bits: 8,
            ..Default::default()
        };
        let tokens = [1usize, 9, 25, 77];
        let (_, calib) = forward_llama_fp32_with_calib(&st_dir, &tokens, None).expect("calib");
        let (pack_bytes, summary) =
            compile_llama_to_n40pack(&st_dir, &opts, Some(&calib)).expect("compile from st");
        assert_eq!(summary.subgraphs_emitted, 15);
        let ver = verify_llama_n40pack(&st_dir, &pack_bytes, &tokens).expect("verify");
        assert!(
            ver.mean_logit_cosine >= 0.98,
            "sharded BF16 W4/lm8 cosine too low: {:.6}",
            ver.mean_logit_cosine
        );
        assert!(
            ver.top1_matches >= 3,
            "sharded BF16 W4/lm8 top1_matches {}/{} too low",
            ver.top1_matches,
            ver.tokens_checked
        );

        // Verify SmoothQuant + per-channel 0xFF44 out_scales + 2-shard multi-core OC partitioning
        let (_, smooth_calib) =
            calibrate_llama_smooth_fp32(&st_dir, &tokens, None, 0.75, 8).expect("smooth calib");
        let sharded_opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            weight_method: WeightQuantMethod::MinMax,
            oc_shards: 2,
            ..Default::default()
        };
        let (sharded_pack, sharded_sum) =
            compile_llama_to_n40pack_calibrated(&st_dir, &sharded_opts, Some(&smooth_calib))
                .expect("compile sharded smooth");
        assert_eq!(sharded_sum.subgraphs_emitted, 30);
        let ver_sh = verify_llama_n40pack(&st_dir, &sharded_pack, &tokens).expect("verify sharded");
        assert!(
            ver_sh.mean_logit_cosine > 0.99,
            "SmoothQuant + per-channel 0xFF44 sharded W8 cosine too low: {}",
            ver_sh.mean_logit_cosine
        );

        // Verify vertically fused QKV + Gate/Up with 4-way OC sharding (9 waves x 4 = 36 subgraphs)
        let fused_opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            weight_method: WeightQuantMethod::MinMax,
            oc_shards: 4,
            fuse_qkv_mlp: true,
            ..Default::default()
        };
        let (fused_pack, fused_sum) =
            compile_llama_to_n40pack_calibrated(&st_dir, &fused_opts, Some(&smooth_calib))
                .expect("compile fused 4-shard");
        assert_eq!(fused_sum.subgraphs_emitted, 36);
        let ver_fused = verify_llama_n40pack(&st_dir, &fused_pack, &tokens).expect("verify fused");
        assert!(
            ver_fused.mean_logit_cosine > 0.99,
            "Fused QKV+MLP 4-shard W8 cosine too low: {}",
            ver_fused.mean_logit_cosine
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn llm_gptq_mixed_w2_and_global4_global8_gang_dispatch_end_to_end() {
        n40c_sim::vm::rule5::allow_unproven_replays_in_tests();
        use n40c_ext::N40PackReader;
        use n40c_target::CoreMode;

        let model = SyntheticLlamaModel::generate(LlamaConfig::synthetic_tiny(), 20261216);
        let tokens = [3usize, 17, 42, 101, 211, 307];

        // 1. Layer / projection mixed-precision spec parsers
        let edges = parse_layer_spec("edges", 32).expect("edges");
        assert_eq!(edges.into_iter().collect::<Vec<_>>(), vec![0, 1, 30, 31]);
        let custom = parse_layer_spec("0, -1, 2..4", 8).expect("custom");
        assert_eq!(custom.into_iter().collect::<Vec<_>>(), vec![0, 2, 3, 7]);
        let projs = parse_proj_spec("down_proj, o, lm_head").expect("projs");
        assert!(
            projs.contains("down_proj") && projs.contains("o_proj") && projs.contains("lm_head")
        );

        // 2. Calibrate with activation capture enabled for chunked Hessian GPTQ
        let (_, calib_gptq) =
            calibrate_llama_smooth_fp32_with_opts(&model, &tokens, None, 0.50, 8, true)
                .expect("calib with inputs");
        assert!(calib_gptq.calib_inputs.contains_key("layer_00_qkv"));
        assert!(calib_gptq.calib_inputs.contains_key("lm_head"));

        // 3. Activation-aware chunked Hessian GPTQ W4A8 + Global4 1-doorbell gang-dispatch
        let gptq_g4_opts = CompileLlmOptions {
            bits: 4,
            lm_head_bits: 8,
            weight_method: WeightQuantMethod::Gptq {
                damp_percent: 0.01,
                actorder: true,
                block_size: 128,
            },
            core_mode: CoreMode::Global4,
            ..Default::default()
        };
        let (pack_g4, sum_g4) =
            compile_llama_to_n40pack_calibrated(&model, &gptq_g4_opts, Some(&calib_gptq))
                .expect("compile GPTQ Global4");
        assert_eq!(sum_g4.subgraphs_emitted, 15);
        let reader_g4 = N40PackReader::parse(&pack_g4).expect("parse g4 pack");
        let q0_n40 = N40File::parse(&reader_g4.read_entry("layer_00_q_proj.n40").expect("q0"))
            .expect("parse q0");
        assert_eq!(q0_n40.bundles[0].cores.len(), 5);
        assert_eq!(q0_n40.bundles[0].cores[0].core_id, 1);
        assert_eq!(q0_n40.bundles[0].cores[0].mode_mask, 0x23);
        assert_eq!(q0_n40.bundles[0].cores[4].core_id, -2);
        assert_eq!(q0_n40.bundles[0].cores[4].mode_mask, 0x03);
        let ver_g4 = verify_llama_n40pack(&model, &pack_g4, &tokens).expect("verify GPTQ Global4");
        assert!(
            ver_g4.mean_logit_cosine >= 0.98 && ver_g4.mean_kl_div < 0.05,
            "GPTQ W4 Global4 accuracy regression: cos={:.6} kl={:.6}",
            ver_g4.mean_logit_cosine,
            ver_g4.mean_kl_div
        );

        // 4. Mixed-precision W8 (layer 0 + down_proj/o_proj/lm_head) + W4 + Global8 (2-doorbell)
        let mixed_opts = CompileLlmOptions {
            bits: 4,
            lm_head_bits: 4,
            weight_method: WeightQuantMethod::Gptq {
                damp_percent: 0.01,
                actorder: true,
                block_size: 128,
            },
            core_mode: CoreMode::Global8,
            mixed_w8_layers: parse_layer_spec("0", 2).unwrap(),
            mixed_w8_projs: parse_proj_spec("down_proj,o_proj,lm_head").unwrap(),
            ..Default::default()
        };
        let (pack_mix, sum_mix) =
            compile_llama_to_n40pack_calibrated(&model, &mixed_opts, Some(&calib_gptq))
                .expect("compile mixed W8+W4 Global8");
        assert_eq!(sum_mix.subgraphs_emitted, 15);
        let reader_mix = N40PackReader::parse(&pack_mix).expect("parse mix pack");
        let qmeta = reader_mix
            .manifest
            .xylo_ext
            .xylo_quant
            .as_ref()
            .expect("xylo_quant");
        assert_eq!(
            qmeta
                .layers
                .iter()
                .find(|l| l.name == "layer_00_q_proj")
                .unwrap()
                .weight_bits,
            8
        );
        assert_eq!(
            qmeta
                .layers
                .iter()
                .find(|l| l.name == "layer_01_q_proj")
                .unwrap()
                .weight_bits,
            4
        );
        assert_eq!(
            qmeta
                .layers
                .iter()
                .find(|l| l.name == "layer_01_down_proj")
                .unwrap()
                .weight_bits,
            8
        );
        assert_eq!(
            qmeta
                .layers
                .iter()
                .find(|l| l.name == "lm_head")
                .unwrap()
                .weight_bits,
            8
        );
        // gate_proj has N=512 >= 512 so Global8 emits 2 cluster Global cores!
        let gate0 = N40File::parse(
            &reader_mix
                .read_entry("layer_00_gate_proj.n40")
                .expect("gate0"),
        )
        .expect("parse gate0");
        assert_eq!(gate0.bundles[0].cores.len(), 10);
        assert_eq!(gate0.bundles[0].cores[4].core_id, -2);
        assert_eq!(gate0.bundles[0].cores[4].cluster_id, 1);
        assert_eq!(gate0.bundles[0].cores[4].mode_mask, 0x04);
        assert_eq!(gate0.bundles[0].cores[9].core_id, -2);
        assert_eq!(gate0.bundles[0].cores[9].cluster_id, 2);
        assert_eq!(gate0.bundles[0].cores[9].mode_mask, 0x04);
        let ver_mix = verify_llama_n40pack(&model, &pack_mix, &tokens).expect("verify mixed");
        assert!(
            ver_mix.mean_logit_cosine >= 0.99 && ver_mix.mean_kl_div < ver_g4.mean_kl_div + 1e-4,
            "Mixed W8+W4 did not improve over uniform W4: mix(cos={:.6}, kl={:.6}) vs w4(cos={:.6}, kl={:.6})",
            ver_mix.mean_logit_cosine,
            ver_mix.mean_kl_div,
            ver_g4.mean_logit_cosine,
            ver_g4.mean_kl_div
        );

        // 5. Native W2xA8 end-to-end compilation & packed 0xFF4C simulation verification
        let w2_opts = CompileLlmOptions {
            bits: 2,
            lm_head_bits: 8,
            weight_method: WeightQuantMethod::Gptq {
                damp_percent: 0.01,
                actorder: true,
                block_size: 128,
            },
            core_mode: CoreMode::Global4,
            ..Default::default()
        };
        let (pack_w2, sum_w2) =
            compile_llama_to_n40pack_calibrated(&model, &w2_opts, Some(&calib_gptq))
                .expect("compile W2xA8 Global4");
        assert!(sum_w2.total_npu_weight_bytes < sum_g4.total_npu_weight_bytes);
        let ver_w2 = verify_llama_n40pack(&model, &pack_w2, &tokens).expect("verify W2xA8");
        assert!(
            ver_w2.mean_logit_cosine > 0.70 && ver_w2.mean_logit_cosine.is_finite(),
            "W2xA8 end-to-end simulation cosine unexpectedly low: {:.6}",
            ver_w2.mean_logit_cosine
        );
    }

    #[test]
    fn compile_llm_synthetic_qwen3_qknorm_tied_gptq_global8_matches_fp32() {
        n40c_sim::vm::rule5::allow_unproven_replays_in_tests();
        use n40c_ext::{ArchFamily, N40PackReader};
        use n40c_target::{CoreMode, verify_global_cluster_contract};

        let model = SyntheticLlamaModel::generate(LlamaConfig::synthetic_qwen3_tiny(), 20261216);
        assert!(model.config.is_qwen3());
        assert!(model.has_tensor("model.layers.0.self_attn.q_norm.weight"));
        assert!(model.has_tensor("model.layers.0.self_attn.k_norm.weight"));
        assert!(!model.has_tensor("lm_head.weight"));

        let c0 = [5usize, 19, 43, 87, 131, 211];
        let c1 = [7usize, 29, 61, 109, 173, 251];
        let (_, calib) =
            calibrate_llama_smooth_fp32_chunks(&model, &[&c0[..], &c1[..]], None, 0.50, 8, true)
                .expect("qwen3 multi-chunk calib");

        let opts = CompileLlmOptions {
            bits: 4,
            lm_head_bits: 8,
            weight_method: WeightQuantMethod::Gptq {
                damp_percent: 0.01,
                actorder: true,
                block_size: 256,
            },
            core_mode: CoreMode::Global8,
            fuse_qkv_mlp: true,
            mixed_w8_layers: parse_layer_spec("0", 2).unwrap(),
            mixed_w8_projs: parse_proj_spec("down_proj,o_proj,lm_head").unwrap(),
            ..Default::default()
        };
        let (pack, sum) = compile_llama_to_n40pack_calibrated(&model, &opts, Some(&calib))
            .expect("compile qwen3");
        // 2 layers * 4 fused projections (qkv, o, gate_up, down) + lm_head = 9 subgraphs
        assert_eq!(sum.subgraphs_emitted, 9);

        let reader = N40PackReader::parse(&pack).expect("parse qwen3 pack");
        let arch = reader
            .manifest
            .xylo_ext
            .xylo_arch
            .as_ref()
            .expect("xylo_arch");
        assert_eq!(arch.family, ArchFamily::Qwen3);
        assert!(arch.tie_word_embeddings);
        assert!(
            reader
                .manifest
                .entries
                .iter()
                .any(|e| e.name == "layer_00_q_norm")
        );
        assert!(
            reader
                .manifest
                .entries
                .iter()
                .any(|e| e.name == "layer_01_k_norm")
        );
        // Verify Global4/Global8 cluster contract on every emitted subgraph
        for ent in &reader.manifest.entries {
            if ent.name.ends_with(".n40") {
                let raw = reader.read_entry(&ent.name).expect("read subgraph");
                let n40 = N40File::parse(&raw).expect("parse subgraph");
                verify_global_cluster_contract(&n40)
                    .unwrap_or_else(|e| panic!("{} failed global contract: {e}", ent.name));
            }
        }

        // Verify bit-exact parity between fast batched eval_llm_n40pack_chunks and verify_llama_n40pack
        let ver_slow = verify_llama_n40pack(&model, &pack, &c0).expect("verify slow");
        let eval_fast = eval_llm_n40pack_chunks(&model, &pack, &[&c0[..]]).expect("eval fast");
        assert!(
            (eval_fast.mean_kl_div - ver_slow.mean_kl_div).abs() < 1e-12,
            "CachedNpu40Linear KL drift vs simulate_n40: fast={} slow={}",
            eval_fast.mean_kl_div,
            ver_slow.mean_kl_div
        );
        assert!(
            (eval_fast.rmse - ver_slow.rmse).abs() < 1e-12,
            "CachedNpu40Linear RMSE drift vs simulate_n40: fast={} slow={}",
            eval_fast.rmse,
            ver_slow.rmse
        );
        assert_eq!(eval_fast.top1_matches, ver_slow.top1_matches);
        assert!(
            eval_fast.mean_logit_cosine >= 0.995 && eval_fast.mean_kl_div < 0.02,
            "Qwen3 GPTQ Global8 accuracy regression: cos={:.6} kl={:.6}",
            eval_fast.mean_logit_cosine,
            eval_fast.mean_kl_div
        );

        let eval_2ch =
            eval_llm_n40pack_chunks(&model, &pack, &[&c0[..], &c1[..]]).expect("eval 2 chunks");
        assert_eq!(eval_2ch.chunks_checked, 2);
        assert_eq!(eval_2ch.tokens_checked, 12);
        assert_eq!(eval_2ch.nll_positions, 10);
        assert!(eval_2ch.fp32_ppl.is_finite() && eval_2ch.fp32_ppl > 1.0);
        assert!(eval_2ch.quant_ppl.is_finite() && eval_2ch.quant_ppl > 1.0);

        // Verify orthonormal Hadamard involution (H^2 = I) and Hadamard+GPTQ Qwen3 end-to-end
        let mut hv: Vec<f32> = (0..384).map(|i| (i as f32 * 0.13).p_sin()).collect();
        let orig = hv.clone();
        assert_eq!(hadamard_block_for_dim(384, 2048), 128);
        assert_eq!(hadamard_block_for_dim(2048, 2048), 2048);
        assert_eq!(hadamard_block_for_dim(6144, 2048), 2048);
        fwht_blocks_inplace(&mut hv, 2048);
        fwht_blocks_inplace(&mut hv, 2048);
        let max_inv_err = hv
            .iter()
            .zip(orig.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_inv_err < 1e-5, "FWHT H^2 != I: err={max_inv_err}");

        let (_, calib_h) = calibrate_llama_smooth_fp32_chunks_rot(
            &model,
            &[&c0[..], &c1[..]],
            None,
            0.0,
            8,
            true,
            2048,
        )
        .expect("qwen3 hadamard calib");
        let opts_h = CompileLlmOptions {
            hadamard_max_block: 2048,
            ..opts
        };
        let (pack_h, _) = compile_llama_to_n40pack_calibrated(&model, &opts_h, Some(&calib_h))
            .expect("compile qwen3 hadamard");
        let eval_h = eval_llm_n40pack_chunks(&model, &pack_h, &[&c0[..]]).expect("eval hadamard");
        let ver_h = verify_llama_n40pack(&model, &pack_h, &c0).expect("verify hadamard");
        assert!((eval_h.mean_kl_div - ver_h.mean_kl_div).abs() < 1e-12);
        assert!(
            eval_h.mean_logit_cosine >= 0.995 && eval_h.mean_kl_div < 0.02,
            "Qwen3 Hadamard+GPTQ regression: cos={:.6} kl={:.6}",
            eval_h.mean_logit_cosine,
            eval_h.mean_kl_div
        );
    }

    #[test]
    fn compile_llm_synthetic_qwen35_gdn_qgate_hadamard_gptq_global8_matches_fp32() {
        n40c_sim::vm::rule5::allow_unproven_replays_in_tests();
        use n40c_container::N40File;
        use n40c_ext::{ArchFamily, N40PackReader};
        use n40c_quant::WeightQuantMethod;
        use n40c_target::{CoreMode, verify_global_cluster_contract};

        let cfg = LlamaConfig::synthetic_qwen35_tiny();
        let model = SyntheticLlamaModel::generate(cfg, 0x35_35_35_08);
        let c0 = [3usize, 19, 41, 7, 113, 211];
        let c1 = [9usize, 55, 17, 102, 23, 88];
        let (_, calib) = calibrate_llama_smooth_fp32_chunks_rot(
            &model,
            &[&c0[..], &c1[..]],
            None,
            0.0,
            8,
            true,
            2048,
        )
        .expect("qwen35 hadamard calib");

        let opts = CompileLlmOptions {
            bits: 4,
            lm_head_bits: 8,
            weight_method: WeightQuantMethod::Gptq {
                damp_percent: 0.01,
                actorder: true,
                block_size: 256,
            },
            core_mode: CoreMode::Global8,
            fuse_qkv_mlp: true,
            hadamard_max_block: 2048,
            mixed_w8_layers: parse_layer_spec("0,3", 4).unwrap(),
            mixed_w8_projs: parse_proj_spec("down_proj,o_proj,lm_head").unwrap(),
            ..Default::default()
        };
        let (pack, sum) = compile_llama_to_n40pack_calibrated(&model, &opts, Some(&calib))
            .expect("compile qwen35");
        // 4 layers * 4 fused projections (3 GDN + 1 full_attn) + lm_head = 17 subgraphs
        assert_eq!(sum.subgraphs_emitted, 17);

        let reader = N40PackReader::parse(&pack).expect("parse qwen35 pack");
        let arch = reader
            .manifest
            .xylo_ext
            .xylo_arch
            .as_ref()
            .expect("xylo_arch");
        assert_eq!(arch.family, ArchFamily::Qwen3_5);
        assert!(arch.tie_word_embeddings);
        for name in [
            "layer_00_gdn_in_proj.n40",
            "layer_00_gdn_out_proj.n40",
            "layer_00_gdn_in_proj_a",
            "layer_00_gdn_in_proj_b",
            "layer_00_gdn_conv1d",
            "layer_00_gdn_a_log",
            "layer_00_gdn_dt_bias",
            "layer_00_gdn_norm",
            "layer_03_qkv_proj.n40",
            "layer_03_q_norm",
            "layer_03_k_norm",
            "hadamard_max_block",
        ] {
            assert!(
                reader.manifest.entries.iter().any(|e| e.name == name),
                "missing Qwen3.5 entry '{name}'"
            );
        }
        for ent in &reader.manifest.entries {
            if ent.name.ends_with(".n40") {
                let raw = reader.read_entry(&ent.name).expect("read subgraph");
                let n40 = N40File::parse(&raw).expect("parse subgraph");
                verify_global_cluster_contract(&n40)
                    .unwrap_or_else(|e| panic!("{} failed global contract: {e}", ent.name));
            }
        }

        // Verify bit-exact parity between fast batched eval_llm_n40pack_chunks and verify_llama_n40pack
        let ver_slow = verify_llama_n40pack(&model, &pack, &c0).expect("verify qwen35 slow");
        let eval_fast =
            eval_llm_n40pack_chunks(&model, &pack, &[&c0[..]]).expect("eval qwen35 fast");
        assert!(
            (eval_fast.mean_kl_div - ver_slow.mean_kl_div).abs() < 1e-12,
            "Qwen3.5 CachedNpu40Linear KL drift vs simulate_n40: fast={} slow={}",
            eval_fast.mean_kl_div,
            ver_slow.mean_kl_div
        );
        assert!(
            (eval_fast.rmse - ver_slow.rmse).abs() < 1e-12,
            "Qwen3.5 CachedNpu40Linear RMSE drift vs simulate_n40: fast={} slow={}",
            eval_fast.rmse,
            ver_slow.rmse
        );
        assert_eq!(eval_fast.top1_matches, ver_slow.top1_matches);
        assert!(
            eval_fast.mean_logit_cosine >= 0.99 && eval_fast.mean_kl_div < 0.03,
            "Qwen3.5 Hadamard+GPTQ Global8 accuracy regression: cos={:.6} kl={:.6}",
            eval_fast.mean_logit_cosine,
            eval_fast.mean_kl_div
        );

        // Also exercise Qwen2.5 optional Q/K/V biases + ArchFamily::Qwen2_5 roundtrip
        let mut q25_cfg = LlamaConfig::synthetic_tiny();
        q25_cfg.model_name = "synthetic-qwen25-2L-256".to_string();
        q25_cfg.model_type = "qwen2".to_string();
        q25_cfg.num_key_value_heads = 2;
        q25_cfg.tie_word_embeddings = true;
        let q25_model = SyntheticLlamaModel::generate(q25_cfg, 0x25_25_25_05);
        let (_, q25_calib) = calibrate_llama_smooth_fp32_chunks_rot(
            &q25_model,
            &[&c0[..]],
            None,
            0.0,
            8,
            true,
            2048,
        )
        .expect("qwen25 calib");
        let q25_opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            weight_method: WeightQuantMethod::MseClip,
            core_mode: CoreMode::Global8,
            fuse_qkv_mlp: true,
            hadamard_max_block: 2048,
            ..Default::default()
        };
        let (q25_pack, _) =
            compile_llama_to_n40pack_calibrated(&q25_model, &q25_opts, Some(&q25_calib))
                .expect("compile qwen25");
        let q25_reader = N40PackReader::parse(&q25_pack).expect("parse qwen25");
        assert_eq!(
            q25_reader
                .manifest
                .xylo_ext
                .xylo_arch
                .as_ref()
                .unwrap()
                .family,
            ArchFamily::Qwen2_5
        );
        for bn in ["layer_00_q_bias", "layer_00_k_bias", "layer_00_v_bias"] {
            assert!(
                q25_reader.manifest.entries.iter().any(|e| e.name == bn),
                "missing Qwen2.5 bias '{bn}'"
            );
        }
        let q25_eval =
            eval_llm_n40pack_chunks(&q25_model, &q25_pack, &[&c0[..]]).expect("eval q25");
        let q25_ver = verify_llama_n40pack(&q25_model, &q25_pack, &c0).expect("ver q25");
        assert!((q25_eval.mean_kl_div - q25_ver.mean_kl_div).abs() < 1e-12);
        assert!(
            q25_eval.mean_logit_cosine >= 0.999 && q25_eval.mean_kl_div < 0.005,
            "Qwen2.5 QKV-bias regression: cos={:.6} kl={:.6}",
            q25_eval.mean_logit_cosine,
            q25_eval.mean_kl_div
        );
    }

    #[test]
    fn hadamard_llm_bundle_upgrades_to_n40p_v2_and_rejects_invalid_block_size() {
        use n40c_ext::{
            ExtError, FEATURE_HADAMARD_BLOCK_V1, FLAG_HAS_HADAMARD_ROTATION, N40P_VERSION,
            N40P_VERSION_EXTENDED, N40PackReader,
        };
        use n40c_target::CoreMode;

        let cfg = LlamaConfig::synthetic_qwen3_tiny();
        let model = SyntheticLlamaModel::generate(cfg, 0x48_41_44_01);
        let tokens = [3usize, 11, 27, 5, 61];

        // Non-Hadamard pack must stay N40P v1 and parse under strict v1 reader.
        let opts_v1 = CompileLlmOptions {
            bits: 4,
            lm_head_bits: 8,
            core_mode: CoreMode::Single,
            oc_shards: 4,
            hadamard_max_block: 0,
            ..Default::default()
        };
        let (pack_v1, _) = compile_llama_to_n40pack(&model, &opts_v1, None).expect("compile v1");
        let r_v1 = N40PackReader::parse_v1_only(&pack_v1).expect("v1 strict accepts plain pack");
        assert_eq!(r_v1.header.version, N40P_VERSION);
        assert!(r_v1.manifest.required_features.is_empty());

        // Hadamard pack must emit N40P v2 with required_features=["hadamard_block_v1"] so
        // non-Hadamard runtimes (parse_v1_only) reject it loudly with UnsupportedVersion(2).
        let opts_v2 = CompileLlmOptions {
            hadamard_max_block: 2048,
            ..opts_v1.clone()
        };
        let (pack_v2, _) = compile_llama_to_n40pack(&model, &opts_v2, None).expect("compile v2");
        assert!(matches!(
            N40PackReader::parse_v1_only(&pack_v2),
            Err(ExtError::UnsupportedVersion(N40P_VERSION_EXTENDED))
        ));
        let r_v2 = N40PackReader::parse(&pack_v2).expect("v2 parse ok");
        assert_eq!(r_v2.header.version, N40P_VERSION_EXTENDED);
        assert_ne!(r_v2.header.flags & FLAG_HAS_HADAMARD_ROTATION, 0);
        assert_eq!(
            r_v2.manifest.required_features,
            vec![FEATURE_HADAMARD_BLOCK_V1.to_string()]
        );

        // Non-power-of-two hadamard_max_block must fail cleanly instead of silently misbehaving.
        for bad in [3usize, 100, 192] {
            let bad_opts = CompileLlmOptions {
                hadamard_max_block: bad,
                ..opts_v1.clone()
            };
            assert!(
                compile_llama_to_n40pack(&model, &bad_opts, None).is_err(),
                "expected error for invalid hadamard_max_block={bad}"
            );
        }
        let ver = verify_llama_n40pack(&model, &pack_v2, &tokens).expect("verify v2");
        assert!(ver.mean_logit_cosine > 0.95);
    }

    #[test]
    fn qwen3_qwen35_and_qwen25_single_mode_subgraphs_pass_n40c_validate_zero_warnings() {
        use n40c_container::N40File;
        use n40c_ext::N40PackReader;
        use n40c_sim::validate_container;
        use n40c_target::CoreMode;

        let mut q25_cfg = LlamaConfig::synthetic_tiny();
        q25_cfg.model_name = "synthetic-qwen25-single".to_string();
        q25_cfg.model_type = "qwen2".to_string();
        q25_cfg.num_key_value_heads = 2;
        q25_cfg.tie_word_embeddings = true;

        let cases = [
            ("qwen3", LlamaConfig::synthetic_qwen3_tiny(), 0x30_00_01u64),
            (
                "qwen35",
                LlamaConfig::synthetic_qwen35_tiny(),
                0x35_00_01u64,
            ),
            ("qwen25", q25_cfg, 0x25_00_01u64),
        ];

        for (tag, cfg, seed) in cases {
            let model = SyntheticLlamaModel::generate(cfg, seed);
            let opts = CompileLlmOptions {
                bits: 4,
                lm_head_bits: 8,
                core_mode: CoreMode::Single,
                oc_shards: 4,
                fuse_qkv_mlp: false,
                ..Default::default()
            };
            let (pack, sum) = compile_llama_to_n40pack(&model, &opts, None)
                .unwrap_or_else(|e| panic!("{tag} compile failed: {e}"));
            assert!(sum.subgraphs_emitted > 0);
            let reader = N40PackReader::parse_v1_only(&pack)
                .unwrap_or_else(|e| panic!("{tag} non-hadamard pack must be N40P v1: {e}"));
            let mut n40_checked = 0usize;
            for ent in &reader.manifest.entries {
                if ent.name.ends_with(".n40") {
                    let raw = reader.read_entry(&ent.name).expect("read n40");
                    let n40 = N40File::parse(&raw).expect("parse n40");
                    let rep = validate_container(&n40);
                    assert!(
                        rep.is_ok() && rep.warnings().next().is_none(),
                        "{tag}/{} failed validate_container: {:?}",
                        ent.name,
                        rep.findings
                    );
                    n40_checked += 1;
                }
            }
            assert_eq!(n40_checked, sum.subgraphs_emitted);
        }
    }

    #[test]
    fn a16_o16_llm_and_gemma4_end_to_end_upgrade_n40p_v2_and_match_vm_bit_exact() {
        n40c_sim::vm::rule5::allow_unproven_replays_in_tests();
        use crate::gemma4::{
            Gemma4Config, SyntheticGemma4Model, calibrate_gemma4_fp32_chunks_rot,
            compile_gemma4_to_n40pack_calibrated, eval_gemma4_n40pack_chunks,
        };
        use crate::sim::CachedNpu40Linear;
        use n40c_container::N40File;
        use n40c_ext::{
            ExtError, FEATURE_A16_S8S8_V1, FLAG_HAS_A16_ACTIVATIONS, N40P_VERSION_EXTENDED,
            N40PackReader,
        };
        use n40c_quant::{
            NPU40_A16_MAX, NPU40_A16_MIN, NPU40_ACC_I30_GUARD_MAX, encode_a16_s8s8_vec,
        };
        use n40c_sim::validate_container;
        use n40c_sim::{Npu40Vm, VmConfig};
        use n40c_target::{Npu40GemmIsaKnobs, CoreMode};

        // 1. Synthetic Llama: W8A16->O16, W4A16->O8, and selective --a16-projs sensitive
        let cfg = LlamaConfig::synthetic_qwen3_tiny();
        let model = SyntheticLlamaModel::generate(cfg, 0xA160_0001);
        let tokens = [3usize, 11, 27, 5, 61, 19, 43, 8];

        let opts_a8 = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            core_mode: CoreMode::Single,
            oc_shards: 4,
            ..Default::default()
        };
        let (_, calib_a8) = calibrate_llama_smooth_fp32_chunks_rot(
            &model,
            &[&tokens[..]],
            None,
            opts_a8.effective_smooth_alpha(),
            8,
            false,
            0,
        )
        .expect("calib a8");
        let (pack_a8, _) =
            compile_llama_to_n40pack_calibrated(&model, &opts_a8, Some(&calib_a8)).expect("a8");
        let rep_a8 = eval_llm_n40pack_chunks(&model, &pack_a8, &[&tokens[..]]).expect("eval a8");

        let opts_a16_o16 = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            core_mode: CoreMode::Single,
            oc_shards: 4,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..Default::default()
        };
        assert_eq!(opts_a16_o16.effective_smooth_alpha(), 0.0);
        let (_, calib_a16) = calibrate_llama_smooth_fp32_chunks_rot(
            &model,
            &[&tokens[..]],
            None,
            opts_a16_o16.effective_smooth_alpha(),
            8,
            false,
            0,
        )
        .expect("calib a16");
        let (pack_a16_o16, _) =
            compile_llama_to_n40pack_calibrated(&model, &opts_a16_o16, Some(&calib_a16))
                .expect("compile w8a16o16");
        assert!(matches!(
            N40PackReader::parse_v1_only(&pack_a16_o16),
            Err(ExtError::UnsupportedVersion(N40P_VERSION_EXTENDED))
        ));
        let r_a16 = N40PackReader::parse(&pack_a16_o16).expect("parse w8a16o16");
        assert_ne!(r_a16.header.flags & FLAG_HAS_A16_ACTIVATIONS, 0);
        assert_eq!(
            r_a16.manifest.required_features,
            vec![FEATURE_A16_S8S8_V1.to_string()]
        );

        // Verify every A16->O16 subgraph validates cleanly AND CachedNpu40Linear matches Npu40Vm bit-exact.
        let mut checked_subgraphs = 0usize;
        for ent in &r_a16.manifest.entries {
            if !ent.name.ends_with(".n40") {
                continue;
            }
            let raw = r_a16.read_entry(&ent.name).expect("read n40");
            let n40 = N40File::parse(&raw).expect("parse n40");
            let vrep = validate_container(&n40);
            assert!(
                vrep.is_ok() && vrep.warnings().next().is_none(),
                "{} failed validate_container: {:?}",
                ent.name,
                vrep.findings
            );
            let lin = CachedNpu40Linear::from_n40(&n40).expect("CachedNpu40Linear A16");
            let k = n40.bundles[0].inputs[0].logical_shape[2] as usize;
            let n = n40.bundles[0].outputs[0].logical_shape[2] as usize;
            let in_scale = n40.bundles[0].inputs[0].scales[0];
            let x_f32: Vec<f32> = (0..k)
                .map(|i| {
                    let base = ((i as f32 * 0.37).p_sin()) * 0.8;
                    if i == 7 { base * 12.0 } else { base }
                })
                .collect();
            let sim_out = lin.run_batch_dynamic(std::slice::from_ref(&x_f32));

            // Drive Npu40Vm with the exact same dynamic S8_PLANES_HI_LO quantization
            let amax = x_f32.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let l2 = x_f32
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt() as f32;
            let w_l2 = lin.max_w_l2;
            let dyn_in = (amax / (NPU40_A16_MAX as f32))
                .max((l2 * w_l2) / NPU40_ACC_I30_GUARD_MAX)
                .max(1e-9);
            let x_q: Vec<i32> = x_f32
                .iter()
                .map(|&v| {
                    (v / dyn_in)
                        .round()
                        .clamp(NPU40_A16_MIN as f32, NPU40_A16_MAX as f32)
                        as i32
                })
                .collect();
            let x_raw: Vec<i8> = encode_a16_s8s8_vec(&x_q)
                .into_iter()
                .map(|b| b as i8)
                .collect();
            let mut vm = Npu40Vm::new(VmConfig::default()).unwrap();
            let vm_res = vm.run_n40_i8(&n40, &[&x_raw]).expect("VM A16->O16");
            let vm_bytes: Vec<u8> = vm_res.outputs[0].data_i8.iter().map(|&b| b as u8).collect();
            let vm_q = n40c_quant::decode_a16_s8s8_vec(&vm_bytes, n);
            let out_scales = &n40.bundles[0].outputs[0].scales;
            let inv_ratio = dyn_in / in_scale;
            for o in 0..n {
                let os = if out_scales.len() >= n {
                    out_scales[o]
                } else {
                    out_scales[0]
                };
                let expected = (vm_q[o] as f32 * os) * inv_ratio;
                assert!(
                    (sim_out[0][o] - expected).abs() < 1e-6,
                    "{} ch={o}: CachedNpu40Linear {} != Npu40Vm {}",
                    ent.name,
                    sim_out[0][o],
                    expected
                );
            }
            checked_subgraphs += 1;
        }
        assert!(checked_subgraphs > 0);

        let rep_a16 =
            eval_llm_n40pack_chunks(&model, &pack_a16_o16, &[&tokens[..]]).expect("eval w8a16o16");
        assert!(
            rep_a16.mean_kl_div < rep_a8.mean_kl_div && rep_a16.rmse < rep_a8.rmse,
            "W8A16->O16 should beat W8A8->O8: a16 kl={:.6} rmse={:.6} vs a8 kl={:.6} rmse={:.6}",
            rep_a16.mean_kl_div,
            rep_a16.rmse,
            rep_a8.mean_kl_div,
            rep_a8.rmse
        );

        // 2. Selective A16 (`--a16-projs sensitive`) mixes A16 and A8 subgraphs in one N40P v2 bundle
        let opts_sel = CompileLlmOptions {
            bits: 4,
            lm_head_bits: 8,
            core_mode: CoreMode::Global4,
            a16_projs: parse_a16_proj_spec("sensitive").unwrap(),
            o16_projs: parse_a16_proj_spec("lm_head").unwrap(),
            ..Default::default()
        };
        let (pack_sel, _) =
            compile_llama_to_n40pack_calibrated(&model, &opts_sel, Some(&calib_a16))
                .expect("compile selective a16");
        let r_sel = N40PackReader::parse(&pack_sel).expect("parse selective");
        assert_ne!(r_sel.header.flags & FLAG_HAS_A16_ACTIVATIONS, 0);
        let q_raw = r_sel.read_entry("layer_00_q_proj.n40").expect("q_proj");
        let q_n40 = N40File::parse(&q_raw).unwrap();
        assert_eq!(q_n40.bundles[0].inputs[0].padded_shape[2], 256); // A8
        let d_raw = r_sel
            .read_entry("layer_00_down_proj.n40")
            .expect("down_proj");
        let d_n40 = N40File::parse(&d_raw).unwrap();
        assert_eq!(d_n40.bundles[0].inputs[0].padded_shape[2], 1024); // A16 (2 * 512)
        assert_eq!(d_n40.bundles[0].outputs[0].padded_shape[2], 256); // O8
        let lm_raw = r_sel.read_entry("lm_head.n40").expect("lm_head");
        let lm_n40 = N40File::parse(&lm_raw).unwrap();
        assert_eq!(lm_n40.bundles[0].inputs[0].padded_shape[2], 512); // A16 (2 * 256)
        assert_eq!(lm_n40.bundles[0].outputs[0].padded_shape[2], 1024); // O16 (2 * 512)
        let rep_sel =
            eval_llm_n40pack_chunks(&model, &pack_sel, &[&tokens[..]]).expect("eval selective");
        assert!(
            rep_sel.mean_logit_cosine > 0.95,
            "selective W4+A16 cosine too low: {:.6}",
            rep_sel.mean_logit_cosine
        );

        // 3. Synthetic Gemma 4 E2B: W8A16->O16 compiles, upgrades to N40P v2, and beats W8A8
        let g4 = SyntheticGemma4Model::generate(Gemma4Config::synthetic_e2b_tiny(), 0x64A1_6001);
        let g4_toks = [2usize, 17, 53, 101];
        let g4_opts_a8 = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            core_mode: CoreMode::Single,
            oc_shards: 16,
            ..Default::default()
        };
        let (_, g4_cal_a8) = calibrate_gemma4_fp32_chunks_rot(
            &g4,
            &[&g4_toks[..]],
            None,
            g4_opts_a8.effective_smooth_alpha(),
            8,
            false,
            0,
        )
        .expect("g4 cal a8");
        let (g4_pack_a8, _) =
            compile_gemma4_to_n40pack_calibrated(&g4, &g4_opts_a8, Some(&g4_cal_a8))
                .expect("g4 a8");
        let g4_rep_a8 =
            eval_gemma4_n40pack_chunks(&g4, &g4_pack_a8, &[&g4_toks[..]]).expect("g4 eval a8");

        let g4_opts_a16 = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            core_mode: CoreMode::Single,
            oc_shards: 16,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..Default::default()
        };
        let (_, g4_cal_a16) = calibrate_gemma4_fp32_chunks_rot(
            &g4,
            &[&g4_toks[..]],
            None,
            g4_opts_a16.effective_smooth_alpha(),
            8,
            false,
            0,
        )
        .expect("g4 cal a16");
        let (g4_pack_a16, _) =
            compile_gemma4_to_n40pack_calibrated(&g4, &g4_opts_a16, Some(&g4_cal_a16))
                .expect("g4 a16");
        let g4_r = N40PackReader::parse(&g4_pack_a16).expect("g4 parse v2");
        assert_ne!(g4_r.header.flags & FLAG_HAS_A16_ACTIVATIONS, 0);
        let g4_rep_a16 =
            eval_gemma4_n40pack_chunks(&g4, &g4_pack_a16, &[&g4_toks[..]]).expect("g4 eval a16");
        assert!(
            g4_rep_a16.mean_kl_div < g4_rep_a8.mean_kl_div && g4_rep_a16.rmse < g4_rep_a8.rmse,
            "Gemma 4 W8A16->O16 should beat W8A8: a16 kl={:.6} rmse={:.6} vs a8 kl={:.6} rmse={:.6}",
            g4_rep_a16.mean_kl_div,
            g4_rep_a16.rmse,
            g4_rep_a8.mean_kl_div,
            g4_rep_a8.rmse
        );
    }
}
