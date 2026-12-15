// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Calibration: run the float ONNX model with tract (pure Rust) and capture named activations, so
//! the quantizers see the inputs each layer really gets. tract covers the ops our graphs use
//! (Conv, MatMul, Gemm, elementwise, normalization, Softmax); onnxruntime would add a C++ runtime
//! dependency for no gain here.

use anyhow::{Context, Result, bail};
use dxcc_quant::{ActivationCalibrator, Matrix};
use std::path::Path;
use tract_onnx::prelude::*;

/// A float model ready to run, with extra outputs for the activations to capture.
pub struct FloatModel {
    plan: std::sync::Arc<TypedRunnableModel>,
    input_shapes: Vec<Vec<usize>>,
    outputs: Vec<String>,
}

impl FloatModel {
    /// `capture` lists value names to return besides the model outputs (for example a layer input).
    pub fn load(path: impl AsRef<Path>, input_shape: &[usize], capture: &[String]) -> Result<FloatModel> {
        Self::load_multi(path, &[input_shape.to_vec()], capture)
    }

    /// Load a model with one shape per input, in ONNX input order.
    pub fn load_multi(path: impl AsRef<Path>, input_shapes: &[Vec<usize>], capture: &[String]) -> Result<FloatModel> {
        let mut model = tract_onnx::onnx().model_for_path(path.as_ref()).with_context(|| format!("loading {}", path.as_ref().display()))?;
        if model.input_outlets()?.len() != input_shapes.len() {
            bail!("model has {} inputs, got {} input shapes", model.input_outlets()?.len(), input_shapes.len());
        }
        for (i, shape) in input_shapes.iter().enumerate() {
            model = model.with_input_fact(i, f32::fact(shape).into())?;
        }
        let mut outputs: Vec<String> = model
            .output_outlets()?
            .iter()
            .map(|&o| model.outlet_label(o).map(str::to_string).unwrap_or_else(|| model.node(o.node).name.clone()))
            .collect();
        if !capture.is_empty() {
            let mut names = outputs.clone();
            names.extend(capture.iter().cloned());
            model.select_outputs_by_name(&names)?;
            outputs = names;
        }
        let plan = model.into_optimized()?.into_runnable()?;
        Ok(FloatModel { plan, input_shapes: input_shapes.to_vec(), outputs })
    }

    pub fn output_names(&self) -> &[String] {
        &self.outputs
    }

    /// Run one sample; returns every output (model outputs, then captures) flattened.
    pub fn run(&self, x: &[f32]) -> Result<Vec<Vec<f32>>> {
        self.run_multi(&[x])
    }

    /// Run one sample with all inputs, in ONNX input order.
    pub fn run_multi(&self, xs: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
        if xs.len() != self.input_shapes.len() {
            bail!("sample has {} inputs, the model expects {}", xs.len(), self.input_shapes.len());
        }
        let mut inputs = tvec!();
        for (x, shape) in xs.iter().zip(&self.input_shapes) {
            let want: usize = shape.iter().product();
            if x.len() != want {
                bail!("sample has {} values, the model input {}", x.len(), want);
            }
            inputs.push(Tensor::from_shape(shape, x)?.into());
        }
        let out = self.plan.run(inputs)?;
        out.iter().map(|v| Ok(v.to_plain_array_view::<f32>()?.iter().copied().collect())).collect()
    }
}

/// Feed every sample's activation into a calibrator and also return them as a matrix
/// `[samples x width]` for quantizers that need inputs (GPTQ).
pub fn collect(samples: &[Vec<f32>], width: usize, cal: &mut dyn ActivationCalibrator) -> Result<Matrix> {
    let mut data = Vec::with_capacity(samples.len() * width);
    for s in samples {
        if s.len() != width {
            bail!("activation of {} values, expected {}", s.len(), width);
        }
        cal.observe(s);
        data.extend_from_slice(s);
    }
    Ok(Matrix::new(samples.len(), width, data))
}
