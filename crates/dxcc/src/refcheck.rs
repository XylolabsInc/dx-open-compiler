// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Comparison against reference compiles made with DX-COM from our own ONNX models
//! (tools/oracle/dxcom_refs.py writes one directory per case: m.onnx, calib.npy, m.dxnn).
//!
//! Per case:
//! * container: read and write the reference file, expect the same bytes;
//! * emitter: compile the case's ONNX graph with the reference's quantized tensors (decoded from
//!   its weight section and first command) and expect the same bytes as the reference;
//! * quantizer: compile from float weights and calibration data with our own quantizer and count
//!   how many prefix and weight values agree with the reference.

use crate::{decode_linear, npy};
use anyhow::{Context, Result};
use dxcc_container::Dxnn;
use dxcc_emit::{LinearLayer, Profile, emit_linear};
use dxcc_ir::Op;
use dxcc_quant::numerics::{InputQuant, fold_prefix};
use dxcc_quant::{Matrix, MinMax, WeightQuantizer};
use dxcc_target::{LinearData, LinearSpec, Target, TargetError};
use std::path::Path;

#[derive(Debug, Default, Clone)]
pub struct CaseResult {
    pub name: String,
    pub roundtrip: bool,
    /// None: the shape is outside what the emitter lowers yet.
    pub emit_identical: Option<bool>,
    pub first_diff: Option<String>,
    pub inv_off_equal: Option<bool>,
    pub q_equal: f64,
    pub scale_equal: f64,
    pub bias_equal: f64,
    /// Whole file identical when compiled end to end from the ONNX model and calibration set.
    pub end_to_end_identical: Option<bool>,
}

fn frac_eq<T: PartialEq>(a: &[T], b: &[T]) -> f64 {
    if a.is_empty() {
        return 1.0;
    }
    a.iter().zip(b).filter(|(x, y)| x == y).count() as f64 / a.len() as f64
}

pub fn check_case(target: &dyn Target, dir: &Path) -> Result<CaseResult> {
    let name = dir.file_name().unwrap().to_string_lossy().to_string();
    let raw = std::fs::read(dir.join("m.dxnn")).context("m.dxnn")?;
    let mut res = CaseResult { name, ..Default::default() };
    let mut src = Dxnn::from_bytes(&raw)?;
    res.roundtrip = src.to_bytes() == raw;
    let src = Dxnn::from_bytes(&raw)?;

    let mut graph = dxcc_onnx::load(dir.join("m.onnx"))?;
    dxcc_ir::run_passes(&mut graph, &[&dxcc_ir::LowerLinear, &dxcc_ir::LowerConv])?;
    if graph.nodes.len() == 1 && matches!(graph.nodes[0].op, Op::Conv2d { .. }) {
        return check_conv(target, dir, graph, &raw, &src, res);
    }
    let node = &graph.nodes[0];
    let Op::Linear { n, k, weight, bias } = &node.op else { return Ok(res) };
    let (n, k) = (*n, *k);
    let input = &graph.inputs[0];
    let spec = LinearSpec { k, n, flat_input: input.shape.len() == 2 };
    let calib = npy::read(dir.join("calib.npy"))?;
    let layer = LinearLayer {
        spec,
        input_name: input.name.clone(),
        output_name: graph.outputs[0].name.clone(),
        input_shape: input.shape.clone(),
        output_shape: graph.outputs[0].shape.clone(),
        op_type: node.op_type.clone(),
        node_name: node.name.clone(),
        node_inputs: node.inputs.clone(),
        attrs: node.attrs.clone(),
        calib_num: calib.shape[0],
        calib_method: "minmax".into(),
    };
    let reference = match decode_linear(target, &src) {
        Ok(r) => r,
        Err(e) => match e.downcast_ref::<TargetError>() {
            Some(TargetError::Unsupported { .. }) => return Ok(res),
            _ => return Err(e),
        },
    };
    let data = LinearData { q: &reference.q, scale: &reference.scale, bias: &reference.bias, inv: reference.inv, off: reference.off };
    if target.compile_linear(spec, &data).map(|g| g.own_lowering.is_some()).unwrap_or(false) {
        return Ok(res);
    }
    match emit_linear(target, &layer, &data, &Profile::dxcom()) {
        Ok(mut d) => {
            let out = d.to_bytes();
            res.emit_identical = Some(out == raw);
            if out != raw {
                let pos = out.iter().zip(&raw).position(|(a, b)| a != b).unwrap_or(out.len().min(raw.len()));
                res.first_diff = Some(format!("first difference at byte {pos} (sizes {} / {})", out.len(), raw.len()));
            }
        }
        Err(dxcc_emit::EmitError::Target(TargetError::Unsupported { .. })) => {}
        Err(e) => return Err(e.into()),
    }

    // Our quantizer from the float model.
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for &v in &calib.data {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    let iq = InputQuant::from_range(lo, hi)?;
    res.inv_off_equal = Some(iq.inv.to_bits() == reference.inv.to_bits() && iq.off.to_bits() == reference.off.to_bits());
    let qw = MinMax.quantize(&Matrix::new(n, k, weight.clone()), None)?;
    let (s, b) = fold_prefix(&qw.q, n, k, &qw.step, &iq, bias.as_deref());
    res.q_equal = frac_eq(&qw.q, &reference.q);
    res.scale_equal = frac_eq(&s, &reference.scale);
    res.bias_equal = frac_eq(&b, &reference.bias);
    if res.emit_identical.is_some() {
        let samples: Vec<Vec<f32>> = calib.data.chunks_exact(k).map(<[f32]>::to_vec).collect();
        let opts = dxcc_emit::Options { weights: &MinMax, profile: Profile::dxcom(), calib_method: "minmax".into() };
        let mut cal = dxcc_quant::MinMaxCalibrator::default();
        let (mut d, _) = dxcc_emit::compile_graph(target, &graph, &samples, &mut cal, &opts)?;
        res.end_to_end_identical = Some(d.to_bytes() == raw);
    }
    Ok(res)
}

/// A one-convolution case: the same three checks as for linear layers.
fn check_conv(target: &dyn Target, dir: &Path, graph: dxcc_ir::Graph, raw: &[u8], src: &Dxnn, mut res: CaseResult) -> Result<CaseResult> {
    let node = &graph.nodes[0];
    let Op::Conv2d { n, c, k, s, depthwise, weight, bias } = &node.op else { unreachable!() };
    let input = &graph.inputs[0];
    if input.shape.len() != 4 {
        return Ok(res);
    }
    let spec = dxcc_target::ConvSpec { c: *c, n: *n, h: input.shape[2], w: input.shape[3], k: *k, s: *s, depthwise: *depthwise };
    let npu = target.npu_name();
    let section = |name: &str| src.section(&["compiled_data", npu, "npu_0", name]).map(<[u8]>::to_vec);
    let (Some(rmap), Some(wsec)) = (section("rmap"), section("weight")) else { return Ok(res) };
    let (q, scale, b) = match target.unpack_conv(spec, &wsec) {
        Ok(t) => t,
        Err(TargetError::Unsupported { .. }) => return Ok(res),
        Err(e) => return Err(e.into()),
    };
    let width = if *depthwise { k * k } else { c * k * k };
    let lspec = LinearSpec { k: width, n: *n, flat_input: false };
    let (inv, off) = target.input_constants(lspec, &rmap)?;
    let calib = npy::read(dir.join("calib.npy"))?;
    let meta = dxcc_emit::LayerMeta {
        input_name: input.name.clone(),
        output_name: graph.outputs[0].name.clone(),
        input_shape: input.shape.clone(),
        output_shape: graph.outputs[0].shape.clone(),
        op_type: node.op_type.clone(),
        node_name: node.name.clone(),
        node_inputs: node.inputs.clone(),
        attrs: node.attrs.clone(),
        calib_num: calib.shape[0],
        calib_method: "minmax".into(),
    };
    let data = dxcc_target::ConvData { q: &q, scale: &scale, bias: &b, inv, off };
    match dxcc_emit::emit_conv(target, spec, &meta, &data, &Profile::dxcom()) {
        Ok(mut d) => {
            let out = d.to_bytes();
            res.emit_identical = Some(out == raw);
            if out != raw {
                let pos = out.iter().zip(raw).position(|(a, b)| a != b).unwrap_or(out.len().min(raw.len()));
                res.first_diff = Some(format!("first difference at byte {pos} (sizes {} / {})", out.len(), raw.len()));
            }
        }
        Err(dxcc_emit::EmitError::Target(TargetError::Unsupported { .. })) => return Ok(res),
        Err(e) => return Err(e.into()),
    }
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for &v in &calib.data {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    let iq = InputQuant::from_range(lo, hi)?;
    res.inv_off_equal = Some(iq.inv.to_bits() == inv.to_bits() && iq.off.to_bits() == off.to_bits());
    let qw = MinMax.quantize(&Matrix::new(*n, width, weight.clone()), None)?;
    let (s2, b2) = fold_prefix(&qw.q, *n, width, &qw.step, &iq, bias.as_deref());
    res.q_equal = frac_eq(&qw.q, &q);
    res.scale_equal = frac_eq(&s2, &scale);
    res.bias_equal = frac_eq(&b2, &b);
    let per = calib.data.len() / calib.shape[0];
    let samples: Vec<Vec<f32>> = calib.data.chunks_exact(per).map(<[f32]>::to_vec).collect();
    let opts = dxcc_emit::Options { weights: &MinMax, profile: Profile::dxcom(), calib_method: "minmax".into() };
    let mut cal = dxcc_quant::MinMaxCalibrator::default();
    let (mut d, _) = dxcc_emit::compile_graph(target, &graph, &samples, &mut cal, &opts)?;
    res.end_to_end_identical = Some(d.to_bytes() == raw);
    Ok(res)
}

pub fn check_dir(target: &dyn Target, root: &Path) -> Result<Vec<CaseResult>> {
    let mut dirs: Vec<_> =
        std::fs::read_dir(root)?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.join("m.dxnn").exists()).collect();
    dirs.sort();
    dirs.iter().map(|d| check_case(target, d).with_context(|| d.display().to_string())).collect()
}
