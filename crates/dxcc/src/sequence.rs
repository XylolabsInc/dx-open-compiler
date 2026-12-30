// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

//! Rank-three ONNX blocks. The native rows of the temporal convolution
//! emitter are already time-major. No host transpose or reshape is needed.

use crate::npy;
use anyhow::{Context, Result, bail, ensure};
use dxcc_calib::FloatModel;
use dxcc_ir::{Attr, Data, FoldAddBias, Graph, LowerLinear, Node, Op, Pass, Value};
use dxcc_onnx::proto::{TypeValue, data_type};
use dxcc_quant::numerics::{InputQuant, fold_prefix, r15, weight_step};
use dxcc_quant::{Matrix, MinMax, WeightQuantizer};
use dxcc_target::m1a_cnn::{self, Attention, CnnGraph, Conv, Head, Image, Op as Step};
use dxcc_target::m1a_conv::ConvAct;
use dxcc_target::{ConvSpec, NpuGraph};
use std::collections::BTreeSet;
use std::path::Path;

fn image(t: usize, c: usize) -> Image {
    Image { h: 1, w: t, c, ..Default::default() }
}

fn range(data: &[f32], lo: &mut f32, hi: &mut f32) -> Result<()> {
    for &v in data {
        ensure!(v.is_finite(), "non-finite calibration value");
        *lo = lo.min(v);
        *hi = hi.max(v);
    }
    Ok(())
}

fn producer<'a>(g: &'a Graph, value: &str, op: &str, arity: usize) -> Result<&'a Node> {
    let n = &g.nodes[g.producer(value).with_context(|| format!("missing producer of {value}"))?];
    ensure!(n.domain.is_empty() && n.op_type == op && n.inputs.len() == arity, "expected {op} producing {value}");
    Ok(n)
}

fn projection<'a>(g: &'a Graph, value: &str, k: usize, n: usize) -> Result<&'a Node> {
    let a = producer(g, value, "MatMul", 2)?;
    let Op::Linear { k: ki, n: no, weight, bias } = &a.op else {
        bail!("expected a constant [{k},{n}] matrix for {value}");
    };
    ensure!((*ki, *no) == (k, n), "expected a constant [{k},{n}] matrix for {value}");
    ensure!(weight.iter().chain(bias.iter().flatten()).all(|x| x.is_finite()), "{value}: projection weights and bias must be finite");
    Ok(a)
}

fn project(cnn: &mut CnnGraph, a: &Node, x: usize, iq: &InputQuant, steps: Option<&[f32]>, act: ConvAct) -> Result<usize> {
    let Op::Linear { n, k, weight, bias } = &a.op else { unreachable!() };
    let (n, k) = (*n, *k);
    let w = MinMax.quantize(&Matrix::new(n, k, weight.clone()), None)?;
    let (mut scale, mut bias) = fold_prefix(&w.q, n, k, &w.step, iq, bias.as_deref());
    if let Some(steps) = steps {
        for i in 0..n {
            scale[i] = r15(scale[i] / steps[i / 64]);
            bias[i] = r15(bias[i] / steps[i / 64]);
        }
    }
    ensure!(scale.iter().chain(&bias).all(|x| x.is_finite()), "{}: quantized projection scale and bias must be finite", a.outputs[0]);
    let t = cnn.images[x].w;
    let y = cnn.images.len();
    let int8_out = steps.is_some() || !matches!(act, ConvAct::None);
    cnn.images.push(Image { fp32: !int8_out, ..image(t, n) });
    cnn.ops.push(Step::Conv(Box::new(Conv {
        x,
        y,
        spec: ConvSpec { h: 1, w: t, c: k, n, k: 1, s: 1, depthwise: false },
        q: w.q,
        scale,
        bias,
        act,
        residual: None,
        post_add: false,
        int8_out,
        gap: false,
    })));
    Ok(y)
}

fn reshape<'a>(g: &'a Graph, y: &str, shape: &[i64]) -> Result<&'a str> {
    let n = producer(g, y, "Reshape", 2)?;
    ensure!(g.konst(&n.inputs[1]).and_then(|a| a.to_i64()).as_deref() == Some(shape), "expected reshape to {shape:?} at {y}");
    Ok(&n.inputs[0])
}

fn transpose<'a>(g: &'a Graph, y: &str, perm: &[i64]) -> Result<&'a str> {
    let n = producer(g, y, "Transpose", 1)?;
    ensure!(n.ints("perm") == Some(perm), "expected permutation {perm:?} at {y}");
    Ok(&n.inputs[0])
}

/// Follow edges from the output, independent of projection order or value names.
fn attention(g: &Graph, model: &Path, data: &[f32], cnn: &mut CnnGraph, iq: &InputQuant) -> Result<()> {
    let (x, y) = (&g.inputs[0], &g.outputs[0]);
    let (t, c) = (x.shape[1], x.shape[2]);
    let count = c / 64;
    ensure!(x.shape == y.shape && matches!(t, 189 | 1500) && count <= 64, "attention needs 189 or 1500 frames and 1..64 heads of width 64");
    let out = projection(g, &y.name, c, c)?;
    let merged = &out.inputs[0];
    let reorder = [0, 2, 1, 3];
    let attended = transpose(g, reshape(g, merged, &[1, t as i64, c as i64])?, &reorder)?;
    let av = producer(g, attended, "MatMul", 2)?;
    let prob = producer(g, &av.inputs[0], "Softmax", 1)?;
    ensure!(matches!(prob.int("axis").unwrap_or(if g.opset >= 13 { -1 } else { 1 }), -1 | 3), "Softmax must reduce the key axis");
    let scaled = producer(g, &prob.inputs[0], "Mul", 2)?;
    let i = scaled
        .inputs
        .iter()
        .position(|v| g.konst(v).and_then(|a| a.scalar_f32()) == Some(0.125))
        .context("expected attention scale 1/sqrt(64)")?;
    let qk = producer(g, &scaled.inputs[1 - i], "MatMul", 2)?;
    let split = |v: &str, perm: &[i64]| -> Result<&Node> {
        let a = reshape(g, transpose(g, v, perm)?, &[1, t as i64, count as i64, 64])?;
        let p = projection(g, a, c, c)?;
        ensure!(p.inputs[0] == x.name, "projection {a} must read the sequence input");
        Ok(p)
    };
    let mut projections = [split(&qk.inputs[0], &reorder)?, split(&qk.inputs[1], &[0, 2, 3, 1])?, split(&av.inputs[1], &reorder)?];
    // In float, each Softmax row sums to one. In INT8 many small
    // probabilities round to zero. Move V's constant component through the
    // weighted sum exactly, so this lost mass cannot attenuate it.
    let mut v = projections[2].clone();
    let mut output = out.clone();
    let mut mean = vec![0.; c];
    for row in data.chunks_exact(c) {
        for (m, &z) in mean.iter_mut().zip(row) {
            *m += z as f64;
        }
    }
    let mut center = vec![0.; c];
    if let Op::Linear { weight, bias, .. } = &mut v.op {
        let b = bias.get_or_insert_with(|| vec![0.; c]);
        for (i, w) in weight.chunks_exact(c).enumerate() {
            let offset = (w.iter().zip(&mean).map(|(&a, &x)| a as f64 * x).sum::<f64>() / (data.len() / c) as f64) as f32;
            center[i] = b[i] + offset;
            b[i] = -offset;
        }
    }
    if let Op::Linear { weight, bias, .. } = &mut output.op {
        let b = bias.get_or_insert_with(|| vec![0.; c]);
        for (i, w) in weight.chunks_exact(c).enumerate() {
            b[i] += w.iter().zip(&center).map(|(&a, &x)| a * x).sum::<f32>();
        }
    }
    projections[2] = &v;
    let mut captures = projections.map(|a| a.outputs[0].clone()).to_vec();
    captures.extend([prob.outputs[0].clone(), merged.clone()]);
    let fm = FloatModel::load(model, &x.shape, &captures)?;
    let mut maxima = vec![vec![0f32; count]; 4];
    let (mut lo, mut hi) = (0., 0.);
    for sample in data.chunks_exact(t * c) {
        let mut values = fm.run(sample)?;
        for index in [3, 5] {
            for (v, &offset) in values[index].iter_mut().zip(center.iter().cycle()) {
                *v -= offset;
            }
        }
        for (a, peaks) in maxima.iter_mut().enumerate() {
            let block = if a == 3 { t * t } else { 64 };
            let v = &values[1 + a];
            ensure!(v.len() == if a == 3 { count * t * t } else { t * c }, "unexpected calibration shape for {}", captures[a]);
            for (i, part) in v.chunks_exact(block).enumerate() {
                let peak = &mut peaks[i % count];
                for &z in part {
                    ensure!(z.is_finite(), "non-finite calibration value");
                    *peak = peak.max(z.abs());
                }
            }
        }
        range(&values[5], &mut lo, &mut hi)?;
    }
    let steps: Vec<Vec<f32>> = maxima.into_iter().map(|v| v.into_iter().map(weight_step).collect()).collect();
    // Leave headroom for held-out rows. The maximum of a centered
    // weighted sum varies more between samples than projection peaks.
    let context = weight_step(1.25 * hi.max(-lo));
    let mut ids = [0; 3];
    for (j, a) in projections.iter().enumerate() {
        ids[j] = project(cnn, a, 0, iq, Some(&steps[j]), ConvAct::None)?;
    }
    let heads = (0..count)
        .map(|j| Head {
            score: r15(steps[0][j] * steps[1][j] * 0.125),
            probability_inv: r15(1. / steps[3][j]),
            value: r15(steps[3][j] * steps[2][j] / context),
        })
        .collect();
    let y = cnn.images.len();
    cnn.images.push(image(t, c));
    cnn.ops.push(Step::Attention(Attention { q: ids[0], k: ids[1], v: ids[2], y, heads }));
    project(cnn, &output, y, &InputQuant::from_constants(1. / context, 0.), None, ConvAct::None)?;
    Ok(())
}

fn mlp(g: &Graph, model: &Path, data: &[f32], cnn: &mut CnnGraph, iq: &InputQuant) -> Result<()> {
    let (x, y) = (&g.inputs[0], &g.outputs[0]);
    let (t, c) = (x.shape[1], x.shape[2]);
    let last = producer(g, &y.name, "MatMul", 2)?;
    let Op::Linear { k: hidden, .. } = last.op else { bail!("expected a constant second projection") };
    ensure!(hidden > 0 && hidden.is_multiple_of(64), "MLP hidden width must be a multiple of 64");
    let last = projection(g, &y.name, hidden, y.shape[2])?;
    let gelu = producer(g, &last.inputs[0], "Gelu", 1)?;
    if let Some(method) = gelu.attrs.get("approximate") {
        ensure!(matches!(method,Attr::Str(s) if s=="none"), "expected exact GELU");
    }
    let first = projection(g, &gelu.inputs[0], c, hidden)?;
    ensure!(first.inputs[0] == x.name, "FC1 must read the sequence input");
    let captures = [first.outputs[0].clone(), gelu.outputs[0].clone()];
    let fm = FloatModel::load(model, &x.shape, &captures)?;
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut post_lo, mut post_hi) = (lo, hi);
    for sample in data.chunks_exact(t * c) {
        let values = fm.run(sample)?;
        range(&values[1], &mut lo, &mut hi)?;
        range(&values[2], &mut post_lo, &mut post_hi)?;
    }
    let mid = InputQuant::from_range(post_lo, post_hi)?;
    let table = crate::cnn::gelu_table(lo, hi, &mid);
    let id = project(cnn, first, 0, iq, None, ConvAct::Table(table))?;
    project(cnn, last, id, &mid, None, ConvAct::None)?;
    Ok(())
}

fn load(model: &Path) -> Result<Graph> {
    let model = dxcc_onnx::decode_model(&std::fs::read(model)?)?;
    let raw = model.graph.as_ref().context("model has no graph")?;
    let g = dxcc_onnx::from_model(&model)?;
    for value in raw.input.iter().filter(|v| !g.consts.contains_key(v.name.as_deref().unwrap_or_default())).chain(&raw.output) {
        let name = value.name.as_deref().unwrap_or_default();
        ensure!(!name.is_empty(), "sequence tensors must be named");
        let ty = value.r#type.as_ref().and_then(|t| t.value.as_ref());
        ensure!(
            matches!(ty, Some(TypeValue::TensorType(t)) if t.elem_type == Some(data_type::FLOAT)),
            "{name}: sequence tensors must be FP32"
        );
    }
    // The general ONNX importer also converts DOUBLE tensors to Data::F32.
    let non_fp32: BTreeSet<_> = raw
        .initializer
        .iter()
        .filter(|t| t.data_type != Some(data_type::FLOAT))
        .filter_map(|t| t.name.as_deref())
        .chain(raw.node.iter().filter_map(|n| {
            if n.op_type.as_deref() != Some("Constant") || !matches!(n.domain.as_deref(), None | Some("")) {
                return None;
            }
            let t = n.attribute.iter().find_map(|a| a.t.as_ref())?;
            (t.data_type != Some(data_type::FLOAT)).then_some(n.output.first()?.as_str())
        }))
        .collect();
    for n in &g.nodes {
        ensure!(n.outputs.len() == 1 && !n.inputs.is_empty(), "unsupported sequence node {}", n.name);
        if n.is("MatMul") || n.is("Add") {
            for name in &n.inputs {
                let Some(v) = g.konst(name) else { continue };
                ensure!(
                    matches!(&v.data, Data::F32(_)) && !non_fp32.contains(name.as_str()),
                    "{name}: sequence weights and biases must be FP32"
                );
                if n.is("Add") {
                    ensure!(v.shape.len() <= 3 && v.shape.iter().rev().skip(1).all(|&d| d == 1), "expected a channel bias");
                }
            }
        }
    }
    Ok(g)
}

/// Compile a static sequence block, retaining both logical and encoded shapes.
pub fn compile(model: &Path, calib: &Path) -> Result<(NpuGraph, Value, Value)> {
    let mut g = load(model)?;
    ensure!(g.inputs.len() == 1 && g.outputs.len() == 1, "expected one sequence input and output");
    let (x, y) = (g.inputs[0].clone(), g.outputs[0].clone());
    for v in [&x, &y] {
        ensure!(
            matches!(&v.shape[..],[1,t,c] if *t>0 && *c>0 && c.is_multiple_of(64)),
            "{} must be [1,T,C] with C a multiple of 64",
            v.name
        );
    }
    let (t, c) = (x.shape[1], x.shape[2]);
    ensure!(y.shape[1] == t, "sequence length changed");
    LowerLinear.run(&mut g)?;
    FoldAddBias.run(&mut g)?;
    let a = npy::read(calib)?;
    ensure!(matches!(&a.shape[..],[n,rows,channels] if *n>0 && (*rows,*channels)==(t,c)), "calibration must be [N,{t},{c}]");
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    range(&a.data, &mut lo, &mut hi)?;
    let iq = InputQuant::from_range(lo, hi)?;
    let mut cnn = CnnGraph {
        images: vec![image(t, c)],
        ops: vec![],
        inv: iq.inv,
        off: iq.off,
        rgb: false,
        bytes_in: false,
        resident: false,
        im2col: None,
        outputs: vec![],
    };
    let encoded = match g.nodes.len() {
        16 => {
            attention(&g, model, &a.data, &mut cnn, &iq)?;
            "%513"
        }
        3 => {
            mlp(&g, model, &a.data, &mut cnn, &iq)?;
            "%31"
        }
        1 => {
            // Grouped cross K/V arrives as one [C,2*layers*C] matrix.
            // Preserve the exporter's order within each time row.
            let a = projection(&g, &y.name, c, y.shape[2])?;
            ensure!(a.inputs[0] == x.name, "projection must read the sequence input");
            project(&mut cnn, a, 0, &iq, None, ConvAct::None)?;
            "%9"
        }
        _ => bail!("expected self-attention, a GELU MLP or a sequence projection"),
    };
    let mut graph = m1a_cnn::compile(&cnn)?;
    graph.output.name_encoded = encoded;
    for (layout, value) in [(&mut graph.input, &x), (&mut graph.output, &y)] {
        layout.shape_encoded = value.shape.clone();
        layout.transpose = None;
        layout.align_unit = 64;
    }
    Ok((graph, x, y))
}
