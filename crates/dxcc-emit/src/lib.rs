// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! From IR to a DXNN v9 file: quantize, lower with a target, write the container and metadata.
//!
//! * [`emit_linear`] writes one linear layer from already-quantized tensors (also used to check
//!   byte identity against reference compiles).
//! * [`compile_graph`] runs rewrite passes, calibration and a weight quantizer first.
//! * [`TemplateCache`] keeps command streams per (target, shape) so many layers of the same shape
//!   are built once and only their weights and input constants change.

pub mod meta;

use dxcc_container::{Dxnn, Kind};
use dxcc_ir::{Attr, FoldAddBias, FoldMulScale, Graph, LowerConv, LowerLinear, Op, Pass, run_passes};
use dxcc_onnx::{VisNode, VisProfile, vis_model};
use dxcc_quant::numerics::{InputQuant, fold_prefix};
use dxcc_quant::{ActivationCalibrator, GridDecision, InputGridPolicy, Matrix, MinMax, WeightQuantizer};
use dxcc_target::{ConvData, ConvSpec, LinearData, LinearSpec, NpuGraph, Target, TargetError};
pub use meta::Profile;
use serde_json::json;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

pub const GRAPH: &str = "npu_0";

#[derive(Debug, thiserror::Error)]
pub enum EmitError {
    #[error(transparent)]
    Target(#[from] TargetError),
    #[error(transparent)]
    Quant(#[from] dxcc_quant::QuantError),
    #[error(transparent)]
    Pass(#[from] dxcc_ir::PassError),
    #[error("{0}")]
    Graph(String),
}

/// Everything about one linear layer that ends up in the file besides its tensors.
#[derive(Clone, Debug)]
pub struct LinearLayer {
    pub spec: LinearSpec,
    pub input_name: String,
    pub output_name: String,
    pub input_shape: Vec<usize>,
    pub output_shape: Vec<usize>,
    /// Source op for the visualization model: op type, node name, inputs and attributes.
    pub op_type: String,
    pub node_name: String,
    pub node_inputs: Vec<String>,
    pub attrs: BTreeMap<String, Attr>,
    pub calib_num: usize,
    pub calib_method: String,
}

/// What the file records about a layer besides its tensors (any op).
#[derive(Clone, Debug)]
pub struct LayerMeta {
    pub input_name: String,
    pub output_name: String,
    pub input_shape: Vec<usize>,
    pub output_shape: Vec<usize>,
    pub op_type: String,
    pub node_name: String,
    pub node_inputs: Vec<String>,
    pub attrs: BTreeMap<String, Attr>,
    pub calib_num: usize,
    pub calib_method: String,
}

impl LinearLayer {
    pub fn meta(&self) -> LayerMeta {
        LayerMeta {
            input_name: self.input_name.clone(),
            output_name: self.output_name.clone(),
            input_shape: self.input_shape.clone(),
            output_shape: self.output_shape.clone(),
            op_type: self.op_type.clone(),
            node_name: self.node_name.clone(),
            node_inputs: self.node_inputs.clone(),
            attrs: self.attrs.clone(),
            calib_num: self.calib_num,
            calib_method: self.calib_method.clone(),
        }
    }
}

/// Write the container for one compiled NPU graph.
pub fn assemble(target: &dyn Target, layer: &LayerMeta, g: &NpuGraph, profile: &Profile) -> Dxnn {
    let hw = target.hw_config();
    let mut d = Dxnn::new(json!({"chip_version": hw.chip_version, "mac": hw.mac, "is_unsigned": hw.is_unsigned}));
    let npu = target.npu_name();
    // Header order of the descriptors, then payload order of the bytes.
    d.set_section(&["merged_model"], Kind::Bytes, vec![]);
    d.set_object(&["npu_models"]);
    d.set_object(&["cpu_models"]);
    d.set_section(&["graph_info"], Kind::Str, vec![]);
    d.set_section(&["compile_config"], Kind::Str, vec![]);
    for (k, kind) in [("rmap", Kind::Bytes), ("weight", Kind::Bytes), ("rmap_info", Kind::Str)] {
        d.set_section(&["compiled_data", npu, GRAPH, k], kind, vec![]);
    }
    d.set_section(&["vis_npu_models", GRAPH], Kind::Bytes, vec![]);
    d.set_object(&["vis_cpu_models"]);

    let mut attrs = layer.attrs.clone();
    if layer.op_type == "Conv" {
        attrs.entry("dilations".into()).or_insert(Attr::Ints(vec![1, 1]));
    }
    let node_name =
        if layer.node_name.is_empty() { format!("{}{}_0", profile.unnamed_node_prefix, layer.op_type) } else { layer.node_name.clone() };
    let vis = vis_model(
        &[VisNode {
            op_type: layer.op_type.clone(),
            name: node_name,
            inputs: layer.node_inputs.clone(),
            outputs: vec![layer.output_name.clone()],
            attrs,
        }],
        &[(&layer.input_name, &layer.input_shape)],
        &[(&layer.output_name, &layer.output_shape)],
        GRAPH,
        &VisProfile { ir_version: profile.vis_ir_version, producer_name: &profile.producer_name, opset: profile.vis_opset },
    );
    let info = meta::rmap_info(
        &meta::RmapInfo {
            npu,
            mac: target.mac_count(),
            layers: g.layers,
            commands: g.commands,
            memory: &g.memory,
            inputs: vec![(&layer.input_name, &layer.input_shape, &g.input)],
            outputs: vec![(&layer.output_name, &layer.output_shape, &g.output)],
            graph: GRAPH,
        },
        profile,
    );
    d.set_section(&["vis_npu_models", GRAPH], Kind::Bytes, vis);
    d.set_section(
        &["compile_config"],
        Kind::Str,
        meta::compile_config(&[(&layer.input_name, &layer.input_shape)], layer.calib_num, &layer.calib_method, profile),
    );
    d.set_section(&["graph_info"], Kind::Str, meta::graph_info(&[&layer.input_name], &[&layer.output_name], GRAPH));
    d.set_section(&["compiled_data", npu, GRAPH, "rmap"], Kind::Bytes, g.rmap.clone());
    d.set_section(&["compiled_data", npu, GRAPH, "weight"], Kind::Bytes, g.weight.clone());
    d.set_section(&["compiled_data", npu, GRAPH, "rmap_info"], Kind::Str, info);
    d
}

/// One linear layer from already-quantized tensors.
pub fn emit_linear(target: &dyn Target, layer: &LinearLayer, data: &LinearData, profile: &Profile) -> Result<Dxnn, EmitError> {
    let g = target.compile_linear(layer.spec, data)?;
    Ok(assemble(target, &layer.meta(), &g, profile))
}

/// Command-stream templates keyed by (target, shape): build once, then patch input constants and
/// pack weights per layer.
#[derive(Default)]
pub struct TemplateCache {
    map: Mutex<HashMap<(&'static str, LinearSpec), Arc<NpuGraph>>>,
}

impl TemplateCache {
    pub fn len(&self) -> usize {
        self.map.lock().unwrap().len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The compiled graph for these tensors, reusing the shape's command stream when cached.
    pub fn compile(&self, target: &dyn Target, spec: LinearSpec, data: &LinearData) -> Result<NpuGraph, EmitError> {
        let key = (target.name(), spec);
        let cached = self.map.lock().unwrap().get(&key).cloned();
        let template = match cached {
            Some(t) => t,
            None => {
                let g = Arc::new(target.compile_linear(spec, data)?);
                self.map.lock().unwrap().insert(key, g.clone());
                return Ok((*g).clone());
            }
        };
        let mut g = (*template).clone();
        target.patch_input_constants(spec, &mut g.rmap, data.inv, data.off)?;
        g.weight = target.pack_linear(spec, data)?;
        Ok(g)
    }
}

// ----------------------------------------------------------------------------- full pipeline
pub struct Options<'a> {
    pub weights: &'a dyn WeightQuantizer,
    pub profile: Profile,
    pub calib_method: String,
    pub input_grid: InputGridPolicy,
}

impl Default for Options<'_> {
    fn default() -> Self {
        Self { weights: &MinMax, profile: Profile::default(), calib_method: "minmax".into(), input_grid: InputGridPolicy::Calibrated }
    }
}

/// What the quantizer decided, for reports and host simulation.
#[derive(Clone, Debug)]
pub struct Quantized {
    pub spec: LinearSpec,
    pub q: Vec<i8>,
    pub step: Vec<f64>,
    pub scale: Vec<f32>,
    pub bias: Vec<f32>,
    pub iq: InputQuant,
    pub range: (f32, f32),
    pub grid: GridDecision,
}

/// Rewrites, lowering to `Linear` and the folds after it.
pub fn prepare(g: &mut Graph) -> Result<Vec<String>, EmitError> {
    let mut passes: Vec<&dyn Pass> = dxcc_ir::rewrite::all().to_vec();
    passes.extend([&LowerLinear as &dyn Pass, &LowerConv]);
    let mut applied = run_passes(g, &passes)?;
    // the folds feed each other (Linear -> Add -> Mul): repeat them until nothing changes
    loop {
        let folded = run_passes(g, &[&FoldMulScale, &FoldAddBias])?;
        if folded.is_empty() {
            return Ok(applied);
        }
        applied.extend(folded);
    }
}

/// Raw graph inputs use the calibrated interval in the original activation units.
fn calibrated_grid(
    samples: &[Vec<f32>],
    calibrator: &dyn ActivationCalibrator,
    policy: InputGridPolicy,
) -> Result<GridDecision, EmitError> {
    let range = calibrator.range().ok_or_else(|| EmitError::Graph("no calibration samples".into()))?;
    Ok(GridDecision::from_rows(samples, policy, false, Some(range))?)
}

/// Compile one linear layer or convolution with one raw input tensor per calibration sample.
pub fn compile_graph(
    target: &dyn Target,
    graph: &Graph,
    samples: &[Vec<f32>],
    calibrator: &mut dyn ActivationCalibrator,
    opts: &Options,
) -> Result<(Dxnn, Quantized), EmitError> {
    let mut g = graph.clone();
    prepare(&mut g)?;
    if g.nodes.len() != 1 || g.inputs.len() != 1 || g.outputs.len() != 1 {
        return Err(EmitError::Graph(format!("phase 1 compiles one Linear with one input and one output; got {} nodes", g.nodes.len())));
    }
    let node = &g.nodes[0];
    if let Op::Conv2d { .. } = &node.op {
        return compile_conv(target, &g, samples, calibrator, opts);
    }
    let Op::Linear { n, k, weight, bias } = &node.op else {
        return Err(EmitError::Graph(format!("op {:?} is not lowered yet", node.op_type)));
    };
    let (n, k) = (*n, *k);
    let input = &g.inputs[0];
    let flat_input = input.shape.len() == 2;
    let in_width: usize = input.shape.iter().product();
    if in_width != k || node.inputs.first() != Some(&input.name) {
        return Err(EmitError::Graph("the Linear must read the graph input directly".into()));
    }
    let x = {
        let mut data = Vec::with_capacity(samples.len() * k);
        for s in samples {
            if s.len() != k {
                return Err(EmitError::Graph(format!("calibration sample of {} values, input has {k}", s.len())));
            }
            calibrator.observe(s);
            data.extend_from_slice(s);
        }
        Matrix::new(samples.len(), k, data)
    };
    let grid = calibrated_grid(samples, calibrator, opts.input_grid)?;
    let iq = grid.iq;
    let w = Matrix::new(n, k, weight.clone());
    let qw = opts.weights.quantize(&w, Some(&x))?;
    let (scale, bprefix) = fold_prefix(&qw.q, n, k, &qw.step, &iq, bias.as_deref());
    let spec = LinearSpec { k, n, flat_input };
    let layer = LinearLayer {
        spec,
        input_name: input.name.clone(),
        output_name: g.outputs[0].name.clone(),
        input_shape: input.shape.clone(),
        output_shape: g.outputs[0].shape.clone(),
        op_type: node.op_type.clone(),
        node_name: node.name.clone(),
        node_inputs: node.inputs.clone(),
        attrs: node.attrs.clone(),
        calib_num: samples.len(),
        calib_method: opts.calib_method.clone(),
    };
    let data = LinearData { q: &qw.q, scale: &scale, bias: &bprefix, inv: iq.inv, off: iq.off };
    let d = emit_linear(target, &layer, &data, &opts.profile)?;
    Ok((d, Quantized { spec, q: qw.q, step: qw.step, scale, bias: bprefix, iq, range: grid.range, grid }))
}

/// One convolution from already-quantized tensors.
pub fn emit_conv(target: &dyn Target, spec: ConvSpec, meta: &LayerMeta, data: &ConvData, profile: &Profile) -> Result<Dxnn, EmitError> {
    let g = target.compile_conv(spec, data)?;
    Ok(assemble(target, meta, &g, profile))
}

/// One convolution reading the graph input (after `prepare`).
fn compile_conv(
    target: &dyn Target,
    g: &Graph,
    samples: &[Vec<f32>],
    calibrator: &mut dyn ActivationCalibrator,
    opts: &Options,
) -> Result<(Dxnn, Quantized), EmitError> {
    let node = &g.nodes[0];
    let Op::Conv2d { n, c, k, s, depthwise, weight, bias } = &node.op else { unreachable!() };
    let input = &g.inputs[0];
    if input.shape.len() != 4 || input.shape[1] != *c || node.inputs.first() != Some(&input.name) {
        return Err(EmitError::Graph("the convolution must read the [1, C, H, W] graph input directly".into()));
    }
    let spec = ConvSpec { c: *c, n: *n, h: input.shape[2], w: input.shape[3], k: *k, s: *s, depthwise: *depthwise };
    let width = if *depthwise { k * k } else { c * k * k };
    for x in samples {
        if x.len() != c * spec.h * spec.w {
            return Err(EmitError::Graph(format!("calibration sample of {} values, input has {}", x.len(), c * spec.h * spec.w)));
        }
        calibrator.observe(x);
    }
    let grid = calibrated_grid(samples, calibrator, opts.input_grid)?;
    let iq = grid.iq;
    let w = Matrix::new(*n, width, weight.clone());
    let qw = opts.weights.quantize(&w, None)?;
    let (scale, bprefix) = fold_prefix(&qw.q, *n, width, &qw.step, &iq, bias.as_deref());
    let data = ConvData { q: &qw.q, scale: &scale, bias: &bprefix, inv: iq.inv, off: iq.off };
    let graph = target.compile_conv(spec, &data)?;
    let meta = LayerMeta {
        input_name: input.name.clone(),
        output_name: g.outputs[0].name.clone(),
        input_shape: input.shape.clone(),
        output_shape: g.outputs[0].shape.clone(),
        op_type: node.op_type.clone(),
        node_name: node.name.clone(),
        node_inputs: node.inputs.clone(),
        attrs: node.attrs.clone(),
        calib_num: samples.len(),
        calib_method: opts.calib_method.clone(),
    };
    let d = assemble(target, &meta, &graph, &opts.profile);
    let lspec = LinearSpec { k: width, n: *n, flat_input: false };
    Ok((d, Quantized { spec: lspec, q: qw.q, step: qw.step, scale, bias: bprefix, iq, range: grid.range, grid }))
}

/// What the per-group quantizer chose, for the host side of a `plus` graph.
#[derive(Clone, Debug)]
pub struct HostScales {
    pub method: String,
    pub alpha: f32,
    pub clip: f32,
    /// per input channel: the host feeds (x * in_scale) / max|x * in_scale| for each token
    pub in_scale: Vec<f32>,
    /// the layer's own bias, added by the host after multiplying the device output by the gain
    pub bias: Option<Vec<f32>>,
}

/// A group compiled with the per-group quantizer.
#[derive(Debug)]
pub struct PlusCompiled {
    /// One file per output shard (one in all if unsharded).
    pub graphs: Vec<Dxnn>,
    pub host: HostScales,
    pub grid: GridDecision,
    /// INT8 rows [n x k], prefix scale and bias [n], input conversion constants.
    pub q: Vec<i8>,
    pub scale: Vec<f32>,
    pub bias: Vec<f32>,
    pub inv: f32,
    pub off: f32,
}

/// Compile a one-Linear graph with the per-group quantizer. The device graph expects inputs
/// already scaled by the host: xn = (x * in_scale) / max|x * in_scale| per token; its outputs
/// are multiplied by that per-token gain, and the layer bias added, on the host. With `shard`,
/// the outputs are split into graphs of at most that many channels that share one quantization
/// (for an LM head whose shards read the same input).
pub fn compile_graph_plus(
    target: &dyn Target,
    graph: &Graph,
    samples: &Matrix,
    method: dxcc_quant::plus::Method,
    profile: &Profile,
    shard: Option<usize>,
) -> Result<PlusCompiled, EmitError> {
    compile_graph_plus_with_grid(target, graph, samples, method, profile, shard, InputGridPolicy::Calibrated)
}

/// As [`compile_graph_plus`], selecting one input grid for all shards before fitting weights.
pub fn compile_graph_plus_with_grid(
    target: &dyn Target,
    graph: &Graph,
    samples: &Matrix,
    method: dxcc_quant::plus::Method,
    profile: &Profile,
    shard: Option<usize>,
    policy: InputGridPolicy,
) -> Result<PlusCompiled, EmitError> {
    let mut g = graph.clone();
    prepare(&mut g)?;
    if g.nodes.len() != 1 || g.inputs.len() != 1 || g.outputs.len() != 1 {
        return Err(EmitError::Graph(format!("phase 1 compiles one Linear with one input and one output; got {} nodes", g.nodes.len())));
    }
    let node = &g.nodes[0];
    let Op::Linear { n, k, weight, bias } = &node.op else {
        return Err(EmitError::Graph(format!("op {:?} is not lowered yet", node.op_type)));
    };
    let (n, k) = (*n, *k);
    let input = &g.inputs[0];
    if input.shape.iter().product::<usize>() != k || node.inputs.first() != Some(&input.name) {
        return Err(EmitError::Graph("the Linear must read the graph input directly".into()));
    }
    if samples.cols != k || samples.rows == 0 {
        return Err(EmitError::Graph(format!("calibration has {} x {} values, the input has {k} channels", samples.rows, samples.cols)));
    }
    let w = Matrix::new(n, k, weight.clone());
    let (r, grid) = dxcc_quant::plus::quantize_group_with_grid(samples, &w, method, policy)?;
    let iq = grid.iq;
    let (scale, bprefix) = r.prefix(k, iq.inv, grid.reconstruction_offset());
    let flat = input.shape.len() == 2;
    let method_name = format!("{method:?}").to_lowercase();
    let size = shard.unwrap_or(n).max(1);
    let mut graphs = Vec::new();
    for start in (0..n).step_by(size) {
        let end = (start + size).min(n);
        let mut out_shape = g.outputs[0].shape.clone();
        let axis = if flat { out_shape.len() - 1 } else { 1 };
        out_shape[axis] = end - start;
        let spec = LinearSpec { k, n: end - start, flat_input: flat };
        let layer = LinearLayer {
            spec,
            input_name: input.name.clone(),
            output_name: g.outputs[0].name.clone(),
            input_shape: input.shape.clone(),
            output_shape: out_shape,
            op_type: node.op_type.clone(),
            node_name: node.name.clone(),
            node_inputs: node.inputs.clone(),
            attrs: node.attrs.clone(),
            calib_num: samples.rows,
            calib_method: method_name.clone(),
        };
        let ld =
            LinearData { q: &r.q[start * k..end * k], scale: &scale[start..end], bias: &bprefix[start..end], inv: iq.inv, off: iq.off };
        graphs.push(emit_linear(target, &layer, &ld, profile)?);
    }
    let host = HostScales { method: method_name, alpha: r.alpha, clip: r.clip, in_scale: r.in_scale, bias: bias.clone() };
    Ok(PlusCompiled { graphs, host, grid, q: r.q, scale, bias: bprefix, inv: iq.inv, off: iq.off })
}

#[cfg(test)]
mod tests {
    use super::*;
    use dxcc_ir::{Node, Tensor, Value};
    use dxcc_quant::MinMaxCalibrator;

    #[test]
    fn folds_run_to_a_fixed_point() {
        // Linear -> Add -> Mul: the Mul only becomes foldable after the Add is folded
        let mut g = Graph::default();
        g.inputs.push(Value { name: "x".into(), shape: vec![1, 2] });
        g.outputs.push(Value { name: "y".into(), shape: vec![1, 2] });
        g.consts.insert("w".into(), Tensor::f32(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]));
        g.consts.insert("b".into(), Tensor::f32(vec![2], vec![1.0, 2.0]));
        g.consts.insert("m".into(), Tensor::f32(vec![2], vec![3.0, 4.0]));
        g.nodes.push(Node::new("fc", "MatMul", &["x", "w"], &["h"]));
        g.nodes.push(Node::new("a", "Add", &["h", "b"], &["t"]));
        g.nodes.push(Node::new("m", "Mul", &["t", "m"], &["y"]));
        prepare(&mut g).unwrap();
        assert_eq!(g.nodes.len(), 1);
        match &g.nodes[0].op {
            Op::Linear { weight, bias, .. } => {
                assert_eq!(weight, &vec![3.0, 0.0, 0.0, 4.0]);
                assert_eq!(bias.as_deref(), Some(&[3.0, 8.0][..]));
            }
            op => panic!("{op:?}"),
        }
    }

    fn model(k: usize, n: usize, flat: bool) -> Graph {
        let w: Vec<f32> = (0..n * k).map(|i| ((i * 7919 % 2003) as f32 / 1001.0 - 1.0) / (k as f32).sqrt()).collect();
        dxcc_onnx::from_model(&dxcc_onnx::decode_model(&dxcc_onnx::linear_model(k, n, &w, None, flat, 18)).unwrap()).unwrap()
    }

    fn samples(k: usize) -> Vec<Vec<f32>> {
        (0..4).map(|s| (0..k).map(|i| (((i + 31 * s) % 200) as f32 / 100.0) - 1.0).collect()).collect()
    }

    #[test]
    fn compile_and_read_back() {
        let t = dxcc_target::by_name("M1A").unwrap();
        for (k, n, flat) in [(64, 64, false), (1024, 1024, false), (2048, 2048, true)] {
            let g = model(k, n, flat);
            let opts = Options::default();
            let (mut d, q) = compile_graph(t.as_ref(), &g, &samples(k), &mut MinMaxCalibrator::default(), &opts).unwrap();
            let raw = d.to_bytes();
            let back = Dxnn::from_bytes(&raw).unwrap();
            let rmap = back.section(&["compiled_data", "M1A_4K", GRAPH, "rmap"]).unwrap();
            let cmds = dxcc_command::decode(rmap).unwrap();
            assert!(cmds.iter().all(|c| c.checksum_ok()));
            let (q2, s2, b2) = t.unpack_linear(q.spec, back.section(&["compiled_data", "M1A_4K", GRAPH, "weight"]).unwrap()).unwrap();
            assert_eq!((q2, s2, b2), (q.q.clone(), q.scale.clone(), q.bias.clone()));
        }
    }

    #[test]
    fn raw_linear_and_convolution_share_the_calibrated_grid() {
        use dxcc_quant::InputGridKind;
        let t = dxcc_target::by_name("M1A").unwrap();
        let mut conv = Graph::default();
        conv.inputs.push(Value { name: "x".into(), shape: vec![1, 64, 8, 4] });
        conv.outputs.push(Value { name: "y".into(), shape: vec![1, 64, 4, 2] });
        let mut node = Node::new("conv", "Conv", &["x", "w"], &["y"]);
        node.op = Op::Conv2d { n: 64, c: 64, k: 3, s: 2, depthwise: false, weight: vec![1.0; 64 * 64 * 9], bias: None };
        conv.nodes.push(node);
        for g in [model(64, 64, true), conv] {
            let mut row = vec![0.0; g.inputs[0].shape.iter().product()];
            row[..2].copy_from_slice(&[-2.0, 9.0]);
            let samples = [row];
            for policy in [InputGridPolicy::Calibrated, InputGridPolicy::Auto] {
                let opts = Options { input_grid: policy, ..Default::default() };
                let (d, q) = compile_graph(t.as_ref(), &g, &samples, &mut MinMaxCalibrator::default(), &opts).unwrap();
                let rmap = d.section(&["compiled_data", t.npu_name(), GRAPH, "rmap"]).unwrap();
                assert_eq!(t.input_constants(q.spec, rmap).unwrap(), (q.iq.inv, q.iq.off));
                assert_eq!(q.grid.stats.row_max_max, 9.0);
                if policy == InputGridPolicy::Auto {
                    assert_eq!(q.grid.kind, InputGridKind::CalibratedZeroExact);
                    assert_eq!(q.iq, InputQuant::zero_exact_from_range(-2.0, 9.0).unwrap());
                    assert!(q.bias.iter().all(|&v| v == 0.0));
                } else {
                    assert_eq!(q.iq, InputQuant::from_range(-2.0, 9.0).unwrap());
                }
            }
        }
    }

    #[test]
    fn template_cache_matches_direct_compile() {
        let t = dxcc_target::by_name("M1A").unwrap();
        let cache = TemplateCache::default();
        let spec = LinearSpec { k: 576, n: 1152, flat_input: false };
        for seed in 0..3u32 {
            let q: Vec<i8> = (0..spec.n * spec.k).map(|i| ((i as u32 * 31 + seed * 7) % 255) as i8).collect();
            let s: Vec<f32> = (0..spec.n).map(|i| 1e-5 * (i as f32 + 1.0 + seed as f32)).collect();
            let b: Vec<f32> = (0..spec.n).map(|i| -(i as f32) * 1e-3).collect();
            let data = LinearData { q: &q, scale: &s, bias: &b, inv: 100.0 + seed as f32, off: -0.5 * seed as f32 };
            let direct = t.compile_linear(spec, &data).unwrap();
            let cached = cache.compile(t.as_ref(), spec, &data).unwrap();
            assert_eq!(direct.rmap, cached.rmap);
            assert_eq!(direct.weight, cached.weight);
        }
        assert_eq!(cache.len(), 1);
    }
}
