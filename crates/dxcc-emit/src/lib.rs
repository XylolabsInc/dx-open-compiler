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
use dxcc_ir::qdq::FoldConstantQuant;
use dxcc_ir::{Attr, FoldAddBias, FoldMulScale, Graph, LowerConv, LowerLinear, Op, Pass, run_passes};
use dxcc_onnx::{VisNode, VisProfile, vis_model};
use dxcc_quant::numerics::{InputQuant, fold_prefix};
use dxcc_quant::{ActivationCalibrator, Matrix, WeightQuantizer};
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
    assemble_owned(target, layer, g.clone(), profile)
}

/// Transfer the command stream and packed weights into the container.
pub fn assemble_owned(target: &dyn Target, layer: &LayerMeta, g: NpuGraph, profile: &Profile) -> Dxnn {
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
    d.set_section(&["compiled_data", npu, GRAPH, "rmap"], Kind::Bytes, g.rmap);
    d.set_section(&["compiled_data", npu, GRAPH, "weight"], Kind::Bytes, g.weight);
    d.set_section(&["compiled_data", npu, GRAPH, "rmap_info"], Kind::Str, info);
    d
}

/// One linear layer from already-quantized tensors.
pub fn emit_linear(target: &dyn Target, layer: &LinearLayer, data: &LinearData, profile: &Profile) -> Result<Dxnn, EmitError> {
    let g = target.compile_linear(layer.spec, data)?;
    Ok(assemble_owned(target, &layer.meta(), g, profile))
}

/// Independent of output sharding. Each shard gets one device graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KSplit {
    Auto,
    Count(u8),
}

impl KSplit {
    pub fn chunks(self, k: usize) -> usize {
        match self {
            Self::Auto => dxcc_target::m1a_graph::auto_k_split(k),
            Self::Count(n) => usize::from(n),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LinearOptions {
    pub k_split: KSplit,
    pub prefill_seq: Option<usize>,
}

impl Default for LinearOptions {
    fn default() -> Self {
        Self { k_split: KSplit::Count(1), prefill_seq: None }
    }
}

impl LinearOptions {
    fn prepare(self, graph: &Graph) -> Result<Graph, EmitError> {
        let mut g = graph.clone();
        // Quantize one K-wide row, whether the source is a decode projection
        // or already a [1,K,1,S] pointwise convolution. LowerLinear expects
        // a single spatial position. Restore the requested S when emitting.
        if let Some(seq) = self.prefill_seq {
            if !(1..=128).contains(&seq) {
                return Err(EmitError::Graph("prefill sequence must be in 1..=128".into()));
            }
            for v in g.inputs.iter_mut().chain(&mut g.outputs) {
                match v.shape.as_mut_slice() {
                    [1, _] => {}
                    [1, _, 1, s] if *s == 1 || *s == seq => *s = 1,
                    _ => return Err(EmitError::Graph(format!("prefill expects [1,C], [1,C,1,1] or [1,C,1,{seq}], got {:?}", v.shape))),
                }
            }
        }
        prepare(&mut g)?;
        Ok(g)
    }

    fn emit(self, target: &dyn Target, layer: &LinearLayer, data: &LinearData, profile: &Profile) -> Result<Dxnn, EmitError> {
        let spec = layer.spec;
        let chunks = self.k_split.chunks(spec.k);
        if chunks == 1 && self.prefill_seq.is_none() {
            return emit_linear(target, layer, data, profile);
        }
        if target.name() != "M1A" {
            return Err(EmitError::Graph(format!("K splitting and prefill are unavailable for {}", target.name())));
        }
        let mut meta = layer.meta();
        if let Some(seq) = self.prefill_seq {
            meta.input_shape = vec![1, spec.k, 1, seq];
            meta.output_shape = vec![1, spec.n, 1, seq];
            if meta.op_type != "Conv" {
                meta.op_type = "Conv".into();
                meta.attrs = BTreeMap::from([("kernel_shape".into(), Attr::Ints(vec![1, 1]))]);
            }
        }
        let graph = match (self.prefill_seq, chunks) {
            (Some(seq), 1) => dxcc_target::m1a::compile_linear_batched(spec, seq, data)?,
            _ => dxcc_target::m1a_graph::compile_projection(spec, self.prefill_seq, data, chunks)?,
        };
        Ok(assemble_owned(target, &meta, graph, profile))
    }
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
                let mut graph = target.compile_linear(spec, data)?;
                // Each hit packs its own weights. Keep only the command stream and layout.
                let weight = std::mem::take(&mut graph.weight);
                let template = Arc::new(graph.clone());
                graph.weight = weight;
                self.map.lock().unwrap().insert(key, template);
                return Ok(graph);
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
}

/// Compile a phase-1 graph: one Linear (after folding constant Add / Mul) reading the graph input.
/// `samples` are calibration values of the graph input, one Vec per sample.
/// Rewrites, lowering to `Linear` and the folds after it.
pub fn prepare(g: &mut Graph) -> Result<Vec<String>, EmitError> {
    let mut passes: Vec<&dyn Pass> = dxcc_ir::rewrite::all().to_vec();
    passes.extend([&FoldConstantQuant as &dyn Pass, &LowerLinear, &LowerConv]);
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

pub fn compile_graph(
    target: &dyn Target,
    graph: &Graph,
    samples: &[Vec<f32>],
    calibrator: &mut dyn ActivationCalibrator,
    opts: &Options,
) -> Result<(Dxnn, Quantized), EmitError> {
    compile_graph_with(target, graph, samples, calibrator, opts, LinearOptions::default())
}

pub fn compile_graph_with(
    target: &dyn Target,
    graph: &Graph,
    samples: &[Vec<f32>],
    calibrator: &mut dyn ActivationCalibrator,
    opts: &Options,
    linear: LinearOptions,
) -> Result<(Dxnn, Quantized), EmitError> {
    let mut g = linear.prepare(graph)?;
    if g.nodes.len() != 1 || g.inputs.len() != 1 || g.outputs.len() != 1 {
        return Err(EmitError::Graph(format!("phase 1 compiles one Linear with one input and one output; got {} nodes", g.nodes.len())));
    }
    let node = &mut g.nodes[0];
    if let Op::Conv2d { .. } = &node.op {
        if linear.prefill_seq.is_some() || linear.k_split != KSplit::Count(1) {
            return Err(EmitError::Graph("K splitting and prefill require a linear projection".into()));
        }
        return compile_conv(target, &mut g, samples, calibrator, opts);
    }
    let Op::Linear { n, k, weight, bias } = &mut node.op else {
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
    let range = calibrator.range().ok_or_else(|| EmitError::Graph("no calibration samples".into()))?;
    let iq = InputQuant::from_range(range.0, range.1)?;
    let qw = opts.weights.quantize(&Matrix::new(n, k, std::mem::take(weight)), Some(&x))?;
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
    let d = linear.emit(target, &layer, &data, &opts.profile)?;
    Ok((d, Quantized { spec, q: qw.q, step: qw.step, scale, bias: bprefix, iq, range }))
}

/// One convolution from already-quantized tensors.
pub fn emit_conv(target: &dyn Target, spec: ConvSpec, meta: &LayerMeta, data: &ConvData, profile: &Profile) -> Result<Dxnn, EmitError> {
    let g = target.compile_conv(spec, data)?;
    Ok(assemble_owned(target, meta, g, profile))
}

/// One convolution reading the graph input (after `prepare`).
fn compile_conv(
    target: &dyn Target,
    g: &mut Graph,
    samples: &[Vec<f32>],
    calibrator: &mut dyn ActivationCalibrator,
    opts: &Options,
) -> Result<(Dxnn, Quantized), EmitError> {
    let node = &mut g.nodes[0];
    let Op::Conv2d { n, c, k, s, depthwise, weight, bias } = &mut node.op else { unreachable!() };
    let input = &g.inputs[0];
    if input.shape.len() != 4 || input.shape[1] != *c || node.inputs.first() != Some(&input.name) {
        return Err(EmitError::Graph("the convolution must read the [1, C, H, W] graph input directly".into()));
    }
    let spec = ConvSpec { c: *c, n: *n, h: input.shape[2], w: input.shape[3], k: *k, s: *s, depthwise: *depthwise };
    let width = if spec.depthwise { spec.k * spec.k } else { spec.c * spec.k * spec.k };
    for x in samples {
        if x.len() != spec.c * spec.h * spec.w {
            return Err(EmitError::Graph(format!("calibration sample of {} values, input has {}", x.len(), spec.c * spec.h * spec.w)));
        }
        calibrator.observe(x);
    }
    let range = calibrator.range().ok_or_else(|| EmitError::Graph("no calibration samples".into()))?;
    let iq = InputQuant::from_range(range.0, range.1)?;
    let qw = opts.weights.quantize(&Matrix::new(*n, width, std::mem::take(weight)), None)?;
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
    let d = assemble_owned(target, &meta, graph, &opts.profile);
    let lspec = LinearSpec { k: width, n: *n, flat_input: false };
    Ok((d, Quantized { spec: lspec, q: qw.q, step: qw.step, scale, bias: bprefix, iq, range }))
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
    compile_graph_plus_with(target, graph, samples, method, profile, shard, LinearOptions::default())
}

pub fn compile_graph_plus_with(
    target: &dyn Target,
    graph: &Graph,
    samples: &Matrix,
    method: dxcc_quant::plus::Method,
    profile: &Profile,
    shard: Option<usize>,
    linear: LinearOptions,
) -> Result<PlusCompiled, EmitError> {
    compile_graph_plus_opts(target, graph, samples, method, profile, shard, linear, &dxcc_quant::plus::GroupOptions::default())
}

type SavedGroup = (dxcc_quant::plus::GroupResult, Vec<f32>, Vec<f32>, f32, f32);

/// Read PREFIX.q.i8, PREFIX.S.f32, PREFIX.B.f32 and PREFIX.scales.json of an earlier `compile --plus` of the same layer.
fn saved_group(prefix: &str, n: usize, k: usize, method: &str) -> Result<SavedGroup, EmitError> {
    let bad = |what: &str| EmitError::Graph(format!("DXCC_PLUS_CODES {prefix}: {what}"));
    let read = |ext: &str| std::fs::read(format!("{prefix}.{ext}")).map_err(|e| bad(&format!("{ext}: {e}")));
    let floats = |ext: &str| -> Result<Vec<f32>, EmitError> {
        let raw = read(ext)?;
        let v: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
        if raw.len() == 4 * n && v.iter().all(|x| x.is_finite()) { Ok(v) } else { Err(bad(&format!("{ext} is not {n} finite values"))) }
    };
    let q: Vec<i8> = read("q.i8")?.into_iter().map(|b| b as i8).collect();
    let meta: serde_json::Value = serde_json::from_slice(&read("scales.json")?).map_err(|e| bad(&e.to_string()))?;
    let number = |key: &str| meta[key].as_f64().map(|v| v as f32).filter(|v| v.is_finite()).ok_or_else(|| bad(key));
    let in_scale: Vec<f32> =
        meta["in_scale"].as_array().ok_or_else(|| bad("in_scale"))?.iter().filter_map(|v| v.as_f64()).map(|v| v as f32).collect();
    if q.len() != n * k || in_scale.len() != k || meta["method"] != method {
        return Err(bad(&format!("the saved group is not a {method} group of {n} x {k}")));
    }
    if in_scale.iter().any(|v| !v.is_finite()) {
        return Err(bad("in_scale has a value that is not finite"));
    }
    let (inv, off) = (number("inv")?, number("off")?);
    let r = dxcc_quant::plus::GroupResult { q, s_w: vec![], bias: vec![], in_scale, clip: number("clip")?, alpha: number("alpha")? };
    Ok((r, floats("S.f32")?, floats("B.f32")?, inv, off))
}

/// [`compile_graph_plus_with`] with a weight width and an importance vector for the quantizer
/// ([`dxcc_quant::plus::GroupOptions`]). The graphs hold the codes as INT8 tiles; store them
/// packed with `dxcc::pack_file` for widths below 8.
#[allow(clippy::too_many_arguments)]
pub fn compile_graph_plus_opts(
    target: &dyn Target,
    graph: &Graph,
    samples: &Matrix,
    method: dxcc_quant::plus::Method,
    profile: &Profile,
    shard: Option<usize>,
    linear: LinearOptions,
    opts: &dxcc_quant::plus::GroupOptions,
) -> Result<PlusCompiled, EmitError> {
    use dxcc_quant::plus::{INV_UNIT, OFF_UNIT, quantize_group_with};
    let mut g = linear.prepare(graph)?;
    if g.nodes.len() != 1 || g.inputs.len() != 1 || g.outputs.len() != 1 {
        return Err(EmitError::Graph(format!("phase 1 compiles one Linear with one input and one output; got {} nodes", g.nodes.len())));
    }
    let node = &mut g.nodes[0];
    let Op::Linear { n, k, weight, bias } = &mut node.op else {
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
    // DXCC_ZERO_EXACT: the zero-exact input grid [-128/127, 1] (INV 127 and OFF 0 as the device stores them,
    // 126.998047 and -0.001938), so a zero input reads as code 0 and sparse rows keep their zeros.
    let zero_exact = std::env::var_os("DXCC_ZERO_EXACT").is_some();
    let (inv0, off0) = if zero_exact {
        let z = InputQuant::from_range(-128.0 / 127.0, 1.0)?;
        (z.inv, z.off)
    } else {
        (INV_UNIT, OFF_UNIT)
    };
    // DXCC_PLUS_CODES=PREFIX: take the codes, scales and biases an earlier build wrote with --tensors and --scales
    let prefix = match std::env::var("DXCC_PLUS_CODES") {
        Ok(p) => Some(p),
        Err(std::env::VarError::NotPresent) => None,
        Err(e) => return Err(EmitError::Graph(format!("DXCC_PLUS_CODES: {e}"))),
    };
    let saved = prefix.map(|p| saved_group(&p, n, k, &format!("{method:?}").to_lowercase()).map(|g| (p, g))).transpose()?;
    let (r, prefix) = match saved {
        Some((p, (r, s, b, inv, off))) => (r, Some((p, s, b, inv, off))),
        None => (quantize_group_with(samples, &Matrix::new(n, k, std::mem::take(weight)), method, inv0, off0, opts)?, None),
    };
    // the clip moves into the graph's input range; the host gain stays max|x * in_scale|
    let iq = if zero_exact { InputQuant::from_range(-r.clip * 128.0 / 127.0, r.clip)? } else { InputQuant::from_range(-r.clip, r.clip)? };
    let (scale, bprefix) = match prefix {
        Some((p, s, b, inv, off)) => {
            if inv.to_bits() != iq.inv.to_bits() || off.to_bits() != iq.off.to_bits() {
                return Err(EmitError::Graph(format!(
                    "DXCC_PLUS_CODES {p}: saved input grid (inv={inv}, off={off}) differs from current (inv={}, off={}); usually DXCC_ZERO_EXACT is not the same as in the saved build; a changed or rounded clip, inv or off in scales.json does the same",
                    iq.inv, iq.off,
                )));
            }
            (s, b)
        }
        None => r.prefix(k, iq.inv, iq.off),
    };
    // a Conv keeps channels on axis 1, a MatMul or Gemm on the last axis
    let rank = g.outputs[0].shape.len();
    if rank < 2 || input.shape.len() < 2 {
        return Err(EmitError::Graph(format!("a linear graph needs inputs and outputs of rank 2 or more, not {:?}", g.outputs[0].shape)));
    }
    let channel_axis = if node.op_type == "Conv" { 1 } else { rank - 1 };
    let flat = input.shape.len() == 2;
    let method_name = format!("{method:?}").to_lowercase();
    let size = shard.unwrap_or(n).max(1);
    let mut graphs = Vec::new();
    for start in (0..n).step_by(size) {
        let end = (start + size).min(n);
        let mut out_shape = g.outputs[0].shape.clone();
        out_shape[channel_axis] = end - start;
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
        graphs.push(linear.emit(target, &layer, &ld, profile)?);
    }
    let host = HostScales { method: method_name, alpha: r.alpha, clip: r.clip, in_scale: r.in_scale, bias: bias.take() };
    Ok(PlusCompiled { graphs, host, q: r.q, scale, bias: bprefix, inv: iq.inv, off: iq.off })
}

#[cfg(test)]
mod tests {
    use super::*;
    use dxcc_ir::{Node, Tensor, Value};
    use dxcc_quant::{MinMax, MinMaxCalibrator};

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
            let opts = Options { weights: &MinMax, profile: Profile::default(), calib_method: "minmax".into() };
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
    fn prepared_weights_and_bias_survive_repeated_sharded_compilation() {
        use dxcc_quant::plus::Method;
        let t = dxcc_target::by_name("M1A").unwrap();
        let mut graph = model(64, 128, true);
        prepare(&mut graph).unwrap();
        let Op::Linear { weight, bias, .. } = &mut graph.nodes[0].op else { unreachable!() };
        *bias = Some((0..128).map(|i| i as f32 / 128.0).collect());
        let original = (weight.clone(), bias.clone());
        let samples = Matrix::new(4, 64, samples(64).concat());
        let compile = |shard| compile_graph_plus(t.as_ref(), &graph, &samples, Method::Rtn, &Profile::default(), shard).unwrap();
        let whole = compile(None);
        let split = compile(Some(64));
        assert_eq!(split.graphs.len(), 2);
        assert_eq!(split.host.bias, original.1);
        assert_eq!(split.q, whole.q);
        assert_eq!(split.scale, whole.scale);
        assert_eq!(split.bias, whole.bias);
        let Op::Linear { weight, bias, .. } = &graph.nodes[0].op else { unreachable!() };
        assert_eq!(weight, &original.0);
        assert_eq!(bias, &original.1);
    }

    #[test]
    fn template_cache_releases_layer_weights() {
        let t = dxcc_target::by_name("M1A").unwrap();
        let cache = TemplateCache::default();
        let spec = LinearSpec { k: 64, n: 64, flat_input: false };
        let data = LinearData { q: &[3; 64 * 64], scale: &[0.25; 64], bias: &[1.0; 64], inv: 4.0, off: 0.0 };
        let mut first = cache.compile(t.as_ref(), spec, &data).unwrap();
        assert!(!first.weight.is_empty());
        assert_eq!(cache.map.lock().unwrap()[&(t.name(), spec)].weight.capacity(), 0);
        first.weight.fill(0);
        first.rmap.fill(0);
        let second = cache.compile(t.as_ref(), spec, &data).unwrap();
        let direct = t.compile_linear(spec, &data).unwrap();
        assert_eq!(second.rmap, direct.rmap);
        assert_eq!(second.weight, direct.weight);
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

    #[test]
    fn sliced_outputs_keep_their_rank() {
        use dxcc_quant::plus::Method;
        let t = dxcc_target::by_name("M1A").unwrap();
        let samples_mat = Matrix::new(4, 64, samples(64).concat());
        let mk = |in_shape: Vec<usize>, out_shape: Vec<usize>| {
            let mut g = Graph::default();
            g.inputs.push(Value { name: "x".into(), shape: in_shape });
            g.outputs.push(Value { name: "y".into(), shape: out_shape });
            let w: Vec<f32> = (0..64 * 128).map(|i| ((i * 7919 % 2003) as f32 / 1001.0 - 1.0) / 8.0).collect();
            g.consts.insert("w".into(), Tensor::f32(vec![64, 128], w));
            g.nodes.push(Node::new("fc", "MatMul", &["x", "w"], &["y"]));
            g
        };

        // 1D MatMul: [64] -> [128] must not panic on out_shape[1].
        match compile_graph_plus(t.as_ref(), &mk(vec![64], vec![128]), &samples_mat, Method::Rtn, &Profile::default(), Some(64)) {
            Err(EmitError::Graph(_)) => {}
            Ok(pc) => {
                assert_eq!(pc.graphs.len(), 2);
                for d in &pc.graphs {
                    let info = d.section_json(&["compiled_data", "M1A_4K", GRAPH, "rmap_info"]).unwrap();
                    assert_eq!(info["outputs"][0]["shape"], json!([64]));
                }
            }
            Err(e) => panic!("unexpected error on 1D MatMul: {e}"),
        }

        // 3D MatMul: [1, 1, 64] -> [1, 1, 128] must update axis 2 (not axis 1) or reject the shape.
        match compile_graph_plus(t.as_ref(), &mk(vec![1, 1, 64], vec![1, 1, 128]), &samples_mat, Method::Rtn, &Profile::default(), Some(64))
        {
            Err(EmitError::Graph(_)) => {}
            Ok(pc) => {
                assert_eq!(pc.graphs.len(), 2);
                for d in &pc.graphs {
                    let info = d.section_json(&["compiled_data", "M1A_4K", GRAPH, "rmap_info"]).unwrap();
                    assert_eq!(info["outputs"][0]["shape"], json!([1, 1, 64]));
                }
            }
            Err(e) => panic!("unexpected error on 3D MatMul: {e}"),
        }

        // Scalar output [] with 2D input [1, 64] must return Err(EmitError::Graph(_)) instead of panicking on underflow.
        let res = compile_graph_plus(t.as_ref(), &mk(vec![1, 64], vec![]), &samples_mat, Method::Rtn, &Profile::default(), Some(64));
        assert!(matches!(res, Err(EmitError::Graph(_))), "expected Graph error for scalar output, got {res:?}");
    }
}
