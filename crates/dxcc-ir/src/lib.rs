// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! A graph IR between the ONNX frontend and a target.
//!
//! Every ONNX node is kept as written (`Op::Onnx`: op type, inputs, outputs, attributes), with
//! constants (initializers and `Constant` nodes) in [`Graph::consts`] and static shapes in
//! [`Graph::shapes`]. Passes rewrite the graph ([`rewrite`]), and lowering passes turn what a
//! target can run into target ops: [`lower::LowerLinear`] makes `Linear` (y = W x + b over the
//! channel axis) out of 1x1 convolutions on 1x1 images, MatMul and Gemm with constant weights.
//! A lowered node keeps its source op type, inputs and attributes for the output file's metadata.

pub mod lower;
pub mod qdq;
pub mod rewrite;
pub mod shape;

pub use lower::{FoldAddBias, FoldMulScale, LowerConv, LowerLinear};

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq)]
pub struct Value {
    pub name: String,
    pub shape: Vec<usize>,
}

/// Tensor element types, numbered as in ONNX.
pub mod elem {
    pub const FLOAT: i32 = 1;
    pub const UINT8: i32 = 2;
    pub const INT8: i32 = 3;
    pub const INT32: i32 = 6;
    pub const INT64: i32 = 7;
    pub const DOUBLE: i32 = 11;
    pub const UINT4: i32 = 21;
    pub const INT4: i32 = 22;
}

#[derive(Clone, Debug, PartialEq)]
pub enum Data {
    F32(Vec<f32>),
    I64(Vec<i64>),
    /// Any other element type, little-endian as stored in the model.
    Raw {
        elem_type: i32,
        bytes: Vec<u8>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Data,
}

impl Tensor {
    pub fn f32(shape: Vec<usize>, v: Vec<f32>) -> Tensor {
        Tensor { shape, data: Data::F32(v) }
    }
    pub fn i64(shape: Vec<usize>, v: Vec<i64>) -> Tensor {
        Tensor { shape, data: Data::I64(v) }
    }
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn elem_type(&self) -> i32 {
        match &self.data {
            Data::F32(_) => elem::FLOAT,
            Data::I64(_) => elem::INT64,
            Data::Raw { elem_type, .. } => *elem_type,
        }
    }
    /// Float values (integers converted); None for other element types.
    pub fn to_f32(&self) -> Option<Vec<f32>> {
        self.f32_values().map(Cow::into_owned)
    }
    fn f32_values(&self) -> Option<Cow<'_, [f32]>> {
        match &self.data {
            Data::F32(v) => Some(Cow::Borrowed(v)),
            Data::I64(v) => Some(Cow::Owned(v.iter().map(|&x| x as f32).collect())),
            Data::Raw { .. } => None,
        }
    }
    /// Integer values; None unless the tensor holds integers.
    pub fn to_i64(&self) -> Option<Vec<i64>> {
        match &self.data {
            Data::I64(v) => Some(v.clone()),
            _ => None,
        }
    }
    /// The single value of a one-element float tensor.
    pub fn scalar_f32(&self) -> Option<f32> {
        match &self.data {
            Data::F32(v) if v.len() == 1 => Some(v[0]),
            _ => None,
        }
    }
}

/// A node attribute.
#[derive(Clone, Debug, PartialEq)]
pub enum Attr {
    Int(i64),
    Ints(Vec<i64>),
    Float(f32),
    Floats(Vec<f32>),
    Str(String),
    Strs(Vec<String>),
    Tensor(Tensor),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    /// An ONNX node, described by the node's op type, inputs and attributes.
    Onnx,
    /// weight [n x k] row-major, optional bias [n]; reads `inputs[0]`.
    Linear { n: usize, k: usize, weight: Vec<f32>, bias: Option<Vec<f32>> },
    /// k x k convolution, stride s, padding k / 2; weight [n][ky][kx][c] ([n][ky][kx] when
    /// depthwise: one filter per channel, n = c), optional bias [n].
    Conv2d { n: usize, c: usize, k: usize, s: usize, depthwise: bool, weight: Vec<f32>, bias: Option<Vec<f32>> },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub name: String,
    pub op_type: String,
    pub domain: String,
    /// Every input as written, constants included ("" marks a skipped optional input).
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attrs: BTreeMap<String, Attr>,
    pub op: Op,
}

impl Node {
    pub fn new(name: impl Into<String>, op_type: &str, inputs: &[&str], outputs: &[&str]) -> Node {
        Node {
            name: name.into(),
            op_type: op_type.into(),
            domain: String::new(),
            inputs: inputs.iter().map(|s| s.to_string()).collect(),
            outputs: outputs.iter().map(|s| s.to_string()).collect(),
            attrs: BTreeMap::new(),
            op: Op::Onnx,
        }
    }
    pub fn with(mut self, key: &str, a: Attr) -> Node {
        self.attrs.insert(key.into(), a);
        self
    }
    pub fn is(&self, op_type: &str) -> bool {
        self.op == Op::Onnx && self.domain.is_empty() && self.op_type == op_type
    }
    pub fn int(&self, key: &str) -> Option<i64> {
        match self.attrs.get(key) {
            Some(Attr::Int(v)) => Some(*v),
            _ => None,
        }
    }
    pub fn ints(&self, key: &str) -> Option<&[i64]> {
        match self.attrs.get(key) {
            Some(Attr::Ints(v)) => Some(v),
            _ => None,
        }
    }
    pub fn float(&self, key: &str) -> Option<f32> {
        match self.attrs.get(key) {
            Some(Attr::Float(v)) => Some(*v),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Graph {
    pub name: String,
    pub inputs: Vec<Value>,
    pub outputs: Vec<Value>,
    pub nodes: Vec<Node>,
    /// Initializers and the values of `Constant` nodes.
    pub consts: BTreeMap<String, Tensor>,
    /// Static shapes of intermediate values (declared in the model or inferred).
    pub shapes: BTreeMap<String, Vec<usize>>,
    /// Version of the default ONNX operator set.
    pub opset: i64,
}

impl Default for Graph {
    fn default() -> Graph {
        Graph {
            name: String::new(),
            inputs: vec![],
            outputs: vec![],
            nodes: vec![],
            consts: BTreeMap::new(),
            shapes: BTreeMap::new(),
            opset: 17,
        }
    }
}

impl Graph {
    pub fn producer(&self, value: &str) -> Option<usize> {
        self.nodes.iter().position(|n| n.outputs.iter().any(|o| o == value))
    }
    pub fn users(&self, value: &str) -> Vec<usize> {
        self.nodes.iter().enumerate().filter(|(_, n)| n.inputs.iter().any(|i| i == value)).map(|(i, _)| i).collect()
    }
    /// Producer of `value` if it is a node with the given op type.
    pub fn producer_is(&self, value: &str, op_type: &str) -> Option<usize> {
        self.producer(value).filter(|&p| self.nodes[p].is(op_type))
    }
    pub fn konst(&self, name: &str) -> Option<&Tensor> {
        self.consts.get(name)
    }
    pub fn is_output(&self, value: &str) -> bool {
        self.outputs.iter().any(|v| v.name == value)
    }
    /// True when every reader of `value` is one of `within` and it is not a graph output.
    pub fn only_used_by(&self, value: &str, within: &[usize]) -> bool {
        !self.is_output(value) && self.users(value).iter().all(|u| within.contains(u))
    }
    pub fn shape_of(&self, value: &str) -> Option<Vec<usize>> {
        if let Some(v) = self.inputs.iter().find(|v| v.name == value) {
            return Some(v.shape.clone());
        }
        if let Some(t) = self.consts.get(value) {
            return Some(t.shape.clone());
        }
        self.shapes.get(value).cloned()
    }

    fn names(&self) -> BTreeSet<&str> {
        let mut s: BTreeSet<&str> = self.consts.keys().map(String::as_str).collect();
        for v in self.inputs.iter().chain(&self.outputs) {
            s.insert(&v.name);
        }
        for n in &self.nodes {
            s.insert(&n.name);
            s.extend(n.outputs.iter().map(String::as_str));
        }
        s
    }
    /// A name no value, constant or node uses yet.
    pub fn fresh(&self, base: &str) -> String {
        let used = self.names();
        (1..).map(|i| format!("{base}_rw{i}")).find(|c| !used.contains(c.as_str())).unwrap()
    }
    /// Add a constant under a fresh name derived from `base`.
    pub fn add_const(&mut self, base: &str, t: Tensor) -> String {
        let name = self.fresh(base);
        self.consts.insert(name.clone(), t);
        name
    }
    /// Remove the nodes at `old` and insert `new` where the first of them was.
    pub fn replace(&mut self, old: &[usize], new: Vec<Node>) {
        let at = *old.iter().min().expect("nothing to replace");
        let mut out = Vec::with_capacity(self.nodes.len() + new.len());
        let mut new = Some(new);
        for (i, n) in std::mem::take(&mut self.nodes).into_iter().enumerate() {
            if i == at {
                out.extend(new.take().unwrap());
            }
            if !old.contains(&i) {
                out.push(n);
            }
        }
        self.nodes = out;
    }
    /// Drop constants nothing reads.
    pub fn prune_consts(&mut self) {
        let used: BTreeSet<String> =
            self.nodes.iter().flat_map(|n| n.inputs.iter().cloned()).chain(self.outputs.iter().map(|v| v.name.clone())).collect();
        self.consts.retain(|k, _| used.contains(k));
    }
}

#[derive(Debug)]
pub struct PassError(pub String);

impl std::fmt::Display for PassError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PassError {}

/// A graph rewrite. `run` returns whether it changed the graph.
pub trait Pass {
    fn name(&self) -> &str;
    fn run(&self, graph: &mut Graph) -> Result<bool, PassError>;
}

/// Run passes in order; returns the names of the passes that changed the graph.
pub fn run_passes(graph: &mut Graph, passes: &[&dyn Pass]) -> Result<Vec<String>, PassError> {
    let mut changed = Vec::new();
    for p in passes {
        if p.run(graph)? {
            changed.push(p.name().to_string());
        }
    }
    Ok(changed)
}
