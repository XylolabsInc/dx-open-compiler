// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! ONNX -> `n40c-ir` lowering and static shape inference.

use std::collections::HashMap;

use n40c_onnx::{AttrValue, OnnxModel, OnnxNode, OnnxTensor};
use thiserror::Error;

use crate::Unary;
use crate::ir::*;
use crate::onnx_lower::Lower;

#[derive(Debug, Error)]
pub enum IrError {
    #[error("unsupported ONNX op {op_type:?} in node {node:?}")]
    UnsupportedOp { op_type: String, node: String },

    #[error("missing tensor {name:?} referenced by node {node:?}")]
    MissingTensor { name: String, node: String },

    #[error("shape inference error at node {node:?}: {message}")]
    ShapeError { node: String, message: String },
}

pub type Result<T> = std::result::Result<T, IrError>;

pub(crate) fn attr_int(n: &OnnxNode, key: &str, default: i64) -> i64 {
    match n.attrs.get(key) {
        Some(AttrValue::Int(v)) => *v,
        _ => default,
    }
}

pub(crate) fn attr_float(n: &OnnxNode, key: &str, default: f32) -> f32 {
    match n.attrs.get(key) {
        Some(AttrValue::Float(v)) => *v,
        _ => default,
    }
}

pub(crate) fn attr_ints(n: &OnnxNode, key: &str) -> Option<Vec<i64>> {
    match n.attrs.get(key) {
        Some(AttrValue::Ints(v)) => Some(v.clone()),
        _ => None,
    }
}

pub(crate) fn attr_str<'a>(n: &'a OnnxNode, key: &str) -> &'a str {
    match n.attrs.get(key) {
        Some(AttrValue::String(s)) => s.as_str(),
        _ => "",
    }
}

fn transpose_2d(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = data[r * cols + c];
        }
    }
    out
}

fn to_weight(t: &OnnxTensor) -> WeightTensor {
    WeightTensor {
        dims: t.dims.clone(),
        data: t.f32_data.clone(),
    }
}

pub(crate) fn broadcast_shape(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut out = vec![1; rank];
    for i in 0..rank {
        let da = if i < a.len() { a[a.len() - 1 - i] } else { 1 };
        let db = if i < b.len() { b[b.len() - 1 - i] } else { 1 };
        if da != db && da != 1 && db != 1 {
            return None;
        }
        out[rank - 1 - i] = da.max(db);
    }
    Some(out)
}

pub(crate) fn norm_axis(axis: i64, rank: usize) -> Option<usize> {
    let r = rank as i64;
    let ax = if axis < 0 { axis + r } else { axis };
    if ax >= 0 && ax < r {
        Some(ax as usize)
    } else {
        None
    }
}

fn infer_reduce_shape(in_sh: &[usize], axes: &[i64], keepdims: bool) -> Option<Vec<usize>> {
    let norm_axes: Vec<usize> = if axes.is_empty() {
        (0..in_sh.len()).collect()
    } else {
        let mut v = Vec::with_capacity(axes.len());
        for &a in axes {
            v.push(norm_axis(a, in_sh.len())?);
        }
        v
    };
    let mut out = Vec::new();
    for (i, &d) in in_sh.iter().enumerate() {
        if norm_axes.contains(&i) {
            if keepdims {
                out.push(1);
            }
        } else {
            out.push(d);
        }
    }
    Some(out)
}

/// Element types that hold whole numbers. The graph computes them in FP32.
#[derive(Clone, Copy, PartialEq)]
enum Whole {
    Integer { bits: u8, signed: bool },
    Bool,
}

impl Whole {
    fn of(dtype: i64) -> Option<Self> {
        use n40c_onnx::*;
        let (bits, signed) = match i32::try_from(dtype).ok()? {
            DTYPE_UINT8 => (8, false),
            DTYPE_INT8 => (8, true),
            DTYPE_UINT16 => (16, false),
            DTYPE_INT16 => (16, true),
            DTYPE_INT32 => (32, true),
            DTYPE_INT64 => (64, true),
            DTYPE_UINT32 => (32, false),
            DTYPE_UINT64 => (64, false),
            DTYPE_BOOL => return Some(Self::Bool),
            _ => return None,
        };
        Some(Self::Integer { bits, signed })
    }

    /// Type of the first output of a node, from the types of its inputs.
    fn result(n: &OnnxNode, known: &HashMap<String, Self>) -> Option<Self> {
        match n.op_type.as_str() {
            "Cast" => Self::of(attr_int(n, "to", 0)),
            "Shape" => Self::of(i64::from(n40c_onnx::DTYPE_INT64)),
            "Equal" | "Less" | "LessOrEqual" | "Greater" | "GreaterOrEqual" => Some(Self::Bool),
            "Constant" | "ConstantOfShape" => match n.attrs.get("value") {
                Some(AttrValue::Tensor(t)) => Self::of(i64::from(t.dtype)),
                _ => None,
            },
            "Where" => known.get(n.inputs.get(1)?).copied(),
            _ => known.get(n.inputs.first()?).copied(),
        }
    }
}

/// The graph value of an ONNX name. An initializer becomes a constant node at its first use.
pub(crate) fn graph_value(
    model: &OnnxModel,
    graph: &mut Graph,
    values: &mut HashMap<String, ValueId>,
    name: &str,
    node_name: &str,
) -> Result<ValueId> {
    if let Some(&vid) = values.get(name) {
        return Ok(vid);
    }
    let Some(init) = model.initializers.get(name) else {
        return Err(IrError::MissingTensor {
            name: name.to_string(),
            node: node_name.to_string(),
        });
    };
    let wt = to_weight(init);
    let vid = graph.add_value(
        name.to_string(),
        TensorType {
            shape: wt.dims.clone(),
            dtype: DType::F32,
            layout: Layout::RowMajor,
        },
    );
    graph.nodes.push(Node {
        name: format!("const_{name}"),
        op: Op::Constant(wt),
        inputs: vec![],
        output: vid,
    });
    values.insert(name.to_string(), vid);
    Ok(vid)
}

/// Append one node of a lowering that takes several, and return its output.
pub(crate) fn push_node(
    graph: &mut Graph,
    name: String,
    op: Op,
    inputs: Vec<ValueId>,
) -> Result<ValueId> {
    let output = graph.add_value(
        name.clone(),
        TensorType {
            shape: vec![],
            dtype: DType::F32,
            layout: Layout::RowMajor,
        },
    );
    graph.nodes.push(Node {
        name,
        op,
        inputs,
        output,
    });
    let idx = graph.nodes.len() - 1;
    infer_node_shape(graph, idx)?;
    Ok(output)
}

/// A constant integer after a `Cast`.
fn cast_integer(v: i64, target: Option<Whole>) -> i64 {
    match target {
        Some(Whole::Bool) => i64::from(v != 0),
        Some(Whole::Integer { bits, signed }) if bits < 64 => {
            let low = v & ((1 << bits) - 1);
            if signed && low >> (bits - 1) != 0 {
                low - (1 << bits)
            } else {
                low
            }
        }
        _ => v,
    }
}

/// `Cast`. FLOAT16, BFLOAT16 and DOUBLE values are kept in FP32, as everywhere in the graph.
/// `None` for other types, and for signed integers to UINT32 and UINT64: FP32 doesn't hold what
/// negative values become.
fn cast_op(to: i64, source: Option<Whole>) -> Option<Op> {
    use n40c_onnx::*;
    let Some(target) = Whole::of(to) else {
        let float = [DTYPE_FLOAT, DTYPE_FLOAT16, DTYPE_BFLOAT16, DTYPE_DOUBLE];
        return float
            .iter()
            .any(|&d| i64::from(d) == to)
            .then_some(Op::Identity);
    };
    Some(match (target, source) {
        (Whole::Bool, Some(Whole::Bool)) => Op::Identity,
        (Whole::Bool, _) => Op::Unary(Unary::NonZero),
        (Whole::Integer { .. }, None) => Op::Unary(Unary::Trunc),
        (Whole::Integer { .. }, Some(Whole::Bool)) => Op::Identity,
        (Whole::Integer { bits, signed }, Some(Whole::Integer { bits: b, signed: s })) => {
            let fits = if signed == s {
                bits >= b
            } else {
                signed && bits > b
            };
            match (bits, signed) {
                _ if fits => Op::Identity,
                (..32, _) => Op::Unary(Unary::Wrap { bits, signed }),
                // FP32 rounds values near the limits of INT32, so they can't be wrapped there.
                // Exporters write this cast for indices and shapes, which are small.
                (_, true) => Op::Identity,
                (_, false) => return None,
            }
        }
    })
}

/// `x * sigmoid(alpha * x)`.
fn lower_swish(graph: &mut Graph, name: &str, x: ValueId, alpha: f32) -> Result<Vec<ValueId>> {
    let alpha = Op::Constant(WeightTensor {
        dims: vec![],
        data: vec![alpha],
    });
    let a = push_node(graph, format!("{name}_alpha"), alpha, vec![])?;
    let ax = push_node(graph, format!("{name}_ax"), Op::Mul, vec![x, a])?;
    let gate = push_node(graph, format!("{name}_gate"), Op::Sigmoid, vec![ax])?;
    Ok(vec![x, gate])
}

/// The mean of integers before truncation. The FP32 kernels multiply by `1 / n`, which can fall
/// just below a whole number; a division is right.
fn lower_integer_mean(
    graph: &mut Graph,
    name: &str,
    x: ValueId,
    axes: Vec<i64>,
    keepdims: bool,
) -> Result<ValueId> {
    let sum = Op::ReduceSum { axes, keepdims };
    let sum = push_node(graph, format!("{name}_sum"), sum, vec![x])?;
    let n = graph.value(x).ty.numel() / graph.value(sum).ty.numel();
    let n = Op::Constant(WeightTensor {
        dims: vec![],
        data: vec![n as f32],
    });
    let n = push_node(graph, format!("{name}_n"), n, vec![])?;
    push_node(graph, format!("{name}_mean"), Op::Div, vec![sum, n])
}

/// `Softmax` before opset 13 with an axis other than the last: the axes from `axis` on form one
/// distribution.
fn lower_flat_softmax(
    graph: &mut Graph,
    name: &str,
    x: ValueId,
    axis: usize,
) -> Result<(Op, Vec<ValueId>)> {
    let reshape = |target: Vec<usize>| Op::Reshape {
        target: target.into_iter().map(|d| d as i64).collect(),
        allowzero: false,
    };
    let shape = graph.value(x).ty.shape.clone();
    let flat = reshape(vec![
        shape[..axis].iter().product(),
        shape[axis..].iter().product(),
    ]);
    let f = push_node(graph, format!("{name}_flat"), flat, vec![x])?;
    let softmax = Op::Softmax { axis: -1 };
    let p = push_node(graph, format!("{name}_softmax"), softmax, vec![f])?;
    Ok((reshape(shape), vec![p]))
}

/// Before opset 7, `axis` says where the second operand starts. True if that is where today's
/// broadcasting puts it, too.
pub(crate) fn broadcasts_as_today(n: &OnnxNode, a: &[usize], b: &[usize]) -> bool {
    let Some(AttrValue::Int(axis)) = n.attrs.get("axis") else {
        return true;
    };
    let single = b.iter().all(|&d| d == 1) && b.len() <= a.len();
    single || norm_axis(*axis, a.len()).is_some_and(|axis| axis + b.len() == a.len())
}

/// Integer arithmetic on constant scalars and vectors, as exporters write it for shapes. The
/// operands' own nodes stay in the graph until nothing uses them. The caller applies the integer
/// type of the result.
fn fold_integers(
    n: &OnnxNode,
    known: &HashMap<String, Vec<i64>>,
    shape: impl Fn(&str) -> Option<Vec<usize>>,
) -> Option<Vec<i64>> {
    let rank = |name: &str| shape(name).map(|s| s.len());
    // `known` is flat, so only the ranks 0 and 1 broadcast and join as their lengths say.
    let get = |i: usize| {
        let name = n.inputs.get(i)?;
        known
            .get(name)
            .filter(|_| rank(name).is_some_and(|r| r < 2))
    };
    let vector = |i: usize| get(i).filter(|_| rank(&n.inputs[i]) == Some(1));
    let at = |i: i64, len: usize| usize::try_from(if i < 0 { i + len as i64 } else { i }).ok();
    match n.op_type.as_str() {
        "Gather" if matches!(attr_int(n, "axis", 0), 0 | -1) => {
            let v = vector(0)?;
            let pick = |&i: &i64| v.get(at(i, v.len())?).copied();
            get(1)?.iter().map(pick).collect()
        }
        "Concat" => {
            // Joining the flat values is right if all axes before `axis` have length 1.
            let part = |name: &String| {
                let shape = shape(name)?;
                let axis = norm_axis(attr_int(n, "axis", 0), shape.len())?;
                let outer = shape[..axis].iter().all(|&d| d == 1);
                known.get(name).filter(|_| outer).cloned()
            };
            let parts: Option<Vec<_>> = n.inputs.iter().map(part).collect();
            Some(parts?.concat())
        }
        "Slice" => {
            let v = vector(0)?;
            let list = |i: usize, key: &str, default: i64| match n.inputs.get(i) {
                Some(k) if !k.is_empty() => known.get(k).cloned(),
                _ => Some(attr_ints(n, key).unwrap_or_else(|| vec![default])),
            };
            let slice = crate::Spatial::Slice {
                starts: list(1, "starts", 0)?,
                ends: list(2, "ends", i64::MAX)?,
                axes: list(3, "axes", 0)?,
                steps: list(4, "steps", 1)?,
            };
            slice.apply(&[(&[v.len()], v.as_slice())], |_, v| v).ok()
        }
        "Add" | "Sub" | "Mul" | "Div" => {
            let (a, b) = (get(0)?, get(1)?);
            let len = a.len().max(b.len());
            if [a, b].iter().any(|v| v.len() != len && v.len() != 1) {
                return None;
            }
            let f = match n.op_type.as_str() {
                "Add" => i64::checked_add,
                "Sub" => i64::checked_sub,
                "Mul" => i64::checked_mul,
                _ => i64::checked_div,
            };
            let value = |v: &[i64], i: usize| v[if v.len() == 1 { 0 } else { i }];
            (0..len).map(|i| f(value(a, i), value(b, i))).collect()
        }
        "Equal" => {
            let (a, b) = (get(0)?, get(1)?);
            (a.len() == b.len()).then(|| a.iter().zip(b).map(|(a, b)| i64::from(a == b)).collect())
        }
        "Where" => {
            let (c, a, b) = (get(0)?, get(1)?, get(2)?);
            if a.len() != c.len() || b.len() != c.len() {
                return None;
            }
            let pick = |(i, &c): (usize, &i64)| if c != 0 { a[i] } else { b[i] };
            Some(c.iter().enumerate().map(pick).collect())
        }
        _ => None,
    }
}

/// Convert a parsed `OnnxModel` into an SSA `Graph` and run static shape inference.
pub fn from_onnx(model: &OnnxModel) -> Result<Graph> {
    let mut graph = Graph {
        name: if model.graph_name.is_empty() {
            "model".to_string()
        } else {
            model.graph_name.clone()
        },
        opset: model.opset,
        values: Vec::new(),
        inputs: Vec::new(),
        outputs: Vec::new(),
        nodes: Vec::new(),
    };

    let mut name_to_val: HashMap<String, ValueId> = HashMap::new();
    let mut const_ints: HashMap<String, Vec<i64>> = HashMap::new();
    for (k, t) in &model.initializers {
        if !t.i64_data.is_empty() || (Whole::of(i64::from(t.dtype)).is_some() && t.dims == [0]) {
            const_ints.insert(k.clone(), t.i64_data.clone());
        }
    }
    // Division and Cast depend on which values are integers or booleans.
    let mut whole: HashMap<String, Whole> = HashMap::new();
    for (k, t) in &model.initializers {
        whole.extend(Whole::of(i64::from(t.dtype)).map(|w| (k.clone(), w)));
    }
    for i in &model.inputs {
        whole.extend(Whole::of(i64::from(i.elem_type)).map(|w| (i.name.clone(), w)));
    }

    if model.inputs.is_empty() || model.outputs.is_empty() {
        return Err(IrError::ShapeError {
            node: graph.name.clone(),
            message: "expected at least one data input and at least one output".into(),
        });
    }
    for inp in &model.inputs {
        if !matches!(
            inp.elem_type,
            n40c_onnx::DTYPE_FLOAT
                | n40c_onnx::DTYPE_FLOAT16
                | n40c_onnx::DTYPE_BFLOAT16
                | n40c_onnx::DTYPE_DOUBLE
                | n40c_onnx::DTYPE_UINT8
                | n40c_onnx::DTYPE_INT8
                | n40c_onnx::DTYPE_INT16
                | n40c_onnx::DTYPE_UINT16
                | n40c_onnx::DTYPE_INT32
                | n40c_onnx::DTYPE_INT64
                | n40c_onnx::DTYPE_BOOL
        ) {
            return Err(IrError::ShapeError {
                node: inp.name.clone(),
                message: format!("unsupported input dtype {}", inp.elem_type),
            });
        }
        // No dimensions mean a scalar: the importer gives an input without a shape unknown ones.
        if inp
            .dims
            .iter()
            .try_fold(1u64, |size, &dim| size.checked_mul(dim.max(1) as u64))
            .is_none_or(|n| n > u32::MAX as u64)
        {
            return Err(IrError::ShapeError {
                node: inp.name.clone(),
                message: "invalid input size".into(),
            });
        }
        if inp.dims.iter().skip(1).any(|&d| d <= 0) {
            return Err(IrError::ShapeError {
                node: inp.name.clone(),
                message: "expected static non-batch dimensions".into(),
            });
        }
        let shape: Vec<usize> = inp
            .dims
            .iter()
            .map(|&d| if d <= 0 { 1 } else { d as usize })
            .collect();
        let layout = if shape.len() == 4 {
            Layout::Nchw
        } else {
            Layout::RowMajor
        };
        let vid = graph.add_value(
            inp.name.clone(),
            TensorType {
                shape,
                dtype: DType::F32,
                layout,
            },
        );
        name_to_val.insert(inp.name.clone(), vid);
        graph.inputs.push(vid);
    }

    let get_val =
        |name: &str,
         node_name: &str,
         graph: &mut Graph,
         name_to_val: &mut HashMap<String, ValueId>|
         -> Result<ValueId> { graph_value(model, graph, name_to_val, name, node_name) };

    for n in &model.nodes {
        let node_name = if n.name.is_empty() {
            format!("{}_{}", n.op_type, graph.nodes.len())
        } else {
            n.name.clone()
        };
        let out_name = n
            .outputs
            .first()
            .cloned()
            .unwrap_or_else(|| format!("{node_name}_out"));

        let invalid = |reason: &str| IrError::ShapeError {
            node: node_name.clone(),
            message: reason.into(),
        };
        let minimum = match n.op_type.as_str() {
            "BatchNormalization" => 5,
            "Where" | "GroupNormalization" | "InstanceNormalization" | "RNN" | "GRU" | "LSTM" => 3,
            "Conv" | "Gemm" | "MatMul" | "Reshape" | "Add" | "Mul" | "Sub" | "Div" | "Pow"
            | "PRelu" | "Equal" | "Less" | "LessOrEqual" | "Greater" | "GreaterOrEqual"
            | "ConvTranspose" | "LayerNormalization" | "Expand" | "Gather" | "GatherND"
            | "Tile" => 2,
            "Constant" => 0,
            _ => 1,
        };
        if n.inputs.len() < minimum || n.outputs.is_empty() {
            return Err(invalid("missing required operator input or output"));
        }
        let result_type = Whole::result(n, &whole);
        if let Some(w) = result_type {
            whole.extend(n.outputs.iter().map(|s| (s.clone(), w)));
        }
        let shape = |name: &str| match name_to_val.get(name) {
            Some(&v) => Some(graph.value(v).ty.shape.clone()),
            None => model.initializers.get(name).map(|t| t.dims.clone()),
        };
        // A FLOAT constant never enters `const_ints`, so this is integer arithmetic only.
        if let Some(v) = fold_integers(n, &const_ints, shape) {
            let v = v.into_iter().map(|v| cast_integer(v, result_type));
            const_ints.insert(out_name.clone(), v.collect());
        }
        let lowered = Lower {
            graph: &mut graph,
            values: &mut name_to_val,
            ints: &const_ints,
            model,
            node: n,
            name: &node_name,
            whole: result_type.is_some(),
            narrow: match result_type {
                Some(Whole::Integer { bits, signed }) if bits < 32 => Some((bits, signed)),
                _ => None,
            },
        }
        .run()?;
        if lowered {
            continue;
        }
        if matches!(n.op_type.as_str(), "Conv" | "MaxPool" | "AveragePool") {
            if let Some(AttrValue::String(padding)) = n.attrs.get("auto_pad")
                && !matches!(padding.as_str(), "NOTSET" | "VALID" | "")
            {
                return Err(invalid("expected explicit padding"));
            }
            for key in ["kernel_shape", "strides", "dilations", "pads"] {
                if let Some(v) = attr_ints(n, key)
                    && (v.len() != if key == "pads" { 4 } else { 2 }
                        || v.iter()
                            .any(|&x| x < i64::from(key != "pads") || x > u32::MAX as i64))
                {
                    return Err(invalid("invalid spatial attributes"));
                }
            }
            if attr_int(n, "group", 1) < 1
                || attr_int(n, "ceil_mode", 0) != 0
                || attr_int(n, "count_include_pad", 0) != 0
                || (n.op_type != "Conv"
                    && (attr_ints(n, "kernel_shape").is_none()
                        || attr_ints(n, "dilations").is_some_and(|v| v != [1, 1])))
            {
                return Err(invalid("unsupported group or pool attributes"));
            }
        }
        let weight = |name: &String| {
            let missing = || IrError::MissingTensor {
                name: name.clone(),
                node: node_name.clone(),
            };
            model.initializers.get(name).ok_or_else(missing)
        };
        if n.op_type == "Split" {
            let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
            let axis = attr_int(n, "axis", 0);
            let x_shape = graph.value(x).ty.shape.clone();
            let sizes_opt = attr_ints(n, "split").or_else(|| {
                n.inputs
                    .get(1)
                    .filter(|s| !s.is_empty())
                    .and_then(|name| const_ints.get(name).cloned())
            });
            if let Some(sizes) = sizes_opt {
                if sizes.len() != n.outputs.len() || sizes.iter().any(|&v| v < 1) {
                    return Err(invalid("invalid Split lengths"));
                }
                let total = sizes
                    .iter()
                    .try_fold(0usize, |acc, &v| acc.checked_add(v as usize))
                    .ok_or_else(|| invalid("Split length overflow"))?;
                let use_channel_slice = x_shape.len() == 4
                    && x_shape[0] == 1
                    && matches!(axis, 1 | -3)
                    && total == x_shape[1];
                let mut start = 0usize;
                for (name, size) in n.outputs.iter().zip(sizes) {
                    let end = start + size as usize;
                    let op = if use_channel_slice {
                        Op::Spatial(crate::Spatial::ChannelSlice { start, end, total })
                    } else {
                        Op::Spatial(crate::Spatial::Slice {
                            starts: vec![start as i64],
                            ends: vec![end as i64],
                            axes: vec![axis],
                            steps: vec![1],
                        })
                    };
                    let output = graph.add_value(name.clone(), graph.value(x).ty.clone());
                    let idx = graph.nodes.len();
                    graph.nodes.push(Node {
                        name: format!("{node_name}_{start}"),
                        op,
                        inputs: vec![x],
                        output,
                    });
                    infer_node_shape(&mut graph, idx)?;
                    name_to_val.insert(name.clone(), output);
                    start = end;
                }
            } else {
                let num_outputs = n.outputs.len();
                for (out_i, name) in n.outputs.iter().enumerate() {
                    let output = graph.add_value(name.clone(), graph.value(x).ty.clone());
                    let idx = graph.nodes.len();
                    graph.nodes.push(Node {
                        name: format!("{node_name}_{out_i}"),
                        op: Op::Spatial(crate::Spatial::SplitChunk {
                            axis,
                            index: out_i,
                            num_outputs,
                        }),
                        inputs: vec![x],
                        output,
                    });
                    infer_node_shape(&mut graph, idx)?;
                    name_to_val.insert(name.clone(), output);
                }
            }
            continue;
        }
        if n.attrs.contains_key("axis")
            && matches!(n.op_type.as_str(), "Add" | "Sub" | "Mul" | "Div" | "Pow")
        {
            let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
            let b = get_val(&n.inputs[1], &node_name, &mut graph, &mut name_to_val)?;
            if !broadcasts_as_today(n, &graph.value(a).ty.shape, &graph.value(b).ty.shape) {
                return Err(invalid("this broadcast axis of opset 6 is unsupported"));
            }
        }
        let (op, inputs) = match n.op_type.as_str() {
            "Concat" => {
                let axis = attr_int(n, "axis", 0);
                let mut skipped_empty: Vec<&[usize]> = Vec::new();
                let mut non_empty_names: Vec<&String> = Vec::with_capacity(n.inputs.len());
                for name in &n.inputs {
                    if let Some(init) = model.initializers.get(name.as_str())
                        && let Some(ax) = norm_axis(axis, init.dims.len())
                        && init.dims[ax] == 0
                        && init.dims.iter().enumerate().all(|(i, &d)| i == ax || d > 0)
                    {
                        skipped_empty.push(&init.dims);
                        continue;
                    }
                    non_empty_names.push(name);
                }
                let inputs = non_empty_names
                    .iter()
                    .map(|name| get_val(name, &node_name, &mut graph, &mut name_to_val))
                    .collect::<Result<Vec<_>>>()?;
                if inputs.is_empty() {
                    return Err(invalid("Concat requires at least one non-empty input"));
                }
                let ref_shape = &graph.value(inputs[0]).ty.shape;
                let ref_ax = norm_axis(axis, ref_shape.len())
                    .ok_or_else(|| invalid("Concat axis out of range"))?;
                for empty_dims in skipped_empty {
                    if empty_dims.len() != ref_shape.len()
                        || empty_dims
                            .iter()
                            .enumerate()
                            .any(|(i, &d)| i != ref_ax && d != ref_shape[i])
                    {
                        return Err(invalid("Concat empty initializer shape mismatch"));
                    }
                }
                if inputs.len() == 1 {
                    (Op::Identity, inputs)
                } else {
                    let all_nchw_b1 = matches!(axis, 1 | -3)
                        && inputs.iter().all(|&id| {
                            let s = &graph.value(id).ty.shape;
                            s.len() == 4 && s[0] == 1
                        });
                    let spatial = if all_nchw_b1 {
                        crate::Spatial::ConcatChannels
                    } else {
                        crate::Spatial::Concat { axis }
                    };
                    (Op::Spatial(spatial), inputs)
                }
            }
            "Slice" => {
                let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                let (starts, ends, axes, steps) = if n.inputs.len() >= 3 {
                    let starts = const_ints
                        .get(&n.inputs[1])
                        .cloned()
                        .ok_or_else(|| invalid("Slice requires constant starts"))?;
                    let ends = const_ints
                        .get(&n.inputs[2])
                        .cloned()
                        .ok_or_else(|| invalid("Slice requires constant ends"))?;
                    let axes = match n.inputs.get(3).filter(|s| !s.is_empty()) {
                        Some(k) => const_ints
                            .get(k)
                            .cloned()
                            .ok_or_else(|| invalid("Slice requires constant axes"))?,
                        None => Vec::new(),
                    };
                    let steps = match n.inputs.get(4).filter(|s| !s.is_empty()) {
                        Some(k) => const_ints
                            .get(k)
                            .cloned()
                            .ok_or_else(|| invalid("Slice requires constant steps"))?,
                        None => Vec::new(),
                    };
                    (starts, ends, axes, steps)
                } else {
                    let starts = attr_ints(n, "starts")
                        .ok_or_else(|| invalid("Slice requires starts attribute"))?;
                    let ends = attr_ints(n, "ends")
                        .ok_or_else(|| invalid("Slice requires ends attribute"))?;
                    let axes = attr_ints(n, "axes").unwrap_or_default();
                    (starts, ends, axes, Vec::new())
                };
                (
                    Op::Spatial(crate::Spatial::Slice {
                        starts,
                        ends,
                        axes,
                        steps,
                    }),
                    vec![x],
                )
            }
            "Shape" => {
                let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                let sh = &graph.value(x).ty.shape;
                let bound = |key: &str, default: i64| {
                    let (v, rank) = (attr_int(n, key, default), sh.len() as i64);
                    (if v < 0 { v + rank } else { v }).clamp(0, rank) as usize
                };
                let (start, end) = (bound("start", 0), bound("end", i64::MAX));
                let sh = sh[start..end.max(start)].iter();
                let sh: Vec<i64> = sh.map(|&d| d as i64).collect();
                let fdata: Vec<f32> = sh.iter().map(|&d| d as f32).collect();
                let len = sh.len();
                const_ints.insert(out_name.clone(), sh);
                (
                    Op::Constant(WeightTensor {
                        dims: vec![len],
                        data: fdata,
                    }),
                    vec![],
                )
            }
            "ConstantOfShape" => {
                let dims_i64 = const_ints
                    .get(&n.inputs[0])
                    .ok_or_else(|| invalid("ConstantOfShape requires constant shape"))?
                    .clone();
                if dims_i64.iter().any(|&d| d < 0) {
                    return Err(invalid("negative ConstantOfShape dimension"));
                }
                let dims: Vec<usize> = dims_i64.iter().map(|&d| d as usize).collect();
                let numel = dims
                    .iter()
                    .try_fold(1usize, |a, &b| a.checked_mul(b))
                    .ok_or_else(|| invalid("ConstantOfShape size overflow"))?;
                let (fval, ival) = match n.attrs.get("value") {
                    Some(AttrValue::Tensor(t)) => (
                        t.f32_data.first().copied().unwrap_or(0.0),
                        t.i64_data.first().copied(),
                    ),
                    _ => (0.0, None),
                };
                if let Some(iv) = ival {
                    const_ints.insert(out_name.clone(), vec![iv; numel]);
                }
                (
                    Op::Constant(WeightTensor {
                        dims,
                        data: vec![fval; numel],
                    }),
                    vec![],
                )
            }
            "Conv" => {
                let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                let w_init = weight(&n.inputs[1])?;
                let bias = if n.inputs.len() > 2 && !n.inputs[2].is_empty() {
                    Some(
                        model
                            .initializers
                            .get(&n.inputs[2])
                            .ok_or_else(|| IrError::MissingTensor {
                                name: n.inputs[2].clone(),
                                node: node_name.clone(),
                            })?
                            .f32_data
                            .clone(),
                    )
                } else {
                    None
                };
                let st = attr_ints(n, "strides").unwrap_or_else(|| vec![1, 1]);
                let pd = attr_ints(n, "pads").unwrap_or_else(|| vec![0, 0, 0, 0]);
                let dl = attr_ints(n, "dilations").unwrap_or_else(|| vec![1, 1]);
                let groups = attr_int(n, "group", 1).max(1) as usize;
                (
                    Op::Conv2d {
                        weight: to_weight(w_init),
                        bias,
                        strides: [st[0] as usize, *st.get(1).unwrap_or(&st[0]) as usize],
                        pads: [
                            pd[0] as usize,
                            *pd.get(1).unwrap_or(&0) as usize,
                            *pd.get(2).unwrap_or(&pd[0]) as usize,
                            *pd.get(3).unwrap_or(&pd[1]) as usize,
                        ],
                        dilations: [dl[0] as usize, *dl.get(1).unwrap_or(&dl[0]) as usize],
                        groups,
                        act: FusedAct::None,
                    },
                    vec![x],
                )
            }
            "Gemm" => {
                let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                let w_init = weight(&n.inputs[1])?;
                if attr_int(n, "transA", 0) != 0 || w_init.dims.len() != 2 {
                    return Err(invalid("Gemm requires transA=0 and a matrix initializer"));
                }
                let trans_b = attr_int(n, "transB", 0) != 0;
                let alpha = attr_float(n, "alpha", 1.0);
                let beta = attr_float(n, "beta", 1.0);
                let (oc, ic, mut w_data) = if trans_b {
                    (w_init.dims[0], w_init.dims[1], w_init.f32_data.clone())
                } else {
                    let rows = w_init.dims[0];
                    let cols = w_init.dims[1];
                    (cols, rows, transpose_2d(&w_init.f32_data, rows, cols))
                };
                if (alpha - 1.0).abs() > 1e-7 {
                    for v in &mut w_data {
                        *v *= alpha;
                    }
                }
                let bias = if n.inputs.len() > 2 && !n.inputs[2].is_empty() {
                    let mut b = model
                        .initializers
                        .get(&n.inputs[2])
                        .ok_or_else(|| IrError::MissingTensor {
                            name: n.inputs[2].clone(),
                            node: node_name.clone(),
                        })?
                        .f32_data
                        .clone();
                    let dims = &model.initializers[&n.inputs[2]].dims;
                    if b.len() > 1 && dims.last() != Some(&oc) {
                        return Err(invalid("Gemm bias must have one value per output"));
                    }
                    if (beta - 1.0).abs() > 1e-7 {
                        for v in &mut b {
                            *v *= beta;
                        }
                    }
                    Some(b)
                } else {
                    None
                };
                (
                    Op::Linear {
                        weight: WeightTensor {
                            dims: vec![oc, ic],
                            data: w_data,
                        },
                        bias,
                        act: FusedAct::None,
                    },
                    vec![x],
                )
            }
            "MatMul" => {
                let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                if let Some(w_init) = model.initializers.get(&n.inputs[1])
                    && w_init.dims.len() == 2
                {
                    // ONNX MatMul(x, W[IC, OC]) -> Linear(weight[OC, IC])
                    let ic = w_init.dims[0];
                    let oc = w_init.dims[1];
                    let w_t = transpose_2d(&w_init.f32_data, ic, oc);
                    (
                        Op::Linear {
                            weight: WeightTensor {
                                dims: vec![oc, ic],
                                data: w_t,
                            },
                            bias: None,
                            act: FusedAct::None,
                        },
                        vec![a],
                    )
                } else {
                    let b = get_val(&n.inputs[1], &node_name, &mut graph, &mut name_to_val)?;
                    (Op::MatMul, vec![a, b])
                }
            }
            "BatchNormalization" => {
                if attr_int(n, "training_mode", 0) != 0 {
                    return Err(invalid("training BatchNormalization is unsupported"));
                }
                let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                let get_init = |idx: usize| -> Result<Vec<f32>> {
                    Ok(model
                        .initializers
                        .get(&n.inputs[idx])
                        .ok_or_else(|| IrError::MissingTensor {
                            name: n.inputs[idx].clone(),
                            node: node_name.clone(),
                        })?
                        .f32_data
                        .clone())
                };
                (
                    Op::BatchNorm {
                        scale: get_init(1)?,
                        bias: get_init(2)?,
                        mean: get_init(3)?,
                        var: get_init(4)?,
                        eps: attr_float(n, "epsilon", 1e-5),
                    },
                    vec![x],
                )
            }
            "LayerNormalization" => {
                let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                let axis = attr_int(n, "axis", -1);
                let rank = graph.value(x).ty.shape.len();
                if norm_axis(axis, rank) != Some(rank.saturating_sub(1)) {
                    return Err(invalid(
                        "LayerNormalization currently requires last-axis normalization",
                    ));
                }
                let gamma = model
                    .initializers
                    .get(&n.inputs[1])
                    .ok_or_else(|| IrError::MissingTensor {
                        name: n.inputs[1].clone(),
                        node: node_name.clone(),
                    })?
                    .f32_data
                    .clone();
                let beta = if let Some(bname) = n.inputs.get(2).filter(|s| !s.is_empty()) {
                    Some(
                        model
                            .initializers
                            .get(bname)
                            .ok_or_else(|| IrError::MissingTensor {
                                name: bname.clone(),
                                node: node_name.clone(),
                            })?
                            .f32_data
                            .clone(),
                    )
                } else {
                    None
                };
                let eps = attr_float(n, "epsilon", 1e-5);
                let d = graph.value(x).ty.shape[rank - 1];
                for t in n.inputs[1..]
                    .iter()
                    .filter_map(|k| model.initializers.get(k))
                {
                    if t.f32_data.len() > 1 && t.dims.last() != Some(&d) {
                        return Err(invalid("LayerNormalization scale or bias axes"));
                    }
                }
                let spread = |v: Vec<f32>| match v.len() {
                    k if k == d => Ok(v),
                    1 => Ok(vec![v[0]; d]),
                    _ => Err(invalid("LayerNormalization scale or bias does not match")),
                };
                let gamma = spread(gamma)?;
                let beta = beta.map(spread).transpose()?;
                (Op::LayerNorm { gamma, beta, eps }, vec![x])
            }
            "Relu" => {
                let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                (Op::Relu, vec![x])
            }
            "Clip" => {
                let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                let bound = |i: usize, key: &str, default: f32| -> Result<f32> {
                    let Some(name) = n.inputs.get(i).filter(|s| !s.is_empty()) else {
                        return Ok(attr_float(n, key, default));
                    };
                    match model.initializers.get(name).map(|t| t.f32_data.as_slice()) {
                        Some([v]) => Ok(*v),
                        _ => Err(invalid("Clip requires static scalar bounds")),
                    }
                };
                // Finite sentinels survive the JSON/MessagePack plan round trip.
                let min = bound(1, "min", f32::MIN)?;
                let max = bound(2, "max", f32::MAX)?;
                let min = if min == f32::NEG_INFINITY {
                    f32::MIN
                } else {
                    min
                };
                let max = if max == f32::INFINITY { f32::MAX } else { max };
                // ONNX gives `max` everywhere if the bounds cross.
                let min = min.min(max);
                if !min.is_finite() || !max.is_finite() {
                    return Err(invalid("invalid Clip interval"));
                }
                (Op::Clip { min, max }, vec![x])
            }
            "Gelu" => {
                let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                match attr_str(n, "approximate") {
                    "tanh" => (Op::Gelu, vec![x]),
                    "" | "none" => (Op::Unary(Unary::GeluErf), vec![x]),
                    _ => return Err(invalid("unknown Gelu approximation")),
                }
            }
            "Silu" | "Swish" | "swish" => {
                let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                match attr_float(n, "alpha", 1.0) {
                    1.0 => (Op::Silu, vec![x]),
                    a => (Op::Mul, lower_swish(&mut graph, &node_name, x, a)?),
                }
            }
            "Elu" => {
                let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                let alpha = attr_float(n, "alpha", 1.0);
                (Op::Elu { alpha }, vec![x])
            }
            "Tanh" => {
                let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                (Op::Tanh, vec![x])
            }
            "Sigmoid" => {
                let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                (Op::Sigmoid, vec![x])
            }
            "Softmax" => {
                let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                let rank = graph.value(x).ty.shape.len();
                let default = if model.opset < 13 { 1 } else { -1 };
                let axis = attr_int(n, "axis", default);
                let ax = norm_axis(axis, rank).ok_or_else(|| invalid("Softmax axis"))?;
                if model.opset >= 13 || ax + 1 == rank {
                    let axis = attr_int(n, "axis", -1) as i32;
                    (Op::Softmax { axis }, vec![x])
                } else {
                    lower_flat_softmax(&mut graph, &node_name, x, ax)?
                }
            }
            "Pad" => {
                let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                let pads = if let Some(p) = attr_ints(n, "pads") {
                    p
                } else if let Some(k) = n.inputs.get(1).filter(|s| !s.is_empty()) {
                    const_ints
                        .get(k)
                        .cloned()
                        .ok_or_else(|| invalid("Pad requires constant pads"))?
                } else {
                    return Err(invalid("Pad missing pads"));
                };
                let value = if let Some(k) = n.inputs.get(2).filter(|s| !s.is_empty()) {
                    model
                        .initializers
                        .get(k)
                        .and_then(|t| t.f32_data.first().copied())
                        .ok_or_else(|| invalid("Pad requires constant fill value"))?
                } else {
                    attr_float(n, "value", 0.0)
                };
                let mode = match attr_str(n, "mode") {
                    "" | "constant" => PadMode::Constant,
                    "reflect" => PadMode::Reflect,
                    "edge" => PadMode::Edge,
                    _ => return Err(invalid("unsupported Pad mode")),
                };
                (Op::Pad { pads, value, mode }, vec![x])
            }
            "MaxPool" => {
                let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                let ks = attr_ints(n, "kernel_shape").unwrap_or_else(|| vec![2, 2]);
                let st = attr_ints(n, "strides").unwrap_or_else(|| vec![1, 1]);
                let pd = attr_ints(n, "pads").unwrap_or_else(|| vec![0, 0, 0, 0]);
                (
                    Op::MaxPool2d {
                        kernel: [ks[0] as usize, *ks.get(1).unwrap_or(&ks[0]) as usize],
                        strides: [st[0] as usize, *st.get(1).unwrap_or(&st[0]) as usize],
                        pads: [
                            pd[0] as usize,
                            *pd.get(1).unwrap_or(&0) as usize,
                            *pd.get(2).unwrap_or(&pd[0]) as usize,
                            *pd.get(3).unwrap_or(&pd[1]) as usize,
                        ],
                    },
                    vec![x],
                )
            }
            "AveragePool" => {
                let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                let ks = attr_ints(n, "kernel_shape").unwrap_or_else(|| vec![2, 2]);
                let st = attr_ints(n, "strides").unwrap_or_else(|| vec![1, 1]);
                let pd = attr_ints(n, "pads").unwrap_or_else(|| vec![0, 0, 0, 0]);
                (
                    Op::AvgPool2d {
                        kernel: [ks[0] as usize, *ks.get(1).unwrap_or(&ks[0]) as usize],
                        strides: [st[0] as usize, *st.get(1).unwrap_or(&st[0]) as usize],
                        pads: [
                            pd[0] as usize,
                            *pd.get(1).unwrap_or(&0) as usize,
                            *pd.get(2).unwrap_or(&pd[0]) as usize,
                            *pd.get(3).unwrap_or(&pd[1]) as usize,
                        ],
                    },
                    vec![x],
                )
            }
            "GlobalAveragePool" => {
                let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                (Op::GlobalAvgPool, vec![x])
            }
            "Add" => {
                let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                let b = get_val(&n.inputs[1], &node_name, &mut graph, &mut name_to_val)?;
                (Op::Add, vec![a, b])
            }
            "Sub" => {
                let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                let b = get_val(&n.inputs[1], &node_name, &mut graph, &mut name_to_val)?;
                (Op::Sub, vec![a, b])
            }
            "Mul" => {
                let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                let b = get_val(&n.inputs[1], &node_name, &mut graph, &mut name_to_val)?;
                (Op::Mul, vec![a, b])
            }
            "Div" => {
                let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                let b = get_val(&n.inputs[1], &node_name, &mut graph, &mut name_to_val)?;
                if result_type.is_some() {
                    let q = format!("{node_name}_quotient");
                    let q = push_node(&mut graph, q, Op::Div, vec![a, b])?;
                    (Op::Unary(Unary::Trunc), vec![q])
                } else {
                    (Op::Div, vec![a, b])
                }
            }
            "Pow" => {
                let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                let b = get_val(&n.inputs[1], &node_name, &mut graph, &mut name_to_val)?;
                // Whole exponents of 0 or more keep integers whole.
                let whole_power = (model.initializers.get(&n.inputs[1]))
                    .is_some_and(|t| t.f32_data.iter().all(|&e| e >= 0.0 && e.fract() == 0.0));
                if result_type.is_some() && !whole_power {
                    return Err(invalid("integer Pow requires constant whole exponents"));
                }
                (Op::Pow, vec![a, b])
            }
            "Sqrt" => {
                let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                (Op::Sqrt, vec![a])
            }
            "ReduceMean" | "ReduceSum" | "ReduceMax" | "ReduceMin" | "ReduceL2" => {
                let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                let axes = if let Some(ax) = attr_ints(n, "axes") {
                    ax
                } else if let Some(k) = n.inputs.get(1).filter(|s| !s.is_empty()) {
                    const_ints
                        .get(k)
                        .cloned()
                        .ok_or_else(|| invalid("Reduce requires constant axes"))?
                } else {
                    vec![]
                };
                let keepdims = attr_int(n, "keepdims", 1) != 0;
                let noop = axes.is_empty() && attr_int(n, "noop_with_empty_axes", 0) != 0;
                let op = match n.op_type.as_str() {
                    "ReduceL2" if noop => return Err(invalid("ReduceL2 requires axes")),
                    _ if noop => Op::Identity,
                    "ReduceMean" => Op::ReduceMean { axes, keepdims },
                    "ReduceSum" => Op::ReduceSum { axes, keepdims },
                    "ReduceMax" => Op::ReduceMax { axes, keepdims },
                    "ReduceMin" => Op::ReduceMin { axes, keepdims },
                    _ => Op::ReduceL2 { axes, keepdims },
                };
                match op {
                    Op::ReduceL2 { .. } if result_type.is_some() => {
                        return Err(invalid("integer ReduceL2 is unsupported"));
                    }
                    Op::ReduceMean { axes, keepdims } if result_type.is_some() => {
                        let mean = lower_integer_mean(&mut graph, &node_name, a, axes, keepdims)?;
                        (Op::Unary(Unary::Trunc), vec![mean])
                    }
                    op => (op, vec![a]),
                }
            }
            "Squeeze" => {
                let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                let axes = if let Some(ax) = attr_ints(n, "axes") {
                    ax
                } else if let Some(k) = n.inputs.get(1).filter(|s| !s.is_empty()) {
                    const_ints
                        .get(k)
                        .cloned()
                        .ok_or_else(|| invalid("Squeeze requires constant axes"))?
                } else {
                    vec![]
                };
                if let Some(ci) = const_ints.get(&n.inputs[0]).cloned() {
                    const_ints.insert(out_name.clone(), ci);
                }
                (Op::Squeeze { axes }, vec![a])
            }
            "Unsqueeze" => {
                let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                let axes = if let Some(ax) = attr_ints(n, "axes") {
                    ax
                } else if let Some(k) = n.inputs.get(1).filter(|s| !s.is_empty()) {
                    const_ints
                        .get(k)
                        .cloned()
                        .ok_or_else(|| invalid("Unsqueeze requires constant axes"))?
                } else {
                    return Err(invalid("Unsqueeze requires axes"));
                };
                if let Some(ci) = const_ints.get(&n.inputs[0]).cloned() {
                    const_ints.insert(out_name.clone(), ci);
                }
                (Op::Unsqueeze { axes }, vec![a])
            }
            "Expand" => {
                let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                let shape = const_ints
                    .get(&n.inputs[1])
                    .cloned()
                    .ok_or_else(|| invalid("Expand requires a constant target shape"))?;
                (Op::Expand { shape }, vec![a])
            }
            "Gather" => {
                let data = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                let indices = get_val(&n.inputs[1], &node_name, &mut graph, &mut name_to_val)?;
                let axis = attr_int(n, "axis", 0);
                (Op::Gather { axis }, vec![data, indices])
            }
            "GatherND" => {
                let data = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                let indices = get_val(&n.inputs[1], &node_name, &mut graph, &mut name_to_val)?;
                let batch_dims = usize::try_from(attr_int(n, "batch_dims", 0))
                    .map_err(|_| invalid("negative GatherND batch_dims"))?;
                (Op::GatherNd { batch_dims }, vec![data, indices])
            }
            "Where" => {
                let cond = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                let x = get_val(&n.inputs[1], &node_name, &mut graph, &mut name_to_val)?;
                let y = get_val(&n.inputs[2], &node_name, &mut graph, &mut name_to_val)?;
                (Op::Where, vec![cond, x, y])
            }
            "Tile" => {
                let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                let repeats = const_ints
                    .get(&n.inputs[1])
                    .cloned()
                    .ok_or_else(|| invalid("Tile requires constant repeats"))?;
                (Op::Tile { repeats }, vec![a])
            }
            "Flatten" => {
                let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                let axis = usize::try_from(attr_int(n, "axis", 1))
                    .map_err(|_| invalid("negative Flatten axis is unsupported"))?;
                (Op::Flatten { axis }, vec![a])
            }
            "Reshape" => {
                let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                let target = const_ints
                    .get(&n.inputs[1])
                    .cloned()
                    .ok_or_else(|| invalid("Reshape requires a constant shape"))?;
                let allowzero = attr_int(n, "allowzero", 0) != 0;
                if let Some(ci) = const_ints.get(&n.inputs[0]).cloned() {
                    const_ints.insert(out_name.clone(), ci);
                }
                (Op::Reshape { target, allowzero }, vec![a])
            }
            "Transpose" => {
                let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                let perm = match attr_ints(n, "perm") {
                    Some(p) => p.into_iter().map(|v| v as usize).collect(),
                    None => (0..graph.value(a).ty.shape.len()).rev().collect(),
                };
                (Op::Transpose { perm }, vec![a])
            }
            "Identity" | "Dropout" | "Cast" => {
                if n.op_type == "Dropout" && n.inputs.get(2).is_some_and(|s| !s.is_empty()) {
                    return Err(invalid("expected inference Dropout without training input"));
                }
                if let Some(mut ci) = const_ints.get(&n.inputs[0]).cloned() {
                    if n.op_type == "Cast" {
                        ci.iter_mut()
                            .for_each(|v| *v = cast_integer(*v, result_type));
                    }
                    const_ints.insert(out_name.clone(), ci);
                }
                let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                let op = if n.op_type == "Cast" {
                    cast_op(attr_int(n, "to", 0), whole.get(&n.inputs[0]).copied())
                        .ok_or_else(|| invalid("unsupported Cast types"))?
                } else {
                    Op::Identity
                };
                (op, vec![a])
            }
            "Constant" => {
                let wt = match n.attrs.get("value") {
                    Some(AttrValue::Tensor(t)) => {
                        if !t.i64_data.is_empty() {
                            const_ints.insert(out_name.clone(), t.i64_data.clone());
                        }
                        to_weight(t)
                    }
                    _ => return Err(invalid("missing Constant data")),
                };
                (Op::Constant(wt), vec![])
            }
            other => {
                return Err(IrError::UnsupportedOp {
                    op_type: other.to_string(),
                    node: node_name,
                });
            }
        };

        let (op, inputs) = match result_type {
            Some(Whole::Integer { bits, signed })
                if matches!(op, Op::Add | Op::Sub | Op::Mul) && (bits < 32 || !signed) =>
            {
                if bits >= 32 || (bits == 16 && op == Op::Mul) {
                    return Err(invalid("this integer arithmetic doesn't fit in FP32"));
                }
                // Narrow integers wrap around.
                let y = push_node(&mut graph, format!("{node_name}_wide"), op, inputs)?;
                (Op::Unary(Unary::Wrap { bits, signed }), vec![y])
            }
            _ => (op, inputs),
        };

        let out_id = graph.add_value(
            out_name.clone(),
            TensorType {
                shape: vec![],
                dtype: DType::F32,
                layout: Layout::RowMajor,
            },
        );
        name_to_val.insert(out_name, out_id);
        let idx = graph.nodes.len();
        graph.nodes.push(Node {
            name: node_name,
            op,
            inputs,
            output: out_id,
        });
        infer_node_shape(&mut graph, idx)?;
    }

    for out in &model.outputs {
        if let Some(&vid) = name_to_val.get(&out.name) {
            graph.outputs.push(vid);
        } else {
            return Err(IrError::MissingTensor {
                name: out.name.clone(),
                node: graph.name.clone(),
            });
        }
    }

    infer_shapes(&mut graph)?;
    // Some exports use ReduceMean over H and W in place of adaptive average pooling.
    let mut lowered = Vec::with_capacity(graph.nodes.len());
    for mut node in std::mem::take(&mut graph.nodes) {
        if let Op::ReduceMean { axes, keepdims } = &node.op
            && graph.value(node.inputs[0]).ty.shape.len() == 4
            && axes.len() == 2
            && axes.iter().any(|&a| matches!(a, 2 | -2))
            && axes.iter().any(|&a| matches!(a, 3 | -1))
        {
            if *keepdims {
                node.op = Op::GlobalAvgPool;
            } else {
                let mut ty = graph.value(node.output).ty.clone();
                ty.shape.extend([1, 1]);
                ty.layout = Layout::Nchw;
                let name = format!("{}_gap", node.name);
                let output = graph.add_value(name.clone(), ty);
                lowered.push(Node {
                    name,
                    op: Op::GlobalAvgPool,
                    inputs: node.inputs,
                    output,
                });
                node.inputs = vec![output];
                node.op = Op::Flatten { axis: 1 };
            }
        }
        lowered.push(node);
    }
    graph.nodes = lowered;
    Ok(graph)
}

fn infer_node_shape(graph: &mut Graph, idx: usize) -> Result<()> {
    let node = &graph.nodes[idx];
    let invalid = |message: &str| IrError::ShapeError {
        node: node.name.clone(),
        message: message.into(),
    };
    let extent = |d: usize, k: usize, l: usize, r: usize, s: usize| -> Result<usize> {
        d.checked_add(l)
            .and_then(|v| v.checked_add(r))
            .and_then(|v| v.checked_sub(k))
            .and_then(|v| v.checked_div(s))
            .map(|v| v + 1)
            .ok_or_else(|| invalid("invalid kernel, stride or spatial extent"))
    };
    let out_ty = match &node.op {
        Op::Spatial(op) => {
            let shapes: Vec<_> = node
                .inputs
                .iter()
                .map(|&id| graph.value(id).ty.shape.as_slice())
                .collect();
            let shape = op
                .shape(&shapes)
                .ok_or_else(|| invalid("invalid channel split, concat or resize"))?;
            let layout = if shape.len() == 4 {
                Layout::Nchw
            } else {
                Layout::RowMajor
            };
            TensorType {
                shape,
                dtype: DType::F32,
                layout,
            }
        }
        Op::Constant(w) => TensorType {
            shape: w.dims.clone(),
            dtype: DType::F32,
            layout: Layout::RowMajor,
        },
        Op::Conv2d {
            weight,
            strides,
            pads,
            dilations,
            groups,
            bias,
            ..
        } => {
            let in_sh = &graph.value(node.inputs[0]).ty.shape;
            if in_sh.len() != 4 {
                return Err(IrError::ShapeError {
                    node: node.name.clone(),
                    message: format!("Conv2d expects 4D input, got {in_sh:?}"),
                });
            }
            if weight.dims.len() != 4
                || weight.dims.contains(&0)
                || *groups == 0
                || weight.dims[1].checked_mul(*groups) != Some(in_sh[1])
                || !weight.dims[0].is_multiple_of(*groups)
                || bias.as_ref().is_some_and(|b| b.len() != weight.dims[0])
            {
                return Err(invalid("invalid Conv weight, bias or group geometry"));
            }
            let (n, _c, h, w) = (in_sh[0], in_sh[1], in_sh[2], in_sh[3]);
            let (oc, kh, kw) = (weight.dims[0], weight.dims[2], weight.dims[3]);
            let eff_kh = dilations[0] * (kh - 1) + 1;
            let eff_kw = dilations[1] * (kw - 1) + 1;
            let oh = extent(h, eff_kh, pads[0], pads[2], strides[0])?;
            let ow = extent(w, eff_kw, pads[1], pads[3], strides[1])?;
            TensorType {
                shape: vec![n, oc, oh, ow],
                dtype: DType::F32,
                layout: Layout::Nchw,
            }
        }
        Op::Linear { weight, bias, .. } => {
            let mut sh = graph.value(node.inputs[0]).ty.shape.clone();
            if weight.dims.len() != 2
                || weight.dims.contains(&0)
                || sh.last() != weight.dims.get(1)
                || bias.as_ref().is_some_and(|b| b.len() != weight.dims[0])
            {
                return Err(invalid("linear input, weight or bias mismatch"));
            }
            if let Some(last) = sh.last_mut() {
                *last = weight.dims[0];
            }
            TensorType {
                shape: sh,
                dtype: DType::F32,
                layout: Layout::RowMajor,
            }
        }
        Op::SwiGlu { w_down, .. } => {
            let mut sh = graph.value(node.inputs[0]).ty.shape.clone();
            if let Some(last) = sh.last_mut() {
                *last = w_down.dims[0];
            }
            TensorType {
                shape: sh,
                dtype: DType::F32,
                layout: Layout::RowMajor,
            }
        }
        Op::MatMul => {
            let a = &graph.value(node.inputs[0]).ty.shape;
            let b = &graph.value(node.inputs[1]).ty.shape;
            if a.len() < 2 || b.len() < 2 {
                return Err(invalid("MatMul requires >= 2D inputs"));
            }
            let m = a[a.len() - 2];
            let k_a = a[a.len() - 1];
            let k_b = b[b.len() - 2];
            let n = b[b.len() - 1];
            if k_a != k_b {
                return Err(invalid("MatMul inner dimension mismatch"));
            }
            let mut sh = broadcast_shape(&a[..a.len() - 2], &b[..b.len() - 2])
                .ok_or_else(|| invalid("MatMul batch broadcast mismatch"))?;
            sh.push(m);
            sh.push(n);
            TensorType {
                shape: sh,
                dtype: DType::F32,
                layout: Layout::RowMajor,
            }
        }
        Op::GqaAttention { .. } => graph.value(node.inputs[0]).ty.clone(),
        Op::Pad { pads, mode, .. } => {
            let in_sh = &graph.value(node.inputs[0]).ty.shape;
            if pads.len() != 2 * in_sh.len() || pads.iter().any(|&p| p < 0) {
                return Err(invalid("invalid Pad specification"));
            }
            let rank = in_sh.len();
            if *mode == PadMode::Reflect
                && (0..2 * rank).any(|k| pads[k] > 0 && pads[k] as usize >= in_sh[k % rank])
            {
                return Err(invalid("reflected padding must be shorter than the axis"));
            }
            let mut out = Vec::with_capacity(rank);
            for d in 0..rank {
                let dim = in_sh[d]
                    .checked_add(pads[d] as usize)
                    .and_then(|v| v.checked_add(pads[d + rank] as usize))
                    .ok_or_else(|| invalid("Pad dimension overflow"))?;
                out.push(dim);
            }
            TensorType {
                layout: if out.len() == 4 {
                    Layout::Nchw
                } else {
                    Layout::RowMajor
                },
                shape: out,
                dtype: DType::F32,
            }
        }
        Op::MaxPool2d {
            kernel,
            strides,
            pads,
        }
        | Op::AvgPool2d {
            kernel,
            strides,
            pads,
        } => {
            let in_sh = &graph.value(node.inputs[0]).ty.shape;
            if in_sh.len() != 4 {
                return Err(invalid("pool requires NCHW input"));
            }
            let (n, c, h, w) = (in_sh[0], in_sh[1], in_sh[2], in_sh[3]);
            let oh = extent(h, kernel[0], pads[0], pads[2], strides[0])?;
            let ow = extent(w, kernel[1], pads[1], pads[3], strides[1])?;
            TensorType {
                shape: vec![n, c, oh, ow],
                dtype: DType::F32,
                layout: Layout::Nchw,
            }
        }
        Op::GlobalAvgPool => {
            let in_sh = &graph.value(node.inputs[0]).ty.shape;
            if in_sh.len() != 4 {
                return Err(invalid("global pool requires NCHW input"));
            }
            TensorType {
                shape: vec![in_sh[0], in_sh[1], 1, 1],
                dtype: DType::F32,
                layout: Layout::Nchw,
            }
        }
        Op::Flatten { axis } => {
            let in_sh = &graph.value(node.inputs[0]).ty.shape;
            if *axis > in_sh.len() {
                return Err(invalid("Flatten axis out of range"));
            }
            let d0: usize = in_sh[..*axis].iter().product();
            let d1: usize = in_sh[*axis..].iter().product();
            TensorType {
                shape: vec![d0.max(1), d1.max(1)],
                dtype: DType::F32,
                layout: Layout::RowMajor,
            }
        }
        Op::Reshape { target, allowzero } => {
            let total = graph.value(node.inputs[0]).ty.numel();
            let input = &graph.value(node.inputs[0]).ty.shape;
            let mut out = Vec::with_capacity(target.len());
            let mut neg_idx = None;
            let mut known = 1usize;
            for (i, &d) in target.iter().enumerate() {
                let size = match d {
                    -1 if neg_idx.is_none() => {
                        neg_idx = Some(i);
                        1
                    }
                    0 if !*allowzero => *input
                        .get(i)
                        .ok_or_else(|| invalid("Reshape zero out of range"))?,
                    0 => 0,
                    1.. => d as usize,
                    _ => return Err(invalid("invalid Reshape dimension")),
                };
                known = known
                    .checked_mul(size)
                    .ok_or_else(|| invalid("Reshape overflow"))?;
                out.push(size);
            }
            if known == 0 || !total.is_multiple_of(known) || (neg_idx.is_none() && known != total) {
                return Err(invalid("Reshape changes the element count"));
            }
            if let Some(i) = neg_idx {
                out[i] = total / known;
            }
            TensorType {
                layout: if out.len() == 4 {
                    Layout::Nchw
                } else {
                    Layout::RowMajor
                },
                shape: out,
                dtype: DType::F32,
            }
        }
        Op::Transpose { perm } => {
            let in_sh = &graph.value(node.inputs[0]).ty.shape;
            if !perm.is_empty()
                && (perm.len() != in_sh.len() || (0..in_sh.len()).any(|i| !perm.contains(&i)))
            {
                return Err(invalid("invalid Transpose permutation"));
            }
            let out: Vec<usize> = if perm.is_empty() {
                in_sh.iter().copied().rev().collect()
            } else {
                perm.iter().map(|&p| in_sh[p]).collect()
            };
            TensorType {
                layout: if out.len() == 4 {
                    Layout::Nchw
                } else {
                    Layout::RowMajor
                },
                shape: out,
                dtype: DType::F32,
            }
        }
        Op::BatchNorm {
            scale,
            bias,
            mean,
            var,
            ..
        } => {
            let ty = &graph.value(node.inputs[0]).ty;
            if ty.shape.len() != 4
                || [scale, bias, mean, var]
                    .iter()
                    .any(|v| v.len() != ty.shape[1])
            {
                return Err(invalid(
                    "expected NCHW BatchNormalization with channel parameters",
                ));
            }
            ty.clone()
        }
        Op::ReduceMean { axes, keepdims }
        | Op::ReduceSum { axes, keepdims }
        | Op::ReduceMax { axes, keepdims }
        | Op::ReduceMin { axes, keepdims }
        | Op::ReduceL2 { axes, keepdims } => {
            let in_sh = &graph.value(node.inputs[0]).ty.shape;
            let out = infer_reduce_shape(in_sh, axes, *keepdims)
                .ok_or_else(|| invalid("Reduce axis out of range"))?;
            TensorType {
                shape: out,
                dtype: DType::F32,
                layout: Layout::RowMajor,
            }
        }
        Op::Squeeze { axes } => {
            let in_sh = &graph.value(node.inputs[0]).ty.shape;
            let norm: Vec<usize> = if axes.is_empty() {
                in_sh
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &d)| (d == 1).then_some(i))
                    .collect()
            } else {
                let mut v = Vec::with_capacity(axes.len());
                for &a in axes {
                    let ax = norm_axis(a, in_sh.len())
                        .ok_or_else(|| invalid("Squeeze axis out of range"))?;
                    if in_sh[ax] != 1 {
                        return Err(invalid("Squeeze axis dimension is not 1"));
                    }
                    v.push(ax);
                }
                v
            };
            let out: Vec<usize> = in_sh
                .iter()
                .enumerate()
                .filter_map(|(i, &d)| (!norm.contains(&i)).then_some(d))
                .collect();
            TensorType {
                layout: if out.len() == 4 {
                    Layout::Nchw
                } else {
                    Layout::RowMajor
                },
                shape: out,
                dtype: DType::F32,
            }
        }
        Op::Unsqueeze { axes } => {
            let in_sh = &graph.value(node.inputs[0]).ty.shape;
            let out_rank = in_sh.len() + axes.len();
            let mut norm = Vec::with_capacity(axes.len());
            for &a in axes {
                let ax =
                    norm_axis(a, out_rank).ok_or_else(|| invalid("Unsqueeze axis out of range"))?;
                norm.push(ax);
            }
            norm.sort_unstable();
            norm.dedup();
            if norm.len() != axes.len() {
                return Err(invalid("duplicate Unsqueeze axes"));
            }
            let mut out = Vec::with_capacity(out_rank);
            let mut src_i = 0usize;
            for d in 0..out_rank {
                if norm.contains(&d) {
                    out.push(1);
                } else {
                    out.push(in_sh[src_i]);
                    src_i += 1;
                }
            }
            TensorType {
                layout: if out.len() == 4 {
                    Layout::Nchw
                } else {
                    Layout::RowMajor
                },
                shape: out,
                dtype: DType::F32,
            }
        }
        Op::Expand { shape } => {
            let in_sh = &graph.value(node.inputs[0]).ty.shape;
            if shape.iter().any(|&d| d <= 0) {
                return Err(invalid("Expand target shape must be positive"));
            }
            let tgt: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
            let out = broadcast_shape(in_sh, &tgt)
                .ok_or_else(|| invalid("incompatible Expand broadcast shape"))?;
            TensorType {
                layout: if out.len() == 4 {
                    Layout::Nchw
                } else {
                    Layout::RowMajor
                },
                shape: out,
                dtype: DType::F32,
            }
        }
        Op::Gather { axis } => {
            let data_sh = &graph.value(node.inputs[0]).ty.shape;
            let idx_sh = &graph.value(node.inputs[1]).ty.shape;
            let ax = norm_axis(*axis, data_sh.len())
                .ok_or_else(|| invalid("Gather axis out of range"))?;
            let mut out = Vec::with_capacity(data_sh.len() - 1 + idx_sh.len());
            out.extend_from_slice(&data_sh[..ax]);
            out.extend_from_slice(idx_sh);
            out.extend_from_slice(&data_sh[ax + 1..]);
            TensorType {
                layout: if out.len() == 4 {
                    Layout::Nchw
                } else {
                    Layout::RowMajor
                },
                shape: out,
                dtype: DType::F32,
            }
        }
        Op::GatherNd { batch_dims } => {
            let data_sh = &graph.value(node.inputs[0]).ty.shape;
            let idx_sh = &graph.value(node.inputs[1]).ty.shape;
            if idx_sh.is_empty() || *batch_dims >= idx_sh.len() {
                return Err(invalid("invalid GatherND indices rank"));
            }
            let k = *idx_sh.last().unwrap();
            if *batch_dims + k > data_sh.len() {
                return Err(invalid("GatherND index depth exceeds data rank"));
            }
            let mut out = Vec::new();
            out.extend_from_slice(&idx_sh[..idx_sh.len() - 1]);
            out.extend_from_slice(&data_sh[*batch_dims + k..]);
            TensorType {
                layout: if out.len() == 4 {
                    Layout::Nchw
                } else {
                    Layout::RowMajor
                },
                shape: out,
                dtype: DType::F32,
            }
        }
        Op::Where => {
            let c = &graph.value(node.inputs[0]).ty.shape;
            let x = &graph.value(node.inputs[1]).ty.shape;
            let y = &graph.value(node.inputs[2]).ty.shape;
            let cx = broadcast_shape(c, x).ok_or_else(|| invalid("Where cond/x mismatch"))?;
            let out = broadcast_shape(&cx, y).ok_or_else(|| invalid("Where x/y mismatch"))?;
            TensorType {
                layout: if out.len() == 4 {
                    Layout::Nchw
                } else {
                    Layout::RowMajor
                },
                shape: out,
                dtype: DType::F32,
            }
        }
        Op::Tile { repeats } => {
            let in_sh = &graph.value(node.inputs[0]).ty.shape;
            if repeats.len() != in_sh.len() || repeats.iter().any(|&r| r <= 0) {
                return Err(invalid("invalid Tile repeats"));
            }
            let out: Vec<usize> = in_sh
                .iter()
                .zip(repeats.iter())
                .map(|(&d, &r)| d.checked_mul(r as usize))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| invalid("Tile overflow"))?;
            TensorType {
                layout: if out.len() == 4 {
                    Layout::Nchw
                } else {
                    Layout::RowMajor
                },
                shape: out,
                dtype: DType::F32,
            }
        }
        Op::GroupNorm { scale, bias, .. } => {
            let ty = &graph.value(node.inputs[0]).ty;
            if ty.shape.len() < 3 || [scale, bias].iter().any(|v| v.len() != ty.shape[1]) {
                return Err(invalid("invalid GroupNorm parameters"));
            }
            ty.clone()
        }
        Op::ConvTranspose2d {
            weight,
            bias,
            geometry: g,
            out,
        } => {
            let sh = &graph.value(node.inputs[0]).ty.shape;
            let &[n, ic, _, _] = sh.as_slice() else {
                return Err(invalid("ConvTranspose requires NCHW input"));
            };
            if g.groups == 0
                || !ic.is_multiple_of(g.groups)
                || weight.dims.len() != 4
                || weight.dims[0] != ic
                || weight.dims[1] * g.groups != g.oc
                || bias.as_ref().is_some_and(|b| b.len() != g.oc)
            {
                return Err(invalid("invalid ConvTranspose weight, bias or groups"));
            }
            TensorType {
                shape: vec![n, g.oc, out[0], out[1]],
                dtype: DType::F32,
                layout: Layout::Nchw,
            }
        }
        Op::Resample {
            axis, taps, index, ..
        } => {
            let mut ty = graph.value(node.inputs[0]).ty.clone();
            if *axis >= ty.shape.len() || *taps == 0 {
                return Err(invalid("invalid resample axis"));
            }
            ty.shape[*axis] = index.len() / taps;
            ty
        }
        Op::Recurrent(op) => {
            let sh = &graph.value(node.inputs[0]).ty.shape;
            let &[seq, batch, input] = sh.as_slice() else {
                return Err(invalid("recurrent ops need a rank-3 input"));
            };
            let (s, dirs) = (&op.spec, op.spec.reverse.len());
            let gates = dirs * s.cell.gates() * s.hidden;
            if op.w.len() != gates * input
                || op.r.len() != gates * s.hidden
                || op.b.as_ref().is_some_and(|b| b.len() != 2 * gates)
                || op
                    .peephole
                    .as_ref()
                    .is_some_and(|p| p.len() != 3 * dirs * s.hidden)
                || s.activations.len() != dirs * s.cell.activations()
            {
                return Err(invalid("recurrent weights or activations do not match"));
            }
            TensorType {
                shape: vec![s.cell.states(), seq, dirs, batch, s.hidden],
                dtype: DType::F32,
                layout: Layout::RowMajor,
            }
        }
        Op::Add | Op::Sub | Op::Mul | Op::Div | Op::Pow | Op::Binary(_) => {
            let a = &graph.value(node.inputs[0]).ty;
            let b = &graph.value(node.inputs[1]).ty;
            let shape = broadcast_shape(&a.shape, &b.shape)
                .ok_or_else(|| invalid("incompatible broadcast dimensions"))?;
            let layout = if shape.len() == 4 {
                Layout::Nchw
            } else {
                Layout::RowMajor
            };
            TensorType {
                shape,
                dtype: DType::F32,
                layout,
            }
        }
        _ => graph.value(node.inputs[0]).ty.clone(),
    };
    if out_ty
        .shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .is_none_or(|n| n == 0 || n > u32::MAX as usize)
    {
        return Err(invalid("unsupported tensor size"));
    }
    graph.value_mut(node.output).ty = out_ty;
    Ok(())
}

/// Static shape & layout inference over all nodes in topological order.
pub fn infer_shapes(graph: &mut Graph) -> Result<()> {
    for idx in 0..graph.nodes.len() {
        infer_node_shape(graph, idx)?;
    }
    Ok(())
}
