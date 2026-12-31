// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! ONNX operators that lower to several nodes, and forms of common operators (`auto_pad`,
//! `ceil_mode`, 1-D, other axes) that reduce to the plain form.

use std::collections::HashMap;

use n40c_onnx::{AttrValue, OnnxModel, OnnxNode};

use crate::from_onnx::{
    IrError, Result, attr_float, attr_int, attr_ints, attr_str, broadcast_shape,
    broadcasts_as_today, graph_value, norm_axis, push_node,
};
use crate::ir::*;
use crate::onnx_kernels::{Activation, Binary, Cell, Recurrent};
use crate::resize::{self, Coord, NearestMode, Resampling};
use crate::{Spatial, Unary};

/// One node on its way into the graph.
pub(crate) struct Lower<'a> {
    pub graph: &'a mut Graph,
    pub values: &'a mut HashMap<String, ValueId>,
    pub ints: &'a HashMap<String, Vec<i64>>,
    pub model: &'a OnnxModel,
    pub node: &'a OnnxNode,
    pub name: &'a str,
    /// The output holds integers or booleans.
    pub whole: bool,
    /// Bits and sign of an output of 8- or 16-bit integers.
    pub narrow: Option<(u8, bool)>,
}

fn reshape(target: &[usize]) -> Op {
    Op::Reshape {
        target: target.iter().map(|&d| d as i64).collect(),
        allowzero: false,
    }
}

fn tensor(dims: Vec<usize>, data: Vec<f32>) -> Op {
    Op::Constant(WeightTensor { dims, data })
}

/// Padding before and after one axis for `auto_pad = SAME_*`. `None` if it would crop a window.
fn same_pads(input: usize, kernel: usize, stride: usize, upper: bool) -> Option<(usize, usize)> {
    let out = input.div_ceil(stride);
    // One element left over at the end lies in no window, so it needs no padding.
    let total = ((out - 1) * stride + kernel + 1)
        .checked_sub(input)?
        .saturating_sub(1);
    let small = total / 2;
    Some(if upper {
        (small, total - small)
    } else {
        (total - small, small)
    })
}

/// Window attributes of a convolution or pool, one entry per spatial axis.
struct Window {
    kernel: Vec<usize>,
    strides: Vec<usize>,
    dilations: Vec<usize>,
    begin: Vec<usize>,
    end: Vec<usize>,
}

impl Lower<'_> {
    fn error<T>(&self, message: impl Into<String>) -> Result<T> {
        Err(IrError::ShapeError {
            node: self.name.into(),
            message: message.into(),
        })
    }

    fn has(&self, i: usize) -> bool {
        self.node.inputs.get(i).is_some_and(|s| !s.is_empty())
    }

    fn input(&mut self, i: usize) -> Result<ValueId> {
        if !self.has(i) {
            return self.error(format!("missing input {i}"));
        }
        let name = &self.node.inputs[i];
        graph_value(self.model, self.graph, self.values, name, self.name)
    }

    fn shape(&self, v: ValueId) -> Vec<usize> {
        self.graph.value(v).ty.shape.clone()
    }

    fn constant(&self, i: usize) -> Option<&WeightLike> {
        self.node
            .inputs
            .get(i)
            .filter(|s| !s.is_empty())
            .and_then(|s| self.model.initializers.get(s))
    }

    fn weight(&self, i: usize, what: &str) -> Result<WeightTensor> {
        match self.constant(i) {
            Some(t) => Ok(WeightTensor {
                dims: t.dims.clone(),
                data: t.f32_data.clone(),
            }),
            None => self.error(format!("{what} must be a constant")),
        }
    }

    /// Constant spread over `len` elements if it has one.
    fn spread(&self, i: usize, what: &str, len: usize) -> Result<Vec<f32>> {
        let v = self.weight(i, what)?.data;
        match v.len() {
            n if n == len => Ok(v),
            1 => Ok(vec![v[0]; len]),
            n => self.error(format!("{what} has {n} elements, expected {len}")),
        }
    }

    fn emit(&mut self, tag: &str, op: Op, inputs: Vec<ValueId>) -> Result<ValueId> {
        push_node(self.graph, format!("{}_{tag}", self.name), op, inputs)
    }

    /// Add the node that makes output `i` of the operator.
    fn finish(&mut self, i: usize, op: Op, inputs: Vec<ValueId>) -> Result<()> {
        let Some(output) = self.node.outputs.get(i).filter(|s| !s.is_empty()) else {
            return Ok(());
        };
        let v = push_node(self.graph, output.clone(), op, inputs)?;
        if i == 0 {
            self.graph.nodes.last_mut().unwrap().name = self.name.into();
        }
        self.values.insert(output.clone(), v);
        Ok(())
    }

    fn wants(&self, i: usize) -> bool {
        self.node.outputs.get(i).is_some_and(|s| !s.is_empty())
    }

    /// Lower the node if it is one of ours. `false` leaves it to the importer's main table.
    pub fn run(&mut self) -> Result<bool> {
        let n = self.node;
        let alpha = |default: f32| attr_float(n, "alpha", default);
        let unary = match n.op_type.as_str() {
            "Exp" => Unary::Exp,
            "Log" => Unary::Log,
            "Erf" => Unary::Erf,
            "Sin" => Unary::Sin,
            "Cos" => Unary::Cos,
            "Tan" => Unary::Tan,
            "Abs" => Unary::Abs,
            "Reciprocal" => Unary::Reciprocal,
            "Softplus" => Unary::Softplus,
            "Mish" => Unary::Mish,
            "HardSwish" => Unary::HardSwish,
            "HardSigmoid" => Unary::HardSigmoid {
                alpha: alpha(0.2),
                beta: attr_float(n, "beta", 0.5),
            },
            "LeakyRelu" => Unary::LeakyRelu { alpha: alpha(0.01) },
            "Celu" => Unary::Celu { alpha: alpha(1.0) },
            "QuickGelu" => Unary::QuickGelu {
                alpha: alpha(1.702),
            },
            "Max" => return self.fold(Binary::Max),
            "Min" => return self.fold(Binary::Min),
            "PRelu" => return self.prelu(),
            "Equal" => return self.binary(Binary::Equal),
            "Less" => return self.binary(Binary::Less),
            "LessOrEqual" => return self.binary(Binary::LessOrEqual),
            "Greater" => return self.binary(Binary::Greater),
            "GreaterOrEqual" => return self.binary(Binary::GreaterOrEqual),
            "DepthToSpace" | "SpaceToDepth" => return self.blocks(),
            "GroupNormalization" | "InstanceNormalization" => return self.group_norm(),
            "BatchNormalization" => return self.batch_norm(),
            "LayerNormalization" => return self.layer_norm(),
            "LpNormalization" => return self.lp_norm(),
            "Resize" | "Upsample" => return self.resize(),
            "ConvTranspose" => return self.conv_transpose(),
            "Conv" => return self.conv(),
            "MaxPool" | "AveragePool" => return self.pool(),
            "Gemm" => return self.gemm(),
            "MatMul" => return self.vector_matmul(),
            "LogSoftmax" => return self.log_softmax(),
            "Flatten" => return self.flatten(),
            "Pad" => return self.pad(),
            "RNN" | "GRU" | "LSTM" => return self.recurrent(),
            _ => return Ok(false),
        };
        // The plan is JSON, which has no infinity or NaN.
        let finite = |key: &str| attr_float(n, key, 0.0).is_finite();
        if !finite("alpha") || !finite("beta") {
            return self.error("alpha and beta must be finite");
        }
        if matches!(unary, Unary::Celu { alpha: 0.0 }) {
            return self.error("Celu alpha is 0");
        }
        let x = self.input(0)?;
        if let Some((bits, true)) = self.narrow
            && unary == Unary::Abs
        {
            // The smallest integer stays negative.
            let wide = self.emit("wide", Op::Unary(unary), vec![x])?;
            let signed = true;
            self.finish(0, Op::Unary(Unary::Wrap { bits, signed }), vec![wide])?;
        } else {
            self.finish(0, Op::Unary(unary), vec![x])?;
        }
        Ok(true)
    }

    fn epsilon(&self) -> Result<f32> {
        let eps = attr_float(self.node, "epsilon", 1e-5);
        if eps.is_finite() {
            Ok(eps)
        } else {
            self.error("epsilon must be finite")
        }
    }

    fn fold(&mut self, f: Binary) -> Result<bool> {
        let mut acc = self.input(0)?;
        let last = self.node.inputs.len() - 1;
        if last == 0 {
            self.finish(0, Op::Identity, vec![acc])?;
        }
        for i in 1..=last {
            let b = self.input(i)?;
            if i == last {
                self.finish(0, Op::Binary(f), vec![acc, b])?;
            } else {
                acc = self.emit(&format!("{i}"), Op::Binary(f), vec![acc, b])?;
            }
        }
        Ok(true)
    }

    fn binary(&mut self, f: Binary) -> Result<bool> {
        let inputs = vec![self.input(0)?, self.input(1)?];
        if !broadcasts_as_today(self.node, &self.shape(inputs[0]), &self.shape(inputs[1])) {
            return self.error("this broadcast axis of opset 6 is unsupported");
        }
        self.finish(0, Op::Binary(f), inputs)?;
        Ok(true)
    }

    fn prelu(&mut self) -> Result<bool> {
        let (x, slope) = (self.input(0)?, self.input(1)?);
        let (a, b) = (self.shape(x), self.shape(slope));
        if broadcast_shape(&a, &b).as_ref() != Some(&a) {
            return self.error("the PRelu slope must broadcast to the input");
        }
        if self.model.opset < 7 && b.iter().product::<usize>() != 1 {
            return self.error("PRelu before opset 7 needs a single slope");
        }
        self.finish(0, Op::Binary(Binary::PRelu), vec![x, slope])?;
        Ok(true)
    }

    fn blocks(&mut self) -> Result<bool> {
        let x = self.input(0)?;
        let b = attr_int(self.node, "blocksize", 0);
        let (&[n, c, h, w], true) = (self.shape(x).as_slice(), (1..=1 << 16).contains(&b)) else {
            return self.error("expected a rank-4 input and a positive blocksize");
        };
        let b = b as usize;
        let (split, perm, out) = if self.node.op_type == "SpaceToDepth" {
            if !h.is_multiple_of(b) || !w.is_multiple_of(b) {
                return self.error("H and W must be multiples of the blocksize");
            }
            let (h, w) = (h / b, w / b);
            let out = [n, c * b * b, h, w];
            (vec![n, c, h, b, w, b], [0, 3, 5, 1, 2, 4], out)
        } else {
            if !c.is_multiple_of(b * b) {
                return self.error("C must be a multiple of the squared blocksize");
            }
            let c = c / (b * b);
            let out = [n, c, h * b, w * b];
            match attr_str(self.node, "mode") {
                "" | "DCR" => (vec![n, b, b, c, h, w], [0, 3, 4, 1, 5, 2], out),
                "CRD" => (vec![n, c, b, b, h, w], [0, 1, 4, 2, 5, 3], out),
                _ => return self.error("unknown DepthToSpace mode"),
            }
        };
        let v = self.emit("split", reshape(&split), vec![x])?;
        let perm = perm.to_vec();
        let v = self.emit("blocks", Op::Transpose { perm }, vec![v])?;
        self.finish(0, reshape(&out), vec![v])?;
        Ok(true)
    }

    fn group_norm(&mut self) -> Result<bool> {
        let x = self.input(0)?;
        let shape = self.shape(x);
        if shape.len() < 3 {
            return self.error("expected a batch, a channel and spatial axes");
        }
        let c = shape[1];
        let instance = self.node.op_type == "InstanceNormalization";
        let groups = if instance {
            c
        } else {
            usize::try_from(attr_int(self.node, "num_groups", 0)).unwrap_or(0)
        };
        if groups == 0 || !c.is_multiple_of(groups) {
            return self.error("num_groups must divide the channels");
        }
        // Opset 18 has one scale and bias per group, opset 21 one per channel.
        let per_group = !instance && self.model.opset < 21;
        let expand = |i, what| -> Result<Vec<f32>> {
            let v = self.weight(i, what)?.data;
            if v.len() != if per_group { groups } else { c } {
                return self.error(format!("{what} has {} elements", v.len()));
            }
            let times = c / v.len();
            Ok(v.iter()
                .flat_map(|&v| std::iter::repeat_n(v, times))
                .collect())
        };
        let (scale, bias) = (expand(1, "scale")?, expand(2, "bias")?);
        let op = Op::GroupNorm {
            groups,
            scale,
            bias,
            eps: self.epsilon()?,
        };
        self.finish(0, op, vec![x])?;
        Ok(true)
    }

    /// Other ranks than 4: fold the axes after the channels into one.
    fn batch_norm(&mut self) -> Result<bool> {
        let x = self.input(0)?;
        let shape = self.shape(x);
        if shape.len() == 4 || shape.len() < 2 || attr_int(self.node, "training_mode", 0) != 0 {
            return Ok(false);
        }
        let c = shape[1];
        let op = Op::BatchNorm {
            scale: self.spread(1, "scale", c)?,
            bias: self.spread(2, "bias", c)?,
            mean: self.spread(3, "mean", c)?,
            var: self.spread(4, "variance", c)?,
            eps: self.epsilon()?,
        };
        let flat = [shape[0], c, shape[2..].iter().product(), 1];
        let v = self.emit("flat", reshape(&flat), vec![x])?;
        let v = self.emit("norm", op, vec![v])?;
        self.finish(0, reshape(&shape), vec![v])?;
        Ok(true)
    }

    /// Several normalized axes: fold them into one.
    fn layer_norm(&mut self) -> Result<bool> {
        let x = self.input(0)?;
        let shape = self.shape(x);
        let axis = attr_int(self.node, "axis", -1);
        let Some(axis) = norm_axis(axis, shape.len()) else {
            return self.error("LayerNormalization axis out of range");
        };
        if axis + 1 == shape.len() {
            return Ok(false);
        }
        let d = shape[axis..].iter().product();
        for i in [1, 2] {
            // A scale of some of the normalized axes would need broadcasting.
            if let Some(t) = self.constant(i)
                && t.f32_data.len() != 1
                && t.dims != shape[axis..]
            {
                return self.error("scale and bias must have the normalized shape");
            }
        }
        let op = Op::LayerNorm {
            gamma: self.spread(1, "scale", d)?,
            beta: if self.has(2) {
                Some(self.spread(2, "bias", d)?)
            } else {
                None
            },
            eps: self.epsilon()?,
        };
        let flat = [shape[..axis].iter().product(), d];
        let v = self.emit("flat", reshape(&flat), vec![x])?;
        let v = self.emit("norm", op, vec![v])?;
        self.finish(0, reshape(&shape), vec![v])?;
        Ok(true)
    }

    fn lp_norm(&mut self) -> Result<bool> {
        let x = self.input(0)?;
        let (axes, keepdims) = (vec![attr_int(self.node, "axis", -1)], true);
        let norm = match attr_int(self.node, "p", 2) {
            1 => {
                let a = self.emit("abs", Op::Unary(Unary::Abs), vec![x])?;
                self.emit("norm", Op::ReduceSum { axes, keepdims }, vec![a])?
            }
            2 => self.emit("norm", Op::ReduceL2 { axes, keepdims }, vec![x])?,
            _ => return self.error("p must be 1 or 2"),
        };
        // A slice whose norm is 0 gives zeros.
        let zero = self.emit("zero", tensor(vec![], vec![0.0]), vec![])?;
        let empty = self.emit("empty", Op::Binary(Binary::Equal), vec![norm, zero])?;
        let quotient = self.emit("quotient", Op::Div, vec![x, norm])?;
        self.finish(0, Op::Where, vec![empty, zero, quotient])?;
        Ok(true)
    }

    /// Read the window attributes, with `auto_pad` turned into explicit pads.
    fn window(&self, input: &[usize], kernel: Vec<usize>) -> Result<Window> {
        let n = self.node;
        let rank = input.len();
        let list = |key: &str, default: usize, len: usize| -> Result<Vec<usize>> {
            let Some(v) = attr_ints(n, key) else {
                return Ok(vec![default; len]);
            };
            let least = i64::from(key != "pads");
            if v.len() != len || v.iter().any(|&d| d < least || d > i64::from(u32::MAX)) {
                return self.error(format!("invalid {key}"));
            }
            Ok(v.into_iter().map(|d| d as usize).collect())
        };
        let mut w = Window {
            strides: list("strides", 1, rank)?,
            dilations: list("dilations", 1, rank)?,
            begin: list("pads", 0, 2 * rank)?,
            end: vec![],
            kernel,
        };
        w.end = w.begin.split_off(rank);
        let given = attr_ints(n, "kernel_shape");
        let same = |k: Vec<i64>| k.into_iter().eq(w.kernel.iter().map(|&k| k as i64));
        if w.kernel.contains(&0) || !given.is_none_or(same) {
            return self.error("the kernel is empty or kernel_shape doesn't match the weight");
        }
        let auto = attr_str(n, "auto_pad");
        match auto {
            "" | "NOTSET" => {}
            "VALID" => {
                w.begin.fill(0);
                w.end.fill(0);
            }
            "SAME_UPPER" | "SAME_LOWER" if n.op_type != "ConvTranspose" => {
                for d in 0..rank {
                    let k = w.dilations[d] * (w.kernel[d] - 1) + 1;
                    let upper = auto == "SAME_UPPER";
                    let Some(pads) = same_pads(input[d], k, w.strides[d], upper) else {
                        return self.error("auto_pad needs negative padding here");
                    };
                    (w.begin[d], w.end[d]) = pads;
                }
            }
            "SAME_UPPER" | "SAME_LOWER" => {}
            _ => return self.error("unknown auto_pad"),
        }
        Ok(w)
    }

    /// View `[N, C, L]` as `[N, C, 1, L]`.
    fn as_2d(&mut self, x: ValueId, shape: &[usize]) -> Result<ValueId> {
        match *shape {
            [n, c, l] => self.emit("2d", reshape(&[n, c, 1, l]), vec![x]),
            _ => Ok(x),
        }
    }

    /// Finish a windowed op, and drop the axis that [`Self::as_2d`] added.
    fn finish_window(&mut self, op: Op, x: ValueId, rank: usize) -> Result<bool> {
        if rank == 4 {
            self.finish(0, op, vec![x])?;
        } else {
            let y = self.emit("window", op, vec![x])?;
            let &[n, c, _, l] = self.shape(y).as_slice() else {
                return self.error("windowed op without a rank-4 output");
            };
            self.finish(0, reshape(&[n, c, l]), vec![y])?;
        }
        Ok(true)
    }

    fn conv(&mut self) -> Result<bool> {
        let x = self.input(0)?;
        let shape = self.shape(x);
        let auto = attr_str(self.node, "auto_pad");
        // `VALID` overrides explicit pads; the main table reads the pads only.
        let overridden = auto == "VALID" && self.node.attrs.contains_key("pads");
        let kernel = attr_ints(self.node, "kernel_shape");
        let kernel_fits = match (kernel, self.constant(1)) {
            (Some(k), Some(w)) if w.dims.len() == shape.len() => k
                .iter()
                .map(|&k| k as usize)
                .eq(w.dims[2..].iter().copied()),
            _ => true,
        };
        if shape.len() == 4 && !auto.starts_with("SAME") && !overridden && kernel_fits {
            return Ok(false);
        }
        if !matches!(shape.len(), 3 | 4) {
            return self.error("Conv supports one and two spatial axes");
        }
        let mut weight = self.weight(1, "Conv weight")?;
        if weight.dims.len() != shape.len() {
            return self.error("Conv weight rank does not match the input");
        }
        let w = self.window(&shape[2..], weight.dims[2..].to_vec())?;
        let groups = usize::try_from(attr_int(self.node, "group", 1)).unwrap_or(0);
        if shape.len() == 3 {
            weight.dims.insert(2, 1);
        }
        let op = Op::Conv2d {
            bias: match self.has(2) {
                true => Some(self.weight(2, "Conv bias")?.data),
                false => None,
            },
            strides: pair(&w.strides, 1),
            pads: sides(&w.begin, &w.end),
            dilations: pair(&w.dilations, 1),
            groups,
            act: FusedAct::None,
            weight,
        };
        let v = self.as_2d(x, &shape)?;
        self.finish_window(op, v, shape.len())
    }

    fn pool(&mut self) -> Result<bool> {
        let x = self.input(0)?;
        let shape = self.shape(x);
        let n = self.node;
        let ceil = attr_int(n, "ceil_mode", 0) != 0;
        let average = n.op_type == "AveragePool";
        let count_pads = average && attr_int(n, "count_include_pad", 0) != 0;
        let same = attr_str(n, "auto_pad").starts_with("SAME");
        let overridden = attr_str(n, "auto_pad") == "VALID" && n.attrs.contains_key("pads");
        if shape.len() == 4 && !ceil && !count_pads && !same && !overridden {
            return Ok(false);
        }
        let (Some(kernel), 3 | 4) = (attr_ints(n, "kernel_shape"), shape.len()) else {
            return self.error("pools need kernel_shape and one or two spatial axes");
        };
        if kernel.len() != shape.len() - 2 || kernel.iter().any(|&k| k < 1) {
            return self.error("invalid kernel_shape");
        }
        let kernel = kernel.into_iter().map(|k| k as usize).collect();
        let mut w = self.window(&shape[2..], kernel)?;
        if w.dilations.iter().any(|&d| d != 1) {
            return self.error("pools with dilations are unsupported");
        }
        // Padding that the last window of `ceil_mode` needs. It never counts in an average.
        let mut extra = vec![0; w.kernel.len()];
        if ceil && !same {
            for d in 0..extra.len() {
                let (k, s) = (w.kernel[d], w.strides[d]);
                let padded = shape[2 + d] + w.begin[d] + w.end[d];
                let Some(room) = padded.checked_sub(k) else {
                    return self.error("the kernel is larger than the padded input");
                };
                let mut out = room.div_ceil(s) + 1;
                // A window that starts in the padding at the end is dropped.
                if (out - 1) * s >= shape[2 + d] + w.begin[d] {
                    out -= 1;
                }
                extra[d] = ((out - 1) * s + k).saturating_sub(padded);
            }
        }
        let mut v = self.as_2d(x, &shape)?;
        if count_pads {
            let [t, l, b, r] = sides(&w.begin, &w.end).map(|p| p as i64);
            let pad = Op::Pad {
                pads: vec![0, 0, t, l, 0, 0, b, r],
                value: 0.0,
                mode: PadMode::Constant,
            };
            v = self.emit("pad", pad, vec![v])?;
            w.begin.fill(0);
            w.end.fill(0);
        }
        for (e, x) in w.end.iter_mut().zip(extra) {
            *e += x;
        }
        let (kernel, strides) = (pair(&w.kernel, 1), pair(&w.strides, 1));
        let pads = sides(&w.begin, &w.end);
        let op = if average {
            Op::AvgPool2d {
                kernel,
                strides,
                pads,
            }
        } else {
            Op::MaxPool2d {
                kernel,
                strides,
                pads,
            }
        };
        self.finish_window(op, v, shape.len())
    }

    fn conv_transpose(&mut self) -> Result<bool> {
        let x = self.input(0)?;
        let shape = self.shape(x);
        let mut weight = self.weight(1, "ConvTranspose weight")?;
        if !matches!(shape.len(), 3 | 4) || weight.dims.len() != shape.len() {
            return self.error("ConvTranspose supports one and two spatial axes");
        }
        let mut w = self.window(&shape[2..], weight.dims[2..].to_vec())?;
        let rank = w.kernel.len();
        let n = self.node;
        let list = |key: &str| -> Result<Option<Vec<usize>>> {
            match attr_ints(n, key) {
                None => Ok(None),
                Some(v) if v.len() == rank && v.iter().all(|&d| (0..1 << 31).contains(&d)) => {
                    Ok(Some(v.into_iter().map(|d| d as usize).collect()))
                }
                Some(_) => self.error(format!("invalid {key}")),
            }
        };
        let extra = list("output_padding")?.unwrap_or_else(|| vec![0; rank]);
        if (0..rank).any(|d| extra[d] > 0 && extra[d] >= w.strides[d].max(w.dilations[d])) {
            return self.error("output_padding must be below the stride or the dilation");
        }
        let auto = attr_str(n, "auto_pad");
        let mut fixed = list("output_shape")?;
        if fixed.is_none() && auto.starts_with("SAME") {
            fixed = Some((0..rank).map(|d| shape[2 + d] * w.strides[d]).collect());
        }
        let mut out = vec![0; rank];
        for d in 0..rank {
            let full = w.strides[d] * (shape[2 + d] - 1)
                + extra[d]
                + w.dilations[d] * (w.kernel[d] - 1)
                + 1;
            if let Some(size) = &fixed {
                let Some(total) = full.checked_sub(size[d]) else {
                    return self.error("the output shape needs negative padding");
                };
                let small = total / 2;
                w.begin[d] = if auto == "SAME_UPPER" {
                    small
                } else {
                    total - small
                };
                w.end[d] = total - w.begin[d];
            }
            out[d] = full.saturating_sub(w.begin[d] + w.end[d]);
        }
        let groups = usize::try_from(attr_int(n, "group", 1)).unwrap_or(0);
        if rank == 1 {
            weight.dims.insert(2, 1);
        }
        let op = Op::ConvTranspose2d {
            bias: match self.has(2) {
                true => Some(self.weight(2, "ConvTranspose bias")?.data),
                false => None,
            },
            geometry: crate::onnx_kernels::ConvTranspose {
                oc: weight.dims[1] * groups,
                kernel: [weight.dims[2], weight.dims[3]],
                strides: pair(&w.strides, 1),
                pads: pair(&w.begin, 0),
                dilations: pair(&w.dilations, 1),
                groups,
            },
            weight,
            out: pair(&out, 1),
        };
        let v = self.as_2d(x, &shape)?;
        self.finish_window(op, v, shape.len())
    }

    /// Forms that are not one `Linear` with a bias per output: compose them.
    fn gemm(&mut self) -> Result<bool> {
        let n = self.node;
        let (ta, tb) = (attr_int(n, "transA", 0) != 0, attr_int(n, "transB", 0) != 0);
        let whole = |key: &str| attr_float(n, key, 1.0).fract() == 0.0;
        if self.whole && !(whole("alpha") && whole("beta")) {
            return self.error("integer Gemm needs whole alpha and beta");
        }
        let plain_bias = !self.has(2)
            || match (self.constant(1), self.constant(2)) {
                (Some(w), Some(b)) if w.dims.len() == 2 => {
                    let oc = w.dims[usize::from(!tb)];
                    b.f32_data.len() == oc && b.dims.last() == Some(&oc)
                }
                _ => false,
            };
        if !ta && self.constant(1).is_some() && plain_bias {
            return Ok(false);
        }
        let (mut a, mut b) = (self.input(0)?, self.input(1)?);
        let perm = || Op::Transpose { perm: vec![1, 0] };
        if self.shape(a).len() != 2 || self.shape(b).len() != 2 {
            return self.error("Gemm needs matrices");
        }
        if ta {
            a = self.emit("a", perm(), vec![a])?;
        }
        if let Some(w) = self.constant(1) {
            // Keep a constant weight in a `Linear`, which can run on the NPU.
            let (rows, cols) = (w.dims[0], w.dims[1]);
            let data = w.f32_data.clone();
            let (dims, data) = if tb {
                (vec![rows, cols], data)
            } else {
                let t = (0..rows * cols).map(|i| data[i % rows * cols + i / rows]);
                (vec![cols, rows], t.collect())
            };
            let op = Op::Linear {
                weight: WeightTensor { dims, data },
                bias: None,
                act: FusedAct::None,
            };
            a = self.emit("linear", op, vec![a])?;
        } else {
            if tb {
                b = self.emit("b", perm(), vec![b])?;
            }
            a = self.emit("product", Op::MatMul, vec![a, b])?;
        }
        a = self.scaled(a, "alpha")?;
        if self.has(2) {
            let shape = self.shape(a);
            let c = self.input(2)?;
            if broadcast_shape(&shape, &self.shape(c)).as_ref() != Some(&shape) {
                return self.error("the Gemm bias must broadcast to the product");
            }
            let c = self.scaled(c, "beta")?;
            self.finish(0, Op::Add, vec![a, c])?;
        } else {
            self.finish(0, Op::Identity, vec![a])?;
        }
        Ok(true)
    }

    fn scaled(&mut self, v: ValueId, key: &str) -> Result<ValueId> {
        let k = attr_float(self.node, key, 1.0);
        if k == 1.0 {
            return Ok(v);
        }
        let c = self.emit(key, tensor(vec![1], vec![k]), vec![])?;
        self.emit(&format!("{key}_scaled"), Op::Mul, vec![v, c])
    }

    fn vector_matmul(&mut self) -> Result<bool> {
        // Look at the ranks first: the plain form keeps a constant weight out of the graph.
        let vector = |i: usize| {
            let name = &self.node.inputs[i];
            match (self.values.get(name), self.constant(i)) {
                (Some(&v), _) => self.shape(v).len() < 2,
                (None, Some(t)) => t.dims.len() < 2,
                (None, None) => false,
            }
        };
        if !vector(0) && !vector(1) {
            return Ok(false);
        }
        let (mut a, mut b) = (self.input(0)?, self.input(1)?);
        let (sa, sb) = (self.shape(a), self.shape(b));
        if sa.is_empty() || sb.is_empty() {
            return self.error("MatMul needs at least vectors");
        }
        if sa.len() == 1 {
            a = self.emit("row", reshape(&[1, sa[0]]), vec![a])?;
        }
        if sb.len() == 1 {
            b = self.emit("column", reshape(&[sb[0], 1]), vec![b])?;
        }
        let y = self.emit("product", Op::MatMul, vec![a, b])?;
        let mut out = self.shape(y);
        if sb.len() == 1 {
            out.pop();
        }
        if sa.len() == 1 {
            out.remove(out.len() - 1 - usize::from(sb.len() > 1));
        }
        self.finish(0, reshape(&out), vec![y])?;
        Ok(true)
    }

    /// `x - max` first, so that small probabilities don't round to 0 before the logarithm.
    fn log_softmax(&mut self) -> Result<bool> {
        let x = self.input(0)?;
        let shape = self.shape(x);
        let old = self.model.opset < 13;
        let axis = attr_int(self.node, "axis", if old { 1 } else { -1 });
        let Some(axis) = norm_axis(axis, shape.len()) else {
            return self.error("LogSoftmax axis out of range");
        };
        // Before opset 13 the axes from `axis` on form one distribution.
        let axes: Vec<i64> = if old {
            (axis..shape.len()).map(|d| d as i64).collect()
        } else {
            vec![axis as i64]
        };
        let keepdims = true;
        let max = Op::ReduceMax {
            axes: axes.clone(),
            keepdims,
        };
        let max = self.emit("max", max, vec![x])?;
        let y = self.emit("shifted", Op::Sub, vec![x, max])?;
        let e = self.emit("exp", Op::Unary(Unary::Exp), vec![y])?;
        let sum = self.emit("sum", Op::ReduceSum { axes, keepdims }, vec![e])?;
        let log = self.emit("log", Op::Unary(Unary::Log), vec![sum])?;
        self.finish(0, Op::Sub, vec![y, log])?;
        Ok(true)
    }

    fn flatten(&mut self) -> Result<bool> {
        let axis = attr_int(self.node, "axis", 1);
        if axis >= 0 {
            return Ok(false);
        }
        let x = self.input(0)?;
        let shape = self.shape(x);
        let Some(axis) = norm_axis(axis, shape.len()) else {
            return self.error("Flatten axis out of range");
        };
        let out = [
            shape[..axis].iter().product(),
            shape[axis..].iter().product(),
        ];
        self.finish(0, reshape(&out), vec![x])?;
        Ok(true)
    }

    /// `axes`, negative pads and `wrap`.
    fn pad(&mut self) -> Result<bool> {
        let n = self.node;
        let ints = |i: usize| n.inputs.get(i).and_then(|k| self.ints.get(k)).cloned();
        let Some(mut pads) = attr_ints(n, "pads").or_else(|| ints(1)) else {
            return Ok(false);
        };
        let wrap = attr_str(n, "mode") == "wrap";
        if !self.has(3) && !wrap && pads.iter().all(|&p| p >= 0) {
            return Ok(false);
        }
        let x = self.input(0)?;
        let shape = self.shape(x);
        let rank = shape.len();
        if self.has(3) {
            let Some(axes) = ints(3).filter(|a| pads.len() == 2 * a.len()) else {
                return self.error("Pad axes must be constant and match the pads");
            };
            let mut full = vec![0; 2 * rank];
            for (k, &a) in axes.iter().enumerate() {
                let d = norm_axis(a, rank).filter(|d| {
                    let before = axes[..k].iter();
                    before.filter_map(|&a| norm_axis(a, rank)).all(|b| b != *d)
                });
                let Some(d) = d else {
                    return self.error("Pad axes must be in range and differ");
                };
                full[d] = pads[k];
                full[rank + d] = pads[axes.len() + k];
            }
            pads = full;
        }
        if pads.len() != 2 * rank || pads.iter().any(|p| p.unsigned_abs() > 1 << 24) {
            return self.error("invalid pads");
        }
        let value = match self.constant(2) {
            Some(t) if t.f32_data.len() == 1 => t.f32_data[0],
            Some(_) => return self.error("the Pad value must have one element"),
            None if self.has(2) => return self.error("the Pad value must be a constant"),
            None => attr_float(n, "value", 0.0),
        };
        let mode = match attr_str(n, "mode") {
            "" | "constant" => PadMode::Constant,
            "reflect" => PadMode::Reflect,
            "edge" => PadMode::Edge,
            "wrap" => PadMode::Constant,
            _ => return self.error("unknown Pad mode"),
        };
        let mut v = x;
        if pads.iter().any(|&p| p < 0) {
            if wrap {
                return self.error("Pad mode wrap needs pads of 0 or more");
            }
            let crop = |p: i64| (-p).max(0);
            let op = Spatial::Slice {
                starts: pads[..rank].iter().map(|&p| crop(p)).collect(),
                ends: (0..rank)
                    .map(|d| shape[d] as i64 - crop(pads[rank + d]))
                    .collect(),
                axes: (0..rank as i64).collect(),
                steps: vec![1; rank],
            };
            v = self.emit("crop", Op::Spatial(op), vec![v])?;
            pads.iter_mut().for_each(|p| *p = (*p).max(0));
        }
        if wrap {
            for d in 0..rank {
                let (begin, end, dim) = (pads[d], pads[rank + d], shape[d] as i64);
                if begin + end > 0 {
                    if dim == 0 {
                        return self.error("an empty axis can't be wrapped");
                    }
                    let index: Vec<f32> = (-begin..dim + end)
                        .map(|i| i.rem_euclid(dim) as f32)
                        .collect();
                    let table = tensor(vec![index.len()], index);
                    let t = self.emit(&format!("index{d}"), table, vec![])?;
                    v = self.emit(
                        &format!("wrap{d}"),
                        Op::Gather { axis: d as i64 },
                        vec![v, t],
                    )?;
                }
            }
            self.finish(0, Op::Identity, vec![v])?;
        } else {
            self.finish(0, Op::Pad { pads, value, mode }, vec![v])?;
        }
        Ok(true)
    }

    fn resize(&mut self) -> Result<bool> {
        let n = self.node;
        let x = self.input(0)?;
        let shape = self.shape(x);
        let rank = shape.len();
        // `Upsample` and the first `Resize` have scales only, and no coordinate attributes.
        let first = n.op_type == "Upsample" || self.model.opset < 11;
        let floats = |i: usize| self.constant(i).map(|t| t.f32_data.clone());
        let mut scales = match n.attrs.get("scales") {
            Some(AttrValue::Floats(v)) => v.clone(),
            _ => floats(if first { 1 } else { 2 }).unwrap_or_default(),
        };
        let sizes = if first {
            None
        } else {
            n.inputs.get(3).and_then(|k| self.ints.get(k)).cloned()
        };
        let mut sizes = sizes.unwrap_or_default();
        if scales.is_empty() == sizes.is_empty() {
            return self.error(format!("{} requires constant scales or sizes", n.op_type));
        }
        let mut axes: Vec<usize> = (0..rank).collect();
        if let Some(a) = attr_ints(n, "axes") {
            let a: Option<Vec<usize>> = a.iter().map(|&a| norm_axis(a, rank)).collect();
            let differ = |a: &Vec<usize>| (1..a.len()).all(|k| !a[..k].contains(&a[k]));
            let Some(a) = a.filter(differ) else {
                return self.error("Resize axes must be in range and differ");
            };
            axes = a;
        }
        if scales.len().max(sizes.len()) != axes.len() || sizes.iter().any(|&s| s < 1) {
            return self.error("Resize scales or sizes do not match the axes");
        }
        let policy = attr_str(n, "keep_aspect_ratio_policy");
        if !sizes.is_empty() && !matches!(policy, "" | "stretch") {
            let ratios = sizes
                .iter()
                .zip(&axes)
                .map(|(&s, &d)| s as f32 / shape[d] as f32);
            let k = match policy {
                "not_larger" => ratios.fold(f32::INFINITY, f32::min),
                "not_smaller" => ratios.fold(0.0, f32::max),
                _ => return self.error("unknown keep_aspect_ratio_policy"),
            };
            sizes = axes
                .iter()
                .map(|&d| (k * shape[d] as f32 + 0.5).floor() as i64)
                .collect();
            scales = vec![k; axes.len()];
        }
        let mut spec: Vec<resize::Axis> = shape
            .iter()
            .map(|&d| resize::Axis {
                input: d,
                output: d,
                scale: 1.0,
            })
            .collect();
        for (k, &d) in axes.iter().enumerate() {
            let input = shape[d];
            let output = match sizes.get(k) {
                Some(&s) => s as usize,
                None => (input as f32 * scales[k]).floor() as usize,
            };
            let scale = match scales.get(k) {
                Some(&s) => s,
                None => output as f32 / input as f32,
            };
            if !(scale.is_finite() && scale > 0.0) || !(1..=1 << 24).contains(&output) {
                return self.error("invalid Resize scale or size");
            }
            spec[d] = resize::Axis {
                input,
                output,
                scale,
            };
        }

        // onnxruntime copies a tensor that keeps its shape, even with scales like 1.1.
        if spec.iter().all(|a| a.input == a.output) {
            self.finish(0, Op::Identity, vec![x])?;
            return Ok(true);
        }
        if self.whole && !matches!(attr_str(n, "mode"), "" | "nearest") {
            return self.error("integer Resize supports nearest only");
        }

        let coord = match attr_str(n, "coordinate_transformation_mode") {
            _ if first => Coord::Asymmetric,
            "" | "half_pixel" => Coord::HalfPixel,
            "half_pixel_symmetric" => Coord::HalfPixelSymmetric,
            "pytorch_half_pixel" => Coord::PytorchHalfPixel,
            "tf_half_pixel_for_nn" => Coord::TfHalfPixelForNn,
            "asymmetric" => Coord::Asymmetric,
            "align_corners" => Coord::AlignCorners,
            other => return self.error(format!("Resize coordinates {other:?} unsupported")),
        };
        let exclude_outside = attr_int(n, "exclude_outside", 0) != 0;
        let antialias = attr_int(n, "antialias", 0) != 0;
        let method = match attr_str(n, "mode") {
            "" | "nearest" => {
                let mode = match attr_str(n, "nearest_mode") {
                    // The first version rounds up when it shrinks an axis.
                    _ if first => NearestMode::CeilIfShrinking,
                    "" | "round_prefer_floor" => NearestMode::RoundPreferFloor,
                    "round_prefer_ceil" => NearestMode::RoundPreferCeil,
                    "floor" => NearestMode::Floor,
                    "ceil" => NearestMode::Ceil,
                    other => {
                        return self.error(format!("Resize nearest_mode {other:?} unsupported"));
                    }
                };
                return self.nearest(x, &shape, &spec, coord, mode);
            }
            "linear" | "bilinear" if !exclude_outside => Resampling::Linear,
            "cubic" => Resampling::Cubic {
                a: attr_float(n, "cubic_coeff_a", -0.75),
                exclude_outside,
            },
            other => return self.error(format!("Resize mode {other:?} unsupported here")),
        };
        if antialias && spec.iter().any(|a| a.scale < 1.0) {
            return self.error("Resize antialias is unsupported when an axis shrinks");
        }

        // Earlier plan versions have the linear resampler of H and W. Use it where it is right.
        if method == Resampling::Linear
            && let [n, c, h, w] = &spec[..]
            && [n, c].iter().all(|a| a.is_unchanged())
            && matches!(
                coord,
                Coord::HalfPixel
                    | Coord::PytorchHalfPixel
                    | Coord::Asymmetric
                    | Coord::AlignCorners
            )
            && [h, w].iter().all(|a| {
                coord == Coord::AlignCorners
                    || a.input == 1
                    || (a.is_exact() || !sizes.is_empty() && policy.is_empty())
                        && (a.output > 1 || a.is_unchanged())
            })
        {
            let full = |a: &resize::Axis| (a.scale, a.output);
            let (scales, outputs): (Vec<f32>, Vec<usize>) = spec.iter().map(full).unzip();
            let op = Spatial::Resize {
                scales: if sizes.is_empty() { scales } else { vec![] },
                sizes: if sizes.is_empty() { vec![] } else { outputs },
                linear: true,
                half_pixel: matches!(coord, Coord::HalfPixel | Coord::PytorchHalfPixel),
                align_corners: coord == Coord::AlignCorners,
            };
            self.finish(0, Op::Spatial(op), vec![x])?;
            return Ok(true);
        }
        let mut v = x;
        for (d, a) in spec.iter().enumerate().filter(|(_, a)| !a.is_unchanged()) {
            let (index, weight) = resize::table(coord, method, a);
            let op = Op::Resample {
                axis: d,
                taps: index.len() / a.output,
                index,
                weight,
            };
            v = self.emit(&format!("axis{d}"), op, vec![v])?;
        }
        self.finish(0, Op::Identity, vec![v])?;
        Ok(true)
    }

    fn nearest(
        &mut self,
        x: ValueId,
        shape: &[usize],
        spec: &[resize::Axis],
        coord: Coord,
        mode: NearestMode,
    ) -> Result<bool> {
        let indices: Vec<Vec<usize>> = spec
            .iter()
            .map(|a| resize::nearest_indices(coord, mode, a))
            .collect();
        let repeats: Vec<Option<usize>> = spec
            .iter()
            .zip(&indices)
            .map(|(a, i)| resize::repeat_factor(a, i))
            .collect();
        if repeats.iter().all(|&r| r == Some(1)) {
            self.finish(0, Op::Identity, vec![x])?;
            return Ok(true);
        }
        if shape[0] == 1
            && let [Some(1), Some(1), Some(y), Some(x_)] = repeats[..]
        {
            self.finish(0, Op::Spatial(Spatial::Nearest { y, x: x_ }), vec![x])?;
            return Ok(true);
        }
        let changed: Vec<usize> = (0..spec.len()).filter(|&d| repeats[d] != Some(1)).collect();
        let mut v = x;
        for &d in &changed {
            let table = indices[d].iter().map(|&i| i as f32).collect();
            let table = tensor(vec![indices[d].len()], table);
            let t = self.emit(&format!("index{d}"), table, vec![])?;
            let op = Op::Gather { axis: d as i64 };
            if Some(&d) == changed.last() {
                self.finish(0, op, vec![v, t])?;
            } else {
                v = self.emit(&format!("axis{d}"), op, vec![v, t])?;
            }
        }
        Ok(true)
    }

    fn recurrent(&mut self) -> Result<bool> {
        let n = self.node;
        let cell = match n.op_type.as_str() {
            "RNN" => Cell::Rnn,
            "GRU" => Cell::Gru,
            _ => Cell::Lstm,
        };
        let reverse = match attr_str(n, "direction") {
            "" | "forward" => vec![false],
            "reverse" => vec![true],
            "bidirectional" => vec![false, true],
            _ => return self.error("unknown direction"),
        };
        let dirs = reverse.len();
        for key in ["activation_alpha", "activation_beta"] {
            if n.attrs.contains_key(key) {
                return self.error(format!("{key} is unsupported"));
            }
        }
        let activations = match n.attrs.get("activations") {
            Some(AttrValue::Strings(v)) => {
                let known: Option<Vec<Activation>> = v
                    .iter()
                    .map(|s| match s.to_lowercase().as_str() {
                        "tanh" => Some(Activation::Tanh),
                        "sigmoid" => Some(Activation::Sigmoid),
                        "relu" => Some(Activation::Relu),
                        "hardsigmoid" => Some(Activation::HardSigmoid),
                        _ => None,
                    })
                    .collect();
                match known {
                    Some(v) => v,
                    None => {
                        return self
                            .error("activations must be Tanh, Sigmoid, Relu or HardSigmoid");
                    }
                }
            }
            Some(_) => return self.error("invalid activations"),
            None => {
                let one = match cell {
                    Cell::Rnn => vec![Activation::Tanh],
                    Cell::Gru => vec![Activation::Sigmoid, Activation::Tanh],
                    Cell::Lstm => vec![Activation::Sigmoid, Activation::Tanh, Activation::Tanh],
                };
                one.repeat(dirs)
            }
        };
        let clip = match n.attrs.get("clip") {
            Some(AttrValue::Float(v)) if v.is_finite() && *v > 0.0 => Some(*v),
            Some(_) => return self.error("clip must be positive"),
            None => None,
        };
        let batch_first = attr_int(n, "layout", 0) != 0;
        let swap = |perm: [usize; 3]| Op::Transpose {
            perm: perm.to_vec(),
        };
        let mut x = self.input(0)?;
        if batch_first && self.shape(x).len() == 3 {
            x = self.emit("time_first", swap([1, 0, 2]), vec![x])?;
        }
        let &[seq, batch, _] = self.shape(x).as_slice() else {
            return self.error("expected a rank-3 input");
        };
        if self.has(4) {
            // Steps past a shorter sequence would need masking.
            let lens = self.ints.get(&n.inputs[4]);
            if !lens.is_some_and(|v| v.iter().all(|&l| l == seq as i64)) {
                return self.error("sequence_lens must be constant and equal to the length");
            }
        }
        let w = self.weight(1, "W")?;
        let r = self.weight(2, "R")?;
        let hidden = r.dims.last().copied().unwrap_or(0);
        if attr_int(n, "hidden_size", hidden as i64) != hidden as i64 {
            return self.error("hidden_size does not match R");
        }
        let optional = |i: usize, what: &str| -> Result<Option<Vec<f32>>> {
            match self.has(i) {
                true => Ok(Some(self.weight(i, what)?.data)),
                false => Ok(None),
            }
        };
        let lstm = cell == Cell::Lstm;
        let b = optional(3, "B")?;
        let peephole = if lstm { optional(7, "P")? } else { None };
        let mut inputs = vec![x];
        let mut given = [false; 2];
        for (k, given) in given.iter_mut().enumerate().take(cell.states()) {
            if self.has(5 + k) {
                let mut v = self.input(5 + k)?;
                if batch_first {
                    v = self.emit(&format!("initial{k}"), swap([1, 0, 2]), vec![v])?;
                }
                if self.shape(v) != [dirs, batch, hidden] {
                    return self.error("initial state shape does not match");
                }
                inputs.push(v);
                *given = true;
            }
        }
        let op = Op::Recurrent(Box::new(RecurrentOp {
            spec: Recurrent {
                cell,
                hidden,
                reverse: reverse.clone(),
                activations,
                clip,
                linear_before_reset: attr_int(n, "linear_before_reset", 0) != 0,
                input_forget: attr_int(n, "input_forget", 0) != 0,
            },
            w: w.data,
            r: r.data,
            b,
            peephole,
            has_initial_h: given[0],
            has_initial_c: given[1],
        }));
        let states = self.emit("states", op, inputs)?;
        let slice = |at: [usize; 3], len: [usize; 3]| {
            Op::Spatial(Spatial::Slice {
                starts: at.iter().map(|&s| s as i64).collect(),
                ends: at.iter().zip(len).map(|(&s, l)| (s + l) as i64).collect(),
                axes: vec![0, 1, 2],
                steps: vec![1; 3],
            })
        };
        if self.wants(0) {
            let mut v = states;
            if lstm {
                v = self.emit("hidden", slice([0; 3], [1, seq, dirs]), vec![v])?;
            }
            let shape = [seq, dirs, batch, hidden];
            if batch_first {
                v = self.emit("steps", reshape(&shape), vec![v])?;
                let perm = vec![2, 0, 1, 3];
                self.finish(0, Op::Transpose { perm }, vec![v])?;
            } else {
                self.finish(0, reshape(&shape), vec![v])?;
            }
        }
        for s in 0..cell.states() {
            if !self.wants(1 + s) {
                continue;
            }
            // The last step of a reversed pass is step 0.
            let mut last = Vec::with_capacity(dirs);
            for (d, &rev) in reverse.iter().enumerate() {
                let step = if rev { 0 } else { seq - 1 };
                last.push(self.emit(
                    &format!("last{s}{d}"),
                    slice([s, step, d], [1; 3]),
                    vec![states],
                )?);
            }
            let v = match last[..] {
                [one] => one,
                _ => {
                    let axis = 2;
                    self.emit(
                        &format!("final{s}"),
                        Op::Spatial(Spatial::Concat { axis }),
                        last,
                    )?
                }
            };
            let shape = [dirs, batch, hidden];
            if batch_first {
                let v = self.emit(&format!("state{s}"), reshape(&shape), vec![v])?;
                self.finish(1 + s, swap([1, 0, 2]), vec![v])?;
            } else {
                self.finish(1 + s, reshape(&shape), vec![v])?;
            }
        }
        Ok(true)
    }
}

type WeightLike = n40c_onnx::OnnxTensor;

/// One or two spatial attributes as `[H, W]`; `fill` is the value of the added H axis.
fn pair(v: &[usize], fill: usize) -> [usize; 2] {
    match *v {
        [w] => [fill, w],
        [h, w] => [h, w],
        _ => unreachable!("one or two spatial axes"),
    }
}

fn sides(begin: &[usize], end: &[usize]) -> [usize; 4] {
    let ([t, l], [b, r]) = (pair(begin, 0), pair(end, 0));
    [t, l, b, r]
}
