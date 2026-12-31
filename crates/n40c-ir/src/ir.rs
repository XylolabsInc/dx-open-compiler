// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! SSA graph IR types for `n40c`.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ValueId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    F32,
    I8,
    I4,
    I32,
    I64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Layout {
    /// Standard ONNX `[N, C, H, W]` or `[N, ..., C]`.
    Nchw,
    /// PCIe NPU card native channel-last `[N, H, W, C]`.
    Nhwc,
    /// Matrix / sequence `[..., D]`.
    RowMajor,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorType {
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub layout: Layout,
}

impl TensorType {
    pub fn numel(&self) -> usize {
        self.shape.iter().copied().product::<usize>().max(1)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeightTensor {
    pub dims: Vec<usize>,
    pub data: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum FusedAct {
    None,
    Relu,
    Clip { min: f32, max: f32 },
    Gelu,
    Silu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PadMode {
    Constant,
    Reflect,
    Edge,
}

/// Weights of a recurrent op. The initial states, where given, are inputs after the sequence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecurrentOp {
    pub spec: crate::onnx_kernels::Recurrent,
    pub w: Vec<f32>,
    pub r: Vec<f32>,
    pub b: Option<Vec<f32>>,
    pub peephole: Option<Vec<f32>>,
    pub has_initial_h: bool,
    pub has_initial_c: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Op {
    Conv2d {
        weight: WeightTensor, // [OC, IC/groups, KH, KW]
        bias: Option<Vec<f32>>,
        strides: [usize; 2],
        pads: [usize; 4], // [top, left, bottom, right]
        dilations: [usize; 2],
        groups: usize,
        act: FusedAct,
    },
    Linear {
        weight: WeightTensor, // [OC, IC]
        bias: Option<Vec<f32>>,
        act: FusedAct,
    },
    MatMul,
    BatchNorm {
        scale: Vec<f32>,
        bias: Vec<f32>,
        mean: Vec<f32>,
        var: Vec<f32>,
        eps: f32,
    },
    LayerNorm {
        gamma: Vec<f32>,
        beta: Option<Vec<f32>>,
        eps: f32,
    },
    RmsNorm {
        gamma: Vec<f32>,
        eps: f32,
    },
    RoPE {
        head_dim: usize,
        theta: f32,
    },
    GqaAttention {
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    },
    SwiGlu {
        w_gate: WeightTensor, // [FF, D]
        w_up: WeightTensor,   // [FF, D]
        w_down: WeightTensor, // [D, FF]
    },
    Relu,
    Clip {
        min: f32,
        max: f32,
    },
    /// Gelu with the tanh approximation. The exact one is [`crate::Unary::GeluErf`].
    Gelu,
    Silu,
    Unary(crate::Unary),
    Binary(crate::onnx_kernels::Binary),
    GroupNorm {
        groups: usize,
        scale: Vec<f32>,
        bias: Vec<f32>,
        eps: f32,
    },
    ConvTranspose2d {
        weight: WeightTensor, // [IC, OC/groups, KH, KW]
        bias: Option<Vec<f32>>,
        geometry: crate::onnx_kernels::ConvTranspose,
        out: [usize; 2],
    },
    /// Weighted sums of `taps` positions along `axis` for each output position.
    Resample {
        axis: usize,
        taps: usize,
        index: Vec<f32>,
        weight: Vec<f32>,
    },
    /// All states of all steps, `[states, seq, directions, batch, hidden]`.
    Recurrent(Box<RecurrentOp>),
    Elu {
        alpha: f32,
    },
    Tanh,
    Sigmoid,
    Softmax {
        axis: i32,
    },
    Pad {
        pads: Vec<i64>,
        value: f32,
        mode: PadMode,
    },
    MaxPool2d {
        kernel: [usize; 2],
        strides: [usize; 2],
        pads: [usize; 4],
    },
    AvgPool2d {
        kernel: [usize; 2],
        strides: [usize; 2],
        pads: [usize; 4],
    },
    Spatial(crate::Spatial),
    GlobalAvgPool,
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Sqrt,
    ReduceMean {
        axes: Vec<i64>,
        keepdims: bool,
    },
    ReduceSum {
        axes: Vec<i64>,
        keepdims: bool,
    },
    ReduceMax {
        axes: Vec<i64>,
        keepdims: bool,
    },
    ReduceMin {
        axes: Vec<i64>,
        keepdims: bool,
    },
    ReduceL2 {
        axes: Vec<i64>,
        keepdims: bool,
    },
    Squeeze {
        axes: Vec<i64>,
    },
    Unsqueeze {
        axes: Vec<i64>,
    },
    Expand {
        shape: Vec<i64>,
    },
    Gather {
        axis: i64,
    },
    GatherNd {
        batch_dims: usize,
    },
    Where,
    Tile {
        repeats: Vec<i64>,
    },
    Flatten {
        axis: usize,
    },
    Reshape {
        target: Vec<i64>,
        #[serde(default)]
        allowzero: bool,
    },
    Transpose {
        perm: Vec<usize>,
    },
    Constant(WeightTensor),
    Identity,
}

impl Op {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Conv2d { .. } => "Conv2d",
            Self::Linear { .. } => "Linear",
            Self::MatMul => "MatMul",
            Self::BatchNorm { .. } => "BatchNorm",
            Self::LayerNorm { .. } => "LayerNorm",
            Self::RmsNorm { .. } => "RmsNorm",
            Self::RoPE { .. } => "RoPE",
            Self::GqaAttention { .. } => "GqaAttention",
            Self::SwiGlu { .. } => "SwiGlu",
            Self::Relu => "Relu",
            Self::Clip { .. } => "Clip",
            Self::Gelu => "Gelu",
            Self::Silu => "Silu",
            Self::Unary(_) => "Unary",
            Self::Binary(_) => "Binary",
            Self::GroupNorm { .. } => "GroupNorm",
            Self::ConvTranspose2d { .. } => "ConvTranspose2d",
            Self::Resample { .. } => "Resample",
            Self::Recurrent(_) => "Recurrent",
            Self::Elu { .. } => "Elu",
            Self::Tanh => "Tanh",
            Self::Sigmoid => "Sigmoid",
            Self::Softmax { .. } => "Softmax",
            Self::Pad { .. } => "Pad",
            Self::MaxPool2d { .. } => "MaxPool2d",
            Self::AvgPool2d { .. } => "AvgPool2d",
            Self::Spatial(_) => "Spatial",
            Self::GlobalAvgPool => "GlobalAvgPool",
            Self::Add => "Add",
            Self::Sub => "Sub",
            Self::Mul => "Mul",
            Self::Div => "Div",
            Self::Pow => "Pow",
            Self::Sqrt => "Sqrt",
            Self::ReduceMean { .. } => "ReduceMean",
            Self::ReduceSum { .. } => "ReduceSum",
            Self::ReduceMax { .. } => "ReduceMax",
            Self::ReduceMin { .. } => "ReduceMin",
            Self::ReduceL2 { .. } => "ReduceL2",
            Self::Squeeze { .. } => "Squeeze",
            Self::Unsqueeze { .. } => "Unsqueeze",
            Self::Expand { .. } => "Expand",
            Self::Gather { .. } => "Gather",
            Self::GatherNd { .. } => "GatherNd",
            Self::Where => "Where",
            Self::Tile { .. } => "Tile",
            Self::Flatten { .. } => "Flatten",
            Self::Reshape { .. } => "Reshape",
            Self::Transpose { .. } => "Transpose",
            Self::Constant(_) => "Constant",
            Self::Identity => "Identity",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Node {
    pub name: String,
    pub op: Op,
    pub inputs: Vec<ValueId>,
    pub output: ValueId,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValueInfo {
    pub id: ValueId,
    pub name: String,
    pub ty: TensorType,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Graph {
    pub name: String,
    pub opset: i64,
    pub values: Vec<ValueInfo>,
    pub inputs: Vec<ValueId>,
    pub outputs: Vec<ValueId>,
    pub nodes: Vec<Node>,
}

impl Graph {
    pub fn add_value(&mut self, name: String, ty: TensorType) -> ValueId {
        let id = ValueId(self.values.len());
        self.values.push(ValueInfo { id, name, ty });
        id
    }

    pub fn value(&self, id: ValueId) -> &ValueInfo {
        &self.values[id.0]
    }

    pub fn value_mut(&mut self, id: ValueId) -> &mut ValueInfo {
        &mut self.values[id.0]
    }
}
