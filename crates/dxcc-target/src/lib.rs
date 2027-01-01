// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Target abstraction. A target turns a lowered layer (shapes plus quantized tensors) into the
//! chip-specific parts of a DXNN graph: the command stream, the weight section and the memory map.
//! The container, metadata and quantization are chip-independent and live in other crates.

pub mod m1a;
pub mod m1a_check;
pub mod m1a_cnn;
pub mod m1a_conv;
pub mod m1a_graph;
pub mod m1a_ling3;
pub mod m1a_pack;
pub mod m1a_route;
pub mod m1a_rows;

#[derive(Debug, thiserror::Error)]
pub enum TargetError {
    #[error("unsupported on {target}: {what}")]
    Unsupported { target: &'static str, what: String },
    #[error("bad input: {0}")]
    Invalid(String),
}

/// Shape and layout of one linear layer y = W x + b, W is n x k.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LinearSpec {
    pub k: usize,
    pub n: usize,
    /// Rank-2 [1, k] input (MatMul / Gemm form) instead of NCHW [1, k, 1, 1].
    pub flat_input: bool,
}

/// Quantized tensors of one linear layer.
pub struct LinearData<'a> {
    pub q: &'a [i8],
    pub scale: &'a [f32],
    pub bias: &'a [f32],
    pub inv: f32,
    pub off: f32,
}

/// One convolution over an NCHW image: c input channels, n outputs, k x k kernel, stride s,
/// padding k / 2 on every side, no groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ConvSpec {
    pub c: usize,
    pub n: usize,
    pub h: usize,
    pub w: usize,
    pub k: usize,
    pub s: usize,
    /// One filter per channel (group = c = n).
    pub depthwise: bool,
}

/// Quantized tensors of one convolution; q is [n][ky][kx][c] ([n][ky][kx] when depthwise).
pub struct ConvData<'a> {
    pub q: &'a [i8],
    pub scale: &'a [f32],
    pub bias: &'a [f32],
    pub inv: f32,
    pub off: f32,
}

/// INT8 weights, prefix scales and prefix biases read back from a weight section.
pub type Unpacked = (Vec<i8>, Vec<f32>, Vec<f32>);

#[derive(Clone, Debug, PartialEq)]
pub struct MemRegion {
    pub name: &'static str,
    pub size: usize,
}

/// How a graph input or output is laid out in device memory.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorLayout {
    pub shape_encoded: Vec<usize>,
    pub align_unit: usize,
    pub transpose: Option<&'static str>,
    pub size: usize,
    pub name_encoded: &'static str,
    pub region: &'static str,
    /// `FORMATTED` INT8 encoding with this (scale, bias): the device's own INT8 values in blocks of
    /// 64 channels (DEEPX's form for an input fed by a uint8 cast); `None` is `ALIGNED` FP32.
    pub formatted: Option<(f64, f64)>,
}

/// [`TensorLayout::formatted`] of a packed RGB image input: uint8 `[H][W][3]` bytes as the camera
/// gives them (`UINT8`, `PRE_FORMATTER`, as DEEPX's compiler labels it), written to the device
/// unchanged; the graph converts and formats them on the device.
pub const PACKED_RGB: Option<(f64, f64)> = Some((0.0, 0.0));

/// [`TensorLayout::formatted`] of an RGB image input whose rows the host pads to 64 bytes
/// (`UINT8`, `PRE_IM2COL`): the graph converts the bytes and forms the first convolution's
/// patches on the device.
pub const PADDED_RGB: Option<(f64, f64)> = Some((1.0, 0.0));

/// The chip-specific part of one compiled NPU graph.
#[derive(Clone, Debug)]
pub struct NpuGraph {
    pub rmap: Vec<u8>,
    pub weight: Vec<u8>,
    pub memory: Vec<MemRegion>,
    pub layers: usize,
    pub commands: usize,
    pub input: TensorLayout,
    pub output: TensorLayout,
    /// Set when this graph uses our own lowering where the reference compiler lowers the same
    /// layer differently (so byte comparison with it does not apply).
    pub own_lowering: Option<&'static str>,
}

#[derive(Clone, Copy, Debug)]
pub struct HwConfig {
    pub chip_version: &'static str,
    pub mac: u32,
    pub is_unsigned: bool,
}

pub trait Target: Send + Sync {
    fn name(&self) -> &'static str;
    /// Key under `compiled_data` (for example "M1A_4K").
    fn npu_name(&self) -> &'static str;
    fn mac_count(&self) -> u32;
    fn hw_config(&self) -> HwConfig;
    fn compile_linear(&self, spec: LinearSpec, data: &LinearData) -> Result<NpuGraph, TargetError>;
    /// Inverse of the weight packing: (q, scale, bias) from a weight section.
    fn unpack_linear(&self, spec: LinearSpec, weight: &[u8]) -> Result<Unpacked, TargetError>;
    /// Input conversion constants (inv, off) from a command stream.
    fn input_constants(&self, spec: LinearSpec, rmap: &[u8]) -> Result<(f32, f32), TargetError>;
    /// Rewrite the input constants of a command stream built for the same spec (template reuse).
    fn patch_input_constants(&self, spec: LinearSpec, rmap: &mut [u8], inv: f32, off: f32) -> Result<(), TargetError>;
    /// The weight section alone.
    fn pack_linear(&self, spec: LinearSpec, data: &LinearData) -> Result<Vec<u8>, TargetError>;
    /// One convolution layer.
    fn compile_conv(&self, spec: ConvSpec, _data: &ConvData) -> Result<NpuGraph, TargetError> {
        Err(TargetError::Unsupported { target: self.name(), what: format!("convolution {spec:?}") })
    }
    /// Inverse of the convolution weight packing: (q, scale, bias).
    fn unpack_conv(&self, spec: ConvSpec, _weight: &[u8]) -> Result<Unpacked, TargetError> {
        Err(TargetError::Unsupported { target: self.name(), what: format!("convolution {spec:?}") })
    }
}

pub fn by_name(name: &str) -> Option<Box<dyn Target>> {
    match name.to_ascii_uppercase().as_str() {
        "M1A" | "DX-M1" | "M1A_4K" => Some(Box::new(m1a::M1a)),
        _ => None,
    }
}
