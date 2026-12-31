// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! ONNX protobuf importer and synthetic test-model generator.

mod heads;
pub mod proto;
pub use heads::select_yolo_heads;

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use prost::Message;
use thiserror::Error;

pub use proto::*;

#[derive(Debug, Error)]
pub enum OnnxError {
    #[error("I/O error reading ONNX model: {0}")]
    Io(#[from] std::io::Error),

    #[error("protobuf decode error: {0}")]
    Decode(#[from] prost::DecodeError),

    #[error("ONNX model has no graph")]
    MissingGraph,

    #[error("tensor {name:?} has unsupported or inconsistent data (dtype={dtype})")]
    TensorData { name: String, dtype: i32 },
}

pub type Result<T> = std::result::Result<T, OnnxError>;

/// Parsed ONNX tensor initializer in host FP32 / I64 form.
#[derive(Debug, Clone)]
pub struct OnnxTensor {
    pub name: String,
    pub dims: Vec<usize>,
    pub dtype: i32,
    pub f32_data: Vec<f32>,
    pub i64_data: Vec<i64>,
}

/// Parsed ONNX attribute value.
#[derive(Debug, Clone)]
pub enum AttrValue {
    Float(f32),
    Int(i64),
    String(String),
    Floats(Vec<f32>),
    Ints(Vec<i64>),
    Strings(Vec<String>),
    Tensor(OnnxTensor),
}

#[derive(Debug, Clone)]
pub struct OnnxNode {
    pub name: String,
    pub op_type: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attrs: BTreeMap<String, AttrValue>,
}

#[derive(Debug, Clone)]
pub struct OnnxValueInfo {
    pub name: String,
    pub dims: Vec<i64>,
    pub elem_type: i32,
}

#[derive(Debug, Clone)]
pub struct OnnxModel {
    pub opset: i64,
    pub graph_name: String,
    pub inputs: Vec<OnnxValueInfo>,
    pub outputs: Vec<OnnxValueInfo>,
    pub initializers: HashMap<String, OnnxTensor>,
    pub nodes: Vec<OnnxNode>,
}

fn fp16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x3ff);
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            let f_exp = ((e + 127) as u32) << 23;
            f32::from_bits(sign | f_exp | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | (0xff << 23) | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

pub fn decode_tensor(tp: &TensorProto) -> Result<OnnxTensor> {
    let dims: Vec<usize> = tp.dims.iter().map(|&d| d.max(0) as usize).collect();
    let mut f32_data = Vec::new();
    let mut i64_data = Vec::new();

    match tp.data_type {
        DTYPE_FLOAT => {
            if !tp.float_data.is_empty() {
                f32_data = tp.float_data.clone();
            } else if !tp.raw_data.is_empty() {
                f32_data = tp
                    .raw_data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
            }
        }
        DTYPE_DOUBLE => {
            if !tp.double_data.is_empty() {
                f32_data = tp.double_data.iter().map(|&v| v as f32).collect();
            } else if !tp.raw_data.is_empty() {
                f32_data = tp
                    .raw_data
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| f64::from_le_bytes(*c) as f32)
                    .collect();
            }
        }
        DTYPE_FLOAT16 => {
            if !tp.raw_data.is_empty() {
                f32_data = tp
                    .raw_data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| fp16_to_f32(u16::from_le_bytes(*c)))
                    .collect();
            } else if !tp.int32_data.is_empty() {
                f32_data = tp
                    .int32_data
                    .iter()
                    .map(|&v| fp16_to_f32(v as u16))
                    .collect();
            }
        }
        DTYPE_BFLOAT16 => {
            if !tp.raw_data.is_empty() {
                f32_data = tp
                    .raw_data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| bf16_to_f32(u16::from_le_bytes(*c)))
                    .collect();
            }
        }
        DTYPE_INT64 => {
            if !tp.int64_data.is_empty() {
                i64_data = tp.int64_data.clone();
            } else if !tp.raw_data.is_empty() {
                i64_data = tp
                    .raw_data
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| i64::from_le_bytes(*c))
                    .collect();
            }
            f32_data = i64_data.iter().map(|&v| v as f32).collect();
        }
        DTYPE_INT32 => {
            if !tp.int32_data.is_empty() {
                i64_data = tp.int32_data.iter().map(|&v| i64::from(v)).collect();
            } else if !tp.raw_data.is_empty() {
                i64_data = tp
                    .raw_data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| i64::from(i32::from_le_bytes(*c)))
                    .collect();
            }
            f32_data = i64_data.iter().map(|&v| v as f32).collect();
        }
        DTYPE_INT16 => {
            if !tp.int32_data.is_empty() {
                i64_data = tp.int32_data.iter().map(|&v| i64::from(v as i16)).collect();
            } else if !tp.raw_data.is_empty() {
                i64_data = tp
                    .raw_data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| i64::from(i16::from_le_bytes(*c)))
                    .collect();
            }
            f32_data = i64_data.iter().map(|&v| v as f32).collect();
        }
        DTYPE_UINT16 => {
            if !tp.int32_data.is_empty() {
                i64_data = tp.int32_data.iter().map(|&v| i64::from(v as u16)).collect();
            } else if !tp.raw_data.is_empty() {
                i64_data = tp
                    .raw_data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| i64::from(u16::from_le_bytes(*c)))
                    .collect();
            }
            f32_data = i64_data.iter().map(|&v| v as f32).collect();
        }
        DTYPE_INT8 => {
            if !tp.int32_data.is_empty() {
                i64_data = tp.int32_data.iter().map(|&v| i64::from(v as i8)).collect();
            } else {
                i64_data = tp.raw_data.iter().map(|&b| i64::from(b as i8)).collect();
            }
            f32_data = i64_data.iter().map(|&v| v as f32).collect();
        }
        DTYPE_UINT8 => {
            if !tp.int32_data.is_empty() {
                i64_data = tp.int32_data.iter().map(|&v| i64::from(v as u8)).collect();
            } else {
                i64_data = tp.raw_data.iter().map(|&b| i64::from(b)).collect();
            }
            f32_data = i64_data.iter().map(|&v| v as f32).collect();
        }
        DTYPE_BOOL => {
            if !tp.int32_data.is_empty() {
                i64_data = tp.int32_data.iter().map(|&v| i64::from(v != 0)).collect();
            } else {
                i64_data = tp.raw_data.iter().map(|&b| i64::from(b != 0)).collect();
            }
            f32_data = i64_data.iter().map(|&v| v as f32).collect();
        }
        other => {
            return Err(OnnxError::TensorData {
                name: tp.name.clone(),
                dtype: other,
            });
        }
    }

    let size = dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
    let width = match tp.data_type {
        DTYPE_FLOAT | DTYPE_INT32 => 4,
        DTYPE_INT64 | DTYPE_DOUBLE => 8,
        DTYPE_FLOAT16 | DTYPE_BFLOAT16 | DTYPE_INT16 | DTYPE_UINT16 => 2,
        _ => 1,
    };
    if tp.dims.iter().any(|&d| d < 0)
        || size != Some(f32_data.len())
        || (!tp.raw_data.is_empty()
            && size.and_then(|n| n.checked_mul(width)) != Some(tp.raw_data.len()))
    {
        return Err(OnnxError::TensorData {
            name: tp.name.clone(),
            dtype: tp.data_type,
        });
    }
    Ok(OnnxTensor {
        name: tp.name.clone(),
        dims,
        dtype: tp.data_type,
        f32_data,
        i64_data,
    })
}

fn parse_value_info(v: &ValueInfoProto) -> OnnxValueInfo {
    let mut dims = Vec::new();
    let mut elem_type = DTYPE_FLOAT;
    // Without a shape even the rank is unknown. An empty list would read as a scalar.
    let known = (v.r#type.as_ref())
        .and_then(|t| t.tensor_type.as_ref())
        .is_some_and(|t| t.shape.is_some());
    if !known {
        dims.extend([-1, -1]);
    }
    if let Some(ty) = &v.r#type
        && let Some(tt) = &ty.tensor_type
    {
        elem_type = tt.elem_type;
        if let Some(sh) = &tt.shape {
            for d in &sh.dim {
                if d.dim_value > 0 {
                    dims.push(d.dim_value);
                } else {
                    dims.push(-1);
                }
            }
        }
    }
    OnnxValueInfo {
        name: v.name.clone(),
        dims,
        elem_type,
    }
}

pub fn load_bytes(bytes: &[u8]) -> Result<OnnxModel> {
    let mp = ModelProto::decode(bytes)?;
    let graph = mp.graph.ok_or(OnnxError::MissingGraph)?;
    let opset = mp
        .opset_import
        .iter()
        .find(|o| o.domain.is_empty() || o.domain == "ai.onnx")
        .map(|o| o.version)
        .unwrap_or(16);

    let mut initializers = HashMap::with_capacity(graph.initializer.len());
    for tp in &graph.initializer {
        let t = decode_tensor(tp)?;
        initializers.insert(t.name.clone(), t);
    }

    let inputs: Vec<OnnxValueInfo> = graph
        .input
        .iter()
        .filter(|v| !initializers.contains_key(&v.name))
        .map(parse_value_info)
        .collect();
    let outputs: Vec<OnnxValueInfo> = graph.output.iter().map(parse_value_info).collect();

    let mut nodes = Vec::with_capacity(graph.node.len());
    for n in &graph.node {
        let mut attrs = BTreeMap::new();
        for a in &n.attribute {
            let val = match a.r#type {
                1 => AttrValue::Float(a.f),
                2 => AttrValue::Int(a.i),
                3 => AttrValue::String(String::from_utf8_lossy(&a.s).into_owned()),
                4 => {
                    if let Some(t) = &a.t {
                        AttrValue::Tensor(decode_tensor(t)?)
                    } else {
                        continue;
                    }
                }
                6 => AttrValue::Floats(a.floats.clone()),
                7 => AttrValue::Ints(a.ints.clone()),
                8 => AttrValue::Strings(
                    a.strings
                        .iter()
                        .map(|s| String::from_utf8_lossy(s).into_owned())
                        .collect(),
                ),
                _ => continue,
            };
            attrs.insert(a.name.clone(), val);
        }
        // Torch exports use Constant nodes for Clip bounds, split sizes and shapes.
        // Resolve those exactly like initializers, preserving the integer payload.
        if let [name] = n.output.as_slice() {
            let constant = match n.op_type.as_str() {
                "Constant" => match attrs.get("value") {
                    Some(AttrValue::Tensor(t)) => Some(t.clone()),
                    _ => {
                        let mut tp = TensorProto::default();
                        if let Some(AttrValue::Float(f)) = attrs.get("value_float") {
                            tp.data_type = DTYPE_FLOAT;
                            tp.float_data.push(*f);
                        } else if let Some(AttrValue::Int(i)) = attrs.get("value_int") {
                            tp.data_type = DTYPE_INT64;
                            tp.int64_data.push(*i);
                        } else if let Some(AttrValue::Ints(v)) = attrs.get("value_ints") {
                            tp.data_type = DTYPE_INT64;
                            tp.dims.push(v.len() as i64);
                            tp.int64_data = v.clone();
                        } else if let Some(AttrValue::Floats(v)) = attrs.get("value_floats") {
                            tp.data_type = DTYPE_FLOAT;
                            tp.dims.push(v.len() as i64);
                            tp.float_data = v.clone();
                        } else {
                            return Err(OnnxError::TensorData {
                                name: name.clone(),
                                dtype: 0,
                            });
                        }
                        Some(decode_tensor(&tp)?)
                    }
                },
                "Identity" => n.input.first().and_then(|i| initializers.get(i)).cloned(),
                _ => None,
            };
            if let Some(mut t) = constant {
                t.name.clone_from(name);
                initializers.insert(name.clone(), t);
                continue;
            }
        }
        nodes.push(OnnxNode {
            name: n.name.clone(),
            op_type: n.op_type.clone(),
            inputs: n.input.clone(),
            outputs: n.output.clone(),
            attrs,
        });
    }

    Ok(OnnxModel {
        opset,
        graph_name: graph.name,
        inputs,
        outputs,
        initializers,
        nodes,
    })
}

pub fn load_file(path: impl AsRef<Path>) -> Result<OnnxModel> {
    let bytes = std::fs::read(path)?;
    load_bytes(&bytes)
}

// --- Synthetic ONNX model generator for tests & `n40c testgen` ---

fn make_vi(name: &str, dims: &[i64]) -> ValueInfoProto {
    ValueInfoProto {
        name: name.to_string(),
        r#type: Some(TypeProto {
            tensor_type: Some(TensorTypeProto {
                elem_type: DTYPE_FLOAT,
                shape: Some(TensorShapeProto {
                    dim: dims
                        .iter()
                        .map(|&v| Dimension {
                            dim_value: v,
                            dim_param: String::new(),
                        })
                        .collect(),
                }),
            }),
        }),
    }
}

fn make_f32_tensor(name: &str, dims: &[i64], data: &[f32]) -> TensorProto {
    let mut raw = Vec::with_capacity(data.len() * 4);
    for &v in data {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    TensorProto {
        dims: dims.to_vec(),
        data_type: DTYPE_FLOAT,
        name: name.to_string(),
        raw_data: raw,
        ..Default::default()
    }
}

fn make_i64_tensor(name: &str, dims: &[i64], data: &[i64]) -> TensorProto {
    TensorProto {
        dims: dims.to_vec(),
        data_type: DTYPE_INT64,
        name: name.to_string(),
        int64_data: data.to_vec(),
        ..Default::default()
    }
}

fn attr_ints(name: &str, vals: &[i64]) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        ints: vals.to_vec(),
        r#type: 7,
        ..Default::default()
    }
}

fn attr_int(name: &str, val: i64) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        i: val,
        r#type: 2,
        ..Default::default()
    }
}

fn attr_float(name: &str, val: f32) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        f: val,
        r#type: 1,
        ..Default::default()
    }
}

fn det_weights(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((x >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0;
        out.push(u * scale);
    }
    out
}

fn wrap_model(graph: GraphProto) -> Vec<u8> {
    let mp = ModelProto {
        ir_version: 9,
        producer_name: "n40c-testgen".to_string(),
        producer_version: "0.1.0".to_string(),
        graph: Some(graph),
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 16,
        }],
    };
    mp.encode_to_vec()
}

mod vision;

/// Build a synthetic ONNX test model: `"linear"`, `"conv"`, `"conv-bn-relu"`, `"mlp"`, `"transformer"`.
pub fn generate_synthetic_onnx(kind: &str) -> std::result::Result<Vec<u8>, String> {
    match kind {
        "pyramid" => Ok(vision::pyramid()),
        "residual" | "inverted" | "se" => Ok(vision::classifier(kind)),
        "linear" => {
            let (ic, oc) = (64, 64);
            let w = det_weights(1, oc * ic, 0.25);
            let b = det_weights(2, oc, 0.1);
            let graph = GraphProto {
                name: "synthetic_linear".into(),
                input: vec![make_vi("x", &[1, ic as i64])],
                output: vec![make_vi("y", &[1, oc as i64])],
                initializer: vec![
                    make_f32_tensor("w0", &[oc as i64, ic as i64], &w),
                    make_f32_tensor("b0", &[oc as i64], &b),
                ],
                node: vec![NodeProto {
                    name: "gemm0".into(),
                    op_type: "Gemm".into(),
                    input: vec!["x".into(), "w0".into(), "b0".into()],
                    output: vec!["y".into()],
                    attribute: vec![attr_int("transB", 1)],
                    domain: String::new(),
                }],
            };
            Ok(wrap_model(graph))
        }
        "conv" => {
            let w = det_weights(10, 64 * 16 * 3 * 3, 0.15);
            let b = det_weights(11, 64, 0.05);
            let graph = GraphProto {
                name: "synthetic_conv".into(),
                input: vec![make_vi("x", &[1, 16, 8, 8])],
                output: vec![make_vi("y", &[1, 64, 8, 8])],
                initializer: vec![
                    make_f32_tensor("w0", &[64, 16, 3, 3], &w),
                    make_f32_tensor("b0", &[64], &b),
                ],
                node: vec![
                    NodeProto {
                        name: "conv0".into(),
                        op_type: "Conv".into(),
                        input: vec!["x".into(), "w0".into(), "b0".into()],
                        output: vec!["c0".into()],
                        attribute: vec![
                            attr_ints("kernel_shape", &[3, 3]),
                            attr_ints("strides", &[1, 1]),
                            attr_ints("pads", &[1, 1, 1, 1]),
                        ],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "relu0".into(),
                        op_type: "Relu".into(),
                        input: vec!["c0".into()],
                        output: vec!["y".into()],
                        attribute: vec![],
                        domain: String::new(),
                    },
                ],
            };
            Ok(wrap_model(graph))
        }
        "conv-bn-relu" => {
            let w0 = det_weights(20, 64 * 3 * 3 * 3, 0.25);
            let b0 = det_weights(21, 64, 0.05);
            let bn_s = vec![1.05f32; 64];
            let bn_b = det_weights(22, 64, 0.05);
            let bn_m = det_weights(23, 64, 0.02);
            let bn_v = vec![0.9f32; 64];
            let fc_w = det_weights(24, 64 * 64, 0.2);
            let fc_b = det_weights(25, 64, 0.05);
            let graph = GraphProto {
                name: "synthetic_conv_bn_relu".into(),
                input: vec![make_vi("x", &[1, 3, 16, 16])],
                output: vec![make_vi("y", &[1, 64])],
                initializer: vec![
                    make_f32_tensor("w0", &[64, 3, 3, 3], &w0),
                    make_f32_tensor("b0", &[64], &b0),
                    make_f32_tensor("bn_s", &[64], &bn_s),
                    make_f32_tensor("bn_b", &[64], &bn_b),
                    make_f32_tensor("bn_m", &[64], &bn_m),
                    make_f32_tensor("bn_v", &[64], &bn_v),
                    make_f32_tensor("fc_w", &[64, 64], &fc_w),
                    make_f32_tensor("fc_b", &[64], &fc_b),
                ],
                node: vec![
                    NodeProto {
                        name: "conv0".into(),
                        op_type: "Conv".into(),
                        input: vec!["x".into(), "w0".into(), "b0".into()],
                        output: vec!["c0".into()],
                        attribute: vec![
                            attr_ints("kernel_shape", &[3, 3]),
                            attr_ints("strides", &[2, 2]),
                            attr_ints("pads", &[1, 1, 1, 1]),
                        ],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "bn0".into(),
                        op_type: "BatchNormalization".into(),
                        input: vec![
                            "c0".into(),
                            "bn_s".into(),
                            "bn_b".into(),
                            "bn_m".into(),
                            "bn_v".into(),
                        ],
                        output: vec!["b0_out".into()],
                        attribute: vec![attr_float("epsilon", 1e-5)],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "relu0".into(),
                        op_type: "Relu".into(),
                        input: vec!["b0_out".into()],
                        output: vec!["r0".into()],
                        attribute: vec![],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "pool0".into(),
                        op_type: "MaxPool".into(),
                        input: vec!["r0".into()],
                        output: vec!["p0".into()],
                        attribute: vec![
                            attr_ints("kernel_shape", &[2, 2]),
                            attr_ints("strides", &[2, 2]),
                        ],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "gap".into(),
                        op_type: "GlobalAveragePool".into(),
                        input: vec!["p0".into()],
                        output: vec!["g0".into()],
                        attribute: vec![],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "flat".into(),
                        op_type: "Flatten".into(),
                        input: vec!["g0".into()],
                        output: vec!["f0".into()],
                        attribute: vec![attr_int("axis", 1)],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "fc0".into(),
                        op_type: "Gemm".into(),
                        input: vec!["f0".into(), "fc_w".into(), "fc_b".into()],
                        output: vec!["y".into()],
                        attribute: vec![attr_int("transB", 1)],
                        domain: String::new(),
                    },
                ],
            };
            Ok(wrap_model(graph))
        }
        "mlp" => {
            let (d, h) = (64, 128);
            let w1 = det_weights(30, h * d, 0.2);
            let b1 = det_weights(31, h, 0.05);
            let w2 = det_weights(32, d * h, 0.15);
            let b2 = det_weights(33, d, 0.05);
            let graph = GraphProto {
                name: "synthetic_mlp".into(),
                input: vec![make_vi("x", &[1, d as i64])],
                output: vec![make_vi("y", &[1, d as i64])],
                initializer: vec![
                    make_f32_tensor("w1", &[h as i64, d as i64], &w1),
                    make_f32_tensor("b1", &[h as i64], &b1),
                    make_f32_tensor("w2", &[d as i64, h as i64], &w2),
                    make_f32_tensor("b2", &[d as i64], &b2),
                ],
                node: vec![
                    NodeProto {
                        name: "fc1".into(),
                        op_type: "Gemm".into(),
                        input: vec!["x".into(), "w1".into(), "b1".into()],
                        output: vec!["h1".into()],
                        attribute: vec![attr_int("transB", 1)],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "relu1".into(),
                        op_type: "Relu".into(),
                        input: vec!["h1".into()],
                        output: vec!["a1".into()],
                        attribute: vec![],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "fc2".into(),
                        op_type: "Gemm".into(),
                        input: vec!["a1".into(), "w2".into(), "b2".into()],
                        output: vec!["y".into()],
                        attribute: vec![attr_int("transB", 1)],
                        domain: String::new(),
                    },
                ],
            };
            Ok(wrap_model(graph))
        }
        "transformer" => {
            // Single transformer decoder block: RMSNorm -> Q/K/V/O attention -> Add -> RMSNorm -> SwiGLU -> Add
            let (d, ff) = (64, 128);
            let gamma1 = vec![1.0f32; d];
            let gamma2 = vec![1.0f32; d];
            let w_q = det_weights(40, d * d, 0.18);
            let w_k = det_weights(41, d * d, 0.18);
            let w_v = det_weights(42, d * d, 0.18);
            let w_o = det_weights(43, d * d, 0.18);
            let w_gate = det_weights(44, ff * d, 0.16);
            let w_up = det_weights(45, ff * d, 0.16);
            let w_down = det_weights(46, d * ff, 0.14);
            let eps = vec![1e-6f32];
            let two = vec![2.0f32];
            let axes = vec![-1i64];
            let graph = GraphProto {
                name: "synthetic_transformer_block".into(),
                input: vec![make_vi("x", &[1, 4, d as i64])],
                output: vec![make_vi("y", &[1, 4, d as i64])],
                initializer: vec![
                    make_f32_tensor("gamma1", &[d as i64], &gamma1),
                    make_f32_tensor("gamma2", &[d as i64], &gamma2),
                    make_f32_tensor("eps", &[1], &eps),
                    make_f32_tensor("two", &[1], &two),
                    make_i64_tensor("axes", &[1], &axes),
                    make_f32_tensor("w_q", &[d as i64, d as i64], &w_q),
                    make_f32_tensor("w_k", &[d as i64, d as i64], &w_k),
                    make_f32_tensor("w_v", &[d as i64, d as i64], &w_v),
                    make_f32_tensor("w_o", &[d as i64, d as i64], &w_o),
                    make_f32_tensor("w_gate", &[d as i64, ff as i64], &w_gate),
                    make_f32_tensor("w_up", &[d as i64, ff as i64], &w_up),
                    make_f32_tensor("w_down", &[ff as i64, d as i64], &w_down),
                ],
                node: vec![
                    // RMSNorm 1 (decomposed ONNX ops, recognized by n40c-ir RMSNorm fusion!)
                    NodeProto {
                        name: "pow1".into(),
                        op_type: "Pow".into(),
                        input: vec!["x".into(), "two".into()],
                        output: vec!["x_sq".into()],
                        attribute: vec![],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "rm1".into(),
                        op_type: "ReduceMean".into(),
                        input: vec!["x_sq".into(), "axes".into()],
                        output: vec!["x_mean".into()],
                        attribute: vec![attr_int("keepdims", 1)],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "add_eps1".into(),
                        op_type: "Add".into(),
                        input: vec!["x_mean".into(), "eps".into()],
                        output: vec!["x_var".into()],
                        attribute: vec![],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "sqrt1".into(),
                        op_type: "Sqrt".into(),
                        input: vec!["x_var".into()],
                        output: vec!["x_std".into()],
                        attribute: vec![],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "div1".into(),
                        op_type: "Div".into(),
                        input: vec!["x".into(), "x_std".into()],
                        output: vec!["x_norm".into()],
                        attribute: vec![],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "mul_g1".into(),
                        op_type: "Mul".into(),
                        input: vec!["x_norm".into(), "gamma1".into()],
                        output: vec!["h_norm1".into()],
                        attribute: vec![],
                        domain: String::new(),
                    },
                    // Q, K, V, O projections
                    NodeProto {
                        name: "q_proj".into(),
                        op_type: "MatMul".into(),
                        input: vec!["h_norm1".into(), "w_q".into()],
                        output: vec!["q".into()],
                        attribute: vec![],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "k_proj".into(),
                        op_type: "MatMul".into(),
                        input: vec!["h_norm1".into(), "w_k".into()],
                        output: vec!["k".into()],
                        attribute: vec![],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "v_proj".into(),
                        op_type: "MatMul".into(),
                        input: vec!["h_norm1".into(), "w_v".into()],
                        output: vec!["v".into()],
                        attribute: vec![],
                        domain: String::new(),
                    },
                    // Simplified single-head attention output = o_proj(v + 0*q + 0*k) -> real MatMul(Q, K^T) -> Softmax -> MatMul(V)!
                    NodeProto {
                        name: "k_t".into(),
                        op_type: "Transpose".into(),
                        input: vec!["k".into()],
                        output: vec!["kt".into()],
                        attribute: vec![attr_ints("perm", &[0, 2, 1])],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "qk".into(),
                        op_type: "MatMul".into(),
                        input: vec!["q".into(), "kt".into()],
                        output: vec!["scores".into()],
                        attribute: vec![],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "sm".into(),
                        op_type: "Softmax".into(),
                        input: vec!["scores".into()],
                        output: vec!["probs".into()],
                        attribute: vec![attr_int("axis", -1)],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "attn_ctx".into(),
                        op_type: "MatMul".into(),
                        input: vec!["probs".into(), "v".into()],
                        output: vec!["ctx".into()],
                        attribute: vec![],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "o_proj".into(),
                        op_type: "MatMul".into(),
                        input: vec!["ctx".into(), "w_o".into()],
                        output: vec!["attn_out".into()],
                        attribute: vec![],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "res1".into(),
                        op_type: "Add".into(),
                        input: vec!["x".into(), "attn_out".into()],
                        output: vec!["h1".into()],
                        attribute: vec![],
                        domain: String::new(),
                    },
                    // RMSNorm 2
                    NodeProto {
                        name: "pow2".into(),
                        op_type: "Pow".into(),
                        input: vec!["h1".into(), "two".into()],
                        output: vec!["h1_sq".into()],
                        attribute: vec![],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "rm2".into(),
                        op_type: "ReduceMean".into(),
                        input: vec!["h1_sq".into(), "axes".into()],
                        output: vec!["h1_mean".into()],
                        attribute: vec![attr_int("keepdims", 1)],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "add_eps2".into(),
                        op_type: "Add".into(),
                        input: vec!["h1_mean".into(), "eps".into()],
                        output: vec!["h1_var".into()],
                        attribute: vec![],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "sqrt2".into(),
                        op_type: "Sqrt".into(),
                        input: vec!["h1_var".into()],
                        output: vec!["h1_std".into()],
                        attribute: vec![],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "div2".into(),
                        op_type: "Div".into(),
                        input: vec!["h1".into(), "h1_std".into()],
                        output: vec!["h1_norm".into()],
                        attribute: vec![],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "mul_g2".into(),
                        op_type: "Mul".into(),
                        input: vec!["h1_norm".into(), "gamma2".into()],
                        output: vec!["h_norm2".into()],
                        attribute: vec![],
                        domain: String::new(),
                    },
                    // SwiGLU FFN: silu(gate) * up -> down
                    NodeProto {
                        name: "gate_proj".into(),
                        op_type: "MatMul".into(),
                        input: vec!["h_norm2".into(), "w_gate".into()],
                        output: vec!["gate_raw".into()],
                        attribute: vec![],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "gate_sig".into(),
                        op_type: "Sigmoid".into(),
                        input: vec!["gate_raw".into()],
                        output: vec!["gate_s".into()],
                        attribute: vec![],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "gate_silu".into(),
                        op_type: "Mul".into(),
                        input: vec!["gate_raw".into(), "gate_s".into()],
                        output: vec!["gate_act".into()],
                        attribute: vec![],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "up_proj".into(),
                        op_type: "MatMul".into(),
                        input: vec!["h_norm2".into(), "w_up".into()],
                        output: vec!["up_raw".into()],
                        attribute: vec![],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "swiglu_mul".into(),
                        op_type: "Mul".into(),
                        input: vec!["gate_act".into(), "up_raw".into()],
                        output: vec!["ffn_hid".into()],
                        attribute: vec![],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "down_proj".into(),
                        op_type: "MatMul".into(),
                        input: vec!["ffn_hid".into(), "w_down".into()],
                        output: vec!["ffn_out".into()],
                        attribute: vec![],
                        domain: String::new(),
                    },
                    NodeProto {
                        name: "res2".into(),
                        op_type: "Add".into(),
                        input: vec!["h1".into(), "ffn_out".into()],
                        output: vec!["y".into()],
                        attribute: vec![],
                        domain: String::new(),
                    },
                ],
            };
            Ok(wrap_model(graph))
        }
        other => Err(format!(
            "unknown testgen kind {other:?}; expected one of: linear, conv, conv-bn-relu, mlp, transformer"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_trailing_partial_initializer() {
        let mut t = make_f32_tensor("w", &[1], &[0.25]);
        t.raw_data.push(0);
        assert!(decode_tensor(&t).is_err());
    }

    #[test]
    fn synthetic_models_roundtrip_protobuf() {
        for kind in ["linear", "conv", "conv-bn-relu", "mlp", "transformer"] {
            let bytes = generate_synthetic_onnx(kind).expect("gen");
            let model = load_bytes(&bytes).expect("parse");
            assert_eq!(model.inputs.len(), 1);
            assert_eq!(model.outputs.len(), 1);
            assert!(!model.nodes.is_empty());
        }
    }
}
