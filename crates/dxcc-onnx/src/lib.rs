// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! ONNX frontend: reads a model into the IR (every node as written; initializers and `Constant`
//! nodes become constants), writes an IR graph back as a model, and writes the weight-free
//! visualization model a DXNN file carries.

pub mod proto;

use dxcc_ir::{Attr, Data, Graph, Node, Op, Tensor, Value, elem};
use prost::Message;
use proto::*;
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum OnnxError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("protobuf: {0}")]
    Decode(#[from] prost::DecodeError),
    #[error("{0}")]
    Unsupported(String),
}

fn unsupported<T>(msg: impl Into<String>) -> Result<T, OnnxError> {
    Err(OnnxError::Unsupported(msg.into()))
}

fn le<const N: usize>(raw: &[u8]) -> impl Iterator<Item = [u8; N]> + '_ {
    raw.as_chunks::<N>().0.iter().copied()
}

pub fn tensor_from_proto(t: &TensorProto) -> Result<Tensor, OnnxError> {
    let name = t.name.clone().unwrap_or_default();
    let shape: Option<Vec<usize>> = t.dims.iter().map(|&d| usize::try_from(d).ok()).collect();
    let count = shape.as_ref().and_then(|s| s.iter().try_fold(1usize, |n, &d| n.checked_mul(d)));
    let (Some(shape), Some(count)) = (shape, count) else {
        return unsupported(format!("tensor {name}: invalid shape {:?}", t.dims));
    };
    if t.data_location == Some(1) {
        return unsupported(format!("tensor {name}: external data is not supported"));
    }
    let dt = t.data_type.unwrap_or(0);
    let data = match (dt, &t.raw_data) {
        (data_type::FLOAT, Some(raw)) => Data::F32(le::<4>(raw).map(f32::from_le_bytes).collect()),
        (data_type::FLOAT, None) => Data::F32(t.float_data.clone()),
        (data_type::DOUBLE, Some(raw)) => Data::F32(le::<8>(raw).map(|b| f64::from_le_bytes(b) as f32).collect()),
        (data_type::DOUBLE, None) => Data::F32(t.double_data.iter().map(|&v| v as f32).collect()),
        (data_type::INT64, Some(raw)) => Data::I64(le::<8>(raw).map(i64::from_le_bytes).collect()),
        (data_type::INT64, None) => Data::I64(t.int64_data.clone()),
        (data_type::INT32, Some(raw)) => Data::I64(le::<4>(raw).map(|b| i32::from_le_bytes(b) as i64).collect()),
        (data_type::INT32, None) => Data::I64(t.int32_data.iter().map(|&v| v as i64).collect()),
        (elem::INT4 | elem::UINT4 | elem::INT8 | elem::UINT8, None) => {
            let (len, signed) = match dt {
                elem::INT4 | elem::UINT4 => (count.div_ceil(2), false),
                elem::INT8 => (count, true),
                _ => (count, false),
            };
            let range = if signed { -128..=127 } else { 0..=255 };
            if t.int32_data.len() != len || t.int32_data.iter().any(|v| !range.contains(v)) {
                return unsupported(format!("tensor {name}: invalid int32_data for type {dt} and shape {shape:?}"));
            }
            Data::Raw { elem_type: dt, bytes: t.int32_data.iter().map(|&v| v as u8).collect() }
        }
        (_, Some(raw)) => Data::Raw { elem_type: dt, bytes: raw.clone() },
        _ => return unsupported(format!("tensor {name}: data type {dt} without raw data is not supported")),
    };
    let len = match &data {
        Data::F32(v) => v.len(),
        Data::I64(v) => v.len(),
        Data::Raw { .. } => count,
    };
    if len != count {
        return unsupported(format!("tensor {name}: {len} values for shape {shape:?}"));
    }
    Ok(Tensor { shape, data })
}

pub fn tensor_to_proto(name: &str, t: &Tensor) -> TensorProto {
    let (data_type, raw) = match &t.data {
        Data::F32(v) => (data_type::FLOAT, v.iter().flat_map(|x| x.to_le_bytes()).collect()),
        Data::I64(v) => (data_type::INT64, v.iter().flat_map(|x| x.to_le_bytes()).collect()),
        Data::Raw { elem_type, bytes } => (*elem_type, bytes.clone()),
    };
    TensorProto {
        dims: t.shape.iter().map(|&d| d as i64).collect(),
        data_type: Some(data_type),
        name: Some(name.into()),
        raw_data: Some(raw),
        ..Default::default()
    }
}

/// The shape of a value; a dynamic leading (batch) dimension is taken as 1.
fn static_shape(v: &ValueInfoProto) -> Option<Vec<usize>> {
    let Some(TypeProto { value: Some(TypeValue::TensorType(t)) }) = &v.r#type else { return None };
    let dims = &t.shape.as_ref()?.dim;
    dims.iter()
        .enumerate()
        .map(|(i, d)| match d.value {
            Some(DimValue::DimValue(x)) if x > 0 => Some(x as usize),
            _ if i == 0 && dims.len() >= 2 => Some(1),
            _ => None,
        })
        .collect()
}

fn value_info(v: &ValueInfoProto) -> Result<Value, OnnxError> {
    let name = v.name.clone().unwrap_or_default();
    match static_shape(v) {
        Some(shape) => Ok(Value { name, shape }),
        None => unsupported(format!("{name}: dynamic or missing shapes are not supported; fix every dimension first")),
    }
}

fn attr_from_proto(a: &AttributeProto) -> Result<Attr, OnnxError> {
    Ok(match a.r#type {
        Some(attr_type::INT) => Attr::Int(a.i.unwrap_or(0)),
        Some(attr_type::INTS) => Attr::Ints(a.ints.clone()),
        Some(attr_type::FLOAT) => Attr::Float(a.f.unwrap_or(0.0)),
        Some(attr_type::FLOATS) => Attr::Floats(a.floats.clone()),
        Some(attr_type::STRING) => Attr::Str(String::from_utf8_lossy(a.s.as_deref().unwrap_or(&[])).into()),
        Some(attr_type::STRINGS) => Attr::Strs(a.strings.iter().map(|s| String::from_utf8_lossy(s).into()).collect()),
        Some(attr_type::TENSOR) => match &a.t {
            Some(t) => Attr::Tensor(tensor_from_proto(t)?),
            None => return unsupported("tensor attribute without a tensor"),
        },
        t => return unsupported(format!("attribute {} of type {t:?} is not supported", a.name.clone().unwrap_or_default())),
    })
}

/// The tensor a `Constant` node produces.
fn constant_value(attrs: &BTreeMap<String, Attr>) -> Option<Tensor> {
    let (k, v) = attrs.iter().next()?;
    Some(match (k.as_str(), v) {
        ("value", Attr::Tensor(t)) => t.clone(),
        ("value_float", Attr::Float(f)) => Tensor::f32(vec![], vec![*f]),
        ("value_floats", Attr::Floats(f)) => Tensor::f32(vec![f.len()], f.clone()),
        ("value_int", Attr::Int(i)) => Tensor::i64(vec![], vec![*i]),
        ("value_ints", Attr::Ints(i)) => Tensor::i64(vec![i.len()], i.clone()),
        _ => return None,
    })
}

pub fn decode_model(bytes: &[u8]) -> Result<ModelProto, OnnxError> {
    Ok(ModelProto::decode(bytes)?)
}

pub fn load(path: impl AsRef<Path>) -> Result<Graph, OnnxError> {
    from_model(&decode_model(&std::fs::read(path)?)?)
}

pub fn from_model(model: &ModelProto) -> Result<Graph, OnnxError> {
    let Some(g) = &model.graph else { return unsupported("model has no graph") };
    let mut consts = BTreeMap::new();
    for t in &g.initializer {
        consts.insert(t.name.clone().unwrap_or_default(), tensor_from_proto(t)?);
    }
    let inputs =
        g.input.iter().filter(|v| !consts.contains_key(v.name.as_deref().unwrap_or(""))).map(value_info).collect::<Result<_, _>>()?;
    let outputs = g.output.iter().map(value_info).collect::<Result<_, _>>()?;
    let shapes = g.value_info.iter().filter_map(|v| Some((v.name.clone()?, static_shape(v)?))).collect();
    let opset = model
        .opset_import
        .iter()
        .find(|o| matches!(o.domain.as_deref(), None | Some("") | Some("ai.onnx")))
        .and_then(|o| o.version)
        .unwrap_or(1);
    let mut nodes = Vec::new();
    for n in &g.node {
        let attrs = n
            .attribute
            .iter()
            .map(|a| Ok((a.name.clone().unwrap_or_default(), attr_from_proto(a)?)))
            .collect::<Result<BTreeMap<_, _>, OnnxError>>()?;
        let op_type = n.op_type.clone().unwrap_or_default();
        let domain = n.domain.clone().unwrap_or_default();
        if op_type == "Constant" && domain.is_empty() {
            let Some(t) = constant_value(&attrs) else { return unsupported("Constant node without a supported value") };
            consts.insert(n.output[0].clone(), t);
            continue;
        }
        nodes.push(Node {
            name: n.name.clone().unwrap_or_default(),
            op_type,
            domain,
            inputs: n.input.clone(),
            outputs: n.output.clone(),
            attrs,
            op: Op::Onnx,
        });
    }
    let mut graph = Graph { name: g.name.clone().unwrap_or_default(), inputs, outputs, nodes, consts, shapes, opset };
    dxcc_ir::shape::infer_shapes(&mut graph);
    Ok(graph)
}

/// Serialized [`to_model`].
pub fn to_bytes(g: &Graph, producer: &str) -> Vec<u8> {
    to_model(g, producer).encode_to_vec()
}

/// Write an IR graph as an ONNX model (lowered `Linear` nodes as Conv, or MatMul plus Add).
pub fn to_model(g: &Graph, producer: &str) -> ModelProto {
    let mut g = g.clone();
    let mut nodes = Vec::new();
    // every value name of the graph, so that the names made below stay distinct
    let mut used: std::collections::BTreeSet<String> = g.nodes.iter().flat_map(|n| n.outputs.iter().cloned()).collect();
    for n in std::mem::take(&mut g.nodes) {
        let Op::Linear { n: out, k, weight, bias } = &n.op else {
            nodes.push(n);
            continue;
        };
        let base = if n.name.is_empty() { "linear".to_string() } else { n.name.clone() };
        if n.op_type == "Conv" {
            let w = g.add_const(&format!("{base}_weight"), Tensor::f32(vec![*out, *k, 1, 1], weight.clone()));
            let mut inputs = vec![n.inputs[0].clone(), w];
            if let Some(b) = bias {
                inputs.push(g.add_const(&format!("{base}_bias"), Tensor::f32(vec![*out], b.clone())));
            }
            nodes.push(Node { inputs, op: Op::Onnx, ..n.clone() });
        } else {
            let mut wt = vec![0f32; k * out];
            for r in 0..*out {
                for c in 0..*k {
                    wt[c * out + r] = weight[r * k + c];
                }
            }
            let w = g.add_const(&format!("{base}_weight"), Tensor::f32(vec![*k, *out], wt));
            let mm =
                Node { op_type: "MatMul".into(), inputs: vec![n.inputs[0].clone(), w], attrs: BTreeMap::new(), op: Op::Onnx, ..n.clone() };
            match bias {
                None => nodes.push(mm),
                Some(b) => {
                    let mid = (1..).map(|i| format!("{base}_mm{i}")).find(|c| !used.contains(c) && g.shape_of(c).is_none()).unwrap();
                    used.insert(mid.clone());
                    let b = g.add_const(&format!("{base}_bias"), Tensor::f32(vec![*out], b.clone()));
                    nodes.push(Node { outputs: vec![mid.clone()], ..mm });
                    nodes.push(Node::new(format!("{base}_add"), "Add", &[&mid, &b], &[&n.outputs[0]]));
                }
            }
        }
    }
    g.nodes = nodes;
    g.prune_consts();
    let node = g
        .nodes
        .iter()
        .map(|n| NodeProto {
            input: n.inputs.clone(),
            output: n.outputs.clone(),
            name: (!n.name.is_empty()).then(|| n.name.clone()),
            op_type: Some(n.op_type.clone()),
            attribute: n.attrs.iter().map(|(k, v)| attr_proto(k, v)).collect(),
            domain: (!n.domain.is_empty()).then(|| n.domain.clone()),
        })
        .collect();
    ModelProto {
        ir_version: Some(if g.opset >= 21 { 10 } else { 9 }),
        producer_name: Some(producer.into()),
        producer_version: None,
        graph: Some(GraphProto {
            node,
            name: Some(g.name.clone()),
            initializer: g.consts.iter().map(|(k, t)| tensor_to_proto(k, t)).collect(),
            input: g.inputs.iter().map(|v| tensor_value(&v.name, &v.shape)).collect(),
            output: g.outputs.iter().map(|v| tensor_value(&v.name, &v.shape)).collect(),
            value_info: vec![],
        }),
        opset_import: vec![OperatorSetIdProto { domain: Some(String::new()), version: Some(g.opset) }],
    }
}

// ---------------------------------------------------------------------------- writing models
fn tensor_value(name: &str, shape: &[usize]) -> ValueInfoProto {
    ValueInfoProto {
        name: Some(name.into()),
        r#type: Some(TypeProto {
            value: Some(TypeValue::TensorType(TypeTensor {
                elem_type: Some(data_type::FLOAT),
                shape: Some(TensorShapeProto {
                    dim: shape.iter().map(|&d| Dimension { value: Some(DimValue::DimValue(d as i64)) }).collect(),
                }),
            })),
        }),
    }
}

fn attr_proto(name: &str, a: &Attr) -> AttributeProto {
    let mut p = AttributeProto { name: Some(name.into()), ..Default::default() };
    match a {
        Attr::Int(v) => {
            p.i = Some(*v);
            p.r#type = Some(attr_type::INT);
        }
        Attr::Ints(v) => {
            p.ints = v.clone();
            p.r#type = Some(attr_type::INTS);
        }
        Attr::Float(v) => {
            p.f = Some(*v);
            p.r#type = Some(attr_type::FLOAT);
        }
        Attr::Floats(v) => {
            p.floats = v.clone();
            p.r#type = Some(attr_type::FLOATS);
        }
        Attr::Str(s) => {
            p.s = Some(s.as_bytes().to_vec());
            p.r#type = Some(attr_type::STRING);
        }
        Attr::Strs(v) => {
            p.strings = v.iter().map(|s| s.as_bytes().to_vec()).collect();
            p.r#type = Some(attr_type::STRINGS);
        }
        Attr::Tensor(t) => {
            p.t = Some(tensor_to_proto("", t));
            p.r#type = Some(attr_type::TENSOR);
        }
    }
    p
}

/// One node of the visualization model.
pub struct VisNode {
    pub op_type: String,
    pub name: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attrs: BTreeMap<String, Attr>,
}

/// Identity fields of the visualization model (see dxcc-emit's Profile).
pub struct VisProfile<'a> {
    pub ir_version: i64,
    pub producer_name: &'a str,
    pub opset: i64,
}

/// Serialize the weight-free graph a DXNN file stores next to each NPU graph.
pub fn vis_model(nodes: &[VisNode], inputs: &[(&str, &[usize])], outputs: &[(&str, &[usize])], graph: &str, p: &VisProfile) -> Vec<u8> {
    let node = nodes
        .iter()
        .map(|n| NodeProto {
            input: n.inputs.clone(),
            output: n.outputs.clone(),
            name: Some(n.name.clone()),
            op_type: Some(n.op_type.clone()),
            attribute: n.attrs.iter().map(|(k, v)| attr_proto(k, v)).collect(),
            domain: None,
        })
        .collect();
    let m = ModelProto {
        ir_version: Some(p.ir_version),
        producer_name: Some(p.producer_name.into()),
        producer_version: None,
        graph: Some(GraphProto {
            node,
            name: Some(graph.into()),
            initializer: vec![],
            input: inputs.iter().map(|(n, s)| tensor_value(n, s)).collect(),
            output: outputs.iter().map(|(n, s)| tensor_value(n, s)).collect(),
            value_info: vec![],
        }),
        opset_import: vec![OperatorSetIdProto { domain: Some(String::new()), version: Some(p.opset) }],
    };
    m.encode_to_vec()
}

/// A one-layer model `y = Conv1x1(x)` (or MatMul / Gemm form), for tests and silicon checks.
pub fn linear_model(k: usize, n: usize, weight: &[f32], bias: Option<&[f32]>, flat: bool, opset: i64) -> Vec<u8> {
    let raw = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let tensor = |name: &str, dims: Vec<i64>, v: &[f32]| TensorProto {
        dims,
        data_type: Some(data_type::FLOAT),
        name: Some(name.into()),
        raw_data: Some(raw(v)),
        ..Default::default()
    };
    let (node, inits, xin, yout) = if flat {
        let mut wt = vec![0f32; k * n];
        for r in 0..n {
            for c in 0..k {
                wt[c * n + r] = weight[r * k + c];
            }
        }
        let mut inits = vec![tensor("w", vec![k as i64, n as i64], &wt)];
        let mut inputs = vec!["x".to_string(), "w".to_string()];
        let op = if let Some(b) = bias {
            inits.push(tensor("b", vec![n as i64], b));
            inputs.push("b".into());
            "Gemm"
        } else {
            "MatMul"
        };
        (
            NodeProto { input: inputs, output: vec!["y".into()], op_type: Some(op.into()), ..Default::default() },
            inits,
            vec![1, k],
            vec![1, n],
        )
    } else {
        let mut inits = vec![tensor("w", vec![n as i64, k as i64, 1, 1], weight)];
        let mut inputs = vec!["x".to_string(), "w".to_string()];
        if let Some(b) = bias {
            inits.push(tensor("b", vec![n as i64], b));
            inputs.push("b".into());
        }
        let attribute = vec![attr_proto("kernel_shape", &Attr::Ints(vec![1, 1]))];
        (
            NodeProto { input: inputs, output: vec!["y".into()], op_type: Some("Conv".into()), attribute, ..Default::default() },
            inits,
            vec![1, k, 1, 1],
            vec![1, n, 1, 1],
        )
    };
    ModelProto {
        ir_version: Some(9),
        producer_name: Some("dx-open-compiler".into()),
        producer_version: None,
        graph: Some(GraphProto {
            node: vec![node],
            name: Some("g".into()),
            initializer: inits,
            input: vec![tensor_value("x", &xin)],
            output: vec![tensor_value("y", &yout)],
            value_info: vec![],
        }),
        opset_import: vec![OperatorSetIdProto { domain: Some(String::new()), version: Some(opset) }],
    }
    .encode_to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_model_round_trip() {
        let w: Vec<f32> = (0..6).map(|i| i as f32).collect();
        for flat in [false, true] {
            let bytes = linear_model(3, 2, &w, Some(&[1.0, 2.0]), flat, 18);
            let mut g = from_model(&decode_model(&bytes).unwrap()).unwrap();
            dxcc_ir::run_passes(&mut g, &[&dxcc_ir::LowerLinear]).unwrap();
            assert_eq!(g.nodes.len(), 1);
            match &g.nodes[0].op {
                Op::Linear { n, k, weight, bias } => {
                    assert_eq!((*n, *k), (2, 3));
                    assert_eq!(weight, &w);
                    assert_eq!(bias.as_deref(), Some(&[1.0, 2.0][..]));
                }
                _ => panic!(),
            }
        }
    }

    #[test]
    fn vis_model_bytes() {
        // Prefix of the visualization model in our k64_n64 reference compile.
        let mut attrs = BTreeMap::new();
        attrs.insert("dilations".into(), Attr::Ints(vec![1, 1]));
        attrs.insert("kernel_shape".into(), Attr::Ints(vec![1, 1]));
        let node = VisNode {
            op_type: "Conv".into(),
            name: "DX_unamed_Conv_0".into(),
            inputs: vec!["x".into(), "w".into()],
            outputs: vec!["y".into()],
            attrs,
        };
        let b = vis_model(
            &[node],
            &[("x", &[1, 64, 1, 1])],
            &[("y", &[1, 64, 1, 1])],
            "npu_0",
            &VisProfile { ir_version: 10, producer_name: "onnx_frontend_compiler", opset: 21 },
        );
        assert!(b.starts_with(b"\x08\n\x12\x16onnx_frontend_compiler:"));
        assert!(b.ends_with(b"B\x04\n\x00\x10\x15"));
        assert_eq!(b.len(), 178);
    }

    #[test]
    fn bad_tensor_dimensions_are_errors() {
        let cases = [
            TensorProto { dims: vec![-2, -2], data_type: Some(data_type::FLOAT), float_data: vec![0.0; 4], ..Default::default() },
            TensorProto {
                dims: vec![1i64 << 32, 1i64 << 32],
                data_type: Some(data_type::FLOAT),
                raw_data: Some(vec![]),
                ..Default::default()
            },
            TensorProto { dims: vec![-1, 0], data_type: Some(data_type::FLOAT), raw_data: Some(vec![]), ..Default::default() },
        ];
        for tp in &cases {
            let res = tensor_from_proto(tp);
            assert!(matches!(res, Err(OnnxError::Unsupported(_))), "expected Unsupported error for dims {:?}, got {res:?}", tp.dims);
        }
    }

    #[test]
    fn export_keeps_value_names_distinct() {
        let mut g = Graph::default();
        g.inputs.push(Value { name: "x".into(), shape: vec![1, 2] });
        g.outputs.push(Value { name: "y".into(), shape: vec![1, 2] });
        g.consts.insert("w1".into(), Tensor::f32(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]));
        g.consts.insert("b1".into(), Tensor::f32(vec![2], vec![0.5, -0.5]));
        g.consts.insert("w2".into(), Tensor::f32(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]));
        g.consts.insert("b2".into(), Tensor::f32(vec![2], vec![0.25, -0.25]));
        g.nodes.push(Node::new("", "Gemm", &["x", "w1", "b1"], &["h"]));
        g.nodes.push(Node::new("", "Gemm", &["h", "w2", "b2"], &["y"]));
        dxcc_ir::run_passes(&mut g, &[&dxcc_ir::LowerLinear]).unwrap();
        let model = to_model(&g, "test");
        let mut seen = std::collections::BTreeSet::new();
        for node in &model.graph.unwrap().node {
            for out in &node.output {
                assert!(seen.insert(out.clone()), "duplicate SSA output name: {out}");
            }
        }
    }
}
