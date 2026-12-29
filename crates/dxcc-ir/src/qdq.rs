// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Constant ONNX weight quantization and dequantization.

use crate::{Data, Graph, Node, Pass, PassError, Tensor, elem};

/// Fold scalar or per-axis INT4/UINT4/INT8/UINT8 weight Q/DQ with FP32 scales.
pub struct FoldConstantQuant;

#[derive(Clone, Copy)]
struct QuantType {
    elem_type: i32,
    bits: usize,
    min: i16,
    max: i16,
}

impl QuantType {
    fn new(elem_type: i32) -> Option<Self> {
        let (bits, min, max) = match elem_type {
            elem::INT4 => (4, -8, 7),
            elem::UINT4 => (4, 0, 15),
            elem::INT8 => (8, -128, 127),
            elem::UINT8 => (8, 0, 255),
            _ => return None,
        };
        Some(Self { elem_type, bits, min, max })
    }

    fn bytes(self, count: usize) -> usize {
        count.div_ceil(8 / self.bits)
    }

    fn raw(self, tensor: &Tensor, count: usize) -> Option<&[u8]> {
        match &tensor.data {
            Data::Raw { elem_type, bytes } if *elem_type == self.elem_type && bytes.len() == self.bytes(count) => Some(bytes),
            _ => None,
        }
    }

    fn read(self, bytes: &[u8], i: usize) -> i16 {
        let code = if self.bits == 4 { (bytes[i / 2] >> (4 * (i % 2))) & 15 } else { bytes[i] };
        let code = i16::from(code);
        if code > self.max { code - (1 << self.bits) } else { code }
    }

    fn write(self, bytes: &mut [u8], i: usize, code: i16) {
        if self.bits == 4 {
            bytes[i / 2] |= ((code as u8) & 15) << (4 * (i % 2));
        } else {
            bytes[i] = code as u8;
        }
    }
}

fn fold(g: &Graph, node: &Node) -> Option<Tensor> {
    let quantize = node.is("QuantizeLinear");
    if !quantize && !node.is("DequantizeLinear") {
        return None;
    }
    if !(2..=3).contains(&node.inputs.len())
        || node.outputs.len() != 1
        || node.attrs.iter().any(|(key, attr)| {
            !matches!(
                (key.as_str(), attr),
                ("axis", crate::Attr::Int(_))
                    | ("block_size", crate::Attr::Int(0))
                    | ("output_dtype", crate::Attr::Int(0))
                    | ("saturate", crate::Attr::Int(1))
            )
        })
    {
        return None;
    }

    let x = g.konst(&node.inputs[0])?;
    let scale = g.konst(&node.inputs[1])?;
    let Data::F32(scales) = &scale.data else { return None };
    if scales.iter().any(|&s| !s.is_finite() || s <= 0.0) {
        return None;
    }

    let count = x.shape.iter().try_fold(1usize, |a, &b| a.checked_mul(b))?;
    let stride = match scale.shape.as_slice() {
        [] if scales.len() == 1 => count,
        [channels] if g.opset >= 13 && *channels == scales.len() => {
            let axis = node.int("axis").unwrap_or(1);
            let rank = i64::try_from(x.shape.len()).ok()?;
            let axis = usize::try_from(if axis < 0 { axis + rank } else { axis }).ok()?;
            if x.shape.get(axis) != Some(channels) {
                return None;
            }
            x.shape[axis + 1..].iter().try_fold(1usize, |a, &b| a.checked_mul(b))?
        }
        _ => return None,
    };

    let zero = match node.inputs.get(2).filter(|name| !name.is_empty()) {
        Some(name) => Some(g.konst(name)?),
        None => None,
    };
    let ty = QuantType::new(if quantize { zero.map_or(elem::UINT8, Tensor::elem_type) } else { x.elem_type() })?;
    if ty.bits == 4 && g.opset < 21 {
        return None;
    }
    let zero_bytes = match zero {
        Some(zero) if zero.shape == scale.shape => Some(ty.raw(zero, scales.len())?),
        Some(_) => return None,
        None => None,
    };
    let params = |i| {
        let channel = (i / stride) % scales.len();
        let zero = zero_bytes.map_or(0, |bytes| ty.read(bytes, channel));
        (scales[channel], zero)
    };

    let data = if quantize {
        let Data::F32(values) = &x.data else { return None };
        if values.len() != count || values.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let mut bytes = vec![0; ty.bytes(count)];
        for (i, &value) in values.iter().enumerate() {
            let (scale, zero) = params(i);
            let code = ((value / scale).round_ties_even() + f32::from(zero)).clamp(f32::from(ty.min), f32::from(ty.max));
            ty.write(&mut bytes, i, code as i16);
        }
        Data::Raw { elem_type: ty.elem_type, bytes }
    } else {
        let bytes = ty.raw(x, count)?;
        Data::F32(
            (0..count)
                .map(|i| {
                    let (scale, zero) = params(i);
                    f32::from(ty.read(bytes, i) - zero) * scale
                })
                .collect(),
        )
    };
    Some(Tensor { shape: x.shape.clone(), data })
}

impl Pass for FoldConstantQuant {
    fn name(&self) -> &str {
        "fold-constant-quant"
    }

    fn run(&self, graph: &mut Graph) -> Result<bool, PassError> {
        let mut changed = false;
        for node in std::mem::take(&mut graph.nodes) {
            if let Some(tensor) = fold(graph, &node) {
                graph.consts.insert(node.outputs[0].clone(), tensor);
                changed = true;
            } else {
                graph.nodes.push(node);
            }
        }
        if changed {
            graph.prune_consts();
        }
        Ok(changed)
    }
}
