// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use std::collections::BTreeSet;

use dxcc_container::Dxnn;
use dxcc_target::{m1a::LANES, m1a_graph::FORMATTED_SCALE_BIAS};
use serde::Deserialize;
use serde_json::Value;

use crate::{
    Error, Result,
    decode::{InputRange, Kind, Limits},
};

pub(crate) const TARGET: &str = "M1A_4K";

#[derive(Debug, Deserialize)]
struct Region {
    name: String,
    size: usize,
    offset: usize,
    #[serde(rename = "type")]
    kind: String,
}

#[derive(Debug, Deserialize)]
struct Tensor {
    name: String,
    dtype: String,
    dtype_encoded: String,
    layout: String,
    shape: Vec<usize>,
    shape_encoded: Vec<usize>,
    align_unit: usize,
    transpose: Option<String>,
    scale: Option<f64>,
    bias: Option<f64>,
    memory: Region,
}

#[derive(Debug, Deserialize)]
struct Info {
    inputs: Vec<Tensor>,
    outputs: Vec<Tensor>,
    memory: Vec<Region>,
    counts: Counts,
}

#[derive(Debug, Deserialize)]
struct Counts {
    cmd: usize,
}

#[derive(Debug)]
pub(crate) struct Io {
    pub(crate) name: String,
    pub(crate) shape: Vec<usize>,
    pub(crate) channels: usize,
    pub(crate) pixels: usize,
    pub(crate) row: usize,
    pub(crate) size: usize,
    pub(crate) offset: usize,
    pub(crate) transposed: bool,
    pub(crate) kind: Kind,
    /// Scale and bias of an INT8 tensor that the host quantizes from FP32 values.
    pub(crate) quantizer: Option<(f64, f64)>,
}

impl Io {
    /// Whether callers supply INT8 codes instead of values.
    pub(crate) fn takes_codes(&self) -> bool {
        self.kind == Kind::I8 && self.quantizer.is_none()
    }

    pub(crate) fn elements(&self) -> usize {
        self.channels * self.pixels
    }

    pub(crate) fn logical_index(&self, pixel: usize, channel: usize) -> usize {
        if self.transposed { channel * self.pixels + pixel } else { pixel * self.channels + channel }
    }

    /// The blocked codes of FP32 values: `value * scale + bias`, rounded to the nearest code. No card
    /// recording shows how the vendor's runtime rounds, so a code can differ by one on a card.
    pub(crate) fn quantize(&self, values: &[f32]) -> Result<Vec<u8>> {
        self.check_values(values)?;
        let (scale, bias) = self.quantizer.ok_or_else(|| Error::Input(format!("input {:?} has no scale and bias", self.name)))?;
        let code = |&v: &f32| (f64::from(v) * scale + bias).round_ties_even().clamp(-128.0, 127.0) as i8 as u8;
        Ok(self.block(&values.iter().map(code).collect::<Vec<_>>()))
    }

    pub(crate) fn encode_f32(&self, values: &[f32]) -> Result<Vec<u8>> {
        self.check_values(values)?;
        let mut bytes = vec![0; self.size];
        for p in 0..self.pixels {
            for c in 0..self.channels {
                let at = 4 * (p * self.row + c);
                bytes[at..at + 4].copy_from_slice(&values[self.logical_index(p, c)].to_le_bytes());
            }
        }
        Ok(bytes)
    }

    fn check_values(&self, values: &[f32]) -> Result<()> {
        if values.len() != self.elements() {
            return Err(Error::Input(format!(
                "got {} FP32 inputs for {:?}, expected {} for shape {:?}",
                values.len(),
                self.name,
                self.elements(),
                self.shape
            )));
        }
        if let Some(i) = values.iter().position(|v| !v.is_finite()) {
            return Err(Error::Input(format!("input {:?} value {i} is not finite", self.name)));
        }
        Ok(())
    }

    /// Place logical INT8 codes in the blocks of 64 channels the device reads.
    pub(crate) fn block(&self, codes: &[u8]) -> Vec<u8> {
        let mut bytes = vec![0; self.size];
        for c in 0..self.channels {
            for p in 0..self.pixels {
                bytes[(c / LANES * self.pixels + p) * LANES + c % LANES] = codes[self.logical_index(p, c)];
            }
        }
        bytes
    }
}

pub(crate) struct Metadata<'a> {
    pub(crate) graph: String,
    pub(crate) inputs: Vec<Io>,
    pub(crate) outputs: Vec<Io>,
    pub(crate) input_bytes: usize,
    pub(crate) output_bytes: usize,
    pub(crate) commands: usize,
    pub(crate) rmap: &'a [u8],
    pub(crate) weight: &'a [u8],
}

fn format_error(reason: impl Into<String>) -> Error {
    Error::Format(reason.into())
}

fn io(t: Tensor, region: &str, region_bytes: usize) -> Result<Io> {
    let bad = |reason| format_error(format!("{region} tensor {:?}: {reason}", t.name));
    if t.name.is_empty() {
        return Err(bad("empty tensor name"));
    }
    let mut quantizer = None;
    let kind = if region == "INPUT" && t.layout == "FORMATTED" {
        let scale = t.scale.zip(t.bias).filter(|(scale, bias)| scale.is_finite() && *scale > 0.0 && bias.is_finite());
        if t.dtype != "FLOAT32" || t.dtype_encoded != "INT8" || scale.is_none() {
            return Err(bad("expected FLOAT32 values with a scale and bias for FORMATTED INT8"));
        }
        quantizer = scale.filter(|&scale| scale != FORMATTED_SCALE_BIAS);
        Kind::I8
    } else if region == "INPUT" && matches!(t.layout.as_str(), "PRE_FORMATTER" | "PRE_IM2COL") {
        if t.dtype != "UINT8" || t.dtype_encoded != "UINT8" || t.scale.is_some() || t.bias.is_some() {
            return Err(bad("expected UINT8 image bytes with null scale and bias"));
        }
        Kind::U8
    } else {
        if t.dtype != "FLOAT32" || t.dtype_encoded != "FLOAT32" || t.layout != "ALIGNED" || t.scale.is_some() || t.bias.is_some() {
            return Err(bad("expected ALIGNED FLOAT32 with null scale and bias"));
        }
        Kind::F32
    };
    if t.memory.name != region || t.memory.kind != "DRAM" || !t.memory.offset.is_multiple_of(64) {
        return Err(bad("unsupported I/O memory descriptor"));
    }
    let transpose = if region == "INPUT" { "CHANNEL_FIRST_TO_LAST" } else { "CHANNEL_LAST_TO_FIRST" };
    let first_to_last = region == "INPUT" && t.transpose.as_deref() == Some("CHANNEL_FIRST_TO_LAST");
    let values = kind == Kind::F32 || quantizer.is_some();
    let (channels, pixels, transposed) = match (kind, t.shape.as_slice(), t.shape_encoded.as_slice(), t.transpose.as_deref()) {
        (Kind::I8, ..) if quantizer.is_some() && t.align_unit != LANES => {
            return Err(bad("expected 64-aligned blocks of a FORMATTED tensor"));
        }
        // a row of values becomes a column
        (Kind::F32, [1, n], [en, 1], _) if first_to_last && n == en => (1, *n, true),
        // rows of an axis that comes before the batch
        (_, [n, 1, c], [1, en, ec], _) if values && first_to_last && (n, c) == (en, ec) => (*c, *n, false),
        (Kind::I8, [1, c, planes @ 1..=2, rows], [1, ep, er, ec], Some("CHANNEL_FIRST_TO_LAST"))
            if !values && (c, planes, rows) == (ec, ep, er) =>
        {
            if t.align_unit != LANES || t.memory.offset != 0 || t.memory.size != region_bytes {
                return Err(bad("expected a 64-aligned FORMATTED tensor occupying the INPUT region"));
            }
            (*c, planes.checked_mul(*rows).ok_or_else(|| bad("shape overflows"))?, true)
        }
        (Kind::U8, [1, h, w, 3], [1, ..], None) if t.shape == t.shape_encoded => {
            if t.align_unit != LANES || t.memory.offset != 0 || t.memory.size != region_bytes {
                return Err(bad("expected an RGB image occupying the INPUT region"));
            }
            (3, h.checked_mul(*w).ok_or_else(|| bad("shape overflows"))?, false)
        }
        (_, [1, axes @ .., channels], _, None) if values && axes.len() <= 2 && t.shape == t.shape_encoded => {
            let pixels = axes.iter().try_fold(1_usize, |size, &axis| size.checked_mul(axis)).ok_or_else(|| bad("shape overflows"))?;
            (*channels, pixels, false)
        }
        (_, [1, c, h, w], [1, eh, ew, ec], Some(tr)) if values && (c, h, w) == (ec, eh, ew) && tr == transpose => {
            (*c, h.checked_mul(*w).ok_or_else(|| bad("shape overflows"))?, true)
        }
        _ => return Err(bad("unsupported shape, encoded shape or transpose")),
    };
    if channels == 0 || pixels == 0 || !matches!(t.align_unit, 16 | 64) {
        return Err(bad("empty tensor or unsupported alignment"));
    }
    let alignment = || bad("alignment overflows");
    let (row, encoded) = if kind == Kind::U8 {
        let active = t.shape[2].checked_mul(3).ok_or_else(alignment)?;
        let pitch = if t.layout == "PRE_IM2COL" { active.checked_next_multiple_of(LANES).ok_or_else(alignment)? } else { active };
        (pitch, pitch.checked_mul(t.shape[1]))
    } else {
        let row = channels.checked_next_multiple_of(t.align_unit).ok_or_else(alignment)?;
        let item_bytes = if kind == Kind::F32 { 4 } else { 1 };
        (row, row.checked_mul(pixels).and_then(|v| v.checked_mul(item_bytes)))
    };
    if encoded != Some(t.memory.size) || t.memory.offset.checked_add(t.memory.size).is_none_or(|end| end > region_bytes) {
        return Err(bad("size disagrees with the aligned shape or lies outside the memory region"));
    }
    Ok(Io {
        name: t.name,
        shape: t.shape,
        channels,
        pixels,
        row,
        size: t.memory.size,
        offset: t.memory.offset,
        transposed,
        kind,
        quantizer,
    })
}

fn tensors_in(tensors: Vec<Tensor>, region: &str, size: usize) -> Result<Vec<Io>> {
    if tensors.is_empty() {
        return Err(format_error(format!("expected at least one {region} tensor")));
    }
    let tensors = tensors.into_iter().map(|t| io(t, region, size)).collect::<Result<Vec<_>>>()?;
    let mut names = BTreeSet::new();
    let mut ranges = Vec::new();
    for tensor in &tensors {
        if !names.insert(&tensor.name) {
            return Err(format_error(format!("duplicate {region} tensor {:?}", tensor.name)));
        }
        ranges.push((tensor.offset, tensor.offset + tensor.size));
    }
    ranges.sort_unstable();
    if ranges.windows(2).any(|pair| pair[0].1 > pair[1].0) {
        return Err(format_error(format!("{region} tensor memory ranges overlap")));
    }
    Ok(tensors)
}

fn same_names(value: &Value, tensors: &[Io]) -> bool {
    value.as_array().is_some_and(|names| {
        names.len() == tensors.len() && tensors.iter().all(|io| names.iter().any(|name| name == &io.name || name["name"] == io.name))
    })
}

/// Names of the NPU graphs of a file, in execution order.
pub(crate) fn npu_graphs(d: &Dxnn) -> Result<Vec<String>> {
    let gi = d.section_json(&["graph_info"]).ok_or_else(|| format_error("missing or invalid graph_info"))?;
    let graphs = gi["graphs"].as_array().ok_or_else(|| format_error("graph_info lists no graphs"))?;
    let npu = |name: &Value| graphs.iter().any(|g| &g["name"] == name && g["device"] == "NPU");
    let order = gi["toposort_order"].as_array().ok_or_else(|| format_error("graph_info has no execution order"))?;
    Ok(order.iter().filter(|name| npu(name)).filter_map(|name| name.as_str().map(Into::into)).collect())
}

impl<'a> Metadata<'a> {
    pub(crate) fn limits(&self) -> Limits {
        let input = &self.inputs[0];
        Limits {
            input: self.input_bytes,
            inputs: self.inputs.iter().map(|io| InputRange { at: io.offset, len: io.size, kind: io.kind }).collect(),
            padded_rgb_width: (input.kind == Kind::U8 && input.size != input.elements()).then(|| input.shape[2]),
            output: self.output_bytes,
            weights: self.weight.len(),
        }
    }

    /// The only graph of a file, or the NPU graph `name` of a file with several graphs.
    pub(crate) fn read(d: &'a Dxnn, name: Option<&str>) -> Result<Self> {
        let h = &d.header;
        let hw = &h["hw_config"];
        if d.flags != 0
            || h["schema_version"] != 1
            || h["version"] != 9
            || hw["chip_version"] != "M1A"
            || hw["mac"] != 4
            || hw["is_unsigned"] != false
        {
            return Err(format_error("expected a DXNN v9, M1A 4K, signed INT8 graph"));
        }
        let compiled = h["data"]["compiled_data"].as_object().ok_or_else(|| format_error("missing compiled_data"))?;
        let targets = compiled.get(TARGET).and_then(Value::as_object).filter(|_| compiled.len() == 1);
        let gi = d.section_json(&["graph_info"]).ok_or_else(|| format_error("missing or invalid graph_info"))?;
        let (graph, npu) = if let Some(name) = name {
            let graph = targets.and_then(|v| v.keys().find(|graph| *graph == name));
            let npu = gi["graphs"].as_array().and_then(|g| g.iter().find(|g| g["name"] == name && g["device"] == "NPU"));
            graph.zip(npu).ok_or_else(|| format_error(format!("no NPU graph {name:?} for M1A_4K in this file")))?
        } else {
            let (graph, _) = targets
                .filter(|v| v.len() == 1)
                .and_then(|v| v.iter().next())
                .ok_or_else(|| format_error("expected one compiled M1A_4K graph"))?;
            let npu = gi["graphs"].as_array().filter(|g| g.len() == 1).and_then(|g| g.first());
            let npu = npu
                .filter(|g| gi["offloading"] != true && g["name"] == graph.as_str() && g["device"] == "NPU")
                .filter(|_| gi["toposort_order"] == serde_json::json!([graph]))
                .ok_or_else(|| format_error("expected a single NPU graph in graph_info"))?;
            (graph, npu)
        };
        let section =
            |name| d.section(&["compiled_data", TARGET, graph, name]).ok_or_else(|| format_error(format!("missing {name} section")));
        let info: Info = serde_json::from_slice(section("rmap_info")?).map_err(|e| format_error(format!("rmap_info: {e}")))?;
        let rmap = section("rmap")?;
        let weight = section("weight")?;
        let region = |name| {
            let mut rs = info.memory.iter().filter(|r| r.name == name);
            rs.next()
                .filter(|r| rs.next().is_none() && r.offset == 0 && r.kind == "DRAM")
                .map(|r| r.size)
                .ok_or_else(|| format_error(format!("invalid or missing {name} memory region")))
        };
        let input_bytes = region("INPUT")?;
        let output_bytes = region("OUTPUT")?;
        if info.memory.len() != 5 || region("TEMP")? != 0 || region("RMAP")? != rmap.len() || region("WEIGHT")? != weight.len() {
            return Err(format_error("unsupported memory regions or section sizes"));
        }
        let inputs = tensors_in(info.inputs, "INPUT", input_bytes)?;
        let outputs = tensors_in(info.outputs, "OUTPUT", output_bytes)?;
        // the tensors of a file with one graph are those of the graph
        let names = if name.is_some() { npu } else { &gi };
        if !same_names(&names["inputs"], &inputs) || !same_names(&names["outputs"], &outputs) {
            return Err(format_error("graph_info and rmap_info tensor names differ"));
        }
        Ok(Self { graph: graph.clone(), inputs, outputs, input_bytes, output_bytes, commands: info.counts.cmd, rmap, weight })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn untransposed_fp32_aligns_the_last_axis() {
        for shape in [vec![1, 6, 3], vec![1, 2, 3, 3]] {
            let size = 6 * 64;
            let t = Tensor {
                name: "x".into(),
                dtype: "FLOAT32".into(),
                dtype_encoded: "FLOAT32".into(),
                layout: "ALIGNED".into(),
                shape_encoded: shape.clone(),
                shape,
                align_unit: 16,
                transpose: None,
                scale: None,
                bias: None,
                memory: Region { name: "INPUT".into(), size, offset: 0, kind: "DRAM".into() },
            };
            let io = io(t, "INPUT", size).unwrap();
            let values: Vec<_> = (1..=18).map(|i| i as f32).collect();
            let bytes = io.encode_f32(&values).unwrap();
            for (row, values) in bytes.as_chunks::<64>().0.iter().zip(values.as_chunks::<3>().0) {
                assert_eq!(row[..12], values.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
                assert_eq!(row[12..], [0; 52]);
            }
        }
    }

    #[test]
    fn aligned_fp32_rows_require_matching_shape_and_storage() {
        let tensor = || Tensor {
            name: "history".into(),
            dtype: "FLOAT32".into(),
            dtype_encoded: "FLOAT32".into(),
            layout: "ALIGNED".into(),
            shape_encoded: vec![1, 3, 8],
            shape: vec![1, 3, 8],
            align_unit: 64,
            transpose: None,
            scale: None,
            bias: None,
            memory: Region { name: "INPUT".into(), size: 768, offset: 0, kind: "DRAM".into() },
        };
        type Edit = fn(&mut Tensor);
        let cases: [(Edit, &str); 3] = [
            (|t| t.shape_encoded.swap(1, 2), "unsupported shape"),
            (|t| t.memory.size = 256, "size disagrees"),
            (|t| t.memory.offset = 64, "lies outside the memory region"),
        ];
        for (edit, reason) in cases {
            let mut t = tensor();
            edit(&mut t);
            assert!(matches!(io(t, "INPUT", 768), Err(Error::Format(message)) if message.contains(reason)));
        }
        let layout = io(tensor(), "INPUT", 768).unwrap();
        assert_eq!((layout.channels, layout.row, layout.pixels), (8, 64, 3));
    }

    #[test]
    fn named_outputs_require_distinct_names_and_disjoint_slices() {
        let tensor = |name: &str, offset| Tensor {
            name: name.into(),
            dtype: "FLOAT32".into(),
            dtype_encoded: "FLOAT32".into(),
            layout: "ALIGNED".into(),
            shape: vec![1, 3],
            shape_encoded: vec![1, 3],
            align_unit: 16,
            transpose: None,
            scale: None,
            bias: None,
            memory: Region { name: "OUTPUT".into(), size: 64, offset, kind: "DRAM".into() },
        };
        let outputs = tensors_in(vec![tensor("left", 128), tensor("right", 0)], "OUTPUT", 192).unwrap();
        assert!(same_names(&serde_json::json!(["right", "left"]), &outputs));
        assert!(!same_names(&serde_json::json!(["left", "left"]), &outputs));
        for (name, offset, reason) in [
            ("left", 64, "duplicate OUTPUT tensor"),
            ("right", 128, "OUTPUT tensor memory ranges overlap"),
            ("right", 192, "outside the memory region"),
            ("right", 1, "unsupported I/O memory descriptor"),
        ] {
            let err = tensors_in(vec![tensor("left", 128), tensor(name, offset)], "OUTPUT", 192).unwrap_err();
            assert!(err.to_string().contains(reason), "{err}");
        }
        assert!(tensors_in(vec![], "OUTPUT", 192).is_err());
    }

    #[test]
    fn rgb_metadata_checks_the_physical_row_pitch() {
        for (layout, size, pitch) in [("PRE_FORMATTER", 144, 72), ("PRE_IM2COL", 256, 128)] {
            let tensor = |size| Tensor {
                name: "rgb".into(),
                dtype: "UINT8".into(),
                dtype_encoded: "UINT8".into(),
                layout: layout.into(),
                shape: vec![1, 2, 24, 3],
                shape_encoded: vec![1, 2, 24, 3],
                align_unit: 64,
                transpose: None,
                scale: None,
                bias: None,
                memory: Region { name: "INPUT".into(), size, offset: 0, kind: "DRAM".into() },
            };
            let image = io(tensor(size), "INPUT", size).unwrap();
            assert_eq!((image.row, image.elements()), (pitch, 144));
            assert!(io(tensor(size + 64), "INPUT", size + 64).is_err());
        }
    }

    #[test]
    fn logical_codes_move_into_blocks_of_64_channels() {
        let (channels, pixels) = (128, 3);
        let io = Io {
            name: "x".into(),
            shape: vec![1, channels, 1, pixels],
            channels,
            pixels,
            row: channels,
            size: channels * pixels,
            offset: 0,
            transposed: true,
            kind: Kind::I8,
            quantizer: None,
        };
        // Each code names its row and channel. The file holds one channel after another.
        let code = |row: usize, channel: usize| (row * 80 + channel % 80) as u8;
        let file: Vec<u8> = (0..channels).flat_map(|c| (0..pixels).map(move |p| code(p, c))).collect();
        let device: Vec<u8> =
            (0..channels / 64).flat_map(|b| (0..pixels).flat_map(move |p| (0..64).map(move |lane| code(p, 64 * b + lane)))).collect();
        assert_ne!(file, device);
        assert_eq!(io.block(&file), device);
    }
}
