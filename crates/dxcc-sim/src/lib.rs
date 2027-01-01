// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

//! Execute an M1A_4K command stream on the host.
//! The graph is decoded once. Each run starts with fresh DRAM and SRAM state.

#![forbid(unsafe_code)]

mod decode;
mod execute;
mod fp24;
mod metadata;
mod sram;

pub mod golden;
pub mod latency;

use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

use dxcc_command::COMMAND_BYTES;
use dxcc_container::Dxnn;
use dxcc_target::m1a::LANES;

use decode::{InputRange, Kind, Limits, Step};
use metadata::{Io, Metadata};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Container(#[from] dxcc_container::Error),
    #[error("{0}")]
    Format(String),
    #[error("command {command}, word {word}: {reason}")]
    Command { command: usize, word: usize, reason: String },
    #[error("{0}")]
    Input(String),
}

pub type Result<T> = std::result::Result<T, Error>;

/// A checked DXNN graph with named inputs and outputs.
pub struct Graph {
    name: String,
    inputs: Vec<Io>,
    outputs: Vec<Io>,
    weights: Vec<u8>,
    program: Program,
}

/// Encoding of the device's INPUT region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputKind {
    F32,
    I8,
    /// RGB bytes. For padded rows, supply the width in pixels before 64-byte alignment.
    U8 {
        padded_rgb_width: Option<usize>,
    },
}

/// A checked command stream with fixed INPUT, OUTPUT and WEIGHT extents.
#[derive(Debug)]
pub struct Program {
    limits: Limits,
    steps: Vec<Step>,
}

/// The whole device OUTPUT region. Bit `i % 64` of `unknown[i / 64]` marks byte `i`.
/// Unknown bytes contain `0xff`, which gives NaN for an unknown FP32 word.
#[derive(Debug)]
pub struct ProgramOutput {
    pub bytes: Vec<u8>,
    pub unknown: Vec<u64>,
}

/// Byte order of an INT8 input frame. It has no effect on FP32 inputs and UINT8 images, nor on an input
/// with its own scale and bias: that one takes FP32 values in shape order, which the host quantizes.
///
/// When the channel count is a multiple of 64, as `dx_open_rt` requires, both orders have the same
/// size and a file does not show which one it uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InputOrder {
    /// Order of the graph's input shape `[1, K, planes, rows]`, as `dx_open_rt --inputs` reads files.
    #[default]
    Logical,
    /// The INPUT region itself: `[ceil(K / 64)][planes][rows][64]`.
    Blocked,
}

/// The command forms and packed weight widths present in a decoded graph.
#[derive(Debug, PartialEq, Eq)]
pub struct Coverage {
    pub commands: usize,
    pub kinds: BTreeMap<&'static str, usize>,
    pub weight_fetches: BTreeMap<u8, usize>,
    pub fields: BTreeMap<&'static str, BTreeSet<usize>>,
}

/// Names of the NPU graphs in a DXNN file, in execution order.
pub fn npu_graphs(file: &Dxnn) -> Result<Vec<String>> {
    metadata::npu_graphs(file)
}

impl Program {
    /// Decode command records from device memory. Sizes and input kind describe the encoded regions.
    pub fn decode(commands: &[u8], input: InputKind, input_bytes: usize, output_bytes: usize, weight_bytes: usize) -> Result<Self> {
        let (input_kind, padded_rgb_width) = match input {
            InputKind::F32 => (Kind::F32, None),
            InputKind::I8 => (Kind::I8, None),
            InputKind::U8 { padded_rgb_width } => (Kind::U8, padded_rgb_width),
        };
        if let Some(width) = padded_rgb_width {
            let row = width.checked_mul(3).and_then(|n| n.checked_next_multiple_of(LANES).filter(|&pitch| pitch > n));
            if row.is_none_or(|pitch| !input_bytes.is_multiple_of(pitch)) {
                return Err(Error::Input("padded RGB row pitch disagrees with INPUT size".into()));
            }
        }
        Self::decode_stream(
            commands,
            Limits {
                input: input_bytes,
                inputs: vec![InputRange { at: 0, len: input_bytes, kind: input_kind }],
                padded_rgb_width,
                output: output_bytes,
                weights: weight_bytes,
            },
            None,
        )
    }

    fn decode_stream(bytes: &[u8], limits: Limits, count: Option<usize>) -> Result<Self> {
        let commands = dxcc_command::decode(bytes).map_err(|e| Error::Command {
            command: bytes.len() / COMMAND_BYTES,
            word: bytes.len() % COMMAND_BYTES / 4,
            reason: e.to_string(),
        })?;
        if commands.is_empty() {
            return Err(Error::Format("the command stream is empty".into()));
        }
        if count.is_some_and(|n| n != commands.len()) {
            return Err(Error::Format("rmap length disagrees with the declared command count".into()));
        }
        let mut groups = dxcc_target::m1a_check::PartialGroups::default();
        for (command, cmd) in commands.iter().enumerate() {
            if let Some(reason) = groups.check(cmd) {
                return Err(Error::Command { command, word: 120, reason });
            }
        }
        let mut steps =
            commands.iter().enumerate().map(|(i, cmd)| decode::decode(i, cmd, commands.get(i + 1), &limits)).collect::<Result<Vec<_>>>()?;
        decode::check_softmax(&steps, &commands)?;
        decode::check_transpose_stores(&steps, &commands)?;
        decode::check_shifted_mac_tiles(&steps, &commands)?;
        decode::check_loose_tiles(&steps)?;
        for i in 1..steps.len() {
            let (previous, next) = steps.split_at_mut(i);
            if commands[i - 1].high(2) == commands[i].high(2) {
                previous[i - 1].bind_split_prefetch(&next[0])?;
            }
        }
        for (i, cmd) in commands.iter().enumerate() {
            use dxcc_target::m1a_check::{SramCopyHazard, sram_copy_hazard};
            match sram_copy_hazard(cmd, &commands[i + 1..]) {
                // The DMA sees the previous unit. Its destination is
                // disjoint from both sum banks, so run the copy first.
                Some(SramCopyHazard::StaleSum) => steps.swap(i, i + 1),
                Some(hazard) => return Err(Error::Command { command: i + 1, word: 134, reason: hazard.reason().into() }),
                None => {}
            }
        }
        Ok(Self { limits, steps })
    }
}

impl Graph {
    /// Load one DXNN v9 file.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_dxnn(&Dxnn::read(path)?)
    }

    /// Decode one DXNN v9 file in memory.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::from_dxnn(&Dxnn::from_bytes(bytes)?)
    }

    /// Decode the executable command stream of a DXNN v9 container.
    pub fn from_dxnn(file: &Dxnn) -> Result<Self> {
        Self::decode(Metadata::read(file, None)?)
    }

    /// Decode one NPU graph of a file that can hold several of them, with parts for the CPU between them.
    pub fn from_dxnn_named(file: &Dxnn, name: &str) -> Result<Self> {
        Self::decode(Metadata::read(file, Some(name))?)
    }

    fn decode(m: Metadata) -> Result<Self> {
        let program = Program::decode_stream(m.rmap, m.limits(), Some(m.commands))?;
        Ok(Self { name: m.graph, inputs: m.inputs, outputs: m.outputs, weights: m.weight.to_vec(), program })
    }

    /// Rebind the WEIGHT region to `bytes`, as a request with a different WEIGHT base does on the
    /// device. The extent must equal the graph's own WEIGHT section.
    pub fn bind_weights(&mut self, bytes: &[u8]) -> Result<()> {
        if bytes.len() != self.weights.len() {
            return Err(Error::Input(format!("rebound WEIGHT region has {} bytes, the graph reads {}", bytes.len(), self.weights.len())));
        }
        self.weights.copy_from_slice(bytes);
        Ok(())
    }

    /// Bytes in the graph's WEIGHT region.
    pub fn weight_bytes(&self) -> usize {
        self.weights.len()
    }

    /// The graph name stored in the DXNN file.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Shape of the first input in the graph's metadata.
    pub fn input_shape(&self) -> &[usize] {
        &self.inputs[0].shape
    }

    /// Shape of the first output in rmap metadata order.
    pub fn output_shape(&self) -> &[usize] {
        &self.outputs[0].shape
    }

    /// Name of the first input in the graph's metadata.
    pub fn input_name(&self) -> &str {
        &self.inputs[0].name
    }

    /// Input names and logical shapes in metadata order.
    pub fn inputs(&self) -> impl ExactSizeIterator<Item = (&str, &[usize])> {
        self.inputs.iter().map(|io| (io.name.as_str(), io.shape.as_slice()))
    }

    /// Name of the first output in rmap metadata order.
    pub fn output_name(&self) -> &str {
        &self.outputs[0].name
    }

    /// Output names and logical shapes in rmap metadata order.
    pub fn outputs(&self) -> impl ExactSizeIterator<Item = (&str, &[usize])> {
        self.outputs.iter().map(|io| (io.name.as_str(), io.shape.as_slice()))
    }

    pub fn coverage(&self) -> Coverage {
        let mut coverage = Coverage {
            commands: self.program.steps.len(),
            kinds: BTreeMap::new(),
            weight_fetches: BTreeMap::new(),
            fields: BTreeMap::new(),
        };
        for step in &self.program.steps {
            *coverage.kinds.entry(step.kind).or_default() += 1;
            coverage.fields.entry(step.kind).or_default().extend(&step.fields);
            for f in step.fetches.iter().filter(|f| !f.float) {
                *coverage.weight_fetches.entry(f.bits).or_default() += 1;
            }
        }
        coverage
    }

    fn single_input(&self) -> Result<&Io> {
        match self.inputs.as_slice() {
            [io] => Ok(io),
            _ => Err(self.input_name_error("this graph takes multiple inputs (Graph::run_named_bytes)")),
        }
    }

    fn input_name_error(&self, reason: impl std::fmt::Display) -> Error {
        let names: Vec<_> = self.inputs().map(|(name, _)| name).collect();
        Error::Input(format!("{reason} (expected input names {names:?})"))
    }

    fn require_single_output(&self) -> Result<()> {
        if self.outputs.len() != 1 {
            let names: Vec<_> = self.outputs().map(|(name, _)| name).collect();
            return Err(Error::Input(format!("this graph returns outputs {names:?} (Graph::run_named_outputs_bytes_in)")));
        }
        Ok(())
    }

    /// Run one FP32 frame in logical shape order for a single-input graph.
    pub fn run(&self, input: &[f32]) -> Result<Vec<f32>> {
        let io = self.single_input()?;
        self.require_single_output()?;
        if io.takes_codes() {
            return Err(Error::Input("FORMATTED INT8 input takes INT8 codes (Graph::run_bytes)".into()));
        }
        if io.kind == Kind::U8 {
            return Err(Error::Input("a UINT8 image input takes bytes (Graph::run_bytes)".into()));
        }
        let encoded = if io.quantizer.is_some() { io.quantize(input)? } else { io.encode_f32(input)? };
        Ok(self.execute([encoded])?.remove(0))
    }

    /// True if the graph takes INT8 codes, whose byte order [`InputOrder`] describes.
    pub fn takes_int8(&self) -> bool {
        self.inputs.iter().any(Io::takes_codes)
    }

    /// Run concatenated frames in logical shape order, unpadded little-endian FP32, INT8 codes or
    /// UINT8 `[H][W][3]` images according to the graph, and return logical little-endian FP32 output frames.
    pub fn run_bytes(&self, input: &[u8], frames: usize) -> Result<Vec<u8>> {
        self.run_bytes_in(input, frames, InputOrder::Logical)
    }

    /// As [`Self::run_bytes`], with INT8 frames in the given byte order.
    pub fn run_bytes_in(&self, input: &[u8], frames: usize, order: InputOrder) -> Result<Vec<u8>> {
        self.single_input()?;
        self.require_single_output()?;
        Ok(self.run_ordered_bytes(&[input], frames, order)?.remove(0))
    }

    /// Run frames supplied by input name. Each buffer holds the same number of logical frames.
    pub fn run_named_bytes(&self, inputs: &[(&str, &[u8])], frames: usize) -> Result<Vec<u8>> {
        self.run_named_bytes_in(inputs, frames, InputOrder::Logical)
    }

    /// As [`Self::run_named_bytes`], with INT8 frames in the given byte order.
    pub fn run_named_bytes_in(&self, inputs: &[(&str, &[u8])], frames: usize, order: InputOrder) -> Result<Vec<u8>> {
        self.require_single_output()?;
        Ok(self.run_ordered_bytes(&self.order_inputs(inputs)?, frames, order)?.remove(0))
    }

    /// Run frames by input name and return each output buffer by name.
    pub fn run_named_outputs_bytes_in(&self, inputs: &[(&str, &[u8])], frames: usize, order: InputOrder) -> Result<Vec<(&str, Vec<u8>)>> {
        let buffers = self.run_ordered_bytes(&self.order_inputs(inputs)?, frames, order)?;
        Ok(self.outputs().map(|(name, _)| name).zip(buffers).collect())
    }

    fn order_inputs<'a>(&self, inputs: &[(&str, &'a [u8])]) -> Result<Vec<&'a [u8]>> {
        let mut supplied = BTreeMap::new();
        for &(name, bytes) in inputs {
            if supplied.insert(name, bytes).is_some() {
                return Err(self.input_name_error(format_args!("input {name:?} supplied twice")));
            }
        }
        let ordered = self
            .inputs
            .iter()
            .map(|io| supplied.remove(io.name.as_str()).ok_or_else(|| self.input_name_error(format_args!("missing input {:?}", io.name))))
            .collect::<Result<Vec<_>>>()?;
        if let Some((name, _)) = supplied.first_key_value() {
            return Err(self.input_name_error(format_args!("unknown input {name:?}")));
        }
        Ok(ordered)
    }

    fn run_ordered_bytes(&self, inputs: &[&[u8]], frames: usize, order: InputOrder) -> Result<Vec<Vec<u8>>> {
        let sizes = self
            .inputs
            .iter()
            .zip(inputs)
            .map(|(io, bytes)| {
                let int8 = io.takes_codes();
                let size = match order {
                    InputOrder::Blocked if int8 => io.size,
                    _ => io.elements() * if io.kind == Kind::F32 || io.quantizer.is_some() { 4 } else { 1 },
                };
                if frames == 0 || size.checked_mul(frames) != Some(bytes.len()) {
                    let layout = match (io.kind, order) {
                        _ if !int8 => "",
                        (Kind::I8, InputOrder::Logical) => " in logical INT8 byte order [1, K, planes, rows]",
                        (Kind::I8, InputOrder::Blocked) => " in blocked INT8 byte order [ceil(K/64)][planes][rows][64]",
                        _ => "",
                    };
                    return Err(Error::Input(format!(
                        "input {:?} has {} bytes, expected {frames} positive frame(s) of {size} bytes each{layout}",
                        io.name,
                        bytes.len()
                    )));
                }
                if int8 && order == InputOrder::Logical && !io.channels.is_multiple_of(LANES) {
                    return Err(Error::Input(format!(
                        "logical INT8 input has no codes for the padding after channel {}, use blocked order",
                        io.channels
                    )));
                }
                Ok(size)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut outputs = vec![Vec::new(); self.outputs.len()];
        for index in 0..frames {
            let encoded = self
                .inputs
                .iter()
                .zip(inputs.iter().zip(&sizes))
                .map(|(io, (bytes, &size))| {
                    let frame = &bytes[index * size..(index + 1) * size];
                    let values = || frame.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect::<Vec<_>>();
                    match (io.kind, order) {
                        _ if io.quantizer.is_some() => Ok(Cow::Owned(io.quantize(&values())?)),
                        (Kind::I8, InputOrder::Logical) => Ok(Cow::Owned(io.block(frame))),
                        (Kind::U8, _) if io.size != size => {
                            let mut image = vec![0; io.size];
                            for (to, from) in image.chunks_exact_mut(io.row).zip(frame.chunks_exact(io.shape[2] * 3)) {
                                to[..from.len()].copy_from_slice(from);
                            }
                            Ok(Cow::Owned(image))
                        }
                        (Kind::I8 | Kind::U8, _) => Ok(Cow::Borrowed(frame)),
                        _ => Ok(Cow::Owned(io.encode_f32(&values())?)),
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            for (output, values) in outputs.iter_mut().zip(self.execute(encoded)?) {
                output.extend(values.into_iter().flat_map(f32::to_le_bytes));
            }
        }
        Ok(outputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn named_outputs_keep_their_offsets_and_frame_order() {
        use decode::{Compute, Region, Transfer};

        let io = |name: &str, channels, size, offset| Io {
            name: name.into(),
            shape: vec![1, channels],
            channels,
            pixels: 1,
            row: size / 4,
            size,
            offset,
            transposed: false,
            kind: Kind::F32,
            quantizer: None,
        };
        let transfer = |word, region, dram, sram, bytes| Transfer {
            word,
            region,
            dram,
            sram,
            bytes,
            stride: bytes,
            sram_stride: bytes,
            count: 1,
            kind: Some(Kind::F32),
            padding: 0,
        };
        let step = |index, loads, stores| Step {
            index,
            kind: "copy",
            loads,
            stores,
            fields: vec![],
            fetches: vec![],
            prefixes: vec![],
            compute: Compute::None,
        };
        let mut graph = Graph {
            name: "split".into(),
            inputs: vec![io("in", 32, 128, 0)],
            outputs: vec![io("last", 2, 64, 128), io("first", 3, 64, 0)],
            weights: vec![],
            program: Program {
                limits: Limits {
                    input: 128,
                    inputs: vec![InputRange { at: 0, len: 128, kind: Kind::F32 }],
                    padded_rgb_width: None,
                    output: 192,
                    weights: 0,
                },
                steps: vec![
                    step(0, vec![transfer(134, Region::Input, 0, 0, 128)], vec![]),
                    step(1, vec![], vec![transfer(139, Region::Output, 128, 64, 64), transfer(224, Region::Output, 0, 0, 64)]),
                ],
            },
        };
        let frame = |values: &[f32]| values.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let input = frame(&(0..64).map(|v| v as f32).collect::<Vec<_>>());
        let actual = graph.run_named_outputs_bytes_in(&[("in", &input)], 2, InputOrder::Logical).unwrap();
        assert_eq!(actual, [("last", frame(&[16., 17., 48., 49.])), ("first", frame(&[0., 1., 2., 32., 33., 34.]))]);
        assert_eq!(graph.work().output_bytes, 128);
        assert!(graph.run_bytes(&input, 2).unwrap_err().to_string().contains("[\"last\", \"first\"]"));
        graph.program.steps[1].stores.pop();
        let error = graph.run_named_outputs_bytes_in(&[("in", &input)], 2, InputOrder::Logical).unwrap_err();
        assert!(error.to_string().contains("output \"first\" is not fully written"), "{error}");
    }

    #[test]
    fn int8_size_errors_name_the_byte_order() {
        let tensor = |name: &str, kind, size| Io {
            name: name.into(),
            shape: vec![1, 64, 1, 1],
            channels: 64,
            pixels: 1,
            row: 64,
            size,
            offset: 0,
            transposed: true,
            kind,
            quantizer: None,
        };
        let graph = Graph {
            name: "int8".into(),
            inputs: vec![tensor("x", Kind::I8, 64)],
            outputs: vec![tensor("y", Kind::F32, 256)],
            weights: Vec::new(),
            program: Program {
                limits: Limits {
                    input: 64,
                    inputs: vec![InputRange { at: 0, len: 64, kind: Kind::I8 }],
                    padded_rgb_width: None,
                    output: 256,
                    weights: 0,
                },
                steps: Vec::new(),
            },
        };
        for (order, layout) in [(InputOrder::Logical, "logical INT8 byte order"), (InputOrder::Blocked, "blocked INT8 byte order")] {
            let error = graph.run_bytes_in(&[0], 1, order).unwrap_err().to_string();
            assert!(error.contains("64 bytes each") && error.contains(layout), "{error}");
        }
    }

    fn assemble_sim(g: dxcc_target::NpuGraph, name: &str) -> Graph {
        let meta = dxcc_emit::LayerMeta {
            input_name: "x".into(),
            output_name: "y".into(),
            input_shape: g.input.shape_encoded.clone(),
            output_shape: g.output.shape_encoded.clone(),
            op_type: "Gemm".into(),
            node_name: name.into(),
            node_inputs: vec!["x".into()],
            attrs: Default::default(),
            calib_num: 0,
            calib_method: "minmax".into(),
        };
        let dx = dxcc_emit::assemble_owned(&dxcc_target::m1a::M1a, &meta, g, &dxcc_emit::Profile::own());
        Graph::from_dxnn(&dx).unwrap()
    }

    #[test]
    fn camera_matrix_attention_excludes_padded_keys() {
        use dxcc_target::m1a_graph::device_core::camera::attention_graph;
        assert!(attention_graph(832).is_err());
        // Rotating odd rows by a quarter turn gives two equal groups of
        // logits (1.5 and 0). V has opposite signs in the two groups, so
        // the exact context is V times tanh(0.75) at every position.
        let n = 784;
        let graph = assemble_sim(attention_graph(n).unwrap(), "vision_attention");
        let mut x = vec![0.; n * (3072 + 64)];
        for r in 0..n {
            let angle = n * 3072 + r * 64 + (r % 2) * 32;
            x[angle..angle + 32].fill(1.);
            for h in 0..16 {
                let base = r * 3072 + h * 64;
                x[base] = 4.;
                x[base + 1024] = 3.;
                for d in 0..64 {
                    let v = 0.5 + (h * 64 + d) as f32 / 1024.;
                    x[base + 2048 + d] = if r % 2 == 0 { v } else { -v };
                }
            }
        }
        let y = graph.run(&x).unwrap();
        assert_eq!(y.len(), n * 1024);
        for (r, row) in y.as_chunks::<1024>().0.iter().enumerate() {
            for (i, &a) in row.iter().enumerate() {
                let expected = x[r * 3072 + 2048 + i] * 0.75f32.tanh();
                assert!((a - expected).abs() < 0.035, "row {r}, channel {i}: {a} vs {expected}");
            }
        }
    }

    #[test]
    fn camera_kv_and_attention_preserve_fp24_order() {
        use dxcc_target::m1a_graph::device_core::attention::{Shape, attention_graph, camera_kv_graph};

        // Cross both chunk boundaries and finish with a short pair of PE tiles.
        let cap = 576;
        let shape = Shape { capacity: cap, heads: 16, kv_heads: 16, width: 64, residual: 0, packed: true };
        let graph = |s| assemble_sim(attention_graph(s, 0).unwrap(), "attention");
        let packed = graph(shape);
        let contiguous = graph(Shape { packed: false, ..shape });
        // A residual selects the original 16-row implementation.
        let reference = graph(Shape { packed: false, residual: 64, ..shape });
        let transpose = assemble_sim(camera_kv_graph(cap).unwrap(), "vision_kv");
        let header = 3 * 1024;
        let offset = header + cap;
        let data = |i: usize| ((i * 157 % 1009) as f32 - 504.0) / 333.0;
        let mut input: Vec<_> = (0..offset + 2 * cap * 1024).map(data).collect();
        let mut staging = input[offset..].to_vec();
        staging.resize(input.len(), 0.0);
        let cache = transpose.run(&staging).unwrap();
        for head in 0..16 {
            for row in 0..2 * cap {
                let src = (row * 16 + head) * 64;
                let dst = (head * 2 * cap + row) * 64;
                assert_eq!(&cache[dst..dst + 64], &staging[src..src + 64]);
            }
        }
        for empty in [false, true] {
            for (i, x) in input[header..offset].iter_mut().enumerate() {
                *x = f32::from(!empty && i % 3 != 0 && i < cap - 5);
            }
            let mut reordered = input[..offset].to_vec();
            reordered.extend_from_slice(&cache);
            let mut slow = reordered.clone();
            slow.splice(header..header, [0.; 64]);
            let bits = |x: Vec<f32>| x[..1024].iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            let expected = bits(reference.run(&slow).unwrap());
            assert_eq!(bits(packed.run(&input).unwrap()), expected);
            assert_eq!(bits(contiguous.run(&reordered).unwrap()), expected);
        }
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b) {
            let (x, y) = (f64::from(x), f64::from(y));
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-30)
    }

    fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
        let (mut err, mut norm) = (0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b) {
            let d = f64::from(x) - f64::from(y);
            err += d * d;
            norm += f64::from(y) * f64::from(y);
        }
        err.sqrt() / norm.sqrt().max(1e-30)
    }

    #[test]
    fn step_a_embed_row_matches_fp32_reference() {
        use dxcc_target::m1a_graph::{embed_row_graph, encode_embed_row_2plane};
        let d = 256;
        let mut graph = assemble_sim(embed_row_graph(d).unwrap(), "embed");
        let dummy = [0.0f32; 64];

        let rows: Vec<Vec<f32>> = vec![
            (0..d).map(|i| ((i as f32 * 0.13).sin() * 0.75) + ((i % 7) as f32 - 3.0) * 0.04).collect(),
            (0..d).map(|i| if i == 17 { -4.25 } else { (i as f32 - 128.0) * 1e-3 }).collect(),
            vec![0.0f32; d],
        ];
        for (idx, row) in rows.iter().enumerate() {
            let encoded = encode_embed_row_2plane(row).unwrap();
            graph.bind_weights(&encoded).unwrap();
            let got = graph.run(&dummy).unwrap();
            assert_eq!(got.len(), d);
            if idx == 2 {
                assert!(got.iter().all(|&v| v == 0.0), "all-zero row must produce exact zeros");
            } else {
                let err = rel_l2(&got, row);
                // Two INT8 planes resolve max|row| / (127 * 256); the BF16 source rounds far coarser.
                assert!(err < 3e-4, "row {idx} rel L2 error too large: {err:.3e}");
            }
        }
    }

    #[test]
    fn step_a_stage_copy_matches_fp32_reference() {
        use dxcc_target::m1a_graph::stage_copy_graph;
        let ch = 256;
        let graph = assemble_sim(stage_copy_graph(ch).unwrap(), "stage_copy");
        let x: Vec<f32> = (0..ch).map(|i| (i as f32 - 100.0) * 0.125).collect();
        let y = graph.run(&x).unwrap();
        assert_eq!(y, x);
    }

    #[test]
    fn step_a_embed_chained_into_norm_linear_matches_fp32_reference() {
        use dxcc_target::m1a_graph::{Projection, embed_row_graph, encode_embed_row_2plane, norm_linear_graph};
        let (d, n, eps) = (128usize, 256usize, 1e-6f32);
        let row: Vec<f32> = (0..d).map(|i| ((i as f32 * 0.21).cos() * 0.8) - 0.1).collect();
        let gamma: Vec<f32> = (0..d).map(|i| 0.7 + (i % 11) as f32 * 0.05).collect();
        // Values on the 6-bit grid [-32, 31] so both W8 and W6 tests share the same matrix.
        let q: Vec<i8> = (0..n * d).map(|i| (((i * 17 + 5) % 63) as i8) - 31).collect();
        let s: Vec<f32> = (0..n).map(|r| 0.01 + (r % 9) as f32 * 0.002).collect();
        let b: Vec<f32> = (0..n).map(|r| ((r % 13) as f32 - 6.0) * 0.05).collect();

        // FP32 reference: RMSNorm(row, gamma, eps) @ W^T + b
        let ms = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / d as f64;
        let inv_rms = 1.0 / (ms + f64::from(eps)).sqrt();
        let normed: Vec<f64> = row.iter().zip(&gamma).map(|(&x, &g)| f64::from(x) * inv_rms * f64::from(g)).collect();
        let mut ref_out = vec![0.0f32; n];
        for r in 0..n {
            let mut acc = 0.0f64;
            for c in 0..d {
                acc += normed[c] * f64::from(q[r * d + c]) * f64::from(s[r]);
            }
            ref_out[r] = (acc + f64::from(b[r])) as f32;
        }

        let mut embed = assemble_sim(embed_row_graph(d).unwrap(), "embed");
        embed.bind_weights(&encode_embed_row_2plane(&row).unwrap()).unwrap();
        let h0 = embed.run(&[0.0f32; 64]).unwrap();

        // Projection scales include 1 / inv: the projection sees x * inv.
        let s_inv: Vec<f32> = s.iter().map(|&v| v / 32.0).collect();
        let proj = Projection { q: &q, s: &s_inv, b: Some(&b), inv: 32.0, off: 0.0 };
        for (one_plane, wbits, min_cos) in [(false, 8u8, 0.9999), (true, 8, 0.999), (false, 6, 0.9999)] {
            let nl = assemble_sim(norm_linear_graph(&gamma, eps, proj, one_plane, 256.0, false, wbits).unwrap(), "norm_linear");
            let got = nl.run(&h0).unwrap();
            assert_eq!(got.len(), n);
            let cos = cosine_sim(&got, &ref_out);
            assert!(cos > min_cos, "one_plane={one_plane} wbits={wbits}: cosine {cos:.6} <= {min_cos}");
        }
    }

    #[test]
    fn step_a_head_argmax_matches_fp32_reference_and_breaks_ties_low() {
        use dxcc_target::m1a_graph::{ARGMAX_IDX_LANE, ARGMAX_OUTPUT_CHANNELS, ARGMAX_VAL_LANE, head_argmax_graph};
        use dxcc_target::{LinearData, LinearSpec, Target};

        let k = 128usize;
        for (n, bits, tie_rows) in [
            (64usize, 8u8, (7usize, 59usize)),
            (256, 8, (19, 203)),
            (320, 8, (290, 315)), // odd 64-channel block count (5 blocks, like 4480 = 70*64)
            (256, 6, (41, 180)),
        ] {
            let mut q: Vec<i8> = (0..n * k).map(|i| (((i * 13 + 7) % 31) as i8) - 15).collect();
            let mut s: Vec<f32> = (0..n).map(|r| 0.005 + (r % 7) as f32 * 0.001).collect();
            let mut b: Vec<f32> = (0..n).map(|r| ((r % 11) as f32 - 5.0) * 0.02).collect();

            // Force an exact tie at two rows with strictly higher score than all other rows.
            let (lo, hi) = tie_rows;
            for r in [lo, hi] {
                for c in 0..k {
                    q[r * k + c] = 15;
                }
                s[r] = 0.05;
                b[r] = 4.0;
            }

            let spec = LinearSpec { k, n, flat_input: true };
            let data = LinearData { q: &q, scale: &s, bias: &b, inv: 16.0, off: 0.0 };

            // Compare head_argmax_graph against both the exact simulated linear logits and FP32 reference.
            let lin_sim = assemble_sim(dxcc_target::m1a::M1a.compile_linear(spec, &data).unwrap(), "head_logits");
            let argmax_sim = assemble_sim(head_argmax_graph(spec, &data, bits).unwrap(), "head_argmax");

            let x: Vec<f32> = (0..k).map(|c| 0.5 + (c % 5) as f32 * 0.1).collect();
            let sim_logits = lin_sim.run(&x).unwrap();
            let out = argmax_sim.run(&x).unwrap();
            assert_eq!(out.len(), ARGMAX_OUTPUT_CHANNELS);

            // Reference argmax on the simulated linear logits (strict lower-index tie break).
            let (mut ref_idx, mut ref_val) = (0usize, sim_logits[0]);
            for (i, &v) in sim_logits.iter().enumerate().skip(1) {
                if v > ref_val {
                    ref_val = v;
                    ref_idx = i;
                }
            }
            assert_eq!(ref_idx, lo, "test setup must make lower tied row win");
            assert_eq!(out[ARGMAX_IDX_LANE], ref_idx as f32, "n={n} bits={bits}: argmax index mismatch");
            assert_eq!(out[ARGMAX_VAL_LANE], ref_val, "n={n} bits={bits}: max logit must be FP24-exact");

            // All unused lanes must be zero.
            for (lane, &v) in out.iter().enumerate() {
                if lane != ARGMAX_VAL_LANE && lane != ARGMAX_IDX_LANE {
                    assert_eq!(v, 0.0, "n={n} bits={bits}: unexpected non-zero lane {lane}={v}");
                }
            }

            // Also test a non-tied unique winner located in the trailing odd block (for n = 320).
            if n == 320 {
                let mut x_neg = x.clone();
                for v in &mut x_neg {
                    *v = -*v;
                }
                let logits2 = lin_sim.run(&x_neg).unwrap();
                let out2 = argmax_sim.run(&x_neg).unwrap();
                let (mut r_idx, mut r_val) = (0usize, logits2[0]);
                for (i, &v) in logits2.iter().enumerate().skip(1) {
                    if v > r_val {
                        r_val = v;
                        r_idx = i;
                    }
                }
                assert_eq!(out2[ARGMAX_IDX_LANE], r_idx as f32);
                assert_eq!(out2[ARGMAX_VAL_LANE], r_val);
            }
        }
    }

    #[test]
    fn step_a_embed_row_all_target_widths_and_embed_scale() {
        use dxcc_target::m1a_graph::{embed_row_graph, encode_embed_row_2plane};
        let dummy = [0.0f32; 64];
        for (d, scale_emb) in [(1280usize, 12.0f32), (1536, 1.0), (2048, 1.0), (2560, 1.0), (3072, 1.0)] {
            let mut graph = assemble_sim(embed_row_graph(d).unwrap(), "embed");
            let row: Vec<f32> = (0..d).map(|i| (((i as f32 * 0.17).sin() * 0.4) + ((i % 13) as f32 - 6.0) * 0.02) * scale_emb).collect();
            graph.bind_weights(&encode_embed_row_2plane(&row).unwrap()).unwrap();
            let got = graph.run(&dummy).unwrap();
            assert_eq!(got.len(), d);
            let err = rel_l2(&got, &row);
            assert!(err < 3e-4, "d={d} scale_emb={scale_emb}: rel L2 error {err:.3e} >= 3e-4");
        }
    }

    fn ref_rmsnorm(x: &[f32], gamma: &[f32], eps: f32) -> Vec<f32> {
        let ms = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len() as f64;
        let inv = 1.0 / (ms + f64::from(eps)).sqrt();
        x.iter().zip(gamma).map(|(&v, &g)| (f64::from(v) * inv * f64::from(g)) as f32).collect()
    }

    #[test]
    fn step_a_vision_splice_is_bit_equal_for_all_model_widths() {
        use dxcc_target::m1a_graph::vision_splice_graph;
        // Covers Qwen3.5-0.8B (1024), Gemma 4 E2B (1536), Qwen3-VL-2B / LFM3 / Qwen3.5-2B (2048),
        // Qwen3.5-4B / Gemma 4 E4B (2560), and Nemotron-3-Nano 4B (3072).
        for d in [1024usize, 1536, 2048, 2560, 3072] {
            let graph = assemble_sim(vision_splice_graph(d).unwrap(), "vision_splice");
            // Include non-zero low 8 mantissa bits (beyond FP24) and signed zero to prove pure DMA copy.
            let x: Vec<f32> = (0..d)
                .map(|i| match i % 5 {
                    0 => f32::from_bits(0x3f80_0001u32.wrapping_add((i as u32) * 17)),
                    1 => f32::from_bits(0xbf12_3457u32.wrapping_add((i as u32) * 31)),
                    2 => -0.0f32,
                    3 => 1.234_567_9_f32 * ((i % 13) as f32 - 6.0),
                    _ => (i as f32 * 0.173).sin() + 0.000_001_3,
                })
                .collect();
            let got = graph.run(&x).unwrap();
            assert_eq!(got.len(), d);
            for (i, (&a, &b)) in got.iter().zip(&x).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "d={d} lane={i}: vision splice must be bit-equal");
            }
        }
    }

    #[test]
    fn vector_f32_products_clear_zero_sign_and_dma_preserves_bits() {
        use dxcc_target::m1a_graph::{Binary, GraphBuilder};

        let cases = [
            (-0.0f32, 1.0, 0.0, 0.0),
            (0.0, -1.0, 0.0, 0.0),
            (2.0, -0.0, 0.0, -2.0),
            (-2.0, 0.0, 0.0, 2.0),
            (-2.0, 1.5, -3.0, 2.0),
            (2.0, 1.5, 3.0, -2.0),
            (1e-20, -1e-20, 0.0, -fp24::truncate(1e-20)),
            (f32::from_bits(0x3f80_0001), 1.5, 1.5, -1.0),
        ];
        let mut g = GraphBuilder::new(256);
        let input = g.input_f32(128).unwrap();
        let a = g.alloc_f32(64).unwrap();
        let b = g.alloc_f32(64).unwrap();
        let out = g.output();
        let lhs: Vec<_> = cases.iter().cycle().take(64).map(|c| c.0).collect();
        let rhs: Vec<_> = cases.iter().cycle().take(64).map(|c| c.1).collect();
        g.copy_f32(input.slice(0, 64), a).unwrap();
        g.copy_f32(input.slice(64, 64), b).unwrap();
        g.copy_f32(a, out.slice(0, 64)).unwrap();
        g.mul_const(a, &rhs, out.slice(64, 64)).unwrap();
        g.binary(Binary::Mul, a, b, out.slice(128, 64)).unwrap();
        g.scale(a, -1.0, out.slice(192, 64)).unwrap();

        let got = assemble_sim(g.finish().unwrap(), "vector_products").run(&[lhs, rhs].concat()).unwrap();
        for (i, &(x, _, product, scaled)) in cases.iter().cycle().take(64).enumerate() {
            for (row, expected) in [x, product, product, scaled].into_iter().enumerate() {
                assert_eq!(got[row * 64 + i].to_bits(), expected.to_bits(), "row {row}, lane {i}");
            }
        }
    }

    #[test]
    fn step_a_embed_row_all_model_widths_and_gemma4_scales() {
        use dxcc_target::m1a_graph::{embed_row_graph, encode_embed_row_2plane};
        let dummy = [0.0f32; 64];
        for (d, scale) in [(256usize, 16.0f32), (1024, 1.0), (1536, 1536.0f32.sqrt()), (2048, 1.0), (2560, 2560.0f32.sqrt()), (3072, 1.0)] {
            let mut graph = assemble_sim(embed_row_graph(d).unwrap(), "embed");
            let row: Vec<f32> = (0..d).map(|i| (((i as f32 * 0.07).sin() * 0.25) - 0.03) * scale).collect();
            graph.bind_weights(&encode_embed_row_2plane(&row).unwrap()).unwrap();
            let got = graph.run(&dummy).unwrap();
            let err = rel_l2(&got, &row);
            assert!(err < 3e-4, "d={d} scale={scale}: rel L2 error {err:.3e}");
        }
    }

    #[test]
    fn step_a_stage_scale_rebind_all_query_widths() {
        use dxcc_target::m1a_graph::stage_scale_graph;
        for ch in [1280usize, 1536, 2048, 3072, 4096] {
            let mut graph = assemble_sim(stage_scale_graph(&vec![1.0f32; ch]).unwrap(), "stage_scale");
            let x: Vec<f32> = (0..ch).map(|i| ((i as f32 * 0.11).cos() * 2.5) - 0.3).collect();
            let scale: Vec<f32> = (0..ch).map(|i| 0.25 + (i % 17) as f32 * 0.1).collect();
            let bytes: Vec<u8> = scale.iter().flat_map(|v| v.to_le_bytes()).collect();
            graph.bind_weights(&bytes).unwrap();
            let got = graph.run(&x).unwrap();
            let want: Vec<f32> = x.iter().zip(&scale).map(|(&a, &b)| a * b).collect();
            let err = rel_l2(&got, &want);
            assert!(err < 1e-4, "ch={ch}: stage_scale rel L2 {err:.3e} >= 1e-4");
        }
    }

    #[test]
    fn step_a_residual_add_and_scaled_match_fp32_reference() {
        use dxcc_target::m1a_graph::{residual_add_graph, residual_add_scaled_graph};
        for d in [1024usize, 1536, 2048, 2560, 3072] {
            let graph = assemble_sim(residual_add_graph(d).unwrap(), "residual_add");
            let a: Vec<f32> = (0..d).map(|i| ((i as f32 * 0.09).sin()) * 2.5).collect();
            let b: Vec<f32> = (0..d).map(|i| ((i as f32 * 0.13).cos()) * 1.25 - 0.2).collect();
            let mut inp = Vec::with_capacity(2 * d);
            inp.extend_from_slice(&a);
            inp.extend_from_slice(&b);
            let got = graph.run(&inp).unwrap();
            let want: Vec<f32> = a.iter().zip(&b).map(|(&x, &y)| x + y).collect();
            let err = rel_l2(&got, &want);
            assert!(err < 3e-4, "residual_add d={d}: rel L2 {err:.3e}");
        }
        let d = 1536usize;
        let s = 0.725f32;
        let graph = assemble_sim(residual_add_scaled_graph(d, s).unwrap(), "residual_add_scaled");
        let a: Vec<f32> = (0..d).map(|i| ((i as f32 * 0.11).sin()) * 1.5).collect();
        let b: Vec<f32> = (0..d).map(|i| ((i as f32 * 0.05).cos()) * 0.9).collect();
        let mut inp = Vec::with_capacity(2 * d);
        inp.extend_from_slice(&a);
        inp.extend_from_slice(&b);
        let got = graph.run(&inp).unwrap();
        let want: Vec<f32> = a.iter().zip(&b).map(|(&x, &y)| (x + y) * s).collect();
        assert!(rel_l2(&got, &want) < 3e-4);
    }

    #[test]
    fn step_a_rmsnorm_rebinds_weights_across_all_model_widths() {
        use dxcc_target::m1a_graph::rmsnorm;
        for (d, eps) in [(1024usize, 1e-6f32), (1536, 1e-6), (2048, 1e-6), (2048, 1e-5), (2560, 1e-6), (3072, 1e-5)] {
            let g1: Vec<f32> = (0..d).map(|i| 0.6 + (i % 17) as f32 * 0.05).collect();
            let g2: Vec<f32> = (0..d).map(|i| 1.4 - (i % 13) as f32 * 0.04).collect();
            let x: Vec<f32> = (0..d).map(|i| ((i as f32 * 0.07).sin() * 1.7) + 0.15).collect();
            let mut graph = assemble_sim(rmsnorm(&g1, eps).unwrap(), "rmsnorm");
            let y1 = graph.run(&x).unwrap();
            assert!(rel_l2(&y1, &ref_rmsnorm(&x, &g1, eps)) < 1e-3, "d={d} eps={eps} g1");

            // Rebind WEIGHT to another layer's gamma vector (exact mechanism used by Session::arena_call).
            let g2_bytes: Vec<u8> = g2.iter().flat_map(|v| v.to_le_bytes()).collect();
            graph.bind_weights(&g2_bytes).unwrap();
            let y2 = graph.run(&x).unwrap();
            assert!(rel_l2(&y2, &ref_rmsnorm(&x, &g2, eps)) < 1e-3, "d={d} eps={eps} g2");
        }
    }

    #[test]
    fn step_a_rmsnorm_and_add_rmsnorm_all_shapes_and_eps() {
        use dxcc_target::m1a_graph::{add_rmsnorm_graph, rmsnorm};

        let ref_rms = |x: &[f32], g: &[f32], eps: f32| -> Vec<f32> {
            let ms = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len() as f64;
            let inv = 1.0 / (ms + f64::from(eps)).sqrt();
            x.iter().zip(g).map(|(&v, &w)| (f64::from(v) * inv * f64::from(w)) as f32).collect()
        };

        for (d, eps) in [(1280usize, 1e-6f32), (1536, 1e-6), (2048, 1e-5), (2048, 1e-6), (2560, 1e-6), (3072, 1e-5)] {
            let mut rms_g = assemble_sim(rmsnorm(&vec![1.0f32; d], eps).unwrap(), "rmsnorm");
            let mut add_g = assemble_sim(add_rmsnorm_graph(&vec![1.0f32; d], eps, false).unwrap(), "add_rmsnorm");
            let h: Vec<f32> = (0..d).map(|i| ((i as f32 * 0.09).sin() * 1.4) + 0.05).collect();
            let delta: Vec<f32> = (0..d).map(|i| ((i as f32 * 0.23).cos() * 0.6) - 0.1).collect();
            let mut pair = Vec::with_capacity(2 * d);
            pair.extend_from_slice(&h);
            pair.extend_from_slice(&delta);
            let h_new_ref: Vec<f32> = h.iter().zip(&delta).map(|(&a, &b)| a + b).collect();

            // Rebind WEIGHT twice on the same compiled graphs (simulating rmsnorm_table.bin).
            for (tag, shift) in [("in_norm", 0.0f32), ("post_norm", 0.35f32)] {
                let gamma: Vec<f32> = (0..d).map(|i| 0.6 + shift + (i % 19) as f32 * 0.04).collect();
                let gbytes: Vec<u8> = gamma.iter().flat_map(|v| v.to_le_bytes()).collect();
                rms_g.bind_weights(&gbytes).unwrap();
                add_g.bind_weights(&gbytes).unwrap();

                let rms_got = rms_g.run(&h).unwrap();
                let rms_ref = ref_rms(&h, &gamma, eps);
                let rms_err = rel_l2(&rms_got, &rms_ref);
                assert!(rms_err < 1e-3, "rmsnorm d={d} eps={eps:e} {tag}: rel L2 {rms_err:.3e}");

                let add_got = add_g.run(&pair).unwrap();
                assert_eq!(add_got.len(), 2 * d);
                let norm_ref = ref_rms(&h_new_ref, &gamma, eps);
                let norm_err = rel_l2(&add_got[..d], &norm_ref);
                let sum_err = rel_l2(&add_got[d..], &h_new_ref);
                assert!(norm_err < 1e-3, "add_rmsnorm norm d={d} eps={eps:e} {tag}: rel L2 {norm_err:.3e}");
                assert!(sum_err < 1e-4, "add_rmsnorm sum d={d} eps={eps:e} {tag}: rel L2 {sum_err:.3e}");
            }
        }
    }

    #[test]
    fn step_a_residual_rmsnorm_matches_fp32_and_rebinds_weight() {
        use dxcc_target::m1a_graph::residual_rmsnorm_graph;
        for (d, eps) in [(1024usize, 1e-6f32), (2048, 1e-6), (2560, 1e-6), (3072, 1e-5)] {
            let g1: Vec<f32> = (0..d).map(|i| 0.8 + (i % 9) as f32 * 0.04).collect();
            let g2: Vec<f32> = (0..d).map(|i| 1.1 + (i % 7) as f32 * 0.06).collect();
            let h: Vec<f32> = (0..d).map(|i| (i as f32 * 0.05).sin() * 1.2).collect();
            let p: Vec<f32> = (0..d).map(|i| (i as f32 * 0.11).cos() * 0.6).collect();
            let mut inp = Vec::with_capacity(2 * d);
            inp.extend_from_slice(&h);
            inp.extend_from_slice(&p);
            let sum_ref: Vec<f32> = h.iter().zip(&p).map(|(&a, &b)| a + b).collect();

            let mut graph = assemble_sim(residual_rmsnorm_graph(&g1, eps, false).unwrap(), "residual_rmsnorm");
            let out1 = graph.run(&inp).unwrap();
            assert_eq!(out1.len(), 2 * d);
            assert!(rel_l2(&out1[..d], &ref_rmsnorm(&sum_ref, &g1, eps)) < 1e-3, "d={d} norm g1");
            assert!(rel_l2(&out1[d..], &sum_ref) < 3e-4, "d={d} sum g1");

            let g2_bytes: Vec<u8> = g2.iter().flat_map(|v| v.to_le_bytes()).collect();
            graph.bind_weights(&g2_bytes).unwrap();
            let out2 = graph.run(&inp).unwrap();
            assert!(rel_l2(&out2[..d], &ref_rmsnorm(&sum_ref, &g2, eps)) < 1e-3, "d={d} norm g2");
            assert!(rel_l2(&out2[d..], &sum_ref) < 3e-4, "d={d} sum g2");
        }
    }

    #[test]
    fn step_a_rmsnorm_residual_and_scaled_match_fp32_and_rebind() {
        use dxcc_target::m1a_graph::{encode_norm_scalar_row, rmsnorm_residual_graph, rmsnorm_residual_scaled_graph};
        // LFM3 (2048, 1e-5) and Gemma 4 E2B/E4B (1536/2560, 1e-6).
        for (d, eps) in [(2048usize, 1e-5f32), (1536, 1e-6), (2560, 1e-6)] {
            let g1: Vec<f32> = (0..d).map(|i| 0.75 + (i % 11) as f32 * 0.03).collect();
            let g2: Vec<f32> = (0..d).map(|i| 1.25 - (i % 15) as f32 * 0.02).collect();
            let h: Vec<f32> = (0..d).map(|i| (i as f32 * 0.08).sin() * 1.1).collect();
            let p: Vec<f32> = (0..d).map(|i| (i as f32 * 0.14).cos() * 0.7 + 0.05).collect();
            let mut inp = Vec::with_capacity(2 * d);
            inp.extend_from_slice(&h);
            inp.extend_from_slice(&p);

            let mut graph = assemble_sim(rmsnorm_residual_graph(&g1, eps, false).unwrap(), "rmsnorm_residual");
            let got1 = graph.run(&inp).unwrap();
            let n1 = ref_rmsnorm(&p, &g1, eps);
            let want1: Vec<f32> = h.iter().zip(&n1).map(|(&a, &b)| a + b).collect();
            assert!(rel_l2(&got1, &want1) < 1e-3, "rmsnorm_residual d={d}");

            let g2_bytes: Vec<u8> = g2.iter().flat_map(|v| v.to_le_bytes()).collect();
            graph.bind_weights(&g2_bytes).unwrap();
            let got2 = graph.run(&inp).unwrap();
            let n2 = ref_rmsnorm(&p, &g2, eps);
            let want2: Vec<f32> = h.iter().zip(&n2).map(|(&a, &b)| a + b).collect();
            assert!(rel_l2(&got2, &want2) < 1e-3, "rmsnorm_residual rebind d={d}");
        }

        // Gemma 4 post_ple with per-layer scalar rebind.
        for d in [1536usize, 2560] {
            let eps = 1e-6f32;
            let g1: Vec<f32> = (0..d).map(|i| 0.9 + (i % 7) as f32 * 0.04).collect();
            let g2: Vec<f32> = (0..d).map(|i| 0.5 + (i % 13) as f32 * 0.05).collect();
            let (s1, s2) = (0.825f32, 1.35f32);
            let h: Vec<f32> = (0..d).map(|i| (i as f32 * 0.06).sin() * 1.4).collect();
            let p: Vec<f32> = (0..d).map(|i| (i as f32 * 0.12).cos() * 0.5).collect();
            let mut inp = Vec::with_capacity(2 * d);
            inp.extend_from_slice(&h);
            inp.extend_from_slice(&p);

            let mut graph = assemble_sim(rmsnorm_residual_scaled_graph(&g1, eps, s1, false).unwrap(), "rmsnorm_residual_scaled");
            let got1 = graph.run(&inp).unwrap();
            let n1 = ref_rmsnorm(&p, &g1, eps);
            let want1: Vec<f32> = h.iter().zip(&n1).map(|(&a, &b)| (a + b) * s1).collect();
            assert!(rel_l2(&got1, &want1) < 1e-3, "scaled d={d} s1");

            graph.bind_weights(&encode_norm_scalar_row(&g2, s2).unwrap()).unwrap();
            let got2 = graph.run(&inp).unwrap();
            let n2 = ref_rmsnorm(&p, &g2, eps);
            let want2: Vec<f32> = h.iter().zip(&n2).map(|(&a, &b)| (a + b) * s2).collect();
            assert!(rel_l2(&got2, &want2) < 1e-3, "scaled rebind d={d} s2");
        }
    }

    #[test]
    fn step_a_gemma4_ple_combine_matches_fp32_for_text_and_vision() {
        use dxcc_target::m1a_graph::gemma4_ple_combine_graph;
        let p = 256usize;
        let eps = 1e-6f32;
        let ple_norm: Vec<f32> = (0..p).map(|i| 0.7 + (i % 11) as f32 * 0.05).collect();
        for d in [1536usize, 2560] {
            let graph = assemble_sim(gemma4_ple_combine_graph(d, &ple_norm, eps, false).unwrap(), "ple_combine");
            let ctx: Vec<f32> = (0..p).map(|i| (i as f32 * 0.19).sin() * 3.0).collect();
            for is_vision in [false, true] {
                let emb: Vec<f32> = if is_vision { vec![0.0f32; p] } else { (0..p).map(|i| (i as f32 * 0.13).cos() * 1.5).collect() };
                let mut inp = Vec::with_capacity(2 * p);
                inp.extend_from_slice(&ctx);
                inp.extend_from_slice(&emb);
                let got = graph.run(&inp).unwrap();

                let pscale = 1.0 / (d as f32).sqrt();
                let scaled_ctx: Vec<f32> = ctx.iter().map(|&v| v * pscale).collect();
                let normed = ref_rmsnorm(&scaled_ctx, &ple_norm, eps);
                let want: Vec<f32> = emb.iter().zip(&normed).map(|(&e, &c)| (e + c) * std::f32::consts::FRAC_1_SQRT_2).collect();
                let err = rel_l2(&got, &want);
                assert!(err < 1e-3, "gemma4 ple_combine d={d} vision={is_vision}: rel L2 {err:.3e}");
            }
        }
    }

    #[test]
    fn step_a_norm_linear_new_mega_shapes_with_qkv_bias_and_eps() {
        use dxcc_target::m1a_graph::{Projection, norm_linear_graph};

        // Real mega-pack layer-0 shapes:
        // - Qwen2.5-Coder-3B: D=2048 -> QKV=2560, eps=1e-6, non-zero QKV bias
        // - kanana-2-3b / Qwen3-4B-2507: D=2560 -> QKV=6144, eps=1e-6
        // - Phi-4-mini-instruct: D=3072 -> QKV=5120, eps=1e-5
        // - Synthetic D=1280 -> QKV=1920, eps=1e-6, 2-plane + bias
        for (name, d, n, eps, has_bias, one_plane, min_cos) in [
            ("d1280-2plane", 1280usize, 1920usize, 1e-6f32, true, false, 0.9999f64),
            ("qwen25-coder-3b", 2048, 2560, 1e-6, true, true, 0.999),
            ("kanana-qwen3-4b", 2560, 6144, 1e-6, false, true, 0.999),
            ("phi4-mini", 3072, 5120, 1e-5, false, true, 0.999),
        ] {
            let x: Vec<f32> = (0..d).map(|i| ((i as f32 * 0.19).sin() * 0.9) + 0.05).collect();
            let gamma: Vec<f32> = (0..d).map(|i| 0.75 + (i % 9) as f32 * 0.04).collect();
            let q: Vec<i8> = (0..n * d).map(|i| (((i * 29 + 7) % 63) as i8) - 31).collect();
            let s: Vec<f32> = (0..n).map(|r| 0.008 + (r % 11) as f32 * 0.0015).collect();
            let b: Vec<f32> = (0..n).map(|r| ((r % 17) as f32 - 8.0) * 0.15).collect();

            let ms = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / d as f64;
            let inv_rms = 1.0 / (ms + f64::from(eps)).sqrt();
            let normed: Vec<f64> = x.iter().zip(&gamma).map(|(&v, &g)| f64::from(v) * inv_rms * f64::from(g)).collect();
            // One plane feeds the projection an INT8 copy of the normed row, so the reference rounds it the same way.
            let normed: Vec<f64> =
                if one_plane { normed.iter().map(|&v| (v * 32.0).round_ties_even().clamp(-127.0, 127.0) / 32.0).collect() } else { normed };
            let mut ref_out = vec![0.0f32; n];
            for r in 0..n {
                let mut acc = 0.0f64;
                for c in 0..d {
                    acc += normed[c] * f64::from(q[r * d + c]) * f64::from(s[r]);
                }
                if has_bias {
                    acc += f64::from(b[r]);
                }
                ref_out[r] = acc as f32;
            }

            let inv = 32.0f32;
            let s_inv: Vec<f32> = s.iter().map(|&v| v / inv).collect();
            let proj = Projection { q: &q, s: &s_inv, b: has_bias.then_some(b.as_slice()), inv, off: 0.0 };
            let nl = assemble_sim(norm_linear_graph(&gamma, eps, proj, one_plane, 256.0, false, 8).unwrap(), name);
            let got = nl.run(&x).unwrap();
            assert_eq!(got.len(), n);
            let cos = cosine_sim(&got, &ref_out);
            assert!(cos > min_cos, "{name}: cosine {cos:.6} <= {min_cos}");
        }
    }

    #[test]
    fn step_a_embed_row_add_matches_fp32_reference() {
        use dxcc_target::m1a_graph::{embed_row_add_graph, encode_embed_row_2plane};
        let d = 256usize;
        let mut graph = assemble_sim(embed_row_add_graph(d).unwrap(), "embed_acc");

        // Chain 16 codec rows starting from a trailing/pad FP32 vector, matching TTS 16-group accumulation.
        let mut acc_sim: Vec<f32> = (0..d).map(|i| ((i as f32 * 0.07).cos() * 0.25) - 0.05).collect();
        let mut acc_ref = acc_sim.clone();

        for g in 0..16usize {
            let row: Vec<f32> = if g == 7 {
                vec![0.0f32; d]
            } else {
                (0..d)
                    .map(|i| {
                        let phase = (i as f32 * 0.11) + (g as f32 * 0.37);
                        phase.sin() * 0.5 + (((i + 3 * g) % 11) as f32 - 5.0) * 0.03
                    })
                    .collect()
            };
            let encoded = encode_embed_row_2plane(&row).unwrap();
            graph.bind_weights(&encoded).unwrap();
            let out = graph.run(&acc_sim).unwrap();
            assert_eq!(out.len(), 2 * d);
            let (next_acc, got_row) = out.split_at(d);

            for (a, &r) in acc_ref.iter_mut().zip(&row) {
                *a += r;
            }
            if g == 7 {
                assert!(got_row.iter().all(|&v| v == 0.0), "all-zero row must produce exact zeros");
            } else {
                let row_err = rel_l2(got_row, &row);
                assert!(row_err < 3e-4, "group {g} row rel L2 error too large: {row_err:.3e}");
            }
            let acc_err = rel_l2(next_acc, &acc_ref);
            assert!(acc_err < 5e-4, "group {g} acc rel L2 error too large: {acc_err:.3e}");
            acc_sim = next_acc.to_vec();
        }
    }

    #[test]
    fn step_a_head_norm_matches_host_normalize_all_widths() {
        use dxcc_target::m1a_graph::head_norm_graph;

        let host_normalize = |x: &[f32], s: &[f32]| -> Vec<f32> {
            let gain = x.iter().zip(s).fold(1.0e-8f32, |m, (&a, &b)| m.max((a * b).abs()));
            x.iter().zip(s).map(|(&a, &b)| (a * b) / gain).collect()
        };

        for d in [1280usize, 1536, 2048, 2560, 3072] {
            let scale: Vec<f32> = (0..d).map(|i| 0.4 + (i % 13) as f32 * 0.08).collect();
            let g = assemble_sim(head_norm_graph(&scale).unwrap(), "head_norm");

            // Case 1: typical hidden vector with negative peak absmax.
            let mut x: Vec<f32> = (0..d).map(|i| ((i as f32 * 0.13).sin() * 3.5) - 0.2).collect();
            x[d - 17] = -14.75;
            let got = g.run(&x).unwrap();
            let want = host_normalize(&x, &scale);
            let err = rel_l2(&got, &want);
            assert!(err < 5e-4, "d={d} normal: rel L2 {err:.3e} >= 5e-4");

            // Case 2: tiny sub-floor values (< 1e-8) exercising the 1e-8 clamp.
            let tiny = vec![1.0e-10f32; d];
            let got_tiny = g.run(&tiny).unwrap();
            let want_tiny = host_normalize(&tiny, &scale);
            assert!(rel_l2(&got_tiny, &want_tiny) < 5e-4, "d={d} tiny clamp mismatch");

            // Case 3: all zeros -> exact zeros (no NaN/Inf).
            let zeros = vec![0.0f32; d];
            let got_zero = g.run(&zeros).unwrap();
            assert!(got_zero.iter().all(|&v| v == 0.0), "d={d} zeros must stay exact 0.0");
        }
    }

    #[test]
    fn step_a_head_argmax_masked_tail_and_argmax_reduce_large_vocab() {
        use dxcc_target::m1a_graph::{
            ARGMAX_IDX_LANE, ARGMAX_LOCAL_IDX_LANE, ARGMAX_OUTPUT_CHANNELS, ARGMAX_VAL_LANE, argmax_reduce_graph, head_argmax_graph_masked,
            head_norm_graph,
        };
        use dxcc_target::{LinearData, LinearSpec, Target};

        // 1. Non-64-aligned trailing shard (e.g., MiniCPM 73448 % 64 = 40) where all live logits are negative:
        //    masked padding rows valid_n..n must never beat negative live rows, and ties break low.
        let k = 128usize;
        for (n, valid_n, bits, tie_rows) in [(64usize, 40usize, 8u8, (11usize, 37usize)), (128, 100, 6, (65, 99))] {
            let mut q: Vec<i8> = (0..n * k).map(|i| (((i * 7 + 3) % 15) as i8) - 7).collect();
            let mut s = vec![0.002f32; n];
            let mut b = vec![-50.0f32; n];
            // Unmasked padding rows start at 0.0 bias (would beat all live negative logits if unmasked!).
            for r in valid_n..n {
                q[r * k..(r + 1) * k].fill(0);
                s[r] = 0.0;
                b[r] = 0.0;
            }
            let (lo, hi) = tie_rows;
            for r in [lo, hi] {
                q[r * k..(r + 1) * k].fill(5);
                s[r] = 0.01;
                b[r] = -40.0; // still strictly negative, yet highest among live rows 0..valid_n
            }
            let spec = LinearSpec { k, n, flat_input: true };
            let data = LinearData { q: &q, scale: &s, bias: &b, inv: 16.0, off: 0.0 };
            let lin_sim = assemble_sim(dxcc_target::m1a::M1a.compile_linear(spec, &data).unwrap(), "tail_logits");
            let am_sim = assemble_sim(head_argmax_graph_masked(spec, &data, bits, Some(valid_n)).unwrap(), "tail_argmax");
            let x: Vec<f32> = (0..k).map(|c| 0.25 + (c % 4) as f32 * 0.05).collect();
            let logits = lin_sim.run(&x).unwrap();
            let out = am_sim.run(&x).unwrap();
            let (mut ref_idx, mut ref_val) = (0usize, logits[0]);
            for (i, &v) in logits[..valid_n].iter().enumerate().skip(1) {
                if v > ref_val {
                    ref_val = v;
                    ref_idx = i;
                }
            }
            assert!(ref_val < 0.0, "live winner must be strictly negative to test padding mask");
            assert_eq!(ref_idx, lo);
            assert_eq!(out[ARGMAX_IDX_LANE], ref_idx as f32, "n={n} valid_n={valid_n}");
            assert_eq!(out[ARGMAX_VAL_LANE], ref_val, "n={n} valid_n={valid_n}");
        }

        // 2. argmax_reduce_graph across all target shard counts (including 25 shards for Phi-4-mini V=200064
        //    and >64 shards for extreme vocabularies), verifying exact FP24 (shard, local_idx) lanes and
        //    strict lower-shard tie breaking even when all logits are negative.
        for shards in [1usize, 8, 16, 19, 25, 64, 65] {
            let p = shards.next_multiple_of(64);
            let red = assemble_sim(argmax_reduce_graph(shards).unwrap(), "argmax_reduce");
            let shard_size = 8192usize;

            let mut vals = vec![0.0f32; p];
            let mut lidxs = vec![0.0f32; p];
            for s in 0..shards {
                vals[s] = -10.0 + (s as f32) * 0.125;
                lidxs[s] = ((s * 317 + 42) % shard_size) as f32;
            }
            // Force a tie between two shards (when shards >= 2) near the top of Phi-4-mini's vocab (> 65536).
            let expected_shard = if shards >= 2 {
                let a = shards - 2;
                let b = shards - 1;
                vals[a] = -1.5;
                vals[b] = -1.5;
                lidxs[a] = 8191.0; // global id for shards=25: 23*8192 + 8191 = 196607 (> 65536!)
                lidxs[b] = 3.0;
                a
            } else {
                0
            };
            let mut inp = Vec::with_capacity(2 * p);
            inp.extend_from_slice(&vals);
            inp.extend_from_slice(&lidxs);
            let out = red.run(&inp).unwrap();
            assert_eq!(out.len(), ARGMAX_OUTPUT_CHANNELS);
            assert_eq!(out[ARGMAX_VAL_LANE], vals[expected_shard], "shards={shards}: val mismatch");
            assert_eq!(out[ARGMAX_IDX_LANE], expected_shard as f32, "shards={shards}: shard mismatch");
            assert_eq!(out[ARGMAX_LOCAL_IDX_LANE], lidxs[expected_shard], "shards={shards}: local_idx mismatch");
            let global_id = (out[ARGMAX_IDX_LANE] as usize) * shard_size + (out[ARGMAX_LOCAL_IDX_LANE] as usize);
            assert_eq!(global_id, expected_shard * shard_size + lidxs[expected_shard] as usize);
            for (lane, &v) in out.iter().enumerate() {
                if !matches!(lane, ARGMAX_VAL_LANE | ARGMAX_IDX_LANE | ARGMAX_LOCAL_IDX_LANE) {
                    assert_eq!(v, 0.0, "shards={shards}: non-zero unused lane {lane}={v}");
                }
            }
        }

        // 3. Full on-NPU head pipeline: head_norm -> 3 masked head_argmax shards (V=160, shard=64) -> argmax_reduce(3)
        //    must match exact FP32 host normalize + simulated shard logits + host argmax.
        let (d, shard_size, vocab) = (128usize, 64usize, 160usize);
        let head_scale: Vec<f32> = (0..d).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
        let x: Vec<f32> = (0..d).map(|i| ((i as f32 * 0.27).cos() * 2.0) - 0.1).collect();
        let hn = assemble_sim(head_norm_graph(&head_scale).unwrap(), "head_norm");
        let x_npu = hn.run(&x).unwrap();
        let gain = x.iter().zip(&head_scale).fold(1.0e-8f32, |m, (&a, &b)| m.max((a * b).abs()));
        let x_host: Vec<f32> = x.iter().zip(&head_scale).map(|(&a, &b)| (a * b) / gain).collect();

        let mut all_host_logits = Vec::with_capacity(vocab);
        let mut red_in = vec![0.0f32; 128]; // 2 * P where P = 64
        for s in 0..3usize {
            let valid_n = shard_size.min(vocab - s * shard_size);
            let q: Vec<i8> = (0..shard_size * d).map(|i| ((((i + s * 97) * 19 + 11) % 31) as i8) - 15).collect();
            let sc = vec![0.01f32; shard_size];
            let mut bias = vec![-2.0f32; shard_size];
            if s == 2 {
                // Put the global winner inside the partial last shard (index 27 < 32).
                bias[27] = 3.0;
            }
            let spec = LinearSpec { k: d, n: shard_size, flat_input: true };
            let data = LinearData { q: &q, scale: &sc, bias: &bias, inv: 127.0, off: 0.0 };
            let lin_sim = assemble_sim(dxcc_target::m1a::M1a.compile_linear(spec, &data).unwrap(), "head_s");
            let am_sim =
                assemble_sim(head_argmax_graph_masked(spec, &data, 8, (valid_n < shard_size).then_some(valid_n)).unwrap(), "head_am_s");
            let host_shard = lin_sim.run(&x_host).unwrap();
            all_host_logits.extend_from_slice(&host_shard[..valid_n]);
            let am_out = am_sim.run(&x_npu).unwrap();
            red_in[s] = am_out[ARGMAX_VAL_LANE];
            red_in[64 + s] = am_out[ARGMAX_IDX_LANE];
        }
        let red_sim = assemble_sim(argmax_reduce_graph(3).unwrap(), "argmax_reduce_3");
        let red_out = red_sim.run(&red_in).unwrap();
        let npu_tok = (red_out[ARGMAX_IDX_LANE] as usize) * shard_size + (red_out[ARGMAX_LOCAL_IDX_LANE] as usize);
        let (mut host_tok, mut host_best) = (0usize, all_host_logits[0]);
        for (i, &v) in all_host_logits.iter().enumerate().skip(1) {
            if v > host_best {
                host_best = v;
                host_tok = i;
            }
        }
        assert_eq!(npu_tok, host_tok, "full on-NPU Step-A head pipeline must match host argmax");
    }

    #[test]
    fn step_a_argmax_reduce_breaks_ties_low_and_handles_padding() {
        use dxcc_target::m1a_graph::{ARGMAX_IDX_LANE, ARGMAX_VAL_LANE, argmax_reduce_values_graph};
        let graph = assemble_sim(argmax_reduce_values_graph(64).unwrap(), "argmax_reduce");

        // Pad unused lanes s..64 with v[0] so ties always resolve to real shards (lowest index).
        let run_shards = |vals: &[f32]| -> (f32, usize) {
            let mut buf = vec![vals[0]; 64];
            buf[..vals.len()].copy_from_slice(vals);
            let out = graph.run(&buf).unwrap();
            (out[ARGMAX_VAL_LANE], out[ARGMAX_IDX_LANE] as usize)
        };

        // Shard 0 wins even though lanes 4..64 repeat vals[0].
        assert_eq!(run_shards(&[5.5, 2.0, 5.5, -1.0]), (5.5, 0));
        // Tie between shards 3 and 7 resolves to lower shard 3.
        assert_eq!(run_shards(&[-2.0, 1.0, 3.0, 4.25, 0.5, 4.0, -3.0, 4.25, 1.0]), (4.25, 3));
        // All-negative shard maxima: least negative in last shard (index 18, like 19-shard Qwen3).
        let mut neg: Vec<f32> = (0..19).map(|i| -20.0 + i as f32 * 0.5).collect();
        neg[18] = -0.25;
        assert_eq!(run_shards(&neg), (-0.25, 18));
        // 32 shards (Gemma 4 262144 / 8192 = 32): unique max in shard 31.
        let mut g4 = vec![-4.0f32; 32];
        g4[31] = 12.75;
        assert_eq!(run_shards(&g4), (12.75, 31));
    }

    #[test]
    fn step_a_rmsnorm_absmax_and_sharded_head_argmax_match_host_path() {
        use dxcc_target::m1a_graph::{
            ARGMAX_IDX_LANE, ARGMAX_VAL_LANE, absmax_norm_graph, argmax_reduce_values_graph, head_argmax_graph, rmsnorm_absmax_graph,
        };
        use dxcc_target::{LinearData, LinearSpec, Target};

        // Verify rmsnorm_absmax_graph across all 5 model widths (plus zero-input safety).
        for (d, eps) in [(1024usize, 1e-6f32), (1536, 1e-6), (2048, 1e-5), (2560, 1e-6), (3072, 1e-5)] {
            let gamma: Vec<f32> = (0..d).map(|i| 0.8 + (i % 11) as f32 * 0.04).collect();
            let in_s: Vec<f32> = (0..d).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
            let gamma_scaled: Vec<f32> = gamma.iter().zip(&in_s).map(|(&g, &s)| g * s).collect();
            let graph = assemble_sim(rmsnorm_absmax_graph(&gamma_scaled, eps, false).unwrap(), "final_norm_head");

            let x: Vec<f32> = (0..d).map(|i| (i as f32 * 0.09).sin() * 2.0 + 0.1).collect();
            let got = graph.run(&x).unwrap();
            let normed = ref_rmsnorm(&x, &gamma, eps);
            let y: Vec<f32> = normed.iter().zip(&in_s).map(|(&v, &s)| v * s).collect();
            let gain = y.iter().fold(1e-8f32, |m, &v| m.max(v.abs()));
            let want: Vec<f32> = y.iter().map(|&v| v / gain).collect();
            let err = rel_l2(&got, &want);
            assert!(err < 1e-3, "rmsnorm_absmax d={d}: rel L2 {err:.3e}");

            let zero_got = graph.run(&vec![0.0f32; d]).unwrap();
            assert!(zero_got.iter().all(|&v| v == 0.0), "rmsnorm_absmax d={d}: zero input must produce zeros");
        }

        // Verify absmax_norm_graph (LFM3 mega/chain mode where final_norm already ran in mega/chain).
        {
            let d = 2048usize;
            let in_s: Vec<f32> = (0..d).map(|i| 0.6 + (i % 9) as f32 * 0.08).collect();
            let graph = assemble_sim(absmax_norm_graph(&in_s).unwrap(), "head_absmax");
            let x: Vec<f32> = (0..d).map(|i| (i as f32 * 0.13).cos() * 1.8).collect();
            let got = graph.run(&x).unwrap();
            let y: Vec<f32> = x.iter().zip(&in_s).map(|(&v, &s)| v * s).collect();
            let gain = y.iter().fold(1e-8f32, |m, &v| m.max(v.abs()));
            let want: Vec<f32> = y.iter().map(|&v| v / gain).collect();
            assert!(rel_l2(&got, &want) < 1e-3, "absmax_norm d={d}");
        }

        // End-to-end Step-A head pipeline: rmsnorm_absmax -> 3 headXX_argmax shards (with out_s folded)
        // -> argmax_reduce(64), verifying exact argmax agreement with the host path including cross-shard tie.
        let (d, shard_n, eps) = (256usize, 128usize, 1e-6f32);
        let gamma: Vec<f32> = (0..d).map(|i| 0.9 + (i % 5) as f32 * 0.05).collect();
        let in_s: Vec<f32> = (0..d).map(|i| 0.7 + (i % 7) as f32 * 0.06).collect();
        let gamma_scaled: Vec<f32> = gamma.iter().zip(&in_s).map(|(&g, &s)| g * s).collect();
        let prep = assemble_sim(rmsnorm_absmax_graph(&gamma_scaled, eps, false).unwrap(), "prep");
        let reduce = assemble_sim(argmax_reduce_values_graph(64).unwrap(), "reduce");

        let hidden: Vec<f32> = (0..d).map(|i| (i as f32 * 0.11).sin() * 1.5 - 0.1).collect();
        let npu_in = prep.run(&hidden).unwrap();

        // Host normalized input.
        let host_normed = ref_rmsnorm(&hidden, &gamma, eps);
        let host_y: Vec<f32> = host_normed.iter().zip(&in_s).map(|(&v, &s)| v * s).collect();
        let host_gain = host_y.iter().fold(1e-8f32, |m, &v| m.max(v.abs()));
        let host_in: Vec<f32> = host_y.iter().map(|&v| v / host_gain).collect();

        let mut shard_vals = Vec::new();
        let mut shard_idxs = Vec::new();
        let mut host_logits = Vec::new();
        for s_idx in 0..3usize {
            let mut q: Vec<i8> = (0..shard_n * d).map(|i| (((i * 19 + s_idx * 7 + 3) % 31) as i8) - 15).collect();
            let mut sc: Vec<f32> = (0..shard_n).map(|r| 0.004 + ((r + s_idx) % 7) as f32 * 0.001).collect();
            let mut bias = vec![0.0f32; shard_n];
            let out_s: Vec<f32> = (0..shard_n).map(|r| 0.8 + ((r + 2 * s_idx) % 5) as f32 * 0.15).collect();
            // Create a clear cross-shard tie between shard 1 row 17 and shard 2 row 5 (shard 1 must win!).
            if s_idx == 1 || s_idx == 2 {
                let row = if s_idx == 1 { 17 } else { 5 };
                for c in 0..d {
                    q[row * d + c] = if c % 2 == 0 { 15 } else { -15 };
                }
                sc[row] = 0.06;
                bias[row] = 1000.0; // above every other live logit, so the tie decides
                // Keep exact same folded product sc * out_s and bias * out_s across the tied rows.
                let target_os = 1.0f32;
                let mut out_s_mut = out_s;
                out_s_mut[row] = target_os;
                let spec = LinearSpec { k: d, n: shard_n, flat_input: true };
                let raw_data = LinearData { q: &q, scale: &sc, bias: &bias, inv: 127.0, off: 0.0 };
                let raw_sim = assemble_sim(dxcc_target::m1a::M1a.compile_linear(spec, &raw_data).unwrap(), "head_raw");
                let raw_out = raw_sim.run(&host_in).unwrap();
                host_logits.extend(raw_out.iter().zip(&out_s_mut).map(|(&r, &os)| r * os * host_gain));

                let folded_s: Vec<f32> = sc.iter().zip(&out_s_mut).map(|(&a, &b)| a * b).collect();
                let folded_b: Vec<f32> = bias.iter().zip(&out_s_mut).map(|(&a, &b)| a * b).collect();
                let folded_data = LinearData { q: &q, scale: &folded_s, bias: &folded_b, inv: 127.0, off: 0.0 };
                let arg_sim = assemble_sim(head_argmax_graph(spec, &folded_data, 8).unwrap(), "head_argmax");
                let out = arg_sim.run(&npu_in).unwrap();
                shard_vals.push(out[ARGMAX_VAL_LANE]);
                shard_idxs.push(out[ARGMAX_IDX_LANE] as usize);
            } else {
                let spec = LinearSpec { k: d, n: shard_n, flat_input: true };
                let raw_data = LinearData { q: &q, scale: &sc, bias: &bias, inv: 127.0, off: 0.0 };
                let raw_sim = assemble_sim(dxcc_target::m1a::M1a.compile_linear(spec, &raw_data).unwrap(), "head_raw");
                let raw_out = raw_sim.run(&host_in).unwrap();
                host_logits.extend(raw_out.iter().zip(&out_s).map(|(&r, &os)| r * os * host_gain));

                let folded_s: Vec<f32> = sc.iter().zip(&out_s).map(|(&a, &b)| a * b).collect();
                let folded_b: Vec<f32> = bias.iter().zip(&out_s).map(|(&a, &b)| a * b).collect();
                let folded_data = LinearData { q: &q, scale: &folded_s, bias: &folded_b, inv: 127.0, off: 0.0 };
                let arg_sim = assemble_sim(head_argmax_graph(spec, &folded_data, 8).unwrap(), "head_argmax");
                let out = arg_sim.run(&npu_in).unwrap();
                shard_vals.push(out[ARGMAX_VAL_LANE]);
                shard_idxs.push(out[ARGMAX_IDX_LANE] as usize);
            }
        }

        // Cross-shard NPU reduction (no host float comparisons!).
        let mut red_in = vec![shard_vals[0]; 64];
        red_in[..3].copy_from_slice(&shard_vals);
        let red_out = reduce.run(&red_in).unwrap();
        let best_shard = red_out[ARGMAX_IDX_LANE] as usize;
        let npu_tok = best_shard * shard_n + shard_idxs[best_shard];

        let (mut host_tok, mut host_best) = (0usize, host_logits[0]);
        for (i, &v) in host_logits.iter().enumerate().skip(1) {
            if v > host_best {
                host_best = v;
                host_tok = i;
            }
        }
        assert_eq!(host_tok, shard_n + 17, "host path must pick lower tied shard 1 row 17");
        assert_eq!(npu_tok, host_tok, "Step-A NPU head argmax must equal host path (lowest index on ties)");
    }

    fn ref_layernorm_row(row: &[f32], gamma: &[f32], beta: Option<&[f32]>, eps: f32) -> Vec<f64> {
        let d = row.len() as f64;
        let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / d;
        let var = row.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / d;
        let inv_std = 1.0 / (var + f64::from(eps)).sqrt();
        row.iter()
            .enumerate()
            .map(|(i, &v)| {
                let y = (f64::from(v) - mean) * inv_std * f64::from(gamma[i]);
                y + beta.map_or(0.0, |b| f64::from(b[i]))
            })
            .collect()
    }

    fn ref_rmsnorm_row(row: &[f32], gamma: Option<&[f32]>, eps: f32) -> Vec<f64> {
        let d = row.len() as f64;
        let ms = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / d;
        let inv_rms = 1.0 / (ms + f64::from(eps)).sqrt();
        row.iter().enumerate().map(|(i, &v)| f64::from(v) * inv_rms * gamma.map_or(1.0, |g| f64::from(g[i]))).collect()
    }

    fn ref_linear_row(x: &[f64], q: &[i8], s: &[f32], b: &[f32], n: usize, k: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n];
        for r in 0..n {
            let mut acc = 0.0f64;
            for c in 0..k {
                acc += x[c] * f64::from(q[r * k + c]) * f64::from(s[r]);
            }
            out[r] = (acc + f64::from(b[r])) as f32;
        }
        out
    }

    fn ref_rmsnorm_f64(row: &[f32], gamma: &[f32], eps: f32) -> Vec<f64> {
        let d = gamma.len();
        let ms = row[..d].iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / d as f64;
        let inv = 1.0 / (ms + f64::from(eps)).sqrt();
        row[..d].iter().zip(gamma).map(|(&x, &g)| f64::from(x) * inv * f64::from(g)).collect()
    }

    fn ref_layernorm(row: &[f32], gamma: &[f32], beta: Option<&[f32]>, eps: f32) -> Vec<f64> {
        let d = gamma.len();
        let mean = row[..d].iter().map(|&v| f64::from(v)).sum::<f64>() / d as f64;
        let var = row[..d]
            .iter()
            .map(|&v| {
                let c = f64::from(v) - mean;
                c * c
            })
            .sum::<f64>()
            / d as f64;
        let inv = 1.0 / (var + f64::from(eps)).sqrt();
        (0..d)
            .map(|i| {
                let y = (f64::from(row[i]) - mean) * inv * f64::from(gamma[i]);
                y + beta.map_or(0.0, |b| f64::from(b[i]))
            })
            .collect()
    }

    fn vla_ref_linear_row(x: &[f64], q: &[i8], s: &[f32], b: Option<&[f32]>, k: usize, n: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n];
        for r in 0..n {
            let mut acc = 0.0f64;
            for c in 0..x.len() {
                acc += x[c] * f64::from(q[r * k + c]) * f64::from(s[r]);
            }
            out[r] = (acc + b.map_or(0.0, |bias| f64::from(bias[r]))) as f32;
        }
        out
    }

    #[test]
    fn vision_step_a_patch_matches_fp32_reference() {
        use dxcc_target::m1a_graph::{ImageAffine, Projection, vision_patch_graph};

        let (k, d) = (128usize, 128usize);
        let q: Vec<i8> = (0..d * k).map(|i| (((i * 17 + 3) % 63) as i8) - 31).collect();
        let s: Vec<f32> = (0..d).map(|r| 0.008 + (r % 7) as f32 * 0.001).collect();
        let b: Vec<f32> = (0..d).map(|r| ((r % 11) as f32 - 5.0) * 0.04).collect();
        let inv = 32.0f32;
        let s_inv: Vec<f32> = s.iter().map(|&v| v / inv).collect();
        let proj = Projection { q: &q, s: &s_inv, b: Some(&b), inv, off: 0.0 };

        for (rows, affine, add_pos, one_plane, wbits, min_cos) in [
            (1usize, ImageAffine::UNIT_TO_SIGNED, true, true, 8u8, 0.999),
            (4, ImageAffine::UNIT_TO_SIGNED, true, true, 8, 0.999),
            (4, ImageAffine::U8_TO_SIGNED, true, true, 6, 0.999),
            (2, ImageAffine::UNIT_TO_SIGNED, true, false, 8, 0.9999),
            (2, ImageAffine::U8_TO_SIGNED, false, false, 6, 0.9999),
        ] {
            let pixels: Vec<f32> = (0..rows * k)
                .map(|i| {
                    let u = ((i * 29 + 7) % 256) as f32;
                    if affine == ImageAffine::U8_TO_SIGNED { u } else { u / 255.0 }
                })
                .collect();
            let pos: Vec<f32> = (0..rows * d).map(|i| ((i as f32 * 0.17).sin()) * 0.35).collect();

            let mut ref_out = Vec::with_capacity(rows * d);
            for r in 0..rows {
                let x_norm: Vec<f64> =
                    pixels[r * k..(r + 1) * k].iter().map(|&v| f64::from(v) * f64::from(affine.scale) + f64::from(affine.offset)).collect();
                let mut y = ref_linear_row(&x_norm, &q, &s, &b, d, k);
                if add_pos {
                    for (dst, &p) in y.iter_mut().zip(&pos[r * d..(r + 1) * d]) {
                        *dst += p;
                    }
                }
                ref_out.extend(y);
            }

            let mut input = pixels.clone();
            if add_pos {
                input.extend_from_slice(&pos);
            }
            let g = assemble_sim(vision_patch_graph(k, d, rows, affine, proj, add_pos, one_plane, 256.0, wbits).unwrap(), "vision_patch");
            let got = g.run(&input).unwrap();
            assert_eq!(got.len(), rows * d);
            let cos = cosine_sim(&got, &ref_out);
            assert!(cos > min_cos, "patch rows={rows} add_pos={add_pos} one_plane={one_plane} wbits={wbits}: cos={cos:.6} <= {min_cos}");
        }
    }

    #[test]
    fn vision_step_a_norm_linear_matches_fp32_reference() {
        use dxcc_target::m1a_graph::{Projection, VisionNorm, vision_norm_linear_graph};

        let eps = 1e-6f32;
        let inv = 32.0f32;

        // 1. Standard widths (LayerNorm with gamma+beta, RMSNorm with/without gamma), 1-plane & 2-plane, W8 & W6.
        let (d, n) = (128usize, 256usize);
        let q: Vec<i8> = (0..n * d).map(|i| (((i * 19 + 5) % 63) as i8) - 31).collect();
        let s: Vec<f32> = (0..n).map(|r| 0.01 + (r % 9) as f32 * 0.0015).collect();
        let b: Vec<f32> = (0..n).map(|r| ((r % 13) as f32 - 6.0) * 0.05).collect();
        let s_inv: Vec<f32> = s.iter().map(|&v| v / inv).collect();
        let proj = Projection { q: &q, s: &s_inv, b: Some(&b), inv, off: 0.0 };
        let gamma: Vec<f32> = (0..d).map(|i| 0.75 + (i % 9) as f32 * 0.05).collect();
        let beta: Vec<f32> = (0..d).map(|i| ((i % 7) as f32 - 3.0) * 0.08).collect();

        let cases = [
            (1usize, VisionNorm::Layer { gamma: &gamma, beta: Some(&beta), eps }, true, 8u8, 0.999),
            (4, VisionNorm::Layer { gamma: &gamma, beta: Some(&beta), eps }, true, 8, 0.999),
            (2, VisionNorm::Layer { gamma: &gamma, beta: Some(&beta), eps }, false, 6, 0.9999),
            (4, VisionNorm::Rms { gamma: Some(&gamma), eps }, true, 8, 0.999),
            (2, VisionNorm::Rms { gamma: None, eps }, false, 8, 0.9999),
        ];
        for (rows, norm, one_plane, wbits, min_cos) in cases {
            let x: Vec<f32> = (0..rows * d).map(|i| ((i as f32 * 0.19).cos() * 1.4) + 0.65 + (i / d) as f32 * 0.25).collect();
            let mut ref_out = Vec::with_capacity(rows * n);
            for r in 0..rows {
                let row = &x[r * d..(r + 1) * d];
                let normed = match norm {
                    VisionNorm::Layer { gamma, beta, eps } => ref_layernorm_row(row, gamma, beta, eps),
                    VisionNorm::Rms { gamma, eps } => ref_rmsnorm_row(row, gamma, eps),
                };
                ref_out.extend(ref_linear_row(&normed, &q, &s, &b, n, d));
            }
            let g = assemble_sim(
                vision_norm_linear_graph(d, n, rows, norm, proj, one_plane, 256.0, false, wbits).unwrap(),
                "vision_norm_linear",
            );
            let got = g.run(&x).unwrap();
            assert_eq!(got.len(), rows * n);
            let cos = cosine_sim(&got, &ref_out);
            assert!(cos > min_cos, "norm_linear rows={rows} one_plane={one_plane} wbits={wbits}: cos={cos:.6} <= {min_cos}");
        }

        // 2. Wide D = 4096 2-half SRAM LayerNorm (Qwen3-VL DeepStack merger d0..2_fc1).
        let (d_wide, n_wide) = (4096usize, 64usize);
        let q_w: Vec<i8> = (0..n_wide * d_wide).map(|i| (((i * 23 + 11) % 63) as i8) - 31).collect();
        let s_w: Vec<f32> = (0..n_wide).map(|r| 0.004 + (r % 5) as f32 * 0.001).collect();
        let b_w: Vec<f32> = (0..n_wide).map(|r| ((r % 9) as f32 - 4.0) * 0.05).collect();
        let s_w_inv: Vec<f32> = s_w.iter().map(|&v| v / inv).collect();
        let g_w: Vec<f32> = (0..d_wide).map(|i| 0.8 + (i % 13) as f32 * 0.03).collect();
        let b_ln: Vec<f32> = (0..d_wide).map(|i| ((i % 11) as f32 - 5.0) * 0.04).collect();
        let x_w: Vec<f32> = (0..d_wide).map(|i| ((i as f32 * 0.07).sin() * 1.2) - 0.4).collect();
        let normed_w = ref_layernorm_row(&x_w, &g_w, Some(&b_ln), eps);
        let ref_w = ref_linear_row(&normed_w, &q_w, &s_w, &b_w, n_wide, d_wide);

        let proj_w = Projection { q: &q_w, s: &s_w_inv, b: Some(&b_w), inv, off: 0.0 };
        let norm_w = VisionNorm::Layer { gamma: &g_w, beta: Some(&b_ln), eps };
        let g4096 = assemble_sim(
            vision_norm_linear_graph(d_wide, n_wide, 1, norm_w, proj_w, false, 256.0, false, 8).unwrap(),
            "vision_ln4096_linear",
        );
        let got_w = g4096.run(&x_w).unwrap();
        assert_eq!(got_w.len(), n_wide);
        let cos_w = cosine_sim(&got_w, &ref_w);
        assert!(cos_w > 0.9999, "D=4096 2-half LayerNorm+linear cos={cos_w:.6} <= 0.9999");
    }

    #[test]
    fn vision_step_a_linear_res_matches_fp32_reference() {
        use dxcc_target::m1a_graph::{Projection, VisionNorm, vision_linear_res_graph};

        let (k, d, eps, inv) = (256usize, 128usize, 1e-6f32, 32.0f32);
        let q: Vec<i8> = (0..d * k).map(|i| (((i * 13 + 7) % 63) as i8) - 31).collect();
        let s: Vec<f32> = (0..d).map(|r| 0.008 + (r % 7) as f32 * 0.001).collect();
        let b: Vec<f32> = (0..d).map(|r| ((r % 11) as f32 - 5.0) * 0.05).collect();
        let s_inv: Vec<f32> = s.iter().map(|&v| v / inv).collect();
        let proj = Projection { q: &q, s: &s_inv, b: Some(&b), inv, off: 0.0 };
        let post_gamma: Vec<f32> = (0..d).map(|i| 0.7 + (i % 9) as f32 * 0.05).collect();

        for (rows, with_post, one_plane, wbits, min_cos) in [
            (1usize, false, true, 8u8, 0.999),
            (4, false, true, 8, 0.999),
            (2, false, false, 6, 0.9999),
            (4, true, true, 8, 0.999),
            (2, true, false, 8, 0.9999),
        ] {
            let x: Vec<f32> = (0..rows * k).map(|i| ((i as f32 * 0.11).sin()) * 0.9).collect();
            let res: Vec<f32> = (0..rows * d).map(|i| ((i as f32 * 0.23).cos()) * 1.1).collect();
            let post_norm = with_post.then_some(VisionNorm::Rms { gamma: Some(&post_gamma), eps });

            let mut ref_out = Vec::with_capacity(rows * d);
            for r in 0..rows {
                let x_row: Vec<f64> = x[r * k..(r + 1) * k].iter().map(|&v| f64::from(v)).collect();
                let lin = ref_linear_row(&x_row, &q, &s, &b, d, k);
                let after =
                    if with_post { ref_rmsnorm_row(&lin, Some(&post_gamma), eps).into_iter().map(|v| v as f32).collect() } else { lin };
                for (a, &h) in after.into_iter().zip(&res[r * d..(r + 1) * d]) {
                    ref_out.push(a + h);
                }
            }

            let mut input = x.clone();
            input.extend_from_slice(&res);
            let g = assemble_sim(
                vision_linear_res_graph(k, d, rows, proj, post_norm, one_plane, 256.0, false, wbits).unwrap(),
                "vision_linear_res",
            );
            let got = g.run(&input).unwrap();
            assert_eq!(got.len(), rows * d);
            let cos = cosine_sim(&got, &ref_out);
            assert!(
                cos > min_cos,
                "linear_res rows={rows} with_post={with_post} one_plane={one_plane} wbits={wbits}: cos={cos:.6} <= {min_cos}"
            );
        }
    }

    fn eval_pwl(pwl: &dxcc_target::m1a_graph::Pwl, x: f64) -> f64 {
        let mut seg = 15usize;
        for (i, &br) in pwl.breaks.iter().enumerate() {
            if x < f64::from(br) {
                seg = i;
                break;
            }
        }
        f64::from(pwl.slope[seg]) * x + f64::from(pwl.icpt[seg])
    }

    #[test]
    fn vla_step_a_patch_embed_matches_fp32_reference() {
        use dxcc_target::m1a_graph::{Projection, vla_patch_embed_graph};

        let (rows, d, n) = (16usize, 128usize, 128usize);
        let (img_scale, img_bias) = (2.0 / 255.0f32, -1.0f32);
        // Raw [0, 255] bilinear patch pixels, including exact 0.0 border padding on row 0.
        let mut raw = vec![0.0f32; rows * d];
        for r in 1..rows {
            for c in 0..d {
                raw[r * d + c] = ((r * 37 + c * 19) % 256) as f32;
            }
        }
        let pos: Vec<f32> = (0..rows * n).map(|i| ((i as f32 * 0.11).sin()) * 0.25).collect();
        // Values on the 6-bit grid [-31, 31] so both W8 and W6 reuse the same matrix.
        let q: Vec<i8> = (0..n * d).map(|i| (((i * 17 + 3) % 63) as i8) - 31).collect();
        let s_w: Vec<f32> = (0..n).map(|r| 0.004 + (r % 7) as f32 * 0.001).collect();
        let b: Vec<f32> = (0..n).map(|r| ((r % 11) as f32 - 5.0) * 0.04).collect();

        let mut ref_out = Vec::with_capacity(rows * n);
        for r in 0..rows {
            let normed: Vec<f64> = raw[r * d..(r + 1) * d].iter().map(|&p| f64::from(p) * (2.0 / 255.0) - 1.0).collect();
            let lin = vla_ref_linear_row(&normed, &q, &s_w, Some(&b), d, n);
            for (c, v) in lin.into_iter().enumerate() {
                ref_out.push(v + pos[r * n + c]);
            }
        }

        let mut flat_in = Vec::with_capacity(raw.len() + pos.len());
        flat_in.extend_from_slice(&raw);
        flat_in.extend_from_slice(&pos);

        let inv = 64.0f32;
        let s_inv: Vec<f32> = s_w.iter().map(|&v| v / inv).collect();
        let proj = Projection { q: &q, s: &s_inv, b: Some(&b), inv, off: 0.0 };
        for (one_plane, wbits, min_cos) in [(false, 8u8, 0.9999), (true, 8, 0.999), (false, 6, 0.9999)] {
            let g = vla_patch_embed_graph(rows, d, n, img_scale, img_bias, proj, true, one_plane, 256.0, wbits).unwrap();
            let sim = assemble_sim(g, "vla_patch_embed");
            let got = sim.run(&flat_in).unwrap();
            assert_eq!(got.len(), rows * n);
            let cos = cosine_sim(&got, &ref_out);
            assert!(cos > min_cos, "patch_embed one_plane={one_plane} wbits={wbits}: cos={cos:.6} <= {min_cos}");
        }
    }

    #[test]
    fn vla_step_a_layernorm_linear_matches_fp32_reference() {
        use dxcc_target::m1a_graph::{Projection, RowNorm, vla_norm_linear_rows_graph};

        // 18 rows exercises both a 16-row SRAM LayerNorm batch and 2 trailing 1-row batches.
        let (rows, d, n, eps) = (18usize, 128usize, 256usize, 1e-6f32);
        let x: Vec<f32> = (0..rows * d).map(|i| ((i as f32 * 0.17).sin() * 1.4) + ((i / d) as f32 - 8.0) * 0.25).collect();
        let gamma: Vec<f32> = (0..d).map(|i| 0.8 + (i % 9) as f32 * 0.05).collect();
        let beta: Vec<f32> = (0..d).map(|i| ((i % 7) as f32 - 3.0) * 0.08).collect();
        let q: Vec<i8> = (0..n * d).map(|i| (((i * 13 + 7) % 63) as i8) - 31).collect();
        let s_w: Vec<f32> = (0..n).map(|r| 0.006 + (r % 5) as f32 * 0.001).collect();
        let b: Vec<f32> = (0..n).map(|r| ((r % 13) as f32 - 6.0) * 0.03).collect();

        let mut ref_out = Vec::with_capacity(rows * n);
        for r in 0..rows {
            let normed = ref_layernorm(&x[r * d..(r + 1) * d], &gamma, Some(&beta), eps);
            ref_out.extend(vla_ref_linear_row(&normed, &q, &s_w, Some(&b), d, n));
        }

        let inv = 32.0f32;
        let s_inv: Vec<f32> = s_w.iter().map(|&v| v / inv).collect();
        let proj = Projection { q: &q, s: &s_inv, b: Some(&b), inv, off: 0.0 };
        let norm = RowNorm::Layer { gamma: &gamma, beta: Some(&beta), eps };
        for (one_plane, min_cos) in [(false, 0.9999), (true, 0.999)] {
            let g = vla_norm_linear_rows_graph(rows, d, n, Some(norm), proj, one_plane, 256.0, false, 8).unwrap();
            let sim = assemble_sim(g, "vla_ln_linear");
            let got = sim.run(&x).unwrap();
            assert_eq!(got.len(), rows * n);
            let cos = cosine_sim(&got, &ref_out);
            assert!(cos > min_cos, "ln_linear one_plane={one_plane}: cos={cos:.6} <= {min_cos}");
        }
    }

    #[test]
    fn qwen3vl_main_merger_normalizes_each_patch() {
        use dxcc_target::m1a_graph::{Projection, RowNorm, vla_grouped_norm_linear_rows_graph};

        let (rows, group, n, eps) = (4, 64, 128, 1e-6);
        let k = 4 * group;
        let gamma: Vec<f32> = (0..group).map(|i| 0.8 + (i % 9) as f32 * 0.05).collect();
        let beta: Vec<f32> = (0..group).map(|i| (i % 7) as f32 * 0.03).collect();
        let x: Vec<f32> = (0..rows * k).map(|i| (i as f32 * 0.17).sin() * 1.4 + ((i / group) % 4) as f32 * 2.0).collect();
        let q: Vec<i8> = (0..n * k).map(|i| ((i * 13 + 7) % 63) as i8 - 31).collect();
        let s = vec![0.006; n];
        let inv = 32.0;
        let s_inv: Vec<f32> = s.iter().map(|&v| v / inv).collect();
        let proj = Projection { q: &q, s: &s_inv, b: None, inv, off: 0.0 };
        let norm = RowNorm::Layer { gamma: &gamma, beta: Some(&beta), eps };
        let expected: Vec<f32> = x
            .chunks_exact(k)
            .flat_map(|row| {
                let normed: Vec<_> = row.chunks_exact(group).flat_map(|v| ref_layernorm(v, &gamma, Some(&beta), eps)).collect();
                vla_ref_linear_row(&normed, &q, &s, None, k, n)
            })
            .collect();
        let graph = vla_grouped_norm_linear_rows_graph(rows, k, n, group, Some(norm), proj, false, 256.0, false, 8).unwrap();
        let sim = assemble_sim(graph, "qwen3vl_main_merger");
        let actual = sim.run(&x).unwrap();
        assert!(cosine_sim(&actual, &expected) > 0.9999);
        assert_eq!(actual, sim.run(&x).unwrap());
    }

    #[test]
    fn vision_step_a_chained_block_matches_fp32_reference() {
        use dxcc_target::m1a_graph::{
            ImageAffine, Projection, VisionNorm, vision_linear_res_graph, vision_norm_linear_graph, vision_patch_graph,
        };

        // End-to-end 4-patch Step A chain: patch(norm+bias+pos) -> ln1+qkv -> (mock attn=V) ->
        // proj+bias+res -> ln2+fc1 -> fc2+bias+res. Zero host norm/bias/residual/pixel-norm/pos-add.
        let (rows, k_pix, d, f, eps, inv) = (4usize, 128usize, 128usize, 256usize, 1e-6f32, 16.0f32);
        let mk_w = |out_ch: usize, in_ch: usize, seed: usize| -> (Vec<i8>, Vec<f32>, Vec<f32>, Vec<f32>) {
            let q: Vec<i8> = (0..out_ch * in_ch).map(|i| (((i * (seed + 7) + seed) % 63) as i8) - 31).collect();
            let s: Vec<f32> = (0..out_ch).map(|r| 0.004 + ((r + seed) % 7) as f32 * 0.0005).collect();
            let b: Vec<f32> = (0..out_ch).map(|r| (((r + seed) % 9) as f32 - 4.0) * 0.03).collect();
            let s_inv: Vec<f32> = s.iter().map(|&v| v / inv).collect();
            (q, s, b, s_inv)
        };

        let (qp, sp, bp, sp_inv) = mk_w(d, k_pix, 1);
        let (qqkv, sqkv, bqkv, sqkv_inv) = mk_w(3 * d, d, 2);
        let (qo, so, bo, so_inv) = mk_w(d, d, 3);
        let (qf1, sf1, bf1, sf1_inv) = mk_w(f, d, 4);
        let (qf2, sf2, bf2, sf2_inv) = mk_w(d, f, 5);

        let g1: Vec<f32> = (0..d).map(|i| 0.8 + (i % 7) as f32 * 0.04).collect();
        let b1: Vec<f32> = (0..d).map(|i| ((i % 5) as f32 - 2.0) * 0.03).collect();
        let g2: Vec<f32> = (0..d).map(|i| 0.9 + (i % 5) as f32 * 0.03).collect();
        let b2: Vec<f32> = (0..d).map(|i| ((i % 7) as f32 - 3.0) * 0.02).collect();

        let pixels: Vec<f32> = (0..rows * k_pix).map(|i| ((i * 37 + 11) % 256) as f32 / 255.0).collect();
        let pos: Vec<f32> = (0..rows * d).map(|i| (i as f32 * 0.13).sin() * 0.25).collect();

        // Build all 5 fused Step A graphs (2-plane for high accuracy; 0 extra launches vs unfused).
        let g_patch = assemble_sim(
            vision_patch_graph(
                k_pix,
                d,
                rows,
                ImageAffine::UNIT_TO_SIGNED,
                Projection { q: &qp, s: &sp_inv, b: Some(&bp), inv, off: 0.0 },
                true,
                false,
                256.0,
                8,
            )
            .unwrap(),
            "patch",
        );
        let g_qkv = assemble_sim(
            vision_norm_linear_graph(
                d,
                3 * d,
                rows,
                VisionNorm::Layer { gamma: &g1, beta: Some(&b1), eps },
                Projection { q: &qqkv, s: &sqkv_inv, b: Some(&bqkv), inv, off: 0.0 },
                false,
                256.0,
                false,
                8,
            )
            .unwrap(),
            "qkv",
        );
        let g_o = assemble_sim(
            vision_linear_res_graph(
                d,
                d,
                rows,
                Projection { q: &qo, s: &so_inv, b: Some(&bo), inv, off: 0.0 },
                None,
                false,
                256.0,
                false,
                8,
            )
            .unwrap(),
            "o",
        );
        let g_fc1 = assemble_sim(
            vision_norm_linear_graph(
                d,
                f,
                rows,
                VisionNorm::Layer { gamma: &g2, beta: Some(&b2), eps },
                Projection { q: &qf1, s: &sf1_inv, b: Some(&bf1), inv, off: 0.0 },
                false,
                256.0,
                false,
                8,
            )
            .unwrap(),
            "fc1",
        );
        let g_fc2 = assemble_sim(
            vision_linear_res_graph(
                f,
                d,
                rows,
                Projection { q: &qf2, s: &sf2_inv, b: Some(&bf2), inv, off: 0.0 },
                None,
                false,
                256.0,
                false,
                8,
            )
            .unwrap(),
            "fc2",
        );

        // Simulated forward pass.
        let mut patch_in = pixels.clone();
        patch_in.extend_from_slice(&pos);
        let h0 = g_patch.run(&patch_in).unwrap();
        let qkv = g_qkv.run(&h0).unwrap();
        let mut ctx = Vec::with_capacity(rows * d);
        for r in 0..rows {
            ctx.extend_from_slice(&qkv[r * 3 * d + 2 * d..(r + 1) * 3 * d]);
        }
        let mut o_in = ctx;
        o_in.extend_from_slice(&h0);
        let h1 = g_o.run(&o_in).unwrap();
        let f1 = g_fc1.run(&h1).unwrap();
        let mut f2_in = f1;
        f2_in.extend_from_slice(&h1);
        let h2 = g_fc2.run(&f2_in).unwrap();

        // Pure FP64/FP32 reference.
        let mut ref_h2 = Vec::with_capacity(rows * d);
        for r in 0..rows {
            let x_norm: Vec<f64> = pixels[r * k_pix..(r + 1) * k_pix].iter().map(|&v| 2.0 * f64::from(v) - 1.0).collect();
            let mut rh0 = ref_linear_row(&x_norm, &qp, &sp, &bp, d, k_pix);
            for (v, &p) in rh0.iter_mut().zip(&pos[r * d..(r + 1) * d]) {
                *v += p;
            }
            let rln1 = ref_layernorm_row(&rh0, &g1, Some(&b1), eps);
            let rqkv = ref_linear_row(&rln1, &qqkv, &sqkv, &bqkv, 3 * d, d);
            let rctx: Vec<f64> = rqkv[2 * d..3 * d].iter().map(|&v| f64::from(v)).collect();
            let mut rh1 = ref_linear_row(&rctx, &qo, &so, &bo, d, d);
            for (v, &h) in rh1.iter_mut().zip(&rh0) {
                *v += h;
            }
            let rln2 = ref_layernorm_row(&rh1, &g2, Some(&b2), eps);
            let rf1 = ref_linear_row(&rln2, &qf1, &sf1, &bf1, f, d);
            let rf1_f64: Vec<f64> = rf1.iter().map(|&v| f64::from(v)).collect();
            let mut rh2 = ref_linear_row(&rf1_f64, &qf2, &sf2, &bf2, d, f);
            for (v, &h) in rh2.iter_mut().zip(&rh1) {
                *v += h;
            }
            ref_h2.extend(rh2);
        }

        let cos = cosine_sim(&h2, &ref_h2);
        assert!(cos > 0.9995, "chained Step A vision block cos={cos:.6} <= 0.9995");
    }

    #[test]
    fn step_a_talker_head_argmax_matches_fp32_reference() {
        use dxcc_target::m1a_graph::{
            ARGMAX_IDX_LANE, ARGMAX_OUTPUT_CHANNELS, ARGMAX_VAL_LANE, TALKER_SUPPRESS_BIAS, talker_head_argmax_graph,
        };
        use dxcc_target::{LinearData, LinearSpec, Target};

        fn select_ref(
            logits: &[f32],
            seen: &[usize],
            penalty: f32,
            suppress_start: usize,
            eos_id: usize,
            suppress_eos: bool,
        ) -> (usize, f32) {
            let mut work = logits.to_vec();
            if (penalty - 1.0).abs() > 1e-6 {
                let mut applied = vec![false; work.len()];
                for &tok in seen {
                    if tok < work.len() && !applied[tok] {
                        applied[tok] = true;
                        if work[tok] < 0.0 {
                            work[tok] *= penalty;
                        } else {
                            work[tok] /= penalty;
                        }
                    }
                }
            }
            for (i, slot) in work.iter_mut().enumerate().skip(suppress_start) {
                if i != eos_id || suppress_eos {
                    *slot = f32::NEG_INFINITY;
                }
            }
            if suppress_eos && eos_id < work.len() {
                work[eos_id] = f32::NEG_INFINITY;
            }
            let (mut best_idx, mut best_val) = (0usize, work[0]);
            for (i, &v) in work.iter().enumerate().skip(1) {
                if v > best_val {
                    best_val = v;
                    best_idx = i;
                }
            }
            (best_idx, best_val)
        }

        fn pack_input(
            x: &[f32],
            n: usize,
            seen: &[usize],
            penalty: f32,
            suppress_start: usize,
            eos_id: usize,
            suppress_eos: bool,
        ) -> Vec<f32> {
            let mut inp = Vec::with_capacity(x.len() + 3 * n);
            inp.extend_from_slice(x);
            let mut neg_mul = vec![1.0f32; n];
            let mut pos_mul = vec![1.0f32; n];
            if (penalty - 1.0).abs() > 1e-6 {
                let inv_p = 1.0 / penalty;
                for &tok in seen {
                    if tok < n {
                        neg_mul[tok] = penalty;
                        pos_mul[tok] = inv_p;
                    }
                }
            }
            let mut bias = vec![0.0f32; n];
            for slot in &mut bias[suppress_start..] {
                *slot = TALKER_SUPPRESS_BIAS;
            }
            if eos_id < n {
                bias[eos_id] = if suppress_eos { TALKER_SUPPRESS_BIAS } else { 0.0 };
            }
            inp.extend_from_slice(&neg_mul);
            inp.extend_from_slice(&pos_mul);
            inp.extend_from_slice(&bias);
            inp
        }

        let k = 128usize;
        let x: Vec<f32> = (0..k).map(|c| 0.5 + (c % 5) as f32 * 0.1).collect();

        for (n, bits) in [(64usize, 8u8), (256, 8), (320, 8), (256, 6)] {
            let suppress_start = n - 32;
            let eos_id = suppress_start + 8;
            let ctrl_id = suppress_start + 20;
            let a_row = 5usize;
            let b_row = 19usize;

            // Case 1: Positive seen token penalized (/ p), control & EOS suppressed, plus EOS-allowed check.
            {
                let mut q: Vec<i8> = (0..n * k).map(|i| (((i * 11 + 3) % 31) as i8) - 15).collect();
                let mut s: Vec<f32> = (0..n).map(|r| 0.002 + (r % 5) as f32 * 0.0005).collect();
                let mut b: Vec<f32> = vec![-1.0f32; n];
                for c in 0..k {
                    q[a_row * k + c] = 0;
                    q[b_row * k + c] = 0;
                    q[eos_id * k + c] = 0;
                    q[ctrl_id * k + c] = 0;
                }
                s[a_row] = 0.01;
                s[b_row] = 0.01;
                s[eos_id] = 0.01;
                s[ctrl_id] = 0.01;
                b[a_row] = 5.0; // seen: 5.0 / 1.25 = 4.0 < 4.5
                b[b_row] = 4.5; // unseen runner-up wins when EOS suppressed
                b[eos_id] = 10.0; // wins when suppress_eos == false
                b[ctrl_id] = 50.0; // always suppressed

                let spec = LinearSpec { k, n, flat_input: true };
                let data = LinearData { q: &q, scale: &s, bias: &b, inv: 16.0, off: 0.0 };
                let lin_sim = assemble_sim(dxcc_target::m1a::M1a.compile_linear(spec, &data).unwrap(), "t_head_lin");
                let talker_sim = assemble_sim(talker_head_argmax_graph(spec, &data, bits).unwrap(), "t_head_argmax");
                let sim_logits = lin_sim.run(&x).unwrap();

                for suppress_eos in [true, false] {
                    let (ref_idx, ref_val) = select_ref(&sim_logits, &[a_row, a_row], 1.25, suppress_start, eos_id, suppress_eos);
                    let inp = pack_input(&x, n, &[a_row, a_row], 1.25, suppress_start, eos_id, suppress_eos);
                    let out = talker_sim.run(&inp).unwrap();
                    assert_eq!(out.len(), ARGMAX_OUTPUT_CHANNELS);
                    assert_eq!(out[ARGMAX_IDX_LANE], ref_idx as f32, "n={n} bits={bits} suppress_eos={suppress_eos}");
                    assert!(
                        (out[ARGMAX_VAL_LANE] - ref_val).abs() <= 1e-3 * ref_val.abs().max(1.0),
                        "n={n} bits={bits} suppress_eos={suppress_eos}: got {} ref {ref_val}",
                        out[ARGMAX_VAL_LANE]
                    );
                    for (lane, &v) in out.iter().enumerate() {
                        if lane != ARGMAX_VAL_LANE && lane != ARGMAX_IDX_LANE {
                            assert_eq!(v, 0.0, "unexpected non-zero lane {lane}={v}");
                        }
                    }
                }
            }

            // Case 2: Negative seen token penalized (* p, becomes more negative) + lower-index tie breaking.
            {
                let mut q = vec![0i8; n * k];
                let s = vec![0.01f32; n];
                let mut b = vec![-10.0f32; n];
                b[a_row] = -2.0; // seen: -2.0 * 1.25 = -2.5 < -2.2
                b[b_row] = -2.2; // ties with b_row + 10 -> lower index b_row must win
                b[b_row + 10] = -2.2;
                q[0] = 1; // keep weight non-zero

                let spec = LinearSpec { k, n, flat_input: true };
                let data = LinearData { q: &q, scale: &s, bias: &b, inv: 16.0, off: 0.0 };
                let lin_sim = assemble_sim(dxcc_target::m1a::M1a.compile_linear(spec, &data).unwrap(), "t_head_neg_lin");
                let talker_sim = assemble_sim(talker_head_argmax_graph(spec, &data, bits).unwrap(), "t_head_neg_argmax");
                let sim_logits = lin_sim.run(&x).unwrap();

                let (ref_idx, ref_val) = select_ref(&sim_logits, &[a_row], 1.25, suppress_start, eos_id, true);
                assert_eq!(ref_idx, b_row);
                let inp = pack_input(&x, n, &[a_row], 1.25, suppress_start, eos_id, true);
                let out = talker_sim.run(&inp).unwrap();
                assert_eq!(out[ARGMAX_IDX_LANE], b_row as f32, "n={n} bits={bits}: negative penalty + tie break");
                assert!((out[ARGMAX_VAL_LANE] - ref_val).abs() <= 1e-3 * ref_val.abs().max(1.0));
            }
        }
    }

    fn assemble_sim_named(g: dxcc_target::NpuGraph, name: &str, in_name: &str, out_name: &str) -> Graph {
        let logical = |t: &dxcc_target::TensorLayout| match (&t.transpose, t.shape_encoded.as_slice()) {
            (Some(_), [n, h, w, c]) => vec![*n, *c, *h, *w],
            _ => t.shape_encoded.clone(),
        };
        let meta = dxcc_emit::LayerMeta {
            input_name: in_name.into(),
            output_name: out_name.into(),
            input_shape: logical(&g.input),
            output_shape: logical(&g.output),
            op_type: "Gemm".into(),
            node_name: name.into(),
            node_inputs: vec![in_name.into()],
            attrs: Default::default(),
            calib_num: 0,
            calib_method: "minmax".into(),
        };
        let dx = dxcc_emit::assemble_owned(&dxcc_target::m1a::M1a, &meta, g, &dxcc_emit::Profile::own());
        Graph::from_dxnn(&dx).unwrap()
    }

    #[test]
    fn openpilot_driving_prep_matches_fp32_reference() {
        use dxcc_target::m1a_graph::openpilot_driving_prep_graph;

        let graph = assemble_sim_named(openpilot_driving_prep_graph().unwrap(), "driving_prep", "imgs_u8", "imgs");
        assert_eq!(graph.input_name(), "imgs_u8");
        assert_eq!(graph.output_name(), "imgs");
        assert_eq!(graph.input_shape(), &[1, 1024, 256, 3]);
        assert_eq!(graph.output_shape(), &[1, 24, 128, 256]);

        let input: Vec<u8> = (0..24 * 128 * 256).map(|i| ((i * 7 + i / 256) & 0xff) as u8).collect();
        let out_bytes = graph.run_bytes(&input, 1).unwrap();
        assert_eq!(out_bytes.len(), 4 * input.len());

        let mut max_err = 0.0f32;
        for (i, (&u, chunk)) in input.iter().zip(out_bytes.as_chunks::<4>().0).enumerate() {
            let got = f32::from_le_bytes(*chunk);
            let expected = (f32::from(u) - 127.5) / 63.75;
            let err = (got - expected).abs();
            max_err = max_err.max(err);
            assert!(err < 1e-4, "index {i} (u={u}): got {got}, expected {expected}, err {err:.3e}");
        }
        assert!(max_err < 1e-4, "max abs error {max_err:.3e}");
    }

    #[test]
    fn openpilot_monitoring_prep_matches_fp32_reference() {
        use dxcc_target::m1a_graph::openpilot_monitoring_prep_graph;

        let npu = openpilot_monitoring_prep_graph().unwrap();
        let cmds = dxcc_command::decode(&npu.rmap).unwrap();
        assert!(dxcc_target::m1a_check::unverified(&cmds).is_empty());
        let graph = assemble_sim_named(npu, "monitoring_prep", "input_img", "img_s2d");
        assert_eq!(graph.input_name(), "input_img");
        assert_eq!(graph.output_name(), "img_s2d");
        assert_eq!(graph.input_shape(), &[1, 720, 640, 3]);
        assert_eq!(graph.output_shape(), &[1, 16, 240, 360]);

        let mut input = vec![0u8; 960 * 360 * 4];
        for a in 0..960usize {
            for b in 0..360usize {
                for c in 0..4usize {
                    let idx = (a * 360 + b) * 4 + c;
                    input[idx] = ((a * 37 + b * 13 + c * 59 + (a / 4) * 3) & 0xff) as u8;
                }
            }
        }
        input[0] = 0;
        *input.last_mut().unwrap() = 255;

        let out_bytes = graph.run_bytes(&input, 1).unwrap();
        assert_eq!(out_bytes.len(), 4 * input.len());

        let mut max_err = 0.0f32;
        for d in 0..16usize {
            let a_lo = d / 4;
            let c = d % 4;
            for a_hi in 0..240usize {
                let a = 4 * a_hi + a_lo;
                for b in 0..360usize {
                    let u = input[(a * 360 + b) * 4 + c];
                    let expected = f32::from(u) / 255.0;
                    let out_idx = (d * 240 + a_hi) * 360 + b;
                    let got = f32::from_le_bytes(out_bytes[4 * out_idx..4 * out_idx + 4].try_into().unwrap());
                    let err = (got - expected).abs();
                    max_err = max_err.max(err);
                    assert!(err < 1e-4, "(d={d}, a_hi={a_hi}, b={b}, u={u}): got {got}, expected {expected}, err {err:.3e}");
                }
            }
        }
        let first = f32::from_le_bytes(out_bytes[0..4].try_into().unwrap());
        assert_eq!(first, 0.0, "u=0 must map to exact 0.0");
        assert!(max_err < 1e-4, "max abs error {max_err:.3e}");
    }

    #[test]
    fn batched_64x64_linear_matches_single_pixel_bit_exact() {
        use dxcc_target::m1a::M1a;
        use dxcc_target::m1a_graph::{Projection, prefill_projection};
        use dxcc_target::{LinearData, LinearSpec, Target};

        let (k, n) = (64usize, 64usize);
        let q: Vec<i8> = (0..n * k).map(|i| (((i * 29 + 7) % 127) as i8) - 63).collect();
        let s: Vec<f32> = (0..n).map(|r| 0.005 + (r % 11) as f32 * 0.001).collect();
        let b: Vec<f32> = (0..n).map(|r| ((r % 13) as f32 - 6.0) * 0.05).collect();
        let (inv, off) = (16.0f32, -0.25f32);

        let single = assemble_sim(
            M1a.compile_linear(LinearSpec { k, n, flat_input: true }, &LinearData { q: &q, scale: &s, bias: &b, inv, off }).unwrap(),
            "lin64_1px",
        );

        for rows in [32usize, 34, 64] {
            let npu = prefill_projection(k, n, rows, Projection { q: &q, s: &s, b: Some(&b), inv, off }, None).unwrap();
            let cmds = dxcc_command::decode(&npu.rmap).unwrap();
            assert!(dxcc_target::m1a_check::unverified(&cmds).is_empty());
            let lin = cmds.iter().find(|c| c.get(0) == dxcc_target::m1a::CLS_LINEAR).unwrap();
            assert_eq!(lin.get(1), 0x2040_2800, "rows={rows}");
            assert_eq!(lin.get(113), 0x4000_0004, "rows={rows}");

            let batched = assemble_sim_named(npu, "lin64_batched", "x", "y");
            let x_rows: Vec<f32> = (0..rows * k).map(|i| ((i as f32 * 0.17).sin() * 3.0) - 0.1).collect();
            let mut x_nchw = vec![0.0f32; rows * k];
            for r in 0..rows {
                for c in 0..k {
                    x_nchw[c * rows + r] = x_rows[r * k + c];
                }
            }
            let got_nchw = batched.run(&x_nchw).unwrap();
            for r in 0..rows {
                let want = single.run(&x_rows[r * k..(r + 1) * k]).unwrap();
                for c in 0..n {
                    assert_eq!(got_nchw[c * rows + r].to_bits(), want[c].to_bits(), "rows={rows} row={r} ch={c}");
                }
            }
        }
    }

    #[test]
    fn openpilot_monitoring_sigmoid_matches_fp32_reference() {
        use dxcc_target::m1a_graph::{MONITORING_SIGMOID_INPUT_LEN, MONITORING_SIGMOID_OUTPUT_LEN, openpilot_monitoring_sigmoid_graph};

        let graph = assemble_sim_named(openpilot_monitoring_sigmoid_graph().unwrap(), "monitoring_sigmoid", "outputs", "decoded");
        assert_eq!(graph.input_name(), "outputs");
        assert_eq!(graph.output_name(), "decoded");
        assert_eq!(graph.input_shape(), &[1, MONITORING_SIGMOID_INPUT_LEN]);
        assert_eq!(graph.output_shape(), &[1, MONITORING_SIGMOID_OUTPUT_LEN]);

        let mut inputs = vec![0.0f32; MONITORING_SIGMOID_INPUT_LEN];
        for (i, v) in inputs.iter_mut().enumerate() {
            *v = ((i as f32) * 0.37 - 10.0) * 0.5;
        }
        // Exercise steep, mid, zero, and saturated logits on both sides and wheel_on_right.
        let sample_logits = [-80.0f32, -15.0, -3.5, -0.75, 0.0, 0.625, 2.25, 11.5];
        inputs[12..20].copy_from_slice(&sample_logits);
        inputs[32..40].copy_from_slice(&[80.0, 12.0, 4.0, 1.25, -0.125, -1.5, -6.0, -25.0]);
        inputs[40] = -2.75;

        let check_case = |values: &[f32]| {
            let got = graph.run(values).unwrap();
            assert_eq!(got.len(), MONITORING_SIGMOID_OUTPUT_LEN);
            for (i, &actual) in got.iter().enumerate() {
                if (12..20).contains(&i) || (32..=40).contains(&i) {
                    let x = f64::from(values[i].clamp(-80.0, 80.0));
                    let expected = (1.0 / (1.0 + (-x).exp())) as f32;
                    let err = (actual - expected).abs();
                    assert!(err < 1e-4, "sigmoid lane {i} (x={}): got {actual}, expected {expected}, err {err:.3e}", values[i]);
                } else {
                    let expected = values[i];
                    let tol = 1e-4 * expected.abs().max(1.0);
                    let err = (actual - expected).abs();
                    assert!(err <= tol, "pass-through lane {i}: got {actual}, expected {expected}, err {err:.3e}");
                }
            }
        };

        check_case(&inputs);
        inputs[40] = -80.0;
        check_case(&inputs);
        inputs[40] = 80.0;
        check_case(&inputs);
    }

    #[test]
    fn vla_step_a_rmsnorm_padded_720_and_narrow_action_out_matches_fp32_reference() {
        use dxcc_target::m1a_graph::{Projection, RowNorm, vla_norm_linear_rows_graph};

        // SmolVLA expert width D_e = 720 padded to 768 (12 * 64), tested on both wide (N=128)
        // and exact `action_out` narrow geometry (rows=64, N=64, with bias).
        let (logical_d, k_pad, eps) = (720usize, 768usize, 1e-5f32);
        let gamma: Vec<f32> = (0..logical_d).map(|i| 0.75 + (i % 11) as f32 * 0.04).collect();

        for (rows, n_pad) in [(16usize, 128usize), (64usize, 64usize)] {
            let mut x = vec![0.0f32; rows * k_pad];
            for r in 0..rows {
                for c in 0..logical_d {
                    x[r * k_pad + c] = ((r * 23 + c * 7) as f32 * 0.05).cos() * 0.9 + 0.1;
                }
            }
            let mut q = vec![0i8; n_pad * k_pad];
            for r in 0..n_pad {
                for c in 0..logical_d {
                    q[r * k_pad + c] = (((r * 19 + c * 11 + 5) % 63) as i8) - 31;
                }
            }
            let s_w: Vec<f32> = (0..n_pad).map(|r| 0.005 + (r % 9) as f32 * 0.001).collect();
            let b: Vec<f32> = (0..n_pad).map(|r| ((r % 7) as f32 - 3.0) * 0.05).collect();

            let mut ref_out = Vec::with_capacity(rows * n_pad);
            for r in 0..rows {
                let normed = ref_rmsnorm_f64(&x[r * k_pad..(r + 1) * k_pad], &gamma, eps);
                ref_out.extend(vla_ref_linear_row(&normed, &q, &s_w, Some(&b), k_pad, n_pad));
            }

            let inv = 32.0f32;
            let s_inv: Vec<f32> = s_w.iter().map(|&v| v / inv).collect();
            let proj = Projection { q: &q, s: &s_inv, b: Some(&b), inv, off: 0.0 };
            let norm = RowNorm::Rms { gamma: &gamma, logical_d, eps };
            // One plane feeds the linear the INT8 rounding of the normed row (as the host path does),
            // so its reference rounds the same way instead of being held to the FP32 input.
            let mut ref_one = Vec::with_capacity(rows * n_pad);
            for r in 0..rows {
                let normed = ref_rmsnorm_f64(&x[r * k_pad..(r + 1) * k_pad], &gamma, eps);
                let rounded: Vec<f64> =
                    normed.iter().map(|&v| (v * f64::from(inv)).round_ties_even().clamp(-127.0, 127.0) / f64::from(inv)).collect();
                ref_one.extend(vla_ref_linear_row(&rounded, &q, &s_w, Some(&b), k_pad, n_pad));
            }
            for (one_plane, min_cos) in [(false, 0.9999), (true, 0.999)] {
                let g = vla_norm_linear_rows_graph(rows, k_pad, n_pad, Some(norm), proj, one_plane, 256.0, false, 8).unwrap();
                let sim = assemble_sim(g, "vla_rms720_linear");
                let got = sim.run(&x).unwrap();
                assert_eq!(got.len(), rows * n_pad);
                let cos = cosine_sim(&got, if one_plane { &ref_one } else { &ref_out });
                assert!(cos > min_cos, "rows={rows} n={n_pad} one_plane={one_plane}: cos={cos:.6} <= {min_cos}");
            }
        }
    }

    #[test]
    fn vla_step_a_linear_residual_and_trailing_layernorm_matches_fp32_reference() {
        use dxcc_target::m1a_graph::{Projection, RowNorm, vla_linear_residual_rows_graph};

        let (rows, k, d, eps) = (16usize, 128usize, 128usize, 1e-6f32);
        let x: Vec<f32> = (0..rows * k).map(|i| ((i as f32 * 0.19).sin()) * 0.85).collect();
        let res: Vec<f32> = (0..rows * d).map(|i| ((i as f32 * 0.07).cos()) * 0.6 + 0.15).collect();
        let q: Vec<i8> = (0..d * k).map(|i| (((i * 23 + 11) % 63) as i8) - 31).collect();
        let s_w: Vec<f32> = (0..d).map(|r| 0.004 + (r % 8) as f32 * 0.001).collect();
        let b: Vec<f32> = (0..d).map(|r| ((r % 9) as f32 - 4.0) * 0.03).collect();
        let gamma: Vec<f32> = (0..d).map(|i| 0.9 + (i % 7) as f32 * 0.03).collect();
        let beta: Vec<f32> = (0..d).map(|i| ((i % 5) as f32 - 2.0) * 0.06).collect();

        let mut flat_in = Vec::with_capacity(x.len() + res.len());
        flat_in.extend_from_slice(&x);
        flat_in.extend_from_slice(&res);

        let inv = 64.0f32;
        let s_inv: Vec<f32> = s_w.iter().map(|&v| v / inv).collect();
        let proj = Projection { q: &q, s: &s_inv, b: Some(&b), inv, off: 0.0 };

        // Part A: plain linear + bias + residual (`*_o`, `*_down`).
        let mut ref_plain = Vec::with_capacity(rows * d);
        for r in 0..rows {
            let x64: Vec<f64> = x[r * k..(r + 1) * k].iter().map(|&v| f64::from(v)).collect();
            let lin = vla_ref_linear_row(&x64, &q, &s_w, Some(&b), k, d);
            for (c, v) in lin.into_iter().enumerate() {
                ref_plain.push(v + res[r * d + c]);
            }
        }
        for (one_plane, min_cos) in [(false, 0.9999), (true, 0.999)] {
            let g = vla_linear_residual_rows_graph(rows, k, d, proj, None, one_plane, 256.0, false, 8).unwrap();
            let sim = assemble_sim(g, "vla_lin_res");
            let got = sim.run(&flat_in).unwrap();
            let cos = cosine_sim(&got, &ref_plain);
            assert!(cos > min_cos, "lin_res one_plane={one_plane}: cos={cos:.6} <= {min_cos}");
        }

        // Part B: linear + bias + residual + trailing LayerNorm (`vision_11_down` + `vision_final_norm`).
        let mut ref_ln = Vec::with_capacity(rows * d);
        for r in 0..rows {
            let normed = ref_layernorm(&ref_plain[r * d..(r + 1) * d], &gamma, Some(&beta), eps);
            ref_ln.extend(normed.into_iter().map(|v| v as f32));
        }
        let trailing = RowNorm::Layer { gamma: &gamma, beta: Some(&beta), eps };
        let g = vla_linear_residual_rows_graph(rows, k, d, proj, Some(trailing), false, 256.0, false, 8).unwrap();
        let sim = assemble_sim(g, "vla_lin_res_ln");
        let got = sim.run(&flat_in).unwrap();
        let cos = cosine_sim(&got, &ref_ln);
        assert!(cos > 0.9998, "lin_res_ln cos={cos:.6} <= 0.9998");
    }

    #[test]
    fn vla_step_a_norm_ffn_residual_matches_fp32_reference() {
        use dxcc_target::m1a_graph::{Pwl, RowNorm, VlaFfnRows, vla_norm_ffn_residual_rows_graph};

        // Smooth piecewise-linear leaky-ReLU-like activation to verify exact FFN datapath.
        let act = Pwl {
            breaks: [-7., -6., -5., -4., -3., -2., -1., 0., 1., 2., 3., 4., 5., 6., 7.],
            slope: [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            icpt: [0.0; 16],
        };

        // Part A: gated SwiGLU-style FFN with padded RMSNorm (logical_d = 120, d_pad = 128),
        // multi-chunk FFN (f = 256, chunk = 128), and residual add.
        let (rows, logical_d, d_pad, f, eps) = (4usize, 120usize, 128usize, 256usize, 1e-5f32);
        let mut x = vec![0.0f32; rows * d_pad];
        for r in 0..rows {
            for c in 0..logical_d {
                x[r * d_pad + c] = ((r * 19 + c * 5) as f32 * 0.09).sin() * 0.8;
            }
        }
        let gamma: Vec<f32> = (0..logical_d).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect();
        let mut q_up = vec![0i8; 2 * f * d_pad];
        for r in 0..2 * f {
            for c in 0..logical_d {
                q_up[r * d_pad + c] = (((r * 13 + c * 7 + 3) % 63) as i8) - 31;
            }
        }
        let s_up_w: Vec<f32> = (0..2 * f).map(|r| 0.004 + (r % 5) as f32 * 0.001).collect();
        let mut q_down = vec![0i8; d_pad * f];
        for r in 0..logical_d {
            for c in 0..f {
                q_down[r * f + c] = (((r * 17 + c * 9 + 1) % 63) as i8) - 31;
            }
        }
        let s_down_w: Vec<f32> = (0..d_pad).map(|r| if r < logical_d { 0.003 + (r % 6) as f32 * 0.001 } else { 0.0 }).collect();

        let mut ref_gated = Vec::with_capacity(rows * d_pad);
        for r in 0..rows {
            let normed = ref_rmsnorm_f64(&x[r * d_pad..(r + 1) * d_pad], &gamma, eps);
            let gu = vla_ref_linear_row(&normed, &q_up, &s_up_w, None, d_pad, 2 * f);
            let prod: Vec<f64> = (0..f).map(|i| eval_pwl(&act, f64::from(gu[i])) * f64::from(gu[f + i])).collect();
            let down = vla_ref_linear_row(&prod, &q_down, &s_down_w, None, f, d_pad);
            for (c, v) in down.into_iter().enumerate() {
                ref_gated.push(v + x[r * d_pad + c]);
            }
        }

        let (inv_in, inv_down) = (32.0f32, 16.0f32);
        let s_up_inv: Vec<f32> = s_up_w.iter().map(|&v| v / inv_in).collect();
        let s_down_inv: Vec<f32> = s_down_w.iter().map(|&v| v / inv_down).collect();
        let cfg = VlaFfnRows {
            d_pad,
            f,
            rows,
            chunk: 128,
            pre_norm: RowNorm::Rms { gamma: &gamma, logical_d, eps },
            trailing_norm: None,
            gated: true,
            act: &act,
            plane_k: 256.0,
            inv_in,
            inv_down,
            q_up: &q_up,
            s_up: &s_up_inv,
            b_up: None,
            q_down: &q_down,
            s_down: &s_down_inv,
            b_down: None,
            one_plane_in: false,
            one_plane_down: false,
            fast_rsqrt: false,
            wbits: [8, 8],
        };
        let sim = assemble_sim(vla_norm_ffn_residual_rows_graph(&cfg).unwrap(), "vla_ffn_gated");
        let got = sim.run(&x).unwrap();
        let cos = cosine_sim(&got, &ref_gated);
        assert!(cos > 0.9995, "gated ffn cos={cos:.6} <= 0.9995");

        // Part B: non-gated vision MLP with LayerNorm, biases, residual, and trailing vision_final_norm.
        let (rows, d, f, eps) = (4usize, 128usize, 128usize, 1e-6f32);
        let xv: Vec<f32> = (0..rows * d).map(|i| ((i as f32 * 0.23).cos()) * 0.9 + 0.2).collect();
        let g1: Vec<f32> = (0..d).map(|i| 0.85 + (i % 5) as f32 * 0.04).collect();
        let b1: Vec<f32> = (0..d).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
        let g2: Vec<f32> = (0..d).map(|i| 1.1 - (i % 6) as f32 * 0.03).collect();
        let b2: Vec<f32> = (0..d).map(|i| ((i % 9) as f32 - 4.0) * 0.04).collect();
        let qv_up: Vec<i8> = (0..f * d).map(|i| (((i * 11 + 5) % 63) as i8) - 31).collect();
        let sv_up_w: Vec<f32> = (0..f).map(|r| 0.005 + (r % 4) as f32 * 0.001).collect();
        let bv_up: Vec<f32> = (0..f).map(|r| ((r % 11) as f32 - 5.0) * 0.03).collect();
        let qv_dn: Vec<i8> = (0..d * f).map(|i| (((i * 13 + 7) % 63) as i8) - 31).collect();
        let sv_dn_w: Vec<f32> = (0..d).map(|r| 0.004 + (r % 5) as f32 * 0.001).collect();
        let bv_dn: Vec<f32> = (0..d).map(|r| ((r % 13) as f32 - 6.0) * 0.02).collect();

        let mut ref_vis = Vec::with_capacity(rows * d);
        for r in 0..rows {
            let normed = ref_layernorm(&xv[r * d..(r + 1) * d], &g1, Some(&b1), eps);
            let up = vla_ref_linear_row(&normed, &qv_up, &sv_up_w, Some(&bv_up), d, f);
            let act_out: Vec<f64> = up.iter().map(|&v| eval_pwl(&act, f64::from(v))).collect();
            let down = vla_ref_linear_row(&act_out, &qv_dn, &sv_dn_w, Some(&bv_dn), f, d);
            let sum: Vec<f32> = down.iter().enumerate().map(|(c, &v)| v + xv[r * d + c]).collect();
            let post = ref_layernorm(&sum, &g2, Some(&b2), eps);
            ref_vis.extend(post.into_iter().map(|v| v as f32));
        }

        let sv_up_inv: Vec<f32> = sv_up_w.iter().map(|&v| v / inv_in).collect();
        let sv_dn_inv: Vec<f32> = sv_dn_w.iter().map(|&v| v / inv_down).collect();
        let vcfg = VlaFfnRows {
            d_pad: d,
            f,
            rows,
            chunk: 128,
            pre_norm: RowNorm::Layer { gamma: &g1, beta: Some(&b1), eps },
            trailing_norm: Some(RowNorm::Layer { gamma: &g2, beta: Some(&b2), eps }),
            gated: false,
            act: &act,
            plane_k: 256.0,
            inv_in,
            inv_down,
            q_up: &qv_up,
            s_up: &sv_up_inv,
            b_up: Some(&bv_up),
            q_down: &qv_dn,
            s_down: &sv_dn_inv,
            b_down: Some(&bv_dn),
            one_plane_in: false,
            one_plane_down: false,
            fast_rsqrt: false,
            wbits: [8, 8],
        };
        let sim = assemble_sim(vla_norm_ffn_residual_rows_graph(&vcfg).unwrap(), "vla_ffn_vision");
        let got = sim.run(&xv).unwrap();
        let cos = cosine_sim(&got, &ref_vis);
        assert!(cos > 0.9995, "vision ffn + trailing LN cos={cos:.6} <= 0.9995");
    }

    #[test]
    fn vla_step_a_state_proj_matches_fp32_reference() {
        use dxcc_target::m1a_graph::{Projection, vla_state_proj_graph};

        let (state_dim, k_pad, n_pad) = (6usize, 64usize, 128usize);
        let mean = [0.25f32, -0.5, 1.0, 0.125, -0.75, 0.5];
        let divisor = [1.5f32, 2.0, 0.5, 4.0, 1.25, 2.5];
        // Put non-zero sentinel values in padded lanes 6..64 to confirm on-device zeroing.
        let mut raw_state = vec![99.0f32; k_pad];
        raw_state[..state_dim].copy_from_slice(&[0.75, 0.25, 0.6, -0.5, 0.5, -1.0]);
        let q: Vec<i8> = (0..n_pad * k_pad).map(|i| (((i * 19 + 5) % 63) as i8) - 31).collect();
        let s_w: Vec<f32> = (0..n_pad).map(|r| 0.01 + (r % 7) as f32 * 0.002).collect();
        let b: Vec<f32> = (0..n_pad).map(|r| ((r % 11) as f32 - 5.0) * 0.04).collect();

        let normed: Vec<f64> = (0..state_dim).map(|i| (f64::from(raw_state[i]) - f64::from(mean[i])) / f64::from(divisor[i])).collect();
        let ref_out = vla_ref_linear_row(&normed, &q, &s_w, Some(&b), k_pad, n_pad);

        let inv = 32.0f32;
        let s_inv: Vec<f32> = s_w.iter().map(|&v| v / inv).collect();
        let proj = Projection { q: &q, s: &s_inv, b: Some(&b), inv, off: 0.0 };
        for (one_plane, min_cos) in [(false, 0.9999), (true, 0.999)] {
            let g = vla_state_proj_graph(k_pad, n_pad, &mean, &divisor, proj, one_plane, 256.0, 8).unwrap();
            let sim = assemble_sim(g, "vla_state_proj");
            let got = sim.run(&raw_state).unwrap();
            assert_eq!(got.len(), n_pad);
            let cos = cosine_sim(&got, &ref_out);
            assert!(cos > min_cos, "state_proj one_plane={one_plane}: cos={cos:.6} <= {min_cos}");
        }
    }

    #[test]
    fn vla_step_a_embed_row_960_with_text_gain_matches_fp32_reference() {
        use dxcc_target::m1a_graph::{embed_row_graph, encode_embed_row_2plane};

        let d = 960usize;
        let text_gain = (d as f32).sqrt();
        let mut graph = assemble_sim(embed_row_graph(d).unwrap(), "vla_embed_960");
        let dummy = [0.0f32; 64];
        // Simulate BF16-rounded token embedding row scaled by SmolVLA text_gain.
        let row: Vec<f32> = (0..d)
            .map(|i| {
                let raw = ((i as f32 * 0.09).sin() * 0.08) + ((i % 13) as f32 - 6.0) * 0.005;
                let bf16 = f32::from_bits(raw.to_bits() & 0xFFFF_0000);
                bf16 * text_gain
            })
            .collect();
        let encoded = encode_embed_row_2plane(&row).unwrap();
        graph.bind_weights(&encoded).unwrap();
        let got = graph.run(&dummy).unwrap();
        assert_eq!(got.len(), d);
        let err = rel_l2(&got, &row);
        assert!(err < 3e-4, "vla embed 960 rel L2 error too large: {err:.3e}");
    }
}
