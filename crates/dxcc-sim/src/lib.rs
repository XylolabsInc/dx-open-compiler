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
}
