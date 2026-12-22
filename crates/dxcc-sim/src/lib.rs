// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

//! Execute a documented M1A_4K command stream on the host with one input and one FP32 output.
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
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

use dxcc_command::COMMAND_BYTES;
use dxcc_container::Dxnn;
use dxcc_target::m1a::LANES;

use decode::{Kind, Limits, Step};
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

/// A checked DXNN graph with one FP32, INT8 or UINT8 image input and one logical FP32 output.
pub struct Graph {
    name: String,
    input: Io,
    output: Io,
    input_bytes: usize,
    output_bytes: usize,
    weights: Vec<u8>,
    steps: Vec<Step>,
}

/// Byte order of an INT8 input frame. It has no effect on FP32 inputs and UINT8 images.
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
        let m = Metadata::read(file)?;
        let commands = dxcc_command::decode(m.rmap).map_err(|e| Error::Command {
            command: m.rmap.len() / COMMAND_BYTES,
            word: m.rmap.len() % COMMAND_BYTES / 4,
            reason: e.to_string(),
        })?;
        if commands.is_empty() || m.commands != commands.len() {
            return Err(Error::Format("rmap length disagrees with the declared command count or is empty".into()));
        }
        let limits = Limits { input: m.input_bytes, input_kind: m.input.kind, output: m.output_bytes, weights: m.weight.len() };
        let steps = commands.iter().enumerate().map(|(i, cmd)| decode::decode(i, cmd, limits)).collect::<Result<_>>()?;
        Ok(Self {
            name: m.graph,
            input: m.input,
            output: m.output,
            input_bytes: m.input_bytes,
            output_bytes: m.output_bytes,
            weights: m.weight.to_vec(),
            steps,
        })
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

    pub fn input_shape(&self) -> &[usize] {
        &self.input.shape
    }

    pub fn output_shape(&self) -> &[usize] {
        &self.output.shape
    }

    pub fn input_name(&self) -> &str {
        &self.input.name
    }

    pub fn output_name(&self) -> &str {
        &self.output.name
    }

    pub fn coverage(&self) -> Coverage {
        let mut coverage =
            Coverage { commands: self.steps.len(), kinds: BTreeMap::new(), weight_fetches: BTreeMap::new(), fields: BTreeMap::new() };
        for step in &self.steps {
            *coverage.kinds.entry(step.kind).or_default() += 1;
            coverage.fields.entry(step.kind).or_default().extend(&step.fields);
            if step.kind != "multiply-constant" {
                for f in &step.fetches {
                    *coverage.weight_fetches.entry(f.bits).or_default() += 1;
                }
            }
        }
        coverage
    }

    /// Run one FP32 frame in logical shape order. Use [`Self::run_bytes`] for INT8 codes and UINT8 images.
    pub fn run(&self, input: &[f32]) -> Result<Vec<f32>> {
        if self.input.kind == Kind::I8 {
            return Err(Error::Input("FORMATTED INT8 input takes INT8 codes (Graph::run_bytes)".into()));
        }
        if self.input.kind == Kind::U8 {
            return Err(Error::Input("a UINT8 image input takes bytes (Graph::run_bytes)".into()));
        }
        if input.len() != self.input.elements() {
            return Err(Error::Input(format!(
                "got {} FP32 inputs, expected {} for shape {:?}",
                input.len(),
                self.input.elements(),
                self.input.shape
            )));
        }
        if let Some(i) = input.iter().position(|v| !v.is_finite()) {
            return Err(Error::Input(format!("input value {i} is not finite")));
        }
        self.execute_f32(input)
    }

    /// True if the graph takes INT8 codes, whose byte order [`InputOrder`] describes.
    pub fn takes_int8(&self) -> bool {
        self.input.kind == Kind::I8
    }

    /// Run concatenated frames in logical shape order, unpadded little-endian FP32, INT8 codes or
    /// UINT8 `[H][W][3]` images according to the graph, and return logical little-endian FP32 output frames.
    pub fn run_bytes(&self, input: &[u8], frames: usize) -> Result<Vec<u8>> {
        self.run_bytes_in(input, frames, InputOrder::Logical)
    }

    /// As [`Self::run_bytes`], with INT8 frames in the given byte order.
    pub fn run_bytes_in(&self, input: &[u8], frames: usize, order: InputOrder) -> Result<Vec<u8>> {
        let int8 = self.takes_int8();
        let one = match order {
            InputOrder::Blocked if int8 => self.input.size,
            _ => self.input.elements() * if self.input.kind == Kind::F32 { 4 } else { 1 },
        };
        if frames == 0 || one.checked_mul(frames) != Some(input.len()) {
            let order = if int8 { format!(" in {order:?} order") } else { String::new() };
            return Err(Error::Input(format!(
                "got {} input bytes, expected {frames} positive frame(s) of {one} bytes each{order}",
                input.len()
            )));
        }
        if int8 && order == InputOrder::Logical && !self.input.channels.is_multiple_of(LANES) {
            return Err(Error::Input(format!(
                "logical INT8 input has no codes for the padding after channel {}, use blocked order",
                self.input.channels
            )));
        }
        let mut output = Vec::new();
        for frame in input.chunks_exact(one) {
            let values = match (self.input.kind, order) {
                (Kind::I8, InputOrder::Logical) => self.execute(&self.input.block(frame))?,
                (Kind::I8 | Kind::U8, _) => self.execute(frame)?,
                _ => {
                    let input: Vec<f32> = frame.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
                    self.run(&input)?
                }
            };
            output.extend(values.into_iter().flat_map(f32::to_le_bytes));
        }
        Ok(output)
    }
}
