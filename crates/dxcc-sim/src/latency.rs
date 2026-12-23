// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

//! Approximate serial latency for one frame on one DX-M1 core.

use crate::decode::{Compute, Step};
use crate::{Graph, Program};
use dxcc_target::m1a::LANES;

/// Work counts for one frame. DMA counts include padded bytes and repeated transfers.
#[derive(Clone, Copy, Debug, Default)]
pub struct Work {
    pub commands: usize,
    pub weight_bytes: usize,
    pub weight_codes: usize,
    pub macs: u64,
    pub device_tensor_bytes: usize,
    /// Aligned host input and output bytes, and their sum.
    pub input_bytes: usize,
    pub output_bytes: usize,
    pub host_bytes: usize,
}

/// Which constants [`Graph::approximate_latency_with`] uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Calibration {
    /// DX-M1 silicon (2026-12-21 and 2026-12-23): per command, an issue cost plus the slower of its
    /// DMA and its passes over the weights, and 53.9 µs per synchronous call.
    #[default]
    Silicon,
    /// The earlier linear fit to FFN and projection timings (4.861 µs per command, 74.2 µs per call).
    Legacy,
}

/// Issue cost of a command, and of the short vector and SRAM copy commands.
pub const ISSUE_US: f64 = 0.70;
pub const SRAM_ISSUE_US: f64 = 0.088;
/// Time to feed one row of 64 weights to the arrays (0.91 rows per cycle at 1 GHz).
pub const ROW_US: f64 = 1.10e-3;
/// Extra time per row when a layer has `WIDE_ROWS` or more weights per output.
pub const WIDE_ROW_US: f64 = 0.39e-3;
pub const WIDE_ROWS: usize = 7_680;
/// Output pixels that one PE computes per pass over the weights.
pub const PASS_PIXELS: usize = 32;
/// Bytes per µs that the core's DMA reads and writes, and its cost per segment.
pub const READ_BYTES_PER_US: f64 = 42_800.0;
pub const WRITE_BYTES_PER_US: f64 = 28_400.0;
pub const SEGMENT_US: f64 = 0.061;
/// Synchronous call overhead outside `inf_time` on the ABI-3 path, driver 3.2.2 (`w6-dispatch`).
pub const CALL_US: f64 = 53.9;
/// Marginal host input and output cost per byte of small transfers (`w6-dispatch`: 3.48 and 2.31 GB per second).
pub const INPUT_US_PER_BYTE: f64 = 1.0 / 3480.0;
pub const OUTPUT_US_PER_BYTE: f64 = 1.0 / 2310.0;
/// Per-command charge of the legacy fit.
pub const LEGACY_COMMAND_US: f64 = 4.860_983;

/// Approximate times in microseconds for one frame and one submission.
#[derive(Clone, Copy, Debug)]
pub struct ApproximateLatency {
    pub npu_us: f64,
    pub host_dma_us: f64,
}

impl ApproximateLatency {
    pub fn serial_us(self) -> f64 {
        self.npu_us + self.host_dma_us
    }
}

impl Graph {
    pub fn work(&self) -> Work {
        let input_bytes = self.inputs.iter().map(|io| io.size).sum();
        let output_bytes = self.outputs.iter().map(|io| io.size).sum();
        self.program.work(input_bytes, output_bytes)
    }

    /// Estimate approximate device time and additional host/DMA time for one serial submission,
    /// with the silicon calibration.
    pub fn approximate_latency(&self) -> ApproximateLatency {
        self.approximate_latency_with(Calibration::Silicon)
    }

    pub fn approximate_latency_with(&self, calibration: Calibration) -> ApproximateLatency {
        self.program.estimate(self.work(), calibration)
    }
}

impl Program {
    /// Estimate serial latency with the silicon calibration. The host estimate uses the full region sizes.
    pub fn approximate_latency(&self) -> ApproximateLatency {
        self.estimate(self.work(self.limits.input, self.limits.output), Calibration::Silicon)
    }

    fn work(&self, input_bytes: usize, output_bytes: usize) -> Work {
        let mut work = Work { input_bytes, output_bytes, host_bytes: input_bytes + output_bytes, ..Work::default() };
        for step in &self.steps {
            work.commands += 1;
            work.device_tensor_bytes += step.loads.iter().chain(&step.stores).map(|t| t.total()).sum::<usize>();
            for f in &step.fetches {
                work.weight_bytes += f.len;
                if !f.float {
                    work.weight_codes += f.len * 8 / usize::from(f.bits);
                }
            }
            work.weight_bytes += step.prefixes.iter().map(|p| 2 * p.count * p.len).sum::<usize>();
            if let Compute::Dot(dot) = &step.compute {
                work.macs += dot.pes.iter().map(|p| p.pixels() as u64 * p.outputs as u64 * p.weight_rows() as u64).sum::<u64>();
            }
        }
        work
    }

    fn estimate(&self, work: Work, calibration: Calibration) -> ApproximateLatency {
        match calibration {
            Calibration::Silicon => ApproximateLatency {
                npu_us: self.steps.iter().map(step_us).sum(),
                host_dma_us: CALL_US + INPUT_US_PER_BYTE * work.input_bytes as f64 + OUTPUT_US_PER_BYTE * work.output_bytes as f64,
            },
            Calibration::Legacy => ApproximateLatency {
                npu_us: 115.885_108
                    + LEGACY_COMMAND_US * work.commands as f64
                    + 8.096_719e-6 * work.weight_bytes as f64
                    + 3.870_303e-6 * work.weight_codes as f64
                    + 0.554_024e-6 * work.macs as f64,
                host_dma_us: 74.168_110 + 0.000_355_950_33 * work.host_bytes as f64,
            },
        }
    }
}

/// NPU time of one command. Both PEs share the first pass over their weights. For more output pixels
/// than one pass holds, each PE goes over its weights again and the slower one counts.
fn step_us(step: &Step) -> f64 {
    let read = step.loads.iter().map(|t| t.total()).sum::<usize>()
        + step.fetches.iter().map(|f| f.len).sum::<usize>()
        + step.prefixes.iter().map(|p| 2 * p.count * p.len).sum::<usize>();
    let written: usize = step.stores.iter().map(|t| t.total()).sum();
    let segments: usize = step.loads.iter().chain(&step.stores).map(|t| t.count).sum();
    let dma = read as f64 / READ_BYTES_PER_US + written as f64 / WRITE_BYTES_PER_US + SEGMENT_US * segments as f64;
    let (mut first, mut repeats, mut wide) = (0, 0, 0);
    if let Compute::Dot(dot) = &step.compute {
        for pe in &dot.pes {
            let rows = pe.outputs.div_ceil(LANES) * pe.weight_rows();
            first += rows;
            repeats = repeats.max(rows * (pe.pixels().div_ceil(PASS_PIXELS) - 1));
            if pe.weight_rows() >= WIDE_ROWS {
                wide += rows;
            }
        }
    }
    let issue = if matches!(step.kind, "sram-alu" | "copy-sram") { SRAM_ISSUE_US } else { ISSUE_US };
    issue + dma.max(ROW_US * (first + repeats) as f64) + WIDE_ROW_US * wide as f64
}
