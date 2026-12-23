// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

//! Approximate serial latency for one frame on one DX-M1 core.

use crate::Graph;
use crate::decode::Compute;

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
    /// DX-M1 silicon (2026-12-21): 0.913 µs per command, the slowest of the DRAM stream, the
    /// weight-row feed and the MAC arrays, device tensor DMA, and 53.9 µs per synchronous call.
    #[default]
    Silicon,
    /// The earlier linear fit to FFN and projection timings (4.861 µs per command, 74.2 µs per call).
    Legacy,
}

/// Cost of one command (`w1-cmd`: chains of 4 to 258 small commands, device time
/// -2.08 + 0.913 x commands µs, R² 1.0000).
pub const COMMAND_US: f64 = 0.913;
/// Weight and prefix bytes per µs from DRAM on one core (41.9 GB per second, `w2b`).
pub const DRAM_BYTES_PER_US: f64 = 41_900.0;
/// Weight codes per µs through the weight-row feed: 0.92 rows of 64 weights per cycle at 1 GHz (`w2b`, `w3a`).
pub const ROW_CODES_PER_US: f64 = 0.92 * 64.0 * 1000.0;
/// Padded MACs per µs, fitted (2,800 per cycle at 1 GHz; linear layers reach 1,891 and the best
/// measured convolution 2,396 of the 4,096 the arrays hold).
pub const MACS_PER_US: f64 = 2800.0 * 1000.0;
/// Device tensor loads and stores, fitted: µs per byte (about 37.5 GB per second).
pub const TENSOR_US_PER_BYTE: f64 = 2.668e-5;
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

    /// Estimate approximate device time and additional host/DMA time for one serial submission,
    /// with the silicon calibration.
    pub fn approximate_latency(&self) -> ApproximateLatency {
        self.approximate_latency_with(Calibration::Silicon)
    }

    pub fn approximate_latency_with(&self, calibration: Calibration) -> ApproximateLatency {
        let work = self.work();
        match calibration {
            Calibration::Silicon => {
                let stream = (work.weight_bytes as f64 / DRAM_BYTES_PER_US)
                    .max(work.weight_codes as f64 / ROW_CODES_PER_US)
                    .max(work.macs as f64 / MACS_PER_US);
                ApproximateLatency {
                    npu_us: COMMAND_US * work.commands as f64 + stream + TENSOR_US_PER_BYTE * work.device_tensor_bytes as f64,
                    host_dma_us: CALL_US + INPUT_US_PER_BYTE * work.input_bytes as f64 + OUTPUT_US_PER_BYTE * work.output_bytes as f64,
                }
            }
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
