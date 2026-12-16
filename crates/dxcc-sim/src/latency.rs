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
    pub host_bytes: usize,
}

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
        let mut work = Work { host_bytes: self.input.size + self.output.size, ..Work::default() };
        for step in &self.steps {
            work.commands += 1;
            work.device_tensor_bytes += step.loads.iter().chain(&step.stores).map(|t| t.total()).sum::<usize>();
            for f in &step.fetches {
                work.weight_bytes += f.len;
                if step.kind != "multiply-constant" {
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

    /// Estimate approximate device time and additional host/DMA time for one serial submission.
    pub fn approximate_latency(&self) -> ApproximateLatency {
        let work = self.work();
        ApproximateLatency {
            npu_us: 115.885_108
                + 4.860_983 * work.commands as f64
                + 8.096_719e-6 * work.weight_bytes as f64
                + 3.870_303e-6 * work.weight_codes as f64
                + 0.554_024e-6 * work.macs as f64,
            host_dma_us: 74.168_110 + 0.000_355_950_33 * work.host_bytes as f64,
        }
    }
}
