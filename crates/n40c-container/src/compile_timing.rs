// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Optional process-wide counters for a single CLI build. Worker durations are summed.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

#[derive(Clone, Copy)]
pub enum Stage {
    Checkpoint,
    ReadCodes,
    DecodeCodes,
    Quantize,
    TilePack,
    Emit,
    ProgramCheck,
    Serialize,
    Checksums,
    Compression,
    ReadPack,
    Decompression,
    Simulation,
    PackAssembly,
    WritePack,
    Calibration,
}

const STAGES: [&str; 16] = [
    "safetensors",
    "read codes",
    "decode codes",
    "quantize",
    "tile packing",
    "instruction and metadata emission",
    "projection checks",
    "N40 serialization",
    "checksums",
    "compression",
    "read pack",
    "decompression",
    "simulation",
    "pack assembly",
    "write pack",
    "calibration",
];

static ENABLED: AtomicBool = AtomicBool::new(false);
static NANOS: [AtomicU64; STAGES.len()] = [const { AtomicU64::new(0) }; STAGES.len()];
static BYTES: [AtomicU64; STAGES.len()] = [const { AtomicU64::new(0) }; STAGES.len()];

pub fn enable() {
    ENABLED.store(true, Relaxed);
}

impl Stage {
    #[inline]
    pub fn start(self) -> Sample {
        Sample {
            stage: self,
            start: ENABLED.load(Relaxed).then(Instant::now),
        }
    }
}

pub struct Sample {
    stage: Stage,
    start: Option<Instant>,
}

impl Sample {
    #[inline]
    pub fn finish_with(self, bytes: impl FnOnce() -> usize) {
        if self.start.is_some() {
            self.finish(bytes());
        }
    }

    #[inline]
    pub fn finish(self, bytes: usize) {
        if let Some(start) = self.start {
            let index = self.stage as usize;
            NANOS[index].fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
            BYTES[index].fetch_add(bytes as u64, Relaxed);
        }
    }
}

pub fn report(wall: std::time::Duration) {
    eprintln!("Build timings (summed worker seconds, bytes processed, stages can overlap)");
    for (index, name) in STAGES.iter().enumerate() {
        let seconds = NANOS[index].load(Relaxed) as f64 / 1e9;
        let bytes = BYTES[index].load(Relaxed);
        eprintln!("  {name:<34} {seconds:>10.3} s {bytes:>15} bytes");
    }
    eprintln!(
        "  wall time                          {:>10.3} s",
        wall.as_secs_f64()
    );
}
