// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Approximate nominal latency model for PCIe NPU card and Chrome Trace / Perfetto
//! JSON timeline exporter.
//!
//! All timing figures produced by this module are **uncalibrated nominal** estimates derived from
//! a 1.0 GHz architectural simulator model; they are not measured on hardware or cycle-accurate.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::SimError;

/// Explicit disclaimer embedded into every serialized latency estimate and trace.
pub const APPROXIMATE_LATENCY_NOTICE: &str =
    "Uncalibrated approximate latency estimate from a nominal 1 GHz simulator model; not measured on hardware.";

/// Nominal simulator timing parameters (1.0 GHz architectural model, approximate).
///
/// Defaults are uncalibrated round rates derived directly from ISA tile and bus widths at 1.0 GHz
/// (64 B/cycle DDR, 256 B/cycle SRAM, 64 cycles per 64x64 MAC tile, 1 cycle per scalar/barrier/
/// overhead step, zero fixed host launch overhead).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatencyCalibration {
    /// Fixed launch + doorbell + epilogue overhead (warm, single-core), in microseconds.
    pub launch_warm_single_us: f64,
    /// Fixed launch + doorbell + bootstrap overhead (cold, single-core), in microseconds.
    pub launch_cold_single_us: f64,
    /// Fixed launch + doorbell + cluster kick overhead (warm, Global4), in microseconds.
    pub launch_warm_global4_us: f64,
    /// Fixed launch + doorbell + 4-core IMEM bootstrap overhead (cold, Global4), in microseconds.
    pub launch_cold_global4_us: f64,
    /// Fixed launch + dual-cluster kick overhead (warm, Global8), in microseconds.
    pub launch_warm_global8_us: f64,
    /// Fixed launch + dual-cluster IMEM bootstrap overhead (cold, Global8), in microseconds.
    pub launch_cold_global8_us: f64,
    /// Nominal per-core DDR read rate in bytes per microsecond (`64,000 B/us` = 64 B/cycle @ 1 GHz).
    pub ddr_read_bytes_per_us: f64,
    /// Nominal aggregate multi-core DDR read cap in bytes per microsecond (`64,000 B/us`).
    pub ddr_read_aggregate_cap_bytes_per_us: f64,
    /// Nominal DDR write rate in bytes per microsecond (`64,000 B/us` = 64 B/cycle @ 1 GHz).
    pub ddr_write_bytes_per_us: f64,
    /// Nominal on-chip SRAM-to-SRAM DMA rate in bytes per microsecond (`256,000 B/us` = 256 B/cycle @ 1 GHz).
    pub sram_dma_bytes_per_us: f64,
    /// Per-DMA-command setup cost in microseconds (`0.001 us` = 1 cycle @ 1 GHz).
    pub dma_cmd_overhead_us: f64,
    /// Nominal compute cost per `64x64` MAC tile pass in microseconds (`0.064 us` = 64 cycles @ 1 GHz).
    pub mac_tile_64x64_us: f64,
    /// Post-MAC requantization / PWL LUT cost per 64-channel output vector in microseconds.
    pub mac_post_vector_us: f64,
    /// Base VEC engine cost per 64-channel output pixel in microseconds.
    pub vec_pixel_us: f64,
    /// Additional VEC depthwise/pool cost per kernel tap per pixel in microseconds.
    pub vec_tap_us: f64,
    /// SFU operation cost per 64-byte tile in microseconds.
    pub sfu_tile_us: f64,
    /// Scalar instruction cost (ALU / MOV / branch) in microseconds.
    pub scalar_inst_us: f64,
    /// Intra-cluster `0x70` barrier overhead in microseconds.
    pub intra_cluster_barrier_us: f64,
    /// Inter-cluster `0x0410` barrier overhead in microseconds.
    pub inter_cluster_barrier_us: f64,
}

impl Default for LatencyCalibration {
    fn default() -> Self {
        Self {
            launch_warm_single_us: 0.0,
            launch_cold_single_us: 0.0,
            launch_warm_global4_us: 0.0,
            launch_cold_global4_us: 0.0,
            launch_warm_global8_us: 0.0,
            launch_cold_global8_us: 0.0,
            ddr_read_bytes_per_us: 64_000.0,
            ddr_read_aggregate_cap_bytes_per_us: 64_000.0,
            ddr_write_bytes_per_us: 64_000.0,
            sram_dma_bytes_per_us: 256_000.0,
            dma_cmd_overhead_us: 0.001,
            mac_tile_64x64_us: 0.064,
            mac_post_vector_us: 0.001,
            vec_pixel_us: 0.001,
            vec_tap_us: 0.001,
            sfu_tile_us: 0.001,
            scalar_inst_us: 0.001,
            intra_cluster_barrier_us: 0.001,
            inter_cluster_barrier_us: 0.001,
        }
    }
}

/// Execution mode used to select launch overhead and aggregate DDR bandwidth scaling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LatencyExecMode {
    Single,
    Global4,
    Global8,
}

/// Approximate execution latency breakdown returned alongside simulation output.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApproximateLatencyEstimate {
    /// Always `true`; signals to downstream tooling that timing figures are approximate.
    pub approximate: bool,
    /// Explicit human-readable disclaimer.
    pub disclaimer: String,
    /// Whether this run modeled cold IMEM bootstrap (`true`) or warm re-entry (`false`).
    pub cold_start: bool,
    /// Execution mode (`Single`, `Global4`, `Global8`).
    pub mode: LatencyExecMode,
    /// Total approximate latency in microseconds (critical path across overlapped engines + launch).
    pub total_us: f64,
    /// Fixed approximate launch / doorbell / bootstrap overhead in microseconds.
    pub launch_overhead_us: f64,
    /// Critical-path overlapped device execution time excluding launch overhead, in microseconds.
    pub device_active_us: f64,
    /// Unoverlapped sum of approximate DMA load time in microseconds.
    pub dma_load_us: f64,
    /// Unoverlapped sum of approximate DMA store time in microseconds.
    pub dma_store_us: f64,
    /// Unoverlapped sum of approximate MAC compute time in microseconds.
    pub mac_compute_us: f64,
    /// Unoverlapped sum of approximate VEC compute time in microseconds.
    pub vec_compute_us: f64,
    /// Unoverlapped sum of approximate SFU compute time in microseconds.
    pub sfu_compute_us: f64,
    /// Unoverlapped sum of approximate scalar + barrier time in microseconds.
    pub scalar_and_barrier_us: f64,
    /// Total DDR bytes read by NPU DMA engines.
    pub ddr_read_bytes: u64,
    /// Total DDR bytes written by NPU DMA engines.
    pub ddr_write_bytes: u64,
    /// Total `64x64` MAC tile executions (each `4,096` MAC ops).
    pub mac_tile_ops: u64,
    /// Total scalar + compute instructions retired across all cores.
    pub instructions_retired: u64,
}

/// One timeline event emitted to Chrome Trace / Perfetto JSON (`--trace`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceEvent {
    pub name: String,
    pub cat: String,
    pub ph: &'static str,
    /// Approximate timestamp in microseconds.
    pub ts: f64,
    /// Approximate duration in microseconds.
    pub dur: f64,
    pub pid: u32,
    pub tid: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub args: Option<serde_json::Value>,
}

/// Per-core overlapped engine clocks used during VM execution to build both
/// `ApproximateLatencyEstimate` and optional Chrome Trace / Perfetto events.
#[derive(Debug, Clone)]
pub struct CoreTimeline {
    pub pid: u32,
    pub core_name: String,
    pub scalar_us: f64,
    pub dma_act_us: f64,
    pub dma_sys_us: f64,
    pub dma_store_us: f64,
    pub mac_us: f64,
    pub vec_us: f64,
    pub sfu_us: f64,
    pub dma_load_sum_us: f64,
    pub dma_store_sum_us: f64,
    pub mac_sum_us: f64,
    pub vec_sum_us: f64,
    pub sfu_sum_us: f64,
    pub scalar_barrier_sum_us: f64,
    pub ddr_read_bytes: u64,
    pub ddr_write_bytes: u64,
    pub mac_tile_ops: u64,
    pub instructions_retired: u64,
}

impl CoreTimeline {
    pub fn new(pid: u32, core_name: String) -> Self {
        Self {
            pid,
            core_name,
            scalar_us: 0.0,
            dma_act_us: 0.0,
            dma_sys_us: 0.0,
            dma_store_us: 0.0,
            mac_us: 0.0,
            vec_us: 0.0,
            sfu_us: 0.0,
            dma_load_sum_us: 0.0,
            dma_store_sum_us: 0.0,
            mac_sum_us: 0.0,
            vec_sum_us: 0.0,
            sfu_sum_us: 0.0,
            scalar_barrier_sum_us: 0.0,
            ddr_read_bytes: 0,
            ddr_write_bytes: 0,
            mac_tile_ops: 0,
            instructions_retired: 0,
        }
    }

    pub fn max_clock_us(&self) -> f64 {
        self.scalar_us
            .max(self.dma_act_us)
            .max(self.dma_sys_us)
            .max(self.dma_store_us)
            .max(self.mac_us)
            .max(self.vec_us)
            .max(self.sfu_us)
    }

    pub fn record_scalar(&mut self, cal: &LatencyCalibration) {
        self.scalar_us += cal.scalar_inst_us;
        self.scalar_barrier_sum_us += cal.scalar_inst_us;
        self.instructions_retired += 1;
    }

    pub fn record_fence(&mut self) {
        let t = self.max_clock_us();
        self.scalar_us = t;
        self.dma_act_us = t;
        self.dma_sys_us = t;
        self.dma_store_us = t;
        self.mac_us = t;
        self.vec_us = t;
        self.sfu_us = t;
    }

    pub fn record_barrier(&mut self, cal: &LatencyCalibration, inter_cluster: bool, peer_us: f64) {
        let dur = if inter_cluster {
            cal.inter_cluster_barrier_us
        } else {
            cal.intra_cluster_barrier_us
        };
        let t = self.max_clock_us().max(peer_us) + dur;
        self.scalar_us = t;
        self.scalar_barrier_sum_us += dur;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_dma(
        &mut self,
        cal: &LatencyCalibration,
        unit: u8,
        bytes: u64,
        bank_src: u8,
        bank_dst: u8,
        ddr_bw_scale: f64,
        trace: Option<&mut Vec<TraceEvent>>,
    ) {
        let is_ddr_read = bank_src >= 8;
        let is_ddr_write = bank_dst >= 8;
        let rate = if is_ddr_read {
            cal.ddr_read_bytes_per_us * ddr_bw_scale
        } else if is_ddr_write {
            cal.ddr_write_bytes_per_us * ddr_bw_scale
        } else {
            cal.sram_dma_bytes_per_us
        };
        let dur = cal.dma_cmd_overhead_us + (bytes as f64) / rate.max(1.0);

        if is_ddr_read {
            self.ddr_read_bytes += bytes;
            self.dma_load_sum_us += dur;
        } else if is_ddr_write {
            self.ddr_write_bytes += bytes;
            self.dma_store_sum_us += dur;
        } else {
            self.dma_load_sum_us += dur;
        }

        let (tid, start, name) = if is_ddr_write {
            // DMA store waits for MAC/VEC/SFU producers and previous store
            let s = self
                .dma_store_us
                .max(self.mac_us)
                .max(self.vec_us)
                .max(self.sfu_us)
                .max(self.scalar_us);
            self.dma_store_us = s + dur;
            (3u32, s, format!("DMA_STORE u={unit}"))
        } else if unit == 0 {
            let s = self.dma_act_us.max(self.scalar_us);
            self.dma_act_us = s + dur;
            (1u32, s, format!("DMA_ACT_LOAD u={unit}"))
        } else {
            let s = self.dma_sys_us.max(self.scalar_us);
            self.dma_sys_us = s + dur;
            (2u32, s, format!("DMA_SYS_LOAD u={unit}"))
        };

        if let Some(events) = trace {
            events.push(TraceEvent {
                name,
                cat: "dma".to_string(),
                ph: "X",
                ts: start,
                dur,
                pid: self.pid,
                tid,
                args: Some(serde_json::json!({
                    "bytes": bytes,
                    "bank_src": bank_src,
                    "bank_dst": bank_dst,
                    "approximate": true,
                })),
            });
        }
    }

    pub fn record_mac(
        &mut self,
        cal: &LatencyCalibration,
        tile_ops: u64,
        out_vectors: u64,
        flags: u8,
        trace: Option<&mut Vec<TraceEvent>>,
    ) {
        let dur = (tile_ops as f64) * cal.mac_tile_64x64_us
            + (out_vectors as f64) * cal.mac_post_vector_us;
        // MAC waits for ActLoad (u=0) and Weight/Param load (u=1), overlapping with next prefetch
        let start = self
            .mac_us
            .max(self.dma_act_us)
            .max(self.dma_sys_us)
            .max(self.scalar_us);
        self.mac_us = start + dur;
        self.mac_sum_us += dur;
        self.mac_tile_ops += tile_ops;
        self.instructions_retired += 1;

        if let Some(events) = trace {
            events.push(TraceEvent {
                name: format!("MAC_EXEC fl=0x{flags:02x}"),
                cat: "mac".to_string(),
                ph: "X",
                ts: start,
                dur,
                pid: self.pid,
                tid: 4,
                args: Some(serde_json::json!({
                    "tile_ops_64x64": tile_ops,
                    "out_vectors": out_vectors,
                    "approximate": true,
                })),
            });
        }
    }

    pub fn record_vec(
        &mut self,
        cal: &LatencyCalibration,
        out_pixels: u64,
        kernel_taps: u64,
        flags: u8,
        trace: Option<&mut Vec<TraceEvent>>,
    ) {
        let dur = (out_pixels as f64) * (cal.vec_pixel_us + (kernel_taps as f64) * cal.vec_tap_us);
        let start = self
            .vec_us
            .max(self.dma_act_us)
            .max(self.dma_sys_us)
            .max(self.mac_us)
            .max(self.scalar_us);
        self.vec_us = start + dur;
        self.vec_sum_us += dur;
        self.instructions_retired += 1;

        if let Some(events) = trace {
            events.push(TraceEvent {
                name: format!("VEC_EXEC fl=0x{flags:02x}"),
                cat: "vec".to_string(),
                ph: "X",
                ts: start,
                dur,
                pid: self.pid,
                tid: 5,
                args: Some(serde_json::json!({
                    "out_pixels": out_pixels,
                    "kernel_taps": kernel_taps,
                    "approximate": true,
                })),
            });
        }
    }

    pub fn record_sfu(
        &mut self,
        cal: &LatencyCalibration,
        tiles_64b: u64,
        flags: u8,
        trace: Option<&mut Vec<TraceEvent>>,
    ) {
        let dur = (tiles_64b.max(1) as f64) * cal.sfu_tile_us;
        let start = self
            .sfu_us
            .max(self.dma_act_us)
            .max(self.mac_us)
            .max(self.vec_us)
            .max(self.scalar_us);
        self.sfu_us = start + dur;
        self.sfu_sum_us += dur;
        self.instructions_retired += 1;

        if let Some(events) = trace {
            events.push(TraceEvent {
                name: format!("SFU_EXEC fl=0x{flags:02x}"),
                cat: "sfu".to_string(),
                ph: "X",
                ts: start,
                dur,
                pid: self.pid,
                tid: 6,
                args: Some(serde_json::json!({
                    "tiles_64b": tiles_64b,
                    "approximate": true,
                })),
            });
        }
    }
}

/// Build the aggregate approximate latency estimate across all participating core timelines.
pub fn finalize_latency_estimate(
    cal: &LatencyCalibration,
    mode: LatencyExecMode,
    cold_start: bool,
    timelines: &[CoreTimeline],
) -> ApproximateLatencyEstimate {
    let launch_overhead_us = match (mode, cold_start) {
        (LatencyExecMode::Single, false) => cal.launch_warm_single_us,
        (LatencyExecMode::Single, true) => cal.launch_cold_single_us,
        (LatencyExecMode::Global4, false) => cal.launch_warm_global4_us,
        (LatencyExecMode::Global4, true) => cal.launch_cold_global4_us,
        (LatencyExecMode::Global8, false) => cal.launch_warm_global8_us,
        (LatencyExecMode::Global8, true) => cal.launch_cold_global8_us,
    };

    let mut max_core_active = 0.0f64;
    let mut dma_load_us = 0.0f64;
    let mut dma_store_us = 0.0f64;
    let mut mac_compute_us = 0.0f64;
    let mut vec_compute_us = 0.0f64;
    let mut sfu_compute_us = 0.0f64;
    let mut scalar_and_barrier_us = 0.0f64;
    let mut ddr_read_bytes = 0u64;
    let mut ddr_write_bytes = 0u64;
    let mut mac_tile_ops = 0u64;
    let mut instructions_retired = 0u64;

    for tl in timelines {
        max_core_active = max_core_active.max(tl.max_clock_us());
        dma_load_us += tl.dma_load_sum_us;
        dma_store_us += tl.dma_store_sum_us;
        mac_compute_us += tl.mac_sum_us;
        vec_compute_us += tl.vec_sum_us;
        sfu_compute_us += tl.sfu_sum_us;
        scalar_and_barrier_us += tl.scalar_barrier_sum_us;
        ddr_read_bytes += tl.ddr_read_bytes;
        ddr_write_bytes += tl.ddr_write_bytes;
        mac_tile_ops += tl.mac_tile_ops;
        instructions_retired += tl.instructions_retired;
    }

    // Aggregate LPDDR4X read bandwidth floor for multi-core parallel runs
    let aggregate_ddr_floor_us =
        (ddr_read_bytes as f64) / cal.ddr_read_aggregate_cap_bytes_per_us.max(1.0);
    let device_active_us = max_core_active.max(aggregate_ddr_floor_us);

    ApproximateLatencyEstimate {
        approximate: true,
        disclaimer: APPROXIMATE_LATENCY_NOTICE.to_string(),
        cold_start,
        mode,
        total_us: launch_overhead_us + device_active_us,
        launch_overhead_us,
        device_active_us,
        dma_load_us,
        dma_store_us,
        mac_compute_us,
        vec_compute_us,
        sfu_compute_us,
        scalar_and_barrier_us,
        ddr_read_bytes,
        ddr_write_bytes,
        mac_tile_ops,
        instructions_retired,
    }
}

/// Write Chrome Trace / Perfetto JSON with thread/process metadata and explicit approximate disclaimer.
pub fn write_chrome_trace(
    path: impl AsRef<Path>,
    timelines: &[CoreTimeline],
    events: &[TraceEvent],
    estimate: &ApproximateLatencyEstimate,
) -> Result<(), SimError> {
    let mut all_events: Vec<serde_json::Value> =
        Vec::with_capacity(timelines.len() * 7 + events.len());
    for tl in timelines {
        all_events.push(serde_json::json!({
            "name": "process_name",
            "ph": "M",
            "pid": tl.pid,
            "args": { "name": tl.core_name }
        }));
        for (tid, tname) in [
            (1u32, "DMA_ACT_LOAD (u=0)"),
            (2u32, "DMA_SYS_LOAD (u=1)"),
            (3u32, "DMA_STORE (u=5)"),
            (4u32, "MAC_EXEC"),
            (5u32, "VEC_EXEC"),
            (6u32, "SFU_EXEC"),
        ] {
            all_events.push(serde_json::json!({
                "name": "thread_name",
                "ph": "M",
                "pid": tl.pid,
                "tid": tid,
                "args": { "name": tname }
            }));
        }
    }
    for ev in events {
        all_events.push(serde_json::to_value(ev).map_err(|e| SimError::Io(e.to_string()))?);
    }
    let root = serde_json::json!({
        "displayTimeUnit": "ns",
        "approximate": true,
        "disclaimer": APPROXIMATE_LATENCY_NOTICE,
        "summary": estimate,
        "traceEvents": all_events,
    });
    let json = serde_json::to_string_pretty(&root).map_err(|e| SimError::Io(e.to_string()))?;
    std::fs::write(path, json).map_err(|e| SimError::Io(e.to_string()))
}
