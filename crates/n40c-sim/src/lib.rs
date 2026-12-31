// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Open, bit-exact functional simulator for the PCIe NPU card (`npu40-rb`) NPU.
//!
//! Provides:
//! - Exact device arithmetic ([`numerics`]): wide `i64` MAC accumulator, `i24` bias, Q0.16
//!   multipliers/shifts, native `W8`/`W4`/`W2` `0xFF4C` tile layouts, 640 B inline `0xFF44`
//!   4x16 PWL activation LUTs (round-half-up), and `VEC_EXEC` / `SFU_EXEC` spatial ops.
//! - Program-level 64-bit PCIe NPU card ISA VM ([`vm`], [`ddr`], [`sram`], [`dma`]): parses `.n40` v7/v8
//!   containers, models 4-bank / 16 GiB sparse paged DDR, per-core local SRAM banks, DMA transfers,
//!   and `Single` / `Global4` / `Global8` multi-cluster execution with `0x70` barriers. Unknown
//!   opcodes, unimplemented sub-opcodes, and malformed descriptors always fail loudly.
//! - Approximate nominal latency model ([`latency`]) and optional Chrome Trace / Perfetto JSON
//!   timeline export (`--trace`).
//! - Graph-level `@MMA.n40c_sim` host reference simulator ([`plan`]) backing `n40c-emit::sim`.

pub mod ddr;
pub mod dma;
pub mod io;
pub mod latency;
pub mod numerics;
pub mod plan;
pub mod sram;
pub mod timing;
pub mod vm;

use thiserror::Error;

pub use ddr::{DDR_BANK_BYTES, DEFAULT_DDR_BANKS, DdrBankStats, DdrMemory, apply_relocations};
pub use io::{LoadedTensor, load_input_for_desc, parse_npy_bytes, write_npy_i8, write_npy_i16};
pub use latency::{
    APPROXIMATE_LATENCY_NOTICE, ApproximateLatencyEstimate, CoreTimeline, LatencyCalibration,
    LatencyExecMode, TraceEvent, write_chrome_trace,
};
pub use numerics::{
    DecodedParamTile64, MacWeightFormat, decode_param_tile_64, encode_param_tile_64_with_lut,
    eval_inline_pwl_lut, mac_accumulate_tile_64x64, mac_accumulate_tile_a16_64x64, mac_finalize_64,
    mac_finalize_o16_64, pack_weights_npu40_int2, pack_weights_npu40_int2_with_interleave,
    requant_post_mac, requant_post_mac_o16, requant_post_mac_with_legacy, rounded_div_i8,
    rounded_div_o16, unpack_weights_npu40_int2_with_interleave,
};
pub use plan::{
    SimOutput, SimTensor, load_sim_plan, runtime_order, simulate_n40, simulate_outputs,
    simulate_outputs_multi,
};
pub use vm::{
    Npu40Vm, LoadedProgram, VmConfig, VmMode, VmOutputTensor, VmRunResult, checked_tensor_len,
    gemm_tile_order,
};

/// Validate a container structurally and apply PCIe NPU card rules 1–5 to runnable ISA streams.
/// Host-reference containers retain structural validation because the VM cannot dispatch them.
pub fn validate_container(n40: &n40c_container::N40File) -> n40c_isa::ValidationReport {
    use n40c_isa::{Finding, Severity, npu40u::Stop};

    let timer = n40c_container::compile_timing::Stage::ProgramCheck.start();
    let mut report = n40c_isa::validate_container(n40);
    let mut add = |severity, location: &str, message| {
        report.findings.push(Finding {
            severity,
            location: location.into(),
            message,
        });
    };
    match n40.header.target_arch {
        n40c_container::TARGET_ARCH_NPU40_RB => {}
        n40c_container::TARGET_ARCH_NPU40U_RB_USB if n40.header.format_version != 7 => {
            add(Severity::Error, "header", "USB NPU stick files are N40v7".into());
        }
        // Such a file may still hold a program for the device.
        n40c_container::TARGET_ARCH_NPU40U_RB_USB
            if Npu40Vm::is_host_reference_only(n40)
                && n40.bundles.iter().all(|bundle| {
                    let code = n40c_container::BlobKind::Instructions;
                    bundle.blobs.iter().all(|blob| blob.kind != code)
                }) => {}
        n40c_container::TARGET_ARCH_NPU40U_RB_USB => {
            for (i, bundle) in n40.bundles.iter().enumerate() {
                let (severity, message) = match n40c_isa::npu40u::check_executable(bundle) {
                    Ok(()) => continue,
                    Err(Stop::Refused(message)) => (Severity::Error, message),
                    Err(Stop::Unknown(message)) => (
                        Severity::Warning,
                        format!("{message}. The simulator does not run this program."),
                    ),
                };
                add(severity, &format!("bundle[{i}]"), message);
            }
        }
        other => add(Severity::Error, "header", format!("unknown target {other}")),
    }
    // Rule 5 enforces weight-bank hazard and replay geometry invariants on npu40-rb streams.
    if n40.header.target_arch == n40c_container::TARGET_ARCH_NPU40_RB
        && !Npu40Vm::is_host_reference_only(n40)
    {
        for (bi, bundle) in n40.bundles.iter().enumerate() {
            vm::rule5::inspect_bundle(bundle, None, |location, message| {
                report.findings.push(Finding {
                    severity: Severity::Error,
                    location: format!("bundle[{bi}].{location}"),
                    message,
                });
            });
        }
    }
    timer.finish_with(|| {
        vm::rule5::instruction_blobs(n40)
            .map(|blob| blob.data.len())
            .sum()
    });
    report
}

/// Structured errors returned by `n40c-sim` (unknown opcodes and malformed descriptors fail loudly).
#[derive(Debug, Error)]
pub enum SimError {
    #[error(
        "unknown opcode 0x{opcode:02x} on {core} at pc=0x{pc:08x} (lo=0x{:08x}, hi=0x{:08x})",
        raw_words[0],
        raw_words[1]
    )]
    UnknownOpcode {
        core: String,
        pc: u32,
        opcode: u8,
        /// Little-endian 32-bit instruction words `[lo, hi]`.
        raw_words: [u32; 2],
    },
    #[error(
        "unsupported {unit} sub-operation ({detail}) on {core} at pc=0x{pc:08x} (hi=0x{raw_hi:08x}, lo=0x{raw_lo:08x})"
    )]
    UnsupportedSubOp {
        core: String,
        pc: u32,
        unit: &'static str,
        detail: String,
        raw_hi: u32,
        raw_lo: u32,
    },
    #[error("malformed descriptor on {core} at pc=0x{pc:08x}: {message}")]
    MalformedDescriptor {
        core: String,
        pc: u32,
        message: String,
    },
    #[error("DDR out-of-bounds access at 0x{addr:010x} (len={len}, configured_banks={banks})")]
    DdrOutOfBounds { addr: u64, len: usize, banks: usize },
    #[error("invalid SRAM access on {core} at 0x{addr:08x} (len={len})")]
    InvalidSramAddress { core: String, addr: u32, len: usize },
    /// Cluster L2 memory window accesses are not modeled and are refused by the simulator.
    #[error(
        "cluster L2 access on {core} at 0x{addr:08x} (len={len}): cluster L2 window is unmapped in the simulator"
    )]
    ClusterL2Unresponsive { core: String, addr: u32, len: usize },
    #[error("read of unresolved VEC 0x30 result on {core} at 0x{addr:08x}")]
    UnresolvedVecResult { core: String, addr: u32 },
    #[error("unaligned or out-of-range PC 0x{pc:08x} on {core}")]
    InvalidPc { core: String, pc: u32 },
    #[error("executed zero-padding word (0x00000000_00000000) on {core} at pc=0x{pc:08x}")]
    ZeroPadExecuted { core: String, pc: u32 },
    #[error("execution deadlock: {detail}")]
    Deadlock { detail: String },
    #[error(
        "cluster {cluster} controller {core} at pc=0x{pc:08x} reached {barrier} without starting all four local cores (missing: {missing_cores})"
    )]
    IncompleteClusterStart {
        core: String,
        pc: u32,
        cluster: usize,
        barrier: &'static str,
        missing_cores: String,
    },
    #[error("step limit exceeded ({limit} instructions) on {core} at pc=0x{pc:08x}")]
    StepLimitExceeded { core: String, pc: u32, limit: u64 },
    #[error(
        "N40 container is marked programStatus=host-reference-only (not executable on PCIe NPU card ISA VM; use --engine plan or simulate_n40)"
    )]
    HostReferenceOnly,
    #[error("container error: {0}")]
    Container(String),
    #[error("I/O error: {0}")]
    Io(String),
}
