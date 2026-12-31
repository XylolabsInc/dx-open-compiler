// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Static safety and consistency validator for `.n40` containers and PCIe NPU card instruction streams.

use crate::mac_pairing::StartupIssue;
use n40c_container::{
    NPU40_DRAM_BASE_ADDR, BinBlob, BlobKind, N40File, RlcPatch, RlcRegion,
    TARGET_ARCH_NPU40U_RB_USB, TailSection, TargetLoc,
};

use crate::isa::{DecodedOp, decode_stream};
use crate::scalar::{ScalarRegisters, alu_result};

const L2_C0_START: u64 = 0x0000_0001_0900_0000;
const L2_C0_END: u64 = 0x0000_0001_0a00_0000;
const L2_C1_START: u64 = 0x0000_0001_1900_0000;
const L2_C1_END: u64 = 0x0000_0001_1a00_0000;
const BAR4_START: u64 = 0x0000_0001_0000_0000;
const BAR4_END: u64 = 0x0000_0001_2000_0000;
const MAX_DDR_ADDR: u64 = NPU40_DRAM_BASE_ADDR + (32u64 << 30);
const MIN_BOOTSTRAP_BYTES: usize = 64;
const MAX_BOOTSTRAP_BYTES: usize = 16 * 1024;

/// Map an exact PCIe NPU card IMEM base address to its flat core index (`0..10`), rejecting any shifted
/// or non-IMEM BAR4 address.
fn exact_imem_base_to_core_seq(addr: u64) -> Option<usize> {
    if !(BAR4_START..BAR4_END).contains(&addr) {
        return None;
    }
    let off = addr - BAR4_START;
    if (off & 0x00ff_ffff) != 0x0080_0000 {
        return None;
    }
    let cluster = (off >> 28) as usize;
    if cluster >= 2 {
        return None;
    }
    let slot = ((off >> 24) & 0xf) as usize;
    match slot {
        8 => Some(cluster * 5),
        0..=3 => Some(cluster * 5 + 1 + slot),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy)]
struct Dma2dFields {
    unit: u8,
    src_reg: u8,
    src_stride_reg: u8,
    chunk_len_reg: u8,
    num_lines_reg: u8,
    dst_reg: u8,
    dst_stride_reg: u8,
    bank_src: u8,
    bank_dst: u8,
}

/// Decode a `DMA_2D` (`opcode 0x0c`) transfer if `inst` is a 2D DMA instruction (not `DMA_SYNC` or
/// `GLOBAL_BARRIER`), including both source and destination stride register indices.
fn decode_dma_2d_fields(inst: &crate::isa::Instruction) -> Option<Dma2dFields> {
    if (inst.hi >> 24) != 0x0c {
        return None;
    }
    // Exclude DMA_SYNC (lo == 0x0001_0000) and GLOBAL_BARRIER (bit 16 set or zero bank pair).
    if (inst.lo & 0x0001_0000) != 0 {
        return None;
    }
    let bank_src = ((inst.lo >> 8) & 0xf) as u8;
    let bank_dst = (inst.lo & 0xf) as u8;
    if bank_src == 0 && bank_dst == 0 {
        return None;
    }
    let unit = ((inst.hi >> 21) & 0x7) as u8;
    let src_reg = ((inst.hi >> 15) & 0x3f) as u8;
    let src_stride_reg = ((inst.hi >> 9) & 0x3f) as u8;
    let chunk_len_reg = ((inst.hi >> 3) & 0x3f) as u8;
    let num_lines_reg = (((inst.hi & 0x7) << 3) | (inst.lo >> 29)) as u8;
    let dst_reg = ((inst.lo >> 23) & 0x3f) as u8;
    let dst_stride_reg = ((inst.lo >> 17) & 0x3f) as u8;
    Some(Dma2dFields {
        unit,
        src_reg,
        src_stride_reg,
        chunk_len_reg,
        num_lines_reg,
        dst_reg,
        dst_stride_reg,
        bank_src,
        bank_dst,
    })
}

/// Compute the full strided DDR extent `[base .. last_end)` of a 2D DMA transfer (`line` in
/// `0..num_lines` accessing `[base + line * stride .. base + line * stride + chunk_len)`),
/// rejecting zero-sized transfers, 32-bit address wraparound, and out-of-window accesses.
fn validate_strided_ddr_bounds(
    base: u32,
    stride: u32,
    chunk_len: u32,
    num_lines: u32,
    win_start: u64,
    win_limit: u64,
    label: &str,
) -> Result<u64, String> {
    if chunk_len == 0 || num_lines == 0 {
        return Err(format!(
            "{label} has zero transfer length (chunk_len={chunk_len}, num_lines={num_lines})"
        ));
    }
    let last_step = u64::from(num_lines - 1)
        .checked_mul(u64::from(stride))
        .ok_or_else(|| format!("{label} stride*lines overflows"))?;
    let last_start = u64::from(base)
        .checked_add(last_step)
        .ok_or_else(|| format!("{label} strided address overflows"))?;
    let last_end = last_start
        .checked_add(u64::from(chunk_len))
        .ok_or_else(|| format!("{label} strided end overflows"))?;
    if last_end > u64::from(u32::MAX) + 1 {
        return Err(format!(
            "{label} strided extent [0x{base:x}..0x{last_end:x}) wraps 32-bit DDR offset"
        ));
    }
    let win_end = win_start.saturating_add(win_limit);
    if u64::from(base) < win_start || last_end > win_end {
        return Err(format!(
            "{label} strided extent [0x{base:x}..0x{last_end:x}) (stride=0x{stride:x}, len={chunk_len}, lines={num_lines}) exceeds window [0x{win_start:x}..0x{win_end:x})"
        ));
    }
    Ok(last_end)
}

/// Extract `(target_ddr_addr, load_bytes)` from a `0xFF14` IMEM bootstrap instruction stream.
fn extract_bootstrap_target(data: &[u8]) -> Option<(u64, u64)> {
    let insts = decode_stream(data).ok()?;
    let mut r = [0u32; 64];
    r[1] = 1;
    for inst in &insts {
        match inst.hi >> 24 {
            0x20 => {
                let rd = (inst.hi & 0x3f) as usize;
                if rd > 1 {
                    r[rd] = inst.lo;
                }
            }
            0x24 => {
                let r_hi = ((inst.hi >> 6) & 0x3f) as usize;
                let r_lo = (inst.hi & 0x3f) as usize;
                if r_hi > 1 {
                    r[r_hi] = inst.lo >> 16;
                }
                if r_lo > 1 {
                    r[r_lo] = inst.lo & 0xffff;
                }
            }
            0x0c => {
                if let Some(d) = decode_dma_2d_fields(inst)
                    && d.bank_src == 8
                    && (d.bank_dst == 0 || d.bank_dst == 1)
                {
                    let dst = r[d.dst_reg as usize];
                    let chunk_len = r[d.chunk_len_reg as usize];
                    let num_lines = r[d.num_lines_reg as usize];
                    let src_stride = r[d.src_stride_reg as usize];
                    let dst_stride = r[d.dst_stride_reg as usize];
                    if (dst == 0x0880_0000 || dst == 0x0080_0000)
                        && chunk_len > 0
                        && num_lines > 0
                        && (num_lines == 1 || (src_stride == chunk_len && dst_stride == chunk_len))
                    {
                        let ddr_addr = NPU40_DRAM_BASE_ADDR + u64::from(r[d.src_reg as usize]);
                        let load_bytes = u64::from(chunk_len) * u64::from(num_lines);
                        return Some((ddr_addr, load_bytes));
                    }
                }
            }
            _ => {}
        }
    }
    None
}

/// Extract the 4 local-core IMEM loads `(slot 0..4 -> (ddr_addr, load_bytes))` from a cluster
/// Global Controller instruction stream (`Global4`/`Global8`).
fn extract_controller_local_loads(data: &[u8]) -> Option<[(u64, u64); 4]> {
    let insts = decode_stream(data).ok()?;
    let mut r = [0u32; 64];
    r[1] = 1;
    let mut slots: [Option<(u64, u64)>; 4] = [None; 4];
    for inst in &insts {
        match inst.hi >> 24 {
            0x20 => {
                let rd = (inst.hi & 0x3f) as usize;
                if rd > 1 {
                    r[rd] = inst.lo;
                }
            }
            0x24 => {
                let r_hi = ((inst.hi >> 6) & 0x3f) as usize;
                let r_lo = (inst.hi & 0x3f) as usize;
                if r_hi > 1 {
                    r[r_hi] = inst.lo >> 16;
                }
                if r_lo > 1 {
                    r[r_lo] = inst.lo & 0xffff;
                }
            }
            0x0c => {
                if let Some(d) = decode_dma_2d_fields(inst)
                    && d.unit == 0
                    && d.bank_src == 8
                    && d.bank_dst == 1
                {
                    let dst = r[d.dst_reg as usize];
                    let chunk_len = r[d.chunk_len_reg as usize];
                    let num_lines = r[d.num_lines_reg as usize];
                    let src_stride = r[d.src_stride_reg as usize];
                    let dst_stride = r[d.dst_stride_reg as usize];
                    if (dst & 0x00ff_ffff) == 0x0080_0000
                        && chunk_len > 0
                        && num_lines > 0
                        && (num_lines == 1 || (src_stride == chunk_len && dst_stride == chunk_len))
                    {
                        let core = (dst >> 24) as usize;
                        if core < 4 {
                            let ddr_addr = NPU40_DRAM_BASE_ADDR + u64::from(r[d.src_reg as usize]);
                            let load_bytes = u64::from(chunk_len) * u64::from(num_lines);
                            slots[core] = Some((ddr_addr, load_bytes));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Some([slots[0]?, slots[1]?, slots[2]?, slots[3]?])
}

/// Report the first DMA of a stream that reads an input buffer or writes an output buffer at an
/// address no relocation patch for that buffer rewrites. The runtime relocates both buffers, so
/// unpatched addresses would point at stale memory. The words are read in file order, without
/// following branches. `io` holds the `(address, bytes)` of the input and of the output buffers.
fn check_io_patches(
    insts: &[crate::isa::Instruction],
    patches: &[RlcPatch],
    io: &[Vec<(u64, u64)>; 2],
    loc: &str,
    report: &mut ValidationReport,
) {
    let within = |addr: u64, (at, len): (u64, u64)| addr >= at && addr - at < len;
    // Each register's value and the MOVI words it was computed from. r0 is 0 and r1 is 1.
    let mut regs: [Option<(u32, Vec<usize>)>; 64] = [const { None }; 64];
    (regs[0], regs[1]) = (Some((0, vec![])), Some((1, vec![])));
    let mut reported = [false; 2];
    for (word, inst) in insts.iter().enumerate() {
        let (op, lo) = ((inst.hi >> 24) as u8, inst.lo);
        let s = ScalarRegisters::decode(op, inst.hi, lo);
        let mut written = vec![];
        match op {
            0x20 => written.push((s.dst, Some((lo, vec![word])))),
            0x24 => {
                written.push((s.dst_hi, Some((lo >> 16, vec![word]))));
                written.push((s.dst, Some((lo & 0xffff, vec![word]))));
            }
            0x2c => {
                written.push((s.dst, regs[s.src].clone()));
                written.push((s.dst_hi, regs[s.src2].clone()));
            }
            0x2e => written.push((s.dst, regs[s.src].clone())),
            0x48 | 0x49 | 0x4c | 0x4d => {
                let rhs = if op < 0x4c {
                    Some((lo, vec![]))
                } else {
                    regs[s.src2].clone()
                };
                let value = regs[s.src]
                    .clone()
                    .zip(rhs)
                    .and_then(|((a, mut from), (b, more))| {
                        from.extend(more);
                        Some((alu_result(op, s.sub, a, b)?, from))
                    });
                written.push((s.dst, value));
            }
            0x0c => {
                let Some(d) = decode_dma_2d_fields(inst) else {
                    continue;
                };
                for (i, reg, bank, what) in [
                    (0, d.src_reg, d.bank_src, "input"),
                    (1, d.dst_reg, d.bank_dst, "output"),
                ] {
                    let Some((value, from)) = &regs[reg as usize] else {
                        continue;
                    };
                    let addr = (u64::from(bank) << 32) | u64::from(*value);
                    let Some(&buffer) = io[i].iter().find(|&&w| within(addr, w)) else {
                        continue;
                    };
                    let patched = patches
                        .iter()
                        .filter(|p| within(p.base_addr, buffer))
                        .any(|p| p.movi_sites.iter().any(|&m| from.contains(&(m as usize))));
                    if !patched && !std::mem::replace(&mut reported[i], true) {
                        report.err(
                            format!("{loc}[word {word}]"),
                            format!("no relocation patch for the {what} address 0x{addr:010x}"),
                        );
                    }
                }
            }
            _ => {}
        }
        for (register, value) in written {
            if register > 1 {
                regs[register] = value;
            }
        }
    }
}

struct LocalGemmTrace {
    mac_count: usize,
    mac_m_rows: Vec<u32>,
    in_load_count: usize,
    out_store_count: usize,
    out_store_intervals: Vec<(u64, u64)>,
    out_of_bounds_msg: Option<String>,
    halted: bool,
}

/// Two workers visit the same output groups. Each owns a disjoint part
/// of every high and low plane, including when the row count is odd.
#[derive(Clone, Copy)]
struct SplitRows {
    rows: u64,
    first: u64,
    count: u64,
    group_start: u64,
    group_end: u64,
}

impl SplitRows {
    fn worker(rows: u64, groups: u64, worker: usize) -> Self {
        let left = rows.div_ceil(2);
        let (first, count) = if worker.is_multiple_of(2) {
            (0, left)
        } else {
            (left, rows - left)
        };
        let bank = worker as u64 / 2;
        let start = |i: u64| (groups / 8) * i + (groups % 8).min(i);
        Self {
            rows,
            first,
            count,
            group_start: start(2 * bank),
            group_end: start(2 * bank + 2),
        }
    }
}

/// Trace scalar control flow (cold entry `pc = 8`) on a local GEMM stream to verify executed
/// `MAC_EXEC` row counts and `DMA_2D` input/output transfer bounds directly from executable ISA.
fn trace_local_gemm_geometry(
    data: &[u8],
    in_ddr_off: u64,
    in_limit_bytes: u64,
    out_ddr_off: u64,
    out_limit_bytes: u64,
    split: Option<SplitRows>,
) -> Result<LocalGemmTrace, String> {
    let insts = decode_stream(data).map_err(|e| format!("decode local stream: {e}"))?;
    if insts.len() <= 8 {
        return Err(format!(
            "local GEMM stream too short ({} words)",
            insts.len()
        ));
    }
    let mut r = [0u32; 64];
    r[1] = 1;
    let mut pc = 8usize;
    let mut trace = LocalGemmTrace {
        mac_count: 0,
        mac_m_rows: Vec::new(),
        in_load_count: 0,
        out_store_count: 0,
        out_store_intervals: Vec::new(),
        out_of_bounds_msg: None,
        halted: false,
    };

    const MAX_STEPS: usize = 200_000;
    for _ in 0..MAX_STEPS {
        if pc >= insts.len() {
            return Err(format!("local GEMM PC {pc} fell past stream end"));
        }
        let inst = insts[pc];
        let op = inst.hi >> 24;
        if (inst.hi >> 26) == 0b00_0100 {
            // MAC_EXEC
            let flags = (inst.lo & 0xff) as u8;
            if flags != 0x20 {
                let word = (u64::from(inst.hi) << 32) | u64::from(inst.lo);
                let r1_idx = ((word >> 48) & 0x1f) as usize;
                trace.mac_count += 1;
                trace.mac_m_rows.push(r[r1_idx]);
            }
            pc += 1;
            continue;
        }
        match op {
            0x20 => {
                let rd = (inst.hi & 0x3f) as usize;
                if rd > 1 {
                    r[rd] = inst.lo;
                }
                pc += 1;
            }
            0x24 => {
                let r_hi = ((inst.hi >> 6) & 0x3f) as usize;
                let r_lo = (inst.hi & 0x3f) as usize;
                if r_hi > 1 {
                    r[r_hi] = inst.lo >> 16;
                }
                if r_lo > 1 {
                    r[r_lo] = inst.lo & 0xffff;
                }
                pc += 1;
            }
            0x2e => {
                let rd = (inst.hi & 0x3f) as usize;
                let rs = ((inst.lo >> 26) & 0x3f) as usize;
                if rd > 1 {
                    r[rd] = r[rs];
                }
                pc += 1;
            }
            0x48 => {
                let sub = (inst.hi >> 16) & 0xff;
                let rs = ((inst.hi >> 6) & 0x3f) as usize;
                let rd = (inst.hi & 0x3f) as usize;
                if rd > 1 {
                    r[rd] = match sub {
                        0x00 => r[rs].wrapping_add(inst.lo),
                        0x20 => r[rs].wrapping_shl(inst.lo & 31),
                        0x40 => r[rs].wrapping_shr(inst.lo & 31),
                        _ => r[rd],
                    };
                }
                pc += 1;
            }
            0x68 => {
                let target = (inst.lo as usize) / 8;
                if target >= insts.len() {
                    return Err(format!("BRANCH target 0x{:x} out of range", inst.lo));
                }
                pc = target;
            }
            0x6a => {
                let ra = ((inst.hi >> 6) & 0x3f) as usize;
                let rb = (inst.hi & 0x3f) as usize;
                if r[ra] == r[rb] {
                    pc = (inst.lo as usize) / 8;
                } else {
                    pc += 1;
                }
            }
            0x6b => {
                let ra = ((inst.hi >> 6) & 0x3f) as usize;
                let rb = (inst.hi & 0x3f) as usize;
                if r[ra] < r[rb] {
                    pc = (inst.lo as usize) / 8;
                } else {
                    pc += 1;
                }
            }
            0x7c => {
                trace.halted = true;
                break;
            }
            0x0c => {
                if let Some(d) = decode_dma_2d_fields(&inst) {
                    let chunk_len = r[d.chunk_len_reg as usize];
                    let num_lines = r[d.num_lines_reg as usize];
                    if split.is_some()
                        && (d.unit == 5 || d.bank_dst >= 8)
                        && (d.unit, d.bank_src, d.bank_dst) != (5, 0, 8)
                    {
                        return Err("unexpected split-row output DMA".into());
                    }
                    if d.unit == 0 && d.bank_src == 8 && d.bank_dst == 0 {
                        let src = r[d.src_reg as usize];
                        let src_stride = r[d.src_stride_reg as usize];
                        if let Some(s) = split {
                            let offset = u64::from(src).checked_sub(in_ddr_off);
                            if u64::from(src_stride) != s.rows * 64
                                || u64::from(chunk_len) != s.count * 64
                                || !num_lines.is_multiple_of(2)
                                || offset.map(|v| v % (s.rows * 128)) != Some(s.first * 64)
                            {
                                return Err("DMA_LOAD outside assigned input rows".into());
                            }
                        }
                        trace.in_load_count += 1;
                        if let Err(msg) = validate_strided_ddr_bounds(
                            src,
                            src_stride,
                            chunk_len,
                            num_lines,
                            in_ddr_off,
                            in_limit_bytes,
                            "DMA_LOAD u=0",
                        ) {
                            trace.out_of_bounds_msg.get_or_insert(msg);
                        }
                    } else if d.unit == 5 && d.bank_src == 0 && d.bank_dst == 8 {
                        let dst = r[d.dst_reg as usize];
                        let dst_stride = r[d.dst_stride_reg as usize];
                        trace.out_store_count += 1;
                        match validate_strided_ddr_bounds(
                            dst,
                            dst_stride,
                            chunk_len,
                            num_lines,
                            out_ddr_off,
                            out_limit_bytes,
                            "DMA_STORE u=5",
                        ) {
                            Err(msg) => {
                                trace.out_of_bounds_msg.get_or_insert(msg);
                            }
                            Ok(last_end) => {
                                if let Some(s) = split {
                                    let offset = u64::from(dst) - out_ddr_off;
                                    let group = offset / (s.rows * 128);
                                    if num_lines != 2
                                        || u64::from(dst_stride) != s.rows * 64
                                        || u64::from(chunk_len) != s.count * 64
                                        || offset % (s.rows * 128) != s.first * 64
                                        || !(s.group_start..s.group_end).contains(&group)
                                    {
                                        return Err(
                                            "DMA_STORE outside assigned output rows or groups"
                                                .into(),
                                        );
                                    }
                                }
                                if num_lines > 1 && dst_stride < chunk_len {
                                    trace.out_of_bounds_msg.get_or_insert_with(|| {
                                        format!(
                                            "DMA_STORE u=5 overlapping lines (dst_stride=0x{dst_stride:x} < chunk_len=0x{chunk_len:x}, lines={num_lines})"
                                        )
                                    });
                                } else if num_lines == 1 || dst_stride == chunk_len {
                                    trace.out_store_intervals.push((u64::from(dst), last_end));
                                } else if split.is_some() {
                                    for line in 0..num_lines {
                                        let s = u64::from(dst)
                                            + u64::from(line) * u64::from(dst_stride);
                                        trace
                                            .out_store_intervals
                                            .push((s, s + u64::from(chunk_len)));
                                    }
                                } else {
                                    return Err(
                                        "strided DMA_STORE u=5 requires row_splits: 2".into()
                                    );
                                }
                            }
                        }
                    }
                }
                pc += 1;
            }
            _ => {
                pc += 1;
            }
        }
    }
    Ok(trace)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finding {
    pub severity: Severity,
    pub location: String,
    pub message: String,
}

#[derive(Debug, Clone, Default)]
pub struct ValidationReport {
    pub findings: Vec<Finding>,
    pub streams_checked: usize,
    pub instructions_checked: usize,
    pub relocations_checked: usize,
}

impl ValidationReport {
    pub fn errors(&self) -> impl Iterator<Item = &Finding> {
        self.findings
            .iter()
            .filter(|f| f.severity == Severity::Error)
    }

    pub fn warnings(&self) -> impl Iterator<Item = &Finding> {
        self.findings
            .iter()
            .filter(|f| f.severity == Severity::Warning)
    }

    pub fn is_ok(&self) -> bool {
        self.errors().next().is_none()
    }

    fn err(&mut self, loc: impl Into<String>, msg: impl Into<String>) {
        self.findings.push(Finding {
            severity: Severity::Error,
            location: loc.into(),
            message: msg.into(),
        });
    }

    fn warn(&mut self, loc: impl Into<String>, msg: impl Into<String>) {
        self.findings.push(Finding {
            severity: Severity::Warning,
            location: loc.into(),
            message: msg.into(),
        });
    }
}

fn check_npu_addr(addr: u64, size: u64, loc: &str, report: &mut ValidationReport) {
    let end = addr.saturating_add(size);
    let in_ddr = addr >= NPU40_DRAM_BASE_ADDR && end <= MAX_DDR_ADDR;
    let in_bar4 = addr >= BAR4_START && end <= BAR4_END;
    if !in_ddr && !in_bar4 {
        report.err(
            loc,
            format!(
                "NPU address range [0x{addr:010x}..0x{end:010x}) outside valid DDR and BAR4 windows"
            ),
        );
        return;
    }
    let hits_l2_c0 = addr < L2_C0_END && end > L2_C0_START;
    let hits_l2_c1 = addr < L2_C1_END && end > L2_C1_START;
    if hits_l2_c0 || hits_l2_c1 {
        report.err(
            loc,
            format!("NPU address range [0x{addr:010x}..0x{end:010x}) overlaps host-forbidden L2 SRAM window"),
        );
    }
}

fn validate_isa_blob(
    blob: &BinBlob,
    patches: Option<&[RlcPatch]>,
    loc_label: &str,
    npu40u: bool,
    io: &[Vec<(u64, u64)>; 2],
    report: &mut ValidationReport,
) {
    let Ok(insts) = decode_stream(&blob.data) else {
        report.err(
            loc_label,
            format!(
                "instruction blob size {} is not 8-byte aligned",
                blob.data.len()
            ),
        );
        return;
    };
    if insts.is_empty() {
        report.err(loc_label, "empty instruction stream");
        return;
    }
    report.streams_checked += 1;
    report.instructions_checked += insts.len();

    let is_bootstrap = blob.kind == BlobKind::Bootstrap;
    if is_bootstrap {
        if blob.data.len() < MIN_BOOTSTRAP_BYTES || blob.data.len() > MAX_BOOTSTRAP_BYTES {
            report.err(
                loc_label,
                format!(
                    "IMEM bootstrap length {} B outside valid range [{MIN_BOOTSTRAP_BYTES}..={MAX_BOOTSTRAP_BYTES}]",
                    blob.data.len()
                ),
            );
        }
        for (li, tl) in blob.locs.iter().enumerate() {
            if exact_imem_base_to_core_seq(tl.npu_addr).is_none() {
                report.err(
                    format!("{loc_label}.loc[{li}]"),
                    format!(
                        "IMEM bootstrap address 0x{:010x} is not an exact core IMEM base",
                        tl.npu_addr
                    ),
                );
            }
        }
    }
    let mut has_halt = false;
    let mut has_branch = false;
    let byte_len = blob.data.len() as u32;

    for (idx, inst) in insts.iter().enumerate() {
        match inst.decode() {
            DecodedOp::Halt => has_halt = true,
            DecodedOp::Branch { target_byte_pc, .. } => {
                has_branch = true;
                if !target_byte_pc.is_multiple_of(8) {
                    report.err(
                        format!("{loc_label}[word {idx}]"),
                        format!("branch target 0x{target_byte_pc:x} is not 8-byte aligned"),
                    );
                } else if !is_bootstrap && target_byte_pc >= byte_len {
                    report.warn(
                        format!("{loc_label}[word {idx}]"),
                        format!(
                            "branch target 0x{target_byte_pc:x} exceeds stream len 0x{byte_len:x}"
                        ),
                    );
                }
            }
            _ => {}
        }
    }

    if !is_bootstrap && !has_halt {
        report.warn(
            loc_label,
            "instruction stream has no HALT (0x7c) terminator",
        );
    }
    if is_bootstrap && !has_branch {
        report.warn(loc_label, "IMEM bootstrap has no BRANCH (0x68) jump");
    }

    // Enforce Single-mode N40v7 ISA compliance invariants and Global4/Global8 cluster contracts:
    // Single (!is_gctrl && !is_glocal):
    //   1. Cold (and first post-init single-line) Param SRAM (0x0090_0000) u=1 DMA_2D loads
    //      4096 B pages (>= 4096 B total) with r54 == 0x0060_0040.
    //   2. Output SRAM_08 ch=0xd never precedes input SRAM_08 ch=0x9 (order: 9, a, d, e).
    //   3. Streams with a start-up emit adjacent CTRL_77 r45=0 and r44=1 immediately after it, and streams emitting standalone movi(r5, 0) before the first
    //      MAC_EXEC zero r5 immediately after that CTRL_77 pair.
    // Global (is_gctrl / is_glocal):
    //   4. GLOCAL rejects Single-only 0x0042_0042 / 0x0020_0278 / 0x0040_0440, enforces
    //      r54 == 0x0060_0040 and u=4+u=1 barrier (0x0240) on body Param SRAM loads, rejects
    //      direct 0x0140 DEP on DMA_2D, and requires complete CTRL_70 weight fences.
    if !is_bootstrap {
        // USB NPU stick has one core, so nothing there is excused as the program of another kind of core.
        let is_gctrl = !npu40u && crate::silicon::is_controller(&insts);

        for (name, entry) in crate::mac_pairing::entries(&insts) {
            for issue in crate::mac_pairing::check_startup(&insts, entry, npu40u) {
                match issue {
                    StartupIssue::Fault { word, message } => report.err(
                        format!("{loc_label}[word {word}]"),
                        format!("{name} entry: {message}"),
                    ),
                    StartupIssue::Slow { word } => report.warn(
                        format!("{loc_label}[word {word}]"),
                        format!("{name} entry: the start-up leaves no free weight bank, so every weight load waits for the MAC"),
                    ),
                    StartupIssue::Uncounted(why) => report.warn(
                        loc_label,
                        format!("{name} entry: MAC feed/weight credits not counted: {why}"),
                    ),
                }
            }
        }
        let is_glocal = !npu40u && !is_gctrl && insts.iter().any(|w| w.major_opcode() == 0x70);

        if !is_gctrl && !is_glocal {
            let is_movi_r5_zero =
                |inst: crate::isa::Instruction| -> bool { inst.hi == 0x2000_0005 && inst.lo == 0 };
            let writes_r5_zero = |inst: crate::isa::Instruction| -> bool {
                if is_movi_r5_zero(inst) {
                    true
                } else if inst.major_opcode() == 0x24 {
                    let r_hi = (inst.hi >> 6) & 0x3f;
                    let r_lo = inst.hi & 0x3f;
                    (r_hi == 5 && (inst.lo >> 16) == 0) || (r_lo == 5 && (inst.lo & 0xffff) == 0)
                } else {
                    false
                }
            };

            let mut regs: [Option<u32>; 64] = [None; 64];
            let mut single_engine_init_idx: Option<usize> = None;
            let mut seen_cold_param_load = false;
            let mut first_sram08_ch9: Option<usize> = None;
            let mut first_sram08_chd: Option<usize> = None;
            let mut first_mac_idx: Option<usize> = None;
            let mut movi_r5_zero_before_first_mac = false;

            for (idx, inst) in insts.iter().enumerate() {
                let op = inst.major_opcode();
                match op {
                    0x04 => {
                        let gate = if npu40u {
                            *inst == crate::startup::NPU40U_FIRST_LOAD_GATE
                        } else {
                            crate::startup::is_first_load_gate(*inst, false)
                                || (inst.hi == 0x0400_0000 && inst.lo == 0x0020_0278)
                        };
                        if gate && single_engine_init_idx.is_none() {
                            single_engine_init_idx = Some(idx);
                        }
                    }
                    0x08 => {
                        let ch = ((inst.hi >> 20) & 0xf) as u8;
                        if ch == 0x9 && first_sram08_ch9.is_none() {
                            first_sram08_ch9 = Some(idx);
                        } else if ch == 0xd && first_sram08_chd.is_none() {
                            first_sram08_chd = Some(idx);
                        }
                    }
                    0x0c => {
                        let u = ((inst.hi >> 21) & 0x7) as u8;
                        let is_sync = (inst.hi & 0x001f_ffff) == 0 && inst.lo == 0x0001_0000;
                        if !is_sync && u == 1 {
                            let dst_reg = ((inst.lo >> 23) & 0x3f) as usize;
                            if regs[dst_reg] == Some(0x0090_0000) {
                                let len_reg = ((inst.hi >> 3) & 0x3f) as usize;
                                let lines_reg = ((((inst.hi & 0x7) << 3) | ((inst.lo >> 29) & 0x7))
                                    as usize)
                                    & 0x3f;
                                let is_cold = single_engine_init_idx.is_none();
                                if is_cold {
                                    seen_cold_param_load = true;
                                }
                                let lines = if lines_reg == 1 {
                                    1u32
                                } else {
                                    regs[lines_reg].unwrap_or(1).max(1)
                                };
                                let check_4k_page =
                                    is_cold || (!seen_cold_param_load && lines == 1);
                                if check_4k_page {
                                    if regs[54] != Some(0x0060_0040) {
                                        report.err(
                                            format!("{loc_label}[word {idx}]"),
                                            format!(
                                                "SINGLE Param SRAM DMA_2D to 0x00900000 executes with r54={:?} instead of 0x00600040",
                                                regs[54].map(|v| format!("0x{v:08x}"))
                                            ),
                                        );
                                    }
                                    if let Some(line_bytes) = regs[len_reg] {
                                        let total_bytes = u64::from(line_bytes) * u64::from(lines);
                                        if line_bytes != 4096 || total_bytes < 4096 {
                                            let phase = if is_cold { "cold" } else { "post-init" };
                                            report.err(
                                                format!("{loc_label}[word {idx}]"),
                                                format!(
                                                    "SINGLE {phase} Param SRAM DMA_2D loads {lines}x{line_bytes}B ({total_bytes}B); expected 4096B page transfer (>= 4096B)"
                                                ),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                    0x10..=0x13 if single_engine_init_idx.is_some() && first_mac_idx.is_none() => {
                        first_mac_idx = Some(idx);
                    }
                    0x20 => {
                        regs[(inst.hi & 0x3f) as usize] = Some(inst.lo);
                        if single_engine_init_idx.is_some()
                            && first_mac_idx.is_none()
                            && is_movi_r5_zero(*inst)
                        {
                            movi_r5_zero_before_first_mac = true;
                        }
                    }
                    0x24 => {
                        let r_hi = ((inst.hi >> 6) & 0x3f) as usize;
                        let r_lo = (inst.hi & 0x3f) as usize;
                        regs[r_hi] = Some(inst.lo >> 16);
                        regs[r_lo] = Some(inst.lo & 0xffff);
                    }
                    0x2c => {
                        regs[(inst.hi & 0x3f) as usize] = None;
                        regs[((inst.hi >> 6) & 0x3f) as usize] = None;
                    }
                    0x2e | 0x30 | 0x32 | 0x48 | 0x49 | 0x4c | 0x4d | 0x50 | 0x54 | 0x56 => {
                        regs[(inst.hi & 0x3f) as usize] = None;
                    }
                    _ => {}
                }
            }

            if let (Some(i9), Some(id)) = (first_sram08_ch9, first_sram08_chd)
                && id < i9
            {
                report.err(
                    format!("{loc_label}[word {id}]"),
                    format!(
                        "SINGLE stream declares output SRAM_08 ch=0xd at word {id} before input ch=0x9 at word {i9}; emit ch=0x9/0xa before ch=0xd"
                    ),
                );
            }

            if let Some(ei) = single_engine_init_idx {
                // The word after the gate is the load unit's sync; a feeder rule may follow it.
                let at = |i: usize, hi: u32, lo: u32| {
                    insts.get(i).is_some_and(|w| w.hi == hi && w.lo == lo)
                };
                let synced = ei + usize::from(at(ei + 1, 0x0c00_0000, 0x0001_0000));
                let ei_end = synced + usize::from(at(synced + 1, 0x0690_0000, 0x0003_0003));
                let ctrl77_r45_ok = insts
                    .get(ei_end + 1)
                    .is_some_and(|w| w.hi == 0x7700_002d && w.lo == 0);
                let ctrl77_r44_ok = insts
                    .get(ei_end + 2)
                    .is_some_and(|w| w.hi == 0x7700_002c && w.lo == 1);
                if !ctrl77_r45_ok || !ctrl77_r44_ok {
                    report.err(
                        format!("{loc_label}[word {}]", ei_end + 1),
                        "SINGLE stream with engine_init must emit adjacent CTRL_77 r45=0 (7700002d_00000000) and r44=1 (7700002c_00000001) immediately after engine_init",
                    );
                // The published USB NPU stick files clear r5 later.
                } else if movi_r5_zero_before_first_mac && !npu40u {
                    let r5_adjacent = insts.get(ei_end + 3).copied().is_some_and(writes_r5_zero);
                    if !r5_adjacent {
                        report.err(
                            format!("{loc_label}[word {}]", ei_end + 3),
                            "SINGLE stream emitting movi(r5, 0) before first MAC_EXEC must place it immediately after CTRL_77 r45=0 / r44=1",
                        );
                    }
                }
            }
        }

        if is_glocal {
            let mut active_ch0_dep: Option<(usize, u32)> = None;
            let mut regs: [Option<u32>; 64] = [None; 64];
            let mut seen_engine_init = false;
            for (idx, inst) in insts.iter().enumerate() {
                if inst.hi == 0x0400_0000 && inst.lo == 0x0042_0042 {
                    report.err(
                        format!("{loc_label}[word {idx}]"),
                        "GLOCAL stream uses SINGLE-only u=1 weight DEP 04000000_00420042; fence via 04000000_08400042 -> DMA_2D(u=1) -> 70000000_08400840 -> 04000000_00420840 -> DMA_SYNC(u=1)",
                    );
                } else if crate::startup::is_first_load_gate(*inst, false)
                    || (inst.hi == 0x0400_0000 && inst.lo == 0x0020_0278)
                {
                    report.err(
                        format!("{loc_label}[word {idx}]"),
                        "GLOCAL stream starts its first load without waiting for the cluster barrier (0x0800)",
                    );
                } else if inst.hi == 0x0400_0000 && inst.lo == 0x0040_0440 {
                    report.err(
                        format!("{loc_label}[word {idx}]"),
                        "GLOCAL stream uses SINGLE-only epilogue DEP 04000000_00400440 instead of 0x70 completion handshake",
                    );
                }

                let op = inst.major_opcode();
                match op {
                    0x20 => {
                        regs[(inst.hi & 0x3f) as usize] = Some(inst.lo);
                    }
                    0x24 => {
                        let r_hi = ((inst.hi >> 6) & 0x3f) as usize;
                        let r_lo = (inst.hi & 0x3f) as usize;
                        regs[r_hi] = Some(inst.lo >> 16);
                        regs[r_lo] = Some(inst.lo & 0xffff);
                    }
                    0x2c => {
                        regs[(inst.hi & 0x3f) as usize] = None;
                        regs[((inst.hi >> 6) & 0x3f) as usize] = None;
                    }
                    0x2e | 0x30 | 0x32 | 0x48 | 0x49 | 0x4c | 0x4d | 0x50 | 0x54 | 0x56 => {
                        regs[(inst.hi & 0x3f) as usize] = None;
                    }
                    _ => {}
                }

                if op == 0x04 && ((inst.hi >> 20) & 0xf) == 0 {
                    active_ch0_dep = Some((idx, inst.lo));
                    if crate::startup::is_first_load_gate(*inst, true)
                        || (inst.hi == 0x0400_0000 && matches!(inst.lo, 0x0020_0278 | 0x0020_0a78))
                    {
                        seen_engine_init = true;
                    }
                } else if op == 0x0c {
                    let u = ((inst.hi >> 21) & 0x7) as u8;
                    let is_sync = (inst.hi & 0x001f_ffff) == 0 && inst.lo == 0x0001_0000;
                    let dep_taken = active_ch0_dep.take();
                    if !is_sync && u == 1 {
                        let dst_reg = ((inst.lo >> 23) & 0x3f) as usize;
                        if let Some(dst_addr) = regs[dst_reg]
                            && (0x0090_0000..0x0092_0000).contains(&dst_addr)
                        {
                            if regs[54] != Some(0x0060_0040) {
                                report.err(
                                    format!("{loc_label}[word {idx}]"),
                                    format!(
                                        "u=1 Param SRAM DMA_2D to 0x{dst_addr:08x} executes with r54={:?} instead of 0x00600040",
                                        regs[54].map(|v| format!("0x{v:08x}"))
                                    ),
                                );
                            }
                            if seen_engine_init && dst_addr == 0x0090_0000 {
                                let dep_lo = dep_taken.map(|(_, lo)| lo).unwrap_or(0);
                                if (dep_lo & 0x0240) != 0x0240 {
                                    report.err(
                                        format!("{loc_label}[word {idx}]"),
                                        format!(
                                            "GLOCAL body Param SRAM DMA_2D to 0x00900000 uses wait=0x{:04x} without u=4+u=1 barrier (0x0240)",
                                            dep_lo & 0xffff
                                        ),
                                    );
                                }
                            }
                        }
                    }
                    if let Some((dep_idx, dep_lo)) = dep_taken {
                        if !is_sync && u == 1 && (dep_lo >> 16) == 0x0140 {
                            report.err(
                                format!("{loc_label}[word {dep_idx}]"),
                                format!(
                                    "GLOCAL u=1 DEP 04000000_{dep_lo:08x} attached directly to DMA_2D at word {idx}; emit DEP(0x0040, wait) -> DMA_2D(u=1) -> DEP(0x0140, 0x0040) -> DMA_SYNC(u=1)"
                                ),
                            );
                        }
                        if !is_sync && u == 1 && dep_lo == 0x0840_0042 {
                            // Verify ordered local CTRL_70 weight-load fence before next MAC/DMA/HALT.
                            let mut stage = 0u8;
                            for tail in insts.iter().skip(idx + 1).take(16) {
                                if stage == 0 && tail.hi == 0x7000_0000 && tail.lo == 0x0840_0840 {
                                    stage = 1;
                                } else if stage == 1
                                    && tail.hi == 0x0400_0000
                                    && tail.lo == 0x0042_0840
                                {
                                    stage = 2;
                                } else if stage == 2
                                    && tail.hi == 0x0c20_0000
                                    && tail.lo == 0x0001_0000
                                {
                                    stage = 3;
                                    break;
                                } else if matches!(tail.major_opcode(), 0x10..=0x13 | 0x7c) {
                                    break;
                                }
                            }
                            if stage < 3 {
                                report.err(
                                    format!("{loc_label}[word {idx}]"),
                                    "GLOCAL u=1 weight DMA_2D (04000000_08400042) missing complete local fence 70000000_08400840 -> 04000000_00420840 -> DMA_SYNC(u=1)",
                                );
                            }
                        }
                    }
                } else if matches!(op, 0x14..=0x1b | 0x6c | 0x7c) {
                    active_ch0_dep = None;
                }
            }
        }
    }

    if blob.kind == BlobKind::Instructions {
        check_io_patches(&insts, patches.unwrap_or_default(), io, loc_label, report);
    }

    if let Some(patch_list) = patches {
        for p in patch_list {
            for &word_idx in &p.movi_sites {
                report.relocations_checked += 1;
                let wi = word_idx as usize;
                if wi >= insts.len() {
                    report.err(
                        loc_label,
                        format!(
                            "L0 MOVI relocation index {wi} out of bounds (len={})",
                            insts.len()
                        ),
                    );
                } else if !matches!(insts[wi].decode(), DecodedOp::Movi { .. }) {
                    // Bootstrap or extended forms may patch another immediate op; flag as warning.
                    report.warn(
                        format!("{loc_label}[word {wi}]"),
                        format!(
                            "L0 relocation targets {} instead of MOVI(0x20)",
                            insts[wi].decode().mnemonic()
                        ),
                    );
                }
            }
            for (list_name, list) in [
                ("L1 DMA_LOAD", &p.dma_load_sites),
                ("L2 DMA_STORE", &p.dma_store_sites),
            ] {
                for &word_idx in list {
                    report.relocations_checked += 1;
                    let wi = word_idx as usize;
                    if wi >= insts.len() {
                        report.err(
                            loc_label,
                            format!(
                                "{list_name} relocation index {wi} out of bounds (len={})",
                                insts.len()
                            ),
                        );
                    }
                }
            }
        }
    }
}

fn check_regions(
    regions: &[RlcRegion],
    blobs: &[&BinBlob],
    mode_nibble: Option<u32>,
    loc: &str,
    report: &mut ValidationReport,
) {
    let mut intervals: Vec<(u64, u64, u32)> = regions
        .iter()
        .filter(|r| r.size > 0)
        .map(|r| (r.npu_addr, r.npu_addr.saturating_add(r.size), r.kind))
        .collect();
    intervals.sort_by_key(|&(s, e, _)| (s, e));
    for w in intervals.windows(2) {
        if w[0].1 > w[1].0 {
            report.warn(
                loc,
                format!(
                    "overlapping relocation regions [0x{:x}..0x{:x}) and [0x{:x}..0x{:x})",
                    w[0].0, w[0].1, w[1].0, w[1].1
                ),
            );
        }
    }
    for r in regions {
        if (r.kind == 1 || r.kind == 2) && !r.npu_addr.is_multiple_of(4096) {
            report.err(
                loc,
                format!(
                    "I/O relocation region kind={} at 0x{:010x} is not 4 KiB-aligned",
                    r.kind, r.npu_addr
                ),
            );
        }
        for blob in blobs {
            let matched = blob.locs.iter().any(|l| {
                l.npu_addr == r.npu_addr && mode_nibble.is_none_or(|mn| (l.mode_mask & 0x0f) == mn)
            });
            if !matched {
                continue;
            }
            match blob.kind {
                BlobKind::Weights if r.kind != 5 && r.kind != 6 => {
                    report.err(
                        loc,
                        format!(
                            "Weights blob at 0x{:010x} mapped to relocation kind={} instead of kind=5/6",
                            r.npu_addr, r.kind
                        ),
                    );
                }
                BlobKind::Params | BlobKind::Lut | BlobKind::Instructions if r.kind != 6 => {
                    report.err(
                        loc,
                        format!(
                            "{:?} blob at 0x{:010x} mapped to relocation kind={} instead of kind=6",
                            blob.kind, r.npu_addr, r.kind
                        ),
                    );
                }
                _ => {}
            }
        }
    }
}

fn check_locs(locs: &[TargetLoc], size: u64, loc: &str, report: &mut ValidationReport) {
    for (i, tl) in locs.iter().enumerate() {
        check_npu_addr(tl.npu_addr, size, &format!("{loc}.loc[{i}]"), report);
    }
}

fn check_variant_io_overlaps<'a>(
    io: [(u64, u64); 2],
    resident_blobs: impl Iterator<Item = &'a BinBlob>,
    mode_nibble: u32,
    loc: &str,
    report: &mut ValidationReport,
) {
    let [(input, in_bytes), (output, out_bytes)] = io;
    let (Some(in_end), Some(out_end)) =
        (input.checked_add(in_bytes), output.checked_add(out_bytes))
    else {
        report.err(loc, "variant io_addrs range overflows u64");
        return;
    };
    if input < out_end && output < in_end {
        report.err(loc, "variant io_addrs input and output overlap");
    }
    for blob in resident_blobs.filter(|blob| !blob.data.is_empty()) {
        let mut locations = blob
            .locs
            .iter()
            .filter(|l| (l.mode_mask & 0x0f) == mode_nibble)
            .peekable();
        // The loader falls back to the first location if the mode has no explicit location.
        let fallback = if locations.peek().is_none() {
            blob.locs.first()
        } else {
            None
        };
        for l in locations.chain(fallback) {
            let start = l.npu_addr;
            let end = start.saturating_add(blob.data.len() as u64);
            if start >= NPU40_DRAM_BASE_ADDR
                && ((input < end && start < in_end) || (output < end && start < out_end))
            {
                report.err(
                    loc,
                    format!(
                        "variant io_addrs overlap {} at 0x{start:010x}",
                        blob.kind.label()
                    ),
                );
            }
        }
    }
}

fn validate_v8_gemm_variants_geometry(
    file: &N40File,
    bundle: &n40c_container::Bundle,
    inb: &[n40c_container::InbEntry],
    ivg: &[n40c_container::IvgMode],
    btag: &str,
    report: &mut ValidationReport,
) {
    use std::collections::{BTreeMap, BTreeSet};

    // Optional @MMA gemm_variants_v1 metadata cross-check against @IVG.
    let mut mma_variant_io = BTreeMap::new();
    let mut split_variants = BTreeSet::new();
    let (mma_variants, mma_variant_modes): (Option<BTreeMap<u32, u64>>, BTreeMap<u32, u32>) = file
        .mma
        .first()
        .and_then(|m| m.decode_json().ok())
        .and_then(|j| {
            j.get("n40c_sim")
                .and_then(|s| s.get("gemm_variants_v1"))
                .and_then(|g| g.get("variants"))
                .and_then(|v| v.as_array())
                .map(|arr| {
                    let mut map = BTreeMap::new();
                    let mut modes = BTreeMap::new();
                    for item in arr {
                        if let (Some(id), Some(rows)) = (
                            item.get("id").and_then(|x| x.as_u64()),
                            item.get("rows").and_then(|x| x.as_u64()),
                        ) {
                            if map.insert(id as u32, rows).is_some() {
                                report.err(btag, format!("gemm_variants_v1 lists id {id} twice"));
                            }
                            if let Some(splits) = item.get("row_splits") {
                                let sim = &j["n40c_sim"];
                                let bits = sim["ops"][0]["kind"]["Linear"]["bits"].as_u64();
                                if !matches!(bits, Some(4 | 6 | 8)) {
                                    report.err(btag, "GEMM row split requires W4, W6 or W8");
                                } else if splits.as_u64() == Some(2)
                                    && matches!(rows, 2..=64 | 128)
                                    && sim["in_act_bits"] == 16
                                    && sim["out_act_bits"] == 16
                                    && item["input_layout"] == "planar_tile_major"
                                    && item["output_layout"] == "planar_per_oc_tile"
                                {
                                    split_variants.insert(id as u32);
                                } else {
                                    report.err(btag, "invalid GEMM row split");
                                }
                            }
                            if let Some(addrs) = item.get("io_addrs") {
                                let pair =
                                    addrs.as_array().and_then(|addrs| match addrs.as_slice() {
                                        [input, output] => input.as_u64().zip(output.as_u64()),
                                        _ => None,
                                    });
                                match pair {
                                    Some((input, output)) if rows > 1 => {
                                        mma_variant_io.insert(id as u32, [input, output]);
                                    }
                                    _ => report.err(btag, "invalid variant io_addrs"),
                                }
                            }
                            if let Some(cm) = item.get("core_mode").and_then(|x| x.as_str()) {
                                let nib = match cm {
                                    "single" => Some(0u32),
                                    "global4" => Some(3u32),
                                    "global8" => Some(4u32),
                                    _ => None,
                                };
                                if let Some(n) = nib {
                                    modes.insert(id as u32, n);
                                }
                            }
                        }
                    }
                    (Some(map), modes)
                })
        })
        .unwrap_or((None, BTreeMap::new()));

    let Some(in_desc) = bundle.inputs.first() else {
        return;
    };
    let Some(out_desc) = bundle.outputs.first() else {
        return;
    };
    let in_row_padded = u64::from(in_desc.padded_shape[1]) * u64::from(in_desc.padded_shape[2]);
    let out_row_padded = u64::from(out_desc.padded_shape[1]) * u64::from(out_desc.padded_shape[2]);
    if in_row_padded == 0 || out_row_padded == 0 {
        return;
    }

    for mode in ivg {
        let mode_nibble = mode.mode_id & 0x0f;
        let in_addr = in_desc
            .locs
            .iter()
            .find(|l| (l.mode_mask & 0x0f) == mode_nibble)
            .or_else(|| in_desc.locs.first())
            .map(|l| l.npu_addr);
        let out_addr = out_desc
            .locs
            .iter()
            .find(|l| (l.mode_mask & 0x0f) == mode_nibble)
            .or_else(|| out_desc.locs.first())
            .map(|l| l.npu_addr);
        let (Some(in_addr), Some(out_addr)) = (in_addr, out_addr) else {
            continue;
        };
        if in_addr < NPU40_DRAM_BASE_ADDR || out_addr < NPU40_DRAM_BASE_ADDR {
            continue;
        }
        for iv in &mode.variants {
            let exact_rows = iv
                .conds
                .iter()
                .find(|c| c.cond_type == 3 && c.axis == 8193 && c.op == 5)
                .map(|c| c.value);
            let Some(rows) = exact_rows else {
                if let Some(ref mma_map) = mma_variants
                    && mma_map.contains_key(&iv.variant_idx)
                {
                    report.err(
                        format!("{btag}.@IVG[var={}]", iv.variant_idx),
                        "gemm_variants_v1 variant lacks exact @IVG row condition",
                    );
                }
                continue;
            };
            if let Some(ref mma_map) = mma_variants {
                match mma_map.get(&iv.variant_idx) {
                    Some(&mma_rows) if mma_rows == rows => {}
                    Some(&mma_rows) => {
                        report.err(
                            format!("{btag}.@IVG[var={}]", iv.variant_idx),
                            format!(
                                "@IVG rows={rows} disagrees with @MMA gemm_variants_v1 rows={mma_rows}"
                            ),
                        );
                    }
                    None => {
                        report.err(
                            format!("{btag}.@IVG[var={}]", iv.variant_idx),
                            "@IVG variant missing from @MMA gemm_variants_v1",
                        );
                    }
                }
            }
            if rows == 0 {
                report.err(
                    format!("{btag}.@IVG[var={}]", iv.variant_idx),
                    "variant declares rows=0",
                );
                continue;
            }
            let Some(in_limit) = rows.checked_mul(in_row_padded) else {
                report.err(
                    format!("{btag}.@IVG[var={}]", iv.variant_idx),
                    "variant input byte span overflows u64",
                );
                continue;
            };
            let Some(out_limit) = rows.checked_mul(out_row_padded) else {
                report.err(
                    format!("{btag}.@IVG[var={}]", iv.variant_idx),
                    "variant output byte span overflows u64",
                );
                continue;
            };

            let vtag = format!("{btag}.@INB[var={},rows={rows}]", iv.variant_idx);
            let var_entries: Vec<&n40c_container::InbEntry> = inb
                .iter()
                .filter(|e| {
                    e.variant_id == iv.variant_idx
                        && e.blob
                            .locs
                            .iter()
                            .any(|l| (l.mode_mask & 0x0f) == mode_nibble)
                })
                .collect();

            let dedicated_io = mma_variant_io.get(&iv.variant_idx);
            let [variant_in, variant_out] = dedicated_io.copied().unwrap_or([in_addr, out_addr]);
            if dedicated_io.is_some() {
                if var_entries.iter().any(|entry| {
                    [(1, variant_in, in_limit), (2, variant_out, out_limit)]
                        .into_iter()
                        .any(|(kind, addr, len)| {
                            !entry
                                .regions
                                .iter()
                                .any(|r| r.kind == kind && r.npu_addr == addr && r.size >= len)
                        })
                }) {
                    report.err(&vtag, "relocation regions do not cover variant io_addrs");
                    continue;
                }
                for entry in &var_entries {
                    for patch in &entry.patches {
                        let base = patch.base_addr;
                        if !entry
                            .regions
                            .iter()
                            .any(|r| base >= r.npu_addr && base - r.npu_addr < r.size)
                        {
                            report.err(
                                &vtag,
                                format!(
                                    "patch base 0x{base:010x} lies outside its relocation regions"
                                ),
                            );
                        }
                    }
                }
                let programs = inb.iter().filter(|entry| {
                    mode.variants
                        .iter()
                        .any(|v| v.variant_idx == entry.variant_id)
                });
                check_variant_io_overlaps(
                    [(variant_in, in_limit), (variant_out, out_limit)],
                    bundle.blobs.iter().chain(programs.map(|entry| &entry.blob)),
                    mode_nibble,
                    &vtag,
                    report,
                );
            }
            let Some(in_ddr_off) = variant_in.checked_sub(NPU40_DRAM_BASE_ADDR) else {
                report.err(&vtag, "invalid variant input address");
                continue;
            };
            let Some(out_ddr_off) = variant_out.checked_sub(NPU40_DRAM_BASE_ADDR) else {
                report.err(&vtag, "invalid variant output address");
                continue;
            };

            let mut inst_by_addr: BTreeMap<u64, &n40c_container::InbEntry> = BTreeMap::new();
            let mut inst_count = 0usize;
            let mut boot_entries: Vec<(usize, &n40c_container::InbEntry)> = Vec::new();
            let mut boot_seqs: BTreeSet<usize> = BTreeSet::new();
            for entry in &var_entries {
                match entry.blob.kind {
                    BlobKind::Instructions => {
                        inst_count += 1;
                        if let Some(addr) = entry
                            .blob
                            .locs
                            .iter()
                            .find(|l| (l.mode_mask & 0x0f) == mode_nibble)
                            .map(|l| l.npu_addr)
                            && inst_by_addr.insert(addr, entry).is_some()
                        {
                            report.err(
                                &vtag,
                                format!("duplicate instruction DDR address 0x{addr:010x}"),
                            );
                        }
                    }
                    BlobKind::Bootstrap => {
                        for loc in entry
                            .blob
                            .locs
                            .iter()
                            .filter(|l| (l.mode_mask & 0x0f) == mode_nibble)
                        {
                            if let Some(seq) = exact_imem_base_to_core_seq(loc.npu_addr) {
                                if !boot_seqs.insert(seq) {
                                    report.err(
                                        &vtag,
                                        format!("duplicate IMEM bootstrap for core seq {seq}"),
                                    );
                                } else {
                                    boot_entries.push((seq, entry));
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }

            let eff_mode_nibble = mma_variant_modes
                .get(&iv.variant_idx)
                .copied()
                .unwrap_or(mode_nibble);
            let split = split_variants.contains(&iv.variant_idx);
            if split {
                if eff_mode_nibble != 4
                    || !matches!(rows, 2..=64 | 128)
                    || (rows == 128 && in_row_padded != 8192)
                    || !out_row_padded.is_multiple_of(128)
                    || out_row_padded / 128 < 8
                {
                    report.err(&vtag, "row split requires a Global8 O16 prompt");
                    continue;
                }
                boot_entries.sort_by_key(|(seq, _)| *seq);
            }
            let (expected_inst_count, is_global) = match eff_mode_nibble {
                0 => {
                    if boot_seqs.len() != 1
                        || !matches!(boot_seqs.iter().next().copied(), Some(1..=4 | 6..=9))
                    {
                        report.err(
                            &vtag,
                            format!(
                                "Single variant requires exactly 1 local IMEM bootstrap, got {boot_seqs:?}"
                            ),
                        );
                        continue;
                    }
                    (1usize, false)
                }
                3 => {
                    if boot_seqs.len() != 1 || !boot_seqs.contains(&0) {
                        report.err(
                            &vtag,
                            format!(
                                "Global4 variant requires IMEM bootstrap {{0}}, got {boot_seqs:?}"
                            ),
                        );
                        continue;
                    }
                    (5usize, true)
                }
                4 => {
                    if boot_seqs.len() != 2 || !boot_seqs.contains(&0) || !boot_seqs.contains(&5) {
                        report.err(
                            &vtag,
                            format!(
                                "Global8 variant requires IMEM bootstraps {{0, 5}}, got {boot_seqs:?}"
                            ),
                        );
                        continue;
                    }
                    (10usize, true)
                }
                _ => continue,
            };

            if inst_count != expected_inst_count {
                report.err(
                    &vtag,
                    format!(
                        "variant requires {expected_inst_count} instruction blobs for mode 0x{mode_nibble:x}, found {inst_count}"
                    ),
                );
                continue;
            }

            let mut local_blobs: Vec<(u64, &n40c_container::InbEntry)> = Vec::new();
            let mut used_inst_addrs: BTreeSet<u64> = BTreeSet::new();
            let mut chain_ok = true;
            for (seq, boot) in &boot_entries {
                let Some((target_ddr, load_bytes)) = extract_bootstrap_target(&boot.blob.data)
                else {
                    report.err(
                        &vtag,
                        format!("IMEM bootstrap seq {seq} has no valid DDR->IMEM load"),
                    );
                    chain_ok = false;
                    continue;
                };
                let Some(&target_entry) = inst_by_addr.get(&target_ddr) else {
                    report.err(
                        &vtag,
                        format!(
                            "IMEM bootstrap seq {seq} targets DDR 0x{target_ddr:010x} not owned by variant {}",
                            iv.variant_idx
                        ),
                    );
                    chain_ok = false;
                    continue;
                };
                if load_bytes < target_entry.blob.data.len() as u64 {
                    report.err(
                        &vtag,
                        format!(
                            "IMEM bootstrap seq {seq} loads {load_bytes} B < target stream {} B",
                            target_entry.blob.data.len()
                        ),
                    );
                    chain_ok = false;
                    continue;
                }
                if !boot.patches.iter().any(|p| p.base_addr == target_ddr) {
                    report.err(
                        &vtag,
                        format!(
                            "IMEM bootstrap seq {seq} missing relocation patch for target 0x{target_ddr:010x}"
                        ),
                    );
                    chain_ok = false;
                    continue;
                }
                used_inst_addrs.insert(target_ddr);
                if !is_global {
                    local_blobs.push((target_ddr, target_entry));
                } else {
                    let Some(local_loads) = extract_controller_local_loads(&target_entry.blob.data)
                    else {
                        report.err(
                            &vtag,
                            format!(
                                "Global controller at 0x{target_ddr:010x} (seq {seq}) does not load all 4 local core IMEMs"
                            ),
                        );
                        chain_ok = false;
                        continue;
                    };
                    for (c, (laddr, lbytes)) in local_loads.into_iter().enumerate() {
                        let Some(&lentry) = inst_by_addr.get(&laddr) else {
                            report.err(
                                &vtag,
                                format!(
                                    "Global controller seq {seq} local core {c} targets DDR 0x{laddr:010x} missing from variant {}",
                                    iv.variant_idx
                                ),
                            );
                            chain_ok = false;
                            continue;
                        };
                        if lbytes != lentry.blob.data.len() as u64 {
                            report.err(
                                &vtag,
                                format!(
                                    "Global controller seq {seq} local core {c} load length {lbytes} B != blob length {} B",
                                    lentry.blob.data.len()
                                ),
                            );
                            chain_ok = false;
                            continue;
                        }
                        if !used_inst_addrs.insert(laddr) {
                            report.err(
                                &vtag,
                                format!(
                                    "Global controller seq {seq} reuses local instruction DDR 0x{laddr:010x}"
                                ),
                            );
                            chain_ok = false;
                            continue;
                        }
                        local_blobs.push((laddr, lentry));
                    }
                }
            }
            if !chain_ok || used_inst_addrs.len() != expected_inst_count {
                continue;
            }

            let mut all_out_intervals: Vec<(u64, u64)> = Vec::new();
            let mut any_trace_err = false;
            for (worker, (laddr, lentry)) in local_blobs.iter().enumerate() {
                let slice = split.then(|| SplitRows::worker(rows, out_row_padded / 128, worker));
                let expected_rows = slice.map_or(rows, |s| s.count);
                if let Ok(insts) = decode_stream(&lentry.blob.data) {
                    check_io_patches(
                        &insts,
                        &lentry.patches,
                        &[vec![(variant_in, in_limit)], vec![(variant_out, out_limit)]],
                        &format!("{vtag} local stream 0x{laddr:010x}"),
                        report,
                    );
                }
                match trace_local_gemm_geometry(
                    &lentry.blob.data,
                    in_ddr_off,
                    in_limit,
                    out_ddr_off,
                    out_limit,
                    slice,
                ) {
                    Ok(tr) => {
                        if !tr.halted {
                            any_trace_err = true;
                            report.err(
                                &vtag,
                                format!(
                                    "local stream 0x{laddr:010x} did not reach HALT within trace budget"
                                ),
                            );
                        }
                        if tr.mac_count == 0 {
                            any_trace_err = true;
                            report.err(
                                &vtag,
                                format!("local stream 0x{laddr:010x} executes zero MAC_EXEC ops"),
                            );
                        }
                        if let Some(&bad_m) = tr
                            .mac_m_rows
                            .iter()
                            .find(|&&m| u64::from(m) != expected_rows)
                        {
                            any_trace_err = true;
                            report.err(
                                &vtag,
                                format!(
                                    "local stream 0x{laddr:010x} executes MAC_EXEC M={bad_m}, expected {expected_rows} of {rows} rows"
                                ),
                            );
                        }
                        if tr.in_load_count == 0 || tr.out_store_count == 0 {
                            any_trace_err = true;
                            report.err(
                                &vtag,
                                format!(
                                    "local stream 0x{laddr:010x} missing input DMA_LOAD ({}) or output DMA_STORE ({})",
                                    tr.in_load_count, tr.out_store_count
                                ),
                            );
                        }
                        if let Some(oob) = tr.out_of_bounds_msg {
                            any_trace_err = true;
                            report.err(&vtag, format!("local stream 0x{laddr:010x}: {oob}"));
                        }
                        all_out_intervals.extend(tr.out_store_intervals);
                    }
                    Err(e) => {
                        any_trace_err = true;
                        report.err(&vtag, format!("local stream 0x{laddr:010x}: {e}"));
                    }
                }
            }
            if !any_trace_err {
                all_out_intervals.sort_by_key(|&(s, e)| (s, e));
                let expected_end = out_ddr_off.saturating_add(out_limit);
                let mut cursor = out_ddr_off;
                let mut coverage_ok = !all_out_intervals.is_empty();
                for &(s, e) in &all_out_intervals {
                    if s < cursor {
                        report.err(
                            &vtag,
                            format!(
                                "variant output DMA_STORE overlap: [0x{s:x}..0x{e:x}) overlaps already-written bytes up to 0x{cursor:x}"
                            ),
                        );
                        coverage_ok = false;
                        break;
                    }
                    if s > cursor {
                        report.err(
                            &vtag,
                            format!(
                                "variant output DMA_STORE uncovered gap [0x{cursor:x}..0x{s:x}) inside expected window [0x{out_ddr_off:x}..0x{expected_end:x})"
                            ),
                        );
                        coverage_ok = false;
                        break;
                    }
                    cursor = e;
                }
                if coverage_ok && cursor != expected_end {
                    report.err(
                        &vtag,
                        format!(
                            "variant output DMA_STORE coverage ended at 0x{cursor:x}, expected 0x{expected_end:x} ({out_limit} B)"
                        ),
                    );
                }
            }
        }
    }
}

/// Largest post-MAC `byte[496]` base: the hardware reads 6 bits, bit 7 enables the PWL LUT and
/// bit 6 must stay clear.
const O16_PARAM_BASE_MAX: u8 = 63;
/// Largest O16 lane right shift `base + nibble - 15`.
const O16_PARAM_EXP_MAX: i32 = 48;

/// Check every 512-byte post-MAC tile of an O16 bundle's parameter blobs against the hardware
/// limits (zero padding tiles pass).
fn check_o16_params(b: &n40c_container::Bundle, btag: &str, report: &mut ValidationReport) {
    for (bi, blob) in b.blobs.iter().enumerate() {
        if blob.kind != BlobKind::Params {
            continue;
        }
        for (t, tile) in blob.data.as_chunks::<512>().0.iter().enumerate() {
            let base = tile[496];
            let max_nib = tile[448..480]
                .iter()
                .flat_map(|&x| [x & 0x0f, x >> 4])
                .max()
                .unwrap_or(0);
            let exp = i32::from(base & O16_PARAM_BASE_MAX) + i32::from(max_nib) - 15;
            if base > O16_PARAM_BASE_MAX || exp > O16_PARAM_EXP_MAX {
                report.err(
                    format!("{btag}.@BIN[{bi}] O16 tile {t}"),
                    format!(
                        "post-MAC base byte 0x{base:02x} / lane shift {exp} exceeds the O16 limits (base <= {O16_PARAM_BASE_MAX}, shift <= {O16_PARAM_EXP_MAX})"
                    ),
                );
            }
            // Lanes with a nonzero multiplier (bytes 192..448 hold the four multiplier planes).
            let min_active = (0..64)
                .filter(|&lane| (192..448).step_by(64).any(|plane| tile[plane + lane] != 0))
                .map(|lane| {
                    let nib = (tile[448 + lane / 2] >> (4 * (lane % 2))) & 0x0f;
                    i32::from(base & O16_PARAM_BASE_MAX) + i32::from(nib) - 15
                })
                .min();
            if let Some(min) = min_active
                && min < 0
            {
                report.warn(
                    format!("{btag}.@BIN[{bi}] O16 tile {t}"),
                    format!(
                        "lane shift {min} is below 0: the hardware shifts right only, so that lane gets no scale"
                    ),
                );
            }
        }
    }
}

/// Whether a bundle's first output is laid out as O16: two bytes per channel, padded to 64
/// channels (`padded_shape[2] == 2 * align64(logical_shape[2])`), the rule the cached simulator
/// uses when no plan says so. An O8 output padded to exactly that width would also match; no
/// in-tree emitter writes one. O8 parameter tiles are not checked here: O8 blobs can hold inline
/// LUT records, so 512-byte tile boundaries are not known without the plan; the lowerers check
/// every O8 tile they emit.
fn output_shape_is_o16(b: &n40c_container::Bundle) -> bool {
    b.outputs.first().is_some_and(|t| {
        let c = t.logical_shape[2] as usize;
        c > 0 && t.padded_shape[2] as usize == 2 * c.div_ceil(64) * 64
    })
}

/// Check container structure, relocations, ISA layout and the O16 parameter limits only.
/// Use `n40c_sim::validate_container` for runnable binaries to enforce PCIe NPU card rules 1–5.
pub fn validate_container(file: &N40File) -> ValidationReport {
    let mut report = ValidationReport::default();
    let npu40u = file.header.target_arch == TARGET_ARCH_NPU40U_RB_USB;
    // `@MMA["n40c_sim"].out_act_bits` marks a 16-bit-output (O16) subgraph; without it, a
    // bundle whose output shape is O16 is checked as one.
    let mma_o16 = file
        .mma
        .first()
        .and_then(|m| m.decode_json().ok())
        .and_then(|j| j.get("n40c_sim")?.get("out_act_bits")?.as_u64())
        == Some(16);

    if file.header.flags != 0 {
        report.warn(
            "header.flags",
            format!("non-zero container flags 0x{:08x}", file.header.flags),
        );
    }
    if file.bundles.is_empty() {
        report.err("@BDY", "container has zero bundles");
        return report;
    }

    for (bi, b) in file.bundles.iter().enumerate() {
        let btag = format!("bundle[{bi}]");
        for (ti, t) in b.inputs.iter().enumerate() {
            let bytes = u64::from(t.padded_shape[0])
                * u64::from(t.padded_shape[1])
                * u64::from(t.padded_shape[2]);
            check_locs(&t.locs, bytes, &format!("{btag}.@IPT[{ti}]"), &mut report);
            if t.scales.iter().any(|s| !s.is_finite() || *s <= 0.0) {
                report.err(
                    format!("{btag}.@IPT[{ti}]"),
                    "input tensor contains non-finite or non-positive scale",
                );
            }
        }
        for (ti, t) in b.outputs.iter().enumerate() {
            let bytes = u64::from(t.padded_shape[0])
                * u64::from(t.padded_shape[1])
                * u64::from(t.padded_shape[2]);
            check_locs(&t.locs, bytes, &format!("{btag}.@OPT[{ti}]"), &mut report);
            if t.scales.iter().any(|s| !s.is_finite() || *s <= 0.0) {
                report.err(
                    format!("{btag}.@OPT[{ti}]"),
                    "output tensor contains non-finite or non-positive scale",
                );
            }
        }

        if mma_o16 || output_shape_is_o16(b) {
            check_o16_params(b, &btag, &mut report);
        }

        // Collect ISA/bootstrap blobs in order (N40v7 @RLC groups correspond 1:1 to them even when
        // distinct core modes reuse the same DDR offset).
        let mut isa_blob_indices: Vec<usize> = Vec::new();
        for (idx, blob) in b.blobs.iter().enumerate() {
            check_locs(
                &blob.locs,
                blob.data.len() as u64,
                &format!("{btag}.@BIN[{idx}]"),
                &mut report,
            );
            if matches!(blob.kind, BlobKind::Instructions | BlobKind::Bootstrap) {
                isa_blob_indices.push(idx);
            }
        }

        // Only PCIe NPU card programs are checked for the patches of their input and output addresses.
        let io = [&b.inputs, &b.outputs].map(|tensors| {
            tensors
                .iter()
                .filter(|_| !npu40u)
                .flat_map(|t| {
                    let bytes = t.padded_shape.iter().map(|&n| u64::from(n)).product();
                    t.locs.iter().map(move |l| (l.npu_addr, bytes))
                })
                .collect()
        });

        let bundle_blobs: Vec<&BinBlob> = b.blobs.iter().collect();
        match &b.tail {
            TailSection::V7Rlc(groups) => {
                let mut checked_blob_indices = std::collections::BTreeSet::new();
                for (gi, g) in groups.iter().enumerate() {
                    let mode_nibble = g.target_blobs.first().map(|tb| tb.blob_slot & 0x0f);
                    check_regions(
                        &g.regions,
                        &bundle_blobs,
                        mode_nibble,
                        &format!("{btag}.@RLC[{gi}]"),
                        &mut report,
                    );
                    if let Some(tb) = g.target_blobs.first() {
                        // Prefer exact positional match if address matches, else find first unchecked matching addr
                        let matched_bidx = isa_blob_indices
                            .get(gi)
                            .copied()
                            .filter(|&bi| {
                                b.blobs[bi]
                                    .locs
                                    .first()
                                    .is_some_and(|l| l.npu_addr == tb.blob_addr)
                            })
                            .or_else(|| {
                                isa_blob_indices.iter().copied().find(|&bi| {
                                    !checked_blob_indices.contains(&bi)
                                        && b.blobs[bi]
                                            .locs
                                            .first()
                                            .is_some_and(|l| l.npu_addr == tb.blob_addr)
                                })
                            });
                        if let Some(bidx) = matched_bidx {
                            checked_blob_indices.insert(bidx);
                            validate_isa_blob(
                                &b.blobs[bidx],
                                Some(&g.patches),
                                &format!("{btag}.@BIN[{bidx}]"),
                                npu40u,
                                &io,
                                &mut report,
                            );
                        }
                    }
                }
                for &idx in &isa_blob_indices {
                    if !checked_blob_indices.contains(&idx) {
                        validate_isa_blob(
                            &b.blobs[idx],
                            None,
                            &format!("{btag}.@BIN[{idx}]"),
                            npu40u,
                            &io,
                            &mut report,
                        );
                    }
                }
            }
            TailSection::V8InbIvg { inb, ivg } => {
                for &idx in &isa_blob_indices {
                    validate_isa_blob(
                        &b.blobs[idx],
                        None,
                        &format!("{btag}.@BIN[{idx}]"),
                        npu40u,
                        &io,
                        &mut report,
                    );
                }
                for (ii, entry) in inb.iter().enumerate() {
                    check_locs(
                        &entry.blob.locs,
                        entry.blob.data.len() as u64,
                        &format!("{btag}.@INB[{ii}]"),
                        &mut report,
                    );
                    let mut inb_blobs = bundle_blobs.clone();
                    inb_blobs.push(&entry.blob);
                    let mode_nibble = entry.blob.locs.first().map(|l| l.mode_mask & 0x0f);
                    check_regions(
                        &entry.regions,
                        &inb_blobs,
                        mode_nibble,
                        &format!("{btag}.@INB[{ii}]"),
                        &mut report,
                    );
                    if matches!(
                        entry.blob.kind,
                        BlobKind::Instructions | BlobKind::Bootstrap
                    ) {
                        validate_isa_blob(
                            &entry.blob,
                            Some(&entry.patches),
                            &format!("{btag}.@INB[{ii}]"),
                            npu40u,
                            &io,
                            &mut report,
                        );
                    }
                }
                if ivg.is_empty() && !inb.is_empty() {
                    report.warn(
                        format!("{btag}.@IVG"),
                        "N40v8 has @INB entries but empty @IVG",
                    );
                } else if !ivg.is_empty() {
                    let mut declared_variants = std::collections::BTreeSet::new();
                    for (mi, mode) in ivg.iter().enumerate() {
                        let mut mode_seen = std::collections::BTreeSet::new();
                        for v in &mode.variants {
                            if !mode_seen.insert(v.variant_idx) {
                                report.err(
                                    format!("{btag}.@IVG[{mi}]"),
                                    format!("duplicate @IVG variant_idx {}", v.variant_idx),
                                );
                            }
                            declared_variants.insert(v.variant_idx);
                        }
                    }
                    let present_variants: std::collections::BTreeSet<u32> =
                        inb.iter().map(|e| e.variant_id).collect();
                    for &vid in &declared_variants {
                        if !present_variants.contains(&vid) {
                            report.err(
                                format!("{btag}.@IVG"),
                                format!(
                                    "@IVG declares variant_idx {vid} with no matching @INB entries"
                                ),
                            );
                        }
                    }
                    for &vid in &present_variants {
                        if !declared_variants.contains(&vid) {
                            report.err(
                                format!("{btag}.@INB"),
                                format!("@INB entry references undeclared variant_id {vid}"),
                            );
                        }
                    }

                    // Bind every GEMM variant in `@IVG` (and `@MMA` `gemm_variants_v1` if present)
                    // to complete bootstrap -> controller -> local instruction blobs and verify
                    // executed MAC row counts and DMA transfer windows directly from the ISA.
                    validate_v8_gemm_variants_geometry(file, b, inb, ivg, &btag, &mut report);
                }
            }
        }
    }

    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isa::{
        DEP_DMA_SYS_LOAD, DEP_MAC_OUT, Instruction, SRAM_ACT_0A, SRAM_ACT_1A, SRAM_DUMMY_SCRATCH,
        SRAM_PARAM_BASE, encode_stream,
    };
    use crate::startup::{program_loader, start_engines};
    use n40c_container::{
        Bundle, CoreConfig, N40Header, RlcGroup, RlcTargetBlob, TARGET_ARCH_NPU40_RB, TensorDesc,
    };

    const IN_ADDR: u64 = NPU40_DRAM_BASE_ADDR;
    const OUT_ADDR: u64 = NPU40_DRAM_BASE_ADDR + 0x1000;
    const W_ADDR: u64 = NPU40_DRAM_BASE_ADDR + 0x2000;
    const P_ADDR: u64 = NPU40_DRAM_BASE_ADDR + 0x3000;
    const ISA_ADDR: u64 = NPU40_DRAM_BASE_ADDR + 0x4000;

    /// Findings for a stream that loads from r10, with the input at `IN_ADDR` and patches for
    /// `words` that name the buffer at `base`.
    fn input_load_findings(code: &[Instruction], words: &[u32], base: u64) -> usize {
        let mut insts = code.to_vec();
        insts.push(Instruction::dma_load_1d(10, 22, 7, 6));
        let patch = RlcPatch {
            base_addr: base,
            movi_sites: words.to_vec(),
            dma_load_sites: vec![],
            dma_store_sites: vec![],
        };
        let mut report = ValidationReport::default();
        let io = [vec![(IN_ADDR, 0x1000)], vec![(OUT_ADDR, 0x1000)]];
        check_io_patches(&insts, &[patch], &io, "test", &mut report);
        report.errors().count()
    }

    #[test]
    fn io_patch_check_follows_the_address_through_scalar_words() {
        let movi = Instruction::movi;
        // rd = rs + imm, rd = ra + rb, and the pair move (r10, r11) = (rs, r0).
        let add = |rd: u32, rs: u32, imm| Instruction::new(0x4800_0000 | rs << 6 | rd, imm);
        let sum =
            |rd: u32, a: u32, b: u32| Instruction::new(0x4c00_0000 | b << 12 | a << 6 | rd, 0);
        let pair = |rs: u32| Instruction::new(0x2c00_0000 | 11 << 6 | 10, rs << 26);

        assert_eq!(input_load_findings(&[movi(10, 0)], &[0], IN_ADDR), 0);
        assert_eq!(input_load_findings(&[movi(10, 0)], &[], IN_ADDR), 1);
        // The patch names another buffer.
        assert_eq!(input_load_findings(&[movi(10, 0)], &[0], W_ADDR), 1);
        // An older value of r10 does not count, a copied one does.
        let copies = [pair(9), add(10, 9, 0x40), sum(10, 9, 8)];
        for copy in copies {
            let code = [movi(10, 0), movi(8, 0x80), movi(9, 0x100), copy];
            assert_eq!(input_load_findings(&code, &[2], IN_ADDR), 0);
            assert_eq!(input_load_findings(&code, &[0], IN_ADDR), 1);
        }
        // An offset moves the address into the input or out of it.
        let into = [movi(9, 0x2000), add(10, 9, 0u32.wrapping_sub(0x1800))];
        assert_eq!(input_load_findings(&into, &[], IN_ADDR), 1);
        assert_eq!(
            input_load_findings(&[movi(9, 0), add(10, 9, 0x1800)], &[], IN_ADDR),
            0
        );
    }

    fn single_loc(npu_addr: u64) -> TargetLoc {
        TargetLoc {
            core_id: 1,
            cluster_id: 1,
            mode_mask: 0x20,
            mem_flags: 0x3f,
            reserved: 0,
            npu_addr,
        }
    }

    fn build_single_n40(insts: Vec<Instruction>, regions: Vec<RlcRegion>) -> N40File {
        let isa_bytes = encode_stream(&insts);
        let isa_len = isa_bytes.len();
        let boot_bytes =
            program_loader((ISA_ADDR - NPU40_DRAM_BASE_ADDR) as u32, isa_len, false).to_vec();
        let blobs = vec![
            BinBlob::new(BlobKind::Weights, vec![single_loc(W_ADDR)], vec![0u8; 4096]),
            BinBlob::new(BlobKind::Params, vec![single_loc(P_ADDR)], vec![0u8; 4096]),
            BinBlob::new(
                BlobKind::Instructions,
                vec![single_loc(ISA_ADDR)],
                isa_bytes,
            ),
            BinBlob::new(
                BlobKind::Bootstrap,
                vec![single_loc(0x0000_0001_0080_0000)],
                boot_bytes,
            ),
        ];
        let mut ipt = TensorDesc {
            name: "input".to_string(),
            locs: vec![single_loc(IN_ADDR)],
            u0: 0,
            u1: 0,
            tensor_flags: 0x0002,
            dtype_code: 7,
            layout_ver: 1,
            orig_shape: [1, 1, 64],
            logical_shape: [1, 1, 64],
            padded_shape: [1, 1, 64],
            dynamic_axes: [-1, -1, -1],
            quant_mode: 0,
            scales: vec![1.0],
            scales_checksum: 0,
            zero_points: vec![],
            zp_checksum: 0,
            copy_map: None,
        };
        ipt.recompute_checksums();
        let mut opt = ipt.clone();
        opt.name = "output".to_string();
        opt.locs = vec![single_loc(OUT_ADDR)];
        opt.recompute_checksums();

        let rlc_groups = vec![
            RlcGroup {
                regions: regions.clone(),
                patches: vec![],
                target_blobs: vec![RlcTargetBlob {
                    blob_addr: ISA_ADDR,
                    blob_slot: 0,
                }],
            },
            RlcGroup {
                regions,
                patches: vec![],
                target_blobs: vec![RlcTargetBlob {
                    blob_addr: 0x0000_0001_0080_0000,
                    blob_slot: 0x14,
                }],
            },
        ];

        let mut file = N40File {
            header: N40Header {
                reserved0: 0,
                format_version: 7,
                target_arch: TARGET_ARCH_NPU40_RB,
                compiler_patch: 0,
                compiler_minor: 1,
                compiler_major: 0,
                flags: 0,
                file_checksum: 0,
                components: vec![],
            },
            mma: vec![],
            gcx: None,
            bundles: vec![Bundle {
                mta: [0, 0],
                cores: vec![CoreConfig {
                    core_id: 1,
                    cluster_id: 1,
                    mode_mask: 0x20,
                }],
                inputs: vec![ipt],
                outputs: vec![opt],
                sql: vec![],
                blobs,
                rmi: vec![],
                cad: vec![],
                tail: TailSection::V7Rlc(rlc_groups),
            }],
        };
        file.recompute_checksums();
        file
    }

    fn compliant_regions() -> Vec<RlcRegion> {
        vec![
            RlcRegion {
                npu_addr: IN_ADDR,
                size: 64,
                kind: 1,
            },
            RlcRegion {
                npu_addr: OUT_ADDR,
                size: 64,
                kind: 2,
            },
            RlcRegion {
                npu_addr: W_ADDR,
                size: 4096,
                kind: 5,
            },
            RlcRegion {
                npu_addr: P_ADDR,
                size: 4096,
                kind: 6,
            },
            RlcRegion {
                npu_addr: ISA_ADDR,
                size: 4096,
                kind: 6,
            },
        ]
    }

    /// Words 0 to 7 of a Single program.
    fn single_entry() -> Vec<Instruction> {
        let mut v = vec![
            Instruction::dep_first(0, 0, DEP_DMA_SYS_LOAD, 0),
            Instruction::dma_sync(1),
        ];
        v.extend([Instruction::branch(0, 0x40); 5]);
        v.push(Instruction::fence());
        v
    }

    fn compliant_single_insts(
        param_line_bytes: u16,
        include_ctrl77: bool,
        init_r5: bool,
        chd_before_ch9: bool,
    ) -> Vec<Instruction> {
        let mut insts = single_entry();
        insts.extend([
            Instruction::movi(54, SRAM_DUMMY_SCRATCH),
            Instruction::movi(22, SRAM_PARAM_BASE),
            Instruction::movi(26, (P_ADDR - NPU40_DRAM_BASE_ADDR) as u32),
            Instruction::movi_pair(7, 6, 1, param_line_bytes),
            Instruction::dep_first(0x0, 0, DEP_DMA_SYS_LOAD, DEP_DMA_SYS_LOAD),
            Instruction::dma_load_1d(26, 22, 7, 6),
        ]);
        insts.extend(start_engines(false));
        if include_ctrl77 {
            insts.push(Instruction::ctrl_77(45, 0));
            insts.push(Instruction::ctrl_77(44, 1));
        }
        if init_r5 {
            insts.push(Instruction::movi(5, 0));
        }
        insts.push(Instruction::movi(36, SRAM_ACT_0A));
        insts.push(Instruction::movi(37, u32::from(DEP_MAC_OUT)));
        insts.push(Instruction::movi(29, 64));
        insts.push(Instruction::movi(43, SRAM_ACT_1A));
        insts.push(Instruction::movi(35, 0x20));
        insts.push(Instruction::movi(38, 64));
        if chd_before_ch9 {
            insts.push(Instruction::sram_region(0xd, 0, 37, 0, 36, 29));
            insts.push(Instruction::sram_region(0x9, 0, 35, 0, 43, 38));
        } else {
            insts.push(Instruction::sram_region(0x9, 0, 35, 0, 43, 38));
            insts.push(Instruction::sram_region(0xd, 0, 37, 0, 36, 29));
        }
        insts.push(Instruction::halt());
        insts
    }

    #[test]
    fn validate_rejects_bad_rlc_region_kinds_and_sub4k_io_alignment() {
        let ok = build_single_n40(
            compliant_single_insts(4096, true, true, false),
            compliant_regions(),
        );
        let ok_rep = validate_container(&ok);
        assert!(
            ok_rep.is_ok(),
            "clean container failed: {:?}",
            ok_rep.findings
        );

        // Sub-4 KiB output I/O region
        let mut regs_io = compliant_regions();
        regs_io[1].npu_addr = IN_ADDR + 0x40;
        let rep_io = validate_container(&build_single_n40(
            compliant_single_insts(4096, true, true, false),
            regs_io,
        ));
        assert!(
            rep_io
                .errors()
                .any(|f| f.message.contains("not 4 KiB-aligned")),
            "expected 4 KiB I/O error, got {:?}",
            rep_io.findings
        );

        // Weights mapped to kind=3 (kv_cache)
        let mut regs_w = compliant_regions();
        regs_w[2].kind = 3;
        let rep_w = validate_container(&build_single_n40(
            compliant_single_insts(4096, true, true, false),
            regs_w,
        ));
        assert!(
            rep_w
                .errors()
                .any(|f| f.message.contains("Weights blob") && f.message.contains("kind=3")),
            "expected Weights kind error, got {:?}",
            rep_w.findings
        );

        // Params mapped to kind=4 (aux)
        let mut regs_p = compliant_regions();
        regs_p[3].kind = 4;
        let rep_p = validate_container(&build_single_n40(
            compliant_single_insts(4096, true, true, false),
            regs_p,
        ));
        assert!(
            rep_p
                .errors()
                .any(|f| f.message.contains("Params blob") && f.message.contains("kind=4")),
            "expected Params kind error, got {:?}",
            rep_p.findings
        );
    }

    #[test]
    fn validate_rejects_single_sram08_chd_before_ch9() {
        let bad = build_single_n40(
            compliant_single_insts(4096, true, true, true),
            compliant_regions(),
        );
        let rep = validate_container(&bad);
        assert!(
            rep.errors()
                .any(|f| f.message.contains("ch=0xd") && f.message.contains("before input ch=0x9")),
            "expected SRAM_08 order error, got {:?}",
            rep.findings
        );
    }

    #[test]
    fn validate_rejects_single_sub4k_cold_param_load() {
        let bad = build_single_n40(
            compliant_single_insts(512, true, true, false),
            compliant_regions(),
        );
        let rep = validate_container(&bad);
        assert!(
            rep.errors()
                .any(|f| f.message.contains("expected 4096B page transfer")),
            "expected 4096B cold ParamLoad error, got {:?}",
            rep.findings
        );
    }

    #[test]
    fn validate_rejects_single_missing_or_nonadjacent_post_init_ctrl77() {
        let missing = build_single_n40(
            compliant_single_insts(4096, false, true, false),
            compliant_regions(),
        );
        let rep = validate_container(&missing);
        assert!(
            rep.errors()
                .any(|f| f.message.contains("adjacent CTRL_77 r45=0")),
            "expected missing adjacent CTRL_77 error, got {:?}",
            rep.findings
        );

        // Non-adjacent: inserting a NOP between engine_init and CTRL_77 must also fail.
        let mut nonadj = compliant_single_insts(4096, true, true, false);
        let ctrl_pos = nonadj
            .iter()
            .position(|w| *w == Instruction::ctrl_77(45, 0))
            .expect("ctrl_77");
        nonadj.insert(ctrl_pos, Instruction::movi(20, 1));
        let rep_na = validate_container(&build_single_n40(nonadj, compliant_regions()));
        assert!(
            rep_na
                .errors()
                .any(|f| f.message.contains("adjacent CTRL_77 r45=0")),
            "expected non-adjacent CTRL_77 error, got {:?}",
            rep_na.findings
        );
    }

    #[test]
    fn validate_rejects_single_delayed_r5_zero_after_ctrl77() {
        // Reproduces pre-fix layout where movi(5, 0) appears late (just before MAC_EXEC)
        // instead of immediately after CTRL_77 r45=0 / r44=1.
        let mut insts = compliant_single_insts(4096, true, false, false);
        let halt_pos = insts.len() - 1;
        insts.insert(halt_pos, Instruction::movi(5, 0));
        insts.insert(
            halt_pos + 1,
            Instruction::mac_exec_10([0, 1, 1, 0, 0, 24, 26, 0, 0, 0], 0),
        );
        let rep = validate_container(&build_single_n40(insts, compliant_regions()));
        assert!(
            rep.errors()
                .any(|f| f.message.contains("movi(r5, 0) before first MAC_EXEC")),
            "expected delayed r5=0 error, got {:?}",
            rep.findings
        );
    }

    /// The page rule for parameters holds before the start-up only, so the validator has to find the
    /// start-up in today's programs and in those built before the gate changed.
    #[test]
    fn validate_finds_the_start_up_by_either_gate() {
        let today = crate::startup::starts_first_load(false);
        let mut earlier = today;
        earlier.lo |= u32::from(crate::DEP_DMA_ACT_LOAD);
        let program = |gate: Option<Instruction>| {
            let mut insts = single_entry();
            insts.extend(start_engines(false));
            let at = insts.iter().position(|w| *w == today).unwrap();
            // Without a gate the load below counts as a cold one.
            insts[at] = gate.unwrap_or(Instruction::dep_first(0, 0, 0, 0));
            insts.extend([
                Instruction::ctrl_77(45, 0),
                Instruction::ctrl_77(44, 1),
                Instruction::movi(5, 0),
                Instruction::movi(54, SRAM_DUMMY_SCRATCH),
                Instruction::movi(22, SRAM_PARAM_BASE),
                Instruction::movi(26, (P_ADDR - NPU40_DRAM_BASE_ADDR) as u32),
                Instruction::movi_pair(7, 6, 2, 512),
                Instruction::dep_first(0, 0, DEP_DMA_SYS_LOAD, DEP_DMA_SYS_LOAD),
                Instruction::dma_load_1d(26, 22, 7, 6),
                Instruction::halt(),
            ]);
            let report = validate_container(&build_single_n40(insts, compliant_regions()));
            report
                .errors()
                .any(|f| f.message.contains("cold Param SRAM"))
        };
        assert!(!program(Some(today)));
        assert!(!program(Some(earlier)));
        assert!(program(None));
    }

    #[test]
    fn validate_rejects_single_post_init_sub4k_param_load() {
        // Reproduces pre-fix compile_npu40_gemm single-tile stream (post-init 1x512B param load).
        let mut insts = single_entry();
        insts.extend(start_engines(false));
        insts.push(Instruction::ctrl_77(45, 0));
        insts.push(Instruction::ctrl_77(44, 1));
        insts.push(Instruction::movi(5, 0));
        insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
        insts.push(Instruction::movi(22, SRAM_PARAM_BASE));
        insts.push(Instruction::movi(
            44,
            (P_ADDR - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::movi(42, 512));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_SYS_LOAD,
            DEP_DMA_SYS_LOAD,
        ));
        insts.push(Instruction::dma_load_1d_contig(1, 44, 42, 22));
        insts.push(Instruction::halt());

        let rep = validate_container(&build_single_n40(insts, compliant_regions()));
        assert!(
            rep.errors()
                .any(|f| f.message.contains("post-init Param SRAM DMA_2D")
                    && f.message.contains("expected 4096B page transfer")),
            "expected post-init 4096B param error, got {:?}",
            rep.findings
        );
    }
}

pub use crate::silicon::{
    SRAM_REGION_MIN_ALIGN, dma_sync_u0_in_counted_loop, fence_in_counted_loop,
    find_sub_line_strided_dmas, find_unaligned_sram_regions, find_unprecedented_sram_regions,
    is_dma_sync_u0, sram_region_precedented, sub_line_strided,
};

#[cfg(test)]
mod fence_loop_tests {
    use super::fence_in_counted_loop;
    use crate::Instruction;

    fn w(hi: u32, lo: u32) -> Instruction {
        Instruction { lo, hi }
    }

    #[test]
    fn flags_fence_inside_counted_loop_only() {
        // MOVI r10,0; FENCE; ADDI r10,r10,1; BLT r10<r11 -> word 1 (byte 8)
        let looped = [
            w(0x2000_000a, 0),
            w(0x6c00_0000, 0),
            w(0x4800_028a, 1),
            Instruction::branch_eq(10, 1, 8),
            w(0x7c00_0000, 0),
        ];
        assert_eq!(fence_in_counted_loop(&looped), Some((1, 3, 1)));
        // FF14-style trampoline: FENCE then an unconditional BRANCH back to byte 8.
        let boot = [
            w(0x6800_0000, 0x40),
            w(0x2000_0008, 0),
            w(0x6c00_0000, 0),
            w(0x6800_0000, 8),
        ];
        assert_eq!(fence_in_counted_loop(&boot), None);
        // FENCE after the loop: fine.
        let after = [
            w(0x2000_000a, 0),
            w(0x4800_028a, 1),
            Instruction::branch_eq(10, 1, 8),
            w(0x6c00_0000, 0),
        ];
        assert_eq!(fence_in_counted_loop(&after), None);
        // The same loop with a u0 DMA_SYNC in the body; a u1 sync is not flagged.
        use super::dma_sync_u0_in_counted_loop;
        let synced = [
            w(0x2000_000a, 0),
            w(0x0c00_0000, 0x0001_0000),
            w(0x4800_028a, 1),
            Instruction::branch_eq(10, 1, 8),
            w(0x7c00_0000, 0),
        ];
        assert_eq!(dma_sync_u0_in_counted_loop(&synced), Some((1, 3, 1)));
        let u1 = [
            w(0x2000_000a, 0),
            w(0x0c20_0000, 0x0001_0000),
            w(0x4800_028a, 1),
            Instruction::branch_eq(10, 1, 8),
            w(0x7c00_0000, 0),
        ];
        assert_eq!(dma_sync_u0_in_counted_loop(&u1), None);
    }

    #[test]
    fn flags_sub_line_strided_transfers_only() {
        use super::{find_sub_line_strided_dmas, sub_line_strided};
        assert!(sub_line_strided(32, 2, 32, 64));
        assert!(sub_line_strided(32, 2, 64, 32));
        assert!(!sub_line_strided(32, 2, 32, 32));
        assert!(!sub_line_strided(32, 1, 32, 64));
        assert!(!sub_line_strided(64, 4, 64, 128));
        // MOVI r10=32 (len), r11=64 (dst stride), r12=2 (lines), r13=32 (src stride); then a u=5
        // DMA_2D with src_stride r13, len r10, lines r12 (hi&7 = 1, lo>>29 = 4), dst_stride r11.
        let dma_hi = 0x0c00_0000 | (5 << 21) | (13 << 9) | (10 << 3) | 1;
        let dma_lo = (4 << 29) | (11 << 17);
        let words = [
            w(0x2000_000a, 32),
            w(0x2000_000b, 64),
            w(0x2000_000c, 2),
            w(0x2000_000d, 32),
            w(dma_hi, dma_lo),
        ];
        assert_eq!(find_sub_line_strided_dmas(&words), vec![4]);
    }

    #[test]
    fn flags_sram_regions_below_4k_alignment() {
        use super::find_unaligned_sram_regions;
        use crate::Instruction;
        // MOVI r28 = 0x0020_0040, then SRAM_08 ch=3 with the address in r28 and the length in r36.
        let region = Instruction::sram_region(3, 0, 0, 0, 28, 36);
        let moved = [w(0x2000_001c, 0x0020_0040), region];
        assert_eq!(find_unaligned_sram_regions(&moved), vec![1]);
        let slot = [w(0x2000_001c, 0x0020_1000), region];
        assert!(find_unaligned_sram_regions(&slot).is_empty());
        use super::{find_unprecedented_sram_regions, sram_region_precedented};
        assert_eq!(find_unprecedented_sram_regions(&slot), vec![1]);
        assert!(sram_region_precedented(3, 0x0010_1000));
        assert!(!sram_region_precedented(5, 0x0010_1000));
        assert!(sram_region_precedented(5, 0x0020_0000));
    }

    #[test]
    fn flags_input_region_numbers_above_three() {
        use crate::{Instruction, find_input_regions_out_of_range};
        for (channel, number, bad) in [(9, 3, false), (9, 4, true), (10, 5, true), (13, 47, false)]
        {
            let words = [
                w(0x2000_001c, 0x0020_0000),
                w(0x2000_0017, number),
                Instruction::sram_region(channel, 23, 0, 0, 28, 36),
            ];
            let hits = find_input_regions_out_of_range(&words);
            assert_eq!(
                hits,
                if bad { vec![2] } else { vec![] },
                "{channel} {number}"
            );
            let mut errors = 0;
            crate::silicon::validate_entry(&words, 0, Some(&[0; 64]), false, |_, _| errors += 1);
            assert_eq!(errors, usize::from(bad));
        }
    }
}
