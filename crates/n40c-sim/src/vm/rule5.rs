// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Rule 5 structural ISA checks for u1 weight fills, SFU fills, and replayed MACs.

use std::collections::BTreeSet;
use std::io::{self, Write};

use n40c_container::{BinBlob, BlobKind, Bundle, N40File, TailSection};
use n40c_isa::{
    DEP_DMA_SYS_LOAD, Instruction, SRAM_GLOBAL_IMEM_BASE, SRAM_IMEM_BASE, SRAM_WEIGHT_B1,
    decode_stream, silicon,
};
use serde::{Deserialize, Serialize};

use crate::SimError;
use crate::dma::{DmaDecoded, DmaGeometry, DmaRegisters, decode_dma_op};
use crate::numerics::MacWeightFormat;
use crate::sram::{LOCAL_ACT_END, LOCAL_WEIGHT_END, LOCAL_WEIGHT_START, LocalSram};
use crate::timing::decode::decode_10_regs;

use super::{VmConfig, enforce_hardwired_regs, execute_branch_op, execute_scalar_op};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
pub(super) enum Context {
    Straight,
    Target,
    Loop,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
struct Fill {
    chunk: u32,
    lines: u32,
    src_stride: u32,
    dst_stride: u32,
    dst: u32,
    context: Context,
}

impl Fill {
    fn touches_range(&self, start: u32, end: u32) -> bool {
        if self.lines == 0 || self.chunk == 0 {
            return false;
        }
        let extent = u64::from(self.lines - 1) * u64::from(self.dst_stride) + u64::from(self.chunk);
        let fill_start = u64::from(self.dst);
        let fill_end = fill_start + extent;
        fill_start < u64::from(end) && fill_end > u64::from(start)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
struct Mac {
    opcode: u8,
    flags: u8,
    operands: [u32; 10],
    r48_to_r63: [u32; 16],
    context: Context,
}

type Pair = (Fill, Mac);
/// `[opcode, M, K, r52, r53, r56, r60, r61]` of a replayed MAC.
pub type ReplayGeometry = [u32; 8];

/// Core mode a stream targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ReplayMode {
    Single,
    Global4,
    Global8,
    /// Unspecified core mode.
    Unknown,
}

impl ReplayMode {
    /// Mode nibble of a container location.
    fn from_mask(mode_mask: u32) -> Self {
        match mode_mask & 0xf {
            0 => Self::Single,
            3 => Self::Global4,
            4 => Self::Global8,
            _ => Self::Unknown,
        }
    }
}

/// Mode, widths, and register geometry of a replayed MAC.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(from = "ReplayTuple", into = "ReplayTuple")]
pub struct ReplayKey {
    pub mode: ReplayMode,
    /// Weight, input and output bits. 0 for weights indicates resident `regs[6]` code 11.
    pub widths: [u8; 3],
    pub geometry: ReplayGeometry,
}

impl ReplayKey {
    /// Returns whether this replay key is structurally valid under the ISA rules.
    pub fn has_precedent(&self) -> bool {
        self.mode != ReplayMode::Unknown && is_valid_replay_geometry(self.widths, self.geometry)
    }
}

/// `[mode, weight bits, input bits, output bits, geometry]`.
type ReplayTuple = (ReplayMode, u8, u8, u8, ReplayGeometry);

impl From<ReplayTuple> for ReplayKey {
    fn from((mode, w, a, o, geometry): ReplayTuple) -> Self {
        Self {
            mode,
            widths: [w, a, o],
            geometry,
        }
    }
}

impl From<ReplayKey> for ReplayTuple {
    fn from(key: ReplayKey) -> Self {
        let [w, a, o] = key.widths;
        (key.mode, w, a, o, key.geometry)
    }
}

/// Structural ISA legality check for a replayed MAC geometry.
fn is_valid_replay_geometry(widths: [u8; 3], geometry: ReplayGeometry) -> bool {
    let [w, a, o] = widths;
    let [op, m, k, r52, r53, r56, r60, r61] = geometry;
    let Some(row_bytes) = m.checked_mul(64) else {
        return false;
    };
    op == 19
        && matches!(w, 2 | 4 | 8)
        && matches!(a, 8 | 16)
        && matches!(o, 8 | 16)
        && m >= 1
        && k >= 64
        && k.is_multiple_of(64)
        && r60 == row_bytes
        && r61 == row_bytes
        && r52.is_multiple_of(row_bytes)
        && r53.is_multiple_of(row_bytes)
        && r56.is_multiple_of(64)
}

/// Supported byte lengths for one SFU 0x12 zero fill (non-zero 64-byte line multiples).
fn valid_sfu_fill_bytes(bytes: u32) -> bool {
    bytes > 0 && bytes.is_multiple_of(64)
}

/// Activation widths from the plane distances in r63: input in the low half, output in the high.
fn activation_bits(r63: u32) -> [u8; 2] {
    [r63 & 0xffff, r63 >> 16].map(|distance| if distance == 0 { 8 } else { 16 })
}

fn weight_bits(reg6: u32) -> u8 {
    [8, 4, 2, 0][(reg6 >> 14 & 3) as usize]
}

/// Warnings produced while checking a projection on a worker.
pub struct ReplayWarnings(Vec<ReplayKey>);

impl ReplayWarnings {
    /// Print replay warnings in the caller's order.
    pub fn print(self) {
        for key in self.0 {
            eprintln!("{}", unproven_message(&key));
        }
    }
}

/// Collect warnings during synchronous validation on this thread.
pub fn defer_warnings<T>(check: impl FnOnce() -> T) -> (T, ReplayWarnings) {
    (check(), ReplayWarnings(Vec::new()))
}

/// Diagnostic message for a replay key that fails structural validation.
pub fn unproven_message(key: &ReplayKey) -> String {
    let [w, a, o] = key.widths;
    let [_, rows, inputs, ..] = key.geometry;
    let mode = match key.mode {
        ReplayMode::Unknown => "an unnamed core mode".into(),
        mode => format!("{mode:?}"),
    };
    format!(
        "warning: replay M={rows}, K={inputs}, W{w} A{a} O{o} in {mode} has invalid ISA replay geometry {:?}",
        key.geometry
    )
}

/// Compatibility helper retained for test suites; structurally valid replays are accepted by default.
#[cfg(any(test, feature = "test-numerics"))]
#[doc(hidden)]
pub fn allow_unproven_replays_in_tests() {}

fn branch_contexts(insts: &[Instruction]) -> Vec<Context> {
    let mut contexts = vec![Context::Straight; insts.len()];
    let mut loops = Vec::new();
    for (i, word) in insts.iter().enumerate() {
        if !(word.hi == 0x6800_0000 || matches!(word.major_opcode(), 0x6a | 0x6b))
            || !word.lo.is_multiple_of(8)
        {
            continue;
        }
        let target = (word.lo / 8) as usize;
        if target < contexts.len() {
            contexts[target..(target + 2).min(insts.len())].fill(Context::Target);
        }
        if target < i {
            loops.push(target..=i);
        }
    }
    for interval in loops {
        contexts[interval].fill(Context::Loop);
    }
    contexts
}

/// Cache branch contexts while the core's instruction memory is resident.
#[derive(Clone, Debug, Default)]
pub(super) struct ImemContexts {
    generation: u64,
    contexts: Vec<Context>,
}

impl ImemContexts {
    pub(super) fn at(
        &mut self,
        sram: &LocalSram,
        core: &str,
        pc: u32,
    ) -> Result<Context, SimError> {
        let generation = sram.native_imem_generation(core, pc)?;
        if self.generation != generation {
            let insts: Vec<_> = (0..sram.imem_end_pc())
                .step_by(8)
                .map_while(|pc| sram.fetch_imem_word(core, pc).ok())
                .map(Instruction::from_le_bytes)
                .collect();
            self.contexts = branch_contexts(&insts);
            self.generation = generation;
        }
        Ok(self
            .contexts
            .get((pc / 8) as usize)
            .copied()
            .unwrap_or(Context::Straight))
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct State {
    open: Vec<Fill>,
    // A wait affects every earlier fill. Only the suffix can be independent.
    waited: usize,
    /// The stream itself has written `r54`.
    region_written: bool,
}

/// Where a word sits: the core modes its stream targets, its core and its address.
#[derive(Clone, Copy)]
pub(super) struct Site<'a> {
    pub modes: &'a [ReplayMode],
    pub core: &'a str,
    pub pc: u32,
}

impl State {
    pub(super) fn reset(&mut self) {
        self.open.clear();
        self.waited = 0;
    }

    /// `r54` names the SRAM region of a DMA and persists into subsequent warm calls. A stream
    /// that writes `r54` must restore it outside activation SRAM (`>= LOCAL_ACT_END`) before
    /// draining stores (`u5` sync) or ringing the doorbell.
    pub(super) fn check_region(
        &mut self,
        core: &str,
        pc: u32,
        word: Instruction,
        regs: &[u32; 64],
    ) -> Result<(), SimError> {
        let Instruction { hi, lo } = word;
        let op = word.major_opcode();
        let scalar = n40c_isa::scalar::ScalarRegisters::decode(op, hi, lo);
        match op {
            0x24 | 0x2c if scalar.dst_hi == 54 => self.region_written = true,
            0x20 | 0x24 | 0x2c | 0x2e | 0x48 | 0x49 | 0x4c | 0x4d if scalar.dst == 54 => {
                self.region_written = true;
            }
            0x0c if self.region_written && regs[54] < LOCAL_ACT_END => {
                let doorbell = (hi >> 21) & 7 == 1
                    && regs[usize::from(DmaRegisters::decode(hi, lo).dst)]
                        == n40c_isa::SRAM_DONE_DOORBELL;
                if doorbell || word == Instruction::dma_sync(5) {
                    return Err(SimError::MalformedDescriptor {
                        core: core.into(),
                        pc,
                        message: format!(
                            "{} requires r54=0x{:08x} outside activation SRAM (>= 0x{:08x})",
                            if doorbell { "doorbell" } else { "u5 sync" },
                            regs[54],
                            LOCAL_ACT_END
                        ),
                    });
                }
            }
            _ => {}
        }
        Ok(())
    }

    pub(super) fn observe(
        &mut self,
        Site { modes, core, pc }: Site<'_>,
        word: Instruction,
        regs: &[u32; 64],
        context: impl FnOnce() -> Result<Context, SimError>,
        census: Option<&mut Census>,
    ) -> Result<(), SimError> {
        let Instruction { hi, lo } = word;
        let opcode = word.major_opcode();
        match opcode {
            0x00 | 0x02 | 0x04..=0x06 => {
                let wait = if matches!(opcode, 0x00 | 0x02) {
                    regs[(lo & 63) as usize] as u16
                } else {
                    lo as u16
                };
                if wait & DEP_DMA_SYS_LOAD != 0 {
                    self.waited = self.open.len();
                }
            }
            0x0c if (hi >> 21) & 7 == 1 => match decode_dma_op(core, pc, hi, lo, regs, false)? {
                DmaDecoded::Sync { .. } => self.reset(),
                DmaDecoded::Transfer2d {
                    bank_src, bank_dst, ..
                } if bank_src >= 8 && bank_dst < 8 => {
                    let dma = DmaGeometry::resolve(DmaRegisters::decode(hi, lo), regs);
                    if dma.lines != 0 && dma.dst < LOCAL_WEIGHT_END {
                        let extent = u64::from(dma.lines - 1) * u64::from(dma.dst_stride)
                            + u64::from(dma.len);
                        if extent != 0
                            && u64::from(dma.dst) + extent > u64::from(LOCAL_WEIGHT_START)
                        {
                            self.open.push(Fill {
                                chunk: dma.len,
                                lines: dma.lines,
                                src_stride: dma.src_stride,
                                dst_stride: dma.dst_stride,
                                dst: dma.dst,
                                context: context()?,
                            });
                        }
                    }
                }
                _ => {}
            },
            0x6c => self.reset(),
            0x18..=0x1b => {
                let (operands, flags) = decode_10_regs(hi, lo);
                let bytes = regs[operands[1]];
                if flags == 0x12 && !valid_sfu_fill_bytes(bytes) {
                    return Err(SimError::UnsupportedSubOp {
                        core: core.into(),
                        pc,
                        unit: "SFU_EXEC",
                        detail: format!(
                            "zero fill of {bytes} bytes must be a non-zero multiple of 64 bytes"
                        ),
                        raw_hi: hi,
                        raw_lo: lo,
                    });
                }
            }
            0x10..=0x13 => {
                // Normalize the low two bits (part of the first register number) to opcode 0x13.
                let opcode = opcode | 3;
                let independent = &self.open[self.waited..];
                let replayed = regs[51] == 0;
                if !replayed && independent.is_empty() && census.is_none() {
                    return Ok(());
                }
                let (operands, flags) = decode_10_regs(hi, lo);
                let operands = operands.map(|index| regs[index]);
                let geometry = [
                    u32::from(opcode),
                    operands[1],
                    operands[5],
                    regs[52],
                    regs[53],
                    regs[56],
                    regs[60],
                    regs[61],
                ];
                let unsupported = |detail| SimError::UnsupportedSubOp {
                    core: core.into(),
                    pc,
                    unit: "MAC",
                    detail,
                    raw_hi: hi,
                    raw_lo: lo,
                };
                // Both the runtime width bits in regs[0] and r63 encode the activation widths.
                let [a, o] = activation_bits(regs[63]);
                let widths = [weight_bits(operands[6]), a, o];
                if census.is_none() && replayed {
                    let width_bits = u32::from(o == 16) << 12 | u32::from(a == 16) << 13;
                    if operands[0] & 0xb000 != width_bits {
                        return Err(unsupported(format!(
                            "rule 5b replay with regs[0]=0x{:08x} and r63=0x{:08x} disagreeing on the activation widths",
                            operands[0], regs[63]
                        )));
                    }
                    if modes.contains(&ReplayMode::Unknown) {
                        return Err(unsupported(format!(
                            "rule 5b replay geometry {geometry:x?} with W/A/O bits {widths:?} has unknown core mode"
                        )));
                    }
                    if !is_valid_replay_geometry(widths, geometry) {
                        return Err(unsupported(format!(
                            "rule 5b replay geometry {geometry:x?} with W/A/O bits {widths:?} in {modes:?} is structurally invalid"
                        )));
                    }
                }
                let key = |mode| ReplayKey {
                    mode,
                    widths,
                    geometry,
                };
                if census.is_some() || !independent.is_empty() {
                    let mac = Mac {
                        opcode,
                        flags,
                        operands,
                        r48_to_r63: std::array::from_fn(|i| regs[i + 48]),
                        context: context()?,
                    };
                    if let Some(census) = census {
                        census.macs.insert(mac);
                        if replayed {
                            census.replays.extend(modes.iter().map(|&m| key(m)));
                        }
                        census
                            .pairs
                            .extend(self.open.iter().map(|&fill| (fill, mac)));
                        census
                            .independent_pairs
                            .extend(independent.iter().map(|&fill| (fill, mac)));
                    } else {
                        // A u1 weight fill targeting the same weight bank read by the MAC requires
                        // an explicit DEP_DMA_SYS_LOAD wait. Double-buffered fills to the disjoint
                        // weight bank do not hazard the active bank.
                        let (bank_start, bank_end) = match MacWeightFormat::decode_reg6(operands[6])
                        {
                            Some((_, off)) if off >= SRAM_WEIGHT_B1 - LOCAL_WEIGHT_START => {
                                (SRAM_WEIGHT_B1, LOCAL_WEIGHT_END)
                            }
                            _ => (LOCAL_WEIGHT_START, SRAM_WEIGHT_B1),
                        };
                        if let Some(&fill) = independent
                            .iter()
                            .find(|fill| fill.touches_range(bank_start, bank_end))
                        {
                            return Err(unsupported(format!(
                                "rule 5a independent u1 weight fill {fill:x?} hazards active weight bank at MAC {mac:x?} without a DEP_DMA_SYS_LOAD wait"
                            )));
                        }
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
}

fn blobs(bundle: &Bundle) -> impl Iterator<Item = (&BinBlob, Option<u32>, String)> {
    let inb = match &bundle.tail {
        TailSection::V7Rlc(_) => &[][..],
        TailSection::V8InbIvg { inb, .. } => inb.as_slice(),
    };
    bundle
        .blobs
        .iter()
        .enumerate()
        .map(|(i, blob)| (blob, None, format!("@BIN[{i}]")))
        .chain(
            inb.iter()
                .enumerate()
                .map(|(i, entry)| (&entry.blob, Some(entry.variant_id), format!("@INB[{i}]"))),
        )
}

/// Instruction streams in both v7 bundles and v8 inline variants.
pub fn instruction_blobs(n40: &N40File) -> impl Iterator<Item = &BinBlob> {
    instruction_blobs_variant(n40, None)
}

/// Instruction streams shared by all dispatches or belonging to the selected variant.
pub fn instruction_blobs_variant(
    n40: &N40File,
    selected: Option<u32>,
) -> impl Iterator<Item = &BinBlob> {
    n40.bundles
        .iter()
        .flat_map(blobs)
        .filter_map(move |(blob, variant, _)| {
            (blob.kind == BlobKind::Instructions && includes_variant(selected, variant))
                .then_some(blob)
        })
}

fn includes_variant(selected: Option<u32>, variant: Option<u32>) -> bool {
    selected.is_none() || variant.is_none() || selected == variant
}

#[derive(Clone)]
struct Entry {
    pc: u32,
    regs: [u32; 64],
    state: State,
    unresolved: u64,
}

impl Entry {
    fn reset() -> Self {
        let mut regs = [0; 64];
        enforce_hardwired_regs(&mut regs);
        Self {
            pc: 0,
            regs,
            state: State::default(),
            unresolved: 0,
        }
    }

    fn standalone(global: bool) -> Self {
        // Without the FF14, the DDR offset and page count are unknown.
        // Do not follow branches or construct descriptors from reset values.
        Self {
            pc: 56,
            unresolved: if global { 0xf << 2 } else { 0xf << 6 },
            ..Self::reset()
        }
    }
}

struct Load {
    address: u64,
    bytes: u64,
    entry: Entry,
    global: bool,
}

/// Check rule 5 for a standalone FF40 using the standard entry points.
/// Use `crate::validate_container` to resolve the actual bootstrap state.
pub fn validate_stream(insts: &[Instruction]) -> Result<(), String> {
    if silicon::has_cold_entry(insts) {
        inspect_entry(
            insts,
            Entry::standalone(silicon::is_controller(insts)),
            &[],
            None,
            None,
        )
        .map_err(|e| format!("cold entry: {e}"))?;
    }
    inspect_entry(insts, Entry::reset(), &[], None, None)
        .map_err(|e| format!("warm entry: {e}"))?;
    Ok(())
}

/// Trace each FF14 until it replaces IMEM. Match the DDR source within the same
/// bundle and variant. A controller starts its local workers at word zero.
pub(crate) fn inspect_bundle(
    bundle: &Bundle,
    census: Option<&mut Census>,
    error: impl FnMut(String, String),
) {
    inspect_bundle_variant(bundle, None, census, error);
}

fn inspect_bundle_variant(
    bundle: &Bundle,
    selected: Option<u32>,
    mut census: Option<&mut Census>,
    mut error: impl FnMut(String, String),
) {
    let selected_blobs =
        || blobs(bundle).filter(move |(_, variant, _)| includes_variant(selected, *variant));
    let mut loads = Vec::new();
    for (blob, variant, location) in
        selected_blobs().filter(|(b, _, _)| b.kind == BlobKind::Bootstrap)
    {
        let Ok(words) = decode_stream(&blob.data) else {
            error(location, "invalid bootstrap stream".into());
            continue;
        };
        let global = blob
            .locs
            .iter()
            .any(|loc| loc.npu_addr as u32 & 0x0fff_ffff == SRAM_GLOBAL_IMEM_BASE);
        if census.is_none() {
            silicon::validate_stream(&words, true, global, |i, msg| {
                error(format!("{location}[word {i}]"), msg)
            });
        }
        match inspect_entry(
            &words,
            Entry::reset(),
            &blob_modes(blob),
            Some(global),
            census.as_deref_mut(),
        ) {
            Ok(Some(load)) => loads.push((variant, location, load, false)),
            Ok(None) => error(location, "bootstrap did not load IMEM".into()),
            Err(e) => error(location, format!("bootstrap entry: {e}")),
        }
    }
    for (blob, variant, location) in
        selected_blobs().filter(|(b, _, _)| b.kind == BlobKind::Instructions)
    {
        let Ok(words) = decode_stream(&blob.data) else {
            error(location, "invalid instruction stream".into());
            continue;
        };
        let mut matched_loads = Vec::new();
        for (boot_variant, _, load, matched) in &mut loads {
            if (boot_variant.is_none() || variant.is_none() || *boot_variant == variant)
                && blob.locs.iter().any(|loc| loc.npu_addr == load.address)
                && load.bytes >= blob.data.len() as u64
                && (load.entry.pc as usize) < blob.data.len()
            {
                *matched = true;
                matched_loads.push((load.global, load.entry.clone()));
            }
        }
        let global = silicon::is_controller(&words)
            || matched_loads.iter().any(|(boot_global, _)| *boot_global);
        let modes = blob_modes(blob);
        let mut check = |label: &str, entry: Entry, check_kicks: bool, cold_regs: bool| {
            if census.is_none() {
                let initial_regs = (entry.unresolved == 0).then_some(&entry.regs);
                let kick = if check_kicks {
                    silicon::KickCheck::Run {
                        initial_regs: cold_regs.then_some(initial_regs).flatten(),
                    }
                } else {
                    silicon::KickCheck::Skip
                };
                silicon::validate_entry_with_kick_check(
                    &words,
                    (entry.pc / 8) as usize,
                    initial_regs,
                    global,
                    kick,
                    |i, msg| {
                        error(
                            format!("{location}[word {i}]"),
                            format!("{label} entry: {msg}"),
                        )
                    },
                );
            }
            if let Err(e) = inspect_entry(&words, entry, &modes, None, census.as_deref_mut()) {
                error(location.clone(), format!("{label} entry: {e}"));
            }
        };
        if matched_loads.is_empty() {
            if silicon::has_cold_entry(&words) {
                check(
                    "cold",
                    Entry::standalone(global),
                    global && silicon::has_ff40_cold_entry(&words),
                    false,
                );
            }
        } else {
            for (_, entry) in matched_loads {
                check("cold", entry, global, true);
            }
        }
        check("warm", Entry::reset(), global, false);
    }
    for (_, location, load, matched) in loads {
        if !matched {
            error(
                location,
                format!(
                    "no complete instruction stream for IMEM load at {:#x}, entry PC {:#x}",
                    load.address, load.entry.pc
                ),
            );
        }
    }
}

/// Core modes a blob is placed for, without repeats. A blob without a location is unknown.
fn blob_modes(blob: &BinBlob) -> Vec<ReplayMode> {
    let modes: BTreeSet<_> = blob
        .locs
        .iter()
        .map(|loc| ReplayMode::from_mask(loc.mode_mask))
        .collect();
    if modes.is_empty() {
        return vec![ReplayMode::Unknown];
    }
    modes.into_iter().collect()
}

fn inspect_entry(
    insts: &[Instruction],
    entry: Entry,
    modes: &[ReplayMode],
    bootstrap: Option<bool>,
    mut census: Option<&mut Census>,
) -> Result<Option<Load>, SimError> {
    if bootstrap.is_none()
        && !insts
            .iter()
            .any(|word| matches!(word.major_opcode(), 0x10..=0x13))
    {
        return Ok(None);
    }
    let core = if bootstrap.is_some() {
        "FF14 bootstrap"
    } else {
        "FF40 stream"
    };
    let contexts = branch_contexts(insts);
    let Entry {
        mut pc,
        mut regs,
        mut state,
        mut unresolved,
    } = entry;
    // Stop malformed bootstraps that loop forever before loading the program.
    let mut boot_states = std::collections::BTreeMap::new();
    let limit = VmConfig::default().max_steps_per_core;
    for _ in 0..limit {
        if bootstrap.is_some() && boot_states.insert(pc, regs) == Some(regs) {
            return Err(SimError::MalformedDescriptor {
                core: core.into(),
                pc,
                message: "bootstrap execution repeats without loading IMEM".into(),
            });
        }
        let i = (pc / 8) as usize;
        let &word = insts.get(i).ok_or_else(|| SimError::InvalidPc {
            core: core.into(),
            pc,
        })?;
        let Instruction { hi, lo } = word;
        let op = word.major_opcode();
        if unresolved != 0 {
            use n40c_isa::scalar::{ScalarRegisters, branch_registers};
            let scalar = ScalarRegisters::decode(op, hi, lo);
            let unknown = |r: usize| unresolved & (1 << r) != 0;
            let invalid = match op {
                0x00 | 0x02 => unknown((lo & 63) as usize),
                0x0c if (hi >> 21) & 7 == 1 => DmaRegisters::decode(hi, lo)
                    .indices()
                    .into_iter()
                    .any(unknown),
                0x10..=0x13 => decode_10_regs(hi, lo).0.into_iter().any(unknown),
                0x2c | 0x2e | 0x48 | 0x49 | 0x4c | 0x4d => {
                    unknown(scalar.src) || unknown(scalar.src2)
                }
                0x6a | 0x6b => branch_registers(hi).into_iter().any(unknown),
                _ => false,
            };
            if invalid {
                return Err(SimError::MalformedDescriptor {
                    core: core.into(),
                    pc,
                    message: "rule 5 needs the bootstrap register values".into(),
                });
            }
            if matches!(op, 0x20 | 0x24 | 0x2c | 0x2e | 0x48 | 0x49 | 0x4c | 0x4d) {
                unresolved &= !(1 << scalar.dst);
                if matches!(op, 0x24 | 0x2c) {
                    unresolved &= !(1 << scalar.dst_hi);
                }
            }
        }
        if census.is_none() {
            state.check_region(core, pc, word, &regs)?;
        }
        state.observe(
            Site { modes, core, pc },
            word,
            &regs,
            || Ok(contexts[i]),
            census.as_deref_mut(),
        )?;
        match op {
            0x7c => return Ok(None),
            0x0c if bootstrap.is_some() => {
                let global = bootstrap == Some(true);
                if let DmaDecoded::Transfer2d {
                    bank_src, bank_dst, ..
                } = decode_dma_op(core, pc, hi, lo, &regs, global)?
                {
                    let dma = DmaGeometry::resolve(DmaRegisters::decode(hi, lo), &regs);
                    let imem = if global {
                        SRAM_GLOBAL_IMEM_BASE
                    } else {
                        SRAM_IMEM_BASE
                    };
                    if bank_src < 8
                        || bank_dst != u8::from(global)
                        || dma.dst != imem
                        || dma.lines == 0
                        || dma.len == 0
                        || (dma.lines > 1
                            && (dma.src_stride != dma.len || dma.dst_stride != dma.len))
                    {
                        return Err(SimError::MalformedDescriptor {
                            core: core.into(),
                            pc,
                            message: "expected contiguous DDR to IMEM bootstrap load".into(),
                        });
                    }
                    return Ok(Some(Load {
                        address: (u64::from(bank_src) << 32) | u64::from(dma.src),
                        bytes: u64::from(dma.len) * u64::from(dma.lines),
                        entry: Entry {
                            pc: pc + 8,
                            regs,
                            state,
                            unresolved,
                        },
                        global,
                    }));
                }
            }
            0x68 | 0x6a | 0x6b => {
                pc = execute_branch_op(core, pc, op, hi, lo, &regs)?;
                continue;
            }
            0x20 | 0x24 | 0x2c | 0x2e | 0x48 | 0x49 | 0x4c | 0x4d => {
                execute_scalar_op(core, pc, op, hi, lo, &mut regs)?;
                enforce_hardwired_regs(&mut regs);
            }
            0x00 if hi == 0 && lo == 0 => {
                return Err(SimError::ZeroPadExecuted {
                    core: core.into(),
                    pc,
                });
            }
            0x00 | 0x02 | 0x04..=0x06 | 0x08 | 0x0c | 0x10..=0x1b | 0x6c | 0x70 | 0x77 => {}
            _ => {
                return Err(SimError::UnknownOpcode {
                    core: core.into(),
                    pc,
                    opcode: op,
                    raw_words: [lo, hi],
                });
            }
        }
        pc += 8;
    }
    Err(SimError::StepLimitExceeded {
        core: core.into(),
        pc,
        limit,
    })
}

#[derive(Deserialize)]
struct ReplaySnapshot {
    #[serde(default)]
    replays: BTreeSet<ReplayKey>,
}

/// Rule 5 keys collected from an executed stream, for bundle inspection.
#[derive(Default)]
pub struct Census {
    macs: BTreeSet<Mac>,
    pairs: BTreeSet<Pair>,
    independent_pairs: BTreeSet<Pair>,
    replays: BTreeSet<ReplayKey>,
}

impl Census {
    pub fn inspect(&mut self, n40: &N40File) -> Result<(), String> {
        self.inspect_variant(n40, None)
    }

    /// Inspect the shared streams and, when supplied, one inline variant.
    pub fn inspect_variant(&mut self, n40: &N40File, variant: Option<u32>) -> Result<(), String> {
        if instruction_blobs_variant(n40, variant).next().is_none() {
            return Err("missing instruction streams".into());
        }
        for bundle in &n40.bundles {
            let mut errors = Vec::new();
            inspect_bundle_variant(bundle, variant, Some(self), |loc, err| {
                errors.push(format!("{loc}: {err}"))
            });
            if !errors.is_empty() {
                return Err(errors.join(", "));
            }
        }
        Ok(())
    }

    /// Replayed MACs seen here.
    pub fn replays(&self) -> &BTreeSet<ReplayKey> {
        &self.replays
    }

    /// Replayed MACs seen here that fail structural ISA replay validation.
    pub fn replays_without_precedent(&self) -> impl Iterator<Item = &ReplayKey> {
        self.replays.iter().filter(|key| !key.has_precedent())
    }

    /// Weight, input and output bits and geometry of every multiply seen here, and whether it is
    /// replayed.
    pub fn multiplies(&self) -> BTreeSet<([u8; 3], ReplayGeometry, bool)> {
        let shape = |mac: &Mac| {
            let r = |i: usize| mac.r48_to_r63[i - 48];
            let [a, o] = activation_bits(r(63));
            let [m, k] = [mac.operands[1], mac.operands[5]];
            (
                [weight_bits(mac.operands[6]), a, o],
                [
                    u32::from(mac.opcode),
                    m,
                    k,
                    r(52),
                    r(53),
                    r(56),
                    r(60),
                    r(61),
                ],
                r(51) == 0,
            )
        };
        self.macs.iter().map(shape).collect()
    }

    pub fn summary(&self) -> String {
        format!(
            "{} independent pairs, {} replay keys, {} MAC keys, {} open-fill pairs",
            self.independent_pairs.len(),
            self.replays.len(),
            self.macs.len(),
            self.pairs.len()
        )
    }

    /// Reject a replacement that drops replay keys from an existing snapshot.
    pub fn check_existing(&self, previous: &str) -> io::Result<()> {
        let data = previous
            .lines()
            .filter(|line| !line.starts_with('#'))
            .collect::<Vec<_>>()
            .join("\n");
        let snapshot: ReplaySnapshot = serde_json::from_str(&data)?;
        let mut dropped = Vec::new();
        for key in snapshot.replays.difference(&self.replays) {
            let named = key.mode == ReplayMode::Unknown
                && self
                    .replays
                    .iter()
                    .any(|k| k.mode != ReplayMode::Unknown && k.geometry == key.geometry);
            if !named {
                dropped.push(format!("replay {key:?}"));
            }
        }
        if !dropped.is_empty() {
            return Err(io::Error::other(format!(
                "refusing to shrink replay snapshot, would drop {}",
                dropped.join(", ")
            )));
        }
        Ok(())
    }

    pub fn write_clean_data(&self, mut out: impl Write) -> io::Result<()> {
        writeln!(out, "{{\n  \"replays\": [")?;
        let mut keys = self.replays.iter().peekable();
        while let Some(key) = keys.next() {
            let comma = if keys.peek().is_some() { "," } else { "" };
            writeln!(out, "    {}{comma}", serde_json::to_string(key)?)?;
        }
        writeln!(out, "  ]\n}}")
    }

    pub fn write_unseen(&self, baseline: &Self, mut out: impl Write) -> io::Result<usize> {
        let mut count = 0;
        for mac in self.macs.difference(&baseline.macs) {
            writeln!(out, "UNSEEN R5c MAC {mac:x?}")?;
            count += 1;
        }
        for pair in self.pairs.difference(&baseline.pairs) {
            writeln!(out, "UNSEEN R5c (fill, MAC) {pair:x?}")?;
            count += 1;
        }
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_replay_message_names_shape_and_mode() {
        for (mode, named) in [
            (ReplayMode::Global8, "Global8"),
            (ReplayMode::Unknown, "an unnamed core mode"),
        ] {
            let message = unproven_message(&ReplayKey {
                mode,
                widths: [4, 16, 16],
                geometry: [19, 1, 22_016, 0, 128, 128, 64, 64],
            });
            assert!(message.contains(&format!(
                "M=1, K=22016, W4 A16 O16 in {named} has invalid ISA replay geometry"
            )));
        }
    }

    #[test]
    fn standalone_cold_branch_needs_the_bootstrap_registers() {
        let mut words = [Instruction::halt(); 10];
        words[0] = Instruction::branch(0, 8);
        words[6] = Instruction::branch_eq(1, 1, 8);
        words[7] = Instruction::branch_eq(6, 0, 8);
        words[8] = Instruction::mac_exec_10([0; 10], 0);
        assert!(
            validate_stream(&words)
                .unwrap_err()
                .contains("bootstrap register")
        );
        words[7] = Instruction::movi(6, 1);
        assert!(validate_stream(&words).unwrap_err().contains("rule 5b"));
    }

    #[test]
    fn cluster_local_cold_entry_uses_local_register_and_dma_rules() {
        let mut bundle = Bundle {
            mta: [0; 2],
            cores: vec![],
            inputs: vec![],
            outputs: vec![],
            sql: vec![],
            blobs: vec![],
            rmi: vec![],
            cad: vec![],
            tail: TailSection::V7Rlc(vec![]),
        };
        let loc = n40c_container::TargetLoc {
            core_id: -2,
            cluster_id: 1,
            mode_mask: 3,
            mem_flags: 0,
            reserved: 0,
            npu_addr: n40c_container::NPU40_DRAM_BASE_ADDR,
        };
        let mut issues = |words: &[Instruction]| {
            bundle.blobs = vec![BinBlob::new(
                BlobKind::Instructions,
                vec![loc],
                n40c_isa::encode_stream(words),
            )];
            let mut errors = Vec::new();
            inspect_bundle(&bundle, None, |_, message| errors.push(message));
            errors
        };
        let mut words = [Instruction::halt(); 11];
        words[0] = Instruction::branch(0, 80);
        words[1] = Instruction::mac_exec_10([0; 10], 0);
        words[7] = Instruction::branch_eq(6, 0, 72);
        let errors = issues(&words);
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert!(errors[0].contains("cold entry") && errors[0].contains("bootstrap register"));

        words[7] = Instruction::branch_eq(2, 0, 72);
        assert!(issues(&words).is_empty());

        words[7] = Instruction::movi(11, silicon::LOCAL_CORE_KICK_MMIO_BASE);
        words[8] = Instruction::dma_2d(3, 0, 0, 1, 2, 11, 0, 0, 0);
        let errors = issues(&words);
        assert!(
            errors.iter().any(|error| error.contains("rule 2")),
            "{errors:?}"
        );
    }

    #[test]
    fn structural_replay_check_validates_modes_widths_and_strides() {
        let check = |modes: &[ReplayMode], [w, a, o]: [u8; 3], m: u32, k: u32, r60: u32| {
            let mut regs = [0; 64];
            (regs[2], regs[3]) = (m, k);
            regs[4] = match w {
                8 => 0,
                4 => 0x4000,
                2 => 0x8000,
                _ => 0xc000,
            };
            let row_bytes = 64 * m;
            [regs[52], regs[53], regs[56], regs[60], regs[61]] =
                [0, row_bytes, row_bytes, r60, row_bytes];
            regs[63] = u32::from(a == 16) | u32::from(o == 16) << 16;
            regs[5] = u32::from(o == 16) << 12 | u32::from(a == 16) << 13;
            let word = Instruction::mac_exec_10([5, 2, 0, 0, 0, 3, 4, 0, 0, 0], 0);
            let straight = || Ok(Context::Straight);
            let site = Site {
                modes,
                core: "test",
                pc: 0,
            };
            State::default().observe(site, word, &regs, straight, None)
        };
        for mode in [ReplayMode::Single, ReplayMode::Global4, ReplayMode::Global8] {
            for widths in [
                [8, 8, 8],
                [8, 8, 16],
                [8, 16, 16],
                [4, 8, 8],
                [4, 16, 16],
                [2, 16, 16],
            ] {
                assert!(check(&[mode], widths, 4, 384, 256).is_ok(), "{mode:?} {widths:?}");
            }
        }
        assert!(check(&[], [8, 16, 16], 1, 64, 64).is_ok());
        assert!(check(&[ReplayMode::Unknown], [8, 16, 16], 1, 64, 64).is_err());
        assert!(check(&[ReplayMode::Single], [0, 16, 16], 1, 64, 64).is_err());
        assert!(check(&[ReplayMode::Single], [8, 16, 16], 1, 32, 64).is_err());
        assert!(check(&[ReplayMode::Single], [8, 16, 16], 1, 64, 128).is_err());
        assert!(check(&[ReplayMode::Single], [8, 16, 16], 0, 64, 0).is_err());
    }

    #[test]
    fn the_done_region_must_leave_activation_sram() {
        let run = |region: Option<u32>, last: Instruction| {
            let mut state = State::default();
            let mut regs = [0; 64];
            regs[2] = n40c_isa::SRAM_DONE_DOORBELL;
            let load = region.map(|value| Instruction::movi(54, value));
            for word in load.into_iter().chain([last]) {
                state.check_region("test", 0, word, &regs)?;
                if word.major_opcode() == 0x20 {
                    regs[54] = word.lo;
                }
            }
            Ok::<_, SimError>(())
        };
        let doorbell = n40c_isa::finish_single()[5];
        for last in [Instruction::dma_sync(5), doorbell] {
            run(None, last).unwrap();
            run(Some(0x0060_0040), last).unwrap();
            for inside in [0, n40c_isa::SRAM_ACT_1A, 0x005f_ffc0] {
                assert!(run(Some(inside), last).is_err(), "{inside:x}");
            }
        }
        for unit in [0, 1, 3, 4] {
            run(Some(0), Instruction::dma_sync(unit)).unwrap();
        }
    }

    #[test]
    fn sfu_zero_fill_requires_nonzero_line_multiple() {
        let check = |bytes| {
            let mut regs = [0; 64];
            (regs[27], regs[1]) = (bytes, 1);
            let word = Instruction::sfu_exec_10([30, 27, 1, 29, 31, 27, 27, 0, 0, 0], 0x12);
            let site = Site {
                modes: &[ReplayMode::Single],
                core: "test",
                pc: 0,
            };
            let straight = || Ok(Context::Straight);
            State::default().observe(site, word, &regs, straight, None)
        };
        for bytes in [64, 4032, 4096, 4160, 6144, 8192, 12288, 16384] {
            check(bytes).unwrap();
        }
        for bytes in [0, 1, 32, 63, 65, 4100] {
            assert!(check(bytes).unwrap_err().to_string().contains("zero fill"));
        }
    }

    #[test]
    fn register_numbers_do_not_change_structural_replay_validity() {
        let check = |[first, rows, inputs, weights]: [u8; 4], k| {
            let mut regs = [0; 64];
            regs[usize::from(first)] = 0x3000;
            regs[usize::from(rows)] = 4;
            regs[usize::from(inputs)] = k;
            [regs[52], regs[53], regs[56], regs[60], regs[61]] = [0, 512, 512, 256, 256];
            regs[63] = 0x0001_0001;
            let word =
                Instruction::mac_exec_10([first, rows, 0, 0, 0, inputs, weights, 0, 0, 0], 0);
            let site = Site {
                modes: &[ReplayMode::Global8],
                core: "test",
                pc: 0,
            };
            let straight = || Ok(Context::Straight);
            let result = State::default().observe(site, word, &regs, straight, None);
            (word.major_opcode(), result.is_ok())
        };
        for (registers, opcode) in [
            ([5, 2, 3, 4], 0x10),
            ([13, 21, 22, 23], 0x11),
            ([21, 9, 10, 11], 0x12),
            ([29, 2, 3, 4], 0x13),
        ] {
            assert_eq!(check(registers, 256), (opcode, true));
            assert_eq!(check(registers, 257), (opcode, false));
        }
    }

    #[test]
    fn replay_width_disagreement_is_rejected_while_valid_shifted_replays_pass() {
        type Case = (u32, u32, u32, u32, u32, u32, u32);
        let check = |mode, (reg0, reg9, w, m, k, r56, r63): Case| {
            let mut regs = [0; 64];
            (regs[2], regs[3], regs[4], regs[29], regs[6]) = (m, k, w, reg0, reg9);
            let r53 = if reg0 & 0x1000 != 0 { 128 * m } else { 64 * m };
            [regs[53], regs[56], regs[60], regs[61]] = [r53, r56, 64 * m, 64 * m];
            regs[63] = r63;
            let word = Instruction::mac_exec_10([29, 2, 0, 0, 0, 3, 4, 0, 0, 6], 0);
            let site = Site {
                modes: &[mode],
                core: "test",
                pc: 0,
            };
            let straight = || Ok(Context::Straight);
            State::default().observe(site, word, &regs, straight, None)
        };
        let table: Case = (0x5000, 0, 0x4000, 8, 64, 512, 8 << 16);
        let slot: Case = (0, 2 << 11, 0x8000, 1, 256, 128, 0);
        for mode in [ReplayMode::Single, ReplayMode::Global8] {
            check(mode, table).unwrap();
            check(mode, slot).unwrap();
        }
        let mismatch = check(ReplayMode::Single, (0x1000, 0, 0x4000, 8, 64, 512, 0));
        assert!(mismatch.unwrap_err().to_string().contains("disagreeing"));
    }

    #[test]
    fn snapshot_check_rejects_dropped_keys() {
        let mut census = Census::default();
        let key = ReplayKey {
            mode: ReplayMode::Global8,
            widths: [8, 16, 16],
            geometry: [19, 1, 256, 0, 128, 128, 64, 64],
        };
        census.replays.insert(key);
        let mut bytes = Vec::new();
        census.write_clean_data(&mut bytes).unwrap();
        census
            .check_existing(std::str::from_utf8(&bytes).unwrap())
            .unwrap();
        let mut existing: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        existing["replays"][0] =
            serde_json::json!(["global8", 8, 16, 16, [19, 1, 999, 0, 0, 128, 64, 64]]);
        let err = census
            .check_existing(&existing.to_string())
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("would drop replay ReplayKey { mode: Global8")
                && err.contains("[19, 1, 999,")
        );
        assert!(census.check_existing("{").is_err());
    }
}
