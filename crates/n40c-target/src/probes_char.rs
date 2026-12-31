// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! PCIe NPU card characterization carriers. The CLI qualifies these candidates with Npu40Vm before
//! publishing them. Validation shares the VM's rule 5 checks for both entry paths.

mod attn_vec;
mod grid;
mod mac;
mod numerics;
mod timing;
mod vec_probe;
mod w4;

pub use grid::{ReplayGrid, generate_replay_grid_probe_suite};
pub use w4::{generate_w4b_probe_suite, generate_w4c_probe_suite};

use std::fmt;
use std::str::FromStr;

use n40c_container::N40File;
use n40c_isa::{Instruction, decode_stream};
use n40c_sim::validate_container;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{verify_global_cluster_contract, verify_probe_scoreboard};

pub const CHAR_SUITE: &str = "pciecard-char-v1";
pub const CHAR_LOOPS: &[usize] = &[0, 1, 2, 4, 8, 16, 64, 256, 1024];
pub const CHAR_MAX_PROGRAMS: usize = 1500;
pub const CHAR_MAX_BYTES: usize = 400_000_000;
/// Nominal 1 GHz simulator latency cap (in microseconds) for standard characterization suites.
pub const CHAR_MAX_DEVICE_US: f64 = 2000.0;
/// FENCE inside a counted loop is disallowed by static validation, so the chained / fenced /
/// fence-loop timing cases are not generated; `validate_char_probe` rejects the pattern as well.
pub const ALLOW_LOOP_FENCE: bool = false;
/// Loop counts for the arch-mac suite: one canary count and three slope points.
pub const ARCH_LOOPS: &[usize] = &[1, 4, 16, 64];
/// Loop counts for the arch-gap DMA cases: one canary count and three slope points up to 256.
pub const ARCH_GAP_LOOPS: &[usize] = &[1, 16, 64, 256];

/// Loop counts for the DMA page cases: one canary count and two slope points.
const ARCH_PAGE_LOOPS: &[usize] = &[1, 64, 256];

/// The arch-gap suites: follow-ups to the arch-mac and arch-dma suites.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArchGap {
    /// u0 load + u5 store overlap at 384-768 B lines, with single-unit baselines.
    Dma,
    /// Resident MAC loops at M = 32 and 64 with 2-16 K tiles per pass, A8/O16, W8/W4/W2.
    Mac,
    /// One O8 shape (M = 64, 16 K tiles per pass) at W8/W4/W2.
    O8,
    /// Resident MAC loops at M = 4 and 8 with 2 and 8 K tiles per pass (`ARCH_GAP_NEW_GEOMETRIES`).
    MacNew,
    /// u0 and u1 loads of 4, 12 and 16 lines of 256 B, with and without a first line that crosses
    /// a 4 KiB page. At 16 lines a fixed cost per crossing and a line split in two take the same
    /// time; at 4 and 12 lines they do not.
    Page,
    /// Loops of VEC `0x10`, `0x12` and `0x38` in geometries that `Npu40Vm` runs, and of SFU fills
    /// over 1 to 256 lines.
    Vec,
    /// Do the scalar registers keep their values from one call to the next?
    Registers,
}

/// Replay geometries of `ArchGap::MacNew` (M = 8 and M = 4 with K = 256 and 1024). The suite is a
/// library generator; `n40c probe-suite-char` does not offer it.
pub const ARCH_GAP_NEW_GEOMETRIES: [[u32; 8]; 4] = [
    [19, 8, 256, 0, 1024, 1024, 512, 512],
    [19, 8, 1024, 0, 1024, 1024, 512, 512],
    [19, 4, 256, 0, 512, 512, 256, 256],
    [19, 4, 1024, 0, 512, 512, 256, 256],
];

/// Arch-gap suites. Every case is an exact or MOVI/ALU_IMM-immediate variant of existing
/// characterization carriers.
pub fn generate_arch_gap_probe_suite(gap: ArchGap) -> Vec<CharCase> {
    let mut cases = Vec::new();
    match gap {
        ArchGap::Dma => timing::add_arch_gap_dma_cases(&mut cases),
        ArchGap::Mac => mac::add_arch_gap_mac_cases(&mut cases),
        ArchGap::O8 => mac::add_arch_gap_o8_cases(&mut cases),
        ArchGap::MacNew => mac::add_arch_gap_mac_new_cases(&mut cases),
        ArchGap::Page => timing::add_arch_gap_page_cases(&mut cases),
        ArchGap::Registers => timing::add_arch_gap_register_cases(&mut cases),
        ArchGap::Vec => {
            attn_vec::add_vec_loop_cases(&mut cases);
            vec_probe::add_fill_loop_cases(&mut cases);
        }
    }
    cases
}

/// Cluster L2 window reads and writes by the Global4 global-core copy.
///
/// DMA unit concurrency and activation-SRAM placement: MOVI twins of
/// the C6 u0/u5 carrier plus C4 single-unit baselines at the same line sizes.
///
/// Resident-weight MAC rate by weight width at large M. Every case is
/// a C3 resident loop: weights stay in weight SRAM, each iteration replays the MAC chain and its
/// output store, so the slope over the loop count is the per-chain device time.
pub fn generate_arch_spm_probe_suite() -> Vec<CharCase> {
    let mut cases = Vec::new();
    timing::add_arch_spm_cases(&mut cases);
    cases
}

/// Column max over positions for the NPU-offload softmax: MOVI twins of the
/// N7 MaxPool carrier at the geometries of a T -> 1 chain.
pub fn generate_offload_cmax_probe_suite() -> Vec<CharCase> {
    let mut cases = Vec::new();
    vec_probe::add_offload_cmax_cases(&mut cases);
    cases
}

pub use vec_probe::{OFFLOAD_CMAX_GEOMETRIES, offload_cmax_input};

pub use attn_vec::{
    KT_TILE_BYTES, OffloadVecOp, QKT_VARIANTS, ROW_MAX_LADDER, ROW_MAX_VARIANTS, SFU_ROWS_VARIANTS,
    TilePattern, check_exec_operands, kt_key_rows, kt_program, n7_source_channel1, qkt_operands,
    qkt_program, row_max_program, row_max_program_n, row_max_scores, sfu_rows_lanes,
    sfu_rows_operands, sfu_rows_program, split_rows,
};

/// Characterization carriers for one attention VEC operation (diagnostic
/// carriers without expected outputs).
pub fn generate_offload_vec_probe_suite(op: OffloadVecOp) -> Vec<CharCase> {
    let mut cases = Vec::new();
    attn_vec::add_offload_vec_cases(op, &mut cases);
    cases
}

/// See `generate_arch_spm_probe_suite`; DMA unit concurrency and SRAM placement twins.
pub fn generate_arch_dma_probe_suite() -> Vec<CharCase> {
    let mut cases = Vec::new();
    timing::add_arch_dma_cases(&mut cases);
    cases
}

/// See `generate_arch_dma_probe_suite`; MAC rate by width on C3 geometries.
pub fn generate_arch_mac_probe_suite() -> Vec<CharCase> {
    let mut cases = Vec::new();
    mac::add_arch_mac_cases(&mut cases);
    cases
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CharFamily {
    C1,
    C2,
    C3,
    C4,
    C5,
    C6,
    C7,
    C8,
    N1,
    N2,
    N3,
    N4,
    N5,
    N6,
    N7,
    N8,
    N9,
    N10,
    N11,
    N12,
}

impl CharFamily {
    pub const ALL: [Self; 20] = [
        Self::C1,
        Self::C2,
        Self::C3,
        Self::C4,
        Self::C5,
        Self::C6,
        Self::C7,
        Self::C8,
        Self::N1,
        Self::N2,
        Self::N3,
        Self::N4,
        Self::N5,
        Self::N6,
        Self::N7,
        Self::N8,
        Self::N9,
        Self::N10,
        Self::N11,
        Self::N12,
    ];
}

impl fmt::Display for CharFamily {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl FromStr for CharFamily {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|family| family.to_string() == value)
            .ok_or_else(|| {
                format!("unknown characterization family {value:?}; use C1–C8 or N1–N12")
            })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CharMode {
    Single,
    Global4,
    Global8,
}

impl CharMode {
    fn core_mode(self) -> crate::CoreMode {
        match self {
            Self::Single => crate::CoreMode::Single,
            Self::Global4 => crate::CoreMode::Global4,
            Self::Global8 => crate::CoreMode::Global8,
        }
    }

    fn cores(self) -> usize {
        match self {
            Self::Single => 1,
            Self::Global4 => 4,
            Self::Global8 => 8,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::Global4 => "global4",
            Self::Global8 => "global8",
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct CharSuiteManifest<F = CharFamily> {
    pub suite: String,
    pub compiler_rev: String,
    pub entries: Vec<CharManifestEntry<F>>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct CharManifestEntry<F = CharFamily> {
    pub id: String,
    pub suite: F,
    pub n40: String,
    pub input: String,
    pub expected: Option<String>,
    pub mode: CharMode,
    pub diagnostic: bool,
    pub warm_iters: usize,
    pub timeout_ms: usize,
    pub stream_bytes: usize,
    pub family: F,
    pub params: Value,
    pub est_device_us: f64,
}

pub struct CharProbe {
    pub id: String,
    pub n40: N40File,
    pub raw_input: Vec<u8>,
    /// Independent reference first, then alternatives in params["candidates"] order.
    /// Empty for probes without a competing arithmetic model.
    pub predictions: Vec<Vec<u8>>,
    pub check_output: bool,
    pub params: Value,
    pub stream_bytes: usize,
}

type PredictedCarrier = Result<(N40File, Vec<u8>, Vec<Vec<u8>>), String>;
type BuildProbe = dyn Fn(&str, usize) -> PredictedCarrier;

/// A sweep point with fixed operands and geometry. Building one count at a time lets the consumer
/// stop a sweep at its latency or program budget without simulating larger counts.
pub struct CharCase {
    pub family: CharFamily,
    pub mode: CharMode,
    pub loop_counts: &'static [usize],
    id: String,
    params: Value,
    stream_bytes_per_iter: usize,
    fixed_stream_bytes: usize,
    check_output: bool,
    build: Box<BuildProbe>,
}

impl CharCase {
    fn new(
        family: CharFamily,
        label: impl AsRef<str>,
        mode: CharMode,
        loop_counts: &'static [usize],
        params: Value,
        build: impl Fn(&str, usize) -> timing::Carrier + 'static,
    ) -> Self {
        Self::with_predictions(family, label, mode, loop_counts, params, move |id, n| {
            let (n40, input) = build(id, n)?;
            Ok((n40, input, Vec::new()))
        })
    }

    fn with_predictions(
        family: CharFamily,
        label: impl AsRef<str>,
        mode: CharMode,
        loop_counts: &'static [usize],
        params: Value,
        build: impl Fn(&str, usize) -> PredictedCarrier + 'static,
    ) -> Self {
        Self {
            family,
            mode,
            loop_counts,
            params,
            id: format!("{family}_{}", label.as_ref()),
            stream_bytes_per_iter: 0,
            fixed_stream_bytes: 0,
            check_output: true,
            build: Box::new(build),
        }
    }

    fn stream(mut self, per_iter: usize, fixed: usize) -> Self {
        self.stream_bytes_per_iter = per_iter;
        self.fixed_stream_bytes = fixed;
        self
    }

    fn without_output(mut self) -> Self {
        self.check_output = false;
        self
    }

    pub fn build(&self, count: usize) -> Result<CharProbe, String> {
        if !self.loop_counts.contains(&count) {
            return Err(format!("{} has no loop count {count}", self.id));
        }
        let id = format!("{}_n{count}", self.id);
        let (n40, raw_input, predictions) =
            (self.build)(&id, count).map_err(|e| format!("{id}: {e}"))?;
        let mut params = self.params.clone();
        params["n"] = json!(count);
        params["mode"] = json!(self.mode);
        Ok(CharProbe {
            id,
            n40,
            raw_input,
            predictions,
            params,
            check_output: self.check_output,
            stream_bytes: self.fixed_stream_bytes + self.stream_bytes_per_iter * count,
        })
    }
}

pub fn generate_char_probe_suite(families: &[CharFamily]) -> Vec<CharCase> {
    let mut cases = Vec::new();
    for family in CharFamily::ALL {
        if !families.is_empty() && !families.contains(&family) {
            continue;
        }
        match family {
            CharFamily::C1
            | CharFamily::C2
            | CharFamily::C3
            | CharFamily::C4
            | CharFamily::C5
            | CharFamily::C6
            | CharFamily::C7
            | CharFamily::C8 => timing::add_cases(family, &mut cases),
            CharFamily::N8
            | CharFamily::N9
            | CharFamily::N10
            | CharFamily::N11
            | CharFamily::N12 => w4::add_cases(family, &mut cases),
            _ => numerics::add_cases(family, &mut cases),
        }
    }
    cases
}

/// Static checks for generated probes: the `n40c validate` errors, the Global
/// cluster contract, DDR relocation taint and the rule 5 scoreboards. The N9
/// probes test O16 post-MAC tiles outside the compiler's limits on purpose, so
/// `Some(CharFamily::N9)` accepts the O16 limit errors and nothing else. Every
/// other probe must pass all checks.
pub fn validate_char_probe(n40: &N40File, family: Option<CharFamily>) -> Result<(), String> {
    let beyond_limits = family == Some(CharFamily::N9);
    let report = validate_container(n40);
    let errors: Vec<_> = report
        .errors()
        .filter(|f| !(beyond_limits && f.message.contains("exceeds the O16 limits")))
        .collect();
    if !errors.is_empty() {
        return Err(format!("static validation: {errors:?}"));
    }
    verify_global_cluster_contract(n40)?;
    check_ddr_relocation_taint(n40)?;
    let mut count = 0;
    for blob in n40c_sim::vm::rule5::instruction_blobs(n40) {
        let instructions = decode_stream(&blob.data).map_err(|e| e.to_string())?;
        let global_controller = instructions
            .iter()
            .any(|word| word.major_opcode() == 0x0c && word.lo == 0x0101_0801);
        verify_probe_scoreboard(&instructions, 8, false, global_controller)
            .map_err(|e| format!("stream {count} cold scoreboard: {e}"))?;
        verify_probe_scoreboard(&instructions, 0, true, global_controller)
            .map_err(|e| format!("stream {count} warm scoreboard: {e}"))?;
        count += 1;
    }
    if count == 0 {
        return Err("missing instruction streams".into());
    }
    Ok(())
}

/// Every DMA whose source or destination is DDR (bank nibble 8..F) must take that side's address
/// from a register written by a relocated MOVI (an @RLC L0 site), directly or through MOV/ALU,
/// and the DMA word itself must be an L1 (load) or L2 (store) site for that side. A replayed or
/// copied address word that misses relocation would write raw DDR at the program's compiled
/// offset, i.e. into another allocation. Streams are scanned in program order, which matches
/// execution for these generators (straight-line code plus counted backward loops).
pub fn check_ddr_relocation_taint(n40: &N40File) -> Result<(), String> {
    use n40c_container::{BlobKind, TailSection};
    use std::collections::HashSet;
    for (bi, bundle) in n40.bundles.iter().enumerate() {
        let TailSection::V7Rlc(groups) = &bundle.tail else {
            continue;
        };
        for blob in &bundle.blobs {
            if blob.kind != BlobKind::Instructions {
                continue;
            }
            let Some(addr) = blob.locs.first().map(|l| l.npu_addr) else {
                continue;
            };
            let Some(group) = groups
                .iter()
                .find(|g| g.target_blobs.iter().any(|t| t.blob_addr == addr))
            else {
                continue;
            };
            let set = |f: fn(&n40c_container::RlcPatch) -> &Vec<u32>| -> HashSet<u32> {
                group
                    .patches
                    .iter()
                    .flat_map(|p| f(p).iter().copied())
                    .collect()
            };
            let movi = set(|p| &p.movi_sites);
            let loads = set(|p| &p.dma_load_sites);
            let stores = set(|p| &p.dma_store_sites);
            let words = decode_stream(&blob.data).map_err(|e| e.to_string())?;
            let mut taint = [false; 64];
            for (i, w) in words.iter().enumerate() {
                let i32_ = i as u32;
                let (hi, lo) = (w.hi, w.lo);
                match w.major_opcode() {
                    0x20 => taint[(hi & 0x3f) as usize] = movi.contains(&i32_),
                    0x24 => {
                        taint[(hi & 0x3f) as usize] = false;
                        taint[((hi >> 6) & 0x3f) as usize] = false;
                    }
                    0x2e => taint[(hi & 0x3f) as usize] = taint[((lo >> 26) & 0x3f) as usize],
                    0x2c => {
                        let (a, b) = (
                            taint[((lo >> 26) & 0x3f) as usize],
                            taint[((lo >> 20) & 0x3f) as usize],
                        );
                        taint[(hi & 0x3f) as usize] = a;
                        taint[((hi >> 6) & 0x3f) as usize] = b;
                    }
                    0x48 | 0x49 => taint[(hi & 0x3f) as usize] = taint[((hi >> 6) & 0x3f) as usize],
                    0x4c | 0x4d | 0x50 | 0x51 => {
                        taint[(hi & 0x3f) as usize] = taint[((hi >> 6) & 0x3f) as usize]
                            || taint[((hi >> 12) & 0x3f) as usize]
                    }
                    0x0c => {
                        let (bank_src, bank_dst) = ((lo >> 8) & 0xf, lo & 0xf);
                        let (r_src, r_dst) =
                            (((hi >> 15) & 0x3f) as usize, ((lo >> 23) & 0x3f) as usize);
                        if bank_src >= 8 && r_src != 0 && !(taint[r_src] && loads.contains(&i32_)) {
                            return Err(format!(
                                "bundle {bi} blob {addr:#x} word {i}: DDR-source DMA uses r{r_src} \
                                 without a relocated base (taint={}, L1 site={})",
                                taint[r_src],
                                loads.contains(&i32_)
                            ));
                        }
                        if bank_dst >= 8 && r_dst != 0 && !(taint[r_dst] && stores.contains(&i32_))
                        {
                            return Err(format!(
                                "bundle {bi} blob {addr:#x} word {i}: DDR-destination DMA uses r{r_dst} \
                                 without a relocated base (taint={}, L2 site={})",
                                taint[r_dst],
                                stores.contains(&i32_)
                            ));
                        }
                    }
                    _ => {}
                }
                taint[0] = false;
                taint[1] = false;
            }
        }
    }
    Ok(())
}

// r36 and r38 hold the counter and the limit. An unconditional branch selects the empty path
// at generation time, so no descriptor with a zero width or height is needed.
struct LoopEntry {
    branch: usize,
    empty: bool,
}

fn begin_loop(insts: &mut Vec<Instruction>, count: usize) -> LoopEntry {
    insts.extend([
        Instruction::movi(36, 0),
        Instruction::movi(38, count as u32),
    ]);
    let branch = insts.len();
    insts.push(Instruction::branch(0, 0));
    LoopEntry {
        branch,
        empty: count == 0,
    }
}

fn end_loop(insts: &mut Vec<Instruction>, entry: LoopEntry) {
    let start = entry.branch + 1;
    insts.push(Instruction::alu_add_imm(36, 36, 1));
    insts.push(Instruction::branch_lt(36, 38, (start * 8) as u32));
    let target = if entry.empty { insts.len() } else { start };
    insts[entry.branch] = Instruction::branch(0, (target * 8) as u32);
}

#[cfg(test)]
mod rule5_tests {
    use n40c_isa::SRAM_WEIGHT_B0;
    use n40c_sim::{Npu40Vm, SimError, VmConfig};

    use super::{Instruction, timing::SingleProgram, validate_char_probe};

    fn assert_rule5_rejected(program: SingleProgram, rule: &str, warm: bool) {
        let (n40, input) = program.finish("synthetic_rule5");
        let diagnostic = validate_char_probe(&n40, None).unwrap_err();
        let entry = if warm { "warm entry" } else { "cold entry" };
        assert!(
            diagnostic.contains(rule) && diagnostic.contains(entry),
            "{diagnostic}"
        );
        let mut vm = Npu40Vm::new(VmConfig::default()).unwrap();
        let mut loaded = vm.load_n40(&n40).unwrap();
        let input = input.into_iter().map(|byte| byte as i8).collect::<Vec<_>>();
        if warm {
            vm.execute_loaded(&mut loaded, &[&input]).unwrap();
        }
        let error = vm.execute_loaded(&mut loaded, &[&input]).unwrap_err();
        assert!(
            matches!(
                &error,
                SimError::UnsupportedSubOp { unit: "MAC", detail, .. }
                    if detail.contains(rule)
            ),
            "{error}"
        );
    }

    #[test]
    fn rule5a_rejects_independent_weight_fill_at_mac() {
        let mut program = SingleProgram::new(vec![0; 128], 64, 64, false, None);
        program
            .patches
            .movi(program.input_addr, program.insts.len());
        program.insts.extend([
            Instruction::movi(12, program.input_addr as u32),
            Instruction::movi(13, SRAM_WEIGHT_B0),
            Instruction::movi(14, 128),
            Instruction::movi(51, 1),
        ]);
        program
            .patches
            .dma_load(program.input_addr, program.insts.len());
        program.insts.extend([
            Instruction::dma_load_1d_contig(1, 12, 14, 13),
            Instruction::mac_exec_10([0; 10], 0x20),
        ]);
        assert_rule5_rejected(program, "rule 5a", false);
    }

    #[test]
    fn rule5b_rejects_unseen_replay_geometry_at_mac() {
        let mut program = SingleProgram::new(vec![0; 64], 64, 64, false, None);
        // The cold branch immediately before the warm entry skips this MAC.
        let warm_word = (program.insts[6].lo / 8) as usize;
        program.insts.extend([
            Instruction::movi(52, 0x1234),
            Instruction::mac_exec_10([0; 10], 0x20),
        ]);
        program.insts[warm_word - 1] = Instruction::branch(0, (program.insts.len() * 8) as u32);
        assert_rule5_rejected(program, "rule 5b", true);
    }

    /// The N9 rounding probe carries O16 tiles outside the compiler's limits on purpose.
    /// Validation accepts those findings for N9 only.
    #[test]
    fn o16_limit_findings_pass_for_n9_only() {
        use super::CharFamily;
        let case = crate::generate_w4b_probe_suite()
            .into_iter()
            .find(|case| case.family == CharFamily::N9 && case.id.contains("o16"))
            .expect("W4b N9 O16 case");
        let probe = case.build(1).unwrap();
        let n40 = n40c_container::N40File::parse(&probe.n40.to_bytes()).unwrap();
        validate_char_probe(&n40, Some(CharFamily::N9)).unwrap();
        for family in [None, Some(CharFamily::N12)] {
            let e = validate_char_probe(&n40, family).unwrap_err();
            assert!(e.contains("exceeds the O16 limits"), "{e}");
        }
    }
}

#[cfg(test)]
mod relocation_taint_tests {
    use super::check_ddr_relocation_taint;

    #[test]
    fn probe_suites_pass_the_relocation_taint_check() {
        for p in crate::generate_silicon_probe_suite() {
            check_ddr_relocation_taint(&p.n40).unwrap_or_else(|e| panic!("p1 {}: {e}", p.name));
        }
        for p in crate::generate_phase2_wave1_probes() {
            check_ddr_relocation_taint(&p.probe.n40)
                .unwrap_or_else(|e| panic!("p2 {}: {e}", p.probe.name));
        }
        for p in crate::generate_g2_probe_suite() {
            check_ddr_relocation_taint(&p.n40).unwrap_or_else(|e| panic!("g2 {}: {e}", p.id));
        }
    }
}

#[cfg(test)]
mod relocation_taint_dir_check {
    /// `CHAR_TAINT_DIR=/path cargo test -p n40c-target -- --ignored taint_dir` reports every
    /// program in a generated directory that fails the relocation taint check.
    #[test]
    #[ignore]
    fn taint_dir() {
        let dir = std::env::var("CHAR_TAINT_DIR").expect("CHAR_TAINT_DIR");
        let (mut ok, mut bad) = (0, 0);
        let mut names: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .collect();
        names.sort();
        for p in names
            .into_iter()
            .filter(|p| p.extension().is_some_and(|x| x == "n40"))
        {
            let f = n40c_container::N40File::parse(&std::fs::read(&p).unwrap()).unwrap();
            match super::check_ddr_relocation_taint(&f) {
                Ok(()) => ok += 1,
                Err(e) => {
                    bad += 1;
                    if bad <= 5 {
                        eprintln!("TAINT_FAIL {}: {e}", p.display());
                    }
                }
            }
        }
        eprintln!("TAINT_DIR ok={ok} fail={bad}");
    }
}
