// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Per-core native steps and versioned byte intervals from functional execution.

use std::collections::BTreeMap;
use std::ops::Range;

use n40c_container::TensorDesc;
use n40c_isa::SRAM_WEIGHT_B1;

use super::decode::{self, Op, Register};
use crate::dma::{DmaDecoded, DmaGeometry, DmaRegisters, GlobalEndpoint, global_endpoint};
use crate::sram::*;
use crate::{Npu40Vm, LatencyExecMode, LoadedProgram, MacWeightFormat, SimError, VmRunResult};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize)]
pub struct CoreId {
    pub cluster: u8,
    /// Local indices are 0 through 3. Index 4 is the cluster controller.
    pub core: u8,
}

impl CoreId {
    pub const fn controller(self) -> bool {
        self.core == 4
    }

    /// The core's name in messages, such as `cl0_hc1`.
    pub fn label(self) -> String {
        if self.controller() {
            format!("cl{}_global", self.cluster)
        } else {
            format!("cl{}_hc{}", self.cluster, self.core)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize)]
pub struct StepId {
    pub core: CoreId,
    pub seq: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize)]
pub enum Space {
    Ddr,
    Act(u8),
    Weight(u8),
    Param,
    Lut,
    Dummy,
    LocalImem,
    GlobalImem,
    Scratch,
    BroadcastScratch,
    L2,
    Accumulator,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize)]
pub enum Owner {
    Core(CoreId),
    Cluster(u8),
    Bank(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
pub enum Access {
    Fetch,
    Read,
    OutputRead,
    Write,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Span {
    pub access: Access,
    pub space: Space,
    pub owner: Owner,
    pub bytes: Range<u64>,
    /// Last write supplying the read, or the version replaced by this write.
    /// None is state resident at dispatch entry.
    pub version: Option<StepId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Work {
    None,
    Dma {
        geometry: DmaGeometry,
        src_bank: u8,
        dst_bank: u8,
    },
    Mac {
        format: MacWeightFormat,
        a16: bool,
        o16: bool,
        first: bool,
        final_pass: bool,
        tiles: u64,
        rows: u64,
        visits: u64,
    },
    Vec {
        pixels: u64,
        taps: u64,
        visits: u64,
        scattered_rows: u64,
        pwl: bool,
    },
    Sfu {
        rows: u32,
        row_bytes: u32,
    },
}

#[derive(Clone, Debug)]
pub struct Step {
    pub id: StepId,
    pub imem_generation: u64,
    pub pc: u32,
    pub word: u64,
    pub reads: Vec<Register>,
    pub writes: Vec<Register>,
    /// The next PC within this run. A halt or worker restart ends the run.
    pub next_pc: Option<u32>,
    pub op: Op,
    pub work: Work,
    pub spans: Vec<Span>,
    /// Byte demand preserves repeated reads of the same interval.
    pub traffic: BTreeMap<(Access, Space, Owner), u64>,
}

#[derive(Clone, Debug)]
pub struct CoreTrace {
    pub id: CoreId,
    pub steps: Vec<Step>,
    /// Only set when starting at resident code after a separately modeled cold bootstrap.
    pub precomputed_bootstrap: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Dispatch {
    pub id: u64,
}

#[derive(Clone, Debug)]
pub struct NativeTrace {
    pub dispatch: Dispatch,
    pub mode: LatencyExecMode,
    pub cold: bool,
    pub variant: Option<u32>,
    pub ddr_banks: usize,
    pub inputs: Vec<(TensorDesc, u64)>,
    pub outputs: Vec<(TensorDesc, u64)>,
    pub cores: Vec<CoreTrace>,
    /// The first instruction that the VM ran and the cycle replay cannot decode. The steps end
    /// there, and [`super::replay`] and [`super::unordered`] return an error.
    pub undecoded: Option<String>,
}

/// Run the ordinary VM with an opt-in native sink. The returned bytes and legacy
/// timing result are produced by the same execution as `execute_loaded`.
pub fn capture(
    vm: &mut Npu40Vm,
    p: &mut LoadedProgram,
    inputs: &[&[i8]],
    dispatch: &Dispatch,
) -> Result<(VmRunResult, NativeTrace), SimError> {
    let mut sink = Sink::default();
    let cold = !p.has_booted_cold;
    let result = vm.execute_with_sink(p, inputs, Some(&mut sink))?;
    Ok((
        result,
        NativeTrace {
            dispatch: *dispatch,
            mode: p.mode,
            cold,
            variant: p.selected_variant,
            ddr_banks: vm.ddr.num_banks(),
            inputs: p.inputs.clone(),
            outputs: p.outputs.clone(),
            undecoded: sink.undecoded,
            cores: sink
                .cores
                .into_iter()
                .map(|(id, steps)| CoreTrace {
                    id,
                    steps,
                    precomputed_bootstrap: false,
                })
                .collect(),
        },
    ))
}

pub(crate) type Place = (Space, Owner);

fn local_place(core: CoreId, addr: u32) -> Place {
    let space = match addr {
        LOCAL_ACT_START..LOCAL_ACT_END => Space::Act((addr >> 20) as u8),
        LOCAL_IMEM_START..LOCAL_IMEM_END => Space::LocalImem,
        LOCAL_PARAM_START..LOCAL_PARAM_END => Space::Param,
        LOCAL_LUT_START..LOCAL_LUT_END => Space::Lut,
        LOCAL_WEIGHT_START..SRAM_WEIGHT_B1 => Space::Weight(0),
        SRAM_WEIGHT_B1..LOCAL_WEIGHT_END => Space::Weight(1),
        _ => Space::Dummy,
    };
    (space, Owner::Core(core))
}

pub(crate) fn dma_endpoint(
    core: CoreId,
    bank: u8,
    addr: u32,
    len: u32,
    write: bool,
) -> impl Iterator<Item = (Place, u32, u32)> {
    let mut endpoints = [None; 4];
    if bank >= 8 {
        let first = u64::from(len).min((1u64 << 32) - u64::from(addr)) as u32;
        endpoints[0] = Some(((Space::Ddr, Owner::Bank(bank)), addr, first));
        if first != len {
            endpoints[1] = Some(((Space::Ddr, Owner::Bank(bank + 1)), 0, len - first));
        }
    } else if core.controller() {
        let cluster = core.cluster;
        match global_endpoint(addr, len as usize, write) {
            GlobalEndpoint::WorkerImem(worker, addr) => {
                endpoints[0] = Some((
                    local_place(
                        CoreId {
                            cluster,
                            core: worker as u8,
                        },
                        addr,
                    ),
                    addr,
                    len,
                ));
            }
            GlobalEndpoint::BroadcastParam(addr) => {
                for (worker, endpoint) in endpoints.iter_mut().enumerate() {
                    *endpoint = Some((
                        local_place(
                            CoreId {
                                cluster,
                                core: worker as u8,
                            },
                            addr,
                        ),
                        addr,
                        len,
                    ));
                }
            }
            GlobalEndpoint::Cluster(addr) => {
                let space = match addr {
                    GLOBAL_IMEM_START..GLOBAL_IMEM_END => Space::GlobalImem,
                    CLUSTER_L2_START..CLUSTER_L2_END => Space::L2,
                    BCAST_SCRATCH_START..BCAST_SCRATCH_END => Space::BroadcastScratch,
                    _ => Space::Scratch,
                };
                endpoints[0] = Some(((space, Owner::Cluster(cluster)), addr, len));
            }
        }
    } else if addr < SRAM_WEIGHT_B1 && u64::from(addr) + u64::from(len) > u64::from(SRAM_WEIGHT_B1)
    {
        let first = SRAM_WEIGHT_B1 - addr;
        endpoints[0] = Some((local_place(core, addr), addr, first));
        endpoints[1] = Some((
            local_place(core, SRAM_WEIGHT_B1),
            SRAM_WEIGHT_B1,
            len - first,
        ));
    } else {
        endpoints[0] = Some((local_place(core, addr), addr, len));
    }
    endpoints.into_iter().flatten()
}

#[derive(Clone)]
struct RawAccess {
    access: Access,
    place: Place,
    bytes: Range<u64>,
}

pub(crate) struct StepCapture {
    step: Step,
    destinations: Vec<usize>,
    accesses: Vec<RawAccess>,
    pub visits: u64,
}

impl StepCapture {
    fn access(&mut self, access: Access, place: Place, addr: u32, len: u64) {
        if len == 0 {
            return;
        }
        let start = u64::from(addr);
        if access != Access::Fetch && place.0 != Space::Accumulator {
            *self
                .step
                .traffic
                .entry((access, place.0, place.1))
                .or_default() += len;
        }
        self.accesses.push(RawAccess {
            access,
            place,
            bytes: start..start + len,
        });
    }

    pub fn work(&mut self, work: Work) {
        self.step.work = work;
    }

    pub fn accumulator(&mut self, first: bool) {
        let owner = Owner::Core(self.step.id.core);
        if !first {
            self.access(Access::Read, (Space::Accumulator, owner), 0, 1);
        }
        self.access(Access::Write, (Space::Accumulator, owner), 0, 1);
    }

    fn dma(&mut self) {
        let Work::Dma {
            geometry,
            src_bank,
            dst_bank,
        } = self.step.work
        else {
            return;
        };
        if geometry.len == 0 {
            return;
        }
        for i in 0..geometry.lines {
            let (src, dst) = geometry.addresses(i);
            for (access, bank, addr) in [
                (Access::Read, src_bank, src),
                (Access::Write, dst_bank, dst),
            ] {
                for (place, addr, len) in dma_endpoint(
                    self.step.id.core,
                    bank,
                    addr,
                    geometry.len,
                    access == Access::Write,
                ) {
                    self.access(access, place, addr, u64::from(len));
                }
            }
        }
    }
}

/// Record actual compute accesses, including parameter/LUT layout and both signed planes.
pub(crate) struct ComputeMemory<'a> {
    pub sram: &'a mut LocalSram,
    pub trace: Option<&'a mut StepCapture>,
}

impl ComputeMemory<'_> {
    fn read_as(
        &mut self,
        name: &str,
        addr: u32,
        dst: &mut [u8],
        access: Access,
    ) -> Result<(), SimError> {
        self.sram.read(name, addr, dst)?;
        self.record(access, addr, dst.len());
        Ok(())
    }

    fn record(&mut self, access: Access, addr: u32, count: usize) {
        if let Some(t) = &mut self.trace {
            for (place, addr, len) in dma_endpoint(
                t.step.id.core,
                0,
                addr,
                count as u32,
                access == Access::Write,
            ) {
                t.access(access, place, addr, u64::from(len));
            }
        }
    }

    pub fn read(&mut self, name: &str, addr: u32, dst: &mut [u8]) -> Result<(), SimError> {
        self.read_as(name, addr, dst, Access::Read)
    }

    pub fn parameter(&mut self, addr: u32, inline_lut: bool, stage: Access) {
        self.record(stage, addr, if inline_lut { 640 } else { 512 });
    }

    pub fn sample(&mut self, name: &str, addr: u32, dst: &mut [u8]) -> Result<(), SimError> {
        if let Some(t) = &mut self.trace {
            t.visits += 1;
        }
        self.read(name, addr, dst)
    }

    pub fn write(&mut self, name: &str, addr: u32, data: &[u8]) -> Result<(), SimError> {
        self.sram.write(name, addr, data)?;
        self.record(Access::Write, addr, data.len());
        Ok(())
    }

    pub fn mark_vec_result(&mut self, name: &str, addr: u32) -> Result<(), SimError> {
        self.sram.mark_vec_result(name, addr)?;
        self.record(Access::Write, addr, 64);
        Ok(())
    }
}

#[derive(Default)]
pub(crate) struct Sink {
    cores: BTreeMap<CoreId, Vec<Step>>,
    versions: BTreeMap<Place, IntervalVersions>,
    undecoded: Option<String>,
}

impl Sink {
    pub fn restart_worker(&mut self, core: CoreId) {
        if let Some(step) = self.cores.get_mut(&core).and_then(|steps| steps.last_mut()) {
            step.next_pc = None;
        }
    }

    /// Start a step. `None` from the first instruction on that has no decoding here.
    pub fn begin(
        &mut self,
        core: CoreId,
        pc: u32,
        [lo, hi]: [u32; 2],
        regs: &[u32; 64],
        generation: u64,
    ) -> Option<StepCapture> {
        if self.undecoded.is_some() {
            return None;
        }
        let id = StepId {
            core,
            seq: self.cores.get(&core).map_or(0, Vec::len),
        };
        let word = u64::from(hi) << 32 | u64::from(lo);
        let (op, reads, destinations) =
            match decode::decode(&core.label(), pc, hi, lo, regs, core.controller()) {
                Ok(decoded) => decoded,
                Err(e) => {
                    self.undecoded = Some(e.to_string());
                    return None;
                }
            };
        let work = match op {
            Op::Dma(DmaDecoded::Transfer2d {
                bank_src, bank_dst, ..
            }) => Work::Dma {
                geometry: DmaGeometry::resolve(DmaRegisters::decode(hi, lo), regs),
                src_bank: bank_src,
                dst_bank: bank_dst,
            },
            _ => Work::None,
        };
        let mut capture = StepCapture {
            step: Step {
                id,
                imem_generation: generation,
                pc,
                word,
                reads,
                writes: Vec::new(),
                next_pc: None,
                op,
                work,
                spans: Vec::new(),
                traffic: BTreeMap::new(),
            },
            destinations,
            accesses: Vec::new(),
            visits: 0,
        };
        let (place, base) = if core.controller() {
            (
                (Space::GlobalImem, Owner::Cluster(core.cluster)),
                GLOBAL_IMEM_START,
            )
        } else {
            ((Space::LocalImem, Owner::Core(core)), LOCAL_IMEM_START)
        };
        capture.access(Access::Fetch, place, base + pc, 8);
        Some(capture)
    }

    pub fn finish(&mut self, mut capture: StepCapture, regs: &[u32; 64], pc: u32) {
        capture.dma();
        let StepCapture {
            mut step,
            destinations,
            mut accesses,
            ..
        } = capture;
        step.writes = destinations
            .into_iter()
            .map(|i| Register {
                index: i as u8,
                value: regs[i],
            })
            .collect();
        step.next_pc = (step.op != Op::Halt).then_some(pc);
        // Reorder only consecutive reads or consecutive writes. Intra-command read/write
        // aliases (strided DMA and in-place spatial operations) retain functional order.
        let mut at = 0;
        while at < accesses.len() {
            let kind = accesses[at].access;
            let end = at
                + accesses[at..]
                    .iter()
                    .take_while(|a| a.access == kind)
                    .count();
            accesses[at..end].sort_unstable_by_key(|a| (a.place, a.bytes.start, a.bytes.end));
            let mut merged = accesses[at].clone();
            for a in &accesses[at + 1..end] {
                if a.place == merged.place && a.bytes.start <= merged.bytes.end {
                    merged.bytes.end = merged.bytes.end.max(a.bytes.end);
                } else {
                    self.version_access(&mut step, merged);
                    merged = a.clone();
                }
            }
            self.version_access(&mut step, merged);
            at = end;
        }
        self.cores.entry(step.id.core).or_default().push(step);
    }

    fn version_access(&mut self, step: &mut Step, a: RawAccess) {
        let (space, owner) = a.place;
        let versions = self.versions.entry(a.place).or_default();
        step.spans.extend(
            versions
                .parts(a.bytes.clone())
                .map(|(bytes, version)| Span {
                    access: a.access,
                    space,
                    owner,
                    bytes,
                    version,
                }),
        );
        if a.access == Access::Write {
            versions.write(a.bytes, step.id);
        }
    }
}

#[derive(Default)]
struct IntervalVersions(BTreeMap<u64, (u64, StepId)>);

impl IntervalVersions {
    fn parts(&self, bytes: Range<u64>) -> impl Iterator<Item = (Range<u64>, Option<StepId>)> + '_ {
        let first = self
            .0
            .range(..=bytes.start)
            .next_back()
            .map_or(bytes.start, |(&k, _)| k);
        let mut covered = bytes.start;
        let mut segments = self.0.range(first..bytes.end).peekable();
        std::iter::from_fn(move || {
            while covered < bytes.end {
                let Some(&(&start, &(end, id))) = segments.peek() else {
                    let gap = covered..bytes.end;
                    covered = bytes.end;
                    return Some((gap, None));
                };
                if start > covered {
                    let gap = covered..start;
                    covered = start;
                    return Some((gap, None));
                }
                segments.next();
                if end > covered {
                    let found = covered..end.min(bytes.end);
                    covered = found.end;
                    return Some((found, Some(id)));
                }
            }
            None
        })
    }

    fn write(&mut self, bytes: Range<u64>, id: StepId) {
        self.split(bytes.start);
        self.split(bytes.end);
        while let Some((&start, _)) = self.0.range(bytes.clone()).next() {
            self.0.remove(&start);
        }
        let start = self
            .0
            .range(..bytes.start)
            .next_back()
            .filter(|(_, (end, old))| *end == bytes.start && *old == id)
            .map(|(&start, _)| start);
        self.0.insert(start.unwrap_or(bytes.start), (bytes.end, id));
    }

    fn split(&mut self, at: u64) {
        if let Some((&start, &(end, id))) = self.0.range(..at).next_back()
            && end > at
        {
            self.0.insert(start, (at, id));
            self.0.insert(at, (end, id));
        }
    }
}
