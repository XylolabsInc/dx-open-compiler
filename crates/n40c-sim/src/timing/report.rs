// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use std::collections::BTreeMap;
use std::fmt;
use std::io::Write;

use serde::Serialize;

use super::{
    Conflict, CoreId, CreditLeftover, Grant, HazardMode, MissingCredits, PendingDependency,
    RegionRecord, StepId, Tick, TimingError, Unit,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Stall {
    Registers,
    FrontSpacing,
    FifoOrder,
    FifoFull,
    ActiveLimit,
    InitiationInterval,
    Credits,
    Region,
    Descriptor,
    SyncDrain,
    Fence,
    Branch,
    Barrier,
    Kick,
    Imem,
    Version,
    Fabric,
    Retirement,
}

#[derive(Clone, Debug, Serialize)]
pub struct EventReport {
    pub id: usize,
    pub step: StepId,
    pub pc: u32,
    pub word: u64,
    pub unit: Unit,
    pub stage: &'static str,
    pub descriptor: Option<StepId>,
    pub issue: Tick,
    pub operands_ready: Tick,
    pub eligible: Tick,
    pub start: Tick,
    pub last_byte: Option<Tick>,
    pub completion: Tick,
    pub credit_publication: Option<Tick>,
    pub notification: Option<Tick>,
    pub blocking_event: Option<usize>,
    pub credit_sources: Vec<Grant>,
    pub stalls: BTreeMap<Stall, Tick>,
}

#[derive(Clone, Debug, Serialize)]
pub struct CoreReport {
    pub core: CoreId,
    pub busy_cycles: Tick,
    pub unit_busy_cycles: BTreeMap<String, Tick>,
    pub stalls: BTreeMap<Stall, Tick>,
    pub credit_leftovers: Vec<CreditLeftover>,
    pub pending: Vec<PendingDependency>,
    pub regions: Vec<RegionRecord>,
    pub halt: Tick,
    pub last_write: Option<Tick>,
    pub first_doorbell: Option<Tick>,
    pub last_doorbell: Option<Tick>,
}

#[derive(Clone, Debug, Serialize)]
pub struct PathEvent {
    pub event: usize,
    pub step: StepId,
    pub pc: u32,
    pub milestone: &'static str,
    pub tick: Tick,
    pub last_guard: Option<Stall>,
}

#[derive(Debug, Serialize)]
pub struct DeviceReport {
    pub dispatch: u64,
    pub mode: String,
    pub cold: bool,
    pub cycles: Tick,
    pub clock_mhz: Option<f64>,
    pub clock_source: Option<&'static str>,
    pub ns: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub driver_completion_ns: Option<f64>,
    pub assumed_parameters: bool,
    pub hazard_mode: HazardMode,
    pub conflicts: Vec<Conflict>,
    pub added_cycles: Tick,
    pub cores: Vec<CoreReport>,
    pub critical_path: Vec<PathEvent>,
    pub notifications: Vec<EventReport>,
    pub service_bytes: u128,
    pub warnings: Vec<String>,
    #[serde(skip_serializing)]
    pub events: Vec<EventReport>,
}

impl fmt::Display for DeviceReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let phase = if self.cold { "cold" } else { "warm" };
        write!(
            f,
            "Cycle model ({phase} {}, {:?}) — {} cycles",
            self.mode, self.hazard_mode, self.cycles
        )?;
        if let Some((ns, mhz)) = self.ns.zip(self.clock_mhz) {
            write!(f, ", {ns:.3} ns at {mhz} MHz")?;
            if let Some(source) = self.clock_source {
                write!(f, " ({source} clock)")?;
            }
        }
        if self.assumed_parameters {
            write!(f, " (assumed calibration)")?;
        }
        writeln!(f)?;
        if let Some(ns) = self.driver_completion_ns {
            writeln!(f, "  Driver completion {ns:.3} ns after POST_INFER")?;
        }
        for core in &self.cores {
            writeln!(
                f,
                "  {}  busy {}  halt {}",
                core.core.label(),
                core.busy_cycles,
                core.halt
            )?;
            writeln!(
                f,
                "    units {:?}  stalls {:?}",
                core.unit_busy_cycles, core.stalls
            )?;
        }
        if !self.conflicts.is_empty() {
            writeln!(
                f,
                "  Exploratory ordering added {} cycles across {} conflicts",
                self.added_cycles,
                self.conflicts.len()
            )?;
        }
        if let Some(end) = self.critical_path.last() {
            writeln!(
                f,
                "  Critical path ends at {} PC {:#x}, tick {}",
                end.step.core.label(),
                end.pc,
                end.tick
            )?;
            for node in self.critical_path.iter().rev().take(8).rev() {
                writeln!(
                    f,
                    "    {:>9}  {}  PC {:#06x}  {}{}",
                    node.tick,
                    node.step.core.label(),
                    node.pc,
                    node.milestone,
                    node.last_guard
                        .map(|s| format!(" ({s:?})"))
                        .unwrap_or_default()
                )?;
            }
        }
        for warning in &self.warnings {
            writeln!(f, "  {warning}")?;
        }
        Ok(())
    }
}

#[derive(Debug, Serialize)]
pub struct WaitNode {
    pub step: StepId,
    pub pc: u32,
    pub word: u64,
    pub operands: Vec<super::Register>,
    pub unit: Unit,
    pub waiting: usize,
    pub active: usize,
    pub depth: Option<usize>,
    pub active_limit: Option<usize>,
    pub reason: Stall,
    pub missing: MissingCredits,
    pub waiting_on: Vec<StepId>,
    pub region_masks: Vec<u32>,
    pub barrier_epoch: Option<u64>,
}

#[derive(Debug, Serialize)]
pub struct WaitGraph {
    pub tick: Tick,
    pub nodes: Vec<WaitNode>,
}

impl fmt::Display for WaitGraph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "wait graph at cycle {}", self.tick)?;
        for n in &self.nodes {
            writeln!(
                f,
                "  {} PC {:#x} word {:016x} {} {:?}, waiting {}/{:?}, active {}/{:?}, missing credits {:?}, region {:?}, declarations {:?}, epoch {:?}, waits for {:?}",
                n.step.core.label(),
                n.pc,
                n.word,
                n.unit,
                n.reason,
                n.waiting,
                n.depth,
                n.active,
                n.active_limit,
                n.missing.producers,
                n.missing.region_mask,
                n.region_masks,
                n.barrier_epoch,
                n.waiting_on
            )?;
        }
        Ok(())
    }
}

pub(crate) fn union_time(mut intervals: Vec<(Tick, Tick)>) -> Tick {
    intervals.sort_unstable();
    let mut end = 0;
    let mut total = 0;
    for (begin, finish) in intervals {
        total += finish.saturating_sub(begin.max(end));
        end = end.max(finish);
    }
    total
}

/// Chrome Trace Event JSON, which Perfetto can import. Timestamps are in microseconds.
pub fn write_perfetto(mut out: impl Write, reports: &[&DeviceReport]) -> Result<(), TimingError> {
    let mut events = Vec::new();
    for (dispatch, report) in reports.iter().enumerate() {
        let mhz = report
            .clock_mhz
            .ok_or_else(|| super::calibration::invalid("Perfetto export requires a clock"))?;
        let mut processes = std::collections::BTreeSet::new();
        let mut lanes = BTreeMap::<(usize, Unit), Vec<Tick>>::new();
        for event in &report.events {
            let track = u32::from(event.step.core.cluster) * 5 + u32::from(event.step.core.core);
            let process = dispatch * 10 + track as usize;
            if processes.insert(process) {
                let phase = if report.cold { "cold" } else { "warm" };
                events.push(serde_json::json!({
                    "name": "process_name", "ph": "M", "pid": process, "tid": 0,
                    "args": {"name": format!("{phase} {}", event.step.core.label())},
                }));
            }
            let siblings = lanes.entry((process, event.unit)).or_default();
            let slot = siblings
                .iter()
                .position(|&end| end <= event.start)
                .unwrap_or(siblings.len());
            let unit = event.unit.index() + slot * 13;
            if slot == siblings.len() {
                siblings.push(event.completion);
                events.push(serde_json::json!({
                    "name": "thread_name", "ph": "M", "pid": process, "tid": unit,
                    "args": {"name": format!("{} {}", event.unit, slot + 1)},
                }));
            } else {
                siblings[slot] = event.completion;
            }
            events.push(serde_json::json!({
                "name": format!("{} {} 0x{:x}", event.unit, event.stage, event.pc),
                "cat": event.unit.to_string(), "ph": "X", "pid": process, "tid": unit,
                "ts": event.start as f64 / mhz, "dur": (event.completion - event.start) as f64 / mhz,
                "args": event,
            }));
        }
    }
    serde_json::to_writer(
        &mut out,
        &serde_json::json!({"displayTimeUnit": "ns", "traceEvents": events}),
    )?;
    out.flush()?;
    Ok(())
}
