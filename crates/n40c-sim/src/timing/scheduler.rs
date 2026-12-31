// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, VecDeque};

use crate::{LatencyExecMode, dma::DmaDecoded};

use super::cost::{self, Demand, Part, plus};
use super::fabric::{Fabric, Service};
use super::hazard::{self, Causality, Point, Position, Stage};
use super::report::{PathEvent, WaitNode, union_time};
use super::scoreboard::{Board, Descriptor, Node, Pending, UNITS};
use super::{
    Access, Calibration, Conflict, Control, CoreId, CoreReport, DeviceReport, EventReport, Grant,
    HazardKind, HazardMode, MissingCredits, NativeTrace, Op, OrderGap, Space, Stall, Step, StepId,
    Tick, TimingError, Unit, WaitGraph,
};

type JobId = usize;
type Extra = BTreeMap<Position, Vec<Position>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Phase {
    Retire,
    Wake,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Event {
    Scalar(usize, usize, Node, Tick),
    Arithmetic(JobId),
    Service(JobId),
    Tail(JobId),
    Bus(u64),
    Kick(usize, Node),
    Poll,
}

type Key = (Tick, Phase, u8, u8, usize, u32);
type Events = BinaryHeap<Reverse<(Key, Event)>>;

#[derive(Default)]
struct Stalls {
    since: Tick,
    blocked: Option<Stall>,
    last: Option<Stall>,
    totals: BTreeMap<Stall, Tick>,
}

impl Stalls {
    fn at(&mut self, now: Tick, reason: Option<Stall>) {
        if let Some(previous) = self.blocked
            && now > self.since
        {
            *self.totals.entry(previous).or_default() += now - self.since;
            self.last = Some(previous);
        }
        self.since = now;
        self.blocked = reason;
    }
}

struct Queue {
    waiting: VecDeque<JobId>,
    active: VecDeque<JobId>,
    packets: usize,
    depth: usize,
    limit: usize,
    next: Tick,
    last_start: Option<Node>,
    last_retire: Option<Node>,
    last_slot: Option<Node>,
}

impl Queue {
    fn new((depth, limit): (usize, usize)) -> Self {
        Self {
            waiting: VecDeque::new(),
            active: VecDeque::new(),
            packets: 0,
            depth,
            limit,
            next: 0,
            last_start: None,
            last_retire: None,
            last_slot: None,
        }
    }

    fn drained(&self) -> bool {
        self.waiting.is_empty() && self.active.is_empty()
    }
}

struct Core {
    id: CoreId,
    next_step: usize,
    next_issue: Tick,
    front: Option<Node>,
    front_locked: bool,
    enabled: bool,
    queued_at: Option<Node>,
    last_acc: Option<JobId>,
    regs: [u32; 64],
    writing: [bool; 64],
    written: [Option<Node>; 64],
    scalar_active: usize,
    scalar_retired: Vec<Node>,
    queues: Vec<Queue>,
    pending: Pending,
    board: Board,
    stalls: Stalls,
    halt: Option<Node>,
}

impl Core {
    fn queue(&self, unit: Unit) -> &Queue {
        &self.queues[unit.index()]
    }
    fn queue_mut(&mut self, unit: Unit) -> &mut Queue {
        &mut self.queues[unit.index()]
    }
    fn drained(&self) -> bool {
        self.scalar_active == 0 && self.queues.iter().all(Queue::drained)
    }

    fn drain_edges(&self) -> impl Iterator<Item = Node> + '_ {
        self.scalar_retired
            .iter()
            .copied()
            .chain(self.queues.iter().filter_map(|q| q.last_retire))
    }
}

struct Job {
    core: usize,
    step: StepId,
    subindex: u32,
    unit: Unit,
    part: Part,
    desc: Descriptor,
    end_of_packet: bool,
    demand: Demand,
    after: Vec<JobId>,
    issue: Node,
    operands_ready: Tick,
    eligible: Option<Tick>,
    start: Option<Node>,
    last_read: Option<Node>,
    retired: Option<Node>,
    arithmetic: bool,
    transfer: bool,
    flows: usize,
    serial: u32,
    joint: Option<JobId>,
    last_byte: Option<Tick>,
    isolated_service: Tick,
    stalls: Stalls,
    grants: Vec<Grant>,
    guard: Option<Node>,
}

impl Job {
    fn stage(&self) -> Stage {
        match self.part {
            Part::Body | Part::Mac => Stage::Body,
            Part::Out => Stage::Output,
            Part::Token | Part::MacPeer => Stage::Aux(self.subindex),
        }
    }

    fn position(&self, point: Point) -> Position {
        Position(self.step, self.stage(), point)
    }

    fn waits(&self, step: &Step) -> (u8, u16) {
        let sub = match step.op {
            Op::Control(c) => c.sub,
            _ => 0,
        };
        let bit = self.unit.bit(self.step.core.controller(), sub);
        (bit, self.desc.dep.wait)
    }
}

#[derive(Default)]
struct Signals {
    start: [VecDeque<Node>; 4],
    done: [VecDeque<Node>; 4],
    released: Option<Node>,
    peer_start: VecDeque<Node>,
    peer_done: VecDeque<Node>,
    started: u8,
    kicks_issued: u8,
    kicked: u8,
}

struct Run<'a> {
    trace: &'a NativeTrace,
    cal: &'a Calibration,
    now: Tick,
    heap: Events,
    cores: Vec<Core>,
    index: BTreeMap<CoreId, usize>,
    jobs: Vec<Job>,
    graph: Causality,
    signals: [Signals; 2],
    workers: [u8; 2],
    bus: Fabric,
    bus_changed: bool,
    token_only_mac: bool,
    extra: &'a Extra,
    reports: Vec<EventReport>,
    warnings: Vec<String>,
    // TODO(step 4): share this scheduler across dispatches, model message transit and epochs,
    // and connect completion doorbells and host DDR DMA to the host DAG.
}

/// Memory accesses that the replay's dependency graph does not order, whatever the steps cost. The
/// functional run and [`replay`] follow program order there.
///
/// The graph assumes that each unit finishes its jobs in order, that a MAC pass waits for the one
/// before and both its lanes start together, that a fetch waits for the load of its code, that a
/// started worker finishes before its next start, and that the `0x70` words of the local cores in
/// the global modes wait for all units.
pub fn unordered(trace: &NativeTrace) -> Result<Vec<(OrderGap, Conflict)>, TimingError> {
    let (_, graph) = run_checked(trace, &Calibration::unit(), &Extra::new())?;
    let loads: BTreeSet<_> = trace
        .cores
        .iter()
        .flat_map(|c| &c.steps)
        .filter(|s| matches!(s.op, Op::Dma(DmaDecoded::Transfer2d { .. })))
        .map(|s| s.id)
        .collect();
    let mut open = Vec::new();
    for c in hazard::conflicts(trace)? {
        if graph.ordered(c.from.expect("source"), c.to.expect("destination")) {
            continue;
        }
        let gap = match c.kind {
            HazardKind::Raw => OrderGap::EarlyRead,
            HazardKind::War if c.space != Space::Ddr && loads.contains(&c.later) => {
                OrderGap::Reload
            }
            HazardKind::War | HazardKind::Waw => OrderGap::Overwrite,
        };
        open.push((gap, c));
    }
    Ok(open)
}

pub fn replay(trace: &NativeTrace, cal: &Calibration) -> Result<DeviceReport, TimingError> {
    let mut extra = Extra::new();
    let mut report = run_checked(trace, cal, &extra)?;
    let baseline = report.0.cycles;
    let possible = hazard::conflicts(trace)?;
    let mut serialized = Vec::new();
    loop {
        let mut added = false;
        for conflict in &possible {
            let from = conflict.from.expect("source");
            let to = conflict.to.expect("destination");
            if report.1.ordered(from, to) {
                continue;
            }
            if cal.hazard == HazardMode::Strict {
                return Err(TimingError::Unverified(Box::new(conflict.clone())));
            }
            let incoming = extra.entry(to).or_default();
            if incoming.contains(&from) {
                return Err(TimingError::Trace(format!(
                    "unsatisfied serialization edge for {conflict}"
                )));
            }
            incoming.push(from);
            serialized.push(conflict.clone());
            added = true;
        }
        if !added {
            break;
        }
        report = run_checked(trace, cal, &extra)?;
    }
    report.0.added_cycles = report.0.cycles.saturating_sub(baseline);
    report.0.conflicts = serialized;
    Ok(report.0)
}

fn run_checked(
    trace: &NativeTrace,
    cal: &Calibration,
    extra: &Extra,
) -> Result<(DeviceReport, Causality), TimingError> {
    if let Some(word) = &trace.undecoded {
        return Err(TimingError::Unsupported(word.clone()));
    }
    let result = Run::new(trace, cal, extra)?.schedule();
    if let Err(TimingError::Deadlock(graph)) = result {
        // A diagnostic MAC replay uses the same packets, waits and publishes with
        // no cross-lane stage edges. It can classify a join failure, never price it.
        if extra.is_empty()
            && graph
                .nodes
                .iter()
                .any(|n| matches!(n.unit, Unit::Mac0 | Unit::Mac1 | Unit::MacOut))
        {
            let mut diagnostic = Run::new(trace, cal, extra)?;
            diagnostic.token_only_mac = true;
            if diagnostic.schedule().is_ok() {
                return Err(TimingError::MacMapping(graph));
            }
        }
        return Err(TimingError::Deadlock(graph));
    }
    result
}

#[derive(Default)]
struct Guard {
    reason: Option<Stall>,
    edges: Vec<Node>,
    timed: Option<Node>,
}

impl Guard {
    fn block(&mut self, reason: Stall) {
        self.reason.get_or_insert(reason);
    }

    fn require(&mut self, mark: Option<Node>, why: Stall) {
        if let Some(mark) = mark {
            self.edges.push(mark);
        } else {
            self.block(why);
        }
    }
}

fn dma_unit(d: DmaDecoded) -> Unit {
    Unit::Dma(match d {
        DmaDecoded::Sync { unit }
        | DmaDecoded::LocalDoorbell { unit, .. }
        | DmaDecoded::Transfer2d { unit, .. } => unit,
        DmaDecoded::GlobalDoorbell | DmaDecoded::GlobalSyncHelper => 0,
        DmaDecoded::LocalCoreKickMmio { .. } => 3,
    })
}

fn affected(op: Op) -> &'static [Unit] {
    match op {
        Op::Mac(_) => &[Unit::Mac0, Unit::Mac1, Unit::MacOut],
        Op::Vec(_) => &[Unit::Vec],
        Op::Sfu(_) => &[Unit::Sfu],
        Op::Control(_) => &[Unit::Control],
        _ => &[],
    }
}

impl<'a> Run<'a> {
    fn new(
        trace: &'a NativeTrace,
        cal: &'a Calibration,
        extra: &'a Extra,
    ) -> Result<Self, TimingError> {
        let mut index = BTreeMap::new();
        let mut cores = Vec::new();
        let mut workers = [0; 2];
        for c in &trace.cores {
            let id = c.id;
            if id.cluster >= 2
                || id.core > 4
                || index.insert(id, cores.len()).is_some()
                || c.steps.is_empty()
                || c.steps.last().is_none_or(|s| s.op != Op::Halt)
            {
                return Err(TimingError::Trace(format!("invalid core stream {id:?}")));
            }
            for (seq, s) in c.steps.iter().enumerate() {
                let following_pc = c.steps.get(seq + 1).map(|s| s.pc);
                let restart = !id.controller()
                    && trace.mode != LatencyExecMode::Single
                    && s.next_pc.is_none()
                    && following_pc == Some(0);
                if s.id != (StepId { core: id, seq }) || (s.next_pc != following_pc && !restart) {
                    return Err(TimingError::Trace(format!(
                        "invalid step sequence at {:?}, PC {:#x}",
                        s.id, s.pc
                    )));
                }
            }
            let enabled = id.controller() || trace.mode == LatencyExecMode::Single;
            if !enabled {
                workers[usize::from(id.cluster)] |= 1 << id.core;
            }
            let mut regs = [0; 64];
            regs[1] = 1;
            cores.push(Core {
                id,
                next_step: 0,
                next_issue: 0,
                front: None,
                front_locked: false,
                enabled,
                queued_at: None,
                last_acc: None,
                regs,
                writing: [false; 64],
                written: [None; 64],
                scalar_active: 0,
                scalar_retired: Vec::new(),
                queues: UNITS
                    .iter()
                    .map(|&u| cal.limits(u).map(Queue::new))
                    .collect::<Result<_, _>>()?,
                pending: Pending::default(),
                board: Board::default(),
                stalls: Stalls::default(),
                halt: None,
            });
        }
        if cores.is_empty() {
            return Err(TimingError::Trace("empty dispatch".into()));
        }
        let mut graph = Causality::default();
        for (stream, core) in trace.cores.iter().zip(&mut cores) {
            if stream.precomputed_bootstrap {
                if !trace.cold || !core.enabled {
                    return Err(TimingError::Trace(format!(
                        "unexpected bootstrap seed on {:?}",
                        core.id
                    )));
                }
                let id = stream.steps[0].id;
                let node = graph.add(
                    0,
                    Position(id, Stage::Aux(u32::MAX), Point::Commit),
                    vec![],
                    None,
                );
                let bit = if core.id.controller() { 0 } else { 6 };
                core.board.publish(
                    bit,
                    1 << bit,
                    Grant {
                        step: id,
                        tick: 0,
                        node,
                    },
                );
            }
        }
        Ok(Self {
            trace,
            cal,
            now: 0,
            heap: Events::new(),
            cores,
            index,
            workers,
            jobs: Vec::new(),
            graph,
            signals: std::array::from_fn(|_| Signals::default()),
            bus: Fabric::default(),
            bus_changed: false,
            token_only_mac: false,
            extra,
            reports: Vec::new(),
            warnings: Vec::new(),
        })
    }

    fn step(&self, id: StepId) -> &'a Step {
        &self.trace.cores[self.index[&id.core]].steps[id.seq]
    }

    fn event(&mut self, now: Tick, phase: Phase, id: StepId, sub: u32, event: Event) {
        self.heap.push(Reverse((
            (now, phase, id.core.cluster, id.core.core, id.seq, sub),
            event,
        )));
    }

    fn poll(&mut self, now: Tick, id: StepId, sub: u32) {
        self.event(now, Phase::Wake, id, sub, Event::Poll);
    }

    fn schedule(mut self) -> Result<(DeviceReport, Causality), TimingError> {
        loop {
            let finished = self.bus.advance(self.now);
            self.bus_changed |= !finished.is_empty();
            for (j, _) in finished {
                self.finish_service(j)?;
            }
            loop {
                while self.heap.peek().is_some_and(|e| e.0.0.0 == self.now) {
                    let Reverse((_, event)) = self.heap.pop().expect("event");
                    self.process(event)?;
                }
                let retired = self.retire()?;
                if self.heap.peek().is_some_and(|e| e.0.0.0 == self.now) {
                    continue;
                }
                let mut progress = retired;
                for c in 0..self.cores.len() {
                    progress |= self.issue(c)?;
                }
                for c in 0..self.cores.len() {
                    for unit in UNITS {
                        progress |= self.start_head(c, unit)?;
                    }
                }
                if !progress {
                    break;
                }
            }
            if self.cores.iter().all(|c| c.halt.is_some()) {
                return Ok(self.report());
            }
            if self.bus_changed {
                self.bus_changed = false;
                if let Some(at) = self.bus.rebalance()? {
                    self.event(
                        at,
                        Phase::Retire,
                        self.trace.cores[0].steps[0].id,
                        u32::MAX,
                        Event::Bus(self.bus.epoch),
                    );
                }
            }
            while self
                .heap
                .peek()
                .is_some_and(|e| matches!(e.0.1, Event::Bus(epoch) if epoch != self.bus.epoch))
            {
                self.heap.pop();
            }
            let Some(Reverse((key, _))) = self.heap.peek() else {
                return Err(TimingError::Deadlock(Box::new(self.wait_graph())));
            };
            self.now = key.0;
        }
    }

    fn process(&mut self, event: Event) -> Result<(), TimingError> {
        match event {
            Event::Scalar(c, seq, issue, ready) => self.scalar_done(c, seq, issue, ready),
            Event::Arithmetic(j) => {
                self.jobs[j].arithmetic = true;
                self.physical_done(j);
            }
            Event::Service(j) => self.next_service(j)?,
            Event::Tail(j) => {
                self.jobs[j].transfer = true;
                self.physical_done(j);
            }
            Event::Kick(c, from) => {
                let core = &mut self.cores[c];
                if core.next_step != 0 {
                    core.regs[2..].fill(0);
                    core.written.fill(None);
                    let declarations = std::mem::take(&mut core.board.declarations);
                    core.board = Board::default();
                    core.board.declarations = declarations;
                    core.pending = Pending::default();
                    core.last_acc = None;
                }
                core.enabled = true;
                core.queued_at = Some(from);
            }
            Event::Bus(_) | Event::Poll => {}
        }
        Ok(())
    }

    fn extra_guard(&self, pos: Position, guard: &mut Guard) {
        if let Some(extra) = self.extra.get(&pos) {
            for p in extra {
                guard.require(self.graph.positions.get(p).copied(), Stall::Version);
            }
        }
    }

    fn front_guard(&self, c: usize, step: &Step, units: &[Unit]) -> Guard {
        let core = &self.cores[c];
        let mut guard = Guard::default();
        if !core.enabled {
            guard.block(Stall::Kick);
        }
        if core.front_locked || core.next_issue > self.now {
            guard.block(Stall::FrontSpacing);
        }
        guard
            .edges
            .extend([core.front, core.queued_at].into_iter().flatten());
        for r in step.reads.iter().chain(&step.writes) {
            let i = usize::from(r.index);
            if core.writing[i] {
                guard.block(Stall::Registers);
            }
            guard.edges.extend(core.written[i]);
        }
        for &u in units {
            let q = core.queue(u);
            if q.packets == q.depth {
                guard.block(Stall::FifoFull);
            }
            if core.stalls.blocked == Some(Stall::FifoFull) {
                guard.timed = self.latest(guard.timed, q.last_slot);
            }
        }
        if matches!(step.op, Op::Fence | Op::Halt) {
            if !core.drained() {
                guard.block(Stall::Fence);
            }
            guard.edges.extend(core.drain_edges());
        }
        for span in step.spans.iter().filter(|s| s.access == Access::Fetch) {
            if let Some(writer) = span.version {
                guard.require(
                    self.graph
                        .positions
                        .get(&Position(writer, Stage::Body, Point::Commit))
                        .copied(),
                    Stall::Imem,
                );
            }
        }
        self.extra_guard(Position(step.id, Stage::Front, Point::Start), &mut guard);
        guard
    }

    fn issue(&mut self, c: usize) -> Result<bool, TimingError> {
        let seq = self.cores[c].next_step;
        let Some(step) = self.trace.cores[c].steps.get(seq) else {
            return Ok(false);
        };
        if self.cores[c].front_locked {
            return Ok(false);
        }
        let dma;
        let units = if let Op::Dma(d) = step.op {
            dma = [dma_unit(d)];
            let Unit::Dma(u) = dma[0] else { unreachable!() };
            if u > 5
                || (u == 2 && !(step.id.core.controller() && matches!(d, DmaDecoded::Sync { .. })))
            {
                return Err(TimingError::Unsupported(format!(
                    "DMA unit {u} at {:?} PC {:#x}",
                    step.id, step.pc
                )));
            }
            &dma[..]
        } else {
            affected(step.op)
        };
        let mut guard = self.front_guard(c, step, units);
        if let Some(reason) = guard.reason {
            self.cores[c].stalls.at(self.now, Some(reason));
            return Ok(false);
        }
        let core = &mut self.cores[c];
        for r in &step.reads {
            if core.regs[usize::from(r.index)] != r.value {
                return Err(TimingError::Trace(format!(
                    "operand r{} differs from captured {:#x} at {:?} PC {:#x}",
                    r.index, r.value, step.id, step.pc
                )));
            }
        }
        if let Op::Dma(DmaDecoded::LocalCoreKickMmio {
            core_idx,
            pulse_value: 1,
        }) = step.op
        {
            let cluster = step.id.core.cluster;
            let signal = &mut self.signals[usize::from(cluster)];
            let bit = 1 << core_idx;
            if signal.kicks_issued & bit != 0 {
                let id = CoreId {
                    cluster,
                    core: core_idx as u8,
                };
                return Err(TimingError::Trace(format!(
                    "duplicate kick to {id:?} from PC {:#x}",
                    step.pc
                )));
            }
            signal.kicks_issued |= bit;
        }
        core.stalls.at(self.now, None);
        let operands_ready = step
            .reads
            .iter()
            .filter_map(|r| core.written[usize::from(r.index)])
            .map(|n| self.graph.marks[n].tick)
            .max()
            .unwrap_or(0);
        let (spacing, latency) = cost::front(
            step,
            units.first().copied().unwrap_or(Unit::Front),
            self.cal,
        )?;
        let front = self.graph.add(
            self.now,
            Position(step.id, Stage::Front, Point::Start),
            std::mem::take(&mut guard.edges),
            guard.timed,
        );
        self.graph.marks[front].stall = core.stalls.last.take();
        self.graph
            .positions
            .insert(Position(step.id, Stage::Front, Point::LastRead), front);
        core.front = Some(front);
        core.next_step += 1;
        if step.next_pc.is_none() && core.next_step < self.trace.cores[c].steps.len() {
            core.enabled = false;
        }
        core.next_issue = plus(self.now, spacing)?;
        let next = core.next_issue;
        self.poll(next, step.id, 0);

        if units.is_empty() {
            let core = &mut self.cores[c];
            core.scalar_active += 1;
            if let Op::Dependency(dep) = step.op {
                core.pending.record(step.id, dep);
            }
            for r in &step.writes {
                if r.index > 1 {
                    core.writing[usize::from(r.index)] = true;
                }
            }
            core.front_locked = matches!(
                step.op,
                Op::Branch { .. } | Op::Stall | Op::Fence | Op::Halt
            );
            self.event(
                plus(self.now, latency)?,
                Phase::Retire,
                step.id,
                0,
                Event::Scalar(c, seq, front, operands_ready),
            );
        } else {
            self.enqueue(c, step, units, front, operands_ready)?;
        }
        Ok(true)
    }

    fn scalar_done(&mut self, c: usize, seq: usize, issue: Node, operands_ready: Tick) {
        let step = &self.trace.cores[c].steps[seq];
        let core = &mut self.cores[c];
        let node = self.graph.add(
            self.now,
            Position(step.id, Stage::Front, Point::Commit),
            vec![issue],
            None,
        );
        for r in &step.writes {
            let i = usize::from(r.index);
            if i > 1 {
                core.regs[i] = r.value;
                core.writing[i] = false;
                core.written[i] = Some(node);
            }
        }
        core.scalar_active -= 1;
        if let Op::Region(region) = step.op {
            core.board.declare(
                region,
                Grant {
                    step: step.id,
                    tick: self.now,
                    node,
                },
            );
        }
        if matches!(
            step.op,
            Op::Branch { .. } | Op::Stall | Op::Fence | Op::Halt
        ) {
            core.front = Some(node);
            core.front_locked = false;
        }
        if matches!(step.op, Op::Fence | Op::Halt) {
            core.scalar_retired.clear();
        }
        core.scalar_retired.push(node);
        if step.op == Op::Halt && core.next_step == self.trace.cores[c].steps.len() {
            core.halt = Some(node);
        }
        self.reports.push(EventReport {
            id: issue,
            step: step.id,
            pc: step.pc,
            word: step.word,
            unit: Unit::Front,
            stage: "scalar",
            descriptor: None,
            issue: self.graph.marks[issue].tick,
            operands_ready,
            eligible: self.graph.marks[issue].tick,
            start: self.graph.marks[issue].tick,
            last_byte: None,
            completion: self.now,
            credit_publication: None,
            notification: None,
            blocking_event: self.graph.marks[issue].cause,
            credit_sources: Vec::new(),
            stalls: if matches!(step.op, Op::Branch { .. } | Op::Stall) {
                [(Stall::Branch, self.now - self.graph.marks[issue].tick)].into()
            } else {
                BTreeMap::new()
            },
        });
    }

    fn enqueue(
        &mut self,
        c: usize,
        step: &Step,
        units: &[Unit],
        issue: Node,
        operands_ready: Tick,
    ) -> Result<(), TimingError> {
        let core = &mut self.cores[c];
        let lists: Vec<Vec<Descriptor>> = match step.op {
            Op::Mac(_) => core.pending.drain_mac().into(),
            Op::Control(Control { signal, wait, .. }) => {
                core.front_locked = true;
                vec![vec![Descriptor {
                    dep: super::Dependency {
                        signal,
                        wait: if step.id.core.controller() { 0 } else { wait },
                        ..Default::default()
                    },
                    origin: None,
                }]]
            }
            _ => {
                let (desc, differs) = core.pending.pop_latest();
                if differs {
                    self.warnings.push(format!(
                        "ch0 pop versus drain changes waits or signals at {} PC {:#x}",
                        step.id.core.label(),
                        step.pc
                    ));
                }
                vec![vec![desc]]
            }
        };
        let mut terminals = Vec::new();
        for (&unit, list) in units.iter().zip(lists) {
            let len = list.len();
            core.queue_mut(unit).packets += 1;
            let mut previous = None;
            for (i, desc) in list.into_iter().enumerate() {
                let terminal = i + 1 == len;
                let part = if self.token_only_mac
                    && matches!(unit, Unit::Mac0 | Unit::Mac1 | Unit::MacOut)
                {
                    Part::Token
                } else if terminal {
                    match unit {
                        Unit::Mac0 => Part::Mac,
                        Unit::Mac1 => Part::MacPeer,
                        Unit::MacOut => Part::Out,
                        _ => Part::Body,
                    }
                } else {
                    Part::Token
                };
                let j = self.jobs.len();
                if terminal {
                    terminals.push(j);
                }
                if matches!(desc.dep.wait & 0xc000, 0x4000 | 0x8000) {
                    let unresolved = format!(
                        "unresolved high wait bits {:#06x} at {} PC {:#x}",
                        desc.dep.wait,
                        step.id.core.label(),
                        step.pc
                    );
                    if self.cal.hazard == HazardMode::Strict {
                        return Err(TimingError::Unsupported(unresolved));
                    }
                    self.warnings.push(unresolved);
                }
                self.jobs.push(Job {
                    core: c,
                    step: step.id,
                    subindex: (unit.index() as u32) << 24 | i as u32,
                    unit,
                    part,
                    desc,
                    end_of_packet: terminal,
                    demand: cost::cost(step, unit, part, self.cal)?,
                    after: previous.into_iter().collect(),
                    issue,
                    operands_ready,
                    eligible: None,
                    start: None,
                    last_read: None,
                    retired: None,
                    arithmetic: false,
                    transfer: false,
                    flows: 0,
                    serial: 0,
                    joint: None,
                    last_byte: None,
                    isolated_service: 0,
                    stalls: Stalls {
                        since: self.now,
                        blocked: Some(Stall::FifoOrder),
                        ..Stalls::default()
                    },
                    grants: Vec::new(),
                    guard: None,
                });
                previous = Some(j);
                core.queue_mut(unit).waiting.push_back(j);
            }
        }
        if !self.token_only_mac
            && let [mac, peer, out] = terminals[..]
        {
            self.jobs[mac].joint = Some(peer);
            self.jobs[peer].joint = Some(mac);
            self.jobs[out].after.extend([mac, peer]);
            self.jobs[mac].after.extend(core.last_acc.replace(out));
        }
        Ok(())
    }

    fn latest(&self, a: Option<Node>, b: Option<Node>) -> Option<Node> {
        a.into_iter()
            .chain(b)
            .max_by_key(|&n| (self.graph.marks[n].tick, n))
    }

    fn job_guard(&self, j: JobId) -> Guard {
        let job = &self.jobs[j];
        let core = &self.cores[job.core];
        let step = self.step(job.step);
        let q = core.queue(job.unit);
        let mut g = Guard::default();
        g.edges.push(job.issue);
        g.edges.extend(q.last_start);
        if q.waiting.front() != Some(&j) {
            g.block(Stall::FifoOrder);
        }
        if let Some(origin) = job.desc.origin {
            g.require(
                self.graph
                    .positions
                    .get(&Position(origin, Stage::Front, Point::Commit))
                    .copied(),
                Stall::Descriptor,
            );
        }
        for &other in &job.after {
            g.require(self.jobs[other].retired, Stall::FifoOrder);
        }
        let (bit, wait) = job.waits(step);
        let missing = core.board.missing(job.unit, bit, wait);
        if !missing.producers.is_empty() {
            g.block(Stall::Credits);
        }
        if missing.region_mask.is_some() {
            g.block(Stall::Region);
        }
        if job.part == Part::Token || matches!(step.op, Op::Dma(DmaDecoded::Sync { .. })) {
            if !q.active.is_empty() {
                g.block(Stall::SyncDrain);
            }
            g.edges.extend(q.last_retire);
        }
        if let Op::Control(control) = step.op {
            self.control_guard(core, step, control, &mut g);
        }
        if let Op::Dma(DmaDecoded::LocalCoreKickMmio {
            core_idx,
            pulse_value: 1,
        }) = step.op
        {
            let cluster = step.id.core.cluster;
            let signal = &self.signals[usize::from(cluster)];
            let bit = 1 << core_idx;
            let id = CoreId {
                cluster,
                core: core_idx as u8,
            };
            if signal.started & bit != 0
                && signal.kicked & bit == 0
                && let Some(&target) = self.index.get(&id)
            {
                // The captured worker run must drain before the kick resets its state.
                let worker = &self.cores[target];
                if !worker.drained()
                    || (worker.enabled && worker.next_step < self.trace.cores[target].steps.len())
                {
                    g.block(Stall::Kick);
                }
                g.edges.extend(worker.front);
                g.edges.extend(worker.drain_edges());
            }
        }
        self.extra_guard(job.position(Point::Start), &mut g);
        g
    }

    /// Line length of a 2-D DMA job, if the job is one.
    fn dma_line(&self, j: JobId) -> Option<u32> {
        self.step_line(self.jobs[j].step)
    }

    fn step_line(&self, id: StepId) -> Option<u32> {
        match self.step(id).work {
            super::Work::Dma { geometry, .. } => Some(geometry.len),
            _ => None,
        }
    }

    /// With `dma.pair.serial_line` in the calibration, a u0 transfer and a u5 transfer on the same
    /// core whose lines are both longer than that many bytes do not run at the same time: the later
    /// one starts when the earlier one retires. Shorter lines keep running side by side.
    fn pair_guard(&self, c: usize, j: JobId, g: &mut Guard) -> Result<(), TimingError> {
        const KEY: &str = "dma.pair.serial_line";
        let other = match self.jobs[j].unit {
            Unit::Dma(0) => Unit::Dma(5),
            Unit::Dma(5) => Unit::Dma(0),
            _ => return Ok(()),
        };
        if !self.cal.contains(KEY) {
            return Ok(());
        }
        let limit = self.cal.get(KEY)?;
        let wide = |k: JobId| self.dma_line(k).is_some_and(|len| f64::from(len) > limit);
        if !wide(j) {
            return Ok(());
        }
        // A timing rule, not a data dependency: it blocks the start but adds no ordering edge,
        // so the hazard checker still sees the two transfers as unordered.
        let queue = self.cores[c].queue(other);
        // With an overlap term the pair also keeps program order when both could start.
        let first = self.cal.contains("dma.pair.overlap")
            && queue.waiting.front().is_some_and(|&k| {
                wide(k)
                    && self.jobs[k].step.seq < self.jobs[j].step.seq
                    && self.job_guard(k).reason.is_none()
            });
        if first || queue.active.iter().any(|&k| wide(k)) {
            g.block(Stall::Fabric);
        }
        Ok(())
    }

    fn start_head(&mut self, c: usize, unit: Unit) -> Result<bool, TimingError> {
        let Some(&j) = self.cores[c].queue(unit).waiting.front() else {
            return Ok(false);
        };
        if self.jobs[j].part == Part::MacPeer {
            return Ok(false);
        }
        let peer = self.jobs[j].joint;
        let mut g = self.job_guard(j);
        if let Some(peer) = peer {
            let p = self.job_guard(peer);
            g.edges.extend(p.edges);
            if let Some(reason) = p.reason {
                g.block(reason);
            }
        }
        self.pair_guard(c, j, &mut g)?;
        for job in [Some(j), peer].into_iter().flatten() {
            let q = self.cores[c].queue(self.jobs[job].unit);
            if g.reason.is_none() {
                self.jobs[job].eligible.get_or_insert(self.now);
            }
            if q.active.len() == q.limit {
                g.block(Stall::ActiveLimit);
                g.timed = self.latest(g.timed, q.last_retire);
            }
            if q.next > self.now {
                g.block(Stall::InitiationInterval);
                g.timed = self.latest(g.timed, q.last_start);
            }
        }
        self.jobs[j].stalls.at(self.now, g.reason);
        if let Some(peer) = peer {
            self.jobs[peer].stalls.at(self.now, g.reason);
        }
        if g.reason.is_some() {
            return Ok(false);
        }
        // Collect both terminals' ready credits before either compute lane starts. The
        // two lists address distinct credit cells, so the reservations cannot conflict.
        for job in [Some(j), peer].into_iter().flatten() {
            let sub = &self.jobs[job];
            let (bit, wait) = sub.waits(self.step(sub.step));
            let grants = self.cores[c]
                .board
                .reserve(sub.unit, bit, wait, sub.step, self.now)
                .expect("checked guards");
            g.edges.extend(grants.iter().map(|d| d.node));
            self.jobs[job].grants = grants;
        }
        if let Some(peer) = peer {
            let spacing = self.jobs[j].demand.ii;
            self.jobs[peer].demand.ii = spacing;
            self.start(peer, &g)?;
        }
        self.start(j, &g)?;
        Ok(true)
    }

    /// Cycles of a serialized u0/u5 pair that run side by side (`dma.pair.overlap`): the later
    /// transfer sets up while the last line of the earlier one is still in flight. The earlier
    /// one has retired by now, so the time comes off the later one's floor.
    fn pair_overlap(&self, j: JobId) -> Result<Tick, TimingError> {
        const KEY: &str = "dma.pair.overlap";
        let other = match self.jobs[j].unit {
            Unit::Dma(0) => Unit::Dma(5),
            Unit::Dma(5) => Unit::Dma(0),
            _ => return Ok(0),
        };
        if !self.cal.contains(KEY) || !self.cal.contains("dma.pair.serial_line") {
            return Ok(0);
        }
        let limit = self.cal.get("dma.pair.serial_line")?;
        let queue = self.cores[self.jobs[j].core].queue(other);
        let Some(retired) = queue.last_retire else {
            return Ok(0);
        };
        let earlier = self.graph.marks[retired].pos.0;
        let wide = |line: Option<u32>| line.is_some_and(|len| f64::from(len) > limit);
        if !wide(self.dma_line(j)) || !wide(self.step_line(earlier)) {
            return Ok(0);
        }
        let since = self.now - self.graph.marks[retired].tick;
        Ok((self.cal.get(KEY)? as Tick).saturating_sub(since))
    }

    fn start(&mut self, j: JobId, g: &Guard) -> Result<(), TimingError> {
        let overlap = self.pair_overlap(j)?;
        let job = &mut self.jobs[j];
        job.demand.floor = job.demand.floor.saturating_sub(overlap);
        let mark = self.graph.add(
            self.now,
            job.position(Point::Start),
            g.edges.clone(),
            g.timed,
        );
        self.graph.marks[mark].stall = job.stalls.last;
        job.start = Some(mark);
        let q = self.cores[job.core].queue_mut(job.unit);
        q.waiting.pop_front();
        q.active.push_back(j);
        if job.end_of_packet {
            q.packets -= 1;
            q.last_slot = Some(mark);
        }
        q.next = plus(self.now, job.demand.ii)?;
        q.last_start = Some(mark);
        job.guard = self.graph.marks[mark].cause;
        let (id, sub, next) = (job.step, job.subindex, q.next);
        let end = plus(self.now, job.demand.latency)?;
        let ports = std::mem::take(&mut job.demand.ports);
        let peer = job.part == Part::MacPeer;
        let serial = !job.demand.transfer.is_empty()
            || matches!(
                self.trace.cores[job.core].steps[job.step.seq].work,
                super::Work::Dma { .. }
            );
        job.transfer = !serial;
        // Only synthetic dependencies without a payload may publish earlier.
        if self.cal.token_start_credit && job.part == Part::Token {
            let (bit, _) = job.waits(&self.trace.cores[job.core].steps[job.step.seq]);
            self.cores[job.core].board.publish(
                bit,
                job.desc.dep.signal,
                Grant {
                    step: job.step,
                    tick: self.now,
                    node: mark,
                },
            );
        }
        self.poll(next, id, sub);
        if !peer {
            if serial {
                self.event(end, Phase::Retire, id, sub, Event::Service(j));
            } else {
                self.event(end, Phase::Retire, id, sub, Event::Arithmetic(j));
                for request in ports {
                    self.arrive(j, request)?;
                }
            }
        }
        Ok(())
    }

    fn arrive(&mut self, j: JobId, request: Service) -> Result<(), TimingError> {
        let job = &mut self.jobs[j];
        job.serial = job
            .serial
            .checked_add(1)
            .ok_or(TimingError::Overflow("transfer count"))?;
        job.flows += 1;
        let ideal = self.bus.arrive((j, job.serial), request, self.cal)?;
        if !job.transfer {
            job.isolated_service = plus(job.isolated_service, ideal)?;
        }
        self.bus_changed = true;
        Ok(())
    }

    fn next_service(&mut self, j: JobId) -> Result<(), TimingError> {
        let job = &mut self.jobs[j];
        if let Some(request) = job.demand.transfer.pop_front() {
            return self.arrive(j, request);
        }
        job.last_byte = Some(self.now);
        let start = self.graph.marks[job.start.expect("started")].tick;
        let tick = plus(self.now, job.demand.tail)?.max(plus(start, job.demand.floor)?);
        let (id, sub) = (job.step, job.subindex);
        job.arithmetic = true;
        // Lines of a windowed transfer are in flight until the floor ends, so its source stays
        // busy as long.
        if job.demand.floor == 0 {
            self.physical_done(j);
        }
        self.event(tick, Phase::Retire, id, sub, Event::Tail(j));
        Ok(())
    }

    fn finish_service(&mut self, j: JobId) -> Result<(), TimingError> {
        let job = &mut self.jobs[j];
        job.flows -= 1;
        if job.flows == 0 {
            job.last_byte = Some(self.now);
            if !job.transfer {
                self.next_service(j)?;
            } else {
                self.physical_done(j);
            }
        }
        Ok(())
    }

    fn physical_done(&mut self, j: JobId) {
        let job = &mut self.jobs[j];
        if job.arithmetic && job.flows == 0 && job.last_read.is_none() {
            let mark = self.graph.add(
                self.now,
                job.position(Point::LastRead),
                job.start.into_iter().collect(),
                None,
            );
            job.last_read = Some(mark);
            if let Some(peer) = job.joint {
                self.jobs[peer].arithmetic = true;
                self.jobs[peer].transfer = true;
                let p = self.jobs[peer].position(Point::LastRead);
                let mark = self.graph.add(self.now, p, vec![mark], None);
                self.jobs[peer].last_read = Some(mark);
            }
        }
    }

    fn retire(&mut self) -> Result<bool, TimingError> {
        let mut progress = false;
        for c in 0..self.cores.len() {
            for unit in UNITS {
                while let Some(&j) = self.cores[c].queue(unit).active.front() {
                    let job = &self.jobs[j];
                    if !job.transfer || job.last_read.is_none() {
                        break;
                    }
                    let mut g = Guard::default();
                    self.extra_guard(job.position(Point::Commit), &mut g);
                    if g.reason.is_some() {
                        break;
                    }
                    g.edges.extend(
                        [job.last_read, self.cores[c].queue(unit).last_retire]
                            .into_iter()
                            .flatten(),
                    );
                    let commit =
                        self.graph
                            .add(self.now, job.position(Point::Commit), g.edges, None);
                    self.complete(j, commit)?;
                    progress = true;
                }
            }
        }
        Ok(progress)
    }

    fn complete(&mut self, j: JobId, commit: Node) -> Result<(), TimingError> {
        let job = &mut self.jobs[j];
        let step = &self.trace.cores[job.core].steps[job.step.seq];
        let (bit, _) = job.waits(step);
        let core = &mut self.cores[job.core];
        let q = core.queue_mut(job.unit);
        q.active.pop_front();
        q.last_retire = Some(commit);
        job.retired = Some(commit);
        let grant = Grant {
            step: job.step,
            tick: self.now,
            node: commit,
        };
        let early_credit = self.cal.token_start_credit && job.part == Part::Token;
        if !early_credit {
            core.board.publish(bit, job.desc.dep.signal, grant);
        }
        if job.unit == Unit::Control {
            core.front_locked = false;
            core.front = Some(commit);
        }
        let start = self.graph.marks[job.start.expect("started")].tick;
        let last = self.graph.marks[job.last_read.expect("physically done")].tick;
        let mut stalls = std::mem::take(&mut job.stalls.totals);
        let base = plus(plus(start, job.demand.latency)?, job.isolated_service)?
            .max(plus(start, job.demand.floor)?);
        if let Some(byte) = job.last_byte
            && byte > base
            && job.part != Part::MacPeer
        {
            self.graph.marks[job.last_read.expect("physically done")].stall = Some(Stall::Fabric);
            stalls.insert(Stall::Fabric, byte - base);
        }
        let expected = plus(last, job.demand.tail)?.max(plus(start, job.demand.floor)?);
        if self.now > expected {
            self.graph.marks[commit].stall = Some(Stall::Retirement);
            stalls.insert(Stall::Retirement, self.now - expected);
        }
        let notify = matches!(
            step.op,
            Op::Dma(DmaDecoded::LocalDoorbell { .. } | DmaDecoded::GlobalDoorbell)
        );
        self.reports.push(EventReport {
            id: job.start.expect("started"),
            step: step.id,
            pc: step.pc,
            word: step.word,
            unit: job.unit,
            stage: match job.part {
                Part::Token => "token",
                Part::Mac => "compute",
                Part::MacPeer => "compute peer",
                Part::Out => "output",
                Part::Body => "execute",
            },
            descriptor: job.desc.origin,
            issue: self.graph.marks[job.issue].tick,
            operands_ready: job.operands_ready,
            eligible: job.eligible.unwrap_or(start),
            start,
            last_byte: job.last_byte,
            completion: self.now,
            credit_publication: (job.desc.dep.signal & 0x3fff != 0).then_some(if early_credit {
                start
            } else {
                self.now
            }),
            notification: notify.then_some(self.now),
            blocking_event: job.guard,
            credit_sources: std::mem::take(&mut job.grants),
            stalls,
        });
        match step.op {
            Op::Control(control) => self.control_done(step.id.core, control, commit),
            Op::Dma(DmaDecoded::LocalCoreKickMmio {
                core_idx,
                pulse_value: 1,
            }) => {
                let cluster = step.id.core.cluster;
                let id = CoreId {
                    cluster,
                    core: core_idx as u8,
                };
                let Some(&target) = self.index.get(&id) else {
                    return Err(TimingError::Trace(format!(
                        "kick to absent worker {id:?} from PC {:#x}",
                        step.pc
                    )));
                };
                let bit = 1 << core_idx;
                let signal = &mut self.signals[usize::from(cluster)];
                if self.cores[target].next_step == self.trace.cores[target].steps.len() {
                    return Err(TimingError::Trace(format!(
                        "kick to exhausted worker {id:?} from PC {:#x}",
                        step.pc
                    )));
                }
                signal.started |= bit;
                signal.kicked |= bit;
                signal.start[core_idx].clear();
                signal.done[core_idx].clear();
                let wait = if self.cal.unit_cost {
                    1
                } else {
                    self.cal.get("kick_wake")?.ceil() as Tick
                };
                self.event(
                    plus(self.now, wait)?,
                    Phase::Wake,
                    step.id,
                    0,
                    Event::Kick(target, commit),
                );
            }
            _ => {}
        }
        Ok(())
    }

    fn control_guard(&self, core: &Core, step: &Step, control: Control, g: &mut Guard) {
        let cl = usize::from(core.id.cluster);
        let signal = &self.signals[cl];
        let peer = &self.signals[1 - cl];
        let Control {
            signal: sig, wait, ..
        } = control;
        if core.id.controller() {
            let collection = match (sig, wait) {
                (0x0010, 0x03c8) => Some(&signal.start),
                (_, 0x03d0) => Some(&signal.done),
                _ => None,
            };
            if let Some(arrivals) = collection {
                let workers = self.workers[cl];
                let participants = if signal.kicks_issued == 0 {
                    signal.started
                } else {
                    signal.kicked
                };
                if workers == 0 || participants != workers {
                    g.block(Stall::Barrier);
                }
                for (local, marks) in arrivals.iter().enumerate() {
                    if workers & (1 << local) != 0 {
                        g.require(marks.front().copied(), Stall::Barrier);
                    }
                }
            }
            match (sig, wait) {
                (0x0010, 0x0410) => g.require(peer.peer_start.front().copied(), Stall::Barrier),
                (0x0011, 0x0410) => g.require(peer.peer_done.front().copied(), Stall::Barrier),
                (0x0010, 0x03c8) | (0x03d0, 0x0011) => {
                    let unit = if wait == 0x03c8 {
                        Unit::Dma(3)
                    } else {
                        Unit::Dma(0)
                    };
                    if !core.queue(unit).drained() {
                        g.block(Stall::SyncDrain);
                    }
                    g.edges.extend(core.queue(unit).last_retire);
                }
                _ => {}
            }
        } else {
            if (sig, wait) == (0x0820, 0x1800) && step.next_pc.is_some() {
                if !signal.done[usize::from(core.id.core)].is_empty() {
                    g.block(Stall::Barrier);
                }
                g.require(signal.released, Stall::Barrier);
            }
            if matches!(sig, 0x0840 | 0x1840) {
                if core.scalar_active != 0
                    || UNITS
                        .iter()
                        .any(|&u| u != Unit::Control && !core.queue(u).drained())
                {
                    g.block(Stall::SyncDrain);
                }
                g.edges.extend(
                    core.scalar_retired
                        .iter()
                        .copied()
                        .chain(UNITS.iter().filter_map(|&u| core.queue(u).last_retire)),
                );
            }
        }
    }

    fn control_done(&mut self, core: CoreId, control: Control, mark: Node) {
        let cl = usize::from(core.cluster);
        match (core.controller(), control.signal, control.wait) {
            (false, 0x1800, 0) => self.signals[cl].start[usize::from(core.core)].push_back(mark),
            (false, 0x1840, 0x0840) => {
                self.signals[cl].done[usize::from(core.core)].push_back(mark)
            }
            (true, 0x0410, 0x0010) => self.signals[cl].peer_start.push_back(mark),
            (true, _, 0x03d0) => {
                let signal = &mut self.signals[cl];
                signal.kicks_issued = 0;
                signal.kicked = 0;
                signal.released = None;
                for (start, done) in signal.start.iter_mut().zip(&mut signal.done) {
                    // A start arrival after the done arrival belongs to the next round.
                    let done = done.pop_front();
                    while start.front().is_some_and(|&s| done.is_some_and(|d| s < d)) {
                        start.pop_front();
                    }
                }
                if control.signal == 0x0410 {
                    signal.peer_done.push_back(mark);
                }
            }
            (true, 0x0010, 0x0410) => {
                self.signals[1 - cl].peer_start.pop_front();
            }
            (true, 0x0011, 0x0410) => {
                self.signals[1 - cl].peer_done.pop_front();
            }
            (true, 0x0011, 0x0010) => self.signals[cl].released = Some(mark),
            _ => {}
        }
    }

    fn wait_graph(&self) -> WaitGraph {
        let mut nodes = Vec::new();
        for (c, core) in self.cores.iter().enumerate() {
            let region_masks = || {
                core.board
                    .declarations
                    .iter()
                    .filter(|d| d.mask != 0 && d.consumed_by.is_none())
                    .map(|r| r.mask)
                    .collect::<Vec<_>>()
            };
            if let Some(step) = self.trace.cores[c].steps.get(core.next_step) {
                let u = if let Op::Dma(d) = step.op {
                    vec![dma_unit(d)]
                } else {
                    affected(step.op).to_vec()
                };
                let g = self.front_guard(c, step, &u);
                let blocking = u.into_iter().find(|&unit| {
                    let q = core.queue(unit);
                    q.packets == q.depth
                });
                let reason = g.reason.unwrap_or(if core.front_locked {
                    Stall::Barrier
                } else {
                    Stall::Fence
                });
                let waiting_on = if reason == Stall::Imem {
                    step.spans
                        .iter()
                        .filter(|s| s.access == Access::Fetch)
                        .filter_map(|s| s.version)
                        .collect()
                } else {
                    core.queues
                        .iter()
                        .filter_map(|q| q.waiting.front().or(q.active.front()))
                        .map(|&j| self.jobs[j].step)
                        .collect()
                };
                let q = blocking.map(|u| core.queue(u));
                nodes.push(WaitNode {
                    step: step.id,
                    pc: step.pc,
                    word: step.word,
                    operands: step.reads.clone(),
                    unit: Unit::Front,
                    waiting: q.map_or(0, |q| q.packets),
                    active: q.map_or(0, |q| q.active.len()),
                    depth: q.map(|q| q.depth).filter(|&n| n != usize::MAX),
                    active_limit: q.map(|q| q.limit).filter(|&n| n != usize::MAX),
                    reason,
                    missing: MissingCredits::default(),
                    waiting_on,
                    region_masks: region_masks(),
                    barrier_epoch: core.front_locked.then_some(0),
                });
            }
            for unit in UNITS {
                let q = core.queue(unit);
                let Some(&j) = q.active.front().or(q.waiting.front()) else {
                    continue;
                };
                let job = &self.jobs[j];
                let step = self.step(job.step);
                let (bit, wait) = job.waits(step);
                let missing = core.board.missing(job.unit, bit, wait);
                let mut waiting_on = job
                    .after
                    .iter()
                    .filter(|&&a| self.jobs[a].retired.is_none())
                    .map(|&a| self.jobs[a].step)
                    .collect::<Vec<_>>();
                waiting_on.extend(
                    job.joint
                        .map(|a| self.jobs[a].step)
                        .filter(|&id| id != job.step),
                );
                for other in &self.jobs {
                    if other.core == c
                        && other.retired.is_none()
                        && other.desc.dep.signal & (1 << bit) != 0
                    {
                        let (p, _) = other.waits(self.step(other.step));
                        if missing.producers.contains(&p) {
                            waiting_on.push(other.step);
                        }
                    }
                }
                for point in [Point::Start, Point::Commit] {
                    if let Some(extra) = self.extra.get(&job.position(point)) {
                        waiting_on.extend(
                            extra
                                .iter()
                                .filter(|p| !self.graph.positions.contains_key(p))
                                .map(|p| p.0),
                        );
                    }
                }
                if job.unit == Unit::Control && job.step.core.controller() {
                    waiting_on.extend(
                        self.trace
                            .cores
                            .iter()
                            .filter(|x| x.id != job.step.core)
                            .filter_map(|x| {
                                x.steps
                                    .iter()
                                    .find(|s| matches!(s.op, Op::Control(_)))
                                    .map(|s| s.id)
                            }),
                    );
                }
                waiting_on.sort_unstable();
                waiting_on.dedup();
                let reason = self.job_guard(j).reason.unwrap_or(if job.start.is_some() {
                    Stall::Retirement
                } else {
                    Stall::FifoOrder
                });
                nodes.push(WaitNode {
                    step: step.id,
                    pc: step.pc,
                    word: step.word,
                    operands: step.reads.clone(),
                    unit,
                    waiting: q.packets,
                    active: q.active.len(),
                    depth: (q.depth != usize::MAX).then_some(q.depth),
                    active_limit: (q.limit != usize::MAX).then_some(q.limit),
                    reason,
                    missing,
                    waiting_on,
                    region_masks: region_masks(),
                    barrier_epoch: (unit == Unit::Control).then_some(0),
                });
            }
        }
        WaitGraph {
            tick: self.now,
            nodes,
        }
    }

    fn report(mut self) -> (DeviceReport, Causality) {
        let last = self
            .cores
            .iter()
            .filter_map(|c| c.halt)
            .max_by_key(|&n| (self.graph.marks[n].tick, n))
            .expect("all cores halted");
        let cycles = self.graph.marks[last].tick;
        let mut path = Vec::new();
        let mut n = Some(last);
        while let Some(i) = n {
            let m = &self.graph.marks[i];
            let step = self.step(m.pos.0);
            let milestone = match (m.pos.1, m.pos.2) {
                (Stage::Front, Point::Start) => "issue",
                (_, Point::Start) => "start",
                (_, Point::LastRead) => "last read",
                (_, Point::Commit) => "completion",
            };
            path.push(PathEvent {
                event: i,
                step: step.id,
                pc: step.pc,
                milestone,
                tick: m.tick,
                last_guard: m.stall,
            });
            n = m.cause;
        }
        path.reverse();
        let mut cores = Vec::new();
        for c in &self.cores {
            let halt = self.graph.marks[c.halt.expect("halted")].tick;
            let mut stalls = c.stalls.totals.clone();
            let events = self
                .reports
                .iter()
                .filter(|e| e.step.core == c.id)
                .collect::<Vec<_>>();
            let busy_cycles = union_time(events.iter().map(|e| (e.start, e.completion)).collect());
            let mut intervals = BTreeMap::<String, Vec<_>>::new();
            for e in &events {
                intervals
                    .entry(e.unit.to_string())
                    .or_default()
                    .push((e.start, e.completion));
                for (&kind, &ticks) in &e.stalls {
                    *stalls.entry(kind).or_default() += ticks;
                }
            }
            let last_write = self.trace.cores[self.index[&c.id]]
                .steps
                .iter()
                .filter_map(|s| {
                    s.spans
                        .iter()
                        .filter(|p| {
                            p.access == Access::Write && p.space != super::Space::Accumulator
                        })
                        .filter_map(|p| {
                            let stage = if matches!(s.op, Op::Mac(_))
                                && p.space != super::Space::Accumulator
                            {
                                Stage::Output
                            } else {
                                Stage::Body
                            };
                            self.graph
                                .positions
                                .get(&Position(s.id, stage, Point::Commit))
                                .map(|&n| self.graph.marks[n].tick)
                        })
                        .max()
                })
                .max();
            let pending = c.pending.leftovers();
            if let Some(d) = pending.iter().find(|d| !d.known_end_marker) {
                self.warnings.push(format!(
                    "{} HALT retained unclassified ch{} descriptor at PC {:#x}",
                    c.id.label(),
                    d.channel,
                    self.step(d.step).pc
                ));
            }
            cores.push(CoreReport {
                core: c.id,
                busy_cycles,
                unit_busy_cycles: intervals
                    .into_iter()
                    .map(|(u, t)| (u, union_time(t)))
                    .collect(),
                stalls,
                credit_leftovers: c.board.leftovers(),
                pending,
                regions: c.board.declarations.clone(),
                halt,
                last_write,
                first_doorbell: events.iter().filter_map(|e| e.notification).min(),
                last_doorbell: events.iter().filter_map(|e| e.notification).max(),
            });
        }
        self.reports.sort_by_key(|e| (e.start, e.step, e.id));
        let notifications = self
            .reports
            .iter()
            .filter(|e| e.notification.is_some())
            .cloned()
            .collect();
        let ns = self.cal.clock_mhz.map(|mhz| 1000.0 * cycles as f64 / mhz);
        (
            DeviceReport {
                dispatch: self.trace.dispatch.id,
                mode: format!("{:?}", self.trace.mode),
                cold: self.trace.cold,
                cycles,
                clock_mhz: self.cal.clock_mhz,
                clock_source: self.cal.clock_source,
                ns,
                driver_completion_ns: ns
                    .zip(self.cal.completion)
                    .map(|(ns, model)| model.predict_ns(ns)),
                assumed_parameters: self.cal.assumed,
                hazard_mode: self.cal.hazard,
                conflicts: Vec::<Conflict>::new(),
                added_cycles: 0,
                cores,
                critical_path: path,
                notifications,
                service_bytes: self.bus.bytes,
                warnings: self.warnings,
                events: self.reports,
            },
            self.graph,
        )
    }
}
