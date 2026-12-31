// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Memory order is proven from causal events, independently of the selected delays.

use std::collections::BTreeMap;
use std::fmt;
use std::ops::Range;

use super::scoreboard::Node;
use super::trace::Place;
use super::{Access, NativeTrace, Op, Owner, Space, Step, StepId, Tick};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
pub enum HazardKind {
    Raw,
    War,
    Waw,
}

/// What two accesses without a guaranteed order put at risk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
pub enum OrderGap {
    /// A load replaces data in SRAM that an earlier step may still read.
    Reload,
    /// A step may read data before the earlier write of it is done.
    EarlyRead,
    /// Any other write over data that an earlier step may still read or write.
    Overwrite,
}

impl fmt::Display for OrderGap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Reload => "load over data that a step may still read",
            Self::EarlyRead => "step that may read data before it is written",
            Self::Overwrite => "write over data that a step may still read or write",
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Stage {
    Front,
    Body,
    Output,
    Aux(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Point {
    Start,
    LastRead,
    Commit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Position(pub StepId, pub Stage, pub Point);

#[derive(Clone, Debug, serde::Serialize)]
pub struct Conflict {
    pub kind: HazardKind,
    pub earlier: StepId,
    pub earlier_pc: u32,
    pub later: StepId,
    pub later_pc: u32,
    pub space: Space,
    pub owner: Owner,
    pub bytes: Range<u64>,
    #[serde(skip)]
    pub(crate) from: Option<Position>,
    #[serde(skip)]
    pub(crate) to: Option<Position>,
}

impl fmt::Display for Conflict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:?} {:?}/{:?} [{:#x}..{:#x}) between {} PC {:#x} and {} PC {:#x}",
            self.kind,
            self.space,
            self.owner,
            self.bytes.start,
            self.bytes.end,
            self.earlier.core.label(),
            self.earlier_pc,
            self.later.core.label(),
            self.later_pc
        )
    }
}

fn stage(step: &Step, access: Access, space: Space) -> Stage {
    match access {
        Access::Fetch => Stage::Front,
        Access::OutputRead => Stage::Output,
        Access::Write if space != Space::Accumulator && matches!(step.op, Op::Mac(_)) => {
            Stage::Output
        }
        _ => Stage::Body,
    }
}

type Dependences = BTreeMap<(Position, Position), Conflict>;

pub(crate) fn conflicts(trace: &NativeTrace) -> Result<Vec<Conflict>, super::TimingError> {
    let steps: BTreeMap<_, _> = trace
        .cores
        .iter()
        .flat_map(|c| c.steps.iter())
        .map(|s| (s.id, s))
        .collect();
    let mut pairs = Dependences::new();
    let mut make = |kind, a: &Step, sa, pa, b: &Step, sb, pb, (space, owner), bytes| {
        if a.id == b.id {
            return;
        }
        let from = Position(a.id, sa, pa);
        let to = Position(b.id, sb, pb);
        pairs.entry((from, to)).or_insert(Conflict {
            kind,
            earlier: a.id,
            earlier_pc: a.pc,
            later: b.id,
            later_pc: b.pc,
            space,
            owner,
            bytes,
            from: Some(from),
            to: Some(to),
        });
    };
    type Successors<'a> = BTreeMap<(Place, Option<StepId>), BTreeMap<u64, (u64, &'a Step)>>;
    let mut replacements = Successors::new();
    for step in steps.values() {
        for span in step.spans.iter().filter(|s| s.access == Access::Write) {
            let place = (span.space, span.owner);
            if let Some(old) = span.version {
                let writer = steps.get(&old).ok_or_else(|| {
                    super::TimingError::Trace(format!(
                        "absent memory version {old:?} referenced at {:?} PC {:#x}",
                        step.id, step.pc
                    ))
                })?;
                make(
                    HazardKind::Waw,
                    writer,
                    stage(writer, Access::Write, span.space),
                    Point::Commit,
                    step,
                    stage(step, Access::Write, span.space),
                    Point::Commit,
                    place,
                    span.bytes.clone(),
                );
            }
            if span.version != Some(step.id) {
                replacements
                    .entry((place, span.version))
                    .or_default()
                    .insert(span.bytes.start, (span.bytes.end, step));
            }
        }
    }
    for step in steps.values() {
        for span in step.spans.iter().filter(|s| s.access != Access::Write) {
            let place = (span.space, span.owner);
            let st = stage(step, span.access, span.space);
            if let Some(old) = span.version {
                let writer = steps.get(&old).ok_or_else(|| {
                    super::TimingError::Trace(format!(
                        "absent memory version {old:?} referenced at {:?} PC {:#x}",
                        step.id, step.pc
                    ))
                })?;
                make(
                    HazardKind::Raw,
                    writer,
                    stage(writer, Access::Write, span.space),
                    Point::Commit,
                    step,
                    st,
                    Point::Start,
                    place,
                    span.bytes.clone(),
                );
            }
            if let Some(writes) = replacements.get(&(place, span.version)) {
                let first = writes
                    .range(..=span.bytes.start)
                    .next_back()
                    .map_or(span.bytes.start, |(&k, _)| k);
                for (&start, &(end, writer)) in writes.range(first..span.bytes.end) {
                    let intersection = start.max(span.bytes.start)..end.min(span.bytes.end);
                    if !intersection.is_empty() {
                        make(
                            HazardKind::War,
                            step,
                            st,
                            Point::LastRead,
                            writer,
                            stage(writer, Access::Write, span.space),
                            Point::Start,
                            place,
                            intersection,
                        );
                    }
                }
            }
        }
    }
    Ok(pairs.into_values().collect())
}

#[derive(Clone)]
pub(crate) struct Mark {
    pub tick: Tick,
    pub pos: Position,
    pub dependencies: Vec<Node>,
    pub cause: Option<Node>,
    pub stall: Option<super::Stall>,
}

#[derive(Default)]
pub(crate) struct Causality {
    pub marks: Vec<Mark>,
    pub positions: BTreeMap<Position, Node>,
}

impl Causality {
    pub fn add(
        &mut self,
        now: Tick,
        position: Position,
        mut parents: Vec<Node>,
        timed_cause: Option<Node>,
    ) -> Node {
        parents.sort_unstable();
        parents.dedup();
        let cause = parents
            .iter()
            .copied()
            .chain(timed_cause)
            .max_by_key(|&n| (self.marks[n].tick, n));
        let node = self.marks.len();
        self.marks.push(Mark {
            tick: now,
            pos: position,
            dependencies: parents,
            cause,
            stall: None,
        });
        self.positions.insert(position, node);
        node
    }

    pub fn ordered(&self, from: Position, to: Position) -> bool {
        let Some((&from, &to)) = self.positions.get(&from).zip(self.positions.get(&to)) else {
            return false;
        };
        if from == to {
            return true;
        }
        if from > to {
            return false;
        }
        let mut search = vec![to];
        let mut seen = vec![false; to - from + 1];
        while let Some(node) = search.pop() {
            if std::mem::replace(&mut seen[node - from], true) {
                continue;
            }
            for &parent in &self.marks[node].dependencies {
                if parent == from {
                    return true;
                }
                if parent > from {
                    search.push(parent);
                }
            }
        }
        false
    }
}
