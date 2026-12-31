// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use std::collections::{BTreeMap, VecDeque};
use std::fmt;

use super::{Dependency, Region, StepId, Tick};

pub(crate) type Node = usize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
pub enum Unit {
    Dma(u8),
    Mac0,
    Mac1,
    MacOut,
    Vec,
    Sfu,
    Control,
    Front,
}

pub(crate) const UNITS: [Unit; 12] = [
    Unit::Dma(0),
    Unit::Dma(1),
    Unit::Dma(2),
    Unit::Dma(3),
    Unit::Dma(4),
    Unit::Dma(5),
    Unit::Mac0,
    Unit::Mac1,
    Unit::MacOut,
    Unit::Vec,
    Unit::Sfu,
    Unit::Control,
];

impl Unit {
    pub(crate) fn index(self) -> usize {
        match self {
            Self::Dma(u) => usize::from(u),
            Self::Mac0 => 6,
            Self::Mac1 => 7,
            Self::MacOut => 8,
            Self::Vec => 9,
            Self::Sfu => 10,
            Self::Control => 11,
            Self::Front => 12,
        }
    }

    pub(crate) fn bit(self, controller: bool, sub: u32) -> u8 {
        match self {
            Self::Dma(u) if controller => u,
            Self::Dma(u) => u + 5,
            Self::Mac0 => 0,
            Self::Mac1 => 1,
            Self::MacOut => 2,
            Self::Vec => 3,
            Self::Sfu => 4,
            Self::Control if controller => {
                if sub == 2 {
                    5
                } else {
                    4
                }
            }
            Self::Control => 11,
            Self::Front => unreachable!("front end has no producer bit"),
        }
    }
}

impl fmt::Display for Unit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dma(u) => write!(f, "u{u}"),
            Self::Mac0 => f.write_str("MAC0"),
            Self::Mac1 => f.write_str("MAC1"),
            Self::MacOut => f.write_str("MAC_OUT"),
            Self::Vec => f.write_str("VEC"),
            Self::Sfu => f.write_str("SFU"),
            Self::Control => f.write_str("70"),
            Self::Front => f.write_str("front"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct Grant {
    pub step: StepId,
    pub tick: Tick,
    #[serde(skip)]
    pub(crate) node: Node,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Descriptor {
    pub dep: Dependency,
    pub origin: Option<StepId>,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct PendingDependency {
    pub step: StepId,
    pub channel: u8,
    pub flags: u32,
    pub signal: u16,
    pub wait: u16,
    pub known_end_marker: bool,
}

#[derive(Default)]
pub(crate) struct Pending([Vec<Descriptor>; 16]);

impl Pending {
    pub fn record(&mut self, step: StepId, dep: Dependency) {
        let list = &mut self.0[usize::from(dep.channel)];
        if dep.reset {
            list.clear();
        }
        list.push(Descriptor {
            dep,
            origin: Some(step),
        });
    }

    pub fn pop_latest(&mut self) -> (Descriptor, bool) {
        let newest = self.0[0].pop().unwrap_or_default();
        let differs = self.0[0]
            .iter()
            .any(|d| d.dep.signal & 0x3fff != 0 || d.dep.wait != 0);
        (newest, differs)
    }

    pub fn drain_mac(&mut self) -> [Vec<Descriptor>; 3] {
        [9, 5, 3].map(|ch| {
            let mut list = std::mem::take(&mut self.0[ch]);
            if list.is_empty() {
                list.push(Descriptor::default());
            }
            list
        })
    }

    pub fn leftovers(&self) -> Vec<PendingDependency> {
        self.0
            .iter()
            .flatten()
            .filter_map(|d| {
                let dep = d.dep;
                Some(PendingDependency {
                    step: d.origin?,
                    channel: dep.channel,
                    flags: dep.flags,
                    signal: dep.signal,
                    wait: dep.wait,
                    known_end_marker: (dep.channel, dep.signal, dep.wait) == (9, 3, 3)
                        || (dep.signal, dep.wait) == (0, 0),
                })
            })
            .collect()
    }
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct MissingCredits {
    pub producers: Vec<u8>,
    pub region_mask: Option<u32>,
}

impl MissingCredits {
    pub fn is_empty(&self) -> bool {
        self.producers.is_empty() && self.region_mask.is_none()
    }
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct CreditLeftover {
    pub destination: u8,
    pub producer: u8,
    pub count: usize,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct RegionRecord {
    pub declaration: StepId,
    pub channel: u8,
    pub slot: u32,
    pub mask: u32,
    pub zero: u32,
    pub address: u32,
    pub length: u32,
    pub tail: u32,
    pub declared_at: Tick,
    pub consumed_by: Option<StepId>,
    pub consumed_at: Option<Tick>,
}

#[derive(Default)]
pub(crate) struct Board {
    credits: [[VecDeque<Grant>; 14]; 14],
    regions: BTreeMap<u32, VecDeque<(usize, Grant)>>,
    pub declarations: Vec<RegionRecord>,
}

impl Board {
    fn wait_bits(unit: Unit, bit: u8, wait: u16) -> impl Iterator<Item = u8> {
        let start = if matches!(unit, Unit::Mac0 | Unit::Mac1 | Unit::MacOut) {
            2
        } else {
            0
        };
        let end = if unit == Unit::Control && bit == 11 {
            12
        } else {
            14
        };
        (start..end).filter(move |p| wait & (1 << p) != 0)
    }

    pub fn missing(&self, unit: Unit, bit: u8, wait: u16) -> MissingCredits {
        let mask = 1 << bit;
        MissingCredits {
            producers: Self::wait_bits(unit, bit, wait)
                .filter(|&p| self.credits[usize::from(bit)][usize::from(p)].is_empty())
                .collect(),
            region_mask: (wait & 0xc000 == 0xc000
                && self.regions.get(&mask).is_none_or(VecDeque::is_empty))
            .then_some(mask),
        }
    }

    /// Peek all guards before consuming any credit or the associated region grant.
    pub fn reserve(
        &mut self,
        unit: Unit,
        bit: u8,
        wait: u16,
        step: StepId,
        now: Tick,
    ) -> Result<Vec<Grant>, MissingCredits> {
        let missing = self.missing(unit, bit, wait);
        if !missing.is_empty() {
            return Err(missing);
        }
        let mut used = Vec::new();
        for p in Self::wait_bits(unit, bit, wait) {
            used.push(
                self.credits[usize::from(bit)][usize::from(p)]
                    .pop_front()
                    .expect("checked credit"),
            );
        }
        if wait & 0xc000 == 0xc000 {
            let (idx, grant) = self
                .regions
                .get_mut(&(1 << bit))
                .and_then(VecDeque::pop_front)
                .expect("checked region grant");
            self.declarations[idx].consumed_by = Some(step);
            self.declarations[idx].consumed_at = Some(now);
            used.push(grant);
        }
        Ok(used)
    }

    pub fn publish(&mut self, bit: u8, signal: u16, grant: Grant) {
        for (dest, row) in self.credits.iter_mut().enumerate() {
            if signal & (1 << dest) != 0 {
                row[usize::from(bit)].push_back(grant);
            }
        }
    }

    pub fn declare(&mut self, r: Region, grant: Grant) {
        if r.mask != 0 {
            self.regions
                .entry(r.mask)
                .or_default()
                .push_back((self.declarations.len(), grant));
        }
        self.declarations.push(RegionRecord {
            declaration: grant.step,
            channel: r.channel,
            slot: r.slot,
            mask: r.mask,
            zero: r.zero,
            address: r.address,
            length: r.length,
            tail: r.tail,
            declared_at: grant.tick,
            consumed_by: None,
            consumed_at: None,
        });
    }

    pub fn leftovers(&self) -> Vec<CreditLeftover> {
        self.credits
            .iter()
            .enumerate()
            .flat_map(|(d, row)| {
                row.iter()
                    .enumerate()
                    .filter(|(_, q)| !q.is_empty())
                    .map(move |(p, q)| CreditLeftover {
                        destination: d as u8,
                        producer: p as u8,
                        count: q.len(),
                    })
            })
            .collect()
    }
}
