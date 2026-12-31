// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Deterministic max-min sharing in fixed-point bytes per NPU cycle.

use std::collections::{BTreeMap, BTreeSet};

use super::calibration::invalid;
use super::{Access, Calibration, CoreId, Owner, Space, Tick, TimingError};

const SCALE: u128 = 1 << 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Direction {
    Read,
    Write,
    Combined,
}

impl Direction {
    fn name(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Write => "write",
            Self::Combined => "combined",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Level {
    Chip,
    Cluster(u8),
    Core(CoreId),
    Port(Space, Owner),
    Broadcast(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Resource {
    ddr: bool,
    level: Level,
    direction: Direction,
}

fn fixed_rate(rate: f64) -> Result<u128, TimingError> {
    let scaled = (rate * SCALE as f64).floor();
    if !(1.0..(u64::MAX as f64)).contains(&scaled) {
        return Err(invalid(format!(
            "rate {rate} cannot be represented in fixed-point B/cycle"
        )));
    }
    Ok(scaled as u128)
}

impl Resource {
    fn cap(self, cal: &Calibration) -> Result<u128, TimingError> {
        let fabric = if self.ddr { "ddr" } else { "sram" };
        let dir = self.direction.name();
        let key = match self.level {
            Level::Cluster(cl) => format!("{fabric}.cluster.{cl}.{dir}"),
            Level::Port(Space::Ddr, Owner::Bank(bank)) => format!("ddr.bank.{bank}.{dir}"),
            Level::Port(Space::Act(n), _) => format!("sram.act.{n}.{dir}"),
            Level::Port(Space::Weight(n), _) => format!("sram.weight.{n}.{dir}"),
            _ => String::new(),
        };
        if cal.contains(&key) {
            return fixed_rate(cal.get(&key)?);
        }
        let level = match self.level {
            Level::Chip => "chip",
            Level::Cluster(_) => "cluster",
            Level::Core(_) => "core",
            Level::Port(Space::Ddr, _) => "bank",
            Level::Port(space, _) => space_name(space),
            Level::Broadcast(_) => "broadcast_param",
        };
        fixed_rate(cal.get(&format!("{fabric}.{level}.{dir}"))?)
    }
}

pub(crate) fn space_name(space: Space) -> &'static str {
    match space {
        Space::Ddr => "ddr",
        Space::Act(_) => "act",
        Space::Weight(_) => "weight",
        Space::Param => "param",
        Space::Lut => "lut",
        Space::Dummy => "dummy",
        Space::LocalImem => "local_imem",
        Space::GlobalImem => "global_imem",
        Space::Scratch => "scratch",
        Space::BroadcastScratch => "broadcast_scratch",
        Space::L2 => "l2",
        Space::Accumulator => "accumulator",
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Service {
    pub bytes: u64,
    cap: Option<u128>,
    resources: BTreeMap<Resource, u32>,
}

impl Service {
    pub fn new(bytes: u64, route_cap: Option<f64>) -> Result<Self, TimingError> {
        Ok(Self {
            bytes,
            cap: route_cap.map(fixed_rate).transpose()?,
            resources: BTreeMap::new(),
        })
    }

    pub fn endpoint(&mut self, initiator: CoreId, space: Space, owner: Owner, access: Access) {
        let ddr = space == Space::Ddr;
        let direction = if access == Access::Write {
            Direction::Write
        } else {
            Direction::Read
        };
        let core = match owner {
            Owner::Core(id) => id,
            _ => initiator,
        };
        for level in [
            Level::Chip,
            Level::Cluster(initiator.cluster),
            Level::Core(core),
            Level::Port(space, owner),
        ] {
            for direction in [direction, Direction::Combined] {
                let resource = Resource {
                    ddr,
                    level,
                    direction,
                };
                *self.resources.entry(resource).or_default() += 1;
            }
        }
    }

    pub fn broadcast(&mut self, initiator: CoreId) {
        for direction in [Direction::Write, Direction::Combined] {
            self.resources.insert(
                Resource {
                    ddr: false,
                    level: Level::Broadcast(initiator.cluster),
                    direction,
                },
                1,
            );
        }
    }

    pub fn same_resources(&self, other: &Self) -> bool {
        self.cap == other.cap && self.resources == other.resources
    }
}

type Ticket = (usize, u32);

struct Flow {
    request: Service,
    remaining: u128,
    rate: u128,
}

#[derive(Default)]
pub(crate) struct Fabric {
    now: Tick,
    pub epoch: u64,
    flows: BTreeMap<Ticket, Flow>,
    caps: BTreeMap<Resource, u128>,
    pub bytes: u128,
}

impl Fabric {
    pub fn arrive(
        &mut self,
        ticket: Ticket,
        request: Service,
        cal: &Calibration,
    ) -> Result<Tick, TimingError> {
        for r in request.resources.keys() {
            if !self.caps.contains_key(r) {
                self.caps.insert(*r, r.cap(cal)?);
            }
        }
        let remaining = u128::from(request.bytes) * SCALE;
        let isolated_rate = request
            .resources
            .iter()
            .map(|(res, weight)| self.caps[res] / u128::from(*weight))
            .chain(request.cap)
            .min()
            .filter(|&rate| rate > 0)
            .ok_or_else(|| invalid("flow has no representable isolated rate"))?;
        let isolated = u64::try_from(remaining.div_ceil(isolated_rate))
            .map_err(|_| TimingError::Overflow("isolated service"))?;
        self.flows.insert(
            ticket,
            Flow {
                request,
                remaining,
                rate: 0,
            },
        );
        Ok(isolated)
    }

    pub fn advance(&mut self, now: Tick) -> Vec<Ticket> {
        let elapsed = u128::from(now - self.now);
        self.now = now;
        let mut finished = Vec::new();
        self.flows.retain(|&ticket, flow| {
            flow.remaining = flow
                .remaining
                .saturating_sub(flow.rate.saturating_mul(elapsed));
            if flow.remaining != 0 {
                return true;
            }
            self.bytes += u128::from(flow.request.bytes);
            finished.push(ticket);
            false
        });
        finished
    }

    pub fn rebalance(&mut self) -> Result<Option<Tick>, TimingError> {
        self.epoch = self
            .epoch
            .checked_add(1)
            .ok_or(TimingError::Overflow("fabric tickets"))?;
        let mut open: BTreeSet<_> = self.flows.keys().copied().collect();
        let mut spare = self.caps.clone();
        for f in self.flows.values_mut() {
            f.rate = 0;
        }
        while !open.is_empty() {
            let mut demand = BTreeMap::<Resource, u128>::new();
            let mut increase = u128::MAX;
            for id in &open {
                let f = &self.flows[id];
                if let Some(cap) = f.request.cap {
                    increase = increase.min(cap - f.rate);
                }
                for (&r, &d) in &f.request.resources {
                    *demand.entry(r).or_default() += u128::from(d);
                }
            }
            for (r, d) in &demand {
                increase = increase.min(spare[r] / d);
            }
            if increase == u128::MAX {
                return Err(invalid("unlimited fabric flow"));
            }
            for id in &open {
                let f = self.flows.get_mut(id).expect("active flow");
                f.rate += increase;
            }
            for (r, d) in &demand {
                *spare.get_mut(r).expect("active resource") -= increase * d;
            }
            open.retain(|id| {
                let f = &self.flows[id];
                f.request.cap != Some(f.rate)
                    && !f.request.resources.keys().any(|r| spare[r] < demand[r])
            });
        }
        self.flows
            .values()
            .map(|f| {
                if f.rate == 0 {
                    return Err(invalid("fabric share rounded to zero"));
                }
                let dt = u64::try_from(f.remaining.div_ceil(f.rate))
                    .map_err(|_| TimingError::Overflow("fabric service"))?;
                self.now
                    .checked_add(dt)
                    .ok_or(TimingError::Overflow("fabric completion"))
            })
            .try_fold(None, |earliest: Option<Tick>, next| {
                let next = next?;
                Ok(Some(earliest.map_or(next, |t| t.min(next))))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CORE: CoreId = CoreId {
        cluster: 0,
        core: 0,
    };

    fn ddr(bytes: u64, cap: Option<f64>, core: CoreId, bank: u8) -> Service {
        let mut request = Service::new(bytes, cap).unwrap();
        request.endpoint(core, Space::Ddr, Owner::Bank(bank), Access::Read);
        request
    }

    #[test]
    fn staggered_flows_rebalance_and_invalidate_stale_finish() {
        let mut cal = Calibration::unit();
        cal.test_rates(10.0);
        let mut bus = Fabric::default();
        bus.arrive((0, 0), ddr(100, None, CORE, 8), &cal).unwrap();
        let first_finish = bus.rebalance().unwrap();
        let ticket = bus.epoch;
        assert_eq!(first_finish, Some(10));
        assert!(bus.advance(4).is_empty());
        bus.arrive((1, 0), ddr(100, None, CORE, 8), &cal).unwrap();
        assert_eq!(bus.rebalance().unwrap(), Some(16));
        assert_ne!(bus.epoch, ticket);
        assert!(bus.advance(10).is_empty());
        assert_eq!(bus.advance(16), [(0, 0)]);
        assert_eq!(bus.bytes, 100);
        assert_eq!(bus.rebalance().unwrap(), Some(20));
        assert_eq!(bus.advance(20), [(1, 0)]);
        assert_eq!(bus.bytes, 200);
        assert_eq!(bus.rebalance().unwrap(), None);
    }

    #[test]
    fn route_core_cluster_chip_and_bank_caps_each_bind() {
        for (cap, second, bank) in [
            ("ddr.core.read", CORE, 9),
            ("ddr.cluster.read", CoreId { core: 1, ..CORE }, 9),
            ("ddr.chip.read", CoreId { cluster: 1, ..CORE }, 9),
            ("ddr.bank.read", CoreId { cluster: 1, ..CORE }, 8),
        ] {
            let mut cal = Calibration::unit();
            cal.test_rates(100.0);
            cal.estimate(cap, 8.0);
            let mut bus = Fabric::default();
            bus.arrive((0, 0), ddr(32, None, CORE, 8), &cal).unwrap();
            bus.arrive((1, 0), ddr(32, None, second, bank), &cal)
                .unwrap();
            assert_eq!(bus.rebalance().unwrap(), Some(8), "{cap}");
            assert_eq!(bus.advance(8).len(), 2);
        }
        let mut cal = Calibration::unit();
        cal.test_rates(100.0);
        let mut bus = Fabric::default();
        bus.arrive((0, 0), ddr(48, Some(6.0), CORE, 8), &cal)
            .unwrap();
        assert_eq!(bus.rebalance().unwrap(), Some(8));
    }

    #[test]
    fn broadcast_fanout_and_combined_bandwidth() {
        let mut cal = Calibration::unit();
        cal.test_rates(100.0);
        cal.estimate("sram.chip.write", 16.0);
        let mut bus = Fabric::default();
        let mut broadcast = ddr(32, None, CORE, 8);
        for core in 0..4 {
            broadcast.endpoint(
                CORE,
                Space::Param,
                Owner::Core(CoreId { core, ..CORE }),
                Access::Write,
            );
        }
        broadcast.broadcast(CORE);
        bus.arrive((0, 0), broadcast, &cal).unwrap();
        assert_eq!(bus.rebalance().unwrap(), Some(8));

        let mut bus = Fabric::default();
        cal.estimate("ddr.chip.combined", 10.0);
        let mut copy = ddr(30, None, CORE, 8);
        copy.endpoint(CORE, Space::Ddr, Owner::Bank(9), Access::Write);
        bus.arrive((0, 0), copy, &cal).unwrap();
        assert_eq!(bus.rebalance().unwrap(), Some(6));
    }

    #[test]
    fn disjoint_sram_ports_only_share_the_parent_and_host_ddr_competes() {
        let mut cal = Calibration::unit();
        cal.test_rates(100.0);
        cal.estimate("sram.act.read", 8.0);
        let mut bus = Fabric::default();
        for slot in 0..2 {
            let mut flow = Service::new(16, None).unwrap();
            flow.endpoint(CORE, Space::Act(slot), Owner::Core(CORE), Access::Read);
            bus.arrive((usize::from(slot), 0), flow, &cal).unwrap();
        }
        assert_eq!(bus.rebalance().unwrap(), Some(2));

        // A host request uses the chip and bank caps on the same clock. The host-side
        // link and submission that feed these requests belong to the step 4 host DAG.
        let mut bus = Fabric::default();
        cal.estimate("ddr.bank.read", 12.0);
        let mut host = Service::new(24, None).unwrap();
        for level in [Level::Chip, Level::Port(Space::Ddr, Owner::Bank(8))] {
            for direction in [Direction::Read, Direction::Combined] {
                host.resources.insert(
                    Resource {
                        ddr: true,
                        level,
                        direction,
                    },
                    1,
                );
            }
        }
        bus.arrive((0, 0), host, &cal).unwrap();
        bus.arrive((1, 0), ddr(24, None, CORE, 8), &cal).unwrap();
        assert_eq!(bus.rebalance().unwrap(), Some(4));
        assert_eq!(bus.advance(4), [(0, 0), (1, 0)]);
        assert_eq!(bus.bytes, 48);
    }
}
