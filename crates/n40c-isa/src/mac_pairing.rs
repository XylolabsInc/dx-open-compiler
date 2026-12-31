// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

//! MAC feed/weight credit check.
//!
//! A MAC runs one step per row and K tile on three units: the activation feed (dependency bit 0,
//! channel 9), the weights (bit 1, channel 5) and the post-MAC stage (bit 2, channel 3). Every step
//! waits for and signals credits by the FIRST, MID and LAST words of its channel. A start-up leaving
//! a spare weights-ready credit pairs each activation step with the preceding weight tile without
//! raising a fault.
//!
//! The check runs the start-up of a stream up to its first real `MAC_EXEC` and counts what is left.

use std::collections::VecDeque;

use crate::isa::Instruction;

const FEED: usize = 0;
const WEIGHT: usize = 1;
/// Weight loads (`u1`).
const LOAD: usize = 6;
/// `MAC_EXEC` flags of the start-up no-op.
const NOOP_MAC: u32 = 0x20;
/// Low word of a DMA word that only synchronizes.
const SYNC: u32 = 0x0001_0000;
const UNITS: usize = 14;
/// Barrier bits a cluster's global core sets; a local stream cannot count them.
const GLOBAL_BITS: u32 = 0x3000;
const SRAM_REGION_BITS: u32 = 0xc000;

/// What is left on the scoreboard when the first real `MAC_EXEC` of a stream is reached.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartupCredits {
    /// Word index of that `MAC_EXEC`.
    pub word: usize,
    /// `credits[to][from]`: unused signals of dependency bit `from` held by the unit of bit `to`.
    pub credits: [[u32; UNITS]; UNITS],
    /// A MAC step of the start-up still waits for a credit nobody has signalled.
    pub stuck: bool,
    /// Units whose `DMA_SYNC` still waits when the real MAC is issued.
    pub blocked_syncs: u32,
}

impl StartupCredits {
    /// Steps the activation feed runs ahead of the weights in every later MAC. Must be 0.
    pub fn feed_lead(&self) -> u32 {
        self.credits[FEED][WEIGHT]
    }

    /// Weight banks free for the next load (normally one or two after start-up).
    pub fn free_weight_banks(&self) -> u32 {
        self.credits[LOAD][WEIGHT]
    }
}

/// Result of [`startup_credits`]. `Unknown` is not a pass: the start-up could not be counted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Pairing {
    Known(Box<StartupCredits>),
    /// No real MAC, or no start-up no-op MAC before it. There is nothing to count.
    NotApplicable,
    Unknown(&'static str),
}

#[derive(Default)]
struct Model {
    credits: [[u32; UNITS]; UNITS],
    queues: [VecDeque<(u32, u32)>; UNITS],
}

impl Model {
    fn drain(&mut self) {
        let mut progressed = true;
        while progressed {
            progressed = false;
            for unit in 0..UNITS {
                while let Some(&(signal, wait)) = self.queues[unit].front() {
                    let wait = wait & !(GLOBAL_BITS | SRAM_REGION_BITS);
                    let held = &mut self.credits[unit];
                    if (0..UNITS).any(|b| wait >> b & 1 != 0 && held[b] == 0) {
                        break;
                    }
                    (0..UNITS)
                        .filter(|b| wait >> b & 1 != 0)
                        .for_each(|b| held[b] -= 1);
                    for to in (0..UNITS).filter(|b| signal >> b & 1 != 0) {
                        self.credits[to][unit] += 1;
                    }
                    self.queues[unit].pop_front();
                    progressed = true;
                }
            }
        }
    }
}

/// Count the start-up of a decoded stream from `entry` (see [`entries`])
/// to its first real `MAC_EXEC`. Works for single-core and cluster-local streams.
///
/// `held` lists credits that exist at the entry as `(to, from, count)`, for example those of the
/// bootstrap. Barrier bits set by a cluster's global core and SRAM region waits count as met.
///
/// Not counted, and reported as `Unknown`: a loop or conditional branch before the first real MAC,
/// register-sourced dependency words, a no-op MAC of fewer than 2 or more than 256 rows, and one
/// whose FIRST, MID or LAST word was never written. Body MACs are not counted here.
pub fn startup_credits(
    words: &[Instruction],
    entry: usize,
    held: &[(usize, usize, u32)],
) -> Pairing {
    let mut model = Model::default();
    for &(to, from, count) in held {
        model.credits[to][from] += count;
    }
    let mut regs = [0u32; 64];
    regs[1] = 1;
    // Registers written by a word this count does not evaluate.
    let mut unknown = 0u64;
    let mut syncs = [0u32; UNITS];
    // FIRST, MID and LAST per channel; MID stays valid across MACs that do not rewrite it.
    let mut rules = [[None; 3]; 16];
    let mut single = None;
    let mut noops = 0u32;
    let mut pc = entry;
    for _ in 0..words.len() {
        let Some(&word) = words.get(pc) else {
            return Pairing::Unknown("the stream ends before HALT");
        };
        let (hi, lo) = (word.hi, word.lo);
        let mut next = pc + 1;
        match word.major_opcode() {
            0x20 => {
                regs[(hi & 63) as usize] = lo;
                unknown &= !(1 << (hi & 63));
            }
            0x24 => {
                regs[(hi >> 6 & 63) as usize] = lo >> 16;
                regs[(hi & 63) as usize] = lo & 0xffff;
                unknown &= !(1 << (hi >> 6 & 63) | 1 << (hi & 63));
            }
            0x2c => unknown |= 1 << (hi >> 6 & 63) | 1 << (hi & 63),
            0x2e | 0x48 | 0x49 | 0x4c | 0x4d => unknown |= 1 << (hi & 63),
            0x00 | 0x02 if hi != 0 || lo != 0 => {
                return Pairing::Unknown("register-sourced dependency word in the start-up");
            }
            0x04..=0x06 => {
                let rule = Some((lo >> 16, lo & 0xffff));
                match (hi >> 20 & 15) as usize {
                    0 => single = rule,
                    channel => rules[channel][(word.major_opcode() - 4) as usize] = rule,
                }
            }
            0x0c => {
                let unit = [5, 6, 7, 8, 9, 10, 7, 7][(hi >> 21 & 7) as usize];
                model.queues[unit].extend(single.take());
                if lo == SYNC {
                    model.drain();
                    syncs[unit] = model.queues[unit].len() as u32;
                }
            }
            0x10..=0x13 if lo & 0xff == NOOP_MAC => {
                let rows = (hi >> 16 & 31) as usize;
                if unknown >> rows & 1 != 0 {
                    return Pairing::Unknown("no-op MAC with a computed row count");
                }
                let steps = regs[rows];
                if !(2..=256).contains(&steps) {
                    return Pairing::Unknown("no-op MAC with an unsupported row count");
                }
                for (channel, unit) in [(9, FEED), (5, WEIGHT), (3, 2)] {
                    let [Some(first), mid, Some(last)] = rules[channel] else {
                        return Pairing::Unknown("no-op MAC without its FIRST or LAST word");
                    };
                    model.queues[unit].push_back(first);
                    for _ in 2..steps {
                        let Some(mid) = mid else {
                            return Pairing::Unknown("no-op MAC without its MID word");
                        };
                        model.queues[unit].push_back(mid);
                    }
                    model.queues[unit].push_back(last);
                }
                noops += 1;
            }
            0x10..=0x13 => {
                model.drain();
                if noops == 0 {
                    return Pairing::NotApplicable;
                }
                return Pairing::Known(Box::new(StartupCredits {
                    word: pc,
                    stuck: model.queues[..3].iter().any(|q| !q.is_empty()),
                    blocked_syncs: (0..UNITS)
                        .filter(|&u| syncs[u] != 0 && !model.queues[u].is_empty())
                        .fold(0, |bits, u| bits | 1 << u),
                    credits: model.credits,
                }));
            }
            0x14..=0x17 => model.queues[3].extend(single.take()),
            0x18..=0x1b => model.queues[4].extend(single.take()),
            0x68 if hi == 0x6800_0000 => next = (lo / 8) as usize,
            0x7c => return Pairing::NotApplicable,
            0x6a | 0x6b => return Pairing::Unknown("conditional branch before the first real MAC"),
            _ => {}
        }
        model.drain();
        pc = next;
    }
    Pairing::Unknown("loop before the first real MAC")
}

/// A fault of a stream's start-up, or a reason it could not be counted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StartupIssue {
    /// The program would compute wrong values, wait forever, or use a unit it never primed.
    Fault {
        word: usize,
        message: String,
    },
    Uncounted(&'static str),
    /// Exact but slow: no weight bank is free for the next load, so loads wait for the MAC. A
    Slow {
        word: usize,
    },
}

/// Where a call enters a stream: word 0 when warm, word 7 on the first call after a load.
pub fn entries(words: &[Instruction]) -> impl Iterator<Item = (&'static str, usize)> {
    let cold = crate::silicon::has_cold_entry(words).then_some(("cold", 7));
    [("warm", 0)].into_iter().chain(cold)
}

/// Check the start-up of a decoded single-core or cluster-local stream from one of its
/// [`entries`]. A program for USB NPU stick has to start with the published words, whatever the entry.
pub fn check_startup(words: &[Instruction], entry: usize, npu40u: bool) -> Vec<StartupIssue> {
    if npu40u {
        return match crate::startup::npu40u_start(words) {
            Ok(_) => vec![],
            Err(word) => vec![StartupIssue::Fault {
                word,
                message: "this start-up differs from that of the published USB NPU stick programs".into(),
            }],
        };
    }
    let mut issues = Vec::new();
    // The bootstrap leaves the `u1` credit of its own load for the cold entry. A cluster-local
    // stream also waits for the barrier of its global core, which is not counted.
    let held: &[_] = if entry == 0 { &[] } else { &[(LOAD, LOAD, 1)] };
    let local = words.iter().any(|word| word.major_opcode() == 0x70);
    match startup_credits(words, entry, held) {
        Pairing::Known(state) if state.feed_lead() != 0 => issues.push(StartupIssue::Fault {
            word: state.word,
            message: format!(
                "the start-up leaves the MAC feed {} step(s) ahead of the weights",
                state.feed_lead()
            ),
        }),
        Pairing::Known(state) if state.stuck => issues.push(StartupIssue::Fault {
            word: state.word,
            message: "a start-up MAC step waits for a credit nobody signals".into(),
        }),
        Pairing::Known(state) if state.blocked_syncs != 0 && !local => {
            issues.push(StartupIssue::Fault {
                word: state.word,
                message: format!(
                    "a start-up DMA_SYNC waits for a credit nobody signals (units {:#x})",
                    state.blocked_syncs
                ),
            });
        }
        Pairing::Known(state) if state.free_weight_banks() == 0 => {
            issues.push(StartupIssue::Slow { word: state.word });
        }
        Pairing::Known(_) | Pairing::NotApplicable => {}
        Pairing::Unknown(why) => issues.push(StartupIssue::Uncounted(why)),
    }
    if let Some((word, unit)) = unprimed_unit(words, entry) {
        issues.push(StartupIssue::Fault {
            word,
            message: format!("{unit} runs after a start-up that never primed it"),
        });
    }
    issues
}

/// The first `VEC_EXEC` or `SFU_EXEC` of a stream whose start-up runs the no-op MACs but not that
/// unit's own no-op. The full start-up runs one of each after the no-op MACs, before any transfer.
fn unprimed_unit(words: &[Instruction], entry: usize) -> Option<(usize, &'static str)> {
    let mut noop_mac = false;
    let mut primed = [false; 2];
    let mut pc = entry;
    for _ in 0..words.len() {
        let word = words.get(pc)?;
        pc += 1;
        match word.major_opcode() {
            0x10..=0x13 if word.lo & 0xff == NOOP_MAC => noop_mac = true,
            0x14..=0x17 if noop_mac => primed[0] = true,
            0x18..=0x1b if noop_mac => primed[1] = true,
            0x0c if word.lo == SYNC => {}
            0x0c | 0x10..=0x13 if noop_mac => break,
            0x6a | 0x6b | 0x7c => break,
            0x68 if word.hi == 0x6800_0000 => pc = (word.lo / 8) as usize,
            _ => {}
        }
    }
    if !noop_mac {
        return None;
    }
    words
        .iter()
        .enumerate()
        .find_map(|(i, word)| match word.major_opcode() {
            0x14..=0x17 if !primed[0] => Some((i, "VEC")),
            0x18..=0x1b if !primed[1] => Some((i, "SFU")),
            _ => None,
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::startup::{start_all_engines, start_engines};

    fn known(words: &[Instruction]) -> StartupCredits {
        match startup_credits(words, 0, &[]) {
            Pairing::Known(state) => *state,
            other => panic!("{other:?}"),
        }
    }

    fn body() -> Vec<Instruction> {
        vec![Instruction::mac_exec_10(
            [31, 1, 23, 28, 5, 24, 26, 0, 25, 0],
            0,
        )]
    }

    fn stream(startup: Vec<Instruction>) -> Vec<Instruction> {
        startup.into_iter().chain(body()).collect()
    }

    /// Two no-op MACs. With `first_feed_wait` 0 the first feed step does not wait for the weights,
    /// which leaves one spare credit; 2 is the correct wait.
    fn two_noops(first_feed_wait: u16) -> Vec<Instruction> {
        let rules = |f9, f5, l5, f3, l3| {
            vec![
                Instruction::dep_first(9, 0, 3, f9),
                Instruction::dep_mid(9, 0, 3, 3),
                Instruction::dep_last(9, 0, 3, 3),
                Instruction::dep_first(5, 0, 3, f5),
                Instruction::dep_mid(5, 0, 3, 3),
                Instruction::dep_last(5, 0, 0x43, l5),
                Instruction::dep_first(3, 0, 4, f3),
                Instruction::dep_mid(3, 0, 4, 4),
                Instruction::dep_last(3, 0, l3, 4),
            ]
        };
        let noop = Instruction::mac_exec_10([0, 3, 1, 0, 0, 0, 0, 0, 2, 0], 0x20);
        let mut v = vec![
            Instruction::movi_pair(51, 3, 1, 2),
            Instruction::movi(2, 0x0100_0000),
        ];
        v.extend(rules(first_feed_wait, 0, 3, 0, 4));
        v.push(noop);
        v.extend(rules(
            3,
            if first_feed_wait == 0 { 3 } else { 2 },
            3,
            4,
            0x204,
        ));
        v.push(noop);
        v
    }

    #[test]
    fn the_shipped_startup_leaves_no_lead() {
        for in_cluster in [false, true] {
            for words in [start_engines(in_cluster), start_all_engines(in_cluster)] {
                let p = known(&stream(words));
                assert_eq!((p.feed_lead(), p.stuck), (0, false));
                assert_eq!(p.free_weight_banks(), 2);
            }
        }
    }

    #[test]
    fn a_feed_that_does_not_wait_for_the_weights_is_caught() {
        let p = known(&stream(two_noops(0)));
        assert_eq!((p.feed_lead(), p.stuck), (1, false));
        let fixed = known(&stream(two_noops(2)));
        assert_eq!((fixed.feed_lead(), fixed.stuck), (0, false));
    }

    /// The full start-up after the `u1` and `u0` syncs that open a stream.
    fn full_startup() -> Vec<Instruction> {
        let mut words = vec![
            Instruction::dep_first(0, 0, 0x0040, 0),
            Instruction::dma_sync(1),
            Instruction::dep_first(0, 0, 0x0020, 0),
            Instruction::dma_sync(0),
        ];
        words.extend(start_all_engines(false));
        words
    }

    #[test]
    fn a_sync_must_not_wait_for_a_unit_that_never_ran() {
        let vec = |word: &Instruction| matches!(word.major_opcode(), 0x14..=0x17);
        let sfu = |word: &Instruction| matches!(word.major_opcode(), 0x18..=0x1b);
        let full = stream(full_startup());
        assert_eq!(check_startup(&full, 0, false), []);
        // The last u0 sync still waits for both no-ops.
        let mut short = full.clone();
        short.retain(|word| !vec(word) && !sfu(word));
        let issues = check_startup(&short, 0, false);
        assert!(
            matches!(&issues[..], [StartupIssue::Fault { message, .. }] if message.contains("DMA_SYNC")),
            "{issues:?}"
        );
        // A cluster-local stream waits for its global core as well, so its syncs are not judged.
        short.push(Instruction::new(0x7000_0000, 0));
        assert_eq!(check_startup(&short, 0, false), []);
    }

    #[test]
    fn a_unit_needs_its_own_no_op() {
        let vec = Instruction::vec_exec_10([10, 2, 3, 4, 5, 6, 7, 0, 9, 0], 0x18);
        let sfu = Instruction::new(0x1801_080e, 0x009c_2010);
        let load = Instruction::dma_load_1d(4, 5, 6, 7);
        let full = full_startup();
        for (op, unit) in [(vec, "VEC"), (sfu, "SFU")] {
            let mut short = stream(two_noops(2));
            assert_eq!(check_startup(&short, 0, false), []);
            short.extend([load, op]);
            let last = short.len() - 1;
            let message = format!("{unit} runs after a start-up that never primed it");
            let fault = StartupIssue::Fault {
                word: last,
                message,
            };
            assert_eq!(check_startup(&short, 0, false), [fault]);

            let mut primed = full.clone();
            primed.extend([load, op]);
            primed.extend(body());
            assert_eq!(check_startup(&primed, 0, false), []);
        }
    }

    #[test]
    fn a_wait_without_a_signal_is_reported() {
        let mut s = two_noops(2);
        s[5] = Instruction::dep_first(5, 0, 2, 0);
        assert!(known(&stream(s)).stuck);
    }

    #[test]
    fn streams_without_a_noop_mac_are_left_alone() {
        assert_eq!(startup_credits(&body(), 0, &[]), Pairing::NotApplicable);
    }

    #[test]
    fn what_cannot_be_counted_is_unknown() {
        let mut looped = two_noops(2);
        looped.insert(0, Instruction::branch_lt(5, 45, 0));
        let mut self_jump = two_noops(2);
        self_jump.insert(0, Instruction::branch(0, 0));
        let mut one_row = two_noops(2);
        one_row[0] = Instruction::movi_pair(51, 3, 1, 1);
        let mut no_mid = two_noops(2);
        no_mid[0] = Instruction::movi_pair(51, 3, 1, 3);
        no_mid.remove(3);
        for s in [looped, self_jump, one_row, no_mid] {
            assert!(matches!(
                startup_credits(&stream(s), 0, &[]),
                Pairing::Unknown(_)
            ));
        }
    }
}
