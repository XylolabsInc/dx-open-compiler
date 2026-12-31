// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Follows the scalar registers of a program and checks where its DDR transfers go.
//!
//! These programs take no decision from tensor data, so running only their scalar part, with every
//! loop pass, gives the exact address of each transfer. Whatever keeps an address from being known
//! is refused, and a program that loads more code is only followed up to there. The result doesn't depend on where in the
//! bank the program lies.

use crate::{
    Instruction, SRAM_DONE_DOORBELL, SRAM_IMEM_BASE,
    scalar::{ScalarRegisters, alu_result, branch_registers},
};
use std::{collections::BTreeMap, ops::Range};

use crate::npu40u::{NPU40U_IMEM_BYTES, Stop};

/// Program memory goes up to the doorbell, which takes the rest of the last page.
const CODE_PAGES_END: u32 = SRAM_DONE_DOORBELL.next_multiple_of(4096);

/// Same budget as one core of the simulator.
const MAX_STEPS: u64 = 50_000_000;

macro_rules! refused {
    ($($message:tt)*) => {
        Stop::Refused(format!($($message)*))
    };
}

/// Patch lists of one program: word index to compile-time base address.
#[derive(Default)]
pub(crate) struct Sites {
    pub movi: BTreeMap<usize, u64>,
    pub source: BTreeMap<usize, u64>,
    pub destination: BTreeMap<usize, u64>,
}

/// A register value. `base` names the patch it was built from, and `bits` does not wrap then.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Value {
    bits: i64,
    base: Option<u64>,
}

fn plain(bits: u32) -> Option<Value> {
    Some(Value {
        bits: i64::from(bits),
        base: None,
    })
}

fn add(a: Value, b: Value, sign: i64) -> Option<Value> {
    let base = match (a.base, b.base) {
        (base, None) => base,
        (None, base) if sign > 0 => base,
        _ => return None,
    };
    let bits = a.bits + sign * b.bits;
    Some(Value {
        bits: if base.is_some() {
            bits
        } else {
            i64::from(bits as u32)
        },
        base,
    })
}

/// Check every transfer that starting at word `entry` leads to. `extent` gives the DDR offsets a
/// patch base may reach, for the placement that `words` was written for. A loader is followed until
/// it has copied the body, given as patch base and DDR offsets, over itself. A body that loads its
/// next part is not followed any further.
pub(crate) fn check_transfers(
    words: &[Instruction],
    entry: usize,
    loader: bool,
    (base, body): &(u64, Range<u64>),
    sites: &Sites,
    extent: impl Fn(u64) -> Option<Range<u64>>,
) -> Result<(), Stop> {
    let mut regs: [Option<Value>; 64] = [None; 64];
    let mut pc = entry;
    for _ in 0..MAX_STEPS {
        (regs[0], regs[1]) = (plain(0), plain(1));
        if pc >= NPU40U_IMEM_BYTES as usize / 8 {
            return Err(refused!("word {pc} doesn't fit into program memory"));
        }
        let Some(word) = words.get(pc) else {
            return Err(refused!("control flow leaves the program at word {pc}"));
        };
        let (hi, lo, op) = (word.hi, word.lo, word.major_opcode());
        let ScalarRegisters {
            dst,
            dst_hi,
            src,
            src2,
            sub,
        } = ScalarRegisters::decode(op, hi, lo);
        let mut next = pc + 1;
        match op {
            0x20 => {
                regs[dst] = Some(Value {
                    bits: i64::from(lo),
                    base: sites.movi.get(&pc).copied(),
                });
            }
            0x24 => {
                regs[dst_hi] = plain(lo >> 16);
                regs[dst] = plain(lo & 0xffff);
            }
            0x2c => (regs[dst], regs[dst_hi]) = (regs[src], regs[src2]),
            0x2e => regs[dst] = regs[src],
            0x48 | 0x49 | 0x4c | 0x4d => {
                let rhs = if op < 0x4c { plain(lo) } else { regs[src2] };
                regs[dst] = regs[src].zip(rhs).and_then(|(a, b)| match (op, sub) {
                    // An immediate may step a pointer back as a negative number.
                    (0x48, 0 | 1) if a.base.is_some() => Some(Value {
                        bits: a.bits + i64::from(lo as i32),
                        ..a
                    }),
                    (0x48, 0 | 1) | (0x4c, 0) => add(a, b, 1),
                    (0x49 | 0x4d, 0) => add(a, b, -1),
                    _ if a.base.or(b.base).is_some() => None,
                    _ => alu_result(op, sub, a.bits as u32, b.bits as u32).and_then(plain),
                });
            }
            0x77 => regs[dst] = None,
            0x0c => {
                transfer(pc, *word, &regs, sites, loader, *base, &extent)?;
                if loader {
                    let from = regs[(hi >> 15) as usize & 63];
                    // A value that moves with the body can't be a size.
                    let reg = |shift: u32| {
                        let value = regs[shift as usize & 63].filter(|v| v.base.is_none());
                        value.map(|v| v.bits)
                    };
                    let (len, lines) = (reg(hi >> 3), reg((hi & 7) << 3 | lo >> 29));
                    let gapless = lines == Some(1) || (reg(hi >> 9), reg(lo >> 17)) == (len, len);
                    // All of the body that fits, and at least the size of the loader. Else some of
                    // the loader stays.
                    let need = (body.end - body.start).clamp(128, u64::from(NPU40U_IMEM_BYTES));
                    let size = need as i64..=i64::from(CODE_PAGES_END - SRAM_IMEM_BASE);
                    let whole = sites.source.get(&pc) == Some(base)
                        && from.is_some_and(|v| v.bits == body.start as i64)
                        && hi >> 21 & 7 == 1
                        && lo & 15 == 0
                        && regs[(lo >> 23) as usize & 63] == plain(SRAM_IMEM_BASE)
                        && gapless
                        && len.zip(lines).is_some_and(|(a, b)| size.contains(&(a * b)));
                    // The next words come from the body, whose cold entry is word 8.
                    let fenced = pc == 6 && words.get(7) == Some(&Instruction::fence());
                    return if whole && fenced {
                        Ok(())
                    } else {
                        Err(refused!(
                            "word {pc} does not copy the body as a loader has to"
                        ))
                    };
                }
            }
            0x00 if hi == 0 && lo == 0 => {
                return Err(refused!("execution reaches padding at word {pc}"));
            }
            // Dependencies, SRAM regions, engines and fence: no scalar result.
            0x00 | 0x02 | 0x04..=0x06 | 0x08 | 0x10..=0x1b | 0x6c => {}
            0x70 => {
                return Err(refused!(
                    "word {pc} waits for a cluster, and USB NPU stick has none"
                ));
            }
            0x68 if hi == 0x6800_0040 && lo == 0 => {}
            0x68 if hi == 0x6800_0000 && lo.is_multiple_of(8) => {
                next = lo as usize / 8;
            }
            0x6a | 0x6b if lo.is_multiple_of(8) => {
                let [a, b] = branch_registers(hi).map(|r| regs[r]);
                let taken = match a.zip(b) {
                    // The core compares 32 unsigned bits. A pointer outside its buffer could wrap
                    // at another placement and turn the branch around.
                    Some((a, b))
                        if a.base == b.base
                            && a.base.is_none_or(|base| {
                                extent(base).is_some_and(|range| {
                                    [a, b].iter().all(|v| {
                                        u64::try_from(v.bits).is_ok_and(|v| range.contains(&v))
                                    })
                                })
                            }) =>
                    {
                        if op == 0x6a {
                            a.bits == b.bits
                        } else {
                            a.bits < b.bits
                        }
                    }
                    _ => return Err(refused!("branch at word {pc} depends on an unknown value")),
                };
                if taken {
                    next = lo as usize / 8;
                }
            }
            0x68 | 0x6a | 0x6b => return Err(refused!("word {pc} is a malformed branch")),
            0x7c if !loader => return Ok(()),
            0x7c => return Err(refused!("the loader ends without copying the body")),
            _ => {
                return Err(Stop::Unknown(format!(
                    "word {pc} has an unmodeled operation {op:#04x}, and nothing after it is checked"
                )));
            }
        }
        pc = next;
    }
    Err(refused!("the program does not end within the step limit"))
}

fn transfer(
    pc: usize,
    Instruction { hi, lo }: Instruction,
    regs: &[Option<Value>; 64],
    sites: &Sites,
    loader: bool,
    body: u64,
    extent: &impl Fn(u64) -> Option<Range<u64>>,
) -> Result<(), Stop> {
    if matches!(hi >> 21 & 7, 2 | 6 | 7) {
        return Err(refused!(
            "word {pc} names a DMA unit that USB NPU stick doesn't have"
        ));
    }
    let sync = hi & 0x001f_ffff == 0 && matches!(lo, 0x0001_0000 | 0x0001_0001);
    let doorbell = hi == 0x0c20_0000 && lo & 0x0001_0fff == 0x0001_0800;
    let patches = [sites.source.get(&pc), sites.destination.get(&pc)];
    if sync || doorbell {
        return match patches {
            [None, None] => Ok(()),
            _ => Err(refused!("unmodeled control DMA relocation at word {pc}")),
        };
    }
    if lo & 0x0001_0000 != 0 {
        return Err(refused!("unmodeled control DMA at word {pc}"));
    }
    let known = |what: &str, reg: u32| match regs[reg as usize & 63] {
        Some(Value { bits, base: None }) => Ok(bits as u64),
        _ => Err(format!("{what} of the transfer at word {pc} is unknown")),
    };
    let len = known("length", hi >> 3)?;
    let lines = known("line count", (hi & 7) << 3 | lo >> 29)?;
    if len == 0 || lines == 0 {
        return Err(refused!("transfer at word {pc} is empty"));
    }
    // All factors are below 2^32.
    let end_of = |start: i64, stride: u32| -> Result<i128, String> {
        let stride = if lines > 1 {
            known("stride", stride)?
        } else {
            0
        };
        Ok(i128::from(start) + i128::from(lines - 1) * i128::from(stride) + i128::from(len))
    };
    let (mut code, mut from) = (false, None);
    let sides = [
        ("source", lo >> 8 & 15, hi >> 15, hi >> 9, patches[0]),
        ("destination", lo & 15, lo >> 23, lo >> 17, patches[1]),
    ];
    for (side, bank, reg, stride, patch) in sides {
        let address = regs[reg as usize & 63];
        if bank < 8 {
            if patch.is_some() || address.is_some_and(|a| a.base.is_some()) {
                return Err(refused!("on-chip {side} at word {pc} holds a DDR address"));
            }
            if side == "destination" && bank == 0 && !loader {
                let start = known("destination", reg)?;
                let end = end_of(start as i64, stride)?;
                if end > 1 << 32 {
                    return Err(refused!("the transfer at word {pc} wraps around"));
                }
                code = start < u64::from(CODE_PAGES_END) && end > i128::from(SRAM_IMEM_BASE);
                if code
                    && (start < u64::from(SRAM_IMEM_BASE) || end > i128::from(SRAM_DONE_DOORBELL))
                {
                    return Err(refused!(
                        "the code load at word {pc} leaves the program memory"
                    ));
                }
            }
            continue;
        }
        let base = patch
            .filter(|_| bank == 8)
            .ok_or_else(|| format!("DDR {side} at word {pc} has no bank patch"))?;
        let start = address
            .filter(|a| a.base == Some(*base))
            .ok_or_else(|| format!("DDR {side} at word {pc} has no matching address patch"))?
            .bits;
        let end = end_of(start, stride)?;
        let allowed =
            extent(*base).ok_or_else(|| format!("patch base {base:#x} belongs to no buffer"))?;
        if i128::from(start) < i128::from(allowed.start) || end > i128::from(allowed.end) {
            return Err(refused!(
                "DDR {side} at word {pc} covers [{start:#x}, {end:#x}), outside [{:#x}, {:#x})",
                allowed.start,
                allowed.end
            ));
        }
        from = Some(*base);
    }
    if code {
        if from != Some(body) {
            return Err(refused!(
                "the code load at word {pc} does not read the body"
            ));
        }
        return Err(Stop::Unknown(format!(
            "word {pc} loads the next part of the code, and nothing after it is checked"
        )));
    }
    Ok(())
}
