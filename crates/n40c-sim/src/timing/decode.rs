// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use n40c_isa::Instruction;
pub(crate) use n40c_isa::scalar::{ScalarRegisters, branch_registers};

use crate::SimError;
use crate::dma::{DmaDecoded, DmaRegisters, decode_dma_op};

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct Register {
    pub index: u8,
    pub value: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Dependency {
    pub channel: u8,
    pub flags: u32,
    pub signal: u16,
    pub wait: u16,
    pub reset: bool,
    pub dynamic: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub channel: u8,
    pub slot: u32,
    pub mask: u32,
    pub zero: u32,
    pub address: u32,
    pub length: u32,
    pub tail: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Control {
    pub sub: u32,
    pub signal: u16,
    pub wait: u16,
}

impl Control {
    pub(crate) fn decode(hi: u32, lo: u32) -> Self {
        Self {
            sub: hi & 0x00ff_ffff,
            signal: (lo >> 16) as u16,
            wait: lo as u16,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Scalar { opcode: u8, sub: u8 },
    Dependency(Dependency),
    Region(Region),
    Dma(DmaDecoded),
    Mac(u8),
    Vec(u8),
    Sfu(u8),
    Branch { target: u32, taken: bool },
    Stall,
    Fence,
    Control(Control),
    Halt,
}

pub(crate) fn decode_10_regs(hi: u32, lo: u32) -> ([usize; 10], u8) {
    let word = u64::from(hi) << 32 | u64::from(lo);
    (
        std::array::from_fn(|i| ((word >> (53 - 5 * i)) & 31) as usize),
        lo as u8,
    )
}

pub(crate) fn branch_taken(op: u8, hi: u32, regs: &[u32; 64]) -> bool {
    let [a, b] = branch_registers(hi);
    match op {
        0x6a => regs[a] == regs[b],
        0x6b => regs[a] < regs[b],
        _ => true,
    }
}

fn repeated_selector(word: u64, shift: u32) -> Option<usize> {
    let [a, b, c] = [shift + 12, shift + 6, shift].map(|s| ((word >> s) & 63) as usize);
    (a == b && b == c).then_some(c)
}

pub(crate) fn decode(
    core: &str,
    pc: u32,
    hi: u32,
    lo: u32,
    regs: &[u32; 64],
    controller: bool,
) -> Result<(Op, Vec<Register>, Vec<usize>), SimError> {
    if hi == 0 && lo == 0 {
        return Err(SimError::ZeroPadExecuted {
            core: core.into(),
            pc,
        });
    }
    let opcode = (hi >> 24) as u8;
    let channel = ((hi >> 20) & 15) as u8;
    let flags = hi & 0xfffff;
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    let op = match opcode {
        0x00 | 0x02 => {
            let word = u64::from(hi) << 32 | u64::from(lo);
            let (Some(s), Some(w)) = (repeated_selector(word, 18), repeated_selector(word, 0))
            else {
                return Err(SimError::UnsupportedSubOp {
                    core: core.into(),
                    pc,
                    unit: "DYN_DEP",
                    detail: "repeated six-bit register selectors disagree".into(),
                    raw_hi: hi,
                    raw_lo: lo,
                });
            };
            reads.extend([s, w]);
            Op::Dependency(Dependency {
                channel,
                flags,
                signal: regs[s] as u16,
                wait: regs[w] as u16,
                reset: false,
                dynamic: true,
            })
        }
        0x04..=0x06 => Op::Dependency(Dependency {
            channel,
            flags,
            signal: (lo >> 16) as u16,
            wait: lo as u16,
            reset: opcode == 4,
            dynamic: false,
        }),
        0x08 => {
            let rr = [
                ((hi >> 14) & 63) as usize,
                ((hi >> 8) & 63) as usize,
                ((hi >> 2) & 63) as usize,
                Instruction::new(hi, lo).sram_region_address_register(),
                ((lo >> 22) & 63) as usize,
            ];
            reads.extend(rr);
            let [slot, mask, zero, address, length] = rr.map(|r| regs[r]);
            Op::Region(Region {
                channel,
                slot,
                mask,
                zero,
                address,
                length,
                tail: lo & 0x3fffff,
            })
        }
        0x0c => {
            let dma = decode_dma_op(core, pc, hi, lo, regs, controller)?;
            match dma {
                DmaDecoded::Transfer2d { .. } => {
                    reads.extend(DmaRegisters::decode(hi, lo).indices())
                }
                DmaDecoded::LocalDoorbell { dst_reg, .. } => reads.push(usize::from(dst_reg)),
                DmaDecoded::LocalCoreKickMmio { .. } => {
                    let r = DmaRegisters::decode(hi, lo);
                    reads.extend([usize::from(r.dst), usize::from(r.len)]);
                }
                _ => {}
            }
            Op::Dma(dma)
        }
        0x10..=0x1b if !controller => {
            let (indices, flags) = decode_10_regs(hi, lo);
            reads.extend(indices);
            match opcode {
                0x10..=0x13 => {
                    reads.extend([50, 58, 59, 60, 61, 63]);
                    Op::Mac(flags)
                }
                0x14..=0x17 => Op::Vec(flags),
                _ => Op::Sfu(flags),
            }
        }
        0x20 | 0x24 | 0x2c | 0x2e | 0x48 | 0x49 | 0x4c | 0x4d => {
            let r = ScalarRegisters::decode(opcode, hi, lo);
            writes.push(r.dst);
            if matches!(opcode, 0x24 | 0x2c) {
                writes.push(r.dst_hi);
            }
            if !matches!(opcode, 0x20 | 0x24) {
                reads.push(r.src);
            }
            if matches!(opcode, 0x2c | 0x4c | 0x4d) {
                reads.push(r.src2);
            }
            Op::Scalar { opcode, sub: r.sub }
        }
        0x68 if hi == 0x6800_0040 && lo == 0 => Op::Stall,
        0x68 | 0x6a | 0x6b => {
            if opcode != 0x68 {
                reads.extend(branch_registers(hi));
            }
            Op::Branch {
                target: lo,
                taken: branch_taken(opcode, hi, regs),
            }
        }
        0x6c => Op::Fence,
        0x70 => Op::Control(Control::decode(hi, lo)),
        0x77 => Op::Scalar { opcode, sub: 0 },
        0x7c => Op::Halt,
        _ => {
            return Err(SimError::UnknownOpcode {
                core: core.into(),
                pc,
                opcode,
                raw_words: [lo, hi],
            });
        }
    };
    reads.sort_unstable();
    reads.dedup();
    writes.sort_unstable();
    writes.dedup();
    Ok((
        op,
        reads
            .into_iter()
            .map(|i| Register {
                index: i as u8,
                value: regs[i],
            })
            .collect(),
        writes,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use n40c_isa::Instruction;

    #[test]
    fn dynamic_dep_uses_all_three_six_bit_copies() {
        let mut regs = [0; 64];
        regs[46] = 0xaabb_2010;
        regs[47] = 0x55ff_c020;
        for last in [false, true] {
            let ins = Instruction::dyn_dep(last, 9, 46, 47);
            let (Op::Dependency(dep), reads, _) =
                decode("local", 8, ins.hi, ins.lo, &regs, false).unwrap()
            else {
                panic!()
            };
            assert_eq!(
                (dep.channel, dep.signal, dep.wait, dep.reset),
                (9, 0x2010, 0xc020, false)
            );
            assert_eq!(reads.iter().map(|r| r.index).collect::<Vec<_>>(), [46, 47]);
            for bit in [0, 6, 12, 18, 24, 30, 35] {
                let word = (u64::from(ins.hi) << 32 | u64::from(ins.lo)) ^ (1 << bit);
                assert!(matches!(
                    decode("local", 8, (word >> 32) as u32, word as u32, &regs, false),
                    Err(SimError::UnsupportedSubOp {
                        unit: "DYN_DEP",
                        ..
                    })
                ));
            }
        }
        assert!(matches!(
            decode("local", 8, 0, 0, &regs, false),
            Err(SimError::ZeroPadExecuted { .. })
        ));
    }
}
