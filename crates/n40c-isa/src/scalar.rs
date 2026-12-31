// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Register selectors and arithmetic shared by static analysis and execution.

#[derive(Clone, Copy)]
pub struct ScalarRegisters {
    pub dst: usize,
    pub dst_hi: usize,
    pub src: usize,
    pub src2: usize,
    pub sub: u8,
}

impl ScalarRegisters {
    pub fn decode(op: u8, hi: u32, lo: u32) -> Self {
        let dst = (hi & 63) as usize;
        let dst_hi = ((hi >> 6) & 63) as usize;
        let (src, src2, sub) = match op {
            0x2c | 0x2e => ((lo >> 26) as usize, ((lo >> 20) & 63) as usize, 0),
            0x48 | 0x49 => (dst_hi, 0, ((hi >> 20) & 15) as u8),
            0x4c | 0x4d => (dst_hi, ((hi >> 12) & 63) as usize, ((hi >> 18) & 63) as u8),
            _ => (0, 0, 0),
        };
        Self {
            dst,
            dst_hi,
            src,
            src2,
            sub,
        }
    }
}

pub fn alu_result(op: u8, sub: u8, a: u32, b: u32) -> Option<u32> {
    Some(match (op, sub) {
        (0x48, 0 | 1) | (0x4c, 0) => a.wrapping_add(b),
        (0x48, 2) => a.wrapping_shl(b & 31),
        (0x48, 4) => a.wrapping_shr(b & 31),
        (0x48, 8 | 9) | (0x4c, 0x20) => a.wrapping_mul(b),
        (0x48, 0xa) => a & b,
        (0x49 | 0x4d, 0) => a.wrapping_sub(b),
        _ => return None,
    })
}

pub fn branch_registers(hi: u32) -> [usize; 2] {
    [((hi >> 6) & 63) as usize, (hi & 63) as usize]
}
