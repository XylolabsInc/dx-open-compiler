// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! One 64-lane FF48 SFU operation: lane-wise linear/product scaling, optional 128-segment
//! piecewise-linear evaluation, and split-plane VEC 0x30 selection.

use n40c_isa::SRAM_LUT_BASE;
use n40c_quant::{NPU40_A16_MAX, NPU40_A16_MIN, encode_a16_s8s8_lane};

use crate::{SimError, sram::LOCAL_LUT_END, timing::trace::ComputeMemory};

type Line = [u8; 64];

fn signed(x: u8) -> i64 {
    i64::from(x as i8)
}

fn round_shift(x: i64, shift: u8) -> i64 {
    // Even two full-scale split products have magnitude below 2^49.
    match shift {
        0 => x,
        1..=49 => (x + (1 << (shift - 1))) >> shift,
        _ => 0,
    }
}

fn clamp16(x: i64) -> i32 {
    x.clamp(NPU40_A16_MIN.into(), NPU40_A16_MAX.into()) as i32
}

// The 128 segments are in unsigned address order. A packed entry can
// straddle two lines. The two fields sign extend independently.
fn pwl(table: &[u8], x: i32) -> i64 {
    let i = (x as u16 >> 9) as usize * 3;
    let w = i32::from_le_bytes([table[i], table[i + 1], table[i + 2], 0]);
    let intercept = (w << 8) >> 18;
    let slope = (w << 22) >> 22;
    4 * i64::from(intercept) + round_shift(i64::from(slope * (x & 511)), 5)
}

struct Operand {
    planes: [Line; 2],
}

impl Operand {
    fn read(
        sram: &mut ComputeMemory<'_>,
        core: &str,
        addr: u32,
        distance: u32,
        n: usize,
    ) -> Result<Self, SimError> {
        let mut planes = [[0; 64]; 2];
        sram.read(core, addr, &mut planes[0])?;
        if n == 2 {
            sram.read(core, addr.wrapping_add(distance), &mut planes[1])?;
        }
        Ok(Self { planes })
    }

    fn scaled(&self, lane: usize, offsets: &[Line], gain: i64, product: bool) -> i64 {
        let mut value = 0;
        for (plane, offset) in self.planes.iter().zip(offsets) {
            let part = (signed(plane[lane]) + signed(offset[lane])) * gain;
            // On multiply, saturation occurs before radix-256 recombination.
            value = 256 * value
                + if product {
                    part.clamp(-65536, 65535)
                } else {
                    part
                };
        }
        value
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Outcome {
    Unsupported,
    Written,
}

pub(super) fn execute(
    sram: &mut ComputeMemory<'_>,
    core: &str,
    flags: u8,
    [line, w, h, x_addr, dst, sx, sd, y_addr, sy, aux]: [u32; 10],
    r63: u32,
) -> Result<Outcome, SimError> {
    let unary = flags == 0xf3;
    let product = flags & 8 != 0;
    if (w, h, sx, sd, aux) != (1, 1, 1, 1, 0)
        || (unary && (sy != 0 || y_addr != 0 || r63 as u16 == 0 || r63 >> 16 == 0))
        || (!unary && sy != 1)
    {
        return Ok(Outcome::Unsupported);
    }
    let nx = 1 + usize::from(flags & 0x40 != 0);
    let ny = 1 + usize::from(flags & 0x20 != 0);
    let no = 1 + usize::from(flags & 0x80 != 0);
    let bias = 1 + nx + ny;
    let gain = bias + no;
    let lines = gain + 4 + if unary { 6 } else { 0 };
    if line > (LOCAL_LUT_END - SRAM_LUT_BASE) / 64 - lines as u32 {
        return Ok(Outcome::Unsupported);
    }
    let mut rec = [[0; 64]; 17];
    sram.read(
        core,
        SRAM_LUT_BASE + line * 64,
        rec[..lines].as_flattened_mut(),
    )?;
    let header = &rec[0];
    if header[48] & 0x80 != 0 {
        return Ok(Outcome::Unsupported);
    }
    let multiplier =
        |i: usize, lane: usize| i64::from(i16::from_le_bytes([rec[i][lane], rec[i + 1][lane]]));
    let in_distance = (r63 & 0xffff) * 64;
    // An E8 header can be relocated inside the current LUT load.
    // Skip the intermediate operand reads when every lane masks the product to zero.
    let masked =
        product && (0..64).all(|j| multiplier(gain, j) == 0 || multiplier(gain + 2, j) == 0);
    let lane_shift = |j: usize| {
        let nibble = (header[j / 2] >> (4 * (j % 2))) & 15;
        (header[48] + nibble).saturating_sub(8 * no as u8)
    };
    let x = if masked {
        None
    } else {
        Some(Operand::read(sram, core, x_addr, in_distance, nx)?)
    };
    // Snapshot both inputs before writing, since Y can alias the output and span two planes
    // even when the destination writes only one.
    let y = if masked || unary {
        None
    } else {
        Some(Operand::read(sram, core, y_addr, in_distance, ny)?)
    };
    let mut hi = [0; 64];
    let mut lo = [0; 64];
    for j in 0..64 {
        let a = x.as_ref().map_or(0, |v| {
            v.scaled(j, &rec[1..1 + nx], multiplier(gain, j), product)
        });
        let b = y.as_ref().map_or(0, |v| {
            v.scaled(j, &rec[1 + nx..bias], multiplier(gain + 2, j), product)
        });
        let shift = lane_shift(j);
        // A one-plane bias is a signed byte. A split bias reads its first line as the unsigned
        // low byte and its second as the signed high byte.
        let offset = if no == 2 {
            i64::from(rec[bias][j]) + 256 * signed(rec[bias + 1][j])
        } else {
            signed(rec[bias][j])
        };
        let mut q = round_shift(if product { a * b } else { a + b }, shift) + offset;
        if no == 2 {
            if unary {
                q = pwl(rec[11..].as_flattened(), clamp16(q));
            }
            let (h, l) = encode_a16_s8s8_lane(clamp16(q));
            hi[j] = h as u8;
            lo[j] = l as u8;
        } else {
            lo[j] = q.clamp(-128, 127) as u8;
        }
    }
    let mut low_addr = dst;
    if no == 2 {
        sram.write(core, dst, &hi)?;
        low_addr = dst.wrapping_add((r63 >> 16) * 64);
    }
    sram.write(core, low_addr, &lo)?;
    Ok(Outcome::Written)
}

const VEC30_BASE: [Line; 4] = [[0; 64], [128; 64], [16; 64], [16; 64]];

// Four-line split-plane VEC 0x30 LUT evaluation; handles resident tags on lines 5 or 7.
fn vec30_split(lines: &[Line; 8], aux: u32) -> Option<Line> {
    let mut edits = (0..4).filter(|&i| lines[i] != VEC30_BASE[i]);
    let plane = edits.next();
    if edits.next().is_some() {
        return None;
    }
    let shift_only = |line: Line| {
        let mut header = [0; 64];
        header[48] = line[48];
        line == header
    };
    if plane == Some(0) && (!shift_only(lines[0]) || !matches!(lines[0][48], 16 | 31)) {
        return None;
    }

    // Ignore shift-only headers on line 7.
    let mut tail = lines[7];
    if shift_only(tail) && matches!(tail[48], 9 | 22 | 24 | 31) {
        tail = [0; 64];
    }
    if tail == [0; 64] {
        tail = lines[5];
    } else if lines[5] != [0; 64] {
        return None;
    }
    if aux != 0x0a00_0001 && (plane.is_some() || tail != [0; 64]) {
        return None;
    }
    if tail != [0; 64] && plane.is_some() && lines[1] != [255; 64] {
        return None;
    }

    let mut out = [0; 64];
    for (j, value) in out.iter_mut().enumerate() {
        let v = tail[j] as i8;
        if !(-2..=2).contains(&v) {
            return None;
        }
        // Thresholds ignore bit 7; line 2 does not affect rail selection.
        if lines[1][j] & 0x7f >= 125 || lines[3][j] & 0x7f >= 124 || v < 0 {
            *value = 127;
        }
    }
    Some(out)
}

pub(super) fn vec30(
    sram: &mut ComputeMemory<'_>,
    core: &str,
    [mode, _, _, src, dst, _, _, _, _, aux]: [u32; 10],
    r63: u32,
) -> Result<bool, SimError> {
    match (mode, aux, r63) {
        (0x3000, 0x0a00_0001 | 0x0a60_0001, 0x0001_0001) => {
            let mut lines = [[0; 64]; 8];
            sram.read(core, SRAM_LUT_BASE, lines.as_flattened_mut())?;
            // Consume both input planes for tracing and unresolved-read checks.
            Operand::read(sram, core, src, 64, 2)?;
            let Some(rail) = vec30_split(&lines, aux) else {
                return Ok(false);
            };
            sram.write(core, dst, &rail)?;
            sram.write(core, dst + 64, &rail)?;
        }
        (0x300b, 0x0a60_0001, 0) => {
            // Base split-plane case with zeroed interior lines and rail tag on line 15.
            let mut lines = [[0; 64]; 16];
            sram.read(core, SRAM_LUT_BASE + 11 * 64, lines.as_flattened_mut())?;
            let mut x = [0; 64];
            sram.read(core, src, &mut x)?;
            if lines[..4] == VEC30_BASE
                && lines[4..15].as_flattened().iter().all(|&v| v == 0)
                && lines[15] == [128; 64]
                && x.iter().all(|&v| matches!(v, 0 | 127))
            {
                sram.write(core, dst, &[0; 64])?;
            } else {
                sram.mark_vec_result(core, dst)?;
            }
        }
        _ => return Ok(false),
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sram::LocalSram;
    use n40c_isa::{SRAM_ACT_0A as ACT0, SRAM_ACT_1A as Y, SRAM_ACT_2A as X};
    const BINARY: [u32; 10] = [0, 1, 1, X, Y, 1, 1, Y, 1, 0];
    const E0: [u32; 10] = [0, 1, 1, ACT0, Y, 1, 1, Y, 1, 0];
    const E8: [u32; 10] = [0, 1, 1, X, ACT0, 1, 1, ACT0, 1, 0];

    fn execute(
        sram: &mut LocalSram,
        core: &str,
        flags: u8,
        regs: [u32; 10],
        r63: u32,
    ) -> Result<bool, SimError> {
        super::execute(&mut ComputeMemory { sram, trace: None }, core, flags, regs, r63)
            .map(|outcome| outcome == Outcome::Written)
    }

    fn vec30(
        sram: &mut LocalSram,
        core: &str,
        mode: u32,
        aux: u32,
        r63: u32,
        dst: u32,
    ) -> Result<bool, SimError> {
        super::vec30(
            &mut ComputeMemory { sram, trace: None },
            core,
            [mode, 1, 1, Y, dst, 1, 1, 0, 0, aux],
            r63,
        )
    }

    fn get(s: &LocalSram, addr: u32) -> Line {
        let mut buf = [0; 64];
        s.read("test", addr, &mut buf).unwrap();
        buf
    }

    #[test]
    fn feedback_and_half_ties_use_the_original_y() {
        let mut s = LocalSram::default();
        let mut t = [[0; 64]; 8];
        t[0][48] = 9;
        t[0][0] = 0x10;
        t[4].fill(1);
        t[6].fill(1);
        s.write("test", SRAM_LUT_BASE, t.as_flattened()).unwrap();
        s.write("test", X, &[(-3i8) as u8; 64]).unwrap();
        s.write("test", Y, &[1; 64]).unwrap();
        for (a, b) in [(-1, -1), (2, 1), (-3, -1)] {
            assert!(execute(&mut s, "test", 8, BINARY, 0).unwrap());
            let y = get(&s, Y);
            assert_eq!((y[0] as i8, y[1] as i8), (a, b));
        }
    }

    #[test]
    fn signed_partial_saturation_precedes_recombination() {
        let v = Operand {
            planes: [[127; 64], [128; 64]],
        };
        let offsets = [[0; 64]; 2];
        assert_eq!(v.scaled(0, &offsets, 1024, true), 65535 * 256 - 65536);
        assert_eq!(v.scaled(0, &offsets, -1024, true), -65536 * 256 + 65535);
        assert_eq!(v.scaled(0, &offsets, 1024, false), (127 * 256 - 128) * 1024);
        assert_eq!(round_shift(-5, 1), -2);
        assert_eq!(round_shift(1, 99), 0);
    }

    #[test]
    fn split_multiply_reads_resident_gain_and_preserves_second_plane() {
        let mut s = LocalSram::default();
        let mut t = [[0; 64]; 9];
        t[0][48] = 24;
        t[6].fill(1);
        s.write("test", SRAM_LUT_BASE + 9 * 64, &[1; 64]).unwrap();
        s.write("test", SRAM_LUT_BASE, t.as_flattened()).unwrap();
        s.write("test", X + 64, &[3; 64]).unwrap();
        s.write("test", Y, &[4; 64]).unwrap();
        s.write("test", Y + 64, &[64; 64]).unwrap();
        for expect in [13, 40, 121, 127] {
            assert!(execute(&mut s, "test", 0x68, BINARY, 0x10001).unwrap());
            assert_eq!(get(&s, Y), [expect; 64]);
            assert_eq!(get(&s, Y + 64), [64; 64]);
        }
    }

    #[test]
    fn moving_68_header_moves_the_entire_record() {
        let mut s = LocalSram::default();
        let mut t = [[0; 64]; 17];
        t[5][48] = 24;
        t[7][48] = 24;
        t[11].fill(1);
        t[14].fill(1);
        s.write("test", X + 64, &[1; 64]).unwrap();
        for (tag, rail) in [(1, 127), (255, 128), (0, 0)] {
            t[16].fill(tag);
            s.write("test", SRAM_LUT_BASE, t.as_flattened()).unwrap();
            for (line, expected) in [(5, 1), (7, rail)] {
                let mut regs = BINARY;
                regs[0] = line;
                s.write("test", Y, &[1; 64]).unwrap();
                assert!(execute(&mut s, "test", 0x68, regs, 0x10001).unwrap());
                assert_eq!(get(&s, Y)[0], expected);
            }
        }
    }

    #[test]
    fn vec30_split_selects_both_bytes_and_rejects_unsupported_combinations() {
        let mut s = LocalSram::default();
        s.write("test", Y, &[240; 64]).unwrap();
        let run = |s: &mut LocalSram, aux| vec30(s, "test", 0x3000, aux, 0x10001, X).unwrap();
        s.write("test", SRAM_LUT_BASE, VEC30_BASE.as_flattened())
            .unwrap();
        assert!(run(&mut s, 0x0a60_0001));
        for plane in 1..=3 {
            let mut t = VEC30_BASE;
            t[plane].fill(2);
            t[plane][61] = 255;
            s.write("test", SRAM_LUT_BASE, t.as_flattened()).unwrap();
            assert!(run(&mut s, 0x0a00_0001));
            let mut expected = [0; 64];
            if plane != 2 {
                expected[61] = 127;
            }
            assert_eq!(get(&s, X), expected);
            assert_eq!(get(&s, X + 64), expected);
            assert!(!run(&mut s, 0x0a60_0001));
            t[0][48] = 16;
            s.write("test", SRAM_LUT_BASE, t.as_flattened()).unwrap();
            assert!(!run(&mut s, 0x0a00_0001));
        }
    }

    #[test]
    fn vec30_split_thresholds_repeat_across_the_top_bit() {
        let mut s = LocalSram::default();
        let run = |s: &mut LocalSram| vec30(s, "test", 0x3000, 0x0a00_0001, 0x10001, X).unwrap();
        for plane in 1..=3 {
            for block in 0..4 {
                let mut t = VEC30_BASE;
                t[plane] = std::array::from_fn(|j| (block * 64 + j) as u8);
                let expected = t[plane].map(|b| match (plane, b) {
                    (1, 125..=127 | 253..=255) | (3, 124..=127 | 252..=255) => 127,
                    _ => 0,
                });
                s.write("test", SRAM_LUT_BASE, t.as_flattened()).unwrap();
                for x in [128, 127] {
                    s.write("test", Y, &[x; 128]).unwrap();
                    assert!(run(&mut s));
                    assert_eq!(get(&s, X), expected);
                    assert_eq!(get(&s, X + 64), expected);
                }
            }
        }
    }

    #[test]
    fn vec30_split_consumes_tags_beyond_the_four_loaded_lines() {
        let mut s = LocalSram::default();
        let run = |s: &mut LocalSram| vec30(s, "test", 0x3000, 0x0a00_0001, 0x10001, X).unwrap();
        for plane in 4..8 {
            let mut prior = [[0; 64]; 8];
            prior[plane][7..12].copy_from_slice(&[2, 255, 1, 254, 0]);
            s.write("test", SRAM_LUT_BASE, prior.as_flattened())
                .unwrap();
            s.write("test", SRAM_LUT_BASE, VEC30_BASE.as_flattened())
                .unwrap();
            assert!(run(&mut s));
            let mut expected = [0; 64];
            if matches!(plane, 5 | 7) {
                expected[8] = 127;
                expected[10] = 127;
            }
            assert_eq!(get(&s, X), expected);
            assert_eq!(get(&s, X + 64), expected);
            s.write("test", SRAM_LUT_BASE + 64, &[255; 64]).unwrap();
            assert!(run(&mut s));
            assert_eq!(get(&s, X), [127; 64]);
        }
        // Unsupported resident fields or joint line 5/7 edits return false.
        s.write("test", SRAM_LUT_BASE, VEC30_BASE.as_flattened())
            .unwrap();
        s.write("test", SRAM_LUT_BASE + 7 * 64, &[125; 64]).unwrap();
        assert!(!run(&mut s));
        s.write("test", SRAM_LUT_BASE + 7 * 64, &[255; 64]).unwrap();
        s.write("test", SRAM_LUT_BASE + 5 * 64, &[254; 64]).unwrap();
        assert!(!run(&mut s));
    }

    #[test]
    fn e8_executes_general_lane_shifts_and_gains() {
        for (x, y, shift) in [
            (1i16, 1i16, 6u8),
            (-1, 1, 6),
            (1, -1, 6),
            (-1, -1, 6),
            (1, 1, 23),
            (16384, 1, 23),
            (-1, -1, 23),
            (16384, -1, 23),
            (2, 1, 23),
            (1, 16384, 23),
            (1, 1, 7),
            (1, 1, 24),
        ] {
            let mut s = LocalSram::default();
            let mut t = [[0; 64]; 11];
            // Only lane 63 is active. Shifts from 15 use the lane nibble.
            if shift >= 15 {
                t[0][48] = 31;
                t[0][31] = (shift - 15) << 4;
            } else {
                t[0][48] = 16 + shift;
            }
            [t[7][63], t[8][63]] = x.to_le_bytes();
            [t[9][63], t[10][63]] = y.to_le_bytes();
            s.write("test", SRAM_LUT_BASE, t.as_flattened()).unwrap();
            s.write("test", X, &[1; 64]).unwrap();
            s.write("test", ACT0, &[1; 64]).unwrap();
            let mut mem = ComputeMemory {
                sram: &mut s,
                trace: None,
            };
            assert_eq!(
                super::execute(&mut mem, "test", 0xe8, E8, 0).unwrap(),
                Outcome::Written,
                "Mx {x}, My {y}, shift {shift}"
            );
        }
    }

    #[test]
    fn e8_in_range_gains_distinguish_zero_from_either_product_rail() {
        let mut s = LocalSram::default();
        let mut t = [[0; 64]; 27];
        t[8].fill(128);
        t[10].fill(128);
        t[11..15].copy_from_slice(&VEC30_BASE);
        t[26].fill(128);
        s.write("test", SRAM_LUT_BASE, t.as_flattened()).unwrap();
        s.write("test", Y, &[127; 64]).unwrap();
        assert!(vec30(&mut s, "test", 0x300b, 0x0a60_0001, 0, X).unwrap());
        assert_eq!(get(&s, X), [0; 64]);
        let mut regs = BINARY;
        regs[0] = 3;
        // With H=3 the signed bias is -128 and Mx, My are 128, 4224.
        s.write("test", X, &[1, 255]).unwrap();
        s.write("test", Y, &[1; 64]).unwrap();
        let mut memory = ComputeMemory {
            sram: &mut s,
            trace: None,
        };
        assert_eq!(
            super::execute(&mut memory, "test", 0xe8, regs, 0).unwrap(),
            Outcome::Written
        );
        assert_eq!(&get(&s, Y)[..3], &[127, 0, 128]);
    }

    #[test]
    fn signed_pwl_crosses_line_and_uses_high_then_low_at_stride() {
        let mut s = LocalSram::default();
        let mut t = [[0; 64]; 17];
        t[0][48] = 16;
        t[7].fill(1);
        let table = t[11..].as_flattened_mut();
        let word = (-40i32 << 10) | ((-3i32) & 1023);
        table[63..66].copy_from_slice(&word.to_le_bytes()[..3]);
        table[381..384].copy_from_slice(&(1i32 << 10).to_le_bytes()[..3]);
        assert_eq!(pwl(table, -1), 4);
        s.write("test", SRAM_LUT_BASE, t.as_flattened()).unwrap();
        s.write("test", X, &[42; 64]).unwrap();
        s.write("test", X + 3 * 64, &[16; 64]).unwrap();
        s.write("test", Y, &[99; 256]).unwrap();
        assert!(
            execute(
                &mut s,
                "test",
                0xf3,
                [0, 1, 1, X, Y, 1, 1, 0, 0, 0],
                0x30003
            )
            .unwrap()
        );
        // 4*(-40) + round(-3*16/32) = -161, split into -1 and 95.
        assert_eq!(get(&s, Y), [255; 64]);
        assert_eq!(get(&s, Y + 64), [99; 64]);
        assert_eq!(get(&s, Y + 128), [99; 64]);
        assert_eq!(get(&s, Y + 192), [95; 64]);
    }

    #[test]
    fn shared_header_e8_model_distinguishes_ties_rails_and_masks() {
        // Synthetic H=0 controls. Cancel the ACT0 contribution to E0 with
        // ACT1 or the X offsets so every lane presents zero to VEC.
        let mut s = LocalSram::default();
        let mut t = [[0; 64]; 27];
        t[0][48] = 22;
        t[7].fill(1);
        t[9].fill(1);
        t[11..15].copy_from_slice(&VEC30_BASE);
        t[26].fill(128);
        t[2][..2].fill((-32i8) as u8);
        t[1][2..6].fill((-6i8) as u8);
        t[2][2..6].fill((-6i8) as u8);
        t[7][3] = 255;
        t[8][3] = 255;
        t[7][4] = 0;
        t[9][5] = 0;
        s.write("test", SRAM_LUT_BASE, t.as_flattened()).unwrap();
        s.write("test", ACT0, &[1, 255, 6, 6, 6, 6]).unwrap();
        s.write("test", Y, &[255, 1]).unwrap();
        assert!(execute(&mut s, "test", 0xe0, E0, 0).unwrap());
        assert_eq!(get(&s, Y), [0; 64]);
        assert!(vec30(&mut s, "test", 0x300b, 0x0a60_0001, 0, X).unwrap());
        assert!(execute(&mut s, "test", 0xe8, E8, 0).unwrap());
        // -128.5, +128.5, negative and positive saturation, two zero gains.
        assert_eq!(&get(&s, ACT0)[..6], &[128, 129, 0, 127, 0, 0]);
    }

    #[test]
    fn unit_gain_e8_can_expose_every_aliased_vec_byte() {
        // At H=0 the same shifts and bias affect E0 and E8. The E0 sum
        // rounds to zero. 257^2 * 127 / 2^23 rounds z back to z for all i8.
        let mut s = LocalSram::default();
        let mut t = [[0; 64]; 11];
        t[0][..32].fill(0x88);
        t[0][48] = 31;
        t[7].fill(1);
        t[9].fill(1);
        // Keep the original synthetic H=27 zero-bias control too.
        s.write("test", SRAM_LUT_BASE + 27 * 64, t.as_flattened())
            .unwrap();
        t[5] = std::array::from_fn(|j| if j % 2 == 0 { 0 } else { 127 });
        s.write("test", SRAM_LUT_BASE, t.as_flattened()).unwrap();
        for block in 0..4 {
            s.write("test", ACT0, &[(-127i8) as u8; 64]).unwrap();
            assert!(execute(&mut s, "test", 0xe0, E0, 0).unwrap());
            assert_eq!(get(&s, Y), t[5]);
            // Inject a hypothetical VEC result without assuming its transfer.
            let z: Line = std::array::from_fn(|i| (64 * block + i) as u8);
            s.write("test", X, &z).unwrap();
            for (line, bias) in [(0, t[5]), (27, [0; 64])] {
                let mut regs = E8;
                regs[0] = line;
                s.write("test", ACT0, &[(-127i8) as u8; 64]).unwrap();
                assert!(execute(&mut s, "test", 0xe8, regs, 0).unwrap());
                let out = get(&s, ACT0);
                assert_eq!(std::array::from_fn(|j| bias[j].wrapping_sub(out[j])), z);
            }
        }
    }

    #[test]
    fn aliasing_and_masked_vec_result_are_local_to_the_written_bytes() {
        let mut s = LocalSram::default();
        let mut t = [[0; 64]; 11];
        t[0][48] = 16;
        t[5].fill(5);
        t[7].fill(1);
        s.write("test", SRAM_LUT_BASE, t.as_flattened()).unwrap();
        s.write("test", X, &[3; 64]).unwrap();
        assert!(execute(&mut s, "test", 0xe0, BINARY, 0).unwrap());
        assert_eq!(get(&s, Y), [8; 64]);
        assert!(vec30(&mut s, "test", 0x300b, 0x0a60_0001, 0, X).unwrap());
        assert!(execute(&mut s, "test", 0xe8, BINARY, 0).unwrap());
        assert_eq!(get(&s, Y), [5; 64]);
        s.write("test", SRAM_LUT_BASE + 9 * 64, &[1; 64]).unwrap();
        s.write("test", X, &[3; 63]).unwrap();
        assert!(
            matches!(execute(&mut s,"test",0xe8,BINARY,0),Err(SimError::UnresolvedVecResult{addr,..}) if addr==X+63)
        );
        s.write("test", X + 63, &[3]).unwrap();
        assert!(execute(&mut s, "test", 0xe8, BINARY, 0).unwrap());
    }

    #[test]
    fn split_bias_reads_an_unsigned_low_byte_and_a_signed_high_byte() {
        // Zero gains return the bias. With separate planes (r63 = 0x10001) lane 33's bytes
        // (low 0xff, high 2) decode to +767; lane 34's (0x80, -1) decode to -128.
        let mut s = LocalSram::default();
        let mut t = [[0; 64]; 11];
        t[0][48] = 8;
        t[5][33] = 0xff;
        t[6][33] = 2;
        t[5][34] = 0x80;
        t[6][34] = 0xff;
        s.write("test", SRAM_LUT_BASE, t.as_flattened()).unwrap();
        assert!(execute(&mut s, "test", 0xe0, E0, 0x0001_0001).unwrap());
        let (hi, lo) = (get(&s, Y), get(&s, Y + 64));
        let value = |j: usize| 256 * i32::from(hi[j] as i8) + i32::from(lo[j] as i8);
        assert_eq!((value(33), value(34), value(0)), (767, -128, 0));
    }
}
