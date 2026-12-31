// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use n40c_container::{BinBlob, BlobKind};
use n40c_isa::{
    DEP_DMA_ACT_LOAD, DEP_DMA_STORE, DEP_SFU, DEP_SRAM_REGION, DEP_VEC, Instruction, SRAM_ACT_1A,
    SRAM_ACT_2A, SRAM_ACT_2B, SRAM_DUMMY_SCRATCH,
};
use serde_json::json;

use super::timing::{Carrier, HOST_LIMIT, SingleProgram, pattern};
use super::{CHAR_LOOPS, CharCase, CharFamily, CharMode, begin_loop, end_loop};
use crate::probes_a16::TileParamSpec;

#[derive(Clone, Copy)]
pub(super) enum Kernel {
    Copy,
    Max,
    Depthwise,
    Average,
    Fill,
}

impl Kernel {
    fn label(self) -> &'static str {
        match self {
            Self::Copy => "copy",
            Self::Max => "maxpool",
            Self::Depthwise => "dwconv3x3",
            Self::Average => "avgpool4x1",
            Self::Fill => "fill",
        }
    }

    fn geometry(self) -> (usize, usize, usize) {
        match self {
            Self::Copy | Self::Fill => (1, 1, 1),
            Self::Max => (1, 3, 2),
            Self::Depthwise => (3, 3, 1),
            Self::Average => (4, 1, 1),
        }
    }

    fn output(self, w: usize, h: usize) -> (usize, usize) {
        let (kw, kh, sh) = self.geometry();
        (w - kw + 1, (h - kh) / sh + 1)
    }
}

fn coefficients(headers: &TileParamSpec, taps: impl IntoIterator<Item = i8>) -> Vec<u8> {
    let mut lut = headers.encode(0);
    for tap in taps {
        lut.extend([tap as u8; 64]);
    }
    lut
}

fn dma_geometry(len: usize) -> (u32, u32) {
    // Same contiguous 2-D shape as the G2 emitter. Use a line divisor so there is no trailing
    // footprint beyond the SRAM region even for valid-convolution sizes such as 30x30.
    let line = 4096usize >> (4096usize.trailing_zeros() - len.trailing_zeros().min(12));
    (line as u32, (len / line) as u32)
}

#[allow(clippy::too_many_arguments)]
fn vec_program(
    id: &str,
    kernel: Kernel,
    w: usize,
    h: usize,
    count: usize,
    input: Vec<u8>,
    lut: Option<Vec<u8>>,
    timing: bool,
) -> Carrier {
    vec_loops(id, kernel, w, h, count, input, lut, timing, 0)
}

/// [`vec_program`]. In each pass, `refills` > 0 puts a counted loop of the same fill behind the
/// fill and one more fill that releases the store, so only the SFU runs in that loop.
#[allow(clippy::too_many_arguments)]
fn vec_loops(
    id: &str,
    kernel: Kernel,
    w: usize,
    h: usize,
    count: usize,
    input: Vec<u8>,
    lut: Option<Vec<u8>>,
    timing: bool,
    refills: usize,
) -> Carrier {
    let (ow, oh) = kernel.output(w, h);
    let in_len = input.len();
    let out_len = ow * oh * 64;
    let fill = matches!(kernel, Kernel::Fill);
    let host_in = if timing && in_len > HOST_LIMIT {
        pattern(64)
    } else {
        input.clone()
    };
    let host_out = if timing {
        out_len.min(HOST_LIMIT)
    } else {
        out_len
    };
    let mut p = SingleProgram::new(host_in, out_len, host_out, true, lut);
    let src_ddr = if timing && in_len > HOST_LIMIT {
        let addr = p.arena.alloc(in_len, 4096, 5);
        p.blobs.push(BinBlob::new(
            BlobKind::Weights,
            vec![crate::probes::single_loc(addr)],
            input,
        ));
        addr
    } else {
        p.input_addr
    };
    let (insts, patches) = (&mut p.insts, &mut p.patches);
    let (kw, kh, sh) = kernel.geometry();
    let (in_line, in_rows) = dma_geometry(in_len);
    let (out_line, out_rows) = dma_geometry(out_len);
    let load_src = if fill { SRAM_ACT_1A } else { SRAM_ACT_2A };
    insts.extend([
        Instruction::movi(45, load_src),
        Instruction::movi(29, SRAM_ACT_1A),
        Instruction::movi(41, in_len as u32),
        Instruction::movi(42, out_len as u32),
        Instruction::movi(35, u32::from(DEP_DMA_ACT_LOAD)),
        Instruction::movi(37, u32::from(DEP_DMA_STORE)),
        Instruction::movi(44, u32::from(DEP_VEC)),
        Instruction::movi(12, in_line),
        Instruction::movi(13, in_rows),
        Instruction::movi(14, out_line),
        Instruction::movi(15, out_rows),
        Instruction::movi_pair(23, 24, w as u16, h as u16),
        Instruction::movi(25, ow as u32),
        Instruction::movi(26, (((kw - 1) << 24) | ((kh - 1) << 16) | (sh - 1)) as u32),
    ]);
    patches.movi(src_ddr, insts.len());
    insts.push(Instruction::movi(46, src_ddr as u32));
    patches.movi(p.output_addr, insts.len());
    insts.push(Instruction::movi(47, p.output_addr as u32));
    let emit_pass = |insts: &mut Vec<Instruction>, patches: &mut crate::probes::PatchBuilder| {
        if fill {
            insts.push(Instruction::dep_first(
                0,
                0,
                DEP_SFU | DEP_DMA_ACT_LOAD,
                DEP_DMA_ACT_LOAD,
            ));
        } else {
            insts.extend([
                Instruction::sram_region(0x9, 0, 35, 0, 45, 41),
                Instruction::movi(54, SRAM_ACT_2A),
                Instruction::movi(56, in_len as u32),
                Instruction::movi(62, 0),
                Instruction::dep_first(
                    0,
                    0,
                    DEP_VEC | DEP_DMA_ACT_LOAD,
                    DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
                ),
            ]);
        }
        patches.dma_load(src_ddr, insts.len());
        insts.push(Instruction::dma_2d(0, 46, 12, 12, 13, 45, 12, 8, 0));

        if fill {
            // P2-13's one-dimensional fill contract. Geometry is flattened into a byte count.
            insts.extend([
                Instruction::movi(54, SRAM_DUMMY_SCRATCH),
                Instruction::movi(55, SRAM_DUMMY_SCRATCH),
                Instruction::movi(28, SRAM_ACT_2B),
                Instruction::movi(27, in_len as u32),
                Instruction::movi(62, 0),
                Instruction::movi(30, 0xffff),
            ]);
            let word = Instruction::sfu_exec_10([30, 27, 1, 28, 29, 27, 27, 0, 0, 0], 0x12);
            let loaded = DEP_DMA_ACT_LOAD | DEP_SFU;
            let mut last_wait = loaded;
            if refills > 0 {
                insts.extend([Instruction::dep_first(0, 0, DEP_SFU, loaded), word]);
                let entry = begin_loop(insts, refills);
                insts.extend([Instruction::dep_first(0, 0, DEP_SFU, DEP_SFU), word]);
                end_loop(insts, entry);
                last_wait = DEP_SFU;
            }
            insts.extend([
                Instruction::dep_first(0, 0, DEP_DMA_STORE | DEP_SFU, last_wait),
                word,
                Instruction::dep_first(0, 0, DEP_DMA_STORE, DEP_DMA_STORE | DEP_SFU),
                Instruction::dma_sync(5),
                Instruction::dep_first(0, 0, DEP_DMA_STORE, DEP_DMA_STORE),
            ]);
        } else {
            // P2-08a/b, 09 and 10 have the same u=0 -> VEC -> u=5 handoff.
            let flags = if matches!(kernel, Kernel::Depthwise | Kernel::Average) {
                0x18
            } else {
                0x00
            };
            insts.extend([
                Instruction::movi(30, SRAM_ACT_2A),
                Instruction::sram_region(0x0, 0, 0, 0, 45, 41),
                Instruction::sram_region(0x3, 0, 44, 0, 29, 42),
                Instruction::movi(54, SRAM_ACT_2A),
                Instruction::movi(55, SRAM_ACT_1A),
                Instruction::movi(56, in_len as u32),
                Instruction::movi(57, out_len as u32),
                Instruction::movi_pair(62, 63, 0, 0),
                Instruction::dep_first(
                    0,
                    0,
                    DEP_DMA_STORE | DEP_VEC,
                    DEP_SRAM_REGION | DEP_DMA_ACT_LOAD | DEP_VEC,
                ),
                Instruction::vec_exec_10([0, 23, 24, 30, 29, 23, 25, 0, 26, 0], flags),
                Instruction::sram_region(0xe, 0, 37, 0, 29, 42),
                Instruction::movi(54, SRAM_ACT_1A),
                Instruction::movi(56, out_len as u32),
                Instruction::movi(62, 0),
                Instruction::dep_first(
                    0,
                    0,
                    DEP_DMA_STORE,
                    DEP_SRAM_REGION | DEP_DMA_STORE | DEP_VEC,
                ),
            ]);
        }
        patches.dma_store(p.output_addr, insts.len());
        insts.push(Instruction::dma_2d(5, 29, 14, 14, 15, 47, 14, 0, 8));
    };
    emit_pass(insts, patches);
    if timing {
        let skip = begin_loop(insts, count);
        emit_pass(insts, patches);
        end_loop(insts, skip);
    }
    Ok(p.finish(id))
}

pub(super) fn add_timing_cases(cases: &mut Vec<CharCase>) {
    for kernel in [
        Kernel::Copy,
        Kernel::Max,
        Kernel::Depthwise,
        Kernel::Average,
        Kernel::Fill,
    ] {
        let (kw, kh, sh) = kernel.geometry();
        for side in [1, 4, 8, 16, 32] {
            if side < kw || side < kh {
                continue;
            }
            let mut quarter = TileParamSpec::uniform(9);
            quarter.pm.fill(1);
            quarter.nm.fill(1);
            let lut = match kernel {
                Kernel::Depthwise => Some(coefficients(&quarter, [1, 0, -1, 2, 0, -2, 1, 0, -1])),
                Kernel::Average => Some(coefficients(&quarter, [1; 4])),
                _ => None,
            };
            let (ow, oh) = kernel.output(side, side);
            cases.push(CharCase::new(
                CharFamily::C5,
                format!("{}_{}x{}", kernel.label(), side, side),
                CharMode::Single,
                CHAR_LOOPS,
                json!({"operation": kernel.label(), "width": side, "height": side,
                       "output_width": ow, "output_height": oh,
                       "kernel_width": kw, "kernel_height": kh, "stride_h": sh,
                       "reference_passes": 1, "load_store_per_iteration": true}),
                move |id, count| {
                    vec_program(
                        id,
                        kernel,
                        side,
                        side,
                        count,
                        pattern(side * side * 64),
                        lut.clone(),
                        true,
                    )
                },
            ));
        }
    }
}

/// SFU fills of 64 B to 16 KiB in loops of the fill alone, and four sizes in the C5 form, with a
/// load and a store in each repeat. The C5 fills cover 1, 16, 64, 256 and 1,024 lines of 64 B.
pub(super) fn add_fill_loop_cases(cases: &mut Vec<CharCase>) {
    for lines in [1, 2, 4, 8, 16, 32, 48, 63, 64, 96, 128, 192, 256] {
        let loops: &[usize] = match lines {
            ..48 => &[1, 64, 256],
            48..256 => &[1, 16, 64],
            _ => &[1, 16, 32],
        };
        cases.push(CharCase::new(
            CharFamily::N7,
            format!("arch_fill_l{lines}"),
            CharMode::Single,
            loops,
            json!({"operation": "fill", "sfu_flag": "0x12", "lines": lines,
                   "load_store_per_iteration": false}),
            move |id, count| {
                let input = pattern(lines * 64);
                vec_loops(id, Kernel::Fill, 1, lines, 0, input, None, false, count)
            },
        ));
    }
    for lines in [2, 8, 32, 128] {
        cases.push(CharCase::new(
            CharFamily::C5,
            format!("arch_fill_l{lines}"),
            CharMode::Single,
            super::ROW_MAX_LADDER,
            json!({"operation": "fill", "sfu_flag": "0x12", "lines": lines,
                   "load_store_per_iteration": true}),
            move |id, count| {
                let input = pattern(lines * 64);
                vec_program(id, Kernel::Fill, 1, lines, count, input, None, true)
            },
        ));
    }
}

/// Geometries (width, height) of the column-max probes: a positions-to-one
/// chain of the vertical 3x1 stride-2 MaxPool at W=1 (odd heights cover every
/// row), plus two wider tiles.
pub const OFFLOAD_CMAX_GEOMETRIES: [(usize, usize); 8] = [
    (1, 65),
    (1, 33),
    (1, 17),
    (1, 9),
    (1, 5),
    (1, 3),
    (8, 65),
    (32, 33),
];

/// Signed 8-bit score planes for the column-max probes, laid out as rows of
/// `w` 64-byte pixels. Background values come from an LCG in [-128, 96]. Each
/// lane plants its maximum (97..=127) at a lane-dependent pixel, so the first
/// row, the last row and the last column all hold a maximum somewhere; lanes
/// 60-63 are constant -128, and lanes 56-59 repeat their maximum on three rows.
pub fn offload_cmax_input(w: usize, h: usize) -> Vec<u8> {
    let mut state: u32 = 0x1234_5678 ^ ((w as u32) << 16) ^ h as u32;
    let mut next = move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((state >> 16) % 225) as i32 - 128
    };
    let mut v: Vec<i8> = (0..w * h * 64).map(|_| next() as i8).collect();
    for lane in 0..64 {
        let at = |row: usize, col: usize| (row * w + col) * 64 + lane;
        if lane >= 60 {
            for p in 0..w * h {
                v[p * 64 + lane] = -128;
            }
            continue;
        }
        let peak = 97 + (lane % 31) as i8;
        let row = match lane % 4 {
            0 => 0,
            1 => h - 1,
            _ => (lane * 7) % h,
        };
        let col = if lane % 3 == 0 { w - 1 } else { (lane * 5) % w };
        v[at(row, col)] = peak;
        if lane >= 56 {
            v[at((row + 1) % h, col)] = peak;
            v[at((row + 2) % h, col)] = peak;
        }
    }
    v.into_iter().map(|x| x as u8).collect()
}

/// Column max over positions for on-NPU softmax (scores as rows, heads as
/// lanes): MOVI twins of the N7 MaxPool carrier at the chain geometries.
pub(super) fn add_offload_cmax_cases(cases: &mut Vec<CharCase>) {
    let kernel = Kernel::Max;
    for (w, h) in OFFLOAD_CMAX_GEOMETRIES {
        let (ow, oh) = kernel.output(w, h);
        cases.push(CharCase::new(
            CharFamily::N7,
            format!("cmax_w{w}_h{h}"),
            CharMode::Single,
            &[1],
            json!({"operation": kernel.label(), "width": w, "height": h, "kernel": [1, 3],
                   "stride": [1, 2], "output_width": ow, "output_height": oh,
                   "stimulus": "score high planes: planted lane maxima, ties, -128 lanes"}),
            move |id, _| vec_program(id, kernel, w, h, 1, offload_cmax_input(w, h), None, false),
        ));
    }
}

/// The N7 MaxPool negative-ties program (8 x 8).
pub(super) fn n7_negative_ties_program(id: &str) -> Carrier {
    let input = (0..8 * 8 * 64)
        .map(|i| {
            let lane = i % 64;
            let row = i / (8 * 64);
            if row % 3 == 1 {
                0x80
            } else {
                (-(lane as i8) - 1) as u8
            }
        })
        .collect();
    vec_program(id, Kernel::Max, 8, 8, 1, input, None, false)
}

pub(super) fn add_numerics_cases(cases: &mut Vec<CharCase>) {
    let kernel = Kernel::Max;
    cases.push(CharCase::new(
        CharFamily::N7,
        "maxpool_negative_ties",
        CharMode::Single,
        &[1],
        json!({"operation": kernel.label(), "width": 8, "height": 8, "kernel": [1, 3],
               "stride": [1, 2], "stimulus": "equal negative maxima and signed extremes"}),
        move |id, _| n7_negative_ties_program(id),
    ));
    for (mult, shift) in [(1, 1), (1, 2), (3, 3), (32768, 17), (65535, 18)] {
        cases.push(CharCase::new(
            CharFamily::N7,
            format!("avgpool_mult{mult}_exp{shift}"),
            CharMode::Single,
            &[1],
            json!({"operation": "avgpool4x1", "width": 4, "height": 8, "multiplier": mult,
                   "shift": shift, "b496": shift + 7, "taps": [1, 1, 1, 1],
                   "unproven_rule": "FF48 requantization at signed ties and alternate gains"}),
            move |id, _| {
                let mut params = TileParamSpec::uniform(shift + 7);
                params.pm.fill(mult);
                params.nm.fill(mult);
                let input = (0..8 * 4 * 64)
                    .map(|i| {
                        if (i / 64) % 4 == 0 {
                            ((i % 64) as u8 * 4) ^ 0x80
                        } else {
                            (i / 256) as u8
                        }
                    })
                    .collect();
                vec_program(
                    id,
                    Kernel::Average,
                    4,
                    8,
                    1,
                    input,
                    Some(coefficients(&params, [1; 4])),
                    false,
                )
            },
        ));
    }
    for (label, taps) in [
        ("positive", [127; 9]),
        ("negative", [-128; 9]),
        ("mixed", [-128, 127, 0, 1, -1, 127, -128, 127, -128]),
    ] {
        cases.push(CharCase::new(
            CharFamily::N7,
            format!("dwconv_{label}"),
            CharMode::Single,
            &[1],
            json!({"operation": "dwconv3x3", "width": 8, "height": 8, "taps": taps,
                   "mult_pos": 32768, "mult_neg": 32769, "b496": 29,
                   "unproven_rule": "FF48 extreme signed taps with asymmetric requantization"}),
            move |id, _| {
                let mut params = TileParamSpec::uniform(29);
                params.nm.fill(32769);
                vec_program(
                    id,
                    Kernel::Depthwise,
                    8,
                    8,
                    1,
                    pattern(8 * 8 * 64),
                    Some(coefficients(&params, taps)),
                    false,
                )
            },
        ));
    }
}
