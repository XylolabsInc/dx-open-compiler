// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Characterization carriers for VEC operations used by attention offload:
//! a lanes-to-rows move that appends keys to a W8 Kᵀ tile (flags `0x10` and
//! `0x12`) and a reduction across lanes for the softmax row maximum (flag
//! `0x38`). These diagnostic carriers carry no expected output.
//!
//! Each program follows the u0 -> VEC -> u5 skeleton of the N7 MaxPool carrier
//! with two u0 loads: the operand and a known fill of the destination, so the
//! readback shows which bytes the VEC word writes.

use n40c_isa::{
    DEP_DMA_ACT_LOAD, DEP_DMA_STORE, DEP_SFU, DEP_SRAM_REGION, DEP_VEC, Instruction, SRAM_ACT_1A,
    SRAM_ACT_2A,
};
use serde_json::json;

use super::timing::{Carrier, SingleProgram};
use super::{CharCase, CharFamily, CharMode};

/// Bytes in one 64 x 64 W8 tile.
pub const KT_TILE_BYTES: usize = 64 * 64;

/// VEC and SFU operand fields hold five bits, so only r0-r31 can feed them;
/// the encoders mask larger numbers silently.
fn exec_regs(regs: [u8; 10]) -> [u8; 10] {
    assert!(
        regs.iter().all(|&r| r < 32),
        "VEC/SFU operand register above r31: {regs:?}"
    );
    regs
}

/// The attention VEC operation a carrier exercises.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OffloadVecOp {
    /// `VEC fl=0x10`: insert key rows into an existing tile at a byte column.
    KtInsert,
    /// `VEC fl=0x12`: write key rows into a tile from its first column.
    KtNewTile,
    /// `VEC fl=0x38`: reduce each 16-bit row across its first lanes.
    RowMax,
    /// `SFU fl=0xE0` on `rows` 16-bit rows (planes `rows` lines apart).
    E0Rows,
    /// `SFU fl=0xE8` on `rows` 16-bit rows (planes `rows` lines apart).
    E8Rows,
    /// q·Kᵀ as an ordinary W8 x A16 -> O16 MAC: q rows as activations and
    /// one 64-position block of keys as weights (positions as output
    /// channels). Fully modeled by Npu40Vm, so it carries expected outputs.
    QkT,
    /// Loop ladder of the row-max carrier (7 rows, 37 lanes): the pass
    /// repeated 1, 16 or 64 more times, for the per-op device cost.
    RowMaxLadder,
}

impl OffloadVecOp {
    pub fn flag(self) -> u8 {
        match self {
            Self::KtInsert => 0x10,
            Self::KtNewTile => 0x12,
            Self::RowMax => 0x38,
            Self::E0Rows => crate::offload::SFU_E0,
            Self::E8Rows => crate::offload::SFU_E8,
            Self::QkT => 0,
            Self::RowMaxLadder => 0x38,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::KtInsert => "v10",
            Self::KtNewTile => "v12",
            Self::RowMax => "v38",
            Self::E0Rows => "e0r",
            Self::E8Rows => "e8r",
            Self::QkT => "qkt",
            Self::RowMaxLadder => "l38",
        }
    }

    /// (column, key rows, tile pattern) per program. The first entry is the
    /// window's canary: one key row at column 36 for the insert, column 0 for
    /// a new tile.
    pub fn variants(self) -> &'static [(usize, usize, TilePattern)] {
        match self {
            Self::KtInsert => &[
                (36, 1, TilePattern::Counter),
                (1, 1, TilePattern::Counter),
                (31, 1, TilePattern::Counter),
                (63, 1, TilePattern::Counter),
                (17, 1, TilePattern::Rails),
                (40, 2, TilePattern::Counter),
            ],
            Self::KtNewTile => &[
                (0, 1, TilePattern::Counter),
                (0, 1, TilePattern::Rails),
                (0, 17, TilePattern::Counter),
                (0, 64, TilePattern::Counter),
            ],
            Self::RowMax | Self::E0Rows | Self::E8Rows | Self::QkT | Self::RowMaxLadder => &[],
        }
    }
}

/// Row-max carriers: (rows, lanes reduced, FF48 line 2 fill), all at seven
/// rows. The first entry is the canary: 37 lanes, kernel word 0x25010000,
/// r63 = 0x70007.
pub const ROW_MAX_VARIANTS: [(usize, usize, u8); 5] = [
    (7, 37, 0x00),
    (7, 64, 0x00),
    (7, 17, 0x00),
    (7, 1, 0x00),
    (7, 64, 0x80),
];

/// Bytes the destination tile holds before the VEC word, so that untouched,
/// zeroed and written bytes can be told apart in the readback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TilePattern {
    /// Byte `i` of the tile is `(i * 7 + 3) & 0x7f`, never negative.
    Counter,
    /// Alternating -128 and 127 by line.
    Rails,
}

impl TilePattern {
    fn label(self) -> &'static str {
        match self {
            Self::Counter => "counter",
            Self::Rails => "rails",
        }
    }

    pub fn tile(self) -> Vec<u8> {
        (0..KT_TILE_BYTES)
            .map(|i| match self {
                Self::Counter => ((i * 7 + 3) & 0x7f) as u8,
                Self::Rails => {
                    if (i / 64) % 2 == 0 {
                        0x80
                    } else {
                        0x7f
                    }
                }
            })
            .collect()
    }
}

/// Key rows: row `h`, lane `d` holds `0x80 | ((5 * h + d) & 0x7f)`. Every key
/// byte is negative, so it stands out against the counter tile, whose bytes
/// are never negative.
pub fn kt_key_rows(rows: usize) -> Vec<u8> {
    (0..rows * 64)
        .map(|i| {
            let (h, d) = (i / 64, i % 64);
            0x80 | (((h * 5 + d) as u8) & 0x7f)
        })
        .collect()
}

/// The VEC word after both loads, before the store. `repeats` > 0 puts a counted loop of the same
/// word behind it and one more word that releases the store, so only VEC runs in the loop.
fn push_vec(insts: &mut Vec<Instruction>, word: Instruction, repeats: usize) {
    let loaded = DEP_SRAM_REGION | DEP_DMA_ACT_LOAD | DEP_VEC;
    let mut last_wait = loaded;
    if repeats > 0 {
        insts.extend([Instruction::dep_first(0, 0, DEP_VEC, loaded), word]);
        let entry = super::begin_loop(insts, repeats);
        insts.extend([Instruction::dep_first(0, 0, DEP_VEC, DEP_VEC), word]);
        super::end_loop(insts, entry);
        last_wait = DEP_VEC;
    }
    insts.extend([
        Instruction::dep_first(0, 0, DEP_DMA_STORE | DEP_VEC, last_wait),
        word,
    ]);
}

/// One carrier: host input = tile, then the key rows; output = the tile.
pub fn kt_program(id: &str, op: OffloadVecOp, column: usize, rows: usize, tile: &[u8]) -> Carrier {
    kt_program_n(id, op, column, rows, tile, 0)
}

/// [`kt_program`] with `repeats` more VEC words in a loop.
fn kt_program_n(
    id: &str,
    op: OffloadVecOp,
    column: usize,
    rows: usize,
    tile: &[u8],
    repeats: usize,
) -> Carrier {
    if column >= 64 || rows == 0 || rows > 64 || column + rows > 64 {
        return Err(format!(
            "{id}: column {column} with {rows} rows leaves the tile"
        ));
    }
    if tile.len() != KT_TILE_BYTES {
        return Err(format!("{id}: tile is {} bytes", tile.len()));
    }
    let rows_len = rows * 64;
    let mut input = tile.to_vec();
    input.extend(kt_key_rows(rows));
    let mut p = SingleProgram::new(input, KT_TILE_BYTES, KT_TILE_BYTES, true, None);
    let src_ddr = p.input_addr;
    let out_ddr = p.output_addr;
    let (insts, patches) = (&mut p.insts, &mut p.patches);
    insts.extend([
        Instruction::movi(45, SRAM_ACT_2A),
        Instruction::movi(29, SRAM_ACT_1A),
        Instruction::movi(41, KT_TILE_BYTES as u32),
        Instruction::movi(42, rows_len as u32),
        Instruction::movi(35, u32::from(DEP_DMA_ACT_LOAD)),
        Instruction::movi(37, u32::from(DEP_DMA_STORE)),
        Instruction::movi(44, u32::from(DEP_VEC)),
        Instruction::movi(12, KT_TILE_BYTES as u32),
        Instruction::movi(13, 1),
        Instruction::movi(14, 64),
        Instruction::movi(15, rows as u32),
        Instruction::movi(23, 64),
        Instruction::movi(24, rows as u32),
        Instruction::movi(25, 64),
        Instruction::movi(28, SRAM_ACT_2A + column as u32),
    ]);
    patches.movi(src_ddr, insts.len());
    insts.push(Instruction::movi(46, src_ddr as u32));
    patches.movi(src_ddr, insts.len());
    insts.push(Instruction::movi(
        43,
        (src_ddr + KT_TILE_BYTES as u64) as u32,
    ));
    patches.movi(out_ddr, insts.len());
    insts.push(Instruction::movi(47, out_ddr as u32));

    // u0: the tile into ACT2A. Its completion token goes only to the second
    // load; the second load then signals both the VEC unit and the next load.
    insts.extend([
        Instruction::sram_region(0x9, 0, 35, 0, 45, 41),
        Instruction::movi(54, SRAM_ACT_2A),
        Instruction::movi(56, KT_TILE_BYTES as u32),
        Instruction::movi(62, 0),
        Instruction::dep_first(0, 0, DEP_DMA_ACT_LOAD, DEP_SRAM_REGION | DEP_DMA_ACT_LOAD),
    ]);
    patches.dma_load(src_ddr, insts.len());
    insts.push(Instruction::dma_2d(0, 46, 12, 12, 13, 45, 12, 8, 0));

    // u0: the key rows into ACT1A.
    insts.extend([
        Instruction::sram_region(0x9, 0, 35, 0, 29, 42),
        Instruction::movi(54, SRAM_ACT_1A),
        Instruction::movi(56, rows_len as u32),
        Instruction::movi(62, 0),
        Instruction::dep_first(
            0,
            0,
            DEP_VEC | DEP_DMA_ACT_LOAD,
            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
        ),
    ]);
    patches.dma_load(src_ddr, insts.len());
    insts.push(Instruction::dma_2d(0, 43, 14, 14, 15, 29, 14, 8, 0));

    // VEC: source region on channel 1 (no unit mask), destination region on
    // channel 3 for the VEC unit, then the move: W = 64 lanes, H = key rows,
    // source and destination steps of one 64-byte line.
    insts.extend([
        Instruction::sram_region(0x1, 0, 0, 0, 29, 42),
        Instruction::sram_region(0x3, 0, 44, 0, 45, 41),
        Instruction::movi(54, SRAM_ACT_1A),
        Instruction::movi(55, SRAM_ACT_2A),
        Instruction::movi(56, rows_len as u32),
        Instruction::movi(57, KT_TILE_BYTES as u32),
        Instruction::movi_pair(62, 63, 0, 0),
    ]);
    let word = Instruction::vec_exec_10(exec_regs([1, 23, 24, 29, 28, 25, 25, 0, 0, 0]), op.flag());
    push_vec(insts, word, repeats);

    // u5: the tile back to DDR.
    insts.extend([
        Instruction::sram_region(0xe, 0, 37, 0, 45, 41),
        Instruction::movi(54, SRAM_ACT_2A),
        Instruction::movi(56, KT_TILE_BYTES as u32),
        Instruction::movi(62, 0),
        Instruction::dep_first(
            0,
            0,
            DEP_DMA_STORE,
            DEP_SRAM_REGION | DEP_DMA_STORE | DEP_VEC,
        ),
    ]);
    patches.dma_store(out_ddr, insts.len());
    insts.push(Instruction::dma_2d(5, 45, 12, 12, 13, 47, 12, 0, 8));
    Ok(p.finish(id))
}

/// Signed 16-bit scores for the row-max carriers, row-major, 64 lanes per row.
/// Each row plants its largest value at a lane below `lanes`; every lane at or
/// past `lanes` holds a larger value, so a reduction that ignores the lane
/// count shows up. Row 1 repeats its maximum on three lanes, row 2 is all
/// negative, row 3 has its maximum at lane 0 and row 4 at lane `lanes - 1`.
pub fn row_max_scores(rows: usize, lanes: usize) -> Vec<i32> {
    let mut state: u32 = 0x5eed_0038 ^ ((rows as u32) << 8) ^ lanes as u32;
    let mut next = move |span: u32| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) % span
    };
    let mut v = Vec::with_capacity(rows * 64);
    for h in 0..rows {
        let peak = 20_000 + 1_000 * h as i32;
        let at = match h {
            3 => 0,
            4 => lanes - 1,
            _ => (h * 13 + 5) % lanes,
        };
        for d in 0..64 {
            let x = if d >= lanes {
                32_000 - d as i32
            } else if d == at
                || (h == 1 && lanes > 2 && (d == (at + 1) % lanes || d == (at + 2) % lanes))
            {
                if h == 2 { -3 } else { peak }
            } else if h == 2 {
                -(next(30_000) as i32) - 10
            } else {
                next(38_000) as i32 - 19_000
            };
            v.push(x);
        }
    }
    v
}

/// High plane rows, then low plane rows, as the 16-bit row ops lay them out
/// (the low plane starts `rows` lines after the high plane).
pub fn split_rows(values: &[i32]) -> Vec<u8> {
    let rows = values.len() / 64;
    let mut out = vec![0u8; values.len() * 2];
    for (i, &v) in values.iter().enumerate() {
        let hi = (v + 128) >> 8;
        let lo = v - 256 * hi;
        out[i] = hi as u8;
        out[rows * 64 + i] = lo as u8;
    }
    out
}

/// One row-max carrier: host input = the split score rows, then a fill of
/// the destination (bytes `0x5a ^ i`); output = the destination rows.
pub fn row_max_program(id: &str, rows: usize, lanes: usize, line2: u8) -> Carrier {
    row_max_program_n(id, rows, lanes, line2, 0)
}

/// [`row_max_program`] with the whole pass repeated `count` more times in a
/// counted loop (0 = no loop, the characterization carrier itself).
pub fn row_max_program_n(id: &str, rows: usize, lanes: usize, line2: u8, count: usize) -> Carrier {
    row_max_loops(id, rows, lanes, line2, count, 0)
}

/// [`row_max_program_n`] with `repeats` more VEC words in a loop in each pass.
fn row_max_loops(
    id: &str,
    rows: usize,
    lanes: usize,
    line2: u8,
    count: usize,
    repeats: usize,
) -> Carrier {
    if rows == 0 || rows > 64 || lanes == 0 || lanes > 64 {
        return Err(format!("{id}: {rows} rows, {lanes} lanes"));
    }
    let len = rows * 128;
    let fill: Vec<u8> = (0..len).map(|i| 0x5a ^ (i as u8)).collect();
    let mut input = split_rows(&row_max_scores(rows, lanes));
    input.extend(&fill);
    let mut lut = vec![0u8; 3 * 64];
    lut[64..128].fill(0x80);
    lut[128..192].fill(line2);
    let mut p = SingleProgram::new(input, len, len, true, Some(lut));
    let src_ddr = p.input_addr;
    let out_ddr = p.output_addr;
    let (line, lines) = if len.is_multiple_of(4096) {
        (4096, len / 4096)
    } else {
        (128, rows)
    };
    let (insts, patches) = (&mut p.insts, &mut p.patches);
    insts.extend([
        Instruction::movi(45, SRAM_ACT_2A),
        Instruction::movi(29, SRAM_ACT_1A),
        Instruction::movi(41, len as u32),
        Instruction::movi(35, u32::from(DEP_DMA_ACT_LOAD)),
        Instruction::movi(37, u32::from(DEP_DMA_STORE)),
        Instruction::movi(44, u32::from(DEP_VEC)),
        Instruction::movi(12, line as u32),
        Instruction::movi(13, lines as u32),
        Instruction::movi(24, rows as u32),
        Instruction::movi(26, 0x3000),
        Instruction::movi(27, 0x2000),
        Instruction::movi(28, ((lanes as u32) << 24) | 0x1_0000),
        Instruction::movi(30, SRAM_ACT_2A),
    ]);
    patches.movi(src_ddr, insts.len());
    insts.push(Instruction::movi(46, src_ddr as u32));
    patches.movi(src_ddr, insts.len());
    insts.push(Instruction::movi(43, (src_ddr + len as u64) as u32));
    patches.movi(out_ddr, insts.len());
    insts.push(Instruction::movi(47, out_ddr as u32));

    // One pass: both loads, the VEC word, the store. A loop-ladder carrier
    // (`count` > 0) repeats the whole pass `count` more times inside the
    // char-suite counted loop, as the C-series timing carriers do.
    let pass = |insts: &mut Vec<Instruction>, patches: &mut crate::probes::PatchBuilder| {
        // u0: the score rows into ACT2A, then the destination fill into ACT1A.
        insts.extend([
            Instruction::sram_region(0x9, 0, 35, 0, 45, 41),
            Instruction::movi(54, SRAM_ACT_2A),
            Instruction::movi(56, len as u32),
            Instruction::movi(62, 0),
            Instruction::dep_first(0, 0, DEP_DMA_ACT_LOAD, DEP_SRAM_REGION | DEP_DMA_ACT_LOAD),
        ]);
        patches.dma_load(src_ddr, insts.len());
        insts.push(Instruction::dma_2d(0, 46, 12, 12, 13, 45, 12, 8, 0));
        insts.extend([
            Instruction::sram_region(0x9, 0, 35, 0, 29, 41),
            Instruction::movi(54, SRAM_ACT_1A),
            Instruction::movi(56, len as u32),
            Instruction::movi(62, 0),
            Instruction::dep_first(
                0,
                0,
                DEP_VEC | DEP_DMA_ACT_LOAD,
                DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
            ),
        ]);
        patches.dma_load(src_ddr, insts.len());
        insts.push(Instruction::dma_2d(0, 43, 12, 12, 13, 29, 12, 8, 0));

        // VEC: source region on channel 0, destination region on channel 3 for
        // the VEC unit; header 0x3000 (mode 3, FF48 line 0), W = 1, H = rows,
        // steps of one line, pad word 0x2000, lane count in bits 31:24 of the
        // kernel word; planes `rows` lines apart (r63 = rows << 16 | rows).
        insts.extend([
            Instruction::sram_region(0x0, 0, 0, 0, 45, 41),
            Instruction::sram_region(0x3, 0, 44, 0, 29, 41),
            Instruction::movi(54, SRAM_ACT_2A),
            Instruction::movi(55, SRAM_ACT_1A),
            Instruction::movi(56, len as u32),
            Instruction::movi(57, len as u32),
            Instruction::movi(62, 0),
            Instruction::movi(63, ((rows as u32) << 16) | rows as u32),
        ]);
        let word = Instruction::vec_exec_10(
            exec_regs([26, 1, 24, 30, 29, 1, 1, 27, 28, 0]),
            OffloadVecOp::RowMax.flag(),
        );
        push_vec(insts, word, repeats);

        // u5: the destination rows back to DDR.
        insts.extend([
            Instruction::sram_region(0xe, 0, 37, 0, 29, 41),
            Instruction::movi(54, SRAM_ACT_1A),
            Instruction::movi(56, len as u32),
            Instruction::movi(62, 0),
            Instruction::dep_first(
                0,
                0,
                DEP_DMA_STORE,
                DEP_SRAM_REGION | DEP_DMA_STORE | DEP_VEC,
            ),
        ]);
        patches.dma_store(out_ddr, insts.len());
        insts.push(Instruction::dma_2d(5, 29, 12, 12, 13, 47, 12, 0, 8));
    };
    pass(insts, patches);
    if count > 0 {
        let entry = super::begin_loop(insts, count);
        pass(insts, patches);
        super::end_loop(insts, entry);
    }
    Ok(p.finish(id))
}

/// Multi-row SFU carriers: (rows, record). The first entry is one row.
pub const SFU_ROWS_VARIANTS: [(usize, &str); 6] = [
    (1, "base"),
    (2, "base"),
    (7, "base"),
    (7, "alt"),
    (7, "nibbles"),
    (16, "base"),
];

/// The record lanes for a multi-row SFU carrier: E0 `base` = x - y, `alt` =
/// (x + y) / 2, `nibbles` = per-lane gains and shifts; E8 `base` = x * y / 2^15,
/// `alt` = sign-flipped gains, `nibbles` = per-lane gains, shifts and bias.
pub fn sfu_rows_lanes(op: OffloadVecOp, record: &str) -> [crate::offload::BinaryLane; 64] {
    use crate::offload::BinaryLane;
    let unit = |shift: u8| BinaryLane {
        shift,
        mx: 1,
        my: 1,
        bias: 0,
    };
    std::array::from_fn(|j| match (op, record) {
        (OffloadVecOp::E0Rows, "base") => BinaryLane { my: -1, ..unit(0) },
        (OffloadVecOp::E0Rows, "alt") => unit(1),
        (OffloadVecOp::E0Rows, _) => BinaryLane {
            shift: 4 + (j % 8) as u8,
            mx: 1 + j as i16,
            my: -(1 << (j % 8)),
            bias: 0,
        },
        (_, "base") => unit(15),
        (_, "alt") => BinaryLane {
            mx: if j % 2 == 0 { -1 } else { 1 },
            my: if j % 4 < 2 { 1 } else { -1 },
            ..unit(15)
        },
        _ => BinaryLane {
            shift: 15 + (j % 8) as u8,
            mx: 1 << (j % 8),
            my: 1 + (j / 8) as i16,
            bias: (j as i32 - 32) * 7,
        },
    })
}

/// X and Y codes for a multi-row SFU carrier, row-major: X rows look like
/// scores (ramps and pseudo-random values), Y rows like a broadcast row value
/// (constant per row) so `x - y` is the softmax subtraction.
pub fn sfu_rows_operands(rows: usize) -> (Vec<i32>, Vec<i32>) {
    let mut state: u32 = 0x00e0_e800 ^ rows as u32;
    let mut next = move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((state >> 16) % 65_408) as i32 - 32_768
    };
    let mut x = Vec::with_capacity(rows * 64);
    let mut y = Vec::with_capacity(rows * 64);
    for h in 0..rows {
        let row_max = 1_000 * (h as i32 + 1);
        for d in 0..64i32 {
            x.push(match h % 3 {
                0 => (d - 32) * 500,
                1 => next(),
                _ => row_max - d * 37,
            });
            y.push(if h % 3 == 1 { next() } else { row_max });
        }
    }
    (x, y)
}

/// One multi-row SFU carrier: host input = X rows then Y rows (each split
/// high plane rows, then low plane rows); Y is loaded into the destination,
/// as the binary SFU ops alias Y and the destination; output = destination.
pub fn sfu_rows_program(id: &str, op: OffloadVecOp, rows: usize, record: &str) -> Carrier {
    if !matches!(op, OffloadVecOp::E0Rows | OffloadVecOp::E8Rows) || rows == 0 || rows > 16 {
        return Err(format!("{id}: unsupported multi-row SFU carrier"));
    }
    let rec = crate::offload::binary_record(&sfu_rows_lanes(op, record))
        .map_err(|e| format!("{id}: {e}"))?;
    let len = rows * 128;
    let (x, y) = sfu_rows_operands(rows);
    let mut input = split_rows(&x);
    input.extend(split_rows(&y));
    let mut p = SingleProgram::new(input, len, len, true, Some(rec.as_flattened().to_vec()));
    let src_ddr = p.input_addr;
    let out_ddr = p.output_addr;
    let (insts, patches) = (&mut p.insts, &mut p.patches);
    insts.extend([
        Instruction::movi(45, SRAM_ACT_2A),
        Instruction::movi(29, SRAM_ACT_1A),
        Instruction::movi(41, len as u32),
        Instruction::movi(35, u32::from(DEP_DMA_ACT_LOAD)),
        Instruction::movi(37, u32::from(DEP_DMA_STORE)),
        Instruction::movi(44, u32::from(DEP_SFU)),
        Instruction::movi(12, 128),
        Instruction::movi(13, rows as u32),
        Instruction::movi(24, rows as u32),
        Instruction::movi(30, SRAM_ACT_2A),
    ]);
    patches.movi(src_ddr, insts.len());
    insts.push(Instruction::movi(46, src_ddr as u32));
    patches.movi(src_ddr, insts.len());
    insts.push(Instruction::movi(43, (src_ddr + len as u64) as u32));
    patches.movi(out_ddr, insts.len());
    insts.push(Instruction::movi(47, out_ddr as u32));

    // u0: X rows into ACT2A, then Y rows into ACT1A (the destination).
    insts.extend([
        Instruction::sram_region(0x9, 0, 35, 0, 45, 41),
        Instruction::movi(54, SRAM_ACT_2A),
        Instruction::movi(56, len as u32),
        Instruction::movi(62, 0),
        Instruction::dep_first(0, 0, DEP_DMA_ACT_LOAD, DEP_SRAM_REGION | DEP_DMA_ACT_LOAD),
    ]);
    patches.dma_load(src_ddr, insts.len());
    insts.push(Instruction::dma_2d(0, 46, 12, 12, 13, 45, 12, 8, 0));
    insts.extend([
        Instruction::sram_region(0x9, 0, 35, 0, 29, 41),
        Instruction::movi(54, SRAM_ACT_1A),
        Instruction::movi(56, len as u32),
        Instruction::movi(62, 0),
        Instruction::dep_first(
            0,
            0,
            DEP_SFU | DEP_DMA_ACT_LOAD,
            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
        ),
    ]);
    patches.dma_load(src_ddr, insts.len());
    insts.push(Instruction::dma_2d(0, 43, 12, 12, 13, 29, 12, 8, 0));

    // SFU: X region on channel 5, destination region on channel 7 for the SFU
    // unit (the P2-16c channels), record at FF48 line 0, W = 1, H = rows,
    // steps of one line, Y = destination with a step of one line.
    insts.extend([
        Instruction::sram_region(0x5, 0, 0, 0, 45, 41),
        Instruction::sram_region(0x7, 0, 44, 0, 29, 41),
        Instruction::movi(54, SRAM_ACT_2A),
        Instruction::movi(55, SRAM_ACT_1A),
        Instruction::movi(56, len as u32),
        Instruction::movi(57, len as u32),
        Instruction::movi(62, 0),
        Instruction::movi(63, ((rows as u32) << 16) | rows as u32),
        Instruction::dep_first(
            0,
            0,
            DEP_DMA_STORE | DEP_SFU,
            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD | DEP_SFU,
        ),
        Instruction::sfu_exec_10(exec_regs([0, 1, 24, 30, 29, 1, 1, 29, 1, 0]), op.flag()),
    ]);

    // u5: the destination rows back to DDR.
    insts.extend([
        Instruction::sram_region(0xe, 0, 37, 0, 29, 41),
        Instruction::movi(54, SRAM_ACT_1A),
        Instruction::movi(56, len as u32),
        Instruction::movi(62, 0),
        Instruction::dep_first(
            0,
            0,
            DEP_DMA_STORE,
            DEP_SRAM_REGION | DEP_DMA_STORE | DEP_SFU,
        ),
    ]);
    patches.dma_store(out_ddr, insts.len());
    insts.push(Instruction::dma_2d(5, 29, 12, 12, 13, 47, 12, 0, 8));
    Ok(p.finish(id))
}

/// Static operand check for the carriers: every address operand of the
/// operation's VEC or SFU word, over its whole byte span (r56 for the source,
/// r57 for the destination), lies inside one SRAM_08 region registered before
/// it, and is 64-byte aligned, except the byte-addressed destination of the
/// Kᵀ moves (flags 0x10 and 0x12). Registers are tracked through MOVI
/// and MOVI_PAIR in program order, which covers these straight-line programs.
pub fn check_exec_operands(n40: &n40c_container::N40File, flag: u8) -> Result<(), String> {
    let blob = n40.bundles[0]
        .blobs
        .iter()
        .find(|b| b.kind == n40c_container::BlobKind::Instructions)
        .ok_or("missing instruction stream")?;
    let mut r = [0u32; 64];
    r[1] = 1;
    let mut regions: Vec<(u32, u32)> = Vec::new();
    let mut checked = 0;
    // The operation's unit: SFU for the two-plane flags, VEC otherwise (the
    // engine init also issues an SFU word with flag 0x10, which is not ours).
    let unit = if matches!(flag, 0xe0 | 0xe8) {
        0x18..=0x1b
    } else {
        0x14..=0x17
    };
    for w in blob.data.as_chunks::<8>().0 {
        let lo = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
        let hi = u32::from_le_bytes([w[4], w[5], w[6], w[7]]);
        match hi >> 24 {
            0x20 => r[(hi & 0x3f) as usize] = lo,
            0x24 => {
                r[((hi >> 6) & 0x3f) as usize] = lo >> 16;
                r[(hi & 0x3f) as usize] = lo & 0xffff;
            }
            0x08 => {
                let addr = r[Instruction::new(hi, lo).sram_region_address_register()];
                let len = r[((lo >> 22) & 0x3f) as usize];
                regions.push((addr, len));
            }
            op if unit.contains(&op) && lo & 0xff == u32::from(flag) => {
                let word = (u64::from(hi) << 32) | u64::from(lo);
                let reg = |i: u32| r[((word >> (53 - 5 * i)) & 0x1f) as usize];
                let sfu = op >= 0x18;
                let mut operands = vec![
                    ("source", reg(3), true),
                    ("destination", reg(4), !matches!(flag, 0x10 | 0x12)),
                ];
                if sfu {
                    operands.push(("y", reg(7), true));
                }
                for (name, addr, aligned) in operands {
                    // The whole operand span must sit in one region: r56 is the
                    // source byte count and r57 the destination byte count (Y
                    // aliases the destination); a byte-addressed destination
                    // spans from its 64-byte line.
                    let start = if aligned { addr } else { addr & !63 };
                    let bytes = if name == "source" { r[56] } else { r[57] }.max(1);
                    if !regions.iter().any(|&(base, len)| {
                        start >= base && start.wrapping_add(bytes) <= base.wrapping_add(len)
                    }) {
                        return Err(format!(
                            "flag {flag:#04x}: {name} {addr:#x} (+{bytes:#x} bytes) not inside one SRAM_08 region"
                        ));
                    }
                    if aligned && addr % 64 != 0 {
                        return Err(format!(
                            "flag {flag:#04x}: {name} {addr:#x} not 64-byte aligned"
                        ));
                    }
                }
                checked += 1;
            }
            _ => {}
        }
    }
    if checked == 0 {
        return Err(format!("flag {flag:#04x}: no word with the flag"));
    }
    Ok(())
}

/// The N7 MaxPool program with its VEC source region registered on channel 1
/// instead of channel 0, the channel the Kᵀ moves use. Its expected output is
/// the N7 one.
pub fn n7_source_channel1(id: &str) -> Carrier {
    let (mut n40, input) = super::vec_probe::n7_negative_ties_program(id)?;
    let from = Instruction::sram_region(0x0, 0, 0, 0, 45, 41);
    let to = Instruction::sram_region(0x1, 0, 0, 0, 45, 41);
    let blob = n40.bundles[0]
        .blobs
        .iter_mut()
        .find(|b| b.kind == n40c_container::BlobKind::Instructions)
        .ok_or("missing instruction stream")?;
    let (from_bytes, to_bytes) = (from.to_le_bytes(), to.to_le_bytes());
    let sites: Vec<usize> = (0..blob.data.len() / 8)
        .filter(|&i| blob.data[8 * i..8 * i + 8] == from_bytes)
        .collect();
    if sites.len() != 1 {
        return Err(format!("{id}: {} channel-0 source regions", sites.len()));
    }
    blob.data[8 * sites[0]..8 * sites[0] + 8].copy_from_slice(&to_bytes);
    blob.recompute_checksum();
    Ok((n40, input))
}

/// q·Kᵀ carriers: (q rows, key dimension, q code amplitude, key amplitude).
/// Four rows hold two q heads of one KV head plus two padding rows. A key
/// dimension of 64 is one weight tile.
pub const QKT_VARIANTS: [(usize, usize, i32, i32); 2] = [(4, 64, 3_000, 60), (4, 64, 32_000, 127)];

/// q rows and a 64-position key block for a q·Kᵀ carrier: q is
/// `rows x dims` A16 codes, keys are `64 x dims` W8 values (position-major,
/// which is the GEMM weight order: one output channel per position).
pub fn qkt_operands(rows: usize, dims: usize, q_amp: i32, k_amp: i32) -> (Vec<i32>, Vec<i8>) {
    let mut state: u32 = 0x0a77_e000 ^ ((dims as u32) << 8) ^ q_amp as u32;
    let mut next = move |amp: i32| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((state >> 8) % (2 * amp as u32 + 1)) as i32 - amp
    };
    let q: Vec<i32> = (0..rows * dims)
        .map(|i| if i / dims >= 2 { 0 } else { next(q_amp) })
        .collect();
    let keys: Vec<i8> = (0..64 * dims).map(|_| next(k_amp) as i8).collect();
    (q, keys)
}

/// One q·Kᵀ carrier on the W8 x A16 -> O16 GEMM generator.
pub fn qkt_program(id: &str, rows: usize, dims: usize, q_amp: i32, k_amp: i32) -> Carrier {
    use crate::probes_a16::TileParamSpec;
    let (q, keys) = qkt_operands(rows, dims, q_amp, k_amp);
    let mut params = TileParamSpec::uniform(30);
    params.pm.fill(1);
    params.nm.fill(1);
    super::mac::GemmData {
        rows,
        k: dims,
        cols: 64,
        widths: super::mac::Widths { w: 8, a: 16, o: 16 },
        mode: CharMode::Single,
        input: super::mac::encode_input(rows, dims, 16, |r, c| q[r * dims + c]),
        weights: keys,
        params: params.encode(0),
    }
    .compile(id)
}

/// Loop counts of the row-max ladder.
pub const ROW_MAX_LADDER: &[usize] = &[1, 16, 64];

/// Cases for one operation, canary first.
pub(super) fn add_offload_vec_cases(op: OffloadVecOp, cases: &mut Vec<CharCase>) {
    if op == OffloadVecOp::RowMaxLadder {
        cases.push(
            CharCase::new(
                CharFamily::N7,
                "l38_h7_k37",
                CharMode::Single,
                ROW_MAX_LADDER,
                json!({"operation": "l38", "vec_flag": "0x38", "rows": 7, "lanes": 37,
                       "ff48_line2": 0, "load_store_per_iteration": true,
                       "unproven_rule": "VEC 0x38 in a counted loop; timing ladder"}),
                |id, count| row_max_program_n(id, 7, 37, 0, count),
            )
            .without_output(),
        );
        return;
    }
    if op == OffloadVecOp::QkT {
        for (rows, dims, q_amp, k_amp) in QKT_VARIANTS {
            cases.push(CharCase::new(
                CharFamily::N11,
                format!("qkt_m{rows}_k{dims}_q{q_amp}_k{k_amp}"),
                CharMode::Single,
                &[1],
                json!({"operation": "qkt", "rows": rows, "dims": dims, "positions": 64,
                       "q_amplitude": q_amp, "key_amplitude": k_amp,
                       "widths": "W8 x A16 -> O16", "params": "uniform b496 30, gain 1"}),
                move |id, _| qkt_program(id, rows, dims, q_amp, k_amp),
            ));
        }
        return;
    }
    if matches!(op, OffloadVecOp::KtInsert | OffloadVecOp::KtNewTile) {
        cases.push(CharCase::new(
            CharFamily::N7,
            format!("{}_ch1_maxpool", op.label()),
            CharMode::Single,
            &[1],
            json!({"operation": "maxpool", "role": "channel canary",
                   "change": "N7 maxpool with its VEC source region on SRAM_08 channel 1"}),
            |id, _| n7_source_channel1(id),
        ));
    }
    if matches!(op, OffloadVecOp::E0Rows | OffloadVecOp::E8Rows) {
        for (rows, record) in SFU_ROWS_VARIANTS {
            cases.push(
                CharCase::new(
                    CharFamily::N7,
                    format!("{}_h{rows}_{record}", op.label()),
                    CharMode::Single,
                    &[1],
                    json!({"operation": op.label(), "sfu_flag": format!("{:#04x}", op.flag()),
                           "rows": rows, "record": record, "record_line": 0,
                           "r63": format!("{:#x}", ((rows as u32) << 16) | rows as u32),
                           "unproven_rule": "multi-row SFU diagnostic carrier; readback only"}),
                    move |id, _| sfu_rows_program(id, op, rows, record),
                )
                .without_output(),
            );
        }
        return;
    }
    if op == OffloadVecOp::RowMax {
        for (rows, lanes, line2) in ROW_MAX_VARIANTS {
            cases.push(
                CharCase::new(
                    CharFamily::N7,
                    format!("v38_h{rows}_k{lanes}_l{line2:02x}"),
                    CharMode::Single,
                    &[1],
                    json!({"operation": "v38", "vec_flag": "0x38", "rows": rows, "lanes": lanes,
                           "ff48_line2": line2, "header": "0x3000", "pad": "0x2000",
                           "kernel": format!("{:#010x}", ((lanes as u32) << 24) | 0x1_0000),
                           "r63": format!("{:#x}", ((rows as u32) << 16) | rows as u32),
                           "unproven_rule": "VEC 0x38 diagnostic carrier; readback only"}),
                    move |id, _| row_max_program(id, rows, lanes, line2),
                )
                .without_output(),
            );
        }
        return;
    }
    for &(column, rows, pattern) in op.variants() {
        cases.push(
            CharCase::new(
                CharFamily::N7,
                format!("{}_c{column}_h{rows}_{}", op.label(), pattern.label()),
                CharMode::Single,
                &[1],
                json!({"operation": op.label(), "vec_flag": format!("{:#04x}", op.flag()),
                       "column": column, "rows": rows, "tile": pattern.label(),
                       "width": 64, "step_bytes": 64,
                       "unproven_rule": "VEC K^T move diagnostic carrier; readback only"}),
                move |id, _| kt_program(id, op, column, rows, &pattern.tile()),
            )
            .without_output(),
        );
    }
}

/// Loops of one attention VEC word. The loads and the store are outside the loop.
pub(super) fn add_vec_loop_cases(cases: &mut Vec<CharCase>) {
    use OffloadVecOp::{KtInsert, KtNewTile};
    let short: &[usize] = &[1, 256, 1024];
    let geometries: [(_, _, _, &[usize]); 6] = [
        (KtInsert, 1, 1, short),
        (KtInsert, 63, 1, short),
        (KtInsert, 40, 2, short),
        (KtNewTile, 0, 1, short),
        (KtNewTile, 0, 17, &[1, 64, 256]),
        (KtNewTile, 0, 64, &[1, 32, 128]),
    ];
    for (op, column, rows, loops) in geometries {
        cases.push(CharCase::new(
            CharFamily::N7,
            format!("arch_{}_c{column}_h{rows}", op.label()),
            CharMode::Single,
            loops,
            json!({"operation": op.label(), "vec_flag": format!("{:#04x}", op.flag()),
                   "rows": rows, "column": column, "load_store_per_iteration": false}),
            move |id, count| {
                kt_program_n(id, op, column, rows, &TilePattern::Counter.tile(), count)
            },
        ));
    }
    for lanes in [1, 17, 64] {
        cases.push(CharCase::new(
            CharFamily::N7,
            format!("arch_v38_h7_k{lanes}"),
            CharMode::Single,
            short,
            json!({"operation": "v38", "vec_flag": "0x38", "rows": 7, "lanes": lanes,
                   "load_store_per_iteration": false}),
            move |id, count| row_max_loops(id, 7, lanes, 0, 0, count),
        ));
    }
}
