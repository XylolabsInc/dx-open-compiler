// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Copies, transposes, walks and loads in the layouts of large DX-COM graphs.

use super::*;

/// `n` units, each filled with its number plus `first`.
fn numbered(n: usize, first: u8) -> Vec<u8> {
    (0..n).flat_map(|i| [first + i as u8; UNIT]).collect()
}

/// `n` units of 16 equal values each, counted from 0.
fn values16(n: usize) -> Vec<u8> {
    (0..n).flat_map(|i| (i as f32).to_le_bytes().repeat(16)).collect()
}

fn decode_wide(cmd: &mut Command) -> Result<Step> {
    decode_alone(0, cmd.seal(), None, &Limits::of_one(Kind::F32, 0, None, 64 * UNIT, 0))
}

fn decode_walk(cmd: &mut Command) -> Result<Step> {
    decode(0, cmd.seal(), None, &Limits::of_one(Kind::F32, 0, None, 64 * UNIT, 0))
}

fn copy_command(units: u32, fields: &[(usize, u32)]) -> Command {
    let mut cmd = command(&[
        (0, 0x808),
        (1, 0x2040_2000),
        (13, 0x88),
        (14, 127),
        (15, 0xffff_ff80),
        (17, ONE),
        (83, 1),
        (85, units << 16 | units),
        (86, units << 16 | 1),
        (87, units << 16),
        (92, 0x8001_0004),
        (94, 0x40_0000),
        (102, 0x41_0000),
        (116, units),
        (120, 0x3f01_3f00),
        (125, 5),
        (177, 0x8001_0000),
        (179, 0x40_0000),
        (187, 0x41_0000),
    ]);
    for &(word, value) in fields {
        cmd.set(word, value);
    }
    cmd
}

#[test]
fn plain_copies_start_inside_their_banks() {
    let mut cmd = copy_command(9, &[(84, 0x10), (104, 9)]);
    let step = decoded(&mut cmd).unwrap();
    assert_eq!(step.writes(), [(OUT + 9 * UNIT, 9 * UNIT)]);
    rejects(&cmd, &[(85, 0x9_0008)], 85, "expected 0x90001");
    rejects_words(
        &cmd,
        &[
            (103, 1, "unsupported value"),
            (104, (SRAM_BYTES - OUT) as u32 / UNIT as u32 - 8, "SRAM"),
            (120, 0x3f00_3f00, "copy operands overlap"),
            (125, 3, "unsupported value"),
        ],
    );
    let mut m = machine();
    m.write_sram(0, &numbered(32, 0), Kind::I8);
    m.run(&step).unwrap();
    assert_eq!(m.sram.read(OUT + 9 * UNIT, 9 * UNIT, Kind::I8).unwrap(), numbered(9, 16));

    // FP32 units, one at a time or as whole rows
    for (units, fields) in [
        (1, [(86, 32 << 16 | 1), (87, 32 << 16), (114, 32), (115, 1), (116, 32 << 16 | 1)]),
        (8, [(86, 8 << 16 | 1), (87, 8 << 16), (114, 1), (115, 8), (116, 8 << 16 | 8)]),
        (8, [(86, 8 << 16 | 1), (87, 8 << 16), (114, 1), (115, 8), (116, 1 << 16 | 8)]),
        (8, [(86, 8 << 16 | 1), (87, 8 << 16), (114, 1), (115, 8), (116, 12 << 16 | 8)]),
    ] {
        let mut cmd = copy_command(units, &[(113, 0x4000_0001), (84, 2), (103, 2), (104, 2)]);
        for (word, value) in fields {
            cmd.set(word, value);
        }
        let step = decoded(&mut cmd).unwrap();
        let mut m = machine();
        m.write_sram(0, &values16(16), Kind::F32);
        m.run(&step).unwrap();
        let bytes = units as usize * UNIT;
        assert_eq!(m.sram.read(OUT + 2 * UNIT, bytes, Kind::F32).unwrap(), &values16(16)[2 * UNIT..][..bytes]);
        cmd.set(115, 3);
        assert!(decoded(&mut cmd).is_err());
    }
}

#[test]
fn columns_of_whole_units_gather_into_blocks() {
    // two rows of three pixels with two units each
    let mut cmd = copy_command(
        12,
        &[(85, 12 << 16 | 2), (86, 6 << 16 | 2), (87, 2 << 16), (113, 0x4000_0001), (114, 6), (115, 2), (116, 1 << 16 | 12), (125, 1)],
    );
    let step = decoded(&mut cmd).unwrap();
    rejects_words(&cmd, &[(87, 1 << 16, "expected"), (114, 5, "expected 0x6"), (115, 3, "expected 0x2"), (116, 12, "expected")]);
    rejects(&cmd, &[(86, 5 << 16 | 2)], 85, "invalid copy length");
    rejects(&cmd, &[(86, 3 << 16 | 4)], 86, "copied columns");
    let mut m = machine();
    m.write_sram(0, &numbered(12, 0), Kind::I8);
    m.run(&step).unwrap();
    let want = [0, 6, 2, 8, 4, 10, 1, 7, 3, 9, 5, 11].map(|unit| [unit; UNIT]).concat();
    assert_eq!(m.sram.read(OUT, 12 * UNIT, Kind::I8).unwrap(), want);
}

#[test]
fn a_vector_copy_can_name_one_row_or_one_column() {
    for (row, layout) in [(8, [(114, 1), (115, 8), (116, 1 << 16 | 8)]), (1, [(114, 8), (115, 1), (116, 1 << 16 | 8)])] {
        let mut cmd = vector_command(
            8,
            &[
                (0, 0x2020),
                (1, 0x4000_0000),
                (13, 0x80),
                (17, ONE),
                (83, 1),
                (85, 8 << 16 | row),
                (86, row << 16 | (8 / row)),
                (87, 8 << 16),
                (113, 0x4000_0001),
                (118, 4),
                (120, 0x3f01_3f00),
                (125, 5),
            ],
        );
        for (word, value) in layout {
            cmd.set(word, value);
        }
        let step = decoded(&mut cmd).unwrap();
        rejects_words(&cmd, &[(17, 2.0f32.to_bits(), "expected"), (125, 1, "expected 0x5"), (120, 0x3f00_3f00, "copy operands overlap")]);
        for word in [114, 115, 116] {
            let mut wrong = cmd.clone();
            wrong.set(word, cmd.get(word) + 1);
            assert!(decoded(&mut wrong).is_err());
        }
        let mut m = machine();
        m.write_sram(0, &values16(8), Kind::F32);
        m.run(&step).unwrap();
        assert_eq!(m.sram.read(OUT, 8 * UNIT, Kind::F32).unwrap(), values16(8));
        if row == 8 {
            // a load of nine units, of which the copy takes eight
            for (word, value) in [(86, 9 << 16 | 1), (87, 9 << 16), (134, 0xC001_0009), (135, 9), (137, 9), (138, BASE)] {
                cmd.set(word, value);
            }
            let step = decode_wide(&mut cmd).unwrap();
            m.output = Memory::new(9 * UNIT).unwrap();
            m.output.write(0, &values16(9), Kind::F32);
            m.run(&step).unwrap();
            assert_eq!(m.sram.read(OUT, 8 * UNIT, Kind::F32).unwrap(), values16(8));
            for units in [7, 10] {
                for (word, value) in [(134, 0xC001_0000 | units), (135, units), (137, units)] {
                    cmd.set(word, value);
                }
                assert!(matches!(decode_wide(&mut cmd), Err(Error::Command { word: 134, .. })));
            }
            // a row of four units cannot supply eight
            for (word, value) in [(86, 4 << 16 | 1), (134, 0xC001_0004), (135, 4), (137, 4)] {
                cmd.set(word, value);
            }
            assert!(decode_wide(&mut cmd).is_err());
        }
    }
}

#[test]
fn fp32_transposes_take_several_matrices() {
    let transpose = |rows: u32, last: u32, columns: u32| {
        command(&[
            (0, 0x2008),
            (1, 0x2000_0000),
            (4, 0x8000_0000),
            (5, rows << 16),
            (6, last << 24 | 2 << 16),
            (92, 0x8001_0008),
            (94, 0x40_0000),
            (102, 0x41_0000),
            (113, 0x2000_0010),
            (114, columns),
            (118, 4),
            (120, 0x3f01_3f00),
            (125, 5),
            (177, 0x8001_0000),
            (179, 0x40_0000),
            (187, 0x41_0000),
        ])
    };
    // two rows of 16 values to 32 units, and back
    let mut spread = transpose(1, 0x20, 16);
    let step = decoded(&mut spread).unwrap();
    assert_eq!(step.writes(), [(OUT, 32 * UNIT)]);
    let row: Vec<_> = (0..32).flat_map(|i| (i as f32).to_le_bytes()).collect();
    let mut m = machine();
    m.write_sram(0, &row, Kind::F32);
    m.run(&step).unwrap();
    let mut gather = transpose(16, 2, 1);
    gather.set(120, 0x3f02_3f01);
    let step = decoded(&mut gather).unwrap();
    rejects_words(&gather, &[(6, 0x0402_0000, "expected 0x20020000"), (6, 0, "invalid transpose group count")]);
    m.run(&step).unwrap();
    assert_eq!(m.sram.read(2 * BANK_BYTES, 2 * UNIT, Kind::F32).unwrap(), row);
}

#[test]
fn quantizers_can_keep_pixels_together() {
    let mut cmd = vector_command(
        4,
        &[
            (0, 0x820),
            (1, 0x4040_2000),
            (13, 0x60_0088),
            (14, 127),
            (15, 0xffff_ff80),
            (17, ONE),
            (83, 128),
            (85, 0x10_0000),
            (94, 0x80_0080),
            (95, 0x2_0001),
            (96, 2),
            (97, 0x80_0002),
            (98, 0x1_0000),
            (101, 0x21),
            (104, 3),
            (113, 1),
            (116, 4),
            (118, 0x1e00),
            (119, 0x4000_0001),
            (120, 0x3f01_3f00),
            (125, 5),
        ],
    );
    let step = decoded(&mut cmd).unwrap();
    assert_eq!(step.writes(), [(OUT + 3 * UNIT, 4 * UNIT)]);
    rejects_words(
        &cmd,
        &[
            (1, 0x4000_0000, "expected 0x40402000"),
            (83, 129, "conversion PE dimensions"),
            (85, 0x10_0004, "expected"),
            (116, 5, "expected 0x4"),
        ],
    );
    rejects(&cmd, &[(113, 0x2000_0000)], 83, "conversion PE dimensions");
    let mut m = machine();
    let x: Vec<_> = (0..4).flat_map(|i| (i as f32).to_le_bytes().repeat(LANES)).collect();
    m.write_sram(0, &x, Kind::F32);
    m.run(&step).unwrap();
    assert_eq!(m.sram.read(OUT + 3 * UNIT, 4 * UNIT, Kind::I8).unwrap(), numbered(4, 0));
    // one block of 64 channels names the mode of plain values
    for (word, value) in [(1, 0x4000_0000), (94, 0x40_0040), (97, 0x40_0002), (85, 0x8_0000), (116, 2), (201, 2)] {
        cmd.set(word, value);
    }
    let step = decoded(&mut cmd).unwrap();
    rejects_words(&cmd, &[(1, 0x4040_2000, "expected 0x40000000")]);
    m.run(&step).unwrap();
    assert_eq!(m.sram.read(OUT + 3 * UNIT, 2 * UNIT, Kind::I8).unwrap(), numbered(2, 0));
}

#[test]
fn an_fp32_layer_can_scale_without_biases() {
    let mut cmd = command(&[
        (0, 0x2008),
        (1, 0x2000_0000),
        (13, 0x280),
        (83, 0x40),
        (92, 0x8101_0100),
        (93, 0x400_0000),
        (94, 0x40_0040),
        (95, 0x1_0001),
        (96, 1),
        (97, 0x40_0001),
        (98, 0x1_0040),
        (99, 0x40_0840),
        (101, 0x21),
        (102, 0x41_0000),
        (113, 0x4000_0004),
        (114, 4),
        (115, 4),
        (116, 0x4_0004),
        (118, 0x1e04),
        (119, 0x4000_0001),
        (120, 0x3f02_0100),
        (125, 0x41),
        (130, 0x4001),
        (131, 0x40_0040),
        (133, BASE + 0x800),
        (144, 0x2002_0000),
        (145, 0x1000_4000),
        (146, 64),
        (147, 0x800_0000),
        (177, 0x8001_0000),
        (179, 0x40_0000),
        (187, 0x41_0000),
    ]);
    let step = decoded(&mut cmd).unwrap();
    rejects_words(
        &cmd,
        &[
            (144, 0x2002_4004, "expected 0x20020000"),
            (145, 0x1100_4000, "segment count"),
            (145, 0x1000_4004, "stride"),
            (145, 0x1000_3000, "stride"),
            (148, 1, "without a bias load"),
            (149, 0x0c00_0000, "expected 0x0"),
        ],
    );
    rejects(&cmd, &[(13, 0x1_0280)], 144, "expected");
    let mut weights = vec![0; 68 * UNIT];
    for i in 0..LANES {
        weights[i * LANES + i] = 2;
        weights[64 * UNIT + 4 * i..][..4].copy_from_slice(&0.5f32.to_le_bytes());
    }
    let mut m = machine();
    m.weights = &weights;
    m.prefix[0].fill(Some(Coefficient::loaded(3.0, 100.0, 9)));
    m.write_sram(0, &(0..64).collect::<Vec<u8>>(), Kind::I8);
    m.run(&step).unwrap();
    let out = m.sram.read(2 * BANK_BYTES, 4 * UNIT, Kind::F32).unwrap();
    assert_eq!([1, 7, 63].map(|i| f32_at(out, i)), [1.0, 7.0, 63.0]);
    // no recording shows a lane past the weights of such a layer
    for (word, value) in [(125, 0x1041), (131, 0x20_0020), (144, 0x2001_0000), (145, 0x1000_2000)] {
        cmd.set(word, value);
    }
    let partial = decoded(&mut cmd).unwrap();
    // The card uses the room of a whole group. From the end of bank 1 it reaches bank 2, the result's.
    let program =
        |cmd: &Command| crate::Program::decode(&dxcc_command::encode(&mut [cmd.clone()], true), crate::InputKind::F32, 512, 512, 8192);
    program(cmd.seal()).unwrap();
    let mut wide = cmd.clone();
    wide.set(133, BASE + 0x800 + 0x7e0);
    let error = program(wide.seal()).unwrap_err().to_string();
    assert!(error.contains("command 0, word 120: PE0 partial weight group reaches bank 2"), "{error}");
    let mut other = machine();
    other.weights = &weights;
    other.prefix[0].fill(Some(Coefficient::loaded(3.0, 100.0, 9)));
    other.write_sram(0, &[1; 64], Kind::I8);
    other.run(&partial).unwrap();
    let out = other.sram.read(2 * BANK_BYTES, 4 * UNIT, Kind::F32).unwrap();
    assert!(!f32_at(out, 31).is_nan() && (32..64).all(|i| f32_at(out, i).is_nan()));
    // the biases in scale memory stay
    assert_eq!(m.prefix[0][5], Some(Coefficient { scale: 0.5, layer: 0, bias: Some((100.0, 9)) }));
}

#[test]
fn constants_that_go_to_output_are_fp32() {
    let mut fetch = command(&[(120, NONE), (125, 0x40), (130, 0x4001), (131, 0x2_0002), (133, BASE + 6)]);
    let mut store =
        command(&[(0, 0x2000), (2, 1), (94, 0x40_0000), (120, NONE), (125, 2), (139, 0x4001_0002), (140, 2), (142, 2), (143, BASE + 6)]);
    assert!(decoded_before(&mut fetch, Some(store.seal())).unwrap().fetches[0].float);
    for (word, value) in [(0, 0x800), (139, 0x4001_0001), (143, BASE + 7)] {
        let mut other = store.clone();
        other.set(word, value);
        assert!(!decoded_before(&mut fetch, Some(other.seal())).unwrap().fetches[0].float);
    }
}

/// DX-COM's depthwise 3x3 filter with stride 2 and the global average behind it, on 4x8 pixels. Each PE has
/// half of the channels, and PE1 finds its half inside the whole image.
#[test]
fn a_depthwise_filter_rounds_and_clips_each_pixel_before_its_average() {
    let mut cmd = command(&[(0, 0x808), (1, 0x22c0_2100), (10, 0x4000_0000), (11, 8), (12, 1 << 21), (13, 0x1_038e)]);
    cmd.set(14, 127);
    cmd.set(15, 0xffff_ff80);
    for (b, source, bank) in [(0, 0, BASE + 0x800), (85, 9, BASE + 0x1000)] {
        for (word, value) in [
            (83, 512),
            (92, 0x8001_0101),
            (93, 1 << 26 | 7),
            (94, 0x80_0040),
            (95, 0x2_0004),
            (96, 8),
            (97, 0x40_0004),
            (98, 0x8_0040),
            (99, 0x1_18c0),
            (100, 0x0004_0040),
            (101, 0x42),
            (102, 0x41_0000),
            (113, 0x2000_0000),
            (116, 1),
            (118, 0x1e00),
            (119, 0x1000_0001),
            (125, 0x45),
            (130, 0x4001),
            (131, 0x9_0009),
            (132, source),
            (133, bank),
        ] {
            cmd.set(word + b, value);
        }
    }
    cmd.set(120, 0x3f04_0100);
    cmd.set(205, 0x3f05_0200);
    cmd.set(188, 32);
    let step = decoded(&mut cmd).unwrap();
    assert_eq!(step.kind, "convolution-global-average");
    rejects_words(
        &cmd,
        &[
            (1, 0x2000_0900, "unsupported convolution before a global average"),
            (1, 0x2060_2100, "unsupported value"),
            (188, 16, "input offset"),
            (188, 64, "input offset"),
        ],
    );

    // the filter adds 2x2 pixels; it starts at the upper left, so the padding only meets zero weights
    let weights: Vec<u8> = (0..18).flat_map(|i| [u8::from(matches!(i % 9, 0 | 1 | 3 | 4)); UNIT]).collect();
    let mut m = machine();
    m.weights = &weights;
    m.prefix[0].fill(Some(Coefficient::loaded(1.0, 0.0, 0)));
    m.prefix[1].fill(Some(Coefficient::loaded(0.2, 0.0, 0)));
    // PE0: one window adds up to 508, which clips to 127, and seven to 0. PE1: four windows of 0.6 and four of -0.4
    let one = |p: usize| if matches!(p, 0 | 1 | 8 | 9) { 127 } else { 0 };
    let two = |p: usize| {
        if p / 8 % 2 == 1 || p % 2 == 1 {
            0
        } else if p % 8 < 4 {
            3
        } else {
            -2i8
        }
    };
    let image: Vec<u8> = (0..32).flat_map(|p| [one(p) as u8; UNIT]).chain((0..32).flat_map(|p| [two(p) as u8; UNIT])).collect();
    m.write_sram(0, &image, Kind::I8);
    m.run(&step).unwrap();
    // 127 / 8 = 15.9, not 508 / 8. The codes 1 and 0 average to 0.5 and round away from zero; the mean of 0.6 and -0.4 is 0.1
    assert_eq!(m.sram.read(4 * BANK_BYTES, UNIT, Kind::I8).unwrap(), [16; UNIT]);
    assert_eq!(m.sram.read(5 * BANK_BYTES, UNIT, Kind::I8).unwrap(), [1; UNIT]);
}

#[test]
fn a_sum_repeats_a_loaded_row_over_a_walk() {
    // three rows of two units plus one row; the result keeps a gap of one unit behind each row
    let mut cmd = vector_command(
        6,
        &[
            (0, 0x2020),
            (1, 0x4040_2000),
            (13, 0x6080),
            (17, ONE),
            (21, ONE),
            (83, 1),
            (84, 1),
            (85, 6 << 16 | 2),
            (86, 3 << 16 | 3),
            (87, 1),
            (88, 2 << 16),
            (89, 3 << 16),
            (113, 0x2000_0002),
            (114, 3),
            (115, 3),
            (116, 6),
            (118, 4),
            (120, 0x0201_3f00),
            (125, 1),
            (134, 0xC001_0002),
            (135, 2),
            (137, 2),
            (138, BASE + 0x1000),
        ],
    );
    let step = decode_walk(&mut cmd).unwrap();
    assert_eq!(step.kind, "walk-add");
    for (word, value) in [
        (85, 5 << 16 | 2),
        (87, 0),
        (88, 4 << 16),
        (89, 2 << 16),
        (113, 0x5000_0002),
        (114, 1), // rows of the result overlap
        (115, 2),
        (116, 8),
        (120, 0x0200_3f00),
        (134, 0xC001_0001),
        (138, BASE + 0x1002),
        (19, ONE),
    ] {
        let mut wrong = cmd.clone();
        wrong.set(word, value);
        assert!(decode_walk(&mut wrong).is_err(), "word {word} = {value:#x}");
    }
    let mut m = machine();
    m.output = Memory::new(2 * UNIT).unwrap();
    m.output.write(0, &[100f32, 200.0].map(|v| v.to_le_bytes().repeat(16)).concat(), Kind::F32);
    m.write_sram(0, &values16(16), Kind::F32);
    m.run(&step).unwrap();
    let out = m.sram.read(OUT, 9 * UNIT, Kind::F32).unwrap();
    assert_eq!([0, 1, 3, 4, 6, 7].map(|u| f32_at(out, 16 * u)), [101.0, 202.0, 104.0, 205.0, 107.0, 208.0]);
    assert!([2, 5, 8].iter().all(|&gap| f32_at(out, 16 * gap).is_nan()));
}

#[test]
fn loop_fallback_does_not_mask_elementwise_flags() {
    let fields = [
        (0, 0x2020),
        (1, 0x4040_2000),
        (17, ONE),
        (83, 1),
        (85, 0x1_0001),
        (86, 0x1_0001),
        (116, 1),
        (118, 4),
        (120, 0x3f01_3f00),
        (125, 1),
    ];
    assert_eq!(decode_walk(&mut vector_command(1, &fields)).unwrap().kind, "walk-scale");
    for op in [0xDEAD_0000, 0x88] {
        let mut cmd = vector_command(1, &fields);
        cmd.set(13, op);
        assert!(decode_walk(&mut cmd).is_err(), "operation {op:#x}");
    }
}

#[test]
fn a_walk_load_cannot_overwrite_the_other_operand() {
    let mut cmd = vector_command(
        1,
        &[
            (0, 0x2020),
            (1, 0x4040_2000),
            (13, 0x6080),
            (17, ONE),
            (21, ONE),
            (83, 1),
            (85, 0x1_0001),
            (86, 0x1_0001),
            (87, 1),
            (88, 0x1_0800),
            (89, 0x1_0000),
            (116, 1),
            (118, 4),
            (120, 0x0002_3f01),
            (125, 1),
            (134, 0xC001_0801),
            (135, 0x801),
            (137, 0x801),
            (138, BASE),
        ],
    );
    let limits = Limits::of_one(Kind::F32, 0, None, 0x801 * UNIT, 0);
    cmd.set(134, 0xC001_0800);
    cmd.set(135, 0x800);
    cmd.set(137, 0x800);
    assert_eq!(decode(0, cmd.seal(), None, &limits).unwrap().kind, "walk-add");
    cmd.set(134, 0xC001_0801);
    cmd.set(135, 0x801);
    cmd.set(137, 0x801);
    // The main load brings the second operand from bank 0 and overwrites the first operand.
    assert!(decode(0, cmd.seal(), None, &limits).is_err());
}

#[test]
fn a_walk_cannot_pad_over_a_resident_tensor_or_weight_tile() {
    let mut cmd = vector_command(
        2,
        &[
            (0, 0x2020),
            (1, 0x4040_2000),
            (13, 0x80),
            (17, ONE),
            (83, 1),
            (85, 0x2_0001),
            (86, 0x1_0002),
            (113, 0x2000_0001),
            (114, 2),
            (115, 2),
            (116, 2),
            (118, 4),
            (120, 0x3f01_3f00),
            (125, 1),
        ],
    );
    let step = decode_walk(&mut cmd).unwrap();
    let mut store = command(&[(0, 0x800), (120, NONE), (139, 0x4001_0003), (140, 3), (142, 3), (143, BASE + 0x800)]);
    let store = decoded(&mut store).unwrap();
    for kind in [Kind::I8, Kind::Weight] {
        let mut m = machine();
        m.output = Memory::new(3 * UNIT).unwrap();
        m.write_sram(0, &values16(2), Kind::F32);
        m.write_sram(OUT + UNIT, &[23; UNIT], kind);
        m.run(&step).unwrap();
        assert!(m.run(&store).is_err(), "{kind:?}");
        assert_eq!(m.sram.read(OUT + UNIT, UNIT, kind).unwrap(), [23; UNIT]);
    }
}

#[test]
fn a_flat_store_carries_the_recorded_fp32_padding_as_unknown() {
    let rows = 0x40a;
    let mut cmd = vector_command(
        rows,
        &[
            (0, 0x2020),
            (1, 0x4000_0000),
            (13, 0x80),
            (17, ONE),
            (85, rows << 16),
            (113, 0x2000_0001),
            (114, 4),
            (116, rows),
            (118, 4),
            (120, 0x3f01_3f00),
            (125, 1),
        ],
    );
    let extent = 4 * rows;
    let mut store = command(&[
        (0, 0x2000),
        (2, 1),
        (120, NONE),
        (125, 2),
        (139, 0x4001_0000 | extent),
        (140, extent),
        (142, extent),
        (143, BASE + 0x800),
    ]);
    let bytes = extent as usize * UNIT;
    let limits = Limits::of_one(Kind::F32, 0, None, bytes, 0);
    let step = decode(0, cmd.seal(), None, &limits).unwrap();
    let store = decode(1, store.seal(), None, &limits).unwrap();
    let mut m = machine();
    m.output = Memory::new(bytes).unwrap();
    m.write_sram(0, &2.0f32.to_le_bytes().repeat(rows as usize * UNIT / 4), Kind::F32);
    m.write_sram(OUT + UNIT, &[23; UNIT], Kind::Weight);
    m.run(&step).unwrap();
    m.run(&store).unwrap();
    assert_eq!(m.sram.read(OUT + UNIT, UNIT, Kind::Weight).unwrap(), [23; UNIT]);
    assert!(m.output.known_word(0));
    assert!(!m.output.known_word(UNIT));
    assert!(m.output.known_word(4 * UNIT));
}

#[test]
fn an_input_prefetch_checks_and_marks_its_padded_sram_block() {
    let units = SRAM_BYTES as u32 / UNIT as u32;
    let mut cmd = command(&[(120, NONE), (205, NONE), (134, 0x4001_0001), (135, 1), (137, 64), (138, BASE + units - 1)]);
    let limits = Limits::of_one(Kind::F32, UNIT, None, 0, 0);
    assert!(decode(0, cmd.seal(), None, &limits).is_err());
    cmd.set(138, BASE + units - 64);
    let step = decode(0, cmd.seal(), None, &limits).unwrap();
    let mut m = machine();
    m.input = Memory::new(UNIT).unwrap();
    m.input.write(0, &2.0f32.to_le_bytes().repeat(16), Kind::F32);
    m.run(&step).unwrap();
    assert!(m.sram.known_word(SRAM_BYTES - 64 * UNIT));
    assert!(!m.sram.known_word(SRAM_BYTES - 63 * UNIT));
}

#[test]
fn a_code_table_reads_scaled_values() {
    let mut cmd = copy_command(2, &[(13, 0x1088), (17, 2.0f32.to_bits()), (18, ONE), (83, 64), (85, 2 << 16), (86, 0), (87, 0)]);
    for (word, value) in [
        (94, 0x80_0080),
        (95, 0x1_0001),
        (96, 1),
        (97, 0x80_0001),
        (98, 0x1_0000),
        (101, 0x21),
        (113, 0x2000_0000),
        (118, 0x1e00),
        (119, 0x4000_0001),
    ] {
        cmd.set(word, value);
    }
    // the identity below 0 and three times the value from there
    for i in 0..15 {
        cmd.set_f32(24 + i, if i < 7 { i as f32 - 7.0 } else { i as f32 * 100.0 - 700.0 });
    }
    for i in 0..16 {
        cmd.set_f32(39 + i, if i < 8 { 1.0 } else { 3.0 });
    }
    let step = decoded(&mut cmd).unwrap();
    let mut m = machine();
    m.write_sram(0, &[[5u8; UNIT], [(-9i8) as u8; UNIT]].concat(), Kind::I8);
    m.run(&step).unwrap();
    // 5 * 2 + 1 = 11, times 3; -9 * 2 + 1 = -17
    assert_eq!(m.sram.read(OUT, 2 * UNIT, Kind::I8).unwrap(), [[33u8; UNIT], [(-17i8) as u8; UNIT]].concat());
    cmd.set(1, 0x2040_0000);
    assert!(decoded(&mut cmd).is_err());
}

#[test]
fn a_copy_reads_shared_units_twice() {
    let mut cmd = command(&[(120, NONE), (134, 0xD002_0003), (135, 2), (136, BASE + 4), (137, 5), (138, BASE + 0x800)]);
    let step = decoded(&mut cmd).unwrap();
    rejects(&cmd, &[(134, 0xD003_0003)], 135, "overlap");
    let mut m = machine();
    m.write_sram(0, &numbered(16, 0), Kind::I8);
    m.run(&step).unwrap();
    let got = |unit: usize| m.sram.read(OUT + unit * UNIT, 3 * UNIT, Kind::I8).unwrap().to_vec();
    assert_eq!((got(0), got(5)), (numbered(3, 4), numbered(3, 6)));
}

#[test]
fn a_reduction_loads_rows_before_computing() {
    let mut cmd = command(&[
        (0, 0x2020),
        (1, 0x4080_2000),
        (92, 0x8001_000a),
        (94, 0x40_0000),
        (102, 0x41_0000),
        (116, 1),
        (118, 4),
        (120, 0x3f01_3f00),
        (121, 0x0500_0901),
        (122, 0x0001_0001),
        (125, 1),
        (134, 0xc001_0001),
        (135, 1),
        (137, 1),
        (138, BASE),
        (177, 0x8001_0000),
        (179, 0x40_0000),
        (187, 0x41_0000),
    ]);
    let step = decoded(&mut cmd).unwrap();
    assert_eq!(step.loads.len(), 1);
    let mut m = machine();
    m.output = Memory::new(UNIT).unwrap();
    let row: Vec<u8> = (1..=16).flat_map(|x| (x as f32).to_le_bytes()).collect();
    m.output.write(0, &row, Kind::F32);
    m.run(&step).unwrap();
    assert_eq!(f32_at(m.sram.read(BANK_BYTES, UNIT, Kind::F32).unwrap(), 0), 9.0);
}

#[test]
fn an_fp32_transpose_turns_a_whole_matrix() {
    let mut cmd = command(&[
        (0, 0x2008),
        (1, 0x2000_0000),
        (4, 0x8000_0000),
        (5, 2 << 16),
        (6, 0x0601_0000),
        (92, 0x8001_0008),
        (94, 0x40_0000),
        (102, 0x41_0000),
        (113, 0x2000_0010),
        (114, 3),
        (118, 4),
        (120, 0x3f01_3f00),
        (125, 5),
        (177, 0x8001_0000),
        (179, 0x40_0000),
        (187, 0x41_0000),
    ]);
    let step = decoded(&mut cmd).unwrap();
    let mut m = machine();
    let x: Vec<_> = (0..32).flat_map(|i| (i as f32).to_le_bytes()).collect();
    m.write_sram(0, &x, Kind::F32);
    m.run(&step).unwrap();
    let out = m.sram.read(OUT, 3 * UNIT, Kind::F32).unwrap();
    for column in 0..3 {
        assert_eq!([0, 1].map(|row| f32_at(out, 16 * column + row)), [column as f32, 16.0 + column as f32]);
        assert!((2..16).all(|lane| f32_at(out, 16 * column + lane).is_nan()));
    }
}
