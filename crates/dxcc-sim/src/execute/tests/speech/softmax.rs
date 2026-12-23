// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::*;
use crate::decode::check_softmax;

const WIDTH: u32 = 189;
const PITCH: u32 = 12;
const REDUCTION: u32 = WIDTH << 8 | PITCH;
const BROADCAST: u32 = 0x0100_0000 | PITCH << 16 | WIDTH;

fn paired_rows() -> [Command; 7] {
    let mut commands = std::array::from_fn(|i| {
        let op = [0x80, 0, 0xc080, 0x1080, 0, 0x1080, 0x8080][i];
        let mode = if op == 0 { 0x4080_2000 } else { 0x4000_0000 };
        let factor = if op == 0 { 0 } else { ONE };
        let binary = if matches!(op, 0xc080 | 0x8080) { ONE } else { 0 };
        command(&[(0, 0x2020), (1, mode), (2, i as u32), (13, op), (17, factor), (21, binary)])
    });
    for (b, rows, base, offset) in [(0, 2, 0, 0), (85, 1, 2, 24)] {
        let compact = base + 1;
        let shift = base / 2;
        let (reduced, centered, exponent, result) = (4 + shift, 6 + shift, 8 + shift, 10 + shift);
        let banks = |src: u32, dest: u32, rhs: u32| rhs << 24 | dest << 16 | 0x3f00 | src;
        let fields = |cmd: &mut Command, entries: &[(usize, u32)]| {
            for &(word, value) in entries {
                cmd.set(word + b, value);
            }
        };
        for (i, cmd) in commands.iter_mut().enumerate() {
            let reduce = matches!(i, 1 | 4);
            let units = match i {
                1 | 4 | 5 => 1,
                0 | 6 => rows * PITCH,
                _ => 2 * PITCH,
            };
            fields(
                cmd,
                &[
                    (92, if reduce { 0x8001_000a } else { 0x8001_0004 }),
                    (94, 0x40_0000),
                    (102, 0x41_0000),
                    (116, units),
                    (118, 4),
                    (125, 1),
                ],
            );
        }
        fields(
            &mut commands[0],
            &[
                (83, 1),
                (85, (rows * PITCH) << 16 | PITCH),
                (86, PITCH << 16 | rows),
                (120, banks(base, compact, 63)),
                (134, 0xc001_0000 | (rows * PITCH)),
                (135, rows * PITCH),
                (136, offset),
                (137, rows * PITCH),
                (138, BASE + base * 0x800),
            ],
        );
        for (i, src, mode) in [(1, compact, 5), (4, exponent, 4)] {
            fields(&mut commands[i], &[(120, banks(src, reduced, 63)), (121, mode << 24 | REDUCTION), (122, (2 * PITCH) << 16 | 2)]);
        }
        for (i, src, dest, rhs, units) in [
            (2, compact, centered, reduced, 2 * PITCH),
            (3, centered, exponent, 63, 2 * PITCH),
            (5, reduced, centered, 63, 1),
            (6, exponent, result, centered, 2 * PITCH),
        ] {
            fields(&mut commands[i], &[(85, units << 16), (120, banks(src, dest, rhs))]);
        }
        fields(&mut commands[6], &[(113, 0x2000_0000 | PITCH), (114, PITCH)]);
    }
    commands[2].set(75, BROADCAST);
    commands[6].set(75, BROADCAST);
    set(&mut commands[5], &[(71, 1), (72, 1024f32.to_bits() >> 8), (74, 0x0404_fcfc)]);
    for i in 25..=38 {
        commands[5].set_f32(i, 1024.0);
    }
    for i in 55..=70 {
        commands[3].set_f32(i, 2.);
        commands[5].set_f32(i, 0.5);
    }
    commands
}

fn decode_rows(commands: &[Command]) -> Result<Vec<Step>> {
    let steps = commands.iter().map(|c| decode_tensor(&mut c.clone(), None)).collect::<Result<Vec<_>>>()?;
    check_softmax(&steps, commands)?;
    Ok(steps)
}

#[test]
fn extreme_words_in_new_forms_do_not_panic() {
    let mut commands = paired_rows().to_vec();
    commands.push(pointwise(2, 128, 128, 0x3f01_0200));
    commands.push(command(&[(120, NONE), (134, 0xc002_0003), (135, 3), (137, 64), (138, BASE)]));
    for original in commands {
        for word in 0..dxcc_command::WORDS {
            for value in [0, u32::MAX, 0xffff_0000, 0x0000_ffff] {
                let mut bad = original.clone();
                bad.set(word, value);
                assert!(
                    std::panic::catch_unwind(move || decode_tensor(&mut bad, None)).is_ok(),
                    "class {:#x}, operation {:#x}, word {word}, value {value:#x}",
                    original.get(0),
                    original.get(13)
                );
            }
        }
    }
}

#[test]
fn paired_softmax_checks_the_whole_sequence() {
    let commands = paired_rows();
    assert!(decode_rows(&commands).is_ok());
    for (stage, entries, word, reason) in [
        (0, &[(17, ONE | 1)][..], 17, "expected"),
        (0, &[(134, 0x4001_0018)][..], 134, "needs an OUTPUT load"),
        (0, &[(171, 0x000d_0001)], 170, "invalid paired compaction row pitch"),
        (0, &[(117, 1)], 117, "unsupported word value"),
        (0, &[(205, 0x3f01_3f02)], 205, "compaction results overlap"),
        (0, &[(205, 0x3f03_3f00), (223, BASE)], 134, "destinations overlap"),
        (0, &[(205, 0x3f00_3f02)], 134, "overlaps a result"),
        (1, &[(121, 0x0500_bc0c)], 121, "maximum of this width"),
        (1, &[(206, 0x0500_bc0c)], 206, "maximum of this width"),
        (2, &[(2, 0x1_0002)], 2, "disagree on the layer"),
        (2, &[(120, 0x0c06_3f01)], 120, "disagree on operand banks"),
        (3, &[(17, 2f32.to_bits())], 17, "take unit factors"),
        (3, &[(120, 0x3f08_3f0c)], 120, "disagree on operand banks"),
        (4, &[(122, 0x000c_0001)], 85, "disagree on the row width"),
        (4, &[(121, 0x0500_bd0c)], 13, "disagree on the operation"),
        (4, &[(121, 0x0400_bc0c)], 121, "sum of this width"),
        (4, &[(125, 0x41), (130, 0x4001), (131, 0x000c_000c), (133, BASE + 0x6000)], 130, "uses resident operands"),
        (5, &[(74, 0x0a05_f6fb)], 13, "disagree on the operation"),
        (6, &[(170, 0x0017_0000)], 170, "expected"),
        (6, &[(199, PITCH - 1)], 199, "expected"),
        (6, &[(205, 0x0c0b_3f09)], 205, "disagree on operand banks"),
    ] {
        let mut bad = commands.clone();
        set(&mut bad[stage], entries);
        assert!(
            matches!(decode_rows(&bad), Err(Error::Command { word: found, reason: msg, .. }) if found == word && msg.contains(reason)),
            "stage {stage}, {entries:?}: {:?}",
            decode_rows(&bad)
        );
    }
    assert!(matches!(decode_rows(&commands[..6]), Err(Error::Command { word: 83, .. })));
    assert!(matches!(decode_rows(&commands[1..2]), Err(Error::Command { word: 13, .. })));

    let mut steps = decode_rows(&commands).unwrap();
    let Compute::Sram(ops) = &mut steps[6].compute else { panic!("expected the final SRAM stage") };
    // Keep the decoded probability layout to exercise the product check on its own.
    ops[0].op = Op::Add;
    assert!(matches!(check_softmax(&steps, &commands), Err(Error::Command { word: 13, .. })));
}

#[test]
fn short_softmax_padding_must_fit_without_overlap() {
    let mut commands = paired_rows();
    let row = PITCH as usize * UNIT;
    for (dest, write) in [(3 * BANK_BYTES, Some(3 * BANK_BYTES + row)), (SRAM_BYTES - row, None)] {
        let mut compact = decode_tensor(&mut commands[0], None).unwrap();
        let mut max = decode_tensor(&mut commands[1], None).unwrap();
        // Isolate the padding range from the earlier checks of the decoded operands.
        let Compute::CompactPair { vectors: [_, short], .. } = &mut compact.compute else { panic!("expected paired compaction") };
        let Compute::Sram(ops) = &mut max.compute else { panic!("expected the maximum stage") };
        short.dest = dest;
        ops[1].src = dest;
        if let Some(at) = write {
            compact.loads[0].sram = at;
        }
        assert!(
            matches!(compact.bind_split_prefetch(&max), Err(Error::Command { word: 205, .. })),
            "destination {dest:#x}, write {write:?}"
        );
    }
    let max = decode_tensor(&mut commands[1], None).unwrap();
    set(
        &mut commands[0],
        &[(179, (PITCH * 16) << 16), (224, 0x4001_0000 | PITCH), (225, PITCH), (226, 48), (227, PITCH), (228, BASE + 3 * 0x800 + PITCH)],
    );
    let mut compact = decode_tensor(&mut commands[0], None).unwrap();
    assert!(matches!(compact.bind_split_prefetch(&max), Err(Error::Command { word: 205, .. })));
}

#[test]
fn softmax_padding_stays_unknown_through_the_value_mac() {
    let commands = paired_rows();
    let mut steps = decode_rows(&commands).unwrap();
    let unbound = decode_tensor(&mut commands[0].clone(), None).unwrap();
    let max = decode_tensor(&mut commands[1].clone(), None).unwrap();
    steps[0].bind_split_prefetch(&max).unwrap();
    let mut m = machine();
    let row = PITCH as usize * UNIT;
    m.output = Memory::new(4 * row).unwrap();
    for (i, value) in [2f32, 4., 8.].into_iter().enumerate() {
        let data: Vec<_> = (0..row / 4).flat_map(|j| (if j < WIDTH as usize { value } else { 31. }).to_le_bytes()).collect();
        m.output.write(i * row, &data, Kind::F32);
    }
    m.run(&unbound).unwrap();
    assert!(m.run(&max).is_err());
    let start = 11 * BANK_BYTES;
    m.write_sram(start, &vec![9; 2 * row], Kind::F32);
    for step in &steps {
        m.run(step).unwrap();
        if step.index == 1 {
            let full = m.sram.read(4 * BANK_BYTES, UNIT, Kind::F32).unwrap();
            let short = m.sram.read(5 * BANK_BYTES, UNIT, Kind::F32).unwrap();
            assert_eq!(f32_at(full, 1), 4.);
            assert_eq!(f32_at(short, 0), 8.);
            assert!(f32_at(short, 1).is_nan());
        }
        if step.index == 4 {
            let sum = m.sram.read(5 * BANK_BYTES, UNIT, Kind::F32).unwrap();
            assert_eq!(f32_at(sum, 0), 378.);
            assert!(f32_at(sum, 1).is_nan());
            assert!(f32_at(sum, 2).is_nan());
        }
    }
    let probabilities = m.sram.read(start, row, Kind::F32).unwrap();
    assert_eq!(f32_at(probabilities, WIDTH as usize - 1), 1.);
    assert!(f32_at(probabilities, WIDTH as usize).is_nan());
    assert_eq!(m.sram.excluded.get(&(start / UNIT + 11)), Some(&0xe000));
    assert!(!m.sram.excluded.contains_key(&(start / UNIT + 12)));

    let mut transfer = Transfer {
        word: 139,
        region: Region::Output,
        dram: 3 * row,
        stride: row,
        sram: start,
        sram_stride: row,
        count: 1,
        bytes: row,
        kind: Some(Kind::F32),
        padding: 0,
    };
    m.store(&transfer).unwrap();
    assert!(!m.output.known_word(3 * row + WIDTH as usize * 4));
    transfer.sram = 0;
    m.load(&transfer).unwrap();
    let mut quantizer = Convert {
        pixels: 1,
        pitch: row / 4,
        valid: row / 4,
        source: 0,
        source_word: 120,
        dest: BANK_BYTES,
        input_kind: Kind::F32,
        output_kind: Kind::I8,
        function: Function::Affine(1.0, 0.0),
        constant: None,
        block_pitch: 1,
        pixel_major: false,
    };
    m.convert(&quantizer).unwrap();
    let last_unit = BANK_BYTES / UNIT + 2;
    assert_eq!(m.sram.lanes[last_unit], live_lanes(61));
    assert_eq!(m.sram.excluded.get(&last_unit), Some(&!live_lanes(61)));

    let mut command = pointwise(1, row as u32 / 4, 64, 0x3f03_0201);
    set(&mut command, &[(1, 0x2000_0200), (13, 0x188), (17, ONE), (21, ONE)]);
    let dot = decode_tensor(&mut command, None).unwrap();
    let mut weights = vec![0; row / 4 * UNIT];
    weights[..UNIT].fill(2);
    weights[WIDTH as usize * UNIT..].fill(99);
    m.write_sram(2 * BANK_BYTES, &weights, Kind::I8);
    m.sram.bytes[BANK_BYTES + WIDTH as usize..BANK_BYTES + row / 4].fill(9);
    m.run(&dot).unwrap();
    assert_eq!(m.sram.read(3 * BANK_BYTES, UNIT, Kind::I8).unwrap(), [2; UNIT]);

    quantizer.function = Function::Affine(1., 1.);
    m.convert(&quantizer).unwrap();
    assert!(matches!(m.run(&dot), Err(Error::Command { word: 97, .. })));
}
