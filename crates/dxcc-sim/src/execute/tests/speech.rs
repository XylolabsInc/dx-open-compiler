// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::*;
use crate::decode::{check_shifted_mac_tiles, check_transpose_stores};

mod softmax;

fn set(cmd: &mut Command, fields: &[(usize, u32)]) {
    for &(word, value) in fields {
        cmd.set(word, value);
    }
}

fn mirror(cmd: &mut Command, banks: u32) {
    for word in 83..=125 {
        cmd.set(word + 85, cmd.get(word));
    }
    cmd.set(205, banks);
}

fn decode_tensor(cmd: &mut Command, next: Option<&Command>) -> Result<Step> {
    decode(
        cmd.low(2) as usize,
        cmd.seal(),
        next,
        Limits { input: 512 * UNIT, input_kind: Kind::F32, padded_rgb_width: None, output: 1024 * UNIT, weights: 4096 * UNIT },
    )
}

fn pointwise(rows: u32, channels: u32, outputs: u32, banks: u32) -> Command {
    command(&[
        (0, 0x808),
        (1, 0x2000_0000),
        (13, 0x10288),
        (14, 127),
        (15, 0xffff_ff80),
        (83, rows * 64),
        (92, 0x8100_0100 | rows << 16),
        (93, rows << 26),
        (94, outputs << 16 | outputs),
        (95, rows << 16 | 1),
        (96, rows),
        (97, channels << 16 | rows),
        (98, 0x1_0000 | outputs),
        (99, channels << 16 | 0x0840),
        (101, 0x21),
        (102, 0x41_0000),
        (113, 0x2000_0000),
        (116, rows * outputs / 64),
        (118, 0x1e00),
        (119, 0x4000_0001),
        (120, banks),
        (125, 1),
        (177, 0x8001_0000),
        (179, 0x40_0000),
        (187, 0x41_0000),
    ])
}

#[test]
fn resident_seven_gap_reaches_the_next_full_input_block() {
    let side_pads = 3 << 18 | 3 << 12;
    for (stride, head_rows, tail_rows, head_in, tail_in, bottom_pad) in [(1, 9, 7, 12, 10, 3), (2, 4, 4, 10, 11, 2)] {
        let mut top = pointwise(head_rows, 128, 128, 0x3f01_0200);
        let mut bottom = pointwise(tail_rows, 128, 128, 0x3f04_3f03);
        let axes = 0x21 * stride;
        let gap = (16 - head_in) << 16;
        set(&mut top, &[(97, 0x80_0000 | head_in), (99, 0x80_39c0), (100, side_pads | 3), (101, gap | axes)]);
        set(&mut bottom, &[(97, 0x80_0000 | tail_in), (99, 0x80_39c0), (100, side_pads | bottom_pad << 6), (101, axes)]);
        for word in 83..=125 {
            top.set(word + 85, bottom.get(word));
        }
        let step = decoded(&mut top).unwrap();
        let Compute::Dot(dot) = step.compute else { panic!("expected convolution") };
        let (head, tail) = (head_in as usize * UNIT, tail_in as usize * UNIT);
        assert_eq!(dot.pes[0].input_segments().collect::<Vec<_>>(), [(0, head), (16 * UNIT, head)]);
        assert_eq!(dot.pes[1].input_segments().nth(1), Some((3 * BANK_BYTES + tail, tail)));
        rejects(&top, &[(101, (gap + 0x1_0000) | axes)], 101, "unsupported gap between input blocks");
        rejects(&top, &[(101, 0x3_0000 | axes)], 101, "unsupported gap between input blocks");
        rejects(&top, &[(185, side_pads | (bottom_pad - 1) << 6)], 180, "convolution window exceeds");
    }
}

#[test]
fn convolution_uses_both_kernel_axes_and_physical_tap_spacing() {
    let stride = Some((101, "unsupported stride"));
    for (kind, [kh, kw], [sy, sx], dilation, channels, top, rejection) in [
        (Kind::I8, [1, 3], [1, 1], 1, 2, 0, None),
        (Kind::F32, [1, 3], [1, 2], 1, 2, 0, None),
        (Kind::F32, [7, 7], [1, 1], 1, 2, 0, None),
        (Kind::I8, [6, 6], [2, 2], 1, 3, 0, None),
        (Kind::I8, [3, 3], [1, 1], 2, 2, 2, None),
        (Kind::I8, [3, 3], [1, 1], 4, 2, 4, None),
        (Kind::I8, [6, 6], [2, 2], 1, 2, 0, Some((99, "unsupported filter geometry"))),
        (Kind::I8, [1, 3], [1, 2], 1, 2, 0, stride),
        (Kind::F32, [1, 3], [1, 1], 1, 2, 0, stride),
        (Kind::I8, [6, 6], [1, 1], 1, 3, 0, stride),
        (Kind::F32, [6, 6], [2, 2], 1, 3, 0, stride),
        (Kind::F32, [7, 7], [2, 2], 1, 2, 0, stride),
    ] {
        let int8 = kind == Kind::I8;
        let h = (kh - 1) * dilation + 1 - top;
        let w = (kw - 1) * dilation + 1 + sx;
        let taps = kh * kw * channels;
        let mut conv = command(&[
            (0, if int8 { 0x808 } else { 0x2008 }),
            (1, 0x2000_0000),
            (13, if int8 { 0x1_0288 } else { 0x1_0280 }),
            (14, if int8 { 127 } else { 0 }),
            (15, if int8 { 0xffff_ff80 } else { 0 }),
            (83, 128),
            (92, 0x8102_0100),
            (93, 0x0800_0000),
            (94, 0x40_0040),
            (95, 0x1_0002),
            (96, 2),
            (97, channels << 16 | h),
            (98, w << 16 | 64),
            (99, channels << 16 | kh << 11 | kw << 6),
            (100, 0xfb00_0000 | top),
            (101, sy << 5 | sx),
            (102, 0x41_0000 * dilation),
            (113, if int8 { 0x2000_0000 } else { 0x2000_0004 }),
            (114, if int8 { 0 } else { 4 }),
            (116, if int8 { 2 } else { 8 }),
            (118, if int8 { 0x1e00 } else { 0x1e04 }),
            (119, 0x2000_0001),
            (120, 0x3f01_0200),
            (125, 0x41),
            (130, 0x4001),
            (131, taps << 16 | taps),
            (133, BASE + 0x1000),
            (177, 0x8001_0000),
            (179, 0x40_0000),
            (187, 0x41_0000),
        ]);
        if let Some((word, reason)) = rejection {
            rejects(&conv, &[], word, reason);
            continue;
        }
        let step_decoded = decoded(&mut conv).unwrap();
        rejects_words(
            &conv,
            &[
                (99, conv.get(99) | 1, "unsupported filter geometry"),
                (100, (kh - 1) * dilation / 2 + 2, "unsupported convolution padding"),
                (101, conv.get(101) | 0x10, "expected"),
                (102, conv.get(102) ^ 0x40_0000, "expected"),
            ],
        );
        rejects(&conv, &[(98, (w - 1) << 16 | 64)], 95, "convolution window exceeds");
        if [kh, kw] == [1, 3] {
            rejects(&conv, &[(101, 0x41)], 101, "unsupported stride");
            rejects(&conv, &[(99, channels << 16 | 3 << 11 | 1 << 6)], 99, "unsupported filter geometry");
        }
        if dilation > 1 {
            rejects(&conv, &[(102, 0x00c3_0000)], 102, "unsupported convolution dilation");
        }
        let mut weights = vec![0; taps as usize * UNIT];
        weights[..UNIT].fill(2);
        weights[(taps as usize - 1) * UNIT..].fill(1);
        let mut m = machine();
        m.weights = &weights;
        m.prefix[0].fill(Some((1.0, 0.0, 0)));
        let input: Vec<u8> = (0..h * w).flat_map(|p| [(p + 1) as u8; UNIT]).collect();
        m.write_sram(0, &input, Kind::I8);
        m.run(&step_decoded).unwrap();
        for (pixel, want) in (0..2).map(|p| {
            let x = p * sx;
            let first = if top == 0 { (x + 1) as i32 } else { -5 };
            (p as usize, 2 * first + ((h - 1) * w + x + (kw - 1) * dilation + 1) as i32)
        }) {
            let bytes = if int8 { UNIT } else { 4 * UNIT };
            let row = m.sram.read(OUT + pixel * bytes, bytes, kind).unwrap();
            if int8 {
                assert_eq!(row, &[want as u8; UNIT]);
            } else {
                assert!(row.as_chunks::<4>().0.iter().all(|&word| f32::from_le_bytes(word) == want as f32));
            }
        }
        if !int8 {
            let mut narrow = vec![0; taps as usize * 32];
            narrow[0] = 2;
            m.weights = &narrow;
            m.prefix[0][32..].fill(Some((1., 19., 2)));
            let units = taps / 2;
            conv.set(125, 0x1041);
            conv.set(131, units << 16 | units);
            let step = decoded(&mut conv).unwrap();
            let mut m = m;
            m.tiles.clear();
            m.run(&step).unwrap();
            let bytes = m.sram.read(OUT, 4 * UNIT, Kind::F32).unwrap();
            assert!(f32_at(bytes, 32).is_nan());
        }
    }
}

#[test]
fn six_rgb_taps_span_two_blocks_without_defining_the_extra_lanes() {
    let mut cmd = command(&[(0, 8), (1, 0x2000_0000)]);
    for (b, src) in [(0, 0), (85, 2)] {
        for (word, value) in [
            (77, 0x8082_0040),
            (79, 0x2_0004),
            (80, 0x2_0001),
            (92, 0x8001_0007),
            (94, 0x6c_0080),
            (95, 0x1_0002),
            (96, 2),
            (97, 0x3_0006),
            (98, 24 << 16),
            (99, 0x3_3180),
            (100, 0xf800_1001),
            (101, 0x42),
            (102, 0x41_0000),
            (113, 0x2000_0000),
            (116, 4),
            (120, 0x3f00_3f00 | ((src + 1) << 16) | src),
            (125, 1),
            (134, 0xc001_000c),
            (135, 12),
            (137, 12),
            (138, BASE + src * 0x800),
        ] {
            cmd.set(word + b, value);
        }
    }
    let step = decode_tensor(&mut cmd, None).unwrap();
    for (edits, want, reason) in [
        (&[(77, 0x8081_0040)][..], 77, "expected"),
        (&[(98, 25 << 16)], 77, "last-unit count"),
        (&[(99, 0x3_3980)], 99, "expected"),
        (&[(94, 0x30_0040), (99, 0x3_2100), (116, 2)], 99, "unsupported RGB patch geometry"),
        (&[(137, u32::MAX)], 137, "expected"),
        (&[(138, u32::MAX)], 138, "SRAM range"),
        (&[(205, 0x3f00_3f02)], 205, "RGB command overlap"),
    ] {
        let mut bad = cmd.clone();
        set(&mut bad, edits);
        assert!(
            matches!(decode_tensor(&mut bad, None), Err(Error::Command { word, reason: why, .. }) if word == want && why.contains(reason)),
            "{edits:?}"
        );
    }
    let mut short = cmd.clone();
    set(&mut short, &[(134, 0xc001_000b), (137, 11)]);
    assert!(matches!(decode_tensor(&mut short, None), Err(Error::Command { word: 134, .. })));
    let mut m = machine();
    m.output = Memory::new(12 * UNIT).unwrap();
    let rows: Vec<_> = (0..6).flat_map(|y| (0..128).map(move |j| if j < 72 { (8 * y + j) as u8 } else { 0xcc })).collect();
    m.output.write_lanes(0, &rows, Kind::I8, &[KNOWN, 255].repeat(6));
    m.run(&step).unwrap();
    assert_eq!(step.writes()[2..], [(OUT, 4 * UNIT), (3 * BANK_BYTES, 4 * UNIT)]);
    let (out, mask) = m.sram_lanes(OUT, 4 * UNIT, Kind::I8, 120).unwrap();
    assert_eq!([out[0], out[UNIT], out[2 * UNIT], out[3 * UNIT], out[2 * UNIT + 43]], [248, 248, 23, 29, 46]);
    assert_eq!(mask, [KNOWN, KNOWN, live_lanes(44), live_lanes(44)]);
    m.output.lanes[0] &= without(5);
    assert!(matches!(m.run(&step), Err(Error::Command { word: 120, .. })));
}

#[test]
fn host_rgb_row_padding_cannot_be_read_as_an_output() {
    let offset = (-128.0f32).to_bits();
    let mut convert = command(&[
        (0, 0x808),
        (1, 0x0040_2000),
        (13, 0x188),
        (14, 127),
        (15, 0xffff_ff80),
        (16, offset),
        (17, ONE),
        (18, offset),
        (21, ONE),
        (83, 4 * 64),
        (85, 1 << 16),
        (92, 0x8001_0004),
        (94, 0x40_0040),
        (95, 0x1_0004),
        (96, 4),
        (97, 0x3_0001),
        (98, 4 << 16),
        (101, 0x21),
        (102, 0x41_0000),
        (113, 0x2000_0000),
        (116, 1),
        (118, 0x1e00),
        (119, (1 << 30) / 4 + 1),
        (120, 0x3f01_3f00),
        (125, 1),
    ]);
    mirror(&mut convert, 0x3f03_3f02);
    for (pe, row, sram) in [(0, 0, BASE), (85, 1, BASE + 0x1000)] {
        set(&mut convert, &[(134 + pe, 0x4001_0001), (135 + pe, 1), (136 + pe, row), (137 + pe, 1), (138 + pe, sram)]);
    }
    let limits = Limits { input: 2 * UNIT, input_kind: Kind::U8, padded_rgb_width: Some(4), output: UNIT, weights: 0 };
    let convert = convert.seal();
    let step = decode(0, convert, None, limits).unwrap();
    let wrong_width = Limits { padded_rgb_width: Some(5), ..limits };
    assert!(
        matches!(decode(0, convert, None, wrong_width), Err(Error::Command { word: 95, reason, .. }) if reason.contains("RGB row pitch disagrees with INPUT"))
    );

    // Read back one converted row as raw words to make any known padding observable.
    let mut store = command(&[(0, 0x800), (2, 1), (120, NONE), (125, 2), (139, 0x4001_0001), (140, 1), (142, 1), (143, BASE + 0x800)]);
    let mut graph = Graph {
        name: "rgb".into(),
        inputs: vec![Io {
            name: "rgb".into(),
            shape: vec![1, 2, 4, 3],
            channels: 3,
            pixels: 8,
            row: UNIT,
            size: 2 * UNIT,
            offset: 0,
            transposed: false,
            kind: Kind::U8,
        }],
        outputs: vec![Io {
            name: "row".into(),
            shape: vec![1, 3],
            channels: 3,
            pixels: 1,
            row: 16,
            size: UNIT,
            offset: 0,
            transposed: false,
            kind: Kind::F32,
        }],
        weights: vec![],
        program: Program { limits, steps: vec![step, decode(1, store.seal(), None, limits).unwrap()] },
    };
    let mut encoded = [128; 2 * UNIT];
    encoded[12..UNIT].fill(0);
    let raw = graph.program.run(&[], &encoded).unwrap();
    assert_eq!(raw.bytes[..12], [0; 12]);
    assert_eq!(raw.bytes[12..UNIT], [0xff; UNIT - 12]);
    assert_eq!(raw.unknown[0], u64::MAX << 12);
    let carried = graph.program.run_with_unknown_input(&[], &encoded, &[1, 0]).unwrap();
    assert_eq!(carried.unknown[0], raw.unknown[0] | 1);
    assert_eq!(carried.bytes[0], 0xff);
    let rgb = [128; 2 * 4 * 3];
    assert_eq!(graph.run_bytes(&rgb, 1).unwrap(), [0; 12]);
    graph.outputs[0].shape[1] = 4;
    graph.outputs[0].channels = 4;
    assert!(
        matches!(graph.run_bytes(&rgb, 1), Err(Error::Command { word: 141, reason, .. }) if reason.contains("no command defines output channel 3"))
    );
}

#[test]
fn shifted_output_tile_uses_contiguous_rows_across_its_own_pitch() {
    let mut first = pointwise(2, 64, 128, 0x3f01_0200);
    set(&mut first, &[(104, 3), (113, 0x2000_0002), (114, 4), (125, 5)]);
    let mut second = first.clone();
    set(&mut second, &[(2, 1), (104, 5)]);
    let a = decoded(&mut first).unwrap();
    let b = decoded(&mut second).unwrap();
    assert_eq!(a.writes(), [(OUT + 3 * UNIT, 2 * UNIT), (OUT + 7 * UNIT, 2 * UNIT)]);
    let steps = [a, b];
    check_shifted_mac_tiles(&steps, &[first.clone(), second.clone()]).unwrap();
    assert!(matches!(check_shifted_mac_tiles(&steps[..1], &[first.clone()]), Err(Error::Command { word: 104, .. })));
    rejects(&first, &[(125, 1)], 104, "result offset lies outside its block");
    second.set(104, 6);
    let bad = [decoded(&mut first).unwrap(), decoded(&mut second).unwrap()];
    assert!(check_shifted_mac_tiles(&bad, &[first, second]).is_err());
}

#[test]
fn dma_supplies_the_other_active_pe_or_the_next_tile() {
    let mut cmd = pointwise(2, 128, 64, 0x3f01_0200);
    set(
        &mut cmd,
        &[
            (125, 0x41),
            (130, 0x4001),
            (131, 0x80_0080),
            (133, BASE + 0x1000),
            (210, 0x40),
            (215, 0x4001),
            (216, 0x80_0080),
            (218, BASE + 0x2000),
            (219, 0xc002_0001),
            (220, 3),
            (222, 1),
            (223, BASE + 0x1800),
        ],
    );
    let mut next = pointwise(1, 128, 64, 0x3f05_0403);
    next.set(2, 1);
    let ready = decoded_before(&mut cmd, Some(next.seal())).unwrap();
    let mut active = cmd.clone();
    for w in 134..=138 {
        active.set(w, active.get(w + 85));
        active.set(w + 85, 0);
    }
    let from_active = decoded_before(&mut active, Some(&next)).unwrap();
    assert_eq!(from_active.loads[0].word, 134);
    assert_eq!(from_active.writes(), ready.writes());
    let consumer = decoded(&mut next).unwrap();
    rejects(&cmd, &[], 219, "unexpected prefetch");
    for (word, value) in [(223, BASE + 0x1801), (218, BASE + 0x2800), (219, 0xc001_0001)] {
        let mut bad = cmd.clone();
        bad.set(word, value);
        assert!(matches!(decoded_before(&mut bad, Some(&next)), Err(Error::Command { word: 219, .. })));
    }
    for edits in [&[(138, BASE + 0x1801)][..], &[(216, 0x7f_007f)], &[(210, 0), (215, 0), (216, 0), (218, 0)]] {
        let mut bad = active.clone();
        set(&mut bad, edits);
        assert!(matches!(decoded_before(&mut bad, Some(&next)), Err(Error::Command { word: 138, .. })), "{edits:?}");
    }
    for (word, value) in [(2, 0x1_0001), (103, 1), (130, 0x4001), (134, 0xc002_0001)] {
        let mut bad_next = next.clone();
        bad_next.set(word, value);
        assert!(matches!(decoded_before(&mut active, Some(bad_next.seal())), Err(Error::Command { word: 138, .. })), "word {word}");
    }
    let mut aliased = active.clone();
    aliased.set(218, BASE + 0x1800);
    let mut bad_next = next.clone();
    bad_next.set(120, 0x3f05_0303);
    assert!(matches!(decoded_before(&mut aliased, Some(bad_next.seal())), Err(Error::Command { word: 218, .. })));
    let mut m = machine();
    m.output = Memory::new(4 * UNIT).unwrap();
    m.output.write(0, &[[3; UNIT], [0; UNIT], [0; UNIT], [5; UNIT]].concat(), Kind::I8);
    let mut weight = [0; 128 * UNIT];
    weight[0] = 1;
    weight[64 * UNIT] = 2;
    m.weights = &weight;
    m.prefix[0].fill(Some((1., 0., 0)));
    m.write_sram(0, &[1; 4 * UNIT], Kind::I8);
    m.run(&ready).unwrap();
    m.run(&consumer).unwrap();
    assert_eq!(m.sram.read(5 * BANK_BYTES, UNIT, Kind::I8).unwrap()[0], 13);

    let mut peers = pointwise(1, 128, 64, 0x3f01_0200);
    mirror(&mut peers, 0x3f05_0203);
    set(&mut peers, &[(134, 0xc002_0001), (135, 3), (137, 1), (138, BASE + 0x1800)]);
    let both = decoded(&mut peers).unwrap();
    assert_eq!(both.loads[0].sram, 3 * BANK_BYTES);
    rejects_words(&peers, &[(138, BASE + 0x1801, "load destination disagrees"), (134, 0xc001_0001, "operand extent")]);
    // A single input block can use resident rows, so test a load aimed at that offset from the other PE.
    rejects(&peers, &[(134, 0xc001_0001), (138, BASE + 0x1801), (182, 0x40_0001), (184, 0x40_0840), (188, 1)], 188, "expected 0x0");
}

#[test]
fn common_affine_precedes_the_mac_table_or_clamp() {
    for (mode, op, width) in [(0x2000_0800, 0x1088, 16), (0x2000_0200, 0x1189, 64), (0x2100_2000, 0x589, 16)] {
        let mut cmd = pointwise(1, 4, 64, 0x3f01_0200);
        if op & 1 != 0 {
            mirror(&mut cmd, 0x3f04_3f03);
        }
        let len = width / 16;
        let off = (-3.0f32).to_bits();
        let scale = 0.5f32.to_bits();
        set(
            &mut cmd,
            &[
                (1, mode),
                (13, op),
                (17, scale),
                (18, off),
                (125, if width == 16 { 0x841 } else { 0x41 }),
                (130, 0x4001),
                (131, len << 16 | len),
                (133, BASE + 0x1000),
            ],
        );
        let table = op & 0x1000 != 0;
        if op & 1 != 0 {
            set(&mut cmd, &[(16, off), (21, scale)]);
            rejects(&cmd, &[(21, ONE)], 21, "expected");
            rejects(&cmd, &[(16, ONE)], 16, "expected");
        }
        if table {
            for word in 24..39 {
                cmd.set(word, ONE);
            }
            set(&mut cmd, &[(39, 2f32.to_bits()), (54, (-1f32).to_bits()), (55, ONE), (70, 7f32.to_bits())]);
            rejects(&cmd, &[(25, 0)], 25, "out of order");
        } else {
            rejects(&cmd, &[(19, ONE)], 19, "expected");
        }
        rejects(&cmd, &[(17, f32::INFINITY.to_bits())], 17, "finite FP32");
        let step = decoded(&mut cmd).unwrap();
        let mut m = machine();
        let mut weights = vec![0; len as usize * UNIT];
        weights[0] = 2;
        m.weights = &weights;
        m.write_sram(0, &[5; UNIT], Kind::I8);
        m.write_sram(3 * BANK_BYTES, &[5; UNIT], Kind::I8);
        m.run(&step).unwrap();
        let (out, mask) = m.sram_lanes(OUT, UNIT, Kind::I8, 120).unwrap();
        assert_eq!(&out[..2], if table { &[5, (-5i8) as u8] } else { &[2, 0] });
        assert_eq!(mask, [live_lanes(width as usize)]);
    }
}

#[test]
fn quantizer_writes_either_shared_block_pitch_or_pixels_in_order() {
    let mk = |pixel_major| {
        let mut cmd = vector_command(
            4,
            &[
                (0, 0x820),
                (1, 0x4040_2000),
                (13, if pixel_major { 0x60_0188 } else { 0x60_0088 }),
                (14, 127),
                (15, 0xffff_ff80),
                (17, ONE),
                (83, if pixel_major { 128 } else { 129 }),
                (85, if pixel_major { 0x10_0000 } else { 0x10_0004 }),
                (86, if pixel_major { 0 } else { 0x8_0002 }),
                (87, if pixel_major { 0 } else { 0x4_0000 }),
                (94, if pixel_major { 0x40_0080 } else { 0x80_0080 }),
                (95, if pixel_major { 0x1_0002 } else { 0x2_0001 }),
                (96, 2),
                (97, if pixel_major { 0x80_0001 } else { 0x80_0002 }),
                (98, if pixel_major { 0x2_0000 } else { 0x1_0000 }),
                (101, 0x21),
                (102, 0x41_0000),
                (113, if pixel_major { 1 } else { 0x2000_0002 }),
                (116, 4),
                (118, 0x1e00),
                (119, if pixel_major { 0x2000_0001 } else { 0x4000_0001 }),
                (120, 0x3f01_3f00),
                (125, 1),
                (134, 0x4001_0010),
                (135, 16),
                (137, 16),
                (138, BASE),
            ],
        );
        if pixel_major {
            cmd.set(21, ONE);
        } else {
            set(&mut cmd, &[(104, 1), (114, 4)]);
        }
        cmd
    };
    for (major, offsets, want) in [(false, [1, 2, 5, 6], [1., 3., 2., 4.]), (true, [0, 1, 2, 3], [1., 2., 3., 4.])] {
        let mut cmd = mk(major);
        let step = decode_tensor(&mut cmd, None).unwrap();
        let mut m = machine();
        m.input = Memory::new(16 * UNIT).unwrap();
        let bytes = [1f32, 2., 3., 4.].into_iter().flat_map(|x| x.to_le_bytes().repeat(LANES)).collect::<Vec<_>>();
        m.input.write(0, &bytes, Kind::F32);
        m.run(&step).unwrap();
        for (block, v) in offsets.into_iter().zip(want) {
            assert_eq!(m.sram.read(OUT + block * UNIT, UNIT, Kind::I8).unwrap(), &[v as u8; UNIT]);
        }
        if !major {
            assert!(m.sram.read(OUT + 3 * UNIT, UNIT, Kind::I8).is_none());
        }
        let invalid: &[(usize, u32)] =
            if major { &[(95, 0x2_0001), (98, 0x1_0000)] } else { &[(104, 3), (114, 1), (104, ((SRAM_BYTES - OUT) / UNIT - 4) as u32)] };
        for &(word, value) in invalid {
            let old = cmd.get(word);
            cmd.set(word, value);
            assert!(matches!(decode_tensor(&mut cmd, None), Err(Error::Command { word: at, .. }) if at == word));
            cmd.set(word, old);
        }
    }
}

#[test]
fn output_prefetch_marks_the_padding_of_each_int8_block_unknown() {
    let mut cmd = command(&[(120, NONE), (134, 0xc002_0003), (135, 3), (137, 64), (138, BASE)]);
    let step = decoded(&mut cmd).unwrap();
    assert_eq!(step.writes(), [(0, 64 * UNIT), (64 * UNIT, 64 * UNIT)]);
    rejects_words(
        &cmd,
        &[
            (135, 4, "expected 0x3"),
            (137, 65, "expected 0x40"),
            (136, 3, "OUTPUT range"),
            (125, 4, "expected 0"),
            (138, BASE + (SRAM_BYTES / UNIT - 67) as u32, "padded SRAM load"),
        ],
    );
    for (pitch, word, reason) in [(64, 130, "unsupported prefetch"), (65, 137, "expected 0x40")] {
        let mut aligned = cmd.clone();
        set(&mut aligned, &[(134, 0xc002_0040), (135, 64), (137, pitch)]);
        assert!(
            matches!(decode_tensor(&mut aligned, None), Err(Error::Command { word: at, reason: msg, .. }) if at == word && msg.contains(reason))
        );
    }
    let mut m = machine();
    m.output = Memory::new(6 * UNIT).unwrap();
    m.output.write(0, &[8; 6 * UNIT], Kind::F32);
    assert!(matches!(m.run(&step), Err(Error::Command { word: 136, .. })));
    m.output.write(0, &[[1; 3 * UNIT], [2; 3 * UNIT]].concat(), Kind::I8);
    m.write_sram(0, &[9; 129 * UNIT], Kind::I8);
    m.run(&step).unwrap();
    assert_eq!(m.sram.read(64 * UNIT, 3 * UNIT, Kind::I8).unwrap(), &[2; 3 * UNIT]);
    for unit in [3, 63, 67, 127] {
        assert_eq!(m.sram.read_lanes(unit * UNIT, UNIT, Kind::I8).unwrap().1, [0]);
    }
    assert_eq!(m.sram.read(128 * UNIT, UNIT, Kind::I8).unwrap(), &[9; UNIT]);
}

#[test]
fn wide_int8_view_infers_only_the_tail_from_its_update_and_store() {
    let mut cmd = command(&[
        (0, 0x2008),
        (1, 0x2080_2000),
        (13, 0x80),
        (83, 1),
        (85, 0x10_0001),
        (92, 0x8001_0004),
        (94, 0x40_0000),
        (102, 0x41_0000),
        (116, 64),
        (118, 4),
        (120, 0x3f01_3f00),
        (125, 5),
        (177, 0x8001_0000),
        (179, 0x40_0000),
        (187, 0x41_0000),
        (210, 4),
    ]);
    let mut view = decoded(&mut cmd).unwrap();
    let mut next = command(&[(120, NONE), (134, 0xc001_0003), (135, 3), (137, 3), (138, BASE + 0x800)]);
    let mut last = command(&[(0, 0x800), (120, NONE), (125, 2), (139, 0x4001_0040), (140, 64), (142, 64), (143, BASE + 0x800)]);
    let next = decoded(&mut next).unwrap();
    let last = decode_tensor(&mut last, None).unwrap();
    let mut m = machine();
    m.write_sram(0, &[7; 3 * UNIT], Kind::I8);
    m.write_sram(OUT, &[9; 64 * UNIT], Kind::I8);
    view.bind_int8_view(&next, None);
    assert!(m.run(&view).is_err());
    let mut bound = decoded(&mut cmd).unwrap();
    bound.bind_int8_view(&next, Some(&last));
    assert_eq!(bound.writes(), [(OUT, 64 * UNIT)]);
    m.run(&bound).unwrap();
    assert_eq!(m.sram.read(OUT, 3 * UNIT, Kind::I8).unwrap(), &[7; 3 * UNIT]);
    assert_eq!(m.sram_lanes(OUT + 3 * UNIT, UNIT, Kind::I8, 120).unwrap().1, [0]);
    m.write_sram(2 * UNIT, &[7; UNIT], Kind::F32);
    assert!(m.run(&bound).is_err());
}

#[test]
fn blocked_int8_transpose_stores_complete_adjacent_tiles() {
    let transpose = |rows: u32, src: u32, dest: u32| {
        command(&[
            (0, 0x808),
            (1, 0x2000_0000),
            (4, 0x8000_0000),
            (5, rows << 16),
            (6, 0x8002_0000),
            (92, 0x8001_0008),
            (94, 0x40_0000),
            (102, 0x41_0000),
            (113, 0x4000_0040),
            (114, 128),
            (115, 64),
            (116, 0x40_0080),
            (120, 0x3f00_3f00 | dest << 16 | src),
            (125, 1),
            (134, 0xc002_0000 | rows),
            (135, 67),
            (137, rows),
            (138, BASE + (src << 11)),
            (177, 0x8001_0000),
            (179, 0x40_0000),
            (187, 0x41_0000),
        ])
    };
    let mut first = transpose(64, 0, 1);
    let mut second = transpose(3, 2, 3);
    set(&mut second, &[(2, 1), (94, 0x80_0000), (136, 64), (139, 0x4001_0080), (140, 128), (141, 200), (142, 128), (143, BASE + 0x800)]);
    let mut third = command(&[
        (0, 0x800),
        (2, 2),
        (94, 0x80_0000),
        (120, NONE),
        (125, 2),
        (139, 0x4001_0080),
        (140, 128),
        (141, 328),
        (142, 128),
        (143, BASE + 0x1800),
    ]);
    let steps =
        [decode_tensor(&mut first, None).unwrap(), decode_tensor(&mut second, None).unwrap(), decode_tensor(&mut third, None).unwrap()];
    check_transpose_stores(&steps, &[first.clone(), second.clone(), third.clone()]).unwrap();
    assert!(matches!(check_transpose_stores(&steps[..2], &[first.clone(), second.clone()]), Err(Error::Command { word: 94, .. })));
    for (tile, edits, word) in [
        // Four groups of 32 columns occupy the same store as two groups of 64, but cannot join that tile.
        (0, &[(6, 0x4004_0000), (113, 0x2000_0040), (114, 32), (115, 0), (116, 0), (134, 0xc004_0040)][..], 94),
        (2, &[(143, BASE + 0x1801)], 139),
        (2, &[(141, 329)], 141),
    ] {
        let mut commands = [first.clone(), second.clone(), third.clone()];
        set(&mut commands[tile], edits);
        let tiles = commands.iter_mut().map(|cmd| decode_tensor(cmd, None).unwrap()).collect::<Vec<_>>();
        assert!(matches!(check_transpose_stores(&tiles, &commands), Err(Error::Command { word: at, .. }) if at == word), "{edits:?}");
    }
    for (edits, word, reason) in [
        (&[(114, 64), (116, 0x40_0040)][..], 114, "invalid blocked transpose dimensions"),
        (&[(94, 0x41_0000)], 94, "unsupported transpose store height"),
        (&[(6, 0x8001_0000)], 114, "invalid blocked transpose dimensions"),
        (&[(115, 128)], 115, "expected"),
        (&[(116, 128)], 116, "expected"),
    ] {
        let mut bad = second.clone();
        set(&mut bad, edits);
        let error = decode_tensor(&mut bad, None).expect_err("invalid transpose decoded");
        assert!(
            matches!(&error, Error::Command { word: at, reason: msg, .. } if *at == word && msg.contains(reason)),
            "{edits:?}: {error}"
        );
    }
    let mut unsegmented = second.clone();
    set(&mut unsegmented, &[(134, 0xc001_0006), (137, 6)]);
    assert!(matches!(decode_tensor(&mut unsegmented, None), Err(Error::Command { word: 134, .. })));
    first.set(125, 0);
    assert!(matches!(decode_tensor(&mut first, None), Err(Error::Command { word: 125, .. })));
    let mut m = machine();
    m.output = Memory::new(456 * UNIT).unwrap();
    for g in 0..2 {
        for r in 0..67 {
            let src = std::array::from_fn::<_, UNIT, _>(|c| (g * 17 + r + c) as u8);
            m.output.write((g * 67 + r) * UNIT, &src, Kind::I8);
        }
    }
    m.run(&steps[0]).unwrap();
    m.run(&steps[1]).unwrap();
    m.run(&steps[2]).unwrap();
    let (_, masks) = m.output.read_lanes(328 * UNIT, 128 * UNIT, Kind::I8).unwrap();
    assert_eq!(masks, &[7; 128]);
    for (tile, unit, row, want) in [(200, 7, 4, 11), (200, 64 + 7, 4, 28), (328, 64 + 7, 2, 90)] {
        assert_eq!(m.output.bytes[(tile + unit) * UNIT + row], want);
    }
}

#[test]
fn wide_constant_add_checks_bank_extents_and_uses_both_operands() {
    let (width, rows) = (32, 65);
    let units = width * rows;
    let cmd = vector_command(
        units,
        &[
            (0, 0x2020),
            (1, 0x4040_2000),
            (13, 0x6080),
            (17, ONE),
            (21, ONE),
            (83, 1),
            (85, units << 16 | width),
            (86, width << 16 | rows),
            (87, 1),
            (88, width << 16 | width),
            (89, rows << 16),
            (94, 0x40_0000),
            (102, 0x41_0000),
            (113, 0x2000_0000 | width),
            (114, width),
            (115, rows),
            (116, units),
            (118, 4),
            (120, 0x0603_3f00),
            (125, 0x41),
            (130, 0x4001),
            (131, units << 16 | units),
            (133, BASE + 0x3000),
            (134, 0xc001_0000 | units),
            (135, units),
            (137, units),
            (138, BASE),
        ],
    );
    let limits =
        Limits { input: 2 * BANK_BYTES, input_kind: Kind::F32, padded_rgb_width: None, output: 2 * BANK_BYTES, weights: 2 * BANK_BYTES };
    let check = |edits: &[(usize, u32)]| {
        let mut test = cmd.clone();
        set(&mut test, edits);
        decode(0, test.seal(), None, limits)
    };
    let step = check(&[]).unwrap();
    for (edits, word) in [
        (&[(133, BASE + 0x1800), (120, 0x0303_3f00)][..], 120),
        (&[(130, 0), (131, 0), (133, 0), (125, 1)], 116),
        (&[(134, 0), (135, 0), (137, 0), (138, 0)], 134),
        (&[(131, 0x1_0001)], 131),
        (&[(134, 0x4001_0000 | units)], 134),
        (&[(17, 2f32.to_bits())], 17),
        (&[(21, 2f32.to_bits())], 21),
        (&[(120, 0x0103_3f00), (133, BASE + 0x800)], 120),
    ] {
        assert!(matches!(check(edits), Err(Error::Command { word: n, .. }) if n == word), "{edits:?}");
    }
    let mut m = machine();
    let bytes = units as usize * UNIT;
    let constant = 5f32.to_le_bytes().repeat(bytes / 4);
    m.weights = &constant;
    m.output = Memory::new(bytes).unwrap();
    m.output.write(0, &(-1f32).to_le_bytes().repeat(bytes / 4), Kind::F32);
    m.run(&step).unwrap();
    let out = m.sram.read(3 * BANK_BYTES, bytes, Kind::F32).unwrap();
    assert_eq!((f32_at(out, 0), f32_at(out, bytes / 4 - 1)), (4., 4.));
}

#[test]
fn wide_tensor_matrix_loads_one_shared_matrix_in_channel_blocks() {
    let mut cmd = pointwise(1, 2, 128, 0x3f01_0200);
    set(
        &mut cmd,
        &[
            (0, 0x2008),
            (1, 0x2080_2200),
            (13, 0x80),
            (14, 0),
            (15, 0),
            (17, 0.5f32.to_bits()),
            (113, 0x2000_0004),
            (114, 8),
            (116, 8),
            (118, 0x1e04),
        ],
    );
    mirror(&mut cmd, 0x3f04_3f03);
    set(
        &mut cmd,
        &[
            (126, 0x0301_0001),
            (127, 1),
            (129, BASE),
            (134, 0xc001_0004),
            (135, 4),
            (136, 2),
            (137, 4),
            (138, BASE + 0x1000),
            (219, 0xc001_0001),
            (220, 1),
            (221, 1),
            (222, 1),
            (223, BASE + 0x1800),
        ],
    );
    let step = decoded(&mut cmd).unwrap();
    rejects_words(
        &cmd,
        &[
            (129, BASE + 1, "convolution input bank"),
            (138, BASE + 0x0800, "load destination disagrees"),
            (94, 0x0080_0041, "invalid output channel geometry"),
        ],
    );
    rejects(&cmd, &[(219, 0xc001_0002), (220, 2), (222, 2)], 219, "operand extent");
    rejects(&cmd, &[(223, BASE + 0x1000)], 219, "matrix load differs");
    rejects(&cmd, &[(205, 0x3f04_0003)], 126, "load overlaps another operand");
    rejects(&cmd, &[(126, 0), (127, 0), (129, 0), (223, BASE)], 223, "shared matrix load must supply its own image");
    let mut m = machine();
    m.output = Memory::new(6 * UNIT).unwrap();
    let mut data = [0; 6 * UNIT];
    data[..2].copy_from_slice(&[2, 3]);
    data[UNIT..UNIT + 2].copy_from_slice(&[5, 7]);
    for (unit, value) in [(2, 9), (3, 11), (4, 13), (5, 17)] {
        data[unit * UNIT] = value;
    }
    m.output.write(0, &data, Kind::I8);
    m.run(&step).unwrap();
    for (bank, want) in [(1, [25.5, 38.5]), (4, [61., 92.])] {
        let bytes = m.sram.read(bank * BANK_BYTES, 8 * UNIT, Kind::F32).unwrap();
        assert_eq!([f32_at(bytes, 0), f32_at(bytes, 64)], want);
    }
}

#[test]
fn value_matmul_masks_unknown_taps_only_when_the_probability_is_zero() {
    let mut cmd = pointwise(1, 65, 64, 0x3f01_0200);
    set(
        &mut cmd,
        &[
            (1, 0x2000_0200),
            (13, 0x188),
            (17, ONE),
            (21, ONE),
            (126, 0x0302_0001),
            (127, 1),
            (129, BASE),
            (134, 0xc001_0041),
            (135, 65),
            (136, 2),
            (137, 65),
            (138, BASE + 0x1000),
        ],
    );
    let step = decode_tensor(&mut cmd, None).unwrap();
    let mut m = machine();
    m.output = Memory::new(67 * UNIT).unwrap();
    let mut full = vec![0; 67 * UNIT];
    full[0] = 2;
    full[2 * UNIT..3 * UNIT].fill(7);
    let mut masks = [KNOWN; 67];
    masks[66] = 0;
    m.output.write_lanes(0, &full, Kind::I8, &masks);
    m.run(&step).unwrap();
    assert_eq!(m.sram.read(OUT, UNIT, Kind::I8).unwrap(), [14; UNIT]);
    full[UNIT] = 1;
    m.output.write_lanes(0, &full, Kind::I8, &masks);
    m.run(&step).unwrap();
    assert_eq!(m.sram_lanes(OUT, UNIT, Kind::I8, 120).unwrap().1, [0]);
    masks[1] = without(0);
    m.output.write_lanes(0, &full, Kind::I8, &masks);
    assert!(matches!(m.run(&step), Err(Error::Command { word: 97, .. })));
    m.output.tags[66] = None;
    assert!(matches!(m.run(&step), Err(Error::Command { word: 136, .. })));
}
