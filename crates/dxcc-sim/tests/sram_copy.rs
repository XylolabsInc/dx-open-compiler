// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
//! Reduced PE0 command sequences measured on DX-M1. No device access.

use dxcc_command::Command;
use dxcc_sim::{InputKind, Program};
use dxcc_target::m1a_check::unverified;

const NONE: u32 = 0x3f3f_3f3f;
const SRC: u32 = 0x400_0800;
const SEED: u32 = 0x400_1000;
const OUT: u32 = 0x400_1800;

fn command(fields: &[(usize, u32)]) -> Command {
    let mut c = Command::default();
    c.set(120, NONE);
    c.set(205, NONE);
    for &(word, value) in fields {
        c.set(word, value);
    }
    c
}

fn transfer(mode: u32, units: u32, from: u32, to: u32) -> Command {
    command(&[(134, mode << 16 | units), (135, units), (136, from), (137, units), (138, to)])
}

fn alu(units: u32, banks: u32) -> Command {
    command(&[
        (0, 0x2020),
        (1, 0x4000_0000),
        (85, units << 16),
        (92, 0x8001_0004),
        (94, 0x40_0000),
        (102, 0x41_0000),
        (116, units),
        (118, 4),
        (120, banks),
        (125, 1),
        (177, 0x8001_0000),
        (179, 0x40_0000),
        (187, 0x41_0000),
    ])
}

fn program(cmds: &mut [Command]) -> dxcc_sim::Result<Program> {
    for (i, cmd) in cmds.iter_mut().enumerate() {
        cmd.set(2, i as u32);
    }
    Program::decode(&dxcc_command::encode(cmds, true), InputKind::F32, 8192, 256, 0)
}

#[test]
fn immediate_copy_reads_the_previous_unit_after_a_long_sum() {
    for width in [512, 768, 832, 1024, 1536, 2048] {
        let units = width / 16;
        let mut sum = alu(1, 0x3f02_3f01);
        sum.set(1, 0x4080_2000);
        sum.set(85, 0);
        sum.set(92, 0x8001_000a);
        sum.set(121, 4 << 24 | width << 8 | units);
        sum.set_halves(122, units, 1);
        let mut cmds = [
            transfer(0x4001, units, 0, SRC),
            transfer(0x4001, 1, 0, SEED),
            sum,
            transfer(0xd001, 1, SEED, OUT),
            command(&[(0, 0x2000), (94, 0x40_0000), (125, 2), (139, 0x4001_0001), (140, 1), (142, 1), (143, OUT)]),
        ];
        let p = program(&mut cmds).unwrap();
        let ones = 1f32.to_le_bytes().repeat(2048);
        let y = p.run(&[], &ones).unwrap();
        assert_eq!(unverified(&cmds).is_empty(), width <= 768);
        if width <= 768 {
            assert_eq!(y.bytes[..4], (width as f32).to_le_bytes());
            assert_eq!(y.bytes[4..64], [0; 60]);
        } else {
            assert_eq!(y.bytes[..64], ones[..64]);
        }
    }
}

#[test]
fn gate_doubling_and_wide_value_reduction_report_hangs_before_execution() {
    let mut gate = alu(1, 0x3f03_3f02);
    gate.set(13, 0x80);
    gate.set_f32(18, 1.);
    let product = |width| {
        let mut c = alu(width, 0x0203_3f01);
        c.set(13, 0x8080);
        c.set_f32(17, 1.);
        c.set_f32(21, 1.);
        c.set(75, 1 << 24 | (width / 16) << 16 | width);
        vec![c, transfer(0xd001, width / 2, OUT + width / 2, OUT + 0x800)]
    };
    let mut expand = vec![gate];
    expand.extend([1, 2, 4, 8, 16, 32, 64].map(|n| transfer(0xd001, n, OUT, OUT + n)));
    program(&mut expand[..5]).unwrap();
    for mut cmds in [expand, product(256), product(512)] {
        let err = program(&mut cmds).unwrap_err().to_string();
        assert!(err.contains("command 1, word 134") && err.contains("hangs DX-M1"), "{err}");
        assert!(unverified(&cmds).iter().any(|s| s.contains("hangs DX-M1")));
    }
    program(&mut product(128)).unwrap();
}

#[test]
fn upper_half_copy_after_a_wide_add_reports_the_mla_hang() {
    let pair = |units| {
        let mut add = alu(units, 0x0203_3f01);
        add.set(13, 0x4080);
        add.set_f32(17, 1.);
        add.set_f32(21, 1.);
        add.set(87, 1);
        add.set_halves(88, units, 0);
        add.set_halves(89, 1, 0);
        [add, transfer(0xd001, units / 2, OUT + units / 2, OUT + 0x800)]
    };
    let mut wide = pair(256);
    let err = program(&mut wide).unwrap_err().to_string();
    assert!(err.contains("command 1, word 134") && err.contains("256-unit PE0 add"), "{err}");
    assert!(unverified(&wide).iter().any(|s| s.contains("256-unit PE0 add")));
    program(&mut pair(128)).unwrap();
}
