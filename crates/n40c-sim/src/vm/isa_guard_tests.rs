// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use super::*;
use n40c_isa::{encode_stream, silicon::LOCAL_CORE_KICK_MMIO_BASE};

fn run_local(words: &[Instruction]) -> Result<(), SimError> {
    let mut vm = Npu40Vm::new(VmConfig::default())?;
    vm.clusters[0].local_srams[0].load_imem("test", &encode_stream(words))?;
    vm.clusters[0].local_cores[0].state = CoreRunState::Running;
    vm.run_scheduler(LatencyExecMode::Single, &mut Vec::new(), None)
}

#[test]
fn rule5_context_reaches_past_padding_and_tracks_imem_rewrites() {
    let mut sram = LocalSram::default();
    let mut contexts = rule5::ImemContexts::default();
    let mut words = [
        Instruction::branch(0, 16),
        Instruction::zero_pad(),
        Instruction::nop_stall(),
        Instruction::branch_lt(1, 10, 16),
    ];
    sram.load_imem("test", &encode_stream(&words)).unwrap();
    assert_eq!(
        contexts.at(&sram, "test", 16).unwrap(),
        rule5::Context::Loop
    );
    words[3] = Instruction::halt();
    sram.load_imem("test", &encode_stream(&words)).unwrap();
    assert_eq!(
        contexts.at(&sram, "test", 16).unwrap(),
        rule5::Context::Target
    );
}

#[test]
fn sram_region_address_with_adjacent_selector_is_safe_to_decode() {
    let mut words = [
        Instruction::movi(28, 0x10_0000),
        Instruction::sram_region(3, 0, 0, 2, 28, 36),
        Instruction::halt(),
    ];
    run_local(&words).unwrap();
    words[0] = Instruction::movi(28, 0x10_0040);
    assert!(matches!(
        run_local(&words),
        Err(SimError::UnsupportedSubOp {
            unit: "SRAM_08",
            pc: 8,
            ..
        })
    ));
}

#[test]
fn controller_mmio_kick_has_no_transfer_geometry() {
    let mut vm = Npu40Vm::new(VmConfig::default()).unwrap();
    let kick = Instruction::new(0x0c60_0009, 0x0200_0000);
    let c = &mut vm.clusters[0];
    c.global_sram
        .load_imem("test", &encode_stream(&[kick]))
        .unwrap();
    c.global_core.regs[4] = LOCAL_CORE_KICK_MMIO_BASE;
    c.global_core.regs[8] = 2;
    vm.step_global_core(
        0,
        &LatencyCalibration::default(),
        1.0,
        1,
        StepSinks {
            legacy: None,
            native: None,
        },
    )
    .unwrap();
    assert_eq!(vm.clusters[0].barrier.local_kicked_mask, 1);
}

#[test]
fn vm_guard_follows_reachable_control_flow() {
    for guarded in [Instruction::fence(), Instruction::dma_sync(0)] {
        let mut words = [
            guarded,
            Instruction::branch(0, 32),
            Instruction::halt(),
            Instruction::zero_pad(),
            Instruction::branch_eq(1, 1, 0),
            Instruction::halt(),
        ];
        assert!(matches!(
            run_local(&words), Err(SimError::UnsupportedSubOp { pc: 0, detail, .. })
            if detail.contains("counted loop")
        ));
        words[1] = Instruction::branch(0, 40);
        run_local(&words).unwrap();
    }
}

/// Run one or two GEMM passes of one K tile each. Each pass is `regs[0]`, `regs[9]` and the
/// weight bits of `regs[6]`; `r63` and the row count hold for all.
fn run_mac(passes: &[(u32, u32, u32)], rows: u32, r63: u32, flags: u8) -> Result<(), SimError> {
    run_mac_columns(passes, rows, 1, r63, flags)
}

fn run_mac_columns(
    passes: &[(u32, u32, u32)],
    rows: u32,
    columns: u32,
    r63: u32,
    flags: u8,
) -> Result<(), SimError> {
    let mut words = vec![
        Instruction::movi(51, 1),
        Instruction::movi(54, 64 * passes.len() as u32),
        Instruction::movi(58, n40c_isa::SRAM_ACT_1A),
        Instruction::movi(59, n40c_isa::SRAM_ACT_2A),
        Instruction::movi(60, 64),
        Instruction::movi(61, 64),
        Instruction::movi(63, r63),
        Instruction::movi(2, rows),
        Instruction::movi(3, columns),
        Instruction::movi(5, 64 * passes.len() as u32),
    ];
    for (i, &(reg0, reg9, reg6)) in passes.iter().enumerate() {
        words.extend([
            Instruction::movi(6, reg0),
            Instruction::movi(7, i as u32),
            Instruction::movi(8, reg6),
            Instruction::movi(9, reg9),
            Instruction::movi(50, u32::from(i + 1 == passes.len())),
            Instruction::mac_exec_10([6, 2, 3, 7, 0, 5, 8, 0, 0, 9], flags),
        ]);
    }
    words.push(Instruction::halt());
    run_local(&words)
}

#[test]
fn input_shifts_validate_descriptor_encoding() {
    const W4: u32 = 0x4000;
    const W2: u32 = 0x8000;
    // General valid 5-bit slot shifts work on A8 and A16 passes.
    let a8 = |shift: u32, w: u32, rows, r63, flags| {
        let reg0 = if r63 == 0 { 0 } else { 0x1000 };
        run_mac(&[(reg0, 0, w), (reg0, shift << 11, w)], rows, r63, flags)
    };
    for shift in [1, 2, 3, 4, 8, 16] {
        a8(shift, W2, 1, 0, 0).unwrap();
    }
    a8(2, W4, 1, 0, 0).unwrap();
    a8(2, 0, 2, 0, 0).unwrap();
    a8(2, W2, 1, 0x1_0000, 0).unwrap();

    // A16 shift and bit-14 shift table across valid descriptors.
    let a16 = |first: u32, second: u32, w: u32| {
        let pass = |shift: u32| (0x3000, 0x1_0080 | shift << 11, w);
        run_mac(&[pass(first), pass(second)], 1, 0x1_0001, 0)
    };
    a16(2, 2, 0).unwrap();
    a16(2, 2, W4).unwrap();
    a16(3, 3, W2).unwrap();
    run_mac(&[(0x5002, 0, W4)], 8, 8 << 16, 0).unwrap();
    run_mac(&[(0x5002, 0, W4)], 4, 4 << 16, 0).unwrap();
    run_mac_columns(&[(0x5002, 0, W4)], 8, 2, 8 << 16, 0).unwrap();

    // Reserved regs[9] bits outside the shift/mode encoding are still rejected.
    assert!(matches!(
        run_mac(&[(0, 0x0002_0000, W2)], 1, 0, 0),
        Err(SimError::UnsupportedSubOp {
            unit: "MAC_EXEC",
            ..
        })
    ));
    assert!(matches!(
        run_mac(&[(0x3000, 0x0002_0080, 0)], 1, 0x1_0001, 0),
        Err(SimError::UnsupportedSubOp {
            unit: "MAC_EXEC",
            ..
        })
    ));
}

/// Run VEC 0x18 over 16-bit pixels `x[k][c]` and return what it wrote: `record`, `r63`, W, H, row
/// step in lines, output step, kernel word. Tap `k` of lane `c` is 1 for `k == c % taps`, else 0,
/// and the record passes `x` on for O16 and `x / 4` for O8.
fn run_wide_vec(
    [record, r63, w, h, step, out_step, kernel]: [u32; 7],
    inline_table: bool,
) -> Result<[u8; 128], SimError> {
    let taps = (w * h) as usize;
    let mut lut = vec![0u8; 512 + 64 * taps];
    lut[192..256].fill(1);
    lut[320..384].fill(1);
    lut[496] = if record & 0x1000 != 0 { 15 } else { 9 } | u8::from(inline_table) << 7;
    let words = [
        Instruction::movi(10, record),
        Instruction::movi(2, w),
        Instruction::movi(3, h),
        Instruction::movi(4, n40c_isa::SRAM_ACT_1A),
        Instruction::movi(5, n40c_isa::SRAM_ACT_2A),
        Instruction::movi(6, step),
        Instruction::movi(7, out_step),
        Instruction::movi(9, kernel),
        Instruction::movi(63, r63),
        Instruction::vec_exec_10([10, 2, 3, 4, 5, 6, 7, 0, 9, 0], 0x18),
        Instruction::halt(),
    ];
    let mut vm = Npu40Vm::new(VmConfig::default())?;
    let sram = &mut vm.clusters[0].local_srams[0];
    for k in 0..taps {
        lut[512 + 64 * k..][..64]
            .iter_mut()
            .enumerate()
            .for_each(|(c, tap)| *tap = u8::from(c % taps == k));
        let line = if h == 1 { k as u32 } else { k as u32 * step };
        let at = n40c_isa::SRAM_ACT_1A + 64 * line;
        // The high plane is 1 on odd taps, the low plane is 4 * k - 64.
        sram.write("test", at, &[(k % 2) as u8; 64])?;
        sram.write(
            "test",
            at + 64 * (r63 & 0xffff),
            &[(4 * k) as u8 ^ 0xc0; 64],
        )?;
    }
    sram.write("test", n40c_isa::SRAM_LUT_BASE, &lut)?;
    sram.load_imem("test", &encode_stream(&words))?;
    vm.clusters[0].local_cores[0].state = CoreRunState::Running;
    vm.run_scheduler(LatencyExecMode::Single, &mut Vec::new(), None)?;
    let mut out = [0; 128];
    vm.clusters[0].local_srams[0].read("test", n40c_isa::SRAM_ACT_2A, &mut out)?;
    Ok(out)
}

#[test]
fn vec_windows_over_16_bit_pixels_support_general_geometries_and_check_r63() {
    let down = |record, r63, n: u32| [record, r63, 1, n, 64, 1, (n - 1) << 16];
    let row = [0x2000, 8, 8, 1, 8, 1, 7 << 24];
    let pixel = |k: usize| 256 * (k as i32 % 2) + i32::from(((4 * k) as u8 ^ 0xc0) as i8);
    for form in [row, down(0x2000, 1, 8), down(0x2000, 1, 16)] {
        let taps = (form[2] * form[3]) as usize;
        let out = run_wide_vec(form, false).unwrap();
        for (c, &lane) in out[..64].iter().enumerate() {
            assert_eq!(
                i32::from(lane as i8),
                pixel(c % taps) / 4,
                "{form:x?} lane {c}"
            );
        }
        assert_eq!(out[64..], [0; 64]);
    }
    for n in [2, 4, 8, 16, 32] {
        let out = run_wide_vec(down(0x3000, 0x1_0001, n), false).unwrap();
        let (high, low) = out.split_at(64);
        for (c, (&high, &low)) in high.iter().zip(low).enumerate() {
            let got = 256 * i32::from(high as i8) + i32::from(low as i8);
            assert_eq!(got, pixel(c % n as usize), "{n} taps, lane {c}");
        }
    }

    // Missing required r63 plane stride or invalid width bits are rejected.
    let refused = |form: [u32; 7]| {
        assert!(matches!(
            run_wide_vec(form, false),
            Err(SimError::UnsupportedSubOp {
                unit: "VEC_EXEC",
                ..
            })
        ));
    };
    refused(down(0x2000, 0, 8));
    refused(down(0x3000, 1, 8));
    refused(down(0x3000, 1 << 16, 8));
    refused(down(0x4000, 0x1_0001, 8));
}

fn minimal_cluster_local() -> [Instruction; 4] {
    [
        Instruction::global_barrier(0, 0x1800, 0x0000),
        Instruction::global_barrier(0, 0x0820, 0x1800),
        Instruction::global_barrier(0, 0x1840, 0x0840),
        Instruction::halt(),
    ]
}

fn run_clusters(controllers: &[&[Instruction]]) -> Result<(), SimError> {
    run_clusters_with_locals(controllers, &minimal_cluster_local())
}

fn run_clusters_with_locals(
    controllers: &[&[Instruction]],
    locals: &[Instruction],
) -> Result<(), SimError> {
    assert!(matches!(controllers.len(), 1 | 2));
    let mode = if controllers.len() == 2 {
        LatencyExecMode::Global8
    } else {
        LatencyExecMode::Global4
    };
    let mut vm = Npu40Vm::new(VmConfig::default())?;
    let local_bytes = encode_stream(locals);
    for (cl, controller) in controllers.iter().enumerate() {
        vm.clusters[cl]
            .global_sram
            .load_imem("test", &encode_stream(controller))?;
        for sram in &mut vm.clusters[cl].local_srams {
            sram.load_imem("test", &local_bytes)?;
        }
        vm.clusters[cl].global_core.state = CoreRunState::Running;
    }
    vm.run_scheduler(mode, &mut Vec::new(), None)
}

fn controller_issues(words: &[Instruction]) -> Vec<String> {
    let mut errs = Vec::new();
    n40c_isa::silicon::validate_stream(words, false, true, |_, msg| errs.push(msg));
    errs
}

fn insert_broadcast_loop_with_regs(
    insts: &mut Vec<Instruction>,
    count: usize,
    r_counter: u8,
    r_limit: u8,
) {
    let copy = Instruction::dma_2d(0, 2, 4, 4, 1, 3, 4, 1, 1);
    let dep = Instruction::dep_first(0, 0, 0x0001, 0x0001);
    let index = insts
        .iter()
        .position(|w| *w == Instruction::dep_first(0, 0, 0x0009, 0x0001))
        .expect("missing GCTRL sync before core starts");
    let suffix = insts.split_off(index);
    insts.extend([
        Instruction::movi(2, n40c_isa::SRAM_GLOBAL_SCRATCH),
        Instruction::movi(3, n40c_isa::SRAM_BCAST_SCRATCH),
        Instruction::movi(4, 0x1000),
        dep,
        copy,
        Instruction::movi(r_counter, 0),
        Instruction::movi(r_limit, count as u32),
    ]);
    let branch = insts.len();
    insts.push(Instruction::branch(0, 0));
    let start = branch + 1;
    insts.extend([
        dep,
        copy,
        Instruction::alu_add_imm(r_counter, r_counter, 1),
        Instruction::branch_lt(r_counter, r_limit, (start * 8) as u32),
    ]);
    let target = if count == 0 { insts.len() } else { start };
    insts[branch] = Instruction::branch(0, (target * 8) as u32);
    insts.extend(suffix);
    while !(insts.len() * 8).is_multiple_of(64) {
        insts.push(Instruction::zero_pad());
    }
}

#[test]
fn cluster_controller_with_all_four_kicks_passes_vm_and_validator() {
    let (ctrl, _) = n40c_target::gemm::emit_global_controller_stream(
        &[NPU40_DRAM_BASE_ADDR; 4],
        4096,
        false,
        0,
    );
    assert!(controller_issues(&ctrl).is_empty());
    run_clusters(&[&ctrl]).unwrap();
}

#[test]
fn cluster_controller_missing_or_non_one_kick_fails_vm_and_validator() {
    let (base, _) = n40c_target::gemm::emit_global_controller_stream(
        &[NPU40_DRAM_BASE_ADDR; 4],
        4096,
        false,
        0,
    );
    let core2_pulse1 = Instruction::dma_2d(3, 0, 0, 1, 0, 13, 0, 0, 0);

    // 1. Missing pulse-1 kick for core 2 fails in both VM and static validator.
    let mut missing = base.clone();
    let pos = missing
        .iter()
        .position(|&w| w == core2_pulse1)
        .expect("core 2 pulse-1 kick");
    missing[pos] = Instruction::nop_stall();
    let err = run_clusters(&[&missing]).unwrap_err();
    assert!(
        matches!(
            &err,
            SimError::IncompleteClusterStart {
                cluster: 0,
                core,
                barrier: "start",
                missing_cores,
                ..
            } if core == "cl0_global" && missing_cores == "cl0_hc2"
        ),
        "unexpected VM error: {err:?}"
    );
    let errs = controller_issues(&missing);
    assert!(!errs.is_empty());
    assert!(
        errs.iter()
            .any(|e| e.contains("start") && e.contains("hc2")),
        "{errs:?}"
    );

    // 2. Non-1 pulse value (r10=8) does not count as starting core 2.
    let mut non_one = base.clone();
    non_one[pos] = Instruction::dma_2d(3, 0, 0, 10, 0, 13, 0, 0, 0);
    let err = run_clusters(&[&non_one]).unwrap_err();
    assert!(
        matches!(
            &err,
            SimError::IncompleteClusterStart {
                cluster: 0,
                barrier: "start",
                missing_cores,
                ..
            } if missing_cores == "cl0_hc2"
        ),
        "unexpected VM error: {err:?}"
    );
    let errs = controller_issues(&non_one);
    assert!(errs.iter().any(|e| e.contains("hc2")), "{errs:?}");

    // 3. Skipping the start barrier and reaching the done barrier with missing core 2 still fails.
    let mut done_only = missing;
    let start_wait = Instruction::global_barrier(0, 0x0010, 0x03c8);
    let sw_pos = done_only
        .iter()
        .position(|&w| w == start_wait)
        .expect("start barrier wait");
    done_only[sw_pos] = Instruction::nop_stall();
    let err = run_clusters(&[&done_only]).unwrap_err();
    assert!(
        matches!(
            &err,
            SimError::IncompleteClusterStart {
                cluster: 0,
                barrier: "done",
                missing_cores,
                ..
            } if missing_cores == "cl0_hc2"
        ),
        "unexpected VM error: {err:?}"
    );
    let errs = controller_issues(&done_only);
    assert!(
        errs.iter().any(|e| e.contains("done") && e.contains("hc2")),
        "{errs:?}"
    );
}

#[test]
fn cluster_controller_wrong_kick_address_fails_vm_and_validator() {
    let (base, _) = n40c_target::gemm::emit_global_controller_stream(
        &[NPU40_DRAM_BASE_ADDR; 4],
        4096,
        false,
        0,
    );
    let core2_addr = Instruction::movi(13, LOCAL_CORE_KICK_MMIO_BASE + 0x200);
    for bad_addr in [
        LOCAL_CORE_KICK_MMIO_BASE + 0x204,
        n40c_isa::SRAM_GLOBAL_SCRATCH,
    ] {
        let mut wrong = base.clone();
        let pos = wrong
            .iter()
            .position(|&w| w == core2_addr)
            .expect("core 2 kick address movi");
        wrong[pos] = Instruction::movi(13, bad_addr);
        let err = run_clusters(&[&wrong]).unwrap_err();
        assert!(
            matches!(
                &err,
                SimError::IncompleteClusterStart {
                    cluster: 0,
                    core,
                    barrier: "start",
                    missing_cores,
                    ..
                } if core == "cl0_global" && missing_cores == "cl0_hc2"
            ),
            "bad_addr={bad_addr:#x}: {err:?}"
        );
        let errs = controller_issues(&wrong);
        assert!(
            errs.iter().any(|e| e.contains("hc2")),
            "bad_addr={bad_addr:#x}: {errs:?}"
        );
    }
}

#[test]
fn faulty_global4_scratch_broadcast_loop_fails_vm_and_validator() {
    let (base, _) = n40c_target::gemm::emit_global_controller_stream(
        &[NPU40_DRAM_BASE_ADDR; 4],
        4096,
        false,
        0,
    );
    for count in [0usize, 1, 16] {
        // Fixed form using r36/r38 passes both VM and validator.
        let mut fixed = base.clone();
        insert_broadcast_loop_with_regs(&mut fixed, count, 36, 38);
        assert!(controller_issues(&fixed).is_empty(), "count={count}");
        run_clusters(&[&fixed]).unwrap();

        // Faulty form overwriting r10 (counter) and r11 (limit) redirects core 0's kick.
        let mut faulty = base.clone();
        insert_broadcast_loop_with_regs(&mut faulty, count, 10, 11);
        let err = run_clusters(&[&faulty]).unwrap_err();
        assert!(
            matches!(
                &err,
                SimError::IncompleteClusterStart {
                    cluster: 0,
                    core,
                    barrier: "start",
                    missing_cores,
                    ..
                } if core == "cl0_global" && missing_cores == "cl0_hc0"
            ),
            "count={count}: {err:?}"
        );
        let errs = controller_issues(&faulty);
        assert!(
            errs.iter().any(|e| e.contains("hc0") && !e.contains("hc1")),
            "count={count}: {errs:?}"
        );
    }
}

#[test]
fn global8_only_second_cluster_wrong_fails_and_names_cluster_1() {
    let (cl0, _) =
        n40c_target::gemm::emit_global_controller_stream(&[NPU40_DRAM_BASE_ADDR; 4], 4096, true, 0);
    let (cl1_ok, _) =
        n40c_target::gemm::emit_global_controller_stream(&[NPU40_DRAM_BASE_ADDR; 4], 4096, true, 1);
    run_clusters(&[&cl0, &cl1_ok]).unwrap();

    let mut cl1_bad = cl1_ok;
    let core3_pulse1 = Instruction::dma_2d(3, 0, 0, 1, 0, 14, 0, 0, 0);
    let pos = cl1_bad
        .iter()
        .position(|&w| w == core3_pulse1)
        .expect("cluster 1 core 3 pulse-1 kick");
    cl1_bad[pos] = Instruction::nop_stall();

    let err = run_clusters(&[&cl0, &cl1_bad]).unwrap_err();
    let msg = err.to_string();
    assert!(
        matches!(
            &err,
            SimError::IncompleteClusterStart {
                cluster: 1,
                core,
                barrier: "start",
                missing_cores,
                ..
            } if core == "cl1_global" && missing_cores == "cl1_hc3"
        ),
        "unexpected VM error: {err:?}"
    );
    assert!(
        msg.contains("cluster 1") && msg.contains("cl1_hc3"),
        "{msg}"
    );
    assert!(!msg.contains("cluster 0"), "{msg}");
}

#[test]
fn container_validation_and_warm_call_reject_missing_cluster_kick() {
    let (k, n) = (256usize, 256usize);
    let w_q = vec![1i8; n * k];
    let w_scales = vec![0.02f32; n];
    let out_scales = vec![0.05f32; n];
    let spec = n40c_target::Npu40GemmSpec {
        name: "global4_kick_contract",
        m: 1,
        k,
        n,
        bits: 8,
        w_q: &w_q,
        w_scales: &w_scales,
        bias: None,
        in_scale: 0.01,
        out_scale: 0.05,
        out_scales: Some(&out_scales),
        n40_version: 7,
        core_mode: n40c_target::CoreMode::Global4,
        knobs: n40c_target::Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
    };
    let n40 = n40c_target::compile_npu40_gemm(&spec).expect("compile Global4 GEMM");
    let valid_rep = crate::validate_container(&n40);
    assert!(valid_rep.is_ok(), "{:?}", valid_rep.findings);

    let input = [0i8; 512];
    let mut vm = Npu40Vm::new(VmConfig::default()).unwrap();
    let mut prog = vm.load_n40(&n40).unwrap();
    vm.execute_loaded(&mut prog, &[&input]).unwrap();
    assert_eq!(vm.clusters[0].barrier.local_kicked_mask, 0b1111);

    // Mutate the Global4 controller blob by removing core 2's pulse-1 kick.
    let mut bad_n40 = n40.clone();
    let core2_pulse1 = Instruction::dma_2d(3, 0, 0, 1, 0, 13, 0, 0, 0);
    let mut mutated_ctrl_bytes = None;
    for blob in &mut bad_n40.bundles[0].blobs {
        if blob.kind != BlobKind::Instructions {
            continue;
        }
        let mut words = n40c_isa::decode_stream(&blob.data).unwrap();
        if !n40c_isa::silicon::is_controller(&words) {
            continue;
        }
        let pos = words
            .iter()
            .position(|&w| w == core2_pulse1)
            .expect("core 2 pulse-1 kick");
        words[pos] = Instruction::nop_stall();
        blob.data = encode_stream(&words);
        mutated_ctrl_bytes = Some(blob.data.clone());
    }
    let mutated_ctrl_bytes = mutated_ctrl_bytes.expect("controller blob");
    bad_n40.recompute_checksums();
    let bad_n40 = N40File::parse(&bad_n40.to_bytes()).unwrap();

    // `n40c validate` (`validate_container`) rejects the missing kick.
    let bad_rep = crate::validate_container(&bad_n40);
    assert!(!bad_rep.is_ok());
    assert!(
        bad_rep.errors().any(
            |f| f.message.contains("without starting all four local cores")
                && f.message.contains("hc2")
        ),
        "{:?}",
        bad_rep.findings
    );

    // A warm second call clears `local_kicked_mask` and cannot hide the missing kick.
    vm.clusters[0]
        .global_sram
        .load_imem("test", &mutated_ctrl_bytes)
        .unwrap();
    let warm_err = vm.execute_loaded(&mut prog, &[&input]).unwrap_err();
    assert!(
        matches!(
            &warm_err,
            SimError::IncompleteClusterStart {
                cluster: 0,
                barrier: "start",
                missing_cores,
                ..
            } if missing_cores == "cl0_hc2"
        ),
        "unexpected warm error: {warm_err:?}"
    );
}

const ALL_CORES: &[u8] = &[0, 1, 2, 3];

fn cluster_round_controller(cluster: Option<usize>, rounds: &[&[u8]]) -> Vec<Instruction> {
    let barrier = |signal, wait| Instruction::global_barrier(0, signal, wait);
    let mut ctrl = vec![
        Instruction::branch(0, 64),
        Instruction::halt(),
        Instruction::halt(),
        Instruction::halt(),
        Instruction::halt(),
        Instruction::halt(),
        Instruction::halt(),
        Instruction::fence(),
        Instruction::movi(11, LOCAL_CORE_KICK_MMIO_BASE),
        Instruction::movi(12, LOCAL_CORE_KICK_MMIO_BASE + 0x100),
        Instruction::movi(13, LOCAL_CORE_KICK_MMIO_BASE + 0x200),
        Instruction::movi(14, LOCAL_CORE_KICK_MMIO_BASE + 0x300),
    ];
    for cores in rounds {
        for &c in *cores {
            ctrl.push(Instruction::dma_2d(3, 0, 0, 1, 0, 11 + c, 0, 0, 0));
        }
        ctrl.push(barrier(0x0010, 0x03c8));
        match cluster {
            Some(0) => ctrl.extend([barrier(0x0010, 0x0410), barrier(0x0410, 0x0010)]),
            Some(_) => ctrl.extend([barrier(0x0410, 0x0010), barrier(0x0010, 0x0410)]),
            None => {}
        }
        ctrl.extend([barrier(0x0011, 0x0010), barrier(0x03d0, 0x0011)]);
        if cluster.is_some() {
            ctrl.extend([barrier(0x0410, 0x03d0), barrier(0x0011, 0x0410)]);
        } else {
            ctrl.push(barrier(0x0011, 0x03d0));
        }
    }
    ctrl.push(Instruction::halt());
    ctrl
}

#[test]
fn two_cluster_rounds_in_one_dispatch_pass_and_incomplete_second_round_fails() {
    let two_complete = cluster_round_controller(None, &[ALL_CORES; 2]);
    assert!(controller_issues(&two_complete).is_empty());
    run_clusters(&[&two_complete]).unwrap();

    let second_three = cluster_round_controller(None, &[&[0, 1, 2, 3], &[0, 1, 3]]);
    let errs = controller_issues(&second_three);
    assert_eq!(errs.len(), 2, "{errs:?}");
    assert!(errs[0].contains("start") && errs[0].contains("hc2"));
    assert!(errs[1].contains("done") && errs[1].contains("hc2"));
    let err = run_clusters(&[&second_three]).unwrap_err();
    assert!(
        matches!(
            &err,
            SimError::IncompleteClusterStart {
                cluster: 0,
                core,
                barrier: "start",
                missing_cores,
                ..
            } if core == "cl0_global" && missing_cores == "cl0_hc2"
        ),
        "unexpected VM error: {err:?}"
    );
}

#[test]
fn one_kick_per_core_covers_two_rounds_with_early_arrivals() {
    let ctrl = cluster_round_controller(None, &[&[0, 1, 2, 3], &[]]);
    let [start, wait, done, halt] = minimal_cluster_local();
    let locals = [
        Instruction::movi(3, 2),
        start,
        wait,
        done,
        Instruction::alu_add_imm(2, 2, 1),
        Instruction::branch_lt(2, 3, 8),
        halt,
    ];
    assert!(controller_issues(&ctrl).is_empty());
    run_clusters_with_locals(&[&ctrl], &locals).unwrap();

    // A restart of only three workers is incomplete even while the fourth is still running.
    let partial = cluster_round_controller(None, &[&[0, 1, 2, 3], &[0, 1, 3]]);
    let err = run_clusters_with_locals(&[&partial], &locals).unwrap_err();
    assert!(
        matches!(
            &err,
            SimError::IncompleteClusterStart {
                barrier: "start",
                missing_cores,
                ..
            } if missing_cores == "cl0_hc2"
        ),
        "{err:?}"
    );
}

#[test]
fn a_start_arrival_after_the_done_arrival_belongs_to_the_next_round() {
    // The kick opens round 1, so nobody uses the start barrier there.
    let mut ctrl = cluster_round_controller(None, &[&[0, 1, 2, 3], &[]]);
    let first = ctrl
        .iter()
        .position(|&w| w == Instruction::global_barrier(0, 0x0010, 0x03c8))
        .unwrap();
    ctrl.drain(first..first + 2);
    let [start, wait, done, halt] = minimal_cluster_local();
    assert!(controller_issues(&ctrl).is_empty());
    run_clusters_with_locals(&[&ctrl], &[done, start, wait, done, halt]).unwrap();
}

#[test]
fn global8_two_complete_rounds_pass() {
    let rounds: [&[u8]; 2] = [&[0, 1, 2, 3]; 2];
    let first = cluster_round_controller(Some(0), &rounds);
    let second = cluster_round_controller(Some(1), &rounds);
    assert!(controller_issues(&first).is_empty());
    assert!(controller_issues(&second).is_empty());
    run_clusters(&[&first, &second]).unwrap();
}

#[test]
fn global8_incomplete_second_round_names_cluster_one() {
    let first = cluster_round_controller(Some(0), &[ALL_CORES; 2]);
    let second = cluster_round_controller(Some(1), &[&[0, 1, 2, 3], &[0, 1, 2]]);
    let issues = controller_issues(&second);
    assert_eq!(issues.len(), 2, "{issues:?}");
    assert!(
        issues.iter().all(|issue| issue.contains("hc3")),
        "{issues:?}"
    );
    let err = run_clusters(&[&first, &second]).unwrap_err();
    assert!(
        matches!(
            &err,
            SimError::IncompleteClusterStart {
                cluster: 1,
                barrier: "start",
                missing_cores,
                ..
            } if missing_cores == "cl1_hc3"
        ),
        "{err:?}"
    );
}

#[test]
fn global8_two_complete_rounds_pass_with_a_slow_cluster() {
    let mut first = cluster_round_controller(Some(0), &[ALL_CORES; 2]);
    let second = cluster_round_controller(Some(1), &[ALL_CORES; 2]);
    let second_start = first
        .iter()
        .rposition(|&w| w == Instruction::global_barrier(0, 0x0010, 0x03c8))
        .unwrap();
    first.splice(
        second_start..second_start,
        std::iter::repeat_n(Instruction::nop_stall(), 512),
    );
    assert!(controller_issues(&first).is_empty());
    assert!(controller_issues(&second).is_empty());
    run_clusters(&[&first, &second]).unwrap();
}

#[test]
fn global8_consumes_each_queued_start_and_done_signal() {
    let barrier = |signal, wait| Instruction::global_barrier(0, signal, wait);
    let mut sender = cluster_round_controller(Some(1), &[ALL_CORES; 2]);
    sender.retain(|&w| w != barrier(0x0010, 0x0410) && w != barrier(0x0011, 0x0410));
    let mut receiver = vec![Instruction::nop_stall(); 512];
    for _ in 0..2 {
        receiver.extend([barrier(0x0010, 0x0410), barrier(0x0011, 0x0410)]);
    }
    receiver.push(Instruction::halt());
    run_clusters(&[&receiver, &sender]).unwrap();
}

#[test]
fn controller_halt_rejects_a_partial_round_without_waits() {
    let mut ctrl = cluster_round_controller(None, &[&[0, 1, 3]]);
    ctrl.retain(|w| w.major_opcode() != 0x70);
    ctrl.insert(
        ctrl.len() - 1,
        Instruction::global_barrier(0, 0x0011, 0x0010),
    );
    ctrl.insert(ctrl.len() - 1, Instruction::new(0x0c00_0000, 0x0101_0801));
    let err = run_clusters(&[&ctrl]).unwrap_err();
    assert!(
        matches!(
            &err,
            SimError::IncompleteClusterStart {
                cluster: 0,
                barrier: "halt",
                missing_cores,
                ..
            } if missing_cores == "cl0_hc2"
        ),
        "{err:?}"
    );
}

#[test]
fn late_kick_after_start_wait_in_loop_fails_vm() {
    let kick = |dst_reg| Instruction::dma_2d(3, 0, 0, 1, 0, dst_reg, 0, 0, 0);
    let mut ctrl = vec![
        Instruction::movi(11, LOCAL_CORE_KICK_MMIO_BASE),
        Instruction::movi(12, LOCAL_CORE_KICK_MMIO_BASE + 0x100),
        Instruction::movi(13, LOCAL_CORE_KICK_MMIO_BASE + 0x200),
        Instruction::movi(14, LOCAL_CORE_KICK_MMIO_BASE + 0x300),
        Instruction::movi(2, 0),
        Instruction::movi(3, 2),
        kick(11),
        kick(12),
        kick(13),
    ];
    let loop_top = ctrl.len();
    ctrl.extend([
        Instruction::global_barrier(0, 0x0010, 0x03c8),
        kick(14),
        Instruction::alu_add_imm(2, 2, 1),
        Instruction::branch_lt(2, 3, (loop_top * 8) as u32),
        Instruction::global_barrier(0, 0x0011, 0x0010),
        Instruction::global_barrier(0, 0x03d0, 0x0011),
        Instruction::global_barrier(0, 0x0011, 0x03d0),
        Instruction::halt(),
    ]);

    let err = run_clusters(&[&ctrl]).unwrap_err();
    assert!(
        matches!(
            &err,
            SimError::IncompleteClusterStart {
                cluster: 0,
                core,
                pc,
                barrier: "start",
                missing_cores,
            } if core == "cl0_global" && *pc == (loop_top * 8) as u32 && missing_cores == "cl0_hc3"
        ),
        "unexpected VM error: {err:?}"
    );
}

#[test]
fn container_validation_rejects_controller_without_global_doorbell() {
    let (k, n) = (256usize, 256usize);
    let w_q = vec![1i8; n * k];
    let w_scales = vec![0.02f32; n];
    let out_scales = vec![0.05f32; n];
    let spec = n40c_target::Npu40GemmSpec {
        name: "global4_no_doorbell_kick_contract",
        m: 1,
        k,
        n,
        bits: 8,
        w_q: &w_q,
        w_scales: &w_scales,
        bias: None,
        in_scale: 0.01,
        out_scale: 0.05,
        out_scales: Some(&out_scales),
        n40_version: 7,
        core_mode: n40c_target::CoreMode::Global4,
        knobs: n40c_target::Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
    };
    let mut bad_n40 = n40c_target::compile_npu40_gemm(&spec).expect("compile Global4 GEMM");
    let core2_pulse1 = Instruction::dma_2d(3, 0, 0, 1, 0, 13, 0, 0, 0);
    let global_doorbell = Instruction::new(0x0c00_0000, 0x0101_0801);
    let mut mutated = false;
    for blob in &mut bad_n40.bundles[0].blobs {
        if blob.kind != BlobKind::Instructions || !blob.locs.iter().any(|l| l.core_id == -2) {
            continue;
        }
        let mut words = n40c_isa::decode_stream(&blob.data).unwrap();
        // Local instruction blobs also have this core id and contain no kick.
        let Some(kick_pos) = words.iter().position(|&w| w == core2_pulse1) else {
            continue;
        };
        words[kick_pos] = Instruction::nop_stall();
        let bell_pos = words
            .iter()
            .position(|&w| w == global_doorbell)
            .expect("global doorbell");
        words[bell_pos] = Instruction::nop_stall();
        assert!(!n40c_isa::silicon::is_controller(&words));
        blob.data = encode_stream(&words);
        mutated = true;
    }
    assert!(mutated, "expected controller blob");
    bad_n40.recompute_checksums();
    let bad_n40 = N40File::parse(&bad_n40.to_bytes()).unwrap();

    let bad_rep = crate::validate_container(&bad_n40);
    assert!(!bad_rep.is_ok());
    assert!(
        bad_rep.errors().any(
            |f| f.message.contains("without starting all four local cores")
                && f.message.contains("hc2")
        ),
        "{:?}",
        bad_rep.findings
    );
}
