// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use n40c_container::{BlobKind, N40File};
use n40c_isa::{Instruction, decode_stream};
use n40c_target::probes_p2::{ProbeScoreboardState, inspect_probe_scoreboard};
use n40c_target::{
    CharMode, ReplayGrid, emit_ax31_shape_probes, generate_g2_probe_suite,
    generate_phase2_wave1_probes, generate_replay_grid_probe_suite, generate_silicon_probe_suite,
};

use super::*;
use crate::{Npu40Vm, LatencyExecMode, SimError, VmConfig};

fn output_bytes(run: &crate::VmRunResult) -> Vec<&[i8]> {
    run.outputs.iter().map(|o| o.data_i8.as_slice()).collect()
}

fn probe(
    name: &str,
    n40: &N40File,
    input: &[i8],
    diagnostic: bool,
    errors: &mut Vec<String>,
) -> bool {
    let boot = n40.bundles[0]
        .blobs
        .iter()
        .filter(|b| b.kind == BlobKind::Bootstrap)
        .filter_map(|b| decode_stream(&b.data).ok())
        .collect::<Vec<_>>();
    let code = n40.bundles[0]
        .blobs
        .iter()
        .filter(|b| b.kind == BlobKind::Instructions)
        .filter_map(|b| decode_stream(&b.data).ok())
        .collect::<Vec<_>>();
    let mut vm = Npu40Vm::new(VmConfig::default()).unwrap();
    let mut reference = Npu40Vm::new(VmConfig::default()).unwrap();
    let mut prog = vm.load_n40(n40).unwrap();
    let mut plain = reference.load_n40(n40).unwrap();
    let cal = Calibration::unit();
    let mut completed = 0;
    for cold in [true, false] {
        let expected = reference.execute_loaded(&mut plain, &[input]);
        let captured = capture(&mut vm, &mut prog, &[input], &Dispatch::default());
        let (expected, run, trace) = match (expected, captured) {
            (Ok(expected), Ok((run, trace))) => (expected, run, trace),
            (Err(expected), Err(captured)) if diagnostic => {
                assert_eq!(expected.to_string(), captured.to_string(), "{name}");
                assert!(
                    matches!(captured, SimError::UnsupportedSubOp { .. }),
                    "{name}: {captured}"
                );
                for stream in &code {
                    diagnostic_replay(name, stream, &cal);
                }
                break;
            }
            (expected, captured) => {
                errors.push(format!(
                    "{name} cold={cold}: functional reference={} capture={}",
                    summarize(expected),
                    summarize(captured)
                ));
                break;
            }
        };
        assert_eq!(
            output_bytes(&expected),
            output_bytes(&run),
            "{name} cold={cold}"
        );
        assert_eq!(
            expected.latency.instructions_retired,
            run.latency.instructions_retired
        );
        completed += 1;
        for step in trace.cores.iter().flat_map(|core| &core.steps) {
            if matches!(step.op, Op::Sfu(0x08 | 0x48 | 0x68 | 0xe0 | 0xe8 | 0xf3)) {
                assert!(
                    step.spans
                        .iter()
                        .any(|span| span.access == Access::Read && span.space == Space::Lut),
                    "{name}: missing SFU LUT read"
                );
                assert!(
                    step.spans.iter().any(|span| span.access == Access::Write),
                    "{name}: missing SFU output write"
                );
            }
            if matches!(step.op, Op::Vec(0x30)) {
                assert!(
                    step.spans.iter().any(|span| span.access == Access::Write),
                    "{name}: missing VEC output write"
                );
            }
        }
        let report = match replay(&trace, &cal) {
            Ok(report) => report,
            Err(e) => {
                errors.push(format!("{name} cold={cold}: {e}"));
                continue;
            }
        };
        assert_eq!(report.cores.len(), trace.cores.len());
        let mut affine = cal.clone();
        affine.unit_cost = false;
        if let Err(e) = replay(&trace, &affine) {
            // These diagnostic ops are functionally runnable in the VM, but do
            // not have affine cycle cost entries in this calibration. Unit-cost
            // replay above still checks trace capture and scoreboard behavior.
            let uncalibrated = diagnostic
                && match (&e, name) {
                    (TimingError::Calibration(message), "p2_05b_mac_upsample_fl08") => {
                        message == "missing active parameter out.II.post.08"
                    }
                    (TimingError::Unsupported(message), "p2_11_vec_elem_fl30") => {
                        message.starts_with("Vec(48) on VEC")
                    }
                    (TimingError::Unsupported(message), "p2_14_sfu_lut_flf3") => {
                        message.starts_with("Sfu(243) on SFU")
                    }
                    (TimingError::Unsupported(message), "p2_15_sfu_norm_fle0_vec30_fle8") => {
                        message.starts_with("Sfu(224) on SFU")
                    }
                    (TimingError::Unsupported(message), "p2_16a_sfu_llm_fl08") => {
                        message.starts_with("Sfu(8) on SFU")
                    }
                    (TimingError::Unsupported(message), "p2_16b_sfu_llm_fl48") => {
                        message.starts_with("Sfu(72) on SFU")
                    }
                    (TimingError::Unsupported(message), "p2_16c_sfu_llm_fl68") => {
                        message.starts_with("Sfu(104) on SFU")
                    }
                    _ => false,
                };
            if !uncalibrated {
                errors.push(format!("{name} cold={cold}: affine device replay {e}"));
            }
        }
        for core in &trace.cores {
            let full_boot = cold && (core.id.controller() || trace.mode == LatencyExecMode::Single);
            let prefix = if full_boot { 8 } else { 0 };
            if full_boot {
                assert_eq!(
                    core.steps[..prefix]
                        .iter()
                        .map(|s| s.pc / 8)
                        .collect::<Vec<_>>(),
                    [0, 1, 2, 3, 4, 5, 6, 7],
                    "{name}"
                );
                assert!(core.steps[prefix].imem_generation > core.steps[0].imem_generation);
                assert!(boot.iter().any(|stream| {
                    core.steps[..prefix]
                        .iter()
                        .all(|s| word(stream[(s.pc / 8) as usize]) == s.word)
                }));
            }
            let stream = code.iter().find(|s| {
                core.steps[prefix..].iter().all(|step| {
                    s.get((step.pc / 8) as usize)
                        .is_some_and(|i| word(*i) == step.word)
                })
            });
            let Some(stream) = stream else {
                errors.push(format!(
                    "{name} {:?}: no matching resident instruction blob",
                    core.id
                ));
                continue;
            };
            let mut pcs = Vec::new();
            let state = inspect_probe_scoreboard(
                stream,
                core.steps[prefix].pc as usize / 8,
                !full_boot,
                core.id.controller(),
                |pc, _| pcs.push(pc as u32 * 8),
            )
            .unwrap_or_else(|e| panic!("{name} cold={cold} {:?}: {e}", core.id));
            assert_eq!(
                pcs,
                core.steps[prefix..]
                    .iter()
                    .map(|s| s.pc)
                    .collect::<Vec<_>>(),
                "{name}"
            );
            check_leftovers(
                name,
                &state,
                report.cores.iter().find(|c| c.core == core.id).unwrap(),
            );
        }
    }
    completed == 2
}

fn summarize<T>(result: Result<T, SimError>) -> String {
    result.err().map_or("OK".into(), |e| e.to_string())
}

fn word(i: Instruction) -> u64 {
    u64::from(i.hi) << 32 | u64::from(i.lo)
}

#[test]
fn p1_cold_warm_trace_and_replay() {
    let mut errors = Vec::new();
    let mut cases = generate_silicon_probe_suite();
    cases.extend(emit_ax31_shape_probes());
    assert_eq!(cases.len(), 17);
    for p in cases {
        assert!(probe(&p.name, &p.n40, &p.input_i8, false, &mut errors));
    }
    assert!(errors.is_empty(), "{}", errors.join("\n"));
}

#[test]
fn p2_cold_warm_trace_and_replay() {
    let mut errors = Vec::new();
    let cases = generate_phase2_wave1_probes();
    assert_eq!(cases.len(), 30);
    let mut runnable = 0;
    for p in cases {
        runnable += usize::from(probe(
            &p.probe.name,
            &p.probe.n40,
            &p.probe.input_i8,
            p.diagnostic,
            &mut errors,
        ));
    }
    assert!(errors.is_empty(), "{}", errors.join("\n"));
    assert!(
        runnable >= 22,
        "only {runnable} P2 probes completed both runs"
    );
    println!("P2 captured and matched untraced cold/warm bytes: {runnable}/30");
}

#[test]
fn g2_cold_warm_trace_and_replay() {
    let mut errors = Vec::new();
    let cases = generate_g2_probe_suite();
    assert_eq!(cases.len(), 34);
    for p in cases {
        let input: Vec<i8> = p.raw_input.iter().map(|&b| b as i8).collect();
        assert!(probe(&p.id, &p.n40, &input, false, &mut errors));
    }
    assert!(errors.is_empty(), "{}", errors.join("\n"));
}

fn check_leftovers(name: &str, expected: &ProbeScoreboardState, actual: &CoreReport) {
    let mut credits = [[0; 16]; 16];
    for c in &actual.credit_leftovers {
        credits[usize::from(c.destination)][usize::from(c.producer)] = c.count as i32;
    }
    assert_eq!(credits, expected.credits, "{name} {:?}", actual.core);
    let mut pending: [Vec<_>; 16] = std::array::from_fn(|_| Vec::new());
    for d in &actual.pending {
        pending[usize::from(d.channel)].push((d.signal, d.wait));
    }
    assert_eq!(pending, expected.pending, "{name}");
    let mut regions = std::collections::BTreeMap::new();
    for r in &actual.regions {
        if r.mask != 0 {
            *regions.entry(r.mask).or_insert(0) += i32::from(r.consumed_by.is_none());
        }
    }
    assert_eq!(regions, expected.regions, "{name}");
}

fn bare(id: CoreId, ops: impl IntoIterator<Item = Op>) -> NativeTrace {
    let mut steps: Vec<_> = ops
        .into_iter()
        .enumerate()
        .map(|(seq, op)| Step {
            id: StepId { core: id, seq },
            imem_generation: 0,
            pc: seq as u32 * 8,
            word: 0,
            reads: vec![],
            writes: vec![],
            next_pc: Some(seq as u32 * 8 + 8),
            op,
            work: Work::None,
            spans: vec![],
            traffic: Default::default(),
        })
        .collect();
    steps.last_mut().unwrap().next_pc = None;
    trace(id, steps, false)
}

fn trace(id: CoreId, steps: Vec<Step>, precomputed_bootstrap: bool) -> NativeTrace {
    NativeTrace {
        dispatch: Dispatch::default(),
        mode: if id.controller() {
            LatencyExecMode::Global4
        } else {
            LatencyExecMode::Single
        },
        cold: precomputed_bootstrap,
        variant: None,
        ddr_banks: 4,
        inputs: vec![],
        outputs: vec![],
        undecoded: None,
        cores: vec![CoreTrace {
            id,
            steps,
            precomputed_bootstrap,
        }],
    }
}

fn diagnostic_replay(name: &str, stream: &[Instruction], cal: &Calibration) {
    let id = CoreId {
        cluster: 0,
        core: 0,
    };
    for cold in [true, false] {
        // These probes intentionally hit unimplemented compute flags. Only their
        // dependency stream is checked, using the old checker's independent scalar path.
        let mut states = Vec::new();
        let state = inspect_probe_scoreboard(
            stream,
            if cold { 8 } else { 0 },
            !cold,
            false,
            |pc, regs| states.push((pc, *regs)),
        )
        .unwrap_or_else(|e| panic!("{name}: {e}"));
        let steps = states
            .iter()
            .enumerate()
            .map(|(seq, &(pc, regs))| {
                let inst = stream[pc];
                let next = states.get(seq + 1);
                let (op, reads, writes) = super::decode::decode(
                    &id.label(),
                    (pc * 8) as u32,
                    inst.hi,
                    inst.lo,
                    &regs,
                    false,
                )
                .unwrap();
                let writes = writes
                    .into_iter()
                    .map(|index| Register {
                        index: index as u8,
                        value: next.map_or(regs[index], |(_, regs)| regs[index]),
                    })
                    .collect();
                Step {
                    id: StepId { core: id, seq },
                    pc: (pc * 8) as u32,
                    word: word(inst),
                    imem_generation: 0,
                    reads,
                    writes,
                    next_pc: next.map(|(pc, _)| (pc * 8) as u32),
                    op,
                    work: Work::None,
                    spans: Vec::new(),
                    traffic: Default::default(),
                }
            })
            .collect();
        let report = replay(&trace(id, steps, cold), cal)
            .unwrap_or_else(|e| panic!("{name} cold={cold}: {e}"));
        check_leftovers(name, &state, &report.cores[0]);
    }
}

const LOCAL: CoreId = CoreId {
    cluster: 0,
    core: 0,
};
const GLOBAL: CoreId = CoreId {
    cluster: 0,
    core: 4,
};

fn dep(signal: u16, wait: u16) -> Op {
    Op::Dependency(Dependency {
        signal,
        wait,
        reset: true,
        ..Default::default()
    })
}

fn sync(unit: u8) -> Op {
    Op::Dma(crate::dma::DmaDecoded::Sync { unit })
}

#[test]
fn timing_allows_worker_restarts_only_after_a_done_wait() {
    let barrier = |signal, wait| {
        Op::Control(Control {
            sub: 0,
            signal,
            wait,
        })
    };
    let kicks = (0..4).map(|core_idx| {
        Op::Dma(crate::dma::DmaDecoded::LocalCoreKickMmio {
            core_idx,
            pulse_value: 1,
        })
    });
    let round = kicks.chain([
        barrier(0x0010, 0x03c8),
        barrier(0x0011, 0x0010),
        barrier(0x0011, 0x03d0),
    ]);
    let mut t = bare(GLOBAL, round.clone().chain(round).chain([Op::Halt]));
    let local_round = [
        barrier(0x1800, 0),
        barrier(0x0820, 0x1800),
        dep(0x0800, 0),
        sync(1),
        barrier(0x1840, 0x0840),
        Op::Halt,
    ];
    for core in 0..4 {
        let id = CoreId { cluster: 0, core };
        let mut worker = bare(id, local_round.into_iter().chain(local_round));
        let steps = &mut worker.cores[0].steps;
        let round_end = local_round.len();
        steps[round_end - 1].next_pc = None;
        for step in &mut steps[round_end..] {
            step.pc -= (round_end * 8) as u32;
            step.next_pc = step.next_pc.map(|pc| pc - (round_end * 8) as u32);
        }
        t.cores.extend(worker.cores);
    }
    let cal = Calibration::unit();
    replay(&t, &cal).unwrap();

    t.cores[0].steps[6].op = Op::Stall;
    let err = replay(&t, &cal).unwrap_err();
    assert!(
        matches!(&err, TimingError::Trace(msg) if msg.contains("duplicate kick")),
        "{err:?}"
    );
}

#[test]
fn timing_keeps_a_start_arrival_made_after_the_done_arrival() {
    let barrier = |signal, wait| {
        Op::Control(Control {
            sub: 0,
            signal,
            wait,
        })
    };
    // Round 2 has no start barrier. The controller is slow, so the cores have arrived for the start of
    // round 3 before it takes their done of round 2. That start must not count for round 2.
    let kicks = (0..4).map(|core_idx| {
        Op::Dma(crate::dma::DmaDecoded::LocalCoreKickMmio {
            core_idx,
            pulse_value: 1,
        })
    });
    let mut t = bare(
        GLOBAL,
        kicks
            .chain([barrier(0x0010, 0x03c8), barrier(0x0011, 0x0010)])
            .chain(std::iter::repeat_n(Op::Stall, 200))
            .chain([
                barrier(0x0011, 0x03d0),
                barrier(0x0011, 0x03d0),
                barrier(0x0010, 0x03c8),
                barrier(0x0011, 0x0010),
                barrier(0x0011, 0x03d0),
                Op::Halt,
            ]),
    );
    for core in 0..4 {
        let id = CoreId { cluster: 0, core };
        let round = [
            barrier(0x1800, 0),
            barrier(0x0820, 0x1800),
            dep(0x0800, 0),
            sync(1),
            barrier(0x1840, 0x0840),
        ];
        let steps = round
            .into_iter()
            .chain(round.into_iter().skip(2))
            .chain(round)
            .chain([Op::Halt]);
        t.cores.extend(bare(id, steps).cores);
    }
    replay(&t, &Calibration::unit()).unwrap();
}

#[test]
fn pending_reset_append_preserves_identity() {
    use super::scoreboard::Pending;
    let mut pending = Pending::default();
    for (seq, reset) in [false, true, false, false].into_iter().enumerate() {
        pending.record(
            StepId { core: LOCAL, seq },
            Dependency {
                channel: 9,
                reset,
                signal: seq as u16,
                flags: 0x413,
                ..Default::default()
            },
        );
    }
    let lists = pending.drain_mac();
    assert_eq!(
        lists[0]
            .iter()
            .map(|d| d.origin.unwrap().seq)
            .collect::<Vec<_>>(),
        [1, 2, 3]
    );
    assert!(lists[1].iter().all(|d| d.origin.is_none()));
    assert_eq!(lists[0][2].dep.flags, 0x413);
    assert!(pending.leftovers().is_empty());
}

#[test]
fn credit_fanout_exhaustion_and_atomic_exact_region_grant() {
    use super::scoreboard::Board;
    let mut board = Board::default();
    let id = StepId {
        core: LOCAL,
        seq: 1,
    };
    let grant = Grant {
        step: id,
        tick: 7,
        node: 0,
    };
    let region = |mask| Region {
        channel: 8,
        slot: 1,
        zero: 0,
        mask,
        address: 64,
        length: 3,
        tail: 0x801,
    };
    board.publish(6, (1 << 5) | (1 << 8), grant);
    board.declare(region(0), grant);
    board.declare(region((1 << 5) | (1 << 8)), grant);
    let u = Unit::Dma(0);
    assert_eq!(
        board.reserve(u, 5, 0xc040, id, 9).unwrap_err().region_mask,
        Some(32)
    );
    assert_eq!(board.leftovers().len(), 2);
    board.declare(region(32), grant);
    assert_eq!(board.reserve(u, 5, 0xc040, id, 9).unwrap().len(), 2);
    assert_eq!(
        board.reserve(Unit::Dma(3), 8, 0x40, id, 9).unwrap(),
        [grant]
    );
    assert_eq!(board.reserve(u, 5, 0x40, id, 9).unwrap_err().producers, [6]);
    assert_eq!(board.declarations[0].consumed_at, None);
    assert_eq!(board.declarations[2].consumed_at, Some(9));
    assert!(board.reserve(Unit::MacOut, 2, 3, id, 9).is_ok());
}

#[test]
fn captured_dynamic_operand_survives_later_scalar_write() {
    let mov = Op::Scalar {
        opcode: 0x20,
        sub: 0,
    };
    let mut t = bare(
        LOCAL,
        [
            mov,
            mov,
            dep(0, 0x40),
            sync(0),
            mov,
            dep(1 << 5, 0),
            sync(1),
            Op::Halt,
        ],
    );
    let steps = &mut t.cores[0].steps;
    steps[0].writes.push(Register {
        index: 46,
        value: 0,
    });
    steps[1].writes.push(Register {
        index: 47,
        value: 0x40,
    });
    let ins = Instruction::dyn_dep(false, 0, 46, 47);
    let mut regs = [0; 64];
    regs[47] = 0x40;
    let (op, reads, _) = super::decode::decode("local", 16, ins.hi, ins.lo, &regs, false).unwrap();
    steps[2].op = op;
    steps[2].reads = reads;
    steps[4].writes.push(Register {
        index: 47,
        value: 1 << 3,
    });
    let report = replay(&t, &Calibration::unit()).unwrap();
    let consumer = report
        .events
        .iter()
        .find(|e| e.step.seq == 3 && e.unit == Unit::Dma(0))
        .unwrap();
    assert_eq!(consumer.credit_sources[0].step.seq, 6);
    assert!(consumer.start > consumer.issue);
    assert_eq!(consumer.descriptor.unwrap().seq, 2);
}

#[test]
fn full_fence_cannot_fetch_future_credit_producer() {
    let t = bare(
        LOCAL,
        [
            dep(0, 0x40),
            sync(0),
            Op::Fence,
            dep(0x20, 0),
            sync(1),
            Op::Halt,
        ],
    );
    let TimingError::Deadlock(graph) = replay(&t, &Calibration::unit()).unwrap_err() else {
        panic!()
    };
    assert!(
        graph
            .nodes
            .iter()
            .any(|n| n.pc == 8 && n.missing.producers == [6] && n.waiting == 1)
    );
    assert!(
        graph
            .nodes
            .iter()
            .any(|n| n.pc == 16 && n.reason == Stall::Fence)
    );
    assert!(graph.nodes.iter().all(|n| n.pc <= 16));
}

#[test]
fn both_boot_seeds_are_opt_in() {
    for (id, wait, unit) in [(LOCAL, 0x40, 1), (GLOBAL, 1, 0)] {
        let mut t = bare(id, [dep(0, wait), sync(unit), Op::Halt]);
        let cal = Calibration::unit();
        assert!(matches!(replay(&t, &cal), Err(TimingError::Deadlock(_))));
        t.cold = true;
        t.cores[0].precomputed_bootstrap = true;
        assert!(
            replay(&t, &cal).unwrap().cores[0]
                .credit_leftovers
                .is_empty()
        );
        t.cold = false;
        assert!(matches!(replay(&t, &cal), Err(TimingError::Trace(_))));
    }
}

#[test]
fn waiting_depth_is_independent_of_active_slots() {
    let mut cal = Calibration::unit();
    cal.unit_cost = false;
    cal.estimate("prime_sfu", 9.0);
    cal.test_limits(1, 1);
    let t = bare(
        LOCAL,
        [Op::Sfu(0x10), Op::Sfu(0x10), Op::Sfu(0x10), Op::Halt],
    );
    let report = replay(&t, &cal).unwrap();
    assert!(report.cores[0].stalls[&Stall::FifoFull] > 0);
    assert_eq!(report.cores[0].unit_busy_cycles["SFU"], 27);
    cal.test_limits(1, 3);
    let pipelined = replay(&t, &cal).unwrap();
    assert!(!pipelined.cores[0].stalls.contains_key(&Stall::FifoFull));
    assert_eq!(pipelined.cores[0].unit_busy_cycles["SFU"], 11);
}

fn vec_step() -> Work {
    Work::Vec {
        pixels: 1,
        taps: 1,
        visits: 1,
        scattered_rows: 0,
        pwl: false,
    }
}

#[test]
fn initiation_interval_and_latency_are_independent() {
    let mut cal = Calibration::unit();
    cal.unit_cost = false;
    for (x, overhead) in [("II", 2.0), ("L", 6.0)] {
        for (term, v) in [("v0", overhead), ("pixel", 0.0), ("tap", 0.0)] {
            cal.estimate(&format!("vec.{x}.{term}.00"), v);
        }
    }
    for chained in [false, true] {
        let mut program = Vec::new();
        let m = 4;
        for i in 0..m {
            if chained {
                program.push(dep(8, if i == 0 { 0 } else { 8 }));
            }
            program.push(Op::Vec(0));
        }
        program.push(Op::Halt);
        let mut t = bare(LOCAL, program);
        for s in &mut t.cores[0].steps {
            if s.op == Op::Vec(0) {
                s.work = vec_step();
            }
        }
        let r = replay(&t, &cal).unwrap();
        let starts = r
            .events
            .iter()
            .filter(|s| s.unit == Unit::Vec)
            .collect::<Vec<_>>();
        let duration = starts.last().unwrap().completion - starts[0].start;
        assert_eq!(duration, if chained { m * 6 } else { 6 + (m - 1) * 2 });
    }
}

#[test]
fn strict_war_requires_a_causal_edge_and_honors_stride_holes() {
    let mut t = bare(LOCAL, [Op::Vec(0), Op::Sfu(0x10), Op::Halt]);
    let span = |access, bytes| Span {
        access,
        space: Space::Act(0),
        owner: Owner::Core(LOCAL),
        bytes,
        version: None,
    };
    t.cores[0].steps[0].work = vec_step();
    t.cores[0].steps[0].spans = vec![span(Access::Read, 0..64), span(Access::Read, 128..192)];
    t.cores[0].steps[1].spans = vec![span(Access::Write, 64..128)];
    let mut cal = Calibration::unit();
    cal.hazard = HazardMode::Strict;
    assert!(replay(&t, &cal).is_ok());
    t.cores[0].steps[1].spans[0].bytes = 32..96;
    let TimingError::Unverified(c) = replay(&t, &cal).unwrap_err() else {
        panic!()
    };
    assert_eq!(c.kind, HazardKind::War);
    assert_eq!((c.earlier_pc, c.later_pc, c.bytes.clone()), (0, 8, 32..64));
    cal.unit_cost = false;
    cal.estimate("vec.L.v0.00", 10.0);
    cal.hazard = HazardMode::Exploratory;
    let r = replay(&t, &cal).unwrap();
    assert!(r.added_cycles > 0);
    assert_eq!(r.conflicts.len(), 1);
}

#[test]
fn a_read_without_a_wait_for_its_write_is_unordered() {
    let gaps = |ops: Vec<Op>| {
        let mut t = bare(LOCAL, ops);
        let last = t.cores[0].steps.len() - 2;
        let writer = t.cores[0].steps[0].id;
        let span = |access, version| Span {
            access,
            space: Space::Act(0),
            owner: Owner::Core(LOCAL),
            bytes: 0..64,
            version,
        };
        t.cores[0].steps[0].work = vec_step();
        t.cores[0].steps[0].spans = vec![span(Access::Write, None)];
        t.cores[0].steps[last].spans = vec![span(Access::Read, Some(writer))];
        let open = unordered(&t).unwrap();
        open.into_iter().map(|(gap, _)| gap).collect::<Vec<_>>()
    };
    let (write, read) = (Op::Vec(0), Op::Sfu(0x10));
    assert_eq!(gaps(vec![write, read, Op::Halt]), [OrderGap::EarlyRead]);
    assert_eq!(gaps(vec![write, Op::Fence, read, Op::Halt]), []);
}

#[test]
fn input_reloads_are_unordered_unless_the_barrier_words_wait_for_all_units() {
    let cases = generate_replay_grid_probe_suite(ReplayGrid::Reload);
    for (mode, gap) in [
        (CharMode::Single, Some(OrderGap::Reload)),
        (CharMode::Global8, None),
    ] {
        let case = cases.iter().find(|c| c.mode == mode).unwrap();
        let p = case.build(1).unwrap();
        let input: Vec<i8> = p.raw_input.iter().map(|&b| b as i8).collect();
        let mut vm = Npu40Vm::new(VmConfig::default()).unwrap();
        let mut prog = vm.load_n40(&p.n40).unwrap();
        for id in 0..2 {
            let trace = capture(&mut vm, &mut prog, &[&input], &Dispatch { id })
                .unwrap()
                .1;
            let open = unordered(&trace).unwrap();
            assert_eq!(open.first().map(|o| o.0), gap, "{mode:?}");
            assert!(open.iter().all(|o| Some(o.0) == gap), "{mode:?}");
        }
    }
}

#[test]
fn calibration_rejects_invalid_schema_parameters_and_identity() {
    use super::scoreboard::UNITS;

    let json = include_bytes!("calibration/unit.json");
    let platform = Platform::simulator_default();
    let base: serde_json::Value = serde_json::from_slice(json).unwrap();
    let reject = |edit: fn(&mut serde_json::Value)| {
        let mut v = base.clone();
        edit(&mut v);
        assert!(
            load(&serde_json::to_vec(&v).unwrap(), &platform).is_err(),
            "{v}"
        );
    };
    assert!(load(json, &platform).is_ok());
    assert!(Calibration::built_in("default").is_some());
    assert!(Calibration::built_in("nominal").is_some());
    assert!(Calibration::built_in("unit").is_some());
    assert!(Calibration::built_in("unknown").is_none());
    reject(|v| {
        v["params"]
            .as_object_mut()
            .unwrap()
            .remove("mac.L.rk.W8.A16.O16");
    });
    reject(|v| v["params"]["unknown"] = v["params"]["stall"].clone());
    reject(|v| v["params"]["stall"]["range"] = serde_json::json!([2, 1]));
    reject(|v| v["params"]["stall"]["estimate"] = serde_json::Value::Null);
    reject(|v| v["params"]["stall"]["status"] = "fitted".into());
    reject(|v| {
        v["params"]["stall"]
            .as_object_mut()
            .unwrap()
            .remove("estimate");
    });
    reject(|v| v["params"]["ddr.chip.read"]["range"] = serde_json::json!([0, 2]));
    reject(|v| v["platform"]["firmware"] = "other".into());
    reject(|v| v["policy"]["completion"] = "quantized_halt".into());
    let nonfinite =
        std::str::from_utf8(json)
            .unwrap()
            .replacen("\"estimate\": 1,", "\"estimate\": 1e999,", 1);
    assert!(load(nonfinite.as_bytes(), &platform).is_err());
    let mut finite = base.clone();
    finite["policy"]["queues"] = "finite".into();
    let params = finite["params"].as_object_mut().unwrap();
    for unit in UNITS {
        for prefix in ["Q", "A"] {
            params.insert(
                format!("{prefix}.{unit}"),
                serde_json::json!({
                    "unit": "count",
                    "range": [1, 256],
                    "estimate": 1,
                    "ci95": null,
                    "status": "assumed",
                    "evidence": ["synthetic finite-queue test"],
                }),
            );
        }
    }
    assert!(load(&serde_json::to_vec(&finite).unwrap(), &platform).is_ok());
    finite["params"]["Q.u0"]["range"] = serde_json::json!([1.2, 256]);
    assert!(load(&serde_json::to_vec(&finite).unwrap(), &platform).is_err());
}

#[test]
fn mac_tile_terms_and_final_output_are_independent_of_dep_flags() {
    use super::cost::{Part, cost};
    use crate::MacWeightFormat;
    let mut cal = Calibration::unit();
    cal.unit_cost = false;
    let mut program = bare(LOCAL, [Op::Mac(0), Op::Halt]);
    let step = &mut program.cores[0].steps[0];
    let work = |tiles, final_pass| Work::Mac {
        format: MacWeightFormat::W8,
        a16: true,
        o16: true,
        first: true,
        final_pass,
        tiles,
        rows: 4,
        visits: 4 * tiles,
    };
    step.work = work(1, false);
    let one = cost(step, Unit::Mac0, Part::Mac, &cal).unwrap();
    let partial = cost(step, Unit::MacOut, Part::Out, &cal).unwrap();
    step.work = work(4, true);
    let four = cost(step, Unit::Mac0, Part::Mac, &cal).unwrap();
    let final_cost = cost(step, Unit::MacOut, Part::Out, &cal).unwrap();
    assert_eq!(four.latency - one.latency, 3 * (1 + 4));
    assert!(final_cost.latency > partial.latency);
}

fn pack_trace(mode: LatencyExecMode, chunk_bytes: u64) -> NativeTrace {
    use crate::dma::{DmaDecoded, decode_dma_op};

    let load = |unit: u32| {
        Op::Dma(
            decode_dma_op(
                "test",
                0,
                0x0c00_0000 | (unit << 21),
                0x800,
                &[0; 64],
                false,
            )
            .unwrap(),
        )
    };
    let kick = |core_idx| {
        Op::Dma(DmaDecoded::LocalCoreKickMmio {
            core_idx,
            pulse_value: 1,
        })
    };
    let mut t = bare(GLOBAL, [load(0), kick(0), kick(1), Op::Halt]);
    t.mode = mode;
    let read = (Access::Read, Space::Ddr, Owner::Bank(8));
    t.cores[0].steps[0].traffic.insert(read, 128); // Controller code
    let probe = n40c_target::build_compile_gemm_probe("input", "", 64, 64, 8);
    let mut desc = probe.n40.bundles[0].inputs[0].clone();
    desc.padded_shape = [1, 1, 128];
    t.inputs.push((desc, 0));
    for core in 0..2 {
        let id = CoreId { cluster: 0, core };
        let store = Op::Dma(decode_dma_op("test", 0, 0x0ca0_0000, 8, &[0; 64], false).unwrap());
        let mut worker = bare(id, [load(0), load(0), load(1), Op::Mac(0), store, Op::Halt]);
        let steps = &mut worker.cores[0].steps;
        for step in &mut steps[..2] {
            step.traffic.insert(read, chunk_bytes);
            step.traffic
                .insert((Access::Write, Space::Act(0), Owner::Core(id)), chunk_bytes);
        }
        steps[2].traffic.insert(read, 256);
        steps[3].work = Work::Mac {
            format: crate::MacWeightFormat::W8,
            a16: true,
            o16: true,
            first: true,
            final_pass: true,
            tiles: 1,
            rows: 1,
            visits: 1,
        };
        steps[4]
            .traffic
            .insert((Access::Write, Space::Ddr, Owner::Bank(9)), 64);
        t.cores.extend(worker.cores);
    }
    t
}

#[test]
fn pack_ddr_floor_counts_both_directions_and_charges_rereads_once() {
    let mut cal = Calibration::unit();
    cal.set_clock_mhz(1000.0).unwrap();
    let mut profile = PackDispatchProfile::from_calibration(&cal, 25.0, 20.0, 5.0).unwrap();
    profile.ddr_bytes_per_us = 128.0;
    for (chunk, bytes, extra) in [(64, 1024, 0.0), (128, 1280, 5.0)] {
        let mut t = pack_trace(LatencyExecMode::Global8, chunk);
        t.cold = true;
        let report = replay(&t, &cal).unwrap();
        let before = serde_json::to_vec(&report).unwrap();
        let e = profile.estimate(&t, &report).unwrap();
        assert_eq!(e.ddr_bytes, bytes);
        assert_eq!(e.ddr_us, bytes as f64 / 128.0);
        assert!(e.halt_us < e.ddr_us);
        assert_eq!(e.rereads_input, extra > 0.0);
        assert_eq!(e.reread_us, extra);
        assert_eq!(e.total_us, e.ddr_us + 25.0 + extra);
        assert_eq!(before, serde_json::to_vec(&report).unwrap());
    }
}

#[test]
fn pack_warm_halt_uses_mode_term_and_ignores_completion_lattice() {
    let mut cal = Calibration::unit();
    cal.set_clock_mhz(1.0).unwrap();
    cal.completion = Some(CompletionModel {
        phase_ns: 100_000.0,
        period_ns: 10_000.0,
        threshold_ns: 4_000.0,
        tail_ns: None,
    });
    let nominal = Calibration::built_in("nominal").unwrap();
    let profile = PackDispatchProfile::from_calibration(&nominal, 25.0, 20.0, 0.0).unwrap();
    assert_eq!(profile.ddr_bytes_per_us, 64_000.0);
    for (mode, host) in [
        (LatencyExecMode::Global4, 20.0),
        (LatencyExecMode::Global8, 25.0),
    ] {
        let t = pack_trace(mode, 64);
        let report = replay(&t, &cal).unwrap();
        let e = profile.estimate(&t, &report).unwrap();
        assert_ne!(report.ns, report.driver_completion_ns);
        assert!(e.halt_us > e.ddr_us);
        assert_eq!(e.host_us, host);
        assert_eq!(e.total_us, report.ns.unwrap() / 1000.0 + host);
    }
}

#[test]
fn pack_estimate_requires_compatible_trace_clock_and_finite_costs() {
    let mut t = pack_trace(LatencyExecMode::Global8, 64);
    let mut cal = Calibration::unit();
    cal.clock_mhz = None;
    assert!(PackDispatchProfile::from_calibration(&cal, 25.0, 20.0, 5.0).is_none());
    let profile = PackDispatchProfile {
        ddr_bytes_per_us: 64_000.0,
        global8_host_us: 25.0,
        global4_host_us: 20.0,
        reread_us: 5.0,
    };
    assert!(profile.estimate(&t, &replay(&t, &cal).unwrap()).is_none());
    cal.set_clock_mhz(1000.0).unwrap();
    let report = replay(&t, &cal).unwrap();
    for rate in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let invalid = PackDispatchProfile {
            ddr_bytes_per_us: rate,
            ..profile
        };
        assert!(invalid.estimate(&t, &report).is_none());
    }
    t.dispatch.id += 1;
    assert!(profile.estimate(&t, &report).is_none());
    t.dispatch.id -= 1;
    t.cores[0].steps[0]
        .traffic
        .insert((Access::Read, Space::Ddr, Owner::Bank(8)), u64::MAX);
    assert!(profile.estimate(&t, &report).is_none());
    t.cores[0].steps[0].traffic.clear();
    let Work::Mac { format, .. } = &mut t.cores[1].steps[3].work else {
        unreachable!()
    };
    *format = crate::MacWeightFormat::W4;
    assert!(profile.estimate(&t, &report).is_none());
}

#[test]
fn report_and_perfetto_order_are_repeatable() {
    let mut cal = Calibration::unit();
    cal.unit_cost = false;
    cal.estimate("prime_sfu", 8.0);
    cal.set_clock_mhz(1000.0).unwrap();
    let t = bare(LOCAL, [Op::Sfu(0x10), Op::Sfu(0x10), Op::Fence, Op::Halt]);
    let r = replay(&t, &cal).unwrap();
    let again = replay(&t, &cal).unwrap();
    assert_eq!(r.ns, Some(r.cycles as f64));
    assert_eq!(
        serde_json::to_vec(&r).unwrap(),
        serde_json::to_vec(&again).unwrap()
    );
    cal.completion = Some(CompletionModel {
        phase_ns: 10_000.0,
        period_ns: 10_000.0,
        threshold_ns: 4_000.0,
        tail_ns: None,
    });
    let quantized = replay(&t, &cal).unwrap();
    assert_eq!(quantized.cycles, r.cycles);
    assert_eq!(quantized.ns, r.ns);
    assert_eq!(quantized.driver_completion_ns, Some(10_000.0));
    let mut out = Vec::new();
    write_perfetto(&mut out, &[&r]).unwrap();
    let mut test = Vec::new();
    write_perfetto(&mut test, &[&again]).unwrap();
    assert_eq!(out, test);
    let json: serde_json::Value = serde_json::from_slice(&out).unwrap();
    let sfu: Vec<_> = json["traceEvents"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["cat"] == "SFU")
        .collect();
    assert_eq!(sfu.len(), 2);
    assert_ne!(sfu[0]["tid"], sfu[1]["tid"]);
}

#[test]
fn token_only_mac_diagnostic_classifies_unsatisfied_join() {
    let mac = |channel, signal, wait| {
        Op::Dependency(Dependency {
            channel,
            signal,
            wait,
            reset: true,
            ..Default::default()
        })
    };
    let trace = bare(
        LOCAL,
        [
            mac(9, 0x40, 0),
            mac(5, 0, 0x40),
            Op::Mac(0x20),
            dep(2, 1),
            sync(1),
            Op::Halt,
        ],
    );
    assert!(matches!(
        replay(&trace, &Calibration::unit()),
        Err(TimingError::MacMapping(_))
    ));
}

#[test]
fn completion_tail_stops_the_lattice_after_its_second_level() {
    let tail = CompletionModel {
        period_ns: 10_000.0,
        phase_ns: 10_000.0,
        threshold_ns: 4_000.0,
        tail_ns: Some(12_000.0),
    };
    assert_eq!(tail.predict_ns(3_000.0), 10_000.0);
    assert_eq!(tail.predict_ns(5_000.0), 20_000.0);
    assert_eq!(tail.predict_ns(20_000.0), 32_000.0);
    let lattice = CompletionModel {
        tail_ns: None,
        ..tail
    };
    assert_eq!(lattice.predict_ns(20_000.0), 30_000.0);
}
