// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Compare the emitted Global8 prompt programs in the functional VM. Count
//! the DDR side of actual transfers, including repeated reads of one range.

use n40c_container::{BlobKind, MmaEntry, N40File, TailSection};
use n40c_quant::encode_a16_s8s8_vec;
use n40c_sim::timing::{self, Access, Calibration, Dispatch, NativeTrace, Space};
use n40c_sim::{Npu40Vm, VmConfig, validate_container};
use n40c_target::{
    Npu40GemmIsaKnobs, Npu40GemmSpec, BatchedGemmKnobs, CoreMode, compile_npu40_gemm_variants,
    pack_batched_activations_planar_tile_major, verify_probe_scoreboard,
};

#[derive(Clone, Copy, Debug)]
struct Shape {
    bits: u8,
    k: usize,
    n: usize,
}

impl Shape {
    fn compile(self, rows: &[usize], reuse: bool) -> N40File {
        self.compile_in_mode(rows, reuse, CoreMode::Global8)
    }

    fn compile_in_mode(self, rows: &[usize], reuse: bool, core_mode: CoreMode) -> N40File {
        let Self { k, n, bits } = self;
        let mut next = random();
        let mut weights: Vec<i8> = (0..k * n)
            .map(|_| match bits {
                6 => (next() % 64) as i8 - 34,
                8 => ((next() % 255) as i16 - 127) as i8,
                _ => (next() % 16) as i8 - 8,
            })
            .collect();
        // The first channel drives the accumulator into saturation on long
        // inputs, then reverses sign. The other channels exercise rounding.
        let extreme = match bits {
            4 => 7,
            6 => 29,
            _ => 127,
        };
        weights[..k / 2].fill(extreme);
        weights[k / 2..k].fill(-extreme);
        let scales: Vec<f32> = (0..n).map(|i| 0.004 + 0.0001 * (i % 7) as f32).collect();
        let output: Vec<f32> = scales
            .iter()
            .map(|s| s * (1u32 << (bits - 1)) as f32 * (k as f32).sqrt() / 6000.0)
            .collect();
        let spec = Npu40GemmSpec {
            name: "prompt_inputs",
            m: 1,
            k,
            n,
            bits,
            w_q: &weights,
            w_scales: &scales,
            bias: None,
            in_scale: 1.0 / 8159.0,
            out_scale: output[0],
            out_scales: Some(&output),
            n40_version: 8,
            core_mode,
            knobs: Npu40GemmIsaKnobs {
                reuse_prompt_inputs: reuse,
                ..Npu40GemmIsaKnobs::default().with_act_bits(16, 16)
            },
        };
        let file = compile_npu40_gemm_variants(&spec, rows, BatchedGemmKnobs::default()).unwrap();
        let report = validate_container(&file);
        assert!(
            report.is_ok(),
            "{self:?} reuse={reuse}: {:?}",
            report.findings
        );
        if reuse {
            let TailSection::V8InbIvg { inb, .. } = &file.bundles[0].tail else {
                panic!("missing prompt programs for {self:?}");
            };
            for (i, entry) in inb.iter().enumerate() {
                if entry.variant_id == 0 || entry.blob.kind != BlobKind::Instructions {
                    continue;
                }
                let insts = n40c_isa::decode_stream(&entry.blob.data).unwrap();
                let is_global = insts
                    .iter()
                    .any(|w| w.major_opcode() == 0x0c && w.lo == 0x0101_0801);
                let m = rows[entry.variant_id as usize - 1];
                for (start, pc, warm) in [("cold", 8, false), ("warm", 0, true)] {
                    verify_probe_scoreboard(&insts, pc, warm, is_global).unwrap_or_else(|e| {
                        panic!("{self:?} M={m} stream {i} {start} scoreboard: {e}")
                    });
                }
            }
        }
        file
    }

    fn input(self, rows: usize) -> Vec<i8> {
        let mut next = random();
        let mut bytes = Vec::new();
        for row in 0..rows {
            let mut q: Vec<i32> = (0..self.k)
                .map(|_| (next() % 16319) as i32 - 8159)
                .collect();
            if row == 0 {
                q.fill(if self.bits == 6 { 8159 } else { 32636 });
            }
            if self.bits == 6 {
                let high: Vec<i32> = q.iter().map(|v| 4 * v).collect();
                bytes.extend(encode_a16_s8s8_vec(&high));
            }
            bytes.extend(encode_a16_s8s8_vec(&q));
        }
        if rows > 1 {
            let tiles = bytes.len() / (rows * 128);
            bytes = pack_batched_activations_planar_tile_major(&bytes, rows, tiles, true, 32);
        }
        bytes.into_iter().map(|b| b as i8).collect()
    }
}

fn random() -> impl FnMut() -> u32 {
    let mut state = 0x1a2b3c4du32;
    move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Traffic {
    inputs: u64,
    weights: u64,
    outputs: u64,
}

fn traffic(trace: &NativeTrace) -> Traffic {
    assert_eq!(trace.undecoded, None);
    let mut bytes = Traffic::default();
    for step in trace.cores.iter().flat_map(|c| &c.steps) {
        let mut read = 0u64;
        for (&(access, space, _), &amount) in &step.traffic {
            match (access, space) {
                (Access::Read, Space::Ddr) => read += amount,
                (Access::Write, Space::Ddr) => bytes.outputs += amount,
                _ => {}
            }
        }
        if read != 0 {
            for &(access, space, _) in step.traffic.keys() {
                match (access, space) {
                    (Access::Write, Space::Act(_)) => bytes.inputs += read,
                    (Access::Write, Space::Weight(_)) => bytes.weights += read,
                    _ => {}
                }
            }
        }
    }
    bytes
}

fn run(
    file: &N40File,
    rows: usize,
    input: &[i8],
    timing: Option<&Calibration>,
) -> (Vec<i8>, Traffic, u64) {
    let mut vm = Npu40Vm::new(VmConfig::default()).unwrap();
    let mut program = vm.load_n40_variant(file, rows).unwrap();
    let (result, trace) =
        timing::capture(&mut vm, &mut program, &[input], &Dispatch::default()).unwrap();
    let counts = traffic(&trace);
    let cycles = timing.map_or(0, |cal| {
        let report = timing::replay(&trace, cal).unwrap();
        println!(
            "timing conflicts={} added_cycles={}",
            report.conflicts.len(),
            report.added_cycles
        );
        report.cycles
    });
    drop(trace);
    let mut output = result.outputs.into_iter().next().unwrap().data_i8;
    if timing.is_none() {
        // Change the input on warm entry to catch stale SRAM contents.
        let zeros = vec![0; input.len()];
        let warm = vm.execute_loaded(&mut program, &[&zeros]).unwrap();
        output.extend_from_slice(&warm.outputs[0].data_i8);
    }
    (output, counts, cycles)
}

#[test]
fn prompt_bytes_and_results() {
    // The small row counts and short tails have no card receipts.
    n40c_sim::vm::rule5::allow_unproven_replays_in_tests();
    for bits in [4, 6, 8] {
        // Each case gives the number of full input reads across the workers at M=63 and M=64.
        // Zero marks an input that does not fit and keeps the original schedule.
        for (k, n, copies) in [
            (128, 64, 1),
            (256, 8 * 64, 8),
            // Give the first worker seven groups so it takes the loop branch.
            (if bits == 6 { 1152 } else { 2112 }, 49 * 64 - 7, 8),
            (4096, 17 * 64, if bits == 6 { 4 } else { 8 }),
            (if bits == 6 { 6144 } else { 8256 }, 25 * 64 - 1, 0),
        ] {
            let shape = Shape { k, n, bits };
            let variants = [2, 63, 64];
            let before = shape.compile(&variants, false);
            let after = shape.compile(&variants, true);
            for m in [1, 2, 63, 64] {
                let input = shape.input(m);
                let (want, old, _) = run(&before, m, &input, None);
                let (got, new, _) = run(&after, m, &input, None);
                assert!(got == want, "{shape:?} M={m}");
                let groups = n.div_ceil(64);
                if m <= 2 {
                    assert_eq!(new, old);
                    assert!(new.inputs >= input.len() as u64);
                    if m == 2 {
                        assert_eq!(new.inputs, (groups.min(8) * input.len()) as u64);
                    }
                    continue;
                }
                if copies == 0 {
                    assert_eq!(new, old, "{shape:?} M={m}");
                    continue;
                }
                assert_eq!(new.inputs, (copies * input.len()) as u64, "{shape:?} M={m}");
                if k > 256 {
                    assert_eq!(old.inputs, (groups * input.len()) as u64);
                    assert!(new.inputs < old.inputs);
                }
                let weight = (k * groups * 64 * usize::from(bits) / 8) as u64;
                assert_eq!(old.weights, weight);
                assert_eq!(new.weights, if copies == 4 { 2 * weight } else { weight });
                assert_eq!(new.outputs, (groups * m * 128) as u64);
                assert_eq!(new.outputs, old.outputs);
            }
        }
    }
}

#[test]
fn keep_the_original_schedule_without_room_or_savings() {
    n40c_sim::vm::rule5::allow_unproven_replays_in_tests();
    for (bits, k, m) in [(4, 4096, 64), (8, 9216, 64), (6, 12288, 64), (6, 4096, 128)] {
        let shape = Shape { bits, k, n: 8 * 64 };
        let input = shape.input(m);
        let before = run(&shape.compile(&[m], false), m, &input, None);
        let after = run(&shape.compile(&[m], true), m, &input, None);
        assert!(before == after, "{shape:?} M={m}");
    }
}

#[test]
fn full_slots_at_128_rows_preserve_the_eight_tile_passes() {
    n40c_sim::vm::rule5::allow_unproven_replays_in_tests();
    for (bits, k) in [(4, 4096), (6, 2048), (8, 4096)] {
        let shape = Shape { bits, k, n: 9 * 64 };
        let input = shape.input(128);
        let (want, old, _) = run(&shape.compile(&[128], false), 128, &input, None);
        let (got, new, _) = run(&shape.compile(&[128], true), 128, &input, None);
        assert!(got == want, "{shape:?}");
        assert_eq!(new.inputs, 4 * input.len() as u64);
        assert_eq!(old.inputs, 9 * input.len() as u64);
        assert_eq!(new.weights, 2 * old.weights);
    }
}

#[test]
fn reuse_without_a_second_weight_read() {
    n40c_sim::vm::rule5::allow_unproven_replays_in_tests();
    for (mode, m, bits, k, groups, copies) in [
        (CoreMode::Global4, 64, 4, 3200, 9, 4),
        (CoreMode::Global4, 128, 4, 2048, 9, 4),
        (CoreMode::Global8, 128, 4, 2048, 9, 8),
        (CoreMode::Global8, 128, 8, 2048, 17, 8),
    ] {
        let shape = Shape {
            bits,
            k,
            n: groups * 64,
        };
        let input = shape.input(m);
        let before = shape.compile_in_mode(&[m], false, mode);
        let after = shape.compile_in_mode(&[m], true, mode);
        let (want, old, _) = run(&before, m, &input, None);
        let (got, new, _) = run(&after, m, &input, None);
        assert!(want == got, "{shape:?} {mode:?}");
        assert_eq!(old.inputs, (groups * input.len()) as u64);
        assert_eq!(new.inputs, (copies * input.len()) as u64);
        assert_eq!(new.weights, old.weights);
        assert_eq!(new.outputs, old.outputs);
    }
}

#[test]
fn reject_wrong_half_and_overflow() {
    n40c_sim::vm::rule5::allow_unproven_replays_in_tests();
    let shape = Shape {
        bits: 6,
        k: 4096,
        n: 9 * 64,
    };
    let valid = shape.compile(&[64], true);
    let valid = N40File::parse(&valid.to_bytes()).unwrap();
    assert!(validate_container(&valid).is_ok());
    let assert_rejected = |bad: &N40File, reason: &str| {
        let report = validate_container(bad);
        assert!(
            report.errors().any(|f| f.message.contains(reason)),
            "expected {reason}: {:?}",
            report.findings
        );
    };
    // Move the second line within the group, then beyond the output buffer.
    // Also move an input line and falsify a worker's MAC row count.
    for (reg, value, reason) in [
        (44, 2048, "assigned output rows"),
        (44, u32::MAX, "DMA_STORE u=5 strided extent"),
        (20, 2048, "assigned input rows"),
        (8, 64, "MAC_EXEC M=64"),
    ] {
        let mut bad = valid.clone();
        let TailSection::V8InbIvg { inb, .. } = &mut bad.bundles[0].tail else {
            panic!("missing prompt program");
        };
        let entry = inb
            .iter_mut()
            .find(|e| e.variant_id == 1 && e.blob.kind == BlobKind::Instructions)
            .unwrap();
        let mut words = n40c_isa::decode_stream(&entry.blob.data).unwrap();
        let word = words
            .iter_mut()
            .find(|w| w.hi == (0x2000_0000 | reg))
            .unwrap();
        word.lo = value;
        entry.blob.data = n40c_isa::encode_stream(&words);
        bad.recompute_checksums();
        assert_rejected(&bad, reason);
    }

    let mut meta = valid.mma[0].decode_json().unwrap();
    meta["n40c_sim"]["gemm_variants_v1"]["variants"][1]
        .as_object_mut()
        .unwrap()
        .remove("row_splits");
    let mut bad = valid.clone();
    bad.mma[0] = MmaEntry::from_json(bad.mma[0].schema_flags, &meta);
    bad.recompute_checksums();
    assert_rejected(&bad, "strided DMA_STORE u=5 requires row_splits: 2");

    let mut meta = valid.mma[0].decode_json().unwrap();
    meta["n40c_sim"]["ops"][0]["kind"]["Linear"]["bits"] = 2.into();
    bad.mma[0] = MmaEntry::from_json(bad.mma[0].schema_flags, &meta);
    bad.recompute_checksums();
    assert_rejected(&bad, "GEMM row split requires W4, W6 or W8");
}

fn calibration() -> Calibration {
    Calibration::built_in("default").unwrap()
}

#[test]
#[ignore = "full-size one-layer simulator timing"]
fn time_prompt_layer() {
    let cal = calibration();
    let mut census = n40c_sim::vm::rule5::Census::default();
    let mib = 1 << 20;
    for bits in [4, 6] {
        let mut cycles = [0u64; 2];
        for (k, n, old_mib, new_mib) in [
            (4096, 6144, 48, 4),
            (4096, 4096, 32, 4),
            (4096, 24576, 192, 4),
            (12288, 4096, 96, if bits == 4 { 36 } else { 132 }),
        ] {
            let shape = Shape { bits, k, n };
            let input = shape.input(64);
            let mut reference = None;
            for (i, reuse) in [false, true].into_iter().enumerate() {
                let file = shape.compile(&[64], reuse);
                if reuse {
                    census.inspect(&file).unwrap();
                }
                let (output, count, ticks) = run(&file, 64, &input, Some(&cal));
                let inputs = if reuse {
                    new_mib
                } else {
                    old_mib * if bits == 6 { 2 } else { 1 }
                };
                let weight_copies = if reuse && (bits == 6 || k == 12288) {
                    2
                } else {
                    1
                };
                assert_eq!(count.inputs, inputs * mib);
                assert_eq!(
                    count.weights,
                    weight_copies * (k * n * usize::from(bits) / 8) as u64
                );
                assert_eq!(count.outputs, (128 * n) as u64);
                if let Some(want) = reference.take() {
                    assert!(output == want, "{shape:?}");
                } else {
                    reference = Some(output);
                }
                cycles[i] += ticks;
                println!(
                    "W{bits} {k}x{n} reuse={reuse} {count:?} {ticks} cycles {:.4} ms",
                    ticks as f64 / 1_250_000.0
                );
            }
        }
        println!(
            "W{bits} layer, 64 rows, before/after ms {:?}",
            cycles.map(|c| c as f64 / 1_250_000.0)
        );
    }
    for key in census.replays_without_precedent() {
        println!("needs a card probe {key:?}");
    }
}
