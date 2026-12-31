// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use std::collections::BTreeMap;
use std::fmt::Write;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};
use n40c_container::NPU40_DRAM_BASE_ADDR;
use n40c_sim::{Npu40Vm, VmConfig, VmMode};
use n40c_target::{
    ArchGap, CHAR_MAX_BYTES, CHAR_MAX_DEVICE_US, CHAR_MAX_PROGRAMS, CHAR_SUITE, CharCase,
    CharFamily, CharManifestEntry, CharMode, CharProbe, CharSuiteManifest, OffloadVecOp,
    ReplayGrid, generate_arch_dma_probe_suite, generate_arch_gap_probe_suite,
    generate_arch_mac_probe_suite, generate_arch_spm_probe_suite, generate_char_probe_suite,
    generate_offload_cmax_probe_suite, generate_offload_vec_probe_suite,
    generate_replay_grid_probe_suite, generate_w4b_probe_suite, generate_w4c_probe_suite,
    validate_char_probe,
};

struct Artifact {
    entry: CharManifestEntry,
    n40: Vec<u8>,
    input: Vec<u8>,
    expected: Option<Vec<u8>>,
    alternatives: Vec<Vec<u8>>,
}

const SKIPPED: &str = include_str!("../../../docs/char-suite/SKIPPED.md");

struct LatencyCap {
    first_id: String,
    first_estimate_us: f64,
    omitted_counts: &'static [usize],
}

fn simulate(probe: &CharProbe, mode: CharMode) -> Result<(Vec<u8>, f64, f64)> {
    let mut vm = Npu40Vm::new(VmConfig {
        relocate_ddr_base: Some(NPU40_DRAM_BASE_ADDR + 0x20_0000),
        mode: match mode {
            CharMode::Single => VmMode::Single,
            CharMode::Global4 => VmMode::Global4,
            CharMode::Global8 => VmMode::Global8,
        },
        ..VmConfig::default()
    })?;
    let mut loaded = vm.load_n40(&probe.n40)?;
    let input: Vec<i8> = probe.raw_input.iter().map(|&byte| byte as i8).collect();
    let cold = vm
        .execute_loaded(&mut loaded, &[&input])
        .context("cold VM run")?;
    let warm = vm
        .execute_loaded(&mut loaded, &[&input])
        .context("warm VM re-entry")?;
    let [cold_output] = cold.outputs.as_slice() else {
        bail!("expected one cold output tensor");
    };
    let [warm_output] = warm.outputs.as_slice() else {
        bail!("expected one warm output tensor");
    };
    if probe.check_output {
        ensure!(
            cold_output.data_i8 == warm_output.data_i8,
            "cold/warm output mismatch"
        );
    }
    let total_us = cold.latency.total_us.max(warm.latency.total_us);
    ensure!(total_us.is_finite(), "non-finite VM latency estimate");
    Ok((
        cold_output.data_i8.iter().map(|&byte| byte as u8).collect(),
        warm.latency.device_active_us,
        total_us,
    ))
}

/// Nominal 1 GHz simulator latency budget for the arch-gap MAC suites (`10 ms`), keeping all
/// 64-iteration M = 64 shapes within budget.
const ARCH_GAP_MAX_DEVICE_US: f64 = 10_000.0;

#[cfg(test)]
fn qualify(cases: Vec<CharCase>, max_programs: usize) -> Result<(Vec<Artifact>, Vec<LatencyCap>)> {
    qualify_capped(cases, max_programs, CHAR_MAX_DEVICE_US)
}

fn qualify_capped(
    cases: Vec<CharCase>,
    max_programs: usize,
    max_device_us: f64,
) -> Result<(Vec<Artifact>, Vec<LatencyCap>)> {
    let mut artifacts = Vec::new();
    let mut bytes = 0;
    let mut capped = Vec::new();
    for case in cases {
        let mut reference = None;
        for (index, &count) in case.loop_counts.iter().enumerate() {
            if artifacts.len() == max_programs {
                return Ok((artifacts, capped));
            }
            let probe = case.build(count).map_err(|e| anyhow!("{e}"))?;
            // Check the same decoded artifact as the validate command and the card runner.
            let n40 = probe.n40.to_bytes();
            let mut probe = probe;
            probe.n40 = n40c_container::N40File::parse(&n40)
                .with_context(|| format!("decoding {}", probe.id))?;
            validate_char_probe(&probe.n40, Some(case.family))
                .map_err(|e| anyhow!("{}: {e}", probe.id))?;
            let (output, est_device_us, total_us) = simulate(&probe, case.mode)
                .with_context(|| format!("{}: VM qualification", probe.id))?;
            if total_us > max_device_us {
                ensure!(
                    index > 0,
                    "{}: minimum loop count exceeds {max_device_us} us",
                    probe.id
                );
                capped.push(LatencyCap {
                    first_id: probe.id,
                    first_estimate_us: total_us,
                    omitted_counts: &case.loop_counts[index..],
                });
                break;
            }

            if case.family == CharFamily::C8 {
                ensure!(
                    output == probe.raw_input,
                    "{}: SRAM marker readback mismatch",
                    probe.id
                );
            }
            if probe.check_output {
                if let Some(first) = &reference {
                    ensure!(
                        *first == output,
                        "{}: output varies with loop count",
                        probe.id
                    );
                } else {
                    reference = Some(output.clone());
                }
            }
            if !matches!(
                case.family,
                CharFamily::C4 | CharFamily::C7 | CharFamily::C8 | CharFamily::N7
            ) && case.loop_counts.len() > 1
            {
                ensure!(
                    probe.raw_input.len() <= 4096 && output.len() <= 4096,
                    "{}: timing probe exceeds 4 KiB host I/O",
                    probe.id
                );
            }
            let mut predictions = probe.predictions.into_iter();
            if let Some(model) = predictions.next() {
                ensure!(
                    model == output,
                    "{}: scalar prediction disagrees with VM",
                    probe.id
                );
                ensure!(
                    predictions
                        .as_slice()
                        .iter()
                        .all(|p| p.len() == output.len()),
                    "{}: alternative output length mismatch",
                    probe.id
                );
            }
            let alternatives: Vec<_> = predictions.collect();
            bytes += alternatives.iter().map(Vec::len).sum::<usize>();
            let expected = probe.check_output.then_some(output);
            let id = probe.id;
            let entry = CharManifestEntry {
                n40: format!("{id}.n40"),
                input: format!("{id}.in.bin"),
                expected: expected.as_ref().map(|_| format!("{id}.exp.bin")),
                id,
                suite: case.family,
                mode: case.mode,
                diagnostic: probe.params.get("unproven_rule").is_some(),
                warm_iters: 30,
                timeout_ms: 500,
                stream_bytes: probe.stream_bytes,
                family: case.family,
                params: probe.params,
                est_device_us,
            };
            bytes += n40.len() + probe.raw_input.len() + expected.as_ref().map_or(0, Vec::len);
            ensure!(
                bytes <= CHAR_MAX_BYTES,
                "characterization artifacts exceed the byte budget"
            );
            artifacts.push(Artifact {
                entry,
                n40,
                input: probe.raw_input,
                expected,
                alternatives,
            });
        }
    }
    Ok((artifacts, capped))
}

fn write_suite(
    out: &Path,
    artifacts: Vec<Artifact>,
    caps: &[LatencyCap],
) -> Result<BTreeMap<CharFamily, (usize, usize)>> {
    let mut manifest = CharSuiteManifest {
        suite: CHAR_SUITE.into(),
        compiler_rev: env!("N40C_COMPILER_REV").into(),
        entries: Vec::with_capacity(artifacts.len()),
    };
    let mut counts = BTreeMap::<_, (usize, usize)>::new();
    std::fs::create_dir_all(out).with_context(|| format!("creating {}", out.display()))?;
    for Artifact {
        entry,
        n40,
        input,
        expected,
        alternatives,
    } in artifacts
    {
        let (count, bytes) = counts.entry(entry.family).or_default();
        *count += 1;
        *bytes += n40.len() + input.len() + expected.as_ref().map_or(0, Vec::len);
        std::fs::write(out.join(&entry.n40), n40)?;
        std::fs::write(out.join(&entry.input), input)?;
        if let (Some(name), Some(data)) = (&entry.expected, expected) {
            std::fs::write(out.join(name), data)?;
        }
        for (index, data) in alternatives.into_iter().enumerate() {
            *bytes += data.len();
            std::fs::write(out.join(format!("{}.alt{}.bin", entry.id, index + 1)), data)?;
        }
        manifest.entries.push(entry);
    }
    let mut skipped = SKIPPED.to_owned();
    if !caps.is_empty() {
        skipped.push_str("\n## Loop counts capped by the VM latency estimate\n\n");
        skipped.push_str("| First omitted program | Larger of cold and warm estimates (µs) | Omitted loop counts |\n");
        skipped.push_str("| --- | ---: | --- |\n");
        for cap in caps {
            writeln!(
                skipped,
                "| `{}` | {:.2} | {:?} |",
                cap.first_id, cap.first_estimate_us, cap.omitted_counts
            )?;
        }
    }
    std::fs::write(out.join("SKIPPED.md"), skipped)?;
    std::fs::write(
        out.join("char_manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    Ok(counts)
}

/// Characterization carriers. Diagnostic programs (an operation Npu40Vm does
/// not model) get static checks and the operand check, and carry no expected
/// output or latency estimate. A program inside the VM model (the channel
/// canary) gets its VM output as the expected file.
fn characterize(cases: Vec<CharCase>, op: OffloadVecOp) -> Result<Vec<Artifact>> {
    let mut artifacts = Vec::new();
    for case in cases {
        for &count in case.loop_counts {
            let probe = case.build(count).map_err(|e| anyhow!("{e}"))?;
            let n40 = probe.n40.to_bytes();
            let parsed = n40c_container::N40File::parse(&n40)
                .with_context(|| format!("decoding {}", probe.id))?;
            validate_char_probe(&parsed, Some(case.family))
                .map_err(|e| anyhow!("{}: {e}", probe.id))?;
            let expected = if probe.check_output {
                Some(simulate(&probe, case.mode)?.0)
            } else {
                ensure!(
                    probe.params.get("unproven_rule").is_some(),
                    "{}: a diagnostic carrier must name its unproven rule",
                    probe.id
                );
                n40c_target::check_exec_operands(&parsed, op.flag())
                    .map_err(|e| anyhow!("{}: {e}", probe.id))?;
                None
            };
            let id = probe.id;
            let entry = CharManifestEntry {
                n40: format!("{id}.n40"),
                input: format!("{id}.in.bin"),
                expected: expected.as_ref().map(|_| format!("{id}.exp.bin")),
                id,
                suite: case.family,
                mode: case.mode,
                diagnostic: expected.is_none(),
                warm_iters: 30,
                timeout_ms: 500,
                stream_bytes: probe.stream_bytes,
                family: case.family,
                params: probe.params,
                est_device_us: 0.0,
            };
            artifacts.push(Artifact {
                entry,
                n40,
                input: probe.raw_input,
                expected,
                alternatives: Vec::new(),
            });
        }
    }
    Ok(artifacts)
}

pub(crate) fn run_offload_vec(out: &Path, op: OffloadVecOp) -> Result<()> {
    let artifacts = characterize(generate_offload_vec_probe_suite(op), op)?;
    let total = artifacts.len();
    write_suite(out, artifacts, &[])?;
    println!("{total} characterization programs in {}", out.display());
    Ok(())
}

pub(crate) fn run_replay_grid(
    out: &Path,
    grid: ReplayGrid,
    max_programs: Option<usize>,
) -> Result<()> {
    let cases = generate_replay_grid_probe_suite(grid);
    let max = max_programs.unwrap_or(CHAR_MAX_PROGRAMS);
    let (artifacts, caps) = qualify_capped(cases, max, ARCH_GAP_MAX_DEVICE_US)?;
    ensure!(
        caps.is_empty(),
        "a replay grid program exceeds the latency cap"
    );
    let total = artifacts.len();
    write_suite(out, artifacts, &caps)?;
    println!("{total} programs in {}", out.display());
    Ok(())
}

pub(crate) fn run(
    out: &Path,
    families: &[CharFamily],
    w4b: bool,
    w4c: bool,
    (arch_mac, arch_dma, arch_spm, offload_cmax): (bool, bool, bool, bool),
    arch_gap: Option<ArchGap>,
    max_programs: Option<usize>,
) -> Result<()> {
    let max = max_programs.unwrap_or(CHAR_MAX_PROGRAMS);
    ensure!(
        max <= CHAR_MAX_PROGRAMS,
        "--max-programs must be at most {CHAR_MAX_PROGRAMS}"
    );
    let cases = if w4b {
        generate_w4b_probe_suite()
    } else if w4c {
        generate_w4c_probe_suite()
    } else if arch_mac {
        generate_arch_mac_probe_suite()
    } else if arch_dma {
        generate_arch_dma_probe_suite()
    } else if arch_spm {
        generate_arch_spm_probe_suite()
    } else if offload_cmax {
        generate_offload_cmax_probe_suite()
    } else if let Some(gap) = arch_gap {
        generate_arch_gap_probe_suite(gap)
    } else {
        generate_char_probe_suite(families)
    };
    let cap = match arch_gap {
        Some(ArchGap::Mac | ArchGap::O8) => ARCH_GAP_MAX_DEVICE_US,
        _ => CHAR_MAX_DEVICE_US,
    };
    let (artifacts, caps) = qualify_capped(cases, max, cap)?;
    let total = artifacts.len();
    let capped: usize = caps.iter().map(|cap| cap.omitted_counts.len()).sum();
    let count = write_suite(out, artifacts, &caps)?;
    for family in CharFamily::ALL {
        if count.contains_key(&family)
            || (!w4b
                && !w4c
                && !arch_mac
                && !arch_dma
                && !arch_spm
                && !offload_cmax
                && arch_gap.is_none()
                && (families.is_empty() || families.contains(&family)))
        {
            let (programs, bytes) = count.get(&family).copied().unwrap_or_default();
            println!("{family} {programs:>4} programs {bytes:>12} bytes");
        }
    }
    println!(
        "{total} programs in {} ({capped} loop points capped by the latency estimate)",
        out.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeSet, HashMap};
    use std::sync::OnceLock;

    fn full_suite() -> &'static (Vec<Artifact>, Vec<LatencyCap>) {
        static QUALIFIED: OnceLock<(Vec<Artifact>, Vec<LatencyCap>)> = OnceLock::new();
        QUALIFIED
            .get_or_init(|| qualify(generate_char_probe_suite(&[]), CHAR_MAX_PROGRAMS + 1).unwrap())
    }

    /// Words of the first ISA blob with MOVI / MOVI_PAIR immediates cleared.
    fn movi_shape(n40: &[u8]) -> Vec<(u32, u32)> {
        let file = n40c_container::N40File::parse(n40).unwrap();
        let blob = file.bundles[0]
            .blobs
            .iter()
            .find(|b| b.kind == n40c_container::BlobKind::Instructions)
            .unwrap();
        blob.data
            .chunks(8)
            .map(|w| {
                let lo = u32::from_le_bytes(w[..4].try_into().unwrap());
                let hi = u32::from_le_bytes(w[4..].try_into().unwrap());
                (
                    hi,
                    if matches!(hi >> 24, 0x20 | 0x24) {
                        0
                    } else {
                        lo
                    },
                )
            })
            .collect()
    }

    /// The column-max probes are MOVI twins of the N7 MaxPool carrier, and
    /// Npu40Vm equals a plain vertical 3x1 stride-2 max over row-major 64-byte
    /// pixels.
    #[test]
    fn offload_cmax_suite_is_movi_twins_and_matches_a_max_reference() {
        let (artifacts, caps) =
            qualify(generate_offload_cmax_probe_suite(), CHAR_MAX_PROGRAMS).unwrap();
        assert!(caps.is_empty());
        assert_eq!(artifacts.len(), n40c_target::OFFLOAD_CMAX_GEOMETRIES.len());
        let n7 = generate_char_probe_suite(&[CharFamily::N7]);
        let carrier = n7
            .iter()
            .find(|c| {
                c.build(1)
                    .is_ok_and(|p| p.id == "N7_maxpool_negative_ties_n1")
            })
            .unwrap()
            .build(1)
            .unwrap();
        let shape = movi_shape(&carrier.n40.to_bytes());
        for (artifact, (w, h)) in artifacts.iter().zip(n40c_target::OFFLOAD_CMAX_GEOMETRIES) {
            assert_eq!(movi_shape(&artifact.n40), shape, "{}", artifact.entry.id);
            let input = n40c_target::offload_cmax_input(w, h);
            assert_eq!(artifact.input, input);
            let oh = (h - 3) / 2 + 1;
            let mut want = vec![0u8; w * oh * 64];
            for r in 0..oh {
                for c in 0..w {
                    for lane in 0..64 {
                        let px = |row: usize| input[(row * w + c) * 64 + lane] as i8;
                        let m = px(2 * r).max(px(2 * r + 1)).max(px(2 * r + 2));
                        want[(r * w + c) * 64 + lane] = m as u8;
                    }
                }
            }
            assert_eq!(
                artifact.expected.as_deref(),
                Some(want.as_slice()),
                "{}",
                artifact.entry.id
            );
        }
    }

    /// Each attention VEC suite is one instruction stream up to MOVI
    /// immediates, holds exactly one VEC word with the operation's flag, and
    /// passes the static checks without expected outputs.
    #[test]
    fn offload_vec_suites_are_one_stream_with_one_new_vec_word() {
        for op in [
            OffloadVecOp::KtInsert,
            OffloadVecOp::KtNewTile,
            OffloadVecOp::RowMax,
            OffloadVecOp::E0Rows,
            OffloadVecOp::E8Rows,
        ] {
            let all = characterize(generate_offload_vec_probe_suite(op), op).unwrap();
            // The Kᵀ windows start with the channel canary: N7 with its source
            // region on channel 1, expected output equal to N7's.
            let artifacts: Vec<&Artifact> =
                if matches!(op, OffloadVecOp::KtInsert | OffloadVecOp::KtNewTile) {
                    let canary = &all[0];
                    let n7 = generate_char_probe_suite(&[CharFamily::N7])
                        .into_iter()
                        .filter_map(|c| c.build(1).ok())
                        .find(|p| p.id == "N7_maxpool_negative_ties_n1")
                        .unwrap();
                    let n7_out = simulate(&n7, CharMode::Single).unwrap().0;
                    assert_eq!(canary.expected.as_deref(), Some(n7_out.as_slice()));
                    let (a, b) = (movi_shape(&canary.n40), movi_shape(&n7.n40.to_bytes()));
                    assert_eq!(a.len(), b.len());
                    let differ = a.iter().zip(&b).filter(|(x, y)| x != y).count();
                    assert_eq!(differ, 1, "channel canary differs from N7 in one word");
                    all[1..].iter().collect()
                } else {
                    all.iter().collect()
                };
            let expected_len = match op {
                OffloadVecOp::RowMax => n40c_target::ROW_MAX_VARIANTS.len(),
                OffloadVecOp::E0Rows | OffloadVecOp::E8Rows => n40c_target::SFU_ROWS_VARIANTS.len(),
                _ => op.variants().len(),
            };
            assert_eq!(artifacts.len(), expected_len);
            let shape = movi_shape(&artifacts[0].n40);
            for artifact in artifacts.iter().copied() {
                assert_eq!(movi_shape(&artifact.n40), shape, "{}", artifact.entry.id);
                assert!(artifact.expected.is_none() && artifact.entry.diagnostic);
                // The engine init primes VEC (flag 0x00) and SFU (flag 0x10);
                // the carrier adds one VEC or SFU word with the operation's flag.
                let sfu = matches!(op, OffloadVecOp::E0Rows | OffloadVecOp::E8Rows);
                let (major, init) = if sfu { (0x18, 0x10) } else { (0x14, 0x00) };
                let flags: Vec<u32> = shape
                    .iter()
                    .filter(|(hi, _)| (hi >> 24) & 0xfc == major)
                    .map(|&(_, lo)| lo & 0xff)
                    .filter(|&f| f != init)
                    .collect();
                assert_eq!(flags, vec![u32::from(op.flag())], "{}", artifact.entry.id);
            }
            let ids: BTreeSet<_> = all.iter().map(|a| &a.entry.id).collect();
            assert_eq!(ids.len(), all.len());
        }
    }

    /// The one-row SFU carriers are inside the VM's 1 x 1 SFU model, so their
    /// plumbing (X in ACT2A, Y loaded into the destination) can be checked:
    /// Npu40Vm must equal the independent lane model on every lane.
    #[test]
    fn offload_sfu_rows_canaries_match_the_lane_model_in_the_vm() {
        use n40c_target::offload::{a16_codes, binary_lane_ref};
        for op in [OffloadVecOp::E0Rows, OffloadVecOp::E8Rows] {
            for case in generate_offload_vec_probe_suite(op) {
                let probe = case.build(1).unwrap();
                if probe.params["rows"] != 1 {
                    continue;
                }
                let mut vm = Npu40Vm::new(VmConfig {
                    relocate_ddr_base: Some(NPU40_DRAM_BASE_ADDR + 0x20_0000),
                    allow_experimental_e8: true,
                    ..VmConfig::default()
                })
                .unwrap();
                let mut loaded = vm.load_n40(&probe.n40).unwrap();
                let input: Vec<i8> = probe.raw_input.iter().map(|&b| b as i8).collect();
                let out = vm.execute_loaded(&mut loaded, &[&input]).unwrap();
                let got: Vec<u8> = out.outputs[0].data_i8.iter().map(|&v| v as u8).collect();
                let x = a16_codes(&probe.raw_input[..128]);
                let y = a16_codes(&probe.raw_input[128..256]);
                let record = probe.params["record"].as_str().unwrap();
                let lanes = n40c_target::sfu_rows_lanes(op, record);
                let want: [i32; 64] =
                    std::array::from_fn(|j| binary_lane_ref(op.flag(), x[j], y[j], lanes[j]));
                assert_eq!(a16_codes(&got), want, "{}", probe.id);
            }
        }
    }

    /// The q·Kᵀ carriers are ordinary GEMMs inside the VM model: they carry
    /// expected outputs, and the scores are not degenerate.
    #[test]
    fn offload_qkt_carriers_have_vm_expected_scores() {
        let all = characterize(
            generate_offload_vec_probe_suite(OffloadVecOp::QkT),
            OffloadVecOp::QkT,
        )
        .unwrap();
        assert_eq!(all.len(), n40c_target::QKT_VARIANTS.len());
        for a in &all {
            let out = a.expected.as_ref().unwrap();
            assert!(!a.entry.diagnostic);
            let distinct: BTreeSet<_> = out.iter().collect();
            assert!(
                distinct.len() > 32,
                "{}: {} distinct bytes",
                a.entry.id,
                distinct.len()
            );
        }
    }

    #[test]
    fn every_artifact_passes_static_scoreboard_and_cold_warm_vm() {
        // Qualification takes place on the serialized and reparsed N40 at a relocated DDR base.
        let (artifacts, caps) = full_suite();
        assert!(
            artifacts.len() < CHAR_MAX_PROGRAMS,
            "full suite has {} entries",
            artifacts.len()
        );
        let families: BTreeSet<_> = artifacts
            .iter()
            .map(|artifact| artifact.entry.family)
            .collect();
        assert_eq!(families, CharFamily::ALL.into_iter().collect());
        let ids: BTreeSet<_> = artifacts
            .iter()
            .map(|artifact| &artifact.entry.id)
            .collect();
        assert_eq!(ids.len(), artifacts.len());
        assert!(!caps.is_empty());
        for artifact in artifacts {
            assert!(artifact.entry.est_device_us <= CHAR_MAX_DEVICE_US);
            if artifact.entry.family == CharFamily::C8 {
                assert_eq!(
                    artifact.expected.as_deref(),
                    Some(artifact.input.as_slice())
                );
            }
        }
    }

    #[test]
    fn w4_predictions_distinguish_every_candidate_in_each_family() {
        let (artifacts, _) = full_suite();
        let mut total = 0;
        for family in [
            CharFamily::N8,
            CharFamily::N9,
            CharFamily::N10,
            CharFamily::N11,
            CharFamily::N12,
        ] {
            let cases: Vec<_> = artifacts
                .iter()
                .filter(|a| a.entry.family == family)
                .collect();
            total += cases.len();
            let names = cases[0].entry.params["candidates"].as_array().unwrap();
            assert_eq!(names[0], "model");
            let mut predictions = vec![Vec::new(); names.len()];
            for case in cases {
                let expected = case.expected.as_deref().unwrap();
                assert!(case.entry.diagnostic && case.entry.est_device_us < 2000.0);
                assert_eq!(case.entry.params["candidates"].as_array().unwrap(), names);
                assert_eq!(1 + case.alternatives.len(), names.len());
                assert!(
                    case.alternatives.iter().any(|v| v != expected),
                    "{}",
                    case.entry.id
                );
                predictions[0].push(expected);
                for (i, bytes) in case.alternatives.iter().enumerate() {
                    predictions[i + 1].push(bytes.as_slice());
                }
            }
            assert_eq!(
                predictions.into_iter().collect::<BTreeSet<_>>().len(),
                names.len(),
                "{family}"
            );
        }
        assert!(total <= 200);
    }

    #[test]
    fn w4b_qualifies_and_distinguishes_each_alternative() {
        check_alternatives(generate_w4b_probe_suite(), 60);
    }

    #[test]
    fn w4c_qualifies_and_distinguishes_each_alternative() {
        check_alternatives(generate_w4c_probe_suite(), 40);
    }

    fn check_alternatives(probes: Vec<CharCase>, limit: usize) {
        let (cases, caps) = qualify(probes, CHAR_MAX_PROGRAMS).unwrap();
        assert!(caps.is_empty());
        assert!((1..=limit).contains(&cases.len()));
        let mut ids = BTreeSet::new();
        for case in cases {
            assert!(ids.insert(case.entry.id.clone()));
            let names = case.entry.params["candidates"].as_array().unwrap();
            assert_eq!(names[0], "model");
            assert!(!case.alternatives.is_empty());
            assert_eq!(names.len(), 1 + case.alternatives.len());
            let outputs: BTreeSet<_> = case.expected.iter().chain(&case.alternatives).collect();
            assert_eq!(outputs.len(), names.len(), "{}", case.entry.id);
        }
    }

    #[test]
    fn w4_alternative_files_follow_manifest_order() {
        let (cases, caps) = qualify(generate_char_probe_suite(&[CharFamily::N8]), 1).unwrap();
        let out = std::env::temp_dir().join(format!("n40c-char-w4-{}", std::process::id()));
        std::fs::create_dir(&out).unwrap();
        let id = cases[0].entry.id.clone();
        write_suite(&out, cases, &caps).unwrap();
        let manifest: CharSuiteManifest =
            serde_json::from_slice(&std::fs::read(out.join("char_manifest.json")).unwrap())
                .unwrap();
        assert_eq!(
            manifest.entries[0].params["candidates"],
            serde_json::json!(["model", "clamp_after_bias", "bias_before_saturation"])
        );
        // Same-sign bias on a nearly saturated dot, then opposite bias after overshoot.
        let lanes = ["exp", "alt1", "alt2"].map(|suffix| {
            let data = std::fs::read(out.join(format!("{id}.{suffix}.bin"))).unwrap();
            [data[0] as i8, data[31] as i8]
        });
        assert_eq!(lanes, [[-65, -63], [-64, -63], [-64, -64]]);
        std::fs::remove_dir_all(out).unwrap();
    }

    #[test]
    fn timing_sweeps_keep_input_and_expected_bytes_across_loop_counts() {
        let (artifacts, _) = full_suite();
        let mut first = HashMap::new();
        let mut points = HashMap::<_, BTreeSet<u64>>::new();
        for artifact in artifacts.iter().filter(|a| {
            matches!(
                a.entry.family,
                CharFamily::C2
                    | CharFamily::C3
                    | CharFamily::C4
                    | CharFamily::C5
                    | CharFamily::C6
                    | CharFamily::C7
            )
        }) {
            let (sweep, _) = artifact.entry.id.rsplit_once("_n").unwrap();
            let (raw, expected) = first
                .entry(sweep)
                .or_insert((&artifact.input, &artifact.expected));
            assert_eq!(*raw, &artifact.input, "{sweep}");
            assert_eq!(*expected, &artifact.expected, "{sweep}");
            points
                .entry(sweep)
                .or_default()
                .insert(artifact.entry.params["n"].as_u64().unwrap());
        }
        for (sweep, counts) in points {
            if sweep.ends_with("barrier_round") {
                assert_eq!(counts, BTreeSet::from([1]));
            } else {
                assert!(
                    counts.contains(&0) && counts.contains(&1),
                    "{sweep}: {counts:?}"
                );
            }
        }
    }

    #[test]
    fn manifest_keys_and_file_names_match_runner_schema() {
        let (artifacts, caps) = qualify(
            generate_char_probe_suite(&[CharFamily::C1, CharFamily::N7]),
            8,
        )
        .unwrap();
        let out = std::env::temp_dir().join(format!("n40c-char-schema-{}", std::process::id()));
        std::fs::create_dir(&out).unwrap();
        let counts = write_suite(&out, artifacts, &caps).unwrap();
        assert_eq!(counts[&CharFamily::C1].0, 6);
        assert_eq!(counts[&CharFamily::N7].0, 2);
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(out.join("char_manifest.json")).unwrap())
                .unwrap();
        let keys = |value: &serde_json::Value| {
            value
                .as_object()
                .unwrap()
                .keys()
                .cloned()
                .collect::<BTreeSet<_>>()
        };
        let key_set = |names: &[&str]| {
            names
                .iter()
                .map(|s| (*s).to_string())
                .collect::<BTreeSet<_>>()
        };
        assert_eq!(
            keys(&manifest),
            key_set(&["suite", "compiler_rev", "entries"])
        );
        assert_eq!(manifest["suite"], CHAR_SUITE);
        for entry in manifest["entries"].as_array().unwrap() {
            assert_eq!(
                keys(entry),
                key_set(&[
                    "id",
                    "suite",
                    "n40",
                    "input",
                    "expected",
                    "mode",
                    "diagnostic",
                    "warm_iters",
                    "timeout_ms",
                    "stream_bytes",
                    "family",
                    "params",
                    "est_device_us",
                ])
            );
            assert_eq!(entry["suite"], entry["family"]);
            assert_eq!(entry["warm_iters"], 30);
            assert_eq!(entry["timeout_ms"], 500);
            assert!(entry["params"].is_object());
            assert_eq!(
                entry["diagnostic"],
                entry["params"].get("unproven_rule").is_some()
            );
            let id = entry["id"].as_str().unwrap();
            assert_eq!(entry["n40"], format!("{id}.n40"));
            assert_eq!(entry["input"], format!("{id}.in.bin"));
            assert!(out.join(entry["n40"].as_str().unwrap()).is_file());
            assert!(out.join(entry["input"].as_str().unwrap()).is_file());
            if let Some(expected) = entry["expected"].as_str() {
                assert_eq!(expected, format!("{id}.exp.bin"));
                assert!(out.join(expected).is_file());
            } else {
                assert_eq!(entry["family"], "C1");
            }
        }
        assert!(out.join("SKIPPED.md").is_file());
        std::fs::remove_dir_all(out).unwrap();
    }

    /// The arch-gap suites qualify (static checks, rule 5, cold and warm VM), and their anchors
    /// are byte-identical to arch-mac and arch-dma programs.
    #[test]
    fn arch_gap_suites_qualify_with_anchors_and_clean_geometries() {
        let mut earlier = HashMap::new();
        for case in generate_arch_mac_probe_suite()
            .into_iter()
            .chain(generate_arch_dma_probe_suite())
        {
            for &count in case.loop_counts {
                let probe = case.build(count).unwrap();
                earlier.insert(probe.id, probe.n40.to_bytes());
            }
        }
        for (gap, programs, anchors) in [
            (ArchGap::Dma, 56, 8),
            (ArchGap::Mac, 96, 24),
            (ArchGap::O8, 16, 4),
        ] {
            let cap = if gap == ArchGap::Dma {
                CHAR_MAX_DEVICE_US
            } else {
                ARCH_GAP_MAX_DEVICE_US
            };
            let (artifacts, caps) =
                qualify_capped(generate_arch_gap_probe_suite(gap), CHAR_MAX_PROGRAMS, cap).unwrap();
            assert!(caps.is_empty(), "{gap:?}");
            assert_eq!(artifacts.len(), programs, "{gap:?}");
            let mut same = 0;
            for artifact in &artifacts {
                let entry = &artifact.entry;
                if let Some(bytes) = earlier.get(&entry.id) {
                    assert_eq!(*bytes, artifact.n40, "{}", entry.id);
                    same += 1;
                    continue;
                }
                assert_eq!(entry.params["suite"], "arch-gap", "{}", entry.id);
                assert!(entry.expected.is_some(), "{}", entry.id);
                if entry.params["operation"] == "mac" {
                    let n40 = n40c_container::N40File::parse(&artifact.n40).unwrap();
                    let rep = n40c_sim::validate_container(&n40);
                    assert!(rep.is_ok(), "{}: {:?}", entry.id, rep.findings);
                }
            }
            assert_eq!(same, anchors, "{gap:?}");
        }
    }

    #[test]
    fn whole_suite_regenerates_identical_bytes() {
        let (first, caps) = full_suite();
        let (second, caps_again) =
            qualify(generate_char_probe_suite(&[]), CHAR_MAX_PROGRAMS + 1).unwrap();
        assert_eq!(first.len(), second.len());
        for (a, b) in first.iter().zip(second) {
            assert_eq!(
                serde_json::to_vec(&a.entry).unwrap(),
                serde_json::to_vec(&b.entry).unwrap()
            );
            assert_eq!(a.n40, b.n40, "{}", a.entry.id);
            assert_eq!(a.input, b.input, "{}", a.entry.id);
            assert_eq!(a.expected, b.expected, "{}", a.entry.id);
            assert_eq!(a.alternatives, b.alternatives, "{}", a.entry.id);
        }
        assert_eq!(caps.len(), caps_again.len());
        for (a, b) in caps.iter().zip(caps_again) {
            assert_eq!(a.first_id, b.first_id);
            assert_eq!(a.first_estimate_us, b.first_estimate_us);
            assert_eq!(a.omitted_counts, b.omitted_counts);
        }
    }
}
