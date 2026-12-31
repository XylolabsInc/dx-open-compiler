// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use std::collections::BTreeSet;
use std::path::PathBuf;

use n40c_ext::{
    ArchComponentRef, ArchFamily, CompressionKind, FEATURE_VARIANT_IO_V1, N40PackBuilder,
    N40PackReader, N40PackValidator, XyloArch, XyloExt,
};
use n40c_quant::NPU40_W6_QMAX;
use n40c_target::compile_npu40_gemm_variants;

use super::*;

fn one_row(bits: u8, k: usize, n: usize, core_mode: CoreMode) -> N40File {
    let limit = match bits {
        6 => NPU40_W6_QMAX as usize,
        8 => 127,
        _ => 7,
    };
    let w_q: Vec<i8> = (0..k * n)
        .map(|i| ((i * 7 + i / k * 13) % (2 * limit + 1)) as i8 - limit as i8)
        .collect();
    let scales: Vec<f32> = (0..n).map(|i| 1e-3 * (1.0 + (i % 5) as f32)).collect();
    compile_npu40_gemm(&Npu40GemmSpec {
        name: "small",
        m: 1,
        k,
        n,
        bits,
        w_q: &w_q,
        w_scales: &scales,
        bias: None,
        in_scale: 1.0 / 8192.0,
        out_scale: 0.01,
        out_scales: None,
        n40_version: 8,
        core_mode,
        knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
    })
    .unwrap()
}

/// Add 64-row programs to the dense and 4- and 8-row programs to the expert projections of a small
/// pack, which must have exactly these roles, and compare them with the one-row programs.
pub(crate) fn check_pack(name: &str, pack: &[u8], roles: &[&str]) {
    n40c_sim::vm::rule5::allow_unproven_replays_in_tests();
    let path = std::env::temp_dir().join(format!("{name}-{}.n40pack", std::process::id()));
    std::fs::write(&path, pack).unwrap();
    let rows = PromptRows {
        dense: vec![64],
        expert: vec![4, 8],
    };
    let added = add_prompt_programs(&path, None, &rows, true);
    let shapes = prompt_shapes(&path, &rows);
    std::fs::remove_file(&path).unwrap();
    let added = added.unwrap();
    let of_added = added.iter().map(|a| (&a.role, &a.shape, a.entries.len()));
    let shapes = shapes.unwrap();
    let of_shapes = shapes.iter().map(|s| (&s.role, &s.shape, s.projections));
    assert!(of_added.eq(of_shapes), "{shapes:?}");
    let found: BTreeSet<_> = added.iter().map(|a| a.role.as_str()).collect();
    assert_eq!(found, roles.iter().copied().collect());
    for a in &added {
        assert_eq!(a.reproduced, Reproduced::Bytes, "{}", a.role);
        assert!(a.compared > 0, "{}", a.role);
    }
}

fn add(n40: &N40File, rows: &[usize]) -> Result<WithPrompt> {
    n40c_sim::vm::rule5::allow_unproven_replays_in_tests();
    PromptProgramAdder::default().add(n40, rows)
}

fn inb_mut(n40: &mut N40File) -> &mut Vec<InbEntry> {
    match &mut n40.bundles[0].tail {
        TailSection::V8InbIvg { inb, .. } => inb,
        TailSection::V7Rlc(_) => panic!("expected @INB"),
    }
}

#[test]
fn prompt_programs_give_the_rows_of_the_one_row_program() {
    for (bits, k, n, mode, rows) in [
        (8, 320, 640, CoreMode::Global8, &[64][..]),
        (8, 512, 320, CoreMode::Global4, &[8, 32][..]),
        (6, 384, 704, CoreMode::Global8, &[4, 8][..]),
        (4, 448, 512, CoreMode::Global8, &[4, 8, 64][..]),
    ] {
        let old = one_row(bits, k, n, mode);
        let new = add(&old, rows).unwrap();
        assert_eq!(new.reproduced, Reproduced::Bytes);
        for &rows in rows {
            let compared = compare_rows(&new.n40, &new.shape, rows).unwrap();
            assert_eq!(compared, 2 * rows * n.div_ceil(64) * 128, "W{bits} {rows}");
        }
        let reread = N40File::parse(&new.n40.to_bytes()).unwrap();
        assert_eq!(reread, new.n40);
        assert_eq!(
            one_row_part(&reread, &old).unwrap().to_bytes(),
            old.to_bytes()
        );
    }
}

#[test]
fn prompt_input_and_output_lie_behind_all_programs() {
    let old = one_row(6, 384, 704, CoreMode::Global8);
    let new = add(&old, &[4, 8]).unwrap().n40;
    let meta = metadata(&new).unwrap();
    let variants = meta["n40c_sim"]["gemm_variants_v1"]["variants"]
        .as_array()
        .unwrap();
    assert_eq!(variants.len(), 3);
    assert!(variants[0].get("io_addrs").is_none());
    let end = programs_end(&old).unwrap();
    for variant in &variants[1..] {
        let id = variant["id"].as_u64().unwrap() as u32;
        let rows = variant["rows"].as_u64().unwrap();
        let [input, output] = [0, 1].map(|i| variant["io_addrs"][i].as_u64().unwrap());
        for entry in inb(&new).unwrap().iter().filter(|e| e.variant_id == id) {
            let bytes = entry.blob.data.len() as u64;
            let place = entry.blob.locs[0].npu_addr;
            // The loaders run from the on-chip memory.
            let on_chip = entry.blob.kind == BlobKind::Bootstrap;
            assert!(
                on_chip || place >= end && place + bytes <= input,
                "{place:#x}"
            );
            let size = |kind| entry.regions.iter().find(|r| r.kind == kind).unwrap();
            assert_eq!(size(1).npu_addr, input);
            assert!(size(1).size >= rows * 2 * 384 * 2 && input + size(1).size <= output);
            assert_eq!(size(2).npu_addr, output);
            assert!(size(2).size >= rows * 704 * 2);
        }
        // A loader can move everything: each area a program uses is patched, and nothing else.
        let programs = || inb(&new).unwrap().iter().filter(|e| e.variant_id == id);
        let patched: BTreeSet<u64> = programs()
            .flat_map(|e| e.patches.iter().map(|p| p.base_addr))
            .collect();
        let areas: BTreeSet<u64> = programs()
            .filter(|e| e.blob.kind == BlobKind::Instructions)
            .map(|e| e.blob.locs[0].npu_addr)
            .chain(new.bundles[0].blobs.iter().map(|b| b.locs[0].npu_addr))
            .chain([input, output])
            .collect();
        assert_eq!(patched, areas);
    }
}

fn swap_register_writes(entry: &mut InbEntry) {
    let words = program_words(entry);
    let sites: Vec<u32> = entry
        .patches
        .iter()
        .flat_map(|p| p.movi_sites.iter().copied())
        .collect();
    let at = (1..words.len() - 1)
        .find(|&i| {
            let (a, b) = (words[i], words[i + 1]);
            a.major_opcode() == 0x20
                && b.major_opcode() == 0x20
                && a.hi & 63 != b.hi & 63
                && !sites.contains(&(i as u32))
                && !sites.contains(&(i as u32 + 1))
        })
        .unwrap();
    entry.blob.data[at * 8..][..16].rotate_left(8);
    entry.blob.recompute_checksum();
}

#[test]
fn another_order_of_register_writes_counts_as_the_same_program() {
    let mut old = one_row(8, 320, 640, CoreMode::Global8);
    swap_register_writes(&mut inb_mut(&mut old)[0]);
    old.recompute_checksums();
    let new = add(&old, &[64]).unwrap();
    assert_eq!(new.reproduced, Reproduced::Commands);
    assert_eq!(one_row_part(&new.n40, &old).unwrap(), old);
    compare_rows(&new.n40, &new.shape, 64).unwrap();
}

#[test]
fn an_unknown_one_row_program_is_refused() {
    let mut old = one_row(8, 320, 640, CoreMode::Global8);
    let entry = &mut inb_mut(&mut old)[0];
    let at = program_words(entry)
        .iter()
        .rposition(|w| w.major_opcode() == 0x20)
        .unwrap();
    entry.blob.data[at * 8] ^= 1;
    entry.blob.recompute_checksum();
    old.recompute_checksums();
    let error = add(&old, &[64]).err().unwrap().to_string();
    assert!(
        error.contains("before v0.4.0 has to be built again"),
        "{error}"
    );
}

#[test]
fn a_projection_with_prompt_programs_is_refused() {
    let new = add(&one_row(8, 320, 640, CoreMode::Global8), &[64]).unwrap();
    let error = add(&new.n40, &[64]).err().unwrap().to_string();
    assert!(error.contains("already has prompt programs"), "{error}");
}

#[test]
fn a_bias_and_addresses_beyond_the_bank_are_refused() {
    let mut n40 = one_row(8, 320, 640, CoreMode::Global8);
    let blobs = &mut n40.bundles[0].blobs;
    let params = blobs.iter_mut().find(|b| b.kind == BlobKind::Params);
    params.unwrap().data[3 * 512 + 5] = 1;
    let error = add(&n40, &[64]).err().unwrap().to_string();
    assert!(error.contains("has a bias"), "{error}");

    let mut n40 = one_row(8, 320, 640, CoreMode::Global8);
    inb_mut(&mut n40)[0].regions[0].size = u64::MAX;
    let error = programs_end(&n40).unwrap_err().to_string();
    assert!(error.contains("leave bank 0"), "{error}");
}

#[test]
fn few_row_programs_pass_structural_replay_validation() {
    let new = add(&one_row(6, 384, 704, CoreMode::Global8), &[4, 8]).unwrap();
    assert!(unproven_replays(&new.n40).unwrap().is_empty());
}

#[test]
fn programs_are_read_without_the_data() {
    let n40 = add(&one_row(8, 1920, 640, CoreMode::Global8), &[64])
        .unwrap()
        .n40;
    let raw = n40.to_bytes();
    let mut read = 0;
    let programs = N40File::read_programs(raw.len(), |offset, len| {
        read += len;
        Ok(raw[offset..offset + len].to_vec())
    })
    .unwrap();
    assert!(read < raw.len(), "{read} of {} bytes", raw.len());
    assert_eq!(inb(&programs).unwrap(), inb(&n40).unwrap());
    assert!(programs.bundles[0].blobs.iter().all(|b| b.data.is_empty()));
    assert_eq!(
        unproven_replays(&programs).unwrap(),
        unproven_replays(&n40).unwrap()
    );
}

fn dense(bits: u8, k: usize, rows: &[usize], reuse: bool, seed: usize) -> N40File {
    n40c_sim::vm::rule5::allow_unproven_replays_in_tests();
    let n = 640;
    let weights: Vec<i8> = (0..k * n)
        .map(|i| ((i * 5 + i / k + seed) % 7) as i8 - 3)
        .collect();
    let scales: Vec<_> = (0..n).map(|i| 0.003 + 0.0001 * (i % 7) as f32).collect();
    compile_npu40_gemm_variants(
        &Npu40GemmSpec {
            name: "dense",
            m: 1,
            k,
            n,
            bits,
            w_q: &weights,
            w_scales: &scales,
            bias: None,
            in_scale: 1.0 / 8192.0,
            out_scale: 0.01,
            out_scales: Some(&vec![0.01; n]),
            n40_version: 8,
            core_mode: CoreMode::Global8,
            knobs: Npu40GemmIsaKnobs {
                reuse_prompt_inputs: reuse,
                ..Npu40GemmIsaKnobs::default().with_act_bits(16, 16)
            },
        },
        rows,
        BatchedGemmKnobs {
            decode_global4: bits == 6,
            ..Default::default()
        },
    )
    .unwrap()
}

struct SmallPack(PathBuf);

impl SmallPack {
    fn new(label: &str, projections: &[(&str, &str, &N40File)]) -> Self {
        Self::with_family(label, ArchFamily::Qwen3, projections)
    }

    fn with_family(
        label: &str,
        family: ArchFamily,
        projections: &[(&str, &str, &N40File)],
    ) -> Self {
        n40c_sim::vm::rule5::allow_unproven_replays_in_tests();
        let dir = std::env::temp_dir().join(format!("n40c-{label}-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let mut arch = XyloArch::new(family);
        for &(name, role, n40) in projections {
            if role.is_empty() {
                continue;
            }
            let (_, k, n, _, _) = gemm_shape(n40).unwrap();
            arch.components.push(ArchComponentRef {
                name: name.into(),
                role: role.into(),
                input_shape: vec![1, k as i64],
                output_shape: vec![1, n as i64],
            });
        }
        let mut builder = N40PackBuilder::new("small")
            .with_chunk_bytes(64 * 1024)
            .unwrap()
            .with_compression(CompressionKind::Lz4)
            .with_xylo_ext(XyloExt {
                xylo_arch: Some(arch),
                ..Default::default()
            });
        builder
            .require_batched_gemm()
            .require_a16_activations()
            .require_w6_planes();
        let separate_io = projections.iter().any(|(_, _, n40)| {
            metadata(n40).is_ok_and(|m| {
                m["n40c_sim"]["gemm_variants_v1"]["variants"]
                    .as_array()
                    .is_some_and(|v| v.iter().any(|v| !v["io_addrs"].is_null()))
            })
        });
        if separate_io {
            builder.require_feature(FEATURE_VARIANT_IO_V1);
        }
        for &(name, _, n40) in projections {
            builder.add_n40_subgraph(name, &n40.to_bytes()).unwrap();
        }
        builder
            .add_config("config.json", br#"{"unchanged":true}"#)
            .unwrap();
        std::fs::write(dir.join("in"), builder.build_bytes().unwrap()).unwrap();
        Self(dir)
    }

    fn rewrite(&self, output: &str, reuse: bool, rows: &[usize]) -> Result<Vec<Added>> {
        PromptOptions {
            replace: true,
            reuse_prompt_inputs: reuse,
            simulate: true,
        }
        .run(
            &self.0.join("in"),
            Some(&self.0.join(output)),
            &PromptRows {
                dense: rows.to_vec(),
                ..Default::default()
            },
        )
    }

    fn read(&self, file: &str) -> N40PackReader<'static> {
        let pack =
            N40PackReader::from_file(std::fs::File::open(self.0.join(file)).unwrap()).unwrap();
        N40PackValidator::verify_all(&pack).unwrap();
        pack
    }
}

impl Drop for SmallPack {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn replace_reproduces_dense_then_matches_reuse_compilation() {
    let a = dense(4, 2304, &[4, 64], false, 0);
    let b = dense(4, 2304, &[4, 64], false, 1);
    let c = dense(6, 2304, &[64], false, 2);
    let d = dense(8, 320, &[32], false, 3);
    let pack = SmallPack::new(
        "dense-reuse",
        &[
            ("a.n40", "qkv_proj", &a),
            ("b.n40", "qkv_proj", &b),
            ("c.n40", "gate_up_proj", &c),
            ("d.n40", "o_proj", &d),
            ("head.n40", "lm_head", &a),
        ],
    );
    let check = pack.rewrite("same", false, &[]).unwrap();
    assert!(
        check
            .iter()
            .all(|s| s.changed == 0 && s.prompt_differences == Some(vec![]))
    );
    let original = pack.read("in");
    let same = pack.read("same");
    assert_eq!(
        same.manifest.required_features,
        original.manifest.required_features
    );
    for entry in &original.manifest.entries {
        assert!(original.read_entry(&entry.name).unwrap() == same.read_entry(&entry.name).unwrap());
    }

    let added = pack.rewrite("reuse", true, &[]).unwrap();
    assert_eq!(added.len(), 3);
    assert_eq!(added[0].changed, 2);
    assert_eq!(added[0].compared, 2 * (4 + 64) * 640 * 2);
    assert_eq!(added[1].changed, 1);
    assert_eq!(added[1].shape.decode, CoreMode::Global4);
    assert_eq!(added[2].changed, 0);
    assert_eq!(added[2].programs[0].rows, 32);
    let new = pack.read("reuse");
    assert_eq!(
        new.manifest.required_features,
        original.manifest.required_features
    );
    for (name, expected) in [
        ("a.n40", dense(4, 2304, &[4, 64], true, 0)),
        ("b.n40", dense(4, 2304, &[4, 64], true, 1)),
        ("c.n40", dense(6, 2304, &[64], true, 2)),
    ] {
        assert!(
            new.read_entry(name).unwrap() == expected.to_bytes(),
            "{name}"
        );
    }
    for name in ["head.n40", "d.n40", "config.json"] {
        assert!(original.read_entry(name).unwrap() == new.read_entry(name).unwrap());
    }
    let split = N40File::parse(&new.read_entry("c.n40").unwrap()).unwrap();
    assert_eq!(
        metadata(&split).unwrap()["n40c_sim"]["gemm_variants_v1"]["variants"][1]["row_splits"],
        2
    );
    assert_eq!(added[1].unproven, unproven_replays(&split).unwrap());
    let again = PromptOptions {
        replace: true,
        reuse_prompt_inputs: true,
        simulate: false,
    }
    .run(&pack.0.join("reuse"), None, &PromptRows::default())
    .unwrap();
    assert!(
        again
            .iter()
            .all(|s| s.changed == 0 && s.prompt_differences == Some(vec![]))
    );
}

#[test]
fn separate_prompt_buffers_support_the_same_reuse_on_moe_dense_projections() {
    n40c_sim::vm::rule5::allow_unproven_replays_in_tests();
    let decode = one_row(4, 2304, 640, CoreMode::Global8);
    let mut adder = PromptProgramAdder::default();
    let old = adder.add(&decode, &[64]).unwrap().n40;
    let direct = adder.add_with_reuse(&decode, &[64], true).unwrap().n40;
    let replacement = Replacement::read(&old, &[], true).unwrap().unwrap();
    let (new, difference) = replacement.apply(&old, &mut adder, true).unwrap();
    assert!(difference.is_none());
    assert!(old != new.n40 && new.n40.to_bytes() == direct.to_bytes());
    assert!(one_row_part(&new.n40, &decode).unwrap() == decode);
    compare_rows(&new.n40, &new.shape, 64).unwrap();
}

#[test]
fn replace_global4_prompts_and_add_explicit_rows_to_one_row_projections() {
    let decode = one_row(4, 2304, 640, CoreMode::Global4);
    let old = add(&decode, &[4, 8, 64]).unwrap().n40;
    let pack = SmallPack::new(
        "replace-global4",
        &[
            ("body.n40", "o_proj", &old),
            ("legacy.n40", "gate_up_proj", &decode),
            ("head.n40", "lm_head", &decode),
        ],
    );
    let summary = pack.rewrite("reused", true, &[]).unwrap();
    assert_eq!(summary.len(), 1);
    assert_eq!(summary[0].shape.prompt, CoreMode::Global4);
    assert_eq!(summary[0].changed, 1);
    assert_eq!(
        summary[0]
            .programs
            .iter()
            .map(|p| p.rows)
            .collect::<Vec<_>>(),
        [4, 8, 64]
    );
    let reused = pack.read("reused");
    assert_eq!(reused.read_entry("legacy.n40").unwrap(), decode.to_bytes());
    let summary = pack.rewrite("added", true, &[64]).unwrap();
    assert_eq!(summary.len(), 2);
    assert!(
        summary
            .iter()
            .all(|entry| entry.changed == 1 && entry.compared > 0)
    );
    let added = pack.read("added");
    assert!(
        added
            .manifest
            .required_features
            .iter()
            .any(|f| f == FEATURE_VARIANT_IO_V1)
    );
    assert_eq!(added.read_entry("head.n40").unwrap(), decode.to_bytes());
    let with_rows = N40File::parse(&added.read_entry("legacy.n40").unwrap()).unwrap();
    assert_eq!(one_row_part(&with_rows, &decode).unwrap(), decode);
}

#[test]
fn gemma_prompt_treats_ple_and_shared_kv_as_text_projections() {
    let old = dense(4, 2304, &[64], false, 0);
    let pack = SmallPack::with_family(
        "replace-ple",
        ArchFamily::Gemma4,
        &[
            ("qk.n40", "qk_proj", &old),
            ("q.n40", "q_proj", &old),
            ("ple_model.n40", "ple_model_proj", &old),
            ("ple_gate.n40", "ple_gate", &old),
            ("ple_proj.n40", "ple_proj", &old),
            ("encoder.n40", "", &old),
        ],
    );
    let summary = pack.rewrite("reused", true, &[]).unwrap();
    assert_eq!(summary.len(), 5);
    assert!(summary.iter().all(|entry| entry.changed == 1));
    assert_eq!(
        pack.read("reused").read_entry("encoder.n40").unwrap(),
        old.to_bytes()
    );
}

#[test]
fn replace_can_grow_or_shrink_without_moving_decode() {
    let old = dense(8, 320, &[32], false, 0);
    let pack = SmallPack::new("resize-prompt", &[("body.n40", "down_proj", &old)]);
    for (file, rows, separate) in [("small", &[4, 8][..], false), ("large", &[64][..], true)] {
        let added = pack.rewrite(file, true, rows).unwrap();
        assert!(
            added[0]
                .programs
                .iter()
                .map(|p| p.rows)
                .eq(rows.iter().copied())
        );
        let new = pack.read(file);
        assert_eq!(
            new.manifest
                .required_features
                .iter()
                .any(|f| f == FEATURE_VARIANT_IO_V1),
            separate
        );
        let bytes = new.read_entry("body.n40").unwrap();
        let changed = N40File::parse(&bytes).unwrap();
        assert_eq!(
            decode_entries(&changed).unwrap(),
            decode_entries(&old).unwrap()
        );
        assert_eq!(changed.bundles[0].blobs, old.bundles[0].blobs);
        assert!(replace::unchanged_except_prompts(&old.to_bytes(), &bytes).unwrap());
        let mut tampered = changed;
        inb_mut(&mut tampered)[0].regions[0].npu_addr += 4096;
        tampered.recompute_checksums();
        assert!(!replace::unchanged_except_prompts(&old.to_bytes(), &tampered.to_bytes()).unwrap());
    }
    assert!(
        pack.rewrite("in", false, &[])
            .unwrap_err()
            .to_string()
            .contains("already exists")
    );
    assert!(pack.rewrite("bad", false, &[64, 32]).is_err());
    assert!(!pack.0.join("bad").exists());
}

#[test]
fn older_prompt_is_compared_in_the_vm_and_bad_dispatch_is_refused() {
    let mut old = dense(8, 320, &[32], false, 0);
    let canonical = old.to_bytes();
    let prompt = decode_entries(&old).unwrap().len();
    swap_register_writes(&mut inb_mut(&mut old)[prompt]);
    old.recompute_checksums();
    let pack = SmallPack::new("older-prompt", &[("body.n40", "o_proj", &old)]);
    let added = PromptOptions {
        replace: true,
        ..Default::default()
    }
    .run(
        &pack.0.join("in"),
        Some(&pack.0.join("rebuilt")),
        &PromptRows::default(),
    )
    .unwrap();
    assert_eq!(added[0].compared, 0);
    let reason = &added[0].prompt_differences.as_ref().unwrap()[0];
    assert!(
        reason.contains("program 0") && reason.contains("simulator matched"),
        "{reason}"
    );
    assert!(pack.read("rebuilt").read_entry("body.n40").unwrap() == canonical);

    let TailSection::V8InbIvg { ivg, .. } = &mut old.bundles[0].tail else {
        unreachable!()
    };
    ivg[0].variants[1].conds[0].value = 64;
    old.recompute_checksums();
    let bad = SmallPack::new(
        "bad-dispatch",
        &[
            ("z-first.n40", "o_proj", &old),
            ("a-second.n40", "o_proj", &old),
        ],
    );
    let options = PromptOptions {
        replace: true,
        reuse_prompt_inputs: true,
        ..Default::default()
    };
    let error = |jobs| {
        options
            .run_with_jobs(
                &bad.0.join("in"),
                Some(&bad.0.join("out")),
                &PromptRows::default(),
                std::num::NonZeroUsize::new(jobs),
            )
            .unwrap_err()
            .to_string()
    };
    let serial = error(1);
    assert!(
        serial.contains("z-first.n40: inconsistent row dispatch"),
        "{serial}"
    );
    assert_eq!(serial, error(4));
    assert!(!bad.0.join("out").exists());
}
