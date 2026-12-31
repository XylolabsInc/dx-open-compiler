// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Adding and replacing prompt programs in packs emitted by `compile-llm`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use n40c_emit::{Qwen3MoEConfig, SyntheticQwen3MoEModel};
use n40c_ext::N40PackReader;

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("n40c-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn packs(&self) -> Vec<String> {
        let mut names: Vec<_> = std::fs::read_dir(&self.0)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .filter(|name| name != "model")
            .collect();
        names.sort();
        names
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn write_model(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    let model = SyntheticQwen3MoEModel::generate(Qwen3MoEConfig::synthetic_tiny(), 5);
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec(&model.config).unwrap(),
    )
    .unwrap();
    let mut header = serde_json::Map::new();
    let mut payload = Vec::<u8>::new();
    for (name, (shape, data)) in &model.tensors {
        let start = payload.len();
        payload.extend(data.iter().flat_map(|v| v.to_le_bytes()));
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": "F32", "shape": shape, "data_offsets": [start, payload.len()],
            }),
        );
    }
    let header = serde_json::to_vec(&header).unwrap();
    let mut raw = (header.len() as u64).to_le_bytes().to_vec();
    raw.extend(header);
    raw.extend(payload);
    std::fs::write(dir.join("model.safetensors"), raw).unwrap();
}

fn n40c(args: &[&str], paths: &[(&str, &Path)]) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_n40c"));
    command.args(args);
    for (flag, path) in paths {
        if !flag.is_empty() {
            command.arg(flag);
        }
        command.arg(path);
    }
    command.output().unwrap()
}

fn compile(model: &Path, output: &Path, extra: &[&str]) -> Output {
    compile_bits("8", model, output, extra)
}

fn compile_bits(bits: &str, model: &Path, output: &Path, extra: &[&str]) -> Output {
    let mut args = vec![
        "compile-llm",
        "--bits",
        bits,
        "--lm-head-bits",
        "8",
        "--act-bits",
        "16",
        "--out-bits",
        "16",
        "--core-mode",
        "global8",
        "--n40-version",
        "8",
        "--fuse-qkv-mlp",
        "--allow-uncalibrated-a16",
    ];
    args.extend(extra);
    n40c(&args, &[("--model-dir", model), ("-o", output)])
}

fn ok(output: &Output) {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn compare_job_counts(args: &[&str], input: &Path, one: &Path, four: &Path) -> Output {
    let run = |jobs, output| {
        let mut command = vec!["add-prompt-programs", "--jobs", jobs];
        command.extend_from_slice(args);
        let result = n40c(&command, &[("", input), ("-o", output)]);
        ok(&result);
        result
    };
    let serial = run("1", one);
    let parallel = run("4", four);
    let report = |result: &Output| {
        String::from_utf8_lossy(&result.stdout)
            .lines()
            .filter(|line| !line.starts_with("Wrote "))
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert_eq!(report(&serial), report(&parallel));
    assert_eq!(serial.stderr, parallel.stderr);
    assert!(std::fs::read(one).unwrap() == std::fs::read(four).unwrap());
    parallel
}

#[test]
fn compile_options_give_the_same_pack_as_adding_programs_later() {
    let tmp = Scratch::new("prompt-options");
    let model = tmp.file("model");
    write_model(&model);
    let (plain, added, parallel, direct) = (
        tmp.file("plain.n40pack"),
        tmp.file("added.n40pack"),
        tmp.file("parallel.n40pack"),
        tmp.file("direct.n40pack"),
    );
    ok(&compile(&model, &plain, &[]));
    compare_job_counts(
        &["--rows", "64", "--expert-rows", "4,8"],
        &plain,
        &added,
        &parallel,
    );
    // Like any other build, this one replaces an older file.
    std::fs::write(&direct, "old").unwrap();
    let options = ["--prefill-batch", "64", "--expert-rows", "4,8"];
    ok(&compile(&model, &direct, &options));

    for (pack, rows) in [(&plain, "{1}"), (&direct, "{1, 4, 8, 64}")] {
        let list = n40c(&["inspect-bundle", "--new-shapes"], &[("", pack)]);
        ok(&list);
        let list = String::from_utf8(list.stdout).unwrap();
        let lines: Vec<_> = list.lines().collect();
        let (counts, shapes) = lines.split_last().unwrap();
        let expected = format!(" {} failing structural replay validation", shapes.len());
        assert!(
            counts.ends_with(&expected) && counts.contains(rows),
            "{counts}"
        );
    }

    // The block programs are new against the plain pack. The other way round nothing is.
    for (pack, ran, new) in [(&direct, &plain, true), (&plain, &direct, false)] {
        let list = n40c(
            &["inspect-bundle", "--new-shapes"],
            &[("", pack), ("--ran", ran)],
        );
        ok(&list);
        let list = String::from_utf8(list.stdout).unwrap();
        assert_eq!(list.contains(" rows=64 "), new, "{list}");
        assert!(!list.contains(" rows=1 "), "{list}");
        assert!(list.ends_with(" 0 entries not compared\n"), "{list}");
    }

    let [plain, added, direct] = [plain, added, direct].map(|path| std::fs::read(path).unwrap());
    assert!(added == direct, "the two ways give different packs");
    assert!(plain != direct, "no programs were added");
    assert_eq!(
        tmp.packs(),
        [
            "added.n40pack",
            "direct.n40pack",
            "parallel.n40pack",
            "plain.n40pack"
        ]
    );
}

#[test]
fn dense_replacement_keeps_per_projection_rows_and_reports_simulation() {
    let tmp = Scratch::new("replace-dense");
    let input = tmp.file("llama.n40pack");
    let same = tmp.file("same.n40pack");
    let changed = tmp.file("changed.n40pack");
    let parallel = tmp.file("parallel.n40pack");
    ok(&n40c(
        &[
            "compile-llm",
            "--synthetic-llama",
            "--bits",
            "8",
            "--act-bits",
            "16",
            "--out-bits",
            "16",
            "--core-mode",
            "global8",
            "--n40-version",
            "8",
            "--fuse-qkv-mlp",
            "--prefill-batch",
            "64",
            "--prefill-rows",
            "qkv_proj=32",
            "--compress",
            "zstd",
        ],
        &[("-o", &input)],
    ));
    let check = n40c(
        &["add-prompt-programs", "--replace"],
        &[("", &input), ("-o", &same)],
    );
    ok(&check);
    let report = String::from_utf8(check.stdout).unwrap();
    assert!(
        report.contains("original prompt programs reproduced byte for byte"),
        "{report}"
    );
    assert!(
        report.contains("32 rows:") && report.contains("64 rows:"),
        "{report}"
    );
    let read = |path| N40PackReader::from_file(std::fs::File::open(path).unwrap()).unwrap();
    let original = read(&input);
    let copy = read(&same);
    for entry in &original.manifest.entries {
        assert!(original.read_entry(&entry.name).unwrap() == copy.read_entry(&entry.name).unwrap());
    }
    let result = compare_job_counts(
        &[
            "--replace",
            "--reuse-prompt-inputs",
            "--rows",
            "4,8",
            "--simulate",
        ],
        &input,
        &changed,
        &parallel,
    );
    let report = String::from_utf8(result.stdout).unwrap();
    assert!(
        report.contains("4 rows:") && report.contains("8 rows:"),
        "{report}"
    );
    assert!(report.contains("output bytes matched"), "{report}");
    assert!(
        !report.contains("failing structural replay validation"),
        "{report}"
    );
    ok(&n40c(&["inspect-bundle", "--verify"], &[("", &changed)]));
}

#[test]
fn replacing_moe_dense_programs_leaves_experts_and_head_unchanged() {
    let tmp = Scratch::new("replace-moe");
    let model = tmp.file("model");
    write_model(&model);
    let input = tmp.file("moe.n40pack");
    let output = tmp.file("reuse.n40pack");
    ok(&compile(
        &model,
        &input,
        &["--prefill-batch", "64", "--expert-rows", "4,8"],
    ));
    let replace = n40c(
        &[
            "add-prompt-programs",
            "--replace",
            "--reuse-prompt-inputs",
            "--rows",
            "32",
            "--simulate",
        ],
        &[("", &input), ("-o", &output)],
    );
    ok(&replace);
    let before = N40PackReader::from_file(std::fs::File::open(&input).unwrap()).unwrap();
    let after = N40PackReader::from_file(std::fs::File::open(&output).unwrap()).unwrap();
    let arch = before.manifest.xylo_ext.xylo_arch.as_ref().unwrap();
    let mut changed = 0;
    for entry in &before.manifest.entries {
        let name = &entry.name;
        let body = arch
            .components
            .iter()
            .any(|c| c.name == *name && matches!(c.role.as_str(), "qkv_proj" | "o_proj"));
        let different = before.read_entry(name).unwrap() != after.read_entry(name).unwrap();
        assert_eq!(different, body, "{name}");
        changed += usize::from(different);
    }
    assert!(changed > 0);
    ok(&n40c(&["inspect-bundle", "--verify"], &[("", &output)]));
    let report = n40c(
        &["inspect-bundle", "--new-shapes", "--shape-report"],
        &[("", &output)],
    );
    ok(&report);
    let records: Vec<serde_json::Value> = String::from_utf8(report.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(records[0]["type"], "pack");
    assert_eq!(records.last().unwrap()["type"], "end");
    assert!(records.iter().any(|record| {
        record["role"] == "o_proj"
            && record["rows"] == 32
            && record["mode"] == "global4"
            && record["ddr"].is_array()
    }));
    assert!(records.iter().any(|record| {
        record["role"].is_null() && record["rows"] == 8 && record["matrix"].is_array()
    }));
}

/// A 6-bit matrix runs as a 4-bit and a 2-bit part. That says nothing about a 4-bit matrix.
#[test]
fn four_bits_are_new_against_six() {
    let tmp = Scratch::new("matrix-sizes");
    let model = tmp.file("model");
    write_model(&model);
    let [four, six] = ["4", "6"].map(|bits| {
        let output = tmp.file(&format!("w{bits}.n40pack"));
        ok(&compile_bits(bits, &model, &output, &[]));
        output
    });
    for (ran, new) in [(&six, true), (&four, false)] {
        let list = n40c(
            &["inspect-bundle", "--new-shapes"],
            &[("", &four), ("--ran", ran)],
        );
        ok(&list);
        let list = String::from_utf8(list.stdout).unwrap();
        assert_eq!(list.contains(" rows=1 "), new, "{list}");
        assert!(list.ends_with(" 0 entries not compared\n"), "{list}");
        assert!(!list.contains("not counted in baseline"), "{list}");
    }
}

#[test]
fn row_counts_are_checked_before_compiling() {
    let tmp = Scratch::new("prompt-options-refused");
    let model = tmp.file("model");
    write_model(&model);
    let output = tmp.file("out.n40pack");
    for (options, message) in [
        (&["--expert-rows", "8,4"][..], "increase"),
        (&["--prefill-batch", "32"][..], "only [64] rows"),
        (&["--expert-rows", "4,16"][..], "only [4, 8] rows"),
        (
            &["--expert-rows", "4", "--core-mode", "single"][..],
            "--core-mode",
        ),
    ] {
        let result = if options.contains(&"--core-mode") {
            let args = [
                "compile-llm",
                "--n40-version",
                "8",
                "--allow-uncalibrated-a16",
            ];
            let args: Vec<_> = args.iter().chain(options).copied().collect();
            n40c(&args, &[("--model-dir", &model), ("-o", &output)])
        } else {
            compile(&model, &output, options)
        };
        let error = String::from_utf8_lossy(&result.stderr);
        assert!(!result.status.success(), "{options:?} accepted");
        assert!(error.contains(message), "{options:?}: {error}");
    }
    let result = n40c(
        &["compile-llm", "--synthetic-llama", "--expert-rows", "4"],
        &[("-o", &output)],
    );
    let error = String::from_utf8_lossy(&result.stderr);
    assert!(
        !result.status.success() && error.contains("mixture-of-experts"),
        "{error}"
    );
    assert!(tmp.packs().is_empty());
}
