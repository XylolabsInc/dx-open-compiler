// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! `compile-llm --bits-search-budget` on the synthetic Llama: proxy, external table and imatrix
//! probe sensitivity, the written `--bits-map`, and flag checks.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use n40c_emit::{CompileLlmOptions, parse_bits_map};
use n40c_ext::{N40PackReader, hex_encode, sha256_bytes};
use n40c_quant::imatrix::{Imatrix, ImatrixEntry, ImatrixProbe};

static SEQ: AtomicUsize = AtomicUsize::new(0);

fn scratch() -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "n40c_cli_bits_search_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Synthetic Llama, fused, A16/O16 on Global8, GPTQ with 64-column rotation blocks.
const BASE: &[&str] = &[
    "compile-llm",
    "--synthetic-llama",
    "--bits",
    "8",
    "--lm-head-bits",
    "8",
    "--fuse-qkv-mlp",
    "--act-bits",
    "16",
    "--out-bits",
    "16",
    "--core-mode",
    "global8",
    "--n40-version",
    "8",
    "--weights",
    "gptq",
    "--hadamard-block",
    "64",
];

fn run(extra: &[&str], paths: &[(&str, &Path)]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_n40c"));
    cmd.args(BASE).args(extra);
    for (flag, p) in paths {
        cmd.arg(flag).arg(p);
    }
    cmd.output().expect("run n40c")
}

fn assert_ok(out: &Output, what: &str) -> String {
    assert!(
        out.status.success(),
        "{what} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn assert_fails(out: &Output, want: &str) {
    assert!(!out.status.success(), "expected failure: {want}");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains(want), "stderr lacks {want:?}: {err}");
}

/// Widths of the synthetic model's nine projections under `map`.
fn widths(map: &str) -> Vec<u8> {
    let opts = CompileLlmOptions {
        fuse_qkv_mlp: true,
        bits: 8,
        lm_head_bits: 8,
        bits_map: parse_bits_map(map, 2).unwrap(),
        ..CompileLlmOptions::default()
    };
    opts.validate_bits_map(2).unwrap();
    let mut out = Vec::new();
    for l in 0..2 {
        for role in ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"] {
            out.push(opts.effective_bits_for(Some(l), role));
        }
    }
    out.push(opts.effective_bits_for(None, "lm_head"));
    out
}

/// Weights of the nine projections (`h = 256`, `intermediate = 512`, vocab and kv from the
/// synthetic config) in the order of [`widths`], read from a W8 pack.
fn params(dir: &Path) -> Vec<u64> {
    let pack = dir.join("w8.n40pack");
    assert_ok(&run(&[], &[("-o", &pack)]), "W8 build");
    let bytes = std::fs::read(&pack).unwrap();
    let reader = N40PackReader::parse(&bytes).unwrap();
    let comps = &reader
        .manifest
        .xylo_ext
        .xylo_arch
        .as_ref()
        .unwrap()
        .components;
    let mut out = Vec::new();
    for l in 0..2 {
        for role in ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"] {
            let name = format!("layer_{l:02}_{role}");
            let n: u64 = comps
                .iter()
                .filter(|c| c.name.starts_with(&name))
                .map(|c| (c.input_shape[1] * c.output_shape[1]) as u64)
                .sum();
            out.push(n);
        }
    }
    out.push(
        comps
            .iter()
            .filter(|c| c.role == "lm_head")
            .map(|c| (c.input_shape[1] * c.output_shape[1]) as u64)
            .sum(),
    );
    out
}

#[test]
fn proxy_search_writes_a_bits_map_within_the_budget() {
    let dir = scratch();
    let map_path = dir.join("map.json");
    let stray = dir.join("unused.n40pack");
    let out = run(
        &["--bits-search-budget", "6"],
        &[("--bits-search-out", &map_path), ("-o", &stray)],
    );
    let stdout = assert_ok(&out, "proxy search");
    assert!(stdout.contains("Bits search: 9 projections"), "{stdout}");
    assert!(!stray.exists(), "search mode wrote a pack");
    let map = std::fs::read_to_string(&map_path).unwrap();
    let ws = widths(&map);
    let ps = params(&dir);
    let bytes: f64 = ws
        .iter()
        .zip(&ps)
        .map(|(&w, &p)| p as f64 * f64::from(w) / 8.0)
        .sum();
    let total: u64 = ps.iter().sum();
    assert!(
        bytes <= 6.0 * total as f64 / 8.0 + 1e-6,
        "{bytes} over budget"
    );
    assert!(ws.iter().all(|w| [4, 6, 8].contains(w)), "{ws:?}");

    // The same search writes the same file.
    let again = dir.join("again.json");
    assert_ok(
        &run(
            &["--bits-search-budget", "6"],
            &[("--bits-search-out", &again)],
        ),
        "repeat",
    );
    assert_eq!(std::fs::read_to_string(&again).unwrap(), map);

    // A W8/W4 map builds, and the pack records it.
    let w84 = dir.join("w84.json");
    assert_ok(
        &run(
            &["--bits-search-budget", "6", "--bits-search-widths", "8,4"],
            &[("--bits-search-out", &w84)],
        ),
        "W8/W4 search",
    );
    let map84 = std::fs::read_to_string(&w84).unwrap();
    let ws = widths(&map84);
    assert!(ws.contains(&4) && ws.contains(&8), "{ws:?}");
    let pack = dir.join("mixed.n40pack");
    assert_ok(
        &run(&[], &[("--bits-map", &w84), ("-o", &pack)]),
        "build with the searched map",
    );
    let bytes = std::fs::read(&pack).unwrap();
    let reader = N40PackReader::parse(&bytes).unwrap();
    let meta = reader
        .manifest
        .xylo_ext
        .xylo_quant
        .as_ref()
        .and_then(|q| q.bits_map.clone())
        .expect("xylo_quant.bits_map");
    assert_eq!(meta.sha256, hex_encode(&sha256_bytes(map84.as_bytes())));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn external_table_and_probe_sensitivity_drive_the_search() {
    let dir = scratch();
    let ps = params(&dir);
    let total: u64 = ps.iter().sum();

    // Every projection costs 1.0 at W4 and 0.1 at W6, except the layer-1 down_proj (W4 cheap).
    let mut rows = Vec::new();
    for l in 0..2 {
        for role in ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"] {
            let w4 = if l == 1 && role == "down_proj" {
                0.001
            } else {
                1.0
            };
            rows.push(format!(
                r#"{{"layer": {l}, "role": "{role}", "bits": 4, "kl": {w4}}}"#
            ));
            rows.push(format!(
                r#"{{"layer": {l}, "role": "{role}", "bits": 6, "kl": 0.1}}"#
            ));
        }
    }
    rows.push(r#"{"layer": -1, "role": "lm_head", "bits": 6, "kl": 0.1}"#.to_string());
    rows.push(r#"{"role": "lm_head", "bits": 4, "kl": 5.0}"#.to_string());
    let table = dir.join("table.json");
    std::fs::write(&table, format!("[{}]", rows.join(",\n"))).unwrap();
    let map_path = dir.join("map.json");
    // Budget: everything at W6 except the layer-1 down_proj at W4.
    let down1 = ps[7];
    let budget = (6.0 * total as f64 - 2.0 * down1 as f64) / total as f64;
    let budget = format!("{:.9}", budget + 1e-6);
    let out = run(
        &["--bits-search-budget", &budget],
        &[
            ("--bits-search-sensitivity", &table),
            ("--bits-search-out", &map_path),
        ],
    );
    let stdout = assert_ok(&out, "table search");
    assert!(stdout.contains("external table"), "{stdout}");
    let map = std::fs::read_to_string(&map_path).unwrap();
    assert_eq!(widths(&map), vec![6, 6, 6, 6, 6, 6, 6, 4, 6]);

    // Probe rows of an imatrix GGUF: only blk.0 tensors are probed, so the others keep W8.
    let mut imx = Imatrix::new(vec!["dev".into()], 1, 16);
    imx.entries.insert(
        "blk.0.ffn_down.weight".into(),
        ImatrixEntry {
            sums: vec![1.0; 512],
            counts: vec![1],
        },
    );
    for (t, dkl) in [
        ("blk.0.attn_q.weight", 0.01),
        ("blk.0.attn_k.weight", 0.01),
        ("blk.0.attn_v.weight", 0.01),
        ("blk.0.attn_output.weight", 0.02),
        ("blk.0.ffn_gate.weight", 0.01),
        ("blk.0.ffn_up.weight", 0.01),
        ("blk.0.ffn_down.weight", 0.9),
    ] {
        imx.probes.push(ImatrixProbe {
            tensor: t.into(),
            kind: "q2_K".into(),
            dkl,
            dkl_se: 0.0,
            tokens: 64,
        });
    }
    let probe_path = dir.join("probe.imatrix.gguf");
    std::fs::write(&probe_path, imx.to_gguf_bytes().unwrap()).unwrap();
    let probe_map = dir.join("probe_map.json");
    let out = run(
        &["--bits-search-budget", "7.9"],
        &[
            ("--bits-search-sensitivity", &probe_path),
            ("--bits-search-out", &probe_map),
        ],
    );
    let stdout = assert_ok(&out, "probe search");
    assert!(stdout.contains("imatrix dKL probe"), "{stdout}");
    assert!(
        stdout.contains("5 projections had no external sensitivity"),
        "{stdout}"
    );
    let ws = widths(&std::fs::read_to_string(&probe_map).unwrap());
    assert_eq!(&ws[4..], &[8, 8, 8, 8, 8], "unprobed projections keep W8");
    assert_eq!(ws[3], 8, "the sensitive down_proj keeps W8");
    assert!(ws[..3].iter().any(|&w| w < 8), "{ws:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bits_search_flags_are_checked() {
    let dir = scratch();
    let map_path = dir.join("map.json");
    assert_fails(
        &run(&[], &[("--bits-search-out", &map_path)]),
        "need --bits-search-budget",
    );
    assert_fails(
        &run(&["--bits-search-budget", "6"], &[]),
        "needs --bits-search-out",
    );
    assert_fails(
        &run(
            &["--bits-search-budget", "1"],
            &[("--bits-search-out", &map_path)],
        ),
        "below",
    );
    assert_fails(
        &run(
            &["--bits-search-budget", "0"],
            &[("--bits-search-out", &map_path)],
        ),
        "positive number of bits",
    );
    assert_fails(
        &run(
            &["--bits-search-budget", "6", "--bits-search-widths", "8,5"],
            &[("--bits-search-out", &map_path)],
        ),
        "not 2, 4, 6 or 8",
    );
    std::fs::write(&map_path, r#"{"rules": []}"#).unwrap();
    assert_fails(
        &run(
            &["--bits-search-budget", "6"],
            &[("--bits-map", &map_path), ("--bits-search-out", &map_path)],
        ),
        "does not take one",
    );
    assert_fails(&run(&[], &[]), "--output (-o) is required");
    let _ = std::fs::remove_dir_all(&dir);
}
