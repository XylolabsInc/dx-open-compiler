// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! `compile-llm --imatrix`, `--imatrix-weight`, `--imatrix-lambda`, `--imatrix-out` and the W4
//! GPTQ range on the synthetic Llama, with pinned hashes for one `--imatrix` build and the default
//! W4 GPTQ build. Regenerate the pins with `N40C_BYTE_IDENTITY_PRINT=1`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use n40c_ext::{N40PackReader, hex_encode, sha256_bytes};
use n40c_quant::imatrix::{Imatrix, ImatrixFormat};

/// SHA-256 of the pack [`pinned_imatrix_build_keeps_its_bytes`] builds.
const IMATRIX_PACK_SHA256: &str =
    "f6506ad56ae459c82bf09587feaf4691dce187f07b9bf4d521631510d5933a01";

static SEQ: AtomicUsize = AtomicUsize::new(0);

fn scratch() -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "n40c_cli_imatrix_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn printing() -> bool {
    std::env::var_os("N40C_BYTE_IDENTITY_PRINT").is_some()
}

/// SHA-256 of the default W4 GPTQ build [`gptq_w4_uses_the_full_range_by_default`] makes: the
/// [`PACK_ARGS`] build without `--no-w4-full-range`.
const FULL_RANGE_PACK_SHA256: &str =
    "01dfccdd550f8efb4a78c0178fa050ac76de1dcbd4c1c885a19a7aa72df53d51";

/// Synthetic Llama W4 (W8 head) GPTQ build on Global8 with 64-column rotation blocks, with W4
/// on `[-7, 7]` (`--no-w4-full-range`), the range [`IMATRIX_PACK_SHA256`] was taken with.
const PACK_ARGS: &[&str] = &[
    "compile-llm",
    "--synthetic-llama",
    "--bits",
    "4",
    "--lm-head-bits",
    "8",
    "--core-mode",
    "global8",
    "--n40-version",
    "8",
    "--weights",
    "gptq",
    "--hadamard-block",
    "64",
    "--no-w4-full-range",
];

fn n40c(args: &[&str], extra: &[&Path]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_n40c"));
    cmd.args(args);
    for p in extra {
        cmd.arg(p);
    }
    cmd.output().expect("run n40c")
}

fn assert_ok(out: &Output, what: &str) {
    assert!(
        out.status.success(),
        "{what} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn assert_fails(out: &Output, want: &str) {
    assert!(
        !out.status.success(),
        "expected failure mentioning {want:?}"
    );
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains(want), "stderr lacks {want:?}: {err}");
}

/// Write `--imatrix-out` from a calibration on tokens other than the default ones.
fn write_imatrix(dir: &Path) -> PathBuf {
    let path = dir.join("calib.imatrix.gguf");
    let mut args = PACK_ARGS.to_vec();
    args.extend([
        "--calib-tokens",
        "5,9,14,23,31,47,58,66,71,80,95,103,110,127,140,151",
        "--imatrix-out",
    ]);
    let out = n40c(&args, &[&path, Path::new("-o"), &dir.join("calib.n40pack")]);
    assert_ok(&out, "--imatrix-out");
    path
}

fn subgraphs(pack: &[u8]) -> Vec<(String, Vec<u8>)> {
    let reader = N40PackReader::parse(pack).unwrap();
    reader
        .manifest
        .entries
        .iter()
        .filter(|e| e.name.ends_with(".n40"))
        .map(|e| (e.name.clone(), reader.read_entry(&e.name).unwrap()))
        .collect()
}

fn build(dir: &Path, name: &str, extra: &[&str], imatrix: &Path) -> Vec<u8> {
    let out_path = dir.join(name);
    let mut args = PACK_ARGS.to_vec();
    args.extend(extra);
    args.push("--imatrix");
    let out = n40c(&args, &[imatrix, Path::new("-o"), &out_path]);
    assert_ok(&out, name);
    std::fs::read(&out_path).unwrap()
}

#[test]
fn imatrix_out_writes_a_gguf_imatrix_of_the_calibration() {
    let dir = scratch();
    let path = write_imatrix(&dir);
    let m = Imatrix::parse(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(m.format, ImatrixFormat::Gguf);
    assert_eq!(m.datasets, vec!["calib-tokens".to_string()]);
    assert_eq!((m.chunk_count, m.chunk_size), (1, 16));
    // Two layers of q, k, v, o, gate, up and down, plus the head.
    assert_eq!(m.entries.len(), 15);
    for name in [
        "blk.0.attn_q.weight",
        "blk.1.attn_output.weight",
        "blk.1.ffn_down.weight",
    ] {
        let e = &m.entries[name];
        assert_eq!(e.counts, vec![16], "{name}");
        assert!(e.sums.iter().all(|v| v.is_finite() && *v >= 0.0), "{name}");
    }
    assert!(m.entries.contains_key("output.weight") || m.entries.contains_key("token_embd.weight"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pinned_imatrix_build_keeps_its_bytes() {
    let dir = scratch();
    let imx = write_imatrix(&dir);
    let pack = build(&dir, "imx.n40pack", &[], &imx);
    let hash = hex_encode(&sha256_bytes(&pack));
    if printing() {
        println!("IMATRIX_PACK_SHA256 = {hash}");
    } else {
        assert_eq!(
            hash, IMATRIX_PACK_SHA256,
            "the pinned --imatrix build changed bytes"
        );
    }

    // Weight and lambda reach the quantizers.
    let other = build(
        &dir,
        "imx_w.n40pack",
        &["--imatrix-weight", "0.5", "--imatrix-lambda", "0"],
        &imx,
    );
    assert_ne!(subgraphs(&other), subgraphs(&pack));

    // The legacy .dat with the same statistics (values = sums, ncall = count) gives the same
    // codes: both formats yield importance sums / count.
    let m = Imatrix::parse(&std::fs::read(&imx).unwrap()).unwrap();
    let mut dat = (m.entries.len() as i32).to_le_bytes().to_vec();
    for (name, e) in &m.entries {
        dat.extend_from_slice(&(name.len() as i32).to_le_bytes());
        dat.extend_from_slice(name.as_bytes());
        dat.extend_from_slice(&(e.counts[0] as i32).to_le_bytes());
        dat.extend_from_slice(&(e.sums.len() as i32).to_le_bytes());
        for v in &e.sums {
            dat.extend_from_slice(&v.to_le_bytes());
        }
    }
    let dat_path = dir.join("calib.imatrix.dat");
    std::fs::write(&dat_path, &dat).unwrap();
    let from_dat = build(&dir, "imx_dat.n40pack", &[], &dat_path);
    assert_eq!(subgraphs(&from_dat), subgraphs(&pack));

    // xylo_quant.imatrix names the file and its format.
    for (bytes, file, format) in [(&pack, &imx, "gguf"), (&from_dat, &dat_path, "dat")] {
        let reader = N40PackReader::parse(bytes).unwrap();
        let quant = reader.manifest.xylo_ext.xylo_quant.unwrap();
        let meta = quant.imatrix.expect("xylo_quant.imatrix");
        assert_eq!(meta.format, format);
        assert_eq!(
            meta.sha256,
            hex_encode(&sha256_bytes(&std::fs::read(file).unwrap()))
        );
        assert_eq!(meta.entries_used, 15);
        assert!(quant.bits_map.is_none());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn gptq_adds_the_calibration_prior_by_default() {
    let dir = scratch();
    let build_plain = |name: &str, extra: &[&str]| {
        let out_path = dir.join(name);
        let mut args = PACK_ARGS.to_vec();
        args.extend(extra);
        assert_ok(&n40c(&args, &[Path::new("-o"), &out_path]), name);
        std::fs::read(&out_path).unwrap()
    };
    let plain = build_plain("plain.n40pack", &["--imatrix-lambda", "0"]);
    let prior = build_plain("prior.n40pack", &["--imatrix-lambda", "1"]);
    // The prior's default; PACK_ARGS keeps W4 on [-7, 7].
    let default = build_plain("default.n40pack", &[]);
    assert_ne!(subgraphs(&prior), subgraphs(&plain));
    let half = build_plain("half.n40pack", &["--imatrix-lambda", "0.5"]);
    assert_ne!(subgraphs(&half), subgraphs(&prior));
    let quant = |pack: &[u8]| {
        N40PackReader::parse(pack)
            .unwrap()
            .manifest
            .xylo_ext
            .xylo_quant
            .unwrap()
    };
    assert!(quant(&plain).gptq_prior.is_none());
    let q = quant(&prior);
    assert!(q.imatrix.is_none());
    assert_eq!(q.gptq_prior.map(|g| g.lambda), Some(1.0));
    // GPTQ without --imatrix adds the prior at strength 1 unless told otherwise.
    assert_eq!(subgraphs(&default), subgraphs(&prior));
    assert_eq!(quant(&default).gptq_prior.map(|g| g.lambda), Some(1.0));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn gptq_w4_uses_the_full_range_by_default() {
    let dir = scratch();
    let build_with = |name: &str, base: &[&str], extra: &[&str]| {
        let out_path = dir.join(name);
        let mut args = base.to_vec();
        args.extend(extra);
        let out = n40c(&args, &[Path::new("-o"), &out_path]);
        assert_ok(&out, name);
        std::fs::read(&out_path).unwrap()
    };
    let gptq: Vec<&str> = PACK_ARGS
        .iter()
        .copied()
        .filter(|&a| a != "--no-w4-full-range")
        .collect();
    let default = build_with("default.n40pack", &gptq, &[]);
    let hash = hex_encode(&sha256_bytes(&default));
    if printing() {
        println!("FULL_RANGE_PACK_SHA256 = {hash}");
    } else {
        assert_eq!(
            hash, FULL_RANGE_PACK_SHA256,
            "the default W4 GPTQ build changed bytes"
        );
    }
    // --w4-full-range restates the default; --no-w4-full-range gives the [-7, 7] codes.
    let explicit = build_with("explicit.n40pack", &gptq, &["--w4-full-range"]);
    assert_eq!(explicit, default);
    let narrow = build_with("narrow.n40pack", &gptq, &["--no-w4-full-range"]);
    assert_ne!(subgraphs(&narrow), subgraphs(&default));
    let out_path = dir.join("both.n40pack");
    let mut both = gptq.clone();
    both.extend(["--w4-full-range", "--no-w4-full-range"]);
    let out = n40c(&both, &[Path::new("-o"), &out_path]);
    assert_fails(&out, "cannot be used with");
    assert_fails(&out, "--no-w4-full-range");
    // The other methods stay on [-7, 7]: --no-w4-full-range changes nothing there, and
    // --w4-full-range is refused.
    let mse: Vec<&str> = gptq
        .iter()
        .map(|&a| if a == "gptq" { "mse" } else { a })
        .collect();
    let mse_default = build_with("mse.n40pack", &mse, &[]);
    let mse_narrow = build_with("mse_narrow.n40pack", &mse, &["--no-w4-full-range"]);
    assert_eq!(mse_narrow, mse_default);
    let mut mse_full = mse.clone();
    mse_full.push("--w4-full-range");
    assert_fails(
        &n40c(&mse_full, &[Path::new("-o"), &out_path]),
        "--w4-full-range requires --weights gptq",
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn imatrix_flags_are_checked() {
    let dir = scratch();
    let out_path = dir.join("x.n40pack");
    let run = |extra: &[&str], paths: &[&Path]| {
        let mut args = PACK_ARGS.to_vec();
        args.extend(extra);
        let mut all: Vec<&Path> = paths.to_vec();
        all.push(Path::new("-o"));
        all.push(&out_path);
        n40c(&args, &all)
    };
    assert_fails(
        &run(&["--imatrix-weight", "0.5"], &[]),
        "--imatrix-weight needs --imatrix",
    );
    assert_fails(&run(&["--imatrix-lambda=-1"], &[]), "--imatrix-lambda");
    let mse: Vec<&str> = PACK_ARGS
        .iter()
        .map(|&a| if a == "gptq" { "mse" } else { a })
        .chain(["--imatrix-lambda", "1"])
        .collect();
    assert_fails(
        &n40c(&mse, &[Path::new("-o"), &out_path]),
        "--imatrix-lambda without --imatrix needs --weights gptq",
    );
    let imx = write_imatrix(&dir);
    assert_fails(
        &run(&["--imatrix-weight", "1.5", "--imatrix"], &[&imx]),
        "outside [0, 1]",
    );
    assert_fails(
        &run(&["--imatrix-lambda=-1", "--imatrix"], &[&imx]),
        "--imatrix-lambda",
    );
    let minmax: Vec<&str> = PACK_ARGS
        .iter()
        .map(|&a| if a == "gptq" { "minmax" } else { a })
        .chain(["--imatrix"])
        .collect();
    assert_fails(
        &n40c(&minmax, &[&imx, Path::new("-o"), &out_path]),
        "no effect with --weights minmax",
    );
    let junk = dir.join("junk.dat");
    std::fs::write(&junk, b"\x02\x00\x00\x00\x05\x00").unwrap();
    assert_fails(&run(&["--imatrix"], &[&junk]), "parsing --imatrix");
    assert_fails(
        &run(&["--imatrix"], &[&dir.join("missing.gguf")]),
        "reading --imatrix",
    );
    let _ = std::fs::remove_dir_all(&dir);
}
