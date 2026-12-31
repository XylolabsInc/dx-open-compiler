// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! `n40c diff` calls two files identical only if they are.

use std::path::{Path, PathBuf};
use std::process::Command;

use n40c_container::{BlobKind, InbEntry, N40File, TailSection};
use n40c_target::{Npu40GemmIsaKnobs, Npu40GemmSpec, CoreMode, compile_npu40_gemm};

fn gemm(n40_version: u16) -> N40File {
    let (k, n) = (64, 64);
    compile_npu40_gemm(&Npu40GemmSpec {
        name: "p",
        m: 1,
        k,
        n,
        bits: 8,
        w_q: &(0..k * n).map(|i| (i % 7) as i8 - 3).collect::<Vec<_>>(),
        w_scales: &[0.01; 64],
        bias: None,
        in_scale: 1.0 / 127.0,
        out_scale: 0.05,
        out_scales: None,
        n40_version,
        core_mode: CoreMode::Single,
        knobs: Npu40GemmIsaKnobs::default(),
    })
    .unwrap()
}

struct Dir(PathBuf);

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Exit code and output.
fn diff(a: &Path, b: &Path, isa: bool) -> (i32, String) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_n40c"));
    command.arg("diff").arg(a).arg(b);
    if isa {
        command.arg("--isa");
    }
    let out = command.output().unwrap();
    let text = [out.stdout, out.stderr].concat();
    (out.status.code().unwrap(), String::from_utf8(text).unwrap())
}

fn programs(file: &mut N40File) -> &mut Vec<InbEntry> {
    match &mut file.bundles[0].tail {
        TailSection::V8InbIvg { inb, .. } => inb,
        TailSection::V7Rlc(_) => panic!("a v8 file has @INB"),
    }
}

#[test]
fn only_equal_files_are_identical() {
    let dir = Dir(std::env::temp_dir().join(format!("n40c_cli_diff_{}", std::process::id())));
    std::fs::create_dir_all(&dir.0).unwrap();
    let (a, b) = (dir.0.join("a.n40"), dir.0.join("b.n40"));
    let good = gemm(8);
    std::fs::write(&a, good.to_bytes()).unwrap();
    std::fs::write(&b, good.to_bytes()).unwrap();
    for isa in [false, true] {
        let (code, out) = diff(&a, &b, isa);
        assert!(code == 0 && out.starts_with("IDENTICAL: "), "{out}");
    }

    type Change = fn(&mut N40File);
    let changes: [(&str, Change); 8] = [
        ("@INB[0] ", |f| programs(f)[0].blob.data[8] ^= 1),
        ("@INB[0] ", |f| {
            // Two different bytes change places: the byte sum stays the same.
            let data = &mut programs(f)[0].blob.data;
            let i = data.windows(2).position(|w| w[0] != w[1]).unwrap();
            data.swap(i, i + 1);
        }),
        ("@INB[0] ", |f| programs(f)[0].blob.data.extend([0; 8])),
        ("@INB[0].patches", |f| {
            programs(f)[0].patches[0].base_addr += 64;
        }),
        ("@INB[0].locs", |f| {
            programs(f)[0].blob.locs[0].npu_addr += 64
        }),
        ("@INB.len", |f| {
            programs(f).pop();
        }),
        ("@BIN[0] ", |f| {
            let data = &mut f.bundles[0].blobs[0].data;
            let i = data.windows(2).position(|w| w[0] != w[1]).unwrap();
            data.swap(i, i + 1);
        }),
        ("@IVG", |f| match &mut f.bundles[0].tail {
            TailSection::V8InbIvg { ivg, .. } => ivg[0].variants[0].meta[0] += 1,
            TailSection::V7Rlc(_) => unreachable!(),
        }),
    ];
    for (i, (what, change)) in changes.into_iter().enumerate() {
        let mut other = good.clone();
        change(&mut other);
        other.recompute_checksums();
        std::fs::write(&b, other.to_bytes()).unwrap();
        for isa in [false, true] {
            let (code, out) = diff(&a, &b, isa);
            let named = out.replace(':', " ").contains(what.trim_end());
            assert!(
                code == 1 && !out.contains("IDENTICAL") && named,
                "change {i}, {what}: {out}"
            );
        }
    }
    // The first change is one instruction word, and --isa names it.
    let mut other = good.clone();
    let program = programs(&mut other);
    assert_eq!(program[0].blob.kind, BlobKind::Instructions);
    program[0].blob.data[8] ^= 1;
    other.recompute_checksums();
    std::fs::write(&b, other.to_bytes()).unwrap();
    assert!(diff(&a, &b, true).1.contains("@INB[0][word 0x1]"));

    std::fs::write(&b, gemm(7).to_bytes()).unwrap();
    assert!(
        diff(&a, &b, false)
            .1
            .contains("header.format_version: 8 vs 7")
    );

    // A file that is missing or damaged is an error, not a difference.
    std::fs::write(&b, &good.to_bytes()[..100]).unwrap();
    for (x, y) in [(&a, &b), (&b, &a), (&a, &dir.0.join("none.n40"))] {
        assert_eq!(diff(x, y, false).0, 2);
    }
}

/// `n40c diff a b | head`: the reader is gone before the result is written.
#[test]
fn a_reader_that_stops_early_changes_nothing() {
    let dir = Dir(std::env::temp_dir().join(format!("n40c_cli_diff_pipe_{}", std::process::id())));
    std::fs::create_dir_all(&dir.0).unwrap();
    let (a, b) = (dir.0.join("a.n40"), dir.0.join("b.n40"));
    std::fs::write(&a, gemm(8).to_bytes()).unwrap();
    std::fs::write(&b, gemm(7).to_bytes()).unwrap();
    for (other, want) in [(&a, 0), (&b, 1)] {
        let mut child = Command::new(env!("CARGO_BIN_EXE_n40c"))
            .args([Path::new("diff"), &a, other])
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        drop(child.stdout.take());
        let out = child.wait_with_output().unwrap();
        let error = String::from_utf8_lossy(&out.stderr);
        assert_eq!((out.status.code(), &*error), (Some(want), ""));
    }
}
