// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Default builds stay byte-identical: SHA-256 of files written by `dxcc` with no mixed-width or
//! importance options, pinned from the build before those options existed (main 3190b61, x86_64
//! Linux). The inputs are the fixtures in tests/fixtures/quant (64 inputs, 48 outputs, 1024
//! calibration tokens) and tests/fixtures/pack. Compiled files name the workspace version in
//! their metadata, so a version bump changes those pins and nothing else (0.1.0 to 0.1.1 changed
//! two bytes per file).

use dxcc::npy;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::Command;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures")
}

fn sha(p: &Path) -> String {
    let b = std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    Sha256::digest(&b).iter().map(|x| format!("{x:02x}")).collect()
}

struct Run {
    dir: PathBuf,
}

impl Run {
    fn new(tag: &str) -> Run {
        let dir = std::env::temp_dir().join(format!("dxcc-default-bytes-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let w = npy::read(fixtures().join("quant/W.npy")).unwrap();
        let x = npy::read(fixtures().join("quant/X.npy")).unwrap();
        let (n, k) = (w.shape[0], w.shape[1]);
        std::fs::write(dir.join("lin.onnx"), dxcc_onnx::linear_model(k, n, &w.data, None, true, 18)).unwrap();
        npy::write_f32(dir.join("x.npy"), &x.shape, &x.data).unwrap();
        for f in ["ffn.dxnn", "sconv.dxnn"] {
            std::fs::copy(fixtures().join("pack").join(f), dir.join(f)).unwrap();
        }
        Run { dir }
    }

    fn dxcc(&self, args: &[&str]) {
        let out = Command::new(env!("CARGO_BIN_EXE_dxcc")).current_dir(&self.dir).args(args).output().unwrap();
        assert!(out.status.success(), "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
    }

    fn check(&self, pins: &[(&str, &str)]) {
        let mut bad = Vec::new();
        for (file, want) in pins {
            let got = sha(&self.dir.join(file));
            if got != *want {
                bad.push(format!("(\"{file}\", \"{got}\"),"));
            }
        }
        assert!(bad.is_empty(), "default output bytes changed:\n{}", bad.join("\n"));
    }
}

#[test]
fn default_compile_and_pack_bytes_are_pinned() {
    let r = Run::new("compile");
    for (wq, out) in [("minmax", "minmax.dxnn"), ("mse", "mse.dxnn"), ("gptq", "gptq.dxnn")] {
        r.dxcc(&["compile", "lin.onnx", "--calib", "x.npy", "-o", out, "--weights", wq]);
    }
    r.dxcc(&["compile", "lin.onnx", "--calib", "x.npy", "-o", "p99.dxnn", "--act", "p99.9"]);
    r.dxcc(&["pack", "ffn.dxnn", "ffn.auto.dxnn"]);
    r.dxcc(&["pack", "sconv.dxnn", "sconv.auto.dxnn", "--compact-prefetch"]);
    r.dxcc(&["pack", "minmax.dxnn", "minmax.w8.dxnn", "--bits", "8"]);
    r.check(&[
        ("minmax.dxnn", "1a7f9289aa44ba86fed6413b1c5ca6df3ca3e4abc8704b3961f34799e0c60898"),
        ("mse.dxnn", "1a7f9289aa44ba86fed6413b1c5ca6df3ca3e4abc8704b3961f34799e0c60898"),
        ("gptq.dxnn", "29288b584324d86c8a7bf117cf72450f48fb401a68efe12d58bec33308ea2ccc"),
        ("p99.dxnn", "7f85eee1e73d5e708d47bf55422ef5aebbe515481b65c99b999107b56be799f0"),
        ("ffn.auto.dxnn", "d3023977a6b998b46a3ab7d0c658b9969f1195a125df276cd3a6758063204630"),
        ("sconv.auto.dxnn", "43f60c191b6a6ed57b0044039997ddf4e80e0f18d00a1006c21564c9c3a9fc9e"),
        ("minmax.w8.dxnn", "1a7f9289aa44ba86fed6413b1c5ca6df3ca3e4abc8704b3961f34799e0c60898"),
    ]);
}

/// The per-group quantizer runs its products on faer, whose kernels follow the CPU's vector
/// width; these pins hold on the x86_64 machines the project builds on.
#[cfg(target_arch = "x86_64")]
#[test]
fn default_plus_bytes_are_pinned() {
    let r = Run::new("plus");
    for m in ["rtn", "search", "gptq", "plus"] {
        let (o, s, t) = (format!("{m}.dxnn"), format!("{m}.json"), format!("{m}.t"));
        r.dxcc(&["compile", "lin.onnx", "--calib", "x.npy", "-o", &o, "--plus", m, "--scales", &s, "--tensors", &t]);
    }
    r.dxcc(&["compile", "lin.onnx", "--calib", "x.npy", "-o", "split.dxnn", "--plus", "plus", "--scales", "split.json", "--split", "32"]);
    r.check(&[
        ("rtn.dxnn", "fa0c46888081f94f94edddf78726e36ca151faa6222292871d481e3ff44185ef"),
        ("rtn.json", "d085aeaea7653a09bab20d1884c31a19e5275818a998c915d46dcc4dd92f04fc"),
        ("rtn.t.q.i8", "143a20da78cbd6d7e18236f4c5438280700bf008300c9ce2d1586d8394b50c31"),
        ("search.dxnn", "782589fb68435f4658bbe78e2c5ed2ce208dff15e92e5f72e84244c66f0a26b5"),
        ("search.json", "00bfa9ee245ef7f2f2159062bb22fbbb102cfd4b30a6f2680eb8c89161cce144"),
        ("gptq.dxnn", "fc373afc98f0fd657a75b5fcc8897b8657d7d022becd4b65ff528cc71f465181"),
        ("gptq.json", "bdf919a5707364e4862505b8fad5961b6e3528993c4b038d0b26d50d559eb39a"),
        ("gptq.t.B.f32", "e08f0e54f9b864e2f6b95e12f3a8ace7b7cece953c1d03e43bcb8d336e4d862e"),
        ("plus.dxnn", "646ff002aa1038e3d744c2dd518f31ab2d48562313ac6d4e23fc77853ff1cf87"),
        ("plus.json", "9da0c836aa3c95d1b42a57bb5efe80771d70c54ff62865ce9dd65526375f19b4"),
        ("plus.t.q.i8", "3a1b324ecf15a114413b4b5412275f10e54cc29729a4114c587bd046f1115595"),
        ("plus.t.S.f32", "46889df552be1e7d2d3dbbbd458a4b37b4983b4617762eccce1fda35c2d78a31"),
        ("plus.t.B.f32", "5fedebb10f4cc6e6d883225ef2fedf4efaceaab8c1f5314890d309e0e23764c3"),
        ("split00.dxnn", "ccc7406d187aaf761e9b28d596522f814d1587708ec3c1bfcf591071af85b850"),
        ("split01.dxnn", "01cafd23d4e18267a2a2033d9bb143fd25a6dd6ad8057d4f50097241b9ea02d8"),
        ("split.json", "cb2de6a73b5d2a9b44e8dd21aba8174981552684a281bddfd0d8b628eae576be"),
    ]);
}
