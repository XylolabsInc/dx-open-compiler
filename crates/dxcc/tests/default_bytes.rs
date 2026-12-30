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
        ("minmax.dxnn", "c231de55316cded661135b600cb7a8b1b12ba4b73fd8c515dfc27545d970e976"),
        ("mse.dxnn", "c231de55316cded661135b600cb7a8b1b12ba4b73fd8c515dfc27545d970e976"),
        ("gptq.dxnn", "a39af0f9748dba0c40db9e4718fde23c7e15a6147ab3739214dd0ee5fa5d9bd8"),
        ("p99.dxnn", "41f50855a4d98ede92ddfb5102d7457a10910d55c486506ec66f916835c69fc0"),
        ("ffn.auto.dxnn", "d3023977a6b998b46a3ab7d0c658b9969f1195a125df276cd3a6758063204630"),
        ("sconv.auto.dxnn", "43f60c191b6a6ed57b0044039997ddf4e80e0f18d00a1006c21564c9c3a9fc9e"),
        ("minmax.w8.dxnn", "c231de55316cded661135b600cb7a8b1b12ba4b73fd8c515dfc27545d970e976"),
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
        ("rtn.dxnn", "047bc66df721bfd4f51bef812240c2c2e1e1c4ed6e3b30560667c03851a4c12c"),
        ("rtn.json", "d085aeaea7653a09bab20d1884c31a19e5275818a998c915d46dcc4dd92f04fc"),
        ("rtn.t.q.i8", "143a20da78cbd6d7e18236f4c5438280700bf008300c9ce2d1586d8394b50c31"),
        ("search.dxnn", "cf5b62ec65aba253012cf8c7bbfd5e2fc2b32025f3a8e3fea44891784404995d"),
        ("search.json", "00bfa9ee245ef7f2f2159062bb22fbbb102cfd4b30a6f2680eb8c89161cce144"),
        ("gptq.dxnn", "e87a163bad2cc5691749ddf8618619770f9f689109ab21bb579d1bdb83578771"),
        ("gptq.json", "bdf919a5707364e4862505b8fad5961b6e3528993c4b038d0b26d50d559eb39a"),
        ("gptq.t.B.f32", "e08f0e54f9b864e2f6b95e12f3a8ace7b7cece953c1d03e43bcb8d336e4d862e"),
        ("plus.dxnn", "905683f78dee0bdb7aaef4a2a329471491b2ccca391498faa38e3feeade498f0"),
        ("plus.json", "9da0c836aa3c95d1b42a57bb5efe80771d70c54ff62865ce9dd65526375f19b4"),
        ("plus.t.q.i8", "3a1b324ecf15a114413b4b5412275f10e54cc29729a4114c587bd046f1115595"),
        ("plus.t.S.f32", "46889df552be1e7d2d3dbbbd458a4b37b4983b4617762eccce1fda35c2d78a31"),
        ("plus.t.B.f32", "5fedebb10f4cc6e6d883225ef2fedf4efaceaab8c1f5314890d309e0e23764c3"),
        ("split00.dxnn", "141c01b95c4bb74ecd73ccc03ad1834f3e45089cfe3cb1be6cd7761119312993"),
        ("split01.dxnn", "152c90ab53b88efe881a1c46ff0f58e5bdb819a4b00f7cea6b0e3e41198e29d8"),
        ("split.json", "cb2de6a73b5d2a9b44e8dd21aba8174981552684a281bddfd0d8b628eae576be"),
    ]);
}
