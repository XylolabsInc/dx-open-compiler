// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Byte identity of every build without W6 planes. The synthetic Llama packs and real-shaped
//! W8/W4/W2 projections must keep their hashes, and a
//! `--bits-map` that restates the default widths must change nothing but the
//! `xylo_quant.bits_map` record of that map. Regenerate the table with
//! `N40C_BYTE_IDENTITY_PRINT=1` on the reference commit (the `--bits-map` cases are skipped there).

use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use n40c_ext::{N40PackReader, hex_encode, sha256_bytes};
use n40c_target::{
    Npu40GemmIsaKnobs, Npu40GemmSpec, BatchedGemmKnobs, CoreMode, compile_npu40_gemm,
    compile_npu40_gemm_batched, compile_npu40_gemm_variants,
};

/// Expected SHA-256 hashes of the reference builds.
const GOLDEN: &[(&str, &str)] = &[
    (
        "pack/g8a16fm64/w2",
        "06fbcb5fb758e7fa6d7337d8198b2ab6cfad1b25e68a2b6e9e07b253baf37625",
    ),
    (
        "pack/g8a16fm64/w4",
        "242bde1e2d223faa13ba475affd1ad105f5109aa0a22e61d4e82a17ac3c12127",
    ),
    (
        "pack/g8a16fm64/w8",
        "145adfe6519b488cb1b14e399a580ec60c176e5d02e974ac625121ac378075be",
    ),
    (
        "pack/g8a16m32/w2",
        "90c3cb9fb0e1136b7ae8e257f8e737021afe47853e313f49a54929c95120ca4d",
    ),
    (
        "pack/g8a16m32/w4",
        "72bf679fff099c5127f64457c494f0eef5731deb2b8bfa0e320700ee46cc2daa",
    ),
    (
        "pack/g8a16m32/w8",
        "ff716bd30630e061ce744cdbd1262223b21c0fc99cc13db446c3db083d87e3bd",
    ),
    (
        "pack/g8a16/w2",
        "af70237e93a8284d82627eef919dbf15d97f6df9bcbbeb889f584d7c158c0c04",
    ),
    (
        "pack/g8a16/w4",
        "ae83d88318a50e9aaf2185b7de2c1c4a9831951f67efe55f9d9c825adeba483b",
    ),
    (
        "pack/g8a16/w8",
        "1868250796645a8ff4a92fe71b28af754c02a18ce33c74eb77669798cd6ae5bc",
    ),
    (
        "pack/g8a8/w2",
        "e9f1df48034c752d2ff2f9f92aabe6ac4753c31cd4bd95ccd7e485a8a0bdf45d",
    ),
    (
        "pack/g8a8/w4",
        "13210efcc41019fed416517ef4025d2a7f3ff79c0f2fd16053cd10e3ed4fda78",
    ),
    (
        "pack/g8a8/w8",
        "fad985334f9727e671d44bba55f3ecd4aa0e29a4d75fbfb419e8b1b0e0ab6d3c",
    ),
    (
        "pack/s4a16/w2",
        "a26ecb22c392b1928320ab8a810589ac43d4e8e2138e00e500d6f25276f9f6cb",
    ),
    (
        "pack/s4a16/w4",
        "5300a5a66ca0eea830a3ac65b1651c0da0ca55a8f7111aa645594014510aedfc",
    ),
    (
        "pack/s4a16/w8",
        "8f7775b346845a142df0c8097c14a3a4edf1fe5d3200e7fdade09e40d9e83b7b",
    ),
    (
        "pack/s4a8/w2",
        "da465849d1db4ec6e60c549c9898b0ffd25d64ccceeb32dedc3f092776cfa815",
    ),
    (
        "pack/s4a8/w4",
        "659319d0946c581eb821e06c04babc914a9be5dc4d5da015050303e1a633d21e",
    ),
    (
        "pack/s4a8/w8",
        "2e6e2f8bc72ab83b124fb0cfc164e5f7d5558e636437ed0f674a14f62ca9aaa3",
    ),
    (
        "proj/g8_a16o16_k2048_n3072_m64/w2",
        "d8379144cba95dad3b9e6399fc1aef1fc851dae2c85797368e3cfe69df1f1759",
    ),
    (
        "proj/g8_a16o16_k2048_n3072_m64/w4",
        "6f175cd63f3c2d040ba820b3d407c9d01bf93e2da6de2b53b3eab35741e61204",
    ),
    (
        "proj/g8_a16o16_k2048_n3072_m64/w8",
        "210e9ae91135f4724387f95830dfc8080df75633147e10ea1f163611afece6f5",
    ),
    (
        "proj/single_a16o16_k2048_n128_m128/w2",
        "26cc537bb3e438157cb0966e53f107b4db996c895db3f4485693324be64b9596",
    ),
    (
        "proj/single_a16o16_k2048_n128_m128/w4",
        "82c59d2f53602bac8c6eef820f5606b65f08513735d5900c39311cd001a4cc9c",
    ),
    (
        "proj/single_a16o16_k2048_n128_m128/w8",
        "3e53b41432435172352e783d97302696c4e15cc776cb54555b7e13c0ab36579f",
    ),
    (
        "proj/single_a8_k6144_n2048/w2",
        "b573486d823bfccca46eb012eaa3cdb3d569c5c16363fc2c5aaab842eea81968",
    ),
    (
        "proj/single_a8_k6144_n2048/w4",
        "a6e1ef3cfc67e4ffadc95732ab39c1be324ea3d8316f530c9bb38c074e30b423",
    ),
    (
        "proj/single_a8_k6144_n2048/w8",
        "01df86827519e41f692a9e38060efd41e9c0668a620509b2d22927ba80cc3df4",
    ),
];

static SEQ: AtomicUsize = AtomicUsize::new(0);

fn printing() -> bool {
    std::env::var_os("N40C_BYTE_IDENTITY_PRINT").is_some()
}

fn check(name: &str, bytes: &[u8]) {
    let hash = hex_encode(&sha256_bytes(bytes));
    if printing() {
        println!("    (\"{name}\", \"{hash}\"),");
        return;
    }
    let want = GOLDEN
        .iter()
        .find(|(n, _)| *n == name)
        .unwrap_or_else(|| panic!("no golden hash for {name}"))
        .1;
    assert_eq!(hash, want, "{name} changed bytes");
}

/// Synthetic Llama configurations whose subgraphs all pass rule 5 on the reference commit.
const PACK_CONFIGS: &[(&str, &[&str])] = &[
    (
        "s4a16",
        &[
            "--core-mode",
            "single",
            "--oc-shards",
            "4",
            "--act-bits",
            "16",
            "--out-bits",
            "16",
        ],
    ),
    ("s4a8", &["--core-mode", "single", "--oc-shards", "4"]),
    (
        "g8a16",
        &[
            "--core-mode",
            "global8",
            "--n40-version",
            "8",
            "--act-bits",
            "16",
            "--out-bits",
            "16",
        ],
    ),
    (
        "g8a16m32",
        &[
            "--core-mode",
            "global8",
            "--n40-version",
            "8",
            "--act-bits",
            "16",
            "--out-bits",
            "16",
            "--prefill-batch",
            "32",
        ],
    ),
    (
        "g8a16fm64",
        &[
            "--core-mode",
            "global8",
            "--fuse-qkv-mlp",
            "--n40-version",
            "8",
            "--act-bits",
            "16",
            "--out-bits",
            "16",
            "--prefill-batch",
            "64",
            "--hadamard",
        ],
    ),
    ("g8a8", &["--core-mode", "global8", "--n40-version", "8"]),
];

fn compile_pack(bits: u8, args: &[&str], bits_map: Option<&str>) -> Vec<u8> {
    compile_pack_output(bits, args, bits_map).0
}

fn compile_pack_output(bits: u8, args: &[&str], bits_map: Option<&str>) -> (Vec<u8>, String) {
    let dir = std::env::temp_dir().join(format!(
        "n40c_byte_identity_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join("pack.n40pack");
    let b = bits.to_string();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_n40c"));
    cmd.args([
        "compile-llm",
        "--synthetic-llama",
        "--bits",
        &b,
        "--lm-head-bits",
        &b,
    ])
    .args(args)
    .arg("-o")
    .arg(&out);
    if let Some(json) = bits_map {
        let map = dir.join("bits.json");
        std::fs::write(&map, json).unwrap();
        cmd.arg("--bits-map").arg(&map);
    }
    let res = cmd.output().expect("run n40c compile-llm");
    assert!(
        res.status.success(),
        "compile-llm {args:?} bits={bits} failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let bytes = std::fs::read(&out).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    (bytes, String::from_utf8(res.stderr).unwrap())
}

#[test]
fn projection_jobs_are_byte_identical() {
    let (_, config) = PACK_CONFIGS
        .iter()
        .find(|(name, _)| *name == "g8a16")
        .unwrap();
    for codec in ["none", "lz4", "zstd"] {
        let mut flags = config.to_vec();
        flags.extend(["--compress", codec, "--chunk-mib", "1"]);
        let baseline = compile_pack(4, &flags, None);
        flags.extend(["--jobs", "1"]);
        let (one, one_messages) = compile_pack_output(4, &flags, None);
        *flags.last_mut().unwrap() = "4";
        flags.push("--timings");
        let (four, four_messages) = compile_pack_output(4, &flags, None);
        let (four_messages, timings) = four_messages.split_once("Build timings").unwrap();
        assert_eq!(one_messages, four_messages, "{codec}");
        assert!(timings.contains("checksums"));
        assert!(timings.contains("wall time"));
        assert_eq!(baseline, one, "{codec}");
        assert_eq!(one, four, "{codec}");
        let reader = N40PackReader::parse(&four).unwrap();
        n40c_ext::N40PackValidator::verify_all(&reader).unwrap();
    }
}

/// A bits map giving every projection role the width the global options already give it.
fn restating_bits_map(bits: u8) -> String {
    let rules: Vec<String> = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "lm_head",
    ]
    .iter()
    .map(|role| format!(r#"{{"layers": "*", "role": "{role}", "bits": {bits}}}"#))
    .collect();
    format!(r#"{{"rules": [{}]}}"#, rules.join(", "))
}

/// The pack built with the restating `map` differs from `plain` only by the
/// `xylo_quant.bits_map` record of `map`: every entry keeps its bytes and the rest of the
/// manifest is equal.
fn assert_only_bits_map_added(name: &str, plain: &[u8], with_map: &[u8], map: &str, bits: u8) {
    let a = N40PackReader::parse(plain).unwrap();
    let b = N40PackReader::parse(with_map).unwrap();
    let names = |r: &N40PackReader<'_>| -> Vec<String> {
        r.manifest.entries.iter().map(|e| e.name.clone()).collect()
    };
    assert_eq!(names(&a), names(&b), "{name}: entries");
    for e in &a.manifest.entries {
        assert_eq!(
            a.read_entry(&e.name).unwrap(),
            b.read_entry(&e.name).unwrap(),
            "{name}: entry {} changed bytes",
            e.name
        );
    }
    let mut ext = b.manifest.xylo_ext.clone();
    let meta = ext
        .xylo_quant
        .as_mut()
        .and_then(|q| q.bits_map.take())
        .unwrap_or_else(|| panic!("{name}: no xylo_quant.bits_map"));
    assert_eq!(
        meta.sha256,
        hex_encode(&sha256_bytes(map.as_bytes())),
        "{name}"
    );
    assert_eq!(meta.rules.len(), 8, "{name}");
    assert!(
        meta.rules.iter().all(|r| r.layers == "*" && r.bits == bits),
        "{name}: {:?}",
        meta.rules
    );
    assert_eq!(ext, a.manifest.xylo_ext, "{name}: xylo_ext");
    assert_eq!(
        a.manifest.required_features, b.manifest.required_features,
        "{name}: required_features"
    );
}

#[test]
fn synthetic_llama_packs_keep_their_bytes() {
    for &(tag, args) in PACK_CONFIGS {
        for bits in [8u8, 4, 2] {
            let name = format!("pack/{tag}/w{bits}");
            let plain = compile_pack(bits, args, None);
            check(&name, &plain);
            if !printing() {
                let map = restating_bits_map(bits);
                let with_map = compile_pack(bits, args, Some(&map));
                assert_only_bits_map_added(&name, &plain, &with_map, &map, bits);
            }
        }
    }
}

fn weights(n: usize, k: usize, bits: u8) -> Vec<i8> {
    let (lo, span) = match bits {
        2 => (-2i32, 4i32),
        4 => (-8, 16),
        _ => (-127, 255),
    };
    (0..n * k)
        .map(|i| (lo + ((i * 31 + i / 7 + 3) % span as usize) as i32) as i8)
        .collect()
}

#[test]
fn real_shaped_projections_keep_their_bytes() {
    for bits in [8u8, 4, 2] {
        // Qwen3-1.7B qkv_proj shape, Global8 A16/O16 with an M=64 prefill variant.
        let (k, n) = (2048usize, 3072usize);
        let w = weights(n, k, bits);
        let ws: Vec<f32> = (0..n).map(|o| 0.01 + 0.0001 * (o % 13) as f32).collect();
        let os: Vec<f32> = (0..n).map(|o| 0.02 + 0.0002 * (o % 11) as f32).collect();
        let spec = Npu40GemmSpec {
            name: "qkv",
            m: 1,
            k,
            n,
            bits,
            w_q: &w,
            w_scales: &ws,
            bias: None,
            in_scale: 1.0 / 32_639.0,
            out_scale: os[0],
            out_scales: Some(&os),
            n40_version: 8,
            core_mode: CoreMode::Global8,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
        };
        let n40 = compile_npu40_gemm_variants(&spec, &[64], BatchedGemmKnobs::default()).unwrap();
        check(
            &format!("proj/g8_a16o16_k2048_n3072_m64/w{bits}"),
            &n40.to_bytes(),
        );

        // Qwen3-1.7B down_proj shape, Single A8/O8 decode.
        let (k, n) = (6144usize, 2048usize);
        let w = weights(n, k, bits);
        let ws = vec![0.01f32; n];
        let spec = Npu40GemmSpec {
            name: "down",
            m: 1,
            k,
            n,
            bits,
            w_q: &w,
            w_scales: &ws,
            bias: None,
            in_scale: 1.0 / 127.0,
            out_scale: 0.05,
            out_scales: None,
            n40_version: 7,
            core_mode: CoreMode::Single,
            knobs: Npu40GemmIsaKnobs::default(),
        };
        check(
            &format!("proj/single_a8_k6144_n2048/w{bits}"),
            &compile_npu40_gemm(&spec).unwrap().to_bytes(),
        );

        // Standalone batched M=128 A16/O16 (single-parity sub-passes).
        let (k, n) = (2048usize, 128usize);
        let w = weights(n, k, bits);
        let ws = vec![0.01f32; n];
        let os = vec![0.03f32; n];
        let spec = Npu40GemmSpec {
            name: "batched",
            m: 128,
            k,
            n,
            bits,
            w_q: &w,
            w_scales: &ws,
            bias: None,
            in_scale: 1.0 / 32_639.0,
            out_scale: 0.03,
            out_scales: Some(&os),
            n40_version: 8,
            core_mode: CoreMode::Single,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
        };
        check(
            &format!("proj/single_a16o16_k2048_n128_m128/w{bits}"),
            &compile_npu40_gemm_batched(&spec, &BatchedGemmKnobs::default())
                .unwrap()
                .to_bytes(),
        );
    }
}
