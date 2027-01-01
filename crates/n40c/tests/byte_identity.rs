// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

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
        "73236081972e6e94ab98f594d7be436d36779dba854783c689d149a78ab77bcc",
    ),
    (
        "pack/g8a16fm64/w4",
        "f9e3cb95aa3f6518e6da15312a194d58e667aca205d0b6a3298dddffbc59cf36",
    ),
    (
        "pack/g8a16fm64/w8",
        "e88d4087dfc7384b16742131dc9e4b35513abe97fecf43cc40f8e6c3fd3803af",
    ),
    (
        "pack/g8a16m32/w2",
        "e0e3b7f2d22d62a26e9fb5e7822845158a6f4dcfd3aef6639f3989d8adabf7af",
    ),
    (
        "pack/g8a16m32/w4",
        "77aebacebea0a9051fff95561b305ef62ef01c3ac66358fa0a419e9bc634fa98",
    ),
    (
        "pack/g8a16m32/w8",
        "a358e117c52ea727a05a3f9253c82bf97b6d0cedba02e72374dc3330e1b8b79c",
    ),
    (
        "pack/g8a16/w2",
        "37a32afe268f13752cf418e8a00da16ddfb9a28ed7c3739d16b86a3be1a9b5ab",
    ),
    (
        "pack/g8a16/w4",
        "b13aea1d0ccfd3faa5e7703c52acb73eae714e5a76c8056f1b65090a0467967d",
    ),
    (
        "pack/g8a16/w8",
        "453873871d609815617ea848e6bef6447baa72052dd63389df637816f83ec985",
    ),
    (
        "pack/g8a8/w2",
        "441649bbb4dd52602cd21b7789f6cde49e37d5c227a5e608e29ac5d98d236931",
    ),
    (
        "pack/g8a8/w4",
        "4fdb0c72b3edb170c5459ed331b019adc7ce478a62ba35ba3e565162ac74eec1",
    ),
    (
        "pack/g8a8/w8",
        "7d6a0db80c048e754f959ac83261201277d8ed1f51cc1b2ddb3198da2baf0dea",
    ),
    (
        "pack/s4a16/w2",
        "43578329bc66f7e1593744a02cb4232ddc90c3e90aa86d47e21302d6f4402cdc",
    ),
    (
        "pack/s4a16/w4",
        "6c278aad1402b344f8ce6c3ff838ba71169d56e2f0acd0f12fd158a8a79c2f37",
    ),
    (
        "pack/s4a16/w8",
        "343957632be7eccf5e10895c0804e72e5a1cf009e23aea58ca725716b20ba2e1",
    ),
    (
        "pack/s4a8/w2",
        "8a612c63237b77e3cb6962ad3f28b187ad9158fe9a6f5e2996416ef02923eba9",
    ),
    (
        "pack/s4a8/w4",
        "4de0776815172344e7e9645af88a2f3f5a6bfd192211201402bc7ff3bcc2a258",
    ),
    (
        "pack/s4a8/w8",
        "3326760a1277e8357a5a7d2dfa0cac15aac899bbaeaaee59d132f832c22b24e2",
    ),
    (
        "proj/g8_a16o16_k2048_n3072_m64/w2",
        "d72fd33d4c95375428660bc0ecfe167089894b6b5fc66cecf4e2cf25302d06f3",
    ),
    (
        "proj/g8_a16o16_k2048_n3072_m64/w4",
        "d8d42ceb9d19cf2b1420f933c241f82e60c0f3c8a7d716763822375ec2e58382",
    ),
    (
        "proj/g8_a16o16_k2048_n3072_m64/w8",
        "7cfb74d3dcdf7397de9e3c06c4b602c1ff633dce1843bcbac1eafd814b24f622",
    ),
    (
        "proj/single_a16o16_k2048_n128_m128/w2",
        "3a40390f709051dfeaa577e78eb906f59556eb1d9b4c4f3213ac84e2a2b1a7ac",
    ),
    (
        "proj/single_a16o16_k2048_n128_m128/w4",
        "966d8c4927493b19d2ad2cf7e5f2ef3a75ac08eac719bcb26a07b7ea803fc904",
    ),
    (
        "proj/single_a16o16_k2048_n128_m128/w8",
        "6ae219f84c9457c086aaba02899ee3a3cf9ec3bca6ecae6ab17537f4e2ab2636",
    ),
    (
        "proj/single_a8_k6144_n2048/w2",
        "5c0de9f49c574821466df58eaacc422c4f30c0367105ff60df2b3ad14305d215",
    ),
    (
        "proj/single_a8_k6144_n2048/w4",
        "e40d848b80d98e82623f621365e1a83b6aeb7f4e4a964e2ae5ef9dd2864adadd",
    ),
    (
        "proj/single_a8_k6144_n2048/w8",
        "95fc230f80c144e96b839548ebd509dcf00c40676ca2afc974d1f5a4ab04b081",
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
