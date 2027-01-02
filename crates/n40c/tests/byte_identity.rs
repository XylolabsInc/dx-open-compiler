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
        "a0ed644ab919a1c76c7d745fc58265df97cdbe65e71aa9d95447ff5b73d5a1da",
    ),
    (
        "pack/g8a16fm64/w4",
        "e99ac37cef3dbbf879df32374b7b62b05e69b2c4569dc89ce54722d2176c264a",
    ),
    (
        "pack/g8a16fm64/w8",
        "5d2a4c18be4e6a5f2c1f0f65651c91ac9011e2fe2f431b677862424fe1b6b7d8",
    ),
    (
        "pack/g8a16m32/w2",
        "33fe319ecb01fad927551b382e5cc7101f53349a51ebac92fee4944201952244",
    ),
    (
        "pack/g8a16m32/w4",
        "2a52a9f81f81aed9e5ab1a4591a15e4380331c37825bc030081f0e37243ff0e6",
    ),
    (
        "pack/g8a16m32/w8",
        "27237f2d5669b1589132cc0f8ae77aa01e1242bc65a2e50ccf3eba103b9fd456",
    ),
    (
        "pack/g8a16/w2",
        "97bc33035d0d0de887a133e66fda803c9cc0ec8fdb874461976cb10d88f62e91",
    ),
    (
        "pack/g8a16/w4",
        "0b641a2f385e8b31c9773c80d1f6c9d065c1f7caa6fa45670982a39d226cb942",
    ),
    (
        "pack/g8a16/w8",
        "ce3940eedc7241c8fa580cf19a5e061a838c26865a251242faa0a8f636dbbdce",
    ),
    (
        "pack/g8a8/w2",
        "40aedc26425d2a411371720a51bcbcecbef211ac2e736826d2e5195e581ae34a",
    ),
    (
        "pack/g8a8/w4",
        "ad9aa5a70d067234eff539ede418ec05420255b2517cc76b784b2cce59e350cc",
    ),
    (
        "pack/g8a8/w8",
        "f901c5cacdbcada2f42217a34b0a780b11c928f5eb460cef742d36cab58ee59f",
    ),
    (
        "pack/s4a16/w2",
        "5ae9891794323ad528aace30d38578cdea2a0d5e0ac51d674d757296da9ba3e5",
    ),
    (
        "pack/s4a16/w4",
        "48574b56483d28f09fdd2298d1f24e53e2a12b4143420ae05db2a59adc6a795b",
    ),
    (
        "pack/s4a16/w8",
        "caf1b208b3b89dddf4b026696e803555a4a1898b1f27d4cf79c548f6856997cf",
    ),
    (
        "pack/s4a8/w2",
        "7d705a7c938bf96441c8b8c216f7df5b328ddce35584f08e1402e5dda2194281",
    ),
    (
        "pack/s4a8/w4",
        "0fc570b7b069ca8eb32968468419ca48ae25a9745e7366f4ebe68e08ea964378",
    ),
    (
        "pack/s4a8/w8",
        "8c8db0ad2385b489e0b7fd25096d5dfed14fe4613c09d3b469518a0670f33d43",
    ),
    (
        "proj/g8_a16o16_k2048_n3072_m64/w2",
        "00da14c139fc552f70c62f0efd70aee04a7fae3aed151b00c063f823c9e404e0",
    ),
    (
        "proj/g8_a16o16_k2048_n3072_m64/w4",
        "9a42015ed38124eee1be342cdad281b62e0e0cd4dfd70f9b90323cc8045c9107",
    ),
    (
        "proj/g8_a16o16_k2048_n3072_m64/w8",
        "b096cf309fbc4f02d4fcad29eac0ab5ae5b6cc2854e038adc7d212af2899e176",
    ),
    (
        "proj/single_a16o16_k2048_n128_m128/w2",
        "7b12bb93321e85c8b75a478629f15f1fcd47ae0ea017d85d2de6424a963e1e39",
    ),
    (
        "proj/single_a16o16_k2048_n128_m128/w4",
        "512fb8ddaf03fff39b0626013c40d9fca7b81b887e1a72dc3f332af1d06e2b5f",
    ),
    (
        "proj/single_a16o16_k2048_n128_m128/w8",
        "b14eabb4874641c9c6227500cc3e09f18d6ee1cb68b3603100350dc1b59b890b",
    ),
    (
        "proj/single_a8_k6144_n2048/w2",
        "14720265bcb4cb0101884fb4c760b3fef440310b85587b5d4a7d3901bddb4609",
    ),
    (
        "proj/single_a8_k6144_n2048/w4",
        "89bb8b87a9c59aeaddacf36f4b78ca6270178964c201ed0ac45e42f218f53402",
    ),
    (
        "proj/single_a8_k6144_n2048/w8",
        "3f3a30d3a15a01299f58c262d090cb34a2c072afbb5d8f94121f65284ba98ef8",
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
