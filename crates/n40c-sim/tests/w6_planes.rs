// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! W6 planes on `Npu40Vm`: the W4 plane `h` and the W2 plane `l` of codes `c = 4h + l` are
//! concatenated along `K`, so the MAC sees `[H | L]` against the A16 input `[4q ; q]` and adds
//! both planes in one accumulator across passes of different widths. Every case is checked
//! against an exact integer reference (`sum_k c_k q_k`, then the decoded `0xFF44` record) and
//! against the same codes compiled as a W8 projection over `K`.

use n40c_container::{BlobKind, N40File, TailSection};
use n40c_quant::{
    NPU40_ACC_I30_MAX, NPU40_W6_A16_CODE_MAX, NPU40_W6_QMAX, NPU40_W6_QMIN, decode_a16_s8s8_vec,
    decode_post_mac_params, encode_a16_s8s8_vec, split_w6_code,
};
use n40c_sim::{Npu40Vm, VmConfig, requant_post_mac_o16};
use n40c_target::{
    Npu40GemmIsaKnobs, Npu40GemmSpec, BatchedGemmKnobs, CoreMode, batched_super_chunk_lim,
    compile_npu40_gemm, compile_npu40_gemm_variants, pack_batched_activations_planar_tile_major,
    unpack_batched_output_planar_per_oc_tile,
};

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *seed >> 33
}

/// W6 codes over the whole `[-34, 29]` range.
fn w6_codes(n: usize, k: usize, mut seed: u64) -> Vec<i8> {
    let span = (NPU40_W6_QMAX - NPU40_W6_QMIN + 1) as u64;
    (0..n * k)
        .map(|_| (lcg(&mut seed) % span) as i8 + NPU40_W6_QMIN)
        .collect()
}

/// A16 input codes `|q| <= 8159`, every row reaching both limits.
fn input_codes(m: usize, k: usize, mut seed: u64) -> Vec<i32> {
    let max = NPU40_W6_A16_CODE_MAX;
    let mut q: Vec<i32> = (0..m * k)
        .map(|_| (lcg(&mut seed) % (2 * max as u64 + 1)) as i32 - max)
        .collect();
    for r in 0..m {
        q[r * k] = max;
        q[r * k + 1] = -max;
    }
    q
}

/// MAC input of a W6 projection: `[4q ; q]` per row.
fn w6_input_row(q: &[i32]) -> Vec<i32> {
    q.iter().map(|&v| 4 * v).chain(q.iter().copied()).collect()
}

#[allow(clippy::too_many_arguments)]
fn spec<'a>(
    name: &'a str,
    k: usize,
    n: usize,
    bits: u8,
    w_q: &'a [i8],
    w_scales: &'a [f32],
    out_scales: &'a [f32],
    core_mode: CoreMode,
) -> Npu40GemmSpec<'a> {
    Npu40GemmSpec {
        name,
        m: 1,
        k,
        n,
        bits,
        w_q,
        w_scales,
        bias: None,
        in_scale: 1.0 / NPU40_W6_A16_CODE_MAX as f32,
        out_scale: out_scales[0],
        out_scales: Some(out_scales),
        n40_version: 8,
        core_mode,
        knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
    }
}

fn scales(n: usize, k: usize) -> (Vec<f32>, Vec<f32>) {
    // Output steps sized so the O16 codes use a good part of their range without clipping.
    let w_scales: Vec<f32> = (0..n).map(|o| 0.004 + 0.0001 * (o % 7) as f32).collect();
    let out_scales: Vec<f32> = (0..n)
        .map(|o| w_scales[o] * 34.0 * (k as f32).sqrt() / 6000.0)
        .collect();
    (w_scales, out_scales)
}

fn params_blob(n40: &N40File) -> &[u8] {
    n40.bundles[0]
        .blobs
        .iter()
        .find(|b| b.kind == BlobKind::Params)
        .map(|b| b.data.as_slice())
        .expect("params blob")
}

/// Exact integer reference: `acc = sum_k c_k q_k` (checked against the `i30` range for every
/// partial sum the planes form), then the decoded `0xFF44` O16 requantization.
fn reference_rows(c: &[i8], q: &[i32], m: usize, k: usize, n: usize, params: &[u8]) -> Vec<i32> {
    let p = decode_post_mac_params(params, n);
    let mut out = Vec::with_capacity(m * n);
    for r in 0..m {
        let qr = &q[r * k..(r + 1) * k];
        for o in 0..n {
            let cr = &c[o * k..(o + 1) * k];
            let mut high = 0i64;
            for (&cv, &qv) in cr.iter().zip(qr) {
                let (h, _) = split_w6_code(cv);
                high += 4 * i64::from(h) * i64::from(qv);
                assert!(
                    high.abs() <= NPU40_ACC_I30_MAX,
                    "W4-plane partial sum saturates"
                );
            }
            let mut acc = high;
            for (&cv, &qv) in cr.iter().zip(qr) {
                let (_, l) = split_w6_code(cv);
                acc += i64::from(l) * i64::from(qv);
                assert!(
                    acc.abs() <= NPU40_ACC_I30_MAX,
                    "W2-plane partial sum saturates"
                );
            }
            let exact: i64 = cr
                .iter()
                .zip(qr)
                .map(|(&cv, &qv)| i64::from(cv) * i64::from(qv))
                .sum();
            assert_eq!(acc, exact);
            out.push(requant_post_mac_o16(acc + i64::from(p[o].bias_i24), p[o]));
        }
    }
    out
}

fn vm(strict: bool) -> Npu40Vm {
    if strict {
        Npu40Vm::new(VmConfig::default()).unwrap()
    } else {
        // Numerics-focused VM constructor bypassing rule 5 checks.
        Npu40Vm::new_for_numerics_test(VmConfig::default()).unwrap()
    }
}

fn run_m1(n40: &N40File, rows: Option<usize>, x: &[i32], n: usize, strict: bool) -> Vec<i32> {
    let mut vm = vm(strict);
    let mut prog = match rows {
        Some(r) => vm.load_n40_variant(n40, r).unwrap(),
        None => vm.load_n40(n40).unwrap(),
    };
    let input: Vec<i8> = encode_a16_s8s8_vec(x).iter().map(|&b| b as i8).collect();
    let mut outs = Vec::new();
    for _ in ["cold", "warm"] {
        let res = vm.execute_loaded(&mut prog, &[&input]).unwrap();
        let raw: Vec<u8> = res.outputs[0].data_i8.iter().map(|&b| b as u8).collect();
        outs.push(decode_a16_s8s8_vec(&raw, n));
    }
    assert_eq!(outs[0], outs[1], "cold and warm runs differ");
    outs.pop().unwrap()
}

/// `regs[6]` weight widths the instruction streams load into `r14` (`MOVI r14`), in the programs
/// that calculate: a controller uses `r14` for something else.
fn reg6_widths(n40: &N40File) -> std::collections::BTreeSet<u32> {
    let bundle = &n40.bundles[0];
    let inb: Vec<_> = match &bundle.tail {
        TailSection::V8InbIvg { inb, .. } => inb.iter().map(|e| &e.blob).collect(),
        TailSection::V7Rlc(_) => Vec::new(),
    };
    let mut out = std::collections::BTreeSet::new();
    for blob in bundle.blobs.iter().chain(inb) {
        let calculates = |w: &[u8; 8]| {
            let op = n40c_isa::Instruction::from_le_bytes(*w).major_opcode();
            (0x10..=0x13).contains(&op)
        };
        if blob.kind != BlobKind::Instructions
            || !blob.data.as_chunks::<8>().0.iter().any(calculates)
        {
            continue;
        }
        for w in blob.data.as_chunks::<8>().0 {
            let n40c_isa::Instruction { hi, lo } = n40c_isa::Instruction::from_le_bytes(*w);
            if hi >> 24 == 0x20 && hi & 0x3f == 14 {
                out.insert(lo & 0xc000);
            }
        }
    }
    out
}

/// M=1 W6 GEMM vs the integer reference and vs the W8 compile of the same codes.
fn check_m1(k: usize, n: usize, mode: CoreMode, strict: bool, seed: u64) {
    let c = w6_codes(n, k, seed);
    let (w_scales, out_scales) = scales(n, k);
    let w6 = compile_npu40_gemm(&spec("w6", k, n, 6, &c, &w_scales, &out_scales, mode))
        .unwrap_or_else(|e| panic!("W6 K={k} N={n} {mode:?}: {e}"));
    let w8 = compile_npu40_gemm(&spec("w8", k, n, 8, &c, &w_scales, &out_scales, mode)).unwrap();
    assert_eq!(
        params_blob(&w6),
        params_blob(&w8),
        "one composite requantization"
    );
    assert_eq!(
        reg6_widths(&w6),
        [0x4000, 0x8000].into(),
        "W4 and W2 passes"
    );
    let ipt = &w6.bundles[0].inputs[0];
    assert_eq!(ipt.logical_shape[2] as usize, 2 * k);
    assert_eq!(ipt.padded_shape[2] as usize, 4 * k);
    for row in 0..2 {
        let q = input_codes(1, k, seed ^ (row + 11));
        let want = reference_rows(&c, &q, 1, k, n, params_blob(&w6));
        let got = run_m1(&w6, None, &w6_input_row(&q), n, strict);
        assert_eq!(got, want, "W6 K={k} N={n} {mode:?} row {row}");
        let got8 = run_m1(&w8, None, &q, n, strict);
        assert_eq!(got8, want, "W8 codes K={k} N={n} {mode:?} row {row}");
    }
}

#[test]
fn w6_m1_single_matches_integer_reference() {
    // 2 tiles per plane; 64 tiles per plane (two 32-tile chunks per plane); 48 tiles per plane
    // (a 32-tile and a 16-tile chunk per plane).
    check_m1(256, 192, CoreMode::Single, false, 1);
    check_m1(4096, 128, CoreMode::Single, false, 2);
    check_m1(3072, 64, CoreMode::Single, false, 3);
}

#[test]
fn w6_m1_global8_matches_integer_reference_under_rule5() {
    // K' = 4096 replays valid tile-aligned geometries; the strict VM enforces rule 5.
    check_m1(2048, 512, CoreMode::Global8, true, 4);
    check_m1(512, 512, CoreMode::Global8, false, 5);
}

/// Batched prefill variants of a W6 GEMM vs the integer reference, the decode variant and the
/// W8 compile of the same codes.
fn check_batched(k: usize, n: usize, rows: &[usize], mode: CoreMode, strict: bool, seed: u64) {
    let c = w6_codes(n, k, seed);
    let (w_scales, out_scales) = scales(n, k);
    let w6 = compile_npu40_gemm_variants(
        &spec("w6v", k, n, 6, &c, &w_scales, &out_scales, mode),
        rows,
        BatchedGemmKnobs::default(),
    )
    .unwrap_or_else(|e| panic!("W6 variants K={k} N={n} {mode:?}: {e}"));
    let w8 = compile_npu40_gemm_variants(
        &spec("w8v", k, n, 8, &c, &w_scales, &out_scales, mode),
        rows,
        BatchedGemmKnobs::default(),
    )
    .unwrap();
    assert_eq!(reg6_widths(&w6), [0x4000, 0x8000].into());
    let kp = 2 * k / 64;
    let oc_tiles = n.div_ceil(64);
    for &m in rows {
        let q = input_codes(m, k, seed ^ (m as u64));
        let want = reference_rows(&c, &q, m, k, n, params_blob(&w6));
        let mut row_major = Vec::with_capacity(m * kp * 128);
        for r in 0..m {
            row_major.extend(encode_a16_s8s8_vec(&w6_input_row(&q[r * k..(r + 1) * k])));
        }
        let lim = batched_super_chunk_lim(m as u32, 128, 32) as usize;
        let packed: Vec<i8> =
            pack_batched_activations_planar_tile_major(&row_major, m, kp, true, lim)
                .into_iter()
                .map(|b| b as i8)
                .collect();
        let mut vm = vm(strict);
        let mut prog = vm.load_n40_variant(&w6, m).unwrap();
        for pass in ["cold", "warm"] {
            let res = vm.execute_loaded(&mut prog, &[&packed]).unwrap();
            let raw: Vec<u8> = res.outputs[0].data_i8.iter().map(|&b| b as u8).collect();
            let rm = unpack_batched_output_planar_per_oc_tile(&raw, m, oc_tiles, true);
            for r in 0..m {
                let got = decode_a16_s8s8_vec(&rm[r * oc_tiles * 128..(r + 1) * oc_tiles * 128], n);
                assert_eq!(
                    got,
                    want[r * n..(r + 1) * n],
                    "W6 K={k} N={n} {mode:?} M={m} row {r} ({pass})"
                );
            }
        }
        // The decode variant and the W8 compile agree row by row.
        for r in [0, m - 1] {
            let qr = &q[r * k..(r + 1) * k];
            let got = run_m1(&w6, Some(1), &w6_input_row(qr), n, strict);
            assert_eq!(got, want[r * n..(r + 1) * n], "decode variant row {r}");
            let got8 = run_m1(&w8, Some(1), qr, n, strict);
            assert_eq!(got8, want[r * n..(r + 1) * n], "W8 codes decode row {r}");
        }
    }
}

#[test]
fn w6_batched_m64_and_m128_global8_match_integer_reference_under_rule5() {
    // M=64: one combined even/odd pass pair per chunk with per-chunk ActSRAM reloads (K' doubles
    // the activations past one 128 KiB bank). M=128: single-parity sub-passes.
    check_batched(2048, 512, &[64, 128], CoreMode::Global8, true, 6);
    check_batched(3072, 512, &[64], CoreMode::Global8, true, 7);
}

#[test]
fn w6_batched_single_resident_matches_integer_reference() {
    // K' = 512 at M=64 keeps every activation resident in one bank pair.
    check_batched(256, 128, &[4, 64], CoreMode::Single, false, 8);
}

#[test]
fn w6_specs_outside_the_plane_contract_are_refused() {
    let (k, n) = (192usize, 64usize);
    let c = w6_codes(n, k, 9);
    let (w_scales, out_scales) = scales(n, k);
    let odd = compile_npu40_gemm(&spec(
        "odd",
        k,
        n,
        6,
        &c,
        &w_scales,
        &out_scales,
        CoreMode::Single,
    ));
    assert!(format!("{:?}", odd.unwrap_err()).contains("multiple of 128"));
    let c = w6_codes(n, 256, 9);
    let (w_scales, out_scales) = scales(n, 256);
    let mut s = spec(
        "a8",
        256,
        n,
        6,
        &c,
        &w_scales,
        &out_scales,
        CoreMode::Single,
    );
    s.knobs = Npu40GemmIsaKnobs::default();
    assert!(format!("{:?}", compile_npu40_gemm(&s).unwrap_err()).contains("16-bit input"));
    let mut bad = c.clone();
    bad[5] = 30;
    let s = spec(
        "range",
        256,
        n,
        6,
        &bad,
        &w_scales,
        &out_scales,
        CoreMode::Single,
    );
    assert!(format!("{:?}", compile_npu40_gemm(&s).unwrap_err()).contains("outside"));
    let s = spec(
        "layout",
        256,
        n,
        6,
        &c,
        &w_scales,
        &out_scales,
        CoreMode::Single,
    );
    let knobs = BatchedGemmKnobs {
        act_layout: n40c_target::BatchedActLayout::ParityChunkRow,
        ..BatchedGemmKnobs::default()
    };
    let err = compile_npu40_gemm_variants(&s, &[64], knobs).unwrap_err();
    assert!(format!("{err:?}").contains("PlanarTileMajor"));
}

/// Write the W6 fixture the runtime's CPU simulator is checked against:
/// `W6_FIXTURE_OUT=<dir> cargo test -p n40c-sim --test w6_planes -- --ignored`.
/// `w6_k256_n128.n40` is a Single A16/O16 W6 GEMM (`K = 256`, `N = 128`) with an M=4 prefill
/// variant; `w6_k256_n128.io` holds the f32 inputs, the planar M=4 input bytes and the
/// `Npu40Vm` O16 codes of both variants.
#[test]
#[ignore]
fn write_runtime_cpu_sim_fixture() {
    let Some(dir) = std::env::var_os("W6_FIXTURE_OUT") else {
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let (k, n, rows, m) = (256usize, 128usize, 3usize, 4usize);
    let c = w6_codes(n, k, 0x5eed);
    let (w_scales, out_scales) = scales(n, k);
    let n40 = compile_npu40_gemm_variants(
        &spec(
            "w6_fixture",
            k,
            n,
            6,
            &c,
            &w_scales,
            &out_scales,
            CoreMode::Single,
        ),
        &[m],
        BatchedGemmKnobs::default(),
    )
    .unwrap();
    // Inputs whose peak sets the scale (the i30 guard stays far below it), quantized the way
    // the runtime does: q = round(x / (amax / 8159)).
    let xs = |count: usize, seed: u64| -> Vec<f32> {
        let mut s = seed;
        (0..count * k)
            .map(|_| ((lcg(&mut s) % 20_001) as f32 / 10_000.0) - 1.0)
            .collect()
    };
    let quantize = |x: &[f32]| -> Vec<i32> {
        let amax = x.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let dyn_in = (amax / NPU40_W6_A16_CODE_MAX as f32).max(1e-9);
        let inv = 1.0 / dyn_in;
        x.iter()
            .map(|&v| (v * inv).round().clamp(-8159.0, 8159.0) as i32)
            .collect()
    };
    let x_dec = xs(rows, 1);
    let mut codes_dec = Vec::new();
    for r in 0..rows {
        let q = quantize(&x_dec[r * k..(r + 1) * k]);
        let got = run_m1(&n40, Some(1), &w6_input_row(&q), n, false);
        assert_eq!(got, reference_rows(&c, &q, 1, k, n, params_blob(&n40)));
        codes_dec.extend(got);
    }
    let x_pre = xs(m, 2);
    let mut row_major = Vec::new();
    let mut q_pre = Vec::new();
    for r in 0..m {
        let q = quantize(&x_pre[r * k..(r + 1) * k]);
        row_major.extend(encode_a16_s8s8_vec(&w6_input_row(&q)));
        q_pre.extend(q);
    }
    let planar = pack_batched_activations_planar_tile_major(&row_major, m, 2 * k / 64, true, 32);
    let mut vm = vm(false);
    let mut prog = vm.load_n40_variant(&n40, m).unwrap();
    let packed: Vec<i8> = planar.iter().map(|&b| b as i8).collect();
    let res = vm.execute_loaded(&mut prog, &[&packed]).unwrap();
    let raw: Vec<u8> = res.outputs[0].data_i8.iter().map(|&b| b as u8).collect();
    let rm = unpack_batched_output_planar_per_oc_tile(&raw, m, n / 64, true);
    let mut codes_pre = Vec::new();
    for r in 0..m {
        codes_pre.extend(decode_a16_s8s8_vec(&rm[r * 256..(r + 1) * 256], n));
    }
    assert_eq!(
        codes_pre,
        reference_rows(&c, &q_pre, m, k, n, params_blob(&n40))
    );

    let mut io = b"W6FX".to_vec();
    for v in [k, n, rows, m] {
        io.extend_from_slice(&(v as u32).to_le_bytes());
    }
    io.extend(x_dec.iter().flat_map(|v| v.to_le_bytes()));
    io.extend(codes_dec.iter().flat_map(|v| v.to_le_bytes()));
    io.extend(x_pre.iter().flat_map(|v| v.to_le_bytes()));
    io.extend_from_slice(&planar);
    io.extend(codes_pre.iter().flat_map(|v| v.to_le_bytes()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("w6_k256_n128.n40"), n40.to_bytes()).unwrap();
    std::fs::write(dir.join("w6_k256_n128.io"), io).unwrap();
}
