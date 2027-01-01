// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Simulator verification of every Ling-3.0 auxiliary NPU graph in `dxcc_target::m1a_ling3`
//! against an FP32 host reference:
//! - Expert path: `two_plane_encode`, `residual_add`, `plus_balance`, `plus_descale`;
//! - Embedding, norms, and argmax: `embed_lookup`, `rmsnorm_dynamic`, `argmax`.

use dxcc_emit::{LayerMeta, Profile, assemble};
use dxcc_sim::Graph;
use dxcc_target::NpuGraph;
use dxcc_target::m1a::M1a;
use dxcc_target::m1a_ling3::{
    ARGMAX_CHUNK_SHIFT, ARGMAX_OUT, EMBED_DUMMY_IN, PLUS_GAIN_PAD, TWO_PLANE_PARAM_PAD, argmax, embed_lookup, plus_balance, plus_descale,
    residual_add, rmsnorm_dynamic, two_plane_encode,
};

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
        lo + (hi - lo) * u
    }
}

fn to_sim_graph(name: &str, g: &NpuGraph) -> Graph {
    let meta = LayerMeta {
        input_name: "x".into(),
        output_name: "y".into(),
        input_shape: g.input.shape_encoded.clone(),
        output_shape: g.output.shape_encoded.clone(),
        op_type: "Gemm".into(),
        node_name: name.into(),
        node_inputs: vec!["x".into()],
        attrs: Default::default(),
        calib_num: 0,
        calib_method: "minmax".into(),
    };
    let dx = assemble(&M1a, &meta, g, &Profile::default());
    Graph::from_dxnn(&dx).unwrap()
}

fn max_rel_err(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let mut diff = 0.0f64;
    let mut scale = 0.0f64;
    for (&a, &b) in got.iter().zip(want) {
        assert!(a.is_finite(), "non-finite simulated output {a}");
        diff = diff.max((f64::from(a) - f64::from(b)).abs());
        scale = scale.max(f64::from(b).abs());
    }
    if scale == 0.0 { diff } else { diff / scale }
}

fn host_argmax(xs: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_val = xs[0];
    for (i, &v) in xs.iter().enumerate().skip(1) {
        if v > best_val {
            best_val = v;
            best = i;
        }
    }
    best
}

fn decode_argmax_out(out: &[f32]) -> (f32, usize) {
    assert_eq!(out.len(), ARGMAX_OUT);
    assert!(out[3..].iter().all(|&v| v == 0.0), "expected zero-padded argmax tail");
    let chunk = out[1] as usize;
    let local = out[2] as usize;
    assert_eq!(chunk as f32, out[1], "chunk id must be exact integer");
    assert_eq!(local as f32, out[2], "local idx must be exact integer");
    (out[0], (chunk << ARGMAX_CHUNK_SHIFT) | local)
}

#[test]
fn two_plane_encode_sim_matches_fp32_reconstruction() {
    let d = 1536;
    let g = two_plane_encode(d).unwrap();
    let sim = to_sim_graph("two_plane_encode", &g);
    let mut rng = Rng(0x1111_2222_3333_4444);

    for (inv_x, k) in [(18.7f32, 256.0f32), (21.3, 256.0), (1.0, 128.0)] {
        let mut x: Vec<f32> = (0..d).map(|_| rng.f32(-8.0, 8.0)).collect();
        x[0] = 0.0;
        x[1] = 20.0; // saturates high plane at +127/inv_x; residual absorbed by low plane
        x[2] = -20.0; // saturates high plane at -127/inv_x
        let mut input = vec![0.0f32; d + TWO_PLANE_PARAM_PAD];
        input[..d].copy_from_slice(&x);
        input[d..d + 16].fill(inv_x);
        input[d + 16..d + 32].fill(1.0 / inv_x);
        input[d + 32..d + 48].fill(k);

        let y = sim.run(&input).unwrap();
        assert_eq!(y.len(), 2 * d);
        let (hi, lo) = y.split_at(d);

        // Verify reconstructed x_hi + x_lo / k matches x to FP24 precision, and every x_hi lies
        // on the quantized grid clamped to [-127, 127].
        let recon: Vec<f32> = hi.iter().zip(lo).map(|(&h, &l)| h + l / k).collect();
        let err = max_rel_err(&recon, &x);
        assert!(err < 1e-4, "inv_x={inv_x} k={k}: reconstruction rel err {err:.3e}");
        for &h in hi {
            let code = (h * inv_x).round();
            assert!(code.abs() <= 127.001, "high-plane code {code} exceeded +-127");
        }
    }
}

#[test]
fn residual_add_sim_matches_fp32() {
    let d = 1536;
    let g = residual_add(d).unwrap();
    let sim = to_sim_graph("residual_add", &g);
    let mut rng = Rng(0xaaaa_bbbb_cccc_dddd);
    let a: Vec<f32> = (0..d).map(|_| rng.f32(-10.0, 10.0)).collect();
    let b: Vec<f32> = (0..d).map(|_| rng.f32(-10.0, 10.0)).collect();
    let want: Vec<f32> = a.iter().zip(&b).map(|(&x, &y)| x + y).collect();
    let mut input = Vec::with_capacity(2 * d);
    input.extend_from_slice(&a);
    input.extend_from_slice(&b);

    let got = sim.run(&input).unwrap();
    let err = max_rel_err(&got, &want);
    assert!(err < 1e-4, "residual_add rel err {err:.3e}");
}

#[test]
fn plus_balance_and_descale_sim_match_fp32() {
    let mut rng = Rng(0x5555_6666_7777_8888);
    // Test both power-of-2 (2048) and non-power-of-2 (1536) widths, plus zero-input edge case.
    for k in [64usize, 1536, 2048] {
        let g = plus_balance(k).unwrap();
        let sim = to_sim_graph("plus_balance", &g);

        for zero in [false, true] {
            let x: Vec<f32> = if zero { vec![0.0; k] } else { (0..k).map(|_| rng.f32(-5.0, 5.0)).collect() };
            let s: Vec<f32> = (0..k).map(|_| rng.f32(0.1, 3.0)).collect();
            let xs: Vec<f32> = x.iter().zip(&s).map(|(&a, &b)| a * b).collect();
            let want_gain = xs.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-8);
            let want_xn: Vec<f32> = xs.iter().map(|&v| v / want_gain).collect();

            let mut input = Vec::with_capacity(2 * k);
            input.extend_from_slice(&x);
            input.extend_from_slice(&s);
            let out = sim.run(&input).unwrap();
            assert_eq!(out.len(), PLUS_GAIN_PAD + k);
            let got_gain = out[0];
            let gain_rel = (f64::from(got_gain) - f64::from(want_gain)).abs() / f64::from(want_gain);
            assert!(gain_rel < 1e-4, "k={k} zero={zero}: gain {got_gain} vs {want_gain} ({gain_rel:.3e})");
            let xn_err = max_rel_err(&out[PLUS_GAIN_PAD..], &want_xn);
            assert!(xn_err < 2e-4, "k={k} zero={zero}: xn rel err {xn_err:.3e}");
        }
    }

    // Output descaling with gain placed in lane 0 only (lanes 1..64 zero).
    let n = 8192;
    let gd = plus_descale(n).unwrap();
    let sim_d = to_sim_graph("plus_descale", &gd);
    let gain = 7.3125f32;
    let y: Vec<f32> = (0..n).map(|_| rng.f32(-4.0, 4.0)).collect();
    let want: Vec<f32> = y.iter().map(|&v| v * gain).collect();
    let mut input = vec![0.0f32; PLUS_GAIN_PAD + n];
    input[0] = gain;
    input[PLUS_GAIN_PAD..].copy_from_slice(&y);
    let got = sim_d.run(&input).unwrap();
    let err = max_rel_err(&got, &want);
    assert!(err < 1e-4, "plus_descale rel err {err:.3e}");
}

#[test]
fn embed_lookup_sim_is_bit_exact_with_rebound_weights() {
    let d = 1536;
    let g = embed_lookup(d).unwrap();
    let mut sim = to_sim_graph("embed_lookup", &g);
    let mut rng = Rng(0x9999_aaaa_bbbb_cccc);
    let dummy = [0.0f32; EMBED_DUMMY_IN];

    for _ in 0..4 {
        let row: Vec<f32> = (0..d).map(|_| rng.f32(-2.0, 2.0)).collect();
        let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
        sim.bind_weights(&bytes).unwrap();
        let got = sim.run(&dummy).unwrap();
        assert_eq!(got, row, "rebound FP32 embedding lookup must be bit-exact (0.0 error)");
    }
}

#[test]
fn rmsnorm_dynamic_sim_matches_fp32() {
    let d = 1536;
    let eps = 1e-6f32;
    let g = rmsnorm_dynamic(d, eps).unwrap();
    let sim = to_sim_graph("rmsnorm_dynamic", &g);
    let mut rng = Rng(0x1234_5678_9abc_def0);

    for scale in [1.0f32, 0.01, 50.0] {
        let x: Vec<f32> = (0..d).map(|_| rng.f32(-scale, scale)).collect();
        let gamma: Vec<f32> = (0..d).map(|_| rng.f32(0.5, 2.0)).collect();
        let ms = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / d as f64;
        let inv = (ms + f64::from(eps)).sqrt().recip();
        let want: Vec<f32> = x.iter().zip(&gamma).map(|(&v, &w)| (f64::from(v) * inv * f64::from(w)) as f32).collect();

        let mut input = Vec::with_capacity(2 * d);
        input.extend_from_slice(&x);
        input.extend_from_slice(&gamma);
        let got = sim.run(&input).unwrap();
        let err = max_rel_err(&got, &want);
        // FP24 rsqrt with one Newton step is good to about 3.4e-4 (see m1a_graph/rsqrt.rs).
        assert!(err < 4e-4, "scale={scale}: rmsnorm_dynamic rel err {err:.3e}");
    }
}

#[test]
fn argmax_sim_matches_host_including_ties_tail_mask_and_full_vocab() {
    let mut rng = Rng(0xfedc_ba98_7654_3210);

    // 1. Small non-64-aligned vocab (tail masking must ignore huge values past vocab).
    let vocab_small = 50;
    let g_small = argmax(vocab_small).unwrap();
    let sim_small = to_sim_graph("argmax_50", &g_small);
    let mut logits = vec![-100.0f32; 64];
    for v in &mut logits[..vocab_small] {
        *v = rng.f32(-10.0, -5.0);
    }
    logits[vocab_small..].fill(999.0); // invalid tail lanes MUST be ignored
    logits[37] = -2.0;
    logits[49] = -2.0; // exact tie: lower index 37 must win
    let (val, idx) = decode_argmax_out(&sim_small.run(&logits).unwrap());
    assert_eq!(idx, 37);
    assert_eq!(val, -2.0);

    // 2. Non-power-of-2 single chunk (1536) with negative-only logits and exact cross-half ties.
    let g_mid = argmax(1536).unwrap();
    let sim_mid = to_sim_graph("argmax_1536", &g_mid);
    let mut logits_mid: Vec<f32> = (0..1536).map(|_| rng.f32(-50.0, -20.0)).collect();
    logits_mid[19] = -12.5;
    logits_mid[1025] = -12.5; // tie across fold halves -> 19 must win
    logits_mid[1535] = -12.5; // tie in final lane -> 19 must win
    let (val, idx) = decode_argmax_out(&sim_mid.run(&logits_mid).unwrap());
    assert_eq!(idx, 19);
    assert_eq!(val, -12.5);

    // 3. Full Ling-3.0-tiny vocabulary (157,184 = 9 * 16384 + 9728), winning in last chunk and
    //    exact cross-chunk tie.
    let vocab_full = 157_184;
    let g_full = argmax(vocab_full).unwrap();
    let sim_full = to_sim_graph("argmax_157184", &g_full);
    let mut logits_full: Vec<f32> = (0..vocab_full).map(|_| rng.f32(-20.0, 10.0)).collect();
    logits_full[157_180] = 25.25; // exact in FP24, in final partial chunk 9
    let want_idx = host_argmax(&logits_full);
    assert_eq!(want_idx, 157_180);
    let (val, idx) = decode_argmax_out(&sim_full.run(&logits_full).unwrap());
    assert_eq!(idx, want_idx);
    assert_eq!(val, 25.25);

    // Cross-chunk tie: chunk 2 (index 2*16384 + 777) vs chunk 9 (157_180) -> chunk 2 wins.
    let tie_idx = 2 * 16_384 + 777;
    logits_full[tie_idx] = 25.25;
    let (val2, idx2) = decode_argmax_out(&sim_full.run(&logits_full).unwrap());
    assert_eq!(idx2, tie_idx);
    assert_eq!(val2, 25.25);
}

#[test]
fn sample_shard_matches_gumbel_max_at_both_scales_and_live_tail() {
    use dxcc_target::m1a_graph::step_a::sample_shard_graph;
    for t in [f32::NAN, f32::INFINITY, -0.5, 0.] {
        assert!(sample_shard_graph(2048, 8192, t).is_err());
    }
    assert!(sample_shard_graph(2048, 4479, 1.).is_err());
    for rows in [8192, 4480] {
        let sim = to_sim_graph("sample", &sample_shard_graph(2048, rows, 0.7).unwrap());
        for peak in [0.5f32, 2.] {
            for i in [0, 2047, 2048, rows - 1] {
                let mut input = vec![0.; 2048 + 2 * rows];
                input[2047] = -peak;
                input[2048 + i] = 0.25;
                input[2048 + rows + i] = 1.5;
                let out = sim.run(&input).unwrap();
                assert_eq!(out[16], i as f32);
                assert!((out[0] - (0.25 + 1.05 / peak)).abs() < 0.003, "peak={peak} score={}", out[0]);
            }
        }
    }
    let sim = to_sim_graph("sample", &sample_shard_graph(64, 64, 1.).unwrap());
    let mut rng = Rng(47);
    let (mut wins, mut misses) = (0, 0);
    for i in 0..1024 {
        let peak = if i % 2 == 0 { 0.5 } else { 2. };
        let mut x = [0.; 192];
        x[0] = peak;
        x[65] = 3f32.ln() / peak;
        x[66..128].fill(-100.);
        for v in &mut x[128..] {
            *v = -(-rng.f32(0., 1.).max(f32::EPSILON).ln()).ln();
        }
        let out = sim.run(&x).unwrap();
        assert!(out[16] == 0. || out[16] == 1.);
        wins += out[16] as usize;
        misses += usize::from((out[16] == 1.) != (x[129] + 3f32.ln() > x[128]));
    }
    println!("sample-shard wins={wins}/1024 reference_misses={misses}");
    assert!(wins.abs_diff(768) < 50 && misses <= 2);
}
