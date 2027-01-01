// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Simulator verification of `dxcc_target::m1a_route` (selection, full router, and combine)
//! against an FP32 host reference.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use dxcc_emit::{LayerMeta, Profile, assemble};
use dxcc_sim::{Graph, InputKind, Program};
use dxcc_target::NpuGraph;
use dxcc_target::m1a::M1a;
use dxcc_target::m1a_cnn::{add24, flush24, mul24, t15};
use dxcc_target::m1a_graph::Projection;
use dxcc_target::m1a_route::{
    COMBINE_FUSED_INPUT, COMBINE_INPUT, COMBINE_WEIGHT_PAD, CombineNext, CombineNextProj, EXPERTS, GROUP_SIZE, GROUPS, HIDDEN, KEEP_GROUPS,
    OutRouter, TOP_K, combine, combine_next, out_router, router, selection, selection_keys_scores, selection_with_bias,
};

// ---- FP32 host reference for router and combine ----

#[derive(Clone, Copy, Debug, PartialEq)]
struct Shape {
    experts: usize,
    top_k: usize,
    groups: usize,
    keep_groups: usize,
    scale: f32,
}

const LING3_SHAPE: Shape = Shape { experts: EXPERTS, top_k: TOP_K, groups: GROUPS, keep_groups: KEEP_GROUPS, scale: 2.5 };

/// Descending by value, then ascending by index.
fn before(values: &[f32], a: usize, b: usize) -> Ordering {
    values[b].total_cmp(&values[a]).then(a.cmp(&b))
}

/// FP32 router selection reference starting from `score` and `key`.
/// When `fp24_group_sum` is true, the group score uses `add24(first, second)` to match the
/// hardware's FP24 reduction when inputs are continuous non-dyadic floats.
fn route_ref_mode(s: Shape, score: &[f32], key: &[f32], fp24_group_sum: bool) -> (Vec<usize>, Vec<f32>) {
    assert_eq!(score.len(), s.experts);
    assert_eq!(key.len(), s.experts);
    let size = s.experts / s.groups;
    let group: Vec<f32> = key
        .chunks_exact(size)
        .map(|g| {
            let (mut first, mut second) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
            for &v in g {
                if v > first {
                    (first, second) = (v, first);
                } else if v > second {
                    second = v;
                }
            }
            if fp24_group_sum { add24(first, second) } else { first + second }
        })
        .collect();
    let mut kept: Vec<usize> = (0..s.groups).collect();
    kept.sort_by(|&a, &b| before(&group, a, b));
    let mut picks: Vec<usize> = kept[..s.keep_groups].iter().flat_map(|&g| g * size..(g + 1) * size).collect();
    picks.sort_by(|&a, &b| before(key, a, b));
    let ids = picks[..s.top_k].to_vec();
    let mut total = 0.0f32;
    let mut weights = vec![0.0f32; s.experts];
    for &e in &ids {
        total += score[e];
    }
    let denom = total + 1e-20;
    for &e in &ids {
        weights[e] = score[e] / denom * s.scale;
    }
    (ids, weights)
}

fn route_ref(s: Shape, score: &[f32], key: &[f32]) -> (Vec<usize>, Vec<f32>) {
    route_ref_mode(s, score, key, false)
}

fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn logits_ref(gate: &[f32], x: &[f32]) -> Vec<f32> {
    assert_eq!(gate.len(), EXPERTS * x.len());
    gate.chunks_exact(x.len()).map(|row| row.iter().zip(x).map(|(&a, &b)| a * b).sum()).collect()
}

fn route_from_logits(s: Shape, logits: &[f32], bias: &[f32]) -> (Vec<usize>, Vec<f32>) {
    let score: Vec<f32> = logits.iter().map(|&z| sigmoid_f32(z)).collect();
    let key: Vec<f32> = score.iter().zip(bias).map(|(&v, &b)| v + b).collect();
    route_ref(s, &score, &key)
}

fn combine_ref(experts: &[[f32; HIDDEN]; TOP_K], weights: &[f32; TOP_K], shared: &[f32; HIDDEN]) -> [f32; HIDDEN] {
    let mut out = [0.0f32; HIDDEN];
    for (y, &w) in experts.iter().zip(weights) {
        for (o, &v) in out.iter_mut().zip(y) {
            *o += v * w;
        }
    }
    for (o, &v) in out.iter_mut().zip(shared) {
        *o += v;
    }
    out
}

// ---- Deterministic PRNG (xorshift64*, zero external dependencies) ----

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

    fn usize(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }

    /// Exact dyadic FP24 value in `[lo, hi]` with step `1/1024` (exact in both FP32 and FP24).
    fn fp24_grid(&mut self, lo_steps: i32, hi_steps: i32) -> f32 {
        let span = (hi_steps - lo_steps + 1) as usize;
        let v = lo_steps + self.usize(span) as i32;
        v as f32 / 1024.0
    }

    /// Continuous FP24-truncated value in `(0.01, 1.0)`.
    fn fp24_unit(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
        t15(0.01 + 0.99 * u)
    }

    /// Standard normal sample via Box-Muller transform.
    fn normal(&mut self) -> f32 {
        let u1 = ((self.next_u64() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64);
        let u2 = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }
}

fn decode_program(g: &NpuGraph) -> Program {
    let mem = |name: &str| g.memory.iter().find(|r| r.name == name).unwrap().size;
    Program::decode(&g.rmap, InputKind::F32, mem("INPUT"), mem("OUTPUT"), mem("WEIGHT")).expect("program decode")
}

fn run_program(prog: &Program, weight: &[u8], input: &[f32]) -> Vec<f32> {
    let raw_in: Vec<u8> = input.iter().flat_map(|x| x.to_le_bytes()).collect();
    let out = prog.run(weight, &raw_in).expect("program run");
    assert!(out.unknown.iter().all(|&m| m == 0), "output has unknown bytes: {:?}", out.unknown);
    assert_eq!(out.bytes.len(), 4 * EXPERTS);
    out.bytes.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect()
}

fn run_program_prefix(prog: &Program, weight: &[u8], input: &[f32], out_len: usize) -> Vec<f32> {
    let raw_in: Vec<u8> = input.iter().flat_map(|x| x.to_le_bytes()).collect();
    let out = prog.run(weight, &raw_in).expect("program run");
    assert!(out.unknown[..out_len / 16].iter().all(|&m| m == 0), "output prefix has unknown bytes");
    assert!(out.bytes.len() >= 4 * out_len);
    out.bytes[..4 * out_len].as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect()
}

fn assert_matches(got: &[f32], want_ids: &[usize], want_weights: &[f32], label: &str) {
    assert_eq!(got.len(), EXPERTS, "{label}");
    let mut expected_mask = [false; EXPERTS];
    for &id in want_ids {
        expected_mask[id] = true;
    }
    let all_zero_scores = want_ids.iter().all(|&id| want_weights[id] == 0.0);
    if !all_zero_scores {
        let mut got_ids: Vec<usize> = got.iter().enumerate().filter(|&(_, &w)| w != 0.0).map(|(i, _)| i).collect();
        let mut exp_ids = want_ids.to_vec();
        got_ids.sort_unstable();
        exp_ids.sort_unstable();
        assert_eq!(got_ids, exp_ids, "{label}: picked expert set mismatch");
    }
    for e in 0..EXPERTS {
        if !expected_mask[e] {
            assert_eq!(got[e].to_bits(), 0, "{label}: unselected expert {e} has nonzero weight {}", got[e]);
        } else {
            let w = want_weights[e];
            let tol = 1e-3 * w.abs().max(1e-6);
            assert!(
                (got[e] - w).abs() <= tol,
                "{label}: expert {e} weight {} differs from expected {w} (diff {})",
                got[e],
                (got[e] - w).abs()
            );
        }
    }
}

#[test]
fn selection_matches_route_rs_on_random_keys_and_ties() {
    let npu = selection(LING3_SHAPE.scale).expect("build selection graph");
    let prog = decode_program(&npu);

    // Also verify full DXNN container assembly + Graph::from_dxnn + Graph::run.
    let meta = LayerMeta {
        input_name: "keys".into(),
        output_name: "weights".into(),
        input_shape: vec![1, EXPERTS],
        output_shape: vec![1, EXPERTS],
        op_type: "MoeRoute".into(),
        node_name: "moe_route".into(),
        node_inputs: vec!["keys".into()],
        attrs: BTreeMap::new(),
        calib_num: 0,
        calib_method: "none".into(),
    };
    let dxnn = assemble(&M1a, &meta, &npu, &Profile::own());
    let sim_graph = Graph::from_dxnn(&dxnn).expect("decode assembled DXNN");

    let mut rng = Rng(0x5eed_cafe_1234_5678);

    // 1. Deterministic edge cases.
    let edge_cases: Vec<(&str, [f32; EXPERTS])> = vec![
        ("all_equal", [0.5; EXPERTS]),
        ("all_zero", [0.0; EXPERTS]),
        ("ascending", std::array::from_fn(|i| (i + 1) as f32 / 256.0)),
        ("descending", std::array::from_fn(|i| (EXPERTS - i) as f32 / 256.0)),
        ("group_limit_drops_single_largest_key", {
            let mut k = [0.001f32; EXPERTS];
            // Group 0 has the single largest key overall (10.0), but its top-2 sum is 10.001.
            k[0] = 10.0;
            // Groups 4..8 each have two keys of 6.0 (sum 12.0 > 10.001), so group 0 must be dropped.
            for g in 4..8 {
                k[g * GROUP_SIZE + 3] = 6.0;
                k[g * GROUP_SIZE + 11] = 6.0;
            }
            k
        }),
        ("tiny_positive_scores", std::array::from_fn(|i| t15(1e-6 * ((i * 7) % 19 + 1) as f32))),
        ("large_positive_scores", std::array::from_fn(|i| 1000.0 + ((i * 13) % 64) as f32)),
        ("all_groups_tied_on_top2_sum", {
            // Every group has top-2 sum = 1.0, so groups 0..4 must win by group index.
            let mut k = [0.125f32; EXPERTS];
            for g in 0..GROUPS {
                k[g * GROUP_SIZE + 2] = 0.5;
                k[g * GROUP_SIZE + 9] = 0.5;
            }
            // Give group 7 higher individual third elements that still don't change top-2 sum.
            k[7 * GROUP_SIZE + 4] = 0.4375;
            k
        }),
    ];

    for (name, keys) in &edge_cases {
        let (want_ids, want_weights) = route_ref(LING3_SHAPE, keys, keys);
        let got = run_program(&prog, &npu.weight, keys);
        assert_matches(&got, &want_ids, &want_weights, name);
        let got_dxnn = sim_graph.run(keys).expect("dxnn graph run");
        assert_eq!(got, got_dxnn, "{name}: DXNN container run differs from Program::run");
    }

    // 2. 100 random positive key vectors (exact dyadic FP24 grid, no FP32 vs FP24 group-sum tie drift).
    for case in 0..100 {
        let keys: [f32; EXPERTS] = std::array::from_fn(|_| rng.fp24_grid(1, 1024));
        let (want_ids, want_weights) = route_ref(LING3_SHAPE, &keys, &keys);
        let got = run_program(&prog, &npu.weight, &keys);
        assert_matches(&got, &want_ids, &want_weights, &format!("random_grid_{case}"));
    }

    // 3. 50 continuous random FP24 vectors in (0.01, 1.0).
    for case in 0..50 {
        let keys: [f32; EXPERTS] = std::array::from_fn(|_| rng.fp24_unit());
        let (want_ids, want_weights) = route_ref_mode(LING3_SHAPE, &keys, &keys, true);
        let got = run_program(&prog, &npu.weight, &keys);
        assert_matches(&got, &want_ids, &want_weights, &format!("random_unit_{case}"));
    }

    // 4. 50 heavy-tie vectors: only 4 distinct values -> massive intra-group, inter-group, and top-8 ties.
    let palette = [0.125f32, 0.25, 0.5, 0.75];
    for case in 0..50 {
        let keys: [f32; EXPERTS] = std::array::from_fn(|_| palette[rng.usize(palette.len())]);
        let (want_ids, want_weights) = route_ref(LING3_SHAPE, &keys, &keys);
        let got = run_program(&prog, &npu.weight, &keys);
        assert_matches(&got, &want_ids, &want_weights, &format!("heavy_ties_{case}"));
    }

    // 5. 30 targeted top-8 boundary ties: 12 experts share the exact 8th-rank key across kept groups.
    for case in 0..30 {
        let mut keys: [f32; EXPERTS] = std::array::from_fn(|_| rng.fp24_grid(1, 200));
        // Force groups 1, 3, 5, 6 to be the 4 kept groups with top values, and plant ties at 0.5.
        for &g in &[1usize, 3, 5, 6] {
            keys[g * GROUP_SIZE + rng.usize(GROUP_SIZE)] = 1.0;
            for slot in 0..3 {
                let idx = g * GROUP_SIZE + (slot * 5 + case) % GROUP_SIZE;
                if keys[idx] < 1.0 {
                    keys[idx] = 0.5;
                }
            }
        }
        let (want_ids, want_weights) = route_ref(LING3_SHAPE, &keys, &keys);
        let got = run_program(&prog, &npu.weight, &keys);
        assert_matches(&got, &want_ids, &want_weights, &format!("boundary_tie_{case}"));
    }
}

#[test]
fn selection_with_bias_matches_route_rs_including_negative_keys() {
    let mut rng = Rng(0xdead_beef_9876_5432);
    // Negative and positive expert biases so keys span negative and positive ranges.
    let bias: [f32; EXPERTS] = std::array::from_fn(|_| rng.fp24_grid(-2048, 2048));
    let npu = selection_with_bias(&bias, LING3_SHAPE.scale).expect("build biased selection graph");
    let prog = decode_program(&npu);

    for case in 0..50 {
        let scores: [f32; EXPERTS] = std::array::from_fn(|_| rng.fp24_grid(1, 1024));
        // The NPU computes `key = add24(t15(score), t15(bias))`; with dyadic 1/1024 grid this is exact.
        let keys: [f32; EXPERTS] = std::array::from_fn(|i| add24(t15(scores[i]), t15(bias[i])));
        let (want_ids, want_weights) = route_ref(LING3_SHAPE, &scores, &keys);
        let got = run_program(&prog, &npu.weight, &scores);
        assert_matches(&got, &want_ids, &want_weights, &format!("biased_{case}"));
    }

    // All-negative keys (scores in (0, 1), bias = -3.0 everywhere): verifies padding columns 8..15
    // (which hold 0.0 > negative group scores) never corrupt group ranking.
    let neg_bias = [-3.0f32; EXPERTS];
    let npu_neg = selection_with_bias(&neg_bias, LING3_SHAPE.scale).expect("build negative-bias graph");
    let prog_neg = decode_program(&npu_neg);
    for case in 0..20 {
        let scores: [f32; EXPERTS] = std::array::from_fn(|_| rng.fp24_grid(1, 1000));
        let keys: [f32; EXPERTS] = std::array::from_fn(|i| add24(scores[i], neg_bias[i]));
        assert!(keys.iter().all(|&k| k < 0.0));
        let (want_ids, want_weights) = route_ref(LING3_SHAPE, &scores, &keys);
        let got = run_program(&prog_neg, &npu_neg.weight, &scores);
        assert_matches(&got, &want_ids, &want_weights, &format!("all_negative_keys_{case}"));
    }
}

#[test]
fn selection_keys_scores_separates_selection_from_weights() {
    let npu = selection_keys_scores(LING3_SHAPE.scale).expect("build keys+scores selection graph");
    let prog = decode_program(&npu);
    let mut rng = Rng(0x1111_2222_3333_4444);

    for case in 0..30 {
        let keys: [f32; EXPERTS] = std::array::from_fn(|_| rng.fp24_grid(-1024, 1024));
        let scores: [f32; EXPERTS] = std::array::from_fn(|_| rng.fp24_grid(1, 1024));
        let (want_ids, want_weights) = route_ref(LING3_SHAPE, &scores, &keys);
        let mut input = Vec::with_capacity(2 * EXPERTS);
        input.extend_from_slice(&keys);
        input.extend_from_slice(&scores);
        let got = run_program(&prog, &npu.weight, &input);
        assert_matches(&got, &want_ids, &want_weights, &format!("keys_scores_{case}"));
    }
}

#[test]
fn router_matches_reference_on_random_x_and_gate() {
    let mut rng = Rng(0x2026_1231_face_b00c);
    let x_scales = [1.0f32, 1.0, 0.1, 5.0];
    let trials_per_gate = 25usize;
    let total_trials = x_scales.len() * trials_per_gate;
    let mut differing_sets = 0usize;

    for (g_idx, &x_scale) in x_scales.iter().enumerate() {
        let gate_std = 1.0 / ((HIDDEN as f32).sqrt() * x_scale);
        let gate: Vec<f32> = (0..EXPERTS * HIDDEN).map(|_| rng.normal() * gate_std).collect();
        let bias: [f32; EXPERTS] = std::array::from_fn(|_| rng.normal() * 0.05);

        let npu = router(&gate, &bias, LING3_SHAPE.scale).expect("build router graph");
        let cmds = dxcc_command::decode(&npu.rmap).expect("decode router commands");
        assert!(dxcc_target::m1a_check::unverified(&cmds).is_empty(), "router emitted unverified warnings");
        let prog = decode_program(&npu);

        let sim_graph = if g_idx == 0 {
            let meta = LayerMeta {
                input_name: "hidden".into(),
                output_name: "weights".into(),
                input_shape: vec![1, HIDDEN],
                output_shape: vec![1, EXPERTS],
                op_type: "MoeRouter".into(),
                node_name: "moe_router".into(),
                node_inputs: vec!["hidden".into()],
                attrs: BTreeMap::new(),
                calib_num: 0,
                calib_method: "none".into(),
            };
            let dxnn = assemble(&M1a, &meta, &npu, &Profile::own());
            Some(Graph::from_dxnn(&dxnn).expect("decode assembled router DXNN"))
        } else {
            None
        };

        // Zero-input edge case on the first gate: logits = 0, sigmoid(0) ≈ 0.5 -> 8 equal weights summing to scale.
        if g_idx == 0 {
            let zeros = [0.0f32; HIDDEN];
            let got = run_program_prefix(&prog, &npu.weight, &zeros, EXPERTS);
            let picked: Vec<usize> = got.iter().enumerate().filter(|&(_, &w)| w != 0.0).map(|(i, _)| i).collect();
            assert_eq!(picked.len(), TOP_K, "router_zero_x: expected {TOP_K} nonzero weights");
            let expected_each = LING3_SHAPE.scale / TOP_K as f32;
            for &e in &picked {
                assert!((got[e] - expected_each).abs() <= 1e-3, "router_zero_x: expert {e} weight {} differs from {expected_each}", got[e]);
            }
            for (e, &w) in got.iter().enumerate() {
                if !picked.contains(&e) {
                    assert_eq!(w.to_bits(), 0, "router_zero_x: unselected expert {e} has nonzero weight {w}");
                }
            }
        }

        for case in 0..trials_per_gate {
            let x: [f32; HIDDEN] = std::array::from_fn(|_| rng.normal() * x_scale);
            let logits = logits_ref(&gate, &x);
            let (want_ids, want_weights) = route_from_logits(LING3_SHAPE, &logits, &bias);

            let got = run_program_prefix(&prog, &npu.weight, &x, EXPERTS);
            if case == 0
                && let Some(ref graph) = sim_graph
            {
                let got_dxnn = graph.run(&x).expect("router dxnn graph run");
                assert_eq!(got, got_dxnn, "router DXNN container run differs from Program::run");
            }

            let got_ids: Vec<usize> = got.iter().enumerate().filter(|&(_, &w)| w != 0.0).map(|(i, _)| i).collect();
            assert_eq!(got_ids.len(), TOP_K, "gate {g_idx} case {case}: expected {TOP_K} nonzero weights");

            let mut want_sorted = want_ids.clone();
            want_sorted.sort_unstable();
            if got_ids != want_sorted {
                differing_sets += 1;
            } else {
                for e in 0..EXPERTS {
                    if want_weights[e] == 0.0 {
                        assert_eq!(got[e].to_bits(), 0, "gate {g_idx} case {case}: unselected expert {e} nonzero");
                    } else {
                        let w = want_weights[e];
                        let tol = 2e-3 * w.abs().max(1e-6);
                        assert!((got[e] - w).abs() <= tol, "gate {g_idx} case {case}: expert {e} weight {} vs {w}", got[e]);
                    }
                }
            }
        }
    }

    println!("router differing top-8 sets: {differing_sets} / {total_trials}");
    assert!(differing_sets <= 5, "too many differing top-8 sets vs FP32 reference: {differing_sets} / {total_trials}");
}

fn pack_combine_input(weights: &[f32; TOP_K], experts: &[[f32; HIDDEN]; TOP_K], shared: &[f32; HIDDEN]) -> Vec<f32> {
    let mut input = Vec::with_capacity(COMBINE_INPUT);
    input.extend_from_slice(weights);
    input.resize(COMBINE_WEIGHT_PAD, 0.0);
    for y in experts {
        input.extend_from_slice(y);
    }
    input.extend_from_slice(shared);
    assert_eq!(input.len(), COMBINE_INPUT);
    input
}

#[test]
fn combine_matches_reference_on_random_inputs() {
    let npu = combine().expect("build combine graph");
    let prog = decode_program(&npu);

    let meta = LayerMeta {
        input_name: "combine_in".into(),
        output_name: "combined".into(),
        input_shape: vec![1, COMBINE_INPUT],
        output_shape: vec![1, HIDDEN],
        op_type: "MoeCombine".into(),
        node_name: "moe_combine".into(),
        node_inputs: vec!["combine_in".into()],
        attrs: BTreeMap::new(),
        calib_num: 0,
        calib_method: "none".into(),
    };
    let dxnn = assemble(&M1a, &meta, &npu, &Profile::own());
    let sim_graph = Graph::from_dxnn(&dxnn).expect("decode assembled combine DXNN");

    let mut rng = Rng(0xc0ab_1ae0_5678_9abc);

    // 1. Edge cases: zero weights (output = shared) and single active slot.
    let experts_edge: [[f32; HIDDEN]; TOP_K] = std::array::from_fn(|_| std::array::from_fn(|_| rng.normal()));
    let shared_edge: [f32; HIDDEN] = std::array::from_fn(|_| rng.normal());
    let zero_w = [0.0f32; TOP_K];
    let in_zero = pack_combine_input(&zero_w, &experts_edge, &shared_edge);
    let got_zero = run_program_prefix(&prog, &npu.weight, &in_zero, HIDDEN);
    let got_zero_dxnn = sim_graph.run(&in_zero).expect("combine dxnn run");
    assert_eq!(got_zero, got_zero_dxnn, "combine DXNN run differs from Program::run");
    for c in 0..HIDDEN {
        assert_eq!(got_zero[c], flush24(t15(shared_edge[c])), "zero_weights channel {c}");
    }

    let mut one_w = [0.0f32; TOP_K];
    one_w[3] = 1.25;
    let in_one = pack_combine_input(&one_w, &experts_edge, &shared_edge);
    let got_one = run_program_prefix(&prog, &npu.weight, &in_one, HIDDEN);
    for c in 0..HIDDEN {
        let expected = add24(mul24(t15(experts_edge[3][c]), t15(1.25)), t15(shared_edge[c]));
        assert_eq!(got_one[c], expected, "single_slot channel {c}");
    }

    // 2. 50 random combine trials against the FP32 slot-order reference.
    let mut max_rel_inf = 0.0f64;
    let mut max_rel_l2 = 0.0f64;
    let mut max_rel_elem = 0.0f64;

    for _ in 0..50 {
        let raw_w: [f32; TOP_K] = std::array::from_fn(|_| rng.fp24_unit());
        let w_sum: f32 = raw_w.iter().sum();
        let weights: [f32; TOP_K] = std::array::from_fn(|i| raw_w[i] / w_sum * LING3_SHAPE.scale);
        let experts: [[f32; HIDDEN]; TOP_K] = std::array::from_fn(|_| std::array::from_fn(|_| rng.normal()));
        let shared: [f32; HIDDEN] = std::array::from_fn(|_| rng.normal());

        let want = combine_ref(&experts, &weights, &shared);
        let input = pack_combine_input(&weights, &experts, &shared);
        let got = run_program_prefix(&prog, &npu.weight, &input, HIDDEN);

        let mut err_inf = 0.0f64;
        let mut ref_inf = 0.0f64;
        let mut err_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for c in 0..HIDDEN {
            let e = (f64::from(got[c]) - f64::from(want[c])).abs();
            let r = f64::from(want[c]).abs();
            err_inf = err_inf.max(e);
            ref_inf = ref_inf.max(r);
            err_sq += e * e;
            ref_sq += r * r;
        }
        let rms = (ref_sq / HIDDEN as f64).sqrt();
        for c in 0..HIDDEN {
            let r = f64::from(want[c]).abs();
            if r >= 0.5 * rms {
                let e = (f64::from(got[c]) - f64::from(want[c])).abs();
                max_rel_elem = max_rel_elem.max(e / r);
            }
        }
        max_rel_inf = max_rel_inf.max(err_inf / ref_inf);
        max_rel_l2 = max_rel_l2.max((err_sq / ref_sq).sqrt());
    }

    println!("combine max relative error: linf={max_rel_inf:.3e}, l2={max_rel_l2:.3e}, elem(|y|>=0.5*rms)={max_rel_elem:.3e}");
    assert!(max_rel_inf < 1e-3, "combine linf relative error too large: {max_rel_inf:e}");
    assert!(max_rel_l2 < 1e-3, "combine l2 relative error too large: {max_rel_l2:e}");
    assert!(max_rel_elem < 2e-3, "combine elementwise relative error too large: {max_rel_elem:e}");
}

// ---- FP32 references for Cut (1) out_router and Cut (2) combine_next ----

fn rmsnorm_ref(x: &[f32], gamma: &[f32], eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), gamma.len());
    let mean_sq: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len() as f64;
    let inv = (mean_sq + f64::from(eps)).sqrt().recip();
    x.iter().zip(gamma).map(|(&v, &g)| (f64::from(v) * inv * f64::from(g)) as f32).collect()
}

fn quantize_matrix_sym(w: &[f32], n: usize, k: usize, bits: u8, inv_in: f32) -> (Vec<i8>, Vec<f32>) {
    let qmax = ((1i32 << (bits - 1)) - 1) as f64;
    let mut q = vec![0i8; n * k];
    let mut s = vec![0.0f32; n];
    for r in 0..n {
        let row = &w[r * k..(r + 1) * k];
        let amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let step = if amax == 0.0 { 1.0 } else { f64::from(amax) / qmax };
        s[r] = (step / f64::from(inv_in)) as f32;
        for c in 0..k {
            q[r * k + c] = (f64::from(row[c]) / step).round().clamp(-qmax, qmax) as i8;
        }
    }
    (q, s)
}

fn linear_fp32_ref(w: &[f32], b: Option<&[f32]>, n: usize, k: usize, x: &[f32]) -> Vec<f32> {
    assert_eq!(w.len(), n * k);
    assert_eq!(x.len(), k);
    (0..n)
        .map(|r| {
            let dot: f64 = w[r * k..(r + 1) * k].iter().zip(x).map(|(&a, &v)| f64::from(a) * f64::from(v)).sum();
            (dot + f64::from(b.map_or(0.0, |bv| bv[r]))) as f32
        })
        .collect()
}

fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let err: f64 = got.iter().zip(want).map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2)).sum();
    let norm: f64 = want.iter().map(|&b| f64::from(b).powi(2)).sum();
    (err / norm.max(1e-24)).sqrt()
}

#[test]
fn optimized_router_reduces_model_latency() {
    let mut rng = Rng(0x7007_1a7e_1234_5678);
    let gate_std = 1.0 / (HIDDEN as f32).sqrt();
    let gate: Vec<f32> = (0..EXPERTS * HIDDEN).map(|_| rng.normal() * gate_std).collect();
    let bias: [f32; EXPERTS] = std::array::from_fn(|_| rng.normal() * 0.05);
    let npu = router(&gate, &bias, LING3_SHAPE.scale).expect("build optimized router");
    let prog = decode_program(&npu);
    let lat = prog.approximate_latency();
    println!("optimized router: {} cmds, {} layers, npu_us={:.2}", npu.commands, npu.layers, lat.npu_us);
    // Original 38-layer router modeled ~100.3 us (92 us measured on DX-M1); optimized 10-layer router
    // removes 28 DRAM layers and drops modeled NPU device time below 60 us.
    assert!(lat.npu_us < 60.0, "expected optimized router npu_us < 60 us, got {:.2}", lat.npu_us);
}

#[test]
fn out_router_matches_fp32_and_standalone_router_bit_exact() {
    let mut rng = Rng(0x0001_0077_5678_9abc);
    let o_k = 2048usize;
    let eps = 1e-6f32;

    let w_o_std = 1.0 / (o_k as f32).sqrt();
    let w_o: Vec<f32> = (0..HIDDEN * o_k).map(|_| rng.normal() * w_o_std).collect();
    let b_o: Vec<f32> = (0..HIDDEN).map(|_| rng.normal() * 0.05).collect();
    let gamma: Vec<f32> = (0..HIDDEN).map(|_| 0.8 + 0.4 * rng.fp24_unit()).collect();
    let gate_std = 1.0 / (HIDDEN as f32).sqrt();
    let gate: Vec<f32> = (0..EXPERTS * HIDDEN).map(|_| rng.normal() * gate_std).collect();
    let bias: [f32; EXPERTS] = std::array::from_fn(|_| rng.normal() * 0.05);

    let router_npu = router(&gate, &bias, LING3_SHAPE.scale).expect("build standalone router");
    let router_prog = decode_program(&router_npu);

    let o_in: Vec<f32> = (0..o_k).map(|_| rng.normal() * 0.5).collect();
    let hidden: Vec<f32> = (0..HIDDEN).map(|_| rng.normal() * 1.0).collect();
    let mut fused_in = Vec::with_capacity(o_k + HIDDEN);
    fused_in.extend_from_slice(&o_in);
    fused_in.extend_from_slice(&hidden);

    let delta_ref = linear_fp32_ref(&w_o, Some(&b_o), HIDDEN, o_k, &o_in);
    let h1_ref: Vec<f32> = hidden.iter().zip(&delta_ref).map(|(&h, &d)| h + d).collect();
    let n1_ref = rmsnorm_ref(&h1_ref, &gamma, eps);

    for &(one_plane_o, o_wbits, tol_h1) in &[(true, 8u8, 3e-2), (true, 6u8, 6e-2), (false, 8u8, 2e-2), (false, 6u8, 6e-2)] {
        let inv_o = 32.0f32;
        let (q_o, s_o) = quantize_matrix_sym(&w_o, HIDDEN, o_k, o_wbits, inv_o);
        let npu = out_router(&OutRouter {
            o_proj: Projection { q: &q_o, s: &s_o, b: Some(&b_o), inv: inv_o, off: 0.0 },
            o_k,
            one_plane_o,
            o_wbits,
            post_norm_gamma: &gamma,
            eps,
            gate: &gate,
            bias: &bias,
            scale: LING3_SHAPE.scale,
        })
        .expect("build out_router graph");
        let cmds = dxcc_command::decode(&npu.rmap).expect("decode out_router commands");
        assert!(dxcc_target::m1a_check::unverified(&cmds).is_empty(), "out_router emitted unverified warnings");
        let prog = decode_program(&npu);
        let out = run_program_prefix(&prog, &npu.weight, &fused_in, EXPERTS + 2 * HIDDEN);

        // Also check DXNN container roundtrip on the 2-plane W6 variant.
        if !one_plane_o && o_wbits == 6 {
            let meta = LayerMeta {
                input_name: "o_and_hidden".into(),
                output_name: "weights_n1_h1".into(),
                input_shape: vec![1, o_k + HIDDEN],
                output_shape: vec![1, EXPERTS + 2 * HIDDEN],
                op_type: "MoeOutRouter".into(),
                node_name: "moe_out_router".into(),
                node_inputs: vec!["o_and_hidden".into()],
                attrs: BTreeMap::new(),
                calib_num: 0,
                calib_method: "none".into(),
            };
            let dxnn = assemble(&M1a, &meta, &npu, &Profile::own());
            let sim_graph = Graph::from_dxnn(&dxnn).expect("decode out_router DXNN");
            let dxnn_out = sim_graph.run(&fused_in).expect("run out_router DXNN");
            assert_eq!(out, dxnn_out, "out_router DXNN output differs from Program::run");
        }

        let got_w = &out[..EXPERTS];
        let got_n1 = &out[EXPERTS..EXPERTS + HIDDEN];
        let got_h1 = &out[EXPERTS + HIDDEN..];

        let err_h1 = rel_l2(got_h1, &h1_ref);
        let err_n1 = rel_l2(got_n1, &n1_ref);
        assert!(err_h1 < tol_h1, "out_router(one={one_plane_o}, w{o_wbits}) h1 rel_l2={err_h1:e}");
        assert!(err_n1 < tol_h1, "out_router(one={one_plane_o}, w{o_wbits}) n1 rel_l2={err_n1:e}");

        // Bit-identity check: router weights produced inside out_router MUST be bit-identical
        // to running the standalone router graph on got_n1!
        let standalone_w = run_program_prefix(&router_prog, &router_npu.weight, got_n1, EXPERTS);
        let got_bits: Vec<u32> = got_w.iter().map(|v| v.to_bits()).collect();
        let ref_bits: Vec<u32> = standalone_w.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got_bits, ref_bits, "out_router(one={one_plane_o}, w{o_wbits}) weights must be bit-identical to standalone router(n1)");
    }
}

fn pack_combine_fused_input(
    weights: &[f32; TOP_K],
    h1: &[f32; HIDDEN],
    experts: &[[f32; HIDDEN]; TOP_K],
    shared: &[f32; HIDDEN],
) -> Vec<f32> {
    let mut input = Vec::with_capacity(COMBINE_FUSED_INPUT);
    input.extend_from_slice(weights);
    input.resize(COMBINE_WEIGHT_PAD, 0.0);
    input.extend_from_slice(h1);
    for y in experts {
        input.extend_from_slice(y);
    }
    input.extend_from_slice(shared);
    assert_eq!(input.len(), COMBINE_FUSED_INPUT);
    input
}

#[test]
fn combine_next_matches_fp32_and_standalone_combine() {
    let mut rng = Rng(0xc0ab_2222_3333_4444);
    let eps = 1e-6f32;

    let raw_w: [f32; TOP_K] = std::array::from_fn(|_| rng.fp24_unit());
    let w_sum: f32 = raw_w.iter().sum();
    let weights: [f32; TOP_K] = std::array::from_fn(|i| raw_w[i] / w_sum * LING3_SHAPE.scale);
    let h1: [f32; HIDDEN] = std::array::from_fn(|_| rng.normal());
    let experts: [[f32; HIDDEN]; TOP_K] = std::array::from_fn(|_| std::array::from_fn(|_| rng.normal() * 0.5));
    let shared: [f32; HIDDEN] = std::array::from_fn(|_| rng.normal() * 0.5);
    let gamma: Vec<f32> = (0..HIDDEN).map(|_| 0.8 + 0.4 * rng.fp24_unit()).collect();

    // Run standalone combine to verify exact bit-identity of moe_out + h1.
    let comb_npu = combine().expect("build standalone combine");
    let comb_prog = decode_program(&comb_npu);
    let comb_in = pack_combine_input(&weights, &experts, &shared);
    let moe_standalone = run_program_prefix(&comb_prog, &comb_npu.weight, &comb_in, HIDDEN);

    let moe_ref = combine_ref(&experts, &weights, &shared);
    let h2_ref: Vec<f32> = h1.iter().zip(&moe_ref).map(|(&a, &b)| a + b).collect();
    let h2_fp24_exact: Vec<f32> = h1.iter().zip(&moe_standalone).map(|(&a, &b)| add24(t15(a), t15(b))).collect();
    let x_norm_ref = rmsnorm_ref(&h2_ref, &gamma, eps);

    let fused_in = pack_combine_fused_input(&weights, &h1, &experts, &shared);

    // 1. KDA next_proj (N = 10256 = 10240 + 16 tail, W6, 1-plane, return_normed = false)
    // 2. MLA next_proj (N = 848 = 832 + 16 tail, W6, 2-plane, return_normed = false)
    // 3. Final head00 (N = 8192, W6, 1-plane, return_normed = true)
    // 4. Final norm only (N = 0, return_normed = true)
    for &(label, next_n, one_plane, wbits, return_normed) in &[
        ("kda_10256_w6_1p", 10256usize, true, 6u8, false),
        ("mla_848_w6_2p", 848usize, false, 6u8, false),
        ("head00_8192_w6_1p", 8192usize, true, 6u8, true),
        ("final_norm_only", 0usize, true, 8u8, true),
    ] {
        let inv = 32.0f32;
        let w_std = 1.0 / (HIDDEN as f32).sqrt();
        let w_next: Vec<f32> = (0..next_n * HIDDEN).map(|_| rng.normal() * w_std).collect();
        let (q_next, s_next) = quantize_matrix_sym(&w_next, next_n, HIDDEN, wbits, inv);
        let next = (next_n > 0).then_some(CombineNextProj {
            proj: Projection { q: &q_next, s: &s_next, b: None, inv, off: 0.0 },
            n: next_n,
            one_plane,
            wbits,
        });
        let npu = combine_next(&CombineNext { norm_gamma: &gamma, eps, next, return_normed })
            .unwrap_or_else(|e| panic!("{label}: build failed: {e}"));
        let prog = decode_program(&npu);
        let out = run_program_prefix(&prog, &npu.weight, &fused_in, HIDDEN + next_n);

        if label == "mla_848_w6_2p" {
            let meta = LayerMeta {
                input_name: "combine_fused_in".into(),
                output_name: "h2_and_next".into(),
                input_shape: vec![1, COMBINE_FUSED_INPUT],
                output_shape: vec![1, HIDDEN + next_n],
                op_type: "MoeCombineNext".into(),
                node_name: "moe_combine_next".into(),
                node_inputs: vec!["combine_fused_in".into()],
                attrs: BTreeMap::new(),
                calib_num: 0,
                calib_method: "none".into(),
            };
            let dxnn = assemble(&M1a, &meta, &npu, &Profile::own());
            let sim_graph = Graph::from_dxnn(&dxnn).expect("decode combine_next DXNN");
            let dxnn_out = sim_graph.run(&fused_in).expect("run combine_next DXNN");
            assert_eq!(out, dxnn_out, "{label}: DXNN output differs from Program::run");
        }

        let got_first = &out[..HIDDEN];
        if !return_normed {
            // h2 must match add24(t15(h1), standalone_combine) bit-for-bit!
            for c in 0..HIDDEN {
                assert_eq!(
                    got_first[c].to_bits(),
                    h2_fp24_exact[c].to_bits(),
                    "{label}: h2[{c}] differs from add24(h1, standalone combine)"
                );
            }
            assert!(rel_l2(got_first, &h2_ref) < 1e-3, "{label}: h2 vs FP32 ref");
        } else {
            assert!(rel_l2(got_first, &x_norm_ref) < 2e-3, "{label}: x_norm vs FP32 ref");
        }

        if next_n > 0 {
            let got_next = &out[HIDDEN..HIDDEN + next_n];
            let want_next = linear_fp32_ref(&w_next, None, next_n, HIDDEN, &x_norm_ref);
            let err = rel_l2(got_next, &want_next);
            assert!(err < 6e-2, "{label}: next_proj rel_l2={err:e} exceeds tolerance");
        }
    }
}

#[test]
fn compact_slots_and_ordered_combine_are_byte_exact() {
    use dxcc_target::m1a_route::{compact_combine, compact_router};
    let mut rng = Rng(0xa01a_c47a);
    let old = combine().unwrap();
    let new = compact_combine().unwrap();
    let check = |g: &NpuGraph| {
        let warnings = dxcc_target::m1a_check::unverified(&dxcc_command::decode(&g.rmap).unwrap());
        assert!(warnings.is_empty(), "{warnings:?}");
    };
    check(&new);
    for scale in [2.5, 0.0, 2.5] {
        let gate: Vec<_> = (0..EXPERTS * HIDDEN).map(|_| rng.normal() * 0.03).collect();
        let bias = std::array::from_fn::<_, EXPERTS, _>(|_| rng.normal() * 0.05);
        let dense = router(&gate, &bias, scale).unwrap();
        let compact = compact_router(&gate, &bias, scale).unwrap();
        check(&compact);
        let dispatch = dxcc_target::m1a_route::dispatch_router(&gate, &bias, scale).unwrap();
        check(&dispatch);
        assert_eq!(dispatch.output.size, 64);
        assert_eq!(dispatch.rmap, compact.rmap);
        for _ in 0..5 {
            let x: Vec<_> = (0..HIDDEN).map(|_| rng.normal()).collect();
            let weights = run_program_prefix(&decode_program(&dense), &dense.weight, &x, EXPERTS);
            let slots = run_program_prefix(&decode_program(&compact), &compact.weight, &x, 32);
            let resident = run_program_prefix(&decode_program(&dispatch), &dispatch.weight, &x, 32);
            assert_eq!(slots, resident);
            let mut expected = [0.0; 32];
            for (slot, (id, &w)) in weights.iter().enumerate().filter(|&(_, w)| *w != 0.0).enumerate() {
                expected[slot] = id as f32;
                expected[16 + slot] = w;
            }
            assert_eq!(slots.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), expected.map(f32::to_bits));
            let experts = std::array::from_fn(|_| std::array::from_fn(|_| rng.normal()));
            let shared = std::array::from_fn(|_| rng.normal());
            let input = pack_combine_input(expected[16..24].try_into().unwrap(), &experts, &shared);
            let resident = [&shared[..], &slots, &input[COMBINE_WEIGHT_PAD..COMBINE_WEIGHT_PAD + TOP_K * HIDDEN]].concat();
            let run = |g: &NpuGraph, x: &[f32]| {
                run_program_prefix(&decode_program(g), &g.weight, x, HIDDEN).into_iter().map(f32::to_bits).collect::<Vec<_>>()
            };
            assert_eq!(run(&old, &input), run(&new, &resident));
        }
    }
}
