// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Graph optimization and operator fusion passes for PCIe NPU card.

use std::collections::{HashMap, HashSet};

use crate::from_onnx::{Result, infer_shapes};
use crate::ir::*;

#[derive(Debug, Clone, Default)]
pub struct OptSummary {
    pub conv_bn_fused: usize,
    pub rmsnorm_fused: usize,
    pub swiglu_fused: usize,
    pub gqa_fused: usize,
    pub activations_fused: usize,
    pub identities_removed: usize,
}

fn use_counts(graph: &Graph) -> HashMap<ValueId, usize> {
    let mut counts = HashMap::new();
    for n in &graph.nodes {
        for &inp in &n.inputs {
            *counts.entry(inp).or_insert(0) += 1;
        }
    }
    for &o in &graph.outputs {
        *counts.entry(o).or_insert(0) += 1;
    }
    counts
}

fn producer_map(graph: &Graph) -> HashMap<ValueId, usize> {
    let mut map = HashMap::new();
    for (idx, n) in graph.nodes.iter().enumerate() {
        map.insert(n.output, idx);
    }
    map
}

fn replace_value(graph: &mut Graph, from: ValueId, to: ValueId) {
    for n in &mut graph.nodes {
        for inp in &mut n.inputs {
            if *inp == from {
                *inp = to;
            }
        }
    }
    for o in &mut graph.outputs {
        if *o == from {
            *o = to;
        }
    }
}

/// Fold `BatchNorm` directly into preceding `Conv2d` weights and bias.
pub fn fuse_conv_bn(graph: &mut Graph) -> usize {
    let uses = use_counts(graph);
    let prod = producer_map(graph);
    let mut fused = 0usize;
    let mut to_replace = Vec::new();

    for idx in 0..graph.nodes.len() {
        let Op::BatchNorm {
            scale,
            bias,
            mean,
            var,
            eps,
        } = &graph.nodes[idx].op
        else {
            continue;
        };
        let bn_in = graph.nodes[idx].inputs[0];
        let bn_out = graph.nodes[idx].output;
        if uses.get(&bn_in).copied().unwrap_or(0) != 1 {
            continue;
        }
        let Some(&conv_idx) = prod.get(&bn_in) else {
            continue;
        };
        if !matches!(
            graph.nodes[conv_idx].op,
            Op::Conv2d {
                act: FusedAct::None,
                ..
            }
        ) {
            continue;
        }
        let scale = scale.clone();
        let bn_bias = bias.clone();
        let mean = mean.clone();
        let var = var.clone();
        let eps = *eps;

        if let Op::Conv2d { weight, bias, .. } = &mut graph.nodes[conv_idx].op {
            let oc = weight.dims[0];
            let per_ch = weight.data.len() / oc.max(1);
            let mut b = bias.clone().unwrap_or_else(|| vec![0.0; oc]);
            for c in 0..oc {
                let factor = scale[c] / (var[c] + eps).sqrt();
                for k in 0..per_ch {
                    weight.data[c * per_ch + k] *= factor;
                }
                b[c] = (b[c] - mean[c]) * factor + bn_bias[c];
            }
            *bias = Some(b);
            to_replace.push((bn_out, bn_in));
            fused += 1;
        }
    }
    for (from, to) in to_replace {
        replace_value(graph, from, to);
    }
    fused
}

/// Recognize decomposed ONNX RMSNorm (`Pow(x, 2) -> ReduceMean -> Add(eps) -> Sqrt -> Div(x, .) -> Mul(., gamma)`).
pub fn fuse_rmsnorm(graph: &mut Graph) -> usize {
    let prod = producer_map(graph);
    let mut fused = 0usize;

    for idx in 0..graph.nodes.len() {
        if !matches!(graph.nodes[idx].op, Op::Mul) {
            continue;
        }
        let mul_in0 = graph.nodes[idx].inputs[0];
        let mul_in1 = graph.nodes[idx].inputs[1];
        let Some(&div_idx) = prod.get(&mul_in0) else {
            continue;
        };
        let Some(&gam_idx) = prod.get(&mul_in1) else {
            continue;
        };
        if !matches!(graph.nodes[div_idx].op, Op::Div) {
            continue;
        }
        let Op::Constant(gamma_wt) = &graph.nodes[gam_idx].op else {
            continue;
        };
        let x_val = graph.nodes[div_idx].inputs[0];
        let std_val = graph.nodes[div_idx].inputs[1];
        let Some(&sqrt_idx) = prod.get(&std_val) else {
            continue;
        };
        if !matches!(graph.nodes[sqrt_idx].op, Op::Sqrt) {
            continue;
        }
        let var_val = graph.nodes[sqrt_idx].inputs[0];
        let Some(&add_idx) = prod.get(&var_val) else {
            continue;
        };
        if !matches!(graph.nodes[add_idx].op, Op::Add) {
            continue;
        }
        let mean_val = graph.nodes[add_idx].inputs[0];
        let eps_val = graph.nodes[add_idx].inputs[1];
        let eps = prod
            .get(&eps_val)
            .and_then(|&i| match &graph.nodes[i].op {
                Op::Constant(w) => w.data.first().copied(),
                _ => None,
            })
            .unwrap_or(1e-6);
        let Some(&rm_idx) = prod.get(&mean_val) else {
            continue;
        };
        if !matches!(graph.nodes[rm_idx].op, Op::ReduceMean { .. }) {
            continue;
        }
        let sq_val = graph.nodes[rm_idx].inputs[0];
        let Some(&pow_idx) = prod.get(&sq_val) else {
            continue;
        };
        let is_x_sq = match &graph.nodes[pow_idx].op {
            Op::Pow => graph.nodes[pow_idx].inputs[0] == x_val,
            Op::Mul => {
                graph.nodes[pow_idx].inputs[0] == x_val && graph.nodes[pow_idx].inputs[1] == x_val
            }
            _ => false,
        };
        if !is_x_sq {
            continue;
        }

        let gamma = gamma_wt.data.clone();
        graph.nodes[idx].op = Op::RmsNorm { gamma, eps };
        graph.nodes[idx].inputs = vec![x_val];
        fused += 1;
    }
    fused
}

/// Recognize `Mul(x, Sigmoid(x))` -> `Silu`, and `Linear_down(Mul(Silu(Linear_gate(x)), Linear_up(x)))` -> `SwiGlu`.
pub fn fuse_silu_and_swiglu(graph: &mut Graph) -> usize {
    let prod = producer_map(graph);
    // Step 1: Silu fusion
    for idx in 0..graph.nodes.len() {
        if !matches!(graph.nodes[idx].op, Op::Mul) {
            continue;
        }
        let a = graph.nodes[idx].inputs[0];
        let b = graph.nodes[idx].inputs[1];
        let sig_match = |cand_x: ValueId, cand_sig: ValueId| -> bool {
            prod.get(&cand_sig).is_some_and(|&si| {
                matches!(graph.nodes[si].op, Op::Sigmoid) && graph.nodes[si].inputs[0] == cand_x
            })
        };
        if sig_match(a, b) {
            graph.nodes[idx].op = Op::Silu;
            graph.nodes[idx].inputs = vec![a];
        } else if sig_match(b, a) {
            graph.nodes[idx].op = Op::Silu;
            graph.nodes[idx].inputs = vec![b];
        }
    }

    // Step 2: SwiGLU fusion
    let prod = producer_map(graph);
    let mut fused = 0usize;
    for idx in 0..graph.nodes.len() {
        let Op::Linear {
            weight: w_down,
            bias: None,
            act: FusedAct::None,
        } = &graph.nodes[idx].op
        else {
            continue;
        };
        let mul_val = graph.nodes[idx].inputs[0];
        let Some(&mul_idx) = prod.get(&mul_val) else {
            continue;
        };
        if !matches!(graph.nodes[mul_idx].op, Op::Mul) {
            continue;
        }
        let m0 = graph.nodes[mul_idx].inputs[0];
        let m1 = graph.nodes[mul_idx].inputs[1];
        let Some(&silu_idx) = prod.get(&m0) else {
            continue;
        };
        let Some(&up_idx) = prod.get(&m1) else {
            continue;
        };
        if !matches!(graph.nodes[silu_idx].op, Op::Silu) {
            continue;
        }
        let gate_val = graph.nodes[silu_idx].inputs[0];
        let Some(&gate_idx) = prod.get(&gate_val) else {
            continue;
        };
        let (
            Op::Linear {
                weight: w_gate,
                bias: None,
                act: FusedAct::None,
            },
            Op::Linear {
                weight: w_up,
                bias: None,
                act: FusedAct::None,
            },
        ) = (&graph.nodes[gate_idx].op, &graph.nodes[up_idx].op)
        else {
            continue;
        };
        if graph.nodes[gate_idx].inputs[0] != graph.nodes[up_idx].inputs[0] {
            continue;
        }
        let x_val = graph.nodes[gate_idx].inputs[0];
        let w_gate = w_gate.clone();
        let w_up = w_up.clone();
        let w_down = w_down.clone();
        graph.nodes[idx].op = Op::SwiGlu {
            w_gate,
            w_up,
            w_down,
        };
        graph.nodes[idx].inputs = vec![x_val];
        fused += 1;
    }
    fused
}

/// Recognize `MatMul(Softmax(MatMul(Q, Transpose(K))), V)` -> `GqaAttention`.
pub fn fuse_gqa(graph: &mut Graph) -> usize {
    let prod = producer_map(graph);
    let mut fused = 0usize;
    for idx in 0..graph.nodes.len() {
        if !matches!(graph.nodes[idx].op, Op::MatMul) {
            continue;
        }
        let probs_v = graph.nodes[idx].inputs[0];
        let v_val = graph.nodes[idx].inputs[1];
        let Some(&sm_idx) = prod.get(&probs_v) else {
            continue;
        };
        if !matches!(graph.nodes[sm_idx].op, Op::Softmax { .. }) {
            continue;
        }
        let scores_v = graph.nodes[sm_idx].inputs[0];
        let Some(&qk_idx) = prod.get(&scores_v) else {
            continue;
        };
        if !matches!(graph.nodes[qk_idx].op, Op::MatMul) {
            continue;
        }
        let q_val = graph.nodes[qk_idx].inputs[0];
        let kt_val = graph.nodes[qk_idx].inputs[1];
        let Some(&tr_idx) = prod.get(&kt_val) else {
            continue;
        };
        if !matches!(graph.nodes[tr_idx].op, Op::Transpose { .. }) {
            continue;
        }
        let k_val = graph.nodes[tr_idx].inputs[0];
        let q_sh = &graph.value(q_val).ty.shape;
        let head_dim = *q_sh.last().unwrap_or(&64);
        let num_q_heads = if q_sh.len() == 4 { q_sh[1] } else { 1 };
        let k_sh = &graph.value(k_val).ty.shape;
        let num_kv_heads = if k_sh.len() == 4 { k_sh[1] } else { 1 };
        graph.nodes[idx].op = Op::GqaAttention {
            num_q_heads,
            num_kv_heads,
            head_dim,
            scale: 1.0, // Keep unscaled if source graph did not insert explicit scale
        };
        graph.nodes[idx].inputs = vec![q_val, k_val, v_val];
        fused += 1;
    }
    fused
}

/// Fuse standalone `Relu` / `Clip` / `Gelu` / `Silu` into preceding `Conv2d` or `Linear`.
pub fn fuse_activations(graph: &mut Graph) -> usize {
    let uses = use_counts(graph);
    let prod = producer_map(graph);
    let mut fused = 0usize;
    let mut replacements = Vec::new();

    for idx in 0..graph.nodes.len() {
        let act = match graph.nodes[idx].op {
            Op::Relu => FusedAct::Relu,
            Op::Clip { min, max } => FusedAct::Clip { min, max },
            Op::Gelu => FusedAct::Gelu,
            Op::Silu => FusedAct::Silu,
            _ => continue,
        };
        let act_in = graph.nodes[idx].inputs[0];
        let act_out = graph.nodes[idx].output;
        if uses.get(&act_in).copied().unwrap_or(0) != 1 {
            continue;
        }
        let Some(&prev_idx) = prod.get(&act_in) else {
            continue;
        };
        let did_fuse = match &mut graph.nodes[prev_idx].op {
            Op::Conv2d { act: a, .. } | Op::Linear { act: a, .. } if *a == FusedAct::None => {
                *a = act;
                true
            }
            _ => false,
        };
        if did_fuse {
            replacements.push((act_out, act_in));
            fused += 1;
        }
    }
    for (from, to) in replacements {
        replace_value(graph, from, to);
    }
    fused
}

/// Eliminate no-op nodes (`Identity`, `AvgPool2d 1x1 stride 1`) and unreachable dead nodes.
pub fn eliminate_identities_and_dce(graph: &mut Graph) -> usize {
    let mut removed = 0usize;
    let mut repl = Vec::new();
    for n in &graph.nodes {
        let is_noop = matches!(
            n.op,
            Op::Identity
                | Op::AvgPool2d {
                    kernel: [1, 1],
                    strides: [1, 1],
                    pads: [0, 0, 0, 0],
                }
        );
        if is_noop && !n.inputs.is_empty() {
            repl.push((n.output, n.inputs[0]));
        }
    }
    for (from, to) in repl {
        replace_value(graph, from, to);
        removed += 1;
    }

    // Mark live values backwards from graph.outputs
    let prod = producer_map(graph);
    let mut live_vals: HashSet<ValueId> = graph.outputs.iter().copied().collect();
    let mut stack: Vec<ValueId> = graph.outputs.clone();
    while let Some(v) = stack.pop() {
        if let Some(&ni) = prod.get(&v) {
            for &inp in &graph.nodes[ni].inputs {
                if live_vals.insert(inp) {
                    stack.push(inp);
                }
            }
        }
    }
    let before = graph.nodes.len();
    graph.nodes.retain(|n| live_vals.contains(&n.output));
    removed += before.saturating_sub(graph.nodes.len());
    removed
}

/// Run the full `n40c-ir` optimization pipeline and re-verify static shapes.
pub fn optimize(graph: &mut Graph) -> Result<OptSummary> {
    let conv_bn_fused = fuse_conv_bn(graph);
    let rmsnorm_fused = fuse_rmsnorm(graph);
    let swiglu_fused = fuse_silu_and_swiglu(graph);
    let gqa_fused = fuse_gqa(graph);
    let mut identities_removed = eliminate_identities_and_dce(graph);
    let activations_fused = fuse_activations(graph);
    identities_removed += eliminate_identities_and_dce(graph);
    infer_shapes(graph)?;
    Ok(OptSummary {
        conv_bn_fused,
        rmsnorm_fused,
        swiglu_fused,
        gqa_fused,
        activations_fused,
        identities_removed,
    })
}
