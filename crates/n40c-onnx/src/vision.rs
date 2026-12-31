// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use super::*;

fn node(op: &str, input: &[&str], output: &str, attribute: Vec<AttributeProto>) -> NodeProto {
    NodeProto {
        name: output.into(),
        op_type: op.into(),
        input: input.iter().map(|s| s.to_string()).collect(),
        output: vec![output.into()],
        attribute,
        ..Default::default()
    }
}

fn constant(name: &str, v: f32) -> NodeProto {
    node(
        "Constant",
        &[],
        name,
        vec![AttributeProto {
            name: "value".into(),
            r#type: 4,
            t: Some(make_f32_tensor("", &[], &[v])),
            ..Default::default()
        }],
    )
}

/// Batch-one classifiers with a skip edge kept live across two convolutions.
pub(super) fn classifier(kind: &str) -> Vec<u8> {
    let residual = kind == "residual";
    let mut graph = GraphProto {
        name: kind.into(),
        input: vec![make_vi("input", &[1, 2, 4, 4])],
        output: vec![make_vi("logits", &[1, 3])],
        initializer: vec![
            make_f32_tensor(
                "kernel",
                &[2, if residual { 2 } else { 1 }, 3, 3],
                &(0..if residual { 36 } else { 18 })
                    .map(|i| ((i * 3 + 1) % 7) as f32 * 0.25 - 0.75)
                    .collect::<Vec<_>>(),
            ),
            make_f32_tensor("project", &[2, 2, 1, 1], &[1., -0.5, 0.25, 1.]),
            make_f32_tensor("fc", &[3, 2], &[1., -1., 0.5, 0.25, -0.5, 1.]),
            make_f32_tensor("bias", &[3], &[0.125, -0.25, 0.]),
        ],
        ..Default::default()
    };
    let nodes = &mut graph.node;
    let skip = if residual {
        nodes.push(node(
            "MaxPool",
            &["input"],
            "pool",
            vec![
                attr_ints("kernel_shape", &[3, 3]),
                attr_ints("pads", &[1, 1, 1, 1]),
                attr_ints("strides", &[2, 2]),
            ],
        ));
        "pool"
    } else {
        "input"
    };
    nodes.push(node(
        "Conv",
        &[skip, "kernel"],
        "hidden",
        vec![
            attr_ints("pads", &[1, 1, 1, 1]),
            attr_int("group", if residual { 1 } else { 2 }),
        ],
    ));
    match kind {
        "inverted" => nodes.extend([
            constant("lo", 0.),
            constant("hi", 6.),
            node("Clip", &["hidden", "lo", "hi"], "act", vec![]),
        ]),
        "se" => nodes.extend([
            node("Sigmoid", &["hidden"], "sigma", vec![]),
            node("Mul", &["hidden", "sigma"], "silu", vec![]),
            node("GlobalAveragePool", &["silu"], "squeeze", vec![]),
            node("Sigmoid", &["squeeze"], "gate", vec![]),
            node("Mul", &["gate", "silu"], "act", vec![]),
        ]),
        _ => nodes.push(node("Relu", &["hidden"], "act", vec![])),
    }
    nodes.extend([
        node("Conv", &["act", "project"], "branch", vec![]),
        node("Add", &["branch", skip], "sum", vec![]),
    ]);
    if residual {
        nodes.push(node("Relu", &["sum"], "relu", vec![]));
        nodes.push(node(
            "ReduceMean",
            &["relu"],
            "flat",
            vec![attr_ints("axes", &[-2, -1]), attr_int("keepdims", 0)],
        ));
    } else {
        nodes.push(node("GlobalAveragePool", &["sum"], "avg", vec![]));
        nodes.push(node("Flatten", &["avg"], "flat", vec![]));
    }
    nodes.push(node(
        "Gemm",
        &["flat", "fc", "bias"],
        "logits",
        vec![attr_int("transB", 1)],
    ));
    wrap_model(graph)
}

/// Split and rejoin two channels, upsample, then produce a tiny three-scale
/// detection pyramid with the same head-selection pattern as the public export.
pub(super) fn pyramid() -> Vec<u8> {
    let mut g = GraphProto {
        name: "pyramid".into(),
        input: vec![make_vi("input", &[1, 2, 32, 32])],
        output: vec![
            make_vi("boxes", &[1, 64, 21]),
            make_vi("classes", &[1, 80, 21]),
        ],
        initializer: vec![
            make_i64_tensor("halves", &[2], &[1, 1]),
            make_i64_tensor("split", &[2], &[64, 80]),
            make_f32_tensor("scale", &[4], &[1., 1., 2., 2.]),
            make_i64_tensor("shape", &[3], &[1, 144, -1]),
            make_f32_tensor("reg", &[64, 2, 1, 1], &[0.5, -0.25].repeat(64)),
            make_f32_tensor("cls", &[80, 2, 1, 1], &[-0.5, 1.].repeat(80)),
        ],
        ..Default::default()
    };
    let mut split = node(
        "Split",
        &["input", "halves"],
        "a",
        vec![attr_int("axis", 1)],
    );
    split.output.push("b".into());
    let string = |key: &str, v: &str| AttributeProto {
        name: key.into(),
        r#type: 3,
        s: v.as_bytes().to_vec(),
        ..Default::default()
    };
    g.node.extend([
        split,
        node("Concat", &["b", "a"], "swap", vec![attr_int("axis", 1)]),
        node(
            "Resize",
            &["swap", "", "scale"],
            "up",
            vec![
                string("mode", "nearest"),
                string("coordinate_transformation_mode", "asymmetric"),
                string("nearest_mode", "floor"),
            ],
        ),
    ]);
    for k in [16, 32, 64] {
        let feature = format!("feature{k}");
        let reg = format!("reg{k}");
        let cls = format!("cls{k}");
        let pair = format!("pair{k}");
        g.node.extend([
            node(
                "MaxPool",
                &["up"],
                &feature,
                vec![
                    attr_ints("kernel_shape", &[k, k]),
                    attr_ints("strides", &[k, k]),
                ],
            ),
            node("Conv", &[&feature, "reg"], &reg, vec![]),
            node("Conv", &[&feature, "cls"], &cls, vec![]),
            node("Concat", &[&reg, &cls], &pair, vec![attr_int("axis", 1)]),
            node("Reshape", &[&pair, "shape"], &format!("flat{k}"), vec![]),
        ]);
    }
    g.node.push(node(
        "Concat",
        &["flat16", "flat32", "flat64"],
        "all",
        vec![attr_int("axis", 2)],
    ));
    let mut heads = node(
        "Split",
        &["all", "split"],
        "boxes",
        vec![attr_int("axis", 1)],
    );
    heads.output.push("classes".into());
    g.node.push(heads);
    wrap_model(g)
}
