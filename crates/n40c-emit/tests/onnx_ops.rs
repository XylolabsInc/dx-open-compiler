// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! One-operator ONNX models against outputs recorded from onnxruntime.
//!
//! Each case runs through the FP32 evaluator and through a compiled pack with every op on the
//! host. A case without outputs is a form that must be refused.

use std::collections::HashMap;

use n40c_calib::{TensorF32, eval_graph_f32};
use n40c_emit::{
    CompileOnnxPackOptions, ONNX_PACK_PLAN_ENTRY, OnnxPackPlan, compile_onnx_to_n40pack,
    eval_onnx_pack_bytes,
};
use n40c_ext::{N40PackReader, onnx_plan_feature};
use serde_json::Value;

fn unhex(v: &Value) -> Vec<u8> {
    v.as_str()
        .unwrap()
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u8::from_str_radix(std::str::from_utf8(c).unwrap(), 16).unwrap())
        .collect()
}

fn tensors(v: &Value) -> Vec<TensorF32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|t| TensorF32 {
            shape: serde_json::from_value(t["shape"].clone()).unwrap(),
            data: unhex(&t["data"])
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
        })
        .collect()
}

fn check(what: &str, got: &[TensorF32], want: &[TensorF32]) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (g, w) in got.iter().zip(want) {
        assert_eq!(g.shape, w.shape, "{what}");
        for (i, (&a, &b)) in g.data.iter().zip(&w.data).enumerate() {
            let close = a == b
                || (a.is_nan() && b.is_nan())
                || (a.is_finite() && (a - b).abs() <= 2e-5 * b.abs().max(1.0));
            assert!(close, "{what}: value {i} is {a}, onnxruntime has {b}");
        }
    }
}

fn host_only() -> CompileOnnxPackOptions {
    CompileOnnxPackOptions {
        min_npu_macs: u64::MAX,
        ..Default::default()
    }
}

fn run(fixture: &str) {
    let cases: Vec<Value> = serde_json::from_str(fixture).unwrap();
    assert!(!cases.is_empty());
    for case in &cases {
        let name = case["name"].as_str().unwrap();
        let model = n40c_onnx::load_bytes(&unhex(&case["onnx"])).unwrap();
        let graph = n40c_ir::from_onnx(&model);
        if case["outputs"].is_null() {
            assert!(graph.is_err(), "{name} must be refused");
            continue;
        }
        let graph = graph.unwrap_or_else(|e| panic!("{name}: {e}"));
        let (inputs, want) = (tensors(&case["inputs"]), tensors(&case["outputs"]));
        let feed: HashMap<_, _> = graph
            .inputs
            .iter()
            .copied()
            .zip(inputs.iter().cloned())
            .collect();
        let env = eval_graph_f32(&graph, &feed).unwrap();
        let got: Vec<_> = graph.outputs.iter().map(|v| env[v].clone()).collect();
        check(&format!("{name}, FP32"), &got, &want);

        let calib = [inputs.clone()];
        let (pack, _) = compile_onnx_to_n40pack(&model, Some(&calib), &host_only())
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let got = eval_onnx_pack_bytes(&pack, &inputs).unwrap();
        check(&format!("{name}, pack"), &got, &want);
    }
}

#[test]
fn operators_match_onnxruntime() {
    run(include_str!("data/onnx_ops.json"));
}

/// A plan has the lowest version with all of its ops, so that older runtimes run what they can.
#[test]
fn packs_need_the_oldest_runtime_that_has_their_ops() {
    let cases: Vec<Value> = serde_json::from_str(include_str!("data/onnx_ops.json")).unwrap();
    for (name, version) in [
        ("Gelu: approximate none", 2),
        ("Gelu: approximate tanh", 1),
        ("Resize: defaults down", 1),
        ("ir:Cast: INT64 index to INT32", 1),
        ("Softmax: axis 1 opset 11 rank 3", 1),
        ("DepthToSpace: DCR", 1),
        ("MaxPool: ceil_mode", 1),
        ("HardSwish: rank 4", 3),
        ("ConvTranspose: plain", 3),
        ("LSTM: forward", 3),
    ] {
        let case = cases.iter().find(|c| c["name"] == name).expect(name);
        let model = n40c_onnx::load_bytes(&unhex(&case["onnx"])).unwrap();
        let calib = [tensors(&case["inputs"])];
        let (pack, _) = compile_onnx_to_n40pack(&model, Some(&calib), &host_only()).unwrap();
        let reader = N40PackReader::parse(&pack).unwrap();
        let plan: OnnxPackPlan =
            serde_json::from_slice(&reader.read_entry(ONNX_PACK_PLAN_ENTRY).unwrap()).unwrap();
        assert_eq!(plan.version, version, "{name}");
        let required: Vec<&str> = reader
            .manifest
            .required_features
            .iter()
            .map(String::as_str)
            .collect();
        assert_eq!(
            required,
            Vec::from_iter(onnx_plan_feature(version)),
            "{name}"
        );
    }
}
