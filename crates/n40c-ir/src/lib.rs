// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! SSA graph IR, ONNX frontend lowering, static shape inference, and fusion passes.

pub mod from_onnx;
pub mod ir;
pub mod onnx_kernels;
mod onnx_lower;
mod resize;
mod spatial;
mod unary;
pub use spatial::Spatial;
pub use unary::Unary;
pub mod passes;

pub use from_onnx::{IrError, Result, from_onnx, infer_shapes};
pub use ir::*;
pub use passes::{OptSummary, optimize};

#[cfg(test)]
mod tests {
    use super::*;
    use n40c_onnx::{generate_synthetic_onnx, load_bytes};

    #[test]
    fn conv_bn_relu_fuses_cleanly() {
        let bytes = generate_synthetic_onnx("conv-bn-relu").expect("gen");
        let model = load_bytes(&bytes).expect("parse");
        let mut g = from_onnx(&model).expect("ir");
        let summary = optimize(&mut g).expect("opt");
        assert_eq!(summary.conv_bn_fused, 1);
        assert_eq!(summary.activations_fused, 1);
        assert!(matches!(
            g.nodes[0].op,
            Op::Conv2d {
                act: FusedAct::Relu,
                ..
            }
        ));
    }

    #[test]
    fn transformer_block_fuses_rmsnorm_gqa_swiglu() {
        let bytes = generate_synthetic_onnx("transformer").expect("gen");
        let model = load_bytes(&bytes).expect("parse");
        let mut g = from_onnx(&model).expect("ir");
        let summary = optimize(&mut g).expect("opt");
        assert_eq!(summary.rmsnorm_fused, 2);
        assert_eq!(summary.gqa_fused, 1);
        assert_eq!(summary.swiglu_fused, 1);
    }

    #[test]
    fn constant_relu6_and_bad_depthwise_group() {
        let mut m = load_bytes(&generate_synthetic_onnx("inverted").unwrap()).unwrap();
        let mut graph = from_onnx(&m).unwrap();
        optimize(&mut graph).unwrap();
        assert!(matches!(
            graph.nodes[0].op,
            Op::Conv2d {
                act: FusedAct::Clip { min: 0., max: 6. },
                groups: 2,
                ..
            }
        ));
        m.nodes[0]
            .attrs
            .insert("group".into(), n40c_onnx::AttrValue::Int(3));
        assert!(from_onnx(&m).is_err());
        m.nodes[0]
            .attrs
            .insert("group".into(), n40c_onnx::AttrValue::Int(2));
        m.initializers.remove("hi");
        assert!(from_onnx(&m).is_err());
    }

    #[test]
    fn concat_skips_zero_width_padding_initializer() {
        use n40c_onnx::{AttrValue, OnnxModel, OnnxNode, OnnxTensor, OnnxValueInfo};
        use std::collections::{BTreeMap, HashMap};

        let make_model = |extra_input: bool, pad_dims: Vec<usize>| {
            let mut inputs = vec![OnnxValueInfo {
                name: "a".into(),
                dims: vec![1, 4],
                elem_type: 1,
            }];
            let mut cat_inputs = vec!["a".to_string()];
            if extra_input {
                inputs.push(OnnxValueInfo {
                    name: "b".into(),
                    dims: vec![1, 3],
                    elem_type: 1,
                });
                cat_inputs.push("b".to_string());
            }
            cat_inputs.push("pad".to_string());
            let mut initializers = HashMap::new();
            initializers.insert(
                "pad".into(),
                OnnxTensor {
                    name: "pad".into(),
                    dims: pad_dims,
                    dtype: 10,
                    f32_data: vec![],
                    i64_data: vec![],
                },
            );
            let mut attrs = BTreeMap::new();
            attrs.insert("axis".into(), AttrValue::Int(1));
            OnnxModel {
                opset: 17,
                graph_name: "concat_zero_pad".into(),
                inputs,
                outputs: vec![OnnxValueInfo {
                    name: "out".into(),
                    dims: vec![1, if extra_input { 7 } else { 4 }],
                    elem_type: 1,
                }],
                initializers,
                nodes: vec![OnnxNode {
                    name: "cat".into(),
                    op_type: "Concat".into(),
                    inputs: cat_inputs,
                    outputs: vec!["out".into()],
                    attrs,
                }],
            }
        };

        // Single non-empty input + [1, 0] pad collapses to Identity with shape [1, 4].
        let g1 = from_onnx(&make_model(false, vec![1, 0])).expect("single + zero pad");
        assert_eq!(g1.value(g1.outputs[0]).ty.shape, vec![1, 4]);
        assert!(matches!(g1.nodes[0].op, Op::Identity));

        // Multiple non-empty inputs + [1, 0] pad stays Concat with shape [1, 7].
        let g2 = from_onnx(&make_model(true, vec![1, 0])).expect("multi + zero pad");
        assert_eq!(g2.value(g2.outputs[0]).ty.shape, vec![1, 7]);
        assert_eq!(g2.nodes[0].inputs.len(), 2);

        // Mismatched non-axis dimension [2, 0] is rejected.
        assert!(from_onnx(&make_model(false, vec![2, 0])).is_err());
    }
}
