// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Calibration runner, FP32 reference graph evaluator, and `.npy` array I/O.

pub mod conv;
pub mod eval;
pub mod npy;

pub use eval::{
    CalibrationStats, TensorF32, apply_fused_act, calibrate, calibrate_multi, eval_graph_f32,
    generate_synthetic_calib,
};
pub use npy::{NpyArray, NpyError, read_npy_f32, write_npy_f32};

#[cfg(test)]
mod tests {
    use super::*;
    use n40c_ir::{from_onnx, optimize};
    use n40c_onnx::{generate_synthetic_onnx, load_bytes};
    use n40c_quant::ActQuantMethod;

    #[test]
    fn npy_roundtrip_exact() {
        let dir = std::env::temp_dir();
        let path = dir.join("n40c_test_npy_rt.npy");
        let shape = vec![2, 3, 4];
        let data: Vec<f32> = (0..24).map(|i| i as f32 * 0.25 - 2.0).collect();
        write_npy_f32(&path, &shape, &data).expect("write");
        let loaded = read_npy_f32(&path).expect("read");
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded.shape, shape);
        assert_eq!(loaded.data, data);
    }

    #[test]
    fn conv_bn_fusion_preserves_fp32_output_exactly() {
        let bytes = generate_synthetic_onnx("conv-bn-relu").expect("gen");
        let model = load_bytes(&bytes).expect("parse");
        let g_orig = from_onnx(&model).expect("ir");
        let mut g_opt = g_orig.clone();
        optimize(&mut g_opt).expect("opt");

        let sample = generate_synthetic_calib(&[1, 3, 16, 16], 1, 7)
            .pop()
            .expect("sample");
        let mut feed1 = std::collections::HashMap::new();
        feed1.insert(g_orig.inputs[0], sample.clone());
        let mut feed2 = std::collections::HashMap::new();
        feed2.insert(g_opt.inputs[0], sample);

        let y1 = &eval_graph_f32(&g_orig, &feed1).expect("eval1")[&g_orig.outputs[0]].data;
        let y2 = &eval_graph_f32(&g_opt, &feed2).expect("eval2")[&g_opt.outputs[0]].data;
        assert_eq!(y1.len(), y2.len());
        let max_diff = y1
            .iter()
            .zip(y2)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "max_diff={max_diff}");
    }

    #[test]
    fn transformer_fusion_preserves_fp32_output_and_calibrates() {
        let bytes = generate_synthetic_onnx("transformer").expect("gen");
        let model = load_bytes(&bytes).expect("parse");
        let g_orig = from_onnx(&model).expect("ir");
        let mut g_opt = g_orig.clone();
        optimize(&mut g_opt).expect("opt");

        let samples = generate_synthetic_calib(&[1, 4, 64], 4, 99);
        let mut f1 = std::collections::HashMap::new();
        f1.insert(g_orig.inputs[0], samples[0].clone());
        let mut f2 = std::collections::HashMap::new();
        f2.insert(g_opt.inputs[0], samples[0].clone());

        let y1 = &eval_graph_f32(&g_orig, &f1).expect("eval1")[&g_orig.outputs[0]].data;
        let y2 = &eval_graph_f32(&g_opt, &f2).expect("eval2")[&g_opt.outputs[0]].data;
        let max_diff = y1
            .iter()
            .zip(y2)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "transformer fusion max_diff={max_diff}");

        let stats =
            calibrate(&g_opt, &samples, ActQuantMethod::Percentile(99.99), true).expect("calib");
        assert!(!stats.value_scales.is_empty());
        assert!(!stats.linear_hessians.is_empty());
    }

    #[test]
    fn minmax_sees_outliers_and_rejects_invalid_samples() {
        let model = load_bytes(&generate_synthetic_onnx("residual").unwrap()).unwrap();
        let g = from_onnx(&model).unwrap();
        let mut samples = generate_synthetic_calib(&[1, 2, 4, 4], 2, 1);
        samples[1].data[11] = -127.;
        let stats = calibrate(&g, &samples, ActQuantMethod::MinMax, false).unwrap();
        assert_eq!(stats.value_scales[&g.inputs[0]], 1.);
        samples[0].data[0] = f32::NAN;
        assert!(calibrate(&g, &samples, ActQuantMethod::MinMax, false).is_err());
        samples[0].data.clear();
        assert!(calibrate(&g, &samples, ActQuantMethod::MinMax, false).is_err());
    }
}
