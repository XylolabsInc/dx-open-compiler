// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! A graph compiled with the per-group quantizer, run through the silicon arithmetic model with
//! the host-side scales applied, must follow the FP32 layer.

use dxcc::{Lcg, cosine, decode_linear};
use dxcc_emit::{Profile, compile_graph_plus};
use dxcc_quant::plus::Method;

fn tokens(rng: &mut Lcg, t: usize, k: usize) -> Vec<Vec<f32>> {
    // a few loud channels and a per-token level, like LLM activations
    (0..t)
        .map(|_| {
            let level = (0.2 + 3.0 * rng.uniform()) as f32;
            (0..k).map(|c| level * rng.normal() as f32 * if c % 37 == 5 { 12.0 } else { 1.0 }).collect()
        })
        .collect()
}

#[test]
fn per_group_graph_with_host_scales_follows_fp32() {
    let (k, n) = (192, 80);
    let mut rng = Lcg::new(7);
    let w: Vec<f32> = (0..n * k).map(|_| rng.normal() as f32 / (k as f32).sqrt()).collect();
    let bias: Vec<f32> = (0..n).map(|_| rng.normal() as f32 * 0.1).collect();
    let model = dxcc_onnx::linear_model(k, n, &w, Some(&bias), true, 18);
    let graph = dxcc_onnx::from_model(&dxcc_onnx::decode_model(&model).unwrap()).unwrap();
    let target = dxcc_target::by_name("M1A").unwrap();
    let calib = tokens(&mut rng, 256, k);
    let eval = tokens(&mut rng, 64, k);
    let calib = dxcc_quant::Matrix::new(calib.len(), k, calib.concat());
    for method in [Method::Rtn, Method::Plus] {
        let mut pc = compile_graph_plus(target.as_ref(), &graph, &calib, method, &Profile::own(), None).unwrap();
        let hs = pc.host.clone();
        let d = dxcc_container::Dxnn::from_bytes(&pc.graphs[0].to_bytes()).unwrap();
        let dec = decode_linear(target.as_ref(), &d).unwrap();
        // the same group split into shards: each shard holds its slice of the rows
        let mut parts = compile_graph_plus(target.as_ref(), &graph, &calib, method, &Profile::own(), Some(32)).unwrap();
        assert_eq!(parts.graphs.len(), 3);
        let mut q = Vec::new();
        for g in &mut parts.graphs {
            let d = dxcc_container::Dxnn::from_bytes(&g.to_bytes()).unwrap();
            q.extend(decode_linear(target.as_ref(), &d).unwrap().q);
        }
        assert_eq!(q, dec.q);
        assert_eq!(hs.in_scale.len(), k);
        let mut worst = 1.0f64;
        for x in &eval {
            let xs: Vec<f32> = x.iter().zip(&hs.in_scale).map(|(v, s)| v * s).collect();
            let g = xs.iter().fold(0f32, |a, v| a.max(v.abs()));
            let xn: Vec<f32> = xs.iter().map(|v| v / g).collect();
            let z = dec.simulate(&xn);
            let y: Vec<f32> = z.iter().zip(hs.bias.as_ref().unwrap()).map(|(v, b)| v * g + b).collect();
            let r: Vec<f32> = (0..n).map(|j| (0..k).map(|c| w[j * k + c] * x[c]).sum::<f32>() + bias[j]).collect();
            worst = worst.min(cosine(&y, &r));
        }
        assert!(worst > 0.999, "{method:?}: worst row cosine {worst}");
    }
}
