// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! `dxcc compile --plus --bits B --importance --quant-meta`: codes on the B-bit grid, stored packed,
//! the width and the importance matrix recorded in xylo_ext, and outputs that follow the layer.

use dxcc::{Lcg, cosine, decode_linear, npy};
use dxcc_container::Dxnn;
use dxcc_pack::{WeightBits, read_xylo_ext};
use dxcc_quant::Matrix;
use dxcc_quant::plus::{GroupOptions, INV_UNIT, Method, OFF_UNIT, quantize_group, quantize_group_with};
use dxcc_target::m1a_pack::tiles;
use std::process::Command;

fn tokens(rng: &mut Lcg, t: usize, k: usize) -> Vec<f32> {
    (0..t)
        .flat_map(|_| {
            let level = (0.2 + 3.0 * rng.uniform()) as f32;
            (0..k).map(|c| level * rng.normal() as f32 * if c % 37 == 5 { 12.0 } else { 1.0 }).collect::<Vec<_>>()
        })
        .collect()
}

fn setup(tag: &str) -> (std::path::PathBuf, usize, usize, Vec<f32>, Vec<f32>) {
    let dir = std::env::temp_dir().join(format!("dxcc-mixed-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (k, n) = (192, 128);
    let mut rng = Lcg::new(11);
    let w: Vec<f32> = (0..n * k).map(|_| rng.normal() as f32 / (k as f32).sqrt()).collect();
    std::fs::write(dir.join("lin.onnx"), dxcc_onnx::linear_model(k, n, &w, None, true, 18)).unwrap();
    let x = tokens(&mut rng, 256, k);
    npy::write_f32(dir.join("x.npy"), &[256, k], &x).unwrap();
    (dir, k, n, w, x)
}

fn dxcc(dir: &std::path::Path, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_dxcc")).current_dir(dir).args(args).output().unwrap()
}

#[test]
fn packed_width_and_metadata_round_trip() {
    let (dir, k, n, w, x) = setup("cli");
    // an importance vector like an imatrix: mean square input per channel
    let imp: Vec<f32> = (0..k).map(|c| (0..256).map(|t| x[t * k + c] * x[t * k + c]).sum::<f32>() / 256.0).collect();
    npy::write_f32(dir.join("imp.npy"), &[k], &imp).unwrap();
    let sha = "ab".repeat(32);
    let meta = serde_json::json!({"imatrix": {"sha256": sha, "format": "gguf", "datasets": ["calibration.txt"],
        "chunk_count": 64, "chunk_size": 512, "entries": ["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"]},
        "calibration": "test tokens"});
    std::fs::write(dir.join("meta.json"), meta.to_string()).unwrap();
    for bits in ["6", "4"] {
        let (o, s, t) = (format!("w{bits}.dxnn"), format!("w{bits}.json"), format!("w{bits}.t"));
        let out = dxcc(
            &dir,
            &[
                "compile",
                "lin.onnx",
                "--calib",
                "x.npy",
                "-o",
                &o,
                "--plus",
                "plus",
                "--scales",
                &s,
                "--tensors",
                &t,
                "--bits",
                bits,
                "--importance",
                "imp.npy",
                "--quant-meta",
                "meta.json",
            ],
        );
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        assert!(dxcc(&dir, &["validate", &o]).status.success());
        let b: u8 = bits.parse().unwrap();
        let d = Dxnn::read(dir.join(&o)).unwrap();
        // every weight fetch carries the width
        let rmap = d.section(&["compiled_data", "M1A_4K", "npu_0", "rmap"]).unwrap();
        let ts = tiles(&dxcc_command::decode(rmap).unwrap());
        assert!(!ts.is_empty() && ts.iter().all(|t| t.bits == Some(b) && t.ok), "{bits}: {ts:?}");
        // metadata
        let ext = read_xylo_ext(&d).unwrap().expect("xylo_ext");
        let q = ext.quant.expect("quant");
        assert_eq!(q.default_bits, WeightBits::from_bits(b));
        assert_eq!(q.blocks.len(), 1);
        assert_eq!(q.blocks[0].name, format!("w{bits}"));
        assert_eq!(q.method.as_deref(), Some("plus"));
        assert_eq!(q.imatrix.as_ref().unwrap().sha256, sha);
        assert_eq!(q.imatrix.as_ref().unwrap().entries.len(), 2);
        assert_eq!(q.calibration.as_deref(), Some("test tokens"));
        // the packed graph decodes to the INT8 codes of --tensors, all on the grid
        let codes: Vec<i8> = std::fs::read(dir.join(format!("{t}.q.i8"))).unwrap().into_iter().map(|v| v as i8).collect();
        let lim = 1i32 << (b - 1);
        assert!(codes.iter().all(|&v| (-lim..lim).contains(&(v as i32))));
        let mut back = Dxnn::read(dir.join(&o)).unwrap();
        assert!(dxcc::unpack_file(&mut back).unwrap() > 0);
        let target = dxcc_target::by_name("M1A").unwrap();
        let dec = decode_linear(target.as_ref(), &back).unwrap();
        assert_eq!(dec.q, codes);
        // outputs follow the FP32 layer
        let host: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join(&s)).unwrap()).unwrap();
        let in_scale: Vec<f32> = host["in_scale"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        let mut worst = 1f64;
        for tkn in 0..32 {
            let xr = &x[tkn * k..(tkn + 1) * k];
            let xs: Vec<f32> = xr.iter().zip(&in_scale).map(|(v, s)| v * s).collect();
            let g = xs.iter().fold(0f32, |a, v| a.max(v.abs()));
            let xn: Vec<f32> = xs.iter().map(|v| v / g).collect();
            let y: Vec<f32> = dec.simulate(&xn).iter().map(|v| v * g).collect();
            let r: Vec<f32> = (0..n).map(|j| (0..k).map(|c| w[j * k + c] * xr[c]).sum::<f32>()).collect();
            worst = worst.min(cosine(&y, &r));
        }
        assert!(worst > if b == 6 { 0.995 } else { 0.95 }, "{bits}: worst cosine {worst}");
    }
    // no options: no xylo_ext, INT8
    assert!(
        dxcc(&dir, &["compile", "lin.onnx", "--calib", "x.npy", "-o", "w8.dxnn", "--plus", "plus", "--scales", "w8.json"]).status.success()
    );
    assert!(read_xylo_ext(&Dxnn::read(dir.join("w8.dxnn")).unwrap()).unwrap().is_none());
    // the options need --plus, and the importance must match the input width
    assert!(!dxcc(&dir, &["compile", "lin.onnx", "--calib", "x.npy", "-o", "e.dxnn", "--bits", "6"]).status.success());
    npy::write_f32(dir.join("short.npy"), &[k - 1], &imp[..k - 1]).unwrap();
    assert!(
        !dxcc(
            &dir,
            &[
                "compile",
                "lin.onnx",
                "--calib",
                "x.npy",
                "-o",
                "e.dxnn",
                "--plus",
                "rtn",
                "--scales",
                "e.json",
                "--importance",
                "short.npy"
            ]
        )
        .status
        .success()
    );
}

#[test]
fn quantizer_options_default_to_the_int8_path() {
    let (_, k, n, w, x) = setup("lib");
    let (xm, wm) = (Matrix::new(256, k, x.clone()), Matrix::new(n, k, w));
    for m in [Method::Rtn, Method::Search, Method::Gptq, Method::Plus] {
        let a = quantize_group(&xm, &wm, m, INV_UNIT, OFF_UNIT).unwrap();
        let b = quantize_group_with(&xm, &wm, m, INV_UNIT, OFF_UNIT, &GroupOptions::default()).unwrap();
        assert_eq!(a.q, b.q, "{m:?}");
        assert_eq!(a.s_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), b.s_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        assert_eq!(a.bias.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), b.bias.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        for bits in [6u8, 4, 2] {
            let r = quantize_group_with(&xm, &wm, m, INV_UNIT, OFF_UNIT, &GroupOptions { bits, importance: None }).unwrap();
            let lim = 1i32 << (bits - 1);
            assert!(r.q.iter().all(|&v| (-lim..lim).contains(&(v as i32))), "{m:?} {bits}");
            // a 6-bit grid uses its negative end
            if bits == 6 && matches!(m, Method::Gptq | Method::Plus) {
                assert!(r.q.iter().any(|&v| v as i32 <= -31));
            }
        }
    }
    // importance changes the row steps of a rounded group and leaves the shape checks in place
    let imp: Vec<f32> = (0..k).map(|c| if c % 7 == 0 { 50.0 } else { 0.1 }).collect();
    let a = quantize_group_with(&xm, &wm, Method::Rtn, INV_UNIT, OFF_UNIT, &GroupOptions { bits: 4, importance: None }).unwrap();
    let b = quantize_group_with(&xm, &wm, Method::Rtn, INV_UNIT, OFF_UNIT, &GroupOptions { bits: 4, importance: Some(imp) }).unwrap();
    assert_ne!(a.s_w, b.s_w);
    assert!(
        quantize_group_with(&xm, &wm, Method::Rtn, INV_UNIT, OFF_UNIT, &GroupOptions { bits: 4, importance: Some(vec![1.0; k - 1]) })
            .is_err()
    );
    assert!(quantize_group_with(&xm, &wm, Method::Rtn, INV_UNIT, OFF_UNIT, &GroupOptions { bits: 3, importance: None }).is_err());
    // W5 and W7 quantize on their full two's-complement grids
    for bits in [5u8, 7] {
        let q = quantize_group_with(&xm, &wm, Method::Rtn, INV_UNIT, OFF_UNIT, &GroupOptions { bits, importance: None }).unwrap();
        let half = 1i32 << (bits - 1);
        assert!(q.q.iter().all(|&v| (-half..half).contains(&i32::from(v))), "W{bits}");
        assert!(q.q.iter().any(|&v| i32::from(v) == -half || i32::from(v) == half - 1), "W{bits} uses its grid");
    }
    // a zero importance entry down-weights its channel; GPTQ must not treat the column as dead
    let mut sparse = vec![1.0f32; k];
    for c in (0..k).step_by(5) {
        sparse[c] = 0.0;
    }
    let g = quantize_group_with(&xm, &wm, Method::Gptq, INV_UNIT, OFF_UNIT, &GroupOptions { bits: 6, importance: Some(sparse) }).unwrap();
    for c in (0..k).step_by(5) {
        assert!((0..n).any(|r| g.q[r * k + c] != 0), "column {c} was zeroed");
    }
}
