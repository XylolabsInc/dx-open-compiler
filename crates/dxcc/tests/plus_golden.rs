// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! The per-group quantizer against our reference implementation's outputs (tests/fixtures/quant:
//! 1024 calibration tokens, 64 inputs, 48 outputs).

use dxcc::npy;
use dxcc_quant::Matrix;
use dxcc_quant::plus::{self, INV_UNIT, Method, OFF_UNIT};
use std::path::PathBuf;

fn fix(name: &str) -> npy::Array {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/quant");
    npy::read(dir.join(format!("{name}.npy"))).unwrap()
}

fn mat(a: npy::Array) -> Matrix {
    Matrix::new(a.shape[0], a.shape[1], a.data)
}

/// Largest difference in units of the last place (bit patterns, same sign assumed).
fn max_ulp(a: &[f32], b: &[f32], shift: u32) -> u32 {
    a.iter().zip(b).map(|(x, y)| ((x.to_bits() as i64 - y.to_bits() as i64).unsigned_abs() >> shift) as u32).max().unwrap_or(0)
}

fn frac(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() == y.to_bits()).count() as f64 / a.len() as f64
}

#[test]
fn parts_match_reference() {
    let (x, w) = (mat(fix("X")), mat(fix("W")));
    let sm = plus::smooth_vector(&x, &w, 0.5);
    let f_sm = frac(&sm, &fix("parts_smooth").data);
    let mut wp = w.clone();
    for r in 0..w.rows {
        for c in 0..w.cols {
            wp.data[r * w.cols + c] *= fix("parts_smooth").data[c];
        }
    }
    let (q, s) = plus::rtn_rows(&wp);
    let f_q = frac(&q, &fix("parts_rtn_q").data);
    let f_s = frac(&s, &fix("parts_rtn_s").data);
    let h = fix("parts_H");
    let k = w.cols;
    let hdiag: Vec<f32> = (0..k).map(|i| h.data[i * k + i]).collect();
    let ms = plus::mse_scale(&wp, &hdiag);
    let f_ms = frac(&ms, &fix("parts_mse_s").data);
    let hd: Vec<f64> = h.data.iter().map(|&v| v as f64).collect();
    let gq = plus::gptq_rows(&wp, &hd, &fix("parts_mse_s").data).unwrap();
    let f_gq = frac(&gq, &fix("parts_gptq_q").data);
    eprintln!("smooth {f_sm:.4} rtn_q {f_q:.4} rtn_s {f_s:.4} mse_s {f_ms:.4} gptq_q {f_gq:.4}");
    assert_eq!(f_q, 1.0);
    assert_eq!(f_s, 1.0);
    assert_eq!((f_sm, f_ms, f_gq), (1.0, 1.0, 1.0));
}

#[test]
fn groups_match_reference() {
    let (x, w) = (mat(fix("X")), mat(fix("W")));
    for (name, m) in [("rtn", Method::Rtn), ("search", Method::Search), ("gptq", Method::Gptq), ("plus", Method::Plus)] {
        let g = plus::quantize_group(&x, &w, m, INV_UNIT, OFF_UNIT).unwrap();
        let meta = fix(&format!("{name}_meta")).data;
        let q: Vec<f32> = g.q.iter().map(|&v| v as f32).collect();
        let (s, b) = g.prefix(w.cols, INV_UNIT, OFF_UNIT);
        let stats = (
            frac(&q, &fix(&format!("{name}_q")).data),
            frac(&g.s_w, &fix(&format!("{name}_s_w")).data),
            frac(&g.in_scale, &fix(&format!("{name}_in_scale")).data),
            frac(&s, &fix(&format!("{name}_S")).data),
            frac(&b, &fix(&format!("{name}_B")).data),
        );
        eprintln!(
            "{name}: alpha {} / {} clip {} / {} q {:.4} s_w {:.4} in_scale {:.4} S {:.4} B {:.4}",
            g.alpha, meta[1], g.clip, meta[0], stats.0, stats.1, stats.2, stats.3, stats.4
        );
        let bref = fix(&format!("{name}_B")).data;
        let bmax = bref.iter().fold(0f32, |m, v| m.max(v.abs()));
        let b_rel = b.iter().zip(&bref).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / bmax;
        let in_ulp = max_ulp(&g.in_scale, &fix(&format!("{name}_in_scale")).data, 0);
        eprintln!("{name}: max|B - B_ref| / max|B_ref| = {b_rel:.2e}, in_scale within {in_ulp} FP32 units");
        assert_eq!((g.alpha, g.clip), (meta[1], meta[0]), "{name}: alpha / clip");
        // INT8 rows, row steps and prefix scales are bit-exact on every platform (the smoothing
        // power is correctly rounded, see plus::powf); the bias correction sums FP32 products in a
        // different order than the reference's BLAS, and the reference's own powf leaves its
        // smoothing factors, so in_scale, up to one unit of FP32 off when alpha is not 0 or 0.5
        assert_eq!((stats.0, stats.1, stats.3), (1.0, 1.0, 1.0), "{name}: q / s_w / S");
        // within one FP24 unit of the largest bias
        assert!(b_rel <= 1.0 / 32768.0 && in_ulp <= 1, "{name}: B {b_rel} / in_scale {in_ulp}");
    }
}
