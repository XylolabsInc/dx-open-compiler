// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! The host model of the device arithmetic against our own DX-M1 measurements
//! (tests/fixtures/silicon: identity and random INT8 graphs, six input frames, 2026-12-14).

use dxcc::npy;
use dxcc_quant::numerics::{InputQuant, linear_int8, r15, t15};
use dxcc_quant::{ActivationStats, InputGridPolicy, select_input_grid};
use std::path::PathBuf;

fn fix(name: &str) -> npy::Array {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/silicon");
    npy::read(dir.join(format!("{name}.npy"))).unwrap()
}

#[test]
fn input_conversion_matches_silicon_on_every_frame() {
    let (inv, off) = (fix("inv").data[0], fix("off").data[0]);
    let iq = InputQuant::from_constants(inv, off);
    let x = fix("x");
    let m = fix("qx_measured");
    let k = x.shape[1];
    for f in 0..x.shape[0] {
        // frame 1 is made of values that land on .5 boundaries; the FP24 model covers it too
        for i in 0..k {
            assert_eq!(iq.quantize(x.data[f * k + i]) as f32, m.data[f * k + i], "frame {f}, input {i}");
        }
    }
}

fn unclamped(iq: InputQuant, x: f32) -> f32 {
    r15(r15(t15(x) * iq.inv) + iq.off).round_ties_even()
}

#[test]
fn unit_conversion_preserves_endpoints_and_resolves_small_signs_differently() {
    let sym = InputQuant::symmetric_unit();
    let zero = InputQuant::zero_exact_unit();
    let narrow = InputQuant::from_range(-0.95, 0.95).unwrap();
    let xs = [-1.0, -0.001, 0.0, 0.001, 1.0];
    assert_eq!(xs.map(|x| sym.quantize(x)), [-128, -1, -1, 0, 127]);
    assert_eq!(xs.map(|x| zero.quantize(x)), [-127, 0, 0, 0, 127]);
    for iq in [sym, zero, narrow] {
        for x in xs {
            let code = unclamped(iq, x);
            assert_eq!(iq.quantize(x), code.clamp(-128.0, 127.0) as i8);
            assert_eq!(!(-128.0..=127.0).contains(&code), iq == narrow && x.abs() == 1.0);
        }
    }
}

/// One unbiased output with a unit weight step. Include the prefix correction and
/// exercise both FP24 output roundings, including on a nonzero weight sum.
fn dot(x: &[f32], q: &[i8], policy: InputGridPolicy) -> f32 {
    let stats = ActivationStats::from_rows([x], true).unwrap();
    let grid = select_input_grid(&stats, policy, true, None).unwrap();
    let codes: Vec<_> = x.iter().map(|&v| grid.iq.quantize(v)).collect();
    let scale = t15(1.0 / grid.iq.inv);
    let bias = t15(-scale * grid.reconstruction_offset() * q.iter().map(|&w| w as f32).sum::<f32>());
    let y = linear_int8(&codes, q, 1, &[scale], &[bias])[0];
    let acc: i32 = codes.iter().zip(q).map(|(&a, &b)| a as i32 * b as i32).sum();
    assert_eq!(y, r15(r15(t15(scale) * r15(acc as f32)) + t15(bias)));
    y
}

#[test]
fn signed_outlier_row_retains_the_dot_product_sign() {
    use InputGridPolicy::*;
    let mut x = vec![1.0];
    let mut q = vec![0];
    for _ in 0..64 {
        x.extend([0.003, -0.003]);
        q.extend([1, -1]);
    }
    let reference = 128.0 * 0.003;
    let sym = dot(&x, &q, Symmetric);
    let zero = dot(&x, &q, ZeroExact);
    assert_eq!(zero, 0.0);
    assert!(sym > 0.0 && (sym - reference).abs() < (zero - reference).abs());
    assert_eq!(dot(&x, &q, Auto), sym);
}

#[test]
fn sparse_positive_row_avoids_the_zero_bias() {
    use InputGridPolicy::*;
    let q = [1; 128];
    let mut x = [0.0; 128];
    assert_eq!(dot(&x, &q, ZeroExact), 0.0);
    let sym = InputQuant::symmetric_unit();
    let expected = (-1.0 - sym.off) * 128.0 / sym.inv;
    assert!((dot(&x, &q, Symmetric) - expected).abs() < 2e-5);
    x[..4].copy_from_slice(&[1.0, 0.25, 0.07, -0.002]);
    let reference = x.iter().sum::<f32>();
    let zero = dot(&x, &q, ZeroExact);
    assert!((zero - reference).abs() < (dot(&x, &q, Symmetric) - reference).abs());
    assert_eq!(dot(&x, &q, Auto), zero);
}

#[test]
fn outlier_collapsed_row_avoids_mid_riser_noise_amplification() {
    use InputGridPolicy::*;
    let mut x = vec![1.0f32];
    let mut q = vec![1i8];
    for _ in 0..64 {
        x.extend([0.0002, -0.0002]);
        q.extend([1, -1]);
    }
    let reference: f32 = x.iter().zip(&q).map(|(&a, &b)| a * b as f32).sum();
    let sym = dot(&x, &q, Symmetric);
    let zero = dot(&x, &q, ZeroExact);
    assert!((zero - reference).abs() < (sym - reference).abs());
    assert_eq!(dot(&x, &q, Auto), zero);
}

#[test]
fn output_arithmetic_matches_silicon() {
    let qx = fix("qx_measured");
    let k = qx.shape[1];
    let frames = qx.shape[0];
    // identity weights with full-mantissa scale and bias: bit-exact
    let (ps, pb, py) = (fix("prec_S"), fix("prec_B"), fix("prec_y"));
    let n = ps.data.len();
    let mut q = vec![0i8; n * k];
    for r in 0..n {
        q[r * k + r] = 1;
    }
    for f in 0..frames {
        let x: Vec<i8> = qx.data[f * k..(f + 1) * k].iter().map(|&v| v as i8).collect();
        assert_eq!(linear_int8(&x, &q, n, &ps.data, &pb.data), py.data[f * n..(f + 1) * n].to_vec(), "frame {f}");
    }
    // random INT8 weights with accumulators up to 5e5: at most two outputs per frame differ, by one unit
    let (rq, rs, rb, ry) = (fix("rand_q"), fix("rand_S"), fix("rand_B"), fix("rand_y"));
    let q: Vec<i8> = rq.data.iter().map(|&v| v as i8).collect();
    for f in 0..frames {
        let x: Vec<i8> = qx.data[f * k..(f + 1) * k].iter().map(|&v| v as i8).collect();
        let y = linear_int8(&x, &q, n, &rs.data, &rb.data);
        let want = &ry.data[f * n..(f + 1) * n];
        let differ = y.iter().zip(want).filter(|(a, b)| a != b).count();
        assert!(differ <= 2, "frame {f}: {differ} outputs differ");
    }
}
