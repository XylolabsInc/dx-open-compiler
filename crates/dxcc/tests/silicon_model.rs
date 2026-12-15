// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! The host model of the device arithmetic against our own DX-M1 measurements
//! (tests/fixtures/silicon: identity and random INT8 graphs, six input frames, 2026-12-14).

use dxcc::npy;
use dxcc_quant::numerics::{InputQuant, linear_int8};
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
