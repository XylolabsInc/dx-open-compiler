// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Linear layers over two pixels against our reference compiles of [1, K, 1, 2] inputs
//! (tests/fixtures/graph/two_pixel_tiles.json: every nonzero word of every tile and store command,
//! checksums aside, from tools/oracle/fusion_refs.py cases `pc_*_h1w2` and `plane_*_h1w2`).

use dxcc_target::LinearSpec;
use dxcc_target::m1a::{Placement, plan_placed, tile_commands};
use serde_json::Value;
use std::path::PathBuf;

#[test]
fn two_pixel_tile_commands_match_reference_compiles() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/graph/two_pixel_tiles.json");
    let cases: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let u = |c: &Value, k: &str| c[k].as_u64().unwrap();
    for case in cases.as_array().unwrap() {
        let name = case["reference"].as_str().unwrap();
        let place = Placement {
            layer: Some(u(case, "layer") as u32),
            dram_in: Some(u(case, "dram_in") as u32),
            dram_out: Some(u(case, "dram_out") as u32),
            weights: None,
        };
        let spec = LinearSpec { k: u(case, "k") as usize, n: u(case, "n") as usize, flat_input: false };
        let p = plan_placed(spec, u(case, "pixels") as usize, place).unwrap();
        let ours = tile_commands(&p, u(case, "first") as usize);
        let want = case["commands"].as_array().unwrap();
        assert_eq!(ours.len(), want.len(), "{name}: command count");
        for (i, (c, w)) in ours.iter().zip(want).enumerate() {
            let mut expect = [0u32; 240];
            for pair in w.as_array().unwrap() {
                expect[pair[0].as_u64().unwrap() as usize] = pair[1].as_u64().unwrap() as u32;
            }
            for (j, &e) in expect.iter().enumerate() {
                if j != 237 {
                    assert_eq!(c.get(j), e, "{name}: command {i}, word {j}");
                }
            }
        }
    }
}
