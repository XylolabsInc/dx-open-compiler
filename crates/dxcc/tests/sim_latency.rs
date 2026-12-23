// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! dxcc-sim's latency estimate against DX-M1 silicon. Device times (firmware `inf_time`, one core,
//! driver 3.2.2, 2026-12-21) of 2048 x 2048 decode layers from the dx-arch `w7-width` and `w2f`
//! kits: INT8 103 µs, W7 91, W6 84, W5 83, W4 82, W2 74. With `DXCC_W7_KIT` set (see
//! odd_widths.rs) the silicon-run W5/W7 probes are estimated too, at 1 and 128 pixels.

use dxcc::{Lcg, pack_file};
use dxcc_container::Dxnn;
use dxcc_emit::{LinearLayer, Profile, emit_linear};
use dxcc_sim::latency::{CALL_US, Calibration, ISSUE_US, LEGACY_COMMAND_US};
use dxcc_sim::{Graph, InputKind, Program};
use dxcc_target::m1a::compile_linear_batched;
use dxcc_target::m1a_pack::{Width, Widths};
use std::path::Path;

fn linear(k: usize, n: usize, bits: u8, rng: &mut Lcg) -> Dxnn {
    let target = dxcc_target::by_name("M1A").unwrap();
    let half = 1i32 << (bits.min(8) - 1);
    let q: Vec<i8> = (0..n * k).map(|_| ((rng.uniform() * f64::from(2 * half)) as i32 - half).clamp(-127, half - 1) as i8).collect();
    let scale: Vec<f32> = (0..n).map(|_| 0.001 + 0.01 * rng.uniform() as f32).collect();
    let bias: Vec<f32> = (0..n).map(|_| rng.normal() as f32).collect();
    let layer = LinearLayer {
        spec: dxcc_target::LinearSpec { k, n, flat_input: false },
        input_name: "x".into(),
        output_name: "y".into(),
        input_shape: vec![1, k, 1, 1],
        output_shape: vec![1, n, 1, 1],
        op_type: "Conv".into(),
        node_name: "fc".into(),
        node_inputs: vec!["x".into(), "w".into()],
        attrs: Default::default(),
        calib_num: 8,
        calib_method: "minmax".into(),
    };
    let data = dxcc_target::LinearData { q: &q, scale: &scale, bias: &bias, inv: 120.0, off: 0.0 };
    let mut d = emit_linear(target.as_ref(), &layer, &data, &Profile::own()).unwrap();
    let mut d = Dxnn::from_bytes(&d.to_bytes()).unwrap();
    if bits < 8 {
        pack_file(&mut d, &Widths::all(Width::Bits(bits)), true).unwrap();
        d = Dxnn::from_bytes(&d.to_bytes()).unwrap();
    }
    d
}

fn within(estimate: f64, silicon: f64, tolerance: f64) -> bool {
    (estimate - silicon).abs() <= tolerance * silicon
}

#[test]
fn decode_layers_estimate_within_ten_percent_of_silicon() {
    let mut rng = Lcg::new(11);
    for (bits, silicon) in [(8u8, 103.0), (7, 91.0), (6, 84.0), (5, 83.0), (4, 82.0), (2, 74.0)] {
        let g = Graph::from_dxnn(&linear(2048, 2048, bits, &mut rng)).unwrap();
        let t = g.approximate_latency();
        assert!(within(t.npu_us, silicon, 0.10), "W{bits}: {:.1} µs estimated, {silicon} µs on silicon", t.npu_us);
        assert!(t.host_dma_us > CALL_US && t.host_dma_us < CALL_US + 10.0, "W{bits}: host {:.1} µs", t.host_dma_us);
        // the legacy fit charged 4.861 µs per command on top of a 115.9 µs intercept
        let legacy = g.approximate_latency_with(Calibration::Legacy);
        let commands = g.work().commands as f64;
        assert!(legacy.npu_us > 115.0 + LEGACY_COMMAND_US * commands, "W{bits}: legacy {:.1} µs", legacy.npu_us);
        assert!(t.npu_us >= ISSUE_US * commands);
    }
}

/// Kit `w2f`: a layer with 7,680 or more inputs feeds its rows more slowly.
#[test]
fn wide_layer_estimate_within_ten_percent_of_silicon() {
    let t = Graph::from_dxnn(&linear(8192, 1024, 8, &mut Lcg::new(12))).unwrap().approximate_latency();
    assert!(within(t.npu_us, 262.0, 0.10), "{:.1} µs estimated, 262 µs on silicon", t.npu_us);
}

/// Kits `w3a` and `w3b`: the arrays go over the weights once per 32 pixels of a PE.
#[test]
fn layers_with_128_rows_estimate_within_fifteen_percent_of_silicon() {
    for (k, n, silicon) in [(2048, 2048, 312.0), (1024, 2048, 169.0), (4096, 2048, 720.0)] {
        let data = dxcc_target::LinearData { q: &vec![1; k * n], scale: &vec![0.01; n], bias: &vec![0.0; n], inv: 120.0, off: 0.0 };
        let g = compile_linear_batched(dxcc_target::LinearSpec { k, n, flat_input: false }, 128, &data).unwrap();
        let size = |name| g.memory.iter().find(|m| m.name == name).unwrap().size;
        let program = Program::decode(&g.rmap, InputKind::F32, size("INPUT"), size("OUTPUT"), g.weight.len()).unwrap();
        let us = program.approximate_latency().npu_us;
        assert!(within(us, silicon, 0.15), "{k} x {n}: {us:.1} µs estimated, {silicon} µs on silicon");
    }
}

#[test]
fn w7_width_kit_estimates_within_ten_percent() {
    let Some(kit) = std::env::var_os("DXCC_W7_KIT") else {
        eprintln!("DXCC_W7_KIT unset: kit estimates not checked");
        return;
    };
    // firmware inf_time medians of the probes on silicon
    for (name, silicon) in [("p5_dram", 83.0), ("p7_dram", 91.0), ("p5_mac", 292.0), ("p7_mac", 301.0)] {
        let path = Path::new(&kit).join("graphs").join(format!("{name}.dxnn"));
        let t = Graph::read(&path).unwrap().approximate_latency();
        assert!(within(t.npu_us, silicon, 0.10), "{name}: {:.1} µs estimated, {silicon} µs on silicon", t.npu_us);
    }
}
