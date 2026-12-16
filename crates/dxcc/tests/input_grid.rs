// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Check the standalone grid diagnostic and both compilation paths through the CLI.

use dxcc::{decode_linear, npy};
use dxcc_container::Dxnn;
use dxcc_quant::numerics::InputQuant;
use serde_json::Value;
use std::fs;
use std::path::Path;
use std::process::Command;

fn run(dir: &Path, args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_dxcc")).current_dir(dir).args(args).output().unwrap();
    assert!(out.status.success(), "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).unwrap()
}

#[test]
fn grid_cli_reports_the_emitted_constants() {
    let dir = std::env::temp_dir().join(format!("dxcc-grid-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let mut values = [0.0; 128];
    values[..2].copy_from_slice(&[5.0, -0.1]);
    values[64] = -2.0;
    npy::write_f32(dir.join("x.npy"), &[2, 64], &values).unwrap();
    let model = dxcc_onnx::linear_model(64, 64, &[1.0; 4096], None, true, 18);
    fs::write(dir.join("model.onnx"), model).unwrap();

    let diag = |args: &[&str]| {
        let cmd = [&["input-grid", "x.npy", "--json"][..], args].concat();
        serde_json::from_str::<Value>(&run(&dir, &cmd)).unwrap()
    };
    let raw = diag(&[]);
    assert_eq!(raw["input_grid"], "calibrated-zero-exact");
    assert_eq!(raw["stats"]["row_max_max"], 5.0);
    let unit = diag(&["--normalized", "--existing-range", "-0.68,1"]);
    assert_eq!(unit["input_grid"], "zero-exact-unit");
    assert_eq!(unit["stats"]["clip_fraction"], 1.0 / 128.0);
    assert_eq!(unit["stats"]["row_max_max"], 1.0);
    assert_eq!(diag(&["--normalized", "--policy", "symmetric"])["input_grid"], "symmetric-unit");
    assert_eq!(diag(&["--normalized", "--policy", "zero-exact"])["input_grid"], "zero-exact-unit");
    let kept = diag(&["--normalized", "--existing-range=-0.95,0.95", "--policy", "calibrated"]);
    assert_eq!(kept["input_grid"], "calibrated");
    assert_eq!(kept["stats"]["clip_fraction"], 2.0 / 128.0);
    assert_eq!(kept["inv"], InputQuant::from_range(-0.95, 0.95).unwrap().inv as f64);
    assert!(run(&dir, &["input-grid", "x.npy", "--normalized"]).contains("zero-exact-unit"));

    let target = dxcc_target::by_name("M1A").unwrap();
    let compile = ["compile", "model.onnx", "--calib", "x.npy", "-o", "m.dxnn", "--report", "r.json"];
    let read = |name: &str| serde_json::from_slice::<Value>(&fs::read(dir.join(name)).unwrap()).unwrap();
    for plus in [false, true] {
        let mut args = compile.to_vec();
        if plus {
            args.extend(["--plus", "rtn", "--scales", "scales.json"]);
        }
        run(&dir, &args);
        assert_eq!(read("r.json")["input_grid_policy"], "calibrated");
        let default = fs::read(dir.join("m.dxnn")).unwrap();
        args.extend(["--input-grid", "calibrated"]);
        run(&dir, &args);
        assert_eq!(fs::read(dir.join("m.dxnn")).unwrap(), default);
        *args.last_mut().unwrap() = "auto";
        run(&dir, &args);
        let report = read("r.json");
        let d = Dxnn::read(dir.join("m.dxnn")).unwrap();
        let layer = decode_linear(target.as_ref(), &d).unwrap();
        assert_eq!(report["inv"], layer.inv as f64);
        assert_eq!(report["off"], layer.off as f64);
        assert_eq!(report["input_grid_policy"], "auto");
        assert_eq!(report["input_grid"], if plus { &unit } else { &raw }["input_grid"]);
        assert!(report["grid_reason"].as_str().is_some_and(|s| !s.is_empty()));
        assert_eq!(report["stats"]["normalized"], plus);
        assert_eq!(report["stats"]["zero_fraction"], 125.0 / 128.0);
        if plus {
            assert_eq!(report, read("scales.json"));
            assert_eq!(report["clip"], 1.0);
        }
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn malformed_ranges_and_unknown_policies_are_usage_errors() {
    for opt in ["--existing-range=-1", "--existing-range=1,-1", "--existing-range=NaN,2", "--policy=random"] {
        let out = Command::new(env!("CARGO_BIN_EXE_dxcc")).args(["input-grid", "x.npy", opt]).output().unwrap();
        assert_eq!(out.status.code(), Some(2));
    }
}
