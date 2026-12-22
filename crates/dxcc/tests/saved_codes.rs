// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! `DXCC_PLUS_CODES` emits a saved group without quantizing again.

use std::{fs, process::Command};

#[test]
fn saved_codes_give_the_same_graph_from_other_weights() {
    let dir = std::env::temp_dir().join(format!("dxcc-saved-codes-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let (k, n) = (192, 1024);
    let w: Vec<f32> = (0..k * n).map(|i| ((i * 29) % 127) as f32 / 64. - 1.).collect();
    let x: Vec<f32> = (0..8 * k).map(|i| ((i * 7) % 131) as f32 / 65. - 1.).collect();
    fs::write(dir.join("a.onnx"), dxcc_onnx::linear_model(k, n, &w, None, false, 18)).unwrap();
    fs::write(dir.join("zero.onnx"), dxcc_onnx::linear_model(k, n, &vec![0.; k * n], None, false, 18)).unwrap();
    dxcc::npy::write_f32(dir.join("x.npy"), &[8, k], &x).unwrap();
    let run = |model: &str, out: &str, method: &str, codes: Option<&str>| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_dxcc"));
        c.current_dir(&dir).env("DXCC_ZERO_EXACT", "1").args([
            "compile",
            model,
            "--calib",
            "x.npy",
            "--prefill-seq",
            "128",
            "--plus",
            method,
        ]);
        c.args(["-o", &format!("{out}.dxnn"), "--tensors", out, "--scales", &format!("{out}.scales.json")]);
        if let Some(p) = codes {
            c.env("DXCC_PLUS_CODES", p);
        }
        c.output().unwrap()
    };
    assert!(run("a.onnx", "a", "gptq", None).status.success());
    let again = run("zero.onnx", "b", "gptq", Some("a"));
    assert!(again.status.success(), "{}", String::from_utf8_lossy(&again.stderr));
    for ext in ["q.i8", "S.f32", "B.f32"] {
        assert_eq!(fs::read(dir.join(format!("a.{ext}"))).unwrap(), fs::read(dir.join(format!("b.{ext}"))).unwrap(), "{ext}");
    }
    let weight = |f: &str| {
        let d = dxcc_container::Dxnn::read(dir.join(f)).unwrap();
        ["weight", "rmap"].map(|s| d.section(&["compiled_data", "M1A_4K", "npu_0", s]).unwrap().to_vec())
    };
    assert!(weight("a.dxnn") == weight("b.dxnn"));
    assert!(!run("zero.onnx", "c", "rtn", Some("a")).status.success(), "another method must be refused");
    assert!(!run("zero.onnx", "c", "gptq", Some("missing")).status.success());
    fs::remove_dir_all(dir).unwrap();
}
