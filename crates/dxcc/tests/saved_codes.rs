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
    let run = |model: &str, out: &str, method: &str, codes: Option<&str>, zero_exact: bool| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_dxcc"));
        c.current_dir(&dir).args(["compile", model, "--calib", "x.npy", "--prefill-seq", "128", "--plus", method]);
        if zero_exact {
            c.env("DXCC_ZERO_EXACT", "1");
        } else {
            c.env_remove("DXCC_ZERO_EXACT");
        }
        c.args(["-o", &format!("{out}.dxnn"), "--tensors", out, "--scales", &format!("{out}.scales.json")]);
        if let Some(p) = codes {
            c.env("DXCC_PLUS_CODES", p);
        } else {
            c.env_remove("DXCC_PLUS_CODES");
        }
        c.output().unwrap()
    };
    assert!(run("a.onnx", "a", "gptq", None, true).status.success());
    let again = run("zero.onnx", "b", "gptq", Some("a"), true);
    assert!(again.status.success(), "{}", String::from_utf8_lossy(&again.stderr));
    for ext in ["q.i8", "S.f32", "B.f32"] {
        assert_eq!(fs::read(dir.join(format!("a.{ext}"))).unwrap(), fs::read(dir.join(format!("b.{ext}"))).unwrap(), "{ext}");
    }
    let weight = |f: &str| {
        let d = dxcc_container::Dxnn::read(dir.join(f)).unwrap();
        ["weight", "rmap"].map(|s| d.section(&["compiled_data", "M1A_4K", "npu_0", s]).unwrap().to_vec())
    };
    assert!(weight("a.dxnn") == weight("b.dxnn"));
    assert!(!run("zero.onnx", "c", "rtn", Some("a"), true).status.success(), "another method must be refused");
    assert!(!run("zero.onnx", "c", "gptq", Some("missing"), true).status.success());
    let mismatch = run("zero.onnx", "c", "gptq", Some("a"), false);
    assert!(!mismatch.status.success(), "grid mismatch must be refused");
    let err = String::from_utf8_lossy(&mismatch.stderr);
    assert!(err.contains("grid") && err.contains("inv=") && err.contains("off=") && err.contains("DXCC_ZERO_EXACT"), "{err}");
    let plain = run("a.onnx", "d", "gptq", None, false);
    assert!(plain.status.success(), "{}", String::from_utf8_lossy(&plain.stderr));
    let plain_again = run("zero.onnx", "e", "gptq", Some("d"), false);
    assert!(plain_again.status.success(), "{}", String::from_utf8_lossy(&plain_again.stderr));
    for ext in ["q.i8", "S.f32", "B.f32"] {
        assert_eq!(fs::read(dir.join(format!("d.{ext}"))).unwrap(), fs::read(dir.join(format!("e.{ext}"))).unwrap(), "{ext}");
    }
    assert!(weight("d.dxnn") == weight("e.dxnn"));
    assert!(!run("zero.onnx", "c", "gptq", Some("d"), true).status.success(), "grid mismatch must be refused");
    for ext in ["q.i8", "S.f32", "B.f32"] {
        fs::copy(dir.join(format!("a.{ext}")), dir.join(format!("bad.{ext}"))).unwrap();
    }
    let scales = fs::read_to_string(dir.join("a.scales.json")).unwrap();
    let without_off = scales.replacen("\"off\"", "\"other\"", 1);
    assert_ne!(without_off, scales, "scales.json must contain \"off\"");
    fs::write(dir.join("bad.scales.json"), without_off).unwrap();
    let missing_off = run("zero.onnx", "c", "gptq", Some("bad"), true);
    assert!(!missing_off.status.success(), "scales.json without off must be refused");
    let missing_err = String::from_utf8_lossy(&missing_off.stderr);
    assert!(missing_err.contains("off"), "{missing_err}");
    let (at, end) = (scales.find("\"in_scale\":[").unwrap() + 12, scales.len());
    let comma = at + scales[at..end].find(',').unwrap();
    fs::write(dir.join("bad.scales.json"), format!("{}1e300{}", &scales[..at], &scales[comma..])).unwrap();
    let infinite = run("zero.onnx", "c", "gptq", Some("bad"), true);
    assert!(!infinite.status.success() && String::from_utf8_lossy(&infinite.stderr).contains("in_scale"));
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let mut c = Command::new(env!("CARGO_BIN_EXE_dxcc"));
        c.current_dir(&dir).env("DXCC_PLUS_CODES", std::ffi::OsStr::from_bytes(b"a\xff"));
        c.args(["compile", "a.onnx", "--calib", "x.npy", "--prefill-seq", "128", "--plus", "gptq", "-o", "u.dxnn", "--scales", "u.json"]);
        let out = c.output().unwrap();
        assert!(!out.status.success() && String::from_utf8_lossy(&out.stderr).contains("DXCC_PLUS_CODES"));
    }
    fs::remove_dir_all(dir).unwrap();
}
