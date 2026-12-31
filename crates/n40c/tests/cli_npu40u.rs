// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use std::{fs, path::PathBuf, process::Command};

struct TestDir(PathBuf);
impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn compile_kernel_and_sim_use_logical_nhwc_and_little_endian_o16() {
    let dir =
        TestDir(std::env::temp_dir().join(format!("n40c-npu40u-cli-{}", std::process::id())));
    fs::create_dir(&dir.0).unwrap();
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_n40c"))
            .current_dir(&dir.0)
            .args(args)
            .output()
            .unwrap()
    };
    fs::write(
        dir.0.join("spec.json"),
        r#"{
        "op": "conv2d",
        "input_hw": [5, 7], "input_channels": 1, "output_channels": 3,
        "kernel_hw": [2, 3], "stride": [2, 2], "padding": [1, 1], "dilation": [2, 1],
        "weight_bits": 4, "input_bits": 16, "output_bits": 16, "right_shift": 1,
        "bias": [1, -1, 1]
    }"#,
    )
    .unwrap();
    let weights: Vec<u8> = [1i8, -1, 0]
        .into_iter()
        .flat_map(|v| [v as u8; 6])
        .collect();
    fs::write(dir.0.join("weights.bin"), weights).unwrap();
    let input: Vec<u8> = [2i16; 35].into_iter().flat_map(i16::to_le_bytes).collect();
    fs::write(dir.0.join("input.bin"), input).unwrap();
    for args in [
        &[
            "compile-kernel",
            "spec.json",
            "weights.bin",
            "-o",
            "model.n40",
            "--target",
            "npu40u-rb-usb",
        ][..],
        &["validate", "model.n40"][..],
        &[
            "sim",
            "--target",
            "npu40u-rb-usb",
            "model.n40",
            "--input",
            "input.bin",
            "--raw-i8",
            "--raw-output",
            "out.bin",
            "--outputs",
            "npy",
            "--warm",
        ][..],
    ] {
        let child = run(args);
        assert!(
            child.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&child.stderr)
        );
    }
    let positions = [2i16, 3, 3, 2, 4, 6, 6, 4, 2, 3, 3, 2];
    let expected: Vec<u8> = positions
        .into_iter()
        .flat_map(|taps| [taps + 1, -taps, 1].into_iter().flat_map(i16::to_le_bytes))
        .collect();
    assert_eq!(fs::read(dir.0.join("out.bin")).unwrap(), expected);
    assert_eq!(fs::read(dir.0.join("npy/output.bin")).unwrap(), expected);
    let child = run(&[
        "sim",
        "model.n40",
        "--target",
        "npu40u-rb-usb",
        "--engine",
        "plan",
    ]);
    assert!(!child.status.success());
    assert!(String::from_utf8_lossy(&child.stderr).contains("functional ISA VM"));
}
