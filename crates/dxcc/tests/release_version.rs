// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.

#[test]
fn dxcc_version_matches_latest_release() {
    let changelog = include_str!("../../../CHANGELOG.md");
    let release = changelog.lines().find_map(|line| {
        let version = line.strip_prefix("## ")?;
        version.chars().next()?.is_ascii_digit().then_some(version)
    }).expect("changelog must contain a release version");
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_dxcc"))
        .arg("--version").output().expect("run dxcc --version");
    assert!(output.status.success());
    let text = std::str::from_utf8(&output.stdout).unwrap();
    let reported = text.split_whitespace().nth(1).expect("dxcc version");
    assert_eq!(reported, release, "dxcc version must match the latest release");
}
