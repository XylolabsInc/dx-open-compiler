// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use std::{fs, path::PathBuf, process::Command, time::SystemTime};

use dxcc_pack::{hex_digest, sha256_bytes};

#[test]
fn existing_row_graphs_reemit_byte_for_byte() {
    let Some(reference) = std::env::var_os("DX_VLA_ROW_REF_DIR").map(PathBuf::from) else {
        eprintln!("DX_VLA_ROW_REF_DIR not set; skipping");
        return;
    };
    let cases = [
        ("expert_00_qkv_p64.dxnn", "e1e98c93f00b9b675925fd35efae06544bcf9dc171ad57f193d470cdf0381123"),
        ("expert_01_k_p128.dxnn", "976c93bda4569fddee5d7ad848fae27d02c2a2fb9fae11487351d9cd4a518adb"),
        ("prefix_00_up_p128.dxnn", "e46cb006ad53c7cf0c76a2034e95c5cc004a412c6dc528915d71618192c8b0fd"),
        ("vision_00_down_p128.dxnn", "4e7fd75b9c5dac711cfe5e775e85e19bcbef9ca99ba9eec69b6d390b717f22e5"),
        ("vision_00_qkv_p128.dxnn", "da39a1c1532051e565c0ee0a9fc33cd4c1c813788786f0c513ccc273042d8418"),
    ];
    let now = SystemTime::UNIX_EPOCH.elapsed().unwrap().as_nanos();
    let scratch = std::env::temp_dir().join(format!("dxcc-vla-row-{}-{now}", std::process::id()));
    fs::create_dir(&scratch).unwrap();
    for (name, digest) in cases {
        let output = scratch.join(name);
        let run =
            Command::new(env!("CARGO_BIN_EXE_dxcc")).arg("vla-row").arg(reference.join(name)).arg("-o").arg(&output).output().unwrap();
        assert!(run.status.success(), "{name}: {}", String::from_utf8_lossy(&run.stderr));
        let actual = fs::read(&output).unwrap();
        fs::remove_file(output).unwrap();
        assert_eq!(hex_digest(&sha256_bytes(&actual)), digest, "{name}");
    }
    fs::remove_dir(scratch).unwrap();
}
