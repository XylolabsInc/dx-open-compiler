// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Reference comparison; runs only when DX_REF_DIR points at a directory written by
//! tools/oracle/dxcom_refs.py (DX-COM is not needed to run it, only to create the references).

#[test]
fn reference_compiles() {
    let Ok(dir) = std::env::var("DX_REF_DIR") else {
        eprintln!("DX_REF_DIR not set; skipping");
        return;
    };
    let t = dxcc_target::by_name("M1A").unwrap();
    let res = dxcc::refcheck::check_dir(t.as_ref(), std::path::Path::new(&dir)).unwrap();
    assert!(!res.is_empty());
    for r in &res {
        assert!(r.roundtrip, "{} does not round-trip", r.name);
        assert_ne!(r.emit_identical, Some(false), "{}: {:?}", r.name, r.first_diff);
    }
}
