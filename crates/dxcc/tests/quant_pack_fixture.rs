// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! The mixed-width pack fixture (tests/fixtures/quant-pack, rebuilt by its make.sh): every weight
//! tile of every graph has the width pack/quant.json gives its group, and graphs with an xylo_ext
//! quant section declare the same width. Fetches the packer does not take for weight tiles (the
//! fused ShortConv graph's raw INT8 loads) stay INT8 and are not counted, as in dx-open-runtime,
//! which vendors the same files for its check.

use dxcc_container::Dxnn;
use dxcc_pack::{WeightBits, read_xylo_ext};
use dxcc_target::m1a_pack::tiles;
use std::path::PathBuf;

#[test]
fn fixture_widths_match_quant_json() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/quant-pack");
    let q: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("pack/quant.json")).unwrap()).unwrap();
    assert_eq!(q["version"], 1);
    let (mut seen, mut raw_loads) = (0, 0);
    for (group, bits) in q["bits"].as_object().unwrap() {
        let bits = bits.as_u64().unwrap() as u8;
        let mut files: Vec<PathBuf> = std::fs::read_dir(dir.join("graphs"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| {
                let stem = p.file_stem().unwrap().to_string_lossy().into_owned();
                stem == *group
                    || (stem.len() == group.len() + 2
                        && stem.starts_with(group.as_str())
                        && stem[group.len()..].bytes().all(|b| b.is_ascii_digit()))
            })
            .collect();
        files.sort();
        assert!(!files.is_empty(), "{group}: no graph");
        for f in files {
            let d = Dxnn::read(&f).unwrap();
            let rmap = d.section(&["compiled_data", "M1A_4K", "npu_0", "rmap"]).unwrap();
            let all = tiles(&dxcc_command::decode(rmap).unwrap());
            let (ts, raw): (Vec<_>, Vec<_>) = all.into_iter().partition(|t| t.ok);
            assert!(!ts.is_empty(), "{}", f.display());
            for t in &ts {
                assert_eq!(t.bits, Some(bits), "{}: command {} has {:?} bits, quant.json {bits}", f.display(), t.cmd, t.bits);
            }
            assert!(raw.iter().all(|t| t.bits == Some(8)), "{}: a raw load was packed", f.display());
            raw_loads += raw.len();
            let ext = read_xylo_ext(&d).unwrap().and_then(|e| e.quant).expect("quant section");
            assert_eq!(ext.default_bits, WeightBits::from_bits(bits), "{}", f.display());
            assert!(ext.blocks.iter().all(|b| b.weight_bits.bits() == bits));
            seen += 1;
        }
    }
    assert_eq!(seen, 6);
    assert!(raw_loads > 0, "the fused graph should keep raw INT8 loads");
}
