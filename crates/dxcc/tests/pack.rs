// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Packed weights at the file level: `dxcc pack` against our earlier Python packer
//! (tests/fixtures/pack: a two-plane feed-forward graph and a ShortConv graph built by `dxcc ffn2`
//! and `dxcc sconv` from seeded weights on 4- and 6-bit grids, and that packer's outputs), and a
//! packed linear layer read back and simulated like its INT8 form.

use dxcc::{Lcg, decode_linear};
use dxcc_container::Dxnn;
use dxcc_emit::{LinearLayer, Profile, emit_linear};
use dxcc_target::m1a_check::{Regions, check};
use dxcc_target::m1a_pack::{Width, Widths, tiles, unpack_rows};
use std::path::PathBuf;

fn fixture(name: &str) -> Vec<u8> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/pack");
    std::fs::read(dir.join(name)).unwrap()
}

fn sections<'a>(d: &'a Dxnn, name: &'a str) -> &'a [u8] {
    d.section(&["compiled_data", "M1A_4K", "npu_0", name]).unwrap()
}

fn passes_checks(d: &Dxnn) -> bool {
    let info: serde_json::Value = serde_json::from_slice(sections(d, "rmap_info")).unwrap();
    let size = |n: &str| info["memory"].as_array().unwrap().iter().find(|m| m["name"] == n).unwrap()["size"].as_u64().unwrap();
    let r = Regions { weight: size("WEIGHT"), input: size("INPUT"), output: size("OUTPUT") };
    assert_eq!(r.weight, sections(d, "weight").len() as u64);
    check(&dxcc_command::decode(sections(d, "rmap")).unwrap(), &r).is_empty()
}

#[test]
fn matches_the_python_packer() {
    for (int8, packed, tiles_moved) in [("ffn.dxnn", "ffn.packed.dxnn", true), ("sconv.dxnn", "sconv.packed.dxnn", false)] {
        let mut d = Dxnn::from_bytes(&fixture(int8)).unwrap();
        let reps = dxcc::pack_file(&mut d, &Widths::all(Width::Auto), true).unwrap();
        assert_eq!(reps.len(), 1);
        assert_eq!(reps[0].1.compacted, tiles_moved, "{int8}");
        assert!(d.to_bytes() == fixture(packed), "{int8}: differs from the Python packer's output");
        assert!(passes_checks(&d));
        // and back
        let mut back = Dxnn::from_bytes(&fixture(packed)).unwrap();
        assert!(dxcc::unpack_file(&mut back).unwrap() > 0);
        assert!(back.to_bytes() == fixture(int8), "{packed}: unpacked file differs");
    }
}

#[test]
fn compact_prefetch_relocates_raw_fetches_and_roundtrips() {
    let orig = fixture("sconv.dxnn");
    let mut d = Dxnn::from_bytes(&orig).unwrap();
    let reps = dxcc::pack_file_with_prefetch(&mut d, &Widths::all(Width::Auto), true, true).unwrap();
    assert_eq!(reps.len(), 1);
    assert!(reps[0].1.compacted, "sconv.dxnn should compact when compact_prefetch is enabled");
    assert!(reps[0].1.weight_bytes.1 < reps[0].1.weight_bytes.0, "weight section did not shrink: {:?}", reps[0].1.weight_bytes);
    assert!(passes_checks(&d));
    let packed = d.to_bytes();
    let mut back = Dxnn::from_bytes(&packed).unwrap();
    assert!(dxcc::unpack_file(&mut back).unwrap() > 0);
    assert!(back.to_bytes() == orig, "unpacked compact-prefetch file differs from original INT8");
}

#[test]
fn widths_from_json() {
    let v = serde_json::json!({"default": "auto", "layers": {"3": 6}, "commands": {"12": 8}});
    let w = dxcc::widths_from_json(&v).unwrap();
    assert_eq!(w.default, Some(Width::Auto));
    assert_eq!(w.layers.get(&3), Some(&Width::Bits(6)));
    assert_eq!(w.commands.get(&12), Some(&Width::Bits(8)));
    assert!(dxcc::widths_from_json(&serde_json::json!({"default": 3})).is_err());
    assert_eq!(dxcc::widths_from_json(&serde_json::json!({"default": 5})).unwrap(), Widths::all(Width::Bits(5)));
    assert!(dxcc::widths_from_json(&serde_json::json!({"bits": 4})).is_err());
    assert_eq!(dxcc::parse_widths("4").unwrap(), Widths::all(Width::Bits(4)));
    assert_eq!(dxcc::parse_widths("auto").unwrap(), Widths::all(Width::Auto));
    // per-command widths on the feed-forward fixture: only the named command is packed
    let mut d = Dxnn::from_bytes(&fixture("ffn.dxnn")).unwrap();
    let first = tiles(&dxcc_command::decode(sections(&d, "rmap")).unwrap())[0].cmd;
    let w = dxcc::widths_from_json(&serde_json::json!({"commands": {first.to_string(): 4}})).unwrap();
    let reps = dxcc::pack_file(&mut d, &w, true).unwrap();
    assert_eq!(reps[0].1.commands, vec![(first, 4)]);
    assert!(passes_checks(&d));
}

#[test]
fn packed_linear_layer_reads_back_as_its_int8_values() {
    let target = dxcc_target::by_name("M1A").unwrap();
    let (k, n) = (512, 320);
    let mut rng = Lcg::new(3);
    for bits in [2u8, 4, 6] {
        let half = 1i32 << (bits - 1);
        let q: Vec<i8> = (0..n * k).map(|_| ((rng.uniform() * f64::from(2 * half)) as i32 - half) as i8).collect();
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
        let mut int8 = emit_linear(target.as_ref(), &layer, &data, &Profile::own()).unwrap();
        let int8 = Dxnn::from_bytes(&int8.to_bytes()).unwrap();
        let mut packed = int8.clone();
        let reps = dxcc::pack_file(&mut packed, &Widths::all(Width::Auto), true).unwrap();
        assert!(reps[0].1.commands.iter().all(|&(_, b)| b == bits));
        let packed = Dxnn::from_bytes(&packed.clone().to_bytes()).unwrap();
        assert!(passes_checks(&packed));
        let w = sections(&packed, "weight");
        assert_eq!(w.len(), 8 * n + n * k * bits as usize / 8);
        // every packed tile holds the INT8 tile's values
        let cmds = dxcc_command::decode(sections(&packed, "rmap")).unwrap();
        let (int8_cmds, int8_w) = (dxcc_command::decode(sections(&int8, "rmap")).unwrap(), sections(&int8, "weight"));
        for (t, t8) in tiles(&cmds).iter().zip(tiles(&int8_cmds)) {
            let v = unpack_rows(&w[t.src..t.src + t.len], bits);
            assert!(v.iter().zip(&int8_w[t8.src..t8.src + t8.len]).all(|(&a, &b)| a == b as i8));
        }
        // read back: same tensors, same host model outputs
        let (a, b) = (decode_linear(target.as_ref(), &int8).unwrap(), decode_linear(target.as_ref(), &packed).unwrap());
        assert_eq!((&a.q, &a.scale, &a.bias), (&b.q, &b.scale, &b.bias));
        assert_eq!(a.q, q);
        let x: Vec<f32> = (0..k).map(|_| rng.normal() as f32).collect();
        assert_eq!(a.simulate(&x), b.simulate(&x));
    }
}

/// `DXCC_PACK_REF=INT8_DIR:PACKED_DIR[:BITS_MAP.json],...`: every INT8-stored graph in INT8_DIR with
/// a packed counterpart of the same name in PACKED_DIR (packed by the Python packer, width per
/// graph stem from BITS_MAP, `auto` otherwise) must come out of `dxcc pack` byte for byte, pass the
/// checks and unpack to its input (197 LFM3-1.7B graphs).
#[test]
#[ignore = "needs DXCC_PACK_REF directories of real graphs"]
fn graph_directories_match_the_python_packer() {
    let spec = std::env::var("DXCC_PACK_REF").expect("DXCC_PACK_REF=INT8_DIR:PACKED_DIR[:BITS_MAP.json],...");
    let mut pairs = 0;
    for entry in spec.split(',') {
        let parts: Vec<&str> = entry.split(':').collect();
        let (int8_dir, packed_dir) = (PathBuf::from(parts[0]), PathBuf::from(parts[1]));
        let map: serde_json::Value = match parts.get(2) {
            Some(p) => serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap(),
            None => serde_json::json!({}),
        };
        let mut files: Vec<PathBuf> = std::fs::read_dir(&int8_dir).unwrap().map(|e| e.unwrap().path()).collect();
        files.sort();
        for f in files.iter().filter(|f| f.extension().is_some_and(|e| e == "dxnn")) {
            let reference = packed_dir.join(f.file_name().unwrap());
            if !reference.exists() {
                continue;
            }
            let stem = f.file_stem().unwrap().to_string_lossy().into_owned();
            let widths = match map.get(&stem) {
                Some(b) => dxcc::widths_from_json(&serde_json::json!({ "default": b })).unwrap(),
                None => Widths::all(Width::Auto),
            };
            let input = std::fs::read(f).unwrap();
            let mut d = Dxnn::from_bytes(&input).unwrap();
            dxcc::pack_file(&mut d, &widths, true).unwrap();
            assert!(d.to_bytes() == std::fs::read(&reference).unwrap(), "{}: differs from {}", f.display(), reference.display());
            assert!(passes_checks(&d), "{}", f.display());
            dxcc::unpack_file(&mut d).unwrap();
            assert!(d.to_bytes() == input, "{}: does not unpack to its input", f.display());
            pairs += 1;
        }
    }
    assert!(pairs > 0, "no graph pairs under {spec}");
    eprintln!("{pairs} graphs identical to the Python packer's");
}
