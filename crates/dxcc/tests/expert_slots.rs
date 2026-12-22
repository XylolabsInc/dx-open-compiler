// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! `dxcc expert-slots`: copies of an expert table's graph in one command stream over the whole
//! table. With any table sections patched into its slots, every slot's part of the output must
//! equal that expert's own `dxcc ffn2` graph bit for bit.

use dxcc::Lcg;
use dxcc_command::slots::{differing_words, patch_slot};
use dxcc_container::{Dxnn, Kind};
use std::path::{Path, PathBuf};

mod experts;
use experts::{D, dxcc, expert, r15};

/// Words a slot command may differ in from the expert graph's command: the command and layer
/// numbers, the OUTPUT side of loads and stores, the WEIGHT sources and the checksum.
const SLOT_WORDS: [usize; 14] = [2, 128, 132, 136, 141, 146, 148, 152, 154, 213, 217, 221, 226, 237];

fn rmap_path(d: &Dxnn) -> [String; 4] {
    let graph = d.header["data"]["compiled_data"]["M1A_4K"].as_object().unwrap().keys().next().unwrap().clone();
    ["compiled_data", "M1A_4K", &graph, "rmap"].map(String::from)
}

fn commands(d: &Dxnn) -> Vec<dxcc_command::Command> {
    dxcc_command::decode(d.section(&rmap_path(d).each_ref().map(String::as_str)).unwrap()).unwrap()
}

fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn patched_slots_equal_each_experts_own_graph() {
    const N: usize = 6;
    let root = std::env::temp_dir().join(format!("dxcc-expert-slots-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let inv_x = r15(127.0 / 4.0);
    let dirs: Vec<PathBuf> = (0..N).map(|i| expert(&root, i, inv_x)).collect();
    let (shared, table, index) = (root.join("shared.dxnn"), root.join("table.bin"), root.join("index.json"));
    let s = |p: &Path| p.to_str().unwrap().to_string();
    let mut args: Vec<String> = vec!["expert-table".into()];
    args.extend(dirs.iter().map(|d| s(d)));
    args.extend(["-o".into(), s(&shared), "--table".into(), s(&table), "--index".into(), s(&index), "--bits".into(), "4".into()]);
    let out = dxcc(&args.iter().map(String::as_str).collect::<Vec<_>>());
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(&index).unwrap()).unwrap();
    let stride_units = meta["stride"].as_u64().unwrap() / 64;

    // every expert's own graph on two inputs
    let mut rng = Lcg::new(11);
    let xs: Vec<Vec<f32>> = (0..2).map(|_| (0..2 * D).map(|_| (rng.normal() * 1.5) as f32).collect()).collect();
    let own: Vec<Vec<Vec<f32>>> = dirs
        .iter()
        .enumerate()
        .map(|(i, dir)| {
            let path = root.join(format!("own{i}.dxnn"));
            let out = dxcc(&["ffn2", &s(dir), "-o", &s(&path), "--bits", "4"]);
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
            let g = dxcc_sim::Graph::read(&path).unwrap();
            xs.iter().map(|x| g.run(x).unwrap()).collect()
        })
        .collect();
    assert!(!same(&own[0][0], &own[1][0]), "different experts must give different outputs");
    let single = commands(&Dxnn::read(&shared).unwrap());

    let mut records = None;
    for (slots, first) in [(3, vec![4, 1, 4]), (8, (0..8).map(|i| (5 * i + 2) % N).collect()), (9, vec![5; 9])] {
        let path = root.join(format!("slots{slots}.dxnn"));
        let ids = first.iter().map(usize::to_string).collect::<Vec<_>>().join(",");
        let out = dxcc(&[
            "expert-slots",
            &s(&dirs[2]),
            "--index",
            &s(&index),
            "--table",
            &s(&table),
            "--experts",
            &ids,
            "-o",
            &s(&path),
            "--bits",
            "4",
        ]);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let mut d = Dxnn::read(&path).unwrap();
        let rmap = rmap_path(&d);
        let mut stream = commands(&d);
        assert_eq!(stream.len(), slots * single.len());
        let words = differing_words(&single, &stream);
        assert!(words.iter().all(|w| SLOT_WORDS.contains(w)), "slot commands differ in words {words:?}");

        for round in 0..4 {
            let pick: Vec<usize> =
                if round == 0 { first.clone() } else { (0..slots).map(|_| (rng.uniform() * N as f64) as usize).collect() };
            for (slot, &e) in pick.iter().enumerate() {
                let p = patch_slot(&mut stream, single.len(), slot, e, stride_units).unwrap();
                assert!(p.records.iter().all(|r| (slot * single.len()..(slot + 1) * single.len()).contains(r)));
                let per_slot = (p.records.iter().map(|r| r % single.len()).collect::<Vec<_>>(), p.words);
                assert_eq!(*records.get_or_insert(per_slot.clone()), per_slot, "every slot patches the same records");
            }
            d.set_section(&rmap.each_ref().map(String::as_str), Kind::Bytes, dxcc_command::encode(&mut stream, false));
            let graph = dxcc_sim::Graph::from_dxnn(&d).unwrap();
            assert_eq!(graph.output_shape(), [1, slots * D]);
            for (xi, x) in xs.iter().enumerate() {
                let y = graph.run(x).unwrap();
                for (slot, &e) in pick.iter().enumerate() {
                    assert!(same(&y[slot * D..(slot + 1) * D], &own[e][xi]), "{slots} slots {pick:?}: slot {slot} differs from expert {e}");
                }
            }
        }
    }
    let (records, words) = records.unwrap();
    assert!(!records.is_empty() && words >= records.len());

    // refused: an id outside the table, and a directory that is not one of the table's experts
    let bad = s(&root.join("bad.dxnn"));
    let out =
        dxcc(&["expert-slots", &s(&dirs[0]), "--index", &s(&index), "--table", &s(&table), "--experts", "0,6", "-o", &bad, "--bits", "4"]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("outside a table of 6"));
    let odd = expert(&root.join("odd"), 9, r15(127.0 / 3.0));
    let out = dxcc(&["expert-slots", &s(&odd), "--index", &s(&index), "--table", &s(&table), "--experts", "0", "-o", &bad, "--bits", "4"]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("does not compile to the commands"));
    std::fs::remove_dir_all(&root).unwrap();
}
