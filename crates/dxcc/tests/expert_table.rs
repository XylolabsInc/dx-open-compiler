// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! `dxcc expert-table`: one feed-forward graph for many same-shape experts. Running the shared graph
//! with its WEIGHT region rebound to an expert's table section must equal that expert's own
//! `dxcc ffn2` graph bit for bit.

use dxcc::Lcg;
use dxcc_container::{Dxnn, Kind};
use std::path::{Path, PathBuf};

mod experts;
use experts::{D, dxcc, expert, r15};

/// The shared graph with the whole table as its WEIGHT region and every WEIGHT source moved by
/// `delta` 64-byte units.
fn one_base(shared: &Path, table: &[u8], delta: i64) -> Vec<u8> {
    let mut d = Dxnn::read(shared).unwrap();
    let graph = d.header["data"]["compiled_data"]["M1A_4K"].as_object().unwrap().keys().next().unwrap().clone();
    let (rmap, weight, rmap_info) = (
        ["compiled_data", "M1A_4K", graph.as_str(), "rmap"],
        ["compiled_data", "M1A_4K", graph.as_str(), "weight"],
        ["compiled_data", "M1A_4K", graph.as_str(), "rmap_info"],
    );
    let mut commands = dxcc_command::decode(d.section(&rmap).unwrap()).unwrap();
    assert!(dxcc_command::relocate_weight_sources(&mut commands, delta).unwrap() > 0);
    let mut info: serde_json::Value = serde_json::from_slice(d.section(&rmap_info).unwrap()).unwrap();
    for r in info["memory"].as_array_mut().unwrap() {
        if r["name"] == "WEIGHT" {
            r["size"] = table.len().into();
        }
    }
    d.set_section(&rmap, Kind::Bytes, dxcc_command::encode(&mut commands, false));
    d.set_section(&weight, Kind::Bytes, table.to_vec());
    d.set_section(&rmap_info, Kind::Str, serde_json::to_vec(&info).unwrap());
    d.to_bytes()
}

#[test]
fn rebound_table_sections_equal_each_experts_own_graph() {
    let root = std::env::temp_dir().join(format!("dxcc-expert-table-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let inv_x = r15(127.0 / 4.0);
    let dirs: Vec<PathBuf> = (0..3).map(|i| expert(&root, i, inv_x)).collect();
    let (shared, table, index) = (root.join("shared.dxnn"), root.join("table.bin"), root.join("index.json"));
    let s = |p: &Path| p.to_str().unwrap().to_string();
    let mut args: Vec<String> = vec!["expert-table".into()];
    args.extend(dirs.iter().map(|d| s(d)));
    args.extend(["-o".into(), s(&shared), "--table".into(), s(&table), "--index".into(), s(&index), "--bits".into(), "4".into()]);
    let out = dxcc(&args.iter().map(String::as_str).collect::<Vec<_>>());
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));

    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(&index).unwrap()).unwrap();
    let blob = std::fs::read(&table).unwrap();
    let (stride, bytes) = (meta["stride"].as_u64().unwrap() as usize, meta["weight_bytes"].as_u64().unwrap() as usize);
    assert_eq!(meta["count"], 3);
    assert_eq!(stride % 64, 0);
    assert!(stride >= bytes);
    assert_eq!(blob.len(), 3 * stride);

    let mut graph = dxcc_sim::Graph::read(&shared).unwrap();
    assert_eq!(graph.weight_bytes(), bytes);
    let mut rng = Lcg::new(7);
    let x: Vec<f32> = (0..2 * D).map(|_| (rng.normal() * 1.5) as f32).collect();
    let mut outputs = Vec::new();
    for (i, dir) in dirs.iter().enumerate() {
        let entry = &meta["experts"][i];
        let at = entry["offset"].as_u64().unwrap() as usize;
        assert_eq!(at, i * stride);
        assert_eq!(entry["sha256"].as_str().unwrap(), dxcc::sha256_hex(&blob[at..at + bytes]));
        let own = root.join(format!("own{i}.dxnn"));
        let out = dxcc(&["ffn2", &s(dir), "-o", &s(&own), "--bits", "4"]);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let reference = dxcc_sim::Graph::read(&own).unwrap().run(&x).unwrap();
        graph.bind_weights(&blob[at..at + bytes]).unwrap();
        let rebound = graph.run(&x).unwrap();
        assert!(reference.iter().zip(&rebound).all(|(a, b)| a.to_bits() == b.to_bits()), "expert {i} differs");
        // One base for the whole table: the same commands with their WEIGHT sources moved to section i.
        let relocated = dxcc_sim::Graph::from_bytes(&one_base(&shared, &blob, (at / 64) as i64)).unwrap().run(&x).unwrap();
        assert!(reference.iter().zip(&relocated).all(|(a, b)| a.to_bits() == b.to_bits()), "relocated expert {i} differs");
        outputs.push(rebound);
    }
    assert_ne!(outputs[0], outputs[1], "different experts must give different outputs");
    assert!(graph.bind_weights(&blob[..bytes - 1]).is_err());

    // An expert with another input step compiles to another command stream: refused.
    let odd = expert(&root.join("odd"), 9, r15(127.0 / 3.0));
    let out = dxcc(&["expert-table", &s(&dirs[0]), &s(&odd), "-o", &s(&shared), "--table", &s(&table), "--index", &s(&index)]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("different command stream"));
    std::fs::remove_dir_all(&root).unwrap();
}
