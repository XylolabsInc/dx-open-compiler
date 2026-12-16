// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Compare the native SRAM instructions with the available command dumps.
//! The dumps omit XORs, so the prefix checks seal each reconstructed command.

use dxcc_command::{Command, decode};
use dxcc_target::m1a_check::{Regions, check};
use dxcc_target::m1a_graph::rmsnorm;
use std::path::Path;

fn commands(lines: &str) -> Vec<Command> {
    lines
        .lines()
        .filter(|l| l.starts_with("cmd "))
        .map(|line| {
            let mut cmd = Command::default();
            for field in line.split_once(':').unwrap().1.split_whitespace() {
                let (word, bits) = field.strip_prefix('w').unwrap().split_once("=0x").unwrap();
                cmd.set(word.parse().unwrap(), u32::from_str_radix(bits, 16).unwrap());
            }
            cmd.seal();
            cmd
        })
        .collect()
}

#[test]
#[ignore = "requires local reference fixture at ../../ref_rmsnorm/rmsnorm_full_refs.txt"]
fn sram_words_match_normalization_probes() {
    let dir = Path::new("../../ref_rmsnorm");
    assert!(dir.try_exists().unwrap(), "missing local reference fixture directory: {}", dir.display());
    let text = std::fs::read_to_string(dir.join("rmsnorm_full_refs.txt")).unwrap();
    let g = rmsnorm(&[1.; 2048], 1e-6).unwrap();
    let ours = decode(&g.rmap).unwrap();
    let mut seen = 0;
    for dump in text.split("=== ").skip(1) {
        let name = dump.split_whitespace().next().unwrap();
        let memory = dump.lines().nth(1).unwrap().strip_prefix("memory: ").unwrap().replace('\'', "\"");
        let map: Vec<serde_json::Value> = serde_json::from_str(&memory).unwrap();
        let size = |region: &str| map.iter().find(|m| m["name"] == region).unwrap()["size"].as_u64().unwrap();
        let regions = Regions { input: size("INPUT"), output: size("OUTPUT"), weight: size("WEIGHT") };
        let cmds = commands(dump);
        assert_eq!(check(&cmds, &regions), Vec::<String>::new(), "{name}");
        let start = match name {
            "rms_symmetric" => 10,
            "ffn_norm_residual" => 17,
            "qkv_norm_rope_aggressive" => {
                for i in [35, 38] {
                    // Eight 256-channel rows per PE. Reduction width
                    // and total width are distinct in this case.
                    assert_eq!(cmds[i].get(121), 0x0401_0010);
                    assert_eq!(cmds[i].get(122), 0x0080_0008);
                }
                assert_eq!(cmds[36].get(75), 0x0110_0100);
                for (probe, native) in cmds[40..].iter().zip(&ours[6..12]) {
                    assert_eq!(probe.words[3..120], native.words[3..120]);
                }
                assert!(cmds.len() >= 45);
                seen += 1;
                continue;
            }
            _ => panic!("unexpected probe {name}"),
        };
        // Skip the mean subtraction and beta add in the LayerNorm probes.
        // The remaining 11 instructions match in full except their IDs.
        for (probe, native) in cmds[start + 3..start + 14].iter().zip(&ours[3..14]) {
            let mut expected = probe.clone();
            expected.set(2, native.get(2));
            expected.seal();
            assert_eq!(&expected, native, "{name}");
        }
        // The probe prefetched x into bank 3 before mean subtraction,
        // and stored the post-beta value from bank 6. RMSNorm uses bank 1.
        let mut load = cmds[start].clone();
        load.set(2, ours[2].get(2));
        load.set(132, 0);
        load.set(138, 0x0400_0800);
        load.seal();
        assert_eq!(load, ours[2]);
        let mut store = cmds[start + 15].clone();
        store.set(2, ours[14].get(2));
        store.set(141, 0);
        store.set(143, 0x0400_0800);
        store.seal();
        assert_eq!(store, ours[14]);
        seen += 1;
    }
    assert_eq!(seen, 3);
}
