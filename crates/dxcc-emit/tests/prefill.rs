// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Compare all available inspection fields (including opaque words and XORs)
//! and all eight complete memory maps. Six inspections stop mid-command.

use dxcc_command::{Command, decode, fields};
use dxcc_emit::{Profile, meta};
use dxcc_quant::plus::{INV_UNIT, OFF_UNIT};
use dxcc_target::{LinearData, LinearSpec, m1a::compile_linear_batched, m1a_check};
use serde_json::Value;

fn inspection(cmd: &Command, index: usize) -> Vec<String> {
    let (named, rest) = fields::describe(cmd);
    let mut lines = vec![format!("cmd {index} {}", fields::class_name(cmd.get(0)))];
    lines.extend(named.into_iter().map(|(f, v)| format!("{} {v}", f.name)));
    if !rest.is_empty() {
        let words: Vec<_> = rest.iter().map(|(i, v)| format!("{i}:{v:x}")).collect();
        lines.push(format!("opaque {}", words.join(" ")));
    }
    lines
}

#[test]
#[ignore = "requires local reference fixture at ../../ref_prefill"]
fn prefill_matches_all_reference_fields_and_memory_maps() {
    let dir = std::path::Path::new("../../ref_prefill");
    assert!(dir.try_exists().unwrap(), "missing local reference fixture directory: {}", dir.display());
    let maps = std::fs::read_to_string("../../ref_prefill/s128_rmap_info.txt").unwrap();
    let dumps = std::fs::read_to_string("../../ref_prefill/s128_refs.txt").unwrap();
    let (mut cases, mut complete, mut checksums) = (0, 0, 0);
    for (map, dump) in maps.split("=== ").skip(1).zip(dumps.split("=== ").skip(1)) {
        let (name, json) = map.split_once(".dxnn ===\n").unwrap();
        assert!(dump.starts_with(&format!("{name} ===\n")));
        let info: Value = serde_json::from_str(json).unwrap();
        let k = info["inputs"][0]["shape"][1].as_u64().unwrap() as usize;
        let n = info["outputs"][0]["shape"][1].as_u64().unwrap() as usize;
        let spec = LinearSpec { k, n, flat_input: false };
        let data = LinearData { q: &vec![0; k * n], scale: &vec![1.; n], bias: &vec![0.; n], inv: INV_UNIT, off: OFF_UNIT };
        let g = compile_linear_batched(spec, 128, &data).unwrap();
        let (input, output) = ([1, k, 1, 128], [1, n, 1, 128]);
        let r = meta::RmapInfo {
            npu: "M1A_4K",
            mac: 4096,
            layers: g.layers,
            commands: g.commands,
            memory: &g.memory,
            inputs: vec![("x", &input, &g.input)],
            outputs: vec![("y", &output, &g.output)],
            graph: "npu_0",
        };
        let actual: Value = serde_json::from_slice(&meta::rmap_info(&r, &Profile::dxcom())).unwrap();
        assert_eq!(actual, info, "{name}");
        let cmds = decode(&g.rmap).unwrap();
        let regions = m1a_check::Regions { weight: g.weight.len() as u64, input: g.input.size as u64, output: g.memory[3].size as u64 };
        assert!(m1a_check::check(&cmds, &regions).is_empty());
        let mut lines = cmds.iter().enumerate().flat_map(|(i, c)| inspection(c, i));
        for line in dump.lines().skip_while(|s| !s.starts_with("  cmd")).filter(|s| !s.trim().is_empty()) {
            let want = line.split_whitespace().collect::<Vec<_>>().join(" ");
            checksums += usize::from(want.starts_with("checksum "));
            assert_eq!(lines.next().unwrap(), want, "{name}");
        }
        complete += usize::from(lines.next().is_none());
        cases += 1;
    }
    assert_eq!((cases, complete, checksums), (8, 2, 83));
}
