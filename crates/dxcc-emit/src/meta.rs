// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Metadata sections: compile_config (one-line JSON), graph_info and rmap_info (two-space indented
//! JSON), as laid out in our reference files.

use dxcc_container::pyjson::{Style, to_string};
use dxcc_target::{MemRegion, TensorLayout};
use serde_json::{Value, json};

/// Identity strings written into the output. The defaults repeat what our reference files carry so
/// that existing runtimes accept the output; nothing in this compiler depends on them.
#[derive(Clone, Debug)]
pub struct Profile {
    pub compile_version: String,
    pub rmap_version: String,
    pub rmap_info_version: String,
    pub opt_level: String,
    pub mode: String,
    pub producer_name: String,
    pub unnamed_node_prefix: String,
    pub vis_ir_version: i64,
    pub vis_opset: i64,
    pub wbit: u32,
    /// Written as an extra `compiler` entry of compile_config when set (runtimes ignore it).
    pub compiler: Option<String>,
}

impl Profile {
    /// The strings our reference files carry (DX-COM 2.5.1).
    pub fn dxcom() -> Profile {
        Profile {
            compile_version: "2.5.1-rc.1".into(),
            rmap_version: "v0.10.6".into(),
            rmap_info_version: "2.5.1-rc.1".into(),
            opt_level: "M-lite".into(),
            mode: "release".into(),
            producer_name: "onnx_frontend_compiler".into(),
            unnamed_node_prefix: "DX_unamed_".into(),
            vis_ir_version: 10,
            vis_opset: 21,
            wbit: 8,
            compiler: None,
        }
    }

    /// This compiler's own identity. `compile_version` must stay a dotted number of at least
    /// 1.18.1: DX-RT parses it that way and refuses older or non-numeric values.
    pub fn own() -> Profile {
        let v = env!("CARGO_PKG_VERSION");
        Profile {
            compile_version: OWN_FORMAT_LEVEL.into(),
            rmap_info_version: format!("dx-open-compiler {v}"),
            opt_level: "dxcc".into(),
            producer_name: "dx-open-compiler".into(),
            unnamed_node_prefix: "dxcc_".into(),
            compiler: Some(format!("dx-open-compiler {v}")),
            ..Profile::dxcom()
        }
    }

    pub fn by_name(name: &str) -> Option<Profile> {
        match name {
            "dxcom" | "dxcom-2.5.1" | "compat-dxcom" => Some(Profile::dxcom()),
            "own" | "dx-open-compiler" => Some(Profile::own()),
            _ => None,
        }
    }
}

/// The DX-COM output level whose file layout we write; used as `compile_version` in our own
/// profile because runtimes compare it numerically.
pub const OWN_FORMAT_LEVEL: &str = "2.5.1";

impl Default for Profile {
    fn default() -> Self {
        Profile::dxcom()
    }
}

pub fn compile_config(input_shapes: &[(&str, &[usize])], calib_num: usize, calib_method: &str, p: &Profile) -> Vec<u8> {
    let mut shapes = serde_json::Map::new();
    for (n, s) in input_shapes {
        shapes.insert(n.to_string(), json!(s));
    }
    let v = json!({
        "input_shapes": shapes,
        "is_dummy_loader": false,
        "dataset_path": null,
        "file_extensions": null,
        "preprocessings": [],
        "compile_version": p.compile_version,
        "calibration": {"num": calib_num, "method": calib_method, "seed": null, "enhanced_scheme": {}, "use_q_pro": false, "wbit": p.wbit},
    });
    let mut v = v;
    if let Some(c) = &p.compiler {
        v["compiler"] = json!(c);
    }
    to_string(&v, Style::Line).into_bytes()
}

pub fn graph_info(inputs: &[&str], outputs: &[&str], graph: &str) -> Vec<u8> {
    let v = json!({
        "offloading": false,
        "inputs": inputs,
        "outputs": outputs,
        "toposort_order": [graph],
        "graphs": [{
            "name": graph,
            "device": "NPU",
            "inputs": inputs.iter().map(|n| json!({"name": n, "owner": null, "users": [graph], "head": true, "tail": false})).collect::<Vec<_>>(),
            "outputs": outputs.iter().map(|n| json!({"name": n, "owner": graph, "users": [], "head": false, "tail": true})).collect::<Vec<_>>(),
            "head": true,
            "tail": true,
        }],
    });
    to_string(&v, Style::Indent2).into_bytes()
}

fn tensor(name: &str, shape: &[usize], t: &TensorLayout) -> Value {
    let (enc, layout, scale, bias) = match t.formatted {
        f if f == dxcc_target::PACKED_RGB => ("UINT8", "PRE_FORMATTER", Value::Null, Value::Null),
        f if f == dxcc_target::PADDED_RGB => ("UINT8", "PRE_IM2COL", Value::Null, Value::Null),
        Some((s, b)) => ("INT8", "FORMATTED", json!(s), json!(b)),
        None => ("FLOAT32", "ALIGNED", Value::Null, Value::Null),
    };
    json!({
        "name": name,
        "dtype": if enc == "UINT8" { "UINT8" } else { "FLOAT32" },
        "shape": shape,
        "name_encoded": t.name_encoded,
        "dtype_encoded": enc,
        "shape_encoded": t.shape_encoded,
        "layout": layout,
        "align_unit": t.align_unit,
        "transpose": t.transpose,
        "scale": scale,
        "bias": bias,
        "memory": {"name": t.region, "offset": 0, "size": t.size, "type": "DRAM"},
    })
}

pub struct RmapInfo<'a> {
    pub npu: &'a str,
    pub mac: u32,
    pub layers: usize,
    pub commands: usize,
    pub memory: &'a [MemRegion],
    pub inputs: Vec<(&'a str, &'a [usize], &'a TensorLayout)>,
    pub outputs: Vec<(&'a str, &'a [usize], &'a TensorLayout)>,
    pub graph: &'a str,
}

pub fn rmap_info(r: &RmapInfo, p: &Profile) -> Vec<u8> {
    let v = json!({
        "version": {"npu": r.npu, "rmap": p.rmap_version, "rmapInfo": p.rmap_info_version, "opt_level": p.opt_level},
        "name": r.graph,
        "mode": p.mode,
        "npu": {"mac": r.mac},
        "size": r.memory.iter().map(|m| m.size).sum::<usize>(),
        "counts": {"layer": r.layers, "cmd": r.commands},
        "memory": r.memory.iter().map(|m| json!({"name": m.name, "offset": 0, "size": m.size, "type": "DRAM"})).collect::<Vec<_>>(),
        "inputs": r.inputs.iter().map(|(n, s, t)| tensor(n, s, t)).collect::<Vec<_>>(),
        "outputs": r.outputs.iter().map(|(n, s, t)| tensor(n, s, t)).collect::<Vec<_>>(),
    });
    to_string(&v, Style::Indent2).into_bytes()
}
