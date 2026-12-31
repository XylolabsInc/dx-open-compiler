// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use super::{AttrValue, DTYPE_FLOAT, OnnxModel, OnnxNode, OnnxValueInfo};
use std::collections::{HashMap, HashSet};

/// Explicitly cut a YOLOv8 detection graph at the six pre-DFL convolutions.
/// Follow edges rather than relying on producer-specific node or tensor names.
pub fn select_yolo_heads(model: &mut OnnxModel) -> Result<(), String> {
    let producers: HashMap<_, _> = model
        .nodes
        .iter()
        .flat_map(|n| n.outputs.iter().map(move |s| (s.as_str(), n)))
        .collect();
    let axis = |n: &OnnxNode, a| matches!(n.attrs.get("axis"),Some(AttrValue::Int(v)) if *v==a);
    let find = |name: &str, kind: &str| producers.get(name).copied().filter(|n| n.op_type == kind);
    let mut matches = Vec::new();
    for split in &model.nodes {
        if split.op_type != "Split"
            || split.inputs.len() != 2
            || split.outputs.len() != 2
            || !axis(split, 1)
            || !model
                .initializers
                .get(&split.inputs[1])
                .is_some_and(|s| s.i64_data == [64, 80])
        {
            continue;
        }
        let Some(cat) = find(&split.inputs[0], "Concat") else {
            continue;
        };
        if cat.inputs.len() != 3 || !axis(cat, 2) {
            continue;
        }
        let mut heads = Vec::new();
        for flattened in &cat.inputs {
            let Some(pair) = find(flattened, "Reshape")
                .and_then(|r| r.inputs.first())
                .and_then(|s| find(s, "Concat"))
            else {
                break;
            };
            if pair.inputs.len() != 2 || !axis(pair, 1) {
                break;
            }
            for (s, c) in pair.inputs.iter().zip([64, 80]) {
                let Some(w) = find(s, "Conv")
                    .and_then(|n| n.inputs.get(1))
                    .and_then(|s| model.initializers.get(s))
                else {
                    break;
                };
                if w.dims.first() != Some(&c) {
                    break;
                }
                heads.push(OnnxValueInfo {
                    name: s.clone(),
                    dims: vec![1, c as i64, -1, -1],
                    elem_type: DTYPE_FLOAT,
                });
            }
        }
        if heads.len() == 6 {
            matches.push(heads);
        }
    }
    if matches.len() != 1 {
        return Err("expected one YOLOv8 pyramid with three pairs of 64/80 channel heads".into());
    }
    model.outputs = matches.pop().unwrap();
    let mut live: HashSet<_> = model.outputs.iter().map(|v| v.name.clone()).collect();
    for node in model.nodes.iter().rev() {
        if node.outputs.iter().any(|s| live.contains(s)) {
            live.extend(node.inputs.iter().cloned());
        }
    }
    model
        .nodes
        .retain(|n| n.outputs.iter().any(|s| live.contains(s)));
    model.initializers.retain(|s, _| live.contains(s));
    Ok(())
}
