// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! CLI handlers for `dxcc probe-p2` (generate and verify DX-M1 Phase-2 Wave-1 ISA micro-probes).

use anyhow::{Context, Result, bail};
use dxcc_command::decode;
use dxcc_container::Dxnn;
use dxcc_emit::{LayerMeta, Profile, assemble};
use dxcc_pack::{hex_digest, sha256_bytes};
use dxcc_target::m1a_check::{self, Regions};
use dxcc_target::m1a_probe::{ProbeCase, VerifyReport, fp32_to_le_bytes, precheck_probe, regions_of, verify_output, wave1_probes};
use serde_json::{Value, json};
use std::path::Path;

fn matches_filter(p: &ProbeCase, only: Option<&str>) -> bool {
    let Some(raw) = only else { return true };
    let tokens: Vec<&str> = raw.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
    if tokens.is_empty() {
        return true;
    }
    tokens.iter().any(|tok| {
        p.name.contains(tok)
            || p.probe_id.eq_ignore_ascii_case(tok)
            || p.batch.eq_ignore_ascii_case(tok)
            || p.risk.eq_ignore_ascii_case(tok)
    })
}

fn assemble_and_verify_container(p: &ProbeCase, prof: &Profile) -> Result<Vec<u8>> {
    let tg = dxcc_target::by_name("M1A").context("M1A target missing")?;
    let op_type = if p.input_shape.len() == 4 { "Conv" } else { "Gemm" };
    let meta = LayerMeta {
        input_name: "x".into(),
        output_name: "y".into(),
        input_shape: p.input_shape.clone(),
        output_shape: p.output_shape.clone(),
        op_type: op_type.into(),
        node_name: p.name.clone(),
        node_inputs: vec!["x".into()],
        attrs: Default::default(),
        calib_num: 0,
        calib_method: "minmax".into(),
    };
    let mut dx = assemble(tg.as_ref(), &meta, &p.graph, prof);
    let bytes = dx.to_bytes();

    // Round-trip the serialized DXNN container and run hardware safety pre-gates on the read-back stream.
    let back = Dxnn::from_bytes(&bytes).with_context(|| format!("{}: container round-trip failed", p.name))?;
    let npu = tg.npu_name();
    let rmap = back.section(&["compiled_data", npu, dxcc_emit::GRAPH, "rmap"]).with_context(|| format!("{}: missing rmap", p.name))?;
    let weight =
        back.section(&["compiled_data", npu, dxcc_emit::GRAPH, "weight"]).with_context(|| format!("{}: missing weight", p.name))?;
    let info_raw =
        back.section(&["compiled_data", npu, dxcc_emit::GRAPH, "rmap_info"]).with_context(|| format!("{}: missing rmap_info", p.name))?;
    let info: Value = serde_json::from_slice(info_raw).with_context(|| format!("{}: invalid rmap_info JSON", p.name))?;

    if weight.is_empty() || !weight.len().is_multiple_of(64) {
        bail!("{}: weight section {} bytes must be non-empty and 64-byte aligned", p.name, weight.len());
    }
    let cmds = decode(rmap).with_context(|| format!("{}: rmap decode failed", p.name))?;
    let expected_regions = regions_of(&p.graph);
    let mut info_regions = Regions::default();
    if let Some(mems) = info.get("memory").and_then(Value::as_array) {
        for m in mems {
            let sz = m.get("size").and_then(Value::as_u64).unwrap_or(0);
            match m.get("name").and_then(Value::as_str).unwrap_or("") {
                "WEIGHT" => info_regions.weight = sz,
                "INPUT" => info_regions.input = sz,
                "OUTPUT" => info_regions.output = sz,
                _ => {}
            }
        }
    }
    if (info_regions.weight, info_regions.input, info_regions.output)
        != (expected_regions.weight, expected_regions.input, expected_regions.output)
    {
        bail!("{}: rmap_info memory regions disagree with NpuGraph", p.name);
    }

    let pre = precheck_probe(&cmds, &info_regions);
    if !pre.is_empty() {
        bail!("{}: safety precheck failed:\n{}", p.name, pre.join("\n"));
    }
    if p.standard_valid {
        let issues = m1a_check::check(&cmds, &info_regions);
        if !issues.is_empty() {
            bail!("{}: m1a_check failed:\n{}", p.name, issues.join("\n"));
        }
    }
    Ok(bytes)
}

/// Generate `.dxnn` files, `.inputs/x_0.bin`, `.expected.bin`, and `manifest.json` in `out_dir`.
pub fn generate(out_dir: &Path, profile: &str, only: Option<&str>) -> Result<usize> {
    let prof = Profile::by_name(profile).with_context(|| format!("unknown profile {profile}"))?;
    let all = wave1_probes().context("building Phase-2 Wave-1 probe suite")?;
    let selected: Vec<&ProbeCase> = all.iter().filter(|p| p.batch == "sentinel" || matches_filter(p, only)).collect();
    if selected.is_empty() || (only.is_some() && selected.iter().all(|p| p.batch == "sentinel")) {
        bail!("no probes matched filter {:?}", only);
    }

    std::fs::create_dir_all(out_dir).with_context(|| format!("creating {}", out_dir.display()))?;
    let mut manifest_entries = Vec::with_capacity(selected.len());

    for p in &selected {
        let dxnn_bytes = assemble_and_verify_container(p, &prof)?;
        let digest = hex_digest(&sha256_bytes(&dxnn_bytes));
        let dxnn_path = out_dir.join(format!("{}.dxnn", p.name));
        let in_dir = out_dir.join(format!("{}.inputs", p.name));
        let in_path = in_dir.join("x_0.bin");
        let exp_path = out_dir.join(format!("{}.expected.bin", p.name));

        std::fs::create_dir_all(&in_dir).with_context(|| format!("creating {}", in_dir.display()))?;
        std::fs::write(&dxnn_path, &dxnn_bytes).with_context(|| format!("writing {}", dxnn_path.display()))?;
        std::fs::write(&in_path, fp32_to_le_bytes(&p.input_f32)).with_context(|| format!("writing {}", in_path.display()))?;
        std::fs::write(&exp_path, fp32_to_le_bytes(&p.expected_f32)).with_context(|| format!("writing {}", exp_path.display()))?;

        manifest_entries.push(json!({
            "name": p.name,
            "probe_id": p.probe_id,
            "batch": p.batch,
            "risk": p.risk,
            "standard_valid": p.standard_valid,
            "description": p.description,
            "commands": p.graph.commands,
            "dxnn_bytes": dxnn_bytes.len(),
            "sha256": digest,
            "input_shape": p.input_shape,
            "output_shape": p.output_shape,
            "input_bytes": p.input_f32.len() * 4,
            "output_bytes": p.expected_f32.len() * 4,
            "tol": p.tol,
            "active_indices": p.active_indices,
            "alternatives": p.alternatives.iter().map(|h| h.label.as_str()).collect::<Vec<_>>(),
        }));
    }

    let manifest = json!({
        "version": 1,
        "suite": "dx-m1-isa-phase2-wave1",
        "sentinel": "known_good",
        "profile": profile,
        "count": manifest_entries.len(),
        "probes": manifest_entries,
    });
    let manifest_path = out_dir.join("manifest.json");
    std::fs::write(&manifest_path, serde_json::to_vec_pretty(&manifest)?)
        .with_context(|| format!("writing {}", manifest_path.display()))?;

    println!("generated {} Phase-2 Wave-1 probes (sentinel=known_good, profile={profile}) -> {}", selected.len(), out_dir.display());
    Ok(selected.len())
}

fn status_of(r: &VerifyReport) -> String {
    if r.size_error.is_some() {
        "SIZE_ERR".into()
    } else if r.bit_exact {
        "EXACT".into()
    } else if r.within_tol {
        "PASS".into()
    } else if let Some(lbl) = &r.matched_hypothesis {
        format!("HYP:{lbl}")
    } else {
        "MISMATCH".into()
    }
}

/// Verify `<name>.out/y_0.bin` (or `<name>.expected.bin` under `self_test`) against the golden reference.
pub fn verify(probe_dir: &Path, only: Option<&str>, self_test: bool, json_out: Option<&Path>) -> Result<()> {
    let all = wave1_probes().context("building Phase-2 Wave-1 probe suite")?;
    let selected: Vec<&ProbeCase> = all.iter().filter(|p| matches_filter(p, only)).collect();
    if selected.is_empty() {
        bail!("no probes matched filter {:?}", only);
    }

    let (mut exact, mut pass, mut hyp, mut mismatch, mut missing, mut size_err) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let mut rows = Vec::with_capacity(selected.len());

    println!("{:<30} {:<10} {:<8} {:<26} {:>11} {:>10}", "PROBE", "ID", "BATCH", "STATUS", "MAX_ERR", "COS");
    for p in &selected {
        let out_path = if self_test {
            probe_dir.join(format!("{}.expected.bin", p.name))
        } else {
            probe_dir.join(format!("{}.out", p.name)).join("y_0.bin")
        };
        if !out_path.exists() {
            missing += 1;
            println!("{:<30} {:<10} {:<8} {:<26} {:>11} {:>10}", p.name, p.probe_id, p.batch, "MISSING", "-", "-");
            rows.push(json!({
                "name": p.name,
                "probe_id": p.probe_id,
                "batch": p.batch,
                "status": "MISSING",
                "path": out_path.display().to_string(),
            }));
            continue;
        }
        let bytes = std::fs::read(&out_path).with_context(|| format!("reading {}", out_path.display()))?;
        let rep = verify_output(p, &bytes);
        let st = status_of(&rep);
        if rep.size_error.is_some() {
            size_err += 1;
        } else if rep.bit_exact {
            exact += 1;
        } else if rep.within_tol {
            pass += 1;
        } else if rep.matched_hypothesis.is_some() {
            hyp += 1;
        } else {
            mismatch += 1;
        }
        println!("{:<30} {:<10} {:<8} {:<26} {:>11.3e} {:>10.6}", p.name, p.probe_id, p.batch, st, rep.max_abs_err, rep.cosine);
        if !rep.bit_exact && !rep.within_tol {
            if let Some(err) = &rep.size_error {
                println!("  size_error: {err}");
            } else {
                let n = rep.actual_head.len().min(rep.expected_head.len()).min(8);
                println!("  actual[..{n}]  : {:?}", &rep.actual_head[..n]);
                println!("  expected[..{n}]: {:?}", &rep.expected_head[..n]);
            }
        }
        rows.push(json!({
            "name": rep.name,
            "probe_id": rep.probe_id,
            "batch": p.batch,
            "status": st,
            "count": rep.count,
            "bit_exact": rep.bit_exact,
            "within_tol": rep.within_tol,
            "max_abs_err": rep.max_abs_err,
            "cosine": rep.cosine,
            "matched_hypothesis": rep.matched_hypothesis,
            "actual_head": rep.actual_head,
            "expected_head": rep.expected_head,
            "size_error": rep.size_error,
        }));
    }

    println!(
        "summary: total={} exact={exact} pass={pass} hyp={hyp} mismatch={mismatch} missing={missing} size_err={size_err}",
        selected.len()
    );

    if let Some(path) = json_out {
        let report = json!({
            "suite": "dx-m1-isa-phase2-wave1",
            "self_test": self_test,
            "summary": {
                "total": selected.len(),
                "exact": exact,
                "pass": pass,
                "hyp": hyp,
                "mismatch": mismatch,
                "missing": missing,
                "size_err": size_err,
            },
            "results": rows,
        });
        std::fs::write(path, serde_json::to_vec_pretty(&report)?).with_context(|| format!("writing {}", path.display()))?;
    }

    if self_test && (exact != selected.len() || missing > 0 || size_err > 0) {
        bail!("self-test failed: expected all {} probes EXACT", selected.len());
    }
    if size_err > 0 {
        bail!("{size_err} probe outputs had invalid byte length");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generate_and_self_test_roundtrip() {
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("dxcc-probe-p2-test-{}-{stamp}", std::process::id()));
        let count = generate(&dir, "own", None).unwrap();
        assert_eq!(count, 35);
        assert!(dir.join("manifest.json").exists());
        assert!(dir.join("known_good.dxnn").exists());
        let report_path = dir.join("self_test.json");
        verify(&dir, None, true, Some(&report_path)).unwrap();
        let v: Value = serde_json::from_slice(&std::fs::read(&report_path).unwrap()).unwrap();
        assert_eq!(v["summary"]["exact"].as_u64(), Some(35));
        assert_eq!(v["summary"]["mismatch"].as_u64(), Some(0));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
