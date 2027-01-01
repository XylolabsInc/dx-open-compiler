// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::{Config, Matrix, activation};
use anyhow::{Context, Result, bail, ensure};
use dxcc::npy;
use dxcc_target::{NpuGraph, m1a_graph};
use serde_json::Value;
use std::path::Path;

struct OwnedRowNorm {
    kind: String,
    gamma: Vec<f32>,
    beta: Option<Vec<f32>>,
    logical_d: usize,
    eps: f32,
}

impl OwnedRowNorm {
    fn as_ref(&self) -> m1a_graph::RowNorm<'_> {
        if self.kind == "layer" {
            m1a_graph::RowNorm::Layer { gamma: &self.gamma, beta: self.beta.as_deref(), eps: self.eps }
        } else {
            m1a_graph::RowNorm::Rms { gamma: &self.gamma, logical_d: self.logical_d, eps: self.eps }
        }
    }
}

fn parse_row_norm(dir: &Path, cfg: &Config, key: &str, default_gamma: &str, default_beta: &str) -> Result<Option<OwnedRowNorm>> {
    let Some(val) = cfg.0.get(key) else { return Ok(None) };
    if val.is_null() || val.as_str() == Some("none") {
        return Ok(None);
    }
    let obj = val.as_object().with_context(|| format!("expected object or null for {key}"))?;
    let kind = obj.get("kind").and_then(Value::as_str).with_context(|| format!("missing {key}.kind"))?;
    ensure!(matches!(kind, "rms" | "layer"), "{key}.kind must be 'rms' or 'layer', got {kind}");
    let default_eps = if kind == "layer" { 1e-6 } else { 1e-5 };
    let eps = obj.get("eps").and_then(Value::as_f64).map_or(default_eps, |v| v as f32);
    ensure!(eps.is_finite() && eps > 0.0, "invalid {key}.eps");
    let gamma_file = obj.get("gamma").and_then(Value::as_str).unwrap_or(default_gamma);
    let g_arr = npy::read(dir.join(gamma_file))?;
    ensure!(g_arr.shape.len() == 1 && g_arr.data.iter().all(|v| v.is_finite()), "expected 1D finite {gamma_file}");
    let logical_d = match obj.get("logical_d") {
        Some(v) => usize::try_from(v.as_u64().with_context(|| format!("invalid {key}.logical_d"))?)?,
        None => g_arr.data.len(),
    };
    let beta = if kind == "layer" {
        match obj.get("beta") {
            Some(Value::Null) => None,
            Some(v) => {
                let bfile = v.as_str().with_context(|| format!("expected string {key}.beta"))?;
                let b_arr = npy::read(dir.join(bfile))?;
                ensure!(b_arr.shape.len() == 1 && b_arr.data.iter().all(|x| x.is_finite()), "expected 1D finite {bfile}");
                Some(b_arr.data)
            }
            None => {
                let p = dir.join(default_beta);
                if p.try_exists()? {
                    let b_arr = npy::read(&p)?;
                    ensure!(b_arr.shape.len() == 1 && b_arr.data.iter().all(|x| x.is_finite()), "expected 1D finite {default_beta}");
                    Some(b_arr.data)
                } else {
                    None
                }
            }
        }
    } else {
        None
    };
    Ok(Some(OwnedRowNorm { kind: kind.into(), gamma: g_arr.data, beta, logical_d, eps }))
}

/// Build any SmolVLA Step A graph (`patch_embed`, `norm_linear`, `linear_residual`,
/// `norm_ffn_residual`, `activation`, `rotary_heads`, `rgb_patch`, or `state_proj`) from
/// `dir/vla_step_a.json` and `.npy` tensors.
pub(crate) fn vla_step_a(dir: &Path) -> Result<NpuGraph> {
    let cfg = Config::read(dir, "vla_step_a.json")?;
    let kind = cfg.0.get("kind").and_then(Value::as_str).context("missing kind in vla_step_a.json")?;
    let usize_field = |key: &str| -> Result<usize> {
        cfg.0
            .get(key)
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .with_context(|| format!("missing or invalid integer {key} in vla_step_a.json"))
    };
    let one_width = || -> Result<u8> {
        Ok(match cfg.0.get("wbits") {
            Some(v) => u8::try_from(v.as_u64().context("expected integer wbits")?)?,
            None => 8,
        })
    };
    let plane_k = cfg.num("plane_k", Some(256.0))?;
    let fast_rsqrt = cfg.flag("fast_rsqrt")?;
    match kind {
        "rgb_patch" => {
            let m = Matrix::read(dir, "")?;
            ensure!(m.cols == 32 * 32 * 3, "rgb_patch expects weights over 32x32x3 input");
            Ok(m1a_graph::vision_packed_rgb_patch_graph(m.rows, m.projection(1.0, 0.0))?)
        }
        "smolvla_camera" => Ok(m1a_graph::vision_step_a::smolvla_camera()?),
        "rgb_frame" => Ok(m1a_graph::vision_step_a::vision_rgb_frame_graph(
            usize_field("height")?,
            usize_field("width")?,
            usize_field("resized_height")?,
        )?),
        "vision_mrope" => Ok(m1a_graph::vision_step_a::vision_mrope_graph(usize_field("width")?)?),
        "activation" => {
            let act = activation(&dir.join("act.npy"))?;
            Ok(m1a_graph::vla_activation_graph(usize_field("width")?, act.as_ref())?)
        }
        "rotary_heads" => Ok(m1a_graph::device_core::rotary_heads_graph(usize_field("width")?, usize_field("heads")?)?),
        "patch_embed" => {
            let m = Matrix::read(dir, "")?;
            let rows = usize_field("rows")?;
            let img_scale = cfg.num("img_scale", Some(2.0 / 255.0))?;
            let img_bias = cfg.num("img_bias", Some(-1.0))?;
            let has_pos = cfg.0.get("has_pos_residual").and_then(Value::as_bool).unwrap_or(true);
            let inv = cfg.num("inv", Some(1.0))?;
            let off = cfg.num("off", Some(0.0))?;
            let one_plane = cfg.flag("one_plane")?;
            Ok(m1a_graph::vla_patch_embed_graph(
                rows,
                m.cols,
                m.rows,
                img_scale,
                img_bias,
                m.projection(inv, off),
                has_pos,
                one_plane,
                plane_k,
                one_width()?,
            )?)
        }
        "norm_linear" => {
            let m = Matrix::read(dir, "")?;
            let rows = usize_field("rows")?;
            let norm_group = if cfg.0.get("norm_group").is_some() { usize_field("norm_group")? } else { m.cols };
            let norm = parse_row_norm(dir, &cfg, "norm", "gamma.npy", "beta.npy")?;
            let inv = cfg.num("inv", Some(1.0))?;
            let off = cfg.num("off", Some(0.0))?;
            let one_plane = cfg.flag("one_plane")?;
            Ok(m1a_graph::vla_grouped_norm_linear_rows_graph(
                rows,
                m.cols,
                m.rows,
                norm_group,
                norm.as_ref().map(OwnedRowNorm::as_ref),
                m.projection(inv, off),
                one_plane,
                plane_k,
                fast_rsqrt,
                one_width()?,
            )?)
        }
        "linear_residual" => {
            let m = Matrix::read(dir, "")?;
            let rows = usize_field("rows")?;
            let trailing = parse_row_norm(dir, &cfg, "trailing_norm", "trailing_gamma.npy", "trailing_beta.npy")?;
            let inv = cfg.num("inv", Some(1.0))?;
            let off = cfg.num("off", Some(0.0))?;
            let one_plane = cfg.flag("one_plane")?;
            Ok(m1a_graph::vla_linear_residual_rows_graph(
                rows,
                m.cols,
                m.rows,
                m.projection(inv, off),
                trailing.as_ref().map(OwnedRowNorm::as_ref),
                one_plane,
                plane_k,
                fast_rsqrt,
                one_width()?,
            )?)
        }
        "norm_ffn_residual" => {
            let up = Matrix::read(dir, "_up")?;
            let down = Matrix::read(dir, "_down")?;
            let rows = usize_field("rows")?;
            let chunk = cfg.0.get("chunk").and_then(Value::as_u64).map(|v| v as usize).unwrap_or(512);
            let gated = cfg.0.get("gated").and_then(Value::as_bool).unwrap_or(true);
            let pre_norm = parse_row_norm(dir, &cfg, "pre_norm", "gamma.npy", "beta.npy")?.context("missing pre_norm")?;
            let trailing = parse_row_norm(dir, &cfg, "trailing_norm", "trailing_gamma.npy", "trailing_beta.npy")?;
            let act_file = cfg.0.get("act").and_then(Value::as_str).unwrap_or("act.npy");
            let act = activation(&dir.join(act_file))?;
            let inv_in = cfg.num("inv_in", Some(1.0))?;
            let inv_down = cfg.num("inv_down", Some(1.0))?;
            let one_plane_in = cfg.flag("one_plane_in")?;
            let one_plane_down = cfg.flag("one_plane_down")?;
            let wbits = match cfg.0.get("wbits") {
                None | Some(Value::Null) => [8, 8],
                Some(Value::Number(n)) => {
                    let b = u8::try_from(n.as_u64().context("invalid wbits")?)?;
                    [b, b]
                }
                Some(Value::Array(arr)) if arr.len() == 2 => [
                    u8::try_from(arr[0].as_u64().context("invalid wbits[0]")?)?,
                    u8::try_from(arr[1].as_u64().context("invalid wbits[1]")?)?,
                ],
                _ => bail!("expected wbits as integer or [w_up, w_down]"),
            };
            Ok(m1a_graph::vla_norm_ffn_residual_rows_graph(&m1a_graph::VlaFfnRows {
                d_pad: down.rows,
                f: down.cols,
                rows,
                chunk,
                pre_norm: pre_norm.as_ref(),
                trailing_norm: trailing.as_ref().map(OwnedRowNorm::as_ref),
                gated,
                act: act.as_ref(),
                plane_k,
                inv_in,
                inv_down,
                q_up: &up.q,
                s_up: &up.s,
                b_up: up.b.as_deref(),
                q_down: &down.q,
                s_down: &down.s,
                b_down: down.b.as_deref(),
                one_plane_in,
                one_plane_down,
                fast_rsqrt,
                wbits,
            })?)
        }
        "state_proj" => {
            let m = Matrix::read(dir, "")?;
            let mean = npy::read(dir.join("mean.npy"))?.data;
            let divisor = npy::read(dir.join("divisor.npy"))?.data;
            let inv = cfg.num("inv", Some(1.0))?;
            let off = cfg.num("off", Some(0.0))?;
            let one_plane = cfg.flag("one_plane")?;
            Ok(m1a_graph::vla_state_proj_graph(m.cols, m.rows, &mean, &divisor, m.projection(inv, off), one_plane, plane_k, one_width()?)?)
        }
        _ => bail!("unknown vla_step_a kind {kind:?}"),
    }
}
