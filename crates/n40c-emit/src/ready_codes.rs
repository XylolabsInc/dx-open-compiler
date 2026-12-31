// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! File coverage for externally solved static projections and expert banks.

use std::collections::HashSet;
use std::ffi::OsStr;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use crate::qwen4_moe::load_qwen4_ready_static;
use crate::{CompileLlmOptions, EmitError, LlamaCalibData, Result};
use n40c_quant::QuantizedWeight;

pub const QWEN4_CODES_ENV: &str = "QWEN4_CODES";
const STRICT_ENV: &str = "QWEN4_CODES_STRICT";

fn strict_from_value(value: Option<&OsStr>) -> bool {
    value != Some(OsStr::new("0"))
}

pub fn strict_from_env() -> bool {
    strict_from_value(std::env::var_os(STRICT_ENV).as_deref())
}

pub fn check_directory(dir: &Path) -> Result<()> {
    match std::fs::metadata(dir) {
        Ok(meta) if meta.is_dir() => Ok(()),
        Ok(_) => Err(EmitError::Other(format!(
            "ready-code path '{}' is not a directory",
            dir.display()
        ))),
        Err(e) if e.kind() == ErrorKind::NotFound => Err(EmitError::Other(format!(
            "ready-code directory '{}' does not exist",
            dir.display()
        ))),
        Err(e) => Err(EmitError::Other(format!(
            "checking ready-code directory '{}': {e}",
            dir.display()
        ))),
    }
}

pub(crate) fn has_static_out_scale(calib: &LlamaCalibData, name: &str, rows: usize) -> bool {
    calib
        .out_scales
        .get(name)
        .is_some_and(|v| v.len() == 1 || v.len() == rows)
}

pub(crate) fn has_split_out_scales(
    calib: &LlamaCalibData,
    layer: usize,
    parts: &[(&str, usize)],
) -> bool {
    parts.iter().all(|(role, rows)| {
        calib
            .out_scales
            .get(&format!("layer_{layer:02}_{role}"))
            .is_some_and(|v| v.len() == *rows)
    })
}

pub struct ReadyCodes<'a> {
    dir: Option<&'a Path>,
    missing_static: HashSet<String>,
    missing_banks: HashSet<(usize, &'static str)>,
}

impl<'a> ReadyCodes<'a> {
    pub(crate) fn check(
        dir: Option<&'a Path>,
        static_names: impl IntoIterator<Item = String>,
        moe_layers: impl IntoIterator<Item = usize>,
        strict: bool,
    ) -> Result<Self> {
        let mut codes = Self {
            dir,
            missing_static: HashSet::new(),
            missing_banks: HashSet::new(),
        };
        let Some(dir) = dir else {
            return Ok(codes);
        };
        check_directory(dir)?;

        let mut first_missing: Option<PathBuf> = None;
        let mut missing_files = 0;
        let mut check_pair = |dir: &Path, name: &str| -> Result<bool> {
            let mut complete = true;
            for ext in ["json", "q"] {
                let path = dir.join(format!("{name}.{ext}"));
                if !path.try_exists().map_err(|e| {
                    EmitError::Other(format!(
                        "checking ready-code file '{}': {e}",
                        path.display()
                    ))
                })? {
                    first_missing.get_or_insert(path);
                    missing_files += 1;
                    complete = false;
                }
            }
            Ok(complete)
        };
        let static_dir = dir.join("static");
        for name in static_names {
            if !check_pair(&static_dir, &name)? {
                codes.missing_static.insert(name);
            }
        }
        for l in moe_layers {
            for tag in ["gate_up", "down"] {
                if !check_pair(dir, &format!("layer_{l:02}_{tag}"))? {
                    codes.missing_banks.insert((l, tag));
                }
            }
        }
        if strict && let Some(path) = first_missing {
            return Err(EmitError::Other(format!(
                "{missing_files} required ready-code file(s) missing, first '{}'. Supply the missing files or set {STRICT_ENV}=0 to allow quantizing from the checkpoint",
                path.display()
            )));
        }
        Ok(codes)
    }

    pub fn is_complete(&self) -> bool {
        self.dir.is_some() && self.missing_static.is_empty() && self.missing_banks.is_empty()
    }

    pub(crate) fn dir(&self) -> Option<&'a Path> {
        self.dir
    }

    pub(crate) fn static_dir(&self, name: &str) -> Option<&'a Path> {
        self.dir.filter(|_| !self.missing_static.contains(name))
    }

    pub(crate) fn load_static(
        &self,
        name: &str,
        oc: usize,
        ic: usize,
        bits: u8,
    ) -> Result<Option<(QuantizedWeight, f32)>> {
        self.static_dir(name)
            .map(|dir| {
                load_qwen4_ready_static(dir, name, oc, ic, bits)?.ok_or_else(|| {
                    EmitError::Other(format!(
                        "{name}: ready codes disappeared from '{}'",
                        dir.display()
                    ))
                })
            })
            .transpose()
    }

    pub(crate) fn bank_dir(&self, l: usize, tag: &'static str) -> Option<&'a Path> {
        self.dir.filter(|_| !self.missing_banks.contains(&(l, tag)))
    }

    pub(crate) fn require_fallback_out_scale(
        &self,
        opts: &CompileLlmOptions,
        role: &str,
        piece: impl std::fmt::Display,
        has_scale: impl FnOnce() -> bool,
    ) -> Result<()> {
        let (input, output) = opts.effective_act_bits_for(role);
        if self.dir.is_some()
            && !opts.allow_uncalibrated_a16
            && (input == 16 || output == 16)
            && !has_scale()
        {
            return Err(EmitError::Other(format!(
                "'{piece}' (role '{role}', A{input}->O{output}) has no calibrated output scale. Provide `--calib-tokens-file <path>`, complete the ready-code folder, or pass `--allow-uncalibrated-a16`"
            )));
        }
        Ok(())
    }

    pub(crate) fn require_fallback_bank_out_scales(
        &self,
        opts: &CompileLlmOptions,
        calib: Option<&LlamaCalibData>,
        layer: usize,
        tag: &str,
        rows: usize,
        num_experts: usize,
    ) -> Result<()> {
        let role = if tag == "gate_up" {
            "moe_gate_up_proj"
        } else {
            "moe_down_proj"
        };
        self.require_fallback_out_scale(opts, role, format_args!("layer_{layer:02}_{tag}"), || {
            calib.is_some_and(|c| {
                (0..num_experts).any(|eid| {
                    c.out_scales
                        .get(&format!("layer_{layer:02}_moe_e{eid:03}_{tag}"))
                        .is_some_and(|v| v.len() == rows)
                })
            })
        })
    }

    pub(crate) fn report_fallbacks(&self) {
        if !self.missing_static.is_empty() || !self.missing_banks.is_empty() {
            eprintln!(
                "warning: {STRICT_ENV}=0, n40c quantized {} static projection(s) and {} expert bank(s) from the checkpoint",
                self.missing_static.len(),
                self.missing_banks.len()
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ready_codes_strict_unless_value_is_zero() {
        for value in [None, Some(""), Some("1"), Some("false"), Some("00")] {
            assert!(strict_from_value(value.map(OsStr::new)));
        }
        assert!(!strict_from_value(Some(OsStr::new("0"))));
    }
}
