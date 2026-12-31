// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use crate::{ContainerError, N40_MAGIC, N40_SIM_MAGIC, Result, TARGET_ARCH_NPU40_RB};
use std::{fmt, str::FromStr};

pub const TARGET_ARCH_NPU40U_RB_USB: u32 = 7;

/// An artifact profile. Native USB NPU stick has no native N40 container identity.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum TargetProfile {
    #[default]
    Npu40Rb,
    Npu40uRbUsb,
}

impl TargetProfile {
    pub const fn wire_id(self) -> u32 {
        match self {
            Self::Npu40Rb => TARGET_ARCH_NPU40_RB,
            Self::Npu40uRbUsb => TARGET_ARCH_NPU40U_RB_USB,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Npu40Rb => "npu40-rb",
            Self::Npu40uRbUsb => "npu40u-rb-usb",
        }
    }

    pub fn require(self, wire_id: u32, version: u16) -> Result<()> {
        if !matches!(version, 7 | 8) {
            return Err(ContainerError::UnsupportedVersion(version));
        }
        if wire_id != self.wire_id() {
            return Err(ContainerError::InvalidStructure(format!(
                "target mismatch: {self} requires wire ID {}, found {wire_id}",
                self.wire_id()
            )));
        }
        Ok(())
    }

    /// Identify an artifact before reading or interpreting its variable-length sections.
    pub fn require_prefix(self, bytes: &[u8]) -> Result<()> {
        let prefix = bytes.get(..12).ok_or(ContainerError::UnexpectedEof {
            offset: 0,
            needed: 12,
            remaining: bytes.len(),
        })?;
        let magic = prefix[..4].try_into().unwrap();
        if magic != N40_MAGIC && magic != N40_SIM_MAGIC {
            return Err(ContainerError::InvalidMagic(magic));
        }
        self.require(
            u32::from_le_bytes(prefix[8..12].try_into().unwrap()),
            u16::from_le_bytes(prefix[6..8].try_into().unwrap()),
        )
    }
}

impl fmt::Display for TargetProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for TargetProfile {
    type Err = &'static str;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value {
            "npu40-rb" => Ok(Self::Npu40Rb),
            "npu40u-rb-usb" => Ok(Self::Npu40uRbUsb),
            _ => Err("expected npu40-rb or npu40u-rb-usb"),
        }
    }
}
