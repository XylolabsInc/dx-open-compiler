// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use thiserror::Error;

use super::report::WaitGraph;

#[derive(Debug, Error)]
pub enum TimingError {
    #[error("invalid cycle calibration ({0})")]
    Calibration(String),
    #[error("cycle timing does not support execution mode {0}")]
    UnsupportedMode(&'static str),
    #[error("cycle timing configuration is unsupported ({0})")]
    Unsupported(String),
    #[error("cycle replay lost trace consistency ({0})")]
    Trace(String),
    #[error("cycle replay overflow ({0})")]
    Overflow(&'static str),
    #[error("cycle replay deadlock\n{0}")]
    Deadlock(Box<WaitGraph>),
    #[error(
        "joint MAC stage mapping deadlocks, while the token-only diagnostic drains
{0}"
    )]
    MacMapping(Box<WaitGraph>),
    #[error("unverified memory ordering ({0})")]
    Unverified(Box<super::hazard::Conflict>),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}
