// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Capture the functional VM's native stream for device-only timing replay.

pub(crate) mod decode;
pub mod trace;

pub use decode::{Control, Dependency, Op, Region, Register};
pub use trace::{
    Access, CoreId, CoreTrace, Dispatch, NativeTrace, Owner, Space, Span, Step, StepId, Work,
    capture,
};
pub mod calibration;
mod cost;
mod error;
mod fabric;
mod hazard;
mod pack;
mod report;
mod scheduler;
mod scoreboard;

pub type Tick = u64;
pub use calibration::{Calibration, CompletionModel, HazardMode, Platform, load};
pub use error::TimingError;
pub use hazard::{Conflict, HazardKind, OrderGap};
pub use pack::{PackDispatchEstimate, PackDispatchProfile};
pub use report::{CoreReport, DeviceReport, EventReport, Stall, WaitGraph, write_perfetto};
pub use scheduler::{replay, unordered};
pub use scoreboard::{
    CreditLeftover, Grant, MissingCredits, PendingDependency, RegionRecord, Unit,
};

#[cfg(test)]
mod tests;

/// Reject Multi-only containers before the functional VM attempts mode selection.
pub fn check_container_mode(n40: &n40c_container::N40File) -> Result<(), TimingError> {
    if let Some(bundle) = n40.bundles.first() {
        let mut modes = bundle.cores.iter().map(|c| c.mode_mask & 15).peekable();
        if modes.peek().is_some() && modes.all(|m| m == 1) {
            return Err(TimingError::UnsupportedMode("Multi"));
        }
    }
    Ok(())
}
