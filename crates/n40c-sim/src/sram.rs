// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Per-core local SRAM and per-cluster shared SRAM address-space models.

use std::collections::{BTreeSet, HashMap};

use crate::SimError;
use n40c_isa::npu40u::{AddressSpace, checked_span};

const PAGE_SHIFT: u32 = 12;
const PAGE_SIZE: usize = 1 << PAGE_SHIFT;
const PAGE_MASK: usize = PAGE_SIZE - 1;

// Local core SRAM region bounds.
// Each of the 6 ActSRAM slots (`0A`, `1A`, `2A`, `0B`, `1B`, `2B` at `0x0000_0000 .. 0x0050_0000`,
// stride `0x0010_0000`) is backed by 128 KiB (`0x0002_0000` bytes; total 768 KiB local ActSRAM per core).
pub const LOCAL_ACT_START: u32 = 0x0000_0000;
pub const LOCAL_ACT_END: u32 = 0x0060_0000;
pub const LOCAL_ACT_SLOT_BYTES: u32 = 0x0002_0000;
pub const LOCAL_DUMMY_START: u32 = 0x0060_0000;
pub const LOCAL_DUMMY_END: u32 = 0x0062_0000;
pub const LOCAL_IMEM_START: u32 = 0x0080_0000;
pub const LOCAL_IMEM_END: u32 = 0x0082_0000;
pub const LOCAL_PARAM_START: u32 = 0x0090_0000;
pub const LOCAL_PARAM_END: u32 = 0x0092_0000;
pub const LOCAL_LUT_START: u32 = 0x00a0_0000;
pub const LOCAL_LUT_END: u32 = 0x00b0_0000;
pub const LOCAL_WEIGHT_START: u32 = 0x00b0_0000;
pub const LOCAL_WEIGHT_END: u32 = 0x00b4_0000;

// Cluster Global Core SRAM region bounds (bank = 1)
pub const GLOBAL_IMEM_START: u32 = 0x0880_0000;
pub const GLOBAL_IMEM_END: u32 = 0x0882_0000;
pub const GLOBAL_SCRATCH_START: u32 = 0x08c0_0000;
pub const GLOBAL_SCRATCH_END: u32 = 0x08c2_0000;
pub const CLUSTER_L2_START: u32 = 0x0900_0000;
pub const CLUSTER_L2_END: u32 = 0x0a00_0000;
pub const BCAST_PARAM_START: u32 = 0x0b90_0000;
pub const BCAST_PARAM_END: u32 = 0x0b92_0000;
pub const BCAST_SCRATCH_START: u32 = 0x0bc0_0000;
pub const BCAST_SCRATCH_END: u32 = 0x0bc2_0000;

/// Sparse 4 KiB-paged backing store for SRAM regions.
#[derive(Debug, Clone, Default)]
struct PagedSram {
    pages: HashMap<u32, Box<[u8; PAGE_SIZE]>>,
}

impl PagedSram {
    fn write(&mut self, addr: u32, src: &[u8]) {
        let mut cur = addr;
        let mut off = 0usize;
        while off < src.len() {
            let page_idx = cur >> PAGE_SHIFT;
            let in_page = (cur as usize) & PAGE_MASK;
            let take = (PAGE_SIZE - in_page).min(src.len() - off);
            let page = self
                .pages
                .entry(page_idx)
                .or_insert_with(|| Box::new([0u8; PAGE_SIZE]));
            page[in_page..in_page + take].copy_from_slice(&src[off..off + take]);
            cur = cur.wrapping_add(take as u32);
            off += take;
        }
    }

    fn read(&self, addr: u32, dst: &mut [u8]) {
        let mut cur = addr;
        let mut off = 0usize;
        while off < dst.len() {
            let page_idx = cur >> PAGE_SHIFT;
            let in_page = (cur as usize) & PAGE_MASK;
            let take = (PAGE_SIZE - in_page).min(dst.len() - off);
            if let Some(page) = self.pages.get(&page_idx) {
                dst[off..off + take].copy_from_slice(&page[in_page..in_page + take]);
            } else {
                dst[off..off + take].fill(0);
            }
            cur = cur.wrapping_add(take as u32);
            off += take;
        }
    }
}

/// Validates that `[addr, addr + len)` fits strictly inside a single mapped window.
fn in_any_window(addr: u32, len: usize, windows: &[(u32, u32)]) -> bool {
    let Ok(len_u32) = u32::try_from(len) else {
        return false;
    };
    let Some(end) = addr.checked_add(len_u32) else {
        return false;
    };
    windows.iter().any(|&(s, e)| addr >= s && end <= e)
}

const LOCAL_WINDOWS: [(u32, u32); 11] = [
    (0x0000_0000, LOCAL_ACT_SLOT_BYTES),
    (0x0010_0000, 0x0010_0000 + LOCAL_ACT_SLOT_BYTES),
    (0x0020_0000, 0x0020_0000 + LOCAL_ACT_SLOT_BYTES),
    (0x0030_0000, 0x0030_0000 + LOCAL_ACT_SLOT_BYTES),
    (0x0040_0000, 0x0040_0000 + LOCAL_ACT_SLOT_BYTES),
    (0x0050_0000, 0x0050_0000 + LOCAL_ACT_SLOT_BYTES),
    (LOCAL_DUMMY_START, LOCAL_DUMMY_END),
    (LOCAL_IMEM_START, LOCAL_IMEM_END),
    (LOCAL_PARAM_START, LOCAL_PARAM_END),
    (LOCAL_LUT_START, LOCAL_LUT_END),
    (LOCAL_WEIGHT_START, LOCAL_WEIGHT_END),
];

const CLUSTER_WINDOWS: [(u32, u32); 4] = [
    (GLOBAL_IMEM_START, GLOBAL_IMEM_END),
    (GLOBAL_SCRATCH_START, GLOBAL_SCRATCH_END),
    (CLUSTER_L2_START, CLUSTER_L2_END),
    (BCAST_SCRATCH_START, BCAST_SCRATCH_END),
];

#[derive(Debug, Clone, Default)]
struct Imem {
    generation: u64,
    written: Vec<std::ops::Range<u32>>,
}

impl Imem {
    fn wrote(&mut self, addr: u32, len: usize) {
        if len == 0 {
            return;
        }
        self.generation += 1;
        let mut range = addr..addr + len as u32;
        let first = self.written.partition_point(|r| r.end < range.start);
        let end = self.written.partition_point(|r| r.start <= range.end);
        if let Some(low) = self.written.get(first).filter(|_| first < end) {
            range.start = range.start.min(low.start);
            range.end = range.end.max(self.written[end - 1].end);
        }
        self.written.splice(first..end, [range]);
    }

    fn generation(&self, name: &str, base: u32, pc: u32) -> Result<u64, SimError> {
        if let Some(addr) = base.checked_add(pc)
            && self
                .written
                .iter()
                .any(|r| r.start <= addr && u64::from(addr) + 8 <= u64::from(r.end))
        {
            return Ok(self.generation);
        }
        Err(SimError::InvalidPc {
            core: name.into(),
            pc,
        })
    }
}

/// Modeled local SRAM banks of one PCIe NPU card local compute core (Act, Dummy, IMEM, Param, LUT, Weight).
#[derive(Debug, Clone, Default)]
pub struct LocalSram {
    npu40u: bool,
    store: PagedSram,
    // A masked intermediate is safe only until a real consumer reads it.
    // Track bytes so even a partial overlapping DMA resolves exactly its range.
    unresolved: BTreeSet<u32>,
    imem: Imem,
}

impl LocalSram {
    pub(crate) fn npu40u() -> Self {
        Self {
            npu40u: true,
            ..Self::default()
        }
    }

    fn is_mapped(&self, addr: u32, len: usize) -> bool {
        if !self.npu40u {
            return in_any_window(addr, len, &LOCAL_WINDOWS);
        }
        let Ok(len) = u32::try_from(len) else {
            return false;
        };
        checked_span(AddressSpace::LocalData, addr, 0, len, 1, 0).is_ok()
    }

    /// Write program memory. On USB NPU stick only a transfer that loads code does that: for every
    /// other access the range is reserved.
    pub(crate) fn write_program(
        &mut self,
        core: &str,
        addr: u32,
        src: &[u8],
    ) -> Result<(), SimError> {
        if !self.npu40u {
            return self.write(core, addr, src);
        }
        let len = u32::try_from(src.len()).unwrap_or(u32::MAX);
        if checked_span(AddressSpace::Imem, addr, 0, len, 1, 0).is_err() {
            return Err(SimError::InvalidSramAddress {
                core: core.into(),
                addr,
                len: src.len(),
            });
        }
        self.imem.wrote(addr, src.len());
        self.store.write(addr, src);
        Ok(())
    }

    pub(crate) fn mark_vec_result(&mut self, core: &str, addr: u32) -> Result<(), SimError> {
        if !self.is_mapped(addr, 64) {
            return Err(SimError::InvalidSramAddress {
                core: core.into(),
                addr,
                len: 64,
            });
        }
        self.unresolved.extend(addr..addr + 64);
        Ok(())
    }

    pub fn write(&mut self, core_name: &str, addr: u32, src: &[u8]) -> Result<(), SimError> {
        if !self.is_mapped(addr, src.len()) {
            return Err(SimError::InvalidSramAddress {
                core: core_name.to_string(),
                addr,
                len: src.len(),
            });
        }
        if !self.unresolved.is_empty() {
            let range = addr..addr + src.len() as u32;
            self.unresolved.retain(|a| !range.contains(a));
        }
        if (LOCAL_IMEM_START..LOCAL_IMEM_END).contains(&addr) {
            self.imem.wrote(addr, src.len());
        }
        self.store.write(addr, src);
        Ok(())
    }

    pub fn read(&self, core_name: &str, addr: u32, dst: &mut [u8]) -> Result<(), SimError> {
        if !self.is_mapped(addr, dst.len()) {
            return Err(SimError::InvalidSramAddress {
                core: core_name.to_string(),
                addr,
                len: dst.len(),
            });
        }
        if !self.unresolved.is_empty()
            && let Some(&addr) = self.unresolved.range(addr..addr + dst.len() as u32).next()
        {
            return Err(SimError::UnresolvedVecResult {
                core: core_name.into(),
                addr,
            });
        }
        self.store.read(addr, dst);
        Ok(())
    }

    pub(crate) fn native_imem_generation(&self, name: &str, pc: u32) -> Result<u64, SimError> {
        self.imem.generation(name, LOCAL_IMEM_START, pc)
    }

    pub(crate) fn imem_end_pc(&self) -> u32 {
        self.imem
            .written
            .last()
            .map_or(0, |range| range.end - LOCAL_IMEM_START)
    }

    /// Fetch one 64-bit little-endian instruction from local IMEM (`0x0080_0000 + pc`).
    pub fn fetch_imem_word(&self, core_name: &str, byte_pc: u32) -> Result<[u8; 8], SimError> {
        if !byte_pc.is_multiple_of(8) || byte_pc > LOCAL_IMEM_END - LOCAL_IMEM_START - 8 {
            return Err(SimError::InvalidPc {
                core: core_name.to_string(),
                pc: byte_pc,
            });
        }
        let at = LOCAL_IMEM_START + byte_pc;
        if self.npu40u && checked_span(AddressSpace::Imem, at, 0, 8, 1, 0).is_err() {
            return Err(SimError::InvalidPc {
                core: core_name.into(),
                pc: byte_pc,
            });
        }
        let mut buf = [0u8; 8];
        self.store.read(at, &mut buf);
        Ok(buf)
    }

    /// Load raw bytes into local IMEM at offset `0`.
    pub fn load_imem(&mut self, core_name: &str, bytes: &[u8]) -> Result<(), SimError> {
        self.write_program(core_name, LOCAL_IMEM_START, bytes)
    }
}

/// Refuse any access that touches the cluster L2 window, which is unmapped in this simulator.
fn refuse_l2(core_name: &str, addr: u32, len: usize) -> Result<(), SimError> {
    let end = u64::from(addr) + len as u64;
    if len > 0 && u64::from(addr) < u64::from(CLUSTER_L2_END) && end > u64::from(CLUSTER_L2_START) {
        return Err(SimError::ClusterL2Unresponsive {
            core: core_name.to_string(),
            addr,
            len,
        });
    }
    Ok(())
}

/// Modeled cluster-level SRAM for one PCIe NPU card cluster Global Core (Global IMEM, Scratch, Bcast). The
/// cluster L2 window keeps its address range but every access to it fails (see [`refuse_l2`]).
#[derive(Debug, Clone, Default)]
pub struct ClusterSram {
    store: PagedSram,
    imem: Imem,
}

impl ClusterSram {
    pub fn write(&mut self, core_name: &str, addr: u32, src: &[u8]) -> Result<(), SimError> {
        refuse_l2(core_name, addr, src.len())?;
        if !in_any_window(addr, src.len(), &CLUSTER_WINDOWS) {
            return Err(SimError::InvalidSramAddress {
                core: core_name.to_string(),
                addr,
                len: src.len(),
            });
        }
        if (GLOBAL_IMEM_START..GLOBAL_IMEM_END).contains(&addr) {
            self.imem.wrote(addr, src.len());
        }
        self.store.write(addr, src);
        Ok(())
    }

    pub fn read(&self, core_name: &str, addr: u32, dst: &mut [u8]) -> Result<(), SimError> {
        refuse_l2(core_name, addr, dst.len())?;
        if !in_any_window(addr, dst.len(), &CLUSTER_WINDOWS) {
            return Err(SimError::InvalidSramAddress {
                core: core_name.to_string(),
                addr,
                len: dst.len(),
            });
        }
        self.store.read(addr, dst);
        Ok(())
    }

    pub(crate) fn native_imem_generation(&self, name: &str, pc: u32) -> Result<u64, SimError> {
        self.imem.generation(name, GLOBAL_IMEM_START, pc)
    }

    /// Fetch one 64-bit little-endian instruction from Global IMEM (`0x0880_0000 + pc`).
    pub fn fetch_imem_word(&self, core_name: &str, byte_pc: u32) -> Result<[u8; 8], SimError> {
        if !byte_pc.is_multiple_of(8) || byte_pc > GLOBAL_IMEM_END - GLOBAL_IMEM_START - 8 {
            return Err(SimError::InvalidPc {
                core: core_name.to_string(),
                pc: byte_pc,
            });
        }
        let mut buf = [0u8; 8];
        self.store.read(GLOBAL_IMEM_START + byte_pc, &mut buf);
        Ok(buf)
    }

    /// Load raw bytes into Global IMEM at offset `0`.
    pub fn load_imem(&mut self, core_name: &str, bytes: &[u8]) -> Result<(), SimError> {
        self.write(core_name, GLOBAL_IMEM_START, bytes)
    }

    /// If `addr` targets one of the cluster's 4 local core IMEM apertures
    /// (`0x0080_0000 + (c << 24)` for `c in 0..4`), returns `Some((c, local_addr))`.
    pub fn decode_local_imem_aperture(addr: u32, len: usize) -> Option<(usize, u32)> {
        let core_idx = (addr >> 24) as usize;
        if core_idx >= 4 {
            return None;
        }
        let local_addr = addr & 0x00ff_ffff;
        let len_u32 = u32::try_from(len).ok()?;
        let end = local_addr.checked_add(len_u32)?;
        if local_addr >= LOCAL_IMEM_START && end <= LOCAL_IMEM_END {
            Some((core_idx, local_addr))
        } else {
            None
        }
    }

    /// If `addr` targets the cluster Param SRAM broadcast aperture
    /// (`0x0b90_0000..0x0b92_0000`), returns the corresponding local Param SRAM address
    /// (`0x0090_0000 + offset`) written simultaneously to all 4 local cores in the cluster.
    pub fn decode_bcast_param_aperture(addr: u32, len: usize) -> Option<u32> {
        let len_u32 = u32::try_from(len).ok()?;
        let end = addr.checked_add(len_u32)?;
        if addr >= BCAST_PARAM_START && end <= BCAST_PARAM_END {
            Some(LOCAL_PARAM_START + (addr - BCAST_PARAM_START))
        } else {
            None
        }
    }
}

/// Dedicated USB NPU stick shared memory. DMA checks the complete span before reaching this store.
#[derive(Debug, Default)]
pub(crate) struct Npu40uShared(PagedSram);

impl Npu40uShared {
    pub(crate) fn read(&self, addr: u32, dst: &mut [u8]) {
        self.0.read(addr, dst);
    }

    pub(crate) fn write(&mut self, addr: u32, src: &[u8]) {
        self.0.write(addr, src);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use n40c_isa::SRAM_DONE_DOORBELL;

    #[test]
    fn npu40u_program_memory_is_closed_to_data_accesses() {
        let last = SRAM_DONE_DOORBELL - 64;
        let mut sram = LocalSram::npu40u();
        sram.load_imem("npu40u", &[0x55; 128]).unwrap();
        for addr in [LOCAL_IMEM_START, LOCAL_IMEM_START + 128, last] {
            let mut out = [0; 64];
            assert!(sram.write("npu40u", addr, &[0xaa; 64]).is_err());
            assert!(sram.read("npu40u", addr, &mut out).is_err());
            assert!(sram.mark_vec_result("npu40u", addr).is_err());
        }
        assert_eq!(sram.fetch_imem_word("npu40u", 0).unwrap(), [0x55; 8]);
        sram.write_program("npu40u", last, &[1; 64]).unwrap();
        assert!(sram.write_program("npu40u", last, &[1; 65]).is_err());
        // The PCIe target allows data writes into IMEM.
        let mut npu40 = LocalSram::default();
        npu40
            .write("npu40", LOCAL_IMEM_START + 128, &[1; 64])
            .unwrap();
    }

    #[test]
    fn invalid_pcs_return_errors_at_both_imem_fetchers() {
        let local = LocalSram::default();
        let global = ClusterSram::default();
        for pc in [
            1,
            LOCAL_IMEM_END - LOCAL_IMEM_START,
            u32::MAX - 7 - LOCAL_IMEM_START,
        ] {
            assert!(
                matches!(local.fetch_imem_word("local", pc), Err(SimError::InvalidPc { pc: bad, .. }) if bad == pc)
            );
        }
        for pc in [
            1,
            GLOBAL_IMEM_END - GLOBAL_IMEM_START,
            u32::MAX - 7 - GLOBAL_IMEM_START,
        ] {
            assert!(
                matches!(global.fetch_imem_word("global", pc), Err(SimError::InvalidPc { pc: bad, .. }) if bad == pc)
            );
        }
        assert_eq!(
            local
                .fetch_imem_word("local", LOCAL_IMEM_END - LOCAL_IMEM_START - 8)
                .unwrap(),
            [0; 8]
        );
        assert_eq!(
            global
                .fetch_imem_word("global", GLOBAL_IMEM_END - GLOBAL_IMEM_START - 8)
                .unwrap(),
            [0; 8]
        );
    }
}
