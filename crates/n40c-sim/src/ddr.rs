// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Sparse 4 KiB-paged multi-bank DDR memory model (4 banks / 16 GiB default, up to 8 banks / 32 GiB)
//! and `@RLC` / `@INB` instruction relocation engine.

use std::collections::HashMap;

use n40c_container::{NPU40_DRAM_BASE_ADDR, RlcPatch};

use crate::SimError;

/// Size of one DDR memory bank (4 GiB).
pub const DDR_BANK_BYTES: u64 = 1u64 << 32;
/// Default PCIe NPU card DDR bank count (4 x 4 GiB = 16 GiB).
pub const DEFAULT_DDR_BANKS: usize = 4;
/// Maximum supported PCIe NPU card DDR bank count (8 x 4 GiB = 32 GiB).
pub const MAX_DDR_BANKS: usize = 8;

const PAGE_SHIFT: u32 = 12;
const PAGE_SIZE: usize = 1 << PAGE_SHIFT;
const PAGE_MASK: usize = PAGE_SIZE - 1;

/// Per-bank DDR traffic counters recorded during simulation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DdrBankStats {
    pub read_bytes: u64,
    pub write_bytes: u64,
    pub read_ops: u64,
    pub write_ops: u64,
}

/// Sparse paged model of PCIe NPU card on-card LPDDR4X memory (`0x8_0000_0000 ..`).
///
/// Only touched 4 KiB pages are allocated on the host, enabling multi-bank LLM bundles
/// spanning 16 GiB of physical address space to run with minimal host RAM.
#[derive(Debug, Clone)]
pub struct DdrMemory {
    num_banks: usize,
    /// First usable byte. Above zero only for a grant inside the USB NPU stick bank.
    first_byte: u64,
    byte_limit: u64,
    pages: HashMap<u64, Box<[u8; PAGE_SIZE]>>,
    bank_stats: Vec<DdrBankStats>,
}

impl DdrMemory {
    /// Create a sparse DDR model with `num_banks` 4 GiB banks (`1..=8`).
    pub fn new(num_banks: usize) -> Result<Self, SimError> {
        if num_banks == 0 || num_banks > MAX_DDR_BANKS {
            return Err(SimError::Container(format!(
                "invalid DDR bank count {num_banks} (expected 1..={MAX_DDR_BANKS})"
            )));
        }
        Ok(Self {
            num_banks,
            first_byte: 0,
            byte_limit: num_banks as u64 * DDR_BANK_BYTES,
            pages: HashMap::new(),
            bank_stats: vec![DdrBankStats::default(); num_banks],
        })
    }

    pub(crate) fn npu40u(byte_limit: u64) -> Result<Self, SimError> {
        if byte_limit == 0 || byte_limit > DDR_BANK_BYTES {
            return Err(SimError::Container("invalid USB NPU stick DDR grant size".into()));
        }
        let mut ddr = Self::new(1)?;
        ddr.byte_limit = byte_limit;
        Ok(ddr)
    }

    /// One grant of `bytes` at `offset`. Everything around it belongs to someone else.
    pub(crate) fn npu40u_grant(offset: u64, bytes: u64) -> Result<Self, SimError> {
        let end = offset
            .checked_add(bytes)
            .filter(|_| bytes != 0)
            .ok_or_else(|| SimError::Container("invalid USB NPU stick DDR grant".into()))?;
        let mut ddr = Self::npu40u(end)?;
        ddr.first_byte = offset;
        Ok(ddr)
    }

    pub(crate) fn byte_limit(&self) -> u64 {
        self.byte_limit
    }

    /// Number of configured 4 GiB DDR banks.
    pub fn num_banks(&self) -> usize {
        self.num_banks
    }

    /// Upper exclusive physical DDR address.
    pub fn end_addr(&self) -> u64 {
        NPU40_DRAM_BASE_ADDR + self.byte_limit
    }

    /// Number of host-allocated 4 KiB pages.
    pub fn allocated_pages(&self) -> usize {
        self.pages.len()
    }

    /// Host bytes currently backed by allocated pages.
    pub fn resident_bytes(&self) -> usize {
        self.pages.len() * PAGE_SIZE
    }

    /// Per-bank traffic counters (`0..num_banks`).
    pub fn bank_stats(&self) -> &[DdrBankStats] {
        &self.bank_stats
    }

    /// Reset traffic counters while preserving memory contents (useful between cold and warm runs).
    pub fn reset_stats(&mut self) {
        for s in &mut self.bank_stats {
            *s = DdrBankStats::default();
        }
    }

    fn check_range(&self, addr: u64, len: usize) -> Result<(), SimError> {
        let end = addr
            .checked_add(len as u64)
            .ok_or(SimError::DdrOutOfBounds {
                addr,
                len,
                banks: self.num_banks,
            })?;
        if addr < NPU40_DRAM_BASE_ADDR + self.first_byte || end > self.end_addr() {
            return Err(SimError::DdrOutOfBounds {
                addr,
                len,
                banks: self.num_banks,
            });
        }
        Ok(())
    }

    /// Write bytes to DDR without counting as NPU DMA traffic (used by container loader / host I/O).
    pub fn write_host(&mut self, addr: u64, src: &[u8]) -> Result<(), SimError> {
        self.check_range(addr, src.len())?;
        let mut rel = addr - NPU40_DRAM_BASE_ADDR;
        let mut off = 0usize;
        while off < src.len() {
            let page_idx = rel >> PAGE_SHIFT;
            let in_page = (rel as usize) & PAGE_MASK;
            let take = (PAGE_SIZE - in_page).min(src.len() - off);
            let page = self
                .pages
                .entry(page_idx)
                .or_insert_with(|| Box::new([0u8; PAGE_SIZE]));
            page[in_page..in_page + take].copy_from_slice(&src[off..off + take]);
            rel += take as u64;
            off += take;
        }
        Ok(())
    }

    /// Read bytes from DDR without counting as NPU DMA traffic (used by host output gather).
    pub fn read_host(&self, addr: u64, dst: &mut [u8]) -> Result<(), SimError> {
        self.check_range(addr, dst.len())?;
        let mut rel = addr - NPU40_DRAM_BASE_ADDR;
        let mut off = 0usize;
        while off < dst.len() {
            let page_idx = rel >> PAGE_SHIFT;
            let in_page = (rel as usize) & PAGE_MASK;
            let take = (PAGE_SIZE - in_page).min(dst.len() - off);
            if let Some(page) = self.pages.get(&page_idx) {
                dst[off..off + take].copy_from_slice(&page[in_page..in_page + take]);
            } else {
                dst[off..off + take].fill(0);
            }
            rel += take as u64;
            off += take;
        }
        Ok(())
    }

    /// Read bytes from DDR on behalf of an NPU DMA engine, updating bank statistics.
    pub fn dma_read(&mut self, addr: u64, dst: &mut [u8]) -> Result<(), SimError> {
        self.read_host(addr, dst)?;
        if !dst.is_empty() {
            let bank = ((addr - NPU40_DRAM_BASE_ADDR) >> 32) as usize;
            self.bank_stats[bank].read_bytes += dst.len() as u64;
            self.bank_stats[bank].read_ops += 1;
        }
        Ok(())
    }

    /// Write bytes to DDR on behalf of an NPU DMA engine, updating bank statistics.
    pub fn dma_write(&mut self, addr: u64, src: &[u8]) -> Result<(), SimError> {
        self.write_host(addr, src)?;
        if !src.is_empty() {
            let bank = ((addr - NPU40_DRAM_BASE_ADDR) >> 32) as usize;
            self.bank_stats[bank].write_bytes += src.len() as u64;
            self.bank_stats[bank].write_ops += 1;
        }
        Ok(())
    }
}

/// Apply PCIe NPU card `@RLC` / `@INB` relocations to a 64-bit instruction stream in-place.
///
/// `resolve_base` maps each patch's original `base_addr` to its relocated 36-bit NPU physical DDR address.
/// Patches:
/// - `L0` (`movi_sites`): adds `delta_lo` to `MOVI` (`0x20`) 32-bit `lo` immediate.
/// - `L1` (`dma_load_sites`): adds `bank_delta` to `DMA_XFER` (`0x0C`) `bank_src` (`lo[11:8]`).
/// - `L2` (`dma_store_sites`): adds `bank_delta` to `DMA_XFER` (`0x0C`) `bank_dst` (`lo[3:0]`).
pub fn apply_relocations<F>(
    stream_bytes: &mut [u8],
    patches: &[RlcPatch],
    mut resolve_base: F,
) -> Result<(), SimError>
where
    F: FnMut(u64) -> Option<u64>,
{
    if !stream_bytes.len().is_multiple_of(8) {
        return Err(SimError::Container(format!(
            "instruction stream length {} is not 8-byte aligned",
            stream_bytes.len()
        )));
    }
    let word_count = stream_bytes.len() / 8;

    for patch in patches {
        let Some(new_base) = resolve_base(patch.base_addr) else {
            continue;
        };
        if new_base == patch.base_addr {
            continue;
        }
        let old_bank = (patch.base_addr >> 32) as i64;
        let new_bank = (new_base >> 32) as i64;
        let bank_delta = new_bank - old_bank;
        let old_lo = (patch.base_addr & 0xffff_ffff) as u32;
        let new_lo = (new_base & 0xffff_ffff) as u32;
        let delta_lo = new_lo.wrapping_sub(old_lo);

        for &wi in &patch.movi_sites {
            let idx = wi as usize;
            if idx >= word_count {
                return Err(SimError::Container(format!(
                    "L0 relocation site {idx} out of bounds (words={word_count})"
                )));
            }
            let off = idx * 8;
            let mut inst = n40c_isa::Instruction::from_le_bytes(
                stream_bytes[off..off + 8].try_into().unwrap(),
            );
            inst.lo = inst.lo.wrapping_add(delta_lo);
            stream_bytes[off..off + 8].copy_from_slice(&inst.to_le_bytes());
        }

        if bank_delta != 0 {
            for &wi in &patch.dma_load_sites {
                let idx = wi as usize;
                if idx >= word_count {
                    return Err(SimError::Container(format!(
                        "L1 relocation site {idx} out of bounds (words={word_count})"
                    )));
                }
                let off = idx * 8;
                let mut inst = n40c_isa::Instruction::from_le_bytes(
                    stream_bytes[off..off + 8].try_into().unwrap(),
                );
                let old_bs = ((inst.lo >> 8) & 0xf) as i64;
                let new_bs = old_bs + bank_delta;
                if !(0..=15).contains(&new_bs) {
                    return Err(SimError::Container(format!(
                        "L1 bank relocation overflow at word {idx}: {old_bs} + {bank_delta}"
                    )));
                }
                inst.lo = (inst.lo & !0x0000_0f00) | ((new_bs as u32) << 8);
                stream_bytes[off..off + 8].copy_from_slice(&inst.to_le_bytes());
            }

            for &wi in &patch.dma_store_sites {
                let idx = wi as usize;
                if idx >= word_count {
                    return Err(SimError::Container(format!(
                        "L2 relocation site {idx} out of bounds (words={word_count})"
                    )));
                }
                let off = idx * 8;
                let mut inst = n40c_isa::Instruction::from_le_bytes(
                    stream_bytes[off..off + 8].try_into().unwrap(),
                );
                let old_bd = (inst.lo & 0xf) as i64;
                let new_bd = old_bd + bank_delta;
                if !(0..=15).contains(&new_bd) {
                    return Err(SimError::Container(format!(
                        "L2 bank relocation overflow at word {idx}: {old_bd} + {bank_delta}"
                    )));
                }
                inst.lo = (inst.lo & !0x0000_000f) | (new_bd as u32);
                stream_bytes[off..off + 8].copy_from_slice(&inst.to_le_bytes());
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use n40c_isa::{Instruction, encode_stream};

    #[test]
    fn sparse_multibank_ddr_rw_and_bounds() {
        let mut ddr = DdrMemory::new(4).unwrap();
        let bank3_addr = NPU40_DRAM_BASE_ADDR + 3 * DDR_BANK_BYTES + 0x10_0000;
        let payload = [0x11u8, 0x22, 0x33, 0x44, 0x55];
        ddr.dma_write(bank3_addr, &payload).unwrap();
        let mut back = [0u8; 5];
        ddr.dma_read(bank3_addr, &mut back).unwrap();
        assert_eq!(back, payload);
        assert_eq!(ddr.allocated_pages(), 1);
        assert_eq!(ddr.bank_stats()[3].write_bytes, 5);
        assert_eq!(ddr.bank_stats()[3].read_bytes, 5);

        // Bank 4 must fail on a 4-bank (16 GiB) configuration
        let oob = NPU40_DRAM_BASE_ADDR + 4 * DDR_BANK_BYTES;
        assert!(matches!(
            ddr.dma_read(oob, &mut back),
            Err(SimError::DdrOutOfBounds { .. })
        ));
    }

    #[test]
    fn relocations_patch_movi_and_dma_bank_nibbles() {
        let base = NPU40_DRAM_BASE_ADDR + 0x2000;
        let target = NPU40_DRAM_BASE_ADDR + 2 * DDR_BANK_BYTES + 0x8000;
        let insts = [
            Instruction::movi(26, 0x2040),
            Instruction::dma_load_1d_contig(0, 26, 6, 22),
            Instruction::dma_store_1d_contig(22, 6, 27),
        ];
        let mut bytes = encode_stream(&insts);
        let patch = RlcPatch {
            base_addr: base,
            movi_sites: vec![0],
            dma_load_sites: vec![1],
            dma_store_sites: vec![2],
        };
        apply_relocations(&mut bytes, &[patch], |a| (a == base).then_some(target)).unwrap();
        let dec = n40c_isa::decode_stream(&bytes).unwrap();
        assert_eq!(dec[0].lo, 0x8040);
        assert_eq!((dec[1].lo >> 8) & 0xf, 10); // bank 8 + 2 = 10
        assert_eq!(dec[2].lo & 0xf, 10); // bank 8 + 2 = 10
    }
}
