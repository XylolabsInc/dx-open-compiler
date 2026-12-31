// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Zero-duplication shared weight pool deduplicator across multiple DXNN graphs.

use crate::format::{align_up, sha256_bytes};
use crate::schema::{WeightPoolDesc, WeightSliceRef};
use std::collections::{BTreeSet, HashMap};

/// Default chunk granularity (4 KiB, multiple of 64-byte DX-M1 weight unit).
pub const DEFAULT_CHUNK_SIZE: usize = 4096;

/// Alignment of slices inside the shared weight pool (64-byte DX-M1 DMA unit).
pub const WEIGHT_ALIGN: u64 = 64;

/// Deduplicates packed weight blobs across multiple graphs (`prefill_128`, `prefill_32`,
/// `prefill_8`, `decode_1`, `lm_head`, ...) into one contiguous pool.
///
/// Exact whole-blob matches produce a single `direct_alias = true` slice so the runtime maps
/// all sharing graphs to the same LPDDR5 base address with zero duplication. Partially overlapping
/// weight blobs share identical 4 KiB-aligned chunks on disk while reconstructing byte-exact blobs.
#[derive(Clone, Debug)]
pub struct SharedWeightPool {
    pool_id: u32,
    name: String,
    chunk_size: usize,
    data: Vec<u8>,
    whole_blobs: HashMap<[u8; 32], (u64, u64)>,
    chunks: HashMap<[u8; 32], (u64, u64)>,
    logical_bytes: u64,
    dedup_saved_bytes: u64,
    direct_alias_saved_bytes: u64,
    unique_chunks: usize,
    reused_chunks: usize,
    bitwidths: BTreeSet<u8>,
}

impl SharedWeightPool {
    pub fn new(pool_id: u32, name: impl Into<String>) -> Self {
        Self::with_chunk_size(pool_id, name, DEFAULT_CHUNK_SIZE)
    }

    pub fn with_chunk_size(pool_id: u32, name: impl Into<String>, chunk_size: usize) -> Self {
        let aligned_chunk = (chunk_size.max(WEIGHT_ALIGN as usize) / WEIGHT_ALIGN as usize) * WEIGHT_ALIGN as usize;
        Self {
            pool_id,
            name: name.into(),
            chunk_size: aligned_chunk,
            data: Vec::new(),
            whole_blobs: HashMap::new(),
            chunks: HashMap::new(),
            logical_bytes: 0,
            dedup_saved_bytes: 0,
            direct_alias_saved_bytes: 0,
            unique_chunks: 0,
            reused_chunks: 0,
            bitwidths: BTreeSet::new(),
        }
    }

    pub fn pool_id(&self) -> u32 {
        self.pool_id
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn bytes(&self) -> &[u8] {
        &self.data
    }

    pub(crate) fn into_bytes(self) -> Vec<u8> {
        self.data
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Add one graph's packed weight section to the shared pool and return its slice references.
    pub fn add_weight_blob(&mut self, weight: &[u8], bitwidths: &[u8]) -> Vec<WeightSliceRef> {
        for &b in bitwidths {
            self.bitwidths.insert(b);
        }
        if weight.is_empty() {
            return Vec::new();
        }
        let len = weight.len() as u64;
        self.logical_bytes += len;

        // Tier 1: exact whole-blob match -> zero-copy direct LPDDR5 alias.
        let whole_hash = sha256_bytes(weight);
        if let Some(&(pool_offset, stored_len)) = self.whole_blobs.get(&whole_hash)
            && stored_len == len
        {
            self.dedup_saved_bytes += len;
            self.direct_alias_saved_bytes += len;
            self.reused_chunks += weight.len().div_ceil(self.chunk_size);
            return vec![WeightSliceRef { pool_id: self.pool_id, pool_offset, graph_weight_offset: 0, byte_len: len, direct_alias: true }];
        }

        // Check whether any tile/chunk already exists in the pool.
        let chunk_hashes: Vec<[u8; 32]> = weight.chunks(self.chunk_size).map(sha256_bytes).collect();
        let any_reuse = chunk_hashes
            .iter()
            .zip(weight.chunks(self.chunk_size))
            .any(|(h, c)| self.chunks.get(h).is_some_and(|&(_, sz)| sz == c.len() as u64));

        if !any_reuse {
            // Completely fresh blob: append contiguously at a 64-byte aligned offset so future
            // graphs sharing it get a single direct LPDDR5 alias.
            let base = self.append_aligned(weight);
            self.whole_blobs.insert(whole_hash, (base, len));
            let mut off = 0u64;
            for (h, c) in chunk_hashes.into_iter().zip(weight.chunks(self.chunk_size)) {
                let clen = c.len() as u64;
                self.chunks.entry(h).or_insert((base + off, clen));
                off += clen;
                self.unique_chunks += 1;
            }
            return vec![WeightSliceRef {
                pool_id: self.pool_id,
                pool_offset: base,
                graph_weight_offset: 0,
                byte_len: len,
                direct_alias: true,
            }];
        }

        // Tier 2: chunk-level deduplication with adjacent slice coalescing.
        let mut refs: Vec<WeightSliceRef> = Vec::new();
        let mut graph_off = 0u64;
        for (h, chunk) in chunk_hashes.into_iter().zip(weight.chunks(self.chunk_size)) {
            let clen = chunk.len() as u64;
            let pool_offset = if let Some(&(existing_off, existing_len)) = self.chunks.get(&h)
                && existing_len == clen
            {
                self.dedup_saved_bytes += clen;
                self.reused_chunks += 1;
                existing_off
            } else {
                let off = self.append_aligned(chunk);
                self.chunks.insert(h, (off, clen));
                self.unique_chunks += 1;
                off
            };

            if let Some(prev) = refs.last_mut()
                && prev.pool_offset + prev.byte_len == pool_offset
                && prev.graph_weight_offset + prev.byte_len == graph_off
            {
                prev.byte_len += clen;
            } else {
                refs.push(WeightSliceRef {
                    pool_id: self.pool_id,
                    pool_offset,
                    graph_weight_offset: graph_off,
                    byte_len: clen,
                    direct_alias: false,
                });
            }
            graph_off += clen;
        }

        // If coalescing yielded a single contiguous slice covering the entire blob, mark direct_alias.
        if refs.len() == 1 && refs[0].graph_weight_offset == 0 && refs[0].byte_len == len {
            refs[0].direct_alias = true;
            self.whole_blobs.insert(whole_hash, (refs[0].pool_offset, len));
        }

        refs
    }

    fn append_aligned(&mut self, bytes: &[u8]) -> u64 {
        let aligned = align_up(self.data.len() as u64, WEIGHT_ALIGN) as usize;
        if aligned > self.data.len() {
            self.data.resize(aligned, 0);
        }
        let base = self.data.len() as u64;
        self.data.extend_from_slice(bytes);
        base
    }

    /// Build the manifest descriptor once assigned a `.dxpack` section ID.
    pub fn descriptor(&self, section_id: u32) -> WeightPoolDesc {
        WeightPoolDesc {
            pool_id: self.pool_id,
            name: self.name.clone(),
            section_id,
            total_bytes: self.data.len() as u64,
            logical_bytes: self.logical_bytes,
            dedup_saved_bytes: self.dedup_saved_bytes,
            direct_alias_saved_bytes: self.direct_alias_saved_bytes,
            unique_chunks: self.unique_chunks,
            reused_chunks: self.reused_chunks,
            bitwidths: self.bitwidths.iter().copied().collect(),
        }
    }
}

/// Reassemble one graph's packed weight blob from its [`WeightSliceRef`]s and pool bytes.
pub fn reconstruct_weight_blob(pool_bytes: &[u8], refs: &[WeightSliceRef], expected_len: usize) -> crate::Result<Vec<u8>> {
    reconstruct_weight_blob_from(|_| Some(pool_bytes), refs, expected_len)
}

/// [`reconstruct_weight_blob`] for slices from several pools: `pool` gives the bytes of a pool id.
pub(crate) fn reconstruct_weight_blob_from<'a>(
    pool: impl Fn(u32) -> Option<&'a [u8]>,
    refs: &[WeightSliceRef],
    expected_len: usize,
) -> crate::Result<Vec<u8>> {
    if expected_len == 0 && refs.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = vec![0u8; expected_len];
    let mut written = 0usize;
    for r in refs {
        let pool_bytes = pool(r.pool_id).ok_or_else(|| crate::Error::Format(format!("missing weight pool {}", r.pool_id)))?;
        let p_start = usize::try_from(r.pool_offset).map_err(|_| crate::Error::Format("pool offset overflow".into()))?;
        let g_start = usize::try_from(r.graph_weight_offset).map_err(|_| crate::Error::Format("graph offset overflow".into()))?;
        let len = usize::try_from(r.byte_len).map_err(|_| crate::Error::Format("slice length overflow".into()))?;
        let p_end = p_start.checked_add(len).filter(|&e| e <= pool_bytes.len());
        let g_end = g_start.checked_add(len).filter(|&e| e <= out.len());
        let (Some(p_end), Some(g_end)) = (p_end, g_end) else {
            return Err(crate::Error::Format("weight slice out of pool or graph bounds".into()));
        };
        out[g_start..g_end].copy_from_slice(&pool_bytes[p_start..p_end]);
        written += len;
    }
    if written != expected_len {
        return Err(crate::Error::Format(format!("reconstructed weight size {written} != expected {expected_len}")));
    }
    Ok(out)
}
