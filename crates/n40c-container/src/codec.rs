// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Byte-exact `.n40` v7/v8 binary parser, serializer, and integrity verifier.

use std::borrow::Cow;
use std::io;

use crate::error::{ContainerError, Result};
use crate::types::*;

/// Bytes that [`N40File::read_programs`] asks for at once.
const WINDOW: usize = 256 * 1024;

type ReadAt<'a> = &'a mut dyn FnMut(usize, usize) -> io::Result<Vec<u8>>;

enum Source<'a> {
    Slice(&'a [u8]),
    /// Read on demand, without the data of the projections.
    Programs {
        read: ReadAt<'a>,
        len: usize,
        window: Vec<u8>,
        start: usize,
    },
}

struct Reader<'a> {
    source: Source<'a>,
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(source: Source<'a>) -> Self {
        Self { source, pos: 0 }
    }

    fn remaining(&self) -> usize {
        let len = match &self.source {
            Source::Slice(raw) => raw.len(),
            Source::Programs { len, .. } => *len,
        };
        len.saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<Cow<'a, [u8]>> {
        self.need(n)?;
        let pos = self.pos;
        self.pos += n;
        match &mut self.source {
            Source::Slice(raw) => Ok(Cow::Borrowed(&raw[pos..pos + n])),
            Source::Programs {
                read,
                len,
                window,
                start,
            } => {
                if pos < *start || pos + n > *start + window.len() {
                    *window = read(pos, n.max(WINDOW).min(*len - pos))?;
                    *start = pos;
                }
                window
                    .get(pos - *start..pos - *start + n)
                    .map(|bytes| Cow::Owned(bytes.to_vec()))
                    .ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof).into())
            }
        }
    }

    fn need(&self, n: usize) -> Result<()> {
        let rem = self.remaining();
        if rem < n {
            return Err(ContainerError::UnexpectedEof {
                offset: self.pos,
                needed: n,
                remaining: rem,
            });
        }
        Ok(())
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn i8(&mut self) -> Result<i8> {
        Ok(self.u8()? as i8)
    }

    fn u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn i16(&mut self) -> Result<i16> {
        let b = self.take(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i32(&mut self) -> Result<i32> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes(b[..].try_into().expect("8 bytes")))
    }

    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }

    fn peek_u32(&mut self) -> Result<u32> {
        let pos = self.pos;
        let value = self.u32();
        self.pos = pos;
        value
    }

    fn expect_tag(&mut self, expected: &[u8; 4]) -> Result<()> {
        let start = self.pos;
        let b = self.take(4)?;
        let found = [b[0], b[1], b[2], b[3]];
        if &found != expected {
            return Err(ContainerError::InvalidTag {
                offset: start,
                expected: *expected,
                found,
            });
        }
        Ok(())
    }

    fn expect_sentinel(&mut self) -> Result<()> {
        let start = self.pos;
        let found = self.u32()?;
        if found != SENTINEL {
            return Err(ContainerError::InvalidSentinel {
                offset: start,
                found,
            });
        }
        Ok(())
    }

    fn read_len_string(&mut self) -> Result<String> {
        let len = self.u32()? as usize;
        let start = self.pos;
        let bytes = self.take(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|source| ContainerError::InvalidUtf8 {
            offset: start,
            source,
        })
    }

    fn read_target_loc(&mut self) -> Result<TargetLoc> {
        Ok(TargetLoc {
            core_id: self.i16()?,
            cluster_id: self.u16()?,
            mode_mask: self.u32()?,
            mem_flags: self.u32()?,
            reserved: self.u32()?,
            npu_addr: self.u64()?,
        })
    }

    fn read_bin_blob(&mut self, context: &'static str) -> Result<(BinBlob, usize)> {
        let kind = BlobKind::from_u32(self.u32()?);
        let loc_count = self.u32()? as usize;
        let mut locs = Vec::with_capacity(loc_count);
        for _ in 0..loc_count {
            locs.push(self.read_target_loc()?);
        }
        let byte_len = self.u64()? as usize;
        let data_off = self.pos;
        let is_program = matches!(kind, BlobKind::Instructions | BlobKind::Bootstrap);
        let skipped = matches!(self.source, Source::Programs { .. }) && !is_program;
        let data = if skipped {
            self.need(byte_len)?;
            self.pos += byte_len;
            Vec::new()
        } else {
            self.take(byte_len)?.into_owned()
        };
        let checksum = self.u32()?;
        let computed = if skipped {
            checksum
        } else {
            wrapping_byte_sum(&data)
        };
        if checksum != computed {
            return Err(ContainerError::ChecksumMismatch {
                context,
                offset: data_off,
                expected: checksum,
                computed,
            });
        }
        self.expect_sentinel()?;
        Ok((
            BinBlob {
                kind,
                locs,
                data,
                checksum,
            },
            data_off,
        ))
    }

    fn read_rlc_regions_and_patches(&mut self) -> Result<(Vec<RlcRegion>, Vec<RlcPatch>)> {
        let n_regions = self.u32()? as usize;
        let mut regions = Vec::with_capacity(n_regions);
        for _ in 0..n_regions {
            let npu_addr = self.u64()?;
            let size = self.u64()?;
            let kind = self.u32()?;
            self.expect_sentinel()?;
            regions.push(RlcRegion {
                npu_addr,
                size,
                kind,
            });
        }
        let n_patches = self.u32()? as usize;
        let mut patches = Vec::with_capacity(n_patches);
        for _ in 0..n_patches {
            let base_addr = self.u64()?;
            let mut lists = [Vec::new(), Vec::new(), Vec::new()];
            for list in &mut lists {
                let lc = self.u32()? as usize;
                let mut v = Vec::with_capacity(lc);
                for _ in 0..lc {
                    v.push(self.u32()?);
                }
                *list = v;
            }
            self.expect_sentinel()?;
            let [movi_sites, dma_load_sites, dma_store_sites] = lists;
            patches.push(RlcPatch {
                base_addr,
                movi_sites,
                dma_load_sites,
                dma_store_sites,
            });
        }
        Ok((regions, patches))
    }

    fn read_tensor_section(&mut self, tag: &[u8; 4]) -> Result<Vec<TensorDesc>> {
        self.expect_tag(tag)?;
        let count = self.u32()? as usize;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let name = self.read_len_string()?;
            let loc_count = self.u32()? as usize;
            let mut locs = Vec::with_capacity(loc_count);
            for _ in 0..loc_count {
                locs.push(self.read_target_loc()?);
            }
            let u0 = self.u32()?;
            let u1 = self.u32()?;
            let tensor_flags = self.u32()?;
            let dtype_code = self.u16()?;
            let layout_ver = self.u16()?;
            let orig_shape = [self.u32()?, self.u32()?, self.u32()?];
            let logical_shape = [self.u32()?, self.u32()?, self.u32()?];
            let padded_shape = [self.u32()?, self.u32()?, self.u32()?];
            let dynamic_axes = [self.i32()?, self.i32()?, self.i32()?];
            let quant_mode = self.u32()?;

            let n_scales = if (tensor_flags & 0x0001) != 0 {
                logical_shape[2] as usize
            } else {
                1
            };
            let sc_off = self.pos;
            let sc_bytes = self.take(n_scales * 4)?;
            let mut scales = Vec::with_capacity(n_scales);
            for ch in sc_bytes.as_chunks::<4>().0 {
                scales.push(f32::from_le_bytes(*ch));
            }
            let scales_checksum = self.u32()?;
            let sc_calc = wrapping_byte_sum(&sc_bytes);
            if scales_checksum != sc_calc {
                return Err(ContainerError::ChecksumMismatch {
                    context: "tensor scales",
                    offset: sc_off,
                    expected: scales_checksum,
                    computed: sc_calc,
                });
            }

            let n_zp = usize::from((tensor_flags & 0x2000) != 0);
            let zp_off = self.pos;
            let mut zero_points = Vec::with_capacity(n_zp);
            let mut zp_raw = Vec::with_capacity(n_zp);
            for _ in 0..n_zp {
                let z = self.i8()?;
                zero_points.push(z);
                zp_raw.push(z as u8);
            }
            let zp_checksum = self.u32()?;
            let zp_calc = wrapping_byte_sum(&zp_raw);
            if zp_checksum != zp_calc {
                return Err(ContainerError::ChecksumMismatch {
                    context: "tensor zero_points",
                    offset: zp_off,
                    expected: zp_checksum,
                    computed: zp_calc,
                });
            }

            // Some tensors advertise the map flag with an empty payload, ending at the
            // tensor sentinel immediately after the zero-point checksum.
            let copy_map = if (tensor_flags & 0x0002) != 0 && self.peek_u32()? != SENTINEL {
                let map_count = self.u32()?;
                let seg_count = self.u32()? as usize;
                let map_off = self.pos;
                let map_bytes = self.take(seg_count * 12)?;
                let mut src_offsets = Vec::with_capacity(seg_count);
                let mut lengths = Vec::with_capacity(seg_count);
                let mut dst_offsets = Vec::with_capacity(seg_count);
                for ch in map_bytes[0..seg_count * 4].as_chunks::<4>().0 {
                    src_offsets.push(u32::from_le_bytes(*ch));
                }
                for ch in map_bytes[seg_count * 4..seg_count * 8].as_chunks::<4>().0 {
                    lengths.push(u32::from_le_bytes(*ch));
                }
                for ch in map_bytes[seg_count * 8..seg_count * 12].as_chunks::<4>().0 {
                    dst_offsets.push(u32::from_le_bytes(*ch));
                }
                let checksum = self.u32()?;
                let map_calc = wrapping_byte_sum(&map_bytes);
                if checksum != map_calc {
                    return Err(ContainerError::ChecksumMismatch {
                        context: "tensor copy_map",
                        offset: map_off,
                        expected: checksum,
                        computed: map_calc,
                    });
                }
                self.expect_sentinel()?;
                Some(ScatterGatherMap {
                    map_count,
                    src_offsets,
                    lengths,
                    dst_offsets,
                    checksum,
                })
            } else {
                None
            };

            self.expect_sentinel()?;
            out.push(TensorDesc {
                name,
                locs,
                u0,
                u1,
                tensor_flags,
                dtype_code,
                layout_ver,
                orig_shape,
                logical_shape,
                padded_shape,
                dynamic_axes,
                quant_mode,
                scales,
                scales_checksum,
                zero_points,
                zp_checksum,
                copy_map,
            });
        }
        self.expect_sentinel()?;
        Ok(out)
    }

    fn read_sql_section(&mut self) -> Result<Vec<SqlEntry>> {
        self.expect_tag(b"@SQL")?;
        let count = self.u32()? as usize;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let id = self.u32()?;
            let prefill_chunk = self.u32()?;
            let max_seq_len = self.u32()?;
            let max_cache_len = self.u32()?;
            let reserved0 = self.u32()?;
            let reserved1 = self.u32()?;

            let n_in = self.u32()? as usize;
            let mut input_dims = Vec::with_capacity(n_in);
            for _ in 0..n_in {
                let dim = SqlDynDim {
                    index: self.u32()?,
                    step: self.u32()?,
                    chunk_unit: self.u32()?,
                    scale: self.f32()?,
                    pad: self.u32()?,
                };
                self.expect_sentinel()?;
                input_dims.push(dim);
            }
            if n_in > 0 {
                self.expect_sentinel()?;
            }

            let n_out = self.u32()? as usize;
            let mut output_dims = Vec::with_capacity(n_out);
            for _ in 0..n_out {
                let dim = SqlDynDim {
                    index: self.u32()?,
                    step: self.u32()?,
                    chunk_unit: self.u32()?,
                    scale: self.f32()?,
                    pad: self.u32()?,
                };
                self.expect_sentinel()?;
                output_dims.push(dim);
            }
            if n_out > 0 {
                self.expect_sentinel()?;
            }

            let mut tail_flags = Vec::new();
            while self.peek_u32()? != SENTINEL {
                tail_flags.push(self.u32()?);
            }
            self.expect_sentinel()?;

            out.push(SqlEntry {
                id,
                prefill_chunk,
                max_seq_len,
                max_cache_len,
                reserved0,
                reserved1,
                input_dims,
                output_dims,
                tail_flags,
            });
        }
        self.expect_sentinel()?;
        Ok(out)
    }
}

fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_i16(out: &mut Vec<u8>, v: i16) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_i32(out: &mut Vec<u8>, v: i32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_bits().to_le_bytes());
}

fn push_sentinel(out: &mut Vec<u8>) {
    out.extend_from_slice(&SENTINEL_BYTES);
}

fn push_len_str(out: &mut Vec<u8>, s: &str) {
    push_u32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

fn push_target_loc(out: &mut Vec<u8>, loc: &TargetLoc) {
    push_i16(out, loc.core_id);
    push_u16(out, loc.cluster_id);
    push_u32(out, loc.mode_mask);
    push_u32(out, loc.mem_flags);
    push_u32(out, loc.reserved);
    push_u64(out, loc.npu_addr);
}

fn push_bin_blob<'a>(
    out: &mut Vec<u8>,
    blob: &'a BinBlob,
    omitted: Option<&mut Vec<(usize, &'a BinBlob)>>,
) {
    push_u32(out, blob.kind.to_u32());
    push_u32(out, blob.locs.len() as u32);
    for loc in &blob.locs {
        push_target_loc(out, loc);
    }
    push_u64(out, blob.data.len() as u64);
    if let Some(omitted) = omitted {
        omitted.push((out.len(), blob));
    } else {
        out.extend_from_slice(&blob.data);
    }
    push_u32(out, blob.checksum);
    push_sentinel(out);
}

fn push_rlc_regions_and_patches(out: &mut Vec<u8>, regions: &[RlcRegion], patches: &[RlcPatch]) {
    push_u32(out, regions.len() as u32);
    for r in regions {
        push_u64(out, r.npu_addr);
        push_u64(out, r.size);
        push_u32(out, r.kind);
        push_sentinel(out);
    }
    push_u32(out, patches.len() as u32);
    for p in patches {
        push_u64(out, p.base_addr);
        for list in [&p.movi_sites, &p.dma_load_sites, &p.dma_store_sites] {
            push_u32(out, list.len() as u32);
            for &idx in list {
                push_u32(out, idx);
            }
        }
        push_sentinel(out);
    }
}

fn push_tensor_section(out: &mut Vec<u8>, tag: &[u8; 4], tensors: &[TensorDesc]) {
    out.extend_from_slice(tag);
    push_u32(out, tensors.len() as u32);
    for t in tensors {
        push_len_str(out, &t.name);
        push_u32(out, t.locs.len() as u32);
        for loc in &t.locs {
            push_target_loc(out, loc);
        }
        push_u32(out, t.u0);
        push_u32(out, t.u1);
        push_u32(out, t.tensor_flags);
        push_u16(out, t.dtype_code);
        push_u16(out, t.layout_ver);
        for &d in &t.orig_shape {
            push_u32(out, d);
        }
        for &d in &t.logical_shape {
            push_u32(out, d);
        }
        for &d in &t.padded_shape {
            push_u32(out, d);
        }
        for &a in &t.dynamic_axes {
            push_i32(out, a);
        }
        push_u32(out, t.quant_mode);
        for &s in &t.scales {
            push_f32(out, s);
        }
        push_u32(out, t.scales_checksum);
        for &z in &t.zero_points {
            out.push(z as u8);
        }
        push_u32(out, t.zp_checksum);
        if let Some(m) = &t.copy_map {
            push_u32(out, m.map_count);
            push_u32(out, m.src_offsets.len() as u32);
            for &v in &m.src_offsets {
                push_u32(out, v);
            }
            for &v in &m.lengths {
                push_u32(out, v);
            }
            for &v in &m.dst_offsets {
                push_u32(out, v);
            }
            push_u32(out, m.checksum);
            push_sentinel(out);
        }
        push_sentinel(out);
    }
    push_sentinel(out);
}

impl N40File {
    /// Whether any core gets a program. A file without one is written with [`N40_SIM_MAGIC`], so no
    /// runtime can start a core that holds an old program.
    pub fn has_programs(&self) -> bool {
        let program = |b: &BinBlob| b.kind == BlobKind::Instructions;
        self.bundles.iter().any(|b| {
            b.blobs.iter().any(program)
                || matches!(&b.tail, TailSection::V8InbIvg { inb, .. }
                    if inb.iter().any(|e| program(&e.blob)))
        })
    }

    /// Parse a complete v7 or v8 file and verify all sentinels and checksums.
    pub fn parse(data: &[u8]) -> Result<Self> {
        Self::parse_inner(Source::Slice(data), None)
    }

    /// Parse the file and locate the first payload byte of each blob in storage order.
    /// Each bundle lists its BIN entries followed by its INB entries.
    pub fn parse_with_blob_offsets(data: &[u8]) -> Result<(Self, Vec<Vec<usize>>)> {
        let mut offsets = Vec::new();
        let file = Self::parse_inner(Source::Slice(data), Some(&mut offsets))?;
        Ok((file, offsets))
    }

    /// Read a file of `len` bytes without its weights and other data: those blobs are empty in the
    /// result, and nothing checks them or the checksum of the whole file. `read` returns the bytes
    /// at an offset.
    pub fn read_programs(
        len: usize,
        mut read: impl FnMut(usize, usize) -> io::Result<Vec<u8>>,
    ) -> Result<Self> {
        let source = Source::Programs {
            read: &mut read,
            len,
            window: Vec::new(),
            start: 0,
        };
        Self::parse_inner(source, None)
    }

    fn parse_inner(source: Source<'_>, mut offsets: Option<&mut Vec<Vec<usize>>>) -> Result<Self> {
        let whole = match &source {
            Source::Slice(raw) => Some(*raw),
            Source::Programs { .. } => None,
        };
        let mut r = Reader::new(source);
        let magic = r.take(4)?;
        let magic_arr = [magic[0], magic[1], magic[2], magic[3]];
        if magic_arr != N40_MAGIC && magic_arr != N40_SIM_MAGIC {
            return Err(ContainerError::InvalidMagic(magic_arr));
        }

        let reserved0 = r.u16()?;
        let format_version = r.u16()?;
        if format_version != 7 && format_version != 8 {
            return Err(ContainerError::UnsupportedVersion(format_version));
        }
        let target_arch = r.u32()?;
        let compiler_patch = r.u16()?;
        let compiler_minor = r.u8()?;
        let compiler_major = r.u8()?;
        let flags = r.u32()?;
        let file_checksum = r.u32()?;

        // Verify whole-file wrapping byte-sum checksum (excluding bytes 0x14..0x18).
        let calc_file_csum = whole.map_or(file_checksum, |data| {
            wrapping_byte_sum(&data[..0x14]).wrapping_add(wrapping_byte_sum(&data[0x18..]))
        });
        if file_checksum != calc_file_csum {
            return Err(ContainerError::ChecksumMismatch {
                context: "whole file header(0x14)",
                offset: 0x14,
                expected: file_checksum,
                computed: calc_file_csum,
            });
        }

        let comp_count = r.u32()? as usize;
        let mut components = Vec::with_capacity(comp_count);
        for _ in 0..comp_count {
            let name = r.read_len_string()?;
            let rev = r.take(8)?;
            let mut git_rev = [0u8; 8];
            git_rev.copy_from_slice(&rev);
            components.push(ComponentRev { name, git_rev });
        }

        let header = N40Header {
            reserved0,
            format_version,
            target_arch,
            compiler_patch,
            compiler_minor,
            compiler_major,
            flags,
            file_checksum,
            components,
        };

        // @MMA
        r.expect_tag(b"@MMA")?;
        let mma_count = r.u32()? as usize;
        let mut mma = Vec::with_capacity(mma_count);
        for _ in 0..mma_count {
            let schema_flags = r.u32()?;
            let payload_len = r.u32()? as usize;
            let p_off = r.pos;
            let payload = r.take(payload_len)?.into_owned();
            let checksum = r.u32()?;
            let calc = wrapping_byte_sum(&payload);
            if checksum != calc {
                return Err(ContainerError::ChecksumMismatch {
                    context: "@MMA payload",
                    offset: p_off,
                    expected: checksum,
                    computed: calc,
                });
            }
            r.expect_sentinel()?;
            mma.push(MmaEntry {
                schema_flags,
                payload,
                checksum,
            });
        }
        r.expect_sentinel()?;

        // Optional @GCX (N40v8)
        let gcx = if format_version >= 8 {
            r.expect_tag(b"@GCX")?;
            let raw = r.take(20)?;
            let mut arr = [0u8; 20];
            arr.copy_from_slice(&raw);
            r.expect_sentinel()?;
            Some(arr)
        } else {
            None
        };

        // @BDY
        r.expect_tag(b"@BDY")?;
        let bundle_count = r.u32()? as usize;
        let mut bundles = Vec::with_capacity(bundle_count);
        for _ in 0..bundle_count {
            // @MTA
            r.expect_tag(b"@MTA")?;
            let mta = [r.u32()?, r.u32()?];
            r.expect_sentinel()?;

            // @CRE
            r.expect_tag(b"@CRE")?;
            let cre_count = r.u32()? as usize;
            let mut cores = Vec::with_capacity(cre_count);
            for _ in 0..cre_count {
                let core_id = r.i16()?;
                let cluster_id = r.u16()?;
                let mode_mask = r.u32()?;
                r.expect_sentinel()?;
                cores.push(CoreConfig {
                    core_id,
                    cluster_id,
                    mode_mask,
                });
            }
            r.expect_sentinel()?;

            // @IPT, @OPT, @SQL
            let inputs = r.read_tensor_section(b"@IPT")?;
            let outputs = r.read_tensor_section(b"@OPT")?;
            let sql = r.read_sql_section()?;

            // @BIN
            r.expect_tag(b"@BIN")?;
            let bin_count = r.u32()? as usize;
            let mut blobs = Vec::with_capacity(bin_count);
            let mut blob_offsets = Vec::new();
            for _ in 0..bin_count {
                let (blob, offset) = r.read_bin_blob("@BIN blob")?;
                blobs.push(blob);
                if offsets.is_some() {
                    blob_offsets.push(offset);
                }
            }
            r.expect_sentinel()?;

            // @RMI
            r.expect_tag(b"@RMI")?;
            let rmi_count = r.u32()? as usize;
            let mut rmi = Vec::with_capacity(rmi_count);
            for _ in 0..rmi_count {
                let id = r.u32()?;
                let index = r.u32()?;
                let scale = r.f32()?;
                let zero_point = r.u32()?;
                r.expect_sentinel()?;
                rmi.push(RmiEntry {
                    id,
                    index,
                    scale,
                    zero_point,
                });
            }
            r.expect_sentinel()?;

            // @CAD
            r.expect_tag(b"@CAD")?;
            let cad_count = r.u32()? as usize;
            let mut cad = Vec::with_capacity(cad_count);
            for _ in 0..cad_count {
                let kind = r.u32()?;
                let name = r.read_len_string()?;
                let byte_size = r.u64()?;
                let slots = r.u32()?;
                let loc_count = r.u32()? as usize;
                let mut locs = Vec::with_capacity(loc_count);
                for _ in 0..loc_count {
                    locs.push(r.read_target_loc()?);
                }
                let reserved = r.u64()?;
                r.expect_sentinel()?;
                cad.push(CadEntry {
                    kind,
                    name,
                    byte_size,
                    slots,
                    locs,
                    reserved,
                });
            }
            r.expect_sentinel()?;

            // Tail section: v7 @RLC or v8 @INB + @IVG
            let tail = if format_version == 7 {
                r.expect_tag(b"@RLC")?;
                let group_count = r.u32()? as usize;
                let mut groups = Vec::with_capacity(group_count);
                for _ in 0..group_count {
                    let (regions, patches) = r.read_rlc_regions_and_patches()?;
                    let target_count = r.u32()? as usize;
                    let mut target_blobs = Vec::with_capacity(target_count);
                    for _ in 0..target_count {
                        target_blobs.push(RlcTargetBlob {
                            blob_addr: r.u64()?,
                            blob_slot: r.u32()?,
                        });
                    }
                    groups.push(RlcGroup {
                        regions,
                        patches,
                        target_blobs,
                    });
                }
                r.expect_sentinel()?;
                TailSection::V7Rlc(groups)
            } else {
                r.expect_tag(b"@INB")?;
                let inb_count = r.u32()? as usize;
                let mut inb = Vec::with_capacity(inb_count);
                for _ in 0..inb_count {
                    let (blob, offset) = r.read_bin_blob("@INB blob")?;
                    if offsets.is_some() {
                        blob_offsets.push(offset);
                    }
                    let (regions, patches) = r.read_rlc_regions_and_patches()?;
                    let variant_id = r.u32()?;
                    inb.push(InbEntry {
                        blob,
                        regions,
                        patches,
                        variant_id,
                    });
                }
                r.expect_sentinel()?;

                r.expect_tag(b"@IVG")?;
                let mode_count = r.u32()? as usize;
                let mut ivg = Vec::with_capacity(mode_count);
                for _ in 0..mode_count {
                    let mode_id = r.u32()?;
                    let var_count = r.u32()? as usize;
                    let mut variants = Vec::with_capacity(var_count);
                    for _ in 0..var_count {
                        let name = r.read_len_string()?;
                        let variant_idx = r.u32()?;
                        let meta = [r.u32()?, r.u32()?, r.u32()?, r.u32()?];
                        let cond_count = r.u32()? as usize;
                        let mut conds = Vec::with_capacity(cond_count);
                        for _ in 0..cond_count {
                            let cond = IvgCond {
                                cond_type: r.u32()?,
                                axis: r.u32()?,
                                op: r.u32()?,
                                value: r.u64()?,
                            };
                            r.expect_sentinel()?;
                            conds.push(cond);
                        }
                        r.expect_sentinel()?;
                        r.expect_sentinel()?;
                        variants.push(IvgVariant {
                            name,
                            variant_idx,
                            meta,
                            conds,
                        });
                    }
                    r.expect_sentinel()?;
                    ivg.push(IvgMode { mode_id, variants });
                }
                r.expect_sentinel()?;
                TailSection::V8InbIvg { inb, ivg }
            };

            // Bundle end sentinel
            r.expect_sentinel()?;

            if let Some(offsets) = &mut offsets {
                offsets.push(blob_offsets);
            }
            bundles.push(Bundle {
                mta,
                cores,
                inputs,
                outputs,
                sql,
                blobs,
                rmi,
                cad,
                tail,
            });
        }

        if r.remaining() != 0 {
            return Err(ContainerError::TrailingBytes(r.remaining()));
        }

        let file = Self {
            header,
            mma,
            gcx,
            bundles,
        };
        if magic_arr == N40_SIM_MAGIC && file.has_programs() {
            return Err(ContainerError::ProgramsInSimFile);
        }
        Ok(file)
    }

    /// Recompute all nested per-blob / per-array checksums and the whole-file checksum.
    pub fn recompute_checksums(&mut self) {
        for entry in &mut self.mma {
            entry.checksum = wrapping_byte_sum(&entry.payload);
        }
        for b in &mut self.bundles {
            for t in &mut b.inputs {
                t.recompute_checksums();
            }
            for t in &mut b.outputs {
                t.recompute_checksums();
            }
            for blob in &mut b.blobs {
                blob.recompute_checksum();
            }
            if let TailSection::V8InbIvg { inb, .. } = &mut b.tail {
                for entry in inb {
                    entry.blob.recompute_checksum();
                }
            }
        }
        self.update_file_checksum();
    }

    /// Update the header after an edit that preserves all nested checksums. The blob byte sums
    /// already account for the payloads, so only the rest of the wire representation is needed.
    pub fn update_file_checksum(&mut self) {
        let mut omitted = Vec::new();
        let bytes = self.to_bytes_unchecked(Some(&mut omitted));
        let checksum =
            wrapping_byte_sum(&bytes[..0x14]).wrapping_add(wrapping_byte_sum(&bytes[0x18..]));
        self.header.file_checksum = omitted
            .into_iter()
            .fold(checksum, |sum, (_, blob)| sum.wrapping_add(blob.checksum));
    }

    /// Check that parsed bytes match the writer's layout without copying the blob payloads.
    /// The caller has already checked the header checksum by parsing the original bytes.
    pub fn matches_wire_layout(&self, mut raw: &[u8]) -> bool {
        let mut omitted = Vec::new();
        let layout = self.to_bytes_unchecked(Some(&mut omitted));
        let mut pos = 0;
        for (offset, blob) in omitted {
            let Some(rest) = raw.strip_prefix(&layout[pos..offset]) else {
                return false;
            };
            let Some(rest) = rest.strip_prefix(blob.data.as_slice()) else {
                return false;
            };
            raw = rest;
            pos = offset;
        }
        raw == &layout[pos..]
    }

    /// Serialize a file whose header and nested checksums are already current.
    pub fn to_bytes_with_checksums(&self) -> Vec<u8> {
        let timer = crate::compile_timing::Stage::Serialize.start();
        let out = self.to_bytes_unchecked(None);
        timer.finish(out.len());
        out
    }

    /// Serialize to bytes, automatically patching the whole-file checksum at offset `0x14`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = self.to_bytes_with_checksums();
        let csum = wrapping_byte_sum(&out[..0x14]).wrapping_add(wrapping_byte_sum(&out[0x18..]));
        out[0x14..0x18].copy_from_slice(&csum.to_le_bytes());
        out
    }

    fn to_bytes_unchecked<'a>(
        &'a self,
        mut omitted: Option<&mut Vec<(usize, &'a BinBlob)>>,
    ) -> Vec<u8> {
        let mut out = Vec::with_capacity(4096);
        out.extend_from_slice(if self.has_programs() {
            &N40_MAGIC
        } else {
            &N40_SIM_MAGIC
        });
        push_u16(&mut out, self.header.reserved0);
        push_u16(&mut out, self.header.format_version);
        push_u32(&mut out, self.header.target_arch);
        push_u16(&mut out, self.header.compiler_patch);
        out.push(self.header.compiler_minor);
        out.push(self.header.compiler_major);
        push_u32(&mut out, self.header.flags);
        push_u32(&mut out, self.header.file_checksum);
        push_u32(&mut out, self.header.components.len() as u32);
        for c in &self.header.components {
            push_len_str(&mut out, &c.name);
            out.extend_from_slice(&c.git_rev);
        }

        // @MMA
        out.extend_from_slice(b"@MMA");
        push_u32(&mut out, self.mma.len() as u32);
        for entry in &self.mma {
            push_u32(&mut out, entry.schema_flags);
            push_u32(&mut out, entry.payload.len() as u32);
            out.extend_from_slice(&entry.payload);
            push_u32(&mut out, entry.checksum);
            push_sentinel(&mut out);
        }
        push_sentinel(&mut out);

        // Optional @GCX
        if let Some(gcx) = &self.gcx {
            out.extend_from_slice(b"@GCX");
            out.extend_from_slice(gcx);
            push_sentinel(&mut out);
        }

        // @BDY
        out.extend_from_slice(b"@BDY");
        push_u32(&mut out, self.bundles.len() as u32);
        for b in &self.bundles {
            // @MTA
            out.extend_from_slice(b"@MTA");
            push_u32(&mut out, b.mta[0]);
            push_u32(&mut out, b.mta[1]);
            push_sentinel(&mut out);

            // @CRE
            out.extend_from_slice(b"@CRE");
            push_u32(&mut out, b.cores.len() as u32);
            for c in &b.cores {
                push_i16(&mut out, c.core_id);
                push_u16(&mut out, c.cluster_id);
                push_u32(&mut out, c.mode_mask);
                push_sentinel(&mut out);
            }
            push_sentinel(&mut out);

            // @IPT, @OPT
            push_tensor_section(&mut out, b"@IPT", &b.inputs);
            push_tensor_section(&mut out, b"@OPT", &b.outputs);

            // @SQL
            out.extend_from_slice(b"@SQL");
            push_u32(&mut out, b.sql.len() as u32);
            for s in &b.sql {
                push_u32(&mut out, s.id);
                push_u32(&mut out, s.prefill_chunk);
                push_u32(&mut out, s.max_seq_len);
                push_u32(&mut out, s.max_cache_len);
                push_u32(&mut out, s.reserved0);
                push_u32(&mut out, s.reserved1);

                push_u32(&mut out, s.input_dims.len() as u32);
                for d in &s.input_dims {
                    push_u32(&mut out, d.index);
                    push_u32(&mut out, d.step);
                    push_u32(&mut out, d.chunk_unit);
                    push_f32(&mut out, d.scale);
                    push_u32(&mut out, d.pad);
                    push_sentinel(&mut out);
                }
                if !s.input_dims.is_empty() {
                    push_sentinel(&mut out);
                }

                push_u32(&mut out, s.output_dims.len() as u32);
                for d in &s.output_dims {
                    push_u32(&mut out, d.index);
                    push_u32(&mut out, d.step);
                    push_u32(&mut out, d.chunk_unit);
                    push_f32(&mut out, d.scale);
                    push_u32(&mut out, d.pad);
                    push_sentinel(&mut out);
                }
                if !s.output_dims.is_empty() {
                    push_sentinel(&mut out);
                }

                for &f in &s.tail_flags {
                    push_u32(&mut out, f);
                }
                push_sentinel(&mut out);
            }
            push_sentinel(&mut out);

            // @BIN
            out.extend_from_slice(b"@BIN");
            push_u32(&mut out, b.blobs.len() as u32);
            for blob in &b.blobs {
                push_bin_blob(&mut out, blob, omitted.as_deref_mut());
            }
            push_sentinel(&mut out);

            // @RMI
            out.extend_from_slice(b"@RMI");
            push_u32(&mut out, b.rmi.len() as u32);
            for e in &b.rmi {
                push_u32(&mut out, e.id);
                push_u32(&mut out, e.index);
                push_f32(&mut out, e.scale);
                push_u32(&mut out, e.zero_point);
                push_sentinel(&mut out);
            }
            push_sentinel(&mut out);

            // @CAD
            out.extend_from_slice(b"@CAD");
            push_u32(&mut out, b.cad.len() as u32);
            for c in &b.cad {
                push_u32(&mut out, c.kind);
                push_len_str(&mut out, &c.name);
                push_u64(&mut out, c.byte_size);
                push_u32(&mut out, c.slots);
                push_u32(&mut out, c.locs.len() as u32);
                for loc in &c.locs {
                    push_target_loc(&mut out, loc);
                }
                push_u64(&mut out, c.reserved);
                push_sentinel(&mut out);
            }
            push_sentinel(&mut out);

            // Tail section
            match &b.tail {
                TailSection::V7Rlc(groups) => {
                    out.extend_from_slice(b"@RLC");
                    push_u32(&mut out, groups.len() as u32);
                    for g in groups {
                        push_rlc_regions_and_patches(&mut out, &g.regions, &g.patches);
                        push_u32(&mut out, g.target_blobs.len() as u32);
                        for tb in &g.target_blobs {
                            push_u64(&mut out, tb.blob_addr);
                            push_u32(&mut out, tb.blob_slot);
                        }
                    }
                    push_sentinel(&mut out);
                }
                TailSection::V8InbIvg { inb, ivg } => {
                    out.extend_from_slice(b"@INB");
                    push_u32(&mut out, inb.len() as u32);
                    for entry in inb {
                        push_bin_blob(&mut out, &entry.blob, omitted.as_deref_mut());
                        push_rlc_regions_and_patches(&mut out, &entry.regions, &entry.patches);
                        push_u32(&mut out, entry.variant_id);
                    }
                    push_sentinel(&mut out);

                    out.extend_from_slice(b"@IVG");
                    push_u32(&mut out, ivg.len() as u32);
                    for mode in ivg {
                        push_u32(&mut out, mode.mode_id);
                        push_u32(&mut out, mode.variants.len() as u32);
                        for var in &mode.variants {
                            push_len_str(&mut out, &var.name);
                            push_u32(&mut out, var.variant_idx);
                            for &m in &var.meta {
                                push_u32(&mut out, m);
                            }
                            push_u32(&mut out, var.conds.len() as u32);
                            for cond in &var.conds {
                                push_u32(&mut out, cond.cond_type);
                                push_u32(&mut out, cond.axis);
                                push_u32(&mut out, cond.op);
                                push_u64(&mut out, cond.value);
                                push_sentinel(&mut out);
                            }
                            push_sentinel(&mut out);
                            push_sentinel(&mut out);
                        }
                        push_sentinel(&mut out);
                    }
                    push_sentinel(&mut out);
                }
            }

            push_sentinel(&mut out);
        }
        out
    }
}
