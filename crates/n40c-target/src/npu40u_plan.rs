// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Single-core tile bounds and shared-memory lifetimes for USB NPU stick USB.

use n40c_isa::npu40u::{NPU40U_LOCAL_SLOT_BYTES, NPU40U_SHARED_BASE, NPU40U_SHARED_BYTES};
use std::ops::Range;

const CHANNELS: u32 = 64;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DirectTile {
    pub rows: u32,
    pub k_tiles: u32,
    pub activation_bytes: u32,
    pub weight_bytes: u32,
    pub output_bytes: u32,
}

impl DirectTile {
    /// One output channel tile. Input planes and the entire current weight slice fit in their
    /// respective slots. The caller retains the accumulator across consecutive K slices.
    pub fn new(
        rows: u32,
        in_bits: u8,
        out_bits: u8,
        weight_bits: u8,
    ) -> Result<Self, &'static str> {
        if rows == 0
            || !matches!(in_bits, 8 | 16)
            || !matches!(out_bits, 8 | 16)
            || !matches!(weight_bits, 4 | 8)
        {
            return Err("expected positive rows, A8/A16, O8/O16 and signed W8/W4");
        }
        let slot = NPU40U_LOCAL_SLOT_BYTES;
        let input_row = CHANNELS * u32::from(in_bits / 8);
        let output_row = CHANNELS * u32::from(out_bits / 8);
        let rows = rows.min(slot / input_row.max(output_row));
        let input_tile = rows * input_row;
        let weight_tile = CHANNELS * CHANNELS * u32::from(weight_bits) / 8;
        let k_tiles = 32.min(slot / input_tile).min(slot / weight_tile);
        Ok(Self {
            rows,
            k_tiles,
            activation_bytes: input_tile * k_tiles,
            weight_bytes: weight_tile * k_tiles,
            output_bytes: rows * output_row,
        })
    }
}

/// Size of a dense convolution halo before clipping to the image.
pub fn halo_bytes(
    output: [u32; 2],
    kernel: [u32; 2],
    stride: [u32; 2],
    dilation: [u32; 2],
    channel_bytes: u32,
) -> Option<u64> {
    let extent = |axis: usize| {
        let steps = u64::from(output[axis].checked_sub(1)?);
        let taps = u64::from(kernel[axis].checked_sub(1)?);
        steps
            .checked_mul(u64::from(stride[axis]))?
            .checked_add(taps.checked_mul(u64::from(dilation[axis]))?)?
            .checked_add(1)
    };
    extent(0)?
        .checked_mul(extent(1)?)?
        .checked_mul(u64::from(channel_bytes))
}

/// Half-open lifetime from the producing event through the last completed consumer.
#[derive(Clone, Debug)]
pub struct SharedBuffer {
    pub bytes: u32,
    pub align: u32,
    pub live: Range<u32>,
}

/// Place every concurrently live buffer in the 1 MiB aperture. A failed placement allows the
/// lowering to shrink the staged panel or select direct DMA.
pub fn place_shared(buffers: &[SharedBuffer]) -> Result<Vec<Range<u32>>, &'static str> {
    let mut order = (0..buffers.len()).collect::<Vec<_>>();
    order.sort_by_key(|&i| buffers[i].live.start);
    let mut placed = vec![0..0; buffers.len()];
    let mut active: Vec<usize> = Vec::new();
    for i in order {
        let buffer = &buffers[i];
        if buffer.bytes == 0 || !buffer.align.is_power_of_two() || buffer.live.is_empty() {
            return Err("invalid shared buffer size, alignment or lifetime");
        }
        active.retain(|&j| buffers[j].live.end > buffer.live.start);
        active.sort_by_key(|&j| placed[j].start);
        let aligned = |offset: u32| {
            offset
                .checked_add(buffer.align - 1)
                .map(|sum| sum & !(buffer.align - 1))
        };
        let mut start = 0u32;
        for occupied in active.iter().map(|&j| &placed[j]) {
            if aligned(start)
                .and_then(|s| s.checked_add(buffer.bytes))
                .is_some_and(|end| end <= occupied.start)
            {
                break;
            }
            start = occupied.end;
        }
        let start = aligned(start).ok_or("shared alignment overflow")?;
        let end = start
            .checked_add(buffer.bytes)
            .ok_or("shared extent overflow")?;
        if end > NPU40U_SHARED_BYTES {
            return Err("USB NPU stick shared plan exceeds 1 MiB");
        }
        placed[i] = start..end;
        active.push(i);
    }
    Ok(placed
        .into_iter()
        .map(|span| (NPU40U_SHARED_BASE + span.start)..(NPU40U_SHARED_BASE + span.end))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_lifetimes_account_for_both_panels_and_scratch() {
        let mut buffers = [
            SharedBuffer {
                bytes: 384 * 1024,
                align: 64,
                live: 0..4,
            },
            SharedBuffer {
                bytes: 384 * 1024,
                align: 64,
                live: 2..6,
            },
            SharedBuffer {
                bytes: 256 * 1024,
                align: 64,
                live: 2..4,
            },
            SharedBuffer {
                bytes: 384 * 1024,
                align: 64,
                live: 4..8,
            },
        ];
        let place = place_shared(&buffers).unwrap();
        assert_eq!(place[2].end, NPU40U_SHARED_BASE + NPU40U_SHARED_BYTES);
        assert_eq!(place[0], place[3]);
        buffers[2].bytes += 1;
        assert!(place_shared(&buffers).is_err());
        buffers[2].bytes -= 1;
        buffers[2].live.end += 1;
        assert!(place_shared(&buffers).is_ok());
        buffers[0].live.end += 1;
        assert!(place_shared(&buffers).is_err());
    }

    #[test]
    fn a16_local_slot_edge_and_halo() {
        let full = DirectTile::new(32, 16, 8, 8).unwrap();
        assert_eq!(
            (full.k_tiles, full.activation_bytes, full.weight_bytes),
            (32, 131072, 131072)
        );
        let reduced = DirectTile::new(33, 16, 8, 4).unwrap();
        assert_eq!((reduced.rows, reduced.k_tiles), (33, 31));
        assert_eq!(
            halo_bytes([3, 2], [3, 3], [2, 1], [2, 1], 64),
            Some(9 * 4 * 64)
        );
        assert_eq!(
            halo_bytes(
                [u32::MAX; 2],
                [u32::MAX; 2],
                [u32::MAX; 2],
                [u32::MAX; 2],
                64
            ),
            None
        );
    }
}
