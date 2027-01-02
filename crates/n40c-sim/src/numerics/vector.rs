// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use std::arch::x86_64::*;

use super::MacWeightFormat;

#[target_feature(enable = "ssse3")]
unsafe fn bitrev_16bytes(v: __m128i) -> __m128i {
    let lut_lo = _mm_setr_epi8(
        0x00, 0x08, 0x04, 0x0c, 0x02, 0x0a, 0x06, 0x0e,
        0x01, 0x09, 0x05, 0x0d, 0x03, 0x0b, 0x07, 0x0f,
    );
    let lut_hi = _mm_setr_epi8(
        0x00, -0x80, 0x40, -0x40, 0x20, -0x60, 0x60, -0x20,
        0x10, -0x70, 0x50, -0x30, 0x30, -0x50, 0x70, -0x10,
    );
    let mask = _mm_set1_epi8(0x0f);
    let lo = _mm_and_si128(v, mask);
    let hi = _mm_and_si128(_mm_srli_epi16::<4>(v), mask);
    _mm_or_si128(_mm_shuffle_epi8(lut_hi, lo), _mm_shuffle_epi8(lut_lo, hi))
}

// The caller provides enough packed bytes for 16 output lanes.
#[target_feature(enable = "ssse3")]
unsafe fn weight_lanes(row: &[u8], first: usize, format: MacWeightFormat) -> __m128i {
    match format {
        MacWeightFormat::W8 => {
            // SAFETY: the tile row has 64 bytes and first is 0, 16, 32, or 48.
            let raw = unsafe { _mm_loadu_si128(row.as_ptr().add(first).cast()) };
            unsafe { bitrev_16bytes(raw) }
        }
        MacWeightFormat::W4 => {
            // SAFETY: each group of 16 lanes in the row occupies eight bytes.
            let raw = unsafe { _mm_loadl_epi64(row.as_ptr().add(first / 2).cast()) };
            let bytes = unsafe { bitrev_16bytes(raw) };
            let mask = _mm_set1_epi8(15);
            let sign = _mm_set1_epi8(8);
            let lo = _mm_and_si128(bytes, mask);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(bytes), mask);
            _mm_sub_epi8(_mm_xor_si128(_mm_unpacklo_epi8(lo, hi), sign), sign)
        }
        MacWeightFormat::W2 => {
            let at = first / 4;
            let raw = _mm_cvtsi32_si128(i32::from_le_bytes(row[at..at + 4].try_into().unwrap()));
            let bytes = unsafe { bitrev_16bytes(raw) };
            let mask = _mm_set1_epi8(3);
            let a = _mm_and_si128(bytes, mask);
            let b = _mm_and_si128(_mm_srli_epi16::<2>(bytes), mask);
            let c = _mm_and_si128(_mm_srli_epi16::<4>(bytes), mask);
            let d = _mm_and_si128(_mm_srli_epi16::<6>(bytes), mask);
            let interleaved = _mm_unpacklo_epi16(_mm_unpacklo_epi8(a, b), _mm_unpacklo_epi8(c, d));
            let sign = _mm_set1_epi8(2);
            _mm_sub_epi8(_mm_xor_si128(interleaved, sign), sign)
        }
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn tile_avx2(
    act: &[u8; 64],
    weights: &[u8],
    format: MacWeightFormat,
    acc: &mut [i64; 64],
) {
    let stride = format.tile_bytes() / 64;
    let mut sums = [[_mm256_setzero_si256(); 2]; 4];
    for (&x, row) in act.iter().zip(weights.chunks_exact(stride)) {
        if x == 0 {
            continue;
        }
        let x = _mm256_set1_epi32(i32::from(x as i8));
        for (group, [lo, hi]) in sums.iter_mut().enumerate() {
            // SAFETY: each group starts at an aligned lane number inside this row, and AVX2 has SSE2.
            let w = unsafe { weight_lanes(row, 16 * group, format) };
            *lo = _mm256_add_epi32(*lo, _mm256_mullo_epi32(x, _mm256_cvtepi8_epi32(w)));
            *hi = _mm256_add_epi32(
                *hi,
                _mm256_mullo_epi32(x, _mm256_cvtepi8_epi32(_mm_srli_si128::<8>(w))),
            );
        }
    }
    // Each tile dot has magnitude at most 64 * 128 * 128, so all sums fit in i32.
    let mut partial = [0i32; 64];
    for (sum, lanes) in sums
        .into_iter()
        .flatten()
        .zip(partial.as_chunks_mut::<8>().0)
    {
        // SAFETY: eight i32 lanes make a 32-byte store.
        unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), sum) };
    }
    for (sum, dot) in acc.iter_mut().zip(partial) {
        *sum += i64::from(dot);
    }
}

#[target_feature(enable = "avx2,avx512f,avx512bw")]
pub(super) unsafe fn tile_avx512(
    act: &[u8; 64],
    weights: &[u8],
    format: MacWeightFormat,
    acc: &mut [i64; 64],
) {
    let stride = format.tile_bytes() / 64;
    let mut sums = [_mm512_setzero_si512(); 4];
    for (&x, row) in act.iter().zip(weights.chunks_exact(stride)) {
        if x == 0 {
            continue;
        }
        let x = _mm512_set1_epi32(i32::from(x as i8));
        for (group, sum) in sums.iter_mut().enumerate() {
            // SAFETY: each group starts at an aligned lane number inside this row, and x86-64 has SSE2.
            let w = unsafe { weight_lanes(row, 16 * group, format) };
            *sum = _mm512_add_epi32(*sum, _mm512_mullo_epi32(x, _mm512_cvtepi8_epi32(w)));
        }
    }
    let mut partial = [0i32; 64];
    for (sum, lanes) in sums.into_iter().zip(partial.as_chunks_mut::<16>().0) {
        // SAFETY: sixteen i32 lanes make a 64-byte store.
        unsafe { _mm512_storeu_si512(lanes.as_mut_ptr().cast(), sum) };
    }
    for (sum, dot) in acc.iter_mut().zip(partial) {
        *sum += i64::from(dot);
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn dot_avx2(x: &[i16; 64], w: &[i8; 64]) -> i32 {
    let mut sum = _mm256_setzero_si256();
    for (xs, ws) in x.as_chunks::<16>().0.iter().zip(w.as_chunks::<16>().0) {
        // SAFETY: the chunk sizes match the unaligned loads.
        let (x, w) = unsafe {
            (
                _mm256_loadu_si256(xs.as_ptr().cast()),
                _mm_loadu_si128(ws.as_ptr().cast()),
            )
        };
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(x, _mm256_cvtepi8_epi16(w)));
    }
    let mut lanes = [0; 8];
    // SAFETY: eight i32 lanes make a 32-byte store.
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), sum) };
    lanes.into_iter().sum()
}

#[target_feature(enable = "avx2,avx512f,avx512bw")]
pub(super) unsafe fn dot_avx512(x: &[i16; 64], w: &[i8; 64]) -> i32 {
    let mut sum = _mm512_setzero_si512();
    for (xs, ws) in x.as_chunks::<32>().0.iter().zip(w.as_chunks::<32>().0) {
        // SAFETY: the chunk sizes match the unaligned loads.
        let (x, w) = unsafe {
            (
                _mm512_loadu_si512(xs.as_ptr().cast()),
                _mm256_loadu_si256(ws.as_ptr().cast()),
            )
        };
        sum = _mm512_add_epi32(sum, _mm512_madd_epi16(x, _mm512_cvtepi8_epi16(w)));
    }
    _mm512_reduce_add_epi32(sum)
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn dot_a8_avx2(x: &[i8; 64], w: &[i8; 64]) -> i32 {
    let mut sum = _mm256_setzero_si256();
    for (xs, ws) in x.as_chunks::<16>().0.iter().zip(w.as_chunks::<16>().0) {
        // SAFETY: each 16-byte chunk can be read with an unaligned load.
        let (x, w) = unsafe {
            (
                _mm_loadu_si128(xs.as_ptr().cast()),
                _mm_loadu_si128(ws.as_ptr().cast()),
            )
        };
        sum = _mm256_add_epi32(
            sum,
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(x), _mm256_cvtepi8_epi16(w)),
        );
    }
    let mut lanes = [0; 8];
    // SAFETY: eight i32 lanes make a 32-byte store.
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), sum) };
    lanes.into_iter().sum()
}

#[target_feature(enable = "avx2,avx512f,avx512bw")]
pub(super) unsafe fn dot_a8_avx512(x: &[i8; 64], w: &[i8; 64]) -> i32 {
    let mut sum = _mm512_setzero_si512();
    for (xs, ws) in x.as_chunks::<32>().0.iter().zip(w.as_chunks::<32>().0) {
        // SAFETY: each 32-byte chunk can be read with an unaligned load.
        let (x, w) = unsafe {
            (
                _mm256_loadu_si256(xs.as_ptr().cast()),
                _mm256_loadu_si256(ws.as_ptr().cast()),
            )
        };
        sum = _mm512_add_epi32(
            sum,
            _mm512_madd_epi16(_mm512_cvtepi8_epi16(x), _mm512_cvtepi8_epi16(w)),
        );
    }
    _mm512_reduce_add_epi32(sum)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numerics::{
        dot_a8_scalar, dot_a8_vector, dot_scalar, dot_vector, mac_accumulate_tile_scalar,
    };
    use n40c_quant::{NPU40_ACC_I30_MAX, NPU40_ACC_I30_MIN};

    fn random(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *state
    }

    fn check(backend: crate::numerics::VectorMac) {
        let mut seed = 41;
        for format in [
            MacWeightFormat::W2,
            MacWeightFormat::W4,
            MacWeightFormat::W8,
        ] {
            for (lo, hi) in [(0, 0), (NPU40_ACC_I30_MIN, NPU40_ACC_I30_MAX)] {
                let mut scalar: [i64; 64] =
                    std::array::from_fn(|i| if i.is_multiple_of(2) { lo } else { hi });
                let mut vector = scalar;
                for sample in 0..64 {
                    let act = std::array::from_fn(|_| match sample {
                        0 => 128,
                        1 => 127,
                        _ => (random(&mut seed) >> 24) as u8,
                    });
                    let weights: Vec<_> = (0..format.tile_bytes())
                        .map(|_| match sample {
                            0 => 0x80,
                            1 => 0x7f,
                            _ => (random(&mut seed) >> 24) as u8,
                        })
                        .collect();
                    let mut scalar_high = [0; 64];
                    let mut vector_high = [0; 64];
                    let mut scalar_low = [0; 64];
                    let mut vector_low = [0; 64];
                    let low = act.map(|x: u8| x.wrapping_neg());
                    mac_accumulate_tile_scalar(&act, &weights, format, &mut scalar_high);
                    mac_accumulate_tile_scalar(&low, &weights, format, &mut scalar_low);
                    // SAFETY: each test entry checks the CPU features and the tile size is exact.
                    unsafe {
                        (backend.tile)(&act, &weights, format, &mut vector_high);
                        (backend.tile)(&low, &weights, format, &mut vector_low);
                    }
                    assert_eq!(scalar_high, vector_high, "{format:?} sample {sample}");
                    assert_eq!(scalar_low, vector_low, "{format:?} sample {sample}");
                    for i in 0..64 {
                        scalar[i] = (scalar[i] + 256 * scalar_high[i] + scalar_low[i])
                            .clamp(NPU40_ACC_I30_MIN, NPU40_ACC_I30_MAX);
                        vector[i] = (vector[i] + 256 * vector_high[i] + vector_low[i])
                            .clamp(NPU40_ACC_I30_MIN, NPU40_ACC_I30_MAX);
                    }
                    assert_eq!(scalar, vector, "{format:?} sample {sample}, A16");
                }
            }
        }

        for len in [0, 1, 63, 64, 65, 512, 2049, 4096] {
            let x: Vec<_> = (0..len).map(|_| (random(&mut seed) >> 16) as i16).collect();
            let w: Vec<_> = (0..len).map(|_| (random(&mut seed) >> 24) as i8).collect();
            let a8: Vec<_> = x.iter().map(|&value| value as i8).collect();
            // SAFETY: each test entry checks the CPU features.
            let result = unsafe { dot_a8_vector(&a8, &w, backend.dot_a8) };
            assert_eq!(result, dot_a8_scalar(&a8, &w));
            for saturate in [false, true] {
                // SAFETY: each test entry checks the CPU features.
                let result = unsafe { dot_vector(&x, &w, saturate, backend.dot) };
                assert_eq!(result, dot_scalar(&x, &w, 0, saturate));
            }
        }
        let x = [i16::MIN; 513];
        for (weight, reverse, rail) in [
            (i8::MIN, i8::MAX, NPU40_ACC_I30_MAX),
            (i8::MAX, i8::MIN, NPU40_ACC_I30_MIN),
        ] {
            let mut w = [weight; 513];
            // SAFETY: each test entry checks the CPU features.
            let result = unsafe { dot_vector(&x, &w, true, backend.dot) };
            assert_eq!(result, rail);
            w[512] = reverse;
            // SAFETY: each test entry checks the CPU features.
            let recovered = unsafe { dot_vector(&x, &w, true, backend.dot) };
            assert_eq!(recovered, rail + i64::from(i16::MIN) * i64::from(reverse));
        }
    }

    #[test]
    fn avx2_matches_scalar() {
        if std::is_x86_feature_detected!("avx2") {
            check(crate::numerics::VectorMac {
                tile: tile_avx2,
                dot: dot_avx2,
                dot_a8: dot_a8_avx2,
            });
        }
    }

    #[test]
    fn avx512_matches_scalar() {
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
        {
            check(crate::numerics::VectorMac {
                tile: tile_avx512,
                dot: dot_avx512,
                dot_a8: dot_a8_avx512,
            });
        }
    }
}
