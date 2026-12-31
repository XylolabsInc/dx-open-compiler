// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! NCHW convolution shared by calibration and packed-weight simulation.

use std::ops::{AddAssign, Mul};

pub struct ConvPlane {
    pub input: [usize; 2],
    pub output: [usize; 2],
    pub kernel: [usize; 2],
    pub strides: [usize; 2],
    pub dilations: [usize; 2],
    pub pads: [usize; 4],
}

impl ConvPlane {
    /// One group of input channels, one output filter, bias-filled result.
    /// Each pixel retains IC, KY, KX reduction order. Walking adjacent pixels
    /// in the inner loop allows SIMD without changing FP32 rounding.
    pub fn accumulate<T, A>(&self, x: &[T], weights: &[T], dst: &mut [A])
    where
        T: Copy,
        A: Copy + From<T> + Mul<Output = A> + AddAssign,
    {
        let [ih, iw] = self.input;
        let [oh, ow] = self.output;
        let [kh, kw] = self.kernel;
        let [sy, sx] = self.strides;
        let [py, px, _, _] = self.pads;
        debug_assert_eq!(x.len() * kh * kw, weights.len() * ih * iw);
        debug_assert_eq!(dst.len(), oh * ow);

        for (plane, kernel) in x.chunks_exact(ih * iw).zip(weights.chunks_exact(kh * kw)) {
            if [kh, kw] == [1, 1] && self.strides == [1, 1] && self.pads == [0; 4] {
                let w = A::from(kernel[0]);
                for (v, &a) in dst.iter_mut().zip(plane) {
                    *v += A::from(a) * w;
                }
                continue;
            }
            for (k, &weight) in kernel.iter().enumerate() {
                let w = A::from(weight);
                let dy = k / kw * self.dilations[0];
                let dx = k % kw * self.dilations[1];
                let y0 = py.saturating_sub(dy).div_ceil(sy);
                let x0 = px.saturating_sub(dx).div_ceil(sx);
                let y1 = oh.min((ih + py).saturating_sub(dy).div_ceil(sy));
                let x1 = ow.min((iw + px).saturating_sub(dx).div_ceil(sx));
                if x0 >= x1 {
                    continue;
                }
                for y in y0..y1 {
                    let src = (y * sy + dy - py) * iw + x0 * sx + dx - px;
                    let row = &mut dst[y * ow + x0..y * ow + x1];
                    if sx == 1 {
                        let values = &plane[src..src + row.len()];
                        for (v, &a) in row.iter_mut().zip(values) {
                            *v += A::from(a) * w;
                        }
                    } else {
                        for (i, v) in row.iter_mut().enumerate() {
                            *v += A::from(plane[src + i * sx]) * w;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asymmetric_padding_stride_and_dilation_match_scalar_oracle() {
        let g = ConvPlane {
            input: [5, 7],
            output: [3, 4],
            kernel: [2, 3],
            strides: [2, 2],
            dilations: [2, 2],
            pads: [1, 3, 1, 1],
        };
        let x: Vec<i8> = (-35..35).collect();
        let w: Vec<i8> = (-6..6).collect();
        let mut dst = [9i64; 12];
        g.accumulate(&x, &w, &mut dst);
        for (idx, &got) in dst.iter().enumerate() {
            let mut expected = 9;
            for (k, &weight) in w.iter().enumerate() {
                let y = (idx / 4 * 2 + k / 3 % 2 * 2).wrapping_sub(1);
                let i = (idx % 4 * 2 + k % 3 * 2).wrapping_sub(3);
                if y < 5 && i < 7 {
                    expected += i64::from(weight) * i64::from(x[k / 6 * 35 + y * 7 + i]);
                }
            }
            assert_eq!(got, expected, "pixel {idx}");
        }
    }
}
