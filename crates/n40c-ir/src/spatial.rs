// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use serde::{Deserialize, Serialize};

/// Static tensor reindexing (concat, split, slice, and resize).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Spatial {
    ChannelSlice {
        start: usize,
        end: usize,
        total: usize,
    },
    ConcatChannels,
    Nearest {
        y: usize,
        x: usize,
    },
    /// General N-D concatenation along `axis` (positive or negative).
    Concat {
        axis: i64,
    },
    /// General N-D ONNX slice along `axes` with `starts`, `ends`, and `steps`.
    Slice {
        starts: Vec<i64>,
        ends: Vec<i64>,
        axes: Vec<i64>,
        steps: Vec<i64>,
    },
    /// General N-D opset-18 split chunk (`index` of `num_outputs`) along `axis`.
    SplitChunk {
        axis: i64,
        index: usize,
        num_outputs: usize,
    },
    /// General spatial resize (nearest or bilinear) using `scales` or explicit `sizes`.
    Resize {
        scales: Vec<f32>,
        sizes: Vec<usize>,
        linear: bool,
        half_pixel: bool,
        align_corners: bool,
    },
}

fn norm_axis(axis: i64, rank: usize) -> Option<usize> {
    let r = rank as i64;
    let ax = if axis < 0 { axis + r } else { axis };
    if ax >= 0 && ax < r {
        Some(ax as usize)
    } else {
        None
    }
}

/// Resolve ONNX Slice parameters per axis into `(start, step, out_len)` for every dimension.
fn resolve_slice(
    shape: &[usize],
    starts: &[i64],
    ends: &[i64],
    axes: &[i64],
    steps: &[i64],
) -> Option<Vec<(i64, i64, usize)>> {
    let rank = shape.len();
    if starts.len() != ends.len() {
        return None;
    }
    if !axes.is_empty() && axes.len() != starts.len() {
        return None;
    }
    if !steps.is_empty() && steps.len() != starts.len() {
        return None;
    }
    let mut spec: Vec<(i64, i64, usize)> = shape.iter().map(|&d| (0i64, 1i64, d)).collect();
    for i in 0..starts.len() {
        let raw_ax = if axes.is_empty() { i as i64 } else { axes[i] };
        let ax = norm_axis(raw_ax, rank)?;
        let dim = i128::from(shape[ax] as i64);
        let step = i128::from(if steps.is_empty() { 1 } else { steps[i] });
        if step == 0 {
            return None;
        }
        let mut s = i128::from(starts[i]);
        let mut e = i128::from(ends[i]);
        if s < 0 {
            s += dim;
        }
        if e < 0 {
            e += dim;
        }
        let (s_clamped, len) = if step > 0 {
            let sc = s.clamp(0, dim);
            let ec = e.clamp(0, dim);
            let l = if ec <= sc {
                0
            } else {
                (ec - sc + step - 1) / step
            };
            (sc, l)
        } else {
            let sc = s.clamp(-1, dim - 1);
            let ec = e.clamp(-1, dim - 1);
            let l = if sc <= ec {
                0
            } else {
                (sc - ec - step - 1) / (-step)
            };
            (sc, l)
        };
        let len_usize = usize::try_from(len).ok()?;
        spec[ax] = (s_clamped as i64, step as i64, len_usize);
    }
    Some(spec)
}

fn resolve_split_chunk(
    shape: &[usize],
    axis: i64,
    index: usize,
    num_outputs: usize,
) -> Option<(usize, usize, usize)> {
    if num_outputs == 0 || index >= num_outputs {
        return None;
    }
    let ax = norm_axis(axis, shape.len())?;
    let dim = shape[ax];
    let chunk = dim.div_ceil(num_outputs);
    let start = (index * chunk).min(dim);
    let end = ((index + 1) * chunk).min(dim);
    Some((ax, start, end))
}

fn resize_coord(
    out_i: usize,
    in_len: usize,
    out_len: usize,
    half_pixel: bool,
    align_corners: bool,
) -> f32 {
    if in_len <= 1 || out_len <= 1 {
        return 0.0;
    }
    if align_corners {
        (out_i as f32) * ((in_len - 1) as f32) / ((out_len - 1) as f32)
    } else if half_pixel {
        let scale = (out_len as f32) / (in_len as f32);
        ((out_i as f32) + 0.5) / scale - 0.5
    } else {
        let scale = (out_len as f32) / (in_len as f32);
        (out_i as f32) / scale
    }
}

impl Spatial {
    pub fn shape(&self, inputs: &[&[usize]]) -> Option<Vec<usize>> {
        let first = *inputs.first()?;
        match self {
            Self::ChannelSlice { start, end, total } => {
                let &[1, c, h, w] = first else {
                    return None;
                };
                if *total == c && start < end && end <= total {
                    Some(vec![1, end - start, h, w])
                } else {
                    None
                }
            }
            Self::ConcatChannels => {
                let &[1, _, h, w] = first else {
                    return None;
                };
                let channels = inputs.iter().try_fold(0usize, |sum, &shape| {
                    let &[1, k, y, x] = shape else { return None };
                    if (y, x) != (h, w) {
                        return None;
                    }
                    sum.checked_add(k)
                })?;
                Some(vec![1, channels, h, w])
            }
            Self::Nearest { y, x } => {
                let &[1, c, h, w] = first else {
                    return None;
                };
                if *y > 0 && *x > 0 {
                    Some(vec![1, c, h.checked_mul(*y)?, w.checked_mul(*x)?])
                } else {
                    None
                }
            }
            Self::Concat { axis } => {
                if first.is_empty() {
                    return None;
                }
                let ax = norm_axis(*axis, first.len())?;
                let mut total_ax = 0usize;
                for &sh in inputs {
                    if sh.len() != first.len() {
                        return None;
                    }
                    for (d, (&a, &b)) in first.iter().zip(sh.iter()).enumerate() {
                        if d != ax && a != b {
                            return None;
                        }
                    }
                    total_ax = total_ax.checked_add(sh[ax])?;
                }
                let mut out = first.to_vec();
                out[ax] = total_ax;
                Some(out)
            }
            Self::Slice {
                starts,
                ends,
                axes,
                steps,
            } => {
                let spec = resolve_slice(first, starts, ends, axes, steps)?;
                Some(spec.into_iter().map(|(_, _, l)| l).collect())
            }
            Self::SplitChunk {
                axis,
                index,
                num_outputs,
            } => {
                let (ax, start, end) = resolve_split_chunk(first, *axis, *index, *num_outputs)?;
                let mut out = first.to_vec();
                out[ax] = end.saturating_sub(start);
                Some(out)
            }
            Self::Resize { scales, sizes, .. } => {
                if !sizes.is_empty() {
                    if sizes.len() != first.len() || sizes.contains(&0) {
                        return None;
                    }
                    Some(sizes.clone())
                } else if scales.len() == first.len() {
                    let mut out = Vec::with_capacity(first.len());
                    for (&d, &s) in first.iter().zip(scales.iter()) {
                        if !s.is_finite() || s <= 0.0 {
                            return None;
                        }
                        let nd = ((d as f32) * s).floor() as usize;
                        if nd == 0 {
                            return None;
                        }
                        out.push(nd);
                    }
                    Some(out)
                } else {
                    None
                }
            }
        }
    }

    /// Reorder elements without changing their representation. The caller
    /// supplies the conversion between input and output quantization scales.
    pub fn apply<T: Copy>(
        &self,
        inputs: &[(&[usize], &[T])],
        mut convert: impl FnMut(usize, T) -> T,
    ) -> Result<Vec<T>, String> {
        let shapes: Vec<_> = inputs.iter().map(|v| v.0).collect();
        let out = self.shape(&shapes).ok_or("invalid tensor reindexing")?;
        if inputs
            .iter()
            .any(|(s, d)| s.iter().product::<usize>() != d.len())
        {
            return Err("invalid reindexing input length".into());
        }
        let (shape, src) = inputs[0];
        let out_numel: usize = out.iter().product();
        let mut data = Vec::with_capacity(out_numel);
        match self {
            Self::ChannelSlice { start, end, .. } => {
                let hw = shape[2] * shape[3];
                data.extend(src[start * hw..end * hw].iter().map(|&v| convert(0, v)));
            }
            Self::ConcatChannels => {
                for (i, (_, values)) in inputs.iter().enumerate() {
                    data.extend(values.iter().map(|&v| convert(i, v)));
                }
            }
            Self::Nearest { y, x } => {
                for row in src.chunks_exact(shape[3]) {
                    for _ in 0..*y {
                        for &v in row {
                            data.extend(std::iter::repeat_n(convert(0, v), *x));
                        }
                    }
                }
            }
            Self::Concat { axis } => {
                let ax = norm_axis(*axis, shape.len()).ok_or("invalid Concat axis")?;
                let outer: usize = shape[..ax].iter().product::<usize>().max(1);
                let inner: usize = shape[ax + 1..].iter().product::<usize>().max(1);
                for o in 0..outer {
                    for (i, (sh, values)) in inputs.iter().enumerate() {
                        let chunk = sh[ax] * inner;
                        let base = o * chunk;
                        data.extend(values[base..base + chunk].iter().map(|&v| convert(i, v)));
                    }
                }
            }
            Self::Slice {
                starts,
                ends,
                axes,
                steps,
            } => {
                let spec = resolve_slice(shape, starts, ends, axes, steps)
                    .ok_or("invalid Slice parameters")?;
                let rank = shape.len();
                let mut in_strides = vec![1usize; rank];
                for d in (0..rank.saturating_sub(1)).rev() {
                    in_strides[d] = in_strides[d + 1] * shape[d + 1];
                }
                for out_idx in 0..out_numel {
                    let mut rem = out_idx;
                    let mut in_idx = 0usize;
                    for d in (0..rank).rev() {
                        let coord = rem % out[d];
                        rem /= out[d];
                        let src_coord = (spec[d].0 + (coord as i64) * spec[d].1) as usize;
                        in_idx += src_coord * in_strides[d];
                    }
                    data.push(convert(0, src[in_idx]));
                }
            }
            Self::SplitChunk {
                axis,
                index,
                num_outputs,
            } => {
                let (ax, start, end) = resolve_split_chunk(shape, *axis, *index, *num_outputs)
                    .ok_or("invalid SplitChunk")?;
                let outer: usize = shape[..ax].iter().product::<usize>().max(1);
                let inner: usize = shape[ax + 1..].iter().product::<usize>().max(1);
                let in_chunk = shape[ax] * inner;
                let s_off = start * inner;
                let e_off = end * inner;
                for o in 0..outer {
                    let base = o * in_chunk;
                    data.extend(
                        src[base + s_off..base + e_off]
                            .iter()
                            .map(|&v| convert(0, v)),
                    );
                }
            }
            Self::Resize {
                half_pixel,
                align_corners,
                ..
            } => {
                let rank = shape.len();
                let mut in_strides = vec![1usize; rank];
                for d in (0..rank.saturating_sub(1)).rev() {
                    in_strides[d] = in_strides[d + 1] * shape[d + 1];
                }
                let maps: Vec<Vec<usize>> = (0..rank)
                    .map(|d| {
                        (0..out[d])
                            .map(|i| {
                                let c =
                                    resize_coord(i, shape[d], out[d], *half_pixel, *align_corners);
                                let idx = if *align_corners {
                                    c.round() as isize
                                } else {
                                    c.floor() as isize
                                };
                                idx.clamp(0, shape[d].saturating_sub(1) as isize) as usize
                            })
                            .collect()
                    })
                    .collect();
                for out_idx in 0..out_numel {
                    let mut rem = out_idx;
                    let mut in_idx = 0usize;
                    for d in (0..rank).rev() {
                        let coord = rem % out[d];
                        rem /= out[d];
                        in_idx += maps[d][coord] * in_strides[d];
                    }
                    data.push(convert(0, src[in_idx]));
                }
            }
        }
        Ok(data)
    }

    /// FP32 evaluator that adds exact bilinear interpolation for `Resize { linear: true, .. }`.
    pub fn apply_f32(&self, inputs: &[(&[usize], &[f32])]) -> Result<Vec<f32>, String> {
        if let Self::Resize {
            linear: true,
            half_pixel,
            align_corners,
            ..
        } = self
        {
            let shapes: Vec<_> = inputs.iter().map(|v| v.0).collect();
            let out = self.shape(&shapes).ok_or("invalid Resize shape")?;
            let (shape, src) = inputs[0];
            if shape.len() == 4 && out.len() == 4 && shape[0] == out[0] && shape[1] == out[1] {
                let (n, c, ih, iw) = (shape[0], shape[1], shape[2], shape[3]);
                let (oh, ow) = (out[2], out[3]);
                let mut data = vec![0.0f32; n * c * oh * ow];
                let y_coords: Vec<(usize, usize, f32)> = (0..oh)
                    .map(|oy| {
                        let fy = resize_coord(oy, ih, oh, *half_pixel, *align_corners)
                            .clamp(0.0, (ih.saturating_sub(1)) as f32);
                        let y0 = fy.floor() as usize;
                        let y1 = (y0 + 1).min(ih - 1);
                        (y0, y1, fy - y0 as f32)
                    })
                    .collect();
                let x_coords: Vec<(usize, usize, f32)> = (0..ow)
                    .map(|ox| {
                        let fx = resize_coord(ox, iw, ow, *half_pixel, *align_corners)
                            .clamp(0.0, (iw.saturating_sub(1)) as f32);
                        let x0 = fx.floor() as usize;
                        let x1 = (x0 + 1).min(iw - 1);
                        (x0, x1, fx - x0 as f32)
                    })
                    .collect();
                for nc in 0..n * c {
                    let in_base = nc * ih * iw;
                    let out_base = nc * oh * ow;
                    for (oy, &(y0, y1, wy)) in y_coords.iter().enumerate() {
                        for (ox, &(x0, x1, wx)) in x_coords.iter().enumerate() {
                            let p00 = src[in_base + y0 * iw + x0];
                            let p01 = src[in_base + y0 * iw + x1];
                            let p10 = src[in_base + y1 * iw + x0];
                            let p11 = src[in_base + y1 * iw + x1];
                            let top = p00 + (p01 - p00) * wx;
                            let bot = p10 + (p11 - p10) * wx;
                            data[out_base + oy * ow + ox] = top + (bot - top) * wy;
                        }
                    }
                }
                return Ok(data);
            }
        }
        self.apply(inputs, |_, v| v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channels_and_nearest_use_nchw_order() {
        let both = Spatial::ConcatChannels
            .apply(
                &[(&[1, 1, 1, 2], &[1, 2]), (&[1, 1, 1, 2], &[3, 4])],
                |i, v| v + i as u8,
            )
            .unwrap();
        assert_eq!(both, [1, 2, 4, 5]);
        let half = Spatial::ChannelSlice {
            start: 1,
            end: 2,
            total: 2,
        }
        .apply(&[(&[1, 2, 1, 2], &both)], |_, v| v)
        .unwrap();
        assert_eq!(half, [4, 5]);
        let up = Spatial::Nearest { x: 2, y: 2 }
            .apply(&[(&[1, 1, 1, 2], &half)], |_, v| v)
            .unwrap();
        assert_eq!(up, [4, 4, 5, 5, 4, 4, 5, 5]);
    }

    #[test]
    fn general_nd_concat_slice_split_and_resize() {
        // 2D Concat on axis 1 (like openpilot v0.8.2 DM Concat_95)
        let c2 = Spatial::Concat { axis: 1 }
            .apply(
                &[(&[1, 2], &[10i32, 20]), (&[1, 3], &[30, 40, 50])],
                |_, v| v,
            )
            .unwrap();
        assert_eq!(c2, [10, 20, 30, 40, 50]);

        // 3D Concat on axis 0 and negative axis -1
        let c3 = Spatial::Concat { axis: -1 }
            .apply(&[(&[2, 1], &[1i32, 2]), (&[2, 2], &[3, 4, 5, 6])], |_, v| v)
            .unwrap();
        assert_eq!(c3, [1, 3, 4, 2, 5, 6]);

        // Strided Slice with negative end and INT64::MAX
        let sl = Spatial::Slice {
            starts: vec![1],
            ends: vec![i64::MAX],
            axes: vec![1],
            steps: vec![2],
        };
        assert_eq!(sl.shape(&[&[2, 5]]).unwrap(), vec![2, 2]);
        let s_out = sl
            .apply(&[(&[2, 5], &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9])], |_, v| v)
            .unwrap();
        assert_eq!(s_out, [1, 3, 6, 8]);

        // Opset-18 SplitChunk
        let sp = Spatial::SplitChunk {
            axis: 0,
            index: 1,
            num_outputs: 3,
        };
        assert_eq!(sp.shape(&[&[3, 2]]).unwrap(), vec![1, 2]);
        let sp_out = sp
            .apply(&[(&[3, 2], &[1, 2, 3, 4, 5, 6])], |_, v| v)
            .unwrap();
        assert_eq!(sp_out, [3, 4]);

        // Bilinear Resize
        let rz = Spatial::Resize {
            scales: vec![1.0, 1.0, 2.0, 2.0],
            sizes: vec![],
            linear: true,
            half_pixel: false,
            align_corners: true,
        };
        assert_eq!(rz.shape(&[&[1, 1, 2, 2]]).unwrap(), vec![1, 1, 4, 4]);
        let r_out = rz
            .apply_f32(&[(&[1, 1, 2, 2], &[0.0, 3.0, 6.0, 9.0])])
            .unwrap();
        assert!((r_out[0] - 0.0).abs() < 1e-5);
        assert!((r_out[1] - 1.0).abs() < 1e-5);
        assert!((r_out[3] - 3.0).abs() < 1e-5);
        assert!((r_out[15] - 9.0).abs() < 1e-5);
    }
}
