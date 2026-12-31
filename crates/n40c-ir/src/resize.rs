// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! ONNX `Resize` coordinates. They are worked out at compile time, in FP32 and in the order
//! onnxruntime uses, so that ties between two source pixels fall the same way.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Coord {
    HalfPixel,
    HalfPixelSymmetric,
    PytorchHalfPixel,
    TfHalfPixelForNn,
    Asymmetric,
    AlignCorners,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NearestMode {
    RoundPreferFloor,
    RoundPreferCeil,
    Floor,
    Ceil,
    /// `Upsample`, and `Resize` of opset 10.
    CeilIfShrinking,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Resampling {
    Linear,
    Cubic { a: f32, exclude_outside: bool },
}

/// One resized axis.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Axis {
    pub input: usize,
    pub output: usize,
    pub scale: f32,
}

impl Axis {
    /// The output length is `input * scale` without rounding, so the scale can be recovered
    /// from the two lengths.
    pub fn is_exact(&self) -> bool {
        self.input as f32 * self.scale == self.output as f32
    }

    pub fn is_unchanged(&self) -> bool {
        self.input == self.output && self.scale == 1.0
    }
}

pub(crate) fn source_position(coord: Coord, ax: &Axis, out: usize) -> f32 {
    let x = out as f32;
    match coord {
        Coord::HalfPixel => (x + 0.5) / ax.scale - 0.5,
        Coord::HalfPixelSymmetric => {
            // Center the rounded output size on the input. The last step is FP64 in onnxruntime.
            let adjustment = ax.output as f32 / (ax.scale * ax.input as f32);
            let offset = ax.input as f32 / 2.0 * (1.0 - adjustment);
            (f64::from(offset) + (f64::from(x) + 0.5) / f64::from(ax.scale) - 0.5) as f32
        }
        Coord::PytorchHalfPixel if ax.output > 1 => (x + 0.5) / ax.scale - 0.5,
        Coord::PytorchHalfPixel => 0.0,
        Coord::TfHalfPixelForNn => (x + 0.5) / ax.scale,
        Coord::Asymmetric => x / ax.scale,
        Coord::AlignCorners if ax.output == 1 => 0.0,
        Coord::AlignCorners => x * (ax.input - 1) as f32 / (ax.output - 1) as f32,
    }
}

/// Source index of every output position of a nearest-neighbour axis.
pub(crate) fn nearest_indices(coord: Coord, mode: NearestMode, ax: &Axis) -> Vec<usize> {
    (0..ax.output)
        .map(|o| {
            // An axis with scale 1 is copied, whatever the coordinates say.
            if ax.is_unchanged() {
                return o;
            }
            let x = source_position(coord, ax, o);
            // The division can miss a tie by a rounding error; onnxruntime allows this much.
            let tie = (x - x.floor() - 0.5).abs() <= 1e-6;
            let i = match mode {
                NearestMode::Floor => x.floor(),
                NearestMode::CeilIfShrinking if ax.scale < 1.0 => x.ceil(),
                NearestMode::CeilIfShrinking => x.floor(),
                NearestMode::Ceil => x.ceil(),
                NearestMode::RoundPreferCeil if tie => x.ceil(),
                NearestMode::RoundPreferFloor if tie => x.floor(),
                NearestMode::RoundPreferCeil | NearestMode::RoundPreferFloor => x.round(),
            };
            (i.max(0.0) as usize).min(ax.input - 1)
        })
        .collect()
}

/// Source positions and factors of every output position of an interpolated axis.
pub(crate) fn table(coord: Coord, method: Resampling, ax: &Axis) -> (Vec<f32>, Vec<f32>) {
    let last = ax.input as isize - 1;
    let (mut index, mut weight) = (Vec::new(), Vec::new());
    for o in 0..ax.output {
        let x = source_position(coord, ax, o);
        match method {
            Resampling::Linear => {
                let x = x.clamp(0.0, last as f32);
                let (at, part) = (x.floor(), x - x.floor());
                index.extend([at, (at + 1.0).min(last as f32)]);
                weight.extend([1.0 - part, part]);
            }
            Resampling::Cubic { a, exclude_outside } => {
                let (at, part) = (x.floor() as isize, x - x.floor());
                let near = |t: f32| ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0;
                let far = |t: f32| ((a * t - 5.0 * a) * t + 8.0 * a) * t - 4.0 * a;
                let mut w = [
                    far(1.0 + part),
                    near(part),
                    near(1.0 - part),
                    far(2.0 - part),
                ];
                if exclude_outside {
                    for (k, w) in w.iter_mut().enumerate() {
                        if !(0..=last).contains(&(at - 1 + k as isize)) {
                            *w = 0.0;
                        }
                    }
                    let sum: f32 = w.iter().sum();
                    w = w.map(|w| w / sum);
                }
                index.extend((-1..3).map(|k| (at + k).clamp(0, last) as f32));
                weight.extend(w);
            }
        }
    }
    (index, weight)
}

/// The factor of an axis that repeats every source element the same number of times.
pub(crate) fn repeat_factor(ax: &Axis, indices: &[usize]) -> Option<usize> {
    let k = ax.output / ax.input;
    (k > 0 && ax.output == k * ax.input && indices.iter().enumerate().all(|(o, &i)| i == o / k))
        .then_some(k)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_nearest_downscale_picks_the_pixel_below_a_tie() {
        // 4 -> 2 with half_pixel: positions 0.5 and 2.5, ties that go down.
        let ax = Axis {
            input: 4,
            output: 2,
            scale: 0.5,
        };
        let pick = |m| nearest_indices(Coord::HalfPixel, m, &ax);
        assert_eq!(pick(NearestMode::RoundPreferFloor), [0, 2]);
        assert_eq!(pick(NearestMode::RoundPreferCeil), [1, 3]);
        assert_eq!(repeat_factor(&ax, &[0, 2]), None);
    }

    #[test]
    fn whole_factors_are_repeats_with_the_default_attributes() {
        for k in 1..6 {
            let ax = Axis {
                input: 7,
                output: 7 * k,
                scale: k as f32,
            };
            let idx = nearest_indices(Coord::HalfPixel, NearestMode::RoundPreferFloor, &ax);
            assert_eq!(repeat_factor(&ax, &idx), Some(k));
        }
    }
}
