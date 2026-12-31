// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Host tail for the public 80-class YOLOv8n detection export.

use n40c_calib::TensorF32;
use n40c_container::{N40File, TensorDesc};
use n40c_quant::PortableMath;

fn value(desc: &TensorDesc, q: u8, c: usize) -> f32 {
    let zero = i32::from(desc.zero_points.first().copied().unwrap_or(0));
    let scale = desc.scales[if desc.scales.len() == 1 { 0 } else { c }];
    (i32::from(q as i8) - zero) as f32 * scale
}

fn distances(desc: &TensorDesc, logits: &[u8]) -> [f32; 4] {
    std::array::from_fn(|side| {
        let offset = side * 16;
        let values: [f32; 16] =
            std::array::from_fn(|i| value(desc, logits[offset + i], offset + i));
        let peak = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let (mut total, mut sum) = (0., 0.);
        for (bin, v) in values.iter().enumerate() {
            let exp = (v - peak).p_exp();
            total += exp;
            sum += bin as f32 * exp;
        }
        sum / total
    })
}

/// Input is six logical HWC buffers in @OPT order. Decode the four
/// distributions, apply the half-cell grid and strides, and sigmoid the
/// class logits. Return [1,84,anchors] (center x/y, width, height, scores).
pub fn decode_yolo(file: &N40File, raw: &[u8]) -> Result<TensorF32, String> {
    let b = file.bundles.first().ok_or("missing bundle")?;
    let [ih, iw, _] = b.inputs.first().ok_or("missing image input")?.logical_shape;
    if b.outputs.len() != 6 || !raw.len().is_multiple_of(144) {
        return Err("expected three pairs of box and class heads".into());
    }
    let n = raw.len() / 144;
    let mut data = vec![0.; 84 * n];
    let mut first = 0;
    for (level, pair) in b.outputs.as_chunks::<2>().0.iter().enumerate() {
        let [boxes, scores] = pair;
        let stride = 8u32 << level;
        let [h, w, c] = boxes.logical_shape;
        if c != 64
            || h == 0
            || w == 0
            || h.checked_mul(stride) != Some(ih)
            || w.checked_mul(stride) != Some(iw)
            || scores.logical_shape != [h, w, 80]
            || pair
                .iter()
                .any(|d| d.scales.len() != 1 && d.scales.len() != d.logical_shape[2] as usize)
        {
            return Err(format!("invalid YOLO level {level} geometry or scales"));
        }
        let cells = h as usize * w as usize;
        if cells > n - first {
            return Err("truncated YOLO heads".into());
        }
        let start = first * 144;
        let classes = start + cells * 64;
        for j in 0..cells {
            let anchor = first + j;
            let [l, t, r, b] = distances(boxes, &raw[start + j * 64..][..64]);
            let x = (j % w as usize) as f32 + 0.5;
            let y = (j / w as usize) as f32 + 0.5;
            for (axis, v) in [x + (r - l) * 0.5, y + (b - t) * 0.5, l + r, t + b]
                .iter()
                .enumerate()
            {
                data[axis * n + anchor] = v * stride as f32;
            }
            for k in 0..80 {
                let logit = value(scores, raw[classes + j * 80 + k], k);
                data[(4 + k) * n + anchor] = 1. / (1. + (-logit).p_exp());
            }
        }
        first += cells;
    }
    if first != n {
        return Err("unexpected trailing YOLO data".into());
    }
    Ok(TensorF32 {
        shape: vec![1, 84, n],
        data,
    })
}
