// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! COCO bbox evaluation for a fixed image manifest, all areas, maxDets=100.
//! The caller supplies the actual preprocessing transforms and NMS settings.

use anyhow::{Context, Result, ensure};
use clap::Args;
use n40c_container::N40File;
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, path::PathBuf};

#[derive(Args)]
pub struct Options {
    /// Container whose six @OPT descriptors correspond to the captured bytes.
    model: PathBuf,
    /// COCO instances JSON including all 80 category IDs.
    annotations: PathBuf,
    /// Tab-separated image_id, raw.i8, scale_x, scale_y, left, top. No header.
    manifest: PathBuf,
    #[arg(long)]
    confidence: f64,
    #[arg(long)]
    nms_iou: f64,
    /// Maximum retained detections per image across classes.
    #[arg(long)]
    max_det: usize,
    /// Keep all classes above threshold per anchor.
    #[arg(long)]
    multi_label: bool,
    /// Write COCO result JSON for the lane's reference evaluator.
    #[arg(short, long)]
    output: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug)]
struct Rect([f64; 4]);

impl Rect {
    fn area(self) -> f64 {
        let [l, t, r, b] = self.0;
        (r - l).max(0.) * (b - t).max(0.)
    }
    fn overlap(self, other: Self, crowd: bool) -> f64 {
        let [a, b, c, d] = self.0;
        let [l, t, r, h] = other.0;
        let inter = (c.min(r) - a.max(l)).max(0.) * (d.min(h) - b.max(t)).max(0.);
        let denom = if crowd {
            self.area()
        } else {
            self.area() + other.area() - inter
        };
        inter / denom.max(f64::MIN_POSITIVE)
    }

    fn image(self, transform: [f64; 4], [w, h]: [f64; 2]) -> Self {
        let [sx, sy, x, y] = transform;
        let [l, t, r, b] = self.0;
        Self([
            ((l - x) / sx).clamp(0., w),
            ((t - y) / sy).clamp(0., h),
            ((r - x) / sx).clamp(0., w),
            ((b - y) / sy).clamp(0., h),
        ])
    }
}

#[derive(Clone, Copy, Debug)]
struct Prediction {
    rect: Rect,
    score: f64,
    class: usize,
}

fn suppress(mut boxes: Vec<Prediction>, threshold: f64, limit: usize) -> Vec<Prediction> {
    boxes.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut keep: Vec<Prediction> = Vec::new();
    for p in boxes {
        if !keep
            .iter()
            .any(|q| p.class == q.class && p.rect.overlap(q.rect, false) > threshold)
        {
            keep.push(p);
            if keep.len() == limit {
                break;
            }
        }
    }
    keep
}

fn detect(opts: &Options, m: &N40File, raw: &[u8]) -> Result<Vec<Prediction>> {
    let result = n40c_emit::yolo::decode_yolo(m, raw).map_err(anyhow::Error::msg)?;
    ensure!(
        result.data.iter().all(|v| v.is_finite()),
        "non-finite prediction"
    );
    let n = result.shape[2];
    let mut boxes = Vec::new();
    for j in 0..n {
        let at = |i: usize| f64::from(result.data[i * n + j]);
        let (x, y, hw, hh) = (at(0), at(1), at(2) * 0.5, at(3) * 0.5);
        let rect = Rect([x - hw, y - hh, x + hw, y + hh]);
        let mut best = None;
        for class in 0..80 {
            let score = at(class + 4);
            if score <= opts.confidence {
                continue;
            }
            let p = Prediction { rect, score, class };
            if opts.multi_label {
                boxes.push(p);
            } else if best.is_none_or(|q: Prediction| p.score > q.score) {
                best = Some(p);
            }
        }
        boxes.extend(best);
    }
    Ok(suppress(boxes, opts.nms_iou, opts.max_det))
}

#[derive(Default)]
struct ClassStats {
    positives: usize,
    // (confidence, matched) per threshold. Ignore crowd-only matches.
    events: [Vec<(f64, bool)>; 10],
}

impl ClassStats {
    fn add_image(&mut self, gt: &[(Rect, bool)], preds: &[Prediction]) {
        self.positives += gt.iter().filter(|(_, crowd)| !*crowd).count();
        for (step, events) in self.events.iter_mut().enumerate() {
            let threshold = (50 + step * 5) as f64 / 100.;
            let mut taken = vec![false; gt.len()];
            for p in preds.iter().take(100) {
                let mut best = None;
                let mut best_iou = threshold;
                let mut in_crowd = false;
                for (i, &(r, crowd)) in gt.iter().enumerate() {
                    let iou = p.rect.overlap(r, crowd);
                    if crowd {
                        in_crowd |= iou >= threshold;
                    } else if !taken[i] && iou >= best_iou {
                        best_iou = iou;
                        best = Some(i);
                    }
                }
                if let Some(i) = best {
                    taken[i] = true;
                }
                if best.is_some() || !in_crowd {
                    events.push((p.score, best.is_some()));
                }
            }
        }
    }
    fn ap(&mut self) -> [f64; 10] {
        let mut scores = [0.; 10];
        for (score, events) in scores.iter_mut().zip(&mut self.events) {
            events.sort_by(|a, b| b.0.total_cmp(&a.0));
            // Best precision at each attained recall, then the right envelope.
            let mut precision = [0f64; 101];
            let mut tp = 0;
            for (j, &(_, hit)) in events.iter().enumerate() {
                tp += usize::from(hit);
                let bin = 100 * tp / self.positives;
                precision[bin] = precision[bin].max(tp as f64 / (j + 1) as f64);
            }
            for i in (0..100).rev() {
                precision[i] = precision[i].max(precision[i + 1]);
            }
            *score = precision.iter().sum::<f64>() / 101.;
        }
        scores
    }
}

pub fn run(opts: Options) -> Result<()> {
    ensure!(
        (0.0..=1.).contains(&opts.confidence)
            && (0.0..=1.).contains(&opts.nms_iou)
            && opts.max_det > 0,
        "invalid detection thresholds or limit"
    );
    let (_, model) = super::load_n40(&opts.model, Some(n40c_container::TargetProfile::Npu40Rb))?;
    let truth: Value = serde_json::from_slice(&fs::read(&opts.annotations)?)?;
    let mut ids: Vec<u64> = truth["categories"]
        .as_array()
        .context("missing categories")?
        .iter()
        .map(|c| c["id"].as_u64().context("invalid category"))
        .collect::<Result<_>>()?;
    ids.sort_unstable();
    ids.dedup();
    ensure!(
        ids.len() == 80,
        "expected all 80 categories in ascending ID class order"
    );
    let mut images = BTreeMap::new();
    for img in truth["images"].as_array().context("missing images")? {
        let size = [
            img["width"].as_f64().context("width")?,
            img["height"].as_f64().context("height")?,
        ];
        ensure!(size.iter().all(|&n| n > 0.), "invalid dimensions");
        images.insert(img["id"].as_u64().context("image id")?, size);
    }
    let mut rows = BTreeMap::new();
    for row in fs::read_to_string(&opts.manifest)?
        .lines()
        .filter(|s| !s.is_empty())
    {
        let cols: Vec<_> = row.split('\t').collect();
        let &[id, raw, sx, sy, left, top] = cols.as_slice() else {
            anyhow::bail!("expected six TSV fields")
        };
        let id = id.parse::<u64>()?;
        let t: [f64; 4] = [sx.parse()?, sy.parse()?, left.parse()?, top.parse()?];
        ensure!(
            images.contains_key(&id) && t[0] > 0. && t[1] > 0. && t.iter().all(|v| v.is_finite()),
            "invalid image or transform {id}"
        );
        ensure!(
            rows.insert(id, (PathBuf::from(raw), t)).is_none(),
            "duplicate image {id}"
        );
    }
    let mut gt: BTreeMap<(u64, usize), Vec<(Rect, bool)>> = BTreeMap::new();
    for a in truth["annotations"]
        .as_array()
        .context("missing annotations")?
    {
        let id = a["image_id"].as_u64().context("missing image_id")?;
        if !rows.contains_key(&id) {
            continue;
        }
        let class = ids
            .binary_search(&a["category_id"].as_u64().context("missing category_id")?)
            .ok()
            .context("unknown category")?;
        let [x, y, w, h]: [f64; 4] = serde_json::from_value(a["bbox"].clone())?;
        let crowd = a["iscrowd"].as_u64() == Some(1);
        gt.entry((id, class))
            .or_default()
            .push((Rect([x, y, x + w, y + h]), crowd));
    }
    drop(truth);
    let mut stats: [ClassStats; 80] = std::array::from_fn(|_| ClassStats::default());
    let mut results = Vec::new();
    for (&id, (path, t)) in &rows {
        let mut grouped: [Vec<Prediction>; 80] = std::array::from_fn(|_| vec![]);
        for mut p in detect(
            &opts,
            &model,
            &fs::read(path).with_context(|| path.display().to_string())?,
        )? {
            p.rect = p.rect.image(*t, images[&id]);
            grouped[p.class].push(p);
            if opts.output.is_some() {
                let [x, y, r, b] = p.rect.0;
                results.push(json!({"image_id":id,"category_id":ids[p.class],"bbox":[x,y,r-x,b-y],"score":p.score}));
            }
        }
        for (c, s) in stats.iter_mut().enumerate() {
            s.add_image(gt.get(&(id, c)).map_or(&[], Vec::as_slice), &grouped[c]);
        }
    }
    let scores: Vec<_> = stats
        .iter_mut()
        .filter(|s| s.positives > 0)
        .map(ClassStats::ap)
        .collect();
    ensure!(!scores.is_empty(), "no non-crowd boxes in this manifest");
    if let Some(path) = opts.output {
        serde_json::to_writer(fs::File::create(path)?, &results)?;
    }
    println!(
        "images={} classes={} AP50={:.4}% mAP50-95={:.4}%",
        rows.len(),
        scores.len(),
        scores.iter().map(|s| s[0]).sum::<f64>() * 100. / scores.len() as f64,
        scores.iter().flatten().sum::<f64>() * 10. / scores.len() as f64
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolation_crowds_and_overlap_thresholds() {
        let p = Prediction {
            rect: Rect([0., 0., 10., 10.]),
            class: 0,
            score: 0.8,
        };
        let mut s = ClassStats::default();
        // IoU exactly 0.50 with one of two GT boxes. Recall reaches 0.5.
        s.add_image(
            &[
                (Rect([0., 0., 10., 20.]), false),
                (Rect([20., 20., 30., 30.]), false),
            ],
            &[p],
        );
        s.add_image(
            &[(Rect([0., 0., 20., 20.]), true)],
            &[Prediction { score: 0.99, ..p }],
        );
        let ap = s.ap();
        assert_eq!(ap[0], 51. / 101.);
        assert_eq!(&ap[1..], &[0.; 9]);
        let mut perfect = ClassStats::default();
        perfect.add_image(&[(p.rect, false)], &[p]);
        assert_eq!(perfect.ap(), [1.; 10]);
    }

    #[test]
    fn inverse_letterbox_and_class_aware_nms() {
        let p = Prediction {
            rect: Rect([4., 6., 16., 20.]),
            class: 0,
            score: 0.8,
        };
        let other = Prediction { class: 1, ..p };
        assert_eq!(suppress(vec![p, p, other], 0.5, 100).len(), 2);
        assert_eq!(p.rect.image([2., 2., 4., 2.], [5., 8.]).0, [0., 2., 5., 8.]);
    }
}
