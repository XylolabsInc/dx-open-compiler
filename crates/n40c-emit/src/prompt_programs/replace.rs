// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Replace the prompt part of a finished projection.

use n40c_target::batched_super_chunk_lim;

use super::*;

pub(super) struct Replacement {
    pub shape: Shape,
    old_rows: Vec<usize>,
    old_separate_io: bool,
    rows: Vec<usize>,
    pub separate_io: bool,
}

impl Replacement {
    /// Read the dispatch before staging any entries. A pack can have different row counts
    /// in different projections, even for projections of the same shape.
    pub fn read(n40: &N40File, requested: &[usize], global4: bool) -> Result<Option<Self>> {
        let [bundle] = n40.bundles.as_slice() else {
            return Ok(None);
        };
        let TailSection::V8InbIvg { inb, ivg } = &bundle.tail else {
            return Ok(None);
        };
        if !ivg
            .iter()
            .any(|m| m.mode_id == 0x84 || global4 && m.mode_id == 0x83)
        {
            return Ok(None);
        }
        let mut shape = projection_shape(n40)?;
        let meta = metadata(n40)?;
        let dispatch = &meta["n40c_sim"]["gemm_variants_v1"];
        let variants = &ivg
            .first()
            .ok_or_else(|| err("missing variant group"))?
            .variants;
        if dispatch.is_null() && variants.len() == 1 {
            one_row_shape(n40)?;
            return Ok(None);
        }
        let records = dispatch["variants"]
            .as_array()
            .ok_or_else(|| err("missing variant metadata"))?;
        let limit = shape.knobs.max_k_tiles_per_super_chunk;
        ensure!(
            records.len() >= 2
                && records.len() == variants.len()
                && number(dispatch, "k_super_lim")? == limit
                && inb.iter().all(|e| (e.variant_id as usize) < records.len()),
            "inconsistent variant table"
        );
        shape.decode = match records[0].get("core_mode") {
            None => shape.prompt,
            Some(mode) if mode == "global4" && shape.prompt == CoreMode::Global8 => {
                CoreMode::Global4
            }
            Some(mode) => return Err(err(format!("unsupported decode mode {mode}"))),
        };
        let old_separate_io = records[1].get("io_addrs").is_some();
        let mut old_rows = Vec::new();
        for (id, (variant, record)) in variants.iter().zip(records).enumerate() {
            let rows = number(record, "rows")?;
            ensure!(
                variant.variant_idx as usize == id
                    && number(record, "id")? == id
                    && variant.conds == [row_condition(rows)],
                "inconsistent row dispatch for variant {id}"
            );
            if id == 0 {
                ensure!(
                    rows == 1
                        && record["input_layout"] == "row_major"
                        && record["output_layout"] == "row_major"
                        && number(record, "k_super_lim")? == limit
                        && record.get("io_addrs").is_none(),
                    "unexpected one-row metadata"
                );
                continue;
            }
            ensure!(
                (2..=2048).contains(&rows)
                    && old_rows.last().is_none_or(|&r| r < rows)
                    && record["input_layout"] == "planar_tile_major"
                    && record["output_layout"] == "planar_per_oc_tile"
                    && record.get("core_mode").is_none()
                    && record.get("io_addrs").is_some() == old_separate_io
                    && number(record, "k_super_lim")?
                        == batched_super_chunk_lim(rows as u32, shape.knobs.in_tile_bytes(), limit)
                            as usize,
                "unsupported prompt metadata for variant {id} ({rows} rows)"
            );
            let entries: Vec<_> = inb.iter().filter(|e| e.variant_id as usize == id).collect();
            let clusters = if shape.prompt == CoreMode::Global8 {
                2
            } else {
                1
            };
            check_clusters(&entries, clusters).map_err(|e| about(format!("variant {id}"), e))?;
            old_rows.push(rows);
        }
        let max_rows = number(dispatch, "max_rows")?;
        let capacity = Layout::of(n40)?.io_rows;
        ensure!(
            shape.decode == shape.prompt || capacity != 1,
            "--replace does not support Global4 decode with one-row decode I/O buffers"
        );
        ensure!(
            old_rows.last() == Some(&max_rows) && (old_separate_io || max_rows <= capacity),
            "inconsistent prompt buffer size or max_rows"
        );
        let rows = if requested.is_empty() {
            old_rows.clone()
        } else {
            requested.to_vec()
        };
        // A larger prompt can use its own buffers behind the code without moving decode.
        let separate_io = old_separate_io || rows.last().is_some_and(|&r| r > capacity);
        Ok(Some(Self {
            shape,
            old_rows,
            old_separate_io,
            rows,
            separate_io,
        }))
    }

    pub fn old_rows(&self) -> &[usize] {
        &self.old_rows
    }

    #[cfg(test)]
    pub fn apply(
        &self,
        n40: &N40File,
        adder: &mut PromptProgramAdder,
        reuse: bool,
    ) -> Result<(WithPrompt, Option<String>)> {
        let mut n40 = n40.clone();
        let (edited, comparison) = self.apply_in_place(&mut n40, adder, reuse)?;
        Ok((
            WithPrompt {
                n40,
                shape: edited.shape,
                reproduced: edited.reproduced,
            },
            comparison,
        ))
    }

    pub(super) fn apply_in_place(
        &self,
        n40: &mut N40File,
        adder: &PromptProgramAdder,
        reuse: bool,
    ) -> Result<(Edited, Option<String>)> {
        let mut shape = self.shape.clone();
        let (template, reproduced) = adder.prepare(n40, &shape)?;
        let start = programs_end(n40)?;
        // Prove that the original schedule can be reproduced before changing the schedule
        // or the rows. Compare all loaders, controllers, patches and regions as well as ISA.
        let original_rows = |reuse| ProgramRequest {
            rows: self.old_rows.clone(),
            start,
            separate_io: self.old_separate_io,
            reuse,
        };
        let baseline = template.programs(original_rows(false))?;
        let mut difference = prompt_difference(n40, &baseline)?;
        if reuse
            && difference.is_some()
            && prompt_difference(n40, template.programs(original_rows(true))?.as_ref())?.is_none()
        {
            // A second pass over an already converted pack can also be proved byte for byte.
            difference = None;
        }
        let mut comparison = None;
        if let Some(reason) = difference {
            // An older compiler may have emitted different programs. Compare at the original
            // row counts even when the caller requested another set of rows.
            let check = template.programs(original_rows(reuse))?;
            let mut rebuilt = PromptEdit::new(n40, &check, &self.old_rows, shape.knobs)?;
            let mut compared = 0;
            for &rows in &self.old_rows {
                compared += rows::compare_prompt_edit(n40, &mut rebuilt, &shape, rows, false)
                    .map_err(|e| about(&reason, e))?;
            }
            comparison = Some(format!(
                "{reason}, simulator matched {compared} prompt output bytes"
            ));
        }
        shape.knobs.reuse_prompt_inputs = reuse;
        let programs = template.programs(ProgramRequest {
            rows: self.rows.clone(),
            start,
            separate_io: self.separate_io,
            reuse,
        })?;
        let edited = PromptEdit::new(n40, &programs, &self.rows, shape.knobs)?
            .install(n40, shape, reproduced);
        if !reuse && self.rows == self.old_rows && comparison.is_none() {
            ensure!(
                !edited.changed,
                "rebuilding the original prompt changed the container"
            );
        }
        let report = validate_container(n40);
        ensure!(
            report.is_ok(),
            "invalid replacement: {:?}",
            report.errors().collect::<Vec<_>>()
        );
        Ok((edited, comparison))
    }
}

fn prompt_difference(n40: &N40File, programs: &PromptPrograms) -> Result<Option<String>> {
    let TailSection::V8InbIvg { inb, ivg } = &n40.bundles[0].tail else {
        return Err(err("missing @INB/@IVG"));
    };
    let old = &inb[decode_entries(n40)?.len()..];
    for (index, (a, b)) in old.iter().zip(&programs.inb).enumerate() {
        if a == b {
            continue;
        }
        check_order(old, &programs.inb)?;
        let what = if a.blob.data != b.blob.data {
            let offset = a
                .blob
                .data
                .iter()
                .zip(&b.blob.data)
                .position(|(x, y)| x != y)
                .unwrap_or(a.blob.data.len().min(b.blob.data.len()));
            let word = offset / 8;
            let decode = |entry: &InbEntry| program_words(entry).get(word).map(|w| w.decode());
            format!(
                "{:?} word {word} differs, original {:?}, compiled {:?}",
                a.blob.kind,
                decode(a),
                decode(b)
            )
        } else if a.patches != b.patches {
            "relocation patches differ".to_string()
        } else {
            "program placement or regions differ".to_string()
        };
        return Ok(Some(format!(
            "variant {} program {index}: {what}",
            a.variant_id
        )));
    }
    ensure!(
        old.len() == programs.inb.len(),
        "unexpected prompt program count"
    );
    if ivg[0].variants[1..] != programs.variants[..] {
        return Ok(Some("prompt @IVG records differ".into()));
    }
    let meta = metadata(n40)?;
    let records = meta["n40c_sim"]["gemm_variants_v1"]["variants"]
        .as_array()
        .ok_or_else(|| err("missing variant metadata"))?;
    // Map equality ignores key order, but the pack stores the encoded records.
    let encode = n40c_container::msgpack::encode_from_json;
    if encode(&json!(&records[1..])) != encode(&json!(&programs.metadata)) {
        return Ok(Some("prompt @MMA records differ".into()));
    }
    Ok(None)
}

/// Put back exactly the fields that can change and compare the serialized result with the
/// input entry. The one-row @INB, @IVG and @MMA records participate in this comparison.
#[cfg(test)]
pub(super) fn unchanged_except_prompts(old: &[u8], new: &[u8]) -> Result<bool> {
    let parse = |raw: &[u8]| N40File::parse(raw).map_err(|e| err(e.to_string()));
    let a = parse(old)?;
    let mut b = parse(new)?;
    ensure!(b.to_bytes() == new, "noncanonical output container");
    let old_meta = metadata(&a)?;
    let mut meta = metadata(&b)?;
    ensure!(
        MmaEntry::from_json(b.mma[0].schema_flags, &meta) == b.mma[0],
        "noncanonical output @MMA metadata"
    );
    let source = &old_meta["n40c_sim"]["gemm_variants_v1"];
    let dest = &mut meta["n40c_sim"]["gemm_variants_v1"];
    dest["max_rows"] = source["max_rows"].clone();
    let records = dest["variants"]
        .as_array_mut()
        .ok_or_else(|| err("missing variants"))?;
    records.truncate(1);
    records.extend(
        source["variants"]
            .as_array()
            .ok_or_else(|| err("missing variants"))?
            .iter()
            .skip(1)
            .cloned(),
    );
    b.mma[0] = MmaEntry::from_json(b.mma[0].schema_flags, &meta);
    let (
        TailSection::V8InbIvg {
            inb: previous,
            ivg: modes,
        },
        TailSection::V8InbIvg { inb, ivg },
    ) = (&a.bundles[0].tail, &mut b.bundles[0].tail)
    else {
        return Err(err("missing @INB/@IVG"));
    };
    inb.retain(|e| e.variant_id == 0);
    inb.extend(previous.iter().filter(|e| e.variant_id != 0).cloned());
    ivg[0].variants.truncate(1);
    ivg[0].variants.extend_from_slice(&modes[0].variants[1..]);
    Ok(b.to_bytes() == old)
}
