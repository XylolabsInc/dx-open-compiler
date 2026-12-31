// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Structural and 64-bit ISA stream differ for `.n40` containers.

use n40c_container::{BinBlob, BlobKind, N40File, TailSection};

use crate::isa::decode_stream;

#[derive(Debug, Clone)]
pub struct DiffEntry {
    pub path: String,
    pub detail: String,
}

/// Offset of the first byte that differs, or the shorter length if one file continues the other.
/// `None` if the bytes are equal.
pub fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let same = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    (a != b).then_some(same)
}

/// Most words listed per blob with `include_isa`.
const MAX_WORDS: usize = 16;

/// Compare every section of two `.n40` containers, and with `include_isa` list the instruction words
/// that differ. An empty result means the parsed contents are equal; the files can still differ in
/// bytes the parser does not keep.
pub fn diff_containers(a: &N40File, b: &N40File, include_isa: bool) -> Vec<DiffEntry> {
    let mut d = Diff {
        found: Vec::new(),
        include_isa,
    };
    let (ha, hb) = (&a.header, &b.header);
    d.value("header.reserved0", ha.reserved0, hb.reserved0);
    d.value(
        "header.format_version",
        ha.format_version,
        hb.format_version,
    );
    d.value("header.target_arch", ha.target_arch, hb.target_arch);
    d.value("header.flags", ha.flags, hb.flags);
    d.value(
        "header.compiler_version",
        ha.compiler_version_string(),
        hb.compiler_version_string(),
    );
    d.list("header.components", &ha.components, &hb.components);
    d.list("@MMA", &a.mma, &b.mma);
    d.same("@GCX", &a.gcx, &b.gcx);
    if a.bundles.len() != b.bundles.len() {
        d.value("@BDY.len", a.bundles.len(), b.bundles.len());
        return d.found;
    }

    for (bi, (ba, bb)) in a.bundles.iter().zip(&b.bundles).enumerate() {
        let at = |section: &str| format!("bundle[{bi}].{section}");
        d.same(&at("@MTA"), &ba.mta, &bb.mta);
        d.list(&at("@CRE"), &ba.cores, &bb.cores);
        d.list(&at("@IPT"), &ba.inputs, &bb.inputs);
        d.list(&at("@OPT"), &ba.outputs, &bb.outputs);
        d.list(&at("@SQL"), &ba.sql, &bb.sql);
        d.list(&at("@RMI"), &ba.rmi, &bb.rmi);
        d.list(&at("@CAD"), &ba.cad, &bb.cad);
        d.value(&at("@BIN.len"), ba.blobs.len(), bb.blobs.len());
        for (i, (xa, xb)) in ba.blobs.iter().zip(&bb.blobs).enumerate() {
            d.blob(&at(&format!("@BIN[{i}]")), xa, xb);
        }
        match (&ba.tail, &bb.tail) {
            (TailSection::V7Rlc(ra), TailSection::V7Rlc(rb)) => d.list(&at("@RLC"), ra, rb),
            (
                TailSection::V8InbIvg { inb: ia, ivg: va },
                TailSection::V8InbIvg { inb: ib, ivg: vb },
            ) => {
                d.value(&at("@INB.len"), ia.len(), ib.len());
                for (i, (xa, xb)) in ia.iter().zip(ib).enumerate() {
                    let path = at(&format!("@INB[{i}]"));
                    d.value(&format!("{path}.variant"), xa.variant_id, xb.variant_id);
                    d.blob(&path, &xa.blob, &xb.blob);
                    d.list(&format!("{path}.regions"), &xa.regions, &xb.regions);
                    d.list(&format!("{path}.patches"), &xa.patches, &xb.patches);
                }
                d.list(&at("@IVG"), va, vb);
            }
            _ => d.push(
                &at("tail"),
                "@RLC vs @INB and @IVG, or the other way round".into(),
            ),
        }
    }
    d.found
}

struct Diff {
    found: Vec<DiffEntry>,
    include_isa: bool,
}

impl Diff {
    fn push(&mut self, path: &str, detail: String) {
        let path = path.to_owned();
        self.found.push(DiffEntry { path, detail });
    }

    fn value<T: PartialEq + std::fmt::Display>(&mut self, path: &str, a: T, b: T) {
        if a != b {
            self.push(path, format!("{a} vs {b}"));
        }
    }

    fn same<T: PartialEq>(&mut self, path: &str, a: &T, b: &T) {
        if a != b {
            self.push(path, "differs".into());
        }
    }

    fn list<T: PartialEq>(&mut self, path: &str, a: &[T], b: &[T]) {
        if a.len() != b.len() {
            self.value(&format!("{path}.len"), a.len(), b.len());
        } else if let Some(i) = a.iter().zip(b).position(|(x, y)| x != y) {
            let count = a.iter().zip(b).filter(|(x, y)| x != y).count();
            self.push(
                path,
                format!("{count} of {} entries differ, first [{i}]", a.len()),
            );
        }
    }

    fn blob(&mut self, path: &str, a: &BinBlob, b: &BinBlob) {
        self.list(&format!("{path}.locs"), &a.locs, &b.locs);
        // The checksum is a byte sum: it does not see two bytes that changed places.
        if a.kind == b.kind && a.data == b.data {
            return;
        }
        let what = |x: &BinBlob| {
            let (kind, len) = (x.kind.label(), x.data.len());
            format!("{kind} ({len}B, csum=0x{:08x})", x.checksum)
        };
        let first = a.data.iter().zip(&b.data).position(|(x, y)| x != y);
        let first = first.unwrap_or(a.data.len().min(b.data.len()));
        self.push(
            path,
            format!("{} vs {}, first at byte 0x{first:x}", what(a), what(b)),
        );
        if self.include_isa
            && matches!(a.kind, BlobKind::Instructions | BlobKind::Bootstrap)
            && a.kind == b.kind
            && let (Ok(ia), Ok(ib)) = (decode_stream(&a.data), decode_stream(&b.data))
        {
            let words = ia.iter().zip(&ib).enumerate().filter(|(_, (x, y))| x != y);
            for (w, (x, y)) in words.take(MAX_WORDS) {
                let detail = format!("{}  !=  {}", x.decode(), y.decode());
                self.push(&format!("{path}[word 0x{w:x}]"), detail);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::first_difference;

    #[test]
    fn the_first_differing_byte_is_named() {
        assert_eq!(first_difference(b"abc", b"abc"), None);
        assert_eq!(first_difference(b"abc", b"abd"), Some(2));
        assert_eq!(first_difference(b"abc", b"ab"), Some(2));
        assert_eq!(first_difference(b"", b"a"), Some(0));
    }
}
