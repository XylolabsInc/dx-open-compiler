// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Schema v1 and the parameter catalog for the device policies implemented by replay.

use std::collections::BTreeMap;

use serde::{Deserialize, Deserializer, Serialize};

use super::scoreboard::UNITS;
use super::{TimingError, Unit};

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(transparent)]
pub struct Platform(#[serde(deserialize_with = "unique_map")] pub BTreeMap<String, String>);

impl Platform {
    /// Identity for a device-only nominal simulator scenario.
    pub fn simulator_default() -> Self {
        Self(
            [
                ("board", "PCIe NPU card"),
                ("firmware", "simulator"),
                ("driver", "device-only"),
                ("runtime", "device-only"),
                ("compiler", "n40c"),
                ("iommu", "device-only"),
                ("pcie", "device-only"),
                ("clock_trace", "given"),
                ("host", "device-only"),
                ("fit_rev", "unfitted"),
            ]
            .map(|(k, v)| (k.to_owned(), v.to_owned()))
            .into(),
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum HazardMode {
    Strict,
    Exploratory,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Status {
    Fixed,
    Fitted,
    Bounded,
    Assumed,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Parameter {
    pub unit: String,
    pub range: [f64; 2],
    // These fields are required by the schema, including when their value is null.
    #[serde(deserialize_with = "Option::deserialize")]
    pub estimate: Option<f64>,
    #[serde(deserialize_with = "Option::deserialize")]
    pub ci95: Option<[f64; 2]>,
    pub status: Status,
    pub evidence: Vec<String>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct File {
    pub version: u32,
    pub platform: Platform,
    pub train: String,
    pub holdout: String,
    #[serde(deserialize_with = "unique_map")]
    pub policy: BTreeMap<String, String>,
    #[serde(deserialize_with = "unique_map")]
    pub params: BTreeMap<String, Parameter>,
}

fn unique_map<'de, D, T>(d: D) -> Result<BTreeMap<String, T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    struct Unique<T>(std::marker::PhantomData<T>);
    impl<'de, T: Deserialize<'de>> serde::de::Visitor<'de> for Unique<T> {
        type Value = BTreeMap<String, T>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("an object with unique field names")
        }
        fn visit_map<M: serde::de::MapAccess<'de>>(
            self,
            mut m: M,
        ) -> Result<Self::Value, M::Error> {
            let mut entries = BTreeMap::new();
            while let Some((k, v)) = m.next_entry::<String, T>()? {
                if entries.insert(k.clone(), v).is_some() {
                    return Err(serde::de::Error::custom(format!("duplicate key {k}")));
                }
            }
            Ok(entries)
        }
    }
    d.deserialize_map(Unique(std::marker::PhantomData))
}

#[derive(Clone)]
pub struct Calibration {
    params: BTreeMap<String, Parameter>,
    pub hazard: HazardMode,
    pub platform: Platform,
    pub train: String,
    pub holdout: String,
    /// The sample or explicitly supplied constant clock for conversion to ns.
    pub clock_mhz: Option<f64>,
    pub(crate) clock_source: Option<&'static str>,
    pub(crate) finite: bool,
    pub(crate) assumed: bool,
    pub(crate) unit_cost: bool,
    pub(crate) token_start_credit: bool,
    pub completion: Option<CompletionModel>,
}

/// First completion level and period, expressed relative to driver POST_INFER.
/// The first transition is a threshold on elapsed device work.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct CompletionModel {
    pub period_ns: f64,
    pub phase_ns: f64,
    pub threshold_ns: f64,
    /// With a tail, the lattice stops after its second level: past the threshold a program
    /// completes at the later of that level and HALT plus the tail.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tail_ns: Option<f64>,
}

impl CompletionModel {
    /// Project HALT onto the configured completion lattice without changing device cycles.
    pub fn predict_ns(self, halt_ns: f64) -> f64 {
        let level = ((halt_ns - self.threshold_ns) / self.period_ns)
            .ceil()
            .max(0.0);
        match self.tail_ns {
            Some(tail) if level >= 1.0 => (self.phase_ns + self.period_ns).max(halt_ns + tail),
            _ => self.phase_ns + self.period_ns * level,
        }
    }
}

pub(crate) fn invalid(message: impl Into<String>) -> TimingError {
    TimingError::Calibration(message.into())
}

impl Calibration {
    pub(crate) fn get(&self, name: &str) -> Result<f64, TimingError> {
        self.params
            .get(name)
            .ok_or_else(|| invalid(format!("missing active parameter {name}")))?
            .estimate
            .ok_or_else(|| invalid(format!("parameter {name} needs a sample or estimate")))
    }

    pub(crate) fn contains(&self, name: &str) -> bool {
        self.params.contains_key(name)
    }

    pub(crate) fn limits(&self, unit: Unit) -> Result<(usize, usize), TimingError> {
        if !self.finite {
            return Ok((usize::MAX, usize::MAX));
        }
        Ok((
            self.get(&format!("Q.{unit}"))? as usize,
            self.get(&format!("A.{unit}"))? as usize,
        ))
    }

    pub fn set_clock_mhz(&mut self, mhz: f64) -> Result<(), TimingError> {
        if !mhz.is_finite() || mhz <= 0.0 || !(1000.0 * u64::MAX as f64 / mhz).is_finite() {
            return Err(invalid(
                "clock must be finite, positive and convertible to ns",
            ));
        }
        self.clock_mhz = Some(mhz);
        self.clock_source = Some("given");
        Ok(())
    }

    /// Names that [`Self::built_in`] knows. The first one is `default`.
    pub const BUILT_IN: [&str; 2] = ["nominal", "unit"];

    /// A nominal calibration shipped with this crate: `default` or one of [`Self::BUILT_IN`].
    /// `None` for any other name.
    pub fn built_in(name: &str) -> Option<Self> {
        let json: &[u8] = match name {
            "default" | "nominal" => include_bytes!("calibration/nominal.json"),
            "unit" => include_bytes!("calibration/unit.json"),
            _ => return None,
        };
        let doc: File = serde_json::from_slice(json).expect("built-in calibration");
        Some(load(json, &doc.platform).expect("built-in calibration"))
    }

    /// One cycle for every event: for questions that don't depend on time.
    pub(crate) fn unit() -> Self {
        let mut cal = load(
            include_bytes!("calibration/unit.json"),
            &Platform::simulator_default(),
        )
        .unwrap();
        cal.unit_cost = true;
        cal.hazard = HazardMode::Exploratory;
        cal
    }

    #[cfg(test)]
    pub(crate) fn estimate(&mut self, name: &str, estimate: f64) {
        let p = self.params.get_mut(name).unwrap();
        p.estimate = Some(estimate);
    }

    #[cfg(test)]
    pub(crate) fn test_rates(&mut self, rate: f64) {
        for p in self.params.values_mut().filter(|p| p.unit == "B/cycle") {
            p.estimate = Some(rate);
        }
    }

    #[cfg(test)]
    pub(crate) fn test_limits(&mut self, q: usize, a: usize) {
        self.finite = true;
        for unit in UNITS {
            for (key, value) in [(format!("Q.{unit}"), q), (format!("A.{unit}"), a)] {
                self.params.insert(
                    key,
                    Parameter {
                        unit: "count".into(),
                        range: [value as f64; 2],
                        estimate: Some(value as f64),
                        ci95: None,
                        status: Status::Fixed,
                        evidence: vec!["test".into()],
                    },
                );
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Spec {
    pub unit: &'static str,
    pub range: [f64; 2],
}

const SETUP: Spec = Spec {
    unit: "cycle",
    range: [0.0, 65536.0],
};
const DELAY: Spec = Spec {
    unit: "cycle",
    range: [0.0, 1024.0],
};
const SPACING: Spec = Spec {
    unit: "cycle",
    range: [1.0, 128.0],
};
const COUNT: Spec = Spec {
    unit: "count",
    range: [1.0, 256.0],
};
const RATE: Spec = Spec {
    unit: "B/cycle",
    range: [0.0625, 4096.0],
};
const CLOCK: Spec = Spec {
    unit: "MHz",
    range: [1.0, 10_000.0],
};
const fn slope(unit: &'static str) -> Spec {
    Spec {
        unit,
        range: [0.0, 4096.0],
    }
}

pub(crate) const SPACES: [&str; 12] = [
    "ddr",
    "act",
    "weight",
    "param",
    "lut",
    "dummy",
    "local_imem",
    "global_imem",
    "scratch",
    "broadcast_param",
    "broadcast_scratch",
    "l2",
];
pub(crate) const DIRECTIONS: [&str; 3] = ["read", "write", "combined"];
pub(crate) const DMA_TERMS: [(&str, Spec); 9] = [
    ("cmd_ii", SETUP),
    ("desc_ii", slope("cycle/line")),
    ("setup", SETUP),
    ("line", slope("cycle/line")),
    ("src_gap", slope("cycle/line")),
    ("dst_gap", slope("cycle/line")),
    ("align", slope("cycle/line")),
    ("page", slope("cycle/line")),
    ("tail", SETUP),
];

pub(crate) const ROUTES: &[&str] = &[
    "dma.u0.ddr.act",
    "dma.u0.ddr.dummy",
    "dma.u1.ddr.weight",
    "dma.u1.ddr.param",
    "dma.u1.ddr.lut",
    "dma.u1.ddr.local_imem",
    "dma.u1.ddr.act",
    "dma.u3.act.act",
    "dma.u4.act.act",
    "dma.u5.act.ddr",
    "dma.u5.dummy.ddr",
    "dma.global.u0.ddr.global_imem",
    "dma.global.u0.ddr.local_imem",
    "dma.global.u0.ddr.scratch",
    "dma.global.u0.scratch.broadcast_scratch",
    "dma.global.u0.ddr.broadcast_param",
    "dma.global.u0.ddr.broadcast_scratch",
    "dma.global.u0.ddr.l2",
    "dma.global.u1.ddr.broadcast_param",
    "dma.global.u1.ddr.local_imem",
    "dma.global.u1.ddr.scratch",
    "dma.global.u1.ddr.broadcast_scratch",
    "dma.global.u3.scratch.broadcast_scratch",
    "dma.global.u3.ddr.local_imem",
];

pub(crate) const CONTROL_LOCAL: [(u32, u16, u16); 4] = [
    (0, 0x1800, 0),
    (0, 0x0820, 0x1800),
    (0, 0x0840, 0x0840),
    (0, 0x1840, 0x0840),
];
pub(crate) const CONTROL_GLOBAL: [(u32, u16, u16); 9] = [
    (2, 0x0021, 0),
    (0, 0x0010, 0x03c8),
    (0, 0x0010, 0x0410),
    (0, 0x0410, 0x0010),
    (0, 0x0011, 0x0010),
    (0, 0x03d0, 0x0011),
    (0, 0x0011, 0x03d0),
    (0, 0x0410, 0x03d0),
    (0, 0x0011, 0x0410),
];

pub(crate) fn ctl_name(controller: bool, sub: u32, sig: u16, wait: u16) -> String {
    let role = if controller { "global" } else { "local" };
    format!("ctl70.{role}.{sub}.{sig:04x}.{wait:04x}")
}

fn catalog(finite: bool) -> BTreeMap<String, Spec> {
    let mut names = BTreeMap::new();
    let mut add = |name: &str, spec: Spec| {
        names.insert(name.to_owned(), spec);
    };
    for unit in UNITS {
        if finite {
            add(&format!("Q.{unit}"), COUNT);
            add(&format!("A.{unit}"), COUNT);
        }
        add(&format!("front.{unit}"), SPACING);
        if let Unit::Dma(u) = unit {
            add(&format!("sync.u{u}"), SETUP);
        }
    }
    for sc in [
        "20",
        "24",
        "2c",
        "2e",
        "48.0",
        "48.1",
        "48.2",
        "48.4",
        "48.8",
        "48.9",
        "48.a",
        "49.0",
        "4c.0",
        "4c.20",
        "4d.0",
        "dep.immediate",
        "dep.dynamic",
        "08",
        "77",
    ] {
        add(&format!("front.{sc}"), SPACING);
        add(&format!("scalar.II.{sc}"), SPACING);
        add(&format!("scalar.L.{sc}"), DELAY);
    }
    for sc in ["branch", "stall", "fence", "halt"] {
        add(&format!("front.{sc}"), SPACING);
    }
    for d in [
        "br_base",
        "br_taken",
        "stall",
        "fence",
        "halt",
        "token_step",
    ] {
        add(d, DELAY);
    }
    for d in [
        "init_mac",
        "partial",
        "prime_sfu",
        "kick_ii",
        "kick_write",
        "kick_wake",
        "helper",
        "doorbell.local",
        "doorbell.global",
    ] {
        add(d, SETUP);
    }
    for (global, tuples) in [
        (false, CONTROL_LOCAL.as_slice()),
        (true, CONTROL_GLOBAL.as_slice()),
    ] {
        for &(sub, sig, wait) in tuples {
            add(&ctl_name(global, sub, sig, wait), SETUP);
        }
    }
    for x in ["II", "L"] {
        add(&format!("mac.{x}.reset"), SETUP);
        for w in [8, 4, 2] {
            for a in [8, 16] {
                for o in [8, 16] {
                    for (term, spec) in [
                        ("m0", SETUP),
                        ("kt", slope("cycle/tile")),
                        ("row", slope("cycle/row")),
                        ("rk", slope("cycle/row/tile")),
                        ("pad", slope("cycle/row/tile")),
                    ] {
                        add(&format!("mac.{x}.{term}.W{w}.A{a}.O{o}"), spec);
                    }
                }
            }
        }
        for o in [8, 16] {
            add(&format!("out.{x}.out0.O{o}"), SETUP);
            add(&format!("out.{x}.out_row.O{o}"), slope("cycle/row"));
        }
        for flag in ["00", "01", "03"] {
            add(&format!("out.{x}.post.{flag}"), slope("cycle/row"));
        }
        for flag in ["00", "18"] {
            for (term, spec) in [
                ("v0", SETUP),
                ("pixel", slope("cycle/pixel")),
                ("tap", slope("cycle/tap")),
                ("skip", slope("cycle/tap")),
            ] {
                add(&format!("vec.{x}.{term}.{flag}"), spec);
            }
        }
        add(&format!("vec.{x}.scatter"), slope("cycle/row"));
        add(&format!("vec.{x}.pwl"), slope("cycle/pixel"));
        add(&format!("sfu.{x}.f0"), SETUP);
        add(&format!("sfu.{x}.line"), slope("cycle/line"));
        add(&format!("sfu.{x}.tile"), slope("cycle/tile"));
    }
    for route in ROUTES {
        for (term, spec) in DMA_TERMS {
            add(&format!("{route}.{term}"), spec);
        }
        add(&format!("{route}.rate"), RATE);
    }
    for (fabric, spaces) in [
        ("ddr", ["core", "cluster", "chip", "bank"].as_slice()),
        ("sram", ["core", "cluster", "chip"].as_slice()),
    ] {
        for space in spaces {
            for dir in DIRECTIONS {
                add(&format!("{fabric}.{space}.{dir}"), RATE);
            }
        }
    }
    for space in &SPACES[1..] {
        for dir in DIRECTIONS {
            add(&format!("sram.{space}.{dir}"), RATE);
        }
    }
    names
}

// Optional routes and physical caps use the same term catalog as the required defaults.
fn extra(name: &str) -> Option<Spec> {
    let parts: Vec<_> = name.split('.').collect();
    match parts.as_slice() {
        ["clock", "mhz"] => Some(CLOCK),
        ["dma", "pair", "serial_line"] => Some(Spec {
            unit: "B",
            range: [0.0, 1_048_576.0],
        }),
        ["dma", "pair", "overlap"] => Some(SETUP),
        ["out", "L", "over_row", "O8" | "O16"] => Some(slope("cycle/row")),
        ["out", "L", "over_from", "O8" | "O16"] => Some(slope("row")),
        ["Q" | "A", unit] if UNITS.iter().any(|u| u.to_string() == *unit) => Some(COUNT),
        ["fit", "scalar", "add" | "loop" | "stall"] => Some(DELAY),
        [
            "completion",
            "period_ns" | "phase_ns" | "threshold_ns" | "tail_ns",
        ]
        | [
            "host",
            "single" | "global4" | "global8",
            "submit_residual_ns",
        ] => Some(Spec {
            unit: "ns",
            range: [0.0, 1_000_000.0],
        }),
        ["ddr", "bank", n, dir]
            if n.parse::<u8>()
                .is_ok_and(|b| (8..=15).contains(&b) && b.to_string() == *n)
                && DIRECTIONS.contains(dir) =>
        {
            Some(RATE)
        }
        ["ddr" | "sram", "cluster", "0" | "1", dir] if DIRECTIONS.contains(dir) => Some(RATE),
        ["sram", "act", "0" | "1" | "2" | "3" | "4" | "5", dir]
        | ["sram", "weight", "0" | "1", dir]
            if DIRECTIONS.contains(dir) =>
        {
            Some(RATE)
        }
        ["dma", fields @ .., term] => {
            let (global, fields) = if fields.first() == Some(&"global") {
                (true, &fields[1..])
            } else {
                (false, fields)
            };
            let [unit, src, dst, selector @ ..] = fields else {
                return None;
            };
            if !matches!(*unit, "u0" | "u1" | "u3" | "u4" | "u5")
                || !SPACES.contains(src)
                || !SPACES.contains(dst)
                || (!global
                    && [*src, *dst].iter().any(|s| {
                        matches!(
                            *s,
                            "global_imem"
                                | "scratch"
                                | "broadcast_param"
                                | "broadcast_scratch"
                                | "l2"
                        )
                    }))
            {
                return None;
            }
            if !selector.is_empty() {
                let [s, d] = selector else {
                    return None;
                };
                let valid = |s: &str, space: &str| {
                    s.strip_prefix('b')
                        .and_then(|b| u8::from_str_radix(b, 16).ok())
                        .is_some_and(|b| {
                            if space == "ddr" {
                                (8..=15).contains(&b)
                            } else {
                                b == 0 || (global && b == 1)
                            }
                        })
                        && s.len() == 2
                };
                if !valid(s, src) || !valid(d, dst) {
                    return None;
                }
            }
            if *term == "rate" {
                Some(RATE)
            } else {
                DMA_TERMS
                    .iter()
                    .find(|(k, _)| k == term)
                    .map(|(_, spec)| *spec)
            }
        }
        _ => None,
    }
}

fn digest(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}
fn range_ok([a, b]: [f64; 2], floor: f64) -> bool {
    a.is_finite() && b.is_finite() && a >= floor && a <= b
}

pub fn load(json: &[u8], platform: &Platform) -> Result<Calibration, TimingError> {
    let doc: File = serde_json::from_slice(json)?;
    if doc.version != 1 {
        return Err(invalid(format!("unsupported version {}", doc.version)));
    }
    for key in [
        "board",
        "firmware",
        "driver",
        "runtime",
        "compiler",
        "iommu",
        "pcie",
        "clock_trace",
        "host",
        "fit_rev",
    ] {
        if !doc.platform.0.contains_key(key) {
            return Err(invalid(format!("platform missing {key}")));
        }
    }
    if doc.platform.0.values().any(|s| s.trim().is_empty()) {
        return Err(invalid("empty platform field"));
    }
    if &doc.platform != platform || doc.platform.0["board"] != "PCIe NPU card" {
        return Err(invalid("platform mismatch"));
    }
    if !digest(&doc.train) || !digest(&doc.holdout) {
        return Err(invalid("invalid manifest digest"));
    }
    for (key, value) in [
        ("retire", "fifo"),
        ("mac_join", "joint"),
        ("arbiter", "max_min"),
    ] {
        if doc.policy.get(key).map(String::as_str) != Some(value) {
            return Err(invalid(format!("policy {key} must be {value}")));
        }
    }
    let token_start_credit = match doc.policy.get("credit").map(String::as_str) {
        Some("completion") => false,
        Some("token_start") => true,
        _ => return Err(invalid("invalid credit policy")),
    };
    let quantized = match doc.policy.get("completion").map(String::as_str) {
        Some("halt") => false,
        Some("quantized_halt") => true,
        _ => return Err(invalid("invalid completion policy")),
    };
    let hazard = match doc.policy.get("hazard").map(String::as_str) {
        Some("strict") => HazardMode::Strict,
        Some("exploratory") => HazardMode::Exploratory,
        _ => return Err(invalid("invalid hazard policy")),
    };
    let finite = match doc.policy.get("queues").map(String::as_str) {
        None | Some("finite") => true,
        Some("unbounded") => false,
        _ => return Err(invalid("invalid queues policy")),
    };
    let required = catalog(finite);
    for name in required.keys() {
        if !doc.params.contains_key(name) {
            return Err(invalid(format!("missing active parameter {name}")));
        }
    }
    for (name, p) in &doc.params {
        let spec = required
            .get(name)
            .copied()
            .or_else(|| extra(name))
            .ok_or_else(|| invalid(format!("unknown parameter {name}")))?;
        let point = p.estimate;
        // Only a term whose own range starts below zero may be negative.
        let floor = spec.range[0].min(0.0);
        if p.unit != spec.unit
            || !range_ok(p.range, floor)
            || p.ci95.is_some_and(|ci| !range_ok(ci, floor))
            || point.is_some_and(|v| !v.is_finite() || v < p.range[0] || v > p.range[1])
            || p.evidence.is_empty()
            || p.evidence.iter().any(|s| s.trim().is_empty())
        {
            return Err(invalid(format!(
                "invalid range, value, unit or evidence for {name}"
            )));
        }
        let [lo, hi] = p.range;
        let status_ok = match p.status {
            Status::Fixed => point == Some(lo) && lo == hi,
            Status::Fitted => point.is_some() && p.ci95.is_some(),
            Status::Bounded => point.is_none() && p.ci95.is_none(),
            Status::Assumed => true,
        };
        if !status_ok {
            return Err(invalid(format!("inconsistent status for {name}")));
        }
        if spec.unit == "count"
            && (lo < 1.0
                || hi > u32::MAX as f64
                || [Some(lo), Some(hi), point]
                    .into_iter()
                    .flatten()
                    .any(|v| v.fract() != 0.0))
        {
            return Err(invalid(format!("invalid integer queue limit for {name}")));
        }
        if (matches!(spec.unit, "B/cycle" | "MHz") && lo <= 0.0)
            || (spec.range == SPACING.range && lo < 1.0)
        {
            return Err(invalid(format!("nonpositive rate or spacing for {name}")));
        }
        if let Some((route, term)) = name.rsplit_once('.')
            && name.starts_with("dma.")
            && (term == "rate" || DMA_TERMS.iter().any(|(k, _)| *k == term))
        {
            for key in DMA_TERMS.iter().map(|(k, _)| *k).chain(["rate"]) {
                let key = format!("{route}.{key}");
                if !doc.params.contains_key(&key) {
                    return Err(invalid(format!("missing active parameter {key}")));
                }
            }
        }
    }
    if doc.params["kick_ii"].estimate == Some(0.0) {
        return Err(invalid("kick_ii cannot be zero"));
    }
    for (name, parameter) in &doc.params {
        if let Some(route) = name.strip_suffix(".cmd_ii")
            && parameter.estimate == Some(0.0)
            && doc.params[&format!("{route}.desc_ii")].estimate == Some(0.0)
        {
            return Err(invalid(format!("zero whole-command II for {route}")));
        }
    }
    let clock = doc.params.get("clock.mhz").and_then(|p| p.estimate);
    let assumed = doc.params.values().any(|p| p.status == Status::Assumed);
    let completion = if quantized {
        let get = |name: &str| {
            doc.params
                .get(name)
                .and_then(|p| p.estimate)
                .ok_or_else(|| {
                    invalid(format!(
                        "quantized completion requires an estimate for {name}"
                    ))
                })
        };
        let period_ns = get("completion.period_ns")?;
        let phase_ns = get("completion.phase_ns")?;
        let threshold_ns = get("completion.threshold_ns")?;
        if period_ns < 1.0 || threshold_ns > phase_ns {
            return Err(invalid("invalid completion lattice"));
        }
        let tail_ns = if doc.params.contains_key("completion.tail_ns") {
            Some(get("completion.tail_ns")?)
        } else {
            None
        };
        Some(CompletionModel {
            period_ns,
            phase_ns,
            threshold_ns,
            tail_ns,
        })
    } else {
        None
    };
    let mut cal = Calibration {
        params: doc.params,
        platform: doc.platform,
        train: doc.train,
        holdout: doc.holdout,
        hazard,
        clock_mhz: None,
        clock_source: None,
        finite,
        assumed,
        unit_cost: false,
        token_start_credit,
        completion,
    };
    if let Some(clock) = clock {
        cal.set_clock_mhz(clock)?;
        cal.clock_source = Some("calibration");
    }
    Ok(cal)
}
