// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! JSON text in the three layouts our reference files use: compact (`,` and `:`), one line with
//! spaces (`, ` and `: `), and two-space indentation. Non-ASCII characters are escaped as `\uXXXX`.

use serde_json::Value;
use std::fmt::Write;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style {
    /// `{"a":1,"b":[1,2]}`
    Compact,
    /// `{"a": 1, "b": [1, 2]}`
    Line,
    /// Two-space indentation, one item per line.
    Indent2,
}

pub fn to_string(v: &Value, style: Style) -> String {
    let mut out = String::new();
    write_value(&mut out, v, style, 0);
    out
}

fn write_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7e => {
                let mut buf = [0u16; 2];
                for unit in c.encode_utf16(&mut buf) {
                    let _ = write!(out, "\\u{:04x}", unit);
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_number(out: &mut String, n: &serde_json::Number) {
    if n.is_i64() || n.is_u64() {
        out.push_str(&n.to_string());
        return;
    }
    // Floats: match the shortest round-trip form with exponent rules of the reference writer
    // (scientific below 1e-4 and from 1e16, two-digit exponents, explicit sign).
    let f = n.as_f64().unwrap_or(f64::NAN);
    if f == f.trunc() && f.abs() < 1e16 {
        let _ = write!(out, "{:.1}", f);
        return;
    }
    let s = format!("{:e}", f);
    let (mant, exp) = s.split_once('e').unwrap_or((&s, "0"));
    let e: i32 = exp.parse().unwrap_or(0);
    if (-4..16).contains(&e) {
        out.push_str(&format!("{}", f));
    } else {
        let _ = write!(out, "{}e{}{:02}", mant, if e < 0 { '-' } else { '+' }, e.abs());
    }
}

fn indent(out: &mut String, level: usize) {
    out.push('\n');
    for _ in 0..level {
        out.push_str("  ");
    }
}

fn write_value(out: &mut String, v: &Value, style: Style, level: usize) {
    let (item_sep, key_sep) = match style {
        Style::Compact => (",", ":"),
        Style::Line => (", ", ": "),
        Style::Indent2 => (",", ": "),
    };
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => write_number(out, n),
        Value::String(s) => write_str(out, s),
        Value::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                if style == Style::Indent2 {
                    indent(out, level + 1);
                }
                write_value(out, item, style, level + 1);
            }
            if style == Style::Indent2 {
                indent(out, level);
            }
            out.push(']');
        }
        Value::Object(map) => {
            if map.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push('{');
            for (i, (k, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                if style == Style::Indent2 {
                    indent(out, level + 1);
                }
                write_str(out, k);
                out.push_str(key_sep);
                write_value(out, item, style, level + 1);
            }
            if style == Style::Indent2 {
                indent(out, level);
            }
            out.push('}');
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn styles() {
        let v = json!({"a": 1, "b": [1, 2], "c": {}, "d": [], "e": null, "f": "x\u{e9}"});
        assert_eq!(to_string(&v, Style::Compact), r#"{"a":1,"b":[1,2],"c":{},"d":[],"e":null,"f":"x\u00e9"}"#);
        assert_eq!(to_string(&v, Style::Line), r#"{"a": 1, "b": [1, 2], "c": {}, "d": [], "e": null, "f": "x\u00e9"}"#);
        let want = "{\n  \"a\": 1,\n  \"b\": [\n    1,\n    2\n  ],\n  \"c\": {},\n  \"d\": [],\n  \"e\": null,\n  \"f\": \"x\\u00e9\"\n}";
        assert_eq!(to_string(&v, Style::Indent2), want);
    }

    #[test]
    fn floats() {
        assert_eq!(to_string(&json!(0.5), Style::Compact), "0.5");
        assert_eq!(to_string(&json!(1.0), Style::Compact), "1.0");
        assert_eq!(to_string(&json!(1e-5), Style::Compact), "1e-05");
        assert_eq!(to_string(&json!(2.5e20), Style::Compact), "2.5e+20");
    }
}
