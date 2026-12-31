// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Minimal MessagePack encoder and decoder for `@MMA` metadata payloads.

use serde_json::{Map, Number, Value};

use crate::error::{ContainerError, Result};

struct Decoder<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Decoder<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let rem = self.buf.len().saturating_sub(self.pos);
        if rem < n {
            return Err(ContainerError::UnexpectedEof {
                offset: self.pos,
                needed: n,
                remaining: rem,
            });
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_be_bytes(b.try_into().expect("8 bytes")))
    }

    fn read_str(&mut self, len: usize) -> Result<String> {
        let start = self.pos;
        let bytes = self.read_bytes(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|source| ContainerError::InvalidUtf8 {
            offset: start,
            source,
        })
    }

    fn decode_value(&mut self) -> Result<Value> {
        let start = self.pos;
        let tag = self.read_u8()?;
        match tag {
            0x00..=0x7f => Ok(Value::Number(Number::from(tag))),
            0x80..=0x8f => self.decode_map((tag & 0x0f) as usize),
            0x90..=0x9f => self.decode_array((tag & 0x0f) as usize),
            0xa0..=0xbf => Ok(Value::String(self.read_str((tag & 0x1f) as usize)?)),
            0xc0 => Ok(Value::Null),
            0xc2 => Ok(Value::Bool(false)),
            0xc3 => Ok(Value::Bool(true)),
            0xc4 => {
                let n = self.read_u8()? as usize;
                let b = self.read_bytes(n)?;
                Ok(Value::Array(b.iter().map(|&v| Value::from(v)).collect()))
            }
            0xc5 => {
                let n = self.read_u16()? as usize;
                let b = self.read_bytes(n)?;
                Ok(Value::Array(b.iter().map(|&v| Value::from(v)).collect()))
            }
            0xc6 => {
                let n = self.read_u32()? as usize;
                let b = self.read_bytes(n)?;
                Ok(Value::Array(b.iter().map(|&v| Value::from(v)).collect()))
            }
            0xca => {
                let v = f32::from_bits(self.read_u32()?);
                Ok(Number::from_f64(f64::from(v))
                    .map(Value::Number)
                    .unwrap_or(Value::Null))
            }
            0xcb => {
                let v = f64::from_bits(self.read_u64()?);
                Ok(Number::from_f64(v)
                    .map(Value::Number)
                    .unwrap_or(Value::Null))
            }
            0xcc => Ok(Value::Number(Number::from(self.read_u8()?))),
            0xcd => Ok(Value::Number(Number::from(self.read_u16()?))),
            0xce => Ok(Value::Number(Number::from(self.read_u32()?))),
            0xcf => Ok(Value::Number(Number::from(self.read_u64()?))),
            0xd0 => Ok(Value::Number(Number::from(self.read_u8()? as i8))),
            0xd1 => Ok(Value::Number(Number::from(self.read_u16()? as i16))),
            0xd2 => Ok(Value::Number(Number::from(self.read_u32()? as i32))),
            0xd3 => Ok(Value::Number(Number::from(self.read_u64()? as i64))),
            0xd9 => {
                let n = self.read_u8()? as usize;
                Ok(Value::String(self.read_str(n)?))
            }
            0xda => {
                let n = self.read_u16()? as usize;
                Ok(Value::String(self.read_str(n)?))
            }
            0xdb => {
                let n = self.read_u32()? as usize;
                Ok(Value::String(self.read_str(n)?))
            }
            0xdc => {
                let n = self.read_u16()? as usize;
                self.decode_array(n)
            }
            0xdd => {
                let n = self.read_u32()? as usize;
                self.decode_array(n)
            }
            0xde => {
                let n = self.read_u16()? as usize;
                self.decode_map(n)
            }
            0xdf => {
                let n = self.read_u32()? as usize;
                self.decode_map(n)
            }
            0xe0..=0xff => Ok(Value::Number(Number::from(tag as i8))),
            _ => Err(ContainerError::MsgPack {
                offset: start,
                message: format!("unsupported msgpack tag 0x{tag:02x}"),
            }),
        }
    }

    fn decode_array(&mut self, len: usize) -> Result<Value> {
        let mut out = Vec::with_capacity(len.min(4096));
        for _ in 0..len {
            out.push(self.decode_value()?);
        }
        Ok(Value::Array(out))
    }

    fn decode_map(&mut self, len: usize) -> Result<Value> {
        let mut map = Map::with_capacity(len.min(4096));
        for _ in 0..len {
            let k = match self.decode_value()? {
                Value::String(s) => s,
                other => other.to_string(),
            };
            let v = self.decode_value()?;
            map.insert(k, v);
        }
        Ok(Value::Object(map))
    }
}

/// Decode a MessagePack byte buffer into a `serde_json::Value`.
pub fn decode_to_json(buf: &[u8]) -> Result<Value> {
    let mut dec = Decoder::new(buf);
    dec.decode_value()
}

/// Encode a `serde_json::Value` into canonical MessagePack bytes.
pub fn encode_from_json(value: &Value) -> Vec<u8> {
    let mut out = Vec::new();
    encode_value(value, &mut out);
    out
}

fn encode_str(s: &str, out: &mut Vec<u8>) {
    let b = s.as_bytes();
    let n = b.len();
    if n <= 31 {
        out.push(0xa0 | (n as u8));
    } else if n <= u8::MAX as usize {
        out.push(0xd9);
        out.push(n as u8);
    } else if n <= u16::MAX as usize {
        out.push(0xda);
        out.extend_from_slice(&(n as u16).to_be_bytes());
    } else {
        out.push(0xdb);
        out.extend_from_slice(&(n as u32).to_be_bytes());
    }
    out.extend_from_slice(b);
}

fn encode_value(value: &Value, out: &mut Vec<u8>) {
    match value {
        Value::Null => out.push(0xc0),
        Value::Bool(false) => out.push(0xc2),
        Value::Bool(true) => out.push(0xc3),
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                if u <= 0x7f {
                    out.push(u as u8);
                } else if u <= u8::MAX as u64 {
                    out.push(0xcc);
                    out.push(u as u8);
                } else if u <= u16::MAX as u64 {
                    out.push(0xcd);
                    out.extend_from_slice(&(u as u16).to_be_bytes());
                } else if u <= u32::MAX as u64 {
                    out.push(0xce);
                    out.extend_from_slice(&(u as u32).to_be_bytes());
                } else {
                    out.push(0xcf);
                    out.extend_from_slice(&u.to_be_bytes());
                }
            } else if let Some(i) = n.as_i64() {
                if (-32..0).contains(&i) {
                    out.push(i as i8 as u8);
                } else if i >= i8::MIN as i64 && i <= i8::MAX as i64 {
                    out.push(0xd0);
                    out.push(i as i8 as u8);
                } else if i >= i16::MIN as i64 && i <= i16::MAX as i64 {
                    out.push(0xd1);
                    out.extend_from_slice(&(i as i16).to_be_bytes());
                } else if i >= i32::MIN as i64 && i <= i32::MAX as i64 {
                    out.push(0xd2);
                    out.extend_from_slice(&(i as i32).to_be_bytes());
                } else {
                    out.push(0xd3);
                    out.extend_from_slice(&i.to_be_bytes());
                }
            } else if let Some(f) = n.as_f64() {
                out.push(0xcb);
                out.extend_from_slice(&f.to_bits().to_be_bytes());
            }
        }
        Value::String(s) => encode_str(s, out),
        Value::Array(arr) => {
            let n = arr.len();
            if n <= 15 {
                out.push(0x90 | (n as u8));
            } else if n <= u16::MAX as usize {
                out.push(0xdc);
                out.extend_from_slice(&(n as u16).to_be_bytes());
            } else {
                out.push(0xdd);
                out.extend_from_slice(&(n as u32).to_be_bytes());
            }
            for item in arr {
                encode_value(item, out);
            }
        }
        Value::Object(map) => {
            let n = map.len();
            if n <= 15 {
                out.push(0x80 | (n as u8));
            } else if n <= u16::MAX as usize {
                out.push(0xde);
                out.extend_from_slice(&(n as u16).to_be_bytes());
            } else {
                out.push(0xdf);
                out.extend_from_slice(&(n as u32).to_be_bytes());
            }
            for (k, v) in map {
                encode_str(k, out);
                encode_value(v, out);
            }
        }
    }
}
