// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! NPU command stream ("rmap" section): fixed-size commands of little-endian 32-bit words.
//!
//! Every command we have seen is 240 words (960 bytes). Word 237 holds the XOR of words 0-236;
//! edited commands with a recomputed checksum run on the device, and the hardware exposes
//! a command-checksum error interrupt. Words 238 and 239 are zero.
//! `fields` names the words we understand.

pub mod fields;
pub mod slots;

pub const WORDS: usize = 240;
pub const CHECKSUM_WORD: usize = 237;
pub const COMMAND_BYTES: usize = WORDS * 4;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("command stream of {0} bytes is not a multiple of {COMMAND_BYTES}")]
    Length(usize),
    #[error("word {word}: {what}")]
    Range { word: usize, what: String },
    #[error("{0}")]
    Layout(String),
}

#[derive(Clone, PartialEq, Eq)]
pub struct Command {
    pub words: [u32; WORDS],
}

impl Default for Command {
    fn default() -> Self {
        Command { words: [0; WORDS] }
    }
}

impl std::fmt::Debug for Command {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let nz: Vec<String> = self.nonzero().map(|(i, v)| format!("{i}:{v:x}")).collect();
        write!(f, "Command[{}]", nz.join(" "))
    }
}

/// XOR of words 0-236.
pub fn checksum(words: &[u32; WORDS]) -> u32 {
    words[..CHECKSUM_WORD].iter().fold(0, |a, &w| a ^ w)
}

impl Command {
    pub fn get(&self, i: usize) -> u32 {
        self.words[i]
    }
    pub fn set(&mut self, i: usize, v: u32) {
        self.words[i] = v;
    }
    /// Write two 16-bit halves. Panics on overflow: a target bug, not a data error.
    pub fn set_halves(&mut self, i: usize, high: u32, low: u32) {
        assert!(high <= 0xFFFF && low <= 0xFFFF, "word {i}: halves {high:#x}/{low:#x} overflow 16 bits");
        self.words[i] = (high << 16) | low;
    }
    pub fn set_bytes(&mut self, i: usize, b: [u8; 4]) {
        self.words[i] = u32::from_le_bytes(b);
    }
    pub fn set_f32(&mut self, i: usize, v: f32) {
        self.words[i] = v.to_bits();
    }
    pub fn f32(&self, i: usize) -> f32 {
        f32::from_bits(self.words[i])
    }
    pub fn high(&self, i: usize) -> u32 {
        self.words[i] >> 16
    }
    pub fn low(&self, i: usize) -> u32 {
        self.words[i] & 0xFFFF
    }
    pub fn seal(&mut self) -> &mut Self {
        self.words[CHECKSUM_WORD] = checksum(&self.words);
        self
    }
    pub fn checksum_ok(&self) -> bool {
        self.words[CHECKSUM_WORD] == checksum(&self.words)
    }
    /// Non-zero words other than the checksum.
    pub fn nonzero(&self) -> impl Iterator<Item = (usize, u32)> + '_ {
        self.words.iter().copied().enumerate().filter(|&(i, w)| w != 0 && i != CHECKSUM_WORD)
    }
}

pub fn decode(blob: &[u8]) -> Result<Vec<Command>, Error> {
    if !blob.len().is_multiple_of(COMMAND_BYTES) {
        return Err(Error::Length(blob.len()));
    }
    Ok(blob
        .as_chunks::<COMMAND_BYTES>()
        .0
        .iter()
        .map(|c| {
            let mut cmd = Command::default();
            for (w, b) in cmd.words.iter_mut().zip(c.as_chunks::<4>().0) {
                *w = u32::from_le_bytes(*b);
            }
            cmd
        })
        .collect())
}

/// Serialize commands; `seal` recomputes every checksum first.
pub fn encode(commands: &mut [Command], seal: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(commands.len() * COMMAND_BYTES);
    for c in commands.iter_mut() {
        if seal {
            c.seal();
        }
        for w in c.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }
    out
}

/// Words that address the WEIGHT region, in 64-byte units from the WEIGHT base: the source of
/// each PE's weight fetch (descriptor at 130 / 215, source two words on) and the scale and bias
/// sources of each scale/bias load (descriptor at 144 / 150, sources two and four words on).
/// A word counts only when its descriptor word is non-zero.
pub const WEIGHT_SOURCES: [(usize, &[usize]); 4] = [(130, &[132]), (215, &[217]), (144, &[146, 148]), (150, &[152, 154])];

/// Move every WEIGHT-relative source in a command stream by `delta` 64-byte units and reseal the
/// changed commands. Equivalent to moving the WEIGHT base by `64 * delta` bytes; it lets several
/// copies of one block read different weight sections under a single base. Returns the number of
/// words changed.
pub fn relocate_weight_sources(commands: &mut [Command], delta: i64) -> Result<usize, Error> {
    let mut changed = 0;
    for c in commands.iter_mut() {
        let mut touched = false;
        for (descriptor, sources) in WEIGHT_SOURCES {
            if c.get(descriptor) == 0 {
                continue;
            }
            for &w in sources {
                let v = u32::try_from(i64::from(c.get(w)) + delta)
                    .map_err(|_| Error::Range { word: w, what: format!("WEIGHT source {} moved by {delta}", c.get(w)) })?;
                c.set(w, v);
                changed += 1;
                touched = true;
            }
        }
        if touched {
            c.seal();
        }
    }
    Ok(changed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relocation_moves_only_live_weight_sources() {
        let mut c = Command::default();
        c.set(130, 0x4001);
        c.set(132, 10);
        c.set(217, 7); // PE1 descriptor absent: left alone
        c.set(144, 0x2001_4002);
        c.set(146, 3);
        c.set(148, 5);
        c.seal();
        let mut v = vec![c.clone()];
        assert_eq!(relocate_weight_sources(&mut v, 100).unwrap(), 3);
        assert_eq!([v[0].get(132), v[0].get(217), v[0].get(146), v[0].get(148)], [110, 7, 103, 105]);
        assert!(v[0].checksum_ok());
        relocate_weight_sources(&mut v, -100).unwrap();
        assert_eq!(v[0], c);
        assert!(relocate_weight_sources(&mut v, -11).is_err());
    }

    #[test]
    fn checksum_round_trip() {
        let mut c = Command::default();
        c.set(0, 0x2008);
        c.set_halves(94, 576, 320);
        c.set_bytes(120, [0, 2, 1, 0x3f]);
        c.set_f32(17, 127.498_05);
        c.seal();
        assert!(c.checksum_ok());
        assert_eq!(c.get(94), 0x0240_0140);
        assert_eq!(c.get(120), 0x3f01_0200);
        let mut v = vec![c.clone()];
        let blob = encode(&mut v, false);
        assert_eq!(blob.len(), COMMAND_BYTES);
        assert_eq!(decode(&blob).unwrap()[0], c);
        assert!(decode(&blob[..10]).is_err());
    }
}
