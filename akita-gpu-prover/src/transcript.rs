use crate::{
    hash::{permute, Sha3},
    Field,
};

const RATE: usize = 136;
// SHAKE128 of the Spongefish session-id domain padded to 168 bytes,
// followed by the 32-byte Akita standalone-session/v8 tag.
const SESSION: [u8; 32] = [
    0xfc, 0x35, 0x0b, 0xc8, 0x2d, 0xea, 0x48, 0x5b, 0x3a, 0x18, 0xb3, 0x1a, 0x78, 0x45, 0xe8, 0xa0,
    0x2d, 0x86, 0x31, 0xed, 0x8a, 0xdd, 0x01, 0x34, 0x1e, 0x45, 0x88, 0x1e, 0xaa, 0xc3, 0x75, 0x7e,
];

#[derive(Clone)]
pub struct Transcript {
    lanes: [u64; 25],
    written: usize,
    read: usize,
}

impl Transcript {
    pub(crate) fn standalone(session: &[u8], descriptor: &[u8]) -> Self {
        let mut duplex = Self {
            lanes: [0; 25],
            written: 0,
            read: RATE,
        };
        duplex.absorb(&SESSION);
        duplex.frame(session);
        duplex.absorb(&tag(b"akita-pcs/transcript/v8/sha3"));
        duplex.frame(descriptor);
        duplex
    }

    /// The Metal implementation uses the same rate in little-endian words.
    pub(crate) fn device_words(&self) -> [u64; 27] {
        debug_assert_eq!(self.written % 8, 0);
        debug_assert_eq!(self.read % 8, 0);
        let mut result = [0; 27];
        result[..25].copy_from_slice(&self.lanes);
        result[25] = (self.written / 8) as u64;
        result[26] = (self.read / 8) as u64;
        result
    }

    pub(crate) fn set_device_words(&mut self, words: [u64; 27]) {
        self.lanes.copy_from_slice(&words[..25]);
        self.written = words[25] as usize * 8;
        self.read = words[26] as usize * 8;
    }

    fn frame(&mut self, message: &[u8]) {
        self.absorb(&(message.len() as u64).to_le_bytes());
        self.absorb(message);
        self.absorb(&[0; 7][..(8 - message.len() % 8) % 8]);
    }

    pub(crate) fn absorb(&mut self, message: &[u8]) {
        if message.is_empty() {
            return;
        }
        self.read = RATE;
        for &byte in message {
            if self.written == RATE {
                permute(&mut self.lanes);
                self.written = 0;
            }
            let shift = 8 * (self.written % 8);
            let lane = &mut self.lanes[self.written / 8];
            *lane = (*lane & !(255u64 << shift)) | (u64::from(byte) << shift);
            self.written += 1;
        }
    }

    pub(crate) fn squeeze(&mut self, output: &mut [u8]) {
        if output.is_empty() {
            return;
        }
        self.written = 0;
        for byte in output {
            if self.read == RATE {
                permute(&mut self.lanes);
                self.read = 0;
            }
            *byte = (self.lanes[self.read / 8] >> (8 * (self.read % 8))) as u8;
            self.read += 1;
        }
    }

    pub(crate) fn work(&mut self, bits: u32, argument: &mut Vec<u8>) -> Result<(), String> {
        if bits == 0 {
            return Ok(());
        }
        if bits > 57 {
            return Err("Akita proof-of-work difficulty exceeds the wire limit".into());
        }
        let mask = (1u64 << bits) - 1;
        for nonce in 0..=u64::MAX >> (57 - bits) {
            let mut candidate = self.clone();
            candidate.absorb(&nonce.to_le_bytes());
            let mut check = [0u8; 8];
            candidate.squeeze(&mut check);
            if u64::from_le_bytes(check) & mask == 0 {
                append_nonce(argument, nonce);
                *self = candidate;
                return Ok(());
            }
        }
        Err("Akita proof-of-work nonce space exhausted".into())
    }

    pub(crate) fn field_challenges(&mut self, count: usize) -> Result<Vec<Field>, String> {
        if count == 0 || count > 1 << 19 {
            return Err("invalid Akita base-field challenge count".into());
        }
        // For q128 the offset is < 2^32. Price a fixed pool for <= 2^-161 failure.
        let mut pool = count;
        while (pool - count + 1) * (96 - (pool - 1).bit_width() as usize) < 161 {
            pool += 1;
        }
        let mut bytes = vec![0; 16 * pool];
        self.squeeze(&mut bytes);
        let values: Vec<_> = bytes
            .chunks_exact(16)
            .filter_map(|b| Field::from_bytes(b.try_into().unwrap()))
            .take(count)
            .collect();
        if values.len() != count {
            return Err("Akita field challenge pool exhausted".into());
        }
        Ok(values)
    }
}

pub(crate) fn append_nonce(argument: &mut Vec<u8>, mut nonce: u64) {
    while nonce >= 128 {
        argument.push((nonce as u8 & 127) | 128);
        nonce >>= 7;
    }
    argument.push(nonce as u8);
}

pub(crate) fn commitment_digest(header: &[u8], root: &[u8; 256]) -> [u8; 32] {
    let mut hash = Sha3::default();
    hash.write(&tag(b"akita-pcs/commitment-digest/v8"));
    hash.write(header);
    hash.write(root);
    hash.finish()
}

fn tag(text: &[u8]) -> [u8; 32] {
    let mut tag = [0; 32];
    tag[..text.len()].copy_from_slice(text);
    tag
}

#[cfg(test)]
#[path = "../tests/support/transcript.rs"]
mod tests;
