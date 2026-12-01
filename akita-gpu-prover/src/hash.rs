//! SHA3-256 and SHAKE256 over the FIPS 202 sponge.

const RATE: usize = 136;
const ROTATION: [u32; 25] = [
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
];
const IOTA: [u64; 24] = [
    0x0000000000000001,
    0x0000000000008082,
    0x800000000000808a,
    0x8000000080008000,
    0x000000000000808b,
    0x0000000080000001,
    0x8000000080008081,
    0x8000000000008009,
    0x000000000000008a,
    0x0000000000000088,
    0x0000000080008009,
    0x000000008000000a,
    0x000000008000808b,
    0x800000000000008b,
    0x8000000000008089,
    0x8000000000008003,
    0x8000000000008002,
    0x8000000000000080,
    0x000000000000800a,
    0x800000008000000a,
    0x8000000080008081,
    0x8000000000008080,
    0x0000000080000001,
    0x8000000080008008,
];

#[derive(Default)]
pub(crate) struct Sha3 {
    lanes: [u64; 25],
    offset: usize,
}

impl Sha3 {
    pub(crate) fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.xor(self.offset, byte);
            self.offset += 1;
            if self.offset == RATE {
                permute(&mut self.lanes);
                self.offset = 0;
            }
        }
    }

    pub(crate) fn finish(self) -> [u8; 32] {
        let mut bytes = [0; 32];
        self.pad(0x06).read(&mut bytes);
        bytes
    }

    pub(crate) fn shake(self) -> Shake {
        self.pad(0x1f)
    }

    fn pad(mut self, domain: u8) -> Shake {
        self.xor(self.offset, domain);
        self.xor(RATE - 1, 0x80);
        permute(&mut self.lanes);
        Shake {
            lanes: self.lanes,
            offset: 0,
        }
    }

    fn xor(&mut self, offset: usize, byte: u8) {
        self.lanes[offset / 8] ^= u64::from(byte) << (8 * (offset % 8));
    }
}

pub(crate) struct Shake {
    lanes: [u64; 25],
    offset: usize,
}

impl Shake {
    pub(crate) fn read(&mut self, bytes: &mut [u8]) {
        for byte in bytes {
            if self.offset == RATE {
                permute(&mut self.lanes);
                self.offset = 0;
            }
            *byte = (self.lanes[self.offset / 8] >> (8 * (self.offset % 8))) as u8;
            self.offset += 1;
        }
    }
}

pub(crate) fn permute(state: &mut [u64; 25]) {
    for constant in IOTA {
        let parity: [u64; 5] = std::array::from_fn(|x| (0..5).fold(0, |p, y| p ^ state[x + 5 * y]));
        let mut rotated = [0; 25];
        for y in 0..5 {
            for x in 0..5 {
                let at = x + 5 * y;
                let theta = parity[(x + 4) % 5] ^ parity[(x + 1) % 5].rotate_left(1);
                rotated[y + 5 * ((2 * x + 3 * y) % 5)] =
                    (state[at] ^ theta).rotate_left(ROTATION[at]);
            }
        }
        for y in 0..5 {
            let row = &rotated[5 * y..5 * y + 5];
            for x in 0..5 {
                state[5 * y + x] = row[x] ^ (!row[(x + 1) % 5] & row[(x + 2) % 5]);
            }
        }
        state[0] ^= constant;
    }
}
