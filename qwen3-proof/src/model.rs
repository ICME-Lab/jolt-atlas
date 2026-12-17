//! The checkpoint and its integer conversion are fixed for this application.
use crate::{check, read_file, Result};
use sha2::{Digest, Sha256};
use std::path::Path;

pub const K: usize = 1024;
pub const V: usize = 151936;
pub const L: usize = 28;
pub const EMB: usize = V.div_ceil(K);
pub const M: usize = EMB + 21 * L;
pub const MAX_T: usize = 1024;
pub const TILE: usize = K * K;
pub const INFO_LEN: usize = 712616;
pub const WEIGHTS_HASH: &str = "1abed92325f49c66acfde605328f5688033afe4f70b7a2b3bf543a16d41c93ca";
pub const INFO_HASH: &str = "dac4a386ac50a606e3bdb29f15ffa4f24faa26759645df708d3ff42e1d083ee0";

pub fn sha(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|c| format!("{c:02x}"))
        .collect()
}

#[derive(Clone)]
pub struct Constants {
    pub gain: Vec<i16>,
    pub shifts: Vec<u8>,
    pub heads: Vec<i16>,
    pub phases: Vec<i16>,
    pub mass: Vec<i16>,
    pub corrections: Vec<(usize, i32)>,
    pub runs: Vec<(i32, i32, i32)>,
}

impl Constants {
    pub fn load(dir: &Path) -> Result<Self> {
        Self::decode(&read_file(&dir.join("constants.bin"), INFO_LEN as u64)?)
    }
    pub fn decode(data: &[u8]) -> Result<Self> {
        check(
            data.len() == INFO_LEN && sha(data) == INFO_HASH,
            "wrong public integer constants",
        )?;
        // The fixed offsets below only apply to the exact bytes above.
        fn shorts(v: &[u8]) -> Vec<i16> {
            v.as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(i16::from_le_bytes)
                .collect()
        }
        let mut data = data;
        let mut take = |n: usize| data.split_off(..n).unwrap();
        let gain = shorts(take(2 * K));
        let shifts = take(L * 4 * K).to_vec();
        let heads = shorts(take(L * 2 * 128 * 2));
        let phases = shorts(take(MAX_T * 128 * 2));
        let mass = shorts(take(131072 * 2));
        let corrections = (0..3)
            .map(|_| {
                let i = u32::from_le_bytes(take(4).try_into().unwrap());
                let d = i32::from_le_bytes(take(4).try_into().unwrap());
                (i as usize, d)
            })
            .collect();
        let n = u32::from_le_bytes(take(4).try_into().unwrap());
        let mut int = || i32::from_le_bytes(take(4).try_into().unwrap());
        let runs = (0..n).map(|_| (int(), int(), int())).collect();
        check(data.is_empty(), "integer table layout")?;
        Ok(Self {
            gain,
            shifts,
            heads,
            phases,
            mass,
            corrections,
            runs,
        })
    }
    pub fn label(&self, x: i32) -> (i32, i32) {
        const T: i32 = 16 << 18;
        if x < -T {
            (0, 0)
        } else if x > T {
            ((x + 4096) >> 13, (x + 512) >> 10)
        } else {
            let (_, f, g) = self.runs[self.runs.partition_point(|r| r.0 <= x) - 1];
            (f, g)
        }
    }
    pub fn shift(&self, tile: usize) -> Option<&[u8]> {
        let t = tile.checked_sub(EMB)?;
        let op = match t % 21 {
            0 | 1 => 0,
            2 => 1,
            3 => 2,
            6..=8 => 3,
            _ => return None,
        };
        let off = (t / 21 * 4 + op) * K;
        Some(&self.shifts[off..off + K])
    }
    pub fn correction(&self, tile: usize) -> impl Iterator<Item = (usize, i32)> + '_ {
        self.corrections
            .iter()
            .filter(move |(i, _)| i / TILE == tile)
            .map(|&(i, d)| (i % TILE, d))
    }
}

pub type Tile = std::sync::Arc<Vec<i16>>;
pub struct Model {
    pub c: Constants,
    pub w: Vec<Tile>,
}
impl Model {
    pub fn load(dir: &Path) -> Result<Self> {
        let c = Constants::load(dir)?;
        use std::io::Read;
        let mut file = std::fs::File::open(dir.join("tiles.bin"))?;
        check(
            file.metadata()?.len() == (M * TILE * 2) as u64,
            "tile count",
        )?;
        let mut sha = Sha256::new();
        let mut w = Vec::with_capacity(M);
        let mut buffer = vec![0u8; 2 * TILE];
        for _ in 0..M {
            file.read_exact(&mut buffer)?;
            sha.update(&buffer);
            w.push(Tile::new(
                buffer
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .copied()
                    .map(i16::from_le_bytes)
                    .collect(),
            ));
        }
        check(
            sha.finalize()
                .iter()
                .map(|x| format!("{x:02x}"))
                .collect::<String>()
                == WEIGHTS_HASH,
            "wrong model tiles",
        )?;
        Ok(Self { c, w })
    }
    pub fn embed(&self, id: u32) -> &[i16] {
        let i = id as usize * K;
        &self.w[i / TILE][i % TILE..][..K]
    }
    pub fn tile(&self, t: usize) -> &[i16] {
        &self.w[t]
    }
}
