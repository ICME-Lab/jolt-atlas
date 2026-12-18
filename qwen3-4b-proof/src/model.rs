//! Immutable public view of the pinned registration. All offsets are little endian.
use crate::{check, read_file, Result};
use qwen3_akita::Group;
use sha2::{Digest, Sha256};
use std::path::Path;
pub const T: usize = 1024;
pub const MAX_T: usize = T;
pub const K: usize = 512;
pub const H: usize = 2560;
pub const L: usize = 36;
pub const ST: usize = 73;
pub const V: usize = 151936;
pub const EMB: usize = 297;
pub const M: usize = K * T;
pub const TILE: usize = K * K;
pub const MD: usize = 1485;
pub const STRIP: usize = 385;
pub const OM: usize = 60;
pub const GM: usize = 100;
pub const UM: usize = 195;
pub const DM: usize = 290;
pub const Y: usize = 730;
pub const ROT: usize = 1162;
pub const AUX: usize = 1522;
pub const HEAD: usize = 1882;
pub const ATT: usize = 1918;
pub const COARSE: usize = 1930;
pub const BANK: usize = 1935;
pub const EXT: usize = 1945;
pub const CNT: usize = 1946;
pub const BAND: usize = CNT + 68;
pub const STRIPS: usize = 14;
pub const REM: usize = 2048;
pub const LOW: usize = 2480;
pub const RHEAD: usize = 2840;
pub const RBANK: usize = 2849;
pub const WIDE: usize = 3069;
pub const OUT: usize = 3799;
pub const WORDS: usize = 4096;
pub const GAP: usize = 131072;
pub const BASE: i64 = 65536;
pub const RAD: i64 = 1 << 20;
pub const UNIT: i64 = 1 << 22;
pub const MASS: i64 = 4096;
pub const A: usize = L * 32;
pub const DICT: usize = 1 << 18;
pub const DB: usize = 32;
pub const BELOW: usize = 2224128 + 98 * 16384;
pub const ABOVE: usize = 4198400;
pub const CORE: usize = GAP + BELOW + ABOVE;
pub const NEG: usize = 13 * 16384;
pub const POS: usize = 16384;
pub const PIN: &str = "7d186eb754fc37d88da405c70c0f9340747ab92f0e16c21c861bc5348563b153";
pub struct Registration {
    pub pin: [u8; 32],
    pub roots: Vec<u8>,
    pub small: Group,
    pub large: Group,
    pub model: Group,
    pub gain: Vec<i64>,
    pub exp: Vec<u8>,
    pub head: Vec<i64>,
    pub phase: Vec<i64>,
    pub mass: Vec<(usize, i64)>,
    pub radius: Vec<i64>,
    pub edits: Vec<(usize, i64)>,
    pub runs: Vec<(i64, i64)>,
}
fn limbs(v: &mut &[u8], n: usize) -> Vec<i64> {
    let (a, b) = v.split_at(2 * n);
    *v = b;
    a.as_chunks::<2>()
        .0
        .iter()
        .map(|&x| i16::from_le_bytes(x) as i64)
        .collect()
}
fn i32le(v: &mut &[u8]) -> i32 {
    let (a, b) = v.split_at(4);
    *v = b;
    i32::from_le_bytes(a.try_into().unwrap())
}
impl Registration {
    pub fn read(file: &Path) -> Result<Self> {
        let data = read_file(file, 911660)?;
        let pin: [u8; 32] = Sha256::digest(&data).into();
        let hex: String = pin.iter().map(|b| format!("{b:02x}")).collect();
        check(
            hex == PIN && data.len() == 911660,
            "unrecognized model root",
        )?;
        let mut v = &data[48..];
        let gain = limbs(&mut v, H);
        let exp = v[..48 * L].to_vec();
        v = &v[48 * L..];
        let head = limbs(&mut v, 256 * L);
        let phase = limbs(&mut v, 128 * T);
        let values = limbs(&mut v, GAP);
        let mut mass = Vec::new();
        for (i, &m) in values.iter().enumerate() {
            if i + 1 == GAP || m != values[i + 1] {
                mass.push((i + 1, m));
            }
        }
        let radius = limbs(&mut v, EMB * K);
        let edits = (0..54)
            .map(|_| (i32le(&mut v) as u32 as usize, i32le(&mut v) as i64))
            .collect();
        let runs = (0..4769)
            .map(|_| {
                let s = i32le(&mut v);
                let _low = i32le(&mut v);
                (s as i64, i32le(&mut v) as i64)
            })
            .collect();
        Ok(Self {
            pin,
            roots: v.to_vec(),
            small: Group::new(26, 1)?,
            large: Group::new(30, 1)?,
            model: Group::new(32, 1)?,
            gain,
            exp,
            head,
            phase,
            mass,
            radius,
            edits,
            runs,
        })
    }
}
