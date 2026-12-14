//! One immutable, page-aligned slice per Akita weight group.
//! Its source extent excludes the all-zero tiles. No GPU buffers outlive
//! a projection or sparse Fold. The host owns all sources.
use super::*;
use std::sync::OnceLock;

const TILE: usize = K * K;
const ALIGN: usize = 16384;

pub(super) struct Store([OnceLock<Group>; SHARDS], bool);
pub(super) struct Group {
    words: Vec<i16>,
    start: usize,
    reach: (u128, u128),
    #[cfg(feature = "metal")]
    pub(super) bound: u32,
}
impl Group {
    pub(super) fn slice(&self) -> &[i16] {
        &self.words[self.start..]
    }
    pub(super) fn reach(&self, modulo: u128, center: u128) -> Option<(u128, u128)> {
        (center < modulo && self.reach.1 <= center && self.reach.0 < modulo - center).then_some(self.reach)
    }
}
impl Store {
    pub(super) fn new(compact: bool) -> Result<Option<Self>> {
        match std::env::var("AKITA_RESIDENT").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("0") => Ok(None),
            Ok("1") if cfg!(feature = "metal") => {
                Ok(Some(Self(std::array::from_fn(|_| OnceLock::new()), compact)))
            }
            _ => Err("AKITA_RESIDENT=1 requires a Metal build and aligned partials".into()),
        }
    }
    pub(super) fn insert(&self, l: usize, mut w: Vec<i16>) -> Result<()> {
        let expected = if self.1 {
            columns::extent(l)
        } else {
            live(l).next_multiple_of(TILE)
        };
        if w.len() != expected {
            return Err("physical extent".into());
        }
        let mut lo = 0;
        let mut hi = 0;
        // Validate *physical* words once. Every 512-row subtotal of
        // every signed challenge limb must be safe for i32 arithmetic.
        #[cfg(feature = "metal")]
        let mut bound = 0;
        if self.1 {
            // The same (row, residue mod 16) accumulates eight blocks
            // of 128 coefficients. Missing suffixes are zero.
            #[cfg(feature = "metal")]
            let mut excess = vec![0u32; K * 16];
            for (h, half) in w.chunks(512 * 2 * K).enumerate() {
                #[cfg(not(feature = "metal"))]
                let _ = h;
                let mut norms = [0u32; 2 * K];
                for (row_index, &v) in half.iter().enumerate() {
                    if !(-2048..2048).contains(&v) {
                        return Err("weight outside Q10 range".into());
                    }
                    lo = lo.min(v);
                    hi = hi.max(v);
                    let abs = u32::from(v.unsigned_abs());
                    norms[row_index % (2 * K)] += abs;
                    #[cfg(feature = "metal")]
                    {
                        let p = (h % 2) * 512 + row_index / (2 * K);
                        excess[p * 16 + row_index % 16] += abs.saturating_sub(48);
                    }
                }
                if norms.iter().any(|&n| n > 65535) {
                    return Err("unsafe projected weight half".into());
                }
            }
            #[cfg(feature = "metal")]
            {
                bound = 248 * 48 + excess.into_iter().max().unwrap_or(0);
            }
        } else {
            for tile in w.as_chunks::<TILE>().0 {
                let mut norms = [[0u32; K]; 2];
                for (x, &v) in tile.iter().enumerate() {
                    if !(-2048..2048).contains(&v) {
                        return Err("weight outside Q10 range".into());
                    }
                    lo = lo.min(v);
                    hi = hi.max(v);
                    let c = 128 * (x >> 17) + 2 * ((x >> 4) & 63) + (x & 1);
                    norms[(x >> 3) & 1][c] += u32::from(v.unsigned_abs());
                }
                if norms.iter().flatten().any(|&n| n > 65535) {
                    return Err("unsafe projected weight half".into());
                }
            }
        }
        // macOS Metal can wrap only whole pages within one allocation.
        let n = w.len();
        if !w.as_ptr().addr().is_multiple_of(ALIGN) {
            w.reserve_exact(ALIGN / 2);
            w.resize(n + ALIGN / 2, 0);
        }
        let start = w.as_ptr().align_offset(ALIGN);
        if start > w.len() - n {
            return Err("page alignment".into());
        }
        if start != 0 {
            w.copy_within(..n, start)
        }
        w.truncate(n + start);
        self.0[l]
            .set(Group {
                words: w,
                start,
                #[cfg(feature = "metal")]
                bound,
                reach: (lo.unsigned_abs().into(), hi as u128),
            })
            .map_err(|_| "duplicate resident group".into())
    }
    pub(super) fn group(&self, l: usize) -> &Group {
        self.0[l].get().expect("registered group")
    }
    // Inverse of aligned::weights. Only the public ID blocks are
    // read through this access path, never a second full model.
    pub(super) fn value(&self, id: usize, r: usize, c: usize) -> i16 {
        if self.1 {
            let t = id - BODY;
            let i = (t % TILES / 2) * 2 * TILE + 2 * K * r + (t % 2) * K + c;
            return self.group(t / TILES).slice().get(i).copied().unwrap_or(0);
        }
        let i = (c / 128) * 131072 + (r % 128) * 1024 + (c / 2 % 64) * 16 + 2 * (r / 128) + c % 2;
        self.group(id / TILES).slice()[(id % TILES) * TILE + i]
    }
    pub(super) fn selected(&self, id: usize, low: &[E], out: &mut [E]) {
        if self.1 {
            for r in 0..K {
                for c in 0..K {
                    out[r / low.len() * K + c] +=
                        low[r % low.len()] * ext(scalar(i64::from(self.value(id, r, c))));
                }
            }
            return;
        }
        let tile = &self.group(id / TILES).slice()[(id % TILES) * TILE..][..TILE];
        for (x, &d) in tile.iter().enumerate() {
            let r = (x >> 10 & 127) + 128 * (x >> 1 & 7);
            let c = 2 * (x >> 4 & 63) + 128 * (x >> 17) + (x & 1);
            out[r / low.len() * K + c] += low[r % low.len()] * ext(scalar(i64::from(d)));
        }
    }
    #[cfg(feature = "metal")]
    pub(super) fn project(&self, a: &[E], skip: &[u16; SHARDS]) -> Result<Vec<E>> {
        extern "C" {
            fn project_shards(
                code: *const u8,
                len: usize,
                matrices: *const *const i16,
                skip: *const u16,
                a: *const u64,
                out: *mut u64,
                compact: u32,
            ) -> i32;
        }
        let code = include_bytes!("projection.metal");
        let n = if self.1 { columns::NW } else { SHARDS };
        let matrices: Vec<_> = (0..n).map(|l| self.group(l).slice().as_ptr()).collect();
        let raw: Vec<_> = a
            .iter()
            .flat_map(|x| x.coeffs)
            .map(|x| x.to_canonical_u64())
            .collect();
        if raw.len() != 2 * K {
            return Err("row challenge length".into());
        }
        let mut out = vec![0u64; SHARDS * AREA * 2];
        // The validated slices are immutable, live for this entire
        // synchronous call, and have the extents checked in insert().
        // The shader writes only to its own result, copied to out here.
        let rc = unsafe {
            project_shards(
                code.as_ptr(),
                code.len(),
                matrices.as_ptr(),
                skip.as_ptr(),
                raw.as_ptr(),
                out.as_mut_ptr(),
                u32::from(self.1),
            )
        };
        if rc != 0 || out.iter().any(|&v| v >= u64::MAX - 58) {
            return Err("Metal weight projection".into());
        }
        Ok(out
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[x, y]| E::new(F::from_u64(x), F::from_u64(y)))
            .collect())
    }
    #[cfg(not(feature = "metal"))]
    pub(super) fn project(&self, _: &[E], _: &[u16; SHARDS]) -> Result<Vec<E>> {
        Err("Metal unavailable".into())
    }
}
