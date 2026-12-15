//! Known token rows are already authenticated by the first sumcheck.
//! Unknown rows are bounded once per representative, at the original
//! vocabulary projection point. Neither maxima nor winners are advice.
use super::*;

pub(super) const D: usize = 132;
pub(super) const PROMPT: usize = 24;
pub(super) const R: usize = 1001;
pub(super) const LIMIT: usize = (D * PLANES - BODY * 42 * 1024) / (9 * HEAD_TILES);
const GROUPS: usize = 10;
const P: i128 = 1024;
const EMPTY: usize = usize::MAX;
type Upper = [i64; GROUPS];

pub(super) fn buckets(model: &[u8]) -> Result<&[u8]> {
    let bins = model
        .get(267266 + 1024 * 128..)
        .ok_or("missing vocabulary norm registration")?;
    if bins.len() != VOCAB || bins.iter().any(|&b| b as usize >= GROUPS) {
        return Err("vocabulary norm registration".into());
    }
    Ok(bins)
}

fn radius(g: usize) -> i128 {
    128 * (3 + g as i128)
}
fn dot_int(x: &[i64], y: &[i64]) -> i64 {
    // Signed 24 by 24 or 24 by 16 bit words, at most 1024 products.
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
fn cutoff(raw: i64) -> i64 {
    ((raw + 512) >> 10) * 1024 - 513
}
fn check_known(raw: i64, target: i64, id: usize, winner: usize) -> Result<()> {
    if raw > target + 1024 * i64::from(id >= winner) {
        return Err("known vocabulary candidate wins".into());
    }
    Ok(())
}

include!("cover_claims.inc");

pub(super) struct Known {
    raw: Vec<i64>,
    pub(super) slot: Vec<usize>,
    pub(super) targets: Vec<i64>,
}

impl Known {
    pub(super) fn new(ids: &[usize], x: &[i64], embedding: &[i64]) -> Result<Self> {
        if ids.len() != PROMPT + R || x.len() != R * K || embedding.len() != (PROMPT + R - 1) * K {
            return Err("cover geometry".into());
        }
        let slot = map(ids)?;
        let mut raw = Vec::with_capacity(R);
        let mut targets = Vec::with_capacity(R);
        for (row, &w) in x.as_chunks::<K>().0.iter().zip(&ids[PROMPT..]) {
            let pos = slot[w];
            let product = dot_int(&embedding[pos * K..][..K], row);
            raw.push(product);
            targets.push(cutoff(i64::from(i32::try_from(product)?)));
        }
        Ok(Self { slot, targets, raw })
    }
    pub(super) fn known(&self, id: usize) -> bool {
        self.slot[id] != EMPTY
    }
}

// Closest nonnegative integer scalar at fixed denominator P. For this
// profile the extra bound keeps the squared comparison inside i128.
fn parameters(aa: i64, xx: i64, ax: i64) -> Option<(i128, i128)> {
    if aa <= 0 {
        return None;
    }
    let h = (P * i128::from(ax) + i128::from(aa) / 2).div_euclid(i128::from(aa));
    if !(1..=2 * P).contains(&h) {
        return None;
    }
    let d = P * P * i128::from(xx) + h * h * i128::from(aa) - 2 * P * h * i128::from(ax);
    (d >= 0).then_some((h, d))
}
fn ceil_root(t: i128) -> i128 {
    let s = t.isqrt();
    s + i128::from(s * s < t)
}
fn tighten(upper: &mut Upper, t: i64, h: i128, d: i128) {
    for (g, u) in upper.iter_mut().enumerate() {
        let value = (P * i128::from(t) - ceil_root(radius(g).pow(2) * d)).div_euclid(h);
        // d < 2^80 and h >= 1. The numerator has magnitude below 2^52.
        *u = (*u).min(value as i64)
    }
}

pub(super) struct Head {
    pub(super) reps: Vec<usize>,
    pub(super) upper: Vec<Upper>,
}
impl Head {
    fn owners(owners: &[u8]) -> Result<Vec<usize>> {
        if owners.len() != 2 * R {
            return Err("cover assignment length".into());
        }
        let id: Vec<_> = owners
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| usize::from(u16::from_le_bytes(*b)))
            .collect();
        if id.iter().any(|&j| j >= R || id[j] != j) {
            return Err("cover assignment must point to a root".into());
        }
        Ok(id)
    }
    pub(super) fn new(owners: &[u8], x: &[i64], known: &Known) -> Result<Self> {
        let id = Self::owners(owners)?;
        let rows = x.as_chunks::<K>().0;
        Self::from_dots(&id, known, |i, j| {
            let (a, b) = (&rows[j], &rows[i]);
            (dot_int(a, a), dot_int(b, b), dot_int(a, b))
        })
    }
    fn from_dots(id: &[usize], known: &Known, read: impl Fn(usize, usize) -> (i64, i64, i64)) -> Result<Self> {
        let reps: Vec<_> = (0..R).filter(|&i| id[i] == i).collect();
        if reps.is_empty() || reps.len() > LIMIT {
            return Err("cover capacity".into());
        }
        let mut upper: Vec<_> = known.targets.iter().map(|&t| [t; GROUPS]).collect();
        for (i, &j) in id.iter().enumerate() {
            if i == j {
                continue;
            }
            let (aa, xx, ax) = read(i, j);
            let (h, d) = parameters(aa, xx, ax).ok_or("invalid cover scale")?;
            tighten(&mut upper[j], known.targets[i], h, d);
        }
        Ok(Self { reps, upper })
    }

    pub(super) fn project(&self, x: &[i64], b: &[E]) -> Vec<E> {
        let mut coefficients = vec![E::zero(); R];
        for &j in &self.reps {
            coefficients[j] = b[PROMPT - 1 + j];
        }
        weighted(x, &coefficients, K)
    }
}

// All exception products are checked directly with authenticated inputs.
// Keep the full W selector, substituting each known product on the right.
pub(super) struct Terms<'a> {
    pub(super) bins: &'a [u8],
    pub(super) ids: &'a [usize],
    pub(super) inputs: &'a [i64],
    pub(super) x: &'a [i64],
    pub(super) a: &'a [E],
    pub(super) b: &'a [E],
    pub(super) tags: &'a [E],
    pub(super) lo: &'a mut [E],
    pub(super) quad: &'a mut [E],
}
impl Terms<'_> {
    pub(super) fn append(&mut self, known: &Known, head: &Head, start: usize) -> Result<(E, usize)> {
        let rows = self.x.as_chunks::<K>().0;
        let mut selected = vec![false; R];
        for &j in &head.reps {
            selected[j] = true
        }
        let mut out = E::zero();
        let mut index = start;
        for t in 0..HEAD_TILES {
            let mut mass = [E::zero(); GROUPS];
            let mut direct = vec![E::zero(); R];
            for id in t * K..((t + 1) * K).min(VOCAB) {
                let coeff = self.a[id % K];
                if !known.known(id) {
                    mass[self.bins[id] as usize] += coeff;
                    continue;
                }
                let w = &self.inputs[known.slot[id] * K..][..K];
                for (i, row) in rows.iter().enumerate() {
                    let y = dot_int(w, row);
                    check_known(y, known.targets[i], id, self.ids[PROMPT + i])?;
                    if selected[i] {
                        direct[i] += coeff * ext(scalar(y - BIAS))
                    }
                }
            }
            for &j in &head.reps {
                let m = self.tags[N_BODY + t] * self.b[PROMPT - 1 + j];
                let mut rhs = direct[j];
                for (&c, &ub) in mass.iter().zip(&head.upper[j]) {
                    rhs += c * ext(scalar(ub - BIAS))
                }
                out += m * rhs;
                for k in 0..9 {
                    if !self.lo.is_empty() {
                        self.lo[index] = m * ext(scalar(1 << (3 * k)));
                        self.quad[index] = E::zero();
                    }
                    index += 1;
                }
            }
        }
        Ok((out, index))
    }
}

#[cfg(feature = "metal")]
pub(super) mod selection {
    use super::*;
    use rayon::prelude::*;
    pub struct Peaks(pub Vec<Upper>);

    impl Peaks {
        pub fn new() -> Self {
            Self(vec![[i64::MIN; GROUPS]; R])
        }

        // These rounded maxima only suggest assignments. Neither
        // their authenticity nor tightness is needed by the verifier.
        pub fn from_decode(path: std::ffi::OsString) -> Result<Self> {
            let mut data = Vec::new();
            let cap = R * GROUPS * 4;
            fs::File::open(path)?.take((cap + 1) as u64).read_to_end(&mut data)?;
            if data.len() != cap {
                return Err("head maximum length".into());
            }
            let mut result = Self::new();
            for (out, b) in result.0.iter_mut().flatten().zip(data.as_chunks::<4>().0) {
                *out = i64::from(i32::from_le_bytes(*b)) * 1024 + 511;
            }
            Ok(result)
        }

        pub fn update(
            &mut self,
            known: &Known,
            bins: &[u8],
            base: usize,
            scores: &[i64],
            width: usize,
        ) -> Result<Vec<i32>> {
            let mut stored = vec![0i32; scores.len()];
            self.0
                .par_iter_mut()
                .zip(scores.par_chunks_exact(width))
                .zip(stored.par_chunks_exact_mut(width))
                .try_for_each(|((out, row), dest)| -> std::result::Result<(), &'static str> {
                    for (j, (&product, val)) in row.iter().zip(dest).enumerate() {
                        *val = i32::try_from(product).map_err(|_| "head cache out of range")?;
                        if !known.known(base + j) {
                            let bucket = bins[base + j] as usize;
                            out[bucket] = out[bucket].max(product);
                        }
                    }
                    Ok(())
                })?;
            Ok(stored)
        }

        pub fn choose(&self, x: &[i64], known: &Known) -> Result<Vec<u8>> {
            let rows = x.as_chunks::<K>().0;
            let norm: Vec<_> = rows.iter().map(|r| dot_int(r, r)).collect();
            let edges: Vec<Vec<usize>> = rows
                .par_iter()
                .enumerate()
                .map(|(j, anchor)| {
                    if self.0[j].iter().any(|&m| m > known.targets[j]) {
                        return Vec::new();
                    }
                    (0..R)
                        .filter(|&i| {
                            if j == i {
                                return true;
                            }
                            let Some((h, d)) = parameters(norm[j], norm[i], dot_int(anchor, &rows[i])) else {
                                return false;
                            };
                            self.0[j].iter().enumerate().all(|(g, &m)| {
                                if m == i64::MIN {
                                    return true;
                                }
                                let room = P * i128::from(known.targets[i]) - h * i128::from(m);
                                room >= 0 && room * room >= radius(g).pow(2) * d
                            })
                        })
                        .collect()
                })
                .collect();
            let mut owner = vec![EMPTY; R];
            let mut left = R;
            while left > 0 {
                let mut best = (0, 0);
                for (j, list) in edges.iter().enumerate() {
                    if owner[j] != EMPTY || list.len() <= best.1 {
                        continue;
                    }
                    let n = list.iter().filter(|&&i| owner[i] == EMPTY).count();
                    if n > best.1 {
                        best = (j, n)
                    }
                }
                if best.1 == 0 {
                    return Err("no strict cover".into());
                }
                for &i in &edges[best.0] {
                    if owner[i] == EMPTY {
                        owner[i] = best.0;
                        left -= 1
                    }
                }
            }
            Ok(owner.into_iter().flat_map(|j| (j as u16).to_le_bytes()).collect())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tied_candidates_and_budgets() {
        for winner in [0, 1, 151935] {
            for id in [0, 1, 151935] {
                for y in [-4, 0, 7] {
                    for w in [-512, 0, 511] {
                        let target = cutoff(1024 * y + w);
                        for d in [-513, -512, 0, 511, 512] {
                            let c = 1024 * y + d;
                            let rounded = (c + 512) >> 10;
                            assert_eq!(
                                check_known(c, target, id, winner).is_ok(),
                                rounded < y || (rounded == y && id >= winner)
                            );
                        }
                    }
                }
            }
        }
        for t in [-123, 0, 47] {
            for h in [1, 1023, 1024, 2048] {
                for d in [0, 1, 2, 9, 123456789] {
                    let mut up = [i64::MAX; GROUPS];
                    tighten(&mut up, t, h, d);
                    for (g, &bound) in up.iter().enumerate() {
                        let passes = |v: i64| {
                            let room = P * i128::from(t) - h * i128::from(v);
                            room >= 0 && room * room >= radius(g).pow(2) * d
                        };
                        assert!(passes(bound));
                        assert!(!passes(bound + 1))
                    }
                }
            }
        }
        assert_eq!(LIMIT, 714);
    }
}
