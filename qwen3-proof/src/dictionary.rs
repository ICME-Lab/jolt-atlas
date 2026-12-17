//! One late Akita histogram of challenge-dependent extension-field weights.
//! Two address families are disjoint by an extension coordinate.
use crate::{
    batch, check,
    forward::Trace,
    gkr::{add, Poles},
    model::Constants,
    pcs::{Group, Query, Secret, E, F},
    trace::Shape,
    wire::{dot, eq, num, scale, Wire},
    Result,
};
use jolt_field::{ExtField, Field, One, Zero};
use rayon::prelude::*;

const GAP: usize = 131072;
const BITS: usize = 18;
const SIZE: usize = 1 << BITS;
const LIMBS: usize = 8;
pub fn mark() -> E {
    E::new(F::zero(), F::one())
}
pub struct Alphabet {
    core: i32,
    tails: Vec<i32>,
    blocks: usize,
}
impl Alphabet {
    pub fn exchange(io: &mut Wire, shape: Shape, tr: Option<&Trace>) -> Result<Self> {
        let core = 1i32 << (shape.n.ilog2() + 13).min(21);
        let mut tails = vec![];
        if let Some(tr) = tr {
            for block in &tr.blocks {
                for gate in &block.gate {
                    tails.extend(
                        gate.iter()
                            .copied()
                            .filter(|&x| !(-core..core).contains(&x)),
                    );
                }
            }
            tails.par_sort_unstable();
            tails.dedup()
        }
        let n = io.u32(tails.len().try_into()?)? as usize;
        check(
            n <= 1 << 21 && n <= shape.live * 84 * 1024,
            "Gate tail budget",
        )?;
        if !io.author {
            tails.resize(n, 0)
        }
        for x in &mut tails {
            *x = io.u32(*x as u32)? as i32
        }
        check(
            tails.windows(2).all(|v| v[0] < v[1])
                && tails
                    .iter()
                    .all(|&v| v.unsigned_abs() <= 1 << 30 && !(-core..core).contains(&v)),
            "Gate dictionary",
        )?;
        let blocks = if io.device {
            25
        } else {
            (GAP + 2 * core as usize + n).div_ceil(SIZE)
        };
        Ok(Self {
            core,
            tails,
            blocks,
        })
    }
    pub fn index(&self, x: i32) -> usize {
        GAP + if (-self.core..self.core).contains(&x) {
            (self.core + x) as usize
        } else {
            2 * self.core as usize + self.tails.binary_search(&x).unwrap()
        }
    }
    pub fn size(&self) -> usize {
        self.blocks * SIZE
    }
    fn len(&self) -> usize {
        GAP + 2 * self.core as usize + self.tails.len()
    }
    fn pair(&self, i: usize, c: &Constants, z: E) -> (E, E) {
        if i < GAP {
            let prev = if i == 0 {
                4097
            } else {
                i64::from(c.mass[i - 1])
            };
            (
                mark() + num(i as i64),
                num(prev) + scale(z, i64::from(c.mass[i])),
            )
        } else {
            let j = i - GAP;
            let x = if j < 2 * self.core as usize {
                j as i32 - self.core
            } else {
                self.tails[j - 2 * self.core as usize]
            };
            let (a, b) = c.label(x);
            (
                num(i64::from(x)),
                num(i64::from(a)) + scale(z, i64::from(b)),
            )
        }
    }
}

// F4185–F4191. A scaled sum u/t with one base-field denominator.
// Zero t rejects even at a zero equality weight, label or mixing coin.
#[derive(Clone, Copy)]
struct Ratio(E, F);
impl Ratio {
    fn at(p: Poles, x: E) -> Self {
        let d = (p.a - x) * (p.b - x);
        Self((p.c - x) * d.conjugate(), d.norm())
    }
    fn add(&mut self, w: E, r: Ratio) {
        self.0 = self.0.mul_base(r.1) + (w * r.0).mul_base(self.1);
        self.1 *= r.1;
    }
    fn progression(&mut self, p: Poles, x: E, weights: &[E]) {
        // Forward differences of the cubic numerator and quartic denominator.
        // Extra initialization samples are never included in the product.
        let mut d: [_; 5] = std::array::from_fn(|j| Self::at(p, x + num(j as i64)));
        for k in 1..5 {
            for j in (k..5).rev() {
                let prev = d[j - 1];
                d[j].0 -= prev.0;
                d[j].1 -= prev.1;
            }
        }
        for &w in weights {
            self.add(w, d[0]);
            for j in 0..3 {
                let step = d[j + 1];
                d[j].0 += step.0;
                d[j].1 += step.1;
            }
            d[3].1 += d[4].1;
        }
    }
    fn check(self, expected: E, mix: E) -> Result<()> {
        check(!self.1.is_zero(), "pole on dictionary")?;
        check(
            expected.mul_base(self.1) == mix * self.0,
            "histogram terminal",
        )
    }
}
impl Alphabet {
    fn verify_column(
        &self,
        c: &Constants,
        z: E,
        p: Poles,
        eta: E,
        chi: &[E],
        claims: &[[E; 2]],
    ) -> Result<()> {
        // The low-axis point is shared. Every block still has its own check.
        let mut prefix = Vec::with_capacity(SIZE + 1);
        prefix.push(E::zero());
        for &w in chi {
            prefix.push(*prefix.last().unwrap() + w);
        }
        let tail = GAP + 2 * self.core as usize;
        claims
            .par_iter()
            .enumerate()
            .try_for_each(|(chunk, &[_, b])| {
                let start = chunk * SIZE;
                let end = (start + SIZE).min(self.len());
                let mut l = E::zero();
                let mut sum = Ratio(E::zero(), F::one());
                if start < GAP {
                    let stop = end.min(GAP);
                    sum.progression(p, mark() + num(start as i64), &chi[..stop - start]);
                    for (i, &w) in chi[..stop - start].iter().enumerate() {
                        l += w * self.pair(start + i, c, z).1;
                    }
                }
                let left = start.max(GAP);
                let right = end.min(tail);
                if left < right {
                    // The dense core lies strictly inside the registered run table.
                    let key = |i: usize| (i - GAP) as i32 - self.core;
                    sum.progression(
                        p,
                        num(i64::from(key(left))),
                        &chi[left - start..right - start],
                    );
                    let mut i = left;
                    let mut u = c.runs.partition_point(|r| r.0 <= key(i)) - 1;
                    while i < right {
                        let (_, a, g) = c.runs[u];
                        let j = match c.runs.get(u + 1) {
                            Some(r) if r.0 < key(right) => GAP + (r.0 + self.core) as usize,
                            _ => right,
                        };
                        l += (prefix[j - start] - prefix[i - start])
                            * (num(i64::from(a)) + scale(z, i64::from(g)));
                        i = j;
                        u += 1;
                    }
                }
                for i in start.max(tail)..end {
                    let (x, label) = self.pair(i, c, z);
                    let w = chi[i - start];
                    sum.add(w, Ratio::at(p, x));
                    l += w * label;
                }
                sum.check(b - l, eta)
            })
    }
}

pub struct Table {
    pub group: Group,
    pub root: Vec<u8>,
    pub secret: Option<Secret>,
    pub total: E,
    histogram: Vec<E>,
}
fn pack(histogram: &[E]) -> Vec<Vec<i16>> {
    histogram
        .par_chunks_exact(SIZE)
        .flat_map_iter(|chunk| {
            let mut a = (0..LIMBS)
                .map(|_| Vec::with_capacity(SIZE))
                .collect::<Vec<_>>();
            for x in chunk {
                for j in 0..2 {
                    let z = x.coeffs[j].to_canonical_u64();
                    for k in 0..4 {
                        a[4 * j + k].push(((z >> (16 * k)) as u16 ^ 32768) as i16);
                    }
                }
            }
            a
        })
        .collect()
}
impl Table {
    pub fn bind(
        io: &mut Wire,
        d: &Alphabet,
        c: &Constants,
        z: E,
        histogram: Vec<E>,
    ) -> Result<Self> {
        let group = if io.device {
            Group::new(26, 1)?
        } else {
            Group::new(BITS, d.blocks * LIMBS)?
        };
        let mut secret = None;
        let mut root = vec![];
        let mut total = E::zero();
        if io.author {
            check(histogram.len() == d.size(), "late table length")?;
            let key = group.commit(pack(&histogram))?;
            root = key.bytes();
            secret = Some(key);
            total = (0..d.len())
                .into_par_iter()
                .map(|i| histogram[i] * d.pair(i, c, z).1)
                .reduce(E::zero, |a, b| a + b);
        }
        let root = io.fixed(group.bytes()?, &root)?.to_vec();
        let total = io.field(total)?;
        Ok(Self {
            group,
            root,
            secret,
            total,
            histogram,
        })
    }

    /// Check the evaluation on the two-label column together with the
    /// random rational probe, after the histogram and both totals are fixed.
    pub fn finish(
        &self,
        io: &mut Wire,
        d: &Alphabet,
        c: &Constants,
        z: E,
        p: Poles,
        kernel: E,
    ) -> Result<Query> {
        let eta = io.coin();
        let goal = self.total + eta * kernel;
        let mut public = Vec::new();
        let mut tables = vec![];
        if io.author {
            public.resize(d.size(), E::zero());
            public[..d.len()]
                .par_chunks_mut(4096)
                .enumerate()
                .try_for_each(|(chunk, out)| -> Result<()> {
                    let mut prod = E::one();
                    let mut cache = Vec::with_capacity(out.len());
                    for j in 0..out.len() {
                        let (x, l) = d.pair(4096 * chunk + j, c, z);
                        let den = (p.a - x) * (p.b - x);
                        cache.push((prod, den, p.c - x, l));
                        prod *= den;
                    }
                    let mut inv = prod.inverse().ok_or("pole on dictionary")?;
                    for (v, (prefix, den, f, l)) in out.iter_mut().zip(cache).rev() {
                        *v = l + eta * f * (inv * prefix);
                        inv *= den;
                    }
                    Ok(())
                })?;
            tables = self
                .histogram
                .par_chunks_exact(SIZE)
                .zip(public.par_chunks_exact(SIZE))
                .map(|(a, b)| a.iter().zip(b).map(|(&x, &y)| [x, y]).collect())
                .collect();
        }
        let last = batch::reduce::<2>(io, d.blocks, BITS, goal, tables)?;
        let chi = eq(&last.point);
        let mut values = vec![E::zero(); LIMBS * d.blocks];
        if io.author {
            for (v, t) in values
                .as_chunks_mut::<LIMBS>()
                .0
                .iter_mut()
                .zip(self.histogram.as_chunks::<SIZE>().0.iter())
            {
                let h = t
                    .par_iter()
                    .zip(&chi)
                    .fold(
                        || [E::zero(); 8],
                        |mut a, (&x, &b)| {
                            for j in 0..2 {
                                let z = x.coeffs[j].to_canonical_u64();
                                for k in 0..4 {
                                    a[4 * j + k] +=
                                        scale(b, ((z >> (16 * k)) & 65535) as i64 - 32768)
                                }
                            }
                            a
                        },
                    )
                    .reduce(|| [E::zero(); 8], add);
                v.copy_from_slice(&h)
            }
        }
        io.fields(&mut values)?;
        if !io.author {
            d.verify_column(c, z, p, eta, &chi, &last.values)?;
        }
        for ((i, v), &[a, b]) in values
            .as_chunks::<LIMBS>()
            .0
            .iter()
            .enumerate()
            .zip(&last.values)
        {
            let limb = |j: usize| {
                (0..4).rev().fold(E::zero(), |s, k| {
                    scale(s, 65536) + v[4 * j + k] + num(32768)
                })
            };
            check(
                limb(0) + mark() * limb(1) == a
                    && (!io.author || dot(&chi, &public[i * SIZE..(i + 1) * SIZE]) == b),
                "histogram terminal",
            )?;
        }
        Ok(Query {
            point: last.point,
            values,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn progression_and_live_poles() {
        for offset in [E::zero(), mark()] {
            let x = offset + num(-41);
            let a = x + num(65);
            let weights: Vec<_> = (0..65).map(|i| num(i) * mark() + num(2 - i)).collect();
            for b in [a, a + num(8) * mark()] {
                let poles = Poles {
                    a,
                    b,
                    c: a + (b - a) * num(-3),
                };
                let mut sum = Ratio(E::zero(), F::one());
                let mut expected = E::zero();
                for (i, w) in weights.iter().enumerate() {
                    let key = x + num(i as i64);
                    expected += *w * (poles.c - key) * ((a - key) * (b - key)).inverse().unwrap();
                }
                sum.progression(poles, x, &weights);
                sum.check(expected, E::one()).unwrap();
                assert!(sum.check(expected + E::one(), E::one()).is_err());
                sum.progression(poles, a, &[E::zero()]);
                assert!(sum.check(E::zero(), E::zero()).is_err());
            }
        }
    }

    #[test]
    fn ragged_column_with_empty_block() {
        let d = Alphabet {
            core: 8192,
            tails: vec![-5_000_000, 16384, 5_000_000],
            blocks: 2,
        };
        let c = Constants {
            gain: vec![],
            shifts: vec![],
            heads: vec![],
            phases: vec![],
            mass: vec![17; GAP],
            corrections: vec![],
            runs: vec![(-4_194_304, -3, 7), (-2, 8, -7), (17, 11, 2)],
        };
        let z = mark() + num(7);
        let eta = mark() - num(9);
        let a = num(8192);
        let mut poles = Poles { a, b: a, c: a };
        let mut chi = vec![E::zero(); SIZE];
        let mut claims = [[E::zero(); 2]; 2];
        for i in [
            0,
            GAP - 1,
            GAP,
            GAP + 8190,
            GAP + 8209,
            d.len() - 4,
            d.len() - 3,
            d.len() - 2,
            d.len() - 1,
        ] {
            let (x, l) = d.pair(i, &c, z);
            let w = z + num(i as i64);
            chi[i] = w;
            claims[0][1] += w * (l + eta * (a - x).inverse().unwrap());
        }
        // The first key beyond the core may be a pole. A padded block has zero value.
        d.verify_column(&c, z, poles, eta, &chi, &claims).unwrap();
        claims[1][1] = E::one();
        assert!(d.verify_column(&c, z, poles, eta, &chi, &claims).is_err());
        claims[1][1] = E::zero();
        for point in [num(16_384), num(-5_000_000), num(19), mark() + num(3)] {
            poles.b = point;
            assert!(
                matches!(d.verify_column(&c,z,poles,eta,&chi,&claims),Err(e) if e.to_string()=="pole on dictionary")
            );
        }
    }
}
