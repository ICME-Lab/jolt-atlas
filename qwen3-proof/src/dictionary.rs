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
use jolt_field::{Field, One, Zero};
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
        let mut public = vec![E::zero(); d.size()];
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
        let mut tables = vec![];
        if io.author {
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
        for ((v, t), &[a, b]) in values
            .as_chunks::<LIMBS>()
            .0
            .iter()
            .zip(public.as_chunks::<SIZE>().0.iter())
            .zip(&last.values)
        {
            let limb = |j: usize| {
                (0..4).rev().fold(E::zero(), |s, k| {
                    scale(s, 65536) + v[4 * j + k] + num(32768)
                })
            };
            check(
                limb(0) + mark() * limb(1) == a && dot(&chi, t) == b,
                "histogram terminal",
            )?;
        }
        Ok(Query {
            point: last.point,
            values,
        })
    }
}
