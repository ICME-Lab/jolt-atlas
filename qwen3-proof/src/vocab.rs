//! Exact ordered top twenty. A coarse integer projection certifies most
//! outsiders. Every ambiguous comparison uses the original unrounded dot.
use crate::{
    arithmetic::{rn, B},
    check,
    forward::{Engine, Trace},
    gkr,
    linear::{scaled, Linear},
    matrix::{plain, transpose_sum, Term},
    model::*,
    pcs::{Registration, E},
    policy::Leader,
    trace::{byte, word, Advice},
    wire::{eq, num, scale, Wire},
    Result,
};
use jolt_field::Zero;
use rayon::prelude::*;

const STEP: i64 = 786432;
const UNIT: i64 = 1 << 20;
const EDGE_LIMIT: usize = 1 << 18;
pub struct Top {
    pub leaders: Vec<[Leader; 20]>,
    raw: Vec<i32>,
    coarse: Vec<i32>,
    error: Vec<i64>,
    limit: Vec<i64>,
    corrections: Vec<Vec<(usize, i64)>>,
    edges: Vec<(usize, usize, i64)>,
}
fn score(m: &Model, y: &[i32], id: usize) -> i64 {
    m.embed(id as u32)
        .iter()
        .zip(y)
        .map(|(&w, &x)| i64::from(w) * i64::from(x))
        .sum()
}
fn precedes(a: Leader, b: Leader) -> bool {
    a.1 > b.1 || a.1 == b.1 && a.0 < b.0
}
fn validate(list: &[Leader]) -> Result<()> {
    for (i, &x) in list.iter().enumerate() {
        check(
            (x.0 as usize) < V && x.1.unsigned_abs() <= (1 << 21),
            "leader domain",
        )?;
        if i > 0 {
            check(
                precedes(list[i - 1], x) && list[..i].iter().all(|y| y.0 != x.0),
                "leader order",
            )?
        }
    }
    Ok(())
}
impl Top {
    pub fn exchange(
        io: &mut Wire,
        r: &Registration,
        p: &Advice,
        policy: crate::policy::Policy,
        source: Option<(&dyn Engine, &Trace)>,
        grid: bool,
    ) -> Result<(Self, Vec<Vec<u16>>)> {
        let n = p.final_h.len() / K;
        let kept = if policy == crate::policy::Policy::Greedy {
            1
        } else {
            20
        };
        let mut raw = vec![];
        let mut coarse = vec![];
        let mut error = vec![];
        let mut limit = vec![];
        let mut leaders = vec![];
        let mut edges = vec![];
        let mut corrections = vec![vec![]; EMB];
        // Only the step is supplied by the device. The public reader
        // recomputes both integer guards for every possible byte (F3954).
        let mut steps = vec![STEP; n];
        if grid {
            for s in &mut steps {
                *s = (1 + i64::from(byte(io, 0)?)) * 8192;
            }
        }
        for (t, h) in p.final_h.as_chunks::<K>().0.iter().enumerate() {
            let step = steps[t];
            let mut norm = 0;
            let mut residual = 0;
            let mut norm_q = 0;
            for (&x, &g) in h.iter().zip(&r.c.gain) {
                let y = i64::from(x) * i64::from(g);
                let q = rn(y, step);
                raw.push(y as i32);
                coarse.push(q as i32);
                norm += i64::from(x).pow(2);
                residual += (y - q * step).pow(2);
                norm_q += q * q;
            }
            check(
                norm <= 32786i64.pow(2) && norm_q <= 1024i64.pow(2),
                "readout direction bound",
            )?;
            let e = if residual == 0 {
                0
            } else {
                (residual - 1).isqrt() / step + 1
            };
            check(e <= 16 && residual <= (step * e).pow(2), "readout error")?;
            error.push(e);
            let mut list = [(0, 0); 20];
            for (j, v) in list[..kept].iter_mut().enumerate() {
                let id = io.u32(source.map_or(0, |(_, tr)| tr.leaders[t][j].0))?;
                check((id as usize) < V, "leader ID")?;
                let a = word(
                    io,
                    source.map_or(0, |(engine, _)| {
                        score(engine.model(), &raw[t * K..], id as usize)
                    }),
                )?;
                check(a.unsigned_abs() <= 1 << 40, "leader magnitude")?;
                *v = (id, rn(a, UNIT) as i32);
                edges.push((t, id as usize, a));
            }
            validate(&list[..kept])?;
            limit.push((i64::from(list[kept - 1].1) * UNIT - UNIT / 2 - 1).div_euclid(step));
            leaders.push(list);
        }
        let q = if io.author {
            coarse.iter().map(|&x| i64::from(x)).collect::<Vec<_>>()
        } else {
            vec![]
        };
        let mut words = vec![];
        for (tile, edits) in corrections.iter_mut().enumerate() {
            let mut fix = vec![];
            if let Some((e, _)) = source {
                let a = e.project(tile, &q, false);
                let mut v = vec![0; p.shape.size()];
                let m = (V - tile * K).min(K);
                for t in 0..n {
                    for j in 0..m {
                        let pos = t * K + j;
                        let z = limit[t] - error[t] * i64::from(r.radii[tile * K + j]) - a[pos];
                        let d = z.div_euclid(B);
                        if d != 0 {
                            fix.push((pos, d));
                        }
                        v[pos] = z as u16;
                    }
                }
                words.push(v);
            }
            let count = io.u32(fix.len().try_into()?)? as usize;
            check(count <= n * K, "readout corrections")?;
            let mut last = None;
            for j in 0..count {
                let (idx, d) = fix.get(j).copied().unwrap_or_default();
                let i = io.u32(idx as u32)? as usize;
                let d = i64::from(byte(io, i8::try_from(d)? as u8)? as i8);
                let t = i / K;
                let id = tile * K + i % K;
                check(
                    last.is_none_or(|k| k < i) && id < V && t < n && d != 0,
                    "readout displacement",
                )?;
                last = Some(i);
                edits.push((i, d * B));
                if d < 0 && !leaders[t][..kept].iter().any(|e| e.0 as usize == id) {
                    let a = word(
                        io,
                        source.map_or(0, |(engine, _)| {
                            score(engine.model(), &raw[t * K..][..K], id)
                        }),
                    )?;
                    check(
                        a.unsigned_abs() <= 1 << 40
                            && precedes(leaders[t][kept - 1], (id as u32, rn(a, UNIT) as i32)),
                        "outsider score",
                    )?;
                    edges.push((t, id, a));
                    check(edges.len() <= EDGE_LIMIT, "exact comparison budget")?;
                }
            }
        }
        Ok((
            Self {
                leaders,
                raw,
                coarse,
                error,
                limit,
                corrections,
                edges,
            },
            words,
        ))
    }
    /// One product-tree terminal. The integer bound for the other entries
    /// follows from the public L2 radii, including the direction rounding error.
    pub fn direct(
        &self,
        r: &Registration,
        tile: usize,
        time: &[E],
        col: &[E],
        f: &mut Linear,
        terms: &mut Vec<Term>,
    ) {
        let m = (V - tile * K).min(K);
        let n = self.leaders.len();
        let a = crate::linear::sum(&col[..m]);
        let b = col[..m]
            .iter()
            .zip(&r.radii[tile * K..])
            .fold(E::zero(), |s, (&u, &q)| s + scale(u, i64::from(q)));
        for (t, &u) in time.iter().take(n).enumerate() {
            f.goal -= u * (scale(a, self.limit[t]) - scale(b, self.error[t]));
        }
        for &(i, d) in &self.corrections[tile] {
            f.goal += scale(time[i / K] * col[i % K], d)
        }
        // W has registered zero rows past V, including at a non-Boolean point.
        let x = transpose_sum(&self.coarse, &time[..n]);
        terms.push(plain(tile, x, col.iter().map(|&v| -v).collect()))
    }

    pub fn exact(
        &self,
        io: &mut Wire,
        m: Option<&Model>,
        f: &mut Linear,
        terms: &mut Vec<Term>,
    ) -> Result<()> {
        // One weighted embedding row per target. Independent tags are drawn
        // after every score is bound. The sumcheck variable is now the target.
        let rows = self.leaders.len();
        let n = rows.next_power_of_two();
        let tags = io.draw(if io.device {
            EDGE_LIMIT
        } else {
            self.edges.len()
        });
        let mut goal = self
            .edges
            .iter()
            .zip(&tags)
            .fold(E::zero(), |s, (&(_, _, a), &u)| s + scale(u, a));
        let mut table = vec![];
        if let Some(m) = m {
            let mut lists = vec![vec![]; rows];
            for (&(t, id, _), &tag) in self.edges.iter().zip(&tags) {
                lists[t].push((id, tag));
            }
            let by_time: Vec<_> = lists
                .par_iter()
                .map(|ids| crate::matrix::embedding_sum(m, ids))
                .collect();
            table = (0..K)
                .into_par_iter()
                .map(|j| {
                    let mut v = Vec::with_capacity(n);
                    for (t, row) in by_time.iter().enumerate() {
                        v.push([row[j], num(i64::from(self.raw[t * K + j]))]);
                    }
                    v.resize(n, [E::zero(); 2]);
                    v
                })
                .collect::<Vec<_>>();
        }
        let mut point = vec![];
        for _ in 0..n.ilog2() {
            let msg = table
                .par_iter()
                .map(|a| gkr::message(a))
                .reduce(|| [E::zero(); 3], gkr::add);
            let x = io.round(&mut goal, msg, 2)?;
            table.par_iter_mut().for_each(|a| gkr::fold(a, x));
            point.push(x);
        }
        let weights = eq(&point);
        let merge = io.coin();
        f.goal += merge * goal;
        let mut a = vec![E::zero(); K * EMB];
        for (&(t, id, _), &tag) in self.edges.iter().zip(&tags) {
            a[id] += weights[t] * tag;
        }
        let y = transpose_sum(&self.raw, &weights[..rows]);
        for (tile, v) in a.as_chunks::<K>().0.iter().enumerate() {
            if io.device || v.iter().any(|x| !x.is_zero()) {
                terms.push(plain(tile, y.clone(), scaled(v, merge)))
            }
        }
        Ok(())
    }
}
impl Top {
    pub fn reports(&self) -> usize {
        self.edges.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ties_and_duplicates() {
        let mut list: [Leader; 20] = std::array::from_fn(|j| (j as u32, 18));
        validate(&list).unwrap();
        assert!(precedes(list[19], (20, 18)));
        assert!(!precedes(list[19], (13, 18)));
        list[19] = (0, 17);
        assert!(validate(&list).is_err());
        list[19] = (21, 19);
        assert!(validate(&list).is_err());
    }
}
