//! All prompt positions and all response predictors, including the last one.
//! Matrices are tiled by output except for O and Down, which are transposed.
use crate::{arithmetic::*, check, model::*, policy::*, Result};
use rayon::prelude::*;

pub trait Engine {
    fn model(&self) -> &Model;
    fn project(&self, tile: usize, x: &[i64], transpose: bool) -> Vec<i64>;
}
pub struct Host(pub Model);
impl Engine for Host {
    fn model(&self) -> &Model {
        &self.0
    }
    fn project(&self, tile: usize, x: &[i64], transpose: bool) -> Vec<i64> {
        let src = self.0.tile(tile);
        let mut w: Vec<i32> = src.iter().map(|&x| i32::from(x)).collect();
        if let Some(shift) = self.0.c.shift(tile) {
            for row in w.as_chunks_mut::<K>().0 {
                for (x, s) in row.iter_mut().zip(shift) {
                    *x <<= s
                }
            }
        }
        for (i, delta) in self.0.c.correction(tile) {
            w[i] += delta
        }
        apply_tile(&w, x, transpose)
    }
}

// All products and intermediate sums are integers within the binary64 mantissa.
// Split the two wide paths at 22 bits. Bounds are recorded at registration.
#[cfg(target_os = "macos")]
fn apply_tile(w: &[i32], x: &[i64], transpose: bool) -> Vec<i64> {
    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        fn cblas_dgemm(
            layout: i32,
            a: i32,
            b: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f64,
            lhs: *const f64,
            ldx: i32,
            rhs: *const f64,
            ldw: i32,
            beta: f64,
            out: *mut f64,
            ldo: i32,
        );
    }
    let n = x.len() / K;
    assert!(n <= MAX_T && x.len() == n * K && w.len() == TILE);
    let width = K as i32;
    let wf: Vec<_> = w.iter().map(|&x| f64::from(x)).collect();
    let run = |v: Vec<f64>| {
        let mut y = vec![0.; x.len()];
        // SAFETY: row major n×K times K×K, all slices have the checked extent.
        unsafe {
            cblas_dgemm(
                101,
                111,
                if transpose { 111 } else { 112 },
                n as i32,
                width,
                width,
                1.,
                v.as_ptr(),
                width,
                wf.as_ptr(),
                width,
                0.,
                y.as_mut_ptr(),
                width,
            )
        };
        y.into_iter().map(|z| z as i64).collect::<Vec<_>>()
    };
    if transpose {
        let mut a = run(x.iter().map(|&v| (v >> 22) as f64).collect());
        let b = run(x.iter().map(|&v| (v & ((1 << 22) - 1)) as f64).collect());
        for (y, z) in a.iter_mut().zip(b) {
            *y = (*y << 22) + z
        }
        a
    } else {
        run(x.iter().map(|&v| v as f64).collect())
    }
}
#[cfg(not(target_os = "macos"))]
fn apply_tile(w: &[i32], x: &[i64], transpose: bool) -> Vec<i64> {
    let w = if transpose {
        (0..TILE)
            .map(|i| w[(i % K) * K + i / K])
            .collect::<Vec<_>>()
    } else {
        w.to_vec()
    };
    (0..x.len())
        .into_par_iter()
        .map(|i| {
            let a = &x[i / K * K..][..K];
            let b = &w[i % K * K..][..K];
            a.iter().zip(b).map(|(&v, &k)| v * i64::from(k)).sum()
        })
        .collect()
}

pub struct Stage {
    pub x: Vec<i64>,
    pub h: Vec<i32>,
    pub d: Vec<i64>,
}
pub struct Block {
    pub y: [Vec<i32>; 4],
    pub rot: [Vec<i16>; 3],
    pub rows: Vec<Row>,
    pub gate: [Vec<i32>; 3],
}
pub struct Trace {
    pub stages: Vec<Stage>,
    pub blocks: Vec<Block>,
    pub leaders: Vec<[Leader; 20]>,
}

pub fn normalize(s: usize, x: Vec<i64>) -> Result<Stage> {
    let mut h = vec![0; x.len()];
    let d = x
        .par_chunks_exact(K)
        .zip(h.par_chunks_exact_mut(K))
        .map(|(a, b)| direction(s, a, b))
        .collect::<Result<Vec<_>>>()?;
    Ok(Stage { x, h, d })
}
fn add(dst: &mut [i64], y: Vec<i64>) {
    assert_eq!(dst.len(), y.len());
    for (v, r) in dst.iter_mut().zip(y) {
        *v += r
    }
}
pub fn mix_attention(
    c: &Constants,
    rot: &[Vec<i16>; 3],
    v: &[i32],
    n: usize,
) -> (Vec<Row>, [Vec<i64>; 2]) {
    let mut rows = vec![Row::default(); n * 16];
    let mut av: [Vec<i64>; 2] = std::array::from_fn(|_| vec![0; n * K]);
    for i in 0..2 {
        av[i]
            .par_chunks_exact_mut(128)
            .zip(rows[i * n * 8..(i + 1) * n * 8].par_iter_mut())
            .enumerate()
            .for_each(|(idx, (a, row))| {
                let t = idx / 8;
                let kv = (i * 4 + idx % 8 / 2) * 128;
                let q = &rot[i][idx * 128..][..128];
                let scores = (0..=t)
                    .map(|k| {
                        let key = &rot[2][k * K + kv..][..128];
                        q.iter()
                            .zip(key)
                            .map(|(&x, &y)| i64::from(x) * i64::from(y))
                            .sum::<i64>()
                    })
                    .collect::<Vec<_>>();
                *row = attention(c, &scores);
                for (k, &s) in scores.iter().enumerate() {
                    let weight = mass(c, row.shift - s) + if k == t { MASS - row.total } else { 0 };
                    if weight != 0 {
                        for (z, &u) in a.iter_mut().zip(&v[k * K + kv..][..128]) {
                            *z += weight * i64::from(u)
                        }
                    }
                }
            });
    }
    (rows, av)
}

fn advance(e: &dyn Engine, stages: &mut Vec<Stage>, blocks: &mut Vec<Block>) -> Result<()> {
    let c = &e.model().c;
    let l = blocks.len();
    let tile = EMB + 21 * l;
    let current = &stages[l * 2];
    let mut x = current.x.clone();
    let h: Vec<_> = current.h.iter().map(|&v| i64::from(v)).collect();
    let n = x.len() / K;
    let y: [Vec<i32>; 4] = std::array::from_fn(|i| {
        e.project(tile + i, &h, false)
            .into_iter()
            .map(|v| rn(v, B).try_into().unwrap())
            .collect()
    });
    let rot = std::array::from_fn(|i| {
        let mut out = vec![0; n * K];
        for (j, (a, b)) in y[i]
            .as_chunks::<128>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<128>().0.iter_mut())
            .enumerate()
        {
            head(c, l, j / 8, i == 2, a, b);
        }
        out
    });
    let (rows, av) = mix_attention(c, &rot, &y[3], n);
    for (i, v) in av.iter().enumerate() {
        add(&mut x, e.project(tile + 4 + i, v, true))
    }
    let mid = normalize(l * 2 + 1, x)?;
    let h: Vec<_> = mid.h.iter().map(|&v| i64::from(v)).collect();
    let mut x = mid.x.clone();
    stages.push(mid);
    let gate = std::array::from_fn(|i| {
        let g = e.project(tile + 6 + i, &h, false);
        let mut a = e.project(tile + 9 + i, &h, false);
        let mut b = e.project(tile + 12 + i, &h, false);
        for ((u, v), &k) in a.iter_mut().zip(&mut b).zip(&g) {
            let (f5, f8) = c.label(k.try_into().unwrap());
            (*u, *v) = (*u * i64::from(f8) + *v * i64::from(f5), *u * i64::from(f5))
        }
        add(&mut x, e.project(tile + 15 + i, &a, true));
        add(&mut x, e.project(tile + 18 + i, &b, true));
        g.into_iter().map(|z| z as i32).collect()
    });
    blocks.push(Block { y, rot, rows, gate });
    stages.push(normalize(l * 2 + 2, x)?);
    Ok(())
}

fn insert(list: &mut [Leader; 20], v: Leader) {
    let i = list.partition_point(|&(k, s)| s > v.1 || (s == v.1 && k < v.0));
    if i < 20 {
        list.copy_within(i..19, i + 1);
        list[i] = v;
    }
}

pub fn readout(e: &dyn Engine, h: &[i32]) -> Vec<[Leader; 20]> {
    let mut lists = vec![[(u32::MAX, i32::MIN); 20]; h.len() / K];
    let v: Vec<_> = h
        .iter()
        .zip(e.model().c.gain.iter().cycle())
        .map(|(&z, &g)| i64::from(z) * i64::from(g))
        .collect();
    for j in 0..EMB {
        let raw = e.project(j, &v, false);
        for (list, row) in lists.iter_mut().zip(raw.as_chunks::<K>().0.iter()) {
            for (i, &a) in row.iter().take((V - j * K).min(K)).enumerate() {
                let z: i32 = rn(a, 1 << 20).try_into().unwrap();
                if z > list[19].1 {
                    insert(list, ((j * K + i) as u32, z))
                }
            }
        }
    }
    lists
}
pub fn run(e: &dyn Engine, req: &Request) -> Result<Trace> {
    req.validate()?;
    let x = req
        .ids()
        .flat_map(|id| e.model().embed(id).iter().map(|&x| i64::from(x) << 24))
        .collect();
    let mut stages = vec![normalize(0, x)?];
    let mut blocks = Vec::with_capacity(L);
    for _ in 0..L {
        advance(e, &mut stages, &mut blocks)?;
    }
    let h = &stages[2 * L].h[(req.prompt.len() - 1) * K..];
    let leaders = readout(e, h);
    check(leaders.len() == req.response.len(), "targets")?;
    Ok(Trace {
        stages,
        blocks,
        leaders,
    })
}
pub fn decide(req: &Request, leaders: &[[Leader; 20]]) -> Result<Report> {
    req.report(
        leaders
            .iter()
            .enumerate()
            .map(|(i, a)| choose(req.policy, i, a))
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ordered_ties() {
        let mut v = [(u32::MAX, i32::MIN); 20];
        for i in (0..40).rev() {
            insert(&mut v, (i, 42));
        }
        assert_eq!(v[19].0, 19);
        assert_eq!(v[0].0, 0)
    }
}
