//! W selector X = U V in the first ten column rounds. U is shared
//! across columns, with one list of incident tiles per input role.
//! Keep the original W for down coefficients and Akita partials.
use super::*;
use std::collections::BTreeMap;
const ROLES: usize = 4 * BODY + 2;

#[derive(PartialEq, Eq, Clone, Copy)]
enum Method {
    Stock,
    Quadratic,
    Shared,
    Check,
}

pub(super) struct Selector {
    method: Method,
    inputs: Vec<E>,
    tiles: Vec<Vec<(usize, E)>>,
    contracted: Vec<E>,
}

impl Selector {
    pub(super) fn new(active: bool) -> Result<(Self, Vec<E>)> {
        let method = if active {
            match std::env::var("AKITA_BASIS").as_deref() {
                Ok("stock") | Err(std::env::VarError::NotPresent) => Method::Stock,
                Ok("quadratic") => Method::Quadratic,
                Ok("shared") => Method::Shared,
                Ok("check") => Method::Check,
                _ => return Err("invalid AKITA_BASIS".into()),
            }
        } else {
            Method::Stock
        };
        let n = if matches!(method, Method::Shared | Method::Check) {
            ROLES
        } else {
            0
        };
        let dense = if method == Method::Shared {
            0
        } else {
            SHARDS * AREA
        };
        Ok((
            Self {
                method,
                inputs: Vec::with_capacity(n * K),
                tiles: Vec::with_capacity(n),
                contracted: vec![],
            },
            vec![E::zero(); dense],
        ))
    }
    fn shared(&self) -> bool {
        matches!(self.method, Method::Shared | Method::Check)
    }
    // Pass the input once for all tiles using it. Each original matrix
    // retains its individual tag. Neither weights nor tags are inferred.
    pub(super) fn input(&mut self, xp: &mut [E], start: usize, x: &[E], tags: &[E]) {
        if !xp.is_empty() {
            for (offset, &a) in tags.iter().enumerate() {
                let i = (start + offset) * K;
                for (z, &q) in xp[i..i + K].iter_mut().zip(x) {
                    *z = a * q
                }
            }
        }
        if self.shared() {
            self.inputs.extend_from_slice(&x[..K]);
            self.tiles
                .push(tags.iter().enumerate().map(|(i, &a)| (start + i, a)).collect());
        }
    }
    pub(super) fn tied(&mut self, xp: &mut [E], f: &rows::First, a: &[E], tag: E) {
        if !xp.is_empty() {
            f.bind(xp, a, tag);
        }
        if self.shared() {
            let mut u = BTreeMap::new();
            for (&id, &coef) in f.ids.iter().zip(&f.tags) {
                *u.entry(BODY * TILES + id / K).or_insert_with(E::zero) += tag * coef * a[id % K];
            }
            self.inputs.extend_from_slice(&f.h);
            self.tiles.push(u.into_iter().collect());
        }
    }
    fn expand(&self) -> Vec<E> {
        let mut xp = vec![E::zero(); SHARDS * TILES];
        for (edges, &val) in self.tiles.iter().zip(&self.inputs) {
            for &(i, c) in edges {
                xp[i] += c * val;
            }
        }
        xp
    }
    fn init(&mut self, w: &[E]) -> Result<()> {
        if self.tiles.len() != ROLES || self.inputs.len() != ROLES * K || w.len() != SHARDS * AREA {
            return Err("invalid W projection shape".into());
        }
        self.contracted = vec![E::zero(); ROLES * K];
        for (edges, out) in self.tiles.iter().zip(self.contracted.as_chunks_mut::<K>().0) {
            for &(tile, c) in edges {
                for (d, &x) in out.iter_mut().zip(&w[tile * K..(tile + 1) * K]) {
                    *d += c * x
                }
            }
        }
        eprintln!(
            "shared inputs {} edges {} check {}",
            ROLES,
            self.tiles.iter().map(Vec::len).sum::<usize>(),
            self.method == Method::Check
        );
        Ok(())
    }
    pub(super) fn message(&mut self, j: usize, w: &[E], xp: &[E]) -> Result<[E; 9]> {
        if self.method == Method::Stock {
            return Ok(samples().map(|t| value(w, xp, t)));
        }
        let (l, r) = if self.shared() && j < 10 {
            if j == 0 {
                self.init(w)?
            }
            (self.contracted.as_slice(), self.inputs.as_slice())
        } else {
            (w, xp)
        };
        let [x, y, z] = low::numeric(l, r);
        let msg = samples().map(|t| x + t * (y - x + (t - E::one()) * z));
        if self.method == Method::Check
            && (low::numeric(w, xp) != [x, y, z] || msg != samples().map(|t| value(w, xp, t)))
        {
            return Err(format!("W message mismatch at round {}", j + 1).into());
        }
        Ok(msg)
    }
    pub(super) fn advance(&mut self, j: usize, xp: &mut Vec<E>, p: E) -> Result<()> {
        if !xp.is_empty() {
            fold(xp, p)
        }
        if self.shared() && j < 10 {
            fold(&mut self.inputs, p);
            if !self.contracted.is_empty() {
                fold(&mut self.contracted, p)
            }
            if j == 9 {
                if self.tiles.len() != ROLES || self.inputs.len() != ROLES {
                    return Err("W role boundary".into());
                }
                let resolved = self.expand();
                if self.method == Method::Check && *xp != resolved {
                    return Err("W terminal selector mismatch".into());
                }
                *xp = resolved;
                self.inputs = vec![];
                self.contracted = vec![];
                self.tiles = vec![];
            }
        }
        Ok(())
    }
}
