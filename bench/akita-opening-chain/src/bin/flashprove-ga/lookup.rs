// Equality rounds bind low bits first. The final key layout is (u,i,c).
use super::*;
type V = Vec<E>;

const MASKS: usize = 2048;

pub fn fresh() -> Result<Vec<F>> {
    use std::io::Read;
    let mut random = std::io::BufReader::new(std::fs::File::open("/dev/urandom")?);
    let mut v = vec![F::zero(); S];
    for f in &mut v[..2 * MASKS] {
        loop {
            let mut bytes = [0; 8];
            random.read_exact(&mut bytes)?;
            let n = u64::from_le_bytes(bytes);
            if n < u64::MAX - 58 {
                *f = F::from_u64(n);
                break;
            }
        }
    }
    Ok(v)
}

// Linear form in extension-field mask slots. Each term stores its signed coefficient.
#[derive(Clone, Default)]
struct Form {
    shown: E,
    terms: Vec<(usize, E)>,
}
impl Form {
    fn add(&mut self, other: &Self, f: E) {
        self.shown += f * other.shown;
        self.terms
            .extend(other.terms.iter().map(|&(i, c)| (i, c * f)));
    }
    fn scale(&mut self, f: E) {
        self.shown *= f;
        for (_, c) in &mut self.terms {
            *c *= f
        }
    }
}
struct Tape<'a> {
    h: &'a mut Sha3_256,
    masks: Option<&'a [F]>,
    messages: &'a mut V,
    pos: usize,
    slot: usize,
    claims: Vec<Form>,
}
fn pair(v: &[F], i: usize) -> E {
    E::new(v[2 * i], v[2 * i + 1])
}
fn row(x: usize, shift: E) -> E {
    if x & 1 == 0 {
        e(x >> 1)
    } else {
        shift + e((x >> 1) & 255)
    }
}

fn levels(mut v: V, n: usize) -> Vec<V> {
    let mut out = vec![];
    while v.len() > n {
        let mid = v.len() / 2;
        let up = (0..mid).map(|i| v[i] * v[mid + i]).collect();
        out.push(v);
        v = up;
    }
    out.push(v);
    out.reverse();
    out
}
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Tie0,
    Tie,
    Product,
    Leaves,
    Bits,
}
impl Tape<'_> {
    fn send(&mut self, x: E) -> E {
        if self.masks.is_some() {
            self.messages.push(x)
        }
        let v = self.messages[self.pos];
        self.pos += 1;
        absorb(self.h, v);
        v
    }
    fn mask(&mut self) -> (usize, E) {
        let i = self.slot;
        self.slot += 1;
        (i, self.masks.map_or(e(0), |m| pair(m, i)))
    }
    // Compute U+eps H with equality functionals. For u=aX+bX^2 the
    // Boolean average is z(a+b). The linear claim tracks U at the final point.
    fn psc(
        &mut self,
        kind: Kind,
        start: &Form,
        z: &[E],
        mut a: V,
        mut b: V,
        ends: V,
    ) -> (V, Vec<Form>, E) {
        use Kind::*;
        let dy = match kind {
            Tie0 | Tie => 3,
            Leaves => 0,
            _ => 2,
        };
        let degree = |i: usize| if kind == Leaves && i < 5 { 1 } else { 2 };
        let mut hs = e(0);
        let mut parts = vec![];
        for (i, &zi) in z.iter().enumerate() {
            let p: Vec<_> = (0..degree(i)).map(|_| self.mask()).collect();
            for &(_, v) in &p {
                hs += zi * v
            }
            parts.push(p);
        }
        let (ci, c) = self.mask();
        let y: Vec<_> = (0..dy).map(|_| self.mask()).collect();
        let mut left = Form {
            shown: e(0),
            terms: vec![(ci, e(1))],
        };
        let mut cur = self.send(hs + c);
        let eps = draw(self.h);
        cur += eps * start.shown;
        for &(i, t) in &start.terms {
            left.terms.push((i, e(0) - eps * t))
        }
        let mut r = vec![];
        for (i, &zi) in z.iter().enumerate() {
            let mut g = [e(0); 2];
            if self.masks.is_some() {
                let eq = lagrange_weights(&z[i + 1..]).unwrap();
                for (j, &w) in eq.iter().enumerate() {
                    let x = a[2 * j];
                    let dx = a[2 * j + 1] - x;
                    let v = b[2 * j];
                    let dv = b[2 * j + 1] - v;
                    g[0] += w * (x * dv + dx * v);
                    g[1] += w * dx * dv;
                }
            }
            let mut msg = vec![];
            for (d, &(_, u)) in parts[i].iter().enumerate() {
                msg.push(self.send(u + eps * g[d]))
            }
            let t = draw(self.h);
            r.push(t);
            for (d, &v) in msg.iter().enumerate() {
                let f = pow(t, d + 1);
                cur += v * (f - zi);
                left.terms.push((parts[i][d].0, f));
            }
            if self.masks.is_some() {
                contract(&mut a, t);
                contract(&mut b, t)
            }
        }
        if kind == Leaves {
            left.shown = eps - cur;
            self.claims.push(left);
            return (r, vec![], eps);
        }
        let vs = match kind {
            Product => vec![a[0], b[0]],
            Bits => vec![a[0]],
            _ => ends,
        };
        let masks: Vec<_> = vs.iter().map(|_| self.mask()).collect();
        let x = vs[0];
        let mx = masks[0].1;
        let mut coeff = [e(0); 3];
        match kind {
            Tie | Tie0 => {
                let off = usize::from(kind == Tie0);
                let (p, q) = (vs[off], vs[off + 1]);
                let (u, v) = (masks[off].1, masks[off + 1].1);
                coeff = [
                    p * p * v + e(2) * p * u * q,
                    u * u * q + e(2) * p * u * v,
                    u * u * v,
                ];
                if off == 1 {
                    coeff = [mx - coeff[0], e(0) - coeff[1], e(0) - coeff[2]]
                }
            }
            Product => {
                coeff[0] = mx * vs[1] + x * masks[1].1;
                coeff[1] = mx * masks[1].1
            }
            Bits => {
                coeff[0] = mx * (e(2) * x - e(1));
                coeff[1] = mx * mx
            }
            Leaves => unreachable!(),
        }
        let mut msgs = vec![];
        for (d, &(_, u)) in y.iter().enumerate() {
            msgs.push(self.send(u + eps * coeff[d]))
        }
        let beta = draw(self.h);
        for (d, &v) in msgs.iter().enumerate() {
            let f = pow(beta, d + 1);
            cur += v * f;
            left.terms.push((y[d].0, f))
        }
        let mut hidden = vec![];
        for (&v, &(i, u)) in vs.iter().zip(&masks) {
            hidden.push(Form {
                shown: self.send(v + beta * u),
                terms: vec![(i, e(0) - beta)],
            })
        }
        let v = |i: usize| hidden[i].shown;
        let rhs = match kind {
            Tie0 => v(0) - v(1) * v(1) * v(2),
            Tie => v(0) * v(0) * v(1),
            Product => v(0) * v(1),
            Bits => v(0) * (v(0) - e(1)),
            Leaves => unreachable!(),
        };
        left.shown = eps * rhs - cur;
        self.claims.push(left);
        (r, hidden, eps)
    }
    fn descend(&mut self, tree: Vec<V>, mut z: V, mut start: Form, depth: usize) -> (V, Form) {
        for level in 1..=depth {
            let (a, b) = if self.masks.is_some() {
                let v = &tree[level];
                let (l, r) = v.split_at(v.len() / 2);
                (l.to_vec(), r.to_vec())
            } else {
                (vec![e(0)], vec![e(0)])
            };
            let (mut next, end, _) = self.psc(Kind::Product, &start, &z, a, b, vec![]);
            let t = draw(self.h);
            next.push(t);
            start = Form::default();
            start.add(&end[0], e(1) - t);
            start.add(&end[1], t);
            z = next;
        }
        (z, start)
    }
}

pub struct Extra {
    pub mask: V,
    pub zz: V,
    pub bz: V,
    pub constant: E,
}
impl Extra {
    pub fn join(&self, w: &mut [V], target: &mut E) {
        *target -= self.constant;
        for (k, v) in [(2, &self.zz), (3, &self.bz), (4, &self.mask)] {
            for (x, &c) in w[k].iter_mut().zip(v) {
                *x += c
            }
        }
    }
}
// With data absent the verifier consumes the public tape and reconstructs
// every coefficient from the transcript. No tree or private masks are used.
pub fn lookup(
    m: usize,
    h: &mut Sha3_256,
    data: Option<&[Vec<F>]>,
    messages: &mut V,
) -> Result<Extra> {
    let keys = 2 * T * m;
    assert!(keys.is_power_of_two() && keys <= S);
    let depth = keys.ilog2() as usize;
    let key = |i: usize| (i / (2 * m)) * 2 * m + i % 2 * m + (i / 2) % m;
    let shift = draw(h);
    let alpha = draw(h);
    let mut t = Tape {
        h,
        masks: data.map(|d| d[4].as_slice()),
        messages,
        pos: 0,
        slot: 0,
        claims: vec![],
    };
    let mut kt = vec![];
    let mut tt = vec![];
    let mut p = vec![e(0); 32];
    let mut g = p.clone();
    let mut root = e(0);
    let factors: V = (0..S).map(|i| alpha - e(1) - row(i / 32, shift)).collect();
    let mut bits = vec![e(0)];
    if let Some(d) = data {
        bits = d[3].iter().copied().map(lift).collect();
        kt = levels(
            (0..keys)
                .map(|i| alpha - e(i % 2) * shift - lift(d[2][key(i)]))
                .collect(),
            1,
        );
        tt = levels((0..S).map(|i| e(1) + bits[i] * factors[i]).collect(), 32);
        root = kt[0][0];
        g = tt[0].clone();
        p[31] = g[31];
        for j in (0..31).rev() {
            p[j] = p[j + 1] * p[j + 1] * g[j]
        }
    }
    let mut planes = vec![];
    let mut start = Form::default();
    let mut key_start = Form::default();
    for j in 0..31 {
        let mut v = vec![p[j + 1], g[j]];
        if j == 0 {
            v.insert(0, root)
        }
        let (_, mut ends, _) = t.psc(
            if j == 0 { Kind::Tie0 } else { Kind::Tie },
            &start,
            &[],
            vec![],
            vec![],
            v,
        );
        if j == 0 {
            key_start = ends.remove(0)
        }
        start = ends.remove(0);
        planes.push(ends.remove(0));
    }
    planes.push(start);
    let join: V = (0..5).map(|_| draw(t.h)).collect();
    let mut table_start = Form::default();
    for (pl, w) in planes.iter().zip(lagrange_weights(&join)?) {
        table_start.add(pl, w)
    }
    let (zk, mut key_end) = t.descend(kt, vec![], key_start, depth);
    let (zt, ct) = t.descend(tt, join, table_start, 11);
    let (zb, _, eps) = t.psc(
        Kind::Leaves,
        &ct,
        &zt,
        bits.clone(),
        factors.clone(),
        vec![],
    );
    let leaf = t.claims.pop().unwrap();
    let zero: V = (0..N).map(|_| draw(t.h)).collect();
    let minus = bits.iter().map(|&v| v - e(1)).collect();
    let (bit_point, end, _) = t.psc(Kind::Bits, &Form::default(), &zero, bits, minus, vec![]);
    if t.pos != t.messages.len() || t.slot > MASKS {
        return Err("invalid lookup length".into());
    }
    key_end.shown -= alpha - zk[0] * shift;
    let joins = t.claims.len();
    t.claims.push(key_end);
    t.claims.push(leaf);
    t.claims.push(end[0].clone());
    let eta = draw(t.h);
    let mut f = eta;
    let mut out = Extra {
        mask: vec![e(0); S],
        zz: vec![e(0); S],
        bz: vec![e(0); S],
        constant: e(0),
    };
    let basis = E::new(F::zero(), F::one());
    for (j, mut form) in t.claims.into_iter().enumerate() {
        form.scale(f);
        out.constant += form.shown;
        for (s, v) in form.terms {
            out.mask[2 * s] += v;
            out.mask[2 * s + 1] += basis * v
        }
        match j.checked_sub(joins) {
            Some(0) => {
                for (i, c) in lagrange_weights(&zk)?.into_iter().enumerate() {
                    out.zz[key(i)] += f * c
                }
            }
            Some(1) => {
                let w = lagrange_weights(&zb)?;
                let a = f * eps * dot(&w, &factors);
                for (x, c) in out.bz.iter_mut().zip(w) {
                    *x += a * c
                }
            }
            Some(2) => {
                for (x, c) in out.bz.iter_mut().zip(lagrange_weights(&bit_point)?) {
                    *x -= f * c
                }
            }
            _ => (),
        }
        f *= eta;
    }
    Ok(out)
}
