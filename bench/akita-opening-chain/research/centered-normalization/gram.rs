// I0518. Time blocks with one unweighted short Gram per four rows.
const D: usize = 23;
#[derive(Clone, Default)]
struct Small {
    f: [E; D],
    z: [E; D],
}
struct Stage {
    v: Vec<Small>,
    gram: Vec<[[i64; 4]; 4]>,
    small: Vec<[E; 3]>,
    x: Vec<E>,
}
impl Stage {
    fn new(s: usize, p: &Input, d: &Direction, a: &Side, w: &Witness) -> Self {
        let c = p.c;
        let mut v = vec![Small::default(); c.t];
        let mut gram = vec![[[0i64; 4]; 4]; c.t / 4];
        for (t, r) in a.rows[s * c.t..][..c.t].iter().enumerate() {
            let q = d.stage[s] * d.time[t];
            let f = &mut v[t].f;
            f[0] = scale(q * d.norm, r.a);
            if r.a == 0 {
                for (k, &digit) in r.digits.iter().enumerate() {
                    f[1 + k] = scale(q * d.norm, digit)
                }
            }
            f[20] = q * d.role[2];
            f[21] = q * d.role[3] - scale(q * d.norm, r.q);
            f[22] = q * d.aux;
        }
        for (j, &ch) in d.channel.iter().enumerate() {
            let i = s * K + j;
            let g = p.gain[i];
            let cg = scale(ch, g.g);
            let lo = p.flat(i, 0);
            let row = |k: usize| &w.cols[lo / K + k][j * c.t..][..c.t];
            let draw = |k: usize, t: usize| -> i64 {
                let h = p.hi(i, k);
                row(k)[t] as i64
                    + if h != UNKNOWN {
                        B * w.cols[S * c.cols() + h / K][(h % K) * c.t + t] as i64
                    } else {
                        0
                    }
            };
            for (block, z) in gram.iter_mut().enumerate() {
                let x: [i64; 4] = std::array::from_fn(|k| draw(0, block * 4 + k));
                for k in 0..4 {
                    for l in k..4 {
                        z[k][l] += x[k] * x[l]
                    }
                }
                for (k, &x) in x.iter().enumerate() {
                    let t = block * 4 + k;
                    let h = &mut v[t].z;
                    let u = scale(ch, x);
                    h[0] += scale(cg, x);
                    if !c.old {
                        for digit in g.digits {
                            if digit == 0 {
                                break;
                            }
                            let slot = &mut h[digit.unsigned_abs() as usize];
                            if digit > 0 {
                                *slot += u
                            } else {
                                *slot -= u
                            }
                        }
                    }
                    if c.direct {
                        h[20] += u
                    }
                    h[21] += scale(ch, draw(1, t));
                    if c.old {
                        h[22] += scale(ch, row(2)[t].into())
                    }
                }
            }
        }
        Self {
            v,
            gram,
            small: vec![],
            x: vec![],
        }
    }
    fn parts(&self, b: usize, l: &[E]) -> [E; 3] {
        let n = l.len();
        let mut out = [E::zero(); 3];
        for t in (0..n).step_by(2) {
            let (h, d) = (l[t], l[t + 1] - l[t]);
            let (mut a, mut b0, mut c) = (E::zero(), E::zero(), E::zero());
            if b == 0 {
                let g = &self.gram[t / 4];
                let k = t % 4;
                (a, b0, c) = (el(g[k][k]), el(g[k][k + 1]), el(g[k + 1][k + 1]));
            } else if b == 1 {
                [a, b0, c] = self.small[t / 2];
            } else {
                for line in self.x.chunks_exact(self.v.len() / 4) {
                    let (x, y) = (line[t], line[t + 1]);
                    a += x * x;
                    b0 += x * y;
                    c += y * y;
                }
            }
            let k = a - b0 - b0 + c;
            out[0] += a * h;
            out[1] += h * k + (d + d) * (b0 - a);
            out[2] += d * k;
            let (r, z) = (&self.v[t], &self.v[t + 1]);
            for i in 0..D {
                out[0] += r.f[i] * r.z[i];
                out[1] += (z.f[i] - r.f[i]) * (z.z[i] - r.z[i]);
            }
        }
        out
    }
    fn next(&mut self, s: usize, n: usize, rs: &[E], p: &Input, w: &Witness) {
        let r = *rs.last().unwrap();
        for j in 0..n / 2 {
            let (x, y) = (&self.v[2 * j], &self.v[2 * j + 1]);
            self.v[j] = Small {
                f: std::array::from_fn(|i| x.f[i] + r * (y.f[i] - x.f[i])),
                z: std::array::from_fn(|i| x.z[i] + r * (y.z[i] - x.z[i])),
            };
        }
        match rs.len() {
            1 => {
                self.small = self
                    .gram
                    .iter()
                    .map(|m| {
                        let a = E::one() - r;
                        let cell = |j: usize, k: usize| {
                            let [x, y] = [2 * j, 2 * k];
                            let b = if j == k { m[x][y + 1] } else { m[x + 1][y] };
                            scale(a * a, m[x][y])
                                + scale(a * r, m[x][y + 1] + b)
                                + scale(r * r, m[x + 1][y + 1])
                        };
                        [cell(0, 0), cell(0, 1), cell(1, 1)]
                    })
                    .collect();
                self.gram.clear();
            }
            2 => {
                let wt = sc::equality(rs);
                self.x = (0..K * n / 2)
                    .map(|i| {
                        let (j, t) = (i / (n / 2), 4 * (i % (n / 2)));
                        (0..4).fold(E::zero(), |v, k| {
                            v + scale(wt[k], w.get(p, s * K + j, 0, t + k))
                        })
                    })
                    .collect();
            }
            _ => {
                for a in self.x.chunks_exact_mut(self.v.len() / 4) {
                    for j in 0..n / 2 {
                        a[j] = a[2 * j] + r * (a[2 * j + 1] - a[2 * j])
                    }
                }
            }
        }
    }
    fn restore(&self, i: usize, b: usize, p: &Input, d: &Direction, w: &Witness, wt: &[E]) -> Cell {
        let c = p.c;
        let g = p.gain[i];
        let f = &self.v[b].f;
        let mut h = f[20] + scale(f[0], g.g);
        if !c.old {
            for k in g.digits {
                if k == 0 {
                    break;
                }
                let z = f[k.unsigned_abs() as usize];
                if k > 0 {
                    h += z
                } else {
                    h -= z
                }
            }
        }
        let ch = d.channel[i % K];
        let mut out = Cell {
            v: [E::zero(); 3],
            f: [ch * h, ch * f[21], ch * f[22]],
        };
        out.v[0] = self.x[(i % K) * (c.t / 4) + b];
        for k in 1..c.cols() {
            let loc = p.flat(i, k);
            let t0 = b * wt.len();
            let lo = &w.cols[loc / K][loc % K * c.t + t0..][..wt.len()];
            let mut v = lo
                .iter()
                .zip(wt)
                .fold(E::zero(), |v, (&x, &u)| v + scale(u, x.into()));
            if k == 1 {
                let k = p.hi(i, 1);
                if k != UNKNOWN {
                    let hi = &w.cols[c.cols() * S + k / K][k % K * c.t + t0..][..wt.len()];
                    v += scale(
                        hi.iter()
                            .zip(wt)
                            .fold(E::zero(), |v, (&x, &u)| v + scale(u, x.into())),
                        B,
                    );
                }
            }
            out.v[k] = v;
        }
        out
    }
}
fn early(
    ch: &mut impl ProofChannel,
    p: &Input,
    a: &Side,
    w: &Witness,
    d: &Direction,
    eta: &mut Vec<E>,
    extra: &mut [Cell],
    goal: &mut E,
    time: &mut Vec<E>,
) -> Result<Vec<Cell>> {
    let c = p.c;
    let mut stages = (0..S)
        .into_par_iter()
        .map(|s| Stage::new(s, p, d, a, w))
        .collect::<Vec<_>>();
    for b in 0..c.lanes().ilog2() as usize {
        let n = c.t >> b;
        let mut m = stages
            .par_iter()
            .enumerate()
            .map(|(s, z)| z.parts(b, &eta[s * n..][..n]))
            .reduce(|| [E::zero(); 3], plus);
        if c.direct {
            for j in (0..n).step_by(2) {
                m = plus(m, extra[j].terms(extra[j + 1], E::zero(), E::zero()))
            }
        }
        let r = reduce_round(ch, 140, b, goal, m, true)?;
        time.push(r);
        fold(eta, r);
        stages
            .par_iter_mut()
            .enumerate()
            .for_each(|(s, z)| z.next(s, n, time, p, w));
        if c.direct {
            fold_cells(extra, n, r)
        }
    }
    let wt = sc::equality(time);
    Ok((0..S * K * c.blocks())
        .into_par_iter()
        .with_min_len(64)
        .map(|ix| {
            let i = ix / c.blocks();
            stages[i / K].restore(i, ix % c.blocks(), p, d, w, &wt)
        })
        .collect())
}
