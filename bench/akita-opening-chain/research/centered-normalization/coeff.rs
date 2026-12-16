fn inner(a: &[E], b: &[E]) -> E {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(E::zero(), |z, (&x, &y)| z + x * y)
}
fn membership(
    ch: &mut impl ProofChannel,
    start: u32,
    bits: usize,
    cnt: &[u32],
    leaves: Option<&[[u16; 2]]>,
) -> Result<Point> {
    let z = ext_challenges::<E, _>(ch, site(start, 0), 2)?;
    let mut roots = [E::one(); 2];
    for (i, &n) in cnt.iter().enumerate() {
        let a = el(i as i64);
        for k in 0..2 {
            if z[k] == a {
                return Err("range pole".into());
            }
            if n > 0 {
                roots[k] *= power(z[k] - a, n)
            }
        }
    }
    let (actual, pt) = product(ch, start + 1, bits, [z[0], z[1]], leaves)?;
    if roots != actual {
        return Err("histogram root".into());
    }
    Ok(pt)
}
#[derive(Clone)]
struct Direction {
    stage: Vec<E>,
    channel: Vec<E>,
    time: Vec<E>,
    role: [E; 4],
    norm: E,
    aux: E,
    hi_time: Vec<E>,
    hi: Vec<[E; 2]>,
}
impl Direction {
    fn separate(
        p: &Input,
        a: &Side,
        main: Point,
        high: Option<Point>,
        mu: E,
        eta: &[E],
    ) -> Result<(Self, E)> {
        let c = p.c;
        let (x, mut goal) = main;
        let b = c.labels().ilog2() as usize;
        let mut role = [E::zero(); 4];
        role[..c.labels()].copy_from_slice(&sc::equality(&x[..b]));
        let time = sc::equality(&x[b..b + c.bits()]);
        let channel = sc::equality(&x[b + c.bits()..b + c.bits() + 10]);
        let stage = sc::equality(&x[b + c.bits() + 10..]);
        let norm = if c.old { scale(role[1], 256) } else { role[0] };
        let aux = if c.old {
            role[0] - scale(role[1], 65536)
        } else {
            E::zero()
        };
        let bias = scale(
            role[2] + role[3] + if c.old { role[0] } else { E::zero() },
            32768,
        );
        for s in 0..S {
            goal -= stage[s] * bias;
            for t in 0..c.t {
                let pos = s * c.t + t;
                let r = &a.rows[pos];
                goal += scale(eta[pos], r.energy);
                if !c.old {
                    let mut k = el(r.q / 2);
                    if r.bits != 0 {
                        for (j, &w) in channel.iter().enumerate() {
                            k -= scale(w, r.displacement(a.indices, j)?);
                        }
                    }
                    goal -= stage[s] * time[t] * role[0] * k;
                }
            }
        }
        let mut hi = vec![[E::zero(); 2]; c.hp * K];
        let mut hi_time = vec![E::zero(); c.t];
        if let Some((point, value)) = high {
            goal += mu * (value - el(128));
            hi_time = sc::equality(&point[..c.bits()]);
            let slot = sc::equality(&point[c.bits()..]);
            for (v, r) in hi.iter_mut().zip(slot) {
                v[1] = mu * r
            }
            for i in 0..S * K {
                for k in 0..2 {
                    let h = p.hi(i, k);
                    if h != UNKNOWN {
                        hi[h][0] = scale(stage[i / K] * channel[i % K] * role[2 + k], -B)
                    }
                }
            }
        }
        Ok((
            Self {
                stage,
                channel,
                time,
                role,
                norm,
                aux,
                hi_time,
                hi,
            },
            goal,
        ))
    }
    fn cell(&self, p: &Input, a: &Side, w: &Witness, i: usize, t: usize) -> Cell {
        let c = p.c;
        let s = i / K;
        let r = &a.rows[s * c.t + t];
        let z = self.stage[s] * self.channel[i % K] * self.time[t];
        let x = el(w.get(p, i, 0, t));
        let y = el(w.get(p, i, 1, t));
        let digit = if c.old {
            el(w.get(p, i, 2, t))
        } else {
            E::zero()
        };
        let q = z * self.norm;
        Cell {
            v: [x, y, digit],
            f: [
                z * self.role[2] + scale(q, r.slope(p.gain[i])),
                z * self.role[3] - scale(q, r.q),
                z * self.aux,
            ],
        }
    }
    // Independent contraction. Sum each shared time term once per stage
    // and each public signed column once per gain. Never visit all (j,t).
    fn terminal(&self, p: &Input, a: &Side, mask: &[[E; 2]], u: &[E], v: &[E]) -> Vec<[E; 3]> {
        let c = p.c;
        let te = sc::equality(u);
        let ce = sc::equality(v);
        let he = sc::equality(&u[c.lanes().ilog2() as usize..]);
        let ch = inner(&ce, &self.channel);
        let ti = inner(&te, &self.time);
        (0..S)
            .into_par_iter()
            .map(|s| {
                let (mut den, mut mult) = (E::zero(), E::zero());
                let mut basis = [E::zero(); 19];
                for t in 0..c.t {
                    let z = self.time[t] * te[t];
                    let r = &a.rows[s * c.t + t];
                    den += scale(z, r.q);
                    if r.a != 0 {
                        mult += scale(z, r.a)
                    } else {
                        for (k, d) in basis.iter_mut().enumerate() {
                            *d += scale(z, r.digits[k])
                        }
                    }
                }
                let mut slope = E::zero();
                let mut projected = [E::zero(); 2];
                for j in 0..K {
                    let i = s * K + j;
                    let g = p.gain[i];
                    let mut val = scale(mult, g.g);
                    if !c.old {
                        for b in g.digits {
                            if b == 0 {
                                break;
                            }
                            let q = basis[b.unsigned_abs() as usize - 1];
                            if b > 0 {
                                val += q
                            } else {
                                val -= q
                            }
                        }
                    }
                    slope += self.channel[j] * ce[j] * val;
                    if !c.direct {
                        for b in 0..c.blocks() {
                            let m = mask[i * c.blocks() + b];
                            for k in 0..2 {
                                projected[k] += ce[j] * he[b] * m[k]
                            }
                        }
                    }
                }
                let z = self.stage[s];
                [
                    z * (self.norm * slope + self.role[2] * ch * ti) + projected[0],
                    z * ch * (self.role[3] * ti - self.norm * den) + projected[1],
                    z * ch * ti * self.aux,
                ]
            })
            .collect()
    }
}
