// I0542. The occurrence addresses are base field values for the author.
// The reader checks the final projected product in the extension.
#[derive(Clone, Copy)]
enum Probe {
    Shared([E; 2]),
    Mixed(E, E, E), // sum, product, center
    Cubic([F; 3], E, E),
}

// No root in Fp iff multiplication by X^p-X modulo P is invertible.
fn root_free([a, b, c]: [F; 3]) -> bool {
    let shift = |[x, y, z]: [F; 3]| [-z * c, x - z * b, y - z * a];
    let multiply = |v: [F; 3], w: [F; 3]| {
        let s = shift(w);
        let t = shift(s);
        std::array::from_fn(|i| v[0] * w[i] + v[1] * s[i] + v[2] * t[i])
    };
    let x = [F::zero(), F::one(), F::zero()];
    let mut r = x;
    for i in (0..63).rev() {
        r = multiply(r, r);
        if ((u64::MAX - 58) >> i) & 1 != 0 {
            r = shift(r)
        }
    }
    r[1] -= F::one();
    let [l, m, n] = r;
    let s = shift(r);
    let [u, v, w] = shift(s);
    l * (s[1] * w - s[2] * v) - m * (s[0] * w - s[2] * u) + n * (s[0] * v - s[1] * u) != F::zero()
}

impl Probe {
    fn draw(ch: &mut impl ProofChannel, mode: &str) -> Result<Self> {
        if mode == "shared" {
            let z = ext_challenges::<E, _>(ch, site(1002, 1), 2)?;
            if z.contains(&E::zero()) {
                return Err("zero pole".into());
            }
            return Ok(Self::Shared([z[0], z[1]]));
        }
        public_bytes(ch, site(1002, 2), mode.as_bytes())?;
        match mode {
            "mixed" | "bias" => {
                let z = ext_challenges::<E, _>(ch, site(1003, 1), 3)?;
                let a = z[0];
                let b = if mode == "bias" {
                    ext(z[1].coeffs[0]) - a
                } else {
                    z[1]
                };
                if a == E::zero() || b == E::zero() {
                    return Err("zero denominator".into());
                }
                Ok(Self::Mixed(a + b, a * b, a + z[2] * (b - a)))
            }
            "cubic" => {
                for i in 0..256 {
                    let v = ext_challenges::<E, _>(ch, site(1004, i), 2)?;
                    let p = [v[0].coeffs[0], v[0].coeffs[1], v[1].coeffs[0]];
                    if root_free(p) {
                        let t = ext_challenges::<E, _>(ch, site(1005, 0), 2)?;
                        return Ok(Self::Cubic(p, t[0], t[1]));
                    }
                }
                Err("cubic retries".into())
            }
            _ => Err("unexpected probe".into()),
        }
    }

    #[inline]
    fn leaf(self, g: F, w: E) -> Frac {
        match self {
            Self::Mixed(s, p, c) => Frac((c - ext(g)) * w, p + mul_base(ext(g) - s, g)),
            Self::Cubic([a, b, c], u, v) => Frac(
                (mul_base(u + ext(g), g) + v) * w,
                ext(((g + a) * g + b) * g + c),
            ),
            Self::Shared(_) => unreachable!(),
        }
    }

    fn gate(self, r: E) -> Gate {
        match self {
            Self::Mixed(s, p, c) => Gate {
                cubic: false,
                a: c,
                b: E::zero(),
                slope: -r,
                bias: r * (s - c),
                u: E::zero(),
                v: r * (p - c * (s - c)),
            },
            Self::Cubic([x, y, z], a, b) => {
                let h = ext(x) - a;
                Gate {
                    cubic: true,
                    a,
                    b,
                    slope: r,
                    bias: r * h,
                    u: r * (ext(y) - b - a * h),
                    v: r * (ext(z) - b * h),
                }
            }
            _ => unreachable!(),
        }
    }
}

#[derive(Clone, Copy)]
struct Gate {
    cubic: bool,
    a: E,
    b: E,
    slope: E,
    bias: E,
    u: E,
    v: E,
}
impl Gate {
    // Store the affine weight and the positive key during this descent.
    fn prepare(self, q: Frac) -> Frac {
        let g = -q.1.coeffs[0];
        Frac(q.0 + mul_base(self.slope, g) + self.bias, ext(g))
    }
    fn recover(self, q: Frac) -> Frac {
        Frac(q.0 - self.bias - self.slope * q.1, -q.1)
    }
    #[inline]
    fn eval(self, q: Frac) -> E {
        let Frac(l, g) = q;
        if self.cubic {
            ((g + self.a) * g + self.b) * l + self.u * g + self.v
        } else {
            (self.a - g) * l + self.v
        }
    }
    #[inline]
    fn high<const FIRST: bool>(self, x: Frac, y: Frac) -> [E; 2] {
        let d = y.1 - x.1;
        let e = y.0 - x.0;
        if FIRST {
            let t = d.coeffs[0];
            let v = mul_base(e, t);
            if !self.cubic {
                return [-v, E::zero()];
            }
            [
                v * (self.a + x.1 + x.1) + mul_base(x.0, t * t),
                mul_base(v, t),
            ]
        } else if self.cubic {
            let y = d * e;
            let z = d * d;
            [y * (self.a + x.1 + x.1) + z * x.0, z * e]
        } else {
            [-d * e, E::zero()]
        }
    }
    fn msg<const FIRST: bool>(self, v: &[Frac], pad: Frac, x: &[E], claim: E) -> Result<[E; 3]> {
        let n = 1usize << x.len();
        let width = (n / TILES).clamp(2, 2048);
        assert!(v.len() <= n && v.len() % width == 0);
        let low = width.ilog2() as usize;
        let inner = sc::equality(&x[1..low]);
        let outer = sc::equality(&x[low..]);
        let take = usize::from(x[0] == E::zero());
        let used = v.len() / width;
        let block = |i: usize| {
            let mut end = E::zero();
            let mut k = E::zero();
            let mut h = E::zero();
            for (&r, t) in inner.iter().zip(v[i * width..][..width].chunks_exact(2)) {
                let [y, z] = self.high::<FIRST>(t[0], t[1]);
                k += r * y;
                if self.cubic {
                    h += r * z
                }
                if !FIRST {
                    end += r * self.eval(t[take]);
                }
            }
            [end * outer[i], k * outer[i], h * outer[i]]
        };
        let add = |a: [E; 3], b: [E; 3]| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
        let mut v = if n >= 32768 {
            (0..used)
                .into_par_iter()
                .with_min_len(4)
                .map(block)
                .reduce(|| [E::zero(); 3], add)
        } else {
            (0..used).map(block).fold([E::zero(); 3], add)
        };
        if !FIRST {
            let end = v[0] + sum(&outer[used..]) * self.eval(pad);
            v[0] = if take == 1 {
                end - claim
            } else {
                (claim - end) * inv(x[0])?
            };
        }
        Ok(v)
    }
}

fn probe_tree(
    ch: &mut impl ProofChannel,
    stage: u32,
    bits: usize,
    probe: Probe,
    mut input: Option<Vec<Frac>>,
) -> Result<([E; 2], Vec<E>, Frac, E)> {
    if let Probe::Shared(z) = probe {
        return pole_tree(ch, stage, bits, z, input, false);
    }
    let mut levels = Vec::new();
    let mut pads = Vec::new();
    let mut roots = [E::zero(); 4];
    let prove = input.is_some();
    if let Some(raw) = &input {
        let mut n = 1 << bits;
        let mut v = raw
            .par_iter()
            .with_min_len(2048)
            .map(|q| probe.leaf(-q.1.coeffs[0], q.0))
            .collect::<Vec<_>>();
        let mut pad = probe.leaf(F::zero(), E::zero());
        while n > 2 {
            restore_tiles(&mut v, n, (1, [pad; 2]));
            let next = if matches!(probe, Probe::Cubic(..)) {
                v.par_chunks_exact(2)
                    .with_min_len(2048)
                    .map(|p| {
                        let (l, r) = (p[0].1.coeffs[0], p[1].1.coeffs[0]);
                        Frac(mul_base(p[0].0, r) + mul_base(p[1].0, l), ext(l * r))
                    })
                    .collect()
            } else {
                v.par_chunks_exact(2)
                    .with_min_len(2048)
                    .map(|p| p[0].merge(p[1]))
                    .collect()
            };
            levels.push(v);
            pads.push((1, [pad; 2]));
            v = next;
            n /= 2;
            pad = pad.merge(pad);
        }
        roots = [v[0].0, v[0].1, v[1].0, v[1].1];
    }
    exchange_extension_group::<F, E, _>(ch, site(stage, 0), &mut roots)?;
    let [a, b, c, d] = roots;
    let prev = [Frac(a, b), Frac(c, d)];
    let Frac(num, den) = prev[0].merge(prev[1]);
    let result = [num * inv(den)?, E::zero()];
    let alpha = ext_challenge::<E, _>(ch, site(stage, 1))?;
    let (x, claim, pair) = fraction_rounds(
        ch,
        stage,
        bits,
        None,
        true,
        prove,
        levels,
        pads,
        vec![alpha],
        prev[0].line(prev[1], alpha),
        prev,
        |_, _| {},
        None,
    )?;
    let last = stage + 31;
    let rho = ext_challenge::<E, _>(ch, site(last, 0))?;
    let gate = probe.gate(rho);
    let pad = gate.prepare(Frac(E::zero(), E::zero()));
    let mut v = input.take().unwrap_or_default();
    v.par_iter_mut()
        .with_min_len(2048)
        .for_each(|q| *q = gate.prepare(*q));
    let mut y = Vec::new();
    let mut s = claim.mix(rho);
    for j in 0..bits {
        let mut m = if !prove {
            [E::zero(); 3]
        } else if j == 0 {
            gate.msg::<true>(&v, pad, &x, s)?
        } else {
            gate.msg::<false>(&v, pad, &x[j..], s)?
        };
        if j == 0 {
            let [l, r] = pair.map(|q| q.mix(rho));
            m[0] = r - l;
            if s != l + x[0] * m[0] {
                return Err("leaf endpoints".into());
            }
        }
        let id = site(last, j + 1);
        exchange_extension_group::<F, E, _>(
            ch,
            id,
            &mut m[usize::from(j == 0)..2 + usize::from(gate.cubic)],
        )?;
        let t = ext_challenge::<E, _>(ch, id)?;
        s += (t - x[j]) * m[0] + t * (t - E::one()) * (m[1] + (t + E::one()) * m[2]);
        y.push(t);
        if prove {
            let step = |q: &[Frac]| q[0].line(q[1], t);
            if v.len() >= 32768 {
                v = v.par_chunks_exact(2).with_min_len(2048).map(step).collect()
            } else {
                for k in 0..v.len() / 2 {
                    v[k] = step(&v[2 * k..]);
                }
                v.truncate(v.len() / 2)
            }
            restore_tiles(&mut v, 1 << (bits - 1 - j), (1, [pad; 2]));
        }
    }
    let mut end = if prove {
        [v[0].0, v[0].1]
    } else {
        [E::zero(); 2]
    };
    exchange_extension_group::<F, E, _>(ch, site(last, bits + 1), &mut end)?;
    let q = Frac(end[0], end[1]);
    if gate.eval(q) != s {
        return Err("probe terminal".into());
    }
    Ok((result, y, gate.recover(q), E::zero()))
}
#[test]
fn probe_identity() -> Result<()> {
    for mode in ["mixed", "bias", "cubic"] {
        for b in 2..=15 {
            let tag = b"explicit probe test";
            let mut ch = new_prover_channel(tag);
            let p = Probe::draw(&mut ch, mode)?;
            let n = 1usize << b;
            let used = if b < 8 { n } else { n / 64 * 41 };
            let mut v = (0..used)
                .map(|i| {
                    Frac(
                        E::new(scalar(i as i64 - 7), scalar(i as i64 * 3 + 1)),
                        -el((i * 39 % 101) as i64 - 50),
                    )
                })
                .collect::<Vec<_>>();
            let mut direct = E::zero();
            for &f in &v {
                let g = -f.1;
                direct += match p {
                    Probe::Mixed(s, d, c) => (c - g) * f.0 * inv(g * g - s * g + d)?,
                    Probe::Cubic([a, b, c], u, z) => {
                        (g * g + u * g + z)
                            * f.0
                            * inv(g * g * g + ext(a) * g * g + ext(b) * g + ext(c))?
                    }
                    _ => unreachable!(),
                };
            }
            let z = probe_tree(&mut ch, 2000, b, p, Some(v.clone()))?;
            assert_eq!(z.0, [direct, E::zero()]);
            let bytes = ch.narg_string();
            let words = b * b + 4 * b + 2 + b * usize::from(mode == "cubic");
            assert_eq!(bytes.len(), 16 * words);
            v.resize(n, Frac(E::zero(), E::zero()));
            let at = sc::equality(&z.1);
            assert_eq!(
                z.2,
                at.iter()
                    .zip(&v)
                    .fold(Frac(E::zero(), E::zero()), |a, (&w, f)| Frac(
                        a.0 + w * f.0,
                        a.1 + w * f.1
                    ))
            );
            let mut full = new_prover_channel(tag);
            let p2 = Probe::draw(&mut full, mode)?;
            probe_tree(&mut full, 2000, b, p2, Some(v.clone()))?;
            assert_eq!(bytes, full.narg_string());
            let mut reader = new_verifier_channel(tag, bytes);
            let q = Probe::draw(&mut reader, mode)?;
            assert_eq!(z, probe_tree(&mut reader, 2000, b, q, None)?);
            reader.check_eof()?;
            let gate = p.gate(el(17));
            let v = v.into_iter().map(|x| gate.prepare(x)).collect::<Vec<_>>();
            for x in [E::zero(), E::one(), el(3)] {
                let e = vec![x; b];
                let w = sc::equality(&e[1..]);
                let f = |t: E| {
                    v.chunks_exact(2)
                        .zip(&w)
                        .map(|(a, &k)| gate.eval(a[0].line(a[1], t)) * k)
                        .sum::<E>()
                };
                let d = f(E::one()) - f(E::zero());
                let s = f(E::zero()) + x * d;
                let [u, k, h] = gate.msg::<false>(&v, v[0], &e, s)?;
                assert_eq!(u, d);
                assert_eq!([k, h], gate.msg::<true>(&v, v[0], &e, s)?[1..]);
                let t = E::new(scalar(3), scalar(11));
                assert_eq!(
                    s + (t - x) * d + t * (t - E::one()) * (k + (t + E::one()) * h),
                    f(t)
                );
            }
        }
    }
    let zero = Probe::Mixed(el(3), el(2), el(7));
    assert!(
        probe_tree(
            &mut new_prover_channel(b"bad"),
            2000,
            3,
            zero,
            Some(vec![Frac(el(3), -el(1)); 8])
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn sample_vectors() {
    for line in include_str!("samples.txt").lines() {
        let v = line
            .split_ascii_whitespace()
            .map(|x| x.parse::<u64>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(
            root_free([F::from_u64(v[0]), F::from_u64(v[1]), F::from_u64(v[2])]),
            v[3] == 1
        );
    }
}
