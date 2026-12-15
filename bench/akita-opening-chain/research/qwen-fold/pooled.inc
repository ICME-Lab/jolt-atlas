// I0196. A cubic suffix on unrelated points produces the common suffix
// of the next level. Keep the same child order and per-tree projections.
const SUFFIX: usize = 16;
type AtLevel<T> = (Vec<E>, T, [T; 2]);

trait Child: Copy + Send + Sync {
    const EXTRA: usize;
    fn project(self, rho: E) -> E;
    fn gate(self, b: Self, rho: E) -> E;
    fn diff(self, b: Self) -> Self;
    fn along(self, b: Self, t: E) -> Self;
    fn pack(self, out: &mut [E]);
    fn read(src: &[E]) -> Self;
}
impl Child for E {
    const EXTRA: usize = 0;
    fn project(self, _: E) -> E {
        self
    }
    fn gate(self, b: E, _: E) -> E {
        self * b
    }
    fn diff(self, b: E) -> E {
        self - b
    }
    fn along(self, b: E, t: E) -> E {
        self + t * (b - self)
    }
    fn pack(self, out: &mut [E]) {
        out[0] = self;
    }
    fn read(src: &[E]) -> E {
        src[0]
    }
}
impl Child for Frac {
    const EXTRA: usize = 1;
    fn project(self, r: E) -> E {
        self.mix(r)
    }
    fn gate(self, b: Frac, r: E) -> E {
        self.merge(b).mix(r)
    }
    fn diff(self, b: Frac) -> Frac {
        Frac(self.0 - b.0, self.1 - b.1)
    }
    fn along(self, b: Frac, t: E) -> Frac {
        self.line(b, t)
    }
    fn pack(self, out: &mut [E]) {
        out.copy_from_slice(&[self.0, self.1]);
    }
    fn read(src: &[E]) -> Frac {
        Frac(src[0], src[1])
    }
}

struct Tail<T> {
    address: Vec<E>,
    suffix: Vec<E>,
    v: Vec<T>,
    claim: E,
    rho: E,
}

fn local_message<T: Child>(v: &[T], x: &[E], claim: E, old: Option<[E; 2]>, rho: E) -> Quadratic {
    if v.is_empty() {
        return Quadratic::empty();
    }
    tree_message(
        v,
        x,
        E::one(),
        claim,
        old,
        |&a, &b| a.gate(b, rho),
        |d| d[2].diff(d[0]).gate(d[3].diff(d[1]), rho),
    )
}

fn partial<T: Child>(
    ch: &mut impl ProofChannel,
    stage: u32,
    suffix: usize,
    mut x: Vec<E>,
    prior: [T; 2],
    rho: E,
    mut claim: E,
    mut address: Vec<E>,
    mut v: Vec<T>,
) -> Result<Tail<T>> {
    if suffix == 0 || suffix >= x.len() || address.len() + suffix > x.len() {
        return Err("empty local prefix".into());
    }
    let end = x.len() - suffix;
    for i in address.len()..end {
        let old = (i == 0).then(|| prior.map(|a| a.project(rho)));
        let msg = local_message(&v, &x[i..], claim, old, rho);
        let r = msg.round(ch, stage, i + T::EXTRA, true, x[i], old, &mut claim)?;
        if !v.is_empty() {
            fold_tree(&mut v, |a, b| a.along(b, r));
        }
        address.push(r);
    }
    let suffix = x.split_off(end);
    if !v.is_empty() && v.len() != 2 << suffix.len() {
        return Err("invalid suffix buffer".into());
    }
    Ok(Tail {
        address,
        suffix,
        v,
        claim,
        rho,
    })
}

fn pool<T: Child>(
    ch: &mut impl ProofChannel,
    stage: u32,
    common: bool,
    mut jobs: Vec<Tail<T>>,
) -> Result<Vec<AtLevel<T>>> {
    let start = Instant::now();
    let suffix = jobs.first().ok_or("empty suffix batch")?.suffix.clone();
    let s = suffix.len();
    if jobs.iter().any(|j| j.suffix.len() != s || common && j.suffix != suffix) {
        return Err("unrelated suffix".into());
    }
    // No fresh multiplier is available while sending a local prefix.
    let mut weight = ext_challenges::<E, _>(ch, site(stage, 0), jobs.len())?;
    let mut sum = jobs.iter().zip(&weight).fold(E::zero(), |v, (j, &w)| v + j.claim * w);
    let mut coeffs = vec![Quadratic::empty(); jobs.len()];
    for i in 0..s {
        let mut cubic = [E::zero(); 3];
        let mut q = Quadratic::empty();
        for ((j, m), &w) in jobs.iter().zip(&mut coeffs).zip(&weight) {
            *m = local_message(&j.v, &j.suffix[i..], j.claim, None, j.rho);
            if common {
                q.d += w * m.d;
                q.k += w * m.k;
            } else {
                let h = m.cubic(j.suffix[i]);
                for k in 0..3 {
                    cubic[k] += w * h[k];
                }
            }
        }
        let r = if common {
            q.round(ch, stage, i + 1, true, suffix[i], None, &mut sum)?
        } else {
            sc::round(ch, stage, i + 1, &mut cubic, &mut sum)?
        };
        for ((j, m), w) in jobs.iter_mut().zip(&coeffs).zip(&mut weight) {
            let x = j.suffix[i];
            if !common {
                *w *= (E::one() - r) * (E::one() - x) + r * x;
            }
            if !j.v.is_empty() {
                j.claim += (r - x) * m.d + r * (r - E::one()) * m.k;
                fold_tree(&mut j.v, |a, b| a.along(b, r));
            }
            j.address.push(r);
        }
    }
    let stride = 1 + T::EXTRA;
    let mut data = vec![E::zero(); 2 * stride * jobs.len()];
    for (j, dst) in jobs.iter().zip(data.chunks_exact_mut(2 * stride)) {
        for (v, out) in j.v.iter().zip(dst.chunks_exact_mut(stride)) {
            v.pack(out);
        }
    }
    exchange_extension_group::<F, E, _>(ch, site(stage, s + 1), &mut data)?;
    let mut found = E::zero();
    let mut children = vec![];
    for ((j, w), d) in jobs.iter().zip(weight).zip(data.chunks_exact(2 * stride)) {
        let a = T::read(&d[..stride]);
        let b = T::read(&d[stride..]);
        found += w * a.gate(b, j.rho);
        children.push([a, b]);
    }
    if found != sum {
        return Err("shared suffix endpoints".into());
    }
    let u = ext_challenge(ch, site(stage, s + 2))?;
    if std::env::var_os("AKITA_PHASES").is_some() {
        eprintln!(
            "pooled {} jobs {} suffix {} fields {} time {}",
            stage,
            jobs.len(),
            s,
            data.len() + s * (3 - usize::from(common)),
            start.elapsed().as_nanos()
        );
    }
    Ok(jobs
        .into_iter()
        .zip(children)
        .map(|(mut j, pair)| {
            j.address.insert(0, u);
            (j.address, pair[0].along(pair[1], u), pair)
        })
        .collect())
}

// The original tree descending to the four-word level leaves no other
// large row live. Resume its pair level now and revisit the leaves later.
fn scalar_local(
    ch: &mut impl ProofChannel,
    stage: u32,
    keep: usize,
    point: AtLevel<E>,
    words: Option<&[u16]>,
    shifts: &[E],
    last: bool,
) -> Result<Tail<E>> {
    let (x, mut claim, pair) = point;
    let mut y = vec![];
    let mut v = vec![];
    if let Some(w) = words {
        if last {
            let grid = LeafGrid::across(w, &x[2..], shifts);
            let r = grid
                .first(pair, x[1])
                .round(ch, stage, 0, true, x[0], Some(pair), &mut claim)?;
            let u = grid.second(r).round(ch, stage, 1, true, x[1], None, &mut claim)?;
            v = restore_pairs(w, r, u, shifts);
            y.extend([r, u]);
        } else {
            let (r, folded) = resume_products(ch, stage, w, shifts, &x, pair, &mut claim)?;
            v = folded;
            y.push(r);
        }
    }
    partial(ch, stage, keep, x, pair, E::zero(), claim, y, v)
}

impl Context {
    fn pooling(&self) -> bool {
        self.cut && block_scores() && std::env::var("AKITA_TREE_SUFFIX").as_deref() == Ok("16")
    }

    fn range_buffer(&self, calls: &[Call]) -> Vec<u16> {
        let mut buf = vec![0; calls.iter().map(|c| c.len).sum()];
        let mut pos = 0;
        for c in calls {
            let dest = &mut buf[pos..][..c.len];
            let l = &self.layers[c.layer];
            if c.start == GAP {
                dest.copy_from_slice(&l.rem);
            } else {
                l.fill_range(&self.d, c.start, dest);
            }
            pos += c.len;
        }
        buf
    }

    fn scalar_tails(
        &self,
        ch: &mut impl ProofChannel,
        blocks: &[(usize, usize, Vec<Call>)],
        roots: &[E],
        cut: &[Restart],
    ) -> Result<Vec<AtLevel<E>>> {
        let mut previous = vec![].into_iter();
        for last in [false, true] {
            let mut tails = vec![];
            let mut filled = 0;
            let mut words = 0;
            for (i, (h, g, calls)) in blocks.iter().enumerate() {
                let shifts = &roots[*h..h + g];
                let n = calls.iter().map(|c| c.len).sum::<usize>().ilog2() as usize;
                let stage = 15000 + 32 * i as u32;
                let begin = Instant::now();
                let buf = self.private.as_ref().map(|_| self.range_buffer(calls));
                filled += begin.elapsed().as_nanos();
                words += 1usize << n;
                let point = if last {
                    previous.next().ok_or("scalar tail split")?
                } else {
                    let (x, p, _, pair) = scalar_descent(ch, stage, n, &cut[i], shifts, buf.as_deref(), true)?;
                    (x, p, pair)
                };
                tails.push(scalar_local(
                    ch,
                    stage + n as u32 - u32::from(!last),
                    SUFFIX,
                    point,
                    buf.as_deref(),
                    shifts,
                    last,
                )?);
            }
            if std::env::var_os("AKITA_PHASES").is_some() {
                eprintln!("tail input {} words {} fill {}", u8::from(last), words, filled);
            }
            let ends = pool(ch, 21000 + u32::from(last), last, tails)?;
            if last {
                return Ok(ends);
            }
            previous = ends.into_iter();
        }
        unreachable!()
    }
}

fn fraction_local(
    ch: &mut impl ProofChannel,
    stage: u32,
    keep: usize,
    point: AtLevel<Frac>,
    mut v: Vec<Frac>,
    source: Option<&dyn FractionPairs>,
) -> Result<Tail<Frac>> {
    let (x, claim, pair) = point;
    let rho = ext_challenge(ch, site(stage, 0))?;
    let mut sum = claim.mix(rho);
    let mut address = vec![];
    if let Some(q) = source {
        let prior = pair.map(|p| p.mix(rho));
        let msg = Quadratic {
            a: prior[0],
            d: prior[1] - prior[0],
            k: q.leading(&x[1..], rho),
        };
        let r = msg.round(ch, stage, 1, true, x[0], Some(prior), &mut sum)?;
        v = q.folded(1 << (x.len() - 1), r);
        address.push(r);
    }
    partial(ch, stage, keep, x, pair, rho, sum, address, v)
}

impl Context {
    fn fraction_tails(
        &self,
        ch: &mut impl ProofChannel,
        cut: &FractionCut,
        z: E,
        beta: E,
        tables: &[Weighted],
    ) -> Result<Vec<AtLevel<Frac>>> {
        let n = cut.point.len() + LOCAL_FRACTION;
        let mut previous = vec![].into_iter();
        for last in [false, true] {
            let mut tails = vec![];
            for i in 0..7 {
                let j = 4 * i;
                let st = 6100 + 64 * j as u32;
                let layers = &self.layers[j..][..4];
                let q = reads::KeyQuad::new(self.d.t, z, layers, &tables[j..][..4]);
                let mark;
                let source: &dyn FractionPairs = if layers.iter().any(|l| !l.shifts.is_empty()) {
                    mark = Marked {
                        inner: &q,
                        layers,
                        size: 8 * self.d.t * self.d.t,
                        beta,
                    };
                    &mark
                } else {
                    &q
                };
                let src = self.private.is_some().then_some(source);
                let (point, row) = if last {
                    (previous.next().ok_or("fraction tail split")?, vec![])
                } else {
                    let mut levels = fraction_rows(n, src);
                    let row = if src.is_some() { levels.remove(0) } else { vec![] };
                    let pair = cut.children[i];
                    let claim = pair[0].line(pair[1], cut.point[0]);
                    let point = fraction_rounds(
                        ch,
                        st,
                        n - 2,
                        None,
                        true,
                        src.is_some(),
                        levels,
                        cut.point.clone(),
                        claim,
                        pair,
                        |_, _| {},
                    )?;
                    (point, row)
                };
                tails.push(fraction_local(
                    ch,
                    st + n as u32 - u32::from(!last),
                    SUFFIX,
                    point,
                    row,
                    if last { src } else { None },
                )?);
            }
            let ends = pool(ch, 21100 + u32::from(last), last, tails)?;
            if last {
                return Ok(ends);
            }
            previous = ends.into_iter();
        }
        unreachable!()
    }
}

#[cfg(test)]
#[test]
fn shared_suffix_against_literal_evaluations() -> Result<()> {
    // Both numerator and denominator are checked against direct sums.
    // The first variable can be Boolean, as can any coordinate of the suffix.
    fn exercise<T: Child + std::fmt::Debug + PartialEq>(
        make: impl Fn(E, E) -> T,
        words: impl Fn(T) -> [E; 2],
        combine: impl Fn(T, T) -> T,
    ) -> Result<()> {
        let tag = b"joint suffix";
        let s = 3;
        let mut inputs = vec![];
        for j in 1..=3 {
            let a = |i: i64| E::new(scalar(i * i - 7), scalar(5 * i + 1));
            let v = (0..(2 << (j + s)))
                .map(|k| {
                    let i = 97 * j as i64 + k as i64;
                    make(a(i), a(2 * i + 33))
                })
                .collect::<Vec<_>>();
            inputs.push((v, a(j as i64 + 2)));
        }
        let add = |y: [E; 2], w: E, z: T| {
            let [n, d] = words(z);
            [y[0] + w * n, y[1] + w * d]
        };
        for common in [false, true] {
            let mut parents = vec![];
            {
                for (k, (v, rho)) in inputs.iter().enumerate() {
                    let mut x = vec![el((k % 2) as i64); k + 1];
                    x.extend([E::zero(), E::one(), if common { el(3) } else { *rho }]);
                    let prior = [0, 1].map(|bit| {
                        let [n, d] = sc::equality(&x[1..])
                            .into_iter()
                            .enumerate()
                            .fold([E::zero(); 2], |y, (i, w)| {
                                let a = 4 * i + 2 * bit;
                                add(y, w, combine(v[a], v[a + 1]))
                            });
                        make(n, d)
                    });
                    let [a, b] = prior.map(&words);
                    let mix = |[u, v]: [E; 2]| u + *rho * v;
                    let claim = mix(a) + x[0] * (mix(b) - mix(a));
                    parents.push((x, prior, claim));
                }
            }
            fn get<T: Child>(
                ch: &mut impl ProofChannel,
                prove: bool,
                s: usize,
                inputs: &[(Vec<T>, E)],
                parents: &[(Vec<E>, [T; 2], E)],
            ) -> Result<Vec<Tail<T>>> {
                inputs
                    .iter()
                    .zip(parents)
                    .enumerate()
                    .map(|(k, ((v, rho), (x, prior, claim)))| {
                        partial(
                            ch,
                            1700 + k as u32,
                            s,
                            x.clone(),
                            *prior,
                            *rho,
                            *claim,
                            vec![],
                            if prove { v.clone() } else { vec![] },
                        )
                    })
                    .collect()
            }
            let mut p = new_prover_channel(tag);
            let jobs = get(&mut p, true, s, &inputs, &parents)?;
            let prefix = 1 + 3 + 5;
            assert_eq!(p.narg_string().len(), 16 * prefix);
            let results = pool(&mut p, 1705, common, jobs)?;
            let start = 16 * (prefix + (3 - usize::from(common)) * s);
            assert_eq!(p.narg_string().len(), start + 16 * 6 * (1 + T::EXTRA));
            for ((v, _), (x, both, pair)) in inputs.iter().zip(&results) {
                for (b, &child) in pair.iter().enumerate() {
                    let direct = sc::equality(&x[1..])
                        .into_iter()
                        .enumerate()
                        .fold([E::zero(); 2], |y, (i, w)| add(y, w, v[2 * i + b]));
                    assert_eq!(words(child), direct);
                }
                let direct = sc::equality(x)
                    .into_iter()
                    .enumerate()
                    .fold([E::zero(); 2], |y, (i, w)| add(y, w, v[i]));
                assert_eq!(words(*both), direct);
                assert_eq!(x[0], results[0].0[0]);
                assert_eq!(&x[x.len() - s..], &results[0].0[2..]);
            }
            let mut r = new_verifier_channel(tag, p.narg_string());
            let jobs = get(&mut r, false, s, &inputs, &parents)?;
            assert_eq!(pool(&mut r, 1705, common, jobs)?, results);
            r.check_eof()?;
            for i in 0..6 * (1 + T::EXTRA) {
                let mut bad = p.narg_string().to_vec();
                bad[start + 16 * i] ^= 1;
                let mut r = new_verifier_channel(tag, &bad);
                let jobs = get(&mut r, false, s, &inputs, &parents)?;
                assert_eq!(
                    pool(&mut r, 1705, common, jobs).unwrap_err().to_string(),
                    "shared suffix endpoints"
                );
            }
            if !common {
                let mut r = new_verifier_channel(tag, p.narg_string());
                let jobs = get(&mut r, false, s, &inputs, &parents)?;
                assert_eq!(
                    pool(&mut r, 1705, true, jobs).unwrap_err().to_string(),
                    "unrelated suffix"
                );
            }
        }
        Ok(())
    }
    exercise(|a, _| a, |a| [a, E::zero()], |a, b| a * b)?;
    exercise(Frac, |a| [a.0, a.1], Frac::merge)
}
