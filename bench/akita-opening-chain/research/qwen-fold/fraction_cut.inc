// I0187. Keep seven separate root pairs. The padding pair is (0,1).
// Only the upper levels are ever resident across the seven sources.
const LOCAL_FRACTION: usize = 4;

#[derive(Debug, PartialEq)]
struct FractionCut {
    roots: [Frac; 7],
    point: Vec<E>,
    children: [[Frac; 2]; 7],
}

fn unit() -> Frac {
    Frac(E::zero(), E::one())
}

fn fraction_cells(dst: &mut [Frac], source: &dyn FractionPairs) {
    dst.par_iter_mut().with_min_len(1024).enumerate().for_each(|(j, v)| {
        let at = |k| {
            let [a, b] = source.at(8 * j + k);
            a.merge(b)
        };
        let inner = |k| at(k).merge(at(k + 1));
        *v = inner(0).merge(inner(2)).merge(inner(4).merge(inner(6)));
    });
}

impl Context {
    fn fraction_cut(
        &self,
        ch: &mut impl ProofChannel,
        z: E,
        beta: E,
        tables: &[Weighted],
        depth: usize,
    ) -> Result<FractionCut> {
        let t = self.d.t;
        let start = Instant::now();
        let cells = self.private.as_ref().map(|_| {
            let n = 1 << (depth - LOCAL_FRACTION);
            let mut a = vec![unit(); 8 * n];
            for j in 0..7 {
                let layers = &self.layers[4 * j..][..4];
                let q = reads::KeyQuad::new(t, z, layers, &tables[4 * j..][..4]);
                let mark;
                let source: &dyn FractionPairs = if layers.iter().any(|l| !l.shifts.is_empty()) {
                    mark = Marked {
                        inner: &q,
                        layers,
                        size: 8 * t * t,
                        beta,
                    };
                    &mark
                } else {
                    &q
                };
                fraction_cells(&mut a[j * n..][..n], source);
            }
            a
        });
        let prepared = start.elapsed().as_nanos();
        let cut = fraction_upper(ch, depth - LOCAL_FRACTION, cells)?;
        eprintln!(
            "fraction cut {} cells {} upper {} units 7",
            LOCAL_FRACTION,
            prepared,
            start.elapsed().as_nanos() - prepared
        );
        Ok(cut)
    }
}

fn raw_read(weights: &[E], at: impl Fn(usize) -> Frac) -> Frac {
    weights
        .iter()
        .enumerate()
        .fold(Frac(E::zero(), E::zero()), |s, (i, &w)| {
            let f = at(i);
            Frac(s.0 + w * f.0, s.1 + w * f.1)
        })
}

fn fraction_upper(ch: &mut impl ProofChannel, low: usize, cells: Option<Vec<Frac>>) -> Result<FractionCut> {
    let prover = cells.is_some();
    let mut levels = vec![];
    let mut data = [E::zero(); 14];
    if let Some(mut a) = cells {
        if low < 2 || a.len() != 8 << low {
            return Err("fraction cut geometry".into());
        }
        while a.len() > 8 {
            let p = a
                .par_chunks_exact(2)
                .with_min_len(1024)
                .map(|v| v[0].merge(v[1]))
                .collect();
            levels.push(a);
            a = p;
        }
        for (dst, v) in data.chunks_exact_mut(2).zip(&a) {
            dst.copy_from_slice(&[v.0, v.1]);
        }
        if low >= 16 {
            columns::footprint("fraction_cut", low + 3);
        }
    }
    exchange_extension_group::<F, E, _>(ch, site(13800, 0), &mut data)?;
    let roots: [Frac; 7] = std::array::from_fn(|i| Frac(data[2 * i], data[2 * i + 1]));
    if roots.iter().any(|f| f.1 == E::zero()) {
        return Err("zero denominator".into());
    }
    let start = ext_challenges::<E, _>(ch, site(13800, 1), 3)?;
    let w = sc::equality(&start[1..]);
    let prev = std::array::from_fn(|b| raw_read(&w, |i| roots.get(2 * i + b).copied().unwrap_or_else(unit)));
    let claim = prev[0].line(prev[1], start[0]);
    let mut taps = [E::zero(); 28];
    let (x, _, last) = fraction_rounds(
        ch,
        13800,
        low + 3,
        None,
        true,
        prover,
        levels,
        start,
        claim,
        prev,
        |k, v| {
            if k + 1 == low {
                debug_assert_eq!(v.len(), 16);
                for (dst, f) in taps.chunks_exact_mut(2).zip(v) {
                    dst.copy_from_slice(&[f.0, f.1]);
                }
            }
        },
    )?;
    exchange_extension_group::<F, E, _>(ch, site(13830, 0), &mut taps)?;
    let children: [[Frac; 2]; 7] = std::array::from_fn(|i| {
        std::array::from_fn(|b| {
            let j = 4 * i + 2 * b;
            Frac(taps[j], taps[j + 1])
        })
    });
    let weights = sc::equality(&x[low..]);
    let expected = std::array::from_fn(|b| raw_read(&weights, |i| children.get(i).map_or_else(unit, |r| r[b])));
    if expected != last {
        return Err("fraction cut endpoints".into());
    }
    let mut point = x[..low].to_vec();
    point[0] = ext_challenge(ch, site(13830, 1))?;
    Ok(FractionCut { roots, point, children })
}

fn fraction_lower(
    ch: &mut impl ProofChannel,
    cut: &FractionCut,
    j: usize,
    first: u32,
    source: Option<&dyn FractionPairs>,
) -> Result<(Vec<E>, Frac, Frac, [Frac; 2])> {
    let d = cut.point.len();
    let n = d + LOCAL_FRACTION;
    let levels = fraction_rows(n, source);
    let pair = cut.children[j];
    let claim = pair[0].line(pair[1], cut.point[0]);
    let (x, value, children) = fraction_rounds(
        ch,
        first,
        n,
        source,
        true,
        source.is_some(),
        levels,
        cut.point.clone(),
        claim,
        pair,
        |_, _| {},
    )?;
    Ok((x, value, cut.roots[j], children))
}

#[cfg(test)]
#[test]
fn raw_fraction_cut() -> Result<()> {
    let tag = b"fraction boundaries";
    for n in [7usize, 10, 13] {
        let low = n - LOCAL_FRACTION;
        let top = low + 3;
        let group = |j: usize| {
            move |i: usize| {
                std::array::from_fn(|b: usize| {
                    let k = (j * (1 << n) + 2 * i + b) as i64;
                    Frac(E::new(scalar(3 * k - 1), scalar(5 * k + 2)), el(7 * k + 3))
                })
            }
        };
        let mut cells = vec![unit(); 8 << low];
        for j in 0..7 {
            fraction_cells(&mut cells[j << low..][..1 << low], &group(j));
        }
        let mut c = new_prover_channel(tag);
        let upper = fraction_upper(&mut c, low, Some(cells))?;
        let at = 14 + top * top + 2 * top - 15;
        assert_eq!(c.narg_string().len(), 16 * (at + 28));
        let mut output = vec![];
        for j in 0..7 {
            let source = group(j);
            let p = fraction_lower(&mut c, &upper, j, 6100 + 256 * j as u32, Some(&source))?;
            let row = (0..1usize << (n - 1)).flat_map(source).collect::<Vec<_>>();
            assert_eq!(p.2, row.iter().copied().fold(unit(), Frac::merge));
            assert_eq!(p.1, raw_read(&sc::equality(&p.0), |k| row[k]));
            output.push(p);
        }
        let per = n * n + 2 * n - low * low - 2 * low;
        assert_eq!(c.narg_string().len(), 16 * (at + 28 + 7 * per));
        let mut v = new_verifier_channel(tag, c.narg_string());
        let new = fraction_upper(&mut v, low, None)?;
        assert_eq!(new, upper);
        for (j, proof) in output.iter().enumerate() {
            assert_eq!(*proof, fraction_lower(&mut v, &new, j, 6100 + 256 * j as u32, None)?);
        }
        v.check_eof()?;
        for i in [0, 1, 8, 27] {
            let mut bad = c.narg_string().to_vec();
            bad[(at + i) * 16] ^= 1;
            let mut v = new_verifier_channel(tag, &bad);
            assert_eq!(
                fraction_upper(&mut v, low, None).unwrap_err().to_string(),
                "fraction cut endpoints"
            );
        }
    }
    Ok(())
}

fn fraction_rows(n: usize, source: Option<&dyn FractionPairs>) -> Vec<Vec<Frac>> {
    let mut levels = vec![];
    if let Some(s) = source {
        levels.push(
            (0..1usize << (n - 1))
                .into_par_iter()
                .with_min_len(1024)
                .map(|i| {
                    let [a, b] = s.at(i);
                    a.merge(b)
                })
                .collect::<Vec<_>>(),
        );
        while levels.len() < LOCAL_FRACTION - 1 {
            let w = levels
                .last()
                .unwrap()
                .par_chunks_exact(2)
                .with_min_len(1024)
                .map(|v| v[0].merge(v[1]))
                .collect();
            levels.push(w);
        }
    }
    levels
}
