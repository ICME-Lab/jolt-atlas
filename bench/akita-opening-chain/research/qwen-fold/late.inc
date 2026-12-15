// I0172. The mixed rational identity in F0955 checks presence and the
// weighted read together. Only the original, unshifted residues enter
// the exponential sum. The same commitment is opened in the final batch.
const TABLE_BITS: usize = 16;
const TABLE_PLANES: usize = 10;
const WEIGHT_PLANES: usize = 8;
const CHUNK_BITS: usize = 3;
const CHUNKS_QA: usize = 1 << CHUNK_BITS;

// F1049. For each head there are i+1 entries at a low row and
// i entries at a high row, whose winning position was removed.
fn padded_keys(t: usize, rows: usize) -> usize {
    let live = rows * (rows + 1) / 2 - rows.saturating_sub(t / 2);
    BODY * 16 * (t * t / 2 - live)
}

// The table is fixed before the common shift and pole. Only its
// reduction can wait for the seven genuine input roots (I0181).
struct BoundBins {
    com: Vec<u8>,
    source: Option<Produced>,
    words: Option<Arc<Vec<i16>>>,
    value: E,
    mu: E,
    z: E,
    committed: u128,
}

struct Late {
    com: Vec<u8>,
    source: Option<Produced>,
    read: SlotPoint,
}

fn bin_words(c: &[E], m: &[u32]) -> Arc<Vec<i16>> {
    let planes = if m.is_empty() { WEIGHT_PLANES } else { TABLE_PLANES };
    let mut out = vec![0i16; planes * c.len()];
    for (i, &v) in c.iter().enumerate() {
        for (j, n) in v
            .coeffs
            .into_iter()
            .map(|x| x.to_canonical_u64())
            .chain(m.get(i).copied().map(u64::from))
            .enumerate()
        {
            for k in 0..if j == 2 { 2 } else { 4 } {
                out[(4 * j + k) * c.len() + i] = (((n >> (16 * k)) & 65535) as i64 - H) as i16;
            }
        }
    }
    Arc::new(out)
}
fn read_bins(v: &[E]) -> [E; 2] {
    let decode = |d: &[E]| d.iter().rev().fold(E::zero(), |s, &x| s * el(B as i64) + x + el(H));
    [
        decode(&v[..4]) + E::new(F::zero(), F::one()) * decode(&v[4..8]),
        decode(&v[8..]),
    ]
}

// F0960–F0963. One sumcheck for the exponential read and the numerator
// of the fraction leaf. The two blocks fold over the same sixteen bits.
fn bin_read(
    ch: &mut impl ProofChannel,
    exp: &[i64],
    x: &[E],
    mu: E,
    value: E,
    numerator: E,
    planes: usize,
    gamma: &[E],
    data: Option<(&[E], &[u32], &[i16])>,
) -> Result<SlotPoint> {
    let r: E = ext_challenge(ch, site(12520, 0))?;
    let mut goal = value + r * numerator;
    let mut pairs = Vec::new();
    if let Some((c, m, _)) = data {
        let eq = sc::equality(x);
        if gamma.is_empty() {
            pairs.reserve_exact(B + m.len());
            pairs.extend((0..B).map(|i| [c[i], el(exp[i >> 4]) + r * eq[i]]));
            pairs.extend(m.iter().zip(eq).map(|(&v, a)| [el(i64::from(v)), r * mu * a]));
        } else {
            // F1060. Keep distinct unweighted and projected reads.
            pairs = (0..2 * B)
                .map(|i| [E::zero(), if i < B { el(exp[i >> 4]) } else { r * eq[i - B] }])
                .collect();
            for (row, &g) in c.chunks_exact(B).zip(gamma) {
                for (i, &v) in row.iter().enumerate() {
                    pairs[i][0] += v;
                    pairs[B + i][0] += g * v;
                }
            }
        }
    }
    let mut y = vec![];
    slot_rounds(ch, 12521, &mut goal, &mut y, pairs, TABLE_BITS)?;
    let e = sc::equality(&y[4..])
        .iter()
        .zip(exp)
        .fold(E::zero(), |s, (&a, &b)| s + a * el(b));
    let factor = r * sc::product_point(x, &y);
    let mut coeff = e + factor;
    if !gamma.is_empty() {
        let mut high = Vec::new();
        if let Some((c, _, _)) = data {
            let eq = sc::equality(&y);
            high = c
                .chunks_exact(B)
                .zip(gamma)
                .map(|(v, &g)| [dot(v, &eq), e + factor * g])
                .collect();
        }
        slot_rounds(ch, 12524, &mut goal, &mut y, high, CHUNK_BITS)?;
        coeff = e + factor * dot(gamma, &sc::equality(&y[TABLE_BITS..]));
    }
    let mut v = vec![E::zero(); planes];
    if let Some((_, _, words)) = data {
        let eq = sc::equality(&y);
        v.par_iter_mut()
            .zip(words.par_chunks_exact(eq.len()))
            .for_each(|(u, col)| *u = slot_dot(col, &eq));
    }
    exchange_extension_group::<F, E, _>(ch, site(12522, 0), &mut v)?;
    let [c, m] = read_bins(&v);
    if goal != coeff * c + factor * mu * m {
        return Err("late table terminal".into());
    }
    Ok((y, v))
}

impl Context {
    fn bind_bins(&self, ch: &mut impl ShiftChannel, c: &[E]) -> Result<BoundBins> {
        let timer = Instant::now();
        let p = self
            .judge
            .schedules()
            .rows()
            .next()
            .ok_or("table schedule")?
            .profiles()
            .precommitteds
            .last()
            .ok_or("table profile")?;
        let paired = self.m.is_empty();
        let planes = if paired { WEIGHT_PLANES } else { TABLE_PLANES };
        if p.group.num_polynomials() != planes {
            return Err("late table planes".into());
        }
        let len = p.outer_compression_plan()?.terminal_coefficients();
        if !len.is_multiple_of(2) {
            return Err("odd commitment width".into());
        }
        let mut packed = vec![E::zero(); len / 2];
        let mut value = E::zero();
        let mut data = None;
        let source = if let Some(q) = &self.private {
            let words = bin_words(c, &self.m);
            let backend = &q.backend;
            let group = backend.commit(
                self.judge.schedules(),
                &backend.import_source(
                    shared::chunks(&words, TABLE_BITS + CHUNK_BITS * usize::from(self.chunked)).collect(),
                )?,
                GroupContext::explicit(p),
            )?;
            let coeffs = group.committed_group.rows().coeffs();
            if coeffs.len() != len {
                return Err("late commitment width".into());
            }
            for (v, a) in packed.iter_mut().zip(coeffs.chunks_exact(2)) {
                *v = E::new(a[0], a[1]);
            }
            value = c
                .iter()
                .enumerate()
                .fold(E::zero(), |s, (i, &v)| s + v * el(self.d.exp[(i % B) >> 4]));
            data = Some(words);
            Some(group)
        } else {
            None
        };
        exchange_extension_group::<F, E, _>(ch, site(12500, 0), &mut packed)?;
        let com: Vec<_> = packed
            .iter()
            .flat_map(|x| x.coeffs)
            .flat_map(|v| v.to_canonical_u64().to_le_bytes())
            .collect();
        exchange_extension_group::<F, E, _>(ch, site(12500, 1), std::slice::from_mut(&mut value))?;
        let committed = timer.elapsed().as_nanos();
        if let Some(w) = ShiftWork::read()? {
            w.charge(ch, "lookup", BODY * 8 * self.d.t * self.d.t + B)?;
        }
        let mu: E = ext_challenge(ch, site(12500, 2))?;
        let z: E = ext_challenge(ch, site(12500, 3))?;
        Ok(BoundBins {
            com,
            source,
            words: data,
            value,
            mu,
            z,
            committed,
        })
    }

    fn table_side(&self, ch: &mut impl ProofChannel, c: &[E], bound: BoundBins, gamma: &[E]) -> Result<(Late, Frac)> {
        let BoundBins {
            com,
            source,
            words: data,
            value,
            mu,
            z,
            committed,
        } = bound;
        let timer = Instant::now();
        let paired = self.m.is_empty();
        let planes = if paired { WEIGHT_PLANES } else { TABLE_PLANES };
        let raw = data.as_ref().map(|_| {
            (0..B)
                .map(|i| {
                    let x = if !gamma.is_empty() {
                        gamma
                            .iter()
                            .enumerate()
                            .fold(E::zero(), |s, (j, &g)| s + g * c[j * B + i])
                    } else if paired {
                        c[i]
                    } else {
                        c[i] + mu * el(i64::from(self.m[i]))
                    };
                    Frac(x, z - el(i as i64))
                })
                .collect()
        });
        let (x, leaf, root, _) = fraction_tree(ch, raw, None, 12501, TABLE_BITS, false, true)?;
        let index = x.iter().enumerate().fold(E::zero(), |s, (i, &a)| s + el(1i64 << i) * a);
        if leaf.1 != z - index {
            return Err("late table denominator".into());
        }
        let tree = timer.elapsed().as_nanos();
        let read = bin_read(
            ch,
            &self.d.exp,
            &x,
            mu,
            value,
            leaf.0,
            planes,
            gamma,
            data.as_ref().map(|v| (c, self.m.as_slice(), v.as_slice())),
        )?;
        eprintln!(
            "late commitment {} tree {} terminal {} bytes {}",
            committed,
            tree,
            timer.elapsed().as_nanos() - tree,
            com.len()
        );
        // F1050. The table uses the unshifted numerator. Only
        // the public P/z is added after checking its terminal read.
        let root = if paired {
            let p = padded_keys(self.d.t, self.d.rows);
            let total = if gamma.is_empty() {
                el(p as i64)
            } else {
                // One real four-layer tree per occupied address.
                let n = BODY / 4;
                gamma[..n].iter().copied().fold(E::zero(), |s, x| s + x) * el((p / n) as i64)
            };
            root.merge(Frac(mu * total, z))
        } else {
            root
        };
        Ok((Late { com, source, read }, root))
    }
}

#[cfg(test)]
#[test]
fn stored_bins() -> Result<()> {
    let mut c = vec![E::zero(); B];
    c[..5].copy_from_slice(&[
        E::zero(),
        E::one(),
        -E::one(),
        E::new(F::zero(), -F::one()),
        E::new(F::from_u64(65536), F::from_u64(65535)),
    ]);
    let mut m = vec![0u32; B];
    m[..5].copy_from_slice(&[0, 1, 65535, 65536, 234881024]);
    let w = bin_words(&c, &m);
    for i in 0..5 {
        let v = (0..TABLE_PLANES)
            .map(|j| el(i64::from(w[j * B + i])))
            .collect::<Vec<_>>();
        assert_eq!(read_bins(&v), [c[i], el(i64::from(m[i]))]);
    }
    let x = (1..=TABLE_BITS).map(|i| el(i as i64 + 1)).collect::<Vec<_>>();
    let exp = (0..4096).map(|i| 127 - i % 128).collect::<Vec<i64>>();
    let mu = el(-113);
    let value = el(127) * c[..5].iter().copied().fold(E::zero(), |s, v| s + v);
    let eq = sc::equality(&x);
    let num = (0..5).fold(E::zero(), |s, i| s + eq[i] * (c[i] + mu * el(i64::from(m[i]))));
    let tag = b"test/late-read";
    let call = |a, b, words: &[i16]| {
        let mut ch = new_prover_channel(tag);
        let point = bin_read(&mut ch, &exp, &x, mu, a, b, TABLE_PLANES, &[], Some((&c, &m, words)))?;
        Ok::<_, Box<dyn std::error::Error>>((ch.narg_string().to_vec(), point))
    };
    let (red, read) = call(value, num, &w)?;
    assert_eq!(red.len(), (32 + 10) * 16);
    let mut verify = new_verifier_channel(tag, &red);
    assert_eq!(
        bin_read(&mut verify, &exp, &x, mu, value, num, TABLE_PLANES, &[], None)?,
        read
    );
    verify.check_eof()?;
    assert!(call(value + E::one(), num, &w).is_err());
    assert!(call(value, num + E::one(), &w).is_err());
    for j in 0..TABLE_PLANES {
        let mut wrong = (*w).clone();
        wrong[j * B + 7] += 1;
        assert!(call(value, num, &wrong).is_err());
    }
    Ok(())
}

#[test]
fn paired_bins() -> Result<()> {
    let mut c = vec![E::zero(); B];
    c[0] = el(-1);
    c[31] = E::new(-F::one(), F::from_u64(1 << 48));
    c[B - 1] = E::one();
    let w = bin_words(&c, &[]);
    assert_eq!(w.len(), B * WEIGHT_PLANES);
    let x = (1..=TABLE_BITS).map(|i| el(3 * i as i64)).collect::<Vec<_>>();
    let eq = sc::equality(&x);
    let exp = (0..4096).map(|i| 127 - i % 128).collect::<Vec<i64>>();
    let value = el(127) * c[0] + el(126) * c[31];
    let num = eq[0] * c[0] + eq[31] * c[31] + eq[B - 1] * c[B - 1];
    let run = |value, num, words: &[i16]| {
        let mut ch = new_prover_channel(b"paired/bins");
        let pt = bin_read(
            &mut ch,
            &exp,
            &x,
            el(17),
            value,
            num,
            WEIGHT_PLANES,
            &[],
            Some((&c, &[], words)),
        )?;
        Ok::<_, Box<dyn std::error::Error>>((ch.narg_string().to_vec(), pt))
    };
    let (bytes, pt) = run(value, num, &w)?;
    assert_eq!(bytes.len(), (32 + WEIGHT_PLANES) * 16);
    let mut verify = new_verifier_channel(b"paired/bins", &bytes);
    // The public padding correction is external to this read.
    assert_eq!(
        bin_read(&mut verify, &exp, &x, el(53), value, num, WEIGHT_PLANES, &[], None)?,
        pt
    );
    verify.check_eof()?;
    assert!(run(value + E::one(), num, &w).is_err());
    assert!(run(value, num + E::one(), &w).is_err());
    for j in 0..WEIGHT_PLANES {
        let mut bad = (*w).clone();
        bad[j * B + 39] += 1;
        assert!(run(value, num, &bad).is_err());
    }
    Ok(())
}

#[test]
fn padding_count() {
    for t in [4, 8, 64, 256, 1024] {
        let p = (0..t).map(|i| i / 3).collect::<Vec<_>>();
        let mut rows = vec![0; t];
        for k in 0..t * t / 2 {
            let (i, j) = source(t, k / t, k % t, &p);
            assert!(j <= i && (i < t / 2 || j != p[i]));
            rows[i] += 1;
        }
        for n in 0..=t {
            assert_eq!(padded_keys(t, n), BODY * 16 * rows[n..].iter().sum::<usize>());
        }
    }
}

#[test]
fn padding_fraction() {
    let (z, mu) = (el(-100), el(71));
    let check = |a: Frac, b: Frac| a.1 != E::zero() && b.1 != E::zero() && a.0 * b.1 == a.1 * b.0;
    let numerator = el(9);
    let root = Frac(numerator, z - el(7));
    let test = root.merge(Frac(el(2) * mu, z));
    let correct = root.merge(Frac(mu, z)).merge(Frac(mu, z));
    assert!(check(test, correct));
    assert!(check(root, root.merge(Frac(E::zero(), z))));
    assert!(!check(test, root.merge(Frac(mu, z)).merge(Frac(mu, z - el(7)))));
    assert!(!check(test, root.merge(Frac(mu, z)).merge(Frac(mu, z - el(B as i64)))));
    // A repeated out-of-support key is visible unless its total weight vanishes.
    let denom = z - el(B as i64);
    let repeat = |a, b| correct.merge(Frac(a, denom)).merge(Frac(b, denom));
    assert!(!check(test, repeat(el(11), el(29))));
    assert!(check(test, repeat(el(11), el(-11))));
    assert!(!check(test, correct.merge(Frac(E::zero(), E::zero()))));
}

#[test]
fn common_pole() -> Result<()> {
    let mut c = vec![E::zero(); B * CHUNKS_QA];
    let exp = (0..4096).map(|i| (127 - i % 128) as i64).collect::<Vec<_>>();
    let g = sc::equality(&[el(2), el(-3), el(11)]);
    let x = (1..=TABLE_BITS).map(|i| el(i as i64 + 1)).collect::<Vec<_>>();
    let eq = sc::equality(&x);
    let mut value = E::zero();
    let mut num = E::zero();
    for j in 0..CHUNKS_QA - 1 {
        let i = 17 * j;
        let v = E::new(F::from_u64(3 + j as u64), -F::one());
        c[j * B + i] = v;
        num += v * g[j] * eq[i];
        value += v * el(exp[i >> 4]);
    }
    let w = bin_words(&c, &[]);
    let tag = b"test/late-chunks";
    let run = |a, b, gamma: &[E], words: &[i16]| {
        let mut ch = new_prover_channel(tag);
        let pt = bin_read(
            &mut ch,
            &exp,
            &x,
            el(-19),
            a,
            b,
            WEIGHT_PLANES,
            gamma,
            Some((&c, &[], words)),
        )?;
        Ok::<_, Box<dyn std::error::Error>>((ch.narg_string().to_vec(), pt))
    };
    let (bytes, pt) = run(value, num, &g, &w)?;
    assert_eq!(pt.0.len(), TABLE_BITS + CHUNK_BITS);
    assert_eq!(bytes.len(), (32 + 2 * CHUNK_BITS + WEIGHT_PLANES) * 16);
    let mut verify = new_verifier_channel(tag, &bytes);
    assert_eq!(
        bin_read(&mut verify, &exp, &x, el(-19), value, num, WEIGHT_PLANES, &g, None)?,
        pt
    );
    verify.check_eof()?;
    // Changing the high address alone cannot preserve the projected numerator.
    let mut wrong = g.clone();
    wrong.swap(0, CHUNKS_QA - 1);
    assert!(run(value, num, &wrong, &w).is_err());
    assert!(run(value + E::one(), num, &g, &w).is_err());
    assert!(run(value, num + E::one(), &g, &w).is_err());
    let mut altered = (*w).clone();
    altered[(CHUNKS_QA - 1) * B] += 1;
    assert!(run(value, num, &g, &altered).is_err());
    Ok(())
}
