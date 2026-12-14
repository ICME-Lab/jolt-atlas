// I0172. The mixed rational identity in F0955 checks presence and the
// weighted read together. Only the original, unshifted residues enter
// the exponential sum. The same commitment is opened in the final batch.
const TABLE_BITS: usize = 16;
const TABLE_PLANES: usize = 10;

struct Late {
    com: Vec<u8>,
    source: Option<Produced>,
    read: SlotPoint,
}

fn bin_words(c: &[E], m: &[u32]) -> Arc<Vec<i16>> {
    let mut out = vec![0i16; TABLE_PLANES * B];
    for (i, (&v, &count)) in c.iter().zip(m).enumerate() {
        for (j, n) in v
            .coeffs
            .into_iter()
            .map(|x| x.to_canonical_u64())
            .chain([u64::from(count)])
            .enumerate()
        {
            for k in 0..if j == 2 { 2 } else { 4 } {
                out[(4 * j + k) * B + i] = (((n >> (16 * k)) & 65535) as i64 - H) as i16;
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
    data: Option<(&[E], &[u32], &[i16])>,
) -> Result<SlotPoint> {
    let r: E = ext_challenge(ch, site(12520, 0))?;
    let mut goal = value + r * numerator;
    let mut pairs = Vec::new();
    if let Some((c, m, _)) = data {
        let eq = sc::equality(x);
        pairs.reserve_exact(2 * B);
        pairs.extend((0..B).map(|i| [c[i], el(exp[i >> 4]) + r * eq[i]]));
        pairs.extend((0..B).map(|i| [el(i64::from(m[i])), r * mu * eq[i]]));
    }
    let mut y = vec![];
    slot_rounds(ch, 12521, &mut goal, &mut y, pairs, TABLE_BITS)?;
    let mut v = vec![E::zero(); TABLE_PLANES];
    if let Some((_, _, words)) = data {
        let eq = sc::equality(&y);
        v.par_iter_mut()
            .zip(words.par_chunks_exact(B))
            .for_each(|(u, col)| *u = slot_dot(col, &eq));
    }
    exchange_extension_group::<F, E, _>(ch, site(12522, 0), &mut v)?;
    let [c, m] = read_bins(&v);
    let e = sc::equality(&y[4..])
        .iter()
        .zip(exp)
        .fold(E::zero(), |s, (&a, &b)| s + a * el(b));
    if goal != e * c + r * sc::product_point(x, &y) * (c + mu * m) {
        return Err("late table terminal".into());
    }
    Ok((y, v))
}

impl Context {
    fn table_side(&self, ch: &mut impl ProofChannel, c: &[E]) -> Result<(Late, E, E, E, Frac)> {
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
                &backend.import_source(shared::chunks(&words, TABLE_BITS).collect())?,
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
                .fold(E::zero(), |s, (i, &v)| s + v * el(self.d.exp[i >> 4]));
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
        let mu: E = ext_challenge(ch, site(12500, 2))?;
        let z: E = ext_challenge(ch, site(12500, 3))?;
        let raw = data.as_ref().map(|_| {
            (0..B)
                .map(|i| Frac(c[i] + mu * el(i64::from(self.m[i])), z - el(i as i64)))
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
            data.as_ref().map(|v| (c, self.m.as_slice(), v.as_slice())),
        )?;
        eprintln!(
            "late commitment {} tree {} terminal {} bytes {}",
            committed,
            tree - committed,
            timer.elapsed().as_nanos() - tree,
            com.len()
        );
        Ok((Late { com, source, read }, mu, z, value, root))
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
        let point = bin_read(&mut ch, &exp, &x, mu, a, b, Some((&c, &m, words)))?;
        Ok::<_, Box<dyn std::error::Error>>((ch.narg_string().to_vec(), point))
    };
    let (red, read) = call(value, num, &w)?;
    assert_eq!(red.len(), (32 + 10) * 16);
    let mut verify = new_verifier_channel(tag, &red);
    assert_eq!(bin_read(&mut verify, &exp, &x, mu, value, num, None)?, read);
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
