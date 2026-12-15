// I0220. Public reciprocals use one inversion per 256 keys for both
// copies. No key, including a zero-mass key, may be a pole.
const BIN_TILE: usize = 256;
fn public_columns(z: [E; 2], mut take: impl FnMut(usize, E, E)) -> Result<()> {
    let mut before = [E::zero(); BIN_TILE];
    for start in (0..B).step_by(BIN_TILE) {
        let mut product = E::one();
        for (j, prefix) in before.iter_mut().enumerate() {
            *prefix = product;
            let a = el((start + j) as i64);
            product *= (z[0] - a) * (z[1] - a);
        }
        let mut back = product.inverse().ok_or("direct table pole")?;
        for (j, prefix) in before.iter().enumerate().rev() {
            let i = start + j;
            let a = el(i as i64);
            let (u, v) = (z[0] - a, z[1] - a);
            let pair = *prefix * back;
            take(i, pair * v, pair * u);
            back *= u * v;
        }
    }
    Ok(())
}

// The extension of a reciprocal is evaluated on the Boolean addresses.
// At the terminal the verifier needs two small equality tables.
fn public_terminal(y: &[E], z: [E; 2]) -> Result<[E; 2]> {
    let (a, b) = y.split_at(BIN_TILE.ilog2() as usize);
    let (low, high) = (sc::equality(a), sc::equality(b));
    let mut total = [E::zero(); 2];
    let mut row = [E::zero(); 2];
    public_columns(z, |i, u, v| {
        let j = i % BIN_TILE;
        row[0] += low[j] * u;
        row[1] += low[j] * v;
        if j == 0 {
            let w = high[i / BIN_TILE];
            total[0] += w * row[0];
            total[1] += w * row[1];
            row = [E::zero(); 2];
        }
    })?;
    Ok(total)
}

fn direct_read(
    ch: &mut impl ProofChannel, exp: &[i64], mu: [E; 2], z: [E; 2],
    value: E, ratios: [E; 2], data: Option<(&[E], &[u32], &[i16])>,
) -> Result<SlotPoint> {
    let r = ext_challenges::<E, _>(ch, site(12520, 0), 2)?;
    let mut goal = value + dot(&r, &ratios);
    let mut pairs = vec![];
    if let Some((c, m, _)) = data {
        pairs.resize(2 * B, [E::zero(); 2]);
        public_columns(z, |i, u, v| {
            let (a, b) = (r[0] * u, r[1] * v);
            pairs[i] = [c[i], el(exp[i >> 4]) + a + b];
            pairs[B + i] = [el(i64::from(m[i])), mu[0] * a + mu[1] * b];
        })?;
    }
    let mut y = vec![];
    slot_rounds(ch, 12521, &mut goal, &mut y, pairs, TABLE_BITS)?;
    let e = sc::equality(&y[4..]).iter().zip(exp)
        .fold(E::zero(), |s, (&a, &b)| s + a * el(b));
    let mut v = vec![E::zero(); 10];
    if let Some((_, _, words)) = data {
        let eq = sc::equality(&y);
        v.par_iter_mut().zip(words.par_chunks_exact(B))
            .for_each(|(a, col)| *a = slot_dot(col, &eq));
    }
    exchange_extension_group::<F, E, _>(ch, site(12522, 0), &mut v)?;
    let [a, m] = read_bins(&v);
    let start = Instant::now();
    let w = public_terminal(&y, z)?;
    let check = (0..2).fold(e * a, |s, j| s + r[j] * w[j] * (a + mu[j] * m));
    if goal != check { return Err("qa weighted lookup direct terminal".into()); }
    eprintln!("public reciprocal ns {}", start.elapsed().as_nanos());
    Ok((y, v))
}

impl Context {
    fn direct_table(&self, ch: &mut impl ProofChannel, c: &[E], bound: BoundBins,
                    poles: [E; 2], roots: &[[Frac; 7]; 2]) -> Result<Late> {
        let BoundBins { com, source, words, value, mu, committed, .. } = bound;
        let start = Instant::now();
        let mut ratios = [E::zero(); 2];
        for (row, q) in roots.iter().zip(&mut ratios) {
            let a = row.iter().copied().fold(unit(), Frac::merge);
            *q = a.0 * a.1.inverse().ok_or("direct input denominator")?;
        }
        let read = direct_read(ch, &self.d.exp, [mu[0], mu[1]], poles, value, ratios,
            words.as_ref().map(|w| (c, self.m.as_slice(), w.as_slice())))?;
        eprintln!("late commitment {} tree 0 terminal {} bytes {}",
            committed, start.elapsed().as_nanos(), com.len());
        Ok(Late { com, source, read })
    }
}

#[test]
fn direct_columns() -> Result<()> {
    let z = [E::new(scalar(3), scalar(7)), E::new(scalar(5), scalar(-17))];
    let y = (0..TABLE_BITS).map(|i| el(4 + 9 * i as i64)).collect::<Vec<_>>();
    let eq = sc::equality(&y);
    let mut expected = [E::zero(); 2];
    let mut touched = vec![false; B];
    public_columns(z, |i, u, v| {
        assert!(!touched[i]);
        touched[i] = true;
        for (j, val) in [u, v].into_iter().enumerate() {
            assert_eq!(val * (z[j] - el(i as i64)), E::one());
            expected[j] += eq[i] * val;
        }
    })?;
    assert!(touched.into_iter().all(|v| v));
    assert_eq!(public_terminal(&y, z)?, expected);
    for j in 0..2 {
        for key in [0, 255, 256, 65535] {
            let mut bad = z;
            bad[j] = el(key);
            assert!(public_terminal(&y, bad).is_err());
        }
    }
    Ok(())
}

#[test]
fn direct_bins() -> Result<()> {
    let mut c = vec![E::zero(); B];
    let mut m = vec![0u32; B];
    let exp = (0..4096).map(|i| 1 - i as i64).collect::<Vec<_>>();
    let mu = [el(-11), el(29)];
    let z = [E::new(scalar(123), scalar(1)), E::new(scalar(983), scalar(53))];
    let mut value = E::zero();
    let mut roots = [E::zero(); 2];
    for i in [0, 3, 15, 16, 127, 256, 4097, 65534, 65535] {
        c[i] = E::new(scalar(i as i64 - 44), scalar(57));
        m[i] = 1 + i as u32 * 2719;
        value += el(exp[i >> 4]) * c[i];
        for j in 0..2 {
            roots[j] += (c[i] + mu[j] * el(i64::from(m[i])))
                * (z[j] - el(i as i64)).inverse().unwrap();
        }
    }
    let w = bin_words(&c, &m);
    let tag = b"I0220/direct/bins";
    let prove = |a, b, words: &[i16]| {
        let mut p = new_prover_channel(tag);
        let read = direct_read(&mut p, &exp, mu, z, a, b, Some((&c, &m, words)))?;
        Ok::<_, Box<dyn std::error::Error>>((p.narg_string().to_vec(), read))
    };
    let (wire, read) = prove(value, roots, &w)?;
    assert_eq!(wire.len(), (32 + 10) * 16);
    let mut v = new_verifier_channel(tag, &wire);
    assert_eq!(direct_read(&mut v, &exp, mu, z, value, roots, None)?, read);
    v.check_eof()?;
    assert!(prove(value + E::one(), roots, &w).is_err());
    for j in 0..2 {
        let mut bad = roots;
        bad[j] += E::one();
        assert!(prove(value, bad, &w).is_err());
    }
    for j in [0, 4, 8, 9] {
        let mut bad = (*w).clone();
        bad[j * B + 42] ^= 1;
        assert!(prove(value, roots, &bad).is_err());
    }
    Ok(())
}
