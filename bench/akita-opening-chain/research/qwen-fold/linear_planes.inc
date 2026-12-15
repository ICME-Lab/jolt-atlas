// I0182. The first 24 planes also enter squares and pending scale reads.
// The other planes contribute only through the scalar on the last wire.
const RAW_PLANES: usize = 24;

fn header(v: &[E], a: &[E], width: usize) -> Vec<E> {
    let mut out = Vec::with_capacity(RAW_PLANES * v.len() / width + 1);
    let mut l = E::zero();
    for (v, a) in v.chunks_exact(width).zip(a.chunks_exact(width)) {
        out.extend_from_slice(&v[..RAW_PLANES]);
        l += dot(&v[RAW_PLANES..], &a[RAW_PLANES..]);
    }
    out.push(l);
    out
}

fn linear_planes(
    ch: &mut impl ProofChannel,
    width: usize,
    low: &[E],
    weights: &[E],
    mut goal: E,
    prove: bool,
) -> Result<(Vec<E>, Vec<E>)> {
    let mut pairs = Vec::new();
    let count = (width - RAW_PLANES) * (low.len() / width);
    if prove {
        pairs.reserve_exact(count);
        for (v, a) in low.chunks_exact(width).zip(weights.chunks_exact(width)) {
            pairs.extend((RAW_PLANES..width).map(|i| [v[i], a[i]]));
        }
    }
    // F1080–F1082. Two quadratic rounds, in original low-bit order.
    let mut point = Vec::with_capacity(2);
    let reduced = slot_rounds(ch, 9002, &mut goal, &mut point, pairs, 2)?;
    let mut projected = if prove {
        reduced.into_iter().map(|p| p[0]).collect()
    } else {
        vec![E::zero(); count / 4]
    };
    exchange_extension_group::<F, E, _>(ch, site(9003, 0), &mut projected)?;
    let eq = sc::equality(&point);
    let mut all = Vec::with_capacity(low.len() / 4);
    let mut it = projected.into_iter();
    for (v, a) in low.chunks_exact(width).zip(weights.chunks_exact(width)) {
        all.extend(v[..RAW_PLANES].chunks_exact(4).map(|u| dot(&eq, u)));
        for coeff in a[RAW_PLANES..].chunks_exact(4) {
            let z = it.next().ok_or("short linear terminal")?;
            goal -= z * dot(&eq, coeff);
            all.push(z);
        }
    }
    if goal != E::zero() || it.next().is_some() {
        return Err("linear plane sumcheck".into());
    }
    if prove && !all.iter().zip(low.chunks_exact(4)).all(|(&y, v)| y == dot(&eq, v)) {
        return Err("linear plane order".into());
    }
    Ok((point, all))
}

#[test]
fn linear_packing() -> Result<()> {
    for width in [124, 136, 184] {
        let v: Vec<_> = (0..BODY * width)
            .map(|i| E::new(F::from_u64((i * i + 37) as u64), -F::from_u64((i + 19) as u64)))
            .collect();
        let a: Vec<_> = (0..v.len()).map(|i| el(i as i64 - 179)).collect();
        let high: Vec<_> = (0..v.len()).map(|i| el((i as i64 % 19 - 8) << 16)).collect();
        let h = header(&v, &a, width);
        let l = *h.last().unwrap();
        let mut sparse = vec![E::zero(); v.len()];
        for (v, s) in sparse.chunks_exact_mut(width).zip(h.chunks_exact(RAW_PLANES)) {
            v[..RAW_PLANES].copy_from_slice(s);
        }
        let full = |t: &[E]| {
            a.iter()
                .zip(t)
                .zip(&high)
                .fold(E::zero(), |acc, ((&c, &x), &b)| acc + c * (x + b))
        };
        assert_eq!(full(&v), full(&sparse) + l);
        let tag = b"test/linear-planes";
        let mut prover = new_prover_channel(tag);
        let pt = linear_planes(&mut prover, width, &v, &a, l, true)?;
        let bytes = prover.narg_string();
        assert_eq!(
            (h.len() + bytes.len() / 16) * 16,
            v.len() * 16
                - match width {
                    124 => 33520,
                    136 => 37552,
                    _ => 53680,
                }
        );
        let mut verifier = new_verifier_channel(tag, bytes);
        assert_eq!(linear_planes(&mut verifier, width, &sparse, &a, l, false)?, pt);
        verifier.check_eof()?;
        let mut bad = new_verifier_channel(tag, bytes);
        assert!(linear_planes(&mut bad, width, &sparse, &a, l + E::one(), false).is_err());
        let mut shifted = a.clone();
        shifted[RAW_PLANES] += E::one();
        let mut bad = new_verifier_channel(tag, bytes);
        assert!(linear_planes(&mut bad, width, &sparse, &shifted, l, false).is_err());
        // A forged raw value must change an opening claim even if L is unchanged.
        sparse[0] += E::one();
        let mut bad = new_verifier_channel(tag, bytes);
        assert_ne!(linear_planes(&mut bad, width, &sparse, &a, l, false)?, pt);
    }
    Ok(())
}
