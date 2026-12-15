// I0193. Retain the original channel and time rounds across all calls.
// Each weight is constant on a whole head until these axes are bound.
fn score_axes(
    ch: &mut impl ProofChannel,
    stage: u32,
    low: usize,
    pairs: &mut [Vec<[E; 2]>],
    weights: &[E],
    given: Option<E>,
) -> Result<(Vec<E>, E, E)> {
    let mut gap = given.unwrap_or_else(E::zero);
    let mut claim = gap;
    let mut z = [E::zero()];
    let mut pt = vec![];
    for k in 0..low {
        let direct = given.is_none() && k == 0;
        let sums = pairs
            .par_iter()
            .enumerate()
            .map(|(h, v)| {
                let mut m = [E::zero(); 3];
                for pair in v.chunks_exact(2) {
                    if direct {
                        m[2] += pair[1][0] * pair[1][1];
                    }
                    let [a, b] = pair[0];
                    let [c, d] = sample(pair[0], pair[1]);
                    m[0] += a * b;
                    m[1] += c * d;
                }
                m.map(|v| v * weights[h])
            })
            .reduce(|| [E::zero(); 3], plus);
        let mut msg = [sums[0], sums[1]];
        if direct {
            // Use both endpoints of this same round, before its challenge.
            z[0] = sums[0] + sums[2];
            exchange_extension_group::<F, E, _>(ch, site(stage, 0), &mut z)?;
            gap = z[0];
            claim = gap;
        }
        let a = sc::round(ch, stage, k + 1, &mut msg, &mut claim)?;
        pt.push(a);
        pairs.par_iter_mut().for_each(|v| {
            let n = v.len() / 2;
            for i in 0..n {
                v[i] = line(v[2 * i], v[2 * i + 1], a)
            }
            v.truncate(n)
        });
    }
    Ok((pt, gap, claim))
}

// The compact indices below only label the new cube. The multiplier
// for each call is always taken from its full packed address.
fn score_batch(
    ch: &mut impl ProofChannel,
    stage: u32,
    low: usize,
    mut pairs: Vec<Vec<[E; 2]>>,
    weights: &[E],
) -> Result<(Vec<E>, E, Vec<E>, Vec<E>, E)> {
    let size = weights.len().next_power_of_two();
    let rounds = bits(size);
    let (x, gap, mut claim) = score_axes(ch, stage, low, &mut pairs, weights, None)?;
    let mut high = vec![];
    let mut header = vec![];
    if !pairs.is_empty() {
        for (v, &w) in pairs.into_iter().zip(weights) {
            header.push([v[0][0] * w, v[0][1]]);
        }
        header.resize(size, [E::zero(); 2]);
    }
    let done = slot_rounds(ch, stage + 1, &mut claim, &mut high, header, rounds)?;
    let mut end = done.first().copied().unwrap_or([E::zero(); 2]);
    exchange_extension_group::<F, E, _>(ch, site(stage + 1, 50), &mut end)?;
    if end[0] * end[1] != claim {
        return Err("score batch endpoints".into());
    }
    let mix = ext_challenges::<E, _>(ch, site(stage + 1, 51), 2)?;
    let eq = sc::equality(&high);
    let a = weights.iter().zip(&eq).map(|(&w, &u)| mix[0] * u * w).collect();
    let b = eq[..weights.len()].iter().map(|&u| mix[1] * u).collect();
    Ok((x, gap, a, b, dot(&mix, &end)))
}

pub(super) fn scores(
    ch: &mut impl ProofChannel,
    stage: u32,
    t: usize,
    calls: &[Call],
    x: &[E],
    layers: &[Layer],
    books: &mut [Book],
    prove: bool,
) -> Result<E> {
    if !calls.iter().any(|c| c.start == GAP) {
        return Ok(E::zero());
    }
    let len = 8 * t * t;
    let (pt, high) = x.split_at(bits(len));
    let score = Rect::new(t, pt);
    let eq = sc::equality(high);
    let mut selected = vec![];
    let mut weights = vec![];
    let mut pos = 0;
    for c in calls {
        if c.start == GAP {
            if c.len != len || pos % len != 0 {
                return Err("score batch alignment".into());
            }
            let w = eq[pos / len];
            selected.push(c.layer);
            weights.extend(score.g.iter().map(|&g| w * g));
        }
        pos += c.len;
    }
    let pairs = if prove {
        (0..weights.len())
            .into_par_iter()
            .map(|j| score.arrays(&layers[selected[j / 16]], j % 16))
            .collect()
    } else {
        vec![]
    };
    if prove {
        columns::footprint("score_batch", selected.len());
    }
    let (point, total, a, b, goal) = score_batch(ch, stage, bits(t * D), pairs, &weights)?;
    let col = sc::equality(&point[..7]);
    let time = sc::equality(&point[7..]);
    let key = score.centered(&[], &time);
    books[selected[0]].goal += goal;
    for (i, &l) in selected.iter().enumerate() {
        let book = &mut books[l];
        if book.address.is_some() {
            return Err("duplicate score call".into());
        }
        let gain = std::array::from_fn(|h| b[16 * i + h]);
        for h in 0..16 {
            book.add(ROT + h, a[16 * i + h], &time, &col);
        }
        // This linear part is common to the two queries of a KV head.
        // Address-dependent corrections still use both original gains.
        for k in 0..8 {
            book.add(ROT + 16 + k, gain[2 * k] + gain[2 * k + 1], &key, &col);
        }
        book.address = Some(Pick {
            score: score.clone(),
            gain,
            col: col.clone(),
            time: time.clone(),
            frac: None,
        });
    }
    Ok(total)
}

#[test]
fn score_cube() -> Result<()> {
    let tag = b"test/score-batches";
    let n = 8;
    let make = |k: usize| E::new(scalar((k * 593 + 73) as i64), scalar(5 - (k * 91) as i64));
    for m in [2, 4, 8, 12, 16] {
        let weights = (0..16 * m)
            .map(|i| if i % 13 == 0 { E::zero() } else { make(i) })
            .collect::<Vec<_>>();
        let rows = (0..16 * m)
            .map(|j| {
                (0..1 << n)
                    .map(|i| [make(j * 89 + i), make(i * 17 + j * j)])
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut ch = new_prover_channel(tag);
        let result = score_batch(&mut ch, 50, n, rows.clone(), &weights)?;
        let (point, total, a, b, goal) = &result;
        let mut expect = E::zero();
        let w = sc::equality(point);
        let mut terminal = E::zero();
        for (j, row) in rows.iter().enumerate() {
            for (&[q, k], &v) in row.iter().zip(&w) {
                expect += weights[j] * q * k;
                terminal += v * (a[j] * q + b[j] * k);
            }
        }
        assert_eq!(expect, *total);
        assert_eq!(terminal, *goal);
        let width = bits(weights.len().next_power_of_two());
        assert_eq!(ch.narg_string().len(), 16 * (3 + 2 * (n + width)));
        let mut reader = new_verifier_channel(tag, ch.narg_string());
        assert_eq!(score_batch(&mut reader, 50, n, vec![], &weights)?, result);
        reader.check_eof()?;
        // Swapping both submitted endpoints preserves their product.
        // Recompute the two fresh coefficients for this modified proof.
        let mut bad = ch.narg_string().to_vec();
        let offset = bad.len() - 32;
        bad[offset..].rotate_left(16);
        let mut reader = new_verifier_channel(tag, &bad);
        let (_, _, a, b, goal) = score_batch(&mut reader, 50, n, vec![], &weights)?;
        reader.check_eof()?;
        let mut check = E::zero();
        for (j, row) in rows.iter().enumerate() {
            for (&[q, k], &v) in row.iter().zip(&w) {
                check += v * (a[j] * q + b[j] * k);
            }
        }
        assert_ne!(check, goal);
    }
    Ok(())
}
