// F1444–F1457. Digit zero is the default. Low-order axes vary first.
fn four(x: &[E]) -> [E; 4] {
    [E::one() - x[0] - x[1] - x[2], x[0], x[1], x[2]]
}

fn tensor(x: &[E]) -> Vec<E> {
    let mut v = Vec::with_capacity(1 << (2 * (x.len() / 3)));
    v.push(E::one());
    for chunk in x.chunks_exact(3) {
        let w = four(chunk);
        let n = v.len();
        for a in &w[1..] {
            for i in 0..n {
                v.push(v[i] * *a);
            }
        }
        for t in &mut v[..n] {
            *t *= w[0];
        }
    }
    v
}

// Reserve the zero address so that a fixed offset cannot cancel a
// constant vector of errors. These four sites have separate fresh draws.
pub(super) fn tags(
    ch: &mut impl ProofChannel, stage: u32, round: usize, n: usize,
) -> Result<Vec<E>> {
    if !split().name.ends_with('t') {
        return Ok(ext_challenges::<E, _>(ch, site(stage, round), n)?);
    }
    let digits = ((n + 1).next_power_of_two().ilog2() as usize).div_ceil(2);
    let x = ext_challenges::<E, _>(ch, site(stage, round), 3 * digits)?;
    Ok(tensor(&x)[1..=n].to_vec())
}

fn mask_at(x: &[E], point: &[E]) -> E {
    x.chunks_exact(3).zip(point.chunks_exact(2)).fold(E::one(), |s, (v, r)| {
        let [a, b, c, d] = four(v);
        let lo = a + r[0] * (b - a);
        let hi = c + r[0] * (d - c);
        s * (lo + r[1] * (hi - lo))
    })
}

#[test]
fn counter_mask() {
    for axes in [1, 2, 5, 8] {
        let x = (0..3 * axes).map(|i| E::new(scalar(41 + i), scalar(19 - i))).collect::<Vec<_>>();
        let point = (0..2 * axes).map(|i| el(43 - i * i)).collect::<Vec<_>>();
        let v = tensor(&x);
        assert_eq!(v.len(), 1 << (2 * axes));
        assert_eq!(v.iter().copied().fold(E::zero(), |s, t| s + t), E::one());
        assert_eq!(dot(&v, &sc::equality(&point)), mask_at(&x, &point));
    }
    for address in 0..1024 {
        let mut x = vec![E::zero(); 15];
        for i in 0..5 {
            let digit = (address >> (2*i)) & 3;
            if digit != 0 { x[3*i + digit - 1] = E::one(); }
        }
        let mask = tensor(&x);
        assert_eq!(mask[address], E::one());
        assert_eq!(mask.iter().filter(|z| **z != E::zero()).count(), 1);
    }
}
