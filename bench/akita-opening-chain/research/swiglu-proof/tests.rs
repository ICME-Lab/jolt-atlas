use super::*;
fn field(i: usize) -> E {
    E::new(scalar(i as i64 * 1987 - 555), scalar(i as i64 + 11))
}

#[test]
fn split_rounding_and_gemm() {
    let mut h = vec![0i16; 3 * D];
    for (i, x) in h.iter_mut().enumerate() {
        *x = ((i * 13) % 129) as i16 - 64
    }
    let post = (0..D).map(|i| (i % 5) as i32).collect::<Vec<_>>();
    let w = (0..11 * D)
        .map(|i| ((i * 751) % 2031) as i16 - 1015)
        .collect::<Vec<_>>();
    let values = apply(&h, &post, &w);
    for (i, row) in h.chunks_exact(D).enumerate() {
        for (j, weight) in w.chunks_exact(D).enumerate() {
            let n: i64 = (0..D)
                .map(|k| (i64::from(row[k]) << post[k]) * i64::from(weight[k]))
                .sum();
            assert_eq!(values[i * 11 + j], n as f64);
        }
    }
    let a = (0..3 * J)
        .map(|i| ((i % 29) as i64 - 14) * ((1i64 << 38) + 17) + (i % 7) as i64)
        .collect::<Vec<_>>();
    let w = (0..5 * J)
        .map(|i| ((i * 317) % 1401) as i16 - 700)
        .collect::<Vec<_>>();
    let y = down(&w, &a);
    for (i, x) in a.chunks_exact(J).enumerate() {
        for (j, u) in w.chunks_exact(J).enumerate() {
            let v: i128 = (0..J).map(|k| i128::from(x[k]) * i128::from(u[k])).sum();
            assert_eq!(v, i128::from(y[i * 5 + j]));
        }
    }
    for q in [-100, 0, 3, 1700] {
        for r in [0, 1, S / 2 - 1, S / 2, S - 1] {
            let x = i64::from(q) * S - S / 2 + r;
            assert_eq!(split(x, q).unwrap(), [r as u16, (r >> 16) as u16]);
            assert!(split(x, q + 1).is_err() && split(x, q - 1).is_err());
        }
    }
}
#[test]
fn signed_support() -> Result<()> {
    let c = Shape {
        t: 199,
        bits: 19,
        expanded_tail: false,
        control: false,
    };
    let r = c.radius();
    let mut alpha = Alphabet {
        counts: vec![0; WORDS],
        extra: vec![-r - 1, r, 1000001],
        sum: -31,
    };
    alpha.counts[8] = (2 * L * c.n()) as u32;
    let registered = vec![500; 32769];
    let b = Alphabet::parse(c, &alpha.wire())?;
    for g in [-r - 1, -r, -1, 0, r - 1, r, 1000001] {
        let j = b.slot(c, g);
        assert_eq!(
            b.entry(c, &registered, j),
            (g.into(), label(&registered, g).into())
        );
    }
    assert_eq!(label(&registered, i32::MAX), 32768);
    assert_eq!(label(&registered, i32::MIN), 0);
    for invalid in [vec![0], vec![r, r], vec![r + 1, r]] {
        alpha.extra = invalid;
        assert!(Alphabet::parse(c, &alpha.wire()).is_err());
    }
    alpha.extra.clear();
    alpha.counts[0] = 1;
    assert!(Alphabet::parse(c, &alpha.wire()).is_err());
    let mut x = vec![0i16; D];
    x[2] = 16384;
    let mut pre = vec![0i32; D];
    assert!(!check_row(&x, &pre));
    pre[2] = 3;
    assert!(check_row(&x, &pre));
    Ok(())
}
#[test]
fn both_radices() -> Result<()> {
    for control in [false, true] {
        let c = Shape {
            t: 301,
            bits: 10,
            expanded_tail: false,
            control,
        };
        let values = (0..c.m())
            .map(|i| {
                if control {
                    el(98317 * i as i64)
                } else {
                    field(i)
                }
            })
            .collect::<Vec<_>>();
        let r = (0..c.bits).map(field).collect::<Vec<_>>();
        let y = dot(&sc::equality(&r), &values);
        let (x, z) = packed(c, r, y)?;
        assert_eq!(z, times(&sc::equality(&x), &bins(c, &values)));
    }
    Ok(())
}
#[test]
fn projection_with_padding() {
    let t = 7;
    let a = (0..t).map(field).collect::<Vec<_>>();
    let r = (0..13).map(|i| field(i + 55)).collect::<Vec<_>>();
    let b = sc::equality(&r[..10]);
    let p = sc::equality(&r[10..]);
    let q = (0..D).map(|i| field(i + 80)).collect::<Vec<_>>();
    let w = (0..D * D)
        .map(|i| ((i * 31) % 55) as i16 - 22)
        .collect::<Vec<_>>();
    let h = (0..t * D)
        .map(|i| ((i * 751) % 381) as i16 - 114)
        .collect::<Vec<_>>();
    let shifts = (0..D).map(|i| (i % 4) as i32).collect::<Vec<_>>();
    let u = apply(&h, &shifts, &w);
    let mut expected = E::zero();
    let mut left = vec![E::zero(); D];
    for i in 0..t {
        for j in 0..D {
            left[j] += scale(a[i] * p[i], h[i * D + j].into());
            expected += b[j] * p[i] * (scale(q[j] * a[i], u[i * D + j] as i64) + field(93));
        }
    }
    assert_eq!(
        expected,
        projected(&left, &shifts, &w, &hadamard(&q, &b)) + field(93) * sum(&p[..t])
    );
}
#[test]
fn poles_and_ranges() -> Result<()> {
    let z = [field(32), field(81)];
    let n = 10;
    let words = (0..(1usize << (n - 1)))
        .map(|i| [i as u16, (65535 - i) as u16])
        .collect::<Vec<_>>();
    let mut prover = new_prover_channel(TAG);
    let proof = product(&mut prover, 5, n, z, Some(&words))?;
    let mut reader = new_verifier_channel(TAG, prover.narg_string());
    assert_eq!(product(&mut reader, 5, n, z, None)?, proof);
    reader.check_eof()?;
    let (_, (x, v)) = proof;
    let direct = words
        .iter()
        .flatten()
        .map(|&w| el(w.into()))
        .collect::<Vec<_>>();
    assert_eq!(dot(&sc::equality(&x), &direct), v);
    Ok(())
}

#[test]
fn expanded_capacity() {
    for (expanded_tail, r, e) in [(false, 458752, 131072), (true, 229376, 589824)] {
        let c = Shape {
            t: 137,
            bits: 20,
            control: false,
            expanded_tail,
        };
        assert_eq!((c.radius(), c.exceptions()), (r, e));
        let mut a = Alphabet {
            counts: vec![0; WORDS],
            sum: 0,
            extra: (r..r + e as i32).collect(),
        };
        a.counts[0] = (L * c.n() * 2) as u32;
        assert!(Alphabet::parse(c, &a.wire()).is_ok());
        assert_eq!(a.slot(c, r + e as i32 - 1), c.m() - 1);
        a.extra.push(r + e as i32);
        assert!(Alphabet::parse(c, &a.wire()).is_err());
    }
}
