// I0455. Four signed lanes suffice for two canonical field coefficients.
type Dig = [i32; 4];
type PartialSum = [i64; 4];

#[inline]
fn centered(x: F) -> [i32; 2] {
    const MASK: u64 = 0x8000000080000000;
    let (lo, add) = x.to_canonical_u64().overflowing_add(MASK);
    let v = (lo + 59 * u64::from(add)) ^ MASK;
    [v as i32, (v >> 32) as i32]
}
fn split4(x: E) -> Dig {
    let [a, b] = centered(x.coeffs[0]);
    let [c, d] = centered(x.coeffs[1]);
    [a, b, c, d]
}
#[inline]
fn join_half(a: i64, b: i64) -> F {
    scalar(a + 59 * (b >> 32)) + F::from_u64((b as u64) << 32)
}
fn joined([a, b, c, d]: PartialSum) -> E {
    E::new(join_half(a, b), join_half(c, d))
}
#[inline]
fn acc(s: &mut PartialSum, a: Dig, w: i16) {
    for k in 0..4 {
        s[k] += i64::from(a[k]) * i64::from(w);
    }
}
fn along(w: &[Dig], row: &[i16]) -> E {
    assert!(w.len() <= 65536 && w.len() == row.len());
    let mut s = [0i64; 4];
    for (&a, &v) in w.iter().zip(row) {
        acc(&mut s, a, v);
    }
    joined(s)
}
fn across(w: &[E], matrix: &[i16], width: usize) -> Vec<E> {
    assert!(w.len() <= 65536 && w.len() * width == matrix.len());
    let mut s = vec![[0i64; 4]; width];
    for (&x, row) in w.iter().zip(matrix.chunks_exact(width)) {
        let a = split4(x);
        for (slot, &v) in s.iter_mut().zip(row) {
            acc(slot, a, v);
        }
    }
    s.into_iter().map(joined).collect()
}
#[test]
fn signed_lifts() {
    let p = u64::MAX - 58;
    let cut = 0x7fffffff80000000;
    let points = [
        0,
        1,
        p - 1,
        p - 2,
        cut - 1,
        cut,
        cut + 1,
        1 << 63,
        1 << 31,
        1 << 32,
    ];
    for a in points {
        for b in points {
            let x = E::new(F::from_u64(a), F::from_u64(b));
            let w = split4(x);
            for k in [i16::MIN, -1, 0, 1, i16::MAX] {
                assert_eq!(along(&[w], &[k]), scale(x, i64::from(k)));
            }
        }
    }
    let x = E::new(F::from_u64(cut + (1 << 32) - 59), F::from_u64(cut - 1));
    assert_eq!(split4(x), [i32::MIN, i32::MIN + 1, i32::MAX, i32::MAX]);
    let extreme = E::new(F::from_u64(cut), F::from_u64(cut - 1));
    assert_eq!(
        split4(extreme),
        [i32::MIN + 59, i32::MIN, i32::MAX, i32::MAX]
    );
    let v = (0..65536)
        .map(|i| if i % 5 == 1 { extreme } else { x })
        .collect::<Vec<_>>();
    let d = v.iter().copied().map(split4).collect::<Vec<_>>();
    let r = (0..v.len())
        .map(|i| [i16::MIN, i16::MAX, -1, 0, 5, 7, 191][i % 7])
        .collect::<Vec<_>>();
    for n in [1, 137, 1024, 3072, 16385, 65536] {
        let expected = times(&v[..n], &r[..n]);
        assert_eq!(along(&d[..n], &r[..n]), expected);
        assert_eq!(across(&v[..n], &r[..n], 1), [expected]);
    }
    for z in [x, extreme] {
        assert_eq!(
            along(&vec![split4(z); 65536], &vec![i16::MIN; 65536]),
            scale(z, -(1 << 31))
        );
    }
}
