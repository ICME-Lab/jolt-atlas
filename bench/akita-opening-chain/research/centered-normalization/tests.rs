use super::*;
fn rand(i: usize) -> E {
    E::new(scalar(17 * i as i64 + 3), scalar(7 - 9 * i as i64))
}
#[test]
fn roots_signs_and_ranges() -> Result<()> {
    for x in [-8323073, -32769, -32768, 32767, 32768, 8323071] {
        let (l, h) = signed(x);
        assert_eq!(x, l as i64 + B * h);
    }
    for en in [
        0,
        1,
        65,
        (96 * B).pow(2) / 25,
        (96 * B).pow(2) / 25 + 1,
        1 << 56,
    ] {
        for old in [true, false] {
            let r = Row::new(en, old, 0)?;
            let d = (4 * en + 4295) as u128;
            if old {
                let h = d.isqrt() as i64;
                assert!((2 * r.a - 1) * h <= 1 << 31 && (2 * r.a + 1) * h > 1 << 31);
            } else if r.a != 0 {
                let n = r.a as u128;
                assert!(
                    (n - 1).pow(2) * d < (64 * B as u128).pow(2)
                        && n * n * d >= (64 * B as u128).pow(2)
                );
                let q = r.q as u128;
                assert!(
                    (2 * q - 1).pow(2) * 4096 <= 4 * n * n * d
                        && (2 * q + 1).pow(2) * 4096 > 4 * n * n * d
                );
            } else {
                let g = Gain::new(-193)?;
                assert_eq!(r.slope(g), -r.digits[8] + r.digits[6] - r.digits[0]);
            }
        }
    }
    assert!(Row::new(1 + (1 << 56), true, 0).is_err());
    assert!(Gain::new(196609).is_err());
    let r = Row {
        q: 4 * B + 1,
        bits: 3,
        ..Default::default()
    };
    let mut row = vec![0; K * 3 / 8];
    row[0] = 0x40;
    row[1] = 1;
    assert!(r.displacement(&row, 2).is_err());
    row[0] = 0;
    assert_eq!(r.displacement(&row, 2)?, 3 * B + 1);
    Ok(())
}
#[test]
fn bit_buckets_and_transpose() -> Result<()> {
    let c = Shape::new(51, 1, "single")?;
    let mut p = Input {
        c,
        gain: vec![],
        high: vec![UNKNOWN; 2 * S * K],
        id: [0; 32],
    };
    let mut cols = vec![vec![0i16; c.t * K]; c.width()];
    let mut parity = vec![0u8; c.lanes() / 8];
    let mut sparse = vec![];
    for (a, i) in [3, 256, 17 * K + 270, 56 * K + 1005]
        .into_iter()
        .enumerate()
    {
        let k = a % 2;
        let t = (3 * a + 1) ^ (i / K);
        let x = (a as i64 - 2) * 77777 + 3;
        let (l, h) = signed(x);
        p.high[(2 * (i / K) + k) * K + i % K] = a;
        add_i16(&mut cols, c, p.flat(i, k), t, l);
        add_i16(&mut cols, c, c.cols() * S * K + a, t, h as i16);
        parity[t / 8] ^= ((x & 1) as u8) << (t % 8);
        sparse.push((i, k, t, x));
    }
    let w = Witness {
        cols,
        words: vec![],
        extra: vec![],
    };
    let bits = (0..32 * S * K)
        .map(|i| (i * 17 + i / 97) as u8)
        .collect::<Vec<_>>();
    let (raw, _) = answers(&p, &w, &bits, &parity)?;
    let z = parse_answers(c, &raw)?;
    let weights = (0..NOS).map(rand).collect::<Vec<_>>();
    let masks = transpose(&bits, &weights);
    for (i, k, t, x) in sparse {
        let mut dense = E::zero();
        for b in 0..NOS {
            let bit = (bits[(2 * i + k) * 16 + b / 8] >> (b % 8)) & 1;
            let sign = 2 * bit as i64 - 1;
            assert_eq!(sign * x, 2 * z[b * c.lanes() + t] + (x & 1));
            dense += scale(weights[b], sign);
        }
        assert_eq!(masks[i][k], dense);
    }
    let mut bad = raw;
    bad[..4].copy_from_slice(&i32::MIN.to_le_bytes());
    assert!(parse_answers(c, &bad).is_err());
    Ok(())
}
#[test]
fn cubic_off_cube() {
    let make = |i| Cell {
        v: std::array::from_fn(|k| rand(i + k)),
        f: std::array::from_fn(|k| rand(i + 7 + k)),
    };
    let (a, b, l, h) = (make(3), make(17), rand(8), rand(9));
    let [r, s, t] = a.terms(b, l, h - l);
    let f = |x: Cell, z: E| z * x.v[0] * x.v[0] + dot(&x.v, &x.f);
    let y = rand(81);
    assert_eq!(r, f(a, l));
    assert_eq!(
        f(Cell::line(a, b, y), l + y * (h - l)),
        r + y * (f(b, h) - r - s - t + y * (s + y * t))
    );
}
#[test]
fn dummy_rows_and_signed_lift() -> Result<()> {
    let c = Shape::new(53, 1, "centered")?;
    let mut v = vec![0; S * c.t * 8 + 4 * 65536 + c.lanes() / 8];
    let start = S * c.t * 8;
    v[start..start + 4].copy_from_slice(&((64 * K * c.t * c.labels()) as u32).to_le_bytes());
    assert!(Side::new(c, &v).is_ok());
    v[(56 * c.t + (56 ^ 53)) * 8] = 1;
    assert!(Side::new(c, &v).is_err());
    for m in [
        -2i64.pow(47) - 9,
        -(1 << 23) - 1,
        -(1 << 23),
        0,
        1 << 23,
        2i64.pow(47) + 9,
    ] {
        let y = (m + (1 << 23)).div_euclid(1 << 24);
        let a = (m - (1 << 24) * y).div_euclid(256);
        let v = 256 * (m - (1 << 24) * y - 256 * a);
        assert!((0..B).contains(&(a + B / 2)) && (0..B).contains(&v));
    }
    Ok(())
}
