use super::*;
#[test]
fn rounds() {
    let e = |a, b| E::new(scalar(a), scalar(b));
    let (t, x, y) = (
        e(8, -4),
        [e(7, 3), e(-2, 0), e(1, -7)],
        [e(7, -8), e(1, 9), e(-3, 2)],
    );
    let eval = |[x, a, b]: Cell| x * (a * x + b);
    let m = three(&[x, y]);
    assert_eq!(eval(blend(x, y, t)), update(eval(x) + eval(y), &m, t));
    assert_eq!(three(&[x, [y[0], x[1], y[2]]])[2], E::zero());
}
fn sample(mode: u8) -> Data {
    Data {
        mode,
        n: 1,
        q: vec![0; K],
        y: vec![0; K],
        radius: vec![0; V],
        e: vec![0],
        l: vec![0],
        head: vec![],
    }
}
#[test]
fn encodings() {
    let r: Vec<i32> = (0..V)
        .map(|i| match i % 89 {
            0 => -1,
            1 => 0,
            2 => 65535,
            3 => 65536,
            4 => -65537,
            5 => 122222,
            _ => 38000 + (i % 15921) as i32,
        })
        .collect();
    let neg: Vec<_> = (0..V).filter(|&i| r[i] < 0).collect();
    for mode in 0..=SAME {
        let p = sample(mode);
        let (mut data, words) = encode(&p, &r);
        let m = Map::read(&p, data.clone()).unwrap();
        assert_eq!(m.neg, neg);
        data.push(0);
        assert!(Map::read(&p, data).is_err());
        if plain(mode) {
            let mut codes = vec![0; V];
            for (pos, k) in m.disp {
                codes[pos] = k;
            }
            for (i, &x) in r.iter().enumerate() {
                assert_eq!(x, codes[i] * 65536 + i32::from(words[dx(i)]));
            }
            for j in 0..words.len() {
                if j / K % 16 != 0 || j / (16 * K) * K + j % K >= V {
                    assert_eq!(words[j], 0);
                }
            }
            continue;
        }
        let (c, mu) = m.centers[0];
        let mut off = 0;
        for (g, &word) in m.nodes.iter().zip(&words) {
            assert_eq!(g.at as usize, off);
            let slack = 65536 * i64::from(g.high) + i64::from(word);
            if g.n == 1 {
                assert_eq!(slack, i64::from(r[off]));
            } else {
                let mut total = 0i64;
                for j in off..off + g.n as usize {
                    let x = match m.span(g).iter().find(|a| a.pos as usize == j) {
                        Some(d) => {
                            if d.b < 0 {
                                assert_eq!(r[j], d.b + c);
                            }
                            d.a * r[j] - d.b - c
                        }
                        None => r[j] - mu,
                    };
                    total += tri(x);
                }
                assert_eq!(total + 2 * slack, target(c));
            }
            off += g.n as usize;
        }
        assert_eq!(off, V);
    }
}
#[test]
fn signed_and_ties() {
    let h = Header {
        u: 0,
        ids: vec![2],
        last: 0,
    };
    assert_eq!(h.cap(1), -524289);
    assert_eq!(h.cap(3), 524287);
    assert!(ranked((-8, 1), (-8, 2)));
    assert!(!ranked((-8, 2), (-8, 1)));
    let mut v = vec![2, 0, 0, 0, 0];
    for i in [1u32, 1] {
        v.extend(i.to_le_bytes());
        v.extend(0i64.to_le_bytes());
    }
    assert!(sample(DIRECT).prefix(&v, None).is_err());
    let mut q = vec![0; K];
    q[0] = i32::MAX;
    let mut model = vec![0u8; (K + V) * 2];
    model[0] = 1;
    let mut data = vec![0; 20];
    data[4] = 1;
    data[8] = 1;
    for i in q {
        data.extend(i.to_le_bytes());
    }
    assert!(Data::read(&model, &data, DIRECT).is_err());
}
#[test]
fn aligned() {
    let mut z = Bits {
        data: vec![],
        pos: 0,
    };
    z.put(1, 1);
    z.put(25, 0x1010000);
    z.put(5, 31);
    z.pos = 0;
    assert_eq!(z.read(1).unwrap(), 1);
    assert_eq!(z.read(25).unwrap(), 0x1010000);
    assert_eq!(z.read(5).unwrap(), 31);
    assert!(z.end().is_ok());
    z.data[3] |= 128;
    assert!(z.end().is_err());
    assert_eq!(dx(16 * V + K + 1), (M + 1) * 16 * K + 1);
    assert_eq!(M, 149);
    assert_eq!(layout(dsize(512)).len(), 38);
    assert_eq!(dot(&[el(5)], &[el(6)]), el(30));
}
