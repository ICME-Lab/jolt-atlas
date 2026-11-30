use super::*;
#[test]
fn full_prefix_products() {
    let metal = Metal::new().unwrap();
    for bits in [1, 3, 10, 11] {
        let n = 1 << bits;
        let mut seed = 19281298u128;
        let mut field = || {
            seed ^= seed << 23;
            seed ^= seed >> 33;
            seed ^= seed << 11;
            seed % MODULUS
        };
        let maps = (0..4 * n).map(|_| field()).collect::<Vec<_>>();
        let p = (0..bits).map(|_| field()).collect::<Vec<_>>();
        let c = [MODULUS - 1, field()];
        let evaluate = |values: &[u128], point: &[u128]| {
            let mut work = values.to_vec();
            for &r in point {
                let half = work.len() / 2;
                for i in 0..half {
                    work[i] = add(work[i], mul(r, sub(work[half + i], work[i])))
                }
                work.truncate(half);
            }
            work[0]
        };
        let v = (0..n)
            .map(|i| {
                add(
                    mul(c[0], mul(maps[i], maps[n + i])),
                    mul(c[1], mul(maps[2 * n + i], maps[3 * n + i])),
                )
            })
            .collect::<Vec<_>>();
        let s = TokenStatement {
            transcript: [7; 32],
            point: &p,
            coefficients: &c,
            value: evaluate(&v, &p),
        };
        let start = std::time::Instant::now();
        let mut proof = metal.reduce_tokens(&s, &maps).unwrap();
        let elapsed = start.elapsed();
        let r = proof.verify(&s).unwrap();
        for (map, end) in maps.chunks_exact(n).zip(&proof.evaluations) {
            assert_eq!(evaluate(map, &r), *end)
        }
        proof.rounds[0][2] = add(proof.rounds[0][2], 1);
        assert!(proof.verify(&s).is_err());
        eprintln!("{n} token positions, two products, Metal prove {elapsed:?}");
    }
}

fn projection_reference(input: &[i32], width: usize, w: &[i16], tokens: &[u128], outputs: &[u128]) {
    let mut value = 0;
    let output_weights = weights(outputs);
    for (x, t) in input.chunks_exact(width).zip(weights(tokens)) {
        let mut row = 0;
        for (k, o) in w.chunks_exact(width).zip(&output_weights) {
            let dot: i64 = k
                .iter()
                .zip(x)
                .map(|(&a, &b)| i64::from(a) * i64::from(b))
                .sum();
            let term = mul(*o, u128::from(dot.unsigned_abs()));
            row = if dot < 0 {
                sub(row, term)
            } else {
                add(row, term)
            };
        }
        value = add(value, mul(t, row));
    }
    let s = Projection {
        transcript: [34; 32],
        tokens,
        outputs,
        rows: input.len() / width,
        width,
        weights: w,
        value,
    };
    let metal = Metal::new().unwrap();
    let start = std::time::Instant::now();
    let proof = metal.reduce_projection(&s, input).unwrap();
    let prove = start.elapsed();
    let start = std::time::Instant::now();
    let (r, claimed) = proof.verify_projection(&s).unwrap();
    let verify = start.elapsed();
    let channel = weights(&r);
    let mut expected = 0;
    for (x, t) in input.chunks_exact(width).zip(weights(tokens)) {
        let mut row = 0;
        for (&v, &c) in x.iter().zip(&channel) {
            let term = mul(c, u128::from(v.unsigned_abs()));
            row = if v < 0 {
                sub(row, term)
            } else {
                add(row, term)
            };
        }
        expected = add(expected, mul(t, row));
    }
    assert_eq!(expected, claimed);
    assert!(proof
        .verify_projection(&Projection {
            value: add(value, 1),
            ..s
        })
        .is_err());
    eprintln!("{} actual rows x {} channels x {} outputs: GPU reduction {prove:?}, public weight verification {verify:?}",s.rows,width,w.len()/width);
}
#[test]
fn padded_projection() {
    projection_reference(
        &[1, -23, 0, 4, 5, 6, -7, 8, 9],
        3,
        &[1, 3, 4, -2, 0, 3, 1, 17, -6],
        &[345, MODULUS - 17],
        &[5, 17],
    );
}
#[test]
#[ignore = "requires QWEN3_PROJECTION fixture: eight Q14 embedding rows (i32), then layer zero Q14 q_proj weights (i16)"]
fn checkpoint_projection() {
    let b = std::fs::read(std::env::var_os("QWEN3_PROJECTION").unwrap()).unwrap();
    let (x, w) = b.split_at(8 * 1024 * 4);
    assert_eq!(w.len(), 2048 * 1024 * 2);
    let x = x
        .chunks_exact(4)
        .map(|v| i32::from_le_bytes(v.try_into().unwrap()))
        .collect::<Vec<_>>();
    let w = w
        .chunks_exact(2)
        .map(|v| i16::from_le_bytes(v.try_into().unwrap()))
        .collect::<Vec<_>>();
    projection_reference(&x, 1024, &w, &[7, 9, 23], &(17..28).collect::<Vec<_>>());
}
