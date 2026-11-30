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
