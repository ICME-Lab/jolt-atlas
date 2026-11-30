use super::*;

#[test]
fn sparse_root_response_and_packing_quotient_match_integer_reference() {
    let metal = Metal::new().unwrap();
    let key = metal.prepare_akita_root(13, 2, [5; 32]).unwrap();
    let mut addresses = vec![16; 1024];
    for (i, &v) in [(0, &1), (73, &7), (327, &0), (878, &15)].iter() {
        addresses[*i] = v;
    }
    let root = key.commit_resident(&addresses).unwrap();
    let opening = root.prepare_opening(&[2; 13]).unwrap();
    let coins: Vec<i16> = (0..16)
        .flat_map(|block| {
            (0..19).map(move |j| {
                let k = 1 + (j * 21 + block) % 512;
                if (block + j) % 3 == 0 {
                    -k
                } else {
                    k
                }
            })
        })
        .collect();
    let folded = opening.fold(&coins).unwrap();
    let (degree, positions, blocks, polynomials, depth) = (512, 2, 8, 2, 2);
    let width = degree * positions;
    let mut z = vec![0i32; 8 * width];
    let mut q = vec![0i32; degree];
    for poly in 0..polynomials {
        for block in 0..blocks {
            let ordinal = poly * blocks + block;
            for position in 0..positions {
                for a in 0..degree / 16 {
                    let addr =
                        addresses[(ordinal * positions + position) * degree / 16 + a] as usize;
                    if addr == 16 {
                        continue;
                    }
                    let coefficient = 16 * a + addr;
                    for coin in &coins[19 * ordinal..19 * (ordinal + 1)] {
                        let shift = coin.unsigned_abs() as usize - 1;
                        let degree_out = coefficient + shift;
                        let sign = i32::from(coin.signum());
                        z[block * width + position * degree + degree_out % degree] +=
                            if degree_out >= degree { -sign } else { sign };
                        if degree_out >= degree {
                            q[degree_out - degree] += sign * if position == 0 { -1 } else { 2 };
                        }
                    }
                }
            }
        }
    }
    let packed: Vec<_> = folded
        .response
        .read()
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .map(|v| v as i8)
        .collect();
    for chunk in 0..8 {
        for position in 0..positions {
            for i in 0..degree {
                let first = ((chunk * positions + position) * depth) * degree + i;
                assert_eq!(
                    z[chunk * width + position * degree + i],
                    i32::from(packed[first]) + 8 * i32::from(packed[first + degree])
                );
            }
        }
    }
    for (actual, want) in folded.quotient.read().as_chunks::<4>().0.iter().zip(q) {
        let want = if want < 0 {
            MODULUS - (-want) as u128
        } else {
            want as u128
        };
        assert_eq!(scalar_from_words(actual), want);
    }
    assert!(opening.fold(&coins[1..]).is_err());

    // Both polynomials contribute 19 positives to one coefficient. The
    // scheduled two base-8 digits can encode at most 27 on the positive side.
    let mut addresses = vec![16; 1024];
    for i in 0..19 {
        let source = (511 - 16 * i) / 16;
        addresses[source] = 15;
        addresses[512 + source] = 15;
    }
    let root = key.commit_resident(&addresses).unwrap();
    let opening = root.prepare_opening(&[2; 13]).unwrap();
    let coins: Vec<_> = (0..16).flat_map(|_| (0..19).map(|i| 1 + 16 * i)).collect();
    assert!(opening
        .fold(&coins)
        .err()
        .unwrap()
        .to_string()
        .contains("digit depth"));
}
