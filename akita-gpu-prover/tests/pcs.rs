#![cfg(target_os = "macos")]

use akita_gpu_prover::{Field, K16Product, MODULUS};

fn reduce(a: u128, b: u128) -> u128 {
    match a.checked_add(b) {
        Some(sum) => sum % MODULUS,
        None => a - (MODULUS - b),
    }
}

#[test]
fn native_wide_products_match_the_scalar_ring() {
    let terms = 7;
    let groups = 47;
    for degree in [128, 512] {
        let key: Vec<_> = (0..degree * terms)
            .map(|i| Field::new(MODULUS - 1 - (i as u128 * 234_567_891_011) % (MODULUS / 2)))
            .collect();
        let rows = degree / 16;
        let selectors: Vec<_> = (0..groups * terms * rows)
            .map(|i| ((19 * i ^ (i / rows)) % 17) as u8)
            .collect();
        let mut plan = K16Product::new(degree, &key).unwrap();
        let product = plan.accumulate(&selectors).unwrap();
        for (group, actual) in product.chunks_exact(degree).enumerate() {
            let mut expected = vec![0; degree];
            for term in 0..terms {
                for row in 0..rows {
                    let address = selectors[(group * terms + term) * rows + row] as usize;
                    if address == 16 {
                        continue;
                    }
                    let shift = 16 * row + address;
                    for source in 0..degree {
                        let index = source + shift;
                        let value = key[term * degree + source].value();
                        let contribution = if index >= degree && value != 0 {
                            MODULUS - value
                        } else {
                            value
                        };
                        expected[index % degree] = reduce(expected[index % degree], contribution);
                    }
                }
            }
            assert_eq!(
                actual
                    .iter()
                    .map(|&value| value.value())
                    .collect::<Vec<_>>(),
                expected
            );
        }
        let mut malformed = vec![0; terms * rows];
        malformed[0] = 17;
        assert!(plan.accumulate(&malformed).is_err());
    }
}
