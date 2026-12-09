use super::*;
use crate::{
    tables::{q128_primes, Q128_NUM_PRIMES},
    CanonicalEncoding, One, Ring, Zero,
};
use jolt_field::Prime128Offset6A23801F;

/// `radix_sum_to_ring` against `F`'s own arithmetic: planes of products
/// `a·b` whose integers exceed `i128` (up to about `2^177.2`, the `P/8` the transposed product reaches, below `P/4`), with
/// both signs and the largest operands, summed at radix `2^32`.
#[test]
fn radix_sum_matches_field_arithmetic() {
    type F = Prime128Offset6A23801F;
    const D: usize = 64;
    let params = CrtNttParamSet::<i32, Q128_NUM_PRIMES, D>::new(q128_primes());
    let mut state = 0x243f_6a88_85a3_08d3_u128;
    let mut next = |bits: u32| -> i128 {
        state = state
            .wrapping_mul(0x2360_ed05_1fc6_5da4_4385_df64_9fcc_f645)
            .wrapping_add(0x5851_f42d_4c95_7f2d_1405_7b7e_f767_814f);
        (state as i128) >> (128 - bits)
    };
    let extreme = (3i128 << 84) - 1;
    for planes in 1..=RADIX_SUM_PLANES {
        let operands: Vec<([i128; D], [i128; D])> = (0..planes)
            .map(|plane| {
                let mut a = std::array::from_fn(|_| next(85));
                let mut b = std::array::from_fn(|_| next(85));
                // Every coefficient of a·b at its extreme, of either sign.
                if plane == 0 {
                    a = [extreme; D];
                    b = [-extreme; D];
                    b[0] = extreme;
                }
                (a, b)
            })
            .collect();
        let products: Vec<CyclotomicCrtNtt<i32, Q128_NUM_PRIMES, D>> = operands
            .iter()
            .map(|(a, b)| {
                let mut product = CyclotomicCrtNtt::zero();
                product.add_assign_pointwise_mul(
                    &CyclotomicCrtNtt::from_centered_coefficients(a, &params),
                    &CyclotomicCrtNtt::from_centered_coefficients(b, &params),
                    &params,
                );
                product
            })
            .collect();
        let radix = F::from_u128_reduced(1 << RADIX_SUM_BITS);
        let expected = operands
            .iter()
            .rev()
            .fold(CyclotomicRing::<F, D>::zero(), |acc, (a, b)| {
                acc.scale(&radix)
                    + CyclotomicRing::from_coefficients(a.map(F::from_i128))
                        * CyclotomicRing::from_coefficients(b.map(F::from_i128))
            });
        assert_eq!(
            CyclotomicCrtNtt::radix_sum_to_ring::<F>(&products, &params).unwrap(),
            expected,
            "{planes} planes"
        );
    }
    assert_eq!(
        CyclotomicCrtNtt::radix_sum_to_ring::<F>(&[], &params).unwrap(),
        CyclotomicRing::<F, D>::zero(),
    );
    let five = vec![CyclotomicCrtNtt::zero(); RADIX_SUM_PLANES + 1];
    assert!(CyclotomicCrtNtt::radix_sum_to_ring::<F>(&five, &params).is_err());
}

/// Regression for the `4B < P < 8B` regime: `CrtCapacity::supports` already
/// doubles its bound, so `radix_sum_to_ring`'s `|X_l| < P/4` condition is
/// checked at twice the coefficient bound (`4B < P`), not four times (`8B < P`).
#[test]
fn radix_sum_capacity_supports_between_four_and_eight_times_bound() {
    type F = Prime128Offset6A23801F;
    const D: usize = 64;
    let params = CrtNttParamSet::<i32, Q128_NUM_PRIMES, D>::new(q128_primes());
    let capacity = params.crt_capacity();
    let modulus = (-F::one())
        .to_u128_checked()
        .expect("Prime128Offset6A23801F modulus fits in u128")
        + 1;
    let half_q = modulus / 2;
    let half_q_field = F::from_u128_reduced(half_q);
    let radix = F::from_u128_reduced(1 << RADIX_SUM_BITS);

    // 6-prime D64 planes in the 4B < P < 8B band:
    // - rhs_abs_bound = 2^44 gives P/B ≈ 7.9974 (same B as width = 8192 at 2^31)
    // - rhs_abs_bound = 35_173_032_381_924 is the largest width-1 bound with 4B < P
    let max_width_one_rhs: u64 = 35_173_032_381_924;
    assert!(!capacity.supports::<F, D>(1, 2 * (max_width_one_rhs + 1)));

    // Equivalent wide accumulation (width = 8192, rhs_abs_bound = 2^31, P/B ≈ 7.9974).
    assert!(capacity.supports::<F, D>(8192, 2 * (1u64 << 31)));
    assert!(!capacity.supports::<F, D>(8192, 4 * (1u64 << 31)));

    for rhs_abs_bound in [1u64 << 44, max_width_one_rhs] {
        // Twice the bound checks 4B < P (accepted); four times checks 8B < P (rejected).
        assert!(capacity.supports::<F, D>(1, 2 * rhs_abs_bound));
        assert!(!capacity.supports::<F, D>(1, 4 * rhs_abs_bound));

        let r = i128::from(rhs_abs_bound);
        let a_pos = CyclotomicRing::from_coefficients([half_q_field; D]);
        let a_neg = CyclotomicRing::from_coefficients([-half_q_field; D]);
        let mut b_pos_peak = [-r; D];
        b_pos_peak[0] = r;
        let mut b_neg_peak = [r; D];
        b_neg_peak[0] = -r;

        // Four planes whose coeff 0 attains +B, -B, +B, -B respectively.
        let cases = [
            (a_pos, b_pos_peak, true),
            (a_pos, b_neg_peak, false),
            (a_neg, b_neg_peak, true),
            (a_neg, b_pos_peak, false),
        ];

        let planes: Vec<CyclotomicCrtNtt<i32, Q128_NUM_PRIMES, D>> = cases
            .iter()
            .map(|(a, b, _)| {
                let mut product = CyclotomicCrtNtt::zero();
                product.add_assign_pointwise_mul(
                    &CyclotomicCrtNtt::from_ring(a, &params),
                    &CyclotomicCrtNtt::from_centered_coefficients(b, &params),
                    &params,
                );
                product
            })
            .collect();

        let expected = cases
            .iter()
            .rev()
            .fold(CyclotomicRing::<F, D>::zero(), |acc, (a, b, _)| {
                acc.scale(&radix) + *a * CyclotomicRing::from_coefficients(b.map(F::from_i128))
            });

        let reconstructed = CyclotomicCrtNtt::radix_sum_to_ring::<F>(&planes, &params).unwrap();
        assert_eq!(reconstructed, expected);

        // Verify coeff 0 directly against the exact integer bound ±B = ±D * floor(q/2) * r.
        let bound_in_field = F::from_u64(D as u64) * half_q_field * F::from_u64(rhs_abs_bound);
        let expected_c0 = cases
            .iter()
            .rev()
            .fold(F::zero(), |acc, &(_, _, positive)| {
                acc * radix
                    + if positive {
                        bound_in_field
                    } else {
                        -bound_in_field
                    }
            });
        assert_eq!(reconstructed.coefficients()[0], expected_c0);
    }
}
