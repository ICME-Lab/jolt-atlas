//! Base-four digit zero check from Atlas's original digit range sumcheck, accelerated with
//! Dao–Thaler SVO/LUT16 on Round 0, LUT256 on Round 1 (delaying dense materialization to `N/4`),
//! hoisted `gamma`, and reduced-multiplication residual evaluation.

use super::*;
use allocative::Allocative;
use atlas_algebra::field::JoltField;
use atlas_algebra::poly::{
    dense::DensePolynomial,
    multilinear::{BindingOrder, MultilinearPolynomial, PolynomialBinding},
    split_eq::GruenSplitEqPolynomial,
    univariate::UnivariatePoly,
};
use atlas_claims::SymbolicSumcheck;
use atlas_sumcheck::{
    engine::{prover::round_check_failed, prover::ProveRounds, SumcheckError},
    relation::{prover::RelationWitness, RelationChallenge, RelationSetup},
};
use common::parallel::par_enabled;
use num_traits::Zero;
use rayon::prelude::*;

/// Integer LUT for Round 0 over valid base-4 pairs `(d0, d1) ∈ {0..4}^2`:
/// `(r(2*d1 - d0), r(3*d1 - 2*d0), (d1 - d0)^4)`, where `r(v) = v(v-1)(v-2)(v-3)`.
/// Note `r(d1) == 0` identically for `d1 ∈ {0..4}`, and all entries are `0` when `d0 == d1`.
const ROUND0_LUT: [[u16; 3]; 16] = {
    let mut table = [[0u16; 3]; 16];
    let mut d0 = 0i32;
    while d0 < 4 {
        let mut d1 = 0i32;
        while d1 < 4 {
            let diff = d1 - d0;
            let v2 = d1 + diff;
            let v3 = v2 + diff;
            let r2 = v2 * (v2 - 1) * (v2 - 2) * (v2 - 3);
            let r3 = v3 * (v3 - 1) * (v3 - 2) * (v3 - 3);
            let d4 = diff * diff * diff * diff;
            table[(d0 as usize) * 4 + (d1 as usize)] = [r2 as u16, r3 as u16, d4 as u16];
            d1 += 1;
        }
        d0 += 1;
    }
    table
};

#[derive(Allocative)]
enum DigitState<F: JoltField> {
    /// Raw valid base-4 `u8` columns before Round 0 (not yet bound).
    U8Round0(Vec<Vec<u8>>),
    /// Raw valid base-4 `u8` columns after Round 0 (bound implicitly by `r0`; every pair maps
    /// to one of 16 values in `vals`).
    U8Round1 { columns: Vec<Vec<u8>>, r0: F },
    /// Standard bound multilinear polynomials (starting at `N / 4` after Round 1, or from Round 0
    /// for non-`u8` / out-of-range witnesses).
    Dense(Vec<MultilinearPolynomial<F>>),
}

#[derive(Allocative)]
pub struct DigitRangeProver<F: JoltField> {
    #[allocative(skip)]
    check: CoefficientCheck,
    #[allocative(skip)]
    setup: RelationSetup<F>,
    #[allocative(skip)]
    eq: GruenSplitEqPolynomial<F>,
    state: DigitState<F>,
    weights: Vec<F>,
}

impl<F: JoltField> DigitRangeProver<F> {
    /// Build the base-four check over the original dense digit columns.
    pub fn new(
        check: CoefficientCheck,
        setup: RelationSetup<F>,
        digits: Vec<MultilinearPolynomial<F>>,
    ) -> Result<Self, ProofVerifyError> {
        if check.one_hot_address_vars().is_some()
            || setup.incoming_point.len() != check.rounds()
            || digits.len() != check.polynomials().len()
            || digits.iter().any(|poly| {
                matches!(poly, MultilinearPolynomial::OneHot(_))
                    || poly.get_num_vars() != check.rounds()
                    || poly.is_bound()
            })
        {
            return Err(invalid("wrong digit witness shape for range check"));
        }
        let eq = GruenSplitEqPolynomial::new(&setup.incoming_point, BindingOrder::LowToHigh);
        let weights = (0..digits.len())
            .map(|i| setup.challenge(&RelationChallenge::Batching(i)))
            .collect();
        let all_valid_u8 = check.rounds() >= 2
            && digits.iter().all(|poly| match poly {
                MultilinearPolynomial::U8Scalars(s) => s.coeffs.iter().all(|&d| d < 4),
                _ => false,
            });
        let state = if all_valid_u8 {
            let cols = digits
                .into_iter()
                .map(|poly| match poly {
                    MultilinearPolynomial::U8Scalars(s) => s.coeffs,
                    _ => unreachable!(),
                })
                .collect();
            DigitState::U8Round0(cols)
        } else {
            DigitState::Dense(digits)
        };
        Ok(Self {
            check,
            setup,
            eq,
            state,
            weights,
        })
    }

    fn bind(&mut self, challenge: F) {
        self.eq.bind(challenge);
        match &mut self.state {
            DigitState::U8Round0(cols) => {
                let columns = std::mem::take(cols);
                self.state = DigitState::U8Round1 {
                    columns,
                    r0: challenge,
                };
            }
            DigitState::U8Round1 { columns, r0 } => {
                let r0 = *r0;
                let vals = round1_values(r0);
                let mut bind_lut = [F::zero(); 256];
                for c0 in 0..16 {
                    let v0 = vals[c0];
                    for c1 in 0..16 {
                        bind_lut[c0 * 16 + c1] = v0 + challenge * (vals[c1] - v0);
                    }
                }
                let cols = std::mem::take(columns);
                let dense: Vec<MultilinearPolynomial<F>> = cols
                    .into_par_iter()
                    .map(|col| {
                        let quarter = col.len() / 4;
                        let bound: Vec<F> = if quarter >= 4096 {
                            (0..quarter)
                                .into_par_iter()
                                .map(|i| {
                                    let o = 4 * i;
                                    let c0 = ((col[o] as usize) << 2) | (col[o + 1] as usize);
                                    let c1 = ((col[o + 2] as usize) << 2) | (col[o + 3] as usize);
                                    bind_lut[(c0 << 4) | c1]
                                })
                                .collect()
                        } else {
                            (0..quarter)
                                .map(|i| {
                                    let o = 4 * i;
                                    let c0 = ((col[o] as usize) << 2) | (col[o + 1] as usize);
                                    let c1 = ((col[o + 2] as usize) << 2) | (col[o + 3] as usize);
                                    bind_lut[(c0 << 4) | c1]
                                })
                                .collect()
                        };
                        MultilinearPolynomial::LargeScalars(DensePolynomial::new(bound))
                    })
                    .collect();
                self.state = DigitState::Dense(dense);
            }
            DigitState::Dense(digits) => {
                let challenge_field = F::challenge_from_field(challenge);
                digits
                    .par_iter_mut()
                    .with_min_len(par_enabled())
                    .for_each(|poly| {
                        poly.bind_parallel(challenge_field, BindingOrder::LowToHigh);
                    });
            }
        }
    }

    /// `v(v-1)(v-2)(v-3) = t(t + 2)` where `t = v(v - 3)` (2 field multiplications instead of 3).
    #[inline(always)]
    fn residual(value: F) -> F {
        let t = value * (value - F::from_u64(3));
        t * (t + F::from_u64(2))
    }

    fn prove_round0_u8(&self, cols: &[Vec<u8>], previous_claim: F) -> Result<UnivariatePoly<F>, F> {
        let e_out = self.eq.e_out_current();
        let e_in = self.eq.e_in_current();
        let in_len = e_in.len();
        let in_bits = in_len.trailing_zeros() as usize;

        let totals: [F; 4] = cols
            .par_iter()
            .zip(self.weights.par_iter())
            .map(|(evals, &gamma)| {
                let [s2, s3, s4] = e_out
                    .par_iter()
                    .enumerate()
                    .fold(
                        || [F::UnreducedProductAccum::zero(); 3],
                        |mut outer, (x_out, &e_out_val)| {
                            let base = (x_out << in_bits) << 1;
                            let slice = &evals[base..base + (in_len << 1)];
                            let mut in2 = F::UnreducedMulU64::zero();
                            let mut in3 = F::UnreducedMulU64::zero();
                            let mut in4 = F::UnreducedMulU64::zero();
                            for (x_in, &e_in_val) in e_in.iter().enumerate() {
                                let d0 = slice[2 * x_in];
                                let d1 = slice[2 * x_in + 1];
                                if d0 == d1 {
                                    continue;
                                }
                                let [r2, r3, d4] = ROUND0_LUT[(d0 as usize) * 4 + (d1 as usize)];
                                if r2 != 0 {
                                    in2 += e_in_val.mul_u64_unreduced(u64::from(r2));
                                }
                                if r3 != 0 {
                                    in3 += e_in_val.mul_u64_unreduced(u64::from(r3));
                                }
                                in4 += e_in_val.mul_u64_unreduced(u64::from(d4));
                            }
                            outer[0] += e_out_val.mul_to_product_accum(F::reduce_mul_u64(in2));
                            outer[1] += e_out_val.mul_to_product_accum(F::reduce_mul_u64(in3));
                            outer[2] += e_out_val.mul_to_product_accum(F::reduce_mul_u64(in4));
                            outer
                        },
                    )
                    .reduce(
                        || [F::UnreducedProductAccum::zero(); 3],
                        |mut a, b| {
                            a[0] += b[0];
                            a[1] += b[1];
                            a[2] += b[2];
                            a
                        },
                    )
                    .map(F::reduce_product_accum);
                [F::zero(), gamma * s2, gamma * s3, gamma * s4]
            })
            .reduce(
                || [F::zero(); 4],
                |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]],
            );

        self.eq
            .gruen_poly_from_evals(&totals, previous_claim, F::zero)
    }

    fn prove_round1_u8(
        &self,
        cols: &[Vec<u8>],
        r0: F,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, F> {
        let vals = round1_values(r0);
        let mut r1_lut = [F::zero(); 16];
        for c in 0..16 {
            r1_lut[c] = Self::residual(vals[c]);
        }
        let mut r2_lut = [F::zero(); 256];
        let mut r3_lut = [F::zero(); 256];
        let mut d4_lut = [F::zero(); 256];
        for c0 in 0..16 {
            let v0 = vals[c0];
            for c1 in 0..16 {
                let v1 = vals[c1];
                let delta = v1 - v0;
                let v2 = v1 + delta;
                let v3 = v2 + delta;
                let idx = (c0 << 4) | c1;
                r2_lut[idx] = Self::residual(v2);
                r3_lut[idx] = Self::residual(v3);
                d4_lut[idx] = delta.square().square();
            }
        }

        let e_out = self.eq.e_out_current();
        let e_in = self.eq.e_in_current();
        let in_len = e_in.len();
        let in_bits = in_len.trailing_zeros() as usize;

        let totals: [F; 4] = cols
            .par_iter()
            .zip(self.weights.par_iter())
            .map(|(evals, &gamma)| {
                let [s1, s2, s3, s4] = e_out
                    .par_iter()
                    .enumerate()
                    .fold(
                        || [F::UnreducedProductAccum::zero(); 4],
                        |mut outer, (x_out, &e_out_val)| {
                            let base = (x_out << in_bits) << 2;
                            let slice = &evals[base..base + (in_len << 2)];
                            let mut in1 = F::UnreducedProductAccum::zero();
                            let mut in2 = F::UnreducedProductAccum::zero();
                            let mut in3 = F::UnreducedProductAccum::zero();
                            let mut in4 = F::UnreducedProductAccum::zero();
                            for (x_in, &e_in_val) in e_in.iter().enumerate() {
                                let o = 4 * x_in;
                                let d0 = slice[o];
                                let d1 = slice[o + 1];
                                let d2 = slice[o + 2];
                                let d3 = slice[o + 3];
                                if d0 == d1 && d1 == d2 && d2 == d3 {
                                    continue;
                                }
                                let c0 = ((d0 as usize) << 2) | (d1 as usize);
                                let c1 = ((d2 as usize) << 2) | (d3 as usize);
                                let idx = (c0 << 4) | c1;
                                if d2 != d3 {
                                    in1 += e_in_val.mul_to_product_accum(r1_lut[c1]);
                                }
                                in2 += e_in_val.mul_to_product_accum(r2_lut[idx]);
                                in3 += e_in_val.mul_to_product_accum(r3_lut[idx]);
                                if c0 != c1 {
                                    in4 += e_in_val.mul_to_product_accum(d4_lut[idx]);
                                }
                            }
                            outer[0] +=
                                e_out_val.mul_to_product_accum(F::reduce_product_accum(in1));
                            outer[1] +=
                                e_out_val.mul_to_product_accum(F::reduce_product_accum(in2));
                            outer[2] +=
                                e_out_val.mul_to_product_accum(F::reduce_product_accum(in3));
                            outer[3] +=
                                e_out_val.mul_to_product_accum(F::reduce_product_accum(in4));
                            outer
                        },
                    )
                    .reduce(
                        || [F::UnreducedProductAccum::zero(); 4],
                        |mut a, b| {
                            for k in 0..4 {
                                a[k] += b[k];
                            }
                            a
                        },
                    )
                    .map(F::reduce_product_accum);
                [gamma * s1, gamma * s2, gamma * s3, gamma * s4]
            })
            .reduce(
                || [F::zero(); 4],
                |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]],
            );

        self.eq.gruen_poly_from_evals(&totals, previous_claim, || {
            cols.iter()
                .zip(&self.weights)
                .map(|(evals, &gamma)| {
                    let mut sum = F::zero();
                    for (x_out, &e_out_val) in e_out.iter().enumerate() {
                        let base = (x_out << in_bits) << 2;
                        let mut inner = F::zero();
                        for (x_in, &e_in_val) in e_in.iter().enumerate() {
                            let o = base + 4 * x_in;
                            let c0 = ((evals[o] as usize) << 2) | (evals[o + 1] as usize);
                            inner += e_in_val * r1_lut[c0];
                        }
                        sum += e_out_val * inner;
                    }
                    gamma * sum
                })
                .sum()
        })
    }

    fn prove_round_dense(
        &self,
        digits: &[MultilinearPolynomial<F>],
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, F> {
        let e_out = self.eq.e_out_current();
        let e_in = self.eq.e_in_current();
        let in_len = e_in.len();
        let in_bits = in_len.trailing_zeros() as usize;

        let totals: [F; 4] = digits
            .par_iter()
            .zip(self.weights.par_iter())
            .map(|(digit, &gamma)| {
                let [s1, s2, s3, s4] = e_out
                    .par_iter()
                    .enumerate()
                    .fold(
                        || [F::UnreducedProductAccum::zero(); 4],
                        |mut outer, (x_out, &e_out_val)| {
                            let base = x_out << in_bits;
                            let mut in1 = F::UnreducedProductAccum::zero();
                            let mut in2 = F::UnreducedProductAccum::zero();
                            let mut in3 = F::UnreducedProductAccum::zero();
                            let mut in4 = F::UnreducedProductAccum::zero();
                            for (x_in, &e_in_val) in e_in.iter().enumerate() {
                                let idx = base | x_in;
                                let low = digit.get_bound_coeff(2 * idx);
                                let v1 = digit.get_bound_coeff(2 * idx + 1);
                                let delta = v1 - low;
                                let v2 = v1 + delta;
                                let v3 = v2 + delta;
                                in1 += e_in_val.mul_to_product_accum(Self::residual(v1));
                                in2 += e_in_val.mul_to_product_accum(Self::residual(v2));
                                in3 += e_in_val.mul_to_product_accum(Self::residual(v3));
                                in4 += e_in_val.mul_to_product_accum(delta.square().square());
                            }
                            outer[0] +=
                                e_out_val.mul_to_product_accum(F::reduce_product_accum(in1));
                            outer[1] +=
                                e_out_val.mul_to_product_accum(F::reduce_product_accum(in2));
                            outer[2] +=
                                e_out_val.mul_to_product_accum(F::reduce_product_accum(in3));
                            outer[3] +=
                                e_out_val.mul_to_product_accum(F::reduce_product_accum(in4));
                            outer
                        },
                    )
                    .reduce(
                        || [F::UnreducedProductAccum::zero(); 4],
                        |mut a, b| {
                            for k in 0..4 {
                                a[k] += b[k];
                            }
                            a
                        },
                    )
                    .map(F::reduce_product_accum);
                [gamma * s1, gamma * s2, gamma * s3, gamma * s4]
            })
            .reduce(
                || [F::zero(); 4],
                |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]],
            );

        self.eq.gruen_poly_from_evals(&totals, previous_claim, || {
            digits
                .iter()
                .zip(&self.weights)
                .map(|(digit, &gamma)| {
                    let mut sum = F::zero();
                    for (x_out, &e_out_val) in e_out.iter().enumerate() {
                        let base = x_out << in_bits;
                        let mut inner = F::zero();
                        for (x_in, &e_in_val) in e_in.iter().enumerate() {
                            let idx = base | x_in;
                            inner += e_in_val * Self::residual(digit.get_bound_coeff(2 * idx));
                        }
                        sum += e_out_val * inner;
                    }
                    gamma * sum
                })
                .sum()
        })
    }
}

fn round1_values<F: JoltField>(r0: F) -> [F; 16] {
    let mut vals = [F::zero(); 16];
    for d0 in 0..4u64 {
        let f0 = F::from_u64(d0);
        for d1 in 0..4u64 {
            let f1 = F::from_u64(d1);
            vals[((d0 as usize) << 2) | (d1 as usize)] = f0 + r0 * (f1 - f0);
        }
    }
    vals
}

impl<F: JoltField> ProveRounds<F> for DigitRangeProver<F> {
    fn num_rounds(&self) -> usize {
        self.check.rounds()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        if let Some(challenge) = bind {
            self.bind(challenge);
        }
        match &self.state {
            DigitState::U8Round0(cols) => self
                .prove_round0_u8(cols, previous_claim)
                .map_err(round_check_failed(round, previous_claim)),
            DigitState::U8Round1 { columns, r0 } => self
                .prove_round1_u8(columns, *r0, previous_claim)
                .map_err(round_check_failed(round, previous_claim)),
            DigitState::Dense(digits) => self
                .prove_round_dense(digits, previous_claim)
                .map_err(round_check_failed(round, previous_claim)),
        }
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckError<F>> {
        self.bind(bind);
        Ok(())
    }
}

impl<F: JoltField> RelationWitness<F> for DigitRangeProver<F> {
    type Relation = CoefficientCheck;

    fn relation(&self) -> &Self::Relation {
        &self.check
    }

    fn setup(&self) -> &RelationSetup<F> {
        &self.setup
    }

    fn produced_claims(&self) -> Vec<F> {
        let DigitState::Dense(digits) = &self.state else {
            unreachable!("DigitRangeProver ends in dense state");
        };
        digits.iter().map(PolynomialBinding::final_claim).collect()
    }
}
