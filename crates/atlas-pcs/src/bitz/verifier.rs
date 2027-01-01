//! The BitZ verifier.
#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::unimplemented,
    clippy::todo,
    clippy::indexing_slicing
)]

use super::gf128::{Gf128, GENERATOR};
use super::integers::{add_mod, mul_mod, sample_prime, Wide, FP128_MODULUS};
use super::params::Params;
use super::proof::{bind_statement, eq_table, Commitment, Proof};
use super::{gkr, grinding, ligerito, ring_switch};
use atlas_algebra::field::fp128::Fp128;
use atlas_algebra::utils::errors::ProofVerifyError;
use atlas_transcript::Transcript;
use rayon::prelude::*;

fn rejected(what: &str) -> ProofVerifyError {
    ProofVerifyError::InvalidOpeningProof(format!("BitZ: {what}"))
}

/// Verifies that the committed bits satisfy
/// `Σ eq(row_point, row)·column_weights[column]·bit(row, column) = claim` in Fp128.
pub fn verify<T: Transcript>(
    commitment: &Commitment,
    row_point: &[Fp128],
    column_weights: &[Fp128],
    claim: &Fp128,
    proof: &Proof,
    params: &Params,
    transcript: &mut T,
) -> Result<(), ProofVerifyError> {
    if row_point.len() != params.log_rows {
        return Err(ProofVerifyError::InvalidInputLength(
            params.log_rows,
            row_point.len(),
        ));
    }
    let total_columns = 1usize << params.log_columns;
    if column_weights.is_empty() || column_weights.len() > total_columns {
        return Err(ProofVerifyError::InvalidInputLength(
            total_columns,
            column_weights.len(),
        ));
    }
    let lift =
        |table: &[Fp128]| -> Vec<u128> { table.iter().map(|x| x.to_canonical_u128()).collect() };
    let (row_lifts, column_lifts) = (lift(&eq_table(row_point)), lift(column_weights));

    // Round 1. The lifted claim of an honest prover is at most 2^n·(p − 1)²; it must reduce to
    // the claim modulo p.
    let top = FP128_MODULUS - 1;
    let bound = Wide::product((top, 0), top)
        .checked_shl(params.num_vars as u32)
        .ok_or_else(|| rejected("size"))?;
    if !proof.lifted_claim.le(&bound) {
        return Err(rejected("the lifted claim is out of range"));
    }
    if proof.lifted_claim.to_fp128() != *claim {
        return Err(rejected("the lifted claim does not reduce to the claim"));
    }
    bind_statement(
        commitment,
        row_point,
        column_weights,
        claim,
        params,
        transcript,
    );
    transcript.append_serializable(&proof.lifted_claim);
    grinding::verify(
        params.projection_pow_bits,
        proof.projection_nonce,
        transcript,
    )?;
    let prime = sample_prime(params.prime_low_bits, params.prime_high_bits, transcript)?;

    // Round 2. Each column sum is at most 2^log_rows·(q − 1), below the generator's order, and
    // the sums combine to the lifted claim modulo q.
    let nonzero_sums = proof
        .column_sums
        .decode_nonzero(column_lifts.len())
        .ok_or_else(|| ProofVerifyError::Malformed("BitZ: column sums encoding".into()))?;
    let sum_bound = (prime - 1)
        .checked_shl(params.log_rows as u32)
        .filter(|bound| bound >> params.log_rows == prime - 1)
        .ok_or_else(|| rejected("parameters"))?;
    if nonzero_sums.iter().any(|&(_, sum)| sum > sum_bound) {
        return Err(rejected("a column sum is out of range"));
    }
    let mut combined = 0u128;
    for &(col, sum) in &nonzero_sums {
        let lift = *column_lifts
            .get(col)
            .ok_or_else(|| ProofVerifyError::Malformed("BitZ: column index".into()))?;
        combined = add_mod(combined, mul_mod(sum % prime, lift % prime, prime), prime);
    }
    if combined != proof.lifted_claim.rem(prime) {
        return Err(rejected("the column sums do not combine to the claim"));
    }
    transcript.append_serializable(&proof.column_sums);

    // Phase 3. In the exponent of the generator, each nonzero column sum is a product over its
    // rows, and zero or trailing padding columns have product 1.
    let nonzero_outputs: Vec<(usize, Gf128)> = nonzero_sums
        .par_iter()
        .map(|&(col, sum)| (col, GENERATOR.pow(sum)))
        .collect();
    let mut outputs = vec![Gf128::ONE; total_columns];
    for (col, output) in nonzero_outputs {
        if let Some(slot) = outputs.get_mut(col) {
            *slot = output;
        }
    }
    let factors_plus_one: Vec<Gf128> = row_lifts
        .par_iter()
        .map(|&lift| GENERATOR.pow(lift % prime) + Gf128::ONE)
        .collect();
    let (bits_point, bits_value) = gkr::verify(
        &outputs,
        &factors_plus_one,
        &proof.grand_product,
        params.target_bits,
        transcript,
    )?;

    // Phase 4. The claim on the bits, against the packed commitment.
    let (reduced, weight) = ring_switch::reduce(
        &proof.ring_columns,
        &bits_point,
        bits_value,
        params.target_bits,
        transcript,
    )?;
    ligerito::verifier::verify(
        &commitment.root,
        reduced,
        |challenges| weight.tail(challenges),
        &proof.opening,
        &params.ligerito,
        transcript,
    )
}
