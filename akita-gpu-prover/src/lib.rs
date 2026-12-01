//! The segment-side evaluation reduction consumed by an Akita opening.

mod field;
mod hash;
mod setup;

#[cfg(target_os = "macos")]
pub mod metal;
#[cfg(target_os = "macos")]
mod transcript;

pub use field::{Field, MODULUS};
use hash::Sha3;
pub use setup::setup_prefix;

pub struct Request<'a> {
    pub column: usize,
    pub point: &'a [Field],
    pub value: Field,
}

/// The context binds the model request, segment or boundary, and its layout.
/// Points are in high-bit-first order.
pub struct Batch<'a> {
    pub context: [u8; 32],
    pub commitment: &'a [u8],
    pub columns: usize,
    pub variables: usize,
    pub requests: &'a [Request<'a>],
}

pub struct Round {
    pub coefficients: [Field; 3],
    pub nonce: u64,
}

pub struct Reduction<'a> {
    pub rounds: &'a [Round],
    pub evaluations: &'a [Field],
}

pub struct Opening<'a> {
    pub commitment: &'a [u8],
    pub session: [u8; 32],
    pub point: &'a [Field],
    pub evaluations: &'a [Field],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Round(usize),
    Terminal,
    Opening,
}

/// Verify the reduction and dispatch exactly one authentication of the
/// final evaluations at a common point. The callback verifies the PCS proof
/// with the supplied session, commitment, point and evaluations.
pub fn verify(
    batch: &Batch<'_>,
    reduction: &Reduction<'_>,
    authenticate: impl FnOnce(Opening<'_>) -> bool,
) -> Result<(), Error> {
    if batch.columns == 0
        || batch.commitment.is_empty()
        || batch.requests.is_empty()
        || reduction.rounds.len() != batch.variables
        || reduction.evaluations.len() != batch.columns
        || batch.requests.iter().any(|request| {
            request.column >= batch.columns || request.point.len() != batch.variables
        })
    {
        return Err(Error::Shape);
    }

    let seed = bind_batch(batch);
    let alpha = scalar(&digest(b"segment/mix/v1", &[&seed]));
    let mut claim = combine(batch.requests.iter().map(|request| request.value), alpha);
    let mut transcript = digest(b"segment/sumcheck/v1", &[&seed]);
    let mut point = Vec::with_capacity(batch.variables);
    for (index, round) in reduction.rounds.iter().enumerate() {
        let [a, b, c] = round.coefficients;
        transcript = round_digest(transcript, index, round);
        if a + a + b + c != claim || transcript[16] & 3 != 0 {
            return Err(Error::Round(index));
        }
        let r = scalar(&transcript);
        claim = a + r * (b + r * c);
        point.push(r);
    }

    let expected = combine(
        batch
            .requests
            .iter()
            .map(|request| reduction.evaluations[request.column] * equality(request.point, &point)),
        alpha,
    );
    if claim != expected {
        return Err(Error::Terminal);
    }

    let mut session = Sha3::default();
    session.write(b"segment/akita-opening/v1");
    session.write(&transcript);
    for &evaluation in reduction.evaluations {
        session.write(&evaluation.to_bytes());
    }
    if !authenticate(Opening {
        commitment: batch.commitment,
        session: session.finish(),
        point: &point,
        evaluations: reduction.evaluations,
    }) {
        return Err(Error::Opening);
    }
    Ok(())
}

fn bind_batch(batch: &Batch<'_>) -> [u8; 32] {
    let mut hash = Sha3::default();
    hash.write(b"segment/group-claims/v1");
    hash.write(&batch.context);
    hash.write(&(batch.commitment.len() as u64).to_le_bytes());
    hash.write(batch.commitment);
    for count in [batch.columns, batch.variables, batch.requests.len()] {
        hash.write(&(count as u64).to_le_bytes());
    }
    for request in batch.requests {
        hash.write(&(request.column as u64).to_le_bytes());
        for &value in request.point {
            hash.write(&value.to_bytes());
        }
        hash.write(&request.value.to_bytes());
    }
    hash.finish()
}

fn round_digest(state: [u8; 32], index: usize, round: &Round) -> [u8; 32] {
    let [a, b, c] = round.coefficients.map(Field::to_bytes);
    digest(
        b"segment/round/v1",
        &[
            &state,
            &(index as u64).to_le_bytes(),
            &a,
            &b,
            &c,
            &round.nonce.to_le_bytes(),
        ],
    )
}

fn digest(domain: &[u8], data: &[&[u8]]) -> [u8; 32] {
    let mut hash = Sha3::default();
    hash.write(domain);
    for value in data {
        hash.write(value);
    }
    hash.finish()
}

fn scalar(digest: &[u8; 32]) -> Field {
    Field::from_u128(u128::from_le_bytes(
        digest[..16].try_into().expect("16 bytes of the digest"),
    ))
}

fn combine(values: impl Iterator<Item = Field>, alpha: Field) -> Field {
    let mut power = Field::ONE;
    let mut sum = Field::ZERO;
    for value in values {
        sum = sum + power * value;
        power = power * alpha;
    }
    sum
}

fn equality(left: &[Field], right: &[Field]) -> Field {
    left.iter().zip(right).fold(Field::ONE, |acc, (&a, &b)| {
        acc * ((Field::ONE - a) * (Field::ONE - b) + a * b)
    })
}

#[cfg(test)]
#[path = "../tests/support/reduction.rs"]
mod tests;
