//! First Q projection relation for public token embeddings and public weights.
use crate::{Checkpoint, Result, SCALE};
use jolt_akita::{
    AkitaBatchProof, AkitaCommitment, AkitaField as F, AkitaNativeBatching, AkitaProverSetup,
    AkitaScheduleArtifacts, AkitaScheme, AkitaSetupParams, AkitaVerifierSetup,
    AkitaVerifierTranscript,
};
use jolt_field::{One, Ring, Zero};
use jolt_openings::{BatchOpeningScheme, CommitmentScheme, EvaluationClaim, VerifierOpeningClaim};
use jolt_transcript::{protocol_tag, Encoding, FieldTranscript, VerifierInit};
use sha3::{Digest, Sha3_256};
use std::sync::Arc;

pub struct Query<'a> {
    model: &'a Checkpoint,
    tokens: &'a [u32],
}

/// Authenticates the field identity for one projection. Exact integer
/// rounding also needs the segment range and tie constraints.
pub struct ProjectionProof {
    commitment: AkitaCommitment,
    quotient: F,
    remainder: F,
    opening: AkitaBatchProof,
}

impl<'a> Query<'a> {
    pub fn new(model: &'a Checkpoint, tokens: &'a [u32]) -> Result<Self> {
        let c = &model.config;
        if tokens.is_empty()
            || tokens.len() > c.max_position_embeddings.min(4096)
            || tokens.iter().any(|&token| token as usize >= c.vocab_size)
        {
            return Err("invalid query tokens".into());
        }
        Ok(Self { model, tokens })
    }

    fn width(&self) -> usize {
        self.model.config.head_dim * self.model.config.num_attention_heads
    }

    fn dimensions(&self) -> (usize, usize, usize) {
        let t = self.tokens.len().next_power_of_two().trailing_zeros() as usize;
        let q = self.width().next_power_of_two().trailing_zeros() as usize;
        (t, q, (t + q).max(14))
    }

    pub fn setup(
        &self,
        artifacts: Arc<AkitaScheduleArtifacts>,
    ) -> Result<(AkitaProverSetup, AkitaVerifierSetup)> {
        let (_, _, n) = self.dimensions();
        Ok(AkitaScheme::setup(AkitaSetupParams::dense_only(
            n,
            2,
            self.statement(),
            artifacts,
        ))?)
    }

    fn statement(&self) -> [u8; 32] {
        let mut hash = Sha3_256::new();
        hash.update(b"qwen3-first-query-q14/v1");
        let c = &self.model.config;
        for n in [c.hidden_size, self.width(), self.tokens.len()] {
            hash.update((n as u64).to_le_bytes());
        }
        hash.update(c.rms_norm_eps.to_le_bytes());
        let layer = &self.model.layers[0];
        for value in layer.input_norm.iter().chain(&layer.q) {
            hash.update(value.to_le_bytes());
        }
        for &token in self.tokens {
            hash.update(token.to_le_bytes());
            let start = token as usize * c.hidden_size;
            for value in &self.model.embedding[start..start + c.hidden_size] {
                hash.update(value.to_le_bytes());
            }
        }
        hash.finalize().into()
    }

    /// Contract public weights over features and public normalized inputs over
    /// tokens independently. The verifier never builds the projection matrix.
    fn evaluation(&self, point: &[F]) -> F {
        let (t, f, n) = self.dimensions();
        let h = self.model.config.hidden_size;
        let layer = &self.model.layers[0];
        let token_weights = equality(&point[n - t..]);
        let feature_weights = equality(&point[n - t - f..n - t]);
        let prefix = point[..n - t - f]
            .iter()
            .fold(F::one(), |acc, &r| acc * (F::one() - r));
        let epsilon = (self.model.config.rms_norm_eps * f64::from(SCALE).powi(2))
            .round()
            .max(1.) as u64;

        let mut x = vec![F::zero(); h];
        for (&token, weight) in self.tokens.iter().zip(token_weights) {
            let start = token as usize * h;
            let row = &self.model.embedding[start..start + h];
            let squares: u64 = row.iter().map(|&v| i64::from(v).pow(2) as u64).sum();
            let divisor = ((squares + h as u64 / 2) / h as u64 + epsilon)
                .isqrt()
                .max(1);
            for ((dst, &value), &weight_q14) in x.iter_mut().zip(row).zip(&layer.input_norm) {
                let raw = i64::from(value) * i64::from(weight_q14);
                let q = (raw.unsigned_abs() + divisor / 2) / divisor;
                *dst += weight * F::from_i64(raw.signum() * q as i64);
            }
        }
        let mut w = vec![F::zero(); h];
        for (row, coefficient) in layer.q.chunks_exact(h).zip(feature_weights) {
            for (dst, &value) in w.iter_mut().zip(row) {
                *dst += coefficient * F::from_i64(i64::from(value));
            }
        }
        prefix * x.into_iter().zip(w).map(|(a, b)| a * b).sum::<F>()
    }

    pub fn verify(&self, setup: &AkitaVerifierSetup, proof: &ProjectionProof) -> Result<()> {
        let statement = self.statement();
        let (_, _, n) = self.dimensions();
        if proof.commitment.layout_digest() != statement
            || proof.commitment.poly_count() != 2
            || proof.commitment.num_vars() != n
        {
            return Err("projection commitment does not match the public query".into());
        }
        let mut channel = AkitaVerifierTranscript::init(&session(), &statement, &[]);
        challenge_commitment(&mut channel, &proof.commitment);
        let point = channel.challenge_vector(n)?;
        if proof.quotient * F::from_u64(SCALE as u64) + proof.remainder != self.evaluation(&point) {
            return Err("projection identity failed".into());
        }
        Ok(AkitaNativeBatching::verify_batch(
            setup,
            &openings(&proof.commitment, &point, [proof.quotient, proof.remainder]),
            &proof.opening,
            &mut channel,
        )?)
    }
}

fn session() -> [u8; 32] {
    protocol_tag(b"qwen3-segment/query/v1")
}

fn challenge_commitment(channel: &mut impl FieldTranscript<F>, root: &AkitaCommitment) {
    use jolt_transcript::BytesMsg;
    channel.append(&BytesMsg(root.encode().as_ref()));
}

fn equality(point: &[F]) -> Vec<F> {
    let mut w = vec![F::one()];
    for &r in point {
        w = w
            .into_iter()
            .flat_map(|value| [value * (F::one() - r), value * r])
            .collect();
    }
    w
}

fn openings(
    root: &AkitaCommitment,
    point: &[F],
    values: [F; 2],
) -> Vec<VerifierOpeningClaim<F, AkitaCommitment>> {
    values
        .into_iter()
        .map(|value| VerifierOpeningClaim {
            commitment: root.clone(),
            evaluation: EvaluationClaim::new(point.to_vec(), value),
        })
        .collect()
}

#[cfg(target_os = "macos")]
mod prover;
#[cfg(target_os = "macos")]
pub use prover::QueryProver;

#[cfg(all(test, target_os = "macos"))]
#[path = "../tests/support/projection.rs"]
mod tests;
