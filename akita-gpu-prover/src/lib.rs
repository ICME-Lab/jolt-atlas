//! Batched relations over Akita-committed multilinear columns.
pub use jolt_akita::AkitaField as Field;

use jolt_akita::{
    AkitaBackendFlavor, AkitaBatchProof, AkitaCommitment, AkitaNativeBatching,
    AkitaVerifierTranscript,
};
use jolt_field::{One, Ring, Zero};
use jolt_openings::{BatchOpeningScheme, EvaluationClaim, VerifierOpeningClaim};
use jolt_transcript::{Encoding, VerifierInit};
use sha3::{Digest, Sha3_256};

#[cfg(target_os = "macos")]
mod device;
#[cfg(target_os = "macos")]
pub use device::Prover;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const WORK_LIMIT: u64 = 512;
const ABSENT: u32 = u32::MAX;
const ADDRESS_BITS: usize = 4;

#[derive(Clone, Copy, Debug)]
pub struct Term {
    pub coefficient: Field,
    pub columns: [Option<u32>; 3],
}

#[derive(Clone, Copy)]
pub struct Relation<'a> {
    pub terms: &'a [Term],
    pub sum: Field,
}

pub struct Statement<'a> {
    pub context: [u8; 32],
    pub variables: u32,
    pub relations: &'a [Relation<'a>],
}

fn field(bytes: &[u8; 32]) -> Field {
    let lo = u64::from_le_bytes(bytes[..8].try_into().expect("eight bytes"));
    let hi = u64::from_le_bytes(bytes[8..16].try_into().expect("eight bytes"));
    let base = Field::from_u64(1 << 32);
    Field::from_u64(lo) + Field::from_u64(hi) * base * base
}

#[derive(Clone)]
struct Round {
    coefficients: [Field; 4],
    nonce: u64,
}

pub struct Proof {
    rounds: Vec<Round>,
    evaluations: Vec<Field>,
    opening: AkitaBatchProof,
}

impl Statement<'_> {
    fn validate(&self, columns: usize) -> Result<()> {
        if !(1..=30).contains(&self.variables)
            || columns == 0
            || columns > u32::MAX as usize
            || self.relations.is_empty()
            || self
                .relations
                .iter()
                .any(|relation| relation.terms.is_empty())
        {
            return Err("invalid relation dimensions".into());
        }
        let mut used = vec![false; columns];
        for term in self.relations.iter().flat_map(|relation| relation.terms) {
            for column in term.columns.into_iter().flatten() {
                *used
                    .get_mut(column as usize)
                    .ok_or("unknown relation column")? = true;
            }
        }
        if used.contains(&false) {
            return Err("unused committed relation column".into());
        }
        Ok(())
    }

    fn layout(&self) -> [u8; 32] {
        let mut digest = Sha3_256::new();
        digest.update(b"akita-gpu/segment/v2");
        digest.update(self.context);
        digest.update(self.variables.to_le_bytes());
        digest.update((self.relations.len() as u64).to_le_bytes());
        for relation in self.relations {
            digest.update((relation.terms.len() as u64).to_le_bytes());
            for term in relation.terms {
                digest.update(bytemuck::bytes_of(&term.coefficient));
                for column in term.columns {
                    digest.update(column.unwrap_or(ABSENT).to_le_bytes());
                }
            }
            digest.update(bytemuck::bytes_of(&relation.sum));
        }
        digest.finalize().into()
    }

    fn seed(&self, commitment: &AkitaCommitment) -> [u8; 32] {
        let mut digest = Sha3_256::new();
        digest.update(b"akita-gpu/sumcheck/v1");
        digest.update(self.layout());
        digest.update(commitment.encode());
        digest.finalize().into()
    }

    fn combine(&self, seed: &[u8; 32]) -> Result<(Field, Vec<Term>)> {
        let count = self
            .relations
            .iter()
            .try_fold(0usize, |n, relation| n.checked_add(relation.terms.len()))
            .filter(|&n| n <= u32::MAX as usize)
            .ok_or("too many segment terms")?;
        let mut terms = Vec::with_capacity(count);
        let mut sum = Field::zero();
        for (index, relation) in self.relations.iter().enumerate() {
            let mix = if index == 0 {
                Field::one()
            } else {
                let mut hash = Sha3_256::new();
                hash.update(b"akita-gpu/relation-mix/v1");
                hash.update(seed);
                hash.update((index as u64).to_le_bytes());
                field(&hash.finalize().into())
            };
            sum += mix * relation.sum;
            terms.extend(relation.terms.iter().map(|term| Term {
                coefficient: mix * term.coefficient,
                columns: term.columns,
            }));
        }
        Ok((sum, terms))
    }

    fn replay(
        &self,
        commitment: &AkitaCommitment,
        seed: [u8; 32],
        combined: (Field, &[Term]),
        rounds: &[Round],
        values: &[Field],
    ) -> Result<([u8; 32], Vec<Field>)> {
        if rounds.len() != self.variables as usize {
            return Err("wrong number of sumcheck rounds".into());
        }
        let mut state = seed;
        let (mut claim, terms) = combined;
        let mut point = Vec::with_capacity(rounds.len());
        for round in rounds {
            let [a, b, c, d] = round.coefficients;
            if a + a + b + c + d != claim || round.nonce >= WORK_LIMIT {
                return Err("invalid sumcheck round".into());
            }
            let mut hash = Sha3_256::new();
            hash.update(state);
            hash.update(bytemuck::cast_slice(&round.coefficients));
            hash.update(round.nonce.to_le_bytes());
            state = hash.finalize().into();
            if state[16] & 3 != 0 {
                return Err("invalid sumcheck proof of work".into());
            }
            let r = field(&state);
            claim = ((d * r + c) * r + b) * r + a;
            point.push(r);
        }
        let expected = terms.iter().fold(Field::zero(), |sum, term| {
            sum + term
                .columns
                .into_iter()
                .flatten()
                .fold(term.coefficient, |acc, column| {
                    acc * values[column as usize]
                })
        });
        if claim != expected {
            return Err("invalid sumcheck terminal evaluation".into());
        }
        if commitment.backend_flavor() == AkitaBackendFlavor::OneHot {
            if point.len() <= ADDRESS_BITS || commitment.one_hot_k() != 1 << ADDRESS_BITS {
                return Err("one-hot relation is missing its row axis".into());
            }
            point[..ADDRESS_BITS].reverse();
            point.rotate_left(ADDRESS_BITS);
        }
        Ok((state, point))
    }
}

fn claims(
    commitment: &AkitaCommitment,
    point: &[Field],
    values: &[Field],
) -> Vec<VerifierOpeningClaim<Field, AkitaCommitment>> {
    values
        .iter()
        .map(|&value| VerifierOpeningClaim {
            commitment: commitment.clone(),
            evaluation: EvaluationClaim::new(point.to_vec(), value),
        })
        .collect()
}

/// Verify the trusted relation and all terminal evaluations using the Akita verifier.
pub fn verify(
    setup: &jolt_akita::AkitaVerifierSetup,
    statement: &Statement<'_>,
    commitment: &AkitaCommitment,
    proof: &Proof,
) -> Result<()> {
    statement.validate(commitment.poly_count())?;
    if commitment.layout_digest() != statement.layout()
        || commitment.num_vars() != statement.variables as usize
        || commitment.poly_count() != proof.evaluations.len()
    {
        return Err("commitment does not match the relation".into());
    }
    let seed = statement.seed(commitment);
    let (sum, terms) = statement.combine(&seed)?;
    let (state, point) = statement.replay(
        commitment,
        seed,
        (sum, &terms),
        &proof.rounds,
        &proof.evaluations,
    )?;
    let mut channel = AkitaVerifierTranscript::init(&state, b"", &[]);
    AkitaNativeBatching::verify_batch(
        setup,
        &claims(commitment, &point, &proof.evaluations),
        &proof.opening,
        &mut channel,
    )?;
    Ok(())
}
