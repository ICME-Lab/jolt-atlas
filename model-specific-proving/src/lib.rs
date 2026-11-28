//! Fixed-point Transformer execution and Sumcheck proofs.
use bincode::Options;
use jolt_field::{CanonicalBytes, CanonicalEncoding, Field, One, Ring, Zero};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{
    single::{
        prove_single, verify_single, SingleFormat, SingleInstance, SingleReduction,
        SingleSumcheckProof,
    },
    ProveRounds, SumcheckError,
};
use jolt_transcript::{
    protocol_tag, prover_transcript, verifier_transcript, ChallengeSetSize, Encoding,
    FieldTranscript, Keccak, ProverState, ProverTranscript, Transcript, VerificationError,
    VerifierState, VerifierTranscript, MAX_CHALLENGE_BYTES, MAX_POW_BITS,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{
    borrow::Cow,
    collections::{HashMap, VecDeque},
    fs::File,
    io::{BufWriter, Read, Seek, SeekFrom, Take, Write},
    ops::Range,
    sync::{
        atomic::{AtomicBool, AtomicU8, Ordering},
        mpsc, Arc, OnceLock,
    },
};
use world_common::{shape::MIN_LOG_BITS, BitZParams, LinearClaim, Root, SecurityLevel};
use world_field::{gf128::smallest_generator, F128};

type Result<T, E = &'static str> = std::result::Result<T, E>;
type Writer = ProverState<Keccak>;
type Reader<'a> = VerifierState<'a, Keccak>;
type Digest = [u8; 32];
type Rounds = SingleSumcheckProof<F>;
type Evaluation = Claim<F>;

const MODULUS: u128 = (1 << 119) - 69;
const MASK: u128 = (1 << 119) - 1;
const WINDOW: usize = 4;
type Scalar = world_field::Fq<MODULUS>;

pub mod field;
pub mod models;
pub mod ops;
pub mod protocols;
pub mod tensor;
#[cfg(feature = "safetensors-weights")]
pub mod weights;

pub use field::*;
pub use models::*;
use ops::metal;
pub use ops::*;
pub use protocols::*;
pub(crate) use tensor::*;

#[cfg(test)]
mod tests;
