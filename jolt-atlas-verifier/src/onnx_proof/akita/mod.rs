//! CPU verification of Atlas model proofs with direct `AtlasSigned2` Akita commitments.

mod plan;
mod wire;
pub use plan::{
    base4_shift_constant, collect_group_openings, eq_bits_mle, rho_powers, AlignedSubcube,
    CommitmentGroup, CommitmentPlan, PackedClaimKind, PackedGroupOpeningVerifier,
    PackedOpeningClaim, PackedSegment, SegmentEncoding, SuperBooleanityVerifier,
    SuperSigned2RangeVerifier, WitnessShape, I32_BASE4_OFFSET,
};
use wire::{decode_commitment, decode_opening_proof};

use super::{
    append_inputs_to_transcript, append_model_tensors, schedule::Schedule, verifier, ONNXProof,
    Verifier,
};
use crate::node_view::check_model_shape;
use atlas_algebra::{
    field::akita::AkitaField,
    serialize::{Canonical, Error},
    utils::errors::ProofVerifyError,
};
use atlas_pcs::akita::{
    schedule_artifacts, verify_openings, AkitaScheduleArtifacts, OpeningVerification,
};
use atlas_sumcheck::{
    opening_proof::SumcheckId,
    relation::{low_to_high_point, verify_relation_batch, DynRelationVerifier},
};
use atlas_trace::{trace::ModelExecutionIO, Model};
use atlas_transcript::{Blake2bVerifier, Transcript, VerifyingTranscript};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

/// Domain separator for the Atlas transcript in Akita CPU proofs.
const TRANSCRIPT_TAG: &[u8] = b"Atlas/Akita/CPU/v2";
/// Domain separator for an individual Akita opening.
pub const OPENING_TAG: &[u8] = b"Atlas/Akita/opening/v2";

/// Public output openings use a consumer index outside the model graph.
pub const OUTPUT_SUMCHECK: SumcheckId = SumcheckId::NodeExecution(usize::MAX);

type WitnessShapes = BTreeMap<common::CommittedPoly, WitnessShape>;

/// Public preprocessing for repeated Akita proofs of the same model.
pub struct Preprocessing<'a> {
    model: &'a Model,
    model_hash: blake3::Hash,
    schedule: Schedule<AkitaField>,
    artifacts: Arc<AkitaScheduleArtifacts>,
    static_plan: Option<Arc<CommitmentPlan>>,
    plans: Mutex<BTreeMap<WitnessShapes, Arc<CommitmentPlan>>>,
}

impl<'a> Preprocessing<'a> {
    /// Load the bundled catalog, compile the verification schedule, and pre-build the
    /// static commitment plan and Akita verifier setups once.
    pub fn new(model: &'a Model) -> Result<Self, ProofVerifyError> {
        let preprocessing = Self::new_unwarmed(model)?;
        if let Some(plan) = &preprocessing.static_plan {
            for group in &plan.groups {
                group.verifier_setup()?;
            }
        }
        Ok(preprocessing)
    }

    /// Build the preprocessing and static commitment plan without yet expanding the Akita
    /// verifier setup matrices (used by `ProverPreprocessing::new`, which obtains both prover
    /// and verifier setups in one `AkitaScheme::setup` pass).
    pub fn new_unwarmed(model: &'a Model) -> Result<Self, ProofVerifyError> {
        check_akita_model(model)?;
        let mut model_hash = blake3::Hasher::new();
        bincode::serde::encode_into_std_write(model, &mut model_hash, bincode::config::standard())
            .map_err(opening_error)?;
        let schedule = Schedule::compile(model)?;
        let artifacts = schedule_artifacts().map_err(opening_error)?;
        let mut plans = BTreeMap::new();
        let static_plan = match WitnessShape::static_shapes(model, &schedule).and_then(|shapes| {
            Ok((
                shapes.clone(),
                Arc::new(CommitmentPlan::new(&shapes, artifacts.clone())?),
            ))
        }) {
            Ok((shapes, plan)) => {
                plans.insert(shapes, plan.clone());
                Some(plan)
            }
            Err(_) => None,
        };
        Ok(Self {
            model,
            model_hash: model_hash.finalize(),
            schedule,
            artifacts,
            static_plan,
            plans: Mutex::new(plans),
        })
    }

    /// The precomputed static commitment plan for this model, if available.
    pub fn static_plan(&self) -> Option<Arc<CommitmentPlan>> {
        self.static_plan.clone()
    }

    /// The model bound to this preprocessing.
    pub fn model(&self) -> &Model {
        self.model
    }

    /// The compiled model schedule.
    pub fn schedule(&self) -> &Schedule<AkitaField> {
        &self.schedule
    }

    /// Bind the model and public IO before absorbing any commitments.
    pub fn bind_statement(&self, io: &ModelExecutionIO, transcript: &mut impl Transcript) {
        transcript.append_message(TRANSCRIPT_TAG);
        transcript.append_bytes(self.model_hash.as_bytes());
        append_inputs_to_transcript(transcript, io);
        append_model_tensors(
            transcript,
            b"model_outputs",
            &io.output_indices,
            &io.outputs,
        );
    }

    /// Reuse the commitment plan for an observed set of original witness shapes.
    pub fn commitment_plan(
        &self,
        shapes: WitnessShapes,
    ) -> Result<Arc<CommitmentPlan>, ProofVerifyError> {
        let mut plans = self.plans.lock().map_err(opening_error)?;
        if let Some(plan) = plans.get(&shapes) {
            return Ok(plan.clone());
        }
        let plan = Arc::new(CommitmentPlan::new(&shapes, self.artifacts.clone())?);
        plans.insert(shapes, plan.clone());
        Ok(plan)
    }

    /// Verify using this model's preprocessing and cached public setups.
    pub fn verify(&self, proof: &ONNXProof, io: &ModelExecutionIO) -> Result<(), ProofVerifyError> {
        verify_preprocessed(proof, self, io)
    }
}

/// Bind an Akita opening transcript to the current state of the Atlas transcript.
pub fn opening_seed(transcript: &mut impl Transcript) -> [u8; 32] {
    let mut seed = [0; 32];
    for chunk in seed.as_chunks_mut::<16>().0 {
        chunk.copy_from_slice(&transcript.challenge_u128().to_le_bytes());
    }
    seed
}

/// Convert an Akita or proof transport error at the opening boundary.
pub fn opening_error(error: impl std::fmt::Display) -> ProofVerifyError {
    ProofVerifyError::InvalidOpeningProof(error.to_string())
}

/// A byte message whose outer Atlas transcript frame carries its length.
pub struct AkitaMessage(pub Vec<u8>);

impl Canonical for AkitaMessage {
    fn encode<W: std::io::Write>(&self, mut writer: W) -> Result<(), Error> {
        writer.write_all(&self.0)?;
        Ok(())
    }

    fn encoded_len(&self) -> usize {
        self.0.len()
    }

    fn decode<R: std::io::Read>(mut reader: R) -> Result<Self, Error> {
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes)?;
        Ok(Self(bytes))
    }
}

/// Validate the model entry point shared by the Akita prover and verifier.
pub fn check_akita_model(model: &Model) -> Result<(), ProofVerifyError> {
    check_model_shape(model)?;
    if model.outputs().is_empty() {
        return Err(ProofVerifyError::Malformed(
            "the model has no output".into(),
        ));
    }
    Ok(())
}

/// Verify an Akita CPU proof of a model execution without executing the model.
pub fn verify(
    proof: &ONNXProof,
    model: &Model,
    io: &ModelExecutionIO,
) -> Result<(), ProofVerifyError> {
    Preprocessing::new(model)?.verify(proof, io)
}

fn verify_preprocessed(
    proof: &ONNXProof,
    preprocessing: &Preprocessing<'_>,
    io: &ModelExecutionIO,
) -> Result<(), ProofVerifyError> {
    let model = preprocessing.model();
    let schedule = preprocessing.schedule();
    verifier::check_io_shape(model, io)?;
    let mut verifier = Verifier::<AkitaField, Blake2bVerifier>::new(io, &proof.0);
    preprocessing.bind_statement(io, &mut verifier.transcript);
    let AkitaMessage(commitment_bytes) = verifier.transcript.read_serializable()?;

    let mut checked = BTreeMap::new();
    for (position, (&index, output)) in io.output_indices.iter().zip(&io.outputs).enumerate() {
        if let Some(first) = checked.insert(index, output.data()) {
            if first != output.data() {
                return Err(ProofVerifyError::Malformed(
                    "public tensors for the same output node differ".into(),
                ));
            }
        } else {
            verifier::verify_output_claim_at(
                model,
                &mut verifier,
                index,
                position,
                OUTPUT_SUMCHECK,
            )?;
        }
    }
    verifier.run(schedule)?;

    let mut arities = BTreeMap::new();
    for (id, (point, _)) in verifier.accumulator.openings() {
        if let Some(poly) = id.committed_poly() {
            if arities
                .insert(poly, point.r.len())
                .is_some_and(|n| n != point.r.len())
            {
                return Err(opening_error("inconsistent original commitment arity"));
            }
        }
    }
    if !arities.keys().copied().eq(schedule.committed()) {
        return Err(opening_error(
            "model opening requests differ from the committed schedule",
        ));
    }
    let shapes = arities
        .into_iter()
        .map(|(poly, num_vars)| Ok((poly, WitnessShape::for_model(model, poly, num_vars)?)))
        .collect::<Result<_, ProofVerifyError>>()?;
    let plan = preprocessing.commitment_plan(shapes)?;

    let mut encoded = commitment_bytes.as_slice();
    let mut commitments = Vec::with_capacity(plan.groups.len());
    for group in &plan.groups {
        let (commitment, used) = decode_commitment(encoded)?;
        encoded = encoded
            .get(used..)
            .ok_or_else(|| opening_error("invalid Akita commitment length"))?;
        group.validate_commitment(&commitment)?;
        commitments.push(commitment);
    }
    if !encoded.is_empty() {
        return Err(opening_error("trailing Akita commitments"));
    }

    // 1. Batched super-polynomial signed-2 range check and Boolean sub-cube checks.
    let mut range_verifiers = Vec::new();
    let mut bool_verifiers = Vec::new();
    for (group_index, group) in plan.groups.iter().enumerate() {
        for &subcube in &group.base4_subcubes {
            range_verifiers.push(SuperSigned2RangeVerifier::draw(
                group_index,
                subcube,
                &mut verifier.transcript,
            ));
        }
        for &subcube in &group.bool_subcubes {
            bool_verifiers.push(SuperBooleanityVerifier::draw(
                group_index,
                subcube,
                &mut verifier.transcript,
            ));
        }
    }
    {
        let members: Vec<&dyn DynRelationVerifier<AkitaField, Blake2bVerifier>> = range_verifiers
            .iter()
            .map(|v| v as &dyn DynRelationVerifier<AkitaField, Blake2bVerifier>)
            .chain(
                bool_verifiers
                    .iter()
                    .map(|v| v as &dyn DynRelationVerifier<AkitaField, Blake2bVerifier>),
            )
            .collect();
        if !members.is_empty() {
            verify_relation_batch(members, &mut verifier.accumulator, &mut verifier.transcript)?;
        }
    }

    let mut extra_claims: Vec<Vec<PackedOpeningClaim>> = vec![Vec::new(); plan.groups.len()];
    for rv in &range_verifiers {
        if let Some(slot) = extra_claims.get_mut(rv.group_index()) {
            slot.push(rv.opening_claim()?);
        }
    }
    for bv in &bool_verifiers {
        if let Some(slot) = extra_claims.get_mut(bv.group_index()) {
            slot.push(bv.opening_claim()?);
        }
    }

    // 2. Reduce all opening claims of each packed super-polynomial to a single evaluation.
    let rho = verifier.transcript.challenge_scalar::<AkitaField>();
    let mut group_verifiers = Vec::with_capacity(plan.groups.len());
    for (group_index, (group, extras)) in plan.groups.iter().zip(extra_claims).enumerate() {
        let claims = collect_group_openings(
            &plan,
            group_index,
            verifier
                .accumulator
                .openings()
                .iter()
                .map(|(id, (point, claim))| (id, point.r.as_slice(), *claim)),
            extras,
        )?;
        group_verifiers.push(PackedGroupOpeningVerifier::new(group, claims, rho));
    }
    let opening_members: Vec<&dyn DynRelationVerifier<AkitaField, Blake2bVerifier>> =
        group_verifiers
            .iter()
            .map(|v| v as &dyn DynRelationVerifier<AkitaField, Blake2bVerifier>)
            .collect();
    let reduced_challenges = verify_relation_batch(
        opening_members,
        &mut verifier.accumulator,
        &mut verifier.transcript,
    )?;

    // 3. Draw every opening seed BEFORE reading the opening proofs (matching prover order),
    //    then verify every group opening (in parallel when there are multiple groups).
    let seeds: Vec<[u8; 32]> = (0..plan.groups.len())
        .map(|_| opening_seed(&mut verifier.transcript))
        .collect();
    let mut setups = Vec::with_capacity(plan.groups.len());
    let mut proofs = Vec::with_capacity(plan.groups.len());
    let mut evals = Vec::with_capacity(plan.groups.len());
    let mut points = Vec::with_capacity(plan.groups.len());

    for (group, group_verifier) in plan.groups.iter().zip(&group_verifiers) {
        let setup = group.verifier_setup()?;
        let AkitaMessage(proof_bytes) = verifier.transcript.read_serializable()?;
        let opening_proof = decode_opening_proof(&proof_bytes)?;
        let eval = group_verifier
            .reduced_claim()
            .ok_or_else(|| opening_error("missing reduced Akita group evaluation"))?;
        let prefix = reduced_challenges
            .len()
            .checked_sub(group.packed_vars())
            .ok_or_else(|| opening_error("Akita group exceeds batch opening arity"))?;
        let point = low_to_high_point(
            reduced_challenges
                .get(prefix..)
                .ok_or_else(|| opening_error("invalid Akita opening point"))?,
        );
        setups.push(setup);
        proofs.push(opening_proof);
        evals.push(eval);
        points.push(point);
    }

    let tasks: Vec<OpeningVerification<'_>> = plan
        .groups
        .iter()
        .enumerate()
        .map(|(i, group)| {
            let (
                Some(setup),
                Some(commitment),
                Some(point),
                Some(&evaluation),
                Some(proof),
                Some(&seed),
            ) = (
                setups.get(i),
                commitments.get(i),
                points.get(i),
                evals.get(i),
                proofs.get(i),
                seeds.get(i),
            )
            else {
                return Err(opening_error("inconsistent Akita group count"));
            };
            Ok(OpeningVerification {
                setup,
                layout: group.layout,
                commitment,
                point: point.as_slice(),
                evaluation,
                proof,
                seed,
            })
        })
        .collect::<Result<_, ProofVerifyError>>()?;
    verify_openings(OPENING_TAG, &tasks).map_err(opening_error)?;

    verifier
        .transcript
        .finish()
        .map_err(|error| ProofVerifyError::Malformed(error.to_string()))
}
