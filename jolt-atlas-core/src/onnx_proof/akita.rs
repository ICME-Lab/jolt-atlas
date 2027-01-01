//! Pack Atlas witnesses by family into Akita commitment groups and prove openings on CPU.

use super::coefficient_checks::{BooleanityProver, DigitRangeProver};
use super::{
    prover::{iop, output_claim_at, polynomial_map},
    AtlasSharedPreprocessing, ONNXProof, Prover,
};
use allocative::Allocative;
use atlas_algebra::{
    field::akita::AkitaField,
    poly::{
        eq::EqPolynomial, multilinear::MultilinearPolynomial, one_hot::OneHotPolynomial,
        univariate::UnivariatePoly,
    },
    utils::errors::ProofVerifyError,
};
use atlas_pcs::akita::{
    protocol_tag, prover_transcript, AkitaProverSetup, AkitaScheme, CommitmentScheme, Group,
    GroupLayout, Keccak,
};
use atlas_sumcheck::{
    engine::{prover::ProveRounds, SumcheckError},
    opening_proof::prover::ProverOpeningAccumulator,
    relation::prover::{prove_relation_batch, DynRelationWitness},
};
use atlas_trace::{trace::ModelExecutionIO, Model, Tensor};
use atlas_transcript::{Blake2bProver, ProvingTranscript, Transcript};
use common::CommittedPoly;
use jolt_atlas_verifier::onnx_proof::akita::{
    collect_group_openings, opening_error, opening_seed, rho_powers, AkitaMessage, CommitmentGroup,
    PackedOpeningClaim, WitnessShape, OPENING_TAG, OUTPUT_SUMCHECK,
};
pub use jolt_atlas_verifier::onnx_proof::akita::{verify, Preprocessing as VerifierPreprocessing};
use rayon::prelude::*;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    sync::{Arc, Mutex},
};

fn witness_shapes(
    polynomials: &BTreeMap<CommittedPoly, MultilinearPolynomial<AkitaField>>,
) -> Result<BTreeMap<CommittedPoly, WitnessShape>, ProofVerifyError> {
    polynomials
        .iter()
        .map(|(&id, polynomial)| {
            let layout = GroupLayout::for_polynomial(polynomial).map_err(opening_error)?;
            let k = match polynomial {
                MultilinearPolynomial::OneHot(poly) => Some(poly.K),
                _ => None,
            };
            Ok((id, WitnessShape::new(layout.num_vars(), k)?))
        })
        .collect()
}

/// Build the single packed super-polynomial for `group` from the original witnesses.
fn pack_group_witness(
    group: &CommitmentGroup,
    originals: &BTreeMap<CommittedPoly, MultilinearPolynomial<AkitaField>>,
) -> Result<MultilinearPolynomial<AkitaField>, ProofVerifyError> {
    match group.layout.one_hot_width() {
        Some(k) => {
            let total_rows = 1usize << group.packed_row_vars();
            let mut indices: Vec<Option<u16>> = vec![None; total_rows];
            for seg in &group.segments {
                let MultilinearPolynomial::OneHot(poly) = &originals[&seg.poly] else {
                    return Err(opening_error(
                        "expected one-hot witness in native one-hot Akita group",
                    ));
                };
                let len = poly.nonzero_indices.len();
                indices[seg.row_offset..seg.row_offset + len]
                    .copy_from_slice(&poly.nonzero_indices);
            }
            Ok(MultilinearPolynomial::OneHot(
                OneHotPolynomial::from_indices(indices, k),
            ))
        }
        None => {
            let total_len = 1usize << group.layout.num_vars();
            let mut coeffs = vec![AkitaField::default(); total_len];
            for seg in &group.segments {
                let poly_coeffs = originals[&seg.poly].coeffs();
                let len = poly_coeffs.len();
                coeffs[seg.row_offset..seg.row_offset + len].copy_from_slice(&poly_coeffs);
            }
            Ok(MultilinearPolynomial::from(coeffs))
        }
    }
}

/// High-to-low degree-2 sumcheck round message for `Σ_i w[i] · p[i]`.
fn degree2_round(
    w: &[AkitaField],
    p: &[AkitaField],
    previous_claim: AkitaField,
) -> UnivariatePoly<AkitaField> {
    let half = w.len() / 2;
    let (c0, c2) = if half >= 1024 {
        (0..half)
            .into_par_iter()
            .fold(
                || (AkitaField::default(), AkitaField::default()),
                |(c0, c2), i| {
                    let w0 = w[i];
                    let w1 = w[i + half];
                    let p0 = p[i];
                    let p1 = p[i + half];
                    (c0 + w0 * p0, c2 + (w1 - w0) * (p1 - p0))
                },
            )
            .reduce(
                || (AkitaField::default(), AkitaField::default()),
                |(a0, a2), (b0, b2)| (a0 + b0, a2 + b2),
            )
    } else {
        let mut c0 = AkitaField::default();
        let mut c2 = AkitaField::default();
        for i in 0..half {
            let w0 = w[i];
            let w1 = w[i + half];
            let p0 = p[i];
            let p1 = p[i + half];
            c0 += w0 * p0;
            c2 += (w1 - w0) * (p1 - p0);
        }
        (c0, c2)
    };
    let c1 = previous_claim - c0 - c0 - c2;
    UnivariatePoly::new(vec![c0, c1, c2])
}

/// Bind `v` high-to-low in place: `v[i] = v[i] + r * (v[i + half] - v[i])`.
fn bind_high_to_low(v: &mut Vec<AkitaField>, r: AkitaField) {
    let half = v.len() / 2;
    let (lo, hi) = v.split_at_mut(half);
    if half >= 2048 {
        lo.par_iter_mut()
            .zip(hi.par_iter())
            .for_each(|(a, &b)| *a += r * (b - *a));
    } else {
        for (a, &b) in lo.iter_mut().zip(hi.iter()) {
            *a += r * (b - *a);
        }
    }
    v.truncate(half);
}

#[derive(Allocative)]
struct OneHotOpeningEntry {
    weight: AkitaField,
    row_offset: usize,
    addr_eq: Vec<AkitaField>,
    h_table: Vec<AkitaField>,
    #[allocative(skip)]
    eq_row: Arc<Vec<AkitaField>>,
}

#[derive(Allocative)]
enum PackedProverState {
    Dense {
        w: Vec<AkitaField>,
        p: Vec<AkitaField>,
    },
    OneHotAddress {
        address_vars: usize,
        bound_addr: Vec<AkitaField>,
        entries: Vec<OneHotOpeningEntry>,
        #[allocative(skip)]
        indices: Arc<Vec<Option<u16>>>,
    },
}

/// Prover member for reducing all opening claims of one packed Akita super-polynomial `P` to
/// a single evaluation claim `P(r_sc) = c`.
#[derive(Allocative)]
struct PackedGroupOpeningProver {
    packed_vars: usize,
    input_claim: AkitaField,
    state: PackedProverState,
    final_eval: Option<AkitaField>,
}

impl PackedGroupOpeningProver {
    fn new(
        group: &CommitmentGroup,
        packed_poly: &MultilinearPolynomial<AkitaField>,
        claims: &[PackedOpeningClaim],
        rho: AkitaField,
    ) -> Result<Self, ProofVerifyError> {
        let packed_vars = group.layout.num_vars();
        let weights = rho_powers(rho, claims.len());
        let input_claim = claims
            .iter()
            .zip(&weights)
            .fold(AkitaField::default(), |acc, (c, &w)| acc + w * c.claim);

        let state = match group.layout.one_hot_width() {
            None => {
                let mut w = vec![AkitaField::default(); 1usize << packed_vars];
                let mut eq_cache: HashMap<Vec<AkitaField>, Vec<AkitaField>> = HashMap::new();
                for (claim, &weight) in claims.iter().zip(&weights) {
                    let eq = eq_cache
                        .entry(claim.orig_point.clone())
                        .or_insert_with(|| EqPolynomial::evals(&claim.orig_point));
                    let slice =
                        &mut w[claim.segment.row_offset..claim.segment.row_offset + eq.len()];
                    for (dst, &e) in slice.iter_mut().zip(eq.iter()) {
                        *dst += weight * e;
                    }
                }
                PackedProverState::Dense {
                    w,
                    p: packed_poly.coeffs(),
                }
            }
            Some(k) => {
                let address_vars = k.ilog2() as usize;
                let MultilinearPolynomial::OneHot(oh) = packed_poly else {
                    return Err(opening_error("expected packed one-hot polynomial"));
                };
                let indices = oh.nonzero_indices.clone();
                let mut eq_row_cache: HashMap<Vec<AkitaField>, Arc<Vec<AkitaField>>> =
                    HashMap::new();
                for claim in claims {
                    let r_row = &claim.orig_point[address_vars..];
                    if !eq_row_cache.contains_key(r_row) {
                        eq_row_cache.insert(r_row.to_vec(), Arc::new(EqPolynomial::evals(r_row)));
                    }
                }
                let entries: Vec<OneHotOpeningEntry> = claims
                    .par_iter()
                    .zip(weights.par_iter())
                    .map(|(claim, &weight)| {
                        let (r_addr, r_row) = claim.orig_point.split_at(address_vars);
                        let eq_row = eq_row_cache[r_row].clone();
                        let mut h_table = vec![AkitaField::default(); k];
                        let row_slice = &indices
                            [claim.segment.row_offset..claim.segment.row_offset + eq_row.len()];
                        for (&idx, &e) in row_slice.iter().zip(eq_row.iter()) {
                            if let Some(a) = idx {
                                h_table[usize::from(a)] += e;
                            }
                        }
                        OneHotOpeningEntry {
                            weight,
                            row_offset: claim.segment.row_offset,
                            addr_eq: EqPolynomial::evals(r_addr),
                            h_table,
                            eq_row,
                        }
                    })
                    .collect();
                PackedProverState::OneHotAddress {
                    address_vars,
                    bound_addr: Vec::with_capacity(address_vars),
                    entries,
                    indices,
                }
            }
        };

        Ok(Self {
            packed_vars,
            input_claim,
            state,
            final_eval: None,
        })
    }

    fn bind_challenge(&mut self, r: AkitaField) {
        let transition = match &mut self.state {
            PackedProverState::Dense { w, p } => {
                bind_high_to_low(w, r);
                bind_high_to_low(p, r);
                false
            }
            PackedProverState::OneHotAddress {
                address_vars,
                bound_addr,
                entries,
                ..
            } => {
                bound_addr.push(r);
                for entry in entries.iter_mut() {
                    bind_high_to_low(&mut entry.addr_eq, r);
                    bind_high_to_low(&mut entry.h_table, r);
                }
                bound_addr.len() == *address_vars
            }
        };
        if transition {
            let PackedProverState::OneHotAddress {
                bound_addr,
                entries,
                indices,
                ..
            } = std::mem::replace(
                &mut self.state,
                PackedProverState::Dense {
                    w: Vec::new(),
                    p: Vec::new(),
                },
            )
            else {
                unreachable!()
            };
            let addr_evals = EqPolynomial::evals(&bound_addr);
            let p: Vec<AkitaField> = indices
                .par_iter()
                .map(|&idx| idx.map_or(AkitaField::default(), |a| addr_evals[usize::from(a)]))
                .collect();
            let mut w = vec![AkitaField::default(); indices.len()];
            for entry in entries {
                let scale = entry.weight * entry.addr_eq[0];
                let slice = &mut w[entry.row_offset..entry.row_offset + entry.eq_row.len()];
                for (dst, &e) in slice.iter_mut().zip(entry.eq_row.iter()) {
                    *dst += scale * e;
                }
            }
            self.state = PackedProverState::Dense { w, p };
        }
    }

    fn reduced_claim(&self) -> AkitaField {
        self.final_eval
            .expect("packed Akita prover has finished all sumcheck rounds")
    }
}

impl ProveRounds<AkitaField> for PackedGroupOpeningProver {
    fn num_rounds(&self) -> usize {
        self.packed_vars
    }

    fn prove_round(
        &mut self,
        bind: Option<AkitaField>,
        _round: usize,
        previous_claim: AkitaField,
    ) -> Result<UnivariatePoly<AkitaField>, SumcheckError<AkitaField>> {
        if let Some(r) = bind {
            self.bind_challenge(r);
        }
        let poly = match &self.state {
            PackedProverState::Dense { w, p } => degree2_round(w, p, previous_claim),
            PackedProverState::OneHotAddress { entries, .. } => {
                let mut c0 = AkitaField::default();
                let mut c2 = AkitaField::default();
                for entry in entries {
                    let half = entry.addr_eq.len() / 2;
                    let mut e0 = AkitaField::default();
                    let mut e2 = AkitaField::default();
                    for i in 0..half {
                        let a0 = entry.addr_eq[i];
                        let a1 = entry.addr_eq[i + half];
                        let h0 = entry.h_table[i];
                        let h1 = entry.h_table[i + half];
                        e0 += a0 * h0;
                        e2 += (a1 - a0) * (h1 - h0);
                    }
                    c0 += entry.weight * e0;
                    c2 += entry.weight * e2;
                }
                let c1 = previous_claim - c0 - c0 - c2;
                UnivariatePoly::new(vec![c0, c1, c2])
            }
        };
        Ok(poly)
    }

    fn finish_rounds(&mut self, bind: AkitaField) -> Result<(), SumcheckError<AkitaField>> {
        self.bind_challenge(bind);
        let PackedProverState::Dense { p, .. } = &self.state else {
            unreachable!("packed opening prover ends in dense row state");
        };
        debug_assert_eq!(p.len(), 1);
        self.final_eval = Some(p[0]);
        Ok(())
    }
}

impl<T: ProvingTranscript> DynRelationWitness<AkitaField, T> for PackedGroupOpeningProver {
    fn degree(&self) -> usize {
        2
    }

    fn input_claim(&self, _accumulator: &ProverOpeningAccumulator<AkitaField>) -> AkitaField {
        self.input_claim
    }

    fn append_produced(
        &self,
        _accumulator: &mut ProverOpeningAccumulator<AkitaField>,
        transcript: &mut T,
        _sumcheck_challenges: &[AkitaField],
    ) {
        transcript.send_scalar(&self.reduced_claim());
    }
}

type SetupKey = (GroupLayout, usize, [u8; 32]);

/// Model preprocessing for repeated Akita proofs on the CPU.
pub struct ProverPreprocessing<'a> {
    verifier: VerifierPreprocessing<'a>,
    setups: Mutex<BTreeMap<SetupKey, Arc<AkitaProverSetup>>>,
}

impl<'a> ProverPreprocessing<'a> {
    /// Load the public preprocessing for this model once.
    pub fn new(model: &'a Model) -> Result<Self, ProofVerifyError> {
        Ok(Self {
            verifier: VerifierPreprocessing::new(model)?,
            setups: Mutex::default(),
        })
    }

    /// Prove with the cached plan and setups for these witness shapes.
    pub fn prove(
        &self,
        inputs: &[Tensor<i32>],
    ) -> Result<(ONNXProof, ModelExecutionIO), ProofVerifyError> {
        prove_preprocessed(
            self,
            inputs,
            #[cfg(test)]
            None,
        )
    }

    /// The public preprocessing used by this prover.
    pub fn verifier(&self) -> &VerifierPreprocessing<'a> {
        &self.verifier
    }

    fn setup(&self, group: &CommitmentGroup) -> Result<Arc<AkitaProverSetup>, ProofVerifyError> {
        let key = (group.layout, 1, group.digest);
        let mut setups = self.setups.lock().map_err(opening_error)?;
        if let Some(setup) = setups.get(&key) {
            return Ok(setup.clone());
        }
        let (setup, _) = AkitaScheme::setup(group.setup.clone()).map_err(opening_error)?;
        let setup = Arc::new(setup);
        setups.insert(key, setup.clone());
        Ok(setup)
    }
}

/// Prove a model execution using Akita on the CPU.
pub fn prove(
    model: &Model,
    inputs: &[Tensor<i32>],
) -> Result<(ONNXProof, ModelExecutionIO), ProofVerifyError> {
    ProverPreprocessing::new(model)?.prove(inputs)
}

#[cfg(test)]
#[derive(Default)]
struct ProofSections {
    commitments: std::ops::Range<usize>,
    openings: Vec<OpeningSections>,
}

#[cfg(test)]
struct OpeningSections {
    proof: std::ops::Range<usize>,
}

fn prove_preprocessed(
    preprocessing: &ProverPreprocessing<'_>,
    inputs: &[Tensor<i32>],
    #[cfg(test)] mut sections: Option<&mut ProofSections>,
) -> Result<(ONNXProof, ModelExecutionIO), ProofVerifyError> {
    let model = preprocessing.verifier.model();
    let schedule = preprocessing.verifier.schedule();
    let trace = model
        .trace(inputs)
        .map_err(|err| ProofVerifyError::Malformed(err.to_string()))?;
    let mut prover = Prover::<AkitaField, Blake2bProver>::new(
        AtlasSharedPreprocessing::preprocess(model.clone()),
        trace,
    );
    preprocessing
        .verifier
        .bind_statement(&prover.io, &mut prover.transcript);
    let originals = polynomial_map(schedule, model, &prover.trace, &prover.buckets);
    let plan = preprocessing
        .verifier
        .commitment_plan(witness_shapes(&originals)?)?;

    let mut packed_polys = Vec::with_capacity(plan.groups.len());
    let mut commitments = Vec::with_capacity(plan.groups.len());
    let mut commitment_bytes = Vec::new();
    for group in &plan.groups {
        let packed_poly = pack_group_witness(group, &originals)?;
        let witness = Group::new(&[&packed_poly]).map_err(opening_error)?;
        let setup = preprocessing.setup(group)?;
        let (commitment, hint) = witness
            .commit(&setup, group.digest)
            .map_err(opening_error)?;
        bincode::serde::encode_into_std_write(
            &commitment,
            &mut commitment_bytes,
            bincode::config::standard(),
        )
        .map_err(opening_error)?;
        packed_polys.push(packed_poly);
        commitments.push((witness, setup, commitment, hint));
    }
    #[cfg(test)]
    let commitment_start = prover.transcript.narg().len();
    prover
        .transcript
        .send_serializable(&AkitaMessage(commitment_bytes));
    #[cfg(test)]
    if let Some(sections) = sections.as_deref_mut() {
        sections.commitments = commitment_start..prover.transcript.narg().len();
    }

    let mut claimed = BTreeSet::new();
    for &node in model.outputs() {
        if claimed.insert(node) {
            output_claim_at(&mut prover, node.index(), OUTPUT_SUMCHECK);
        }
    }
    iop(schedule, &mut prover);
    let checks = plan.coefficient_checks()?;
    if !checks.is_empty() {
        let mut provers: Vec<Box<dyn DynRelationWitness<AkitaField, Blake2bProver>>> =
            Vec::with_capacity(checks.len());
        for check in checks {
            let setup = check.draw(&mut prover.transcript);
            if check.one_hot_address_vars().is_some() {
                let witnesses = check
                    .polynomials()
                    .iter()
                    .map(|id| match &originals[id] {
                        MultilinearPolynomial::OneHot(poly) => Ok(poly),
                        _ => Err(opening_error("missing original one-hot witness")),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                provers.push(Box::new(BooleanityProver::new(check, setup, &witnesses)?));
            } else {
                let digits = check
                    .polynomials()
                    .iter()
                    .map(|id| originals[id].clone())
                    .collect();
                provers.push(Box::new(DigitRangeProver::new(check, setup, digits)?));
            }
        }
        prove_relation_batch(
            provers
                .iter_mut()
                .map(|p| &mut **p as &mut dyn DynRelationWitness<AkitaField, Blake2bProver>)
                .collect(),
            &mut prover.accumulator,
            &mut prover.transcript,
        );
    }

    if !plan.groups.is_empty() {
        let rho: AkitaField = prover.transcript.challenge_scalar();
        let mut group_provers: Vec<PackedGroupOpeningProver> = plan
            .groups
            .iter()
            .zip(&packed_polys)
            .enumerate()
            .map(|(group_index, (group, packed_poly))| {
                let claims = collect_group_openings(
                    &plan,
                    group_index,
                    prover
                        .accumulator
                        .openings
                        .iter()
                        .map(|(id, (point, claim))| (id, point.r.as_slice(), *claim)),
                )?;
                PackedGroupOpeningProver::new(group, packed_poly, &claims, rho)
            })
            .collect::<Result<_, ProofVerifyError>>()?;
        let witnesses: Vec<&mut dyn DynRelationWitness<AkitaField, Blake2bProver>> = group_provers
            .iter_mut()
            .map(|p| p as &mut dyn DynRelationWitness<AkitaField, Blake2bProver>)
            .collect();
        let r_sumcheck =
            prove_relation_batch(witnesses, &mut prover.accumulator, &mut prover.transcript);

        let tag = protocol_tag(OPENING_TAG);
        for ((group, (witness, setup, commitment, hint)), group_prover) in
            plan.groups.iter().zip(commitments).zip(&group_provers)
        {
            let point = group.point(&r_sumcheck)?;
            let value = group_prover.reduced_claim();
            let seed = opening_seed(&mut prover.transcript);
            let mut opening = prover_transcript::<Keccak>(&tag, &seed);
            let proof = witness
                .prove_opening(&setup, &commitment, hint, point, &[value], &mut opening)
                .map_err(opening_error)?;
            let bytes = bincode::serde::encode_to_vec(&proof, bincode::config::standard())
                .map_err(opening_error)?;
            #[cfg(test)]
            let proof_start = prover.transcript.narg().len();
            prover.transcript.send_serializable(&AkitaMessage(bytes));
            #[cfg(test)]
            if let Some(sections) = sections.as_deref_mut() {
                sections.openings.push(OpeningSections {
                    proof: proof_start..prover.transcript.narg().len(),
                });
            }
        }
    }
    Ok((ONNXProof(prover.transcript.into_narg()), prover.io))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx_proof::testing::ModelBuilder;
    use crate::onnx_proof::{range_bucket::BucketWitnesses, schedule::Schedule};
    use atlas_pcs::akita::schedule_artifacts;
    use jolt_atlas_verifier::onnx_proof::akita::{CommitmentPlan, PackedSegment};

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct WitnessGroup {
        layout: GroupLayout,
        polynomials: Vec<CommittedPoly>,
        segments: Vec<PackedSegment>,
    }

    fn plan_witness_groups(
        model: &Model,
        inputs: &[Tensor<i32>],
    ) -> Result<Vec<WitnessGroup>, ProofVerifyError> {
        let schedule = Schedule::<AkitaField>::compile(model)?;
        let trace = model
            .trace(inputs)
            .map_err(|error| ProofVerifyError::Malformed(error.to_string()))?;
        let buckets = BucketWitnesses::build(model, &trace);
        let polynomials = polynomial_map(&schedule, model, &trace, &buckets);
        let plan = CommitmentPlan::new(
            &witness_shapes(&polynomials)?,
            schedule_artifacts().map_err(opening_error)?,
        )?;
        Ok(plan
            .groups
            .iter()
            .map(|group| WitnessGroup {
                layout: group.layout,
                polynomials: group.polynomials.clone(),
                segments: group.segments.clone(),
            })
            .collect())
    }

    #[test]
    fn proves_and_verifies_a_model_with_packed_one_hot_groups() {
        let mut builder = ModelBuilder::new();
        let dictionary = builder.constant(Tensor::construct((0..16).collect(), vec![16, 1]));
        let short = builder.input(vec![512]);
        let long = builder.input(vec![1024]);
        let first = builder.gather(dictionary, short, 0, vec![512, 1]);
        let second = builder.gather(dictionary, long, 0, vec![1024, 1]);
        let tail = builder.constant(Tensor::construct(vec![0; 512], vec![512, 1]));
        let output = builder.concat(&[second, first, tail], 0);
        builder.mark_output(output);
        let model = builder.build();
        let inputs = [512, 1024].map(|rows| {
            Tensor::construct((0..rows).map(|i| (i % 16) as i32).collect(), vec![rows])
        });
        let planned = plan_witness_groups(&model, &inputs).unwrap();
        assert_eq!(planned.len(), 1);
        assert_eq!(planned[0].polynomials.len(), 2);
        let preprocessing = ProverPreprocessing::new(&model).unwrap();
        let mut sections = ProofSections::default();
        let (proof, io) = prove_preprocessed(&preprocessing, &inputs, Some(&mut sections)).unwrap();
        preprocessing.verifier().verify(&proof, &io).unwrap();
        let first_setup = preprocessing
            .setups
            .lock()
            .unwrap()
            .values()
            .next()
            .unwrap()
            .clone();
        let second_inputs = [512, 1024].map(|rows| {
            Tensor::construct(
                (0..rows).map(|i| ((i + 3) % 16) as i32).collect(),
                vec![rows],
            )
        });
        let mut second_sections = ProofSections::default();
        let (second_proof, second_io) =
            prove_preprocessed(&preprocessing, &second_inputs, Some(&mut second_sections)).unwrap();
        let verifier = preprocessing.verifier();
        verifier.verify(&second_proof, &second_io).unwrap();

        let [opening] = sections.openings.as_slice() else {
            panic!("expected one packed commitment group");
        };
        let [second_opening] = second_sections.openings.as_slice() else {
            panic!("expected one packed commitment group in the second proof");
        };
        for (label, first_range, second_range) in [
            (
                "commitments",
                sections.commitments,
                second_sections.commitments,
            ),
            (
                "opening proof",
                opening.proof.clone(),
                second_opening.proof.clone(),
            ),
        ] {
            let replacement = &second_proof.0[second_range];
            assert_ne!(&proof.0[first_range.clone()], replacement, "{label}");
            let mut mismatched = proof.clone();
            mismatched
                .0
                .splice(first_range, replacement.iter().copied());
            assert!(
                verifier.verify(&mismatched, &io).is_err(),
                "accepted different {label}"
            );
        }

        let setups = preprocessing.setups.lock().unwrap();
        assert_eq!(setups.len(), 1);
        assert!(Arc::ptr_eq(setups.values().next().unwrap(), &first_setup));
        let mut malformed = io.clone();
        let mut serialized = serde_json::to_value(&malformed.outputs[0]).unwrap();
        serialized["data"].as_array_mut().unwrap().pop();
        malformed.outputs[0] = serde_json::from_value(serialized).unwrap();
        assert!(matches!(
            verify(&proof, &model, &malformed),
            Err(ProofVerifyError::Malformed(_))
        ));

        let mut truncated = proof;
        truncated.0.pop();
        assert!(verify(&truncated, &model, &io).is_err());
    }

    #[test]
    fn proves_and_verifies_a_model_with_packed_range_digits() {
        let mut builder = ModelBuilder::new();
        let rows = 1 << 14;
        let left = builder.input(vec![rows, 1]);
        let right = builder.input(vec![rows, 1]);
        let indices = builder.input(vec![512]);
        let dictionary = builder.constant(Tensor::construct((0..16).collect(), vec![16, 1]));
        let gathered = builder.gather(dictionary, indices, 0, vec![512, 1]);
        let product = builder.mul(left, right);
        let mut members = vec![product];
        for size in [8192, 4096, 2048, 1024, 512] {
            members.push(builder.constant(Tensor::construct(vec![0; size], vec![size, 1])));
        }
        members.push(gathered);
        let output = builder.concat(&members, 0);
        builder.mark_output(output);
        let model = builder.build();
        let inputs = [
            Tensor::construct(vec![3; rows], vec![rows, 1]),
            Tensor::construct(vec![9; rows], vec![rows, 1]),
            Tensor::construct((0..512).map(|i| i % 16).collect(), vec![512]),
        ];
        let planned = plan_witness_groups(&model, &inputs).unwrap();
        assert_eq!(planned.len(), 2);
        assert!(planned
            .iter()
            .flat_map(|group| &group.polynomials)
            .any(|poly| matches!(poly, CommittedPoly::GlobalRemainderDigit(..))));
        let (proof, io) = prove(&model, &inputs).unwrap();
        verify(&proof, &model, &io).unwrap();
    }

    #[test]
    fn proves_and_verifies_a_model_with_packed_dense_groups() {
        let mut builder = ModelBuilder::new();
        let dictionary = builder.constant(Tensor::construct((1..=8).collect(), vec![8, 1]));
        let indices = builder.input(vec![8]);
        let factors = builder.input(vec![8, 1]);
        let gathered = builder.gather(dictionary, indices, 0, vec![8, 1]);
        let product = builder.mul(gathered, factors);
        builder.mark_output(product);
        let model = builder.build();
        let inputs = [
            Tensor::construct((0..8).collect(), vec![8]),
            Tensor::construct((1..=8).collect(), vec![8, 1]),
        ];

        let groups = plan_witness_groups(&model, &inputs).unwrap();
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].layout, GroupLayout::new(11, None).unwrap());
        assert!(groups[0]
            .polynomials
            .contains(&CommittedPoly::GatherRa(gathered)));
        assert!(groups[0]
            .polynomials
            .iter()
            .any(|id| matches!(id, CommittedPoly::GlobalRemainderDigit(..))));

        let (proof, io) = prove(&model, &inputs).unwrap();
        verify(&proof, &model, &io).unwrap();
    }

    #[test]
    fn proves_multiple_outputs_with_short_one_hot_witnesses() {
        let mut builder = ModelBuilder::new();
        let dictionary = builder.constant(Tensor::construct((0..16).collect(), vec![16, 1]));
        let indices = builder.input(vec![16]);
        let gathered = builder.gather(dictionary, indices, 0, vec![16, 1]);
        let doubled = builder.add(gathered, gathered);
        builder.mark_output(gathered);
        builder.mark_output(doubled);
        builder.mark_output(gathered);
        let model = builder.build();
        let inputs = [Tensor::construct((0..16).collect(), vec![16])];

        let groups = plan_witness_groups(&model, &inputs).unwrap();
        let gather = CommittedPoly::GatherRa(gathered);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].layout.one_hot_width(), Some(16));
        assert!(groups[0].layout.num_vars() > 8);
        assert!(groups[0].polynomials.contains(&gather));

        let (proof, io) = prove(&model, &inputs).unwrap();
        verify(&proof, &model, &io).unwrap();
        let mut mismatched = io.clone();
        mismatched.outputs[1] = io.outputs[0].clone();
        assert!(verify(&proof, &model, &mismatched).is_err());
        let mut repeated = io;
        repeated.outputs[2] = repeated.outputs[1].clone();
        assert!(verify(&proof, &model, &repeated).is_err());
    }

    #[test]
    fn packs_multiple_gathers_into_a_single_group() {
        let mut builder = ModelBuilder::new();
        let dictionary = builder.constant(Tensor::construct((0..16).collect(), vec![16, 1]));
        let short = builder.input(vec![512]);
        let long = builder.input(vec![1024]);
        let mut expected = Vec::new();
        for index in 0..18 {
            let (indices, rows) = if index < 8 {
                (short, 512)
            } else {
                (long, 1024)
            };
            let gather = builder.gather(dictionary, indices, 0, vec![rows, 1]);
            builder.mark_output(gather);
            expected.push(CommittedPoly::GatherRa(gather));
        }
        let model = builder.build();
        let inputs = [512, 1024].map(|rows| {
            Tensor::construct(
                (0..rows).map(|index| (index % 16) as i32).collect(),
                vec![rows],
            )
        });
        let groups = plan_witness_groups(&model, &inputs).unwrap();
        assert_eq!(groups.len(), 1);
        // 10 * 1024 + 8 * 512 = 14336 rows -> 2^14 rows + 4 address vars = 18 vars.
        assert_eq!(groups[0].layout, GroupLayout::new(18, Some(16)).unwrap());
        assert_eq!(groups[0].polynomials.len(), expected.len());
        let (proof, io) = prove(&model, &inputs).unwrap();
        verify(&proof, &model, &io).unwrap();
    }
}
