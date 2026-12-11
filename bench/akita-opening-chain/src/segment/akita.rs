//! Adapter from verified segment evaluations to native Akita fold statements.
use akita_config::{
    proof_optimized::fp64, test_support::workspace_schedule_catalog, RecursiveCommitmentConfig,
    TrustedScheduleCatalog,
};
use akita_cpu_backend::{
    AkitaProverSetup, CommitOutput, CpuBackend, DensePoly, GroupContext, OneHotPoly,
};
use akita_params::{ChunkedWitnessCfg, GroupCommitPhaseParams, OpeningScheduleSelection};
use akita_pcs::AkitaCommitmentScheme;
use akita_prover::execution::{OpeningChainProver, OpeningFoldStage};
use akita_transcript::new_prover_channel;
use akita_types::{GroupBatchStatement, OpeningClaims, PolynomialGroupClaims};
use akita_verifier::{AkitaVerifier, SetupPolicy};

use super::{Evaluation, Result, Segment, E, F};

pub type Config = RecursiveCommitmentConfig<fp64::Dense>;
pub type GroupWitness = CommitOutput<F, E>;

pub struct Proof {
    pub reductions: Vec<u8>,
    pub opening: Vec<u8>,
}

pub struct Prover {
    scheme: AkitaCommitmentScheme<Config>,
    setup: AkitaProverSetup<F>,
    backend: CpuBackend<F, E>,
}

impl Prover {
    pub fn setup(
        catalog: TrustedScheduleCatalog<Config>,
        vars: usize,
        groups: usize,
    ) -> Result<Self> {
        let scheme = AkitaCommitmentScheme::new(catalog);
        let setup = scheme.setup_prover(vars, groups)?;
        let backend = CpuBackend::new(setup.expanded.clone())?;
        Ok(Self {
            scheme,
            setup,
            backend,
        })
    }

    pub fn verifier(&self) -> Result<AkitaVerifier<Config>> {
        Ok(self
            .scheme
            .verifier(self.scheme.setup_verifier(&self.setup)?)?)
    }

    pub fn commit(&self, profile: &GroupCommitPhaseParams, witness: &[F]) -> Result<GroupWitness> {
        let polynomial = DensePoly::from_field_evals(profile.group.num_vars(), witness)?;
        let source = self.backend.import_source(vec![polynomial])?;
        Ok(self.backend.commit(
            self.scheme.schedules(),
            &source,
            GroupContext::explicit(profile),
        )?)
    }

    pub fn commit_selectors(
        &self,
        lookups: &[super::shout::Lookup],
        direct_lookup: Option<&super::shout::Lookup>,
        witness: &super::Witness,
        partitions: &[usize],
        profiles: &[GroupCommitPhaseParams],
    ) -> Result<Vec<GroupWitness>> {
        if profiles.is_empty() {
            return if lookups.is_empty()
                && direct_lookup.is_none()
                && witness.digits.iter().all(|keys| keys.len() == 0)
            {
                Ok(Vec::new())
            } else {
                Err("missing selector profiles".into())
            };
        }
        let counts = if partitions.is_empty() {
            vec![1; witness.dense.len()]
        } else {
            partitions.to_vec()
        };
        let mut next = 0;
        let mut spans = Vec::new();
        for shards in counts {
            let first = witness
                .dense
                .get(next)
                .ok_or("missing selector input witness")?;
            let end = next + shards;
            let source = witness
                .dense
                .get(next..end)
                .ok_or("missing selector input shard")?;
            if shards == 0 || first.is_empty() || source.iter().any(|row| row.len() != first.len())
            {
                return Err("inconsistent selector input shards".into());
            }
            spans.push(super::GroupSpan {
                start: next,
                len: first.len(),
                shards,
            });
            next = end;
        }
        if next != witness.dense.len() {
            return Err("unused selector input shards".into());
        }
        let view = super::WitnessView {
            virtual_outputs: &[],
            physical: &witness.dense,
            digits: &witness.digits,
            exponent_addresses: &witness.exponent_addresses,
            silu_addresses: &witness.silu_addresses,
            maxima: &witness.maxima,
            exponent_table: &[],
            causal_scores: &witness.causal_scores,
            spans: &spans,
            projection_outputs: &[],
        };
        let mut start = 0;
        let catalog =
            workspace_schedule_catalog::<fp64::OneHot>(ChunkedWitnessCfg::default_non_chunked())?;
        let mut committed = Vec::new();
        for profile in profiles {
            let vars = profile
                .group
                .num_vars()
                .checked_sub(super::selector::BITS)
                .ok_or("invalid selector commitment profile")?;
            let rows = 1usize
                .checked_shl(vars as u32)
                .ok_or("selector domain overflow")?;
            let mut choices: Vec<_> = super::selector_keys(
                lookups.iter().chain(direct_lookup),
                view,
                start..start + rows,
            )?
            .into_iter()
            .map(Some)
            .collect();
            choices.resize(rows, None);
            let source = self.backend.import_source(vec![OneHotPoly::<F, u8>::new(
                super::selector::LANES,
                choices,
            )?])?;
            committed.push(self.backend.commit(
                &catalog,
                &source,
                GroupContext::explicit(profile),
            )?);
            start += rows;
        }
        if start
            < lookups
                .iter()
                .chain(direct_lookup)
                .map(super::shout::Lookup::size)
                .sum::<usize>()
                + witness
                    .digits
                    .iter()
                    .map(super::selector::Digits::len)
                    .sum::<usize>()
        {
            return Err("selector commitments do not cover the lookups".into());
        }
        Ok(committed)
    }

    /// Standalone segment proving. A forward chain can instead take the same
    /// evaluation claims into its staged prover and close them at the end.
    pub fn prove(
        &self,
        segment: &Segment,
        selected: OpeningScheduleSelection,
        witness: &super::Witness,
        handles: &[GroupWitness],
    ) -> Result<Proof> {
        check_handles(segment, handles)?;
        let (reductions, evaluations) = segment.prove_compact(witness)?;
        let public = statement(segment, selected, evaluations)?;
        let catalog = self.scheme.schedules();
        let row = catalog.resolve_selection(selected)?;
        let ids = akita_config::required_setup_prefix_slot_ids_for_schedule(
            row.schedule(),
            &row.profiles().opening_layout()?,
        )?;
        let prefixes = self
            .backend
            .import_setup_prefixes(&self.setup.prefix_slots, &ids)?;
        let domain = opening_domain(&reductions);
        let mut channel = new_prover_channel(&domain);
        OpeningChainProver::<Config, _>::new(
            self.setup.expanded.descriptor(),
            catalog,
            &prefixes,
            &self.backend,
            &mut channel,
        )
        .close(
            OpeningFoldStage {
                statement: public,
                handles: opening_order(segment)
                    .map(|i| handles[i].private_handle.clone())
                    .collect(),
            },
            None,
        )?;
        Ok(Proof {
            reductions,
            opening: channel.narg_string().to_vec(),
        })
    }
}

fn opening_domain(reductions: &[u8]) -> Vec<u8> {
    [b"atlas/forward-segment/akita/v1".as_slice(), reductions].concat()
}

pub fn statement(
    segment: &Segment,
    selected: OpeningScheduleSelection,
    evaluations: Vec<Evaluation>,
) -> Result<GroupBatchStatement<'_, E, F>> {
    let commitments: Vec<_> = segment.groups.iter().chain(&segment.selectors).collect();
    if evaluations.len() != commitments.len() {
        return Err("wrong number of Akita opening claims".into());
    }
    let mut evaluations: Vec<_> = evaluations.into_iter().map(Some).collect();
    let groups = opening_order(segment)
        .map(|index| {
            let evaluation = evaluations[index].take().expect("unique group");
            PolynomialGroupClaims::new(evaluation.point, vec![evaluation.value], commitments[index])
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(GroupBatchStatement::new(
        selected,
        OpeningClaims::from_groups(groups)?,
    )?)
}

pub fn verify(
    verifier: &AkitaVerifier<Config>,
    segment: &Segment,
    selected: OpeningScheduleSelection,
    proof: &Proof,
) -> Result<()> {
    let evaluations = segment.verify_compact(&proof.reductions)?;
    verify_opening(verifier, segment, selected, proof, evaluations)
}

/// Verify a saved compact proof from before layer-local batching.
pub fn verify_unbatched_compact(
    verifier: &AkitaVerifier<Config>,
    segment: &Segment,
    selected: OpeningScheduleSelection,
    proof: &Proof,
) -> Result<()> {
    let evaluations = segment.verify_unbatched_compact(&proof.reductions)?;
    verify_opening(verifier, segment, selected, proof, evaluations)
}

/// Verify a saved standalone proof using the original word-by-word binding.
pub fn verify_legacy(
    verifier: &AkitaVerifier<Config>,
    segment: &Segment,
    selected: OpeningScheduleSelection,
    proof: &Proof,
) -> Result<()> {
    let evaluations = segment.verify(&proof.reductions)?;
    verify_opening(verifier, segment, selected, proof, evaluations)
}

fn verify_opening(
    verifier: &AkitaVerifier<Config>,
    segment: &Segment,
    selected: OpeningScheduleSelection,
    proof: &Proof,
    evaluations: Vec<Evaluation>,
) -> Result<()> {
    let public = statement(segment, selected, evaluations)?;
    verifier
        .opening_chain(
            &proof.opening,
            &opening_domain(&proof.reductions),
            SetupPolicy::Check(None),
        )
        .close(public)?;
    Ok(())
}

pub struct Stage {
    pub segment: Segment,
    pub witness: super::Witness,
    pub handles: Vec<GroupWitness>,
}

pub struct ForwardProof {
    pub reductions: Vec<Vec<u8>>,
    pub opening: Vec<u8>,
}

impl Prover {
    /// Ask the prover for the next segment after the previous Akita fold.
    /// The schedule selections are public and fixed before the first fold.
    pub fn prove_forward(
        &self,
        session: &[u8],
        selections: &[OpeningScheduleSelection],
        next: impl FnMut(usize) -> Result<Stage>,
    ) -> Result<(Vec<Segment>, ForwardProof)> {
        self.prove_forward_map(session, selections, next, |segment| segment)
    }

    /// Retain only the public data the caller needs to reconstruct each segment.
    pub fn prove_forward_map<T>(
        &self,
        session: &[u8],
        selections: &[OpeningScheduleSelection],
        mut next: impl FnMut(usize) -> Result<Stage>,
        mut retain: impl FnMut(Segment) -> T,
    ) -> Result<(Vec<T>, ForwardProof)> {
        if selections.is_empty() {
            return Err("empty forward proof".into());
        }
        let catalog = self.scheme.schedules();
        let mut ids = Vec::new();
        for &selection in selections {
            let row = catalog.resolve_selection(selection)?;
            ids.extend(akita_config::required_setup_prefix_slot_ids_for_schedule(
                row.schedule(),
                &row.profiles().opening_layout()?,
            )?);
        }
        ids.sort_unstable();
        ids.dedup();
        let prefixes = self
            .backend
            .import_setup_prefixes(&self.setup.prefix_slots, &ids)?;
        let domain = forward_domain(session);
        let mut channel = new_prover_channel(&domain);
        let mut chain = OpeningChainProver::<Config, _>::new(
            self.setup.expanded.descriptor(),
            catalog,
            &prefixes,
            &self.backend,
            &mut channel,
        );
        let mut segments = Vec::new();
        let mut reductions = Vec::new();
        let mut previous = None;
        for (i, &selection) in selections.iter().enumerate() {
            let Stage {
                segment,
                witness,
                handles,
            } = next(i)?;
            previous = Some(check_boundary(previous.as_ref(), &segment)?);
            check_handles(&segment, &handles)?;
            let (reduction, evaluations) = segment.prove(&witness)?;
            let stage = OpeningFoldStage {
                statement: statement(&segment, selection, evaluations)?,
                handles: opening_order(&segment)
                    .map(|i| handles[i].private_handle.clone())
                    .collect(),
            };
            let Some(&next_selection) = selections.get(i + 1) else {
                chain.close(stage, None)?;
                reductions.push(reduction);
                segments.push(retain(segment));
                return Ok((
                    segments,
                    ForwardProof {
                        reductions,
                        opening: channel.narg_string().to_vec(),
                    },
                ));
            };
            chain.fold(stage, next_selection)?;
            reductions.push(reduction);
            segments.push(retain(segment));
        }
        Err("missing terminal segment".into())
    }
}

pub fn verify_forward(
    verifier: &AkitaVerifier<Config>,
    session: &[u8],
    selections: &[OpeningScheduleSelection],
    segments: &[Segment],
    proof: &ForwardProof,
) -> Result<()> {
    if segments.is_empty()
        || segments.len() != selections.len()
        || segments.len() != proof.reductions.len()
    {
        return Err("forward proof does not match the public segment count".into());
    }
    verify_forward_with(verifier, session, selections, proof, |i| Ok(&segments[i]))
}

/// Verify a chain with one reconstructed public segment in memory at a time.
pub fn verify_forward_with<T: std::borrow::Borrow<Segment>>(
    verifier: &AkitaVerifier<Config>,
    session: &[u8],
    selections: &[OpeningScheduleSelection],
    proof: &ForwardProof,
    mut segment: impl FnMut(usize) -> Result<T>,
) -> Result<()> {
    if selections.is_empty() || selections.len() != proof.reductions.len() {
        return Err("forward proof does not match the public segment count".into());
    }
    let domain = forward_domain(session);
    let mut chain = verifier.opening_chain(&proof.opening, &domain, SetupPolicy::Check(None));
    let mut previous = None;
    for (i, reduction) in proof.reductions.iter().enumerate() {
        let owned = segment(i)?;
        let segment = owned.borrow();
        previous = Some(check_boundary(previous.as_ref(), segment)?);
        let public = statement(segment, selections[i], segment.verify(reduction)?)?;
        let Some(&next_selection) = selections.get(i + 1) else {
            chain.close(public)?;
            return Ok(());
        };
        chain.fold(public, next_selection)?;
    }
    Err("missing terminal segment".into())
}

fn forward_domain(session: &[u8]) -> Vec<u8> {
    [b"atlas/forward-segment/akita-chain/v1".as_slice(), session].concat()
}

fn check_boundary(
    previous: Option<&(super::Boundary, super::Group)>,
    current: &Segment,
) -> Result<(super::Boundary, super::Group)> {
    let boundary = current.boundary.ok_or("missing forward boundary")?;
    if boundary.input == boundary.output
        || boundary.input >= current.groups.len()
        || boundary.output >= current.groups.len()
    {
        return Err("invalid forward boundary".into());
    }
    if let Some((prev, prev_output)) = previous {
        if boundary.tokens != prev.tokens
            || boundary.hidden != prev.hidden
            || &current.groups[boundary.input] != prev_output
        {
            return Err(
                "the segment input shape or commitment differs from the preceding output".into(),
            );
        }
    }
    Ok((boundary, current.groups[boundary.output].clone()))
}

fn opening_order(segment: &Segment) -> impl Iterator<Item = usize> {
    let dense = segment.groups.len();
    let final_group = dense - 1;
    (0..final_group)
        .chain(dense..dense + segment.selectors.len())
        .chain([final_group])
}

fn check_handles(segment: &Segment, handles: &[GroupWitness]) -> Result<()> {
    if handles.len() != segment.groups.len() + segment.selectors.len()
        || handles
            .iter()
            .zip(segment.groups.iter().chain(&segment.selectors))
            .any(|(handle, group)| handle.committed_group != *group)
    {
        return Err("private commitment handles differ from the segment statement".into());
    }
    Ok(())
}
