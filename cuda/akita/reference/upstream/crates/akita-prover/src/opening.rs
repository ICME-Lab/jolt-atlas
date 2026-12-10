//! Public claims paired with immutable reusable commitment handles.
use crate::backend::CommitmentHandleMetadata;
use akita_config::{CommitmentConfig, TrustedScheduleCatalog};
use akita_error::AkitaError;
use akita_params::{
    CommittedGroupBatchProfile, CommittedGroupParams, OpeningClaimsLayout, OpeningScheduleSelection,
};
use akita_transcript::CommitmentDigest;
use akita_types::GrindingReplay;
use akita_types::{Commitment, CommittedGroup, OpeningClaims, PolynomialGroupClaims};
use jolt_field::{CanonicalEncoding, ExtField, Field};

pub struct SelectedProverOpeningData<'a, E: Field, H, F: Field> {
    profile: CommittedGroupBatchProfile,
    selection: OpeningScheduleSelection,
    /// Digests of the root groups, in claim order, taken from the same
    /// committed groups as the claims' rows.
    digests: Vec<CommitmentDigest>,
    opening_data: ProverOpeningData<'a, E, H, F>,
    pub(crate) setup_batch: Option<(u32, &'a akita_types::setup_claims::SetupBatchStatement<E>)>,
}
impl<'a, E: Field, H: CommitmentHandleMetadata, F: Field> SelectedProverOpeningData<'a, E, H, F> {
    pub fn from_committed_claims<Cfg: CommitmentConfig<Field = F, ExtField = E>>(
        claims: OpeningClaims<'a, E, CommittedGroup<F>>,
        handles: Vec<H>,
        schedules: &TrustedScheduleCatalog<Cfg>,
    ) -> Result<Self, AkitaError> {
        if claims.num_groups() != handles.len() {
            return Err(AkitaError::InvalidInput(
                "claim group count differs from commitment handle count".into(),
            ));
        }
        let profile = CommittedGroupBatchProfile::from_profiles(
            claims
                .groups()
                .iter()
                .map(|group| *group.commitment().profile())
                .collect(),
        )?;
        let selection = schedules.resolve_profiles(&profile, 0)?.selection();
        let opening_layout = claims.committed_layout()?;
        for ((layout, handle), claim) in opening_layout
            .groups()
            .iter()
            .zip(&handles)
            .zip(claims.groups())
        {
            if claim.point().len() != layout.num_vars() {
                return Err(AkitaError::Internal(
                    "validated claim point length differs from committed layout".into(),
                ));
            }
            let meta = handle.metadata();
            if meta.num_vars() != layout.num_vars()
                || meta.num_polynomials() != layout.num_polynomials()
            {
                return Err(AkitaError::InvalidInput(
                    "commitment handle shape differs from statement".into(),
                ));
            }
        }
        // The proving catalog plans its final group under `Cfg`'s contract.
        // Precommitted producers are not recorded in the row, so planning
        // code compares those handles against its own producer declarations.
        let final_handle = handles.last().ok_or_else(|| {
            AkitaError::Internal("validated opening has no final commitment handle".into())
        })?;
        if final_handle.producer_contract() != Cfg::committed_source_contract()? {
            return Err(AkitaError::InvalidInput(
                "final group was committed under a different producer contract".into(),
            ));
        }
        let groups = claims
            .groups()
            .iter()
            .map(|g| {
                PolynomialGroupClaims::new(
                    g.point().to_vec(),
                    g.evaluations().to_vec(),
                    g.commitment().commitment().clone(),
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            setup_batch: None,
            profile,
            selection,
            digests: claims
                .groups()
                .iter()
                .map(|group| *group.commitment().digest())
                .collect(),
            opening_data: ProverOpeningData::from_parts(
                OpeningClaims::from_groups(groups)?,
                opening_layout,
                handles,
            )?,
        })
    }
    /// Close the complete inherited collection at this nonterminal fold.
    /// The enclosing argument must authenticate which inner proofs produced it.
    ///
    /// A batch offloaded at the root whose domain the selected successor prefix
    /// does not open reselects the row admitted for that accumulated domain.
    ///
    /// # Errors
    ///
    /// Returns an error when the catalog has no row for the accumulated domain.
    pub fn with_setup_batch<Cfg: CommitmentConfig<Field = F, ExtField = E>>(
        mut self,
        level: u32,
        statement: &'a akita_types::setup_claims::SetupBatchStatement<E>,
        schedules: &TrustedScheduleCatalog<Cfg>,
    ) -> Result<Self, AkitaError> {
        if statement.claims().is_empty() {
            self.setup_batch = None;
            return Ok(self);
        }
        let domain = statement.polynomial().field_len();
        let successor_prefix = schedules
            .resolve_selection(self.selection)?
            .schedule()
            .recursive_folds
            .get(level as usize)
            .and_then(|fold| fold.params.setup_prefix())
            .map(|prefix| prefix.n_prefix())
            .transpose()?;
        if level == 0 && successor_prefix.is_some_and(|n_prefix| n_prefix != domain) {
            self.selection = schedules
                .resolve_profiles(&self.profile, domain)?
                .selection();
        }
        self.setup_batch = Some((level, statement));
        Ok(self)
    }
    pub fn selection(&self) -> OpeningScheduleSelection {
        self.selection
    }
    pub fn opening_layout(&self) -> &OpeningClaimsLayout {
        self.opening_data.opening_layout()
    }
    pub(crate) fn into_low_level_parts(
        self,
    ) -> (
        OpeningScheduleSelection,
        Vec<CommitmentDigest>,
        ProverOpeningData<'a, E, H, F>,
    ) {
        (self.selection, self.digests, self.opening_data)
    }
}

pub struct ProverOpeningData<'a, E: Clone, G, F: Field> {
    opening_claims: OpeningClaims<'a, E, Commitment<F>>,
    opening_layout: OpeningClaimsLayout,
    pub(crate) groups: Vec<G>,
}
impl<'a, PointF: Clone, G, CommitF: Field> ProverOpeningData<'a, PointF, G, CommitF> {
    pub(crate) fn from_parts(
        opening_claims: OpeningClaims<'a, PointF, Commitment<CommitF>>,
        opening_layout: OpeningClaimsLayout,
        groups: Vec<G>,
    ) -> Result<Self, AkitaError> {
        if opening_claims.num_groups() != groups.len()
            || groups.len() != opening_layout.num_groups()
        {
            return Err(AkitaError::Internal(
                "assembled opening claims, handles, and layout have different group counts".into(),
            ));
        }
        for (claims, layout) in opening_claims.groups().iter().zip(opening_layout.groups()) {
            if claims.point().len() > layout.num_vars()
                || claims.evaluations().len() != layout.num_polynomials()
            {
                return Err(AkitaError::Internal(
                    "assembled opening claim shape differs from group layout".into(),
                ));
            }
        }
        Ok(Self {
            opening_claims,
            opening_layout,
            groups,
        })
    }
    pub fn opening_claims(&self) -> &OpeningClaims<'a, PointF, Commitment<CommitF>> {
        &self.opening_claims
    }
    pub fn opening_layout(&self) -> &OpeningClaimsLayout {
        &self.opening_layout
    }
    pub(crate) fn group(&self, index: usize) -> Result<&G, AkitaError> {
        self.groups.get(index).ok_or_else(|| {
            AkitaError::Internal("assembled opening has no handle for the requested group".into())
        })
    }
    pub fn commitments(&self) -> Vec<&Commitment<CommitF>> {
        self.opening_claims
            .groups()
            .iter()
            .map(PolynomialGroupClaims::commitment)
            .collect()
    }
    /// Bind the root statement: each group's commitment digest, then each
    /// group's opening point.
    pub(crate) fn append_to<C>(
        &self,
        root_params: &CommittedGroupParams,
        digests: &[CommitmentDigest],
        grinding: &mut akita_types::ProverGrinding<'_, C>,
    ) -> Result<(), AkitaError>
    where
        C: akita_types::ProverGrindingChannel,
        CommitF: CanonicalEncoding,
        PointF: ExtField<CommitF>,
    {
        let relation_geometry = akita_params::RelationWitnessGeometry::for_level(
            root_params,
            self.opening_layout(),
            PointF::DEGREE,
        )?;
        let relation_layout = relation_geometry.rhs_layout();
        let commitments = self.commitments();
        if digests.len() != commitments.len() {
            return Err(AkitaError::Internal(
                "root digest count differs from claim group count".into(),
            ));
        }
        for (group_index, (commitment, digest)) in commitments.into_iter().zip(digests).enumerate()
        {
            let compression = relation_layout.compression_plan_for_group(group_index)?;
            if commitment.rows().coeff_len() != compression.terminal_coefficients() {
                return Err(AkitaError::InvalidInput(
                    "root compressed commitment does not match scheduled root params".into(),
                ));
            }
            let ring_dim = compression
                .maps()
                .last()
                .ok_or_else(|| {
                    AkitaError::Internal("root commitment compression plan has no final map".into())
                })?
                .ring_dimension();
            akita_transcript::public_bytes(
                grinding.state_mut(),
                akita_types::FoldSite::RootCommitment {
                    group: group_index,
                    ring_dimension: ring_dim,
                }
                .id()?,
                digest.as_bytes(),
            )?;
        }
        for (group_index, group_claims) in self.opening_claims.groups().iter().enumerate() {
            akita_transcript::public_extensions::<CommitF, PointF, _>(
                grinding.state_mut(),
                akita_types::FoldSite::RootPoint { group: group_index }.id()?,
                group_claims.point(),
            )?;
        }
        Ok(())
    }
}
