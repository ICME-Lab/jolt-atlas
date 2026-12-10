//! Coefficient-packing fold verifier prefix.

use super::{FoldClaimMaterial, PreparedFoldOpeningPoint};
use crate::claims::ClaimReplay;
use akita_error::AkitaError;
use akita_params::{
    BasisMode, CommittedGroupParams, OpeningClaimsLayout, SubringCoefficientPackingGeometry,
};
use akita_serialization::AkitaSerialize;
use akita_transcript::ChallengeCodec;
use akita_types::{
    CommittedGroup, FpExtEncoding, OpeningClaims, PreparedSubringCoefficientPackingPoint,
};
use jolt_field::{CanonicalEncoding, ExtField, Field, Ring};

fn prepare_group<E: Field>(
    point: &[E],
    basis: BasisMode,
    source_num_vars: usize,
    group_params: &akita_params::GroupOpenPhaseParams,
    extension_degree: usize,
) -> Result<PreparedSubringCoefficientPackingPoint<E>, AkitaError> {
    let akita_params::OpeningMethod::SubringCoefficientPacking {
        challenge_subring_dimension,
    } = group_params.opening_method()
    else {
        return Err(AkitaError::InvalidSetup(
            "coefficient-packing prefix received an EvaluationTrace group".into(),
        ));
    };
    let d_a = group_params.inner_commit_matrix_params().ring_dimension();
    let geometry = SubringCoefficientPackingGeometry::try_new(
        extension_degree,
        d_a,
        challenge_subring_dimension,
    )?;
    PreparedSubringCoefficientPackingPoint::new(
        geometry,
        basis,
        group_params.num_live_ring_elements_per_claim(),
        group_params.num_positions_per_block(),
        source_num_vars,
        point,
    )
}

fn prepare_prefix_points<F: Field, E: ExtField<F>, C>(
    claims: &OpeningClaims<'_, E, C>,
    num_openings: usize,
    opening_batch: &OpeningClaimsLayout,
    basis: BasisMode,
    level_params: &CommittedGroupParams,
) -> Result<Vec<PreparedFoldOpeningPoint<F, E>>, AkitaError> {
    if num_openings != opening_batch.num_total_polynomials() {
        return Err(AkitaError::InvalidProof);
    }
    let mut prepared_points = Vec::with_capacity(opening_batch.num_groups());
    for group_index in 0..opening_batch.num_groups() {
        let layout = opening_batch.group_layout(group_index)?;
        let group_params = level_params.group_params_geometry(opening_batch, group_index)?;
        prepared_points.push(PreparedFoldOpeningPoint::SubringCoefficientPacking(
            prepare_group::<E>(
                claims.group_point(group_index)?,
                basis,
                layout.num_vars(),
                &group_params,
                E::DEGREE,
            )?,
        ));
    }
    Ok(prepared_points)
}

/// Prepare a root packing prefix from the statement's points and its
/// `openings`, the statement claims in group order.
pub(crate) fn verify_coefficient_packing_root_prefix<F, E, V>(
    claims: &OpeningClaims<'_, E, &CommittedGroup<F>>,
    openings: Vec<V>,
    opening_batch: &OpeningClaimsLayout,
    basis: BasisMode,
    root_lp: &CommittedGroupParams,
) -> Result<FoldClaimMaterial<F, E, V>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: FpExtEncoding<F> + ExtField<F> + Ring + AkitaSerialize,
{
    let prepared_points =
        prepare_prefix_points::<F, E, _>(claims, openings.len(), opening_batch, basis, root_lp)?;
    Ok(FoldClaimMaterial {
        prepared_points,
        openings,
        reduction_final_claims: None,
        reduction_factors: None,
    })
}

/// Prepare a suffix packing prefix and bind its group points; the caller
/// binds the openings.
pub(crate) fn verify_coefficient_packing_suffix_prefix<F, E, G: ClaimReplay<F, E>>(
    claims: &OpeningClaims<'_, E>,
    openings: Vec<G::Claim>,
    opening_batch: &OpeningClaimsLayout,
    basis: BasisMode,
    lp: &CommittedGroupParams,
    grinding: &mut G,
    level: u32,
) -> Result<FoldClaimMaterial<F, E, G::Claim>, AkitaError>
where
    F: Field + CanonicalEncoding + AkitaSerialize,
    E: FpExtEncoding<F> + ExtField<F> + Ring + AkitaSerialize + ChallengeCodec,
{
    let prepared_points =
        prepare_prefix_points::<F, E, _>(claims, openings.len(), opening_batch, basis, lp)?;
    for group_index in 0..opening_batch.num_groups() {
        akita_transcript::public_extensions::<F, E, _>(
            grinding.state_mut(),
            akita_types::FoldSite::GroupPoint {
                level,
                group: group_index,
            }
            .id()?,
            claims.group_point(group_index)?,
        )?;
    }
    Ok(FoldClaimMaterial {
        prepared_points,
        openings,
        reduction_final_claims: None,
        reduction_factors: None,
    })
}
