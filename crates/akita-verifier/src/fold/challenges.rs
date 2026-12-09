//! Fold-challenge draw for every opening group of one recursive level.

use akita_challenges::VerifierFoldDraw;
use akita_error::AkitaError;
use akita_params::{CommittedGroupParams, OpeningClaimsLayout};
use akita_serialization::AkitaSerialize;
use akita_types::{draw_group_fold_challenges, FoldResponseReplay, GroupFoldChallenges};
use jolt_field::{CanonicalEncoding, ExtField, Field};

/// Draw each group's sparse fold challenges for one recursive level: one
/// squeezed message per group, in group order.
pub(crate) fn derive_multi_group_stage1_challenges<F, E, G: FoldResponseReplay>(
    grinding: &mut G,
    level: u32,
    opening_batch: &OpeningClaimsLayout,
    lp: &CommittedGroupParams,
) -> Result<Vec<GroupFoldChallenges>, AkitaError>
where
    F: Field + CanonicalEncoding + AkitaSerialize,
    E: ExtField<F>,
{
    let mut group_challenges = Vec::with_capacity(opening_batch.num_groups());
    for group_index in 0..opening_batch.num_groups() {
        let group_lp = lp.group_params_geometry(opening_batch, group_index)?;
        let k_g = opening_batch.group_layout(group_index)?.num_polynomials();
        let group = u32::try_from(group_index).map_err(|_| AkitaError::InvalidProof)?;
        let drawn = {
            let mut live = VerifierFoldDraw::new(grinding.state_mut(), level, group);
            draw_group_fold_challenges::<F, E, _>(&mut live, &group_lp, k_g)?
                .ok_or(AkitaError::InvalidProof)?
        };
        let coordinate_count = group_lp
            .num_live_blocks()
            .checked_mul(k_g)
            .ok_or(AkitaError::InvalidProof)?;
        grinding.record_fold_challenges(level, group, coordinate_count)?;
        group_challenges.push(drawn);
    }
    Ok(group_challenges)
}
