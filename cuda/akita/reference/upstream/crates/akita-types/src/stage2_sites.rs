//! Proof-stream atoms emitted after stage-2 sumcheck challenges.

use crate::GrindingReplay;
use akita_error::AkitaError;
use akita_transcript::{PrivateProofChannel, ProtocolSiteId, SITE_FAMILY_STAGE2};
use core::slice;
use jolt_field::{CanonicalEncoding, ExtField, Field};

fn witness_evaluation_site(level: u32) -> ProtocolSiteId {
    ProtocolSiteId {
        family: SITE_FAMILY_STAGE2,
        level,
        stage: 1,
        ..ProtocolSiteId::default()
    }
}

/// Exchange the stage-2 witness evaluation after all sumcheck challenges.
///
/// The prover emits `evaluation`; the verifier passes a placeholder and gets
/// the received value back.
pub fn stage2_w_eval<F, E, G>(
    grinding: &mut G,
    level: u32,
    mut evaluation: E,
) -> Result<E, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
    G: GrindingReplay<State: PrivateProofChannel<F>>,
{
    grinding.state_mut().exchange_private_extension_group(
        witness_evaluation_site(level),
        slice::from_mut(&mut evaluation),
    )?;
    Ok(evaluation)
}

#[cfg(all(test, feature = "prover"))]
mod tests {
    use super::*;
    use crate::{ProverGrinding, VerifierGrinding};
    use akita_params::{ChallengeFieldOrder, GrindingPlan};
    use akita_transcript::{new_prover_channel, new_verifier_channel};
    use jolt_field::{CanonicalBytes, FpExt4, Prime32Offset99, Ring, Zero};

    type F = Prime32Offset99;
    type E = FpExt4<F>;

    #[test]
    fn stage2_witness_evaluation_is_one_extension_atom() {
        let plan = GrindingPlan::new(
            Vec::new(),
            ChallengeFieldOrder::from_full_capacity(128).unwrap(),
        )
        .unwrap();
        let mut state = new_prover_channel(b"native-stage2");
        let mut prover = ProverGrinding::new(&mut state, &plan);
        let evaluation = E::from_u64(42);
        stage2_w_eval::<F, E, _>(&mut prover, 7, evaluation).unwrap();
        prover.finish().unwrap();
        let proof = state.narg_string().to_vec();
        assert_eq!(proof.len(), E::DEGREE * F::NUM_BYTES);

        let mut state = new_verifier_channel(b"native-stage2", &proof);
        let mut verifier = VerifierGrinding::new(&mut state, &plan);
        assert_eq!(
            stage2_w_eval::<F, E, _>(&mut verifier, 7, E::zero()).unwrap(),
            evaluation
        );
        verifier.finish().unwrap().check_eof(state).unwrap();
    }
}
