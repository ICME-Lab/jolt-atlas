//! Proof-stream grammar for physical-L2 proof values.

use crate::GrindingReplay;
use akita_error::AkitaError;
use akita_transcript::{
    PrivateProofChannel, ProofChannel, ProtocolContextRecord, ProtocolMessageKind, ProtocolSiteId,
    SITE_FAMILY_PHYSICAL_L2,
};
use jolt_field::{CanonicalEncoding, ExtField, Field};

const ROLE_INTEGER: u32 = 1;
const ROLE_SUBCLAIMS: u32 = 2;
const ROLE_VIRTUAL_EVALUATIONS: u32 = 3;

fn site(level: u32, role: u32) -> ProtocolSiteId {
    ProtocolSiteId {
        family: SITE_FAMILY_PHYSICAL_L2,
        level,
        detail: role,
        ..ProtocolSiteId::default()
    }
}

/// Exchange physical-L2 integer and subclaim values before their challenges.
///
/// The verifier passes `subclaims` sized from the schedule (empty in direct
/// mode) and receives the exact response square sum and subclaims in place.
pub fn l2_prefix<F, E, G>(
    grinding: &mut G,
    level: u32,
    response_l2_sq: u128,
    subclaims: &mut [E],
) -> Result<u128, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
    G: GrindingReplay<State: PrivateProofChannel<F>>,
{
    let state = grinding.state_mut();
    // The integer goes out through a plain exchange, which a masking channel
    // would publish, so physical L2 is only admitted on a clear channel.
    if state.is_masked() {
        return Err(AkitaError::InvalidInput(
            "physical L2 norm requires a clear channel".into(),
        ));
    }
    state.context(ProtocolContextRecord::new(
        site(level, ROLE_INTEGER).to_bytes(),
        ProtocolMessageKind::ProofAtoms as u32,
        1,
        16,
        0,
    ));
    let mut integer = response_l2_sq;
    state.exchange(std::slice::from_mut(&mut integer))?;
    state.exchange_private_extension_group(site(level, ROLE_SUBCLAIMS), subclaims)?;
    Ok(integer)
}

/// Exchange schedule-fixed virtual evaluations after fused-sumcheck challenges.
pub fn l2_virtual_evaluations<F, E, G>(
    grinding: &mut G,
    level: u32,
    evaluations: &mut [E],
) -> Result<(), AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
    G: GrindingReplay<State: PrivateProofChannel<F>>,
{
    let state = grinding.state_mut();
    if state.is_masked() {
        return Err(AkitaError::InvalidInput(
            "physical L2 norm requires a clear channel".into(),
        ));
    }
    state.exchange_private_extension_group(site(level, ROLE_VIRTUAL_EVALUATIONS), evaluations)?;
    Ok(())
}

#[cfg(all(test, feature = "prover"))]
mod tests {
    use super::*;
    use crate::{ProverGrinding, VerifierGrinding};
    use akita_params::{ChallengeFieldOrder, GrindingPlan};
    use akita_transcript::{new_prover_channel, new_verifier_channel};
    use jolt_field::{FpExt4, Prime32Offset99, Ring, Zero};

    type F = Prime32Offset99;
    type E = FpExt4<F>;

    #[test]
    fn physical_l2_fixed_claim_vectors_roundtrip() {
        let plan = GrindingPlan::new(
            Vec::new(),
            ChallengeFieldOrder::from_full_capacity(128).unwrap(),
        )
        .unwrap();
        let mut subclaims = [E::from_u64(3), E::from_u64(5)];
        let mut virtuals = [E::from_u64(8), E::from_u64(13), E::from_u64(21)];
        let mut state = new_prover_channel(b"native-l2");
        let mut prover = ProverGrinding::new(&mut state, &plan);
        l2_prefix::<F, E, _>(&mut prover, 4, u128::MAX - 9, &mut subclaims).unwrap();
        l2_virtual_evaluations::<F, E, _>(&mut prover, 4, &mut virtuals).unwrap();
        prover.finish().unwrap();
        let proof = state.narg_string().to_vec();

        let mut state = new_verifier_channel(b"native-l2", &proof);
        let mut verifier = VerifierGrinding::new(&mut state, &plan);
        let mut received_subclaims = [E::zero(); 2];
        assert_eq!(
            l2_prefix::<F, E, _>(&mut verifier, 4, 0, &mut received_subclaims).unwrap(),
            u128::MAX - 9
        );
        assert_eq!(received_subclaims, subclaims);
        let mut received_virtuals = [E::zero(); 3];
        l2_virtual_evaluations::<F, E, _>(&mut verifier, 4, &mut received_virtuals).unwrap();
        assert_eq!(received_virtuals, virtuals);
        verifier.finish().unwrap().check_eof(state).unwrap();
    }
}

#[cfg(test)]
mod masked_tests {
    use super::*;
    use akita_params::GrindingSite;
    use akita_transcript::ChallengeCodec;
    use jolt_field::{FpExt4, Prime32Offset99, Ring};

    type F = Prime32Offset99;
    type E = FpExt4<F>;

    struct MaskedMockChannel {
        touched: bool,
    }

    impl ProofChannel for MaskedMockChannel {
        fn context(&mut self, _record: ProtocolContextRecord) {
            self.touched = true;
        }

        fn public(&mut self, _bytes: &[u8]) {
            self.touched = true;
        }

        fn exchange<T: spongefish::Encoding + spongefish::FromNarg + Copy>(
            &mut self,
            _messages: &mut [T],
        ) -> Result<(), AkitaError> {
            self.touched = true;
            Ok(())
        }

        fn challenges<C: ChallengeCodec>(&mut self, _len: usize) -> Result<Vec<C>, AkitaError> {
            self.touched = true;
            Err(AkitaError::InvalidProof)
        }

        fn challenge_message<T>(
            &mut self,
            _len: usize,
            _decode: impl FnOnce(&[u8]) -> Result<T, AkitaError>,
        ) -> Result<T, AkitaError> {
            self.touched = true;
            Err(AkitaError::InvalidProof)
        }

        fn guard<T>(&mut self, result: Result<T, AkitaError>) -> Result<T, AkitaError> {
            self.touched = true;
            result
        }
    }

    impl<Base: Field + CanonicalEncoding> PrivateProofChannel<Base> for MaskedMockChannel {
        fn exchange_private_extension_group<Ext: ExtField<Base>>(
            &mut self,
            _site: ProtocolSiteId,
            _values: &mut [Ext],
        ) -> Result<(), AkitaError> {
            self.touched = true;
            Ok(())
        }

        fn exchange_public<T: spongefish::Encoding + spongefish::FromNarg + Copy>(
            &mut self,
            _messages: &mut [T],
        ) -> Result<(), AkitaError> {
            self.touched = true;
            Ok(())
        }

        fn is_masked(&self) -> bool {
            true
        }
    }

    struct MaskedMockReplay {
        channel: MaskedMockChannel,
        grinding_touched: bool,
    }

    impl GrindingReplay for MaskedMockReplay {
        type State = MaskedMockChannel;

        fn state_mut(&mut self) -> &mut Self::State {
            &mut self.channel
        }

        fn poison(&mut self) {
            self.grinding_touched = true;
        }

        fn grind_query(&mut self, _site: GrindingSite) -> Result<(), AkitaError> {
            self.grinding_touched = true;
            Err(AkitaError::InvalidProof)
        }
    }

    #[test]
    fn physical_l2_rejects_masked_channel_before_touching_channel() {
        let mut subclaims = [E::from_u64(3), E::from_u64(5)];
        let mut virtuals = [E::from_u64(8), E::from_u64(13)];
        let mut replay = MaskedMockReplay {
            channel: MaskedMockChannel { touched: false },
            grinding_touched: false,
        };

        assert!(matches!(
            l2_prefix::<F, E, _>(&mut replay, 4, 42, &mut subclaims),
            Err(AkitaError::InvalidInput(msg)) if msg.contains("clear channel")
        ));
        assert!(!replay.channel.touched);
        assert!(!replay.grinding_touched);

        assert!(matches!(
            l2_virtual_evaluations::<F, E, _>(&mut replay, 4, &mut virtuals),
            Err(AkitaError::InvalidInput(msg)) if msg.contains("clear channel")
        ));
        assert!(!replay.channel.touched);
        assert!(!replay.grinding_touched);
    }
}
