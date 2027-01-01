//! Validate Akita payload boundaries before decoding the owned commitment and proof types.

use super::opening_error;
use atlas_algebra::utils::errors::ProofVerifyError;
use atlas_pcs::akita::{AkitaBatchProof, AkitaCommitment};

pub(super) fn decode_commitment(
    bytes: &[u8],
) -> Result<(AkitaCommitment, usize), ProofVerifyError> {
    AkitaCommitment::decode_framed(bytes).map_err(opening_error)
}

pub(super) fn decode_opening_proof(bytes: &[u8]) -> Result<AkitaBatchProof, ProofVerifyError> {
    AkitaBatchProof::decode_exact(bytes).map_err(opening_error)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checks_opening_frame_boundaries() {
        let mut frame = Vec::new();
        frame.extend_from_slice(&[7u8; 32]);
        frame.extend_from_slice(&3u32.to_le_bytes());
        frame.extend_from_slice(&[1, 2, 3]);
        assert!(decode_opening_proof(&frame).is_ok());

        let mut with_trailing = frame.clone();
        with_trailing.push(0);
        assert!(decode_opening_proof(&with_trailing).is_err());

        frame.truncate(frame.len() - 2);
        assert!(decode_opening_proof(&frame).is_err());
    }

    #[test]
    fn rejects_truncated_commitment_frames() {
        assert!(decode_commitment(&[0u8; 10]).is_err());
        let mut bad_len = Vec::new();
        bad_len.extend_from_slice(&[0u8; 32]);
        bad_len.extend_from_slice(&14u32.to_le_bytes());
        bad_len.extend_from_slice(&100u32.to_le_bytes());
        bad_len.extend_from_slice(&[1, 2, 3]);
        assert!(decode_commitment(&bad_len).is_err());
    }
}
