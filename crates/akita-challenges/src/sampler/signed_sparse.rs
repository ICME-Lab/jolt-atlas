//! Sampler for fixed-weight signed sparse ring fold challenges.
//!
//! Sampling chooses `count_pm1 + count_pm2` distinct positions from `0..D`,
//! assigns `count_pm1` random signs at magnitude 1 and the remaining
//! `count_pm2` at magnitude 2. When `count_pm2 == 0` every non-zero
//! coefficient is ±1.

use crate::sampler::position_sample::{sample_distinct_positions_into, DistinctPositionScratch};
use crate::sampler::xof::XofCursor;
use crate::{SparseChallenge, SparseChallengeCoefficients, SparseChallengePositions};
use akita_error::AkitaError;

/// Stack chunk for random sign bytes.
const SIGN_BYTE_CHUNK: usize = 64;

/// Reusable buffers for signed-sparse draws (batch loops and rejection sampling).
pub(crate) struct SignedSparseScratch {
    positions: Vec<u32>,
    coeffs: Vec<i8>,
    position_scratch: DistinctPositionScratch,
    total: usize,
}

impl SignedSparseScratch {
    pub(crate) fn try_new(total: usize) -> Result<Self, AkitaError> {
        let allocation_error = |_| {
            AkitaError::InvalidInput("indexed sparse challenge scratch allocation failed".into())
        };
        let mut positions = Vec::new();
        positions
            .try_reserve_exact(total)
            .map_err(allocation_error)?;
        positions.resize(total, 0);
        let mut coeffs = Vec::new();
        coeffs.try_reserve_exact(total).map_err(allocation_error)?;
        Ok(Self {
            positions,
            coeffs,
            position_scratch: DistinctPositionScratch::new(),
            total,
        })
    }

    /// Draw one signed-sparse candidate into the scratch buffers.
    #[expect(
        clippy::indexing_slicing,
        reason = "`take <= SIGN_BYTE_CHUNK`, and `coeffs` was resized to `total > i`"
    )]
    #[inline]
    pub(crate) fn sample(
        &mut self,
        cursor: &mut XofCursor,
        d: usize,
        count_pm1: usize,
        count_pm2: usize,
    ) -> Result<(), AkitaError> {
        debug_assert_eq!(self.total, count_pm1 + count_pm2);
        sample_distinct_positions_into(cursor, d, &mut self.positions, &mut self.position_scratch)?;
        self.coeffs.resize(self.total, 0);
        let mut sign_bytes = [0u8; SIGN_BYTE_CHUNK];
        let mut written = 0;
        while written < self.total {
            let take = (self.total - written).min(SIGN_BYTE_CHUNK);
            cursor.fill_bytes(&mut sign_bytes[..take]);
            for (offset, &b) in sign_bytes[..take].iter().enumerate() {
                let i = written + offset;
                let magnitude = if i < count_pm1 { 1 } else { 2 };
                self.coeffs[i] = if (b & 1) == 0 { magnitude } else { -magnitude };
            }
            written += take;
        }
        Ok(())
    }

    /// Copy the accepted draw into challenge storage, keeping the scratch
    /// allocations for the next draw.
    pub(crate) fn try_take_challenge(&self) -> Result<SparseChallenge, AkitaError> {
        let allocation_error =
            |_| AkitaError::InvalidInput("indexed sparse challenge allocation failed".into());
        let mut positions = SparseChallengePositions::new();
        positions
            .try_reserve_exact(self.positions.len())
            .map_err(allocation_error)?;
        let mut coeffs = SparseChallengeCoefficients::new();
        coeffs
            .try_reserve_exact(self.coeffs.len())
            .map_err(allocation_error)?;
        positions.extend_from_slice(&self.positions);
        coeffs.extend_from_slice(&self.coeffs);
        Ok(SparseChallenge { positions, coeffs })
    }

    pub(crate) fn positions(&self) -> &[u32] {
        &self.positions
    }

    pub(crate) fn coeffs(&self) -> &[i8] {
        &self.coeffs
    }
}
