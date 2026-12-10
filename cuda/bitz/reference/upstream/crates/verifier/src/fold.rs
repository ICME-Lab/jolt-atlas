//! The fold round: read the column folds, check them, then take the
//! challenge.

use crate::BitZVerifier;
use common::fold::column_fold_binding;
use common::{
    BitzClaimField, Fold, FoldError, LinearClaim, SecurityLevel, column_images, reconstruct,
    row_images,
};
use num_traits::{FromBytes, ToBytes};
use transcript::VerifierState;

/// A fold the verifier rejects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReceiveError {
    /// A record is missing or does not decode.
    MalformedProof,
    /// A fold is above `k_1 (q - 1)`, where its image stops determining it.
    FoldOutOfRange,
    /// The folds do not reconstruct the claimed target.
    TargetMismatch,
    /// The round's parts disagree about the shape.
    Fold(FoldError),
}

impl<F: BitzClaimField> BitZVerifier<F> {
    /// Reads the fold round and checks it.
    ///
    /// The proof carries only the folds; their images are derived here rather than
    /// transmitted, so there is no image to disagree with a fold and no check that
    /// they match. What replaces that check is the range bound: `u -> g^u` is
    /// injective only over `[0, k_1(q-1)]`, so a fold outside it would not
    /// determine the image the grand product then proves.
    ///
    /// The folds are read from the auxiliary stream at the configured count.
    /// After checking the range and target, bind the same ordered bytes before
    /// grinding or drawing the challenge.
    #[tracing::instrument(name = "Verify column folds", skip_all)]
    pub fn receive_fold(
        &self,
        claim: &LinearClaim<F>,
        transcript: &mut VerifierState<'_>,
        security: SecurityLevel,
    ) -> Result<Fold<F::Integer>, ReceiveError> {
        let shape = self.params().shape();

        let folds = (0..shape.columns())
            .map(|_| {
                transcript
                    .hint::<<F::Integer as FromBytes>::Bytes>()
                    .map(|bs| F::Integer::from_le_bytes(&bs))
                    .map_err(|_| ReceiveError::MalformedProof)
            })
            .collect::<Result<Vec<_>, _>>()?;

        if folds.iter().any(|fold| fold > self.fold_bound()) {
            return Err(ReceiveError::FoldOutOfRange);
        }
        if reconstruct(claim, &folds).map_err(ReceiveError::Fold)? != claim.target() {
            return Err(ReceiveError::TargetMismatch);
        }

        transcript.public_message(&column_fold_binding(
            shape.columns(),
            folds.iter().map(ToBytes::to_le_bytes),
        ));
        let images = column_images(self.comb(), &folds);
        let row_images = row_images(self.comb(), &claim.row_exponents());
        transcript
            .grind(
                b"bitz/columns/v1",
                security.grinding_bits(shape.log_columns()),
            )
            .map_err(|_| ReceiveError::MalformedProof)?;
        let zeta = (0..shape.log_columns())
            .map(|_| transcript.verifier_message())
            .collect();

        Fold::new(shape, folds, images, row_images, zeta).map_err(ReceiveError::Fold)
    }
}
