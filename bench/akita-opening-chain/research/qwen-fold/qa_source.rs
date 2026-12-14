//! I0153 and I0161. One allocation per attention layer or residual stage.
//! Each view covers four attention planes or one residual plane.
//! Akita supplies the signed commitment, packing and opening kernels.
use super::{scalar, F};
use akita_error::AkitaError;
use akita_pcs::custom_source::*;
use std::{borrow::Cow, sync::Arc};
type R<T> = Result<T, AkitaError>;

pub(super) struct Planes {
    words: Arc<Vec<i16>>,
    start: usize,
    n: usize,
}

pub(super) fn chunks(words: &Arc<Vec<i16>>, n: usize) -> impl Iterator<Item = Planes> + '_ {
    assert!((15..=20).contains(&n) && words.len().is_multiple_of(1 << n));
    (0..words.len()).step_by(1 << n).map(move |start| Planes {
        words: Arc::clone(words),
        start,
        n,
    })
}

impl Planes {
    fn data(&self) -> &[i16] {
        &self.words[self.start..][..1 << self.n]
    }
    fn blocks(&self) -> R<SignedBlocks<'_>> {
        SignedBlocks::i16(self.data(), self.n)
    }
}

impl CommitmentSource<F> for Planes {
    fn descriptor(&self) -> R<CommitSourceDescriptor> {
        let len = 1 << self.n;
        CommitSourceDescriptor::new(self.n, len, len, CommitSourceClass::Dense, "akita_signed_blocks")
    }

    fn committed_centered_reach(&self, m: u128, t: u128) -> R<(u128, u128)> {
        // The pinned Fp64 plans always center the entire i16 range.
        let (lo, hi) = self.data().iter().fold((0i16, 0i16), |(a, b), &x| (a.min(x), b.max(x)));
        let reach = (u128::from(lo.unsigned_abs()), hi as u128);
        if t >= m || reach.1 > t || reach.0 >= m - t {
            return Err(AkitaError::InvalidInput("centering outside signed plan".into()));
        }
        Ok(reach)
    }

    fn available_polynomial_types(&self, _: &CommitInnerPlan) -> R<AvailablePolynomialTypes> {
        Ok(AvailablePolynomialTypes::signed_blocks())
    }

    fn represent_as(&self, _: PolynomialTypeSelection, _: &CommitInnerPlan) -> R<PolynomialRepresentation<'_, F>> {
        Ok(PolynomialRepresentation::signed_blocks(self.blocks()?))
    }
}

impl SourceCoefficients<F> for Planes {
    fn source_coefficients(&self) -> R<Cow<'_, [F]>> {
        Ok(Cow::Owned(self.data().iter().map(|&v| scalar(i64::from(v))).collect()))
    }
}

impl RootPolyMeta<F> for Planes {
    fn num_vars(&self) -> usize {
        self.n
    }
}
impl<const N: usize> RootPolyShape<F, N> for Planes {
    fn num_ring_elems(&self) -> usize {
        (1 << self.n) / N
    }
}
impl<const N: usize> RootOpeningSource<F, N> for Planes {
    type OpeningView<'a> = SignedBlocks<'a>;
    type OpeningBatchView<'a> = Vec<SignedBlocks<'a>>;
    fn opening_view(&self) -> R<SignedBlocks<'_>> {
        self.blocks()
    }
    fn opening_batch<'a>(ps: &'a [&'a Self]) -> R<Vec<SignedBlocks<'a>>> {
        ps.iter().map(|p| p.blocks()).collect()
    }
}

#[cfg(test)]
#[test]
fn signed_slices_match_owned() {
    for n in 15..=20 {
        let mut v = vec![1i16; 3 << n];
        v[1 << n..2 << n].fill(-19);
        v[2 << n] = i16::MIN;
        v[(3 << n) - 1] = i16::MAX;
        let mut shared = Arc::new(v);
        let pp: Vec<_> = chunks(&shared, n).collect();
        assert_eq!(pp.len(), 3);
        assert!(Arc::get_mut(&mut shared).is_none());
        for (j, p) in pp.iter().enumerate() {
            assert_eq!(p.data().as_ptr(), shared[j << n..].as_ptr());
            let owned = SignedBlockPoly::i16(p.data().to_vec(), n).unwrap();
            let m = (1u128 << 64) - 59;
            let reach = CommitmentSource::<F>::committed_centered_reach(&owned, m, m / 2).unwrap();
            assert_eq!(p.committed_centered_reach(m, m / 2).unwrap(), reach);
            assert_eq!(
                p.source_coefficients().unwrap(),
                SourceCoefficients::<F>::source_coefficients(&owned).unwrap()
            );
        }
        assert!(pp[2].committed_centered_reach(65535, 32767).is_err());
        drop(shared);
        assert_eq!(pp[2].data()[0], i16::MIN);
    }
}
