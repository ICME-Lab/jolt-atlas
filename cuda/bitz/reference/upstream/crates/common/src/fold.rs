//! The column fold, and the round state both sides hold once it closes.

use crypto_primitives::Semiring;
use field::{F128, FixedBasePow};
use poly::DenseMultilinearExtension;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::{BitTable, BitzClaimField, BitzSemiring, LinearClaim, Shape};

const COLUMN_FOLD_LABEL: &[u8] = b"bitz/columns/blake3/v1";
pub const COLUMN_FOLD_BINDING_LEN: usize = COLUMN_FOLD_LABEL.len() + 8 + 32;

/// The Fiat–Shamir record for the ordered, fixed-width column integers.
pub fn column_fold_binding(
    columns: usize,
    records: impl IntoIterator<Item: AsRef<[u8]>>,
) -> [u8; COLUMN_FOLD_BINDING_LEN] {
    let mut hash = blake3::Hasher::new();
    for record in records {
        hash.update(record.as_ref());
    }
    let mut binding = [0; COLUMN_FOLD_BINDING_LEN];
    let label_end = COLUMN_FOLD_LABEL.len();
    binding[..label_end].copy_from_slice(COLUMN_FOLD_LABEL);
    binding[label_end..label_end + 8].copy_from_slice(&(columns as u64).to_le_bytes());
    binding[label_end + 8..].copy_from_slice(hash.finalize().as_bytes());
    binding
}

/// A round whose parts do not describe the shape they belong to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FoldError {
    /// There is not one fold and one image per column, or the challenge is not
    /// one coordinate per column variable.
    ColumnCountMismatch,
    /// There is not one row image per row.
    RowCountMismatch,
}

/// `eta_j = sum_i pi_q^{-1}(v^(1)_i) f_ij`, over the integers.
///
/// Walks the column's words and adds the exponent of each set bit, rather
/// than reading `k_1` bits one at a time.
///
/// `exponents` must be the claim's own — [`LinearClaim::row_exponents`].
/// That is what makes the sum safe: each is below `q` and there are `k_1` of
/// them, so it is at most `k_1 (q - 1)`, which admissibility put below `|K|`.
pub fn fold_column<S: Semiring>(table: &BitTable<'_>, exponents: &[S], column: usize) -> S {
    table
        .column(column)
        .iter()
        .fold((0usize, S::zero()), |(base, mut total), &element| {
            let mut remaining = element;
            while remaining != 0 {
                total += &exponents[base + remaining.trailing_zeros() as usize];
                // Clears the lowest set bit.
                remaining &= remaining - 1;
            }
            (base + BitTable::BITS, total)
        })
        .1
}

/// Every column's fold, in column order.
///
/// Columns are independent and read disjoint slices of the witness, so the
/// only sharing is the read-only `exponents`.
pub fn fold_columns<S: Semiring>(table: &BitTable<'_>, exponents: &[S]) -> Vec<S> {
    let columns = 0..table.shape().columns();
    #[cfg(feature = "parallel")]
    {
        columns
            .into_par_iter()
            .map(|column| fold_column(table, exponents, column))
            .collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        columns
            .map(|column| fold_column(table, exponents, column))
            .collect()
    }
}

/// `g^{eta_j}`, one per column.
///
/// Derived on both sides rather than transmitted. There are `k_2` of these --
/// at most `2^21` -- and each is a windowed exponentiation over the whole
/// 128-bit range, so this is what the round costs once the fold itself runs in
/// parallel.
pub fn column_images<S: BitzSemiring>(comb: &FixedBasePow, folds: &[S]) -> Vec<F128> {
    #[cfg(feature = "parallel")]
    {
        folds
            .par_iter()
            .map(|fold| comb.pow(fold.clone()))
            .collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        folds.iter().map(|fold| comb.pow(fold.clone())).collect()
    }
}

/// `y_i = g^{pi_q^{-1}(v^(1)_i)}`, one per row.
///
/// Derived, never transmitted. There are only `k_1` of these — at most `2^14`
/// under the sizing constraint — so unlike the columns they are cheap to hold.
///
/// Takes the exponents rather than the claim: the fold has already lifted
/// them, and lifting is a pass over `k_1` weights.
pub fn row_images<S>(comb: &FixedBasePow, exponents: &[S]) -> Vec<F128>
where
    S: BitzSemiring,
{
    exponents
        .iter()
        .map(|exponent| comb.pow(exponent.clone()))
        .collect()
}

/// The reconstruction `sum_j v^(2)_j pi_q(eta_j)`, which V requires to equal
/// the claimed `mu`.
///
/// This is what ties the folds back to the caller's claim. Until it holds the
/// folds say nothing about `y`.
///
/// The length is checked rather than zipped away. A short `folds` would
/// otherwise sum over a prefix and return a value that is right for no
/// instance -- and for the common `y = 0` it would look correct.
pub fn reconstruct<F: BitzClaimField>(
    claim: &LinearClaim<F>,
    folds: &[F::Integer],
) -> Result<F, FoldError> {
    if folds.len() != claim.column_weights().len() {
        return Err(FoldError::ColumnCountMismatch);
    }
    Ok(claim
        .column_weights()
        .iter()
        .zip(folds)
        .map(|(weight, fold)| F::from(fold) * weight)
        .sum())
}

/// The state both sides hold once the fold round closes.
///
/// Only `folds` is transmitted. Everything else is derived from it, from the
/// claim, or from the transcript, so the two sides must arrive at
/// identical values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fold<S> {
    /// The column folds `eta_j`, as integers.
    pub folds: Vec<S>,
    /// `g^{eta_j}` over `j in {0,1}^s`, derived on both sides rather than
    /// transmitted. The grand product reads the table; `e0` is its extension
    /// at `zeta`.
    pub images: DenseMultilinearExtension<F128>,
    /// `y_i = g^{pi_q^{-1}(v^(1)_i)}`, one per row.
    pub row_images: Vec<F128>,
    /// The challenge drawn after the images are bound.
    pub zeta: Vec<F128>,
    /// The batched output claim: the multilinear extension of
    /// `j -> g^{eta_j}` evaluated at `zeta`.
    pub e0: F128,
}

impl<S: BitzSemiring> Fold<S> {
    /// Derives `e0` and takes ownership of the round.
    ///
    /// Every length is checked against `shape`, including `row_images`, which
    /// nothing downstream would otherwise notice was short until Step 4
    /// consumed it.
    pub fn new(
        shape: &Shape,
        folds: Vec<S>,
        images: Vec<F128>,
        row_images: Vec<F128>,
        zeta: Vec<F128>,
    ) -> Result<Self, FoldError> {
        if row_images.len() != shape.rows() {
            return Err(FoldError::RowCountMismatch);
        }
        if folds.len() != shape.columns() {
            return Err(FoldError::ColumnCountMismatch);
        }
        // `2^s` evaluations and a point of width `s`: both counts the round
        // otherwise has to assert for itself.
        let images = DenseMultilinearExtension::from_evaluations(shape.log_columns(), images)
            .map_err(|_| FoldError::ColumnCountMismatch)?;
        let e0 = images
            .evaluate(&zeta)
            .map_err(|_| FoldError::ColumnCountMismatch)?;

        Ok(Self {
            folds,
            images,
            row_images,
            zeta,
            e0,
        })
    }
}

#[cfg(test)]
mod tests {
    use field::gf128::smallest_generator;
    use num_traits::{ConstOne, ConstZero};

    use super::*;
    const PACKED_BITS: usize = 128;
    use crate::{BitZParams, Shape};

    const Q114: u128 = (1 << 114) - 11;
    type F = field::Fq<Q114>;

    /// Comb window: `FixedBasePow` always covers the full 128-bit exponent
    /// range, and `win` trades table size against multiplies per call.
    const WINDOW: u32 = 8;

    /// `m = 22`: 128 rows per column, 32768 columns.
    fn shape() -> Shape {
        Shape::new(7, 15).unwrap()
    }

    fn params() -> BitZParams<F> {
        BitZParams::new(shape(), smallest_generator()).unwrap()
    }

    fn comb() -> FixedBasePow {
        FixedBasePow::new(smallest_generator(), WINDOW)
    }

    fn claim(row_weights: Vec<F>, column_weights: Vec<F>) -> LinearClaim<F> {
        LinearClaim::new(&params(), row_weights, column_weights, F::from(0u128)).unwrap()
    }

    fn witness(shape: &Shape, bits: &[(usize, usize)]) -> Vec<F128> {
        let mut packed = vec![F128::ZERO; (1 << shape.log_bits()) / PACKED_BITS];
        for &(row, column) in bits {
            let index = (column << shape.log_rows()) | row;
            let element = &mut packed[index >> 7];
            let offset = index % PACKED_BITS;
            if offset < 64 {
                element.lo |= 1u64 << offset;
            } else {
                element.hi |= 1u64 << (offset - 64);
            }
        }
        packed
    }

    #[test]
    fn a_fold_adds_the_weights_of_the_set_rows() {
        let shape = shape();
        let weights: Vec<u128> = (0..shape.rows()).map(|row| (row as u128) * 1_000).collect();
        let field_weights: Vec<F> = weights.iter().map(|&w| F::from(w)).collect();
        let claim = claim(field_weights, vec![F::ONE; shape.columns()]);

        let packed = witness(&shape, &[(1, 0), (5, 0), (127, 0), (64, 4)]);
        let table = BitTable::new(shape, bytemuck::cast_slice(&packed)).unwrap();

        assert_eq!(
            fold_column(&table, &claim.row_exponents(), 0),
            weights[1] + weights[5] + weights[127]
        );
        assert_eq!(fold_column(&table, &claim.row_exponents(), 4), weights[64]);
        assert_eq!(fold_column(&table, &claim.row_exponents(), 9), 0);
    }

    #[test]
    fn the_widest_fold_reaches_the_shape_bound_without_overflowing() {
        let shape = shape();
        // Every weight at `q - 1` and every bit of the column set.
        let claim = claim(
            vec![F::from(Q114 - 1); shape.rows()],
            vec![F::ONE; shape.columns()],
        );
        let all: Vec<(usize, usize)> = (0..shape.rows()).map(|row| (row, 0)).collect();
        let packed = witness(&shape, &all);
        let table = BitTable::new(shape, bytemuck::cast_slice(&packed)).unwrap();

        assert_eq!(
            fold_column(&table, &claim.row_exponents(), 0),
            params().fold_bound()
        );
    }

    #[test]
    fn the_fold_agrees_with_the_bit_by_bit_definition() {
        let shape = shape();
        let weights: Vec<F> = (0..shape.rows())
            .map(|row| F::from((row as u128 + 1) * (Q114 / 137)))
            .collect();
        let claim = claim(weights, vec![F::ONE; shape.columns()]);

        let bits: Vec<(usize, usize)> = (0..shape.rows())
            .filter(|row| row % 3 == 0 || row % 7 == 1)
            .map(|row| (row, 6))
            .collect();
        let packed = witness(&shape, &bits);
        let table = BitTable::new(shape, bytemuck::cast_slice(&packed)).unwrap();

        let expected: u128 = (0..shape.rows())
            .filter(|&row| table.bit(6, row))
            .map(|row| claim.row_exponents()[row])
            .sum();
        assert_eq!(fold_column(&table, &claim.row_exponents(), 6), expected);
    }

    #[test]
    fn the_reconstruction_reduces_a_fold_that_runs_past_the_modulus() {
        let shape = shape();
        let claim = claim(vec![F::ONE; shape.rows()], vec![F::ONE; shape.columns()]);

        // One column folding to exactly `q` contributes nothing.
        let mut folds = vec![0u128; shape.columns()];
        folds[0] = Q114;
        assert_eq!(reconstruct(&claim, &folds), Ok(F::from(0u128)));

        folds[0] = Q114 + 5;
        assert_eq!(reconstruct(&claim, &folds), Ok(F::from(5u128)));
    }

    #[test]
    fn the_row_images_are_the_generator_raised_to_each_weight() {
        let shape = shape();
        let weights: Vec<F> = (0..shape.rows()).map(|row| F::from(row as u128)).collect();
        let claim = claim(weights, vec![F::ONE; shape.columns()]);
        let comb = comb();

        let images = row_images(&comb, &claim.row_exponents());
        assert_eq!(images.len(), shape.rows());
        assert_eq!(images[0], F128::ONE);
        assert_eq!(images[1], smallest_generator());
        assert_eq!(images[2], smallest_generator() * smallest_generator());
    }

    #[test]
    fn the_reconstruction_refuses_a_fold_vector_that_is_not_one_per_column() {
        let shape = shape();
        let claim = claim(vec![F::ONE; shape.rows()], vec![F::ONE; shape.columns()]);

        // The dangerous case: a short vector would sum over a prefix, and at
        // the common `y = 0` an empty one would look correct.
        assert_eq!(
            reconstruct(&claim, &[]),
            Err(FoldError::ColumnCountMismatch)
        );
        assert_eq!(
            reconstruct(&claim, &vec![0u128; shape.columns() - 1]),
            Err(FoldError::ColumnCountMismatch)
        );
        assert_eq!(
            reconstruct(&claim, &vec![0u128; shape.columns() + 1]),
            Err(FoldError::ColumnCountMismatch)
        );
    }

    /// A round whose lengths all match `shape`, so a test can vary one.
    fn parts(shape: &Shape) -> (Vec<u128>, Vec<F128>, Vec<F128>, Vec<F128>) {
        (
            vec![1u128; shape.columns()],
            vec![F128::new(2, 0); shape.columns()],
            vec![F128::new(3, 0); shape.rows()],
            vec![F128::new(5, 0); shape.log_columns()],
        )
    }

    #[test]
    fn a_round_rejects_parts_that_disagree_with_the_shape() {
        let shape = shape();
        let (folds, images, row_images, zeta) = parts(&shape);

        assert!(
            Fold::new(
                &shape,
                folds.clone(),
                images.clone(),
                row_images.clone(),
                zeta.clone()
            )
            .is_ok()
        );

        let mut short_rows = row_images.clone();
        short_rows.pop();
        assert_eq!(
            Fold::new(
                &shape,
                folds.clone(),
                images.clone(),
                short_rows,
                zeta.clone()
            ),
            Err(FoldError::RowCountMismatch)
        );

        let mut short_folds = folds.clone();
        short_folds.pop();
        assert_eq!(
            Fold::new(
                &shape,
                short_folds,
                images.clone(),
                row_images.clone(),
                zeta.clone()
            ),
            Err(FoldError::ColumnCountMismatch)
        );

        let mut short_images = images.clone();
        short_images.pop();
        assert_eq!(
            Fold::new(
                &shape,
                folds.clone(),
                short_images,
                row_images.clone(),
                zeta.clone()
            ),
            Err(FoldError::ColumnCountMismatch)
        );

        let mut short_zeta = zeta.clone();
        short_zeta.pop();
        assert_eq!(
            Fold::new(&shape, folds, images, row_images, short_zeta),
            Err(FoldError::ColumnCountMismatch)
        );
    }

    #[test]
    fn the_batched_claim_is_the_image_extension_at_the_challenge() {
        // Two variables, so coordinate order is observable -- with one, a
        // swapped challenge could not be told apart.
        let shape = Shape::new(7, 15).unwrap();
        let images: Vec<F128> = (0..shape.columns())
            .map(|column| F128::new(column as u64 + 1, 0))
            .collect();
        let zeta: Vec<F128> = (0..shape.log_columns())
            .map(|index| F128::new(index as u64 + 2, 0))
            .collect();
        let round = Fold::new(
            &shape,
            vec![0_u64; shape.columns()],
            images.clone(),
            vec![F128::ONE; shape.rows()],
            zeta.clone(),
        )
        .unwrap();

        // `sum_c nu_c * eq(c, zeta)`, the extension written out directly.
        let expected: F128 = (0..shape.columns())
            .map(|column| {
                let weight = zeta.iter().enumerate().fold(F128::ONE, |acc, (bit, &z)| {
                    let set = (column >> bit) & 1 == 1;
                    acc * if set { z } else { F128::ONE + z }
                });
                images[column] * weight
            })
            .fold(F128::ZERO, |acc, term| acc + term);
        assert_eq!(round.e0, expected);
    }
}
