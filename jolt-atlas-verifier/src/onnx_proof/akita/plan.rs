use super::opening_error;
use crate::node_view::ModelView;
use crate::onnx_proof::{
    coefficient_checks::CoefficientCheck,
    ops::{gather::small::GatherSmallShape, softmax_last_axis::SoftmaxShape},
    range_bucket::range_buckets,
    schedule::Schedule,
};
use atlas_algebra::{
    field::{akita::AkitaField, IntoOpening, One, Ring},
    poly::eq::EqPolynomial,
    utils::{errors::ProofVerifyError, math::Math},
};
use atlas_pcs::akita::{
    AkitaCommitment, AkitaScheduleArtifacts, AkitaScheme, AkitaSetupParams, AkitaVerifierSetup,
    GroupLayout,
};
use atlas_sumcheck::{
    opening_proof::{OpeningId, VerifierOpeningAccumulator},
    relation::{low_to_high_point, DynRelationVerifier},
};
use atlas_trace::Model;
use atlas_transcript::{Transcript, VerifyingTranscript};
use common::{consts::LOG_K_CHUNK, CommittedPoly};
use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex},
};

/// Offset applied to signed `i32` advice polynomials (`SoftmaxShift`, `TrigPeriodQuotient`)
/// so every value lies in `[0, 2^32)` for 8-nibble `OneHot(K=16)` encoding.
pub const I32_NIBBLE_OFFSET: u64 = 1u64 << 31;

/// Maximum total `GlobalRemainderDigit` row count packed into `OneHot(K=16)`.
///
/// Up to `2^23` base-4 digits (`2^22` paired rows), packing digits into the single `OneHot(K=16)`
/// super-polynomial eliminates the `DenseBounded` group completely (~85 KiB proofs, fastest
/// prove and verify). Above `2^23` digits (e.g. long-context attention), `OneHot`'s sparse
/// column-sweep commit grows linearly at ~100 ns/hot_term while `DenseBounded`'s NTT commit
/// stays ~2.5 ns/coeff, so routing digits to `DenseBounded` is 2x-3x faster.
const ONE_HOT_DIGIT_ROW_THRESHOLD: usize = 1 << 23;

/// The original dimensions of a polynomial, before packing into a family super-polynomial.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct WitnessShape {
    num_vars: usize,
    k: Option<usize>,
}

impl WitnessShape {
    pub(super) fn for_model(
        model: &Model,
        poly: CommittedPoly,
        num_vars: usize,
    ) -> Result<Self, ProofVerifyError> {
        let k = match poly {
            CommittedPoly::GatherRa(node) => {
                let shape = GatherSmallShape::for_node(model, &model.view(node))?;
                Some(shape.num_words)
            }
            CommittedPoly::GlobalRemainderDigit(..)
            | CommittedPoly::RsqrtQuotient(..)
            | CommittedPoly::TrigPeriodQuotient(..)
            | CommittedPoly::SoftmaxShift(..) => None,
            CommittedPoly::NodeOutputRaD(..)
            | CommittedPoly::CosRaD(..)
            | CommittedPoly::SinRaD(..)
            | CommittedPoly::TrigDownscaleRaD(..)
            | CommittedPoly::GatherRaD(..)
            | CommittedPoly::SoftmaxAddrRaD(..)
            | CommittedPoly::ActivationClampRaD(..)
            | CommittedPoly::ActivationSmallRaD(..)
            | CommittedPoly::SoftmaxClampRaD(..) => Some(1 << LOG_K_CHUNK),
        };
        Self::new(num_vars, k)
    }

    /// Derive every committed witness shape statically from the model and its compiled schedule,
    /// allowing `Preprocessing::new` to pre-build the commitment plan and Akita setups once.
    pub(super) fn static_shapes(
        model: &Model,
        schedule: &Schedule<AkitaField>,
    ) -> Result<BTreeMap<CommittedPoly, Self>, ProofVerifyError> {
        let buckets = range_buckets(model)?;
        let mut shapes = BTreeMap::new();
        for poly in schedule.committed() {
            let shape = match poly {
                CommittedPoly::GlobalRemainderDigit(bucket_idx, _) => {
                    let bucket = buckets.get(bucket_idx).ok_or_else(|| {
                        opening_error(format!("unknown range bucket {bucket_idx}"))
                    })?;
                    Self::new(bucket.log_t, None)?
                }
                CommittedPoly::GatherRa(node_idx) => {
                    let shape = GatherSmallShape::for_node(model, &model.view(node_idx))?;
                    let num_vars = shape.num_words.log_2() + shape.num_lookups.log_2();
                    Self::new(num_vars, Some(shape.num_words))?
                }
                CommittedPoly::GatherRaD(node_idx, _) => {
                    let node = model.view(node_idx);
                    let idx_input = *node.inputs.get(1).ok_or_else(|| {
                        opening_error(format!("gather node {node_idx} missing indices operand"))
                    })?;
                    let row_vars = model
                        .view(idx_input)
                        .pow2_padded_num_output_elements()
                        .log_2();
                    Self::new(LOG_K_CHUNK + row_vars, Some(1 << LOG_K_CHUNK))?
                }
                CommittedPoly::SoftmaxShift(node_idx) => {
                    let shape = SoftmaxShape::for_node(&model.view(node_idx))?;
                    Self::new(shape.log_f(), None)?
                }
                CommittedPoly::RsqrtQuotient(node_idx)
                | CommittedPoly::TrigPeriodQuotient(node_idx) => {
                    let row_vars = model
                        .view(node_idx)
                        .pow2_padded_num_output_elements()
                        .log_2();
                    Self::new(row_vars, None)?
                }
                CommittedPoly::NodeOutputRaD(node_idx, _)
                | CommittedPoly::CosRaD(node_idx, _)
                | CommittedPoly::SinRaD(node_idx, _)
                | CommittedPoly::TrigDownscaleRaD(node_idx, _)
                | CommittedPoly::SoftmaxAddrRaD(node_idx, _)
                | CommittedPoly::ActivationClampRaD(node_idx, _)
                | CommittedPoly::ActivationSmallRaD(node_idx, _)
                | CommittedPoly::SoftmaxClampRaD(node_idx, _) => {
                    let row_vars = model
                        .view(node_idx)
                        .pow2_padded_num_output_elements()
                        .log_2();
                    Self::new(LOG_K_CHUNK + row_vars, Some(1 << LOG_K_CHUNK))?
                }
            };
            shapes.insert(poly, shape);
        }
        Ok(shapes)
    }

    /// Create the shape of an original dense or sparse witness.
    pub fn new(num_vars: usize, k: Option<usize>) -> Result<Self, ProofVerifyError> {
        if num_vars >= usize::BITS as usize
            || k.is_some_and(|k| !k.is_power_of_two() || k.ilog2() as usize > num_vars)
        {
            return Err(opening_error("invalid original witness shape"));
        }
        Ok(Self { num_vars, k })
    }

    /// The original polynomial arity (including address variables for one-hot witnesses).
    pub fn num_vars(self) -> usize {
        self.num_vars
    }

    /// The original one-hot width, or `None` for dense witnesses.
    pub fn one_hot_width(self) -> Option<usize> {
        self.k
    }

    /// The native Akita one-hot width (`Some(16)` or `Some(256)`), or `None` for dense packing.
    pub fn native_one_hot_width(self) -> Option<usize> {
        self.k.filter(|k| matches!(k, 16 | 256))
    }
}

/// How an original witness polynomial is encoded inside its packed Akita super-polynomial.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentEncoding {
    /// Stored directly in a dense group (`orig_addr_vars == 0`), or as a one-hot segment inside
    /// a `OneHot(K)` group (`orig_addr_vars <= group_addr_vars`; when strictly smaller, leading
    /// zero address coordinates embed the smaller dictionary into `K`).
    Direct {
        /// Original leading address variable count (`0` for dense groups).
        orig_addr_vars: usize,
    },
    /// Native `OneHot(K=16)` segment with address `0` omitted (`Some(0)` stored as `None`),
    /// recovered via `H(0, x) = 1 - Σ_{a=1}^{15} P(a, x)`. Requires `SuperOneHotRowWeight`.
    DirectZeroOmitted,
    /// One-hot segment with `K > 16` (`orig_addr_vars > 4`) embedded into `OneHot(K=16)` by
    /// splitting `a = (a_hi, a_lo)` where `a_lo = a & 15` is the `K=16` address and `a_hi = a >> 4`
    /// indexes `K / 16` row sub-blocks above the original row coordinates.
    SplitOneHot {
        /// Original leading address variable count (`> 4`).
        orig_addr_vars: usize,
    },
    /// High base-4 digit (`a >> 2 = 2*b0 + b1`) of a paired `(hi, lo)` `OneHot(K=16)` segment.
    Base4High,
    /// Low base-4 digit (`a & 3 = 2*b2 + b3`) of a paired `(hi, lo)` `OneHot(K=16)` segment.
    Base4Low,
    /// Signed (`offset = 2^31`) or unsigned (`offset = 0`) integer decomposed into
    /// `1 << log_nibbles` little-endian 4-bit nibbles stored contiguously across
    /// `1 << (log_nibbles + orig_row_vars)` rows of a `OneHot(K=16)` super-polynomial.
    NibbleBlock {
        /// `3` for 8 nibbles (`i32`), `4` for 16 nibbles (`u64`).
        log_nibbles: usize,
        /// Constant offset added so every value lies in `[0, 16^(1 << log_nibbles))`.
        offset: u64,
    },
}

/// Where an original witness polynomial sits inside its packed Akita super-polynomial.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedSegment {
    /// Original polynomial identifier.
    pub poly: CommittedPoly,
    /// Original total number of variables (address + row).
    pub orig_vars: usize,
    /// Row variables occupied by this segment's aligned block in the packed super-polynomial.
    pub block_row_vars: usize,
    /// Row-domain start offset (a multiple of `1 << block_row_vars`).
    pub row_offset: usize,
    /// `row_offset >> block_row_vars`: big-endian high row-prefix bits selecting this block.
    pub segment_index: usize,
    /// Encoding inside the packed super-polynomial.
    pub encoding: SegmentEncoding,
}

impl PackedSegment {
    /// Number of original row variables (excluding original address variables).
    pub fn orig_row_vars(&self) -> usize {
        match self.encoding {
            SegmentEncoding::Direct { orig_addr_vars }
            | SegmentEncoding::SplitOneHot { orig_addr_vars } => self.orig_vars - orig_addr_vars,
            SegmentEncoding::DirectZeroOmitted => self.orig_vars - 4,
            SegmentEncoding::Base4High
            | SegmentEncoding::Base4Low
            | SegmentEncoding::NibbleBlock { .. } => self.orig_vars,
        }
    }
}

/// One packed Akita commitment group: a single super-polynomial concatenating all witnesses
/// of one family into power-of-two aligned segments.
pub struct CommitmentGroup {
    /// The shape of the packed super-polynomial.
    pub layout: GroupLayout,
    /// Original witnesses packed into this super-polynomial, in placement order.
    pub segments: Vec<PackedSegment>,
    /// Original witness identifiers, in placement order.
    pub polynomials: Vec<CommittedPoly>,
    /// Shape-specific setup for a single committed polynomial (`poly_count == 1`).
    pub setup: AkitaSetupParams,
    /// Domain separator for this group's commitment and claims.
    pub digest: [u8; 32],
    verifier_setup: Mutex<Option<Arc<AkitaVerifierSetup>>>,
}

impl CommitmentGroup {
    /// Build or return the cached Akita verifier setup for this group.
    pub fn verifier_setup(&self) -> Result<Arc<AkitaVerifierSetup>, ProofVerifyError> {
        let mut cache = self.verifier_setup.lock().map_err(opening_error)?;
        if let Some(setup) = cache.as_ref() {
            return Ok(setup.clone());
        }
        let setup =
            Arc::new(AkitaScheme::verifier_setup_from_params(&self.setup).map_err(opening_error)?);
        *cache = Some(setup.clone());
        Ok(setup)
    }

    /// Populate the cached Akita verifier setup (e.g. from `AkitaScheme::setup` during prover
    /// preprocessing) so verification pays zero catalog-decoding overhead.
    pub fn set_verifier_setup(
        &self,
        setup: Arc<AkitaVerifierSetup>,
    ) -> Result<(), ProofVerifyError> {
        let mut cache = self.verifier_setup.lock().map_err(opening_error)?;
        if cache.is_none() {
            *cache = Some(setup);
        }
        Ok(())
    }

    /// Number of leading address variables (`0` for dense, `log2(K)` for native one-hot).
    pub fn address_vars(&self) -> usize {
        self.layout
            .one_hot_width()
            .map_or(0, |k| k.ilog2() as usize)
    }

    /// Number of row variables of the packed super-polynomial.
    pub fn packed_row_vars(&self) -> usize {
        self.layout.num_vars() - self.address_vars()
    }

    /// Whether this one-hot group carries zero-omitted or dense-encoded segments and therefore
    /// requires a super-polynomial `RowWeight` check (`S(x) ∈ {0,1}`).
    pub fn needs_row_weight(&self) -> bool {
        self.layout.one_hot_width().is_some()
            && self.segments.iter().any(|seg| {
                !matches!(
                    seg.encoding,
                    SegmentEncoding::Direct { .. } | SegmentEncoding::SplitOneHot { .. }
                )
            })
    }

    /// Get this group's suffix of the batched opening-reduction point.
    pub fn point<'a>(&self, point: &'a [AkitaField]) -> Result<&'a [AkitaField], ProofVerifyError> {
        let prefix = point
            .len()
            .checked_sub(self.layout.num_vars())
            .ok_or_else(|| opening_error("Akita group exceeds the batch opening arity"))?;
        point
            .get(prefix..)
            .ok_or_else(|| opening_error("invalid Akita opening point"))
    }

    pub(super) fn validate_commitment(
        &self,
        commitment: &AkitaCommitment,
    ) -> Result<(), ProofVerifyError> {
        if commitment.layout_digest() != self.digest
            || commitment.num_vars() != self.layout.num_vars()
            || commitment.poly_count() != 1
            || commitment.one_hot_k() != self.layout.one_hot_width().unwrap_or(0)
        {
            return Err(opening_error(
                "Akita commitment does not match the model group",
            ));
        }
        Ok(())
    }
}

/// Supported single-polynomial (`count == 1`) arities in the catalog for `one_hot_width`.
fn supported_single_poly_arities(
    one_hot_width: Option<usize>,
    artifacts: &AkitaScheduleArtifacts,
) -> Result<BTreeSet<usize>, ProofVerifyError> {
    let catalog = match one_hot_width {
        None => artifacts.dense_catalog(),
        Some(k) => artifacts.one_hot_catalog(k),
    }
    .map_err(opening_error)?;
    let mut arities = BTreeSet::new();
    for row in catalog.rows() {
        let profiles = row.profiles();
        if profiles.precommitteds.is_empty() && profiles.final_group.group.num_polynomials() == 1 {
            arities.insert(profiles.final_group.group.num_vars());
        }
    }
    Ok(arities)
}

/// One power-of-two aligned block of rows before placement into a packed super-polynomial.
struct PackBlock {
    block_row_vars: usize,
    entries: Vec<(CommittedPoly, usize, SegmentEncoding)>,
}

/// The packed commitment layout and original coefficient domains for an Atlas Akita proof.
pub struct CommitmentPlan {
    /// Packed super-polynomial groups in deterministic family order.
    pub groups: Vec<CommitmentGroup>,
    /// Lookup from original polynomial id to `(group_index, segment)`.
    pub placement: BTreeMap<CommittedPoly, (usize, PackedSegment)>,
    shapes: BTreeMap<CommittedPoly, WitnessShape>,
}

impl CommitmentPlan {
    /// Pack original witness shapes into the fewest `count = 1` Akita super-polynomials.
    ///
    /// Native `OneHot(K=16)` witnesses, small `GatherRa` (`K <= 16`), paired base-4
    /// `GlobalRemainderDigit` columns, and nibble-decomposed `i32`/`u64` advice polynomials all
    /// pack into `OneHot(K=16)` super-polynomials, avoiding the wide 65-bit `DenseBounded`
    /// preset and degree-5 `DigitRangeProver` on the hot path. `K = 256` uses `OneHot(K=256)`,
    /// and `GatherRa` with `K > 16 && K != 256` (or anything exceeding `OneHot(K=16)` capacity)
    /// falls back to `DenseBounded`.
    pub fn new(
        shapes: &BTreeMap<CommittedPoly, WitnessShape>,
        artifacts: Arc<AkitaScheduleArtifacts>,
    ) -> Result<Self, ProofVerifyError> {
        let supported_k16 = supported_single_poly_arities(Some(16), &artifacts)?;
        let max_rows_k16 = supported_k16
            .last()
            .and_then(|&max_vars| 1usize.checked_shl((max_vars - 4) as u32))
            .unwrap_or(0);

        let mut by_family = BTreeMap::<Option<usize>, Vec<PackBlock>>::new();
        let mut remainder_digits = BTreeMap::<usize, Vec<CommittedPoly>>::new();

        for (&poly, &shape) in shapes {
            match shape.k {
                Some(16) => {
                    let row_vars = shape.num_vars - 4;
                    let rows = 1usize.checked_shl(row_vars as u32);
                    if rows.is_some_and(|r| r <= max_rows_k16) {
                        by_family.entry(Some(16)).or_default().push(PackBlock {
                            block_row_vars: row_vars,
                            entries: vec![(
                                poly,
                                shape.num_vars,
                                SegmentEncoding::DirectZeroOmitted,
                            )],
                        });
                    } else {
                        by_family.entry(None).or_default().push(PackBlock {
                            block_row_vars: shape.num_vars,
                            entries: vec![(
                                poly,
                                shape.num_vars,
                                SegmentEncoding::Direct { orig_addr_vars: 0 },
                            )],
                        });
                    }
                }
                Some(k) if k < 16 => {
                    let orig_addr_vars = k.ilog2() as usize;
                    let row_vars = shape.num_vars - orig_addr_vars;
                    let rows = 1usize.checked_shl(row_vars as u32);
                    if rows.is_some_and(|r| r <= max_rows_k16) {
                        by_family.entry(Some(16)).or_default().push(PackBlock {
                            block_row_vars: row_vars,
                            entries: vec![(
                                poly,
                                shape.num_vars,
                                SegmentEncoding::Direct { orig_addr_vars },
                            )],
                        });
                    } else {
                        by_family.entry(None).or_default().push(PackBlock {
                            block_row_vars: shape.num_vars,
                            entries: vec![(
                                poly,
                                shape.num_vars,
                                SegmentEncoding::Direct { orig_addr_vars: 0 },
                            )],
                        });
                    }
                }
                Some(k) => {
                    let orig_addr_vars = k.ilog2() as usize;
                    let block_row_vars = shape.num_vars - 4;
                    let rows = 1usize.checked_shl(block_row_vars as u32);
                    if rows.is_some_and(|r| r <= max_rows_k16) {
                        by_family.entry(Some(16)).or_default().push(PackBlock {
                            block_row_vars,
                            entries: vec![(
                                poly,
                                shape.num_vars,
                                SegmentEncoding::SplitOneHot { orig_addr_vars },
                            )],
                        });
                    } else if k == 256 {
                        by_family.entry(Some(256)).or_default().push(PackBlock {
                            block_row_vars: shape.num_vars - 8,
                            entries: vec![(
                                poly,
                                shape.num_vars,
                                SegmentEncoding::Direct { orig_addr_vars: 8 },
                            )],
                        });
                    } else {
                        by_family.entry(None).or_default().push(PackBlock {
                            block_row_vars: shape.num_vars,
                            entries: vec![(
                                poly,
                                shape.num_vars,
                                SegmentEncoding::Direct { orig_addr_vars: 0 },
                            )],
                        });
                    }
                }
                None => match poly {
                    CommittedPoly::GlobalRemainderDigit(..) => {
                        remainder_digits
                            .entry(shape.num_vars)
                            .or_default()
                            .push(poly);
                    }
                    CommittedPoly::SoftmaxShift(..) | CommittedPoly::TrigPeriodQuotient(..) => {
                        let block_row_vars = shape.num_vars + 3;
                        let rows = 1usize.checked_shl(block_row_vars as u32);
                        if rows.is_some_and(|r| r <= max_rows_k16) {
                            by_family.entry(Some(16)).or_default().push(PackBlock {
                                block_row_vars,
                                entries: vec![(
                                    poly,
                                    shape.num_vars,
                                    SegmentEncoding::NibbleBlock {
                                        log_nibbles: 3,
                                        offset: I32_NIBBLE_OFFSET,
                                    },
                                )],
                            });
                        } else {
                            by_family.entry(None).or_default().push(PackBlock {
                                block_row_vars: shape.num_vars,
                                entries: vec![(
                                    poly,
                                    shape.num_vars,
                                    SegmentEncoding::Direct { orig_addr_vars: 0 },
                                )],
                            });
                        }
                    }
                    CommittedPoly::RsqrtQuotient(..) => {
                        let block_row_vars = shape.num_vars + 4;
                        let rows = 1usize.checked_shl(block_row_vars as u32);
                        if rows.is_some_and(|r| r <= max_rows_k16) {
                            by_family.entry(Some(16)).or_default().push(PackBlock {
                                block_row_vars,
                                entries: vec![(
                                    poly,
                                    shape.num_vars,
                                    SegmentEncoding::NibbleBlock {
                                        log_nibbles: 4,
                                        offset: 0,
                                    },
                                )],
                            });
                        } else {
                            by_family.entry(None).or_default().push(PackBlock {
                                block_row_vars: shape.num_vars,
                                entries: vec![(
                                    poly,
                                    shape.num_vars,
                                    SegmentEncoding::Direct { orig_addr_vars: 0 },
                                )],
                            });
                        }
                    }
                    _ => {
                        by_family.entry(None).or_default().push(PackBlock {
                            block_row_vars: shape.num_vars,
                            entries: vec![(
                                poly,
                                shape.num_vars,
                                SegmentEncoding::Direct { orig_addr_vars: 0 },
                            )],
                        });
                    }
                },
            }
        }

        // Pair base-4 remainder digits into OneHot(K=16) up to ONE_HOT_DIGIT_ROW_THRESHOLD;
        // above that threshold, route them to DenseBounded where NTT commit is ~40x faster.
        let total_digit_rows: usize =
            remainder_digits
                .iter()
                .fold(0usize, |acc, (&row_vars, polys)| {
                    let rows = 1usize.checked_shl(row_vars as u32).unwrap_or(usize::MAX);
                    acc.saturating_add(rows.saturating_mul(polys.len()))
                });
        let pack_digits_in_one_hot = total_digit_rows <= ONE_HOT_DIGIT_ROW_THRESHOLD;
        for (row_vars, polys) in remainder_digits {
            let rows = 1usize.checked_shl(row_vars as u32);
            if pack_digits_in_one_hot && rows.is_some_and(|r| r <= max_rows_k16) {
                for pair in polys.chunks(2) {
                    let Some(&hi) = pair.first() else {
                        continue;
                    };
                    let mut entries = vec![(hi, row_vars, SegmentEncoding::Base4High)];
                    if let Some(&lo) = pair.get(1) {
                        entries.push((lo, row_vars, SegmentEncoding::Base4Low));
                    }
                    by_family.entry(Some(16)).or_default().push(PackBlock {
                        block_row_vars: row_vars,
                        entries,
                    });
                }
            } else {
                for poly in polys {
                    by_family.entry(None).or_default().push(PackBlock {
                        block_row_vars: row_vars,
                        entries: vec![(
                            poly,
                            row_vars,
                            SegmentEncoding::Direct { orig_addr_vars: 0 },
                        )],
                    });
                }
            }
        }

        let mut groups = Vec::new();
        let mut placement = BTreeMap::new();

        for (one_hot_width, mut blocks) in by_family {
            let address_vars = one_hot_width.map_or(0, |k| k.ilog2() as usize);
            let supported = if one_hot_width == Some(16) {
                supported_k16.clone()
            } else {
                supported_single_poly_arities(one_hot_width, &artifacts)?
            };
            let Some(&max_vars) = supported.last() else {
                return Err(opening_error(
                    "Akita catalog has no single-polynomial schedule for witness family",
                ));
            };
            let max_rows = 1usize
                .checked_shl((max_vars - address_vars) as u32)
                .ok_or_else(|| opening_error("Akita packed row count overflow"))?;

            // Largest blocks first guarantees every sequential offset is naturally aligned
            // to its own power-of-two row length.
            blocks.sort_by(|a, b| {
                b.block_row_vars.cmp(&a.block_row_vars).then_with(|| {
                    a.entries
                        .first()
                        .map(|e| e.0)
                        .cmp(&b.entries.first().map(|e| e.0))
                })
            });

            let mut current_segments: Vec<PackedSegment> = Vec::new();
            let mut next_row_offset = 0usize;

            let mut flush_group = |segments: Vec<PackedSegment>,
                                   used_rows: usize|
             -> Result<(), ProofVerifyError> {
                let min_row_vars = used_rows.next_power_of_two().trailing_zeros() as usize;
                let needed_vars = address_vars + min_row_vars;
                let Some(&packed_vars) = supported.range(needed_vars..).next() else {
                    return Err(opening_error(format!(
                        "no single-polynomial Akita schedule for family {one_hot_width:?} with >= {needed_vars} vars"
                    )));
                };
                let layout = GroupLayout::new(packed_vars, one_hot_width).map_err(opening_error)?;
                let group_index = groups.len();
                let mut digest = [0u8; 32];
                digest[..8].copy_from_slice(&(group_index as u64).to_le_bytes());
                let setup = match one_hot_width {
                    Some(k) => {
                        AkitaSetupParams::one_hot_only(packed_vars, 1, digest, k, artifacts.clone())
                    }
                    None => AkitaSetupParams::dense_only(packed_vars, 1, digest, artifacts.clone()),
                };
                let polynomials: Vec<CommittedPoly> = segments.iter().map(|s| s.poly).collect();
                for &seg in &segments {
                    placement.insert(seg.poly, (group_index, seg));
                }
                groups.push(CommitmentGroup {
                    layout,
                    segments,
                    polynomials,
                    setup,
                    digest,
                    verifier_setup: Mutex::default(),
                });
                Ok(())
            };

            for block in blocks {
                let rows = 1usize
                    .checked_shl(block.block_row_vars as u32)
                    .ok_or_else(|| opening_error("witness row count overflow"))?;
                if rows > max_rows {
                    return Err(opening_error(format!(
                        "witness {:?} ({} block row vars) exceeds max Akita arity {max_vars}",
                        block.entries.first().map(|e| e.0),
                        block.block_row_vars
                    )));
                }
                if !current_segments.is_empty() && next_row_offset.saturating_add(rows) > max_rows {
                    flush_group(std::mem::take(&mut current_segments), next_row_offset)?;
                    next_row_offset = 0;
                }
                debug_assert_eq!(next_row_offset % rows, 0);
                let segment_index = next_row_offset >> block.block_row_vars;
                for (poly, orig_vars, encoding) in block.entries {
                    current_segments.push(PackedSegment {
                        poly,
                        orig_vars,
                        block_row_vars: block.block_row_vars,
                        row_offset: next_row_offset,
                        segment_index,
                        encoding,
                    });
                }
                next_row_offset += rows;
            }
            if !current_segments.is_empty() {
                flush_group(current_segments, next_row_offset)?;
            }
        }

        Ok(Self {
            groups,
            placement,
            shapes: shapes.clone(),
        })
    }

    /// Construct legacy per-polynomial Booleanity and base-four checks ONLY for polynomials
    /// placed in fallback dense (`one_hot_width == None`) groups.
    ///
    /// Polynomials packed into `OneHot(K)` super-polynomials are checked directly at the
    /// super-polynomial level by [`SuperOneHotBooleanityVerifier`] and
    /// [`SuperOneHotRowWeightVerifier`].
    pub fn dense_coefficient_checks(&self) -> Result<Vec<CoefficientCheck>, ProofVerifyError> {
        let mut by_shape = BTreeMap::<WitnessShape, Vec<_>>::new();
        for (&poly, &(group_idx, _)) in &self.placement {
            let Some(group) = self.groups.get(group_idx) else {
                return Err(opening_error("invalid Akita group placement"));
            };
            if group.layout.one_hot_width().is_some() {
                continue;
            }
            let Some(&shape) = self.shapes.get(&poly) else {
                return Err(opening_error("missing Akita witness shape"));
            };
            if shape.k.is_some() || matches!(poly, CommittedPoly::GlobalRemainderDigit(..)) {
                by_shape.entry(shape).or_default().push(poly);
            }
        }
        by_shape
            .into_iter()
            .map(|(shape, polynomials)| {
                if let Some(k) = shape.k {
                    let address = k.ilog2() as usize;
                    CoefficientCheck::one_hot(polynomials, address, shape.num_vars - address)
                } else {
                    CoefficientCheck::base_four(polynomials, shape.num_vars)
                }
            })
            .collect()
    }
}

/// Evaluate `eq(bits(index), r_prefix)` where `bits(index)` is the big-endian representation
/// of `index` over `r_prefix.len()` coordinates.
pub fn eq_bits_mle(index: usize, r_prefix: &[AkitaField]) -> AkitaField {
    let mut acc = AkitaField::one();
    let n = r_prefix.len();
    for (j, &r) in r_prefix.iter().enumerate() {
        let bit = (index >> (n - 1 - j)) & 1;
        acc *= if bit == 1 { r } else { AkitaField::one() - r };
    }
    acc
}

type BoolClaimProduced = (Vec<AkitaField>, Vec<AkitaField>, AkitaField);

/// Verifier member for super-polynomial Booleanity:
/// `0 = Σ_{a, x} eq(r_addr, a) · eq(r_row, x) · P(a, x) · (P(a, x) - 1)`.
pub struct SuperOneHotBooleanityVerifier {
    group_index: usize,
    address_vars: usize,
    packed_row_vars: usize,
    r_addr: Vec<AkitaField>,
    r_row: Vec<AkitaField>,
    produced: RefCell<Option<BoolClaimProduced>>,
}

impl SuperOneHotBooleanityVerifier {
    /// Draw `r_bool` from the transcript and construct the verifier for `group`.
    pub fn draw(
        group_index: usize,
        group: &CommitmentGroup,
        transcript: &mut impl Transcript,
    ) -> Self {
        let address_vars = group.address_vars();
        let packed_row_vars = group.packed_row_vars();
        let r_bool: Vec<AkitaField> = transcript.challenge_vector(address_vars + packed_row_vars);
        let (r_addr, r_row) = r_bool.split_at(address_vars);
        Self {
            group_index,
            address_vars,
            packed_row_vars,
            r_addr: r_addr.to_vec(),
            r_row: r_row.to_vec(),
            produced: RefCell::new(None),
        }
    }

    /// The group index this check applies to.
    pub fn group_index(&self) -> usize {
        self.group_index
    }

    /// The produced direct opening claim `P(rho_addr || rho_row) = c`.
    pub fn opening_claim(&self) -> Result<PackedOpeningClaim, ProofVerifyError> {
        let produced = self.produced.borrow();
        let (addr_point, row_point, claim) = produced
            .as_ref()
            .ok_or_else(|| opening_error("missing SuperOneHotBooleanity produced claim"))?;
        Ok(PackedOpeningClaim {
            kind: PackedClaimKind::SuperPoint {
                addr_point: addr_point.clone(),
                row_point: row_point.clone(),
            },
            claim: *claim,
        })
    }
}

impl<T: VerifyingTranscript> DynRelationVerifier<AkitaField, T> for SuperOneHotBooleanityVerifier {
    fn rounds(&self) -> usize {
        self.address_vars + self.packed_row_vars
    }

    fn degree(&self) -> usize {
        3
    }

    fn input_claim(
        &self,
        _accumulator: &VerifierOpeningAccumulator<AkitaField>,
    ) -> Result<AkitaField, ProofVerifyError> {
        Ok(AkitaField::default())
    }

    fn output_claim(
        &self,
        _accumulator: &VerifierOpeningAccumulator<AkitaField>,
        _sumcheck_challenges: &[AkitaField],
    ) -> Result<AkitaField, ProofVerifyError> {
        let produced = self.produced.borrow();
        let (rho_addr, rho_row, c) = produced.as_ref().ok_or_else(|| {
            ProofVerifyError::Malformed(
                "SuperOneHotBooleanity claim checked before it was read".into(),
            )
        })?;
        let eq =
            EqPolynomial::mle(&self.r_addr, rho_addr) * EqPolynomial::mle(&self.r_row, rho_row);
        Ok(eq * *c * (*c - AkitaField::one()))
    }

    fn append_produced(
        &self,
        _accumulator: &mut VerifierOpeningAccumulator<AkitaField>,
        transcript: &mut T,
        sumcheck_challenges: &[AkitaField],
    ) -> Result<(), ProofVerifyError> {
        let ch: Vec<AkitaField> = sumcheck_challenges.to_vec().into_opening();
        let (ch_addr, ch_row) = ch.split_at(self.address_vars);
        let rho_addr = low_to_high_point(ch_addr);
        let rho_row = low_to_high_point(ch_row);
        let claim = transcript.read_scalar()?;
        *self.produced.borrow_mut() = Some((rho_addr, rho_row, claim));
        Ok(())
    }
}

/// Verifier member for super-polynomial row-weight check:
/// `0 = Σ_x eq(r_rw, x) · S(x) · (S(x) - 1)` where `S(x) = Σ_a P(a, x)`.
///
/// Together with `SuperOneHotBooleanity` (`P(a, x) ∈ {0, 1}`), this guarantees every row of `P`
/// has Hamming weight 0 or 1, so every paired base-4 digit lies in `{0, 1, 2, 3}` and every
/// nibble lies in `{0..15}`.
pub struct SuperOneHotRowWeightVerifier {
    group_index: usize,
    packed_row_vars: usize,
    r_rw: Vec<AkitaField>,
    produced: RefCell<Option<(Vec<AkitaField>, AkitaField)>>,
}

impl SuperOneHotRowWeightVerifier {
    /// Draw `r_rw` from the transcript and construct the verifier for `group`.
    pub fn draw(
        group_index: usize,
        group: &CommitmentGroup,
        transcript: &mut impl Transcript,
    ) -> Self {
        let packed_row_vars = group.packed_row_vars();
        let r_rw: Vec<AkitaField> = transcript.challenge_vector(packed_row_vars);
        Self {
            group_index,
            packed_row_vars,
            r_rw,
            produced: RefCell::new(None),
        }
    }

    /// The group index this check applies to.
    pub fn group_index(&self) -> usize {
        self.group_index
    }

    /// The produced row-sum opening claim `Σ_a P(a, rho_rw) = c`.
    pub fn opening_claim(&self) -> Result<PackedOpeningClaim, ProofVerifyError> {
        let produced = self.produced.borrow();
        let (row_point, claim) = produced
            .as_ref()
            .ok_or_else(|| opening_error("missing SuperOneHotRowWeight produced claim"))?;
        Ok(PackedOpeningClaim {
            kind: PackedClaimKind::SuperRowWeight {
                row_point: row_point.clone(),
            },
            claim: *claim,
        })
    }
}

impl<T: VerifyingTranscript> DynRelationVerifier<AkitaField, T> for SuperOneHotRowWeightVerifier {
    fn rounds(&self) -> usize {
        self.packed_row_vars
    }

    fn degree(&self) -> usize {
        3
    }

    fn input_claim(
        &self,
        _accumulator: &VerifierOpeningAccumulator<AkitaField>,
    ) -> Result<AkitaField, ProofVerifyError> {
        Ok(AkitaField::default())
    }

    fn output_claim(
        &self,
        _accumulator: &VerifierOpeningAccumulator<AkitaField>,
        _sumcheck_challenges: &[AkitaField],
    ) -> Result<AkitaField, ProofVerifyError> {
        let produced = self.produced.borrow();
        let (rho_rw, c) = produced.as_ref().ok_or_else(|| {
            ProofVerifyError::Malformed(
                "SuperOneHotRowWeight claim checked before it was read".into(),
            )
        })?;
        let eq = EqPolynomial::mle(&self.r_rw, rho_rw);
        Ok(eq * *c * (*c - AkitaField::one()))
    }

    fn append_produced(
        &self,
        _accumulator: &mut VerifierOpeningAccumulator<AkitaField>,
        transcript: &mut T,
        sumcheck_challenges: &[AkitaField],
    ) -> Result<(), ProofVerifyError> {
        let ch: Vec<AkitaField> = sumcheck_challenges.to_vec().into_opening();
        let rho_rw = low_to_high_point(&ch);
        let claim = transcript.read_scalar()?;
        *self.produced.borrow_mut() = Some((rho_rw, claim));
        Ok(())
    }
}

/// Geometry and linear-weight specification for one claim on a packed Akita super-polynomial.
#[derive(Clone, Debug)]
pub enum PackedClaimKind {
    /// Original witness segment opening (direct, paired base-4 digit, or nibble block).
    Segment {
        /// Placement and encoding of the original polynomial within its packed super-polynomial.
        segment: PackedSegment,
        /// Original opening point in the polynomial's own domain.
        orig_point: Vec<AkitaField>,
    },
    /// Direct evaluation claim `P(addr_point || row_point) = claim` on the full super-polynomial.
    SuperPoint {
        /// Big-endian address evaluation point.
        addr_point: Vec<AkitaField>,
        /// Big-endian packed row evaluation point.
        row_point: Vec<AkitaField>,
    },
    /// Row-sum claim `Σ_a P(a, row_point) = claim` on the full super-polynomial.
    SuperRowWeight {
        /// Big-endian packed row evaluation point.
        row_point: Vec<AkitaField>,
    },
}

/// One opening claim on a packed Akita super-polynomial.
#[derive(Clone, Debug)]
pub struct PackedOpeningClaim {
    /// Claim geometry and weight kind.
    pub kind: PackedClaimKind,
    /// Claimed linear functional value (already shifted by `+ offset` for `NibbleBlock`).
    pub claim: AkitaField,
}

impl PackedOpeningClaim {
    /// Evaluate this claim's multilinear weight function `W(r_sc)` at the big-endian
    /// sumcheck challenge point `r_sc = (r_addr || r_row)`.
    pub fn evaluate_weight(
        &self,
        address_vars: usize,
        packed_row_vars: usize,
        r_sc: &[AkitaField],
    ) -> Result<AkitaField, ProofVerifyError> {
        let (r_addr, r_row) = r_sc
            .split_at_checked(address_vars)
            .ok_or_else(|| opening_error("opening point shorter than address arity"))?;
        if r_row.len() != packed_row_vars {
            return Err(opening_error(
                "opening point does not match group row arity",
            ));
        }
        match &self.kind {
            PackedClaimKind::SuperPoint {
                addr_point,
                row_point,
            } => Ok(EqPolynomial::mle(addr_point, r_addr) * EqPolynomial::mle(row_point, r_row)),
            PackedClaimKind::SuperRowWeight { row_point } => {
                Ok(EqPolynomial::mle(row_point, r_row))
            }
            PackedClaimKind::Segment {
                segment,
                orig_point,
            } => {
                if orig_point.len() != segment.orig_vars || packed_row_vars < segment.block_row_vars
                {
                    return Err(opening_error(
                        "opening does not match its original Akita witness shape",
                    ));
                }
                let prefix_bits = packed_row_vars - segment.block_row_vars;
                let (r_prefix, r_block) = r_row.split_at(prefix_bits);
                let prefix_eq = eq_bits_mle(segment.segment_index, r_prefix);
                match segment.encoding {
                    SegmentEncoding::Direct { orig_addr_vars } => {
                        let (orig_addr, orig_row) =
                            orig_point.split_at_checked(orig_addr_vars).ok_or_else(|| {
                                opening_error("one-hot opening shorter than address arity")
                            })?;
                        let addr_factor = if address_vars == 0 {
                            AkitaField::one()
                        } else {
                            let pad =
                                address_vars.checked_sub(orig_addr_vars).ok_or_else(|| {
                                    opening_error(
                                        "original address arity exceeds packed address arity",
                                    )
                                })?;
                            let (r_lead, r_tail) =
                                r_addr.split_at_checked(pad).ok_or_else(|| {
                                    opening_error("packed address point shorter than padding")
                                })?;
                            let mut lead = AkitaField::one();
                            for &r in r_lead {
                                lead *= AkitaField::one() - r;
                            }
                            lead * EqPolynomial::mle(orig_addr, r_tail)
                        };
                        Ok(addr_factor * prefix_eq * EqPolynomial::mle(orig_row, r_block))
                    }
                    SegmentEncoding::DirectZeroOmitted => {
                        if address_vars != 4 {
                            return Err(opening_error("DirectZeroOmitted requires OneHot(K=16)"));
                        }
                        let (orig_addr, orig_row) =
                            orig_point.split_at_checked(4).ok_or_else(|| {
                                opening_error("one-hot opening shorter than 4 address vars")
                            })?;
                        let e0 = eq_bits_mle(0, orig_addr);
                        let addr_factor = EqPolynomial::mle(orig_addr, r_addr) - e0;
                        Ok(addr_factor * prefix_eq * EqPolynomial::mle(orig_row, r_block))
                    }
                    SegmentEncoding::SplitOneHot { orig_addr_vars } => {
                        if address_vars != 4 || orig_addr_vars <= 4 {
                            return Err(opening_error("invalid SplitOneHot arity"));
                        }
                        let hi_bits = orig_addr_vars - 4;
                        let (orig_addr, orig_row) =
                            orig_point.split_at_checked(orig_addr_vars).ok_or_else(|| {
                                opening_error("one-hot opening shorter than address arity")
                            })?;
                        let (r_addr_hi, r_addr_lo) = orig_addr.split_at(hi_bits);
                        let (r_block_hi, r_block_row) =
                            r_block.split_at_checked(hi_bits).ok_or_else(|| {
                                opening_error("split one-hot block shorter than hi_bits")
                            })?;
                        Ok(EqPolynomial::mle(r_addr_lo, r_addr)
                            * prefix_eq
                            * EqPolynomial::mle(r_addr_hi, r_block_hi)
                            * EqPolynomial::mle(orig_row, r_block_row))
                    }
                    SegmentEncoding::Base4High => {
                        let &[r0, r1, _, _] = r_addr else {
                            return Err(opening_error("Base4High requires OneHot(K=16)"));
                        };
                        let addr_factor = r0 + r0 + r1;
                        Ok(addr_factor * prefix_eq * EqPolynomial::mle(orig_point, r_block))
                    }
                    SegmentEncoding::Base4Low => {
                        let &[_, _, r2, r3] = r_addr else {
                            return Err(opening_error("Base4Low requires OneHot(K=16)"));
                        };
                        let addr_factor = r2 + r2 + r3;
                        Ok(addr_factor * prefix_eq * EqPolynomial::mle(orig_point, r_block))
                    }
                    SegmentEncoding::NibbleBlock { log_nibbles, .. } => {
                        let &[r0, r1, r2, r3] = r_addr else {
                            return Err(opening_error("NibbleBlock requires OneHot(K=16)"));
                        };
                        let two = r2 + r2;
                        let four = r1 + r1;
                        let four = four + four;
                        let eight = r0 + r0;
                        let eight = eight + eight;
                        let eight = eight + eight;
                        let addr_factor = eight + four + two + r3;
                        let (r_nib, r_orig) =
                            r_block.split_at_checked(log_nibbles).ok_or_else(|| {
                                opening_error("nibble block shorter than log_nibbles")
                            })?;
                        let mut nib_factor = AkitaField::one();
                        for (j, &rj) in r_nib.iter().enumerate() {
                            let exp = 1u32 << (log_nibbles - 1 - j);
                            let pow16 = 1u64 << (4 * exp);
                            nib_factor *= AkitaField::one() + AkitaField::from_u64(pow16 - 1) * rj;
                        }
                        Ok(addr_factor
                            * prefix_eq
                            * nib_factor
                            * EqPolynomial::mle(orig_point, r_orig))
                    }
                }
            }
        }
    }
}

/// Collect every committed opening for `group_index` in deterministic `OpeningId` order,
/// followed by any extra super-polynomial check claims (`extra_claims`) for this group.
pub fn collect_group_openings<'a>(
    plan: &CommitmentPlan,
    group_index: usize,
    openings: impl Iterator<Item = (&'a OpeningId, &'a [AkitaField], AkitaField)>,
    extra_claims: Vec<PackedOpeningClaim>,
) -> Result<Vec<PackedOpeningClaim>, ProofVerifyError> {
    let group = plan
        .groups
        .get(group_index)
        .ok_or_else(|| opening_error("invalid Akita group index"))?;
    let mut collected = Vec::new();
    for (&id, orig_point, claim) in openings {
        let Some(poly) = id.committed_poly() else {
            continue;
        };
        let Some(&(g_idx, segment)) = plan.placement.get(&poly) else {
            continue;
        };
        if g_idx != group_index {
            continue;
        }
        if orig_point.len() != segment.orig_vars || group.packed_row_vars() < segment.block_row_vars
        {
            return Err(opening_error(
                "opening does not match its original Akita witness shape",
            ));
        }
        let adjusted_claim = match segment.encoding {
            SegmentEncoding::DirectZeroOmitted => {
                let (orig_addr, _) = orig_point
                    .split_at_checked(4)
                    .ok_or_else(|| opening_error("one-hot opening shorter than 4 address vars"))?;
                claim - eq_bits_mle(0, orig_addr)
            }
            SegmentEncoding::NibbleBlock { offset, .. } if offset != 0 => {
                claim + AkitaField::from_u64(offset)
            }
            _ => claim,
        };
        collected.push(PackedOpeningClaim {
            kind: PackedClaimKind::Segment {
                segment,
                orig_point: orig_point.to_vec(),
            },
            claim: adjusted_claim,
        });
    }
    collected.extend(extra_claims);
    if collected.is_empty() {
        return Err(opening_error("packed Akita group has no opening claims"));
    }
    Ok(collected)
}

/// Batching powers `[1, rho, rho^2, ..., rho^{n-1}]`.
pub fn rho_powers(rho: AkitaField, count: usize) -> Vec<AkitaField> {
    let mut powers = Vec::with_capacity(count);
    let mut cur = AkitaField::one();
    for _ in 0..count {
        powers.push(cur);
        cur *= rho;
    }
    powers
}

/// Verifier member for reducing all opening claims of one packed super-polynomial `P` to a
/// single evaluation claim `P(r_sc) = c`.
pub struct PackedGroupOpeningVerifier {
    address_vars: usize,
    packed_row_vars: usize,
    claims: Vec<PackedOpeningClaim>,
    weights: Vec<AkitaField>,
    input_claim: AkitaField,
    reduced_claim: Cell<Option<AkitaField>>,
}

impl PackedGroupOpeningVerifier {
    /// Build a verifier member for `claims` on `group`.
    pub fn new(group: &CommitmentGroup, claims: Vec<PackedOpeningClaim>, rho: AkitaField) -> Self {
        let weights = rho_powers(rho, claims.len());
        let input_claim = claims
            .iter()
            .zip(&weights)
            .fold(AkitaField::default(), |acc, (c, &w)| acc + w * c.claim);
        Self {
            address_vars: group.address_vars(),
            packed_row_vars: group.packed_row_vars(),
            claims,
            weights,
            input_claim,
            reduced_claim: Cell::new(None),
        }
    }

    /// The group's reduced evaluation `P(r_sc)`, once read at the end of the sumcheck.
    pub fn reduced_claim(&self) -> Option<AkitaField> {
        self.reduced_claim.get()
    }
}

impl<T: VerifyingTranscript> DynRelationVerifier<AkitaField, T> for PackedGroupOpeningVerifier {
    fn rounds(&self) -> usize {
        self.address_vars + self.packed_row_vars
    }

    fn degree(&self) -> usize {
        2
    }

    fn input_claim(
        &self,
        _accumulator: &VerifierOpeningAccumulator<AkitaField>,
    ) -> Result<AkitaField, ProofVerifyError> {
        Ok(self.input_claim)
    }

    fn output_claim(
        &self,
        _accumulator: &VerifierOpeningAccumulator<AkitaField>,
        sumcheck_challenges: &[AkitaField],
    ) -> Result<AkitaField, ProofVerifyError> {
        let c = self.reduced_claim.get().ok_or_else(|| {
            ProofVerifyError::Malformed(
                "packed Akita group's reduced claim checked before it was read".into(),
            )
        })?;
        let challenges: Vec<AkitaField> = sumcheck_challenges.to_vec().into_opening();
        let mut weight_eval = AkitaField::default();
        for (claim, &w) in self.claims.iter().zip(&self.weights) {
            weight_eval +=
                w * claim.evaluate_weight(self.address_vars, self.packed_row_vars, &challenges)?;
        }
        Ok(weight_eval * c)
    }

    fn append_produced(
        &self,
        _accumulator: &mut VerifierOpeningAccumulator<AkitaField>,
        transcript: &mut T,
        _sumcheck_challenges: &[AkitaField],
    ) -> Result<(), ProofVerifyError> {
        self.reduced_claim.set(Some(transcript.read_scalar()?));
        Ok(())
    }
}
