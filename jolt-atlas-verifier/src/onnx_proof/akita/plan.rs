use super::opening_error;
use crate::node_view::ModelView;
use crate::onnx_proof::{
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
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

/// Offset applied to signed `i32` advice polynomials (`SoftmaxShift`, `TrigPeriodQuotient`)
/// so every value lies in `[0, 2^32)` for 16-digit base-4 encoding.
pub const I32_BASE4_OFFSET: u64 = 1u64 << 31;

/// Constant shift `2 * (4^B - 1) / 3` where `B = 1 << log_digits` (`log_digits <= 5`).
///
/// Reconstructs `Σ_{k=0}^{B-1} 4^k (s_k + 2) = Σ 4^k s_k + base4_shift_constant(log_digits)`.
pub fn base4_shift_constant(log_digits: usize) -> u64 {
    let bits = 2u32 << log_digits;
    ((2u128 * ((1u128 << bits) - 1)) / 3) as u64
}

/// The original dimensions of a polynomial, before packing into an `AtlasSigned2` super-polynomial.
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
}

/// How an original witness polynomial is encoded inside its packed `AtlasSigned2` super-polynomial.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentEncoding {
    /// One-hot indicator polynomial stored directly in address-major order with values in `{0, 1}`.
    /// Every `Boolean` segment lies inside one of the group's `bool_subcubes`, which is proven
    /// Boolean by [`SuperBooleanityVerifier`].
    Boolean,
    /// Base-4 remainder digit `d ∈ {0, 1, 2, 3}` stored shifted as `s = d - 2 ∈ {-2, -1, 0, 1}`.
    /// Proven in range by [`SuperSigned2RangeVerifier`].
    ShiftedBase4,
    /// Signed (`offset = 2^31`, `log_digits = 4`) or unsigned (`offset = 0`, `log_digits = 5`)
    /// integer decomposed into `1 << log_digits` little-endian shifted base-4 digits stored
    /// contiguously across `1 << (log_digits + orig_vars)` cells.
    Base4Block {
        /// `4` for 16 base-4 digits (`i32`), `5` for 32 base-4 digits (`u64`).
        log_digits: usize,
        /// Constant offset added so every value lies in `[0, 4^(1 << log_digits))`.
        offset: u64,
    },
}

/// Where an original witness polynomial sits inside its packed `AtlasSigned2` super-polynomial.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedSegment {
    /// Original polynomial identifier.
    pub poly: CommittedPoly,
    /// Original total number of variables (address + row for one-hot, row for dense).
    pub orig_vars: usize,
    /// Variables occupied by this segment's aligned block in the packed super-polynomial.
    pub block_vars: usize,
    /// Start cell offset in the packed super-polynomial (a multiple of `1 << block_vars`).
    pub cell_offset: usize,
    /// `cell_offset >> block_vars`: big-endian high prefix bits selecting this block.
    pub segment_index: usize,
    /// Encoding inside the packed super-polynomial.
    pub encoding: SegmentEncoding,
}

/// A power-of-two aligned sub-cube inside a packed `AtlasSigned2` super-polynomial.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlignedSubcube {
    /// Start cell offset in the packed super-polynomial (a multiple of `1 << vars`).
    pub offset: usize,
    /// Number of variables of this sub-cube (`len = 1 << vars`).
    pub vars: usize,
    /// `offset >> vars`: big-endian prefix bits selecting this sub-cube inside the group.
    pub prefix_index: usize,
}

/// One packed `AtlasSigned2` commitment group: a single super-polynomial concatenating all
/// witnesses into power-of-two aligned segments with coefficients in `[-2, 1]`.
pub struct CommitmentGroup {
    /// The arity of the packed super-polynomial.
    pub layout: GroupLayout,
    /// Original witnesses packed into this super-polynomial, in placement order.
    pub segments: Vec<PackedSegment>,
    /// Original witness identifiers, in placement order.
    pub polynomials: Vec<CommittedPoly>,
    /// Power-of-two aligned sub-cubes holding all `Boolean` segments in this group.
    pub bool_subcubes: Vec<AlignedSubcube>,
    /// Power-of-two aligned sub-cubes holding all `ShiftedBase4` and `Base4Block` segments.
    pub base4_subcubes: Vec<AlignedSubcube>,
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

    /// Populate the cached Akita verifier setup from prover preprocessing so verification pays
    /// zero setup overhead.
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

    /// Number of variables of the packed super-polynomial.
    pub fn packed_vars(&self) -> usize {
        self.layout.num_vars()
    }

    pub(super) fn validate_commitment(
        &self,
        commitment: &AkitaCommitment,
    ) -> Result<(), ProofVerifyError> {
        if commitment.layout_digest() != self.digest
            || commitment.num_vars() != self.layout.num_vars()
        {
            return Err(opening_error(
                "Akita commitment does not match the model group",
            ));
        }
        Ok(())
    }
}

/// An atomic power-of-two sub-cube before final placement into an `AtlasSigned2` super-polynomial.
enum PackBlock {
    /// A pre-packed power-of-two sub-cube holding shifted base-4 / base-4-block segments.
    Base4Subcube {
        vars: usize,
        /// `(poly, orig_vars, block_vars, local_offset, encoding)` within the sub-cube.
        entries: Vec<(CommittedPoly, usize, usize, usize, SegmentEncoding)>,
    },
    /// A pre-packed power-of-two Boolean sub-cube holding one or more `Boolean` segments.
    BoolSubcube {
        vars: usize,
        /// `(poly, orig_vars, local_offset)` within the sub-cube.
        entries: Vec<(CommittedPoly, usize, usize)>,
    },
}

impl PackBlock {
    fn block_vars(&self) -> usize {
        match self {
            Self::Base4Subcube { vars, .. } | Self::BoolSubcube { vars, .. } => *vars,
        }
    }

    fn sort_poly(&self) -> Option<CommittedPoly> {
        match self {
            Self::Base4Subcube { entries, .. } => entries.first().map(|e| e.0),
            Self::BoolSubcube { entries, .. } => entries.first().map(|e| e.0),
        }
    }
}

/// The packed commitment layout for an Atlas Akita proof.
pub struct CommitmentPlan {
    /// Packed `AtlasSigned2` super-polynomial groups in deterministic order.
    pub groups: Vec<CommitmentGroup>,
    /// Lookup from original polynomial id to `(group_index, segment)`.
    pub placement: BTreeMap<CommittedPoly, (usize, PackedSegment)>,
}

impl CommitmentPlan {
    /// Pack all original witness shapes into the fewest `AtlasSigned2` (`[-2, 1]`)
    /// super-polynomials (typically one single polynomial for the entire model).
    pub fn new(
        shapes: &BTreeMap<CommittedPoly, WitnessShape>,
        artifacts: Arc<AkitaScheduleArtifacts>,
    ) -> Result<Self, ProofVerifyError> {
        let supported = artifacts.supported_arities();
        let Some(&max_vars) = supported.last() else {
            return Err(opening_error(
                "Akita catalog has no single-polynomial schedules",
            ));
        };
        let max_cells = 1usize
            .checked_shl(max_vars as u32)
            .ok_or_else(|| opening_error("Akita max arity overflow"))?;

        let mut bool_items: Vec<(CommittedPoly, usize)> = Vec::new();
        let mut base4_items: Vec<(CommittedPoly, usize, usize, SegmentEncoding)> = Vec::new();

        for (&poly, &shape) in shapes {
            if shape.k.is_some() {
                bool_items.push((poly, shape.num_vars));
            } else {
                match poly {
                    CommittedPoly::GlobalRemainderDigit(..) => {
                        base4_items.push((
                            poly,
                            shape.num_vars,
                            shape.num_vars,
                            SegmentEncoding::ShiftedBase4,
                        ));
                    }
                    CommittedPoly::SoftmaxShift(..) | CommittedPoly::TrigPeriodQuotient(..) => {
                        base4_items.push((
                            poly,
                            shape.num_vars,
                            shape.num_vars + 4,
                            SegmentEncoding::Base4Block {
                                log_digits: 4,
                                offset: I32_BASE4_OFFSET,
                            },
                        ));
                    }
                    CommittedPoly::RsqrtQuotient(..) => {
                        base4_items.push((
                            poly,
                            shape.num_vars,
                            shape.num_vars + 5,
                            SegmentEncoding::Base4Block {
                                log_digits: 5,
                                offset: 0,
                            },
                        ));
                    }
                    _ => {
                        return Err(opening_error(format!(
                            "unsupported dense witness {poly:?} for AtlasSigned2 packing"
                        )));
                    }
                }
            }
        }

        let mut blocks: Vec<PackBlock> = Vec::new();

        // Pack all Base-4 segments largest-first into power-of-two aligned Base-4 sub-cube(s)
        // so `SuperSigned2Range` runs ONLY over Base-4 cells, never over Boolean cells or padding.
        base4_items.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        let mut cur_b4: Vec<(CommittedPoly, usize, usize, usize, SegmentEncoding)> = Vec::new();
        let mut cur_b4_used = 0usize;
        for (poly, orig_vars, block_vars, encoding) in base4_items {
            let cells = 1usize
                .checked_shl(block_vars as u32)
                .ok_or_else(|| opening_error("base-four witness size overflow"))?;
            if cells > max_cells {
                return Err(opening_error(format!(
                    "base-four witness {poly:?} ({block_vars} vars) exceeds max Akita arity {max_vars}"
                )));
            }
            if !cur_b4.is_empty() && cur_b4_used.saturating_add(cells) > max_cells {
                let vars = cur_b4_used.next_power_of_two().trailing_zeros() as usize;
                blocks.push(PackBlock::Base4Subcube {
                    vars,
                    entries: std::mem::take(&mut cur_b4),
                });
                cur_b4_used = 0;
            }
            debug_assert_eq!(cur_b4_used % cells, 0);
            cur_b4.push((poly, orig_vars, block_vars, cur_b4_used, encoding));
            cur_b4_used += cells;
        }
        if !cur_b4.is_empty() {
            let vars = cur_b4_used.next_power_of_two().trailing_zeros() as usize;
            blocks.push(PackBlock::Base4Subcube {
                vars,
                entries: cur_b4,
            });
        }

        // Pack all Boolean (`OneHot`) segments largest-first into power-of-two aligned
        // Boolean sub-cube(s) so a single compact `SuperBooleanity` sumcheck covers them all.
        bool_items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut cur_bool: Vec<(CommittedPoly, usize, usize)> = Vec::new();
        let mut cur_bool_used = 0usize;
        for (poly, orig_vars) in bool_items {
            let cells = 1usize
                .checked_shl(orig_vars as u32)
                .ok_or_else(|| opening_error("Boolean witness size overflow"))?;
            if cells > max_cells {
                return Err(opening_error(format!(
                    "Boolean witness {poly:?} ({orig_vars} vars) exceeds max Akita arity {max_vars}"
                )));
            }
            if !cur_bool.is_empty() && cur_bool_used.saturating_add(cells) > max_cells {
                let vars = cur_bool_used.next_power_of_two().trailing_zeros() as usize;
                blocks.push(PackBlock::BoolSubcube {
                    vars,
                    entries: std::mem::take(&mut cur_bool),
                });
                cur_bool_used = 0;
            }
            debug_assert_eq!(cur_bool_used % cells, 0);
            cur_bool.push((poly, orig_vars, cur_bool_used));
            cur_bool_used += cells;
        }
        if !cur_bool.is_empty() {
            let vars = cur_bool_used.next_power_of_two().trailing_zeros() as usize;
            blocks.push(PackBlock::BoolSubcube {
                vars,
                entries: cur_bool,
            });
        }

        // Largest sub-cubes first guarantees every sequential offset is naturally aligned
        // to its own power-of-two length.
        blocks.sort_by(|a, b| {
            b.block_vars()
                .cmp(&a.block_vars())
                .then_with(|| a.sort_poly().cmp(&b.sort_poly()))
        });

        let mut groups = Vec::new();
        let mut placement = BTreeMap::new();

        let mut current_segments: Vec<PackedSegment> = Vec::new();
        let mut current_bool_subcubes: Vec<AlignedSubcube> = Vec::new();
        let mut current_base4_subcubes: Vec<AlignedSubcube> = Vec::new();
        let mut next_offset = 0usize;

        let mut flush_group = |segments: Vec<PackedSegment>,
                               bool_subcubes: Vec<AlignedSubcube>,
                               base4_subcubes: Vec<AlignedSubcube>,
                               used_cells: usize|
         -> Result<(), ProofVerifyError> {
            let needed_vars = used_cells.next_power_of_two().trailing_zeros() as usize;
            let Some(&packed_vars) = supported.range(needed_vars..).next() else {
                return Err(opening_error(format!(
                    "no single-polynomial AtlasSigned2 schedule for >= {needed_vars} vars"
                )));
            };
            let layout = GroupLayout::new(packed_vars).map_err(opening_error)?;
            let group_index = groups.len();
            let mut digest = [0u8; 32];
            if let Some(head) = digest.get_mut(..8) {
                head.copy_from_slice(&(group_index as u64).to_le_bytes());
            }
            let setup = AkitaSetupParams::signed2(packed_vars, digest, artifacts.clone());
            let polynomials: Vec<CommittedPoly> = segments.iter().map(|s| s.poly).collect();
            for &seg in &segments {
                placement.insert(seg.poly, (group_index, seg));
            }
            groups.push(CommitmentGroup {
                layout,
                segments,
                polynomials,
                bool_subcubes,
                base4_subcubes,
                setup,
                digest,
                verifier_setup: Mutex::default(),
            });
            Ok(())
        };

        for block in blocks {
            let bvars = block.block_vars();
            let cells = 1usize
                .checked_shl(bvars as u32)
                .ok_or_else(|| opening_error("witness cell count overflow"))?;
            if cells > max_cells {
                return Err(opening_error(format!(
                    "witness block ({bvars} vars) exceeds max Akita arity {max_vars}"
                )));
            }
            if !current_segments.is_empty() && next_offset.saturating_add(cells) > max_cells {
                flush_group(
                    std::mem::take(&mut current_segments),
                    std::mem::take(&mut current_bool_subcubes),
                    std::mem::take(&mut current_base4_subcubes),
                    next_offset,
                )?;
                next_offset = 0;
            }
            debug_assert_eq!(next_offset % cells, 0);
            match block {
                PackBlock::Base4Subcube { vars, entries } => {
                    current_base4_subcubes.push(AlignedSubcube {
                        offset: next_offset,
                        vars,
                        prefix_index: next_offset >> vars,
                    });
                    for (poly, orig_vars, block_vars, local_offset, encoding) in entries {
                        let cell_offset = next_offset + local_offset;
                        current_segments.push(PackedSegment {
                            poly,
                            orig_vars,
                            block_vars,
                            cell_offset,
                            segment_index: cell_offset >> block_vars,
                            encoding,
                        });
                    }
                }
                PackBlock::BoolSubcube { vars, entries } => {
                    current_bool_subcubes.push(AlignedSubcube {
                        offset: next_offset,
                        vars,
                        prefix_index: next_offset >> vars,
                    });
                    for (poly, orig_vars, local_offset) in entries {
                        let cell_offset = next_offset + local_offset;
                        current_segments.push(PackedSegment {
                            poly,
                            orig_vars,
                            block_vars: orig_vars,
                            cell_offset,
                            segment_index: cell_offset >> orig_vars,
                            encoding: SegmentEncoding::Boolean,
                        });
                    }
                }
            }
            next_offset += cells;
        }
        if !current_segments.is_empty() {
            flush_group(
                current_segments,
                current_bool_subcubes,
                current_base4_subcubes,
                next_offset,
            )?;
        }

        Ok(Self { groups, placement })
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

/// Verifier member for sub-cube signed base-4 range check:
/// `0 = Σ_{y ∈ {0,1}^v} eq(r_b4, y) · (P(prefix || y) + 2)(P(prefix || y) + 1)P(prefix || y)(P(prefix || y) - 1)`.
///
/// Proves every entry in the base-4 sub-cube lies in `{-2, -1, 0, 1}`.
pub struct SuperSigned2RangeVerifier {
    group_index: usize,
    subcube: AlignedSubcube,
    r_b4: Vec<AkitaField>,
    produced: RefCell<Option<(Vec<AkitaField>, AkitaField)>>,
}

impl SuperSigned2RangeVerifier {
    /// Draw `r_b4` from the transcript and construct the verifier for `subcube`.
    pub fn draw(
        group_index: usize,
        subcube: AlignedSubcube,
        transcript: &mut impl Transcript,
    ) -> Self {
        let r_b4: Vec<AkitaField> = transcript.challenge_vector(subcube.vars);
        Self {
            group_index,
            subcube,
            r_b4,
            produced: RefCell::new(None),
        }
    }

    /// The group index this check applies to.
    pub fn group_index(&self) -> usize {
        self.group_index
    }

    /// The produced sub-cube opening claim `P(prefix || rho_b4) = c`.
    pub fn opening_claim(&self) -> Result<PackedOpeningClaim, ProofVerifyError> {
        let produced = self.produced.borrow();
        let (point, claim) = produced
            .as_ref()
            .ok_or_else(|| opening_error("missing SuperSigned2Range produced claim"))?;
        Ok(PackedOpeningClaim {
            kind: PackedClaimKind::SubcubePoint {
                subcube: self.subcube,
                point: point.clone(),
            },
            claim: *claim,
        })
    }
}

impl<T: VerifyingTranscript> DynRelationVerifier<AkitaField, T> for SuperSigned2RangeVerifier {
    fn rounds(&self) -> usize {
        self.subcube.vars
    }

    fn degree(&self) -> usize {
        5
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
        let (rho, c) = produced.as_ref().ok_or_else(|| {
            ProofVerifyError::Malformed("SuperSigned2Range claim checked before it was read".into())
        })?;
        let eq = EqPolynomial::mle(&self.r_b4, rho);
        let t = *c * (*c + AkitaField::one());
        let two = AkitaField::one() + AkitaField::one();
        Ok(eq * t * (t - two))
    }

    fn append_produced(
        &self,
        _accumulator: &mut VerifierOpeningAccumulator<AkitaField>,
        transcript: &mut T,
        sumcheck_challenges: &[AkitaField],
    ) -> Result<(), ProofVerifyError> {
        let ch: Vec<AkitaField> = sumcheck_challenges.to_vec().into_opening();
        let rho = low_to_high_point(&ch);
        let claim = transcript.read_scalar()?;
        *self.produced.borrow_mut() = Some((rho, claim));
        Ok(())
    }
}

/// Verifier member for sub-cube Booleanity check:
/// `0 = Σ_{y ∈ {0,1}^v} eq(r_bool, y) · P(prefix || y) · (P(prefix || y) - 1)`.
///
/// Proves every entry in the Boolean sub-cube lies in `{0, 1}`.
pub struct SuperBooleanityVerifier {
    group_index: usize,
    subcube: AlignedSubcube,
    r_bool: Vec<AkitaField>,
    produced: RefCell<Option<(Vec<AkitaField>, AkitaField)>>,
}

impl SuperBooleanityVerifier {
    /// Draw `r_bool` from the transcript and construct the verifier for `subcube`.
    pub fn draw(
        group_index: usize,
        subcube: AlignedSubcube,
        transcript: &mut impl Transcript,
    ) -> Self {
        let r_bool: Vec<AkitaField> = transcript.challenge_vector(subcube.vars);
        Self {
            group_index,
            subcube,
            r_bool,
            produced: RefCell::new(None),
        }
    }

    /// The group index this check applies to.
    pub fn group_index(&self) -> usize {
        self.group_index
    }

    /// The produced opening claim `P(prefix || rho_bool) = c`.
    pub fn opening_claim(&self) -> Result<PackedOpeningClaim, ProofVerifyError> {
        let produced = self.produced.borrow();
        let (point, claim) = produced
            .as_ref()
            .ok_or_else(|| opening_error("missing SuperBooleanity produced claim"))?;
        Ok(PackedOpeningClaim {
            kind: PackedClaimKind::SubcubePoint {
                subcube: self.subcube,
                point: point.clone(),
            },
            claim: *claim,
        })
    }
}

impl<T: VerifyingTranscript> DynRelationVerifier<AkitaField, T> for SuperBooleanityVerifier {
    fn rounds(&self) -> usize {
        self.subcube.vars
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
        let (rho, c) = produced.as_ref().ok_or_else(|| {
            ProofVerifyError::Malformed("SuperBooleanity claim checked before it was read".into())
        })?;
        let eq = EqPolynomial::mle(&self.r_bool, rho);
        Ok(eq * *c * (*c - AkitaField::one()))
    }

    fn append_produced(
        &self,
        _accumulator: &mut VerifierOpeningAccumulator<AkitaField>,
        transcript: &mut T,
        sumcheck_challenges: &[AkitaField],
    ) -> Result<(), ProofVerifyError> {
        let ch: Vec<AkitaField> = sumcheck_challenges.to_vec().into_opening();
        let rho = low_to_high_point(&ch);
        let claim = transcript.read_scalar()?;
        *self.produced.borrow_mut() = Some((rho, claim));
        Ok(())
    }
}

/// Geometry and linear-weight specification for one claim on a packed `AtlasSigned2` polynomial.
#[derive(Clone, Debug)]
pub enum PackedClaimKind {
    /// Original witness segment opening (`Boolean`, `ShiftedBase4`, or `Base4Block`).
    Segment {
        /// Placement and encoding of the original polynomial within its super-polynomial.
        segment: PackedSegment,
        /// Original opening point in the polynomial's own domain.
        orig_point: Vec<AkitaField>,
    },
    /// Direct evaluation claim `P(point) = claim` on the full super-polynomial.
    SuperPoint {
        /// Big-endian evaluation point of length `packed_vars`.
        point: Vec<AkitaField>,
    },
    /// Sub-cube evaluation claim `P(prefix || point) = claim` on one aligned sub-cube.
    SubcubePoint {
        /// The aligned sub-cube inside the super-polynomial.
        subcube: AlignedSubcube,
        /// Big-endian evaluation point of length `subcube.vars`.
        point: Vec<AkitaField>,
    },
}

/// One opening claim on a packed `AtlasSigned2` super-polynomial.
#[derive(Clone, Debug)]
pub struct PackedOpeningClaim {
    /// Claim geometry and weight kind.
    pub kind: PackedClaimKind,
    /// Claimed linear functional value on the shifted super-polynomial `P`.
    pub claim: AkitaField,
}

impl PackedOpeningClaim {
    /// Evaluate this claim's multilinear weight function `W(r_sc)` at the big-endian
    /// sumcheck challenge point `r_sc`.
    pub fn evaluate_weight(
        &self,
        packed_vars: usize,
        r_sc: &[AkitaField],
    ) -> Result<AkitaField, ProofVerifyError> {
        if r_sc.len() != packed_vars {
            return Err(opening_error("opening point does not match group arity"));
        }
        match &self.kind {
            PackedClaimKind::SuperPoint { point } => Ok(EqPolynomial::mle(point, r_sc)),
            PackedClaimKind::SubcubePoint { subcube, point } => {
                let prefix_bits = packed_vars
                    .checked_sub(subcube.vars)
                    .ok_or_else(|| opening_error("sub-cube exceeds packed arity"))?;
                let (r_prefix, r_sub) = r_sc
                    .split_at_checked(prefix_bits)
                    .ok_or_else(|| opening_error("opening point shorter than sub-cube prefix"))?;
                Ok(eq_bits_mle(subcube.prefix_index, r_prefix) * EqPolynomial::mle(point, r_sub))
            }
            PackedClaimKind::Segment {
                segment,
                orig_point,
            } => {
                if orig_point.len() != segment.orig_vars || packed_vars < segment.block_vars {
                    return Err(opening_error(
                        "opening does not match its original Akita witness shape",
                    ));
                }
                let prefix_bits = packed_vars - segment.block_vars;
                let (r_prefix, r_block) = r_sc
                    .split_at_checked(prefix_bits)
                    .ok_or_else(|| opening_error("opening point shorter than segment prefix"))?;
                let prefix_eq = eq_bits_mle(segment.segment_index, r_prefix);
                match segment.encoding {
                    SegmentEncoding::Boolean | SegmentEncoding::ShiftedBase4 => {
                        Ok(prefix_eq * EqPolynomial::mle(orig_point, r_block))
                    }
                    SegmentEncoding::Base4Block { log_digits, .. } => {
                        let (r_dig, r_orig) = r_block
                            .split_at_checked(log_digits)
                            .ok_or_else(|| opening_error("base-4 block shorter than log_digits"))?;
                        let mut dig_factor = AkitaField::one();
                        for (j, &rj) in r_dig.iter().enumerate() {
                            let exp = 1u32 << (log_digits - 1 - j);
                            let pow4 = 1u64 << (2 * exp);
                            dig_factor *= AkitaField::one() + AkitaField::from_u64(pow4 - 1) * rj;
                        }
                        Ok(prefix_eq * dig_factor * EqPolynomial::mle(orig_point, r_orig))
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
    let two = AkitaField::from_u64(2);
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
        if orig_point.len() != segment.orig_vars || group.packed_vars() < segment.block_vars {
            return Err(opening_error(
                "opening does not match its original Akita witness shape",
            ));
        }
        let adjusted_claim = match segment.encoding {
            SegmentEncoding::Boolean => claim,
            SegmentEncoding::ShiftedBase4 => claim - two,
            SegmentEncoding::Base4Block { log_digits, offset } => {
                let shift = AkitaField::from_u64(base4_shift_constant(log_digits));
                if offset != 0 {
                    claim + AkitaField::from_u64(offset) - shift
                } else {
                    claim - shift
                }
            }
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
    packed_vars: usize,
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
            packed_vars: group.packed_vars(),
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
        self.packed_vars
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
        let ch: Vec<AkitaField> = sumcheck_challenges.to_vec().into_opening();
        let challenges = low_to_high_point(&ch);
        let mut weight_eval = AkitaField::default();
        for (claim, &w) in self.claims.iter().zip(&self.weights) {
            weight_eval += w * claim.evaluate_weight(self.packed_vars, &challenges)?;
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
