use super::opening_error;
use crate::node_view::ModelView;
use crate::onnx_proof::coefficient_checks::CoefficientCheck;
use atlas_algebra::{
    field::{akita::AkitaField, IntoOpening, One},
    poly::eq::EqPolynomial,
    utils::errors::ProofVerifyError,
};
use atlas_pcs::akita::{
    AkitaCommitment, AkitaScheduleArtifacts, AkitaScheme, AkitaSetupParams, AkitaVerifierSetup,
    GroupLayout,
};
use atlas_sumcheck::{
    opening_proof::{OpeningId, VerifierOpeningAccumulator},
    relation::DynRelationVerifier,
};
use atlas_trace::Model;
use atlas_transcript::VerifyingTranscript;
use common::{consts::LOG_K_CHUNK, CommittedPoly};
use std::{
    cell::Cell,
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex},
};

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
                let shape = super::super::ops::gather::small::GatherSmallShape::for_node(
                    model,
                    &model.view(node),
                )?;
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

    /// The native Akita one-hot width (`Some(16)` or `Some(256)`), or `None` for dense packing.
    pub fn native_one_hot_width(self) -> Option<usize> {
        self.k.filter(|k| matches!(k, 16 | 256))
    }
}

/// Where an original witness polynomial sits inside its packed Akita super-polynomial.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedSegment {
    /// Original polynomial identifier.
    pub poly: CommittedPoly,
    /// Original total number of variables (address + row).
    pub orig_vars: usize,
    /// Row-domain start offset (a multiple of `1 << orig_row_vars`).
    pub row_offset: usize,
    /// `row_offset >> orig_row_vars`: big-endian high row-prefix bits selecting this segment.
    pub segment_index: usize,
}

impl PackedSegment {
    /// Lift an original big-endian opening point into the packed super-polynomial's domain.
    ///
    /// For a dense polynomial (`address_vars == 0`), prepends the big-endian bits of
    /// `segment_index` to `orig_point`. For a native one-hot polynomial, keeps the leading
    /// `address_vars` coordinates first and inserts the big-endian bits of `segment_index`
    /// before the original row coordinates.
    pub fn lift_point(
        &self,
        orig_point: &[AkitaField],
        address_vars: usize,
        packed_vars: usize,
    ) -> Result<Vec<AkitaField>, ProofVerifyError> {
        if orig_point.len() != self.orig_vars || packed_vars < self.orig_vars {
            return Err(opening_error(
                "opening does not match its original Akita witness shape",
            ));
        }
        let prefix_bits = packed_vars - self.orig_vars;
        let (addr, row) = orig_point
            .split_at_checked(address_vars)
            .ok_or_else(|| opening_error("one-hot opening shorter than address arity"))?;
        let mut lifted = Vec::with_capacity(packed_vars);
        lifted.extend_from_slice(addr);
        for bit in (0..prefix_bits).rev() {
            lifted.push(if (self.segment_index >> bit) & 1 == 1 {
                AkitaField::one()
            } else {
                AkitaField::default()
            });
        }
        lifted.extend_from_slice(row);
        Ok(lifted)
    }
}

/// One packed Akita commitment group: a single super-polynomial concatenating all witnesses
/// of one family (dense, K=16 one-hot, or K=256 one-hot) into power-of-two aligned segments.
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
    pub(super) fn verifier_setup(&self) -> Result<Arc<AkitaVerifierSetup>, ProofVerifyError> {
        let mut cache = self.verifier_setup.lock().map_err(opening_error)?;
        if let Some(setup) = cache.as_ref() {
            return Ok(setup.clone());
        }
        let setup =
            Arc::new(AkitaScheme::verifier_setup_from_params(&self.setup).map_err(opening_error)?);
        *cache = Some(setup.clone());
        Ok(setup)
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

/// The packed commitment layout and original coefficient domains for an Atlas Akita proof.
pub struct CommitmentPlan {
    /// Packed super-polynomial groups in deterministic family order (at most one per family
    /// unless a family exceeds the catalog's maximum arity).
    pub groups: Vec<CommitmentGroup>,
    /// Lookup from original polynomial id to `(group_index, segment)`.
    pub placement: BTreeMap<CommittedPoly, (usize, PackedSegment)>,
    shapes: BTreeMap<CommittedPoly, WitnessShape>,
}

impl CommitmentPlan {
    /// Pack original witness shapes into the fewest `count = 1` Akita super-polynomials
    /// (typically one dense group and one per native one-hot width).
    pub fn new(
        shapes: &BTreeMap<CommittedPoly, WitnessShape>,
        artifacts: Arc<AkitaScheduleArtifacts>,
    ) -> Result<Self, ProofVerifyError> {
        let mut by_family = BTreeMap::<Option<usize>, Vec<(CommittedPoly, WitnessShape)>>::new();
        for (&poly, &shape) in shapes {
            by_family
                .entry(shape.native_one_hot_width())
                .or_default()
                .push((poly, shape));
        }

        let mut groups = Vec::new();
        let mut placement = BTreeMap::new();

        for (one_hot_width, mut members) in by_family {
            let address_vars = one_hot_width.map_or(0, |k| k.ilog2() as usize);
            let supported = supported_single_poly_arities(one_hot_width, &artifacts)?;
            let Some(&max_vars) = supported.last() else {
                return Err(opening_error(
                    "Akita catalog has no single-polynomial schedule for witness family",
                ));
            };
            let max_rows = 1usize
                .checked_shl((max_vars - address_vars) as u32)
                .ok_or_else(|| opening_error("Akita packed row count overflow"))?;

            // Largest first guarantees every sequential segment offset is naturally aligned
            // to its own power-of-two row length.
            members.sort_by(|a, b| b.1.num_vars.cmp(&a.1.num_vars).then_with(|| a.0.cmp(&b.0)));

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

            for (poly, shape) in members {
                let orig_row_vars = shape.num_vars - address_vars;
                let rows = 1usize
                    .checked_shl(orig_row_vars as u32)
                    .ok_or_else(|| opening_error("witness row count overflow"))?;
                if rows > max_rows {
                    return Err(opening_error(format!(
                        "witness {poly:?} ({} vars) exceeds max Akita arity {max_vars}",
                        shape.num_vars
                    )));
                }
                if !current_segments.is_empty() && next_row_offset.saturating_add(rows) > max_rows {
                    flush_group(std::mem::take(&mut current_segments), next_row_offset)?;
                    next_row_offset = 0;
                }
                debug_assert_eq!(next_row_offset % rows, 0);
                current_segments.push(PackedSegment {
                    poly,
                    orig_vars: shape.num_vars,
                    row_offset: next_row_offset,
                    segment_index: next_row_offset >> orig_row_vars,
                });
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

    /// Construct the Booleanity and base-four checks in shared transcript order.
    pub fn coefficient_checks(&self) -> Result<Vec<CoefficientCheck>, ProofVerifyError> {
        let mut by_shape = BTreeMap::<WitnessShape, Vec<_>>::new();
        for (&poly, &shape) in &self.shapes {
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

/// One lifted opening claim on a packed Akita super-polynomial.
#[derive(Clone, Debug)]
pub struct PackedOpeningClaim {
    /// Original opening identifier in the accumulator.
    pub opening_id: OpeningId,
    /// Placement of the original polynomial within its packed super-polynomial.
    pub segment: PackedSegment,
    /// Opening point lifted into the packed super-polynomial's domain.
    pub lifted_point: Vec<AkitaField>,
    /// Original opening point in the polynomial's own domain.
    pub orig_point: Vec<AkitaField>,
    /// Claimed evaluation value at `orig_point`.
    pub claim: AkitaField,
}

/// Collect every committed opening for `group_index` in deterministic `OpeningId` order,
/// lifted into that group's packed super-polynomial domain.
pub fn collect_group_openings<'a>(
    plan: &CommitmentPlan,
    group_index: usize,
    openings: impl Iterator<Item = (&'a OpeningId, &'a [AkitaField], AkitaField)>,
) -> Result<Vec<PackedOpeningClaim>, ProofVerifyError> {
    let group = plan
        .groups
        .get(group_index)
        .ok_or_else(|| opening_error("invalid Akita group index"))?;
    let address_vars = group.address_vars();
    let packed_vars = group.layout.num_vars();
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
        let lifted_point = segment.lift_point(orig_point, address_vars, packed_vars)?;
        collected.push(PackedOpeningClaim {
            opening_id: id,
            segment,
            lifted_point,
            orig_point: orig_point.to_vec(),
            claim,
        });
    }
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
    lifted_points: Vec<Vec<AkitaField>>,
    weights: Vec<AkitaField>,
    input_claim: AkitaField,
    reduced_claim: Cell<Option<AkitaField>>,
}

impl PackedGroupOpeningVerifier {
    /// Build a verifier member for `claims` on a packed super-polynomial of `packed_vars` vars.
    pub fn new(packed_vars: usize, claims: &[PackedOpeningClaim], rho: AkitaField) -> Self {
        let weights = rho_powers(rho, claims.len());
        let input_claim = claims
            .iter()
            .zip(&weights)
            .fold(AkitaField::default(), |acc, (c, &w)| acc + w * c.claim);
        let lifted_points = claims.iter().map(|c| c.lifted_point.clone()).collect();
        Self {
            packed_vars,
            lifted_points,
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
        let challenges: Vec<AkitaField> = sumcheck_challenges.to_vec().into_opening();
        let weight_eval = self
            .lifted_points
            .iter()
            .zip(&self.weights)
            .fold(AkitaField::default(), |acc, (pt, &w)| {
                acc + w * EqPolynomial::mle(pt, &challenges)
            });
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
