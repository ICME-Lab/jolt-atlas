//! Pack Atlas witnesses into Akita `OneHot(K=16)` super-polynomials and prove openings on CPU.

use super::coefficient_checks::{BooleanityProver, DigitRangeProver};
use super::{
    prover::{iop, output_claim_at, polynomial_map},
    AtlasSharedPreprocessing, ONNXProof, Prover,
};
use allocative::Allocative;
use atlas_algebra::{
    field::{
        akita::{AkitaAccumulator, AkitaField},
        Accumulator, CanonicalEncoding, One, Ring,
    },
    poly::{
        eq::EqPolynomial,
        multilinear::{BindingOrder, MultilinearPolynomial},
        split_eq::{GruenSplitEqPolynomial, SplitEqUnreducedFold},
        univariate::UnivariatePoly,
    },
    utils::{errors::ProofVerifyError, expanding_table::ExpandingTable},
};
use atlas_pcs::akita::{
    protocol_tag, prover_transcript, AkitaProverSetup, AkitaScheme, CommitmentScheme, Group,
    GroupLayout, Keccak,
};
use atlas_sumcheck::{
    engine::{prover::round_check_failed, prover::ProveRounds, SumcheckError},
    opening_proof::prover::ProverOpeningAccumulator,
    relation::{
        low_to_high_point,
        prover::{prove_relation_batch, DynRelationWitness},
    },
};
use atlas_trace::{trace::ModelExecutionIO, Model, Tensor};
use atlas_transcript::{Blake2bProver, ProvingTranscript, Transcript};
use common::CommittedPoly;
use jolt_atlas_verifier::onnx_proof::akita::{
    collect_group_openings, eq_bits_mle, opening_error, opening_seed, rho_powers, AkitaMessage,
    CommitmentGroup, PackedClaimKind, PackedOpeningClaim, SegmentEncoding, WitnessShape,
    I32_NIBBLE_OFFSET, OPENING_TAG, OUTPUT_SUMCHECK,
};
pub use jolt_atlas_verifier::onnx_proof::akita::{verify, Preprocessing as VerifierPreprocessing};
use rayon::prelude::*;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    sync::{Arc, Mutex},
};

fn witness_shapes(
    polynomials: &BTreeMap<CommittedPoly, MultilinearPolynomial<AkitaField>>,
) -> Result<BTreeMap<CommittedPoly, WitnessShape>, ProofVerifyError> {
    polynomials
        .iter()
        .map(|(&id, polynomial)| {
            let layout = GroupLayout::for_polynomial(polynomial).map_err(opening_error)?;
            let k = match polynomial {
                MultilinearPolynomial::OneHot(poly) => Some(poly.K),
                _ => None,
            };
            Ok((id, WitnessShape::new(layout.num_vars(), k)?))
        })
        .collect()
}

/// Packed super-polynomial witness in compact form (`Option<u8>` for native one-hot groups,
/// `u8` for base-4 digit dense groups).
enum PackedWitness {
    OneHot { indices: Arc<Vec<Option<u8>>> },
    DenseU8 { coeffs: Arc<Vec<u8>> },
    Dense { coeffs: Vec<AkitaField> },
}

enum OneHotPackItem {
    Direct {
        poly: CommittedPoly,
        orig_rows: usize,
        omit_zero: bool,
    },
    SplitOneHot {
        poly: CommittedPoly,
        orig_rows: usize,
    },
    Base4Pair {
        hi: CommittedPoly,
        lo: Option<CommittedPoly>,
        rows: usize,
    },
    NibbleBlock {
        poly: CommittedPoly,
        orig_rows: usize,
        log_nibbles: usize,
        offset: u64,
    },
}

fn read_base4_digit(
    poly: &MultilinearPolynomial<AkitaField>,
    index: usize,
) -> Result<u8, ProofVerifyError> {
    let value = match poly {
        MultilinearPolynomial::U8Scalars(s) => u128::from(s.coeffs[index]),
        other => other
            .get_coeff(index)
            .to_u128_checked()
            .ok_or_else(|| opening_error("base-four digit out of range"))?,
    };
    if value >= 4 {
        return Err(opening_error("base-four digit out of range"));
    }
    Ok(value as u8)
}

fn fill_base4_pair(
    dst: &mut [Option<u8>],
    hi: &MultilinearPolynomial<AkitaField>,
    lo: Option<&MultilinearPolynomial<AkitaField>>,
) -> Result<(), ProofVerifyError> {
    match (hi, lo) {
        (MultilinearPolynomial::U8Scalars(hi_s), Some(MultilinearPolynomial::U8Scalars(lo_s))) => {
            let fill_chunk =
                |chunk: &mut [Option<u8>], offset: usize| -> Result<(), ProofVerifyError> {
                    let h = &hi_s.coeffs[offset..offset + chunk.len()];
                    let l = &lo_s.coeffs[offset..offset + chunk.len()];
                    for ((out, &dh), &dl) in chunk.iter_mut().zip(h).zip(l) {
                        if dh >= 4 || dl >= 4 {
                            return Err(opening_error("base-four digit out of range"));
                        }
                        let combined = (dh << 2) | dl;
                        *out = if combined == 0 { None } else { Some(combined) };
                    }
                    Ok(())
                };
            if dst.len() >= 16384 {
                dst.par_chunks_mut(4096)
                    .enumerate()
                    .try_for_each(|(c, chunk)| fill_chunk(chunk, c * 4096))?;
            } else {
                fill_chunk(dst, 0)?;
            }
            Ok(())
        }
        (MultilinearPolynomial::U8Scalars(hi_s), None) => {
            let fill_chunk =
                |chunk: &mut [Option<u8>], offset: usize| -> Result<(), ProofVerifyError> {
                    let h = &hi_s.coeffs[offset..offset + chunk.len()];
                    for (out, &dh) in chunk.iter_mut().zip(h) {
                        if dh >= 4 {
                            return Err(opening_error("base-four digit out of range"));
                        }
                        let combined = dh << 2;
                        *out = if combined == 0 { None } else { Some(combined) };
                    }
                    Ok(())
                };
            if dst.len() >= 16384 {
                dst.par_chunks_mut(4096)
                    .enumerate()
                    .try_for_each(|(c, chunk)| fill_chunk(chunk, c * 4096))?;
            } else {
                fill_chunk(dst, 0)?;
            }
            Ok(())
        }
        _ => {
            for (i, out) in dst.iter_mut().enumerate() {
                let dh = read_base4_digit(hi, i)?;
                let dl = match lo {
                    Some(lo_poly) => read_base4_digit(lo_poly, i)?,
                    None => 0,
                };
                let combined = (dh << 2) | dl;
                *out = if combined == 0 { None } else { Some(combined) };
            }
            Ok(())
        }
    }
}

fn fill_nibble_block(
    dst: &mut [Option<u8>],
    poly: &MultilinearPolynomial<AkitaField>,
    orig_rows: usize,
    log_nibbles: usize,
    offset: u64,
) -> Result<(), ProofVerifyError> {
    let num_nibbles = 1usize << log_nibbles;
    match poly {
        MultilinearPolynomial::I32Scalars(s) if log_nibbles == 3 && offset == I32_NIBBLE_OFFSET => {
            for x in 0..orig_rows {
                let u = (i64::from(s.coeffs[x]) + offset as i64) as u32;
                for k in 0..8usize {
                    let nib = ((u >> (4 * k)) & 0xF) as u8;
                    dst[k * orig_rows + x] = if nib == 0 { None } else { Some(nib) };
                }
            }
            Ok(())
        }
        MultilinearPolynomial::U64Scalars(s) if log_nibbles == 4 && offset == 0 => {
            for x in 0..orig_rows {
                let u = s.coeffs[x];
                for k in 0..16usize {
                    let nib = ((u >> (4 * k)) & 0xF) as u8;
                    dst[k * orig_rows + x] = if nib == 0 { None } else { Some(nib) };
                }
            }
            Ok(())
        }
        _ => {
            let max_bits = 4 * num_nibbles;
            let shift = AkitaField::from_u64(offset);
            for x in 0..orig_rows {
                let val = (poly.get_coeff(x) + shift)
                    .to_u128_checked()
                    .ok_or_else(|| opening_error("nibble-encoded scalar out of range"))?;
                if max_bits < 128 && (val >> max_bits) != 0 {
                    return Err(opening_error("nibble-encoded scalar exceeds bit width"));
                }
                for k in 0..num_nibbles {
                    let nib = ((val >> (4 * k)) & 0xF) as u8;
                    dst[k * orig_rows + x] = if nib == 0 { None } else { Some(nib) };
                }
            }
            Ok(())
        }
    }
}

/// Build the single packed super-polynomial for `group` from the original witnesses.
#[tracing::instrument(skip_all, name = "akita::pack_group_witness")]
fn pack_group_witness(
    group: &CommitmentGroup,
    originals: &BTreeMap<CommittedPoly, MultilinearPolynomial<AkitaField>>,
) -> Result<(PackedWitness, Group), ProofVerifyError> {
    match group.layout.one_hot_width() {
        Some(k) => {
            let total_rows = 1usize << group.packed_row_vars();
            let mut indices: Vec<Option<u8>> = vec![None; total_rows];

            // Collect non-overlapping block work items sorted by row_offset.
            let mut items: Vec<(usize, usize, OneHotPackItem)> = Vec::new();
            let mut i = 0usize;
            while i < group.segments.len() {
                let seg = group.segments[i];
                let block_rows = 1usize << seg.block_row_vars;
                match seg.encoding {
                    SegmentEncoding::Direct { .. } => {
                        items.push((
                            seg.row_offset,
                            block_rows,
                            OneHotPackItem::Direct {
                                poly: seg.poly,
                                orig_rows: block_rows,
                                omit_zero: false,
                            },
                        ));
                        i += 1;
                    }
                    SegmentEncoding::DirectZeroOmitted => {
                        items.push((
                            seg.row_offset,
                            block_rows,
                            OneHotPackItem::Direct {
                                poly: seg.poly,
                                orig_rows: block_rows,
                                omit_zero: true,
                            },
                        ));
                        i += 1;
                    }
                    SegmentEncoding::SplitOneHot { .. } => {
                        let orig_rows = 1usize << seg.orig_row_vars();
                        items.push((
                            seg.row_offset,
                            block_rows,
                            OneHotPackItem::SplitOneHot {
                                poly: seg.poly,
                                orig_rows,
                            },
                        ));
                        i += 1;
                    }
                    SegmentEncoding::Base4High => {
                        let lo = group
                            .segments
                            .get(i + 1)
                            .filter(|next| {
                                next.row_offset == seg.row_offset
                                    && next.encoding == SegmentEncoding::Base4Low
                            })
                            .map(|next| next.poly);
                        items.push((
                            seg.row_offset,
                            block_rows,
                            OneHotPackItem::Base4Pair {
                                hi: seg.poly,
                                lo,
                                rows: block_rows,
                            },
                        ));
                        i += if lo.is_some() { 2 } else { 1 };
                    }
                    SegmentEncoding::Base4Low => {
                        return Err(opening_error("unpaired Base4Low segment in Akita group"));
                    }
                    SegmentEncoding::NibbleBlock {
                        log_nibbles,
                        offset,
                    } => {
                        let orig_rows = 1usize << seg.orig_row_vars();
                        items.push((
                            seg.row_offset,
                            block_rows,
                            OneHotPackItem::NibbleBlock {
                                poly: seg.poly,
                                orig_rows,
                                log_nibbles,
                                offset,
                            },
                        ));
                        i += 1;
                    }
                }
            }
            items.sort_by_key(|(offset, _, _)| *offset);

            // Split `indices` into strictly disjoint mutable slices so all blocks pack in parallel.
            let mut slices: Vec<(OneHotPackItem, &mut [Option<u8>])> =
                Vec::with_capacity(items.len());
            let mut cursor = 0usize;
            let mut rest = indices.as_mut_slice();
            for (offset, len, item) in items {
                let skip = offset
                    .checked_sub(cursor)
                    .ok_or_else(|| opening_error("overlapping packed Akita segments"))?;
                let (_, after_skip) = rest.split_at_mut(skip);
                let (slice, tail) = after_skip.split_at_mut(len);
                slices.push((item, slice));
                cursor = offset + len;
                rest = tail;
            }

            slices
                .into_par_iter()
                .try_for_each(|(item, dst)| -> Result<(), ProofVerifyError> {
                    match item {
                        OneHotPackItem::Direct {
                            poly,
                            orig_rows,
                            omit_zero,
                        } => {
                            let MultilinearPolynomial::OneHot(oh) = &originals[&poly] else {
                                return Err(opening_error(
                                    "expected one-hot witness in native one-hot Akita group",
                                ));
                            };
                            if oh.nonzero_indices.len() != orig_rows {
                                return Err(opening_error("one-hot witness row length mismatch"));
                            }
                            let convert_chunk = |out: &mut [Option<u8>], src: &[Option<u16>]| -> Result<(), ProofVerifyError> {
                                for (dst_cell, &src_cell) in out.iter_mut().zip(src) {
                                    *dst_cell = match src_cell {
                                        None if omit_zero => {
                                            return Err(opening_error(
                                                "zero-omitted one-hot witness cannot have empty rows",
                                            ));
                                        }
                                        None => None,
                                        Some(0) if omit_zero => None,
                                        Some(a) if usize::from(a) < k => Some(a as u8),
                                        Some(_) => {
                                            return Err(opening_error(
                                                "one-hot index out of range for packed group",
                                            ));
                                        }
                                    };
                                }
                                Ok(())
                            };
                            if dst.len() >= 16384 {
                                dst.par_chunks_mut(4096)
                                    .zip(oh.nonzero_indices.par_chunks(4096))
                                    .try_for_each(|(o, s)| convert_chunk(o, s))?;
                            } else {
                                convert_chunk(dst, &oh.nonzero_indices)?;
                            }
                            Ok(())
                        }
                        OneHotPackItem::SplitOneHot { poly, orig_rows } => {
                            let MultilinearPolynomial::OneHot(oh) = &originals[&poly] else {
                                return Err(opening_error(
                                    "expected one-hot witness for SplitOneHot segment",
                                ));
                            };
                            if oh.nonzero_indices.len() != orig_rows {
                                return Err(opening_error("split one-hot row length mismatch"));
                            }
                            for (x, &src_cell) in oh.nonzero_indices.iter().enumerate() {
                                if let Some(a) = src_cell {
                                    let hi = usize::from(a >> 4);
                                    let lo = (a & 0xF) as u8;
                                    let idx = hi * orig_rows + x;
                                    let slot = dst.get_mut(idx).ok_or_else(|| {
                                        opening_error("split one-hot address out of range")
                                    })?;
                                    *slot = Some(lo);
                                }
                            }
                            Ok(())
                        }
                        OneHotPackItem::Base4Pair { hi, lo, rows } => {
                            debug_assert_eq!(dst.len(), rows);
                            fill_base4_pair(dst, &originals[&hi], lo.as_ref().map(|p| &originals[p]))
                        }
                        OneHotPackItem::NibbleBlock {
                            poly,
                            orig_rows,
                            log_nibbles,
                            offset,
                        } => fill_nibble_block(dst, &originals[&poly], orig_rows, log_nibbles, offset),
                    }
                })?;

            let group_witness =
                Group::from_one_hot_indices(k, indices.clone()).map_err(opening_error)?;
            Ok((
                PackedWitness::OneHot {
                    indices: Arc::new(indices),
                },
                group_witness,
            ))
        }
        None => {
            let total_len = 1usize << group.layout.num_vars();
            let all_u8 = group
                .segments
                .iter()
                .all(|seg| matches!(originals[&seg.poly], MultilinearPolynomial::U8Scalars(_)));
            if all_u8 {
                let mut coeffs = vec![0u8; total_len];
                let mut items: Vec<(usize, usize, CommittedPoly)> = group
                    .segments
                    .iter()
                    .map(|seg| (seg.row_offset, 1usize << seg.block_row_vars, seg.poly))
                    .collect();
                items.sort_by_key(|(offset, _, _)| *offset);
                let mut slices = Vec::with_capacity(items.len());
                let mut cursor = 0usize;
                let mut rest = coeffs.as_mut_slice();
                for (offset, len, poly) in items {
                    let skip = offset
                        .checked_sub(cursor)
                        .ok_or_else(|| opening_error("overlapping packed dense segments"))?;
                    let (_, after_skip) = rest.split_at_mut(skip);
                    let (slice, tail) = after_skip.split_at_mut(len);
                    slices.push((poly, slice));
                    cursor = offset + len;
                    rest = tail;
                }
                slices.into_par_iter().for_each(|(poly, dst)| {
                    if let MultilinearPolynomial::U8Scalars(s) = &originals[&poly] {
                        dst.copy_from_slice(&s.coeffs);
                    }
                });
                let group_witness = Group::from_dense_u8(&coeffs).map_err(opening_error)?;
                Ok((
                    PackedWitness::DenseU8 {
                        coeffs: Arc::new(coeffs),
                    },
                    group_witness,
                ))
            } else {
                let mut coeffs = vec![AkitaField::default(); total_len];
                for seg in &group.segments {
                    let poly_coeffs = originals[&seg.poly].coeffs();
                    let len = poly_coeffs.len();
                    coeffs[seg.row_offset..seg.row_offset + len].copy_from_slice(&poly_coeffs);
                }
                let packed = MultilinearPolynomial::from(coeffs.clone());
                let group_witness = Group::new(&[&packed]).map_err(opening_error)?;
                Ok((PackedWitness::Dense { coeffs }, group_witness))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Super-polynomial Booleanity & RowWeight provers (SVO / LUT16 accelerated)
// ---------------------------------------------------------------------------

#[derive(Allocative)]
enum SuperBoolRowState {
    AddressPhase,
    SparseK16 { bound_table: Box<[AkitaField; 17]> },
    SparseGeneric { bound_table: Vec<AkitaField> },
    Dense(Vec<AkitaField>),
}

/// Prover for `0 = Σ_{a, x} eq(r_addr, a) · eq(r_row, x) · P(a, x) · (P(a, x) - 1)` on one
/// packed `OneHot(K)` super-polynomial `P`.
#[derive(Allocative)]
struct SuperOneHotBooleanityProver {
    group_index: usize,
    k: usize,
    address_vars: usize,
    packed_row_vars: usize,
    #[allocative(skip)]
    address_eq: GruenSplitEqPolynomial<AkitaField>,
    #[allocative(skip)]
    row_eq: GruenSplitEqPolynomial<AkitaField>,
    address_sums: Vec<AkitaField>,
    #[allocative(skip)]
    indices: Arc<Vec<Option<u8>>>,
    bound_addresses: ExpandingTable<AkitaField>,
    row_state: SuperBoolRowState,
    final_claim: Option<AkitaField>,
    produced_point: Option<(Vec<AkitaField>, Vec<AkitaField>)>,
}

impl SuperOneHotBooleanityProver {
    fn new(
        group_index: usize,
        group: &CommitmentGroup,
        indices: Arc<Vec<Option<u8>>>,
        transcript: &mut impl Transcript,
    ) -> Self {
        let k = group
            .layout
            .one_hot_width()
            .expect("SuperOneHotBooleanityProver requires a one-hot group");
        let address_vars = group.address_vars();
        let packed_row_vars = group.packed_row_vars();
        let r_bool: Vec<AkitaField> = transcript.challenge_vector(address_vars + packed_row_vars);
        let (r_addr, r_row) = r_bool.split_at(address_vars);
        let address_eq = GruenSplitEqPolynomial::new(r_addr, BindingOrder::LowToHigh);
        let row_eq = GruenSplitEqPolynomial::new(r_row, BindingOrder::LowToHigh);
        let row_weights = EqPolynomial::evals(r_row);

        let address_sums = if indices.len() >= 16384 {
            indices
                .par_chunks(4096)
                .zip(row_weights.par_chunks(4096))
                .fold(
                    || vec![AkitaField::default(); k],
                    |mut sums, (idx_chunk, w_chunk)| {
                        for (&idx, &w) in idx_chunk.iter().zip(w_chunk) {
                            if let Some(a) = idx {
                                sums[usize::from(a)] += w;
                            }
                        }
                        sums
                    },
                )
                .reduce(
                    || vec![AkitaField::default(); k],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b) {
                            *x += y;
                        }
                        a
                    },
                )
        } else {
            let mut sums = vec![AkitaField::default(); k];
            for (&idx, &w) in indices.iter().zip(&row_weights) {
                if let Some(a) = idx {
                    sums[usize::from(a)] += w;
                }
            }
            sums
        };

        let mut bound_addresses = ExpandingTable::new(k, BindingOrder::LowToHigh);
        bound_addresses.reset(AkitaField::one());

        Self {
            group_index,
            k,
            address_vars,
            packed_row_vars,
            address_eq,
            row_eq,
            address_sums,
            indices,
            bound_addresses,
            row_state: SuperBoolRowState::AddressPhase,
            final_claim: None,
            produced_point: None,
        }
    }

    fn init_row_phase(&mut self) {
        let addresses = self.bound_addresses.clone_values();
        self.address_sums.clear();
        if self.packed_row_vars == 0 {
            let eval = self.indices[0].map_or(AkitaField::default(), |a| addresses[usize::from(a)]);
            self.row_state = SuperBoolRowState::Dense(vec![eval]);
            self.final_claim = Some(eval);
            return;
        }
        if self.k == 16 {
            let mut bound_table = Box::new([AkitaField::default(); 17]);
            bound_table[1..17].copy_from_slice(&addresses);
            self.row_state = SuperBoolRowState::SparseK16 { bound_table };
        } else {
            self.row_state = SuperBoolRowState::SparseGeneric {
                bound_table: addresses,
            };
        }
    }

    fn bind(&mut self, challenge: AkitaField, round: usize) {
        if round < self.address_vars {
            self.address_eq.bind(challenge);
            self.bound_addresses.update(challenge);
            if round + 1 == self.address_vars {
                self.init_row_phase();
            }
            return;
        }

        self.row_eq.bind(challenge);
        match &mut self.row_state {
            SuperBoolRowState::AddressPhase => unreachable!(),
            SuperBoolRowState::SparseK16 { bound_table } => {
                let mut bind_lut = [AkitaField::default(); 289];
                for i in 0..17 {
                    let v0 = bound_table[i];
                    for j in 0..17 {
                        bind_lut[i * 17 + j] = v0 + challenge * (bound_table[j] - v0);
                    }
                }
                let half = self.indices.len() / 2;
                let rows: Vec<AkitaField> = if half >= 4096 {
                    (0..half)
                        .into_par_iter()
                        .map(|i| {
                            let i0 = self.indices[2 * i].map_or(0usize, |a| usize::from(a) + 1);
                            let i1 = self.indices[2 * i + 1].map_or(0usize, |a| usize::from(a) + 1);
                            bind_lut[i0 * 17 + i1]
                        })
                        .collect()
                } else {
                    (0..half)
                        .map(|i| {
                            let i0 = self.indices[2 * i].map_or(0usize, |a| usize::from(a) + 1);
                            let i1 = self.indices[2 * i + 1].map_or(0usize, |a| usize::from(a) + 1);
                            bind_lut[i0 * 17 + i1]
                        })
                        .collect()
                };
                self.row_state = SuperBoolRowState::Dense(rows);
            }
            SuperBoolRowState::SparseGeneric { bound_table } => {
                let half = self.indices.len() / 2;
                let rows: Vec<AkitaField> = (0..half)
                    .into_par_iter()
                    .map(|i| {
                        let v0 = self.indices[2 * i]
                            .map_or(AkitaField::default(), |a| bound_table[usize::from(a)]);
                        let v1 = self.indices[2 * i + 1]
                            .map_or(AkitaField::default(), |a| bound_table[usize::from(a)]);
                        v0 + challenge * (v1 - v0)
                    })
                    .collect();
                self.row_state = SuperBoolRowState::Dense(rows);
            }
            SuperBoolRowState::Dense(rows) => {
                bind_low_to_high(rows, challenge);
            }
        }
    }

    fn address_round(
        &self,
        round: usize,
        claim: AkitaField,
    ) -> Result<UnivariatePoly<AkitaField>, AkitaField> {
        let half = 1 << round;
        let block_size = 2 * half;
        let [constant, leading] = self.address_eq.par_fold_out_in_unreduced::<2>(&|block| {
            let sums = &self.address_sums[block * block_size..][..block_size];
            let mut constant = AkitaField::default();
            let mut leading = AkitaField::default();
            for (index, &weight) in sums.iter().enumerate() {
                let bound = self.bound_addresses[index % half];
                let term = bound * weight;
                leading += term * bound;
                if index < half {
                    constant += term * (bound - AkitaField::one());
                }
            }
            [constant, leading]
        });
        self.address_eq.gruen_round_deg_3_from(
            constant,
            leading,
            &|block| {
                (0..half)
                    .map(|index| {
                        let bound = self.bound_addresses[index];
                        self.address_sums[block * block_size + half + index]
                            * bound
                            * (bound - AkitaField::one())
                    })
                    .sum()
            },
            claim,
        )
    }

    fn row_round(&self, claim: AkitaField) -> Result<UnivariatePoly<AkitaField>, AkitaField> {
        let address_factor = self.address_eq.current_scalar();
        let e_out = self.row_eq.e_out_current();
        let e_in = self.row_eq.e_in_current();
        let in_len = e_in.len();
        let in_bits = in_len.trailing_zeros() as usize;

        match &self.row_state {
            SuperBoolRowState::AddressPhase => unreachable!(),
            SuperBoolRowState::SparseK16 { bound_table } => {
                let mut c0_lut = [AkitaField::default(); 17];
                for i in 1..17 {
                    c0_lut[i] = bound_table[i] * (bound_table[i] - AkitaField::one());
                }
                let mut diff_sq_lut = [AkitaField::default(); 289];
                for i in 0..17 {
                    for j in 0..17 {
                        if i != j {
                            diff_sq_lut[i * 17 + j] = (bound_table[j] - bound_table[i]).square();
                        }
                    }
                }
                let (q0, q2) = fold_out_in_pair(e_out, e_in, |x_out, e_in| {
                    let base = (x_out << in_bits) << 1;
                    let slice = &self.indices[base..base + (in_len << 1)];
                    let mut inner_c0 = AkitaAccumulator::default();
                    let mut inner_c2 = AkitaAccumulator::default();
                    for (x_in, &e_in_val) in e_in.iter().enumerate() {
                        let i0 = slice[2 * x_in].map_or(0usize, |a| usize::from(a) + 1);
                        let i1 = slice[2 * x_in + 1].map_or(0usize, |a| usize::from(a) + 1);
                        if i0 == 0 && i1 == 0 {
                            continue;
                        }
                        if i0 != 0 {
                            inner_c0.fmadd(e_in_val, c0_lut[i0]);
                        }
                        if i0 != i1 {
                            inner_c2.fmadd(e_in_val, diff_sq_lut[i0 * 17 + i1]);
                        }
                    }
                    (inner_c0.reduce(), inner_c2.reduce())
                });
                self.row_eq.gruen_poly_deg_3(
                    address_factor * q0,
                    address_factor * q2,
                    claim,
                    || {
                        let mut acc = AkitaAccumulator::default();
                        for (x_out, &e_out_val) in e_out.iter().enumerate() {
                            let base = (x_out << in_bits) << 1;
                            let mut inner = AkitaAccumulator::default();
                            for (x_in, &e_in_val) in e_in.iter().enumerate() {
                                let i1 = self.indices[base + 2 * x_in + 1]
                                    .map_or(0usize, |a| usize::from(a) + 1);
                                if i1 != 0 {
                                    inner.fmadd(e_in_val, c0_lut[i1]);
                                }
                            }
                            acc.fmadd(e_out_val, inner.reduce());
                        }
                        address_factor * acc.reduce()
                    },
                )
            }
            SuperBoolRowState::SparseGeneric { bound_table } => {
                let (q0, q2) = fold_out_in_pair(e_out, e_in, |x_out, e_in| {
                    let base = (x_out << in_bits) << 1;
                    let slice = &self.indices[base..base + (in_len << 1)];
                    let mut inner_c0 = AkitaAccumulator::default();
                    let mut inner_c2 = AkitaAccumulator::default();
                    for (x_in, &e_in_val) in e_in.iter().enumerate() {
                        let idx0 = slice[2 * x_in];
                        let idx1 = slice[2 * x_in + 1];
                        if idx0.is_none() && idx1.is_none() {
                            continue;
                        }
                        let v0 =
                            idx0.map_or(AkitaField::default(), |a| bound_table[usize::from(a)]);
                        let v1 =
                            idx1.map_or(AkitaField::default(), |a| bound_table[usize::from(a)]);
                        if idx0.is_some() {
                            inner_c0.fmadd(e_in_val, v0 * (v0 - AkitaField::one()));
                        }
                        let diff = v1 - v0;
                        inner_c2.fmadd(e_in_val, diff.square());
                    }
                    (inner_c0.reduce(), inner_c2.reduce())
                });
                self.row_eq.gruen_poly_deg_3(
                    address_factor * q0,
                    address_factor * q2,
                    claim,
                    || {
                        let mut acc = AkitaAccumulator::default();
                        for (x_out, &e_out_val) in e_out.iter().enumerate() {
                            let base = (x_out << in_bits) << 1;
                            let mut inner = AkitaAccumulator::default();
                            for (x_in, &e_in_val) in e_in.iter().enumerate() {
                                if let Some(a) = self.indices[base + 2 * x_in + 1] {
                                    let v1 = bound_table[usize::from(a)];
                                    inner.fmadd(e_in_val, v1 * (v1 - AkitaField::one()));
                                }
                            }
                            acc.fmadd(e_out_val, inner.reduce());
                        }
                        address_factor * acc.reduce()
                    },
                )
            }
            SuperBoolRowState::Dense(rows) => {
                let (q0, q2) = fold_out_in_pair(e_out, e_in, |x_out, e_in| {
                    let base = (x_out << in_bits) << 1;
                    let slice = &rows[base..base + (in_len << 1)];
                    let mut inner_c0 = AkitaAccumulator::default();
                    let mut inner_c2 = AkitaAccumulator::default();
                    for (x_in, &e_in_val) in e_in.iter().enumerate() {
                        let v0 = slice[2 * x_in];
                        let diff = slice[2 * x_in + 1] - v0;
                        inner_c0.fmadd(e_in_val, v0 * (v0 - AkitaField::one()));
                        inner_c2.fmadd(e_in_val, diff.square());
                    }
                    (inner_c0.reduce(), inner_c2.reduce())
                });
                self.row_eq.gruen_poly_deg_3(
                    address_factor * q0,
                    address_factor * q2,
                    claim,
                    || {
                        let mut acc = AkitaAccumulator::default();
                        for (x_out, &e_out_val) in e_out.iter().enumerate() {
                            let base = (x_out << in_bits) << 1;
                            let mut inner = AkitaAccumulator::default();
                            for (x_in, &e_in_val) in e_in.iter().enumerate() {
                                let v1 = rows[base + 2 * x_in + 1];
                                inner.fmadd(e_in_val, v1 * (v1 - AkitaField::one()));
                            }
                            acc.fmadd(e_out_val, inner.reduce());
                        }
                        address_factor * acc.reduce()
                    },
                )
            }
        }
    }

    fn opening_claim(&self) -> PackedOpeningClaim {
        let (addr_point, row_point) = self
            .produced_point
            .as_ref()
            .expect("SuperOneHotBooleanityProver finished")
            .clone();
        PackedOpeningClaim {
            kind: PackedClaimKind::SuperPoint {
                addr_point,
                row_point,
            },
            claim: self
                .final_claim
                .expect("SuperOneHotBooleanityProver finished"),
        }
    }
}

impl ProveRounds<AkitaField> for SuperOneHotBooleanityProver {
    fn num_rounds(&self) -> usize {
        self.address_vars + self.packed_row_vars
    }

    fn prove_round(
        &mut self,
        bind: Option<AkitaField>,
        round: usize,
        previous_claim: AkitaField,
    ) -> Result<UnivariatePoly<AkitaField>, SumcheckError<AkitaField>> {
        if let Some(challenge) = bind {
            self.bind(challenge, round - 1);
        }
        let message = if round < self.address_vars {
            self.address_round(round, previous_claim)
        } else {
            self.row_round(previous_claim)
        };
        message.map_err(round_check_failed(round, previous_claim))
    }

    fn finish_rounds(&mut self, bind: AkitaField) -> Result<(), SumcheckError<AkitaField>> {
        self.bind(bind, self.num_rounds() - 1);
        let SuperBoolRowState::Dense(rows) = &self.row_state else {
            unreachable!("SuperOneHotBooleanityProver ends in dense state");
        };
        debug_assert_eq!(rows.len(), 1);
        self.final_claim = Some(rows[0]);
        Ok(())
    }
}

impl<T: ProvingTranscript> DynRelationWitness<AkitaField, T> for SuperOneHotBooleanityProver {
    fn degree(&self) -> usize {
        3
    }

    fn input_claim(&self, _accumulator: &ProverOpeningAccumulator<AkitaField>) -> AkitaField {
        AkitaField::default()
    }

    fn append_produced(
        &self,
        _accumulator: &mut ProverOpeningAccumulator<AkitaField>,
        transcript: &mut T,
        _sumcheck_challenges: &[AkitaField],
    ) {
        let claim = self
            .final_claim
            .expect("SuperOneHotBooleanityProver finished");
        transcript.send_scalar(&claim);
    }
}

#[derive(Allocative)]
enum RowWeightState {
    Round0,
    Round1 { r0: AkitaField },
    Dense(Vec<AkitaField>),
}

/// Prover for `0 = Σ_x eq(r_rw, x) · S(x) · (S(x) - 1)` where `S(x) = Σ_a P(a, x) ∈ {0, 1}`.
///
/// Round 0 performs zero field multiplications in the inner loop (1-bit XOR), and Round 1
/// uses a 4-value / 16-entry LUT directly over `indices` so dense allocation starts at `N / 4`.
#[derive(Allocative)]
struct SuperOneHotRowWeightProver {
    group_index: usize,
    packed_row_vars: usize,
    #[allocative(skip)]
    row_eq: GruenSplitEqPolynomial<AkitaField>,
    #[allocative(skip)]
    indices: Arc<Vec<Option<u8>>>,
    state: RowWeightState,
    final_claim: Option<AkitaField>,
    produced_point: Option<Vec<AkitaField>>,
}

impl SuperOneHotRowWeightProver {
    fn new(
        group_index: usize,
        group: &CommitmentGroup,
        indices: Arc<Vec<Option<u8>>>,
        transcript: &mut impl Transcript,
    ) -> Self {
        let packed_row_vars = group.packed_row_vars();
        let r_rw: Vec<AkitaField> = transcript.challenge_vector(packed_row_vars);
        let row_eq = GruenSplitEqPolynomial::new(&r_rw, BindingOrder::LowToHigh);
        let (state, final_claim) = if packed_row_vars == 0 {
            let v = if indices[0].is_some() {
                AkitaField::one()
            } else {
                AkitaField::default()
            };
            (RowWeightState::Dense(vec![v]), Some(v))
        } else {
            (RowWeightState::Round0, None)
        };
        Self {
            group_index,
            packed_row_vars,
            row_eq,
            indices,
            state,
            final_claim,
            produced_point: None,
        }
    }

    fn bind(&mut self, challenge: AkitaField) {
        self.row_eq.bind(challenge);
        match &mut self.state {
            RowWeightState::Round0 => {
                if self.packed_row_vars == 1 {
                    let s0 = if self.indices[0].is_some() {
                        AkitaField::one()
                    } else {
                        AkitaField::default()
                    };
                    let s1 = if self.indices[1].is_some() {
                        AkitaField::one()
                    } else {
                        AkitaField::default()
                    };
                    self.state = RowWeightState::Dense(vec![s0 + challenge * (s1 - s0)]);
                } else {
                    self.state = RowWeightState::Round1 { r0: challenge };
                }
            }
            RowWeightState::Round1 { r0 } => {
                let r0 = *r0;
                let vals = [
                    AkitaField::default(),
                    AkitaField::one() - r0,
                    r0,
                    AkitaField::one(),
                ];
                let mut bind_lut = [AkitaField::default(); 16];
                for c0 in 0..4 {
                    let v0 = vals[c0];
                    for c1 in 0..4 {
                        bind_lut[c0 * 4 + c1] = v0 + challenge * (vals[c1] - v0);
                    }
                }
                let quarter = self.indices.len() / 4;
                let rows: Vec<AkitaField> = if quarter >= 4096 {
                    (0..quarter)
                        .into_par_iter()
                        .map(|i| {
                            let b = 4 * i;
                            let c0 = usize::from(self.indices[b].is_some())
                                | (usize::from(self.indices[b + 1].is_some()) << 1);
                            let c1 = usize::from(self.indices[b + 2].is_some())
                                | (usize::from(self.indices[b + 3].is_some()) << 1);
                            bind_lut[c0 * 4 + c1]
                        })
                        .collect()
                } else {
                    (0..quarter)
                        .map(|i| {
                            let b = 4 * i;
                            let c0 = usize::from(self.indices[b].is_some())
                                | (usize::from(self.indices[b + 1].is_some()) << 1);
                            let c1 = usize::from(self.indices[b + 2].is_some())
                                | (usize::from(self.indices[b + 3].is_some()) << 1);
                            bind_lut[c0 * 4 + c1]
                        })
                        .collect()
                };
                self.state = RowWeightState::Dense(rows);
            }
            RowWeightState::Dense(rows) => {
                bind_low_to_high(rows, challenge);
            }
        }
    }

    fn opening_claim(&self) -> PackedOpeningClaim {
        PackedOpeningClaim {
            kind: PackedClaimKind::SuperRowWeight {
                row_point: self
                    .produced_point
                    .as_ref()
                    .expect("SuperOneHotRowWeightProver finished")
                    .clone(),
            },
            claim: self
                .final_claim
                .expect("SuperOneHotRowWeightProver finished"),
        }
    }
}

impl ProveRounds<AkitaField> for SuperOneHotRowWeightProver {
    fn num_rounds(&self) -> usize {
        self.packed_row_vars
    }

    fn prove_round(
        &mut self,
        bind: Option<AkitaField>,
        round: usize,
        previous_claim: AkitaField,
    ) -> Result<UnivariatePoly<AkitaField>, SumcheckError<AkitaField>> {
        if let Some(challenge) = bind {
            self.bind(challenge);
        }
        let e_out = self.row_eq.e_out_current();
        let e_in = self.row_eq.e_in_current();
        let in_len = e_in.len();
        let in_bits = in_len.trailing_zeros() as usize;

        let res = match &self.state {
            RowWeightState::Round0 => {
                // `s0 * (s0 - 1) == 0` identically; `(s1 - s0)^2 == [s0 != s1]`.
                let q2 = fold_out_in_single(e_out, e_in, |x_out, e_in| {
                    let base = (x_out << in_bits) << 1;
                    let slice = &self.indices[base..base + (in_len << 1)];
                    let mut sum = AkitaField::default();
                    for (x_in, &e_in_val) in e_in.iter().enumerate() {
                        if slice[2 * x_in].is_some() != slice[2 * x_in + 1].is_some() {
                            sum += e_in_val;
                        }
                    }
                    sum
                });
                self.row_eq.gruen_poly_deg_3(
                    AkitaField::default(),
                    q2,
                    previous_claim,
                    AkitaField::default,
                )
            }
            RowWeightState::Round1 { r0 } => {
                let vals = [
                    AkitaField::default(),
                    AkitaField::one() - *r0,
                    *r0,
                    AkitaField::one(),
                ];
                let c0_lut = [
                    AkitaField::default(),
                    vals[1] * (vals[1] - AkitaField::one()),
                    vals[2] * (vals[2] - AkitaField::one()),
                    AkitaField::default(),
                ];
                let mut diff_sq_lut = [AkitaField::default(); 16];
                for c0 in 0..4 {
                    for c1 in 0..4 {
                        if c0 != c1 {
                            diff_sq_lut[c0 * 4 + c1] = (vals[c1] - vals[c0]).square();
                        }
                    }
                }
                let (q0, q2) = fold_out_in_pair(e_out, e_in, |x_out, e_in| {
                    let base = (x_out << in_bits) << 2;
                    let slice = &self.indices[base..base + (in_len << 2)];
                    let mut inner_c0 = AkitaAccumulator::default();
                    let mut inner_c2 = AkitaAccumulator::default();
                    for (x_in, &e_in_val) in e_in.iter().enumerate() {
                        let o = 4 * x_in;
                        let c0 = usize::from(slice[o].is_some())
                            | (usize::from(slice[o + 1].is_some()) << 1);
                        let c1 = usize::from(slice[o + 2].is_some())
                            | (usize::from(slice[o + 3].is_some()) << 1);
                        if c0 == c1 && (c0 == 0 || c0 == 3) {
                            continue;
                        }
                        if c0 == 1 || c0 == 2 {
                            inner_c0.fmadd(e_in_val, c0_lut[c0]);
                        }
                        if c0 != c1 {
                            inner_c2.fmadd(e_in_val, diff_sq_lut[c0 * 4 + c1]);
                        }
                    }
                    (inner_c0.reduce(), inner_c2.reduce())
                });
                self.row_eq.gruen_poly_deg_3(q0, q2, previous_claim, || {
                    let mut acc = AkitaAccumulator::default();
                    for (x_out, &e_out_val) in e_out.iter().enumerate() {
                        let base = (x_out << in_bits) << 2;
                        let mut inner = AkitaAccumulator::default();
                        for (x_in, &e_in_val) in e_in.iter().enumerate() {
                            let o = base + 4 * x_in;
                            let c1 = usize::from(self.indices[o + 2].is_some())
                                | (usize::from(self.indices[o + 3].is_some()) << 1);
                            if c1 == 1 || c1 == 2 {
                                inner.fmadd(e_in_val, c0_lut[c1]);
                            }
                        }
                        acc.fmadd(e_out_val, inner.reduce());
                    }
                    acc.reduce()
                })
            }
            RowWeightState::Dense(rows) => {
                let (q0, q2) = fold_out_in_pair(e_out, e_in, |x_out, e_in| {
                    let base = (x_out << in_bits) << 1;
                    let slice = &rows[base..base + (in_len << 1)];
                    let mut inner_c0 = AkitaAccumulator::default();
                    let mut inner_c2 = AkitaAccumulator::default();
                    for (x_in, &e_in_val) in e_in.iter().enumerate() {
                        let v0 = slice[2 * x_in];
                        let diff = slice[2 * x_in + 1] - v0;
                        inner_c0.fmadd(e_in_val, v0 * (v0 - AkitaField::one()));
                        inner_c2.fmadd(e_in_val, diff.square());
                    }
                    (inner_c0.reduce(), inner_c2.reduce())
                });
                self.row_eq.gruen_poly_deg_3(q0, q2, previous_claim, || {
                    let mut acc = AkitaAccumulator::default();
                    for (x_out, &e_out_val) in e_out.iter().enumerate() {
                        let base = (x_out << in_bits) << 1;
                        let mut inner = AkitaAccumulator::default();
                        for (x_in, &e_in_val) in e_in.iter().enumerate() {
                            let v1 = rows[base + 2 * x_in + 1];
                            inner.fmadd(e_in_val, v1 * (v1 - AkitaField::one()));
                        }
                        acc.fmadd(e_out_val, inner.reduce());
                    }
                    acc.reduce()
                })
            }
        };
        res.map_err(round_check_failed(round, previous_claim))
    }

    fn finish_rounds(&mut self, bind: AkitaField) -> Result<(), SumcheckError<AkitaField>> {
        self.bind(bind);
        let RowWeightState::Dense(rows) = &self.state else {
            unreachable!("SuperOneHotRowWeightProver ends in dense state");
        };
        debug_assert_eq!(rows.len(), 1);
        self.final_claim = Some(rows[0]);
        Ok(())
    }
}

impl<T: ProvingTranscript> DynRelationWitness<AkitaField, T> for SuperOneHotRowWeightProver {
    fn degree(&self) -> usize {
        3
    }

    fn input_claim(&self, _accumulator: &ProverOpeningAccumulator<AkitaField>) -> AkitaField {
        AkitaField::default()
    }

    fn append_produced(
        &self,
        _accumulator: &mut ProverOpeningAccumulator<AkitaField>,
        transcript: &mut T,
        _sumcheck_challenges: &[AkitaField],
    ) {
        let claim = self
            .final_claim
            .expect("SuperOneHotRowWeightProver finished");
        transcript.send_scalar(&claim);
    }
}

// ---------------------------------------------------------------------------
// Parallel low-level sumcheck helpers using AkitaAccumulator
// ---------------------------------------------------------------------------

fn fold_out_in_pair<F>(
    e_out: &[AkitaField],
    e_in: &[AkitaField],
    inner: F,
) -> (AkitaField, AkitaField)
where
    F: Fn(usize, &[AkitaField]) -> (AkitaField, AkitaField) + Sync,
{
    let total = e_out.len() * e_in.len();
    if total >= 4096 && e_out.len() > 1 {
        let (a0, a2) = e_out
            .par_iter()
            .enumerate()
            .fold(
                || (AkitaAccumulator::default(), AkitaAccumulator::default()),
                |(mut o0, mut o2), (x_out, &e_out_val)| {
                    let (i0, i2) = inner(x_out, e_in);
                    o0.fmadd(e_out_val, i0);
                    o2.fmadd(e_out_val, i2);
                    (o0, o2)
                },
            )
            .reduce(
                || (AkitaAccumulator::default(), AkitaAccumulator::default()),
                |(mut a0, mut a2), (b0, b2)| {
                    a0.merge(b0);
                    a2.merge(b2);
                    (a0, a2)
                },
            );
        (a0.reduce(), a2.reduce())
    } else {
        let mut o0 = AkitaAccumulator::default();
        let mut o2 = AkitaAccumulator::default();
        for (x_out, &e_out_val) in e_out.iter().enumerate() {
            let (i0, i2) = inner(x_out, e_in);
            o0.fmadd(e_out_val, i0);
            o2.fmadd(e_out_val, i2);
        }
        (o0.reduce(), o2.reduce())
    }
}

fn fold_out_in_single<F>(e_out: &[AkitaField], e_in: &[AkitaField], inner: F) -> AkitaField
where
    F: Fn(usize, &[AkitaField]) -> AkitaField + Sync,
{
    let total = e_out.len() * e_in.len();
    if total >= 4096 && e_out.len() > 1 {
        e_out
            .par_iter()
            .enumerate()
            .fold(AkitaAccumulator::default, |mut acc, (x_out, &e_out_val)| {
                acc.fmadd(e_out_val, inner(x_out, e_in));
                acc
            })
            .reduce(AkitaAccumulator::default, |mut a, b| {
                a.merge(b);
                a
            })
            .reduce()
    } else {
        let mut acc = AkitaAccumulator::default();
        for (x_out, &e_out_val) in e_out.iter().enumerate() {
            acc.fmadd(e_out_val, inner(x_out, e_in));
        }
        acc.reduce()
    }
}

/// Bind `v` low-to-high in place: `v[i] = v[2*i] + r * (v[2*i + 1] - v[2*i])`.
fn bind_low_to_high(v: &mut Vec<AkitaField>, r: AkitaField) {
    let half = v.len() / 2;
    if half >= 4096 {
        let next: Vec<AkitaField> = (0..half)
            .into_par_iter()
            .map(|i| {
                let lo = v[2 * i];
                lo + r * (v[2 * i + 1] - lo)
            })
            .collect();
        *v = next;
    } else {
        for i in 0..half {
            let lo = v[2 * i];
            v[i] = lo + r * (v[2 * i + 1] - lo);
        }
        v.truncate(half);
    }
}

/// High-to-low degree-2 sumcheck round message for `Σ_i w[i] · p[i]` using deferred accumulation.
fn degree2_round(
    w: &[AkitaField],
    p: &[AkitaField],
    previous_claim: AkitaField,
) -> UnivariatePoly<AkitaField> {
    let half = w.len() / 2;
    let (c0, c2) = if half >= 2048 {
        let (a0, a2) = (0..half)
            .into_par_iter()
            .fold(
                || (AkitaAccumulator::default(), AkitaAccumulator::default()),
                |(mut c0, mut c2), i| {
                    let w0 = w[i];
                    let w1 = w[i + half];
                    let p0 = p[i];
                    let p1 = p[i + half];
                    c0.fmadd(w0, p0);
                    c2.fmadd(w1 - w0, p1 - p0);
                    (c0, c2)
                },
            )
            .reduce(
                || (AkitaAccumulator::default(), AkitaAccumulator::default()),
                |(mut a0, mut a2), (b0, b2)| {
                    a0.merge(b0);
                    a2.merge(b2);
                    (a0, a2)
                },
            );
        (a0.reduce(), a2.reduce())
    } else {
        let mut c0 = AkitaAccumulator::default();
        let mut c2 = AkitaAccumulator::default();
        for i in 0..half {
            let w0 = w[i];
            let w1 = w[i + half];
            let p0 = p[i];
            let p1 = p[i + half];
            c0.fmadd(w0, p0);
            c2.fmadd(w1 - w0, p1 - p0);
        }
        (c0.reduce(), c2.reduce())
    };
    let c1 = previous_claim - c0 - c0 - c2;
    UnivariatePoly::new(vec![c0, c1, c2])
}

/// Bind `v` high-to-low in place: `v[i] = v[i] + r * (v[i + half] - v[i])`.
fn bind_high_to_low(v: &mut Vec<AkitaField>, r: AkitaField) {
    let half = v.len() / 2;
    let (lo, hi) = v.split_at_mut(half);
    if half >= 4096 {
        lo.par_iter_mut()
            .zip(hi.par_iter())
            .for_each(|(a, &b)| *a += r * (b - *a));
    } else {
        for (a, &b) in lo.iter_mut().zip(hi.iter()) {
            *a += r * (b - *a);
        }
    }
    v.truncate(half);
}

// ---------------------------------------------------------------------------
// Generalized PackedGroupOpeningProver
// ---------------------------------------------------------------------------

#[derive(Allocative)]
struct OneHotOpeningEntry {
    /// Pre-scaled address weights `Σ (weight * W_addr(a))` of length `K`.
    addr_w: Vec<AkitaField>,
    /// Row-domain start offset in `indices`.
    row_offset: usize,
    /// Per-nibble powers of 16 (`[1]` for non-nibble claims, `[1, 16, ..., 16^{N-1}]` for nibbles).
    nibble_scales: Vec<AkitaField>,
    /// Accumulated `h_table[a] = Σ_{k, x} nibble_scale[k] * [indices[row_offset + k*R + x] == a] * eq_row[x]`.
    h_table: Vec<AkitaField>,
    #[allocative(skip)]
    eq_row: Arc<Vec<AkitaField>>,
    /// Whether this entry spans the entire packed row domain (`SuperPoint` / `SuperRowWeight`).
    full_span: bool,
}

#[derive(Allocative)]
enum PackedProverState {
    Dense {
        w: Vec<AkitaField>,
        p: Vec<AkitaField>,
    },
    DenseU8Row0 {
        w: Vec<AkitaField>,
        #[allocative(skip)]
        coeffs: Arc<Vec<u8>>,
    },
    OneHotAddress {
        k: usize,
        address_vars: usize,
        bound_addr: Vec<AkitaField>,
        entries: Vec<OneHotOpeningEntry>,
        #[allocative(skip)]
        indices: Arc<Vec<Option<u8>>>,
    },
    OneHotRow0 {
        k: usize,
        w: Vec<AkitaField>,
        addr_evals: Vec<AkitaField>,
        #[allocative(skip)]
        indices: Arc<Vec<Option<u8>>>,
    },
}

fn address_weight_table(
    claim: &PackedOpeningClaim,
    k: usize,
    address_vars: usize,
    weight: AkitaField,
) -> Result<Vec<AkitaField>, ProofVerifyError> {
    match &claim.kind {
        PackedClaimKind::SuperPoint { addr_point, .. } => {
            Ok(EqPolynomial::evals_with_scaling(addr_point, Some(weight)))
        }
        PackedClaimKind::SuperRowWeight { .. } => Ok(vec![weight; k]),
        PackedClaimKind::Segment {
            segment,
            orig_point,
        } => match segment.encoding {
            SegmentEncoding::Direct { orig_addr_vars } => {
                let (orig_addr, _) = orig_point
                    .split_at_checked(orig_addr_vars)
                    .ok_or_else(|| opening_error("one-hot opening shorter than address arity"))?;
                let pad = address_vars.checked_sub(orig_addr_vars).ok_or_else(|| {
                    opening_error("original address arity exceeds packed address arity")
                })?;
                if pad == 0 {
                    Ok(EqPolynomial::evals_with_scaling(orig_addr, Some(weight)))
                } else {
                    let mut table = vec![AkitaField::default(); k];
                    let sub = EqPolynomial::evals_with_scaling(orig_addr, Some(weight));
                    table[..sub.len()].copy_from_slice(&sub);
                    Ok(table)
                }
            }
            SegmentEncoding::DirectZeroOmitted => {
                let (orig_addr, _) = orig_point
                    .split_at_checked(4)
                    .ok_or_else(|| opening_error("one-hot opening shorter than 4 address vars"))?;
                let shift = weight * eq_bits_mle(0, orig_addr);
                let mut table = EqPolynomial::evals_with_scaling(orig_addr, Some(weight));
                for entry in &mut table {
                    *entry -= shift;
                }
                Ok(table)
            }
            SegmentEncoding::SplitOneHot { orig_addr_vars } => {
                let hi_bits = orig_addr_vars
                    .checked_sub(4)
                    .ok_or_else(|| opening_error("invalid SplitOneHot arity"))?;
                let r_addr_lo = orig_point.get(hi_bits..orig_addr_vars).ok_or_else(|| {
                    opening_error("split one-hot opening shorter than address arity")
                })?;
                Ok(EqPolynomial::evals_with_scaling(r_addr_lo, Some(weight)))
            }
            SegmentEncoding::Base4High => {
                let mut table = Vec::with_capacity(16);
                let w1 = weight;
                let w2 = w1 + w1;
                let w3 = w2 + w1;
                let vals = [AkitaField::default(), w1, w2, w3];
                for v in vals {
                    for _ in 0..4 {
                        table.push(v);
                    }
                }
                Ok(table)
            }
            SegmentEncoding::Base4Low => {
                let mut table = Vec::with_capacity(16);
                let w1 = weight;
                let w2 = w1 + w1;
                let w3 = w2 + w1;
                let vals = [AkitaField::default(), w1, w2, w3];
                for _ in 0..4 {
                    table.extend_from_slice(&vals);
                }
                Ok(table)
            }
            SegmentEncoding::NibbleBlock { .. } => {
                let mut table = Vec::with_capacity(16);
                let mut cur = AkitaField::default();
                for _ in 0..16 {
                    table.push(cur);
                    cur += weight;
                }
                Ok(table)
            }
        },
    }
}

/// Prover member for reducing all opening claims of one packed Akita super-polynomial `P` to
/// a single evaluation claim `P(r_sc) = c`.
#[derive(Allocative)]
struct PackedGroupOpeningProver {
    packed_vars: usize,
    input_claim: AkitaField,
    state: PackedProverState,
    final_eval: Option<AkitaField>,
}

impl PackedGroupOpeningProver {
    #[tracing::instrument(skip_all, name = "akita::PackedGroupOpeningProver::new")]
    fn new(
        group: &CommitmentGroup,
        packed_witness: &PackedWitness,
        claims: &[PackedOpeningClaim],
        rho: AkitaField,
    ) -> Result<Self, ProofVerifyError> {
        let packed_vars = group.layout.num_vars();
        let weights = rho_powers(rho, claims.len());
        let input_claim = claims
            .iter()
            .zip(&weights)
            .fold(AkitaField::default(), |acc, (c, &w)| acc + w * c.claim);

        let state = match (group.layout.one_hot_width(), packed_witness) {
            (None, PackedWitness::Dense { .. }) | (None, PackedWitness::DenseU8 { .. }) => {
                let total_len = 1usize << packed_vars;
                let mut unique_pts: Vec<Vec<AkitaField>> = Vec::new();
                let mut pt_to_idx: HashMap<Vec<AkitaField>, usize> = HashMap::new();
                let mut by_span: BTreeMap<(usize, usize), Vec<(AkitaField, usize)>> =
                    BTreeMap::new();
                for (claim, &weight) in claims.iter().zip(&weights) {
                    let PackedClaimKind::Segment {
                        segment,
                        orig_point,
                    } = &claim.kind
                    else {
                        return Err(opening_error("unexpected super claim in dense Akita group"));
                    };
                    let idx = if let Some(&existing) = pt_to_idx.get(orig_point) {
                        existing
                    } else {
                        let new_idx = unique_pts.len();
                        pt_to_idx.insert(orig_point.clone(), new_idx);
                        unique_pts.push(orig_point.clone());
                        new_idx
                    };
                    let block_len = 1usize << segment.block_row_vars;
                    by_span
                        .entry((segment.row_offset, block_len))
                        .or_default()
                        .push((weight, idx));
                }
                let eq_tables: Vec<Vec<AkitaField>> = unique_pts
                    .par_iter()
                    .map(|pt| EqPolynomial::evals(pt))
                    .collect();
                let mut w = vec![AkitaField::default(); total_len];
                let mut slices = Vec::with_capacity(by_span.len());
                let mut cursor = 0usize;
                let mut rest = w.as_mut_slice();
                for ((row_offset, block_len), entries) in by_span {
                    let skip = row_offset - cursor;
                    let (_, after_skip) = rest.split_at_mut(skip);
                    let (slice, tail) = after_skip.split_at_mut(block_len);
                    slices.push((slice, entries));
                    cursor = row_offset + block_len;
                    rest = tail;
                }
                slices.into_par_iter().for_each(|(slice, entries)| {
                    for (weight, eq_idx) in entries {
                        let eq = &eq_tables[eq_idx];
                        if slice.len() >= 16384 {
                            slice
                                .par_chunks_mut(4096)
                                .zip(eq.par_chunks(4096))
                                .for_each(|(dst_c, src_c)| {
                                    for (dst, &e) in dst_c.iter_mut().zip(src_c) {
                                        *dst += weight * e;
                                    }
                                });
                        } else {
                            for (dst, &e) in slice.iter_mut().zip(eq.iter()) {
                                *dst += weight * e;
                            }
                        }
                    }
                });
                match packed_witness {
                    PackedWitness::DenseU8 { coeffs } if coeffs.len() > 1 => {
                        PackedProverState::DenseU8Row0 {
                            w,
                            coeffs: coeffs.clone(),
                        }
                    }
                    PackedWitness::DenseU8 { coeffs } => PackedProverState::Dense {
                        w,
                        p: vec![AkitaField::from_u64(u64::from(coeffs[0]))],
                    },
                    PackedWitness::Dense { coeffs } => PackedProverState::Dense {
                        w,
                        p: coeffs.clone(),
                    },
                    PackedWitness::OneHot { .. } => unreachable!(),
                }
            }
            (Some(k), PackedWitness::OneHot { indices, .. }) => {
                let address_vars = k.ilog2() as usize;

                // Deduplicate unique row points and compute their Eq tables in parallel.
                let mut unique_rows: Vec<Vec<AkitaField>> = Vec::new();
                let mut row_key_to_idx: HashMap<Vec<AkitaField>, usize> = HashMap::new();
                let mut claim_row_idx: Vec<usize> = Vec::with_capacity(claims.len());
                for claim in claims {
                    let r_row: std::borrow::Cow<'_, [AkitaField]> = match &claim.kind {
                        PackedClaimKind::SuperPoint { row_point, .. }
                        | PackedClaimKind::SuperRowWeight { row_point } => {
                            std::borrow::Cow::Borrowed(row_point.as_slice())
                        }
                        PackedClaimKind::Segment {
                            segment,
                            orig_point,
                        } => match segment.encoding {
                            SegmentEncoding::Direct { orig_addr_vars } => {
                                std::borrow::Cow::Borrowed(&orig_point[orig_addr_vars..])
                            }
                            SegmentEncoding::DirectZeroOmitted => {
                                std::borrow::Cow::Borrowed(&orig_point[4..])
                            }
                            SegmentEncoding::SplitOneHot { orig_addr_vars } => {
                                let hi_bits = orig_addr_vars - 4;
                                let mut combined = Vec::with_capacity(orig_point.len() - 4);
                                combined.extend_from_slice(&orig_point[..hi_bits]);
                                combined.extend_from_slice(&orig_point[orig_addr_vars..]);
                                std::borrow::Cow::Owned(combined)
                            }
                            SegmentEncoding::Base4High
                            | SegmentEncoding::Base4Low
                            | SegmentEncoding::NibbleBlock { .. } => {
                                std::borrow::Cow::Borrowed(orig_point.as_slice())
                            }
                        },
                    };
                    let idx = if let Some(&existing) = row_key_to_idx.get(r_row.as_ref()) {
                        existing
                    } else {
                        let new_idx = unique_rows.len();
                        let owned = r_row.into_owned();
                        row_key_to_idx.insert(owned.clone(), new_idx);
                        unique_rows.push(owned);
                        new_idx
                    };
                    claim_row_idx.push(idx);
                }
                let eq_tables: Vec<Arc<Vec<AkitaField>>> = unique_rows
                    .par_iter()
                    .map(|r| Arc::new(EqPolynomial::evals(r)))
                    .collect();

                // Group claims sharing `(full_span, row_offset, row_idx, log_nibbles)` so
                // paired Base4High + Base4Low claims at the same segment & point fuse into ONE
                // `h_table` pass and ONE `w` scatter pass!
                type FusionKey = (bool, usize, usize, usize);
                let mut fused_order: Vec<FusionKey> = Vec::new();
                let mut fused_addr_w: HashMap<FusionKey, Vec<AkitaField>> = HashMap::new();

                for ((claim, &weight), &r_idx) in claims.iter().zip(&weights).zip(&claim_row_idx) {
                    let (full_span, row_offset, log_nibbles) = match &claim.kind {
                        PackedClaimKind::SuperPoint { .. }
                        | PackedClaimKind::SuperRowWeight { .. } => (true, 0usize, 0usize),
                        PackedClaimKind::Segment { segment, .. } => match segment.encoding {
                            SegmentEncoding::NibbleBlock { log_nibbles, .. } => {
                                (false, segment.row_offset, log_nibbles)
                            }
                            _ => (false, segment.row_offset, 0usize),
                        },
                    };
                    let addr_w = address_weight_table(claim, k, address_vars, weight)?;
                    let key = (full_span, row_offset, r_idx, log_nibbles);
                    if let Some(existing) = fused_addr_w.get_mut(&key) {
                        for (dst, src) in existing.iter_mut().zip(addr_w) {
                            *dst += src;
                        }
                    } else {
                        fused_order.push(key);
                        fused_addr_w.insert(key, addr_w);
                    }
                }

                let entries: Vec<OneHotOpeningEntry> = fused_order
                    .into_par_iter()
                    .map(|key| {
                        let (full_span, row_offset, r_idx, log_nibbles) = key;
                        let addr_w = fused_addr_w[&key].clone();
                        let eq_row = eq_tables[r_idx].clone();
                        let num_nibbles = 1usize << log_nibbles;
                        let mut nibble_scales = Vec::with_capacity(num_nibbles);
                        let mut p16 = AkitaField::one();
                        let sixteen = AkitaField::from_u64(16);
                        for _ in 0..num_nibbles {
                            nibble_scales.push(p16);
                            p16 *= sixteen;
                        }

                        let mut h_table = vec![AkitaField::default(); k];
                        let orig_rows = eq_row.len();
                        for (nib_k, &scale) in nibble_scales.iter().enumerate() {
                            let start = row_offset + nib_k * orig_rows;
                            let row_slice = &indices[start..start + orig_rows];
                            if orig_rows >= 16384 && num_nibbles == 1 {
                                let partial = row_slice
                                    .par_chunks(4096)
                                    .zip(eq_row.par_chunks(4096))
                                    .fold(
                                        || vec![AkitaField::default(); k],
                                        |mut sums, (idx_chunk, e_chunk)| {
                                            for (&idx, &e) in idx_chunk.iter().zip(e_chunk) {
                                                if let Some(a) = idx {
                                                    sums[usize::from(a)] += e;
                                                }
                                            }
                                            sums
                                        },
                                    )
                                    .reduce(
                                        || vec![AkitaField::default(); k],
                                        |mut a, b| {
                                            for (x, y) in a.iter_mut().zip(b) {
                                                *x += y;
                                            }
                                            a
                                        },
                                    );
                                for (dst, src) in h_table.iter_mut().zip(partial) {
                                    *dst += src;
                                }
                            } else if scale == AkitaField::one() {
                                for (&idx, &e) in row_slice.iter().zip(eq_row.iter()) {
                                    if let Some(a) = idx {
                                        h_table[usize::from(a)] += e;
                                    }
                                }
                            } else {
                                let mut sub = vec![AkitaField::default(); k];
                                for (&idx, &e) in row_slice.iter().zip(eq_row.iter()) {
                                    if let Some(a) = idx {
                                        sub[usize::from(a)] += e;
                                    }
                                }
                                for (dst, src) in h_table.iter_mut().zip(sub) {
                                    *dst += scale * src;
                                }
                            }
                        }

                        OneHotOpeningEntry {
                            addr_w,
                            row_offset,
                            nibble_scales,
                            h_table,
                            eq_row,
                            full_span,
                        }
                    })
                    .collect();

                PackedProverState::OneHotAddress {
                    k,
                    address_vars,
                    bound_addr: Vec::with_capacity(address_vars),
                    entries,
                    indices: indices.clone(),
                }
            }
            _ => return Err(opening_error("mismatched packed witness and group layout")),
        };

        Ok(Self {
            packed_vars,
            input_claim,
            state,
            final_eval: None,
        })
    }

    fn bind_challenge(&mut self, r: AkitaField) {
        let transition = match &mut self.state {
            PackedProverState::Dense { w, p } => {
                bind_high_to_low(w, r);
                bind_high_to_low(p, r);
                0u8
            }
            PackedProverState::DenseU8Row0 { .. } => 3u8,
            PackedProverState::OneHotRow0 { .. } => 2u8,
            PackedProverState::OneHotAddress {
                address_vars,
                bound_addr,
                entries,
                ..
            } => {
                bound_addr.push(r);
                for entry in entries.iter_mut() {
                    bind_high_to_low(&mut entry.addr_w, r);
                    bind_high_to_low(&mut entry.h_table, r);
                }
                u8::from(bound_addr.len() == *address_vars)
            }
        };

        if transition == 1 {
            let PackedProverState::OneHotAddress {
                k,
                bound_addr,
                entries,
                indices,
                ..
            } = std::mem::replace(
                &mut self.state,
                PackedProverState::Dense {
                    w: Vec::new(),
                    p: Vec::new(),
                },
            )
            else {
                unreachable!()
            };
            let addr_evals = EqPolynomial::evals(&bound_addr);
            let total_rows = indices.len();
            let mut w = vec![AkitaField::default(); total_rows];

            // 1. Apply full-span entries (`SuperBooleanity`, `SuperRowWeight`) in parallel.
            type SegmentScatter = (AkitaField, Vec<AkitaField>, Arc<Vec<AkitaField>>);
            let mut full_entries: Vec<(AkitaField, Arc<Vec<AkitaField>>)> = Vec::new();
            let mut seg_by_span: BTreeMap<(usize, usize), Vec<SegmentScatter>> = BTreeMap::new();
            for entry in entries {
                let scale = entry.addr_w[0];
                if entry.full_span {
                    full_entries.push((scale, entry.eq_row));
                } else {
                    let block_len = entry.nibble_scales.len() * entry.eq_row.len();
                    seg_by_span
                        .entry((entry.row_offset, block_len))
                        .or_default()
                        .push((scale, entry.nibble_scales, entry.eq_row));
                }
            }
            if !full_entries.is_empty() {
                if total_rows >= 4096 {
                    w.par_chunks_mut(4096).enumerate().for_each(|(c, chunk)| {
                        let base = c * 4096;
                        for (scale, eq_row) in &full_entries {
                            let s = *scale;
                            let src = &eq_row[base..base + chunk.len()];
                            for (dst, &e) in chunk.iter_mut().zip(src) {
                                *dst += s * e;
                            }
                        }
                    });
                } else {
                    for (scale, eq_row) in &full_entries {
                        for (dst, &e) in w.iter_mut().zip(eq_row.iter()) {
                            *dst += *scale * e;
                        }
                    }
                }
            }

            // 2. Apply disjoint segment blocks in parallel across `w`.
            let mut slices = Vec::with_capacity(seg_by_span.len());
            let mut cursor = 0usize;
            let mut rest = w.as_mut_slice();
            for ((row_offset, block_len), group_entries) in seg_by_span {
                let skip = row_offset - cursor;
                let (_, after_skip) = rest.split_at_mut(skip);
                let (slice, tail) = after_skip.split_at_mut(block_len);
                slices.push((slice, group_entries));
                cursor = row_offset + block_len;
                rest = tail;
            }
            slices.into_par_iter().for_each(|(slice, group_entries)| {
                for (scale, nibble_scales, eq_row) in group_entries {
                    let orig_rows = eq_row.len();
                    for (nib_k, &nib_scale) in nibble_scales.iter().enumerate() {
                        let coeff = scale * nib_scale;
                        let target = &mut slice[nib_k * orig_rows..(nib_k + 1) * orig_rows];
                        if orig_rows >= 16384 {
                            target
                                .par_chunks_mut(4096)
                                .zip(eq_row.par_chunks(4096))
                                .for_each(|(dst_c, src_c)| {
                                    for (dst, &e) in dst_c.iter_mut().zip(src_c) {
                                        *dst += coeff * e;
                                    }
                                });
                        } else {
                            for (dst, &e) in target.iter_mut().zip(eq_row.iter()) {
                                *dst += coeff * e;
                            }
                        }
                    }
                }
            });

            if total_rows == 1 {
                let p0 = indices[0].map_or(AkitaField::default(), |a| addr_evals[usize::from(a)]);
                self.state = PackedProverState::Dense { w, p: vec![p0] };
            } else {
                self.state = PackedProverState::OneHotRow0 {
                    k,
                    w,
                    addr_evals,
                    indices,
                };
            }
        } else if transition == 2 {
            let PackedProverState::OneHotRow0 {
                k,
                mut w,
                addr_evals,
                indices,
            } = std::mem::replace(
                &mut self.state,
                PackedProverState::Dense {
                    w: Vec::new(),
                    p: Vec::new(),
                },
            )
            else {
                unreachable!()
            };
            let half = indices.len() / 2;
            bind_high_to_low(&mut w, r);
            let p: Vec<AkitaField> = if k == 16 {
                let mut val = [AkitaField::default(); 17];
                val[1..17].copy_from_slice(&addr_evals);
                let mut bind_lut = [AkitaField::default(); 289];
                for i in 0..17 {
                    let v0 = val[i];
                    for j in 0..17 {
                        bind_lut[i * 17 + j] = v0 + r * (val[j] - v0);
                    }
                }
                if half >= 4096 {
                    (0..half)
                        .into_par_iter()
                        .map(|i| {
                            let i0 = indices[i].map_or(0usize, |a| usize::from(a) + 1);
                            let i1 = indices[i + half].map_or(0usize, |a| usize::from(a) + 1);
                            bind_lut[i0 * 17 + i1]
                        })
                        .collect()
                } else {
                    (0..half)
                        .map(|i| {
                            let i0 = indices[i].map_or(0usize, |a| usize::from(a) + 1);
                            let i1 = indices[i + half].map_or(0usize, |a| usize::from(a) + 1);
                            bind_lut[i0 * 17 + i1]
                        })
                        .collect()
                }
            } else {
                (0..half)
                    .into_par_iter()
                    .map(|i| {
                        let p0 = indices[i]
                            .map_or(AkitaField::default(), |a| addr_evals[usize::from(a)]);
                        let p1 = indices[i + half]
                            .map_or(AkitaField::default(), |a| addr_evals[usize::from(a)]);
                        p0 + r * (p1 - p0)
                    })
                    .collect()
            };
            self.state = PackedProverState::Dense { w, p };
        } else if transition == 3 {
            let PackedProverState::DenseU8Row0 { mut w, coeffs } = std::mem::replace(
                &mut self.state,
                PackedProverState::Dense {
                    w: Vec::new(),
                    p: Vec::new(),
                },
            ) else {
                unreachable!()
            };
            let half = coeffs.len() / 2;
            bind_high_to_low(&mut w, r);
            let mut lut = [AkitaField::default(); 16];
            for d0 in 0..4u64 {
                let f0 = AkitaField::from_u64(d0);
                for d1 in 0..4u64 {
                    let f1 = AkitaField::from_u64(d1);
                    lut[((d0 as usize) << 2) | (d1 as usize)] = f0 + r * (f1 - f0);
                }
            }
            let p: Vec<AkitaField> = if half >= 4096 {
                (0..half)
                    .into_par_iter()
                    .map(|i| {
                        let d0 = coeffs[i];
                        let d1 = coeffs[i + half];
                        if d0 < 4 && d1 < 4 {
                            lut[((d0 as usize) << 2) | (d1 as usize)]
                        } else {
                            let f0 = AkitaField::from_u64(u64::from(d0));
                            let f1 = AkitaField::from_u64(u64::from(d1));
                            f0 + r * (f1 - f0)
                        }
                    })
                    .collect()
            } else {
                (0..half)
                    .map(|i| {
                        let d0 = coeffs[i];
                        let d1 = coeffs[i + half];
                        if d0 < 4 && d1 < 4 {
                            lut[((d0 as usize) << 2) | (d1 as usize)]
                        } else {
                            let f0 = AkitaField::from_u64(u64::from(d0));
                            let f1 = AkitaField::from_u64(u64::from(d1));
                            f0 + r * (f1 - f0)
                        }
                    })
                    .collect()
            };
            self.state = PackedProverState::Dense { w, p };
        }
    }

    fn reduced_claim(&self) -> AkitaField {
        self.final_eval
            .expect("packed Akita prover has finished all sumcheck rounds")
    }
}

impl ProveRounds<AkitaField> for PackedGroupOpeningProver {
    fn num_rounds(&self) -> usize {
        self.packed_vars
    }

    fn prove_round(
        &mut self,
        bind: Option<AkitaField>,
        _round: usize,
        previous_claim: AkitaField,
    ) -> Result<UnivariatePoly<AkitaField>, SumcheckError<AkitaField>> {
        if let Some(r) = bind {
            self.bind_challenge(r);
        }
        let poly = match &self.state {
            PackedProverState::Dense { w, p } => degree2_round(w, p, previous_claim),
            PackedProverState::DenseU8Row0 { w, coeffs } => {
                let half = coeffs.len() / 2;
                let (c0, c2) = if half >= 2048 {
                    let (a0, a2) = (0..half)
                        .into_par_iter()
                        .fold(
                            || (AkitaAccumulator::default(), AkitaAccumulator::default()),
                            |(mut c0, mut c2), i| {
                                let d0 = coeffs[i];
                                let d1 = coeffs[i + half];
                                if d0 != 0 {
                                    c0.fmadd_u64(w[i], u64::from(d0));
                                }
                                if d0 != d1 {
                                    let diff = i64::from(d1) - i64::from(d0);
                                    c2.fmadd_i64(w[i + half] - w[i], diff);
                                }
                                (c0, c2)
                            },
                        )
                        .reduce(
                            || (AkitaAccumulator::default(), AkitaAccumulator::default()),
                            |(mut a0, mut a2), (b0, b2)| {
                                a0.merge(b0);
                                a2.merge(b2);
                                (a0, a2)
                            },
                        );
                    (a0.reduce(), a2.reduce())
                } else {
                    let mut c0 = AkitaAccumulator::default();
                    let mut c2 = AkitaAccumulator::default();
                    for i in 0..half {
                        let d0 = coeffs[i];
                        let d1 = coeffs[i + half];
                        if d0 != 0 {
                            c0.fmadd_u64(w[i], u64::from(d0));
                        }
                        if d0 != d1 {
                            let diff = i64::from(d1) - i64::from(d0);
                            c2.fmadd_i64(w[i + half] - w[i], diff);
                        }
                    }
                    (c0.reduce(), c2.reduce())
                };
                let c1 = previous_claim - c0 - c0 - c2;
                UnivariatePoly::new(vec![c0, c1, c2])
            }
            PackedProverState::OneHotRow0 {
                w,
                addr_evals,
                indices,
                ..
            } => {
                let half = indices.len() / 2;
                let (c0, c2) = if half >= 2048 {
                    let (a0, a2) = (0..half)
                        .into_par_iter()
                        .fold(
                            || (AkitaAccumulator::default(), AkitaAccumulator::default()),
                            |(mut c0, mut c2), i| {
                                let idx0 = indices[i];
                                let idx1 = indices[i + half];
                                match (idx0, idx1) {
                                    (None, None) => {}
                                    (Some(a0), None) => {
                                        let p0 = addr_evals[usize::from(a0)];
                                        let w0 = w[i];
                                        let w1 = w[i + half];
                                        c0.fmadd(w0, p0);
                                        c2.fmadd(w0 - w1, p0);
                                    }
                                    (None, Some(a1)) => {
                                        let p1 = addr_evals[usize::from(a1)];
                                        c2.fmadd(w[i + half] - w[i], p1);
                                    }
                                    (Some(a0), Some(a1)) => {
                                        let p0 = addr_evals[usize::from(a0)];
                                        let p1 = addr_evals[usize::from(a1)];
                                        let w0 = w[i];
                                        let w1 = w[i + half];
                                        c0.fmadd(w0, p0);
                                        c2.fmadd(w1 - w0, p1 - p0);
                                    }
                                }
                                (c0, c2)
                            },
                        )
                        .reduce(
                            || (AkitaAccumulator::default(), AkitaAccumulator::default()),
                            |(mut a0, mut a2), (b0, b2)| {
                                a0.merge(b0);
                                a2.merge(b2);
                                (a0, a2)
                            },
                        );
                    (a0.reduce(), a2.reduce())
                } else {
                    let mut c0 = AkitaAccumulator::default();
                    let mut c2 = AkitaAccumulator::default();
                    for i in 0..half {
                        let p0 = indices[i]
                            .map_or(AkitaField::default(), |a| addr_evals[usize::from(a)]);
                        let p1 = indices[i + half]
                            .map_or(AkitaField::default(), |a| addr_evals[usize::from(a)]);
                        let w0 = w[i];
                        let w1 = w[i + half];
                        c0.fmadd(w0, p0);
                        c2.fmadd(w1 - w0, p1 - p0);
                    }
                    (c0.reduce(), c2.reduce())
                };
                let c1 = previous_claim - c0 - c0 - c2;
                UnivariatePoly::new(vec![c0, c1, c2])
            }
            PackedProverState::OneHotAddress { entries, .. } => {
                let mut c0 = AkitaAccumulator::default();
                let mut c2 = AkitaAccumulator::default();
                for entry in entries {
                    let half = entry.addr_w.len() / 2;
                    for i in 0..half {
                        let a0 = entry.addr_w[i];
                        let a1 = entry.addr_w[i + half];
                        let h0 = entry.h_table[i];
                        let h1 = entry.h_table[i + half];
                        c0.fmadd(a0, h0);
                        c2.fmadd(a1 - a0, h1 - h0);
                    }
                }
                let c0 = c0.reduce();
                let c2 = c2.reduce();
                let c1 = previous_claim - c0 - c0 - c2;
                UnivariatePoly::new(vec![c0, c1, c2])
            }
        };
        Ok(poly)
    }

    fn finish_rounds(&mut self, bind: AkitaField) -> Result<(), SumcheckError<AkitaField>> {
        self.bind_challenge(bind);
        let PackedProverState::Dense { p, .. } = &self.state else {
            unreachable!("packed opening prover ends in dense row state");
        };
        debug_assert_eq!(p.len(), 1);
        self.final_eval = Some(p[0]);
        Ok(())
    }
}

impl<T: ProvingTranscript> DynRelationWitness<AkitaField, T> for PackedGroupOpeningProver {
    fn degree(&self) -> usize {
        2
    }

    fn input_claim(&self, _accumulator: &ProverOpeningAccumulator<AkitaField>) -> AkitaField {
        self.input_claim
    }

    fn append_produced(
        &self,
        _accumulator: &mut ProverOpeningAccumulator<AkitaField>,
        transcript: &mut T,
        _sumcheck_challenges: &[AkitaField],
    ) {
        transcript.send_scalar(&self.reduced_claim());
    }
}

// ---------------------------------------------------------------------------
// Prover preprocessing & main entry point
// ---------------------------------------------------------------------------

type SetupKey = (GroupLayout, usize, [u8; 32]);

/// Model preprocessing for repeated Akita proofs on the CPU.
pub struct ProverPreprocessing<'a> {
    verifier: VerifierPreprocessing<'a>,
    shared: AtlasSharedPreprocessing,
    setups: Mutex<BTreeMap<SetupKey, Arc<AkitaProverSetup>>>,
}

impl<'a> ProverPreprocessing<'a> {
    /// Load the public preprocessing and pre-warm the Akita prover and verifier setups once.
    pub fn new(model: &'a Model) -> Result<Self, ProofVerifyError> {
        let verifier = VerifierPreprocessing::new_unwarmed(model)?;
        let shared = AtlasSharedPreprocessing::preprocess(model.clone());
        let mut setups = BTreeMap::new();
        if let Some(plan) = verifier.static_plan() {
            let built: Vec<_> = if plan.groups.len() <= 1 {
                plan.groups
                    .iter()
                    .map(|group| {
                        let (prover_setup, verifier_setup) =
                            AkitaScheme::setup(group.setup.clone()).map_err(opening_error)?;
                        Ok((
                            (group.layout, 1, group.digest),
                            prover_setup,
                            verifier_setup,
                            group,
                        ))
                    })
                    .collect::<Result<Vec<_>, ProofVerifyError>>()?
            } else {
                plan.groups
                    .par_iter()
                    .map(|group| {
                        let (prover_setup, verifier_setup) =
                            AkitaScheme::setup(group.setup.clone()).map_err(opening_error)?;
                        Ok((
                            (group.layout, 1, group.digest),
                            prover_setup,
                            verifier_setup,
                            group,
                        ))
                    })
                    .collect::<Result<Vec<_>, ProofVerifyError>>()?
            };
            for (key, prover_setup, verifier_setup, group) in built {
                group.set_verifier_setup(Arc::new(verifier_setup))?;
                setups.insert(key, Arc::new(prover_setup));
            }
        }
        Ok(Self {
            verifier,
            shared,
            setups: Mutex::new(setups),
        })
    }

    /// Prove with the cached plan and setups for these witness shapes.
    pub fn prove(
        &self,
        inputs: &[Tensor<i32>],
    ) -> Result<(ONNXProof, ModelExecutionIO), ProofVerifyError> {
        prove_preprocessed(
            self,
            inputs,
            #[cfg(test)]
            None,
        )
    }

    /// The public preprocessing used by this prover.
    pub fn verifier(&self) -> &VerifierPreprocessing<'a> {
        &self.verifier
    }

    fn setup(&self, group: &CommitmentGroup) -> Result<Arc<AkitaProverSetup>, ProofVerifyError> {
        let key = (group.layout, 1, group.digest);
        let mut setups = self.setups.lock().map_err(opening_error)?;
        if let Some(setup) = setups.get(&key) {
            return Ok(setup.clone());
        }
        let (prover_setup, verifier_setup) =
            AkitaScheme::setup(group.setup.clone()).map_err(opening_error)?;
        group.set_verifier_setup(Arc::new(verifier_setup))?;
        let setup = Arc::new(prover_setup);
        setups.insert(key, setup.clone());
        Ok(setup)
    }
}

/// Prove a model execution using Akita on the CPU.
pub fn prove(
    model: &Model,
    inputs: &[Tensor<i32>],
) -> Result<(ONNXProof, ModelExecutionIO), ProofVerifyError> {
    ProverPreprocessing::new(model)?.prove(inputs)
}

#[cfg(test)]
#[derive(Default)]
struct ProofSections {
    commitments: std::ops::Range<usize>,
    openings: Vec<OpeningSections>,
}

#[cfg(test)]
struct OpeningSections {
    proof: std::ops::Range<usize>,
}

fn prove_preprocessed(
    preprocessing: &ProverPreprocessing<'_>,
    inputs: &[Tensor<i32>],
    #[cfg(test)] mut sections: Option<&mut ProofSections>,
) -> Result<(ONNXProof, ModelExecutionIO), ProofVerifyError> {
    let model = preprocessing.verifier.model();
    let schedule = preprocessing.verifier.schedule();
    let trace = model
        .trace(inputs)
        .map_err(|err| ProofVerifyError::Malformed(err.to_string()))?;
    let mut prover = Prover::<AkitaField, Blake2bProver>::new(preprocessing.shared.clone(), trace);
    preprocessing
        .verifier
        .bind_statement(&prover.io, &mut prover.transcript);
    let originals = polynomial_map(schedule, model, &prover.trace, &prover.buckets);
    let plan = preprocessing
        .verifier
        .commitment_plan(witness_shapes(&originals)?)?;

    // Resolve setups first (usually instant cache hits from `ProverPreprocessing::new`).
    let setups: Vec<Arc<AkitaProverSetup>> = plan
        .groups
        .iter()
        .map(|group| preprocessing.setup(group))
        .collect::<Result<_, _>>()?;

    // Pack and commit all groups (in parallel when there are multiple groups).
    let committed_groups: Vec<_> = if plan.groups.len() <= 1 {
        plan.groups
            .iter()
            .zip(setups)
            .map(|(group, setup)| {
                let (packed_witness, group_witness) = pack_group_witness(group, &originals)?;
                let (commitment, hint) = group_witness
                    .commit(&setup, group.digest)
                    .map_err(opening_error)?;
                Ok((packed_witness, group_witness, setup, commitment, hint))
            })
            .collect::<Result<Vec<_>, ProofVerifyError>>()?
    } else {
        plan.groups
            .par_iter()
            .zip(setups.into_par_iter())
            .map(|(group, setup)| {
                let (packed_witness, group_witness) = pack_group_witness(group, &originals)?;
                let (commitment, hint) = group_witness
                    .commit(&setup, group.digest)
                    .map_err(opening_error)?;
                Ok((packed_witness, group_witness, setup, commitment, hint))
            })
            .collect::<Result<Vec<_>, ProofVerifyError>>()?
    };

    let mut packed_witnesses = Vec::with_capacity(plan.groups.len());
    let mut commitments = Vec::with_capacity(plan.groups.len());
    let mut commitment_bytes = Vec::new();
    for (packed_witness, group_witness, setup, commitment, hint) in committed_groups {
        bincode::serde::encode_into_std_write(
            &commitment,
            &mut commitment_bytes,
            bincode::config::standard(),
        )
        .map_err(opening_error)?;
        packed_witnesses.push(packed_witness);
        commitments.push((group_witness, setup, commitment, hint));
    }

    #[cfg(test)]
    let commitment_start = prover.transcript.narg().len();
    prover
        .transcript
        .send_serializable(&AkitaMessage(commitment_bytes));
    #[cfg(test)]
    if let Some(sections) = sections.as_deref_mut() {
        sections.commitments = commitment_start..prover.transcript.narg().len();
    }

    let mut claimed = BTreeSet::new();
    for &node in model.outputs() {
        if claimed.insert(node) {
            output_claim_at(&mut prover, node.index(), OUTPUT_SUMCHECK);
        }
    }
    iop(schedule, &mut prover);

    // 1. Batched super-polynomial Booleanity + RowWeight checks on OneHot groups,
    //    plus any legacy per-polynomial checks on fallback dense groups.
    let dense_checks = plan.dense_coefficient_checks()?;
    let mut super_bool_provers = Vec::new();
    let mut super_rw_provers = Vec::new();
    for (group_index, (group, witness)) in plan.groups.iter().zip(&packed_witnesses).enumerate() {
        if let PackedWitness::OneHot { indices, .. } = witness {
            super_bool_provers.push(SuperOneHotBooleanityProver::new(
                group_index,
                group,
                indices.clone(),
                &mut prover.transcript,
            ));
            if group.needs_row_weight() {
                super_rw_provers.push(SuperOneHotRowWeightProver::new(
                    group_index,
                    group,
                    indices.clone(),
                    &mut prover.transcript,
                ));
            }
        }
    }
    let mut dense_provers: Vec<Box<dyn DynRelationWitness<AkitaField, Blake2bProver>>> =
        Vec::with_capacity(dense_checks.len());
    for check in dense_checks {
        let setup = check.draw(&mut prover.transcript);
        if check.one_hot_address_vars().is_some() {
            let witnesses = check
                .polynomials()
                .iter()
                .map(|id| match &originals[id] {
                    MultilinearPolynomial::OneHot(poly) => Ok(poly),
                    _ => Err(opening_error("missing original one-hot witness")),
                })
                .collect::<Result<Vec<_>, _>>()?;
            dense_provers.push(Box::new(BooleanityProver::new(check, setup, &witnesses)?));
        } else {
            let digits = check
                .polynomials()
                .iter()
                .map(|id| originals[id].clone())
                .collect();
            dense_provers.push(Box::new(DigitRangeProver::new(check, setup, digits)?));
        }
    }

    if !super_bool_provers.is_empty() || !super_rw_provers.is_empty() || !dense_provers.is_empty() {
        let mut witnesses: Vec<&mut dyn DynRelationWitness<AkitaField, Blake2bProver>> =
            Vec::with_capacity(
                super_bool_provers.len() + super_rw_provers.len() + dense_provers.len(),
            );
        for p in &mut super_bool_provers {
            witnesses.push(p);
        }
        for p in &mut super_rw_provers {
            witnesses.push(p);
        }
        for p in &mut dense_provers {
            witnesses.push(&mut **p);
        }
        let r_check =
            prove_relation_batch(witnesses, &mut prover.accumulator, &mut prover.transcript);
        for p in &mut super_bool_provers {
            let rounds = p.num_rounds();
            let ch = &r_check[r_check.len() - rounds..];
            let (ch_addr, ch_row) = ch.split_at(p.address_vars);
            p.produced_point = Some((low_to_high_point(ch_addr), low_to_high_point(ch_row)));
        }
        for p in &mut super_rw_provers {
            let rounds = p.num_rounds();
            let ch = &r_check[r_check.len() - rounds..];
            p.produced_point = Some(low_to_high_point(ch));
        }
    }

    if !plan.groups.is_empty() {
        let mut extra_by_group: Vec<Vec<PackedOpeningClaim>> = vec![Vec::new(); plan.groups.len()];
        for p in &super_bool_provers {
            extra_by_group[p.group_index].push(p.opening_claim());
        }
        for p in &super_rw_provers {
            extra_by_group[p.group_index].push(p.opening_claim());
        }

        let rho: AkitaField = prover.transcript.challenge_scalar();
        let mut group_provers: Vec<PackedGroupOpeningProver> = plan
            .groups
            .iter()
            .zip(&packed_witnesses)
            .zip(extra_by_group)
            .enumerate()
            .map(|(group_index, ((group, packed_witness), extra))| {
                let claims = collect_group_openings(
                    &plan,
                    group_index,
                    prover
                        .accumulator
                        .openings
                        .iter()
                        .map(|(id, (point, claim))| (id, point.r.as_slice(), *claim)),
                    extra,
                )?;
                PackedGroupOpeningProver::new(group, packed_witness, &claims, rho)
            })
            .collect::<Result<_, ProofVerifyError>>()?;
        let witnesses: Vec<&mut dyn DynRelationWitness<AkitaField, Blake2bProver>> = group_provers
            .iter_mut()
            .map(|p| p as &mut dyn DynRelationWitness<AkitaField, Blake2bProver>)
            .collect();
        let r_sumcheck =
            prove_relation_batch(witnesses, &mut prover.accumulator, &mut prover.transcript);

        let tag = protocol_tag(OPENING_TAG);
        let seeds: Vec<[u8; 32]> = (0..plan.groups.len())
            .map(|_| opening_seed(&mut prover.transcript))
            .collect();
        let prove_inputs: Vec<_> = plan
            .groups
            .iter()
            .zip(commitments)
            .zip(&group_provers)
            .zip(seeds)
            .map(|(((group, commit_data), group_prover), seed)| {
                let point = group.point(&r_sumcheck)?.to_vec();
                let value = group_prover.reduced_claim();
                Ok((commit_data, point, value, seed))
            })
            .collect::<Result<Vec<_>, ProofVerifyError>>()?;

        type CommittedGroup = (
            Group,
            Arc<AkitaProverSetup>,
            atlas_pcs::akita::AkitaCommitment,
            atlas_pcs::akita::AkitaProverHint,
        );
        type ProveTask = (CommittedGroup, Vec<AkitaField>, AkitaField, [u8; 32]);
        let prove_one = |((witness, setup, commitment, hint), point, value, seed): ProveTask|
         -> Result<Vec<u8>, ProofVerifyError> {
            let mut opening = prover_transcript::<Keccak>(&tag, &seed);
            let proof = witness
                .prove_opening(&setup, &commitment, hint, &point, &[value], &mut opening)
                .map_err(opening_error)?;
            bincode::serde::encode_to_vec(&proof, bincode::config::standard())
                .map_err(opening_error)
        };

        let encoded_proofs: Vec<Vec<u8>> = if prove_inputs.len() <= 1 {
            prove_inputs
                .into_iter()
                .map(prove_one)
                .collect::<Result<_, _>>()?
        } else {
            prove_inputs
                .into_par_iter()
                .map(prove_one)
                .collect::<Result<_, _>>()?
        };

        for bytes in encoded_proofs {
            #[cfg(test)]
            let proof_start = prover.transcript.narg().len();
            prover.transcript.send_serializable(&AkitaMessage(bytes));
            #[cfg(test)]
            if let Some(sections) = sections.as_deref_mut() {
                sections.openings.push(OpeningSections {
                    proof: proof_start..prover.transcript.narg().len(),
                });
            }
        }
    }
    Ok((ONNXProof(prover.transcript.into_narg()), prover.io))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx_proof::testing::ModelBuilder;
    use crate::onnx_proof::{range_bucket::BucketWitnesses, schedule::Schedule};
    use atlas_pcs::akita::schedule_artifacts;
    use jolt_atlas_verifier::onnx_proof::akita::{CommitmentPlan, PackedSegment};

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct WitnessGroup {
        layout: GroupLayout,
        polynomials: Vec<CommittedPoly>,
        segments: Vec<PackedSegment>,
    }

    fn plan_witness_groups(
        model: &Model,
        inputs: &[Tensor<i32>],
    ) -> Result<Vec<WitnessGroup>, ProofVerifyError> {
        let schedule = Schedule::<AkitaField>::compile(model)?;
        let trace = model
            .trace(inputs)
            .map_err(|error| ProofVerifyError::Malformed(error.to_string()))?;
        let buckets = BucketWitnesses::build(model, &trace);
        let polynomials = polynomial_map(&schedule, model, &trace, &buckets);
        let plan = CommitmentPlan::new(
            &witness_shapes(&polynomials)?,
            schedule_artifacts().map_err(opening_error)?,
        )?;
        Ok(plan
            .groups
            .iter()
            .map(|group| WitnessGroup {
                layout: group.layout,
                polynomials: group.polynomials.clone(),
                segments: group.segments.clone(),
            })
            .collect())
    }

    #[test]
    fn proves_and_verifies_a_model_with_packed_one_hot_groups() {
        let mut builder = ModelBuilder::new();
        let dictionary = builder.constant(Tensor::construct((0..16).collect(), vec![16, 1]));
        let short = builder.input(vec![512]);
        let long = builder.input(vec![1024]);
        let first = builder.gather(dictionary, short, 0, vec![512, 1]);
        let second = builder.gather(dictionary, long, 0, vec![1024, 1]);
        let tail = builder.constant(Tensor::construct(vec![0; 512], vec![512, 1]));
        let output = builder.concat(&[second, first, tail], 0);
        builder.mark_output(output);
        let model = builder.build();
        let inputs = [512, 1024].map(|rows| {
            Tensor::construct((0..rows).map(|i| (i % 16) as i32).collect(), vec![rows])
        });
        let planned = plan_witness_groups(&model, &inputs).unwrap();
        assert_eq!(planned.len(), 1);
        assert_eq!(planned[0].polynomials.len(), 2);
        let preprocessing = ProverPreprocessing::new(&model).unwrap();
        let mut sections = ProofSections::default();
        let (proof, io) = prove_preprocessed(&preprocessing, &inputs, Some(&mut sections)).unwrap();
        preprocessing.verifier().verify(&proof, &io).unwrap();
        let first_setup = preprocessing
            .setups
            .lock()
            .unwrap()
            .values()
            .next()
            .unwrap()
            .clone();
        let second_inputs = [512, 1024].map(|rows| {
            Tensor::construct(
                (0..rows).map(|i| ((i + 3) % 16) as i32).collect(),
                vec![rows],
            )
        });
        let mut second_sections = ProofSections::default();
        let (second_proof, second_io) =
            prove_preprocessed(&preprocessing, &second_inputs, Some(&mut second_sections)).unwrap();
        let verifier = preprocessing.verifier();
        verifier.verify(&second_proof, &second_io).unwrap();

        let [opening] = sections.openings.as_slice() else {
            panic!("expected one packed commitment group");
        };
        let [second_opening] = second_sections.openings.as_slice() else {
            panic!("expected one packed commitment group in the second proof");
        };
        for (label, first_range, second_range) in [
            (
                "commitments",
                sections.commitments,
                second_sections.commitments,
            ),
            (
                "opening proof",
                opening.proof.clone(),
                second_opening.proof.clone(),
            ),
        ] {
            let replacement = &second_proof.0[second_range];
            assert_ne!(&proof.0[first_range.clone()], replacement, "{label}");
            let mut mismatched = proof.clone();
            mismatched
                .0
                .splice(first_range, replacement.iter().copied());
            assert!(
                verifier.verify(&mismatched, &io).is_err(),
                "accepted different {label}"
            );
        }

        let setups = preprocessing.setups.lock().unwrap();
        assert_eq!(setups.len(), 1);
        assert!(Arc::ptr_eq(setups.values().next().unwrap(), &first_setup));
        let mut malformed = io.clone();
        let mut serialized = serde_json::to_value(&malformed.outputs[0]).unwrap();
        serialized["data"].as_array_mut().unwrap().pop();
        malformed.outputs[0] = serde_json::from_value(serialized).unwrap();
        assert!(matches!(
            verify(&proof, &model, &malformed),
            Err(ProofVerifyError::Malformed(_))
        ));

        let mut truncated = proof;
        truncated.0.pop();
        assert!(verify(&truncated, &model, &io).is_err());
    }

    #[test]
    fn proves_and_verifies_a_model_with_packed_range_digits() {
        let mut builder = ModelBuilder::new();
        let rows = 1 << 14;
        let left = builder.input(vec![rows, 1]);
        let right = builder.input(vec![rows, 1]);
        let indices = builder.input(vec![512]);
        let dictionary = builder.constant(Tensor::construct((0..16).collect(), vec![16, 1]));
        let gathered = builder.gather(dictionary, indices, 0, vec![512, 1]);
        let product = builder.mul(left, right);
        let mut members = vec![product];
        for size in [8192, 4096, 2048, 1024, 512] {
            members.push(builder.constant(Tensor::construct(vec![0; size], vec![size, 1])));
        }
        members.push(gathered);
        let output = builder.concat(&members, 0);
        builder.mark_output(output);
        let model = builder.build();
        let inputs = [
            Tensor::construct(vec![3; rows], vec![rows, 1]),
            Tensor::construct(vec![9; rows], vec![rows, 1]),
            Tensor::construct((0..512).map(|i| i % 16).collect(), vec![512]),
        ];
        let planned = plan_witness_groups(&model, &inputs).unwrap();
        // Native OneHot(K=16) and paired base-4 GlobalRemainderDigit pack into ONE OneHot(K=16) group.
        assert_eq!(planned.len(), 1);
        assert_eq!(planned[0].layout.one_hot_width(), Some(16));
        assert!(planned[0]
            .polynomials
            .iter()
            .any(|poly| matches!(poly, CommittedPoly::GlobalRemainderDigit(..))));
        let (proof, io) = prove(&model, &inputs).unwrap();
        verify(&proof, &model, &io).unwrap();
    }

    #[test]
    fn proves_and_verifies_small_gather_and_digits_in_one_hot_k16() {
        let mut builder = ModelBuilder::new();
        let dictionary = builder.constant(Tensor::construct((1..=8).collect(), vec![8, 1]));
        let indices = builder.input(vec![8]);
        let factors = builder.input(vec![8, 1]);
        let gathered = builder.gather(dictionary, indices, 0, vec![8, 1]);
        let product = builder.mul(gathered, factors);
        builder.mark_output(product);
        let model = builder.build();
        let inputs = [
            Tensor::construct((0..8).collect(), vec![8]),
            Tensor::construct((1..=8).collect(), vec![8, 1]),
        ];

        let groups = plan_witness_groups(&model, &inputs).unwrap();
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].layout.one_hot_width(), Some(16));
        assert!(groups[0]
            .polynomials
            .contains(&CommittedPoly::GatherRa(gathered)));
        assert!(groups[0]
            .polynomials
            .iter()
            .any(|id| matches!(id, CommittedPoly::GlobalRemainderDigit(..))));

        let (proof, io) = prove(&model, &inputs).unwrap();
        verify(&proof, &model, &io).unwrap();
    }

    #[test]
    fn proves_and_verifies_split_one_hot_for_wide_gather() {
        let mut builder = ModelBuilder::new();
        let dictionary = builder.constant(Tensor::construct((1..=32).collect(), vec![32, 1]));
        let indices = builder.input(vec![8]);
        let gathered = builder.gather(dictionary, indices, 0, vec![8, 1]);
        builder.mark_output(gathered);
        let model = builder.build();
        let inputs = [Tensor::construct((0..8).map(|i| i * 3).collect(), vec![8])];

        let groups = plan_witness_groups(&model, &inputs).unwrap();
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].layout.one_hot_width(), Some(16));
        assert!(groups[0]
            .polynomials
            .contains(&CommittedPoly::GatherRa(gathered)));

        let (proof, io) = prove(&model, &inputs).unwrap();
        verify(&proof, &model, &io).unwrap();
    }

    #[test]
    fn proves_multiple_outputs_with_short_one_hot_witnesses() {
        let mut builder = ModelBuilder::new();
        let dictionary = builder.constant(Tensor::construct((0..16).collect(), vec![16, 1]));
        let indices = builder.input(vec![16]);
        let gathered = builder.gather(dictionary, indices, 0, vec![16, 1]);
        let doubled = builder.add(gathered, gathered);
        builder.mark_output(gathered);
        builder.mark_output(doubled);
        builder.mark_output(gathered);
        let model = builder.build();
        let inputs = [Tensor::construct((0..16).collect(), vec![16])];

        let groups = plan_witness_groups(&model, &inputs).unwrap();
        let gather = CommittedPoly::GatherRa(gathered);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].layout.one_hot_width(), Some(16));
        assert!(groups[0].layout.num_vars() > 8);
        assert!(groups[0].polynomials.contains(&gather));

        let (proof, io) = prove(&model, &inputs).unwrap();
        verify(&proof, &model, &io).unwrap();
        let mut mismatched = io.clone();
        mismatched.outputs[1] = io.outputs[0].clone();
        assert!(verify(&proof, &model, &mismatched).is_err());
        let mut repeated = io;
        repeated.outputs[2] = repeated.outputs[1].clone();
        assert!(verify(&proof, &model, &repeated).is_err());
    }

    #[test]
    fn packs_multiple_gathers_into_a_single_group() {
        let mut builder = ModelBuilder::new();
        let dictionary = builder.constant(Tensor::construct((0..16).collect(), vec![16, 1]));
        let short = builder.input(vec![512]);
        let long = builder.input(vec![1024]);
        let mut expected = Vec::new();
        for index in 0..18 {
            let (indices, rows) = if index < 8 {
                (short, 512)
            } else {
                (long, 1024)
            };
            let gather = builder.gather(dictionary, indices, 0, vec![rows, 1]);
            builder.mark_output(gather);
            expected.push(CommittedPoly::GatherRa(gather));
        }
        let model = builder.build();
        let inputs = [512, 1024].map(|rows| {
            Tensor::construct(
                (0..rows).map(|index| (index % 16) as i32).collect(),
                vec![rows],
            )
        });
        let groups = plan_witness_groups(&model, &inputs).unwrap();
        assert_eq!(groups.len(), 1);
        // 10 * 1024 + 8 * 512 = 14336 rows -> 2^14 rows + 4 address vars = 18 vars.
        assert_eq!(groups[0].layout, GroupLayout::new(18, Some(16)).unwrap());
        assert_eq!(groups[0].polynomials.len(), expected.len());
        let (proof, io) = prove(&model, &inputs).unwrap();
        verify(&proof, &model, &io).unwrap();
    }

    #[test]
    fn rejects_multi_hot_and_non_boolean_super_one_hot_claims() {
        use atlas_sumcheck::opening_proof::VerifierOpeningAccumulator;
        use atlas_sumcheck::relation::verify_relation_batch;
        use atlas_transcript::{Blake2bVerifier, VerifyingTranscript};
        use jolt_atlas_verifier::onnx_proof::akita::{
            SuperOneHotBooleanityVerifier, SuperOneHotRowWeightVerifier,
        };

        let mut shapes = BTreeMap::new();
        shapes.insert(
            CommittedPoly::GlobalRemainderDigit(0, 0),
            WitnessShape::new(10, None).unwrap(),
        );
        let plan = CommitmentPlan::new(&shapes, schedule_artifacts().unwrap()).unwrap();
        let group = &plan.groups[0];
        let valid_indices = Arc::new(vec![Some(3u8); 1 << group.packed_row_vars()]);
        let mut prover_t = Blake2bProver::new(b"super-check-test");
        let mut rw =
            SuperOneHotRowWeightProver::new(0, group, valid_indices.clone(), &mut prover_t);
        let mut p_acc = ProverOpeningAccumulator::new();
        let r_p = prove_relation_batch(vec![&mut rw], &mut p_acc, &mut prover_t);
        rw.produced_point = Some(low_to_high_point(&r_p));
        let mut bytes = prover_t.into_narg();

        // Honest proof passes.
        {
            let mut verifier_t = Blake2bVerifier::new(b"super-check-test", bytes.clone());
            let rw_v = SuperOneHotRowWeightVerifier::draw(0, group, &mut verifier_t);
            let mut v_acc = VerifierOpeningAccumulator::new();
            verify_relation_batch(vec![&rw_v], &mut v_acc, &mut verifier_t).unwrap();
            verifier_t.finish().unwrap();
        }
        // Flipping the final claimed scalar (last 16 bytes) must be rejected.
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        {
            let mut verifier_t = Blake2bVerifier::new(b"super-check-test", bytes);
            let rw_v = SuperOneHotRowWeightVerifier::draw(0, group, &mut verifier_t);
            let mut v_acc = VerifierOpeningAccumulator::new();
            assert!(verify_relation_batch(vec![&rw_v], &mut v_acc, &mut verifier_t).is_err());
        }

        // Honest SuperOneHotBooleanity roundtrip and tamper rejection.
        let mut prover_t = Blake2bProver::new(b"super-bool-test");
        let mut bp = SuperOneHotBooleanityProver::new(0, group, valid_indices, &mut prover_t);
        let mut p_acc = ProverOpeningAccumulator::new();
        let _ = prove_relation_batch(vec![&mut bp], &mut p_acc, &mut prover_t);
        let mut bytes = prover_t.into_narg();
        {
            let mut verifier_t = Blake2bVerifier::new(b"super-bool-test", bytes.clone());
            let bp_v = SuperOneHotBooleanityVerifier::draw(0, group, &mut verifier_t);
            let mut v_acc = VerifierOpeningAccumulator::new();
            verify_relation_batch(vec![&bp_v], &mut v_acc, &mut verifier_t).unwrap();
            verifier_t.finish().unwrap();
        }
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        {
            let mut verifier_t = Blake2bVerifier::new(b"super-bool-test", bytes);
            let bp_v = SuperOneHotBooleanityVerifier::draw(0, group, &mut verifier_t);
            let mut v_acc = VerifierOpeningAccumulator::new();
            assert!(verify_relation_batch(vec![&bp_v], &mut v_acc, &mut verifier_t).is_err());
        }
    }
}
