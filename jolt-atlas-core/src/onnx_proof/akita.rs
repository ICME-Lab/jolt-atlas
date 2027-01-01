//! Pack Atlas witnesses into `AtlasSigned2` (`[-2, 1]`) super-polynomials and prove openings on CPU.

use super::{
    prover::{iop, output_claim_at, polynomial_map},
    AtlasSharedPreprocessing, ONNXProof, Prover,
};
use allocative::Allocative;
use atlas_algebra::{
    field::{
        akita::{AkitaAccumulator, AkitaField},
        Accumulator, CanonicalEncoding, Field, One, Ring,
    },
    poly::{
        multilinear::{BindingOrder, MultilinearPolynomial},
        split_eq::GruenSplitEqPolynomial,
        univariate::UnivariatePoly,
    },
    utils::errors::ProofVerifyError,
};
use atlas_pcs::akita::{prove_opening, AkitaProverSetup, AkitaScheme, Group, GroupLayout};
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
    collect_group_openings, opening_error, opening_seed, rho_powers, AkitaMessage, AlignedSubcube,
    CommitmentGroup, PackedClaimKind, PackedOpeningClaim, SegmentEncoding, WitnessShape,
    I32_BASE4_OFFSET, OPENING_TAG, OUTPUT_SUMCHECK,
};
pub use jolt_atlas_verifier::onnx_proof::akita::{verify, Preprocessing as VerifierPreprocessing};
use rayon::prelude::*;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex},
};

fn witness_shapes(
    polynomials: &BTreeMap<CommittedPoly, MultilinearPolynomial<AkitaField>>,
) -> Result<BTreeMap<CommittedPoly, WitnessShape>, ProofVerifyError> {
    polynomials
        .iter()
        .map(|(&id, polynomial)| {
            let k = match polynomial {
                MultilinearPolynomial::OneHot(poly) => Some(poly.K),
                _ => None,
            };
            Ok((id, WitnessShape::new(polynomial.get_num_vars(), k)?))
        })
        .collect()
}

fn fill_shifted_base4(
    dst: &mut [i8],
    poly: &MultilinearPolynomial<AkitaField>,
) -> Result<(i8, i8), ProofVerifyError> {
    match poly {
        MultilinearPolynomial::U8Scalars(s) => {
            if s.coeffs.len() != dst.len() {
                return Err(opening_error("base-four digit length mismatch"));
            }
            let convert = |out: &mut [i8], src: &[u8]| -> Result<(i8, i8), ProofVerifyError> {
                let mut lo = 0i8;
                let mut hi = 0i8;
                for (o, &d) in out.iter_mut().zip(src) {
                    if d >= 4 {
                        return Err(opening_error("base-four digit out of range"));
                    }
                    let v = (d as i8) - 2;
                    *o = v;
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
                Ok((lo, hi))
            };
            if dst.len() >= 16384 {
                dst.par_chunks_mut(4096)
                    .zip(s.coeffs.par_chunks(4096))
                    .map(|(o, src)| convert(o, src))
                    .try_reduce(|| (0i8, 0i8), |a, b| Ok((a.0.min(b.0), a.1.max(b.1))))
            } else {
                convert(dst, &s.coeffs)
            }
        }
        other => {
            let mut lo = 0i8;
            let mut hi = 0i8;
            for (i, o) in dst.iter_mut().enumerate() {
                let v = other
                    .get_coeff(i)
                    .to_u128_checked()
                    .ok_or_else(|| opening_error("base-four digit out of range"))?;
                if v >= 4 {
                    return Err(opening_error("base-four digit out of range"));
                }
                let s = (v as i8) - 2;
                *o = s;
                lo = lo.min(s);
                hi = hi.max(s);
            }
            Ok((lo, hi))
        }
    }
}

fn fill_base4_block(
    dst: &mut [i8],
    poly: &MultilinearPolynomial<AkitaField>,
    orig_len: usize,
    log_digits: usize,
    offset: u64,
) -> Result<(i8, i8), ProofVerifyError> {
    let num_digits = 1usize << log_digits;
    match poly {
        MultilinearPolynomial::I32Scalars(s) if log_digits == 4 && offset == I32_BASE4_OFFSET => {
            if orig_len >= 4096 {
                let (lo, hi) = dst
                    .par_chunks_mut(orig_len)
                    .enumerate()
                    .map(|(k, digit_dst)| {
                        let shift = 2 * k;
                        let mut lo = 0i8;
                        let mut hi = 0i8;
                        for (o, &v) in digit_dst.iter_mut().zip(&s.coeffs) {
                            let u = (i64::from(v) + offset as i64) as u32;
                            let d = (((u >> shift) & 3) as i8) - 2;
                            *o = d;
                            lo = lo.min(d);
                            hi = hi.max(d);
                        }
                        (lo, hi)
                    })
                    .reduce(|| (0i8, 0i8), |a, b| (a.0.min(b.0), a.1.max(b.1)));
                Ok((lo, hi))
            } else {
                let mut lo = 0i8;
                let mut hi = 0i8;
                for x in 0..orig_len {
                    let u = (i64::from(s.coeffs[x]) + offset as i64) as u32;
                    for k in 0..16usize {
                        let d = (((u >> (2 * k)) & 3) as i8) - 2;
                        dst[k * orig_len + x] = d;
                        lo = lo.min(d);
                        hi = hi.max(d);
                    }
                }
                Ok((lo, hi))
            }
        }
        MultilinearPolynomial::U64Scalars(s) if log_digits == 5 && offset == 0 => {
            if orig_len >= 4096 {
                let (lo, hi) = dst
                    .par_chunks_mut(orig_len)
                    .enumerate()
                    .map(|(k, digit_dst)| {
                        let shift = 2 * k;
                        let mut lo = 0i8;
                        let mut hi = 0i8;
                        for (o, &u) in digit_dst.iter_mut().zip(&s.coeffs) {
                            let d = (((u >> shift) & 3) as i8) - 2;
                            *o = d;
                            lo = lo.min(d);
                            hi = hi.max(d);
                        }
                        (lo, hi)
                    })
                    .reduce(|| (0i8, 0i8), |a, b| (a.0.min(b.0), a.1.max(b.1)));
                Ok((lo, hi))
            } else {
                let mut lo = 0i8;
                let mut hi = 0i8;
                for x in 0..orig_len {
                    let u = s.coeffs[x];
                    for k in 0..32usize {
                        let d = (((u >> (2 * k)) & 3) as i8) - 2;
                        dst[k * orig_len + x] = d;
                        lo = lo.min(d);
                        hi = hi.max(d);
                    }
                }
                Ok((lo, hi))
            }
        }
        _ => {
            let max_bits = 2 * num_digits;
            let shift = AkitaField::from_u64(offset);
            let mut lo = 0i8;
            let mut hi = 0i8;
            for x in 0..orig_len {
                let val = (poly.get_coeff(x) + shift)
                    .to_u128_checked()
                    .ok_or_else(|| opening_error("base-four encoded scalar out of range"))?;
                if max_bits < 128 && (val >> max_bits) != 0 {
                    return Err(opening_error("base-four encoded scalar exceeds bit width"));
                }
                for k in 0..num_digits {
                    let d = (((val >> (2 * k)) & 3) as i8) - 2;
                    dst[k * orig_len + x] = d;
                    lo = lo.min(d);
                    hi = hi.max(d);
                }
            }
            Ok((lo, hi))
        }
    }
}

fn fill_boolean_one_hot(
    dst: &mut [i8],
    poly: &MultilinearPolynomial<AkitaField>,
) -> Result<(i8, i8), ProofVerifyError> {
    let MultilinearPolynomial::OneHot(oh) = poly else {
        return Err(opening_error(
            "expected one-hot witness in Boolean Akita segment",
        ));
    };
    let rows = oh.nonzero_indices.len();
    if rows * oh.K != dst.len() {
        return Err(opening_error("one-hot witness size mismatch"));
    }
    if rows >= 16384 && oh.K >= 4 {
        let invalid = oh
            .nonzero_indices
            .par_iter()
            .any(|idx| idx.is_some_and(|a| usize::from(a) >= oh.K));
        if invalid {
            return Err(opening_error("one-hot index out of range"));
        }
        let any_one = dst
            .par_chunks_mut(rows)
            .enumerate()
            .map(|(a, slice)| {
                let mut found = false;
                for (o, &idx) in slice.iter_mut().zip(oh.nonzero_indices.iter()) {
                    if idx.is_some_and(|v| usize::from(v) == a) {
                        *o = 1;
                        found = true;
                    }
                }
                found
            })
            .reduce(|| false, |a, b| a | b);
        Ok((0, i8::from(any_one)))
    } else {
        let mut any_one = false;
        for (x, &idx) in oh.nonzero_indices.iter().enumerate() {
            if let Some(a) = idx {
                let a = usize::from(a);
                if a >= oh.K {
                    return Err(opening_error("one-hot index out of range"));
                }
                dst[a * rows + x] = 1;
                any_one = true;
            }
        }
        Ok((0, i8::from(any_one)))
    }
}

fn group_span_align(packed_vars: usize) -> usize {
    if packed_vars <= COLLAPSE_VARS {
        return 1usize << packed_vars;
    }
    let collapse_round = packed_vars - COLLAPSE_VARS;
    let i8_rounds = I8_ROUNDS.min(collapse_round);
    let align_bits = collapse_round
        .max(i8_rounds + SPAN_CHUNK_VARS)
        .min(packed_vars - 1);
    1usize << align_bits
}

/// Build the single packed `AtlasSigned2` (`[-2, 1]`) super-polynomial for `group`.
///
/// Allocates only the active prefix up to the aligned end of the last segment and shares that
/// `Arc<Vec<i8>>` directly with `akita-cpu-backend` (zero cloning and zero tail allocation).
#[tracing::instrument(skip_all, name = "akita::pack_group_witness")]
fn pack_group_witness(
    group: &CommitmentGroup,
    originals: &BTreeMap<CommittedPoly, MultilinearPolynomial<AkitaField>>,
) -> Result<(Arc<Vec<i8>>, Group), ProofVerifyError> {
    let packed_vars = group.packed_vars();
    let total_cells = 1usize << packed_vars;

    let mut items: Vec<(usize, usize, CommittedPoly, usize, SegmentEncoding)> = group
        .segments
        .iter()
        .map(|seg| {
            (
                seg.cell_offset,
                1usize << seg.block_vars,
                seg.poly,
                1usize << seg.orig_vars,
                seg.encoding,
            )
        })
        .collect();
    items.sort_by_key(|(offset, _, _, _, _)| *offset);

    let live_end = items
        .last()
        .map_or(0, |(offset, len, _, _, _)| offset + len);
    let align = group_span_align(packed_vars);
    let alloc_len = if packed_vars <= COLLAPSE_VARS {
        total_cells
    } else {
        live_end.next_multiple_of(align).min(total_cells).max(16)
    };
    let mut coeffs = vec![0i8; alloc_len];

    let mut slices = Vec::with_capacity(items.len());
    let mut cursor = 0usize;
    let mut rest = coeffs.as_mut_slice();
    for (offset, len, poly, orig_len, encoding) in items {
        let skip = offset
            .checked_sub(cursor)
            .ok_or_else(|| opening_error("overlapping packed Akita segments"))?;
        let (_, after_skip) = rest.split_at_mut(skip);
        let (slice, tail) = after_skip.split_at_mut(len);
        slices.push((poly, orig_len, encoding, slice));
        cursor = offset + len;
        rest = tail;
    }

    let extrema = slices
        .into_par_iter()
        .map(|(poly, orig_len, encoding, dst)| {
            let witness = &originals[&poly];
            match encoding {
                SegmentEncoding::Boolean => fill_boolean_one_hot(dst, witness),
                SegmentEncoding::ShiftedBase4 => fill_shifted_base4(dst, witness),
                SegmentEncoding::Base4Block { log_digits, offset } => {
                    fill_base4_block(dst, witness, orig_len, log_digits, offset)
                }
            }
        })
        .try_reduce(|| (0i8, 0i8), |a, b| Ok((a.0.min(b.0), a.1.max(b.1))))?;

    let coeffs = Arc::new(coeffs);
    let group_witness = Group::from_signed_arc(coeffs.clone(), live_end, packed_vars, extrema)
        .map_err(opening_error)?;
    Ok((coeffs, group_witness))
}

// ---------------------------------------------------------------------------
// Super-polynomial range & Booleanity sumcheck provers
// ---------------------------------------------------------------------------

/// Integer LUT for Round 0 over valid shifted base-4 pairs `(s0, s1) ∈ {-2, -1, 0, 1}^2`,
/// indexed by `(s0 + 2) * 4 + (s1 + 2)`:
/// `(r(2*s1 - s0), r(3*s1 - 2*s0), (s1 - s0)^4)` where `r(v) = (v+2)(v+1)v(v-1)`.
const SIGNED2_ROUND0_LUT: [[u16; 3]; 16] = {
    let mut table = [[0u16; 3]; 16];
    let mut d0 = 0i32;
    while d0 < 4 {
        let mut d1 = 0i32;
        while d1 < 4 {
            let diff = d1 - d0;
            let v2 = d1 + diff;
            let v3 = v2 + diff;
            let r2 = v2 * (v2 - 1) * (v2 - 2) * (v2 - 3);
            let r3 = v3 * (v3 - 1) * (v3 - 2) * (v3 - 3);
            let d4 = diff * diff * diff * diff;
            table[(d0 as usize) * 4 + (d1 as usize)] = [r2 as u16, r3 as u16, d4 as u16];
            d1 += 1;
        }
        d0 += 1;
    }
    table
};

/// `r(v) = (v + 2)(v + 1)v(v - 1) = t(t - 2)` where `t = v(v + 1)` (2 multiplications).
#[inline(always)]
fn signed2_residual(v: AkitaField) -> AkitaField {
    let t = v * (v + AkitaField::one());
    let two = AkitaField::one() + AkitaField::one();
    t * (t - two)
}

fn signed2_round1_values(r0: AkitaField) -> [AkitaField; 16] {
    let base = [
        AkitaField::from_i64(-2),
        AkitaField::from_i64(-1),
        AkitaField::default(),
        AkitaField::one(),
    ];
    let mut vals = [AkitaField::default(); 16];
    for c0 in 0..4 {
        let f0 = base[c0];
        for c1 in 0..4 {
            let f1 = base[c1];
            vals[(c0 << 2) | c1] = f0 + r0 * (f1 - f0);
        }
    }
    vals
}

fn bind_low_to_high(evals: &mut Vec<AkitaField>, r: AkitaField) {
    let next_len = evals.len().div_ceil(2);
    let full_pairs = evals.len() / 2;
    let has_tail = (evals.len() & 1) == 1;
    if next_len >= 4096 {
        let mut next: Vec<AkitaField> = (0..full_pairs)
            .into_par_iter()
            .map(|i| {
                let v0 = evals[2 * i];
                v0 + r * (evals[2 * i + 1] - v0)
            })
            .collect();
        if has_tail {
            next.push(evals[2 * full_pairs] * (AkitaField::one() - r));
        }
        *evals = next;
    } else {
        for i in 0..full_pairs {
            let v0 = evals[2 * i];
            evals[i] = v0 + r * (evals[2 * i + 1] - v0);
        }
        if has_tail {
            evals[full_pairs] = evals[2 * full_pairs] * (AkitaField::one() - r);
        }
        evals.truncate(next_len);
    }
}

/// Evaluate the little-endian tensor product `⊗_{t=0}^{b-1} (1 - r_t, r_t)` where `r_0` is bit 0.
fn tensor_evals_l2h(bound_r: &[AkitaField]) -> Vec<AkitaField> {
    let mut table = Vec::with_capacity(1usize << bound_r.len());
    table.push(AkitaField::one());
    for &r in bound_r {
        let one_minus_r = AkitaField::one() - r;
        let cur = table.len();
        table.resize(cur * 2, AkitaField::default());
        for i in 0..cur {
            let v = table[i];
            table[i] = v * one_minus_r;
            table[i + cur] = v * r;
        }
    }
    table
}

/// Active prefix length inside `subcube` covered by `group.segments` (trailing cells are zero).
fn subcube_used_cells(group: &CommitmentGroup, subcube: AlignedSubcube) -> usize {
    let end = subcube.offset + (1usize << subcube.vars);
    group
        .segments
        .iter()
        .filter(|s| s.cell_offset >= subcube.offset && s.cell_offset < end)
        .map(|s| (s.cell_offset + (1usize << s.block_vars)) - subcube.offset)
        .max()
        .unwrap_or(0)
}

#[inline(always)]
fn eval_i8_with_eq(bytes: &[i8], eq: &[AkitaField]) -> AkitaField {
    let mut acc = AkitaField::default();
    for (&b, &w) in bytes.iter().zip(eq) {
        if b == 1 {
            acc += w;
        } else if b == -1 {
            acc -= w;
        } else if b != 0 {
            acc += AkitaField::from_i64(i64::from(b)) * w;
        }
    }
    acc
}

/// Fast bitscan evaluation of 8 bytes packed in `w: u64` against `eq[..8]`.
/// Uses `m &= m - 1` when all 8 bytes are in `{0, 1}` (1 iteration per `1`-byte),
/// falling back to exact `eval_i8_with_eq` otherwise.
#[inline(always)]
fn eval_bool8_with_eq(w: u64, bytes: &[i8], eq: &[AkitaField]) -> AkitaField {
    if (w & 0xfe_fe_fe_fe_fe_fe_fe_fe) == 0 {
        let mut m = w;
        let mut acc = AkitaField::default();
        while m != 0 {
            let j = (m.trailing_zeros() >> 3) as usize;
            acc += eq[j];
            m &= m - 1;
        }
        acc
    } else {
        eval_i8_with_eq(bytes, eq)
    }
}

#[derive(Allocative)]
enum Signed2RangeState {
    I8Round0,
    I8Round1 {
        r0: AkitaField,
    },
    I8Round2 {
        #[allocative(skip)]
        bind_lut: Box<[AkitaField; 256]>,
    },
    Dense(Vec<AkitaField>),
}

/// Prover for `0 = Σ_{y ∈ {0,1}^v} eq(r_b4, y) · (P(prefix || y)+2)(P+1)P(P-1)` on one
/// aligned base-4 sub-cube.
///
/// Uses integer LUT16 on Round 0, LUT256 on Round 1, and L1-resident `bind_lut[256]` on Round 2,
/// delaying dense `Vec<AkitaField>` materialization until `used_cells / 8` and truncating all
/// trailing zero padding beyond `used_cells`.
#[derive(Allocative)]
struct SuperSigned2RangeProver {
    group_index: usize,
    #[allocative(skip)]
    subcube: AlignedSubcube,
    used_cells: usize,
    #[allocative(skip)]
    eq: GruenSplitEqPolynomial<AkitaField>,
    #[allocative(skip)]
    coeffs: Arc<Vec<i8>>,
    state: Signed2RangeState,
    final_claim: Option<AkitaField>,
    produced_point: Option<Vec<AkitaField>>,
}

impl SuperSigned2RangeProver {
    fn new(
        group_index: usize,
        subcube: AlignedSubcube,
        used_cells: usize,
        coeffs: Arc<Vec<i8>>,
        transcript: &mut impl Transcript,
    ) -> Self {
        let r_b4: Vec<AkitaField> = transcript.challenge_vector(subcube.vars);
        let eq = GruenSplitEqPolynomial::new(&r_b4, BindingOrder::LowToHigh);
        let used_cells = used_cells.min(1usize << subcube.vars);
        let state = if subcube.vars >= 2 {
            Signed2RangeState::I8Round0
        } else {
            let slice = &coeffs[subcube.offset..subcube.offset + used_cells];
            Signed2RangeState::Dense(
                slice
                    .iter()
                    .map(|&v| AkitaField::from_i64(i64::from(v)))
                    .collect(),
            )
        };
        Self {
            group_index,
            subcube,
            used_cells,
            eq,
            coeffs,
            state,
            final_claim: None,
            produced_point: None,
        }
    }

    fn subcube_slice(&self) -> &[i8] {
        let end = (self.subcube.offset + (1usize << self.subcube.vars)).min(self.coeffs.len());
        &self.coeffs[self.subcube.offset..end]
    }

    fn bind(&mut self, challenge: AkitaField) {
        self.eq.bind(challenge);
        let state = std::mem::replace(&mut self.state, Signed2RangeState::Dense(Vec::new()));
        self.state = match state {
            Signed2RangeState::I8Round0 => Signed2RangeState::I8Round1 { r0: challenge },
            Signed2RangeState::I8Round1 { r0 } => {
                let vals = signed2_round1_values(r0);
                let mut bind_lut = Box::new([AkitaField::default(); 256]);
                for c0 in 0..16 {
                    let v0 = vals[c0];
                    for c1 in 0..16 {
                        bind_lut[(c0 << 4) | c1] = v0 + challenge * (vals[c1] - v0);
                    }
                }
                if self.subcube.vars >= 3 {
                    Signed2RangeState::I8Round2 { bind_lut }
                } else {
                    let slice = self.subcube_slice();
                    let quarter = self.used_cells.div_ceil(4);
                    let dense: Vec<AkitaField> = (0..quarter)
                        .map(|i| {
                            let o = 4 * i;
                            let d0 = (slice[o] + 2) as usize;
                            let d1 = (slice[o + 1] + 2) as usize;
                            let d2 = (slice[o + 2] + 2) as usize;
                            let d3 = (slice[o + 3] + 2) as usize;
                            let c0 = (d0 << 2) | d1;
                            let c1 = (d2 << 2) | d3;
                            bind_lut[(c0 << 4) | c1]
                        })
                        .collect();
                    Signed2RangeState::Dense(dense)
                }
            }
            Signed2RangeState::I8Round2 { bind_lut } => {
                let slice = self.subcube_slice();
                let eighth = self.used_cells.div_ceil(8);
                let lut = bind_lut.as_ref();
                let eval_octet = |i: usize| -> AkitaField {
                    let o = 8 * i;
                    let w = u64::from_ne_bytes([
                        slice[o] as u8,
                        slice[o + 1] as u8,
                        slice[o + 2] as u8,
                        slice[o + 3] as u8,
                        slice[o + 4] as u8,
                        slice[o + 5] as u8,
                        slice[o + 6] as u8,
                        slice[o + 7] as u8,
                    ]);
                    if w == 0 {
                        return AkitaField::default();
                    }
                    let c0 = ((((slice[o] + 2) as usize) << 2) | ((slice[o + 1] + 2) as usize))
                        << 4
                        | ((((slice[o + 2] + 2) as usize) << 2) | ((slice[o + 3] + 2) as usize));
                    let c1 = ((((slice[o + 4] + 2) as usize) << 2) | ((slice[o + 5] + 2) as usize))
                        << 4
                        | ((((slice[o + 6] + 2) as usize) << 2) | ((slice[o + 7] + 2) as usize));
                    let v0 = lut[c0];
                    v0 + challenge * (lut[c1] - v0)
                };
                let dense: Vec<AkitaField> = if eighth >= 4096 {
                    (0..eighth).into_par_iter().map(eval_octet).collect()
                } else {
                    (0..eighth).map(eval_octet).collect()
                };
                Signed2RangeState::Dense(dense)
            }
            Signed2RangeState::Dense(mut rows) => {
                bind_low_to_high(&mut rows, challenge);
                Signed2RangeState::Dense(rows)
            }
        };
    }

    fn opening_claim(&self) -> PackedOpeningClaim {
        PackedOpeningClaim {
            kind: PackedClaimKind::SubcubePoint {
                subcube: self.subcube,
                point: self
                    .produced_point
                    .as_ref()
                    .expect("SuperSigned2RangeProver finished")
                    .clone(),
            },
            claim: self.final_claim.expect("SuperSigned2RangeProver finished"),
        }
    }
}

impl ProveRounds<AkitaField> for SuperSigned2RangeProver {
    fn num_rounds(&self) -> usize {
        self.subcube.vars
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
        let e_out = self.eq.e_out_current();
        let e_in = self.eq.e_in_current();
        let in_len = e_in.len();
        let in_bits = in_len.trailing_zeros() as usize;

        let res = match &self.state {
            Signed2RangeState::I8Round0 => {
                let evals = self.subcube_slice();
                let active_pairs = self.used_cells.div_ceil(2);
                let active_x_out = active_pairs.div_ceil(in_len).min(e_out.len());
                let [s2, s3, s4] = e_out[..active_x_out]
                    .par_iter()
                    .enumerate()
                    .fold(
                        || [AkitaAccumulator::default(); 3],
                        |mut outer, (x_out, &e_out_val)| {
                            let base_pair = x_out << in_bits;
                            let limit_in = (active_pairs - base_pair).min(in_len);
                            let base = base_pair << 1;
                            let slice = &evals[base..base + (limit_in << 1)];
                            let mut in2 = AkitaAccumulator::default();
                            let mut in3 = AkitaAccumulator::default();
                            let mut in4 = AkitaAccumulator::default();
                            for (x_in, &e_in_val) in e_in[..limit_in].iter().enumerate() {
                                let s0 = slice[2 * x_in];
                                let s1 = slice[2 * x_in + 1];
                                if s0 == s1 {
                                    continue;
                                }
                                let idx = ((s0 + 2) as usize) * 4 + ((s1 + 2) as usize);
                                let [r2, r3, d4] = SIGNED2_ROUND0_LUT[idx];
                                if r2 != 0 {
                                    in2.fmadd_u64(e_in_val, u64::from(r2));
                                }
                                if r3 != 0 {
                                    in3.fmadd_u64(e_in_val, u64::from(r3));
                                }
                                in4.fmadd_u64(e_in_val, u64::from(d4));
                            }
                            outer[0].fmadd(e_out_val, in2.reduce());
                            outer[1].fmadd(e_out_val, in3.reduce());
                            outer[2].fmadd(e_out_val, in4.reduce());
                            outer
                        },
                    )
                    .reduce(
                        || [AkitaAccumulator::default(); 3],
                        |mut a, b| {
                            a[0].merge(b[0]);
                            a[1].merge(b[1]);
                            a[2].merge(b[2]);
                            a
                        },
                    )
                    .map(Accumulator::reduce);
                let totals = [AkitaField::default(), s2, s3, s4];
                self.eq
                    .gruen_poly_from_evals(&totals, previous_claim, AkitaField::default)
            }
            Signed2RangeState::I8Round1 { r0 } => {
                let vals = signed2_round1_values(*r0);
                let mut r1_lut = [AkitaField::default(); 16];
                for c in 0..16 {
                    r1_lut[c] = signed2_residual(vals[c]);
                }
                let mut r2_lut = [AkitaField::default(); 256];
                let mut r3_lut = [AkitaField::default(); 256];
                let mut d4_lut = [AkitaField::default(); 256];
                for c0 in 0..16 {
                    let v0 = vals[c0];
                    for c1 in 0..16 {
                        let v1 = vals[c1];
                        let delta = v1 - v0;
                        let v2 = v1 + delta;
                        let v3 = v2 + delta;
                        let idx = (c0 << 4) | c1;
                        r2_lut[idx] = signed2_residual(v2);
                        r3_lut[idx] = signed2_residual(v3);
                        d4_lut[idx] = delta.square().square();
                    }
                }
                let evals = self.subcube_slice();
                let active_quads = self.used_cells.div_ceil(4);
                let active_x_out = active_quads.div_ceil(in_len).min(e_out.len());
                let totals = e_out[..active_x_out]
                    .par_iter()
                    .enumerate()
                    .fold(
                        || [AkitaAccumulator::default(); 4],
                        |mut outer, (x_out, &e_out_val)| {
                            let base_quad = x_out << in_bits;
                            let limit_in = (active_quads - base_quad).min(in_len);
                            let base = base_quad << 2;
                            let slice = &evals[base..base + (limit_in << 2)];
                            let mut in1 = AkitaAccumulator::default();
                            let mut in2 = AkitaAccumulator::default();
                            let mut in3 = AkitaAccumulator::default();
                            let mut in4 = AkitaAccumulator::default();
                            for (x_in, &e_in_val) in e_in[..limit_in].iter().enumerate() {
                                let o = 4 * x_in;
                                let s0 = slice[o];
                                let s1 = slice[o + 1];
                                let s2 = slice[o + 2];
                                let s3 = slice[o + 3];
                                if s0 == s1 && s1 == s2 && s2 == s3 {
                                    continue;
                                }
                                let c0 = (((s0 + 2) as usize) << 2) | ((s1 + 2) as usize);
                                let c1 = (((s2 + 2) as usize) << 2) | ((s3 + 2) as usize);
                                let idx = (c0 << 4) | c1;
                                if s2 != s3 {
                                    in1.fmadd(e_in_val, r1_lut[c1]);
                                }
                                in2.fmadd(e_in_val, r2_lut[idx]);
                                in3.fmadd(e_in_val, r3_lut[idx]);
                                if c0 != c1 {
                                    in4.fmadd(e_in_val, d4_lut[idx]);
                                }
                            }
                            outer[0].fmadd(e_out_val, in1.reduce());
                            outer[1].fmadd(e_out_val, in2.reduce());
                            outer[2].fmadd(e_out_val, in3.reduce());
                            outer[3].fmadd(e_out_val, in4.reduce());
                            outer
                        },
                    )
                    .reduce(
                        || [AkitaAccumulator::default(); 4],
                        |mut a, b| {
                            for k in 0..4 {
                                a[k].merge(b[k]);
                            }
                            a
                        },
                    )
                    .map(Accumulator::reduce);
                self.eq.gruen_poly_from_evals(&totals, previous_claim, || {
                    let mut sum = AkitaAccumulator::default();
                    for (x_out, &e_out_val) in e_out[..active_x_out].iter().enumerate() {
                        let base_quad = x_out << in_bits;
                        let limit_in = (active_quads - base_quad).min(in_len);
                        let base = base_quad << 2;
                        let mut inner = AkitaAccumulator::default();
                        for (x_in, &e_in_val) in e_in[..limit_in].iter().enumerate() {
                            let o = base + 4 * x_in;
                            let s0 = evals[o];
                            let s1 = evals[o + 1];
                            if s0 != s1 {
                                let c0 = (((s0 + 2) as usize) << 2) | ((s1 + 2) as usize);
                                inner.fmadd(e_in_val, r1_lut[c0]);
                            }
                        }
                        sum.fmadd(e_out_val, inner.reduce());
                    }
                    sum.reduce()
                })
            }
            Signed2RangeState::I8Round2 { bind_lut } => {
                let evals = self.subcube_slice();
                let lut = bind_lut.as_ref();
                let active_octets = self.used_cells.div_ceil(8);
                let active_x_out = active_octets.div_ceil(in_len).min(e_out.len());
                let totals = e_out[..active_x_out]
                    .par_iter()
                    .enumerate()
                    .fold(
                        || [AkitaAccumulator::default(); 4],
                        |mut outer, (x_out, &e_out_val)| {
                            let base_oct = x_out << in_bits;
                            let limit_in = (active_octets - base_oct).min(in_len);
                            let base = base_oct << 3;
                            let slice = &evals[base..base + (limit_in << 3)];
                            let mut in1 = AkitaAccumulator::default();
                            let mut in2 = AkitaAccumulator::default();
                            let mut in3 = AkitaAccumulator::default();
                            let mut in4 = AkitaAccumulator::default();
                            for (x_in, &e_in_val) in e_in[..limit_in].iter().enumerate() {
                                let o = 8 * x_in;
                                let w = u64::from_ne_bytes([
                                    slice[o] as u8,
                                    slice[o + 1] as u8,
                                    slice[o + 2] as u8,
                                    slice[o + 3] as u8,
                                    slice[o + 4] as u8,
                                    slice[o + 5] as u8,
                                    slice[o + 6] as u8,
                                    slice[o + 7] as u8,
                                ]);
                                if w == 0 {
                                    continue;
                                }
                                let c0 = ((((slice[o] + 2) as usize) << 2)
                                    | ((slice[o + 1] + 2) as usize))
                                    << 4
                                    | ((((slice[o + 2] + 2) as usize) << 2)
                                        | ((slice[o + 3] + 2) as usize));
                                let c1 = ((((slice[o + 4] + 2) as usize) << 2)
                                    | ((slice[o + 5] + 2) as usize))
                                    << 4
                                    | ((((slice[o + 6] + 2) as usize) << 2)
                                        | ((slice[o + 7] + 2) as usize));
                                let v0 = lut[c0];
                                let v1 = lut[c1];
                                let delta = v1 - v0;
                                let v2 = v1 + delta;
                                let v3 = v2 + delta;
                                in1.fmadd(e_in_val, signed2_residual(v1));
                                in2.fmadd(e_in_val, signed2_residual(v2));
                                in3.fmadd(e_in_val, signed2_residual(v3));
                                in4.fmadd(e_in_val, delta.square().square());
                            }
                            outer[0].fmadd(e_out_val, in1.reduce());
                            outer[1].fmadd(e_out_val, in2.reduce());
                            outer[2].fmadd(e_out_val, in3.reduce());
                            outer[3].fmadd(e_out_val, in4.reduce());
                            outer
                        },
                    )
                    .reduce(
                        || [AkitaAccumulator::default(); 4],
                        |mut a, b| {
                            for k in 0..4 {
                                a[k].merge(b[k]);
                            }
                            a
                        },
                    )
                    .map(Accumulator::reduce);
                self.eq.gruen_poly_from_evals(&totals, previous_claim, || {
                    let mut sum = AkitaAccumulator::default();
                    for (x_out, &e_out_val) in e_out[..active_x_out].iter().enumerate() {
                        let base_oct = x_out << in_bits;
                        let limit_in = (active_octets - base_oct).min(in_len);
                        let base = base_oct << 3;
                        let mut inner = AkitaAccumulator::default();
                        for (x_in, &e_in_val) in e_in[..limit_in].iter().enumerate() {
                            let o = base + 8 * x_in;
                            let c0 = ((((evals[o] + 2) as usize) << 2)
                                | ((evals[o + 1] + 2) as usize))
                                << 4
                                | ((((evals[o + 2] + 2) as usize) << 2)
                                    | ((evals[o + 3] + 2) as usize));
                            inner.fmadd(e_in_val, signed2_residual(lut[c0]));
                        }
                        sum.fmadd(e_out_val, inner.reduce());
                    }
                    sum.reduce()
                })
            }
            Signed2RangeState::Dense(rows) => {
                let active_pairs = rows.len().div_ceil(2);
                let active_x_out = active_pairs.div_ceil(in_len).min(e_out.len());
                let full_pairs_total = rows.len() / 2;
                let compute_chunk = |x_out: usize| -> [AkitaField; 4] {
                    let base_pair = x_out << in_bits;
                    let limit_in = (active_pairs - base_pair).min(in_len);
                    let full_in = full_pairs_total.saturating_sub(base_pair).min(limit_in);
                    let base = base_pair << 1;
                    let mut in1 = AkitaAccumulator::default();
                    let mut in2 = AkitaAccumulator::default();
                    let mut in3 = AkitaAccumulator::default();
                    let mut in4 = AkitaAccumulator::default();
                    for (x_in, &e_in_val) in e_in[..full_in].iter().enumerate() {
                        let v0 = rows[base + 2 * x_in];
                        let v1 = rows[base + 2 * x_in + 1];
                        let delta = v1 - v0;
                        let v2 = v1 + delta;
                        let v3 = v2 + delta;
                        in1.fmadd(e_in_val, signed2_residual(v1));
                        in2.fmadd(e_in_val, signed2_residual(v2));
                        in3.fmadd(e_in_val, signed2_residual(v3));
                        in4.fmadd(e_in_val, delta.square().square());
                    }
                    if full_in < limit_in {
                        let x_in = full_in;
                        let v0 = rows[base + 2 * x_in];
                        let v1 = AkitaField::default();
                        let delta = v1 - v0;
                        let v2 = delta;
                        let v3 = v2 + delta;
                        let e_in_val = e_in[x_in];
                        in2.fmadd(e_in_val, signed2_residual(v2));
                        in3.fmadd(e_in_val, signed2_residual(v3));
                        in4.fmadd(e_in_val, delta.square().square());
                    }
                    [in1.reduce(), in2.reduce(), in3.reduce(), in4.reduce()]
                };
                let totals = if active_pairs >= 4096 {
                    e_out[..active_x_out]
                        .par_iter()
                        .enumerate()
                        .fold(
                            || [AkitaAccumulator::default(); 4],
                            |mut outer, (x_out, &e_out_val)| {
                                let inner = compute_chunk(x_out);
                                for k in 0..4 {
                                    outer[k].fmadd(e_out_val, inner[k]);
                                }
                                outer
                            },
                        )
                        .reduce(
                            || [AkitaAccumulator::default(); 4],
                            |mut a, b| {
                                for k in 0..4 {
                                    a[k].merge(b[k]);
                                }
                                a
                            },
                        )
                        .map(Accumulator::reduce)
                } else {
                    let mut outer = [AkitaAccumulator::default(); 4];
                    for (x_out, &e_out_val) in e_out[..active_x_out].iter().enumerate() {
                        let inner = compute_chunk(x_out);
                        for k in 0..4 {
                            outer[k].fmadd(e_out_val, inner[k]);
                        }
                    }
                    outer.map(Accumulator::reduce)
                };
                self.eq.gruen_poly_from_evals(&totals, previous_claim, || {
                    let mut sum = AkitaAccumulator::default();
                    for (x_out, &e_out_val) in e_out[..active_x_out].iter().enumerate() {
                        let base_pair = x_out << in_bits;
                        let limit_in = (active_pairs - base_pair).min(in_len);
                        let base = base_pair << 1;
                        let mut inner = AkitaAccumulator::default();
                        for (x_in, &e_in_val) in e_in[..limit_in].iter().enumerate() {
                            inner.fmadd(e_in_val, signed2_residual(rows[base + 2 * x_in]));
                        }
                        sum.fmadd(e_out_val, inner.reduce());
                    }
                    sum.reduce()
                })
            }
        };
        res.map_err(round_check_failed(round, previous_claim))
    }

    fn finish_rounds(&mut self, bind: AkitaField) -> Result<(), SumcheckError<AkitaField>> {
        self.bind(bind);
        let Signed2RangeState::Dense(rows) = &self.state else {
            unreachable!("SuperSigned2RangeProver ends in dense state");
        };
        debug_assert!(rows.len() <= 1);
        self.final_claim = Some(rows.first().copied().unwrap_or_default());
        Ok(())
    }
}

impl<T: ProvingTranscript> DynRelationWitness<AkitaField, T> for SuperSigned2RangeProver {
    fn degree(&self) -> usize {
        5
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
        transcript.send_scalar(&self.final_claim.expect("SuperSigned2RangeProver finished"));
    }
}

#[derive(Allocative)]
enum BoolSubcubeState {
    Round0,
    Round1 {
        r0: AkitaField,
    },
    Round2 {
        r0: AkitaField,
        r1: AkitaField,
    },
    Round3 {
        r0: AkitaField,
        r1: AkitaField,
        r2: AkitaField,
    },
    Dense(Vec<AkitaField>),
}

/// Prover for `0 = Σ_{y ∈ {0,1}^v} eq(r_bool, y) · P(prefix || y) · (P(prefix || y) - 1)`.
///
/// Exploits the high sparsity of `OneHot(K=16)` (~94% zeros) via word-level zero skips and
/// multiplication-free `eq_k` folding across Rounds 0..3, delaying dense allocation until
/// `used_cells / 16` and truncating all trailing zero padding beyond `used_cells`.
#[derive(Allocative)]
struct SuperBooleanityProver {
    group_index: usize,
    #[allocative(skip)]
    subcube: AlignedSubcube,
    used_cells: usize,
    #[allocative(skip)]
    eq: GruenSplitEqPolynomial<AkitaField>,
    #[allocative(skip)]
    coeffs: Arc<Vec<i8>>,
    state: BoolSubcubeState,
    final_claim: Option<AkitaField>,
    produced_point: Option<Vec<AkitaField>>,
}

impl SuperBooleanityProver {
    fn new(
        group_index: usize,
        subcube: AlignedSubcube,
        used_cells: usize,
        coeffs: Arc<Vec<i8>>,
        transcript: &mut impl Transcript,
    ) -> Self {
        let r_bool: Vec<AkitaField> = transcript.challenge_vector(subcube.vars);
        let eq = GruenSplitEqPolynomial::new(&r_bool, BindingOrder::LowToHigh);
        let used_cells = used_cells.min(1usize << subcube.vars);
        let state = if subcube.vars >= 2 {
            BoolSubcubeState::Round0
        } else {
            let slice = &coeffs[subcube.offset..subcube.offset + used_cells];
            BoolSubcubeState::Dense(
                slice
                    .iter()
                    .map(|&v| AkitaField::from_i64(i64::from(v)))
                    .collect(),
            )
        };
        Self {
            group_index,
            subcube,
            used_cells,
            eq,
            coeffs,
            state,
            final_claim: None,
            produced_point: None,
        }
    }

    fn subcube_slice(&self) -> &[i8] {
        let end = (self.subcube.offset + (1usize << self.subcube.vars)).min(self.coeffs.len());
        &self.coeffs[self.subcube.offset..end]
    }

    fn bind(&mut self, challenge: AkitaField) {
        self.eq.bind(challenge);
        let state = std::mem::replace(&mut self.state, BoolSubcubeState::Dense(Vec::new()));
        self.state = match state {
            BoolSubcubeState::Round0 => BoolSubcubeState::Round1 { r0: challenge },
            BoolSubcubeState::Round1 { r0 } => {
                if self.subcube.vars >= 3 {
                    BoolSubcubeState::Round2 { r0, r1: challenge }
                } else {
                    let eq2 = tensor_evals_l2h(&[r0, challenge]);
                    let slice = self.subcube_slice();
                    let quarter = self.used_cells.div_ceil(4);
                    let dense: Vec<AkitaField> = (0..quarter)
                        .map(|i| eval_i8_with_eq(&slice[4 * i..4 * i + 4], &eq2))
                        .collect();
                    BoolSubcubeState::Dense(dense)
                }
            }
            BoolSubcubeState::Round2 { r0, r1 } => {
                if self.subcube.vars >= 4 {
                    BoolSubcubeState::Round3 {
                        r0,
                        r1,
                        r2: challenge,
                    }
                } else {
                    let eq3 = tensor_evals_l2h(&[r0, r1, challenge]);
                    let slice = self.subcube_slice();
                    let eighth = self.used_cells.div_ceil(8);
                    let dense: Vec<AkitaField> = (0..eighth)
                        .map(|i| eval_i8_with_eq(&slice[8 * i..8 * i + 8], &eq3))
                        .collect();
                    BoolSubcubeState::Dense(dense)
                }
            }
            BoolSubcubeState::Round3 { r0, r1, r2 } => {
                let eq4 = tensor_evals_l2h(&[r0, r1, r2, challenge]);
                let slice = self.subcube_slice();
                let blocks = self.used_cells.div_ceil(16);
                let eval_block = |i: usize| -> AkitaField {
                    let o = 16 * i;
                    let lo = u64::from_ne_bytes([
                        slice[o] as u8,
                        slice[o + 1] as u8,
                        slice[o + 2] as u8,
                        slice[o + 3] as u8,
                        slice[o + 4] as u8,
                        slice[o + 5] as u8,
                        slice[o + 6] as u8,
                        slice[o + 7] as u8,
                    ]);
                    let hi = u64::from_ne_bytes([
                        slice[o + 8] as u8,
                        slice[o + 9] as u8,
                        slice[o + 10] as u8,
                        slice[o + 11] as u8,
                        slice[o + 12] as u8,
                        slice[o + 13] as u8,
                        slice[o + 14] as u8,
                        slice[o + 15] as u8,
                    ]);
                    if (lo | hi) == 0 {
                        return AkitaField::default();
                    }
                    let mut acc = AkitaField::default();
                    if lo != 0 {
                        acc += eval_bool8_with_eq(lo, &slice[o..o + 8], &eq4[..8]);
                    }
                    if hi != 0 {
                        acc += eval_bool8_with_eq(hi, &slice[o + 8..o + 16], &eq4[8..16]);
                    }
                    acc
                };
                let dense: Vec<AkitaField> = if blocks >= 4096 {
                    (0..blocks).into_par_iter().map(eval_block).collect()
                } else {
                    (0..blocks).map(eval_block).collect()
                };
                BoolSubcubeState::Dense(dense)
            }
            BoolSubcubeState::Dense(mut rows) => {
                bind_low_to_high(&mut rows, challenge);
                BoolSubcubeState::Dense(rows)
            }
        };
    }

    fn opening_claim(&self) -> PackedOpeningClaim {
        PackedOpeningClaim {
            kind: PackedClaimKind::SubcubePoint {
                subcube: self.subcube,
                point: self
                    .produced_point
                    .as_ref()
                    .expect("SuperBooleanityProver finished")
                    .clone(),
            },
            claim: self.final_claim.expect("SuperBooleanityProver finished"),
        }
    }
}

fn fold_out_in_pair<F>(
    e_out: &[AkitaField],
    e_in: &[AkitaField],
    inner_fn: F,
) -> (AkitaField, AkitaField)
where
    F: Fn(usize, &[AkitaField]) -> (AkitaField, AkitaField) + Sync,
{
    if e_out.len() * e_in.len() >= 4096 {
        let (acc0, acc2) = e_out
            .par_iter()
            .enumerate()
            .fold(
                || (AkitaAccumulator::default(), AkitaAccumulator::default()),
                |(mut a0, mut a2), (x_out, &e_out_val)| {
                    let (i0, i2) = inner_fn(x_out, e_in);
                    a0.fmadd(e_out_val, i0);
                    a2.fmadd(e_out_val, i2);
                    (a0, a2)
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
        (acc0.reduce(), acc2.reduce())
    } else {
        let mut a0 = AkitaAccumulator::default();
        let mut a2 = AkitaAccumulator::default();
        for (x_out, &e_out_val) in e_out.iter().enumerate() {
            let (i0, i2) = inner_fn(x_out, e_in);
            a0.fmadd(e_out_val, i0);
            a2.fmadd(e_out_val, i2);
        }
        (a0.reduce(), a2.reduce())
    }
}

impl ProveRounds<AkitaField> for SuperBooleanityProver {
    fn num_rounds(&self) -> usize {
        self.subcube.vars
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
        let e_out = self.eq.e_out_current();
        let e_in = self.eq.e_in_current();
        let in_len = e_in.len();
        let in_bits = in_len.trailing_zeros() as usize;

        let res = match &self.state {
            BoolSubcubeState::Round0 => {
                let slice = self.subcube_slice();
                let active_pairs = self.used_cells.div_ceil(2);
                let active_x_out = active_pairs.div_ceil(in_len).min(e_out.len());
                let (_, q2) = fold_out_in_pair(&e_out[..active_x_out], e_in, |x_out, e_in| {
                    let base_pair = x_out << in_bits;
                    let limit_in = (active_pairs - base_pair).min(in_len);
                    let base = base_pair << 1;
                    let seg = &slice[base..base + (limit_in << 1)];
                    let mut c2 = AkitaField::default();
                    let mut x_in = 0usize;
                    while x_in + 4 <= limit_in {
                        let o = 2 * x_in;
                        let w = u64::from_ne_bytes([
                            seg[o] as u8,
                            seg[o + 1] as u8,
                            seg[o + 2] as u8,
                            seg[o + 3] as u8,
                            seg[o + 4] as u8,
                            seg[o + 5] as u8,
                            seg[o + 6] as u8,
                            seg[o + 7] as u8,
                        ]);
                        if w != 0 {
                            if (w & 0xfe_fe_fe_fe_fe_fe_fe_fe) == 0 {
                                // Only pairs where exactly one byte is 1 have (s1 - s0)^2 == 1.
                                let even = w & 0x0001_0001_0001_0001;
                                let odd = (w >> 8) & 0x0001_0001_0001_0001;
                                let mut diff = even ^ odd;
                                while diff != 0 {
                                    let k = (diff.trailing_zeros() >> 4) as usize;
                                    c2 += e_in[x_in + k];
                                    diff &= diff - 1;
                                }
                            } else {
                                for k in 0..4 {
                                    let d = seg[o + 2 * k + 1] - seg[o + 2 * k];
                                    if d == 1 || d == -1 {
                                        c2 += e_in[x_in + k];
                                    } else if d != 0 {
                                        let d2 = i64::from(d) * i64::from(d);
                                        c2 += AkitaField::from_i64(d2) * e_in[x_in + k];
                                    }
                                }
                            }
                        }
                        x_in += 4;
                    }
                    while x_in < limit_in {
                        let d = seg[2 * x_in + 1] - seg[2 * x_in];
                        if d == 1 || d == -1 {
                            c2 += e_in[x_in];
                        } else if d != 0 {
                            let d2 = i64::from(d) * i64::from(d);
                            c2 += AkitaField::from_i64(d2) * e_in[x_in];
                        }
                        x_in += 1;
                    }
                    (AkitaField::default(), c2)
                });
                self.eq.gruen_poly_deg_3(
                    AkitaField::default(),
                    q2,
                    previous_claim,
                    AkitaField::default,
                )
            }
            BoolSubcubeState::Round1 { r0 } => {
                let r0 = *r0;
                let vals = [
                    AkitaField::default(),
                    AkitaField::one() - r0,
                    r0,
                    AkitaField::one(),
                ];
                let mut q0_lut = [AkitaField::default(); 4];
                for c in 0..4 {
                    q0_lut[c] = vals[c] * (vals[c] - AkitaField::one());
                }
                let mut q2_lut = [AkitaField::default(); 16];
                for c0 in 0..4 {
                    for c1 in 0..4 {
                        q2_lut[c0 * 4 + c1] = (vals[c1] - vals[c0]).square();
                    }
                }
                let slice = self.subcube_slice();
                let active_quads = self.used_cells.div_ceil(4);
                let active_x_out = active_quads.div_ceil(in_len).min(e_out.len());
                let (q0, q2) = fold_out_in_pair(&e_out[..active_x_out], e_in, |x_out, e_in| {
                    let base_quad = x_out << in_bits;
                    let limit_in = (active_quads - base_quad).min(in_len);
                    let base = base_quad << 2;
                    let seg = &slice[base..base + (limit_in << 2)];
                    let mut in0 = AkitaAccumulator::default();
                    let mut in2 = AkitaAccumulator::default();
                    for (x_in, &e_in_val) in e_in[..limit_in].iter().enumerate() {
                        let o = 4 * x_in;
                        let w = u32::from_ne_bytes([
                            seg[o] as u8,
                            seg[o + 1] as u8,
                            seg[o + 2] as u8,
                            seg[o + 3] as u8,
                        ]);
                        if w == 0 {
                            continue;
                        }
                        if (w & 0xfe_fe_fe_fe) == 0 {
                            let c0 =
                                usize::from(seg[o] as u8) | (usize::from(seg[o + 1] as u8) << 1);
                            let c1 = usize::from(seg[o + 2] as u8)
                                | (usize::from(seg[o + 3] as u8) << 1);
                            if c0 == 1 || c0 == 2 {
                                in0.fmadd(e_in_val, q0_lut[c0]);
                            }
                            if c0 != c1 {
                                in2.fmadd(e_in_val, q2_lut[c0 * 4 + c1]);
                            }
                        } else {
                            let v0 = eval_i8_with_eq(&seg[o..o + 2], &[AkitaField::one() - r0, r0]);
                            let v1 =
                                eval_i8_with_eq(&seg[o + 2..o + 4], &[AkitaField::one() - r0, r0]);
                            in0.fmadd(e_in_val, v0 * (v0 - AkitaField::one()));
                            in2.fmadd(e_in_val, (v1 - v0).square());
                        }
                    }
                    (in0.reduce(), in2.reduce())
                });
                self.eq.gruen_poly_deg_3(q0, q2, previous_claim, || {
                    let mut sum = AkitaAccumulator::default();
                    for (x_out, &e_out_val) in e_out[..active_x_out].iter().enumerate() {
                        let base_quad = x_out << in_bits;
                        let limit_in = (active_quads - base_quad).min(in_len);
                        let base = base_quad << 2;
                        let mut inner = AkitaAccumulator::default();
                        for (x_in, &e_in_val) in e_in[..limit_in].iter().enumerate() {
                            let o = base + 4 * x_in;
                            let v1 = eval_i8_with_eq(
                                &slice[o + 2..o + 4],
                                &[AkitaField::one() - r0, r0],
                            );
                            inner.fmadd(e_in_val, v1 * (v1 - AkitaField::one()));
                        }
                        sum.fmadd(e_out_val, inner.reduce());
                    }
                    sum.reduce()
                })
            }
            BoolSubcubeState::Round2 { r0, r1 } => {
                let eq2 = tensor_evals_l2h(&[*r0, *r1]);
                let mut lut = [AkitaField::default(); 16];
                for mask in 1..16usize {
                    let mut v = AkitaField::default();
                    for b in 0..4 {
                        if ((mask >> b) & 1) != 0 {
                            v += eq2[b];
                        }
                    }
                    lut[mask] = v;
                }
                let slice = self.subcube_slice();
                let active_octets = self.used_cells.div_ceil(8);
                let active_x_out = active_octets.div_ceil(in_len).min(e_out.len());
                let eval4 = |s: &[i8]| -> AkitaField {
                    let w = u32::from_ne_bytes([s[0] as u8, s[1] as u8, s[2] as u8, s[3] as u8]);
                    if w == 0 {
                        AkitaField::default()
                    } else if (w & 0xfe_fe_fe_fe) == 0 {
                        let mask = usize::from(s[0] as u8)
                            | (usize::from(s[1] as u8) << 1)
                            | (usize::from(s[2] as u8) << 2)
                            | (usize::from(s[3] as u8) << 3);
                        lut[mask]
                    } else {
                        eval_i8_with_eq(s, &eq2)
                    }
                };
                let (q0, q2) = fold_out_in_pair(&e_out[..active_x_out], e_in, |x_out, e_in| {
                    let base_oct = x_out << in_bits;
                    let limit_in = (active_octets - base_oct).min(in_len);
                    let base = base_oct << 3;
                    let seg = &slice[base..base + (limit_in << 3)];
                    let mut in0 = AkitaAccumulator::default();
                    let mut in2 = AkitaAccumulator::default();
                    for (x_in, &e_in_val) in e_in[..limit_in].iter().enumerate() {
                        let o = 8 * x_in;
                        let w = u64::from_ne_bytes([
                            seg[o] as u8,
                            seg[o + 1] as u8,
                            seg[o + 2] as u8,
                            seg[o + 3] as u8,
                            seg[o + 4] as u8,
                            seg[o + 5] as u8,
                            seg[o + 6] as u8,
                            seg[o + 7] as u8,
                        ]);
                        if w == 0 {
                            continue;
                        }
                        let v0 = eval4(&seg[o..o + 4]);
                        let v1 = eval4(&seg[o + 4..o + 8]);
                        in0.fmadd(e_in_val, v0 * (v0 - AkitaField::one()));
                        in2.fmadd(e_in_val, (v1 - v0).square());
                    }
                    (in0.reduce(), in2.reduce())
                });
                self.eq.gruen_poly_deg_3(q0, q2, previous_claim, || {
                    let mut sum = AkitaAccumulator::default();
                    for (x_out, &e_out_val) in e_out[..active_x_out].iter().enumerate() {
                        let base_oct = x_out << in_bits;
                        let limit_in = (active_octets - base_oct).min(in_len);
                        let base = base_oct << 3;
                        let mut inner = AkitaAccumulator::default();
                        for (x_in, &e_in_val) in e_in[..limit_in].iter().enumerate() {
                            let o = base + 8 * x_in;
                            let v1 = eval4(&slice[o + 4..o + 8]);
                            inner.fmadd(e_in_val, v1 * (v1 - AkitaField::one()));
                        }
                        sum.fmadd(e_out_val, inner.reduce());
                    }
                    sum.reduce()
                })
            }
            BoolSubcubeState::Round3 { r0, r1, r2 } => {
                let eq3 = tensor_evals_l2h(&[*r0, *r1, *r2]);
                let slice = self.subcube_slice();
                let active_blocks = self.used_cells.div_ceil(16);
                let active_x_out = active_blocks.div_ceil(in_len).min(e_out.len());
                let (q0, q2) = fold_out_in_pair(&e_out[..active_x_out], e_in, |x_out, e_in| {
                    let base_blk = x_out << in_bits;
                    let limit_in = (active_blocks - base_blk).min(in_len);
                    let base = base_blk << 4;
                    let seg = &slice[base..base + (limit_in << 4)];
                    let mut in0 = AkitaAccumulator::default();
                    let mut in2 = AkitaAccumulator::default();
                    for (x_in, &e_in_val) in e_in[..limit_in].iter().enumerate() {
                        let o = 16 * x_in;
                        let lo = u64::from_ne_bytes([
                            seg[o] as u8,
                            seg[o + 1] as u8,
                            seg[o + 2] as u8,
                            seg[o + 3] as u8,
                            seg[o + 4] as u8,
                            seg[o + 5] as u8,
                            seg[o + 6] as u8,
                            seg[o + 7] as u8,
                        ]);
                        let hi = u64::from_ne_bytes([
                            seg[o + 8] as u8,
                            seg[o + 9] as u8,
                            seg[o + 10] as u8,
                            seg[o + 11] as u8,
                            seg[o + 12] as u8,
                            seg[o + 13] as u8,
                            seg[o + 14] as u8,
                            seg[o + 15] as u8,
                        ]);
                        if (lo | hi) == 0 {
                            continue;
                        }
                        let v0 = if lo == 0 {
                            AkitaField::default()
                        } else {
                            eval_bool8_with_eq(lo, &seg[o..o + 8], &eq3)
                        };
                        let v1 = if hi == 0 {
                            AkitaField::default()
                        } else {
                            eval_bool8_with_eq(hi, &seg[o + 8..o + 16], &eq3)
                        };
                        in0.fmadd(e_in_val, v0 * (v0 - AkitaField::one()));
                        in2.fmadd(e_in_val, (v1 - v0).square());
                    }
                    (in0.reduce(), in2.reduce())
                });
                self.eq.gruen_poly_deg_3(q0, q2, previous_claim, || {
                    let mut sum = AkitaAccumulator::default();
                    for (x_out, &e_out_val) in e_out[..active_x_out].iter().enumerate() {
                        let base_blk = x_out << in_bits;
                        let limit_in = (active_blocks - base_blk).min(in_len);
                        let base = base_blk << 4;
                        let mut inner = AkitaAccumulator::default();
                        for (x_in, &e_in_val) in e_in[..limit_in].iter().enumerate() {
                            let o = base + 16 * x_in;
                            let v1 = eval_i8_with_eq(&slice[o + 8..o + 16], &eq3);
                            inner.fmadd(e_in_val, v1 * (v1 - AkitaField::one()));
                        }
                        sum.fmadd(e_out_val, inner.reduce());
                    }
                    sum.reduce()
                })
            }
            BoolSubcubeState::Dense(rows) => {
                let active_pairs = rows.len().div_ceil(2);
                let active_x_out = active_pairs.div_ceil(in_len).min(e_out.len());
                let full_pairs_total = rows.len() / 2;
                let (q0, q2) = fold_out_in_pair(&e_out[..active_x_out], e_in, |x_out, e_in| {
                    let base_pair = x_out << in_bits;
                    let limit_in = (active_pairs - base_pair).min(in_len);
                    let full_in = full_pairs_total.saturating_sub(base_pair).min(limit_in);
                    let base = base_pair << 1;
                    let mut in0 = AkitaAccumulator::default();
                    let mut in2 = AkitaAccumulator::default();
                    for (x_in, &e_in_val) in e_in[..full_in].iter().enumerate() {
                        let v0 = rows[base + 2 * x_in];
                        let diff = rows[base + 2 * x_in + 1] - v0;
                        in0.fmadd(e_in_val, v0 * (v0 - AkitaField::one()));
                        in2.fmadd(e_in_val, diff.square());
                    }
                    if full_in < limit_in {
                        let x_in = full_in;
                        let v0 = rows[base + 2 * x_in];
                        let e_in_val = e_in[x_in];
                        in0.fmadd(e_in_val, v0 * (v0 - AkitaField::one()));
                        in2.fmadd(e_in_val, v0.square());
                    }
                    (in0.reduce(), in2.reduce())
                });
                self.eq.gruen_poly_deg_3(q0, q2, previous_claim, || {
                    let mut sum = AkitaAccumulator::default();
                    for (x_out, &e_out_val) in e_out[..active_x_out].iter().enumerate() {
                        let base_pair = x_out << in_bits;
                        let limit_in = (active_pairs - base_pair).min(in_len);
                        let full_in = full_pairs_total.saturating_sub(base_pair).min(limit_in);
                        let base = base_pair << 1;
                        let mut inner = AkitaAccumulator::default();
                        for (x_in, &e_in_val) in e_in[..full_in].iter().enumerate() {
                            let v1 = rows[base + 2 * x_in + 1];
                            inner.fmadd(e_in_val, v1 * (v1 - AkitaField::one()));
                        }
                        sum.fmadd(e_out_val, inner.reduce());
                    }
                    sum.reduce()
                })
            }
        };
        res.map_err(round_check_failed(round, previous_claim))
    }

    fn finish_rounds(&mut self, bind: AkitaField) -> Result<(), SumcheckError<AkitaField>> {
        self.bind(bind);
        let BoolSubcubeState::Dense(rows) = &self.state else {
            unreachable!("SuperBooleanityProver ends in dense state");
        };
        debug_assert!(rows.len() <= 1);
        self.final_claim = Some(rows.first().copied().unwrap_or_default());
        Ok(())
    }
}

impl<T: ProvingTranscript> DynRelationWitness<AkitaField, T> for SuperBooleanityProver {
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
        transcript.send_scalar(&self.final_claim.expect("SuperBooleanityProver finished"));
    }
}

// ---------------------------------------------------------------------------
// Low-to-High Zero-Mul Factored Opening Reduction Sumcheck Prover
// ---------------------------------------------------------------------------

/// Once the remaining opening-reduction arity drops to `<= COLLAPSE_VARS` (`16K` cells = `256 KB`),
/// scatter active spans and factored claims into full dense `(w, p)` vectors for the tail rounds.
const COLLAPSE_VARS: usize = 14;
/// Number of initial Low-to-High rounds computed directly on raw `i8` without field multiplications.
const I8_ROUNDS: usize = 4;
/// L1-hot chunk arity (`1024` elements = `16 KB`) used to parallelize `ActiveSpans` weight scatter.
const SPAN_CHUNK_VARS: usize = 10;

/// Evaluate the big-endian tensor product `⊗_j (a_j, b_j)` of length `1 << factors.len()`.
fn tensor_evals(factors: &[(AkitaField, AkitaField)]) -> Vec<AkitaField> {
    let mut table = Vec::with_capacity(1usize << factors.len());
    table.push(AkitaField::one());
    for &(a, b) in factors {
        let cur = table.len();
        table.resize(cur * 2, AkitaField::default());
        for i in (0..cur).rev() {
            let v = table[i];
            table[2 * i] = v * a;
            table[2 * i + 1] = v * b;
        }
    }
    table
}

/// Evaluate a big-endian factored tensor at a single index `idx`.
#[inline(always)]
fn eval_factors_at(factors: &[(AkitaField, AkitaField)], idx: usize) -> AkitaField {
    let m = factors.len();
    let mut acc = AkitaField::one();
    for (j, &(a, b)) in factors.iter().enumerate() {
        let bit = (idx >> (m - 1 - j)) & 1;
        acc *= if bit == 0 { a } else { b };
    }
    acc
}

/// One opening claim represented as a scaled tensor product over `[offset .. offset + 2^vars)`.
#[derive(Clone)]
struct FactoredClaim {
    scale: AkitaField,
    /// Current unscaled inner product `Σ_{x ∈ {0,1}^vars} P^(b)(offset + x) · W_factors(x)`,
    /// allowing `dot1` to be derived algebraically from `dot0` without scanning odd halves.
    eval: AkitaField,
    last_dot0: AkitaField,
    last_dot1: AkitaField,
    offset: usize,
    vars: usize,
    /// Big-endian factors `(w(0), w(1))` of length `vars` (`factors[vars - 1]` is LSB).
    factors: Vec<(AkitaField, AkitaField)>,
}

impl FactoredClaim {
    fn from_opening(claim: &PackedOpeningClaim, weight: AkitaField) -> Self {
        let eq_factors = |pt: &[AkitaField]| -> Vec<(AkitaField, AkitaField)> {
            pt.iter().map(|&r| (AkitaField::one() - r, r)).collect()
        };
        let (offset, vars, factors) = match &claim.kind {
            PackedClaimKind::SuperPoint { point } => (0, point.len(), eq_factors(point)),
            PackedClaimKind::SubcubePoint { subcube, point } => {
                (subcube.offset, subcube.vars, eq_factors(point))
            }
            PackedClaimKind::Segment {
                segment,
                orig_point,
            } => {
                let mut factors = Vec::with_capacity(segment.block_vars);
                if let SegmentEncoding::Base4Block { log_digits, .. } = segment.encoding {
                    for j in 0..log_digits {
                        let exp = 1u32 << (log_digits - 1 - j);
                        let pow4 = 1u64 << (2 * exp);
                        factors.push((AkitaField::one(), AkitaField::from_u64(pow4)));
                    }
                }
                factors.extend(eq_factors(orig_point));
                (segment.cell_offset, segment.block_vars, factors)
            }
        };
        Self {
            scale: weight,
            eval: claim.claim,
            last_dot0: AkitaField::default(),
            last_dot1: AkitaField::default(),
            offset,
            vars,
            factors,
        }
    }

    /// Evaluate `dot0` against aligned slices using a 2-level L2-resident split tensor (`e_hi`, `e_lo`).
    fn split_dot_one<F>(factors: &[(AkitaField, AkitaField)], eval_one: F) -> AkitaField
    where
        F: Fn(usize, &[AkitaField]) -> AkitaField + Sync,
    {
        let m = factors.len();
        if m == 0 {
            return eval_one(0, &[AkitaField::one()]);
        }
        let hi_vars = m / 2;
        let e_hi = tensor_evals(&factors[..hi_vars]);
        let e_lo = tensor_evals(&factors[hi_vars..]);
        if e_hi.len() >= 16 && (1usize << m) >= 16384 {
            e_hi.par_iter()
                .enumerate()
                .fold(AkitaAccumulator::default, |mut acc, (hi, &eh)| {
                    acc.fmadd(eh, eval_one(hi, &e_lo));
                    acc
                })
                .reduce(AkitaAccumulator::default, |mut a, b| {
                    a.merge(b);
                    a
                })
                .reduce()
        } else {
            let mut acc = AkitaAccumulator::default();
            for (hi, &eh) in e_hi.iter().enumerate() {
                acc.fmadd(eh, eval_one(hi, &e_lo));
            }
            acc.reduce()
        }
    }

    /// Evaluate `(dot0, dot1)` against two aligned slices (fallback when LSB weight `b == 0`).
    fn split_dot<F>(factors: &[(AkitaField, AkitaField)], eval_pair: F) -> (AkitaField, AkitaField)
    where
        F: Fn(usize, &[AkitaField]) -> (AkitaField, AkitaField) + Sync,
    {
        let m = factors.len();
        if m == 0 {
            return eval_pair(0, &[AkitaField::one()]);
        }
        let hi_vars = m / 2;
        let e_hi = tensor_evals(&factors[..hi_vars]);
        let e_lo = tensor_evals(&factors[hi_vars..]);
        if e_hi.len() >= 16 && (1usize << m) >= 16384 {
            let (a0, a1) = e_hi
                .par_iter()
                .enumerate()
                .fold(
                    || (AkitaAccumulator::default(), AkitaAccumulator::default()),
                    |(mut acc0, mut acc1), (hi, &eh)| {
                        let (i0, i1) = eval_pair(hi, &e_lo);
                        acc0.fmadd(eh, i0);
                        acc1.fmadd(eh, i1);
                        (acc0, acc1)
                    },
                )
                .reduce(
                    || (AkitaAccumulator::default(), AkitaAccumulator::default()),
                    |(mut a0, mut a1), (b0, b1)| {
                        a0.merge(b0);
                        a1.merge(b1);
                        (a0, a1)
                    },
                );
            (a0.reduce(), a1.reduce())
        } else {
            let mut acc0 = AkitaAccumulator::default();
            let mut acc1 = AkitaAccumulator::default();
            for (hi, &eh) in e_hi.iter().enumerate() {
                let (i0, i1) = eval_pair(hi, &e_lo);
                acc0.fmadd(eh, i0);
                acc1.fmadd(eh, i1);
            }
            (acc0.reduce(), acc1.reduce())
        }
    }

    /// Update this claim after binding the current LSB variable to `r`.
    fn bind_l2h(&mut self, r: AkitaField) {
        if let Some((a, b)) = self.factors.pop() {
            self.eval = self.last_dot0 + r * (self.last_dot1 - self.last_dot0);
            self.scale *= a + r * (b - a);
            self.vars -= 1;
            self.offset >>= 1;
        } else {
            if (self.offset & 1) == 0 {
                self.scale *= AkitaField::one() - r;
            } else {
                self.scale *= r;
            }
            self.offset >>= 1;
        }
    }
}

/// Active non-zero range in original `coeffs` coordinates, aligned to `G = 1 << align_bits`.
#[derive(Clone, Copy)]
struct ActiveSpanSpec {
    orig_start: usize,
    orig_end: usize,
    is_bool: bool,
}

fn build_active_spans(group: &CommitmentGroup, align: usize) -> Vec<ActiveSpanSpec> {
    let total = 1usize << group.packed_vars();
    let mut raw: Vec<ActiveSpanSpec> = group
        .segments
        .iter()
        .map(|seg| {
            let start = seg.cell_offset & !(align - 1);
            let end = (seg.cell_offset + (1usize << seg.block_vars))
                .next_multiple_of(align)
                .min(total);
            ActiveSpanSpec {
                orig_start: start,
                orig_end: end,
                is_bool: matches!(seg.encoding, SegmentEncoding::Boolean),
            }
        })
        .collect();
    raw.sort_by_key(|s| (s.orig_start, s.orig_end));
    let mut merged: Vec<ActiveSpanSpec> = Vec::with_capacity(raw.len());
    for s in raw {
        if let Some(last) = merged.last_mut() {
            if s.orig_start <= last.orig_end {
                last.orig_end = last.orig_end.max(s.orig_end);
                last.is_bool = last.is_bool && s.is_bool;
                continue;
            }
        }
        merged.push(s);
    }
    merged
}

/// Check whether `[lo, hi)` intersects `spans`, returning `None` if disjoint (all zeros),
/// `Some(true)` if fully contained in a Boolean span, or `Some(false)` otherwise.
#[inline(always)]
fn classify_span_overlap(lo: usize, hi: usize, spans: &[ActiveSpanSpec]) -> Option<bool> {
    let mut any = false;
    let mut all_bool = true;
    for s in spans {
        if s.orig_end <= lo {
            continue;
        }
        if s.orig_start >= hi {
            break;
        }
        any = true;
        if !s.is_bool {
            all_bool = false;
        }
    }
    if any {
        Some(all_bool)
    } else {
        None
    }
}

/// Zero-multiplication Low-to-High `i8` even-half (`dot0`) dot product for Boolean spans (`{0, 1}`).
/// Uses `m &= m - 1` bitscan so only `1`-bytes in the even half `0..q` are visited.
fn dot0_i8_l2h_bool(slice: &[i8], e_lo: &[AkitaField], eq_b: &[AkitaField]) -> AkitaField {
    let q = eq_b.len();
    let mut acc0 = [AkitaField::default(); 8];
    match q {
        1 => {
            let mut a0 = AkitaField::default();
            let mut i = 0usize;
            while i + 4 <= e_lo.len() {
                let o = 2 * i;
                let w = u64::from_ne_bytes([
                    slice[o] as u8,
                    slice[o + 1] as u8,
                    slice[o + 2] as u8,
                    slice[o + 3] as u8,
                    slice[o + 4] as u8,
                    slice[o + 5] as u8,
                    slice[o + 6] as u8,
                    slice[o + 7] as u8,
                ]);
                let mut m = w & 0x0001_0001_0001_0001;
                if (w & 0x00fe_00fe_00fe_00fe) == 0 {
                    while m != 0 {
                        let k = (m.trailing_zeros() >> 4) as usize;
                        a0 += e_lo[i + k];
                        m &= m - 1;
                    }
                } else {
                    for k in 0..4 {
                        let s0 = slice[o + 2 * k];
                        if s0 != 0 {
                            a0 += AkitaField::from_i64(i64::from(s0)) * e_lo[i + k];
                        }
                    }
                }
                i += 4;
            }
            while i < e_lo.len() {
                let s0 = slice[2 * i];
                if s0 == 1 {
                    a0 += e_lo[i];
                } else if s0 != 0 {
                    a0 += AkitaField::from_i64(i64::from(s0)) * e_lo[i];
                }
                i += 1;
            }
            return a0;
        }
        2 => {
            let mut i = 0usize;
            while i + 2 <= e_lo.len() {
                let o = 4 * i;
                let w = u64::from_ne_bytes([
                    slice[o] as u8,
                    slice[o + 1] as u8,
                    slice[o + 2] as u8,
                    slice[o + 3] as u8,
                    slice[o + 4] as u8,
                    slice[o + 5] as u8,
                    slice[o + 6] as u8,
                    slice[o + 7] as u8,
                ]);
                if (w & 0x0000_fefe_0000_fefe) == 0 {
                    let mut m = w & 0x0000_0101_0000_0101;
                    while m != 0 {
                        let b = (m.trailing_zeros() >> 3) as usize;
                        acc0[b & 1] += e_lo[i + (b >> 2)];
                        m &= m - 1;
                    }
                } else {
                    for k in 0..2 {
                        let el = e_lo[i + k];
                        let base = o + 4 * k;
                        for j in 0..2 {
                            let s = slice[base + j];
                            if s != 0 {
                                acc0[j] += AkitaField::from_i64(i64::from(s)) * el;
                            }
                        }
                    }
                }
                i += 2;
            }
            while i < e_lo.len() {
                let el = e_lo[i];
                let base = 4 * i;
                for j in 0..2 {
                    let s = slice[base + j];
                    if s == 1 {
                        acc0[j] += el;
                    } else if s != 0 {
                        acc0[j] += AkitaField::from_i64(i64::from(s)) * el;
                    }
                }
                i += 1;
            }
        }
        4 => {
            for (i, &el) in e_lo.iter().enumerate() {
                let o = 8 * i;
                let lo = u32::from_ne_bytes([
                    slice[o] as u8,
                    slice[o + 1] as u8,
                    slice[o + 2] as u8,
                    slice[o + 3] as u8,
                ]);
                if lo == 0 {
                    continue;
                }
                if (lo & 0xfe_fe_fe_fe) == 0 {
                    let mut m = lo;
                    while m != 0 {
                        let j = (m.trailing_zeros() >> 3) as usize;
                        acc0[j] += el;
                        m &= m - 1;
                    }
                } else {
                    for j in 0..4 {
                        let s = slice[o + j];
                        if s != 0 {
                            acc0[j] += AkitaField::from_i64(i64::from(s)) * el;
                        }
                    }
                }
            }
        }
        8 => {
            for (i, &el) in e_lo.iter().enumerate() {
                let o = 16 * i;
                let lo = u64::from_ne_bytes([
                    slice[o] as u8,
                    slice[o + 1] as u8,
                    slice[o + 2] as u8,
                    slice[o + 3] as u8,
                    slice[o + 4] as u8,
                    slice[o + 5] as u8,
                    slice[o + 6] as u8,
                    slice[o + 7] as u8,
                ]);
                if lo == 0 {
                    continue;
                }
                if (lo & 0xfe_fe_fe_fe_fe_fe_fe_fe) == 0 {
                    let mut m = lo;
                    while m != 0 {
                        let j = (m.trailing_zeros() >> 3) as usize;
                        acc0[j] += el;
                        m &= m - 1;
                    }
                } else {
                    for j in 0..8 {
                        let s = slice[o + j];
                        if s != 0 {
                            acc0[j] += AkitaField::from_i64(i64::from(s)) * el;
                        }
                    }
                }
            }
        }
        _ => unreachable!("q is 1, 2, 4, or 8"),
    }
    let mut dot0 = AkitaField::default();
    for j in 0..q {
        dot0 += eq_b[j] * acc0[j];
    }
    dot0
}

/// Branchless, zero-multiplication Low-to-High `i8` even-half (`dot0`) dot product for signed-2
/// spans (`s ∈ {-2, -1, 0, 1}`). Accumulates directly into 4 buckets indexed by `(s + 2) & 3`.
fn dot0_i8_l2h_signed2(slice: &[i8], e_lo: &[AkitaField], eq_b: &[AkitaField]) -> AkitaField {
    let q = eq_b.len();
    let mut buckets = [[AkitaField::default(); 4]; 8];
    match q {
        1 => {
            let b = &mut buckets[0];
            for (i, &el) in e_lo.iter().enumerate() {
                let s = slice[2 * i];
                debug_assert!((-2..=1).contains(&s));
                b[(s.wrapping_add(2) as u8 & 3) as usize] += el;
            }
            return b[3] - b[1] - b[0] - b[0];
        }
        2 => {
            for (i, &el) in e_lo.iter().enumerate() {
                let o = 4 * i;
                let s0 = slice[o];
                let s1 = slice[o + 1];
                debug_assert!((-2..=1).contains(&s0) && (-2..=1).contains(&s1));
                buckets[0][(s0.wrapping_add(2) as u8 & 3) as usize] += el;
                buckets[1][(s1.wrapping_add(2) as u8 & 3) as usize] += el;
            }
        }
        4 => {
            for (i, &el) in e_lo.iter().enumerate() {
                let o = 8 * i;
                let lo = u32::from_ne_bytes([
                    slice[o] as u8,
                    slice[o + 1] as u8,
                    slice[o + 2] as u8,
                    slice[o + 3] as u8,
                ]);
                if lo == 0 {
                    continue;
                }
                for j in 0..4 {
                    let s = slice[o + j];
                    debug_assert!((-2..=1).contains(&s));
                    buckets[j][(s.wrapping_add(2) as u8 & 3) as usize] += el;
                }
            }
        }
        8 => {
            for (i, &el) in e_lo.iter().enumerate() {
                let o = 16 * i;
                let lo = u64::from_ne_bytes([
                    slice[o] as u8,
                    slice[o + 1] as u8,
                    slice[o + 2] as u8,
                    slice[o + 3] as u8,
                    slice[o + 4] as u8,
                    slice[o + 5] as u8,
                    slice[o + 6] as u8,
                    slice[o + 7] as u8,
                ]);
                if lo == 0 {
                    continue;
                }
                for j in 0..8 {
                    let s = slice[o + j];
                    debug_assert!((-2..=1).contains(&s));
                    buckets[j][(s.wrapping_add(2) as u8 & 3) as usize] += el;
                }
            }
        }
        _ => unreachable!("q is 1, 2, 4, or 8"),
    }
    let mut dot0 = AkitaField::default();
    for j in 0..q {
        let b = &buckets[j];
        let v0 = b[3] - b[1] - b[0] - b[0];
        dot0 += eq_b[j] * v0;
    }
    dot0
}

/// Fallback two-half Low-to-High `i8` dot product used only when LSB weight `b == 0`.
fn dot_pair_i8_l2h_fallback(
    slice: &[i8],
    e_lo: &[AkitaField],
    eq_b: &[AkitaField],
) -> (AkitaField, AkitaField) {
    let q = eq_b.len();
    let stride = 2 * q;
    let mut acc0 = [AkitaField::default(); 8];
    let mut acc1 = [AkitaField::default(); 8];
    for (i, &el) in e_lo.iter().enumerate() {
        let o = i * stride;
        for j in 0..q {
            let s0 = slice[o + j];
            if s0 != 0 {
                acc0[j] += AkitaField::from_i64(i64::from(s0)) * el;
            }
            let s1 = slice[o + q + j];
            if s1 != 0 {
                acc1[j] += AkitaField::from_i64(i64::from(s1)) * el;
            }
        }
    }
    let mut dot0 = AkitaField::default();
    let mut dot1 = AkitaField::default();
    for j in 0..q {
        dot0 += eq_b[j] * acc0[j];
        dot1 += eq_b[j] * acc1[j];
    }
    (dot0, dot1)
}

/// Fold `coeffs[orig_start..orig_end]` by `eq_full` (length `stride = 1 << b`) with zero muls.
fn materialize_span_p(
    coeffs: &[i8],
    orig_start: usize,
    orig_end: usize,
    is_bool: bool,
    eq_full: &[AkitaField],
) -> Vec<AkitaField> {
    let stride = eq_full.len();
    let len = (orig_end - orig_start) / stride;
    let slice = &coeffs[orig_start..orig_end];
    let fold_one = |i: usize| -> AkitaField {
        let o = i * stride;
        let seg = &slice[o..o + stride];
        if is_bool {
            if stride == 16 {
                let lo = u64::from_ne_bytes([
                    seg[0] as u8,
                    seg[1] as u8,
                    seg[2] as u8,
                    seg[3] as u8,
                    seg[4] as u8,
                    seg[5] as u8,
                    seg[6] as u8,
                    seg[7] as u8,
                ]);
                let hi = u64::from_ne_bytes([
                    seg[8] as u8,
                    seg[9] as u8,
                    seg[10] as u8,
                    seg[11] as u8,
                    seg[12] as u8,
                    seg[13] as u8,
                    seg[14] as u8,
                    seg[15] as u8,
                ]);
                if (lo | hi) == 0 {
                    return AkitaField::default();
                }
                let mut acc = AkitaField::default();
                if lo != 0 {
                    acc += eval_bool8_with_eq(lo, &seg[..8], &eq_full[..8]);
                }
                if hi != 0 {
                    acc += eval_bool8_with_eq(hi, &seg[8..16], &eq_full[8..16]);
                }
                return acc;
            }
            eval_i8_with_eq(seg, eq_full)
        } else {
            let mut b = [AkitaField::default(); 4];
            for (&s, &w) in seg.iter().zip(eq_full) {
                debug_assert!((-2..=1).contains(&s));
                b[(s.wrapping_add(2) as u8 & 3) as usize] += w;
            }
            b[3] - b[1] - b[0] - b[0]
        }
    };
    if len >= 4096 {
        (0..len).into_par_iter().map(fold_one).collect()
    } else {
        (0..len).map(fold_one).collect()
    }
}

/// Materialize `w` on `[span_base .. span_base + span_len)` (both multiples of `1 << SPAN_CHUNK_VARS`)
/// in a single L1-cache-hot parallel write pass over `1024`-element chunks.
fn materialize_span_w(
    span_base: usize,
    span_len: usize,
    claims: &[FactoredClaim],
) -> Vec<AkitaField> {
    let span_end = span_base + span_len;
    let chunk_size = 1usize << SPAN_CHUNK_VARS;
    let num_chunks = span_len >> SPAN_CHUNK_VARS;

    let mut large_claims: Vec<(&FactoredClaim, Vec<AkitaField>)> = Vec::new();
    let mut small_by_chunk: Vec<Vec<&FactoredClaim>> = vec![Vec::new(); num_chunks];

    for claim in claims {
        let c_start = claim.offset;
        let c_end = c_start + (1usize << claim.vars);
        if c_end <= span_base || c_start >= span_end {
            continue;
        }
        if claim.vars > SPAN_CHUNK_VARS {
            let e_lo = tensor_evals(&claim.factors[claim.vars - SPAN_CHUNK_VARS..]);
            large_claims.push((claim, e_lo));
        } else {
            let chunk_idx = (c_start - span_base) >> SPAN_CHUNK_VARS;
            small_by_chunk[chunk_idx].push(claim);
        }
    }

    let mut w = vec![AkitaField::default(); span_len];
    w.par_chunks_mut(chunk_size)
        .enumerate()
        .for_each(|(chunk_idx, chunk)| {
            let c_start = span_base + (chunk_idx << SPAN_CHUNK_VARS);
            for (claim, e_lo) in &large_claims {
                let cl_start = claim.offset;
                let cl_end = cl_start + (1usize << claim.vars);
                if c_start >= cl_start && c_start < cl_end {
                    let hi_idx = (c_start - cl_start) >> SPAN_CHUNK_VARS;
                    let s = claim.scale
                        * eval_factors_at(&claim.factors[..claim.vars - SPAN_CHUNK_VARS], hi_idx);
                    for (d, &el) in chunk.iter_mut().zip(e_lo.iter()) {
                        *d += s * el;
                    }
                }
            }
            for &claim in &small_by_chunk[chunk_idx] {
                let local = claim.offset - c_start;
                if claim.vars == 0 {
                    chunk[local] += claim.scale;
                } else {
                    let table = tensor_evals(&claim.factors);
                    let s = claim.scale;
                    for (d, &e) in chunk[local..local + table.len()].iter_mut().zip(&table) {
                        *d += s * e;
                    }
                }
            }
        });
    w
}

/// Materialize all remaining `FactoredClaim`s into a dense weight vector `w` of length `1 << cur_vars`.
fn materialize_weights(cur_vars: usize, claims: &[FactoredClaim]) -> Vec<AkitaField> {
    let len = 1usize << cur_vars;
    let mut w = vec![AkitaField::default(); len];
    for claim in claims {
        let scale = claim.scale;
        let offset = claim.offset;
        let m = claim.vars;
        if m == 0 {
            w[offset] += scale;
        } else if m <= 14 {
            let table = tensor_evals(&claim.factors);
            let dst = &mut w[offset..offset + table.len()];
            for (d, &e) in dst.iter_mut().zip(&table) {
                *d += scale * e;
            }
        } else {
            let hi_vars = m / 2;
            let lo_vars = m - hi_vars;
            let e_hi = tensor_evals(&claim.factors[..hi_vars]);
            let e_lo = tensor_evals(&claim.factors[hi_vars..]);
            let dst = &mut w[offset..offset + (1usize << m)];
            dst.par_chunks_mut(1usize << lo_vars)
                .zip(e_hi.par_iter())
                .for_each(|(chunk, &eh)| {
                    let s = scale * eh;
                    for (d, &el) in chunk.iter_mut().zip(&e_lo) {
                        *d += s * el;
                    }
                });
        }
    }
    w
}

fn degree2_l2h_pair(w: &[AkitaField], p: &[AkitaField]) -> (AkitaField, AkitaField) {
    let half = w.len() / 2;
    if half >= 2048 {
        let (a0, a2) = (0..half)
            .into_par_iter()
            .fold(
                || (AkitaAccumulator::default(), AkitaAccumulator::default()),
                |(mut a0, mut a2), i| {
                    let w0 = w[2 * i];
                    let p0 = p[2 * i];
                    a0.fmadd(w0, p0);
                    a2.fmadd(w[2 * i + 1] - w0, p[2 * i + 1] - p0);
                    (a0, a2)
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
        let mut a0 = AkitaAccumulator::default();
        let mut a2 = AkitaAccumulator::default();
        for i in 0..half {
            let w0 = w[2 * i];
            let p0 = p[2 * i];
            a0.fmadd(w0, p0);
            a2.fmadd(w[2 * i + 1] - w0, p[2 * i + 1] - p0);
        }
        (a0.reduce(), a2.reduce())
    }
}

#[derive(Allocative)]
struct DenseSpan {
    base: usize,
    w: Vec<AkitaField>,
    p: Vec<AkitaField>,
}

#[derive(Allocative)]
enum PackedProverState {
    /// Rounds `0 .. i8_rounds` over raw `i8` coefficients in Low-to-High order (zero field muls).
    I8Factored {
        cur_vars: usize,
        round: usize,
        i8_rounds: usize,
        #[allocative(skip)]
        bound_r: Vec<AkitaField>,
        #[allocative(skip)]
        coeffs: Arc<Vec<i8>>,
        #[allocative(skip)]
        active_spans: Vec<ActiveSpanSpec>,
        #[allocative(skip)]
        claims: Vec<FactoredClaim>,
    },
    /// Intermediate rounds (`COLLAPSE_VARS < cur_vars <= V - i8_rounds`): compact dense `(w, p)`
    /// stored only over non-zero active spans, skipping all zero-padded regions.
    ActiveSpans {
        cur_vars: usize,
        spans: Vec<DenseSpan>,
        #[allocative(skip)]
        claims: Vec<FactoredClaim>,
    },
    /// Tail rounds (`cur_vars <= COLLAPSE_VARS`): full dense `(w, p)` (`<= 16K` elements = `256 KB`).
    Dense {
        w: Vec<AkitaField>,
        p: Vec<AkitaField>,
    },
}

/// Prover member reducing all segment and check openings on one `AtlasSigned2` super-polynomial
/// to a single evaluation claim `P(r_sc) = c` in Low-to-High binding order.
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
        coeffs: &Arc<Vec<i8>>,
        claims: &[PackedOpeningClaim],
        rho: AkitaField,
    ) -> Result<Self, ProofVerifyError> {
        let packed_vars = group.packed_vars();
        let weights = rho_powers(rho, claims.len());
        let input_claim = claims
            .iter()
            .zip(&weights)
            .fold(AkitaField::default(), |acc, (c, &w)| acc + w * c.claim);
        let factored: Vec<FactoredClaim> = claims
            .iter()
            .zip(&weights)
            .map(|(c, &w)| FactoredClaim::from_opening(c, w))
            .collect();

        let state = if packed_vars <= COLLAPSE_VARS {
            let w = materialize_weights(packed_vars, &factored);
            let mut p: Vec<AkitaField> = coeffs
                .iter()
                .map(|&v| AkitaField::from_i64(i64::from(v)))
                .collect();
            p.resize(1usize << packed_vars, AkitaField::default());
            PackedProverState::Dense { w, p }
        } else {
            let collapse_round = packed_vars - COLLAPSE_VARS;
            let i8_rounds = I8_ROUNDS.min(collapse_round);
            let active_spans = build_active_spans(group, group_span_align(packed_vars));
            PackedProverState::I8Factored {
                cur_vars: packed_vars,
                round: 0,
                i8_rounds,
                bound_r: Vec::with_capacity(i8_rounds),
                coeffs: coeffs.clone(),
                active_spans,
                claims: factored,
            }
        };

        Ok(Self {
            packed_vars,
            input_claim,
            state,
            final_eval: None,
        })
    }

    fn bind_challenge(&mut self, r: AkitaField) {
        let state = std::mem::replace(
            &mut self.state,
            PackedProverState::Dense {
                w: Vec::new(),
                p: Vec::new(),
            },
        );
        self.state = match state {
            PackedProverState::I8Factored {
                cur_vars,
                round,
                i8_rounds,
                mut bound_r,
                coeffs,
                active_spans,
                mut claims,
            } => {
                for c in &mut claims {
                    c.bind_l2h(r);
                }
                bound_r.push(r);
                let next_vars = cur_vars - 1;
                let next_round = round + 1;
                if next_round < i8_rounds {
                    PackedProverState::I8Factored {
                        cur_vars: next_vars,
                        round: next_round,
                        i8_rounds,
                        bound_r,
                        coeffs,
                        active_spans,
                        claims,
                    }
                } else {
                    let eq_full = tensor_evals_l2h(&bound_r);
                    if next_vars <= COLLAPSE_VARS {
                        let mut p =
                            materialize_span_p(coeffs.as_slice(), 0, coeffs.len(), false, &eq_full);
                        p.resize(1usize << next_vars, AkitaField::default());
                        let w = materialize_weights(next_vars, &claims);
                        PackedProverState::Dense { w, p }
                    } else {
                        let spans: Vec<DenseSpan> = active_spans
                            .iter()
                            .map(|spec| {
                                let base = spec.orig_start >> next_round;
                                let len = (spec.orig_end - spec.orig_start) >> next_round;
                                let p = materialize_span_p(
                                    coeffs.as_slice(),
                                    spec.orig_start,
                                    spec.orig_end,
                                    spec.is_bool,
                                    &eq_full,
                                );
                                let w = materialize_span_w(base, len, &claims);
                                DenseSpan { base, w, p }
                            })
                            .collect();
                        PackedProverState::ActiveSpans {
                            cur_vars: next_vars,
                            spans,
                            claims,
                        }
                    }
                }
            }
            PackedProverState::ActiveSpans {
                cur_vars,
                mut spans,
                mut claims,
            } => {
                for span in &mut spans {
                    bind_low_to_high(&mut span.p, r);
                    bind_low_to_high(&mut span.w, r);
                    span.base >>= 1;
                }
                for c in &mut claims {
                    c.bind_l2h(r);
                }
                let next_vars = cur_vars - 1;
                if next_vars <= COLLAPSE_VARS {
                    let mut p_full = vec![AkitaField::default(); 1usize << next_vars];
                    for span in spans {
                        p_full[span.base..span.base + span.p.len()].copy_from_slice(&span.p);
                    }
                    let w_full = materialize_weights(next_vars, &claims);
                    PackedProverState::Dense {
                        w: w_full,
                        p: p_full,
                    }
                } else {
                    PackedProverState::ActiveSpans {
                        cur_vars: next_vars,
                        spans,
                        claims,
                    }
                }
            }
            PackedProverState::Dense { mut w, mut p } => {
                bind_low_to_high(&mut w, r);
                bind_low_to_high(&mut p, r);
                PackedProverState::Dense { w, p }
            }
        };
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
        let (c0, c2) = match &mut self.state {
            PackedProverState::Dense { w, p } => degree2_l2h_pair(w, p),
            PackedProverState::ActiveSpans { spans, .. } => {
                let mut total0 = AkitaField::default();
                let mut total2 = AkitaField::default();
                for span in spans.iter() {
                    let (s0, s2) = degree2_l2h_pair(&span.w, &span.p);
                    total0 += s0;
                    total2 += s2;
                }
                (total0, total2)
            }
            PackedProverState::I8Factored {
                round,
                bound_r,
                coeffs,
                active_spans,
                claims,
                ..
            } => {
                let slice = coeffs.as_slice();
                let slice_len = slice.len();
                let eq_b = tensor_evals_l2h(bound_r);
                let q = 1usize << *round;
                let stride = 2 * q;
                let spans = active_spans.as_slice();
                claims
                    .par_iter_mut()
                    .map(|claim| {
                        if claim.vars == 0 {
                            let pair = claim.offset >> 1;
                            let orig_base = pair * stride;
                            let p0 = if orig_base + q <= slice_len {
                                eval_i8_with_eq(&slice[orig_base..orig_base + q], &eq_b)
                            } else {
                                AkitaField::default()
                            };
                            let p1 = if orig_base + stride <= slice_len {
                                eval_i8_with_eq(&slice[orig_base + q..orig_base + stride], &eq_b)
                            } else {
                                AkitaField::default()
                            };
                            if (claim.offset & 1) == 0 {
                                (claim.scale * p0, claim.scale * (p0 - p1))
                            } else {
                                (AkitaField::default(), claim.scale * (p1 - p0))
                            }
                        } else {
                            let (a, b) = claim.factors[claim.vars - 1];
                            let rest = &claim.factors[..claim.vars - 1];
                            let lo_bits = rest.len() - (rest.len() / 2);
                            let base_pair = claim.offset >> 1;
                            let (dot0, dot1) = if let Some(b_inv) = b.inverse() {
                                let dot0 = FactoredClaim::split_dot_one(rest, |hi, e_lo| {
                                    let pair_start = base_pair + (hi << lo_bits);
                                    let orig_lo = pair_start * stride;
                                    if orig_lo >= slice_len {
                                        return AkitaField::default();
                                    }
                                    let orig_hi = (orig_lo + e_lo.len() * stride).min(slice_len);
                                    let eff_e_lo = &e_lo[..(orig_hi - orig_lo) / stride];
                                    match classify_span_overlap(orig_lo, orig_hi, spans) {
                                        None => AkitaField::default(),
                                        Some(true) => dot0_i8_l2h_bool(
                                            &slice[orig_lo..orig_hi],
                                            eff_e_lo,
                                            &eq_b,
                                        ),
                                        Some(false) => dot0_i8_l2h_signed2(
                                            &slice[orig_lo..orig_hi],
                                            eff_e_lo,
                                            &eq_b,
                                        ),
                                    }
                                });
                                let dot1 = (claim.eval - a * dot0) * b_inv;
                                (dot0, dot1)
                            } else {
                                FactoredClaim::split_dot(rest, |hi, e_lo| {
                                    let pair_start = base_pair + (hi << lo_bits);
                                    let orig_lo = pair_start * stride;
                                    if orig_lo >= slice_len {
                                        return (AkitaField::default(), AkitaField::default());
                                    }
                                    let orig_hi = (orig_lo + e_lo.len() * stride).min(slice_len);
                                    let eff_e_lo = &e_lo[..(orig_hi - orig_lo) / stride];
                                    if classify_span_overlap(orig_lo, orig_hi, spans).is_none() {
                                        (AkitaField::default(), AkitaField::default())
                                    } else {
                                        dot_pair_i8_l2h_fallback(
                                            &slice[orig_lo..orig_hi],
                                            eff_e_lo,
                                            &eq_b,
                                        )
                                    }
                                })
                            };
                            claim.last_dot0 = dot0;
                            claim.last_dot1 = dot1;
                            (
                                claim.scale * a * dot0,
                                claim.scale * (b - a) * (dot1 - dot0),
                            )
                        }
                    })
                    .reduce(
                        || (AkitaField::default(), AkitaField::default()),
                        |(a0, a2), (b0, b2)| (a0 + b0, a2 + b2),
                    )
            }
        };
        let c1 = previous_claim - c0 - c0 - c2;
        Ok(UnivariatePoly::new(vec![c0, c1, c2]))
    }

    fn finish_rounds(&mut self, bind: AkitaField) -> Result<(), SumcheckError<AkitaField>> {
        self.bind_challenge(bind);
        let PackedProverState::Dense { p, .. } = &self.state else {
            unreachable!("packed opening prover ends in dense state");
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

type SetupKey = (GroupLayout, [u8; 32]);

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
                            (group.layout, group.digest),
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
                            (group.layout, group.digest),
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
        let key = (group.layout, group.digest);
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
                let (coeffs, group_witness) = pack_group_witness(group, &originals)?;
                let (commitment, hint) = group_witness.commit(&setup).map_err(opening_error)?;
                Ok((coeffs, setup, commitment, hint))
            })
            .collect::<Result<Vec<_>, ProofVerifyError>>()?
    } else {
        plan.groups
            .par_iter()
            .zip(setups.into_par_iter())
            .map(|(group, setup)| {
                let (coeffs, group_witness) = pack_group_witness(group, &originals)?;
                let (commitment, hint) = group_witness.commit(&setup).map_err(opening_error)?;
                Ok((coeffs, setup, commitment, hint))
            })
            .collect::<Result<Vec<_>, ProofVerifyError>>()?
    };

    let mut packed_coeffs = Vec::with_capacity(plan.groups.len());
    let mut commitments = Vec::with_capacity(plan.groups.len());
    let mut commitment_bytes = Vec::new();
    for (coeffs, setup, commitment, hint) in committed_groups {
        commitment_bytes.extend_from_slice(&commitment.encode().map_err(opening_error)?);
        packed_coeffs.push(coeffs);
        commitments.push((setup, commitment, hint));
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

    // 1. Batched sub-cube signed-2 range checks and Boolean sub-cube checks.
    let mut range_provers = Vec::new();
    let mut bool_provers = Vec::new();
    for (group_index, (group, coeffs)) in plan.groups.iter().zip(&packed_coeffs).enumerate() {
        for &subcube in &group.base4_subcubes {
            let used_cells = subcube_used_cells(group, subcube);
            range_provers.push(SuperSigned2RangeProver::new(
                group_index,
                subcube,
                used_cells,
                coeffs.clone(),
                &mut prover.transcript,
            ));
        }
        for &subcube in &group.bool_subcubes {
            let used_cells = subcube_used_cells(group, subcube);
            bool_provers.push(SuperBooleanityProver::new(
                group_index,
                subcube,
                used_cells,
                coeffs.clone(),
                &mut prover.transcript,
            ));
        }
    }
    if !range_provers.is_empty() || !bool_provers.is_empty() {
        let mut witnesses: Vec<&mut dyn DynRelationWitness<AkitaField, Blake2bProver>> =
            Vec::with_capacity(range_provers.len() + bool_provers.len());
        for p in &mut range_provers {
            witnesses.push(p);
        }
        for p in &mut bool_provers {
            witnesses.push(p);
        }
        let r_check =
            prove_relation_batch(witnesses, &mut prover.accumulator, &mut prover.transcript);
        for p in &mut range_provers {
            let rounds = p.num_rounds();
            p.produced_point = Some(low_to_high_point(&r_check[r_check.len() - rounds..]));
        }
        for p in &mut bool_provers {
            let rounds = p.num_rounds();
            p.produced_point = Some(low_to_high_point(&r_check[r_check.len() - rounds..]));
        }
    }

    // 2. Reduce all opening claims of each packed super-polynomial to a single evaluation.
    if !plan.groups.is_empty() {
        let mut extra_by_group: Vec<Vec<PackedOpeningClaim>> = vec![Vec::new(); plan.groups.len()];
        for p in &range_provers {
            extra_by_group[p.group_index].push(p.opening_claim());
        }
        for p in &bool_provers {
            extra_by_group[p.group_index].push(p.opening_claim());
        }

        let rho: AkitaField = prover.transcript.challenge_scalar();
        let mut group_provers: Vec<PackedGroupOpeningProver> = plan
            .groups
            .iter()
            .zip(&packed_coeffs)
            .zip(extra_by_group)
            .enumerate()
            .map(|(group_index, ((group, coeffs), extra))| {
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
                PackedGroupOpeningProver::new(group, coeffs, &claims, rho)
            })
            .collect::<Result<_, ProofVerifyError>>()?;
        let witnesses: Vec<&mut dyn DynRelationWitness<AkitaField, Blake2bProver>> = group_provers
            .iter_mut()
            .map(|p| p as &mut dyn DynRelationWitness<AkitaField, Blake2bProver>)
            .collect();
        let r_sumcheck =
            prove_relation_batch(witnesses, &mut prover.accumulator, &mut prover.transcript);

        // 3. Draw every opening seed BEFORE generating proofs (matching verifier order),
        //    then prove openings (in parallel when there are multiple groups).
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
                let prefix = r_sumcheck
                    .len()
                    .checked_sub(group.packed_vars())
                    .ok_or_else(|| opening_error("Akita group exceeds batch opening arity"))?;
                let point = low_to_high_point(&r_sumcheck[prefix..]);
                let value = group_prover.reduced_claim();
                Ok((group.layout, commit_data, point, value, seed))
            })
            .collect::<Result<Vec<_>, ProofVerifyError>>()?;

        type CommittedGroupData = (
            Arc<AkitaProverSetup>,
            atlas_pcs::akita::AkitaCommitment,
            atlas_pcs::akita::AkitaProverHint,
        );
        type ProveTask = (
            GroupLayout,
            CommittedGroupData,
            Vec<AkitaField>,
            AkitaField,
            [u8; 32],
        );
        let prove_one = |(layout, (setup, commitment, hint), point, value, seed): ProveTask|
         -> Result<Vec<u8>, ProofVerifyError> {
            let proof = prove_opening(
                &setup,
                layout,
                &commitment,
                hint,
                &point,
                value,
                OPENING_TAG,
                &seed,
            )
            .map_err(opening_error)?;
            proof.encode().map_err(opening_error)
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
        assert_eq!(planned.len(), 1);
        assert!(planned[0]
            .polynomials
            .iter()
            .any(|poly| matches!(poly, CommittedPoly::GlobalRemainderDigit(..))));
        let (proof, io) = prove(&model, &inputs).unwrap();
        verify(&proof, &model, &io).unwrap();
    }

    #[test]
    fn proves_and_verifies_small_gather_and_digits_in_signed2() {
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
    fn proves_and_verifies_wide_gather_in_signed2() {
        let mut builder = ModelBuilder::new();
        let dictionary = builder.constant(Tensor::construct((1..=32).collect(), vec![32, 1]));
        let indices = builder.input(vec![8]);
        let gathered = builder.gather(dictionary, indices, 0, vec![8, 1]);
        builder.mark_output(gathered);
        let model = builder.build();
        let inputs = [Tensor::construct((0..8).map(|i| i * 3).collect(), vec![8])];

        let groups = plan_witness_groups(&model, &inputs).unwrap();
        assert_eq!(groups.len(), 1);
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
        // 10 * 1024 + 8 * 512 = 14336 rows * 16 = 229376 -> 2^18 cells.
        assert_eq!(groups[0].layout, GroupLayout::new(18).unwrap());
        assert_eq!(groups[0].polynomials.len(), expected.len());
        let (proof, io) = prove(&model, &inputs).unwrap();
        verify(&proof, &model, &io).unwrap();
    }

    #[test]
    fn rejects_tampered_super_range_and_booleanity_claims() {
        use atlas_sumcheck::opening_proof::VerifierOpeningAccumulator;
        use atlas_sumcheck::relation::verify_relation_batch;
        use atlas_transcript::{Blake2bVerifier, VerifyingTranscript};
        use jolt_atlas_verifier::onnx_proof::akita::{
            SuperBooleanityVerifier, SuperSigned2RangeVerifier,
        };

        let mut shapes = BTreeMap::new();
        shapes.insert(
            CommittedPoly::GlobalRemainderDigit(0, 0),
            WitnessShape::new(10, None).unwrap(),
        );
        shapes.insert(
            CommittedPoly::GatherRa(0),
            WitnessShape::new(10, Some(16)).unwrap(),
        );
        let plan = CommitmentPlan::new(&shapes, schedule_artifacts().unwrap()).unwrap();
        let group = &plan.groups[0];
        let b4_sub = group.base4_subcubes[0];
        let bool_sub = group.bool_subcubes[0];

        let mut coeffs = vec![0i8; 1 << group.packed_vars()];
        for (i, c) in coeffs.iter_mut().enumerate() {
            if i >= bool_sub.offset && i < bool_sub.offset + (1 << bool_sub.vars) {
                *c = (i % 2) as i8;
            } else if i >= b4_sub.offset && i < b4_sub.offset + (1 << b4_sub.vars) {
                *c = ((i % 4) as i8) - 2;
            }
        }
        let coeffs = Arc::new(coeffs);

        // 1. Honest SuperSigned2Range roundtrip and tamper rejection.
        let mut prover_t = Blake2bProver::new(b"super-range-test");
        let mut rp = SuperSigned2RangeProver::new(
            0,
            b4_sub,
            1 << b4_sub.vars,
            coeffs.clone(),
            &mut prover_t,
        );
        let mut p_acc = ProverOpeningAccumulator::new();
        let r_p = prove_relation_batch(vec![&mut rp], &mut p_acc, &mut prover_t);
        rp.produced_point = Some(low_to_high_point(&r_p));
        let mut bytes = prover_t.into_narg();
        {
            let mut verifier_t = Blake2bVerifier::new(b"super-range-test", bytes.clone());
            let rv = SuperSigned2RangeVerifier::draw(0, b4_sub, &mut verifier_t);
            let mut v_acc = VerifierOpeningAccumulator::new();
            verify_relation_batch(vec![&rv], &mut v_acc, &mut verifier_t).unwrap();
            verifier_t.finish().unwrap();
        }
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        {
            let mut verifier_t = Blake2bVerifier::new(b"super-range-test", bytes);
            let rv = SuperSigned2RangeVerifier::draw(0, b4_sub, &mut verifier_t);
            let mut v_acc = VerifierOpeningAccumulator::new();
            assert!(verify_relation_batch(vec![&rv], &mut v_acc, &mut verifier_t).is_err());
        }

        // 2. Honest SuperBooleanity roundtrip and tamper rejection.
        let mut prover_t = Blake2bProver::new(b"super-bool-test");
        let mut bp = SuperBooleanityProver::new(
            0,
            bool_sub,
            1 << bool_sub.vars,
            coeffs.clone(),
            &mut prover_t,
        );
        let mut p_acc = ProverOpeningAccumulator::new();
        let _ = prove_relation_batch(vec![&mut bp], &mut p_acc, &mut prover_t);
        let mut bytes = prover_t.into_narg();
        {
            let mut verifier_t = Blake2bVerifier::new(b"super-bool-test", bytes.clone());
            let bv = SuperBooleanityVerifier::draw(0, bool_sub, &mut verifier_t);
            let mut v_acc = VerifierOpeningAccumulator::new();
            verify_relation_batch(vec![&bv], &mut v_acc, &mut verifier_t).unwrap();
            verifier_t.finish().unwrap();
        }
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        {
            let mut verifier_t = Blake2bVerifier::new(b"super-bool-test", bytes);
            let bv = SuperBooleanityVerifier::draw(0, bool_sub, &mut verifier_t);
            let mut v_acc = VerifierOpeningAccumulator::new();
            assert!(verify_relation_batch(vec![&bv], &mut v_acc, &mut verifier_t).is_err());
        }

        // 3. Direct witness soundness: out-of-range value in BoolSubcube (-1) must fail verification.
        let mut bad_bool = (*coeffs).clone();
        bad_bool[bool_sub.offset + 7] = -1;
        let mut prover_t = Blake2bProver::new(b"bad-bool-witness");
        let mut bp = SuperBooleanityProver::new(
            0,
            bool_sub,
            1 << bool_sub.vars,
            Arc::new(bad_bool),
            &mut prover_t,
        );
        let mut p_acc = ProverOpeningAccumulator::new();
        let _ = prove_relation_batch(vec![&mut bp], &mut p_acc, &mut prover_t);
        let bad_bytes = prover_t.into_narg();
        let mut verifier_t = Blake2bVerifier::new(b"bad-bool-witness", bad_bytes);
        let bv = SuperBooleanityVerifier::draw(0, bool_sub, &mut verifier_t);
        let mut v_acc = VerifierOpeningAccumulator::new();
        assert!(verify_relation_batch(vec![&bv], &mut v_acc, &mut verifier_t).is_err());
    }

    #[test]
    fn packed_opening_prover_active_spans_roundtrips_and_rejects_forgery() {
        use atlas_algebra::poly::eq::EqPolynomial;
        use atlas_sumcheck::opening_proof::VerifierOpeningAccumulator;
        use atlas_sumcheck::relation::verify_relation_batch;
        use atlas_transcript::{Blake2bVerifier, VerifyingTranscript};
        use jolt_atlas_verifier::onnx_proof::akita::PackedGroupOpeningVerifier;

        // Construct a V = 20 group with a large sparse zero gap between base-4 and Boolean
        // sub-cubes so PackedGroupOpeningProver exercises I8Factored -> ActiveSpans -> Dense.
        let mut shapes = BTreeMap::new();
        shapes.insert(
            CommittedPoly::GlobalRemainderDigit(0, 0),
            WitnessShape::new(17, None).unwrap(),
        );
        shapes.insert(
            CommittedPoly::GatherRa(0),
            WitnessShape::new(19, Some(16)).unwrap(),
        );
        let plan = CommitmentPlan::new(&shapes, schedule_artifacts().unwrap()).unwrap();
        let group = &plan.groups[0];
        assert_eq!(group.packed_vars(), 20);

        let mut coeffs = vec![0i8; 1 << group.packed_vars()];
        for seg in &group.segments {
            let len = 1usize << seg.block_vars;
            match seg.encoding {
                SegmentEncoding::Boolean => {
                    for i in (0..len).step_by(17) {
                        coeffs[seg.cell_offset + i] = 1;
                    }
                }
                SegmentEncoding::ShiftedBase4 => {
                    for i in 0..len {
                        coeffs[seg.cell_offset + i] = ((i % 4) as i8) - 2;
                    }
                }
                SegmentEncoding::Base4Block { .. } => unreachable!(),
            }
        }
        let coeffs = Arc::new(coeffs);

        let mut claims = Vec::new();
        let mut seed_t = Blake2bProver::new(b"active-spans-points");
        for seg in &group.segments {
            let pt: Vec<AkitaField> = seed_t.challenge_vector(seg.orig_vars);
            let eq = EqPolynomial::<AkitaField>::evals(&pt);
            let mut eval = AkitaField::default();
            for (i, &w) in eq.iter().enumerate() {
                eval += w * AkitaField::from_i64(i64::from(coeffs[seg.cell_offset + i]));
            }
            claims.push(PackedOpeningClaim {
                kind: PackedClaimKind::Segment {
                    segment: *seg,
                    orig_point: pt,
                },
                claim: eval,
            });
        }
        for &sub in group.base4_subcubes.iter().chain(&group.bool_subcubes) {
            let pt: Vec<AkitaField> = seed_t.challenge_vector(sub.vars);
            let eq = EqPolynomial::<AkitaField>::evals(&pt);
            let mut eval = AkitaField::default();
            for (i, &w) in eq.iter().enumerate() {
                eval += w * AkitaField::from_i64(i64::from(coeffs[sub.offset + i]));
            }
            claims.push(PackedOpeningClaim {
                kind: PackedClaimKind::SubcubePoint {
                    subcube: sub,
                    point: pt,
                },
                claim: eval,
            });
        }
        let rho: AkitaField = seed_t.challenge_scalar();

        let mut prover_t = Blake2bProver::new(b"active-spans-opening");
        let mut opener = PackedGroupOpeningProver::new(group, &coeffs, &claims, rho).unwrap();
        let mut p_acc = ProverOpeningAccumulator::new();
        let r_sc = prove_relation_batch(vec![&mut opener], &mut p_acc, &mut prover_t);
        let r_be = low_to_high_point(&r_sc);
        let expected_eval = {
            let eq = EqPolynomial::<AkitaField>::evals(&r_be);
            eq.iter()
                .zip(coeffs.iter())
                .fold(AkitaField::default(), |acc, (&w, &c)| {
                    acc + w * AkitaField::from_i64(i64::from(c))
                })
        };
        assert_eq!(opener.reduced_claim(), expected_eval);

        let bytes = prover_t.into_narg();
        let mut verifier_t = Blake2bVerifier::new(b"active-spans-opening", bytes.clone());
        let gv = PackedGroupOpeningVerifier::new(group, claims.clone(), rho);
        let mut v_acc = VerifierOpeningAccumulator::new();
        verify_relation_batch(vec![&gv], &mut v_acc, &mut verifier_t).unwrap();
        assert_eq!(gv.reduced_claim(), Some(expected_eval));
        verifier_t.finish().unwrap();

        // Tampering any claim must fail verification.
        let mut forged_claims = claims;
        forged_claims[0].claim += AkitaField::one();
        let mut verifier_t = Blake2bVerifier::new(b"active-spans-opening", bytes);
        let gv = PackedGroupOpeningVerifier::new(group, forged_claims, rho);
        let mut v_acc = VerifierOpeningAccumulator::new();
        assert!(verify_relation_batch(vec![&gv], &mut v_acc, &mut verifier_t).is_err());
    }
}
