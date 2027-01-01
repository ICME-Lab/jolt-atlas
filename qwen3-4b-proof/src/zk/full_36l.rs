#![allow(clippy::needless_range_loop, clippy::type_complexity)]
//! Zero-caveat full 36-layer Qwen3-4B Whiteout statistical-ZK IOP (`Q64Ext2Profile`)
//! over the certified 6-group Akita schedule `[13, 13, 22, 26, 30, 32]`:
//! - Group 0: `C_in` (`vars = 13`, 256 B, statement-fixed prompt `|| 0..0`, shared with Jolt 1 & 3)
//! - Group 1: `C_out` (`vars = 13`, 256 B, statement-fixed response `|| 0..0`, shared with Jolt 2 & 4)
//! - Group 2: `C_adv` (`vars = 22`, 256 B, proof-local private Advice table)
//! - Group 3: `C_late` (`vars = 26`, 256 B, mid-IOP weighted lookup histogram)
//! - Group 4: `C_trace` (`vars = 30`, 256 B, 36-layer signed execution trace)
//! - Group 5: `C_model` (`vars = 32`, 256 B, static pinned 4B `weights.bin`, committed ONCE)
//!
//! **Zero unconstrained prover scalars, zero uncommitted witness oracles, zero `Advice` leaks:**
//! - Stream 1 replays all `7,716` masked 36-layer CUDA IOP messages (`ranges`, `prefix`, `screen`,
//!   `lookup`/`column`/5 `fraction_tree`s, `moments`, `matrix`, `rows`, `linear`) over the
//!   bit-exact SHAKE256 masked transcript [`ShakeMaskedIo`] seeded from Whiteout Spongefish.
//! - Stream 2 proves all 4 zero-leak Advice channels (`ones[32]`, `C_in`/`C_out`/continuity/`V_in`,
//!   `screens`/`V_exact`/greedy, `edits`/`jumps`/`dirs`/`bank` + exact 120-bit crossings) bound
//!   to Groups 0, 1, 2 (`C_in`, `C_out`, `C_adv`).
//! - Every Stream 1 stage (`ranges`, `screen`, `matrix`, `rows`, `linear`) closes directly using
//!   Stream 2's cryptographically bound `Sym`s, producing all 6 Akita group opening claims folded
//!   through `prove_masked_prefix` + Whiteout $\ell_2$ $\Sigma$-protocol + two-group completion.

use crate::model::*;
use crate::ranges::mark;
use crate::wire::{dot, eq, eq_at, num, scale};
use crate::zk::adv_table::{
    drive_stream2_zero_leak, Stream1PublicCtx, Stream2Driver, Stream2Out, Stream2Witness,
};
use crate::zk::schedule::{Q64CompletionHarness, ZkMultiBundle, ZkWord};
use crate::zk::shake_transcript::{
    CountingShakeIo, ShakeMaskedIo, Stream1Io, FULL_36L_MASKED_FIELDS,
};
use crate::zk::sym::{
    sym_advance_gkr, sym_dot, sym_evaluate_sumcheck, sym_line, AppCheckCollector, Sym,
};
use crate::zk::transformer::{synthetic_registration_for_shape, SymLinear, LINEAR_BASIS_LEN};
use crate::zk::{
    decode_group_commitment, encode_group_commitment, Q64VerifierSetup, WHITEOUT_DOMAIN,
};
use akita_cpu_backend::custom_source::SignedBlockPoly;
use akita_cpu_backend::{CommitmentHandle, CpuBackend, GroupContext};
use akita_params::{BasisMode, PrecommittedGroupProfiles};
use akita_prover::{prove_masked_prefix, SelectedProverOpeningData};
use akita_transcript::{new_prover_channel, new_verifier_channel, ProtocolSiteId, ProverChannel};
use akita_types::{
    Commitment, CommittedGroup, GroupBatchStatement, MaskedOpeningClaims, OpeningClaims,
    PolynomialGroupClaims, RingVec,
};
use akita_zk::backend::{residual_commitment_from_opening, AkitaZkProof, AkitaZkProveTimingsNs};
use akita_zk::completion::{AkitaCompletionCommitment, AkitaCompletionProof};
use akita_zk::pad_commit::{
    commit_pads, receive_pad_commitment, PreparedCompression, TwoLevelBinaryCompression,
};
use akita_zk::{
    AkitaZkPadCommitment, AkitaZkSetup, PadCommitmentParams, Q64Ext2Profile, SigmaParams,
};
use akita_zk_prover::backend::prove_with_timings;
use akita_zk_verifier::backend::{residual_commitment_from_claim, VerifierBackend};
use jolt_field::{Field, One, Ring, Zero};
use jolt_sumcheck::PadSlots;
use jolt_transcript::{FieldTranscript, Transcript};
use jolt_zk::masking::{
    CommittedPadsView, OperandShapeDomain, PadIndex, PadLayout, ResidualRelation, ResidualRows,
    ZkError,
};
use qwen3_akita::{E, F};
use rand_core::{CryptoRng, RngCore};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Instant;

const M24: i64 = 1 << 24;
const EPS: i64 = (H as i64 * 4295) << 24;
const HALF: i64 = 9223372036854775779;
const ROWS_TERMS: usize = 32;
const NF: usize = 19 * L;
const SEG: usize = 4096;
const NQ: usize = L * 8;
const NY: usize = L * 40;

const BASIS_ALPHA31: usize = 1;
const BASIS_MAT_D: usize = 2;
const BASIS_MAT_LOG0: usize = 3;
const BASIS_MAT_DLOG0: usize = 7;

fn scaled_pub(a: &[E], b: E) -> Vec<E> {
    a.iter().map(|&x| b * x).collect()
}
fn sum_pub(a: &[E]) -> E {
    a.iter().fold(E::zero(), |s, &x| s + x)
}
fn times_pub(x: &[E], y: &[E]) -> Vec<E> {
    x.iter().zip(y).map(|(&a, &b)| a * b).collect()
}
fn corner(x: &[E]) -> E {
    x.iter().copied().fold(E::one(), |a, b| a * b)
}
fn bit_index(x: &[E]) -> E {
    x.iter().rev().fold(E::zero(), |v, &b| v + v + b)
}

/// Public statement for a zero-caveat full 36-layer Qwen3-4B Whiteout statistical-ZK proof.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Full36lStatement {
    /// Pinned SHA-256 registration digest (`PIN`).
    pub model_pin: [u8; 32],
    /// Statement-fixed 256-byte hiding Akita `ZkWord` (`vars = 13`) commitment to prompt `|| 0..0`.
    pub c_in_bytes: Vec<u8>,
    /// Statement-fixed 256-byte hiding Akita `ZkWord` (`vars = 13`) commitment to response `|| 0..0`.
    pub c_out_bytes: Vec<u8>,
    /// Pinned 256-byte hiding Akita `ZkWord` (`vars = 32`) commitment to 4B `weights.bin`.
    pub c_model_bytes: Vec<u8>,
}

/// Complete serialized zero-caveat full 36-layer Whiteout statistical-ZK proof.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Full36lProof {
    /// Hiding Whiteout pad commitment `cm(t_p)` (256 B).
    pub pad_commitment: AkitaZkPadCommitment<F>,
    /// Proof-local hiding Akita group commitments `[C_adv (256 B), C_late (256 B), C_trace (256 B)]`.
    pub c_adv_bytes: Vec<u8>,
    pub c_late_bytes: Vec<u8>,
    pub c_trace_bytes: Vec<u8>,
    /// Stream 1: all `7,716` masked 36-layer CUDA IOP field messages `m_hat = m + p`.
    pub stream1_masked_fields: Vec<E>,
    /// Stream 1 PoW nonces (`Q4Bits24`, `Q4Hist22`) derived purely from masked SHAKE256 chain.
    pub nonce24: u32,
    pub nonce22: u32,
    /// Stream 2: all masked zero-leak Advice & auxiliary field messages `m_hat = m + p`.
    pub stream2_masked_fields: Vec<E>,
    /// Raw Spongefish NARG bytes emitted by 6-group `prove_masked_prefix`.
    pub masked_prefix_narg: Vec<u8>,
    /// Masked auxiliary values for nonlinear product checks + Akita prefix stage checks.
    pub masked_auxiliary: Vec<E>,
    /// Whiteout $\ell_2$ $\Sigma$-protocol + two-group clear completion proof.
    pub akita_zk_proof: AkitaZkProof<F, AkitaCompletionCommitment, AkitaCompletionProof, E>,
}

impl Full36lProof {
    pub fn to_bytes(&self) -> Result<Vec<u8>, ZkError> {
        postcard::to_allocvec(self).map_err(|_| ZkError::InvalidRelation {
            reason: "failed to serialize Full36lProof",
        })
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ZkError> {
        postcard::from_bytes(bytes).map_err(|_| ZkError::InvalidRelation {
            reason: "failed to deserialize Full36lProof",
        })
    }
}

/// Exact serialized byte breakdown for `Full36lProof`.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct Full36lSizeBreakdown {
    pub total_bytes: usize,
    pub commitments_bytes: usize,
    pub stream1_fields_bytes: usize,
    pub stream2_fields_bytes: usize,
    pub masked_prefix_narg_bytes: usize,
    pub masked_auxiliary_bytes: usize,
    pub sigma_bytes: usize,
    pub completion_bytes: usize,
}

impl Full36lProof {
    pub fn size_breakdown(&self) -> Result<Full36lSizeBreakdown, ZkError> {
        fn ser<S: Serialize>(v: &S) -> usize {
            postcard::to_allocvec(v).map(|b| b.len()).unwrap_or(0)
        }
        Ok(Full36lSizeBreakdown {
            total_bytes: self.to_bytes()?.len(),
            commitments_bytes: ser(&self.pad_commitment)
                + ser(&self.c_adv_bytes)
                + ser(&self.c_late_bytes)
                + ser(&self.c_trace_bytes),
            stream1_fields_bytes: ser(&self.stream1_masked_fields) + 8,
            stream2_fields_bytes: ser(&self.stream2_masked_fields),
            masked_prefix_narg_bytes: self.masked_prefix_narg.len(),
            masked_auxiliary_bytes: ser(&self.masked_auxiliary),
            sigma_bytes: ser(&self.akita_zk_proof.sigma),
            completion_bytes: ser(&self.akita_zk_proof.completion),
        })
    }
}

// ============================================================================
// Stream 1 Symbolic Replay (`ShakeMaskedIo` — ZERO unconstrained scalars!)
// ============================================================================

fn s1_reduce<Io: Stream1Io>(
    io: &mut Io,
    mut goal: Sym,
    bits: usize,
    degree: usize,
) -> Result<(Vec<E>, Sym), ZkError> {
    let mut point = Vec::with_capacity(bits);
    for _ in 0..bits {
        let mut msg = [Sym::zero(), Sym::zero(), Sym::zero()];
        for slot in msg.iter_mut().take(degree) {
            *slot = io.next_field()?;
        }
        let r = io.coin();
        point.push(r);
        goal = sym_evaluate_sumcheck(&goal, &msg, r, degree);
    }
    Ok((point, goal))
}

fn s1_mix<const D: usize>(x: &[Sym; D], tag: E) -> Sym {
    if D == 1 {
        x[0].clone()
    } else {
        x[0].add_scaled(&x[1], tag)
    }
}

fn s1_siblings<const D: usize, Io: Stream1Io>(io: &mut Io) -> Result<[[Sym; D]; 2], ZkError> {
    let mut out = [
        std::array::from_fn(|_| Sym::zero()),
        std::array::from_fn(|_| Sym::zero()),
    ];
    for side in &mut out {
        for slot in side.iter_mut() {
            *slot = io.next_field()?;
        }
    }
    Ok(out)
}

fn s1_weighted<const D: usize, Io: Stream1Io>(
    io: &mut Io,
    checks: &mut AppCheckCollector,
    point: &[E],
    inherited: [Sym; 2],
    tag: E,
) -> Result<(Vec<E>, [[Sym; D]; 2]), ZkError> {
    let z = io.next_field()?;
    let t = io.coin();
    let mut a = sym_line(&inherited[0], &inherited[1], t);
    a.add_scaled_assign(&z, t * (t - E::one()));
    let mut b = E::one();
    let mut next = Vec::with_capacity(point.len() + 1);
    next.push(t);
    for &x in &point[1..] {
        let u = io.next_field()?;
        let z_r = io.next_field()?;
        let r = io.coin();
        (a, b) = sym_advance_gkr(x, r, &u, &z_r, &a, b);
        next.push(r);
    }
    let [l, r] = s1_siblings::<D, _>(io)?;
    if b.is_zero() {
        return Err(ZkError::InvalidRelation {
            reason: "weighted GKR denominator vanished",
        });
    }
    if D == 1 {
        checks.assert_mul(l[0].clone(), r[0].mul_pub(b), a);
    } else {
        let r_mix = r[0].add_scaled(&r[1], tag).mul_pub(b);
        checks.assert_sum_of_products(
            vec![(l[0].clone(), r[1].mul_pub(b)), (l[1].clone(), r_mix)],
            a,
        );
    }
    Ok((next, [l, r]))
}

fn s1_walk<Io: Stream1Io>(
    io: &mut Io,
    checks: &mut AppCheckCollector,
    layers: usize,
    mut point: Vec<E>,
    mut endpoints: [Sym; 2],
) -> Result<(Vec<E>, [Sym; 2]), ZkError> {
    for _ in 0..layers {
        let (mut r, [[l], [h]]) = s1_weighted::<1, _>(io, checks, &point, endpoints, E::zero())?;
        r.insert(0, io.coin());
        point = r;
        endpoints = [l, h];
    }
    Ok((point, endpoints))
}

struct S1End {
    x: Vec<E>,
    v: Sym,
}

struct S1MixedEnd {
    x: Vec<E>,
    difference: Sym,
    t: E,
}

fn s1_range_tree<Io: Stream1Io>(
    io: &mut Io,
    checks: &mut AppCheckCollector,
    pole: E,
    bits: usize,
) -> Result<([Sym; 2], S1End), ZkError> {
    let roots = [io.next_field()?, io.next_field()?];
    let r = io.coin();
    let (x, [l, h]) = s1_walk(io, checks, bits - 1, vec![r], roots.clone())?;
    let v = &Sym::constant(pole) - &sym_line(&l, &h, x[0]);
    Ok((roots, S1End { x, v }))
}

fn s1_count_tree<Io: Stream1Io>(
    io: &mut Io,
    checks: &mut AppCheckCollector,
    width: usize,
) -> Result<(Vec<Sym>, S1End), ZkError> {
    let roots = io.take_fields(64)?;
    let q = io.draw(6);
    let mut ends = [Sym::zero(), Sym::zero()];
    for (p, w) in roots.as_chunks::<2>().0.iter().zip(eq(&q[1..])) {
        ends[0].add_scaled_assign(&p[0], w);
        ends[1].add_scaled_assign(&p[1], w);
    }
    let (x, [l, h]) = s1_walk(io, checks, width, q, ends)?;
    let v = sym_line(&l, &h, x[0]);
    Ok((roots, S1End { x, v }))
}

/// Replay `gkr::fraction_tree` on Stream 1 (`ShakeMaskedIo`), emitting ONLY the exact
/// CUDA field sequence (`root[0..2]` + GKR walk) and returning `(root, MixedEnd)` so
/// Stream 2 closes the pole guard `inv_den * root[1] == 1` and `inv_den * root[0] == total`!
fn s1_fraction_tree<Io: Stream1Io>(
    io: &mut Io,
    checks: &mut AppCheckCollector,
    pole: E,
    bits: usize,
) -> Result<([Sym; 2], S1MixedEnd), ZkError> {
    let root = [io.next_field()?, io.next_field()?];
    let first = io.coin();
    let mut pair = s1_siblings::<2, _>(io)?;
    let r_mix = pair[1][0].add_scaled(&pair[1][1], first);
    checks.assert_sum_of_products(
        vec![
            (pair[0][0].clone(), pair[1][1].clone()),
            (pair[0][1].clone(), r_mix),
        ],
        s1_mix(&root, first),
    );
    let mut point = vec![io.coin()];
    for _ in 1..bits - 1 {
        let tag = io.coin();
        let inherited = [s1_mix(&pair[0], tag), s1_mix(&pair[1], tag)];
        (point, pair) = s1_weighted::<2, _>(io, checks, &point, inherited, tag)?;
        point.insert(0, io.coin());
    }
    let cross = [io.next_field()?, io.next_field()?];
    let t = io.coin();
    let inherited: [Sym; 2] = std::array::from_fn(|j| {
        let mut s = pair[j][1].clone();
        s.add_scaled_assign(&pair[j][0], t);
        s.add_scaled_assign(&cross[j], t * t);
        s
    });
    let (mut x, [[l], [h]]) = s1_weighted::<1, _>(io, checks, &point, inherited, E::zero())?;
    x.insert(0, io.coin());
    let difference = &Sym::constant(pole) - &sym_line(&l, &h, x[0]);
    Ok((root, S1MixedEnd { x, difference, t }))
}

fn column_labels_pub(r: &Registration, z: E, x: &[E]) -> [E; DB] {
    let lo = eq(&x[..9]);
    let hi = eq(&x[9..]);
    let scan = |v: &[E]| {
        let mut s = Vec::with_capacity(K + 1);
        s.push(E::zero());
        for &a in v {
            s.push(*s.last().unwrap() + a);
        }
        s
    };
    let a = scan(&lo);
    let b = scan(&hi);
    let prefix = |i: usize| {
        let (q, rem) = (i / K, i % K);
        if rem == 0 {
            b[q]
        } else {
            b[q] + hi[q] * a[rem]
        }
    };
    let mut out = [E::zero(); DB];
    let mut now = E::zero();
    let mut next = prefix(1);
    out[0] = scale(next, 4097);
    for &(end, v) in &r.mass {
        let left = prefix(end);
        let right = prefix((end + 1).min(GAP));
        out[0] += scale(z * (left - now) + (right - next), v);
        now = left;
        next = right;
    }
    let mut i = GAP;
    let mut run = r
        .runs
        .partition_point(|&(start, _)| start <= -(BELOW as i64))
        - 1;
    while i < CORE {
        let g = i as i64 - (GAP + BELOW) as i64;
        let (v, limit) = if g > 1 << 22 {
            let v = (g + 512) >> 10;
            (v, 1024 * v + 512)
        } else {
            while run + 1 < r.runs.len() && r.runs[run + 1].0 <= g {
                run += 1;
            }
            (
                r.runs[run].1,
                r.runs.get(run + 1).map_or((1 << 22) + 1, |a| a.0),
            )
        };
        let j = (i + (limit - g) as usize)
            .min(CORE)
            .min((i / DICT + 1) * DICT);
        out[i / DICT] += scale(z * (prefix(j - i / DICT * DICT) - prefix(i % DICT)), v);
        i = j;
    }
    out
}

fn s1_digit_end(f: &mut SymLinear, z: &[E; 2], end: S1End, tag: E, width: usize) {
    let u = end.x[width + 5];
    let left = E::one() - u;
    f.goal.add_scaled_assign(&end.v, tag);
    f.goal -= Sym::constant(tag * (left + u * z[1]));
    let factor = left * (z[0] - E::one()) - u;
    let col = eq(&end.x[..9]);
    let neg: Vec<E> = col
        .iter()
        .enumerate()
        .map(|(i, &v)| scale(v, -(i as i64)))
        .collect();
    let (p, m) = if width == 16 {
        (CNT, E::zero())
    } else {
        (CNT + 4, mark())
    };
    let t = eq(&end.x[9..19]);
    let low: Vec<_> = t
        .iter()
        .enumerate()
        .map(|(i, &x)| scale(x, -(((i * K) & ((1 << width) - 1)) as i64)))
        .collect();
    let a = f.grid(&t, &col);
    let b = f.grid(&low, &col);
    let c = f.grid(&t, &neg);
    for (j, zj) in eq(&end.x[19..width + 5]).into_iter().enumerate() {
        let key = (j * M) & ((1 << width) - 1);
        let w = tag * zj;
        f.signed(a, p + j, [w * (factor - left * (m + num(key as i64))); 4]);
        f.signed(b, p + j, [w * left; 4]);
        f.signed(c, p + j, [w * left; 4]);
    }
}

fn s1_slices_const(f: &mut SymLinear, x: &[E], coeff: &[E; 30]) {
    let col = eq(&x[..9]);
    let rows = eq(&x[9..14]);
    let mut time = vec![E::zero(); T];
    for (block, &v) in time.as_chunks_mut::<32>().0.iter_mut().zip(coeff) {
        for (c, &w) in block.iter_mut().zip(&rows) {
            *c = w * v;
        }
    }
    f.word(EXT, time, col);
}

fn s1_slices_alpha31(f: &mut SymLinear, alpha31: &Sym, x: &[E], coeff: &[E; 30]) {
    let col = eq(&x[..9]);
    let rows = eq(&x[9..14]);
    let mut time = vec![E::zero(); T];
    for (block, &v) in time.as_chunks_mut::<32>().0.iter_mut().zip(coeff) {
        for (c, &w) in block.iter_mut().zip(&rows) {
            *c = w * v;
        }
    }
    f.word_basis(BASIS_ALPHA31, alpha31, EXT, time, col);
}

fn transpose_tags_pub(tags: &[E]) -> [E; 56] {
    let mut w = [E::zero(); 56];
    w[..16].copy_from_slice(&tags[..16]);
    let mut set = |start: usize, idx: usize, wt: &[i64]| {
        for (i, &s) in wt.iter().enumerate() {
            w[start + i] = scale(tags[idx], s);
        }
    };
    set(16, 16, &[1, BASE, 1 << 32]);
    set(19, 17, &[1, BASE, 1 << 32, 1 << 48]);
    set(23, 18, &[1, 1024]);
    for i in 0..2 {
        set(25 + 4 * i, 19 + i, &[1, BASE, 1 << 32, 1 << 44]);
        for j in 0..2 {
            set(33 + i * 10 + 2 * j, 21 + i * 4 + j, &[1, 511]);
            set(37 + i * 10 + 3 * j, 23 + i * 4 + j, &[1, BASE, 1 << 20]);
        }
    }
    w
}

/// Complete captured symbolic state of Stream 1 (all 36 transformer layers, `7,716` masked fields)
/// ready to be closed against Stream 2's bound Advice `Sym`s with ZERO unconstrained scalars!
pub struct Stream1ReplayOut {
    pub pub_ctx: Stream1PublicCtx,
    // Ranges deferred checks (`combine(&v[..32])*combine(&w[..32]) == r0[0]*r0[1]*r1[0]*r1[1]`, `ones`)
    pub ranges_r0: [Sym; 2],
    pub ranges_r1: [Sym; 2],
    pub ranges_v: Vec<Sym>,
    pub ranges_w: Vec<Sym>,
    // Screen deferred check (`x * y == prod(pt_sc) * (cross*z + s_score + s_err) + sc_base_v`)
    pub sc_cross: Sym,
    pub sc_x: Sym,
    pub sc_y: Sym,
    pub sc_prod_pt: E,
    pub sc_base_v: Sym,
    pub sc_gained: Vec<E>,
    // Lookup deferred pole guards (`5` fraction trees) + column finish (`-rho * factor * kernel`)
    pub frac_roots: [[Sym; 2]; 5],
    pub col_finish_coeff: E, // `-finish_rho * column.factor`
    pub col_point: Vec<E>,
    pub col_values: Vec<Sym>,
    pub col_alpha31: Sym,
    // Matrix deferred (`d_log[0..4] = d * logical[0..4]`, `emb`, `exact`, `coarse`)
    pub mat_point: Vec<E>,
    pub mat_weights: [Sym; 4],
    pub mat_d: Sym,
    pub mat_logical: [Sym; 4],
    pub mat_coarse_w: [E; 5],
    // Rows deferred (`assert_sym_row_polynomial_with_dirs`)
    pub rows_x: [Sym; ROWS_TERMS],
    pub rows_ctx_base: [E; 15],
    pub rows_tests_k: Vec<E>,
    pub rows_final_claim: Sym,
    // Linear deferred (`value * total_weight == prod(pt_lin) * f.goal + lin_base_target`)
    pub lin_point: Vec<E>,
    pub lin_prod_pt: E,
    pub lin_base_target: Sym,
    pub lin_value: Sym,
    pub lin_goal_stream1: Sym,
    pub lin_basis_weights: [E; LINEAR_BASIS_LEN],
    pub lin_rotary_weight: E,
    // Final Akita high coins (`high[0..10]`)
    pub high_coins: Vec<E>,
}

/// Replay the ENTIRE 36-layer Qwen3-4B CUDA IOP on Stream 1 (`ShakeMaskedIo` or `CountingShakeIo`)
/// in exact bit-for-bit transcript order matching `src/lib.rs::lane` and `device/main.cu`!
///
/// Consumes EXACTLY `7,716` masked `E` fields + `2` PoW nonces + `1` mid-IOP `cm_late` (256 B).
pub fn replay_stream1_36l<Io: Stream1Io>(
    io: &mut Io,
    checks: &mut AppCheckCollector,
    r: &Registration,
) -> Result<Stream1ReplayOut, ZkError> {
    let mut f = SymLinear::start();

    // ========================================================================
    // Stage 1: `ranges::Ranges::read`
    // ========================================================================
    let z_vec = io.guarded(true)?;
    let z_ranges = [z_vec[0], z_vec[1]];
    let (r0, end0) = s1_range_tree(io, checks, z_ranges[0], 30)?;
    let (r1, end1) = s1_range_tree(io, checks, z_ranges[0], 30)?;
    let (v_cnt, c_end) = s1_count_tree(io, checks, 16)?;
    let (w_cnt, d_end) = s1_count_tree(io, checks, 20)?;
    let tag_r = io.draw(4);
    s1_digit_end(&mut f, &z_ranges, c_end, tag_r[0], 16);
    s1_digit_end(&mut f, &z_ranges, d_end, tag_r[1], 20);

    let mut w_plane = Vec::with_capacity(WORDS);
    let mut w_time: [Vec<E>; 2] = Default::default();
    let mut w_lane: [Vec<E>; 2] = Default::default();
    let w_end1_col_pt = end1.x[..9].to_vec();
    for (j, end) in [end0, end1].into_iter().enumerate() {
        f.goal.add_scaled_assign(&end.v, tag_r[2 + j]);
        w_lane[j] = eq(&end.x[..9]);
        w_time[j] = eq(&end.x[9..19]);
        w_plane.extend(scaled_pub(&eq(&end.x[19..]), tag_r[2 + j]));
    }
    f.goal -= Sym::constant(mark() * sum_pub(&w_plane[WIDE..]));
    let r_grid = f.grid(&w_time[0], &w_lane[0]);
    for p in (0..AUX).chain(HEAD..CNT).chain(BAND..BAND + STRIPS) {
        f.unsigned(r_grid, p, [w_plane[p]; 4]);
    }
    let ext_off = (2 * NEG + 3 * POS) / K;
    let mut a_ext = vec![E::zero(); T];
    for j in ext_off..ext_off + POS / K {
        let u = w_plane[EXT] * w_time[0][j];
        a_ext[j] -= u;
        a_ext[j - POS / K] -= u;
        f.goal -= Sym::constant(scale(u, 1023));
    }
    f.word(EXT, a_ext, w_lane[0].clone());

    // ========================================================================
    // Stage 2: `prefix::Prefix::read`
    // ========================================================================
    let p_seed = io.draw(20);
    let (p_z, p_b, p_g) = (p_seed[0], p_seed[1], p_seed[2]);
    let p_axis = eq(&p_seed[3..13]);
    let p_stage = eq(&p_seed[13..]);
    let p_total = io.next_field()?;
    let (p_pt, p_v) = s1_reduce(io, p_total.clone(), 29, 2)?;
    let p_state = io.next_field()?;
    let p_y = io.next_field()?;
    checks.assert_mul(p_state.clone(), p_y.clone(), p_v);
    let p_rho = io.coin();
    let p_time = eq(&p_pt[9..19]);
    let p_level = eq(&p_pt[22..]);
    let mut pq = p_pt[..9].to_vec();
    pq.extend_from_slice(&p_pt[19..22]);
    let mut p_channel = eq(&pq);
    p_channel.truncate(H);
    let mut p_suffix = p_level[..ST].to_vec();
    for i in (0..ST - 1).rev() {
        p_suffix[i] = p_suffix[i] + p_suffix[i + 1];
    }
    f.goal.add_scaled_assign(&p_y, p_rho);
    f.goal -= &p_total;

    // ========================================================================
    // Stage 3: `screen::Exact::read`
    // ========================================================================
    let sc_v = io.draw(512 + T);
    let sc_row = io.draw(T);
    let sc_u = io.coin();
    let sc_cross = io.next_field()?;
    let sc_z = io.coin();
    // Run the 22-round screen sumcheck from `0` (exact linearity: `v = prod(pt) * gate + base_v`!)
    let (sc_pt, sc_base_v) = s1_reduce(io, Sym::zero(), 22, 2)?;
    let sc_prod_pt = sc_pt.iter().copied().fold(E::one(), |a, b| a * b);
    let sc_x = io.next_field()?;
    let sc_y = io.next_field()?;
    let sc_rho_vec = io.draw(2);
    let sc_rho = [sc_rho_vec[0], sc_rho_vec[1]];
    let mut sc_col = eq(&sc_pt[..12]);
    sc_col.truncate(H);
    let sc_weights = eq(&sc_pt[12..]);
    let mut sc_mass = E::zero();
    let mut sc_cost = E::zero();
    for (i, part) in r.radius[..V].chunks(K).enumerate() {
        let v = w_plane[OUT + i];
        let lane = &w_lane[1][..part.len()];
        sc_mass += v * sum_pub(lane);
        sc_cost += v * lane
            .iter()
            .zip(part)
            .fold(E::zero(), |s, (&u, &m)| s + scale(u, m));
    }
    f.goal.add_scaled_assign(&sc_x, sc_rho[0]);
    f.goal.add_scaled_assign(&sc_y, sc_rho[1]);
    let sc_gained: Vec<E> = sc_col
        .iter()
        .zip(&r.gain)
        .map(|(&c, &g)| scale(c, g))
        .collect();
    // Note: `gain`, `query`, and `e.time` (all masked by hidden `active[t]`) are folded into
    // `Linear::finish` via Stream 2's bound `(dot_gain, dot_query, dot_etime)`!

    // ========================================================================
    // Stage 4: `lookup::Lookup::read` + `Column` + 5 `fraction_tree`s
    // ========================================================================
    let o_q = io.draw(T + 2 * A);
    let o_other = io.take_fields(3)?;
    let o_z = io.coin();
    // Mid-IOP hiding commitment `cm_late` (256 B) absorbed RIGHT HERE!
    io.absorb_cm_late()?;
    let o_total = io.next_field()?;
    let o_poles = io.guarded(false)?[0];

    // `Column::begin`
    let col_eta = io.coin();
    let (col_point, col_goal) = s1_reduce(io, o_total.clone(), 18, 2)?;
    let col_values = io.take_fields(8 * DB)?;
    let mut col_alpha = Vec::with_capacity(DB);
    for chunk in col_values.as_chunks::<8>().0 {
        let limb = |j: usize| {
            let mut acc = Sym::zero();
            for k in (0..4).rev() {
                acc = acc.scale_i64(BASE);
                acc += &chunk[4 * j + k];
                acc += Sym::num(32768);
            }
            acc
        };
        let mut a = -limb(0);
        a.add_scaled_assign(&limb(1), -mark());
        col_alpha.push(a);
    }
    let col_lbl = column_labels_pub(r, o_z, &col_point);
    let mut col_claim = -col_goal;
    col_claim -= &sym_dot(&col_lbl, &col_alpha);
    let col_theta = corner(&col_point);
    let col_active = !col_theta.is_zero();
    let col_unit = if col_active { col_theta } else { E::one() };
    let col_factor = col_eta * col_unit;

    // 5 `fraction_tree`s (exact Stream 1 transcript!)
    let mut frac_roots = Vec::with_capacity(5);
    let mut frac_ends = Vec::with_capacity(5);
    for k in [28, 28, 28, 27, 25] {
        let (rt, end) = s1_fraction_tree(io, checks, o_poles, k)?;
        frac_roots.push(rt);
        frac_ends.push(end);
    }
    let frac_roots_arr: [[Sym; 2]; 5] = frac_roots.try_into().unwrap();

    let mut o_gates = Vec::with_capacity(2);
    let mut o_triangle = Vec::with_capacity(4);
    let mut o_heads_raw = Vec::with_capacity(A);
    let mut o_diag = Vec::new();
    let mut o_diag_entries = Vec::new();
    let col_unit_inv = col_unit.inverse().ok_or(ZkError::InvalidRelation {
        reason: "column unit inverse",
    })?;
    for (i, end) in frac_ends.into_iter().enumerate() {
        let g = io.coin();
        let w = -(g * end.t);
        f.goal.add_scaled_assign(&end.difference, g);
        let x = &end.x;
        if i == 4 {
            // `column.sites`
            let (q, h) = x.split_at(18);
            let mask = eq(h);
            let tags = &mask[91..91 + DB];
            let center = (GAP + BELOW) as i64;
            let mut key = tags[0] * (E::one() - q[17]) * (mark() + num(center));
            let index18 = bit_index(q);
            for (idx_t, &v) in tags[..31].iter().enumerate() {
                key += v * (index18 + num((idx_t * DICT) as i64 - center));
            }
            let last = tags[31];
            let fixed = q[15..].iter().fold(last, |acc, &d| acc * (E::one() - d));
            key += fixed * (bit_index(&q[..15]) + num((31 * DICT) as i64 - center));
            let eq_q = eq_at(q, &col_point);
            let weight = sym_dot(tags, &col_alpha);
            f.goal -= Sym::constant(g * key);
            f.goal
                .add_scaled_assign(&weight, -(w * eq_q * col_unit_inv));
            let mut co = [E::zero(); 30];
            let upper = eq(&q[14..]);
            for j in 0..13 {
                let v = g * last * upper[j + 2];
                f.goal += Sym::constant(scale(v, BELOW as i64 + 1));
                co[j] = -v;
                co[13 + j] = scale(-v, BASE);
            }
            let v = g * last * upper[15];
            f.goal -= Sym::constant(scale(v, 4100 * 1024 - 512));
            co[26] = scale(v, 1024);
            co[27] = scale(co[26], BASE);
            co[28] = v;
            s1_slices_const(&mut f, q, &co);
        }
        let w = if col_active { w } else { E::zero() };
        let h = eq(&x[19..]);
        let (first, count, skip) = [
            (0, 0, 0),
            (0, 340, 172),
            (340, 512, 0),
            (852, 256, 0),
            (1108, 44, 0),
        ][i];
        if i < 2 {
            let col = eq(&x[..9]);
            let time = eq(&x[9..19]);
            let tiles = h[..if i == 0 { 512 } else { 172 }].to_vec();
            f.goal -= Sym::constant(w * sum_pub(&tiles));
            o_gates.push(crate::lookup::Gate {
                time,
                col,
                beta: [g, w * o_z],
                tiles,
            });
        }
        if count != 0 {
            let k = eq(&x[..10]);
            let u = eq(&x[10..19]);
            let mut left = E::zero();
            let mut right = E::zero();
            let mut time = vec![E::zero(); T];
            for j in 0..T {
                left += k[j];
                time[j] = if j < T / 2 {
                    u[T / 2 - 1 - j] * right
                } else {
                    u[j - T / 2] * left
                };
                right += k[T - 1 - j];
            }
            let labels = &h[skip..skip + count];
            // `shift`
            let mut col_s = vec![E::zero(); 3 * K];
            for (j, &v) in labels.iter().enumerate() {
                col_s[first + j] = g * v;
            }
            f.goal -= Sym::constant(sum_pub(&time) * sum_pub(&col_s) * (mark() - num(1 << 31)));
            for (b, cw) in col_s.as_chunks::<K>().0.iter().enumerate() {
                f.word(ATT + b, time.clone(), cw.to_vec());
                f.word(ATT + 3 + b, time.clone(), scaled_pub(cw, num(BASE)));
            }
            let slab = o_triangle.len();
            o_triangle.push(crate::lookup::Causal {
                key: k,
                query: (0..T)
                    .map(|t| u[if t < T / 2 { T / 2 - 1 - t } else { t - T / 2 }])
                    .collect(),
                diagonal: vec![E::zero(); T],
            });
            for &s in labels {
                o_heads_raw.push((slab, -g * s, w * s));
            }
        }
        if i == 4 {
            let mut t = eq(&x[..9]);
            t.resize(T, E::zero());
            let row = eq(&x[9..19]);
            let labels: Vec<_> = (0..A).map(|k| row[k % T] * h[44 + k / T]).collect();
            o_diag_entries = labels.iter().map(|&v| (-g * v, w * v)).collect();
            let mut col_s = vec![E::zero(); 3 * K];
            for (j, &v) in labels.iter().enumerate() {
                col_s[j] = g * v;
            }
            f.goal -= Sym::constant(sum_pub(&t) * sum_pub(&col_s) * (mark() - num(1 << 31)));
            for (b, cw) in col_s.as_chunks::<K>().0.iter().enumerate() {
                f.word(ATT + b, t.clone(), cw.to_vec());
                f.word(ATT + 3 + b, t.clone(), scaled_pub(cw, num(BASE)));
            }
            o_diag = t;
        }
    }
    let finish_rho = io.coin();
    // `column.finish` (kernel term `-finish_rho * col_factor * kernel` added once Stream 2 closes totals!)
    f.goal.add_scaled_assign(&col_claim, finish_rho);
    let col_finish_coeff = -(finish_rho * col_factor);
    let v_a31 = finish_rho * corner(&col_point[14..]) * o_z;
    f.goal
        .add_scaled_assign(&col_alpha[31], -scale(v_a31, 4100));
    let mut co_a31 = [E::zero(); 30];
    co_a31[26] = v_a31;
    co_a31[27] = scale(v_a31, BASE);
    s1_slices_alpha31(&mut f, &col_alpha[31], &col_point, &co_a31);

    let o_coeff = io.coin();
    let o_eta = o_coeff * o_z * o_z;
    f.goal.add_scaled_assign(&o_total, o_coeff);
    f.goal.add_scaled_assign(&o_other[0], -o_coeff);
    f.goal.add_scaled_assign(&o_other[1], -(o_coeff * o_z));
    f.goal
        .add_scaled_assign(&o_other[2], -(o_coeff * o_z * o_z * o_z));
    f.goal.add_scaled_assign(&p_state, -o_eta);
    // `masses`
    {
        let mut current = vec![E::zero(); 3 * K];
        let mut prev = current.clone();
        for j in 0..A {
            current[j] = -o_eta * o_q[T + 2 * j];
            prev[j] = o_eta * o_q[T + 2 * j + 1];
        }
        let t = &o_q[..T];
        f.goal += Sym::constant(
            sum_pub(t) * (scale(sum_pub(&current), MASS) - scale(sum_pub(&prev), MASS + 1)),
        );
        for b in 0..3 {
            f.word(ATT + 6 + b, t.to_vec(), current[b * K..][..K].to_vec());
            f.word(ATT + 9 + b, t.to_vec(), prev[b * K..][..K].to_vec());
        }
    }
    let projections = |v: &[E]| (sum_pub(v), o_z * dot(v, &o_q[..T]));
    let (ds, dt) = projections(&o_diag);
    let mut paths = Vec::with_capacity(o_triangle.len());
    for tri in &o_triangle {
        let rows = tri.row_sums();
        let (s, t) = projections(&rows);
        let mut col = tri.suffix(&p_time);
        for j in 0..T {
            col[j] -= p_time[j] * rows[j];
        }
        paths.push((s, t, f.profile(col)));
    }
    let baseline = f.profile(p_time.clone());
    let o_heads: Vec<crate::lookup::ReadHead> = o_heads_raw
        .into_iter()
        .zip(o_diag_entries)
        .enumerate()
        .map(|(h, ((slab, key, a), (diag_w, b)))| {
            let v = o_q[T + 2 * h] + o_z * o_q[T + 2 * h + 1];
            let (s, t, path) = paths[slab];
            f.goal -= Sym::constant(a * (s + v * t) + b * (ds + v * dt));
            let u = scale(p_suffix[2 * (h / 32) + 1], 64);
            crate::lookup::ReadHead {
                slab,
                key,
                diag: diag_w,
                value: [(path, o_z * a * u), (baseline, scale(-o_eta * u, MASS))],
            }
        })
        .collect();

    // ========================================================================
    // Stage 5: `moments::read`
    // ========================================================================
    {
        let grid = f.grid(&w_time[1], &w_lane[1]);
        for j in 0..12 * L {
            f.goal -= Sym::constant(scale(w_plane[REM + j], 32768));
            f.signed(grid, Y + j, [scale(w_plane[REM + j], -BASE); 4]);
        }
        let m_tag = io.draw(7 * NY);
        let m_clock = io.draw(T);
        let mv = io.take_fields(3)?;
        f.goal -= &mv[1];
        let mz = io.coin();
        let mut init_goal = mv[0].clone();
        init_goal.add_scaled_assign(&mv[1], mz);
        init_goal.add_scaled_assign(&mv[2], mz * mz);
        let (mp, mk) = s1_reduce(io, init_goal, 28, 2)?;
        let mx = [io.next_field()?, io.next_field()?];
        checks.assert_mul(mx[0].clone(), mx[1].clone(), mk);
        let mmix_v = io.draw(2);
        let mmix = [mmix_v[0], mmix_v[1]];
        f.goal.add_scaled_assign(&mx[0], mmix[0]);
        f.goal.add_scaled_assign(&mx[1], mmix[1]);
        let m_lane = eq(&mp[..9]);
        let m_time = eq(&mp[9..19]);
        let m_plane = eq(&mp[19..]);
        let m_weight = |j: usize, k: usize| m_plane[NQ + 3 * k + j / K] * m_lane[j % K];
        let m_right = |j: usize, k: usize| mmix[1] * m_weight(j, k);

        // `moments::rows`
        let clock = times_pub(&m_time, &m_clock);
        let cs = sum_pub(&m_clock);
        let ct = sum_pub(&clock);
        for p in 0..3 {
            let a = &w_plane[RHEAD + p..];
            let (i, j, k) = (a[0], a[3], a[6]);
            let h = scale(i, 128) - scale(j, 64);
            let limb = [
                h,
                scale(h, BASE),
                h,
                scale(h, BASE),
                -scale(i, BASE),
                -scale(j, BASE),
                E::zero(),
                -k,
                scale(j - i, 65535) + k + k,
                E::zero(),
                scale(i, 65537) - j + k,
                E::zero(),
            ];
            let mut constant = vec![vec![E::zero(); K]; 12];
            let mut timed = constant.clone();
            let mut mask = vec![E::zero(); K];
            for (idx, v) in mask.iter_mut().enumerate() {
                let b = p * K + idx;
                if b >= NY {
                    break;
                }
                *v = w_lane[1][idx];
                let t = &m_tag[7 * b..];
                let x: [E; 7] = std::array::from_fn(|l| mmix[0] * mz * m_weight(b, l));
                let y: [E; 7] = std::array::from_fn(|l| m_right(b, l));
                f.goal += Sym::constant(cs * (scale(t[1], 32768) + scale(t[6], BASE)));
                let m = -y[1] * t[6];
                let hh = x[0] + scale(x[3], 64);
                let aa = hh + x[6];
                let g = y[0] * t[0] - scale(y[2] * t[5], 64);
                let z0 = E::zero();
                let u = [
                    aa,
                    scale(aa, BASE),
                    hh,
                    scale(hh, BASE),
                    z0,
                    z0,
                    x[4] + x[4],
                    x[3],
                    x[1],
                    z0,
                    x[2] - x[4],
                    x[5],
                ];
                let w = [
                    g,
                    scale(g, BASE),
                    g,
                    scale(g, BASE),
                    z0,
                    z0,
                    m + m + y[2] * t[4],
                    z0,
                    z0,
                    y[1] * t[1],
                    y[1] * t[3] + y[2] * t[2] - m,
                    z0,
                ];
                for jj in 0..12 {
                    constant[jj][idx] = u[jj];
                    timed[jj][idx] = w[jj];
                }
                f.goal -= Sym::constant(
                    x[1] + x[4] - scale(x[6], 4295)
                        + ct * (m
                            + y[2] * (scale(t[6], BASE) - t[2] - t[3])
                            + (y[3] + y[4]) * t[6]
                            + y[5] * (t[5] - t[6])
                            + scale(y[6] * t[0], 4)),
                );
            }
            f.goal -= Sym::constant(sum_pub(&mask) * (scale(j, BASE) - scale(i, 65537) - k));
            for (ii, (x, y)) in constant.into_iter().zip(timed).enumerate() {
                let dst = HEAD + 3 * ii + p;
                f.word(dst, w_time[1].clone(), scaled_pub(&mask, limb[ii]));
                f.word(dst, m_time.clone(), x);
                f.word(dst, clock.clone(), y);
            }
        }
        // `moments::lanes`
        let half = num(HALF);
        let inv = num(BASE).inverse().unwrap();
        let tu = times_pub(&m_time, &w_time[1]);
        let tv = times_pub(&m_time, &w_time[0]);
        f.rotary = [w_time[1].clone(), tv.clone()];
        let su = sum_pub(&tu);
        let sv = sum_pub(&tv);
        let u0 = f.grid(&w_time[1], &w_lane[1]);
        let v0 = f.grid(&w_time[0], &w_lane[0]);
        let u1 = f.grid(&tu, &w_lane[1]);
        let v1 = f.grid(&tv, &w_lane[0]);
        f.rotary_lanes = [w_lane[1].clone(), w_lane[0].clone()];
        let sums =
            |i: usize| std::array::from_fn::<_, 4, _>(|b| sum_pub(&w_lane[i][b * 128..][..128]));
        let (cu, cv) = (sums(1), sums(0));
        for p in 0..L * 10 {
            let layer = p / 10;
            let mut g = [E::zero(); 4];
            let (mut h, mut low, mut high) = (g, g, g);
            let mut labels = [g; 2];
            let u = w_plane[LOW + p];
            let v = w_plane[AUX + p];
            f.goal += Sym::constant(half * u);
            for a in 0..4 {
                let j = 4 * p + a;
                let s = m_right(j, 2);
                let d = m_right(j, 3);
                let step = m_right(j, 4);
                let zz = m_right(j, 5);
                f.goal -= Sym::constant(
                    su * u * cu[a] * (s * (half + num(BASE)) + d * half - zz)
                        + sv * v * cv[a] * zz * half,
                );
                g[a] = -s * v;
                h[a] = (-s + inv * (zz - d - step)) * u;
                low[a] = -d * u;
                high[a] = -zz * v;
                let gain = 1 << r.exp[48 * layer + 4 * (p % 10) + a];
                labels[0][a] = scale(u, gain);
                labels[1][a] = scale(-g[a], gain);
            }
            f.rotary_tags.push(labels);
            f.unsigned(u0, AUX + p, [u; 4]);
            f.unsigned(v0, AUX + p, [v; 4]);
            f.unsigned(v1, AUX + p, g);
            f.unsigned(u1, AUX + p, h);
            f.signed(u1, ROT + p, low);
            f.signed(v1, ROT + p, high);
        }
        // `moments::energy`
        let suffix: Vec<_> = o_triangle
            .iter()
            .map(|x| f.profile(x.suffix(&m_time)))
            .collect();
        let diagonal = f.profile(times_pub(&m_time, &o_diag));
        f.band_lanes[0] = m_lane.clone();
        let mg = f.grid(&m_time, &m_lane);
        let mt = f.grid(&clock, &m_lane);
        for b in 0..10 * L {
            let (l, j) = if b < NQ {
                (b / 8, b % 8)
            } else {
                ((b - NQ) / 2, 8 + b % 2)
            };
            let plane = 10 * l + j;
            let k = m_plane[b];
            let y = Y + 12 * l + j;
            f.signed(mg, y, [mmix[0] * k; 4]);
            let coef = mmix[1] * mz * k;
            let channels = std::array::from_fn(|i| {
                let h = 4 * j + i;
                scale(
                    coef * m_tag[7 * (40 * l + h)],
                    -(128i64 << (2 * r.exp[l * 48 + h])),
                )
            });
            f.signed(mt, y, channels);
            if b < NQ {
                f.signed(mg, ROT + plane, [mmix[0] * mz * k; 4]);
                for head in 0..4 {
                    let h = &o_heads[4 * b + head];
                    let w = mmix[1] * k;
                    f.band(
                        ROT + 10 * l + 8 + j / 4,
                        j % 4,
                        (0, head),
                        [(suffix[h.slab], w * h.key), (diagonal, w * h.diag)],
                    );
                }
            }
        }
    }

    // ========================================================================
    // Stage 6: `matrix::Reads::check`
    // ========================================================================
    let mat_total = io.next_field()?;
    f.goal -= &mat_total;
    let (mat_row_pt, mt) = s1_reduce(io, mat_total, 9, 3)?;
    let (mat_active_pt, mc) = s1_reduce(io, mt, 10, 2)?;
    let mat_d = io.next_field()?;
    let mat_lambda = io.coin();
    let mut col_init = mc;
    col_init.add_scaled_assign(&mat_d, mat_lambda);
    let (mat_col_pt, mat_goal) = s1_reduce(io, col_init, 21, 2)?;
    let mat_weights: [Sym; 4] = [
        io.next_field()?,
        io.next_field()?,
        io.next_field()?,
        io.next_field()?,
    ];
    let mat_gamma = io.coin();
    f.goal.add_scaled_assign(&mat_goal, mat_gamma);

    let mat_lane = eq(&mat_col_pt[..9]);
    let mat_high = eq(&mat_col_pt[9..]);
    let mat_ar = eq(&mat_row_pt);
    let mat_mask = eq(&mat_active_pt);
    let mut mat_logical = mat_weights.clone();
    for &(k, delta) in &r.edits {
        let tile = k / TILE;
        mat_logical[tile / SEG] += Sym::constant(scale(
            mat_ar[k / K % K] * mat_lane[k % K] * mat_high[tile % SEG],
            delta,
        ));
    }
    let known = |src: &[E]| {
        src.as_chunks::<K>()
            .0
            .iter()
            .map(|v| dot(v, &mat_lane))
            .collect::<Vec<_>>()
    };
    let mat_last = mat_mask[1023];
    let mat_exact = known(&sc_col);
    let mat_prefix = known(&p_channel);

    let mut mat_coarse_w = [E::zero(); 5];
    let q_mat = dot(&mat_ar, &w_lane[1]) * mat_last;
    for b in 0..EMB {
        let n = K.min(V - b * K);
        let mass = if n == K {
            q_mat
        } else {
            mat_last * dot(&mat_ar[..n], &w_lane[1][..n])
        };
        let tag = mass * w_plane[OUT + b];
        for (k, slot) in mat_coarse_w.iter_mut().enumerate() {
            *slot += tag * mat_gamma * mat_high[(5 * b + k) % SEG];
        }
    }
    // Note: `COARSE + 0..5` grid uses `e.time` (depends on hidden `active`), folded in `finish`
    // via Stream 2's `dot_etime * mat_logical[0]`!

    let rem_grid = f.grid(&w_time[1], &mat_lane);
    let slabs: Vec<_> = o_gates
        .iter()
        .map(|g| {
            let scaled: Vec<_> = g.time.iter().zip(&p_time).map(|(&a, &b)| a * b).collect();
            let x = dot(&mat_ar, &g.col);
            (
                f.grid(&g.time, &mat_lane),
                f.grid(&scaled, &mat_lane),
                mat_last * x * g.beta[0],
                x * g.beta[1],
                g.time.clone(),
                scaled,
            )
        })
        .collect();
    f.band_lanes[1] = mat_ar.clone();

    let fixed_sym = |data: &[E], left: usize, tag: E| -> Sym {
        let mut out = Sym::zero();
        for (k, &v) in data.iter().enumerate() {
            let tile = left + k;
            out.add_scaled_assign(
                &mat_logical[tile / SEG],
                mat_gamma * mat_high[tile % SEG] * v * tag,
            );
        }
        out
    };

    let mut mat_edit_rem_w = vec![[[E::zero(); 5]; L]; 4];
    let mut mat_edit_gate_w = vec![[[[E::zero(); 5]; 2]; L]; 4];
    let mut mat_edit_up_w = vec![[[[E::zero(); 5]; 2]; L]; 4];

    for l in 0..L {
        let base = MD + l * STRIP;
        let mut inputs = [[E::zero(); 5]; 4];
        for k in 0..12 {
            let tag = w_plane[REM + 12 * l + k] * q_mat;
            for ch in 0..5 {
                let tile = base + 5 * k + ch;
                let seg = tile / SEG;
                inputs[seg][ch] += tag * mat_gamma * mat_high[tile % SEG];
            }
        }
        for (seg, w5) in inputs.iter().enumerate() {
            mat_edit_rem_w[seg][l] = *w5;
            if w5.iter().any(|x| !x.is_zero()) {
                for (i, &v) in w5.iter().enumerate() {
                    f.signed_basis(BASIS_MAT_LOG0 + seg, rem_grid, 5 * (2 * l) + i, [v; 4]);
                }
            }
        }
        let mut b = l * 19;
        while b < (l + 1) * 19 {
            let end = if b < 512 {
                512.min((l + 1) * 19)
            } else {
                (l + 1) * 19
            };
            let slab_idx = b / 512;
            let mut gate = [[E::zero(); 5]; 4];
            let mut up = [[E::zero(); 5]; 4];
            let (first_g, second_g, g_coeff, u_coeff, _, _) = &slabs[slab_idx];
            for (j, &z) in mat_mask.iter().enumerate().take(end).skip(b) {
                let v = o_gates[slab_idx].tiles[j % 512];
                let i = base + 5 * (j % 19);
                for ch in 0..5 {
                    let tg = i + GM + ch;
                    gate[tg / SEG][ch] += v * *g_coeff * mat_gamma * mat_high[tg % SEG];
                    let tu = i + UM + ch;
                    up[tu / SEG][ch] +=
                        z * v * *u_coeff * p_suffix[2 * l + 2] * mat_gamma * mat_high[tu % SEG];
                }
                f.goal -= &fixed_sym(&mat_prefix, i + DM, z * mat_lambda);
            }
            for seg in 0..4 {
                for ch in 0..5 {
                    mat_edit_gate_w[seg][l][slab_idx][ch] += gate[seg][ch];
                    mat_edit_up_w[seg][l][slab_idx][ch] += up[seg][ch];
                }
                if gate[seg].iter().any(|x| !x.is_zero()) {
                    for (i, &v) in gate[seg].iter().enumerate() {
                        f.signed_basis(BASIS_MAT_LOG0 + seg, *first_g, 5 * (2 * l + 1) + i, [v; 4]);
                    }
                }
                if up[seg].iter().any(|x| !x.is_zero()) {
                    for (i, &v) in up[seg].iter().enumerate() {
                        f.signed_basis(
                            BASIS_MAT_DLOG0 + seg,
                            *second_g,
                            5 * (2 * l + 1) + i,
                            [v; 4],
                        );
                    }
                }
            }
            b = end;
        }
        for j in 0..8 {
            let h = l * 8 + j;
            let z = mat_mask[NF + h];
            f.goal -= &fixed_sym(&mat_prefix, base + OM + 5 * j, z * mat_lambda);
            let v_pub = scale(
                mat_gamma * mat_high[SEG - 1] * mat_lane[K - 1] * z,
                1 << r.exp[l * 48 + 40 + j],
            );
            for k in 0..4 {
                let w_band = o_heads[4 * h + k].value.map(|(i, wt)| (i, wt * v_pub));
                f.band_basis(BASIS_MAT_D, Y + 12 * l + 10 + j / 4, j % 4, (1, k), w_band);
            }
        }
    }
    let mut mat_point = mat_col_pt[..9].to_vec();
    mat_point.extend(&mat_row_pt);
    mat_point.extend_from_slice(&mat_col_pt[9..]);

    // ========================================================================
    // Stage 7: `rows::read`
    // ========================================================================
    let rows_tests = io.draw(41);
    let rows_total = io.next_field()?;
    f.goal += &rows_total;
    let (rows_pt, rows_final_claim) = s1_reduce(io, rows_total, 17, 3)?;
    let rows_x_vec = io.take_fields(ROWS_TERMS)?;
    let rows_x: [Sym; ROWS_TERMS] = rows_x_vec.try_into().unwrap();
    let rows_tags = io.draw(ROWS_TERMS);

    let rows_time = eq(&rows_pt[..10]);
    let rows_stage = eq(&rows_pt[10..]);
    let live_st = sum_pub(&rows_stage[..ST]);
    let rt = &w_time[1];
    let tr = dot(rt, &rows_time);
    let overlap = rt
        .iter()
        .zip(&rows_time)
        .zip(&p_time)
        .fold(E::zero(), |s, ((&u, &v), &w)| s + u * v * w);
    let mut rows_ctx_base = [E::zero(); 15];
    rows_ctx_base[0] = live_st;
    rows_ctx_base[4] = tr * live_st;
    rows_ctx_base[5] = tr * live_st;
    rows_ctx_base[9] = p_b * dot(&rows_time, &p_axis) * dot(&rows_stage[..ST], &p_stage[..ST]);
    rows_ctx_base[10] = dot(&rows_time, &p_time) * dot(&rows_stage[..ST], &p_level[..ST]);
    rows_ctx_base[11] = eq_at(&rows_tests[..17], &rows_pt);
    rows_ctx_base[14] = live_st;
    let scale_plane = |i: usize| w_plane[WIDE + i] + w_plane[WIDE + 365 + i];
    let energy = |s: usize| {
        if s & 1 == 0 {
            ((H as i64) << 20, 2686977279i64)
        } else {
            ((H as i64) << 16, 168428799i64)
        }
    };
    let read_ch: Vec<E> = p_channel
        .as_chunks::<K>()
        .0
        .iter()
        .map(|col| dot(col, &w_lane[1]))
        .collect();
    for (s, &layer) in rows_stage[..ST].iter().enumerate() {
        let coeff = std::array::from_fn::<_, 5, _>(|i| scale_plane(5 * s + i));
        let below = sum_pub(&w_plane[WIDE + 365 + 5 * s..][..5]);
        rows_ctx_base[6] += layer * tr * sum_pub(&coeff);
        rows_ctx_base[7] += layer * overlap * p_rho * p_level[s] * dot(&coeff, &read_ch);
        rows_ctx_base[8] += layer * tr * below;
        let (target, cap) = energy(s);
        rows_ctx_base[12] += scale(layer, target);
        rows_ctx_base[13] += scale(layer, cap);
        f.goal -= Sym::constant(scale(below, RAD));
    }
    f.goal += &sym_dot(&rows_tags, &rows_x);
    let r_lane_g = f.grid(&rows_time, &w_lane[1]);
    let r_ch_g: Vec<_> = p_channel
        .as_chunks::<K>()
        .0
        .iter()
        .map(|v| f.grid(&rows_time, v))
        .collect();
    for (s, &layer) in rows_stage[..ST].iter().enumerate() {
        for (k, &id) in r_ch_g.iter().enumerate() {
            let i = 5 * s + k;
            let lambda = layer * scale_plane(i);
            f.signed(id, i, [rows_tags[29] * layer; 4]);
            f.signed(r_lane_g, i, [rows_tags[30] * lambda; 4]);
            f.unsigned(r_lane_g, 365 + i, [rows_tags[31] * lambda; 4]);
        }
    }
    for (i, w) in transpose_tags_pub(&rows_tags)
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
    {
        let mut c = vec![E::zero(); K];
        for (v, &tag) in c.as_chunks_mut::<128>().0.iter_mut().zip(w) {
            for (z, &l) in v.iter_mut().zip(&rows_stage[..ST]) {
                *z = l * tag;
            }
        }
        f.word(BAND + i, rows_time.clone(), c);
    }

    // ========================================================================
    // Stage 8: `linear::Linear::finish` (30-round sumcheck from `0` -> closed in Stream 2!)
    // ========================================================================
    let (lin_point, lin_base_target) = s1_reduce(io, Sym::zero(), 30, 2)?;
    let lin_prod_pt = lin_point.iter().copied().fold(E::one(), |a, b| a * b);
    let lin_value = io.next_field()?;
    let high_coins = io.draw(10);

    let lin_col = eq(&lin_point[..9]);
    let lin_time = eq(&lin_point[9..19]);
    let lin_plane = eq(&lin_point[19..]);
    let (lin_basis_weights, lin_rotary_weight, lin_goal_stream1) =
        f.evaluate_public_weights(r, &lin_col, &lin_time, &lin_plane);

    let pub_ctx = Stream1PublicCtx {
        z_ranges,
        w_plane,
        w_time1: w_time[1].clone(),
        w_lane1: w_lane[1].clone(),
        w_end1_col_pt,
        p_z,
        p_b,
        p_g,
        p_rho,
        p_axis,
        p_stage,
        p_time,
        p_level,
        p_channel,
        p_suffix0: p_suffix[0],
        sc_v,
        sc_row,
        sc_u,
        sc_z,
        sc_rho,
        sc_weights,
        sc_col,
        sc_mass,
        sc_cost,
        o_eta,
        mat_row_pt,
        mat_last,
        mat_gamma,
        mat_high,
        mat_lane,
        mat_prefix,
        mat_exact,
        mat_edit_rem_time: w_time[1].clone(),
        mat_edit_gate_time: [slabs[0].4.clone(), slabs[1].4.clone()],
        mat_edit_up_time: [slabs[0].5.clone(), slabs[1].5.clone()],
        mat_edit_rem_w,
        mat_edit_gate_w,
        mat_edit_up_w,
        rows_time,
        rows_stage,
        rows_tags29: rows_tags[29],
        rows_tags30: rows_tags[30],
        lin_col,
        lin_time,
        lin_plane,
        reg_gain: r.gain.clone(),
    };

    Ok(Stream1ReplayOut {
        pub_ctx,
        ranges_r0: r0,
        ranges_r1: r1,
        ranges_v: v_cnt,
        ranges_w: w_cnt,
        sc_cross,
        sc_x,
        sc_y,
        sc_prod_pt,
        sc_base_v,
        sc_gained,
        frac_roots: frac_roots_arr,
        col_finish_coeff,
        col_point,
        col_values,
        col_alpha31: col_alpha[31].clone(),
        mat_point,
        mat_weights,
        mat_d,
        mat_logical,
        mat_coarse_w,
        rows_x,
        rows_ctx_base,
        rows_tests_k: rows_tests[17..].to_vec(),
        rows_final_claim,
        lin_point,
        lin_prod_pt,
        lin_base_target,
        lin_value,
        lin_goal_stream1,
        lin_basis_weights,
        lin_rotary_weight,
        high_coins,
    })
}

/// Exact symbolic `rows::polynomial` where `x[32..37]` and `x[44..46]` are **SYMBOLIC `Sym`s**
/// (`base_const + dirs_x[0..7]` from committed `C_adv::Sub3a` — ZERO unconstrained `irregular_poly_corr`!).
#[allow(clippy::too_many_arguments)]
pub fn assert_sym_row_polynomial_with_dirs<D>(
    drv: &mut D,
    checks: &mut AppCheckCollector,
    x: &[Sym; ROWS_TERMS],
    ctx_base: &[E; 15],
    dirs_x: &[Sym; 7],
    z: E,
    rho: E,
    eta: E,
    k: &[E],
    final_claim: Sym,
) -> Result<(), ZkError>
where
    D: Stream2Driver,
{
    let regular = Sym::constant(ctx_base[0]) + &dirs_x[0];
    let beta = Sym::constant(ctx_base[1]) + &dirs_x[1];
    let out = Sym::constant(ctx_base[2]) + &dirs_x[2];
    let half = Sym::constant(ctx_base[3]) + &dirs_x[3];
    let tr_alpha = Sym::constant(ctx_base[4]) + &dirs_x[4];
    let tr = ctx_base[5];
    let tr_sc = ctx_base[6];
    let tr_dc = ctx_base[7];
    let add = ctx_base[8];
    let b = ctx_base[9];
    let axis = ctx_base[10];
    let probe = ctx_base[11];
    let target = Sym::constant(ctx_base[12]) + &dirs_x[5];
    let cap = Sym::constant(ctx_base[13]) + &dirs_x[6];
    let live = ctx_base[14];

    let mut select = Sym::zero();
    let mut m = Sym::zero();
    let mut first = Sym::zero();
    let mut pairs: Vec<(Sym, Sym)> = Vec::with_capacity(28);
    let mut linear_lhs = Sym::zero();

    for (i, v) in x[..13].iter().enumerate() {
        let w = 1i64 << (8 + i);
        select += v;
        m.add_scaled_assign(v, num(w));
        first.add_scaled_assign(v, num(1 + (w * BASE / 2 - BASE + w - 2) / (w - 1)));
        pairs.push((v.clone(), (v - &Sym::one()).mul_pub(probe * k[i])));
    }

    let j = &x[13];
    let gap = &x[14];
    let q = &x[15];
    let d = &x[16];
    let inv = &x[17];
    let slack = &x[18];
    let v_sym = &x[19];
    let w_sym = &x[20];
    let h = &x[21];
    let l = &x[22];
    let y = &x[23];
    let r_sym = &x[24];
    let h1 = &x[25];
    let l1 = &x[26];
    let y1 = &x[27];
    let r1 = &x[28];
    let ch = &x[29];
    let lh = &x[30];
    let lc = &x[31];

    let step = &m - &regular;
    let c = j + &regular;
    let bit = &c - &q.scale_i64(2);
    let a = d - &step;
    let n = &cap - slack;
    let upper = h.scale_i64(M24) + l;
    let lower = h1.scale_i64(M24) + l1;
    let mut zero_expr = j.clone();
    for s in [q, slack, v_sym, w_sym, h, l, h1, l1] {
        zero_expr += s;
    }

    // k[13]: select - regular (affine)
    linear_lhs.add_scaled_assign(&(&select - &regular), probe * k[13]);
    // k[14]: j - first - gap (affine)
    linear_lhs.add_scaled_assign(&(j - &first - gap), probe * k[14]);
    // k[15]: d - BASE*regular - c * step (both `c` and `step` are Sym!)
    linear_lhs.add_scaled_assign(&(d - &regular.scale_i64(BASE)), probe * k[15]);
    pairs.push((c.clone(), step.mul_pub(-(probe * k[15]))));
    // k[16]: bit * (bit - 1)
    pairs.push((bit.clone(), (&bit - &Sym::one()).mul_pub(probe * k[16])));
    // k[17]: inv * (beta + c) - live
    linear_lhs -= Sym::constant(probe * k[17] * live);
    // k[18]: d * h + y - EPS*regular
    linear_lhs.add_scaled_assign(&(y - &regular.scale_i64(EPS)), probe * k[18]);
    // k[19]: d * l - M24*y - r
    linear_lhs.add_scaled_assign(&(-y.scale_i64(M24) - r_sym), probe * k[19]);
    // k[20]: a * h1 + y1 - EPS*regular
    linear_lhs.add_scaled_assign(&(y1 - &regular.scale_i64(EPS)), probe * k[20]);
    pairs.push((h1.clone(), a.mul_pub(probe * k[20])));
    // k[21]: M24*y1 - a * l1 - r1 - regular
    linear_lhs.add_scaled_assign(&(&y1.scale_i64(M24) - r1 - &regular), probe * k[21]);
    pairs.push((l1.clone(), a.mul_pub(-(probe * k[21]))));
    // k[22]: v + w - step * (n + target) - lower + upper
    linear_lhs.add_scaled_assign(&(&(v_sym + w_sym) - &lower + &upper), probe * k[22]);
    pairs.push((step, (&n + &target).mul_pub(-(probe * k[22]))));
    // k[23]: (1 - regular) * zero_expr
    pairs.push((&Sym::one() - &regular, zero_expr.mul_pub(probe * k[23])));

    // b * (cross + z * n) where cross = HALF * (d * (target - n) - upper - v)
    let mut b_lin = n.mul_pub(z);
    b_lin.add_scaled_assign(&(&upper + v_sym), -num(HALF));
    linear_lhs.add_scaled_assign(&b_lin, b);
    // add * m (affine)
    linear_lhs.add_scaled_assign(&m, add);

    // Merged `d` pair:
    let mut d_partner = h.mul_pub(probe * k[18]);
    d_partner.add_scaled_assign(l, probe * k[19]);
    d_partner.add_scaled_assign(&(&target - &n), b * num(HALF));
    d_partner.add_scaled_assign(ch, -(axis * eta));
    pairs.push((d.clone(), d_partner));

    // Merged `inv` pair:
    //   probe*k[17]*(beta + c) + tr*z*lh + tr_alpha*lc - tr_sc*floor - tr_dc
    //   Notice `inv * tr_alpha * lc` is degree 3 (since `tr_alpha` is Sym!) -> split `inv_lc = inv * lc`!
    let inv_lc_val = drv.witness().map(|_| drv.eval_sym(inv) * drv.eval_sym(lc));
    let inv_lc = drv.emit_field(|_| inv_lc_val.unwrap())?;
    checks.assert_mul(inv.clone(), lc.clone(), inv_lc.clone());
    pairs.push((inv_lc, tr_alpha));

    let mut floor = (d - &c).scale_i64(HALF);
    floor += q;
    floor += &half;
    let mut inv_partner = (&beta + &c).mul_pub(probe * k[17]);
    inv_partner.add_scaled_assign(lh, tr * z);
    inv_partner.add_scaled_assign(&floor, -tr_sc);
    inv_partner -= Sym::constant(tr_dc);
    pairs.push((inv.clone(), inv_partner));

    // Remaining part of `-axis * (rho*b + eta*(d + out - z)) * ch`:
    //   linear in `ch`: `-axis * (rho*b - eta*z) * ch`, bilinear: `-axis * eta * out * ch`!
    linear_lhs.add_scaled_assign(ch, -axis * (rho * b - eta * z));
    pairs.push((ch.clone(), out.mul_pub(-(axis * eta))));

    let rhs = &final_claim - &linear_lhs;
    crate::zk::adv_table::drive_folded_dot(drv, checks, pairs, rhs)?;
    Ok(())
}

/// Complete replay of Stream 1 + Stream 2 + all cross-stage closures returning ALL 6 Akita group
/// opening claims `[C_in (13), C_out (13), C_adv (22), C_late (26), C_trace (30), C_model (32)]`!
pub struct Full36lReplayOut {
    pub points: [Vec<E>; 6],
    pub group_claims: [Sym; 6],
    pub checks: AppCheckCollector,
}

/// Close ALL remaining Stream 1 equations using Stream 2's cryptographically bound `Sym`s
/// (zero unconstrained scalars!) and return the exact 6 Akita opening claims.
#[allow(clippy::too_many_arguments)]
pub fn close_stream1_with_stream2<D>(
    drv: &mut D,
    checks: &mut AppCheckCollector,
    s1: Stream1ReplayOut,
    s2: Stream2Out,
) -> Result<Full36lReplayOut, ZkError>
where
    D: Stream2Driver<Witness = Stream2Witness<'static>>,
{
    let is_prover = drv.witness().is_some();

    // 1. Close `ranges` word product:
    //    `combine(v) * combine(w) == combine(v_i * w_i) == r0[0]*r0[1]*r1[0]*r1[1]` (saves 31 pairs!)
    let p0_v = is_prover.then(|| drv.eval_sym(&s1.ranges_r0[0]) * drv.eval_sym(&s1.ranges_r0[1]));
    let p1_v = is_prover.then(|| drv.eval_sym(&s1.ranges_r1[0]) * drv.eval_sym(&s1.ranges_r1[1]));
    let prod_v = p0_v.zip(p1_v).map(|(a, b)| a * b);
    let prod0 = drv.emit_field(|_| p0_v.unwrap())?;
    let prod1 = drv.emit_field(|_| p1_v.unwrap())?;
    let product = drv.emit_field(|_| prod_v.unwrap())?;
    checks.assert_mul(
        s1.ranges_r0[0].clone(),
        s1.ranges_r0[1].clone(),
        prod0.clone(),
    );
    checks.assert_mul(
        s1.ranges_r1[0].clone(),
        s1.ranges_r1[1].clone(),
        prod1.clone(),
    );
    checks.assert_mul(prod0, prod1, product.clone());
    let mut vw = Vec::with_capacity(32);
    for j in 0..32 {
        let v_j = is_prover.then(|| drv.eval_sym(&s1.ranges_v[j]) * drv.eval_sym(&s1.ranges_w[j]));
        let p_j = drv.emit_field(|_| v_j.unwrap())?;
        checks.assert_mul(s1.ranges_v[j].clone(), s1.ranges_w[j].clone(), p_j.clone());
        vw.push(p_j);
    }
    let mut iter = vw.iter().rev();
    let mut cur = iter.next().unwrap().clone();
    let mut cur_c = is_prover.then(|| drv.eval_sym(&cur));
    for u in iter {
        let u_c = is_prover.then(|| drv.eval_sym(u));
        let sq_v = cur_c.map(|c| c * c);
        let next_v = sq_v.zip(u_c).map(|(s, uv)| s * uv);
        let sq = drv.emit_field(|_| sq_v.unwrap())?;
        let next = drv.emit_field(|_| next_v.unwrap())?;
        cur_c = next_v;
        checks.assert_mul(cur.clone(), cur, sq.clone());
        checks.assert_mul(sq, u.clone(), next.clone());
        cur = next;
    }
    checks.assert_eq(&cur, &product);

    // 2. Close `screen` joined shortlist product:
    //    `gate = sc_cross * sc_z + s2.s_score + s2.s_err`
    //    `v_sc = sc_prod_pt * gate + sc_base_v`
    //    `sc_x * sc_y == v_sc`
    let mut sc_gate = s1.sc_cross.mul_pub(s1.pub_ctx.sc_z);
    sc_gate += &s2.s_score;
    sc_gate += &s2.s_err;
    let mut sc_v_full = s1.sc_base_v;
    sc_v_full.add_scaled_assign(&sc_gate, s1.sc_prod_pt);
    checks.assert_mul(s1.sc_x, s1.sc_y, sc_v_full);

    // 3. Close 5 `fraction_tree` pole guards (`inv_den_i * den_i == 1`, `inv_den_i * num_i == tot_i`)
    //    and fold `col_finish_coeff * sum(tot_i)` into `f.goal`!
    let mut kernel_sym = Sym::zero();
    for root in &s1.frac_roots {
        let inv_v = is_prover.then(|| drv.eval_sym(&root[1]).inverse().expect("pole den nonzero"));
        let tot_v = inv_v.map(|iv| drv.eval_sym(&root[0]) * iv);
        let inv_den = drv.emit_field(|_| inv_v.unwrap())?;
        let tot = drv.emit_field(|_| tot_v.unwrap())?;
        checks.assert_mul(inv_den.clone(), root[1].clone(), Sym::one());
        checks.assert_mul(inv_den, root[0].clone(), tot.clone());
        kernel_sym += &tot;
    }

    // 4. Close `matrix` `d_log[0..4] = d * logical[0..4]`, `V_in + V_exact` embedding/exact terms,
    //    and `edits_mat_log[0..4] * logical[0..4]` + `edits_mat_dlog[0..4] * d_log[0..4]`!
    let mut d_log = Vec::with_capacity(4);
    for seg in 0..4 {
        let dl_v = is_prover.then(|| drv.eval_sym(&s1.mat_d) * drv.eval_sym(&s1.mat_logical[seg]));
        let dl = drv.emit_field(|_| dl_v.unwrap())?;
        checks.assert_mul(s1.mat_d.clone(), s1.mat_logical[seg].clone(), dl.clone());
        d_log.push(dl);
    }
    let d_log_arr: [Sym; 4] = d_log.try_into().unwrap();
    // `emb_and_exact_prod = last * gamma * mat_logical[0] * (v_in + v_exact)`
    let emb_plus_ex = &s2.v_in + &s2.v_exact;
    let emb_ex_v = is_prover.then(|| {
        s1.pub_ctx.mat_last
            * s1.pub_ctx.mat_gamma
            * drv.eval_sym(&s1.mat_logical[0])
            * drv.eval_sym(&emb_plus_ex)
    });
    let emb_ex_prod = drv.emit_field(|_| emb_ex_v.unwrap())?;
    checks.assert_mul(
        s1.mat_logical[0].clone(),
        emb_plus_ex.mul_pub(s1.pub_ctx.mat_last * s1.pub_ctx.mat_gamma),
        emb_ex_prod.clone(),
    );
    // `edits_mat_goal = sum_seg (edits_mat_log[seg] * logical[seg] + edits_mat_dlog[seg] * d_log[seg])`
    let em_v = is_prover.then(|| {
        let mut acc = E::zero();
        for seg in 0..4 {
            acc += drv.eval_sym(&s2.edits_mat_log[seg]) * drv.eval_sym(&s1.mat_logical[seg])
                + drv.eval_sym(&s2.edits_mat_dlog[seg]) * drv.eval_sym(&d_log_arr[seg]);
        }
        acc
    });
    let edits_mat_goal = drv.emit_field(|_| em_v.unwrap())?;
    let mut em_pairs = Vec::with_capacity(8);
    for seg in 0..4 {
        em_pairs.push((s2.edits_mat_log[seg].clone(), s1.mat_logical[seg].clone()));
        em_pairs.push((s2.edits_mat_dlog[seg].clone(), d_log_arr[seg].clone()));
    }
    checks.assert_sum_of_products(em_pairs, edits_mat_goal.clone());

    // 5. Close `rows::polynomial` with symbolic `dirs_x[0..7]`!
    assert_sym_row_polynomial_with_dirs(
        drv,
        checks,
        &s1.rows_x,
        &s1.rows_ctx_base,
        &s2.dirs_x,
        s1.pub_ctx.p_z,
        s1.pub_ctx.p_rho,
        s1.pub_ctx.o_eta,
        &s1.rows_tests_k,
        s1.rows_final_claim,
    )?;

    // 6. Close `Linear::finish` (`value * total_weight == lin_prod_pt * total_goal + lin_base_target`)!
    let mut total_goal = s1.lin_goal_stream1;
    total_goal.add_scaled_assign(&kernel_sym, s1.col_finish_coeff);
    total_goal -= &emb_ex_prod;
    total_goal += &edits_mat_goal;
    total_goal += &s2.s_screen_goal;
    total_goal += &s2.s_listed;
    total_goal += &s2.edits_screen_goal;
    total_goal += &s2.edits_rows_goal;
    total_goal += &s2.dirs_goal;
    total_goal += &s2.jumps_goal;
    // Subtract `f.word(BANK + j, bank[j], r.lane[1])` bias `-scale(sum(bank[j]) * sum(r.lane[1]), BASE / 2)`!
    let sum_lane1 = sum_pub(&s1.pub_ctx.w_lane1);
    for bj in &s2.bank_bias_sum {
        total_goal.add_scaled_assign(bj, -scale(sum_lane1, BASE / 2));
    }

    let mut total_target = s1.lin_base_target;
    total_target.add_scaled_assign(&total_goal, s1.lin_prod_pt);

    // Assemble `total_weight` across the 11-scalar basis + Stream 2 bound `screen`, `bank`, `jumps`!
    let basis_syms: [Sym; LINEAR_BASIS_LEN] = [
        Sym::one(),
        s1.col_alpha31,
        s1.mat_d,
        s1.mat_logical[0].clone(),
        s1.mat_logical[1].clone(),
        s1.mat_logical[2].clone(),
        s1.mat_logical[3].clone(),
        d_log_arr[0].clone(),
        d_log_arr[1].clone(),
        d_log_arr[2].clone(),
        d_log_arr[3].clone(),
    ];
    let mut total_weight = Sym::constant(s1.lin_rotary_weight);
    for b in 0..LINEAR_BASIS_LEN {
        total_weight.add_scaled_assign(&basis_syms[b], s1.lin_basis_weights[b]);
    }
    // Add `screen::height(ST-1, gain, gained)`: `dot_gain * sum_{i=0..4} lin_plane[5*(ST-1)+i] * dot(gained[i], lin_col)`
    let gain_col_w = (0..5).fold(E::zero(), |acc, i| {
        acc + s1.pub_ctx.lin_plane[5 * (ST - 1) + i]
            * dot(&s1.sc_gained[i * K..(i + 1) * K], &s1.pub_ctx.lin_col)
    });
    total_weight.add_scaled_assign(&s2.dot_gain, gain_col_w);
    // Add `screen::rank(COARSE+j, query, sc_col[j])`
    let query_col_w = (0..5).fold(E::zero(), |acc, j| {
        acc + s1.pub_ctx.lin_plane[COARSE + j]
            * dot(&s1.pub_ctx.sc_col[j * K..(j + 1) * K], &s1.pub_ctx.lin_col)
    });
    total_weight.add_scaled_assign(&s2.dot_query, query_col_w);
    // Add `matrix::COARSE` (`dot_etime * mat_logical[0] * sum_{i=0..4} lin_plane[COARSE+i] * mat_coarse_w[i] * dot(mat_lane, lin_col)`)
    let etime_col_w = dot(&s1.pub_ctx.mat_lane, &s1.pub_ctx.lin_col)
        * (0..5).fold(E::zero(), |acc, i| {
            acc + s1.pub_ctx.lin_plane[COARSE + i] * s1.mat_coarse_w[i]
        });
    let etime_mat_v = is_prover
        .then(|| etime_col_w * drv.eval_sym(&s2.dot_etime) * drv.eval_sym(&s1.mat_logical[0]));
    let etime_mat_term = drv.emit_field(|_| etime_mat_v.unwrap())?;
    checks.assert_mul(
        s2.dot_etime,
        s1.mat_logical[0].mul_pub(etime_col_w),
        etime_mat_term.clone(),
    );
    total_weight += &etime_mat_term;
    // Add `rows::BANK` (`bank_dots[j] * lin_plane[BANK + j] * dot(w_lane1, lin_col)`)
    let lane1_dot = dot(&s1.pub_ctx.w_lane1, &s1.pub_ctx.lin_col);
    for (j, bd) in s2.bank_dots.iter().enumerate() {
        total_weight.add_scaled_assign(bd, s1.pub_ctx.lin_plane[BANK + j] * lane1_dot);
    }
    // Add `rows::jumps` sparse trace weight
    total_weight += &s2.jumps_weight;

    // Final 36-layer trace opening product check!
    checks.assert_mul(s1.lin_value.clone(), total_weight, total_target);

    // Fold Group 3 (`C_late`: 26 vars) and Group 5 (`C_model`: 32 vars) using `high_coins[0..10]`!
    let mut p_late = s1.col_point;
    p_late.extend_from_slice(&s1.high_coins[..8]);
    let g_late = sym_dot(&eq(&s1.high_coins[..8]), &s1.col_values);

    let p_trace = s1.lin_point;
    let g_trace = s1.lin_value;

    let mut p_model = s1.mat_point;
    p_model.extend_from_slice(&s1.high_coins[8..10]);
    let g_model = sym_dot(&eq(&s1.high_coins[8..10]), &s1.mat_weights);

    Ok(Full36lReplayOut {
        points: [
            s2.c_in_point,
            s2.c_out_point,
            s2.c_adv_point,
            p_late,
            p_trace,
            p_model,
        ],
        group_claims: [
            s2.c_in_claim,
            s2.c_out_claim,
            s2.c_adv_claim,
            g_late,
            g_trace,
            g_model,
        ],
        checks: std::mem::take(checks),
    })
}

// ============================================================================
// Deterministic 6-Group Pad Layout Counter (`[13, 13, 22, 26, 30, 32]`)
// ============================================================================

/// Compute the exact deterministic Whiteout `PadLayout` for the full 36-layer zero-caveat
/// 6-group protocol (`Stream 1 + Stream 2 + 6-group Akita masked prefix`).
pub fn compute_full_36l_pad_layout(bundle: &ZkMultiBundle) -> Result<PadLayout, ZkError> {
    assert_eq!(bundle.vars.len(), 6);
    let reg = synthetic_registration_for_shape();
    let seed = bundle.pcs_setup.expanded.descriptor().setup_seed.clone();
    let comp = TwoLevelBinaryCompression::<F, 64, 32, 4>::new(
        seed.seed,
        bundle
            .geometry
            .commitment_len()
            .map_err(|e| ZkError::Whiteout(Box::new(e)))?,
    )
    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;

    let mut count_view = CommittedPadsView::counting();
    let mut checks = AppCheckCollector::new();

    // Stream 1 counting (`7,716` pads)
    let mut s1_io = CountingShakeIo::new(0);
    let s1_out = replay_stream1_36l(&mut s1_io, &mut checks, &reg)?;
    assert_eq!(s1_io.count, FULL_36L_MASKED_FIELDS);
    let _ = count_view.take(s1_io.count)?;

    // Stream 2 + closures counting
    struct CountS2<'a> {
        view: &'a mut CommittedPadsView<()>,
        coin_idx: u64,
    }
    impl Stream2Driver for CountS2<'_> {
        type Witness = Stream2Witness<'static>;
        fn witness(&self) -> Option<&Self::Witness> {
            None
        }
        fn emit_field<FVal: FnOnce(&Self::Witness) -> E>(
            &mut self,
            _: FVal,
        ) -> Result<Sym, ZkError> {
            let slot = self.view.take(1)?;
            Ok(Sym::masked(E::zero(), PadIndex(slot.start)))
        }
        fn draw_coin(&mut self) -> E {
            self.coin_idx += 1;
            E::new(
                F::from_u64(self.coin_idx * 17 + 5),
                F::from_u64(self.coin_idx * 31 + 11),
            )
        }
    }
    let mut drv = CountS2 {
        view: &mut count_view,
        coin_idx: 1,
    };
    let s2_out = drive_stream2_zero_leak(
        &mut drv,
        &mut checks,
        &s1_out.pub_ctx,
        &s1_out.ranges_v[32..],
        &s1_out.ranges_w[32..],
    )?;
    let full_out = close_stream1_with_stream2(&mut drv, &mut checks, s1_out, s2_out)?;

    // Akita 6-group masked prefix counting
    let profiles = bundle.group_profiles();
    let commitments: Vec<CommittedGroup<F>> = profiles
        .iter()
        .map(|&profile| {
            let n = profile
                .outer_compression_plan()
                .unwrap()
                .terminal_coefficients();
            CommittedGroup::new(
                profile,
                Commitment::new(RingVec::from_coeffs(vec![F::zero(); n])),
            )
            .unwrap()
        })
        .collect();
    let claims: Vec<_> = full_out
        .points
        .iter()
        .zip(&commitments)
        .map(|(pt, cm)| PolynomialGroupClaims::new(pt.clone(), vec![E::zero()], cm).unwrap())
        .collect();
    let stmt = GroupBatchStatement::new(
        bundle.selection,
        OpeningClaims::from_groups(claims).map_err(|e| ZkError::Whiteout(Box::new(e)))?,
    )
    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    let masked_openings: MaskedOpeningClaims<E> =
        full_out.group_claims.iter().map(|s| s.0.clone()).collect();

    let akita_layout = bundle
        .verifier
        .count_masked_prefix(
            &mut count_view,
            stmt,
            masked_openings,
            &comp,
            BasisMode::Lagrange,
        )
        .map_err(|e| ZkError::Whiteout(Box::new(e)))?;

    let base_pads = count_view.used();
    let (app_aux_count, app_operands) = full_out.checks.shape(base_pads);
    let mut shape = OperandShapeDomain::new(base_pads + app_aux_count);
    akita_layout
        .shape(&mut shape)
        .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    let akita_pad_layout = shape.layout()?;

    let mut all_operands: BTreeSet<PadIndex> = app_operands;
    for &p in &akita_pad_layout.operand_pads {
        all_operands.insert(p);
    }
    Ok(PadLayout {
        num_pads: akita_pad_layout.num_pads,
        auxiliary: base_pads..akita_pad_layout.num_pads,
        operand_pads: all_operands.into_iter().collect(),
    })
}

// ============================================================================
// 6-Group Whiteout Prover & Public-Key-Only Verifier
// ============================================================================

/// Commit a single `ZkWord` group (`C_in`, `C_out`, `C_adv`, `C_late`, or `C_trace`) using
/// its certified precommitted producer catalog (`group_idx in 0..5`).
///
/// When `gpu` and `gpu_slot` are provided and `gpu.has_commit_inner()` is true, `table` may
/// be `None` for zero-download GPU-resident inner Ajtai commitment directly from VRAM.
/// When `gpu.audit` is enabled and `table` is `Some`, replays the exact hiding randomness on
/// CPU via `CpuBackend::recommit_hiding` to prove 100% bit-exact GPU/CPU parity.
pub fn commit_single_group(
    bundle: &ZkMultiBundle,
    backend: &CpuBackend<F, E>,
    group_idx: usize,
    table: Option<Arc<Vec<i16>>>,
    gpu: Option<&Arc<crate::zk::gpu_source::GpuZkRuntime>>,
    gpu_slot: Option<usize>,
) -> Result<(CommittedGroup<F>, CommitmentHandle<F, E>), ZkError> {
    assert!(group_idx < 5);
    let vars = bundle.vars[group_idx];
    let src = if let (Some(gpu_rt), Some(slot)) = (gpu, gpu_slot) {
        let gsrc = if let Some(ref host_tbl) = table {
            let poly = SignedBlockPoly::shared_i16(Arc::clone(host_tbl), vars)
                .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
            crate::zk::gpu_source::GpuSignedSource::new(slot, poly, Arc::clone(gpu_rt))
        } else {
            crate::zk::gpu_source::GpuSignedSource::gpu_resident(slot, vars, Arc::clone(gpu_rt))
        };
        backend
            .import_source(vec![gsrc])
            .map_err(|e| ZkError::Whiteout(Box::new(e)))?
    } else {
        let host_tbl = table.as_ref().cloned().ok_or(ZkError::InvalidRelation {
            reason: "CPU commit_single_group requires host table",
        })?;
        let poly = SignedBlockPoly::shared_i16(host_tbl, vars)
            .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
        backend
            .import_source(vec![poly])
            .map_err(|e| ZkError::Whiteout(Box::new(e)))?
    };
    let out = backend
        .commit(
            &bundle.producer_catalogs[group_idx],
            &src,
            GroupContext::scheduler_without_precommitted_groups(),
        )
        .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    if let (Some(gpu_rt), Some(slot)) = (gpu, gpu_slot) {
        if gpu_rt.audit && gpu_rt.has_commit_inner() {
            let audit_tbl = match table {
                Some(t) => t,
                None => gpu_rt.download_group(slot, 1usize << vars).map_err(|_| {
                    ZkError::InvalidRelation {
                        reason: "GPU audit download failed",
                    }
                })?,
            };
            let cpu_poly = SignedBlockPoly::shared_i16(audit_tbl, vars)
                .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
            let cpu_src = backend
                .import_source(vec![cpu_poly])
                .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
            let hiding = out
                .private_handle
                .hiding_randomness()
                .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
            backend
                .recommit_hiding(
                    &bundle.producer_catalogs[group_idx],
                    &cpu_src,
                    GroupContext::scheduler_without_precommitted_groups(),
                    &hiding,
                    out.committed_group.commitment(),
                )
                .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
            eprintln!("gpu_audit_ok commit_inner group={group_idx} slot={slot} vars={vars} exact");
        }
    }
    Ok((out.committed_group, out.private_handle))
}

/// Commit the static 4B `model` group (`group_idx = 5`, `vars = 32`) ONCE at startup!
///
/// When `gpu` is `Some` and `gpu.has_commit_inner()`, pass `model_table = None` to commit
/// directly from GPU VRAM (`slot 2`) without reading 8 GiB `weights.bin` into CPU RAM!
pub fn commit_model_group_6(
    bundle: &ZkMultiBundle,
    backend: &CpuBackend<F, E>,
    model_table: Option<Arc<Vec<i16>>>,
    gpu: Option<&Arc<crate::zk::gpu_source::GpuZkRuntime>>,
) -> Result<(CommittedGroup<F>, CommitmentHandle<F, E>), ZkError> {
    let profiles = bundle.group_profiles();
    let pre = PrecommittedGroupProfiles::from_profiles(profiles[..5].to_vec())
        .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    let vars = bundle.vars[5];
    let src = if let Some(gpu_rt) = gpu {
        let gsrc = if let Some(ref host_tbl) = model_table {
            let poly = SignedBlockPoly::shared_i16(Arc::clone(host_tbl), vars)
                .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
            crate::zk::gpu_source::GpuSignedSource::new(2, poly, Arc::clone(gpu_rt))
        } else {
            crate::zk::gpu_source::GpuSignedSource::gpu_resident(2, vars, Arc::clone(gpu_rt))
        };
        backend
            .import_source(vec![gsrc])
            .map_err(|e| ZkError::Whiteout(Box::new(e)))?
    } else {
        let host_tbl = model_table
            .as_ref()
            .cloned()
            .ok_or(ZkError::InvalidRelation {
                reason: "CPU commit_model_group_6 requires host model table",
            })?;
        let poly = SignedBlockPoly::shared_i16(host_tbl, vars)
            .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
        backend
            .import_source(vec![poly])
            .map_err(|e| ZkError::Whiteout(Box::new(e)))?
    };
    let out = backend
        .commit(
            &bundle.joint_catalog,
            &src,
            GroupContext::scheduler_with_precommitted_groups(&pre),
        )
        .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    if let Some(gpu_rt) = gpu {
        if gpu_rt.audit && gpu_rt.has_commit_inner() {
            if let Some(host_tbl) = model_table {
                let cpu_poly = SignedBlockPoly::shared_i16(host_tbl, vars)
                    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
                let cpu_src = backend
                    .import_source(vec![cpu_poly])
                    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
                let hiding = out
                    .private_handle
                    .hiding_randomness()
                    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
                backend
                    .recommit_hiding(
                        &bundle.joint_catalog,
                        &cpu_src,
                        GroupContext::scheduler_with_precommitted_groups(&pre),
                        &hiding,
                        out.committed_group.commitment(),
                    )
                    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
                eprintln!("gpu_audit_ok commit_inner group=5 slot=2 vars={vars} exact");
            }
        }
    }
    Ok((out.committed_group, out.private_handle))
}

/// Build and prewarm the reusable prover setup (`AkitaZkSetup` + CRT-NTT matrices) ONCE at startup.
pub fn build_full_36l_prover_setup<'a>(
    bundle: &ZkMultiBundle,
    pad_layout: &PadLayout,
    pad_params: PadCommitmentParams,
    sigma: SigmaParams,
    harness: &'a Q64CompletionHarness,
) -> Result<
    AkitaZkSetup<
        Q64Ext2Profile,
        impl akita_zk::completion::CompletionPcsProver<
                F,
                E,
                Commitment = AkitaCompletionCommitment,
                OpeningProof = AkitaCompletionProof,
            > + 'a,
    >,
    ZkError,
> {
    let seed = bundle.pcs_setup.expanded.descriptor().setup_seed.clone();
    let setup = AkitaZkSetup::<Q64Ext2Profile, _>::new_verifier_only(
        seed,
        pad_params,
        pad_layout,
        Some((bundle.geometry.clone(), bundle.w_k_len)),
        sigma,
        harness.prover_pcs(),
    )
    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    akita_zk::backend::prepare_prover(&setup);
    Ok(setup)
}

/// Build the public-key-only verifier setup for `Full36lProof`.
pub fn build_full_36l_verifier_setup(
    bundle: &ZkMultiBundle,
    pad_layout: &PadLayout,
    pad_params: PadCommitmentParams,
    sigma: SigmaParams,
    harness: &Q64CompletionHarness,
) -> Result<Q64VerifierSetup, ZkError> {
    let seed = bundle.pcs_setup.expanded.descriptor().setup_seed.clone();
    AkitaZkSetup::<Q64Ext2Profile, _>::new_verifier_only(
        seed,
        pad_params,
        pad_layout,
        Some((bundle.geometry.clone(), bundle.w_k_len)),
        sigma,
        harness.verifier_pcs(),
    )
    .map_err(|e| ZkError::Whiteout(Box::new(e)))
}

fn absorb_full_36l_pre_stream1<Tr: FieldTranscript<E>>(
    tr: &mut Tr,
    stmt: &Full36lStatement,
    c_adv_bytes: &[u8],
    c_trace_bytes: &[u8],
) {
    tr.append(&stmt.model_pin);
    tr.append_bytes(&stmt.c_in_bytes);
    tr.append_bytes(&stmt.c_out_bytes);
    tr.append_bytes(&stmt.c_model_bytes);
    tr.append_bytes(c_adv_bytes);
    tr.append_bytes(c_trace_bytes);
}

fn squeeze_zk_init_seed<Tr: FieldTranscript<E>>(tr: &mut Tr) -> [u8; 32] {
    let c0: E = tr.challenge().expect("zk_init_seed c0");
    let c1: E = tr.challenge().expect("zk_init_seed c1");
    let mut out = [0u8; 32];
    out[0..8].copy_from_slice(&c0.coeffs[0].to_canonical_u64().to_le_bytes());
    out[8..16].copy_from_slice(&c0.coeffs[1].to_canonical_u64().to_le_bytes());
    out[16..24].copy_from_slice(&c1.coeffs[0].to_canonical_u64().to_le_bytes());
    out[24..32].copy_from_slice(&c1.coeffs[1].to_canonical_u64().to_le_bytes());
    out
}

/// Timings breakdown for `prove_full_36l_zk`.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct Full36lProveTimings {
    pub commit_adv_trace_ms: f64,
    pub pad_commit_ms: f64,
    pub stream1_gpu_ms: f64,
    pub commit_late_ms: f64,
    pub stream2_cpu_ms: f64,
    pub eval_mles_ms: f64,
    pub masked_prefix_ms: f64,
    pub lower_relation_ms: f64,
    pub sigma_ms: f64,
    pub sigma_sample_ms: f64,
    pub sigma_map_ms: f64,
    pub sigma_quad_ms: f64,
    pub sigma_commit_ms: f64,
    pub sigma_resp_ms: f64,
    pub completion_ms: f64,
    pub comp_commit_ms: f64,
    pub comp_proj_ms: f64,
    pub comp_prod_sc_ms: f64,
    pub comp_lin_w_ms: f64,
    pub comp_fused_sc_ms: f64,
    pub comp_akita_open_ms: f64,
    pub total_ms: f64,
    pub sigma_attempts: usize,
}

/// Prover entry point for the zero-caveat full 36-layer 6-group Whiteout proof using a
/// prewarmed `prover_setup` and pre-imported `prefixes` (zero per-proof setup rebuild!).
#[allow(clippy::too_many_arguments)]
pub fn prove_full_36l_zk_prepared<Pcs, R, FStream1, FEval>(
    bundle: &ZkMultiBundle,
    backend: &CpuBackend<F, E>,
    prefixes: &akita_prover::SetupPrefixProverRegistry<F, CommitmentHandle<F, E>>,
    pad_layout: &PadLayout,
    prover_setup: &AkitaZkSetup<Q64Ext2Profile, Pcs>,
    reg: &Registration,
    stmt: &Full36lStatement,
    req: &crate::policy::Request,
    advice: &crate::lead::Advice,
    c_in_group: (CommittedGroup<F>, CommitmentHandle<F, E>, Arc<Vec<i16>>),
    c_out_group: (CommittedGroup<F>, CommitmentHandle<F, E>, Arc<Vec<i16>>),
    c_adv_group: (CommittedGroup<F>, CommitmentHandle<F, E>, Arc<Vec<i16>>),
    c_trace_group: (CommittedGroup<F>, CommitmentHandle<F, E>),
    c_model_group: (CommittedGroup<F>, CommitmentHandle<F, E>),
    gpu: Option<&Arc<crate::zk::gpu_source::GpuZkRuntime>>,
    run_stream1: FStream1,
    eval_large_groups: FEval,
    rng: &mut R,
) -> Result<(Full36lProof, Full36lProveTimings), ZkError>
where
    Pcs: akita_zk::completion::CompletionPcsProver<
        F,
        E,
        Commitment = AkitaCompletionCommitment,
        OpeningProof = AkitaCompletionProof,
    >,
    R: RngCore + CryptoRng,
    FStream1: FnOnce(
        [u8; 32],
        &[E],
        &mut dyn FnMut(Option<Arc<Vec<i16>>>) -> Result<Vec<u8>, ZkError>,
    ) -> Result<(Vec<E>, u32, u32), ZkError>,
    FEval: FnOnce([&[E]; 3]) -> Result<[E; 3], ZkError>,
{
    let t_total = Instant::now();
    let c_adv_bytes = encode_group_commitment(&c_adv_group.0);
    let c_trace_bytes = encode_group_commitment(&c_trace_group.0);

    // 1. Absorb pre-Stream-1 commitments & commit Whiteout pads `cm(t_p)`!
    let mut p_tr: ProverChannel = new_prover_channel(WHITEOUT_DOMAIN);
    absorb_full_36l_pre_stream1(&mut p_tr, stmt, &c_adv_bytes, &c_trace_bytes);
    let t_pad = Instant::now();
    let (mut pads, pad_commitment) =
        commit_pads(prover_setup.pad_setup(), pad_layout, &mut p_tr, rng)?;
    let pad_commit_ms = t_pad.elapsed().as_secs_f64() * 1000.0;
    let zk_init_seed = squeeze_zk_init_seed(&mut p_tr);

    // 2. Run Stream 1 (36-layer masked IOP with mid-protocol `C_late` commit!)
    let stream1_pads = pads.pads()[..FULL_36L_MASKED_FIELDS].to_vec();
    let mut late_committed: Option<(CommittedGroup<F>, CommitmentHandle<F, E>, Vec<u8>)> = None;
    let mut commit_late_ms = 0.0f64;
    let t_s1 = Instant::now();
    let (stream1_clear, nonce24, nonce22) =
        run_stream1(zk_init_seed, &stream1_pads, &mut |late_table: Option<
            Arc<Vec<i16>>,
        >| {
            let tl = Instant::now();
            let (cm_l, h_l) = commit_single_group(bundle, backend, 3, late_table, gpu, Some(0))?;
            let bytes = encode_group_commitment(&cm_l);
            commit_late_ms = tl.elapsed().as_secs_f64() * 1000.0;
            late_committed = Some((cm_l, h_l, bytes.clone()));
            Ok(bytes)
        })?;
    let stream1_gpu_ms = t_s1.elapsed().as_secs_f64() * 1000.0 - commit_late_ms;
    let (c_late_cm, c_late_h, c_late_bytes) = late_committed.ok_or(ZkError::InvalidRelation {
        reason: "Stream 1 did not invoke mid-protocol C_late commit",
    })?;
    if stream1_clear.len() != FULL_36L_MASKED_FIELDS {
        return Err(ZkError::InvalidRelation {
            reason: "Stream 1 clear field count mismatch",
        });
    }

    // Consume Stream 1 pads and replay Stream 1 symbolically over `ShakeMaskedIo`!
    let t_s2 = Instant::now();
    let (_, stream1_masked_fields) = pads.mask(&stream1_clear)?;
    let mut checks = AppCheckCollector::new();
    let mut s1_io = ShakeMaskedIo::new(
        zk_init_seed,
        &stream1_masked_fields,
        0,
        nonce24,
        nonce22,
        &c_late_bytes,
    );
    let s1_out = replay_stream1_36l(&mut s1_io, &mut checks, reg)?;
    let chain_end = s1_io.finish()?;

    // Absorb `chain_end[32]` + `c_late_bytes[256]` into Whiteout Spongefish!
    p_tr.append(&chain_end);
    p_tr.append_bytes(&c_late_bytes);

    // 3. Run Stream 2 + closures in lockstep on Spongefish!
    let clear_terms = crate::zk::adv_table::compute_clear_advice_terms(&s1_out.pub_ctx, advice);
    let witness_ref = Stream2Witness {
        req,
        advice,
        c_adv: &c_adv_group.2,
        c_in_i16: &c_in_group.2,
        c_out_i16: &c_out_group.2,
        clear_terms: &clear_terms,
        gpu,
    };
    // Safety: `ProverS2` lives strictly within this scope where `witness_ref` and its borrows are valid!
    let witness_static: &'static Stream2Witness<'static> =
        unsafe { std::mem::transmute(&witness_ref) };

    struct ProverS2<'a> {
        p_tr: &'a mut ProverChannel,
        pads: &'a mut jolt_zk::masking::CommittedPads<E, akita_zk_prover::PadOpening<F, E>>,
        wit: &'static Stream2Witness<'static>,
        emitted: Vec<E>,
    }
    impl Stream2Driver for ProverS2<'_> {
        type Witness = Stream2Witness<'static>;
        fn witness(&self) -> Option<&Self::Witness> {
            Some(self.wit)
        }
        fn emit_field<FVal: FnOnce(&Self::Witness) -> E>(
            &mut self,
            f: FVal,
        ) -> Result<Sym, ZkError> {
            let clear = f(self.wit);
            let (slots, masked) = self.pads.mask(&[clear])?;
            let m_hat = masked[0];
            self.emitted.push(m_hat);
            akita_transcript::public_extensions::<F, E, _>(
                self.p_tr,
                ProtocolSiteId::default(),
                &[m_hat],
            )
            .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
            Ok(Sym::masked(m_hat, PadIndex(slots.start)))
        }
        fn draw_coin(&mut self) -> E {
            self.p_tr.challenge().expect("spongefish coin")
        }
        fn eval_sym(&self, sym: &Sym) -> E {
            sym.evaluate(self.pads.pads()).expect("valid pad index")
        }
    }
    let mut drv = ProverS2 {
        p_tr: &mut p_tr,
        pads: &mut pads,
        wit: witness_static,
        emitted: Vec::new(),
    };
    let s2_out = drive_stream2_zero_leak(
        &mut drv,
        &mut checks,
        &s1_out.pub_ctx,
        &s1_out.ranges_v[32..],
        &s1_out.ranges_w[32..],
    )?;
    let full_out = close_stream1_with_stream2(&mut drv, &mut checks, s1_out, s2_out)?;
    let stream2_masked_fields = drv.emitted;
    let stream2_cpu_ms = t_s2.elapsed().as_secs_f64() * 1000.0;

    // 4. Evaluate all 6 Akita group MLEs and run 6-group `prove_masked_prefix`!
    let t_mle = Instant::now();
    let e_in = crate::zk::eval_signed_mle(&c_in_group.2, &full_out.points[0]);
    let e_out = crate::zk::eval_signed_mle(&c_out_group.2, &full_out.points[1]);
    let e_adv = if let Some(gpu_rt) = gpu {
        let ev = gpu_rt
            .eval_mle(3, &full_out.points[2])
            .map_err(|_| ZkError::InvalidRelation {
                reason: "GPU eval_mle adv failed",
            })?;
        if gpu_rt.audit {
            let cpu_ev = crate::zk::eval_signed_mle(&c_adv_group.2, &full_out.points[2]);
            if ev != cpu_ev {
                return Err(ZkError::InvalidRelation {
                    reason: "GPU eval_mle adv audit mismatch",
                });
            }
            eprintln!("gpu_audit_ok eval_mle group=2 slot=3 exact");
        }
        ev
    } else {
        crate::zk::eval_signed_mle(&c_adv_group.2, &full_out.points[2])
    };
    let [e_late, e_trace, e_model] = eval_large_groups([
        &full_out.points[3],
        &full_out.points[4],
        &full_out.points[5],
    ])?;
    let eval_mles_ms = t_mle.elapsed().as_secs_f64() * 1000.0;
    let evals = [e_in, e_out, e_adv, e_late, e_trace, e_model];

    let t_pref = Instant::now();
    let group_commitments = vec![
        c_in_group.0,
        c_out_group.0,
        c_adv_group.0,
        c_late_cm,
        c_trace_group.0,
        c_model_group.0,
    ];
    let handles = vec![
        c_in_group.1,
        c_out_group.1,
        c_adv_group.1,
        c_late_h,
        c_trace_group.1,
        c_model_group.1,
    ];
    let claims: Vec<_> = full_out
        .points
        .iter()
        .zip(&evals)
        .zip(&group_commitments)
        .map(|((pt, &ev), cm)| {
            PolynomialGroupClaims::new(pt.clone(), vec![ev], cm.clone()).unwrap()
        })
        .collect();
    let opening = SelectedProverOpeningData::from_committed_claims::<ZkWord>(
        OpeningClaims::from_groups(claims).map_err(|e| ZkError::Whiteout(Box::new(e)))?,
        handles,
        &bundle.joint_catalog,
    )
    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    let residual_setup = prover_setup
        .residual_setup()
        .ok_or(ZkError::InvalidRelation {
            reason: "missing residual setup",
        })?;
    let compressor = PreparedCompression(residual_setup.u_res_compression());
    let masked_openings: MaskedOpeningClaims<E> =
        full_out.group_claims.iter().map(|s| s.0.clone()).collect();

    let (residual_opening, akita_aux) = prove_masked_prefix::<ZkWord, _, _>(
        bundle.pcs_setup.expanded.descriptor(),
        &bundle.joint_catalog,
        backend,
        prefixes,
        opening,
        &masked_openings,
        &mut pads,
        &mut p_tr,
        &compressor,
        BasisMode::Lagrange,
    )
    .map_err(|err| match err {
        akita_prover::FoldResponseError::FoldOverflow { level } => ZkError::FoldOverflow { level },
        akita_prover::FoldResponseError::Akita(e) => ZkError::Whiteout(Box::new(e)),
    })?;
    let masked_prefix_ms = t_pref.elapsed().as_secs_f64() * 1000.0;

    let t_low = Instant::now();
    let app_aux = full_out.checks.compute_auxiliary(pads.pads())?;
    let mut all_aux = Vec::with_capacity(app_aux.len() + akita_aux.len());
    all_aux.extend_from_slice(&app_aux);
    all_aux.extend_from_slice(&akita_aux);
    let (_, masked_auxiliary) = pads.mask(&all_aux)?;
    akita_transcript::public_extensions::<F, E, _>(
        &mut p_tr,
        ProtocolSiteId::default(),
        &masked_auxiliary,
    )
    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    let masked_prefix_narg = p_tr.narg_string().to_vec();

    // 5. Lower the exact unified `ResidualRelation<E>` and run Whiteout Σ + two-group completion!
    let mut v_tr = new_verifier_channel(WHITEOUT_DOMAIN, &masked_prefix_narg);
    let (relation, lowered_cm) = lower_full_36l_relation_on_channel(
        bundle,
        pad_layout,
        prover_setup,
        reg,
        stmt,
        &pad_commitment,
        &group_commitments,
        &c_adv_bytes,
        &c_late_bytes,
        &c_trace_bytes,
        &stream1_masked_fields,
        nonce24,
        nonce22,
        &stream2_masked_fields,
        &masked_auxiliary,
        residual_opening
            .stage2_oracle_weights
            .as_deref()
            .unwrap_or_default(),
        &mut v_tr,
    )?;
    let lower_relation_ms = t_low.elapsed().as_secs_f64() * 1000.0;
    let residual_cm = residual_commitment_from_opening(&residual_opening);
    if residual_cm != lowered_cm {
        return Err(ZkError::InvalidRelation {
            reason: "prover residual commitment differs from lowered full-36l commitment",
        });
    }
    let residual_wit = akita_zk_prover::ResidualWitness::from_residual_opening(residual_opening);
    let (akita_zk_proof, zk_timings): (_, AkitaZkProveTimingsNs) = prove_with_timings(
        prover_setup,
        &relation,
        pads,
        Some(&residual_cm),
        Some(&residual_wit),
        &mut p_tr,
        rng,
    )?;

    let comp_ns = zk_timings.completion.commit_ns
        + zk_timings.completion.projection_ns
        + zk_timings.completion.product_sumcheck_ns
        + zk_timings.completion.linear_weights_ns
        + zk_timings.completion.fused_sumcheck_ns
        + zk_timings.completion.akita_opening_ns;
    let sig_sample_ns =
        zk_timings.sigma.coins_ns + zk_timings.sigma.cdt_ns + zk_timings.sigma.exp_ns;
    let timings = Full36lProveTimings {
        commit_adv_trace_ms: 0.0,
        pad_commit_ms,
        stream1_gpu_ms,
        commit_late_ms,
        stream2_cpu_ms,
        eval_mles_ms,
        masked_prefix_ms,
        lower_relation_ms,
        sigma_ms: zk_timings.sigma_ns as f64 / 1e6,
        sigma_sample_ms: sig_sample_ns as f64 / 1e6,
        sigma_map_ms: zk_timings.sigma.map_ns as f64 / 1e6,
        sigma_quad_ms: zk_timings.sigma.quadratic_ns as f64 / 1e6,
        sigma_commit_ms: (zk_timings.sigma.bin_ns + zk_timings.sigma.commit_ns) as f64 / 1e6,
        sigma_resp_ms: zk_timings.sigma.response_ns as f64 / 1e6,
        completion_ms: comp_ns as f64 / 1e6,
        comp_commit_ms: zk_timings.completion.commit_ns as f64 / 1e6,
        comp_proj_ms: zk_timings.completion.projection_ns as f64 / 1e6,
        comp_prod_sc_ms: zk_timings.completion.product_sumcheck_ns as f64 / 1e6,
        comp_lin_w_ms: zk_timings.completion.linear_weights_ns as f64 / 1e6,
        comp_fused_sc_ms: zk_timings.completion.fused_sumcheck_ns as f64 / 1e6,
        comp_akita_open_ms: zk_timings.completion.akita_opening_ns as f64 / 1e6,
        total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
        sigma_attempts: zk_timings.sigma_attempts,
    };
    Ok((
        Full36lProof {
            pad_commitment,
            c_adv_bytes,
            c_late_bytes,
            c_trace_bytes,
            stream1_masked_fields,
            nonce24,
            nonce22,
            stream2_masked_fields,
            masked_prefix_narg,
            masked_auxiliary,
            akita_zk_proof,
        },
        timings,
    ))
}

/// Convenience wrapper over [`prove_full_36l_zk_prepared`] that builds `prover_setup` and
/// imports setup prefixes on the fly (prefer `prove_full_36l_zk_prepared` for batch proving).
#[allow(clippy::too_many_arguments)]
pub fn prove_full_36l_zk<R, FStream1, FEval>(
    bundle: &ZkMultiBundle,
    backend: &CpuBackend<F, E>,
    pad_layout: &PadLayout,
    pad_params: PadCommitmentParams,
    sigma: SigmaParams,
    harness: &Q64CompletionHarness,
    reg: &Registration,
    stmt: &Full36lStatement,
    req: &crate::policy::Request,
    advice: &crate::lead::Advice,
    c_in_group: (CommittedGroup<F>, CommitmentHandle<F, E>, Arc<Vec<i16>>),
    c_out_group: (CommittedGroup<F>, CommitmentHandle<F, E>, Arc<Vec<i16>>),
    c_adv_group: (CommittedGroup<F>, CommitmentHandle<F, E>, Arc<Vec<i16>>),
    c_trace_group: (CommittedGroup<F>, CommitmentHandle<F, E>),
    c_model_group: (CommittedGroup<F>, CommitmentHandle<F, E>),
    gpu: Option<&Arc<crate::zk::gpu_source::GpuZkRuntime>>,
    run_stream1: FStream1,
    eval_large_groups: FEval,
    rng: &mut R,
) -> Result<(Full36lProof, Full36lProveTimings), ZkError>
where
    R: RngCore + CryptoRng,
    FStream1: FnOnce(
        [u8; 32],
        &[E],
        &mut dyn FnMut(Option<Arc<Vec<i16>>>) -> Result<Vec<u8>, ZkError>,
    ) -> Result<(Vec<E>, u32, u32), ZkError>,
    FEval: FnOnce([&[E]; 3]) -> Result<[E; 3], ZkError>,
{
    let prover_setup = build_full_36l_prover_setup(bundle, pad_layout, pad_params, sigma, harness)?;
    let opening_layout = akita_params::OpeningClaimsLayout::from_groups(
        bundle
            .vars
            .iter()
            .map(|&v| akita_params::PolynomialGroupLayout::new(v, 1))
            .collect(),
    )
    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    let prefix_ids = akita_config::required_setup_prefix_slot_ids_for_schedule(
        &bundle.schedule,
        &opening_layout,
    )
    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    let prefixes = backend
        .import_setup_prefixes(&bundle.pcs_setup.prefix_slots, &prefix_ids)
        .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    prove_full_36l_zk_prepared(
        bundle,
        backend,
        &prefixes,
        pad_layout,
        &prover_setup,
        reg,
        stmt,
        req,
        advice,
        c_in_group,
        c_out_group,
        c_adv_group,
        c_trace_group,
        c_model_group,
        gpu,
        run_stream1,
        eval_large_groups,
        rng,
    )
}

#[allow(clippy::too_many_arguments)]
fn lower_full_36l_relation_on_channel<Pcs>(
    bundle: &ZkMultiBundle,
    pad_layout: &PadLayout,
    zk_setup: &AkitaZkSetup<Q64Ext2Profile, Pcs>,
    reg: &Registration,
    stmt: &Full36lStatement,
    pad_commitment: &AkitaZkPadCommitment<F>,
    group_commitments: &[CommittedGroup<F>],
    c_adv_bytes: &[u8],
    c_late_bytes: &[u8],
    c_trace_bytes: &[u8],
    stream1_masked_fields: &[E],
    nonce24: u32,
    nonce22: u32,
    stream2_masked_fields: &[E],
    masked_auxiliary: &[E],
    proved_stage2: &[akita_types::Stage2OracleWeights<E>],
    v_tr: &mut akita_transcript::VerifierChannel<'_>,
) -> Result<(ResidualRelation<E>, akita_zk::ResidualCommitment<F, E>), ZkError> {
    if group_commitments.len() != 6 || stream1_masked_fields.len() != FULL_36L_MASKED_FIELDS {
        return Err(ZkError::InvalidRelation {
            reason: "invalid full-36l group or field count",
        });
    }
    let residual_setup = zk_setup.residual_setup().ok_or(ZkError::InvalidRelation {
        reason: "missing residual setup",
    })?;
    let compressor = residual_setup.u_res_compression();

    absorb_full_36l_pre_stream1(v_tr, stmt, c_adv_bytes, c_trace_bytes);
    let mut pads_view = receive_pad_commitment(
        zk_setup.pad_setup(),
        pad_layout,
        pad_commitment.clone(),
        v_tr,
    )?;
    let zk_init_seed = squeeze_zk_init_seed(v_tr);

    // Stream 1 replay
    let s1_slots = pads_view.take(FULL_36L_MASKED_FIELDS)?;
    let mut checks = AppCheckCollector::new();
    let mut s1_io = ShakeMaskedIo::new(
        zk_init_seed,
        stream1_masked_fields,
        s1_slots.start,
        nonce24,
        nonce22,
        c_late_bytes,
    );
    let s1_out = replay_stream1_36l(&mut s1_io, &mut checks, reg)?;
    let chain_end = s1_io.finish()?;

    v_tr.append(&chain_end);
    v_tr.append_bytes(c_late_bytes);

    // Stream 2 replay
    struct VerifierS2<'a, 'b> {
        v_tr: &'a mut akita_transcript::VerifierChannel<'b>,
        pads_view: &'a mut CommittedPadsView<AkitaZkPadCommitment<F>>,
        fields: &'a [E],
        cursor: usize,
    }
    impl Stream2Driver for VerifierS2<'_, '_> {
        type Witness = Stream2Witness<'static>;
        fn witness(&self) -> Option<&Self::Witness> {
            None
        }
        fn emit_field<FVal: FnOnce(&Self::Witness) -> E>(
            &mut self,
            _: FVal,
        ) -> Result<Sym, ZkError> {
            let m_hat = *self
                .fields
                .get(self.cursor)
                .ok_or(ZkError::InvalidRelation {
                    reason: "truncated stream2_masked_fields",
                })?;
            self.cursor += 1;
            let slot = self.pads_view.take(1)?;
            akita_transcript::public_extensions::<F, E, _>(
                self.v_tr,
                ProtocolSiteId::default(),
                &[m_hat],
            )
            .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
            Ok(Sym::masked(m_hat, PadIndex(slot.start)))
        }
        fn draw_coin(&mut self) -> E {
            self.v_tr.challenge().expect("spongefish verifier coin")
        }
    }
    let mut drv = VerifierS2 {
        v_tr,
        pads_view: &mut pads_view,
        fields: stream2_masked_fields,
        cursor: 0,
    };
    let s2_out = drive_stream2_zero_leak(
        &mut drv,
        &mut checks,
        &s1_out.pub_ctx,
        &s1_out.ranges_v[32..],
        &s1_out.ranges_w[32..],
    )?;
    let full_out = close_stream1_with_stream2(&mut drv, &mut checks, s1_out, s2_out)?;
    if drv.cursor != stream2_masked_fields.len() {
        return Err(ZkError::InvalidRelation {
            reason: "trailing stream2_masked_fields",
        });
    }

    // 6-group Akita masked prefix lowering
    let claims: Vec<_> = full_out
        .points
        .iter()
        .zip(group_commitments)
        .map(|(pt, cm)| PolynomialGroupClaims::new(pt.clone(), vec![E::zero()], cm).unwrap())
        .collect();
    let group_stmt = GroupBatchStatement::new(
        bundle.selection,
        OpeningClaims::from_groups(claims).map_err(|e| ZkError::Whiteout(Box::new(e)))?,
    )
    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    let masked_openings: MaskedOpeningClaims<E> =
        full_out.group_claims.iter().map(|s| s.0.clone()).collect();
    let verified_prefix = bundle
        .verifier
        .lower_proved_masked_prefix(
            v_tr,
            &mut pads_view,
            group_stmt,
            masked_openings,
            compressor,
            BasisMode::Lagrange,
            proved_stage2,
        )
        .map_err(|e| ZkError::Whiteout(Box::new(e)))?;

    let aux_slots = pads_view.take(masked_auxiliary.len())?;
    akita_transcript::public_extensions::<F, E, _>(
        v_tr,
        ProtocolSiteId::default(),
        masked_auxiliary,
    )
    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    pads_view.finish()?;

    let mut relation = ResidualRelation::new(pad_layout.clone(), 1);
    let app_aux_used =
        full_out
            .checks
            .append_rows(masked_auxiliary, aux_slots.start, &mut relation)?;
    let akita_aux_slice = masked_auxiliary
        .get(app_aux_used..)
        .ok_or(ZkError::InvalidRelation {
            reason: "missing akita auxiliary slots",
        })?;
    let akita_aux_slots = PadSlots {
        start: aux_slots.start + app_aux_used,
        len: aux_slots.len - app_aux_used,
    };
    verified_prefix
        .rows(akita_aux_slice, akita_aux_slots)
        .append_rows(&mut relation)?;
    let residual_cm = residual_commitment_from_claim(verified_prefix.residual_claim());
    Ok((relation, residual_cm))
}

/// Public-key-only CPU verifier for `Full36lProof`: zero GPU, zero `weights.bin`, zero `Advice`!
pub fn verify_full_36l_zk(
    bundle: &ZkMultiBundle,
    pad_layout: &PadLayout,
    verifier_setup: &Q64VerifierSetup,
    reg: &Registration,
    stmt: &Full36lStatement,
    proof: &Full36lProof,
) -> Result<(), ZkError> {
    let profiles = bundle.group_profiles();
    let raw_groups = [
        stmt.c_in_bytes.as_slice(),
        stmt.c_out_bytes.as_slice(),
        proof.c_adv_bytes.as_slice(),
        proof.c_late_bytes.as_slice(),
        proof.c_trace_bytes.as_slice(),
        stmt.c_model_bytes.as_slice(),
    ];
    let group_commitments = profiles
        .iter()
        .zip(raw_groups)
        .map(|(&p, b)| decode_group_commitment(p, b))
        .collect::<Result<Vec<_>, _>>()?;

    let mut v_tr = new_verifier_channel(WHITEOUT_DOMAIN, &proof.masked_prefix_narg);
    let (relation, residual_cm) = lower_full_36l_relation_on_channel(
        bundle,
        pad_layout,
        verifier_setup,
        reg,
        stmt,
        &proof.pad_commitment,
        &group_commitments,
        &proof.c_adv_bytes,
        &proof.c_late_bytes,
        &proof.c_trace_bytes,
        &proof.stream1_masked_fields,
        proof.nonce24,
        proof.nonce22,
        &proof.stream2_masked_fields,
        &proof.masked_auxiliary,
        &[],
        &mut v_tr,
    )?;

    VerifierBackend::<Q64VerifierSetup>::verify_residual_inner(
        verifier_setup,
        &relation,
        pad_layout,
        &proof.pad_commitment.payload,
        Some(&residual_cm),
        &proof.akita_zk_proof,
        &mut v_tr,
    )?;
    v_tr.check_eof().map_err(|_| ZkError::TranscriptRejected)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lead::Advice;
    use crate::policy::Request;
    use crate::wire::Wire;
    use crate::zk::adv_table::{
        pack_adv_table, pack_token_group, ADV_GROUP_VARS, TOKEN_GROUP_VARS,
    };
    use std::path::Path;

    /// Replay a REAL bundled 36-layer 4B clear proof (`demo/sum.proof` + `demo/sum.json` + `demo/device.reg`,
    /// which contains `outside = 62`, `banks = 58`, `total_jumps = 17`, `changes = 292`, and shortlists!)
    /// through our FULL Stream 1 + Stream 2 + closure symbolic Whiteout engine and verify:
    /// 1. EVERY SINGLE ONE of the 36 layers' affine rows AND bilinear product rows in `ResidualRelation<E>`
    ///    is SATISFIED (`== 0`) — ZERO unconstrained scalars!
    /// 2. Tampering with `ones`, `tok_in`, `tok_out`, `screens`, `edits`, or `dirs` FAILS `ResidualRelation<E>`!
    #[test]
    fn real_4b_demo_sum_full_36l_zero_leak_algebraic_parity_and_tamper() {
        let reg = Registration::read(Path::new("demo/device.reg")).expect("read demo/device.reg");
        let req = Request::read(Path::new("demo/sum.json")).expect("read demo/sum.json");
        let proof_bytes = std::fs::read("demo/sum.proof").expect("read demo/sum.proof");

        // Parse real `Advice` and verify clear `Wire` replays cleanly while capturing the exact
        // 7,716 clear field messages into a symbolic `Wire`-backed `Stream1Io` adapter!
        let mut wire = Wire::open(&reg.pin, &req, &proof_bytes, false).expect("open wire");
        let advice = Advice::read(&mut wire, &req).expect("read advice");
        let c_adv = pack_adv_table(&req, &advice).expect("pack C_adv");
        let c_in_i16 = pack_token_group(&req.prompt).expect("pack C_in");
        let c_out_i16 = pack_token_group(&req.response).expect("pack C_out");

        // Adapter that reads real clear fields from `Wire`, masks them with deterministic pads,
        // and feeds them directly into `replay_stream1_36l`!
        struct WireMaskAdapter<'a> {
            wire: Wire<'a>,
            pads: Vec<E>,
            clear_fields: Vec<E>,
        }
        impl Stream1Io for WireMaskAdapter<'_> {
            fn next_field(&mut self) -> Result<Sym, ZkError> {
                let clear = self.wire.field().map_err(|_| ZkError::InvalidRelation {
                    reason: "wire field",
                })?;
                let idx = self.clear_fields.len();
                let pad = E::new(
                    F::from_u64((idx as u64 + 1) * 1_000_003 + 7),
                    F::from_u64((idx as u64 + 1) * 2_000_003 + 13),
                );
                self.pads.push(pad);
                self.clear_fields.push(clear);
                Ok(Sym::masked(clear + pad, PadIndex(idx)))
            }
            fn absorb_cm_late(&mut self) -> Result<(), ZkError> {
                let _ = self.wire.bytes(256).map_err(|_| ZkError::InvalidRelation {
                    reason: "wire cm_late",
                })?;
                Ok(())
            }
            fn guarded(&mut self, early: bool) -> Result<Vec<E>, ZkError> {
                self.wire
                    .guarded(early)
                    .map_err(|_| ZkError::InvalidRelation {
                        reason: "wire guarded",
                    })
            }
            fn draw(&mut self, n: usize) -> Vec<E> {
                self.wire.draw(n)
            }
        }

        let mut s1_io = WireMaskAdapter {
            wire,
            pads: Vec::with_capacity(FULL_36L_MASKED_FIELDS),
            clear_fields: Vec::with_capacity(FULL_36L_MASKED_FIELDS),
        };
        let mut checks = AppCheckCollector::new();
        let s1_out = replay_stream1_36l(&mut s1_io, &mut checks, &reg).expect("replay stream1");
        assert_eq!(s1_io.clear_fields.len(), FULL_36L_MASKED_FIELDS);

        let clear_terms =
            crate::zk::adv_table::compute_clear_advice_terms(&s1_out.pub_ctx, &advice);
        let witness_ref = Stream2Witness {
            req: &req,
            advice: &advice,
            c_adv: &c_adv,
            c_in_i16: &c_in_i16,
            c_out_i16: &c_out_i16,
            clear_terms: &clear_terms,
            gpu: None,
        };
        let witness_static: &'static Stream2Witness<'static> =
            unsafe { std::mem::transmute(&witness_ref) };

        struct TestS2 {
            pads: Vec<E>,
            wit: &'static Stream2Witness<'static>,
            coin_idx: u64,
        }
        impl Stream2Driver for TestS2 {
            type Witness = Stream2Witness<'static>;
            fn witness(&self) -> Option<&Self::Witness> {
                Some(self.wit)
            }
            fn emit_field<FVal: FnOnce(&Self::Witness) -> E>(
                &mut self,
                f: FVal,
            ) -> Result<Sym, ZkError> {
                let clear = f(self.wit);
                let idx = self.pads.len();
                let pad = E::new(
                    F::from_u64((idx as u64 + 1) * 3_000_017 + 19),
                    F::from_u64((idx as u64 + 1) * 4_000_037 + 29),
                );
                self.pads.push(pad);
                Ok(Sym::masked(clear + pad, PadIndex(idx)))
            }
            fn draw_coin(&mut self) -> E {
                self.coin_idx += 1;
                E::new(
                    F::from_u64(self.coin_idx * 97 + 11),
                    F::from_u64(self.coin_idx * 131 + 19),
                )
            }
            fn eval_sym(&self, sym: &Sym) -> E {
                sym.evaluate(&self.pads).expect("test pad index")
            }
        }
        let mut drv = TestS2 {
            pads: s1_io.pads,
            wit: witness_static,
            coin_idx: 1,
        };
        let s2_out = drive_stream2_zero_leak(
            &mut drv,
            &mut checks,
            &s1_out.pub_ctx,
            &s1_out.ranges_v[32..],
            &s1_out.ranges_w[32..],
        )
        .expect("stream2");
        let full_out = close_stream1_with_stream2(&mut drv, &mut checks, s1_out, s2_out)
            .expect("close stream1+2");

        // Evaluate EVERY affine row and EVERY product row of the entire 36-layer ResidualRelation<E>!
        let base_pads = drv.pads;
        let base_len = base_pads.len();
        let (aux_count, ops) = full_out.checks.shape(base_len);
        let aux_vals = full_out.checks.compute_auxiliary(&base_pads).unwrap();
        assert_eq!(aux_vals.len(), aux_count);
        let mut all_pads = base_pads.clone();
        for i in 0..aux_count {
            all_pads.push(E::new(
                F::from_u64(9_000_001 + i as u64 * 17),
                F::from_u64(7_000_003 + i as u64 * 31),
            ));
        }
        let masked_aux: Vec<E> = aux_vals
            .iter()
            .zip(&all_pads[base_len..])
            .map(|(&v, &p)| v + p)
            .collect();
        let layout = PadLayout {
            num_pads: all_pads.len(),
            auxiliary: base_len..all_pads.len(),
            operand_pads: ops.into_iter().collect(),
        };
        let mut rel = ResidualRelation::new(layout, 1);
        full_out
            .checks
            .append_rows(&masked_aux, base_len, &mut rel)
            .unwrap();
        let w = [E::zero()];
        for (idx, row) in rel.affine.iter().enumerate() {
            let val = row.evaluate(&all_pads, &w).unwrap();
            assert!(
                val.is_zero(),
                "36-layer affine row {idx} FAILED (nonzero residual {val:?})"
            );
        }
        for (idx, prod) in rel.products.iter().enumerate() {
            let mut acc = E::zero();
            for pair in std::iter::once(&prod.first).chain(&prod.rest) {
                let xv = match pair.x {
                    jolt_zk::masking::ProductOperand::Masked(op) => op.masked - all_pads[op.pad.0],
                    _ => unreachable!(),
                };
                let yv = pair.y.evaluate(&all_pads, &w).unwrap();
                acc += xv * yv;
            }
            let zv = prod.z.evaluate(&all_pads, &w).unwrap();
            assert_eq!(acc, zv, "36-layer product row {idx} FAILED (lhs != rhs)");
        }
        // Also verify `C_in`, `C_out`, `C_adv` group opening claims match direct MLEs bit-for-bit!
        assert_eq!(
            full_out.group_claims[0].evaluate(&all_pads).unwrap(),
            crate::zk::eval_signed_mle(&c_in_i16, &full_out.points[0]),
            "C_in opening claim mismatch"
        );
        assert_eq!(
            full_out.group_claims[1].evaluate(&all_pads).unwrap(),
            crate::zk::eval_signed_mle(&c_out_i16, &full_out.points[1]),
            "C_out opening claim mismatch"
        );
        assert_eq!(
            full_out.group_claims[2].evaluate(&all_pads).unwrap(),
            crate::zk::eval_signed_mle(&c_adv, &full_out.points[2]),
            "C_adv opening claim mismatch"
        );
        let total_pairs: usize = rel.products.iter().map(|p| 1 + p.rest.len()).sum();
        eprintln!(
            "REAL 4B 36-LAYER DEMO/SUM PARITY 100% PASSED! base_pads={}, aux_pads={}, affine_rows={}, product_rows={}, total_pairs={}",
            base_len,
            aux_count,
            rel.affine.len(),
            rel.products.len(),
            total_pairs,
        );
        assert!(
            total_pairs < 960,
            "app product pairs {total_pairs} too close to MAX_PRODUCT_SUMCHECK_VARS = 1024"
        );
    }

    #[test]
    fn full_36l_6group_whiteout_plan_check() {
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(|| {
                for &(cut, d_res) in &[(4u32, 256usize), (3, 128), (4, 128), (3, 256)] {
                    let t0 = Instant::now();
                    let bundle = match ZkMultiBundle::plan(
                        &[TOKEN_GROUP_VARS, TOKEN_GROUP_VARS, ADV_GROUP_VARS, 26, 30, 32],
                        cut,
                        d_res,
                    ) {
                        Ok(b) => b,
                        Err(e) => {
                            eprintln!("plan(cut={cut}, d_res={d_res}) err: {e}");
                            continue;
                        }
                    };
                    let layout = compute_full_36l_pad_layout(&bundle).unwrap();
                    match bundle.build_zk_tail(&layout) {
                        Ok((plan, _pp, _sig, _har)) => {
                            eprintln!(
                                "OK FULL 36L 6-GROUP [13,13,22,26,30,32] cut={cut} d_res={d_res} in {:.2}s: num_pads={}, base={}, aux={}, ops={}, nu_z={}, sigma={}, z_linf={}",
                                t0.elapsed().as_secs_f64(),
                                layout.num_pads,
                                layout.auxiliary.start,
                                layout.auxiliary.len(),
                                layout.operand_pads.len(),
                                plan.projection.nu_z(),
                                plan.sigma,
                                plan.z_linf_bound,
                            );
                            return;
                        }
                        Err(e) => {
                            eprintln!(
                                "tail(cut={cut}, d_res={d_res}) err: {e} (num_pads={}, aux={}, ops={})",
                                layout.num_pads,
                                layout.auxiliary.len(),
                                layout.operand_pads.len(),
                            );
                        }
                    }
                }
                panic!("no valid (cut, d_res) found");
            })
            .unwrap()
            .join()
            .unwrap();
    }
}
