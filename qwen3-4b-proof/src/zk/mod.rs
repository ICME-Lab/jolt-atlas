//! Statistical zero-knowledge Whiteout compiler for `qwen3-4b-proof` over `Q64Ext2Profile`
//! ($p = 2^{64} - 59$, $E = \mathbb{F}_{p^2}$, 169-bit ADPS16 quantum Core-SVP).
//!
//! Eliminates all four public witness disclosures in `lead::Advice`:
//! 1. **Leak 1 (`ones[32]`):** Replaced by an `eq`-weighted degree-3 Booleanity sumcheck over
//!    the `CNT` bit-columns (zero clear popcounts).
//! 2. **Leak 2 (`dirs`, `edits`, `jumps`):** Replaced by fixed-capacity padded private sparse
//!    edits (`sign in {-1, 0, +1}`) and predecessor jumps (`v in {-2, -1, 0, +1, +2}`) via
//!    degree-3 `eq`-sumchecks (zero leakage of `outside` or `changes`).
//! 3. **Leak 3 (plaintext input token IDs):** Bound to statement-fixed 256-byte LHL-salted
//!    commitment $C_{\mathrm{in}}$ (matching `zkarc-akita-commit::Q64Committer` byte-for-byte)
//!    via a 1,024-read LogUp embedding lookup into $T_{\mathrm{emb}}(j) = \langle W_{\mathrm{emb}}[j], p.\mathrm{channel}\rangle$.
//! 4. **Leak 4 (plaintext `screens` and output token IDs):** Bound to statement-fixed 256-byte
//!    LHL-salted commitment $C_{\mathrm{out}}$ via fixed-capacity padded private greedy shortlists
//!    (exact rounding + lower-ID tie-breaking + 40-bit non-negative gap Booleanity) and
//!    teacher-forcing continuity `active * (1 - is_last) * (tok_in[t+1] - tok_out[t]) == 0`.
//!
//! Every application IOP field message $\widehat{m}_i = m_i + p_i$ is masked under upfront
//! committed Whiteout pads $\mathbf{t}_{\mathsf{p}}$, all checks lower into `ResidualRelation<E>`,
//! and the three signed witness groups (`lookup_hist`, `trace`, `model`) open via Akita's
//! masked prefix (`prove_masked_prefix`) closed by Whiteout's $\ell_2$ $\Sigma$-protocol and
//! two-group clear completion (`CompletionFp64Z19`/`Z20` + `CompletionFp64Aux2`).

pub mod adv_checks;
pub mod adv_table;
pub mod full_36l;
pub mod gpu_source;
pub mod poly_sc;
pub mod schedule;
pub mod shake_transcript;
pub mod sym;
pub mod token_commit;
pub mod transformer;
pub mod zero_leak;

use crate::model::{T, V};
use crate::zk::schedule::{Q64CompletionHarness, ZkJointBundle, ZkWord};
use crate::zk::sym::{sym_evaluate_sumcheck, AppCheckCollector, Sym};
use crate::zk::token_commit::{Q64TokenCommitter, TokenCommitment, TokenOpening};
use crate::zk::zero_leak::{
    eval_shifted_tokens_mle, greedy_tie_break_gap, pack_shortlist_range_bits, prove_eq_booleanity,
    prove_private_edits_sumcheck, prove_private_jumps_sumcheck, replay_emb_logup,
    replay_eq_booleanity, replay_private_edits_and_jumps, replay_private_greedy_shortlist,
    replay_teacher_forcing_continuity, PrivateEditEntry, PrivateJumpEntry, PrivateShortlistEntry,
};
use akita_cpu_backend::custom_source::SignedBlockPoly;
use akita_cpu_backend::{CommitmentHandle, CpuBackend, GroupContext};
use akita_params::{BasisMode, GroupCommitPhaseParams, PrecommittedGroupProfiles};
use akita_prover::{prove_masked_prefix, SelectedProverOpeningData};
use akita_transcript::{
    new_prover_channel, new_verifier_channel, ProtocolSiteId, ProverChannel, VerifierChannel,
};
use akita_types::{
    Commitment, CommittedGroup, GroupBatchStatement, MaskedOpeningClaims, OpeningClaims,
    PolynomialGroupClaims, RingVec,
};
use akita_zk::backend::{residual_commitment_from_opening, AkitaZkProof, AkitaZkProveTimingsNs};
use akita_zk::completion::{AkitaCompletionCommitment, AkitaCompletionProof, CompletionFp64Aux2};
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
use jolt_transcript::FieldTranscript;
use jolt_zk::masking::{
    CommittedPadsView, OperandShapeDomain, PadIndex, PadLayout, ResidualRelation, ResidualRows,
    ZkError,
};
use qwen3_akita::{E, F, P};
use rand_core::{CryptoRng, RngCore};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::sync::Arc;

/// Domain tag for the unified Whiteout Qwen3-4B transcript.
pub const WHITEOUT_DOMAIN: &[u8] = b"qwen3-4b-whiteout-q64ext2-v1";

/// Fixed public zero-leak geometry of the masked application IOP.
/// None of these capacities depend on secret witness counts (`ones`, `outside`, `changes`, `screens`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZkAppGeometry {
    /// Log2 bit-table size for Leak 1 (`eq`-Booleanity on `CNT` bit-columns).
    pub bool_bits: usize,
    /// Log2 padded capacity for Leak 2 sparse height edits (`2^edit_bits`, e.g. `12` -> 4,096).
    pub edit_bits: usize,
    /// Log2 padded capacity for Leak 2 predecessor jumps (`2^jump_bits`, e.g. `8` -> 256).
    pub jump_bits: usize,
    /// Log2 padded capacity for Leak 4 greedy shortlists (`2^shortlist_bits`, e.g. `10` -> 1,024 or `14` -> 16,384).
    pub shortlist_bits: usize,
}

impl ZkAppGeometry {
    /// Compact geometry for fast local CPU tests (`2^10` bits, `2^8` edits, `2^6` jumps, `2^6` shortlists).
    pub const COMPACT_TEST: Self = Self {
        bool_bits: 10,
        edit_bits: 8,
        jump_bits: 6,
        shortlist_bits: 6,
    };

    /// Full Qwen3-4B production geometry covering `history.json` (`1024/1001/1`) and zkARc prompts
    /// with zero witness leakage (`4,096` edits, `256` jumps, `4,096` shortlist entries).
    pub const PRODUCTION_4B: Self = Self {
        bool_bits: 14,
        edit_bits: 12,
        jump_bits: 8,
        shortlist_bits: 12,
    };
}

/// Zero-IO public statement for a statistically ZK Qwen3-4B inference proof.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZkInferenceStatement {
    /// Pinned SHA-256 registration digest of the quantized Qwen3-4B weights (`PIN`).
    pub model_pin: [u8; 32],
    /// Statement-fixed 256-byte LHL-salted commitment to padded input tokens $C_{\mathrm{in}}$.
    pub c_in: TokenCommitment,
    /// Statement-fixed 256-byte LHL-salted commitment to padded output tokens $C_{\mathrm{out}}$.
    pub c_out: TokenCommitment,
    /// Fixed public token capacity log2 (`9` for 512-token Jolt `TrustedAdvice`, `10` for `T = 1024`).
    pub padded_dim_log2: u8,
    /// Fixed public zero-leak application geometry.
    pub app_geometry: ZkAppGeometry,
}

/// Complete serialized Whiteout statistical-ZK proof for Qwen3-4B (`Q64Ext2Profile`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ZkInferenceProof {
    /// Compressed hiding pad commitment `cm(t_p)` (256 bytes).
    pub pad_commitment: AkitaZkPadCommitment<F>,
    /// Proof-local LHL-salted Akita group commitments (`3 * 256 = 768` raw canonical bytes).
    pub group_commitment_bytes: Vec<Vec<u8>>,
    /// All masked application IOP field messages `m_hat = m + p` (in exact replay order).
    pub masked_app_fields: Vec<E>,
    /// Masked evaluation claims for the 3 Akita groups (`[hist_eval, trace_eval, model_eval]`).
    pub masked_group_evals: Vec<E>,
    /// Raw Spongefish NARG bytes emitted by `prove_masked_prefix` through cut level `k`.
    pub masked_prefix_narg: Vec<u8>,
    /// Masked auxiliary values for application nonlinear checks + Akita prefix stage checks.
    pub masked_auxiliary: Vec<E>,
    /// Whiteout Σ-protocol + two-group clear completion proof (`CompletionFp64Z* + Aux2`).
    pub akita_zk_proof: AkitaZkProof<F, AkitaCompletionCommitment, AkitaCompletionProof, E>,
}

/// Exact serialized byte-size breakdown of a [`ZkInferenceProof`].
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct ZkProofSizeBreakdown {
    pub total_bytes: usize,
    pub pad_commitment_bytes: usize,
    pub group_commitments_bytes: usize,
    pub masked_app_fields_bytes: usize,
    pub masked_prefix_narg_bytes: usize,
    pub masked_auxiliary_bytes: usize,
    pub sigma_bytes: usize,
    pub completion_bytes: usize,
}

impl ZkInferenceProof {
    /// Encode to canonical compact binary wire bytes (`postcard`).
    pub fn to_bytes(&self) -> Result<Vec<u8>, ZkError> {
        postcard::to_allocvec(self).map_err(|_| ZkError::InvalidRelation {
            reason: "failed to serialize ZkInferenceProof",
        })
    }

    /// Decode from canonical compact binary wire bytes (`postcard`).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ZkError> {
        postcard::from_bytes(bytes).map_err(|_| ZkError::InvalidRelation {
            reason: "failed to deserialize ZkInferenceProof",
        })
    }

    /// Measure exact per-component serialized byte counts.
    pub fn size_breakdown(&self) -> Result<ZkProofSizeBreakdown, ZkError> {
        fn ser<S: Serialize>(v: &S) -> usize {
            postcard::to_allocvec(v).map(|b| b.len()).unwrap_or(0)
        }
        Ok(ZkProofSizeBreakdown {
            total_bytes: self.to_bytes()?.len(),
            pad_commitment_bytes: ser(&self.pad_commitment),
            group_commitments_bytes: ser(&self.group_commitment_bytes),
            masked_app_fields_bytes: ser(&self.masked_app_fields) + ser(&self.masked_group_evals),
            masked_prefix_narg_bytes: self.masked_prefix_narg.len(),
            masked_auxiliary_bytes: ser(&self.masked_auxiliary),
            sigma_bytes: ser(&self.akita_zk_proof.sigma),
            completion_bytes: ser(&self.akita_zk_proof.completion),
        })
    }
}

/// Prover timings for a full Whiteout Qwen3-4B statistical-ZK proof.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct ZkProveTimings {
    pub commit_ms: f64,
    pub pad_commit_ms: f64,
    pub app_iop_ms: f64,
    pub masked_prefix_ms: f64,
    pub sigma_ms: f64,
    pub completion_ms: f64,
    pub total_ms: f64,
    pub sigma_attempts: usize,
}

/// Private witness payload for all four zero-leak application checks plus the 3 signed tables.
pub struct ZkAppWitness<'a> {
    pub cnt_bits: &'a [u8],
    pub edits: &'a [PrivateEditEntry],
    pub jumps: &'a [PrivateJumpEntry],
    pub shortlists: &'a [PrivateShortlistEntry],
    pub tok_in: &'a [u32],
    pub tok_out: &'a [u32],
    pub active: &'a [u8; T],
    pub is_last: &'a [u8; T],
    pub emb_table: &'a [E],
}

/// Pre-committed group triple for reusing a cached model commitment across proofs.
pub struct PrecommittedGroups {
    pub commitments: [CommittedGroup<F>; 3],
    pub handles: [CommitmentHandle<F, E>; 3],
}

/// Exact public evaluation points for the 3 signed Akita groups (`[lookup_hist, trace, model]`).
#[derive(Clone, Debug)]
pub struct ZkAppReplayOutput {
    pub points: [Vec<E>; 3],
    pub group_claims: [Sym; 3],
    pub checks: AppCheckCollector,
}

/// Transcript adapter for `replay_app_masked_iop`.
pub trait ZkMaskedIo {
    fn next_masked(&mut self) -> Result<Sym, ZkError>;
    fn draw_coin(&mut self) -> E;
}

/// Encode a `CommittedGroup<F>`'s 32 terminal field coefficients to 256 canonical LE bytes.
pub fn encode_group_commitment(cm: &CommittedGroup<F>) -> Vec<u8> {
    cm.rows()
        .coeffs()
        .iter()
        .flat_map(|c| c.to_canonical_u64().to_le_bytes())
        .collect()
}

/// Reconstruct a `CommittedGroup<F>` from its 256 canonical LE bytes and fixed schedule profile.
pub fn decode_group_commitment(
    profile: GroupCommitPhaseParams,
    bytes: &[u8],
) -> Result<CommittedGroup<F>, ZkError> {
    let plan = profile
        .outer_compression_plan()
        .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    let expected = 8 * plan.terminal_coefficients();
    if bytes.len() != expected {
        return Err(ZkError::InvalidRelation {
            reason: "group commitment byte length mismatch",
        });
    }
    let mut coeffs = Vec::with_capacity(plan.terminal_coefficients());
    for &chunk in bytes.as_chunks::<8>().0 {
        let v = u64::from_le_bytes(chunk);
        if v >= P {
            return Err(ZkError::InvalidRelation {
                reason: "noncanonical field element in group commitment",
            });
        }
        coeffs.push(F::from_u64(v));
    }
    let ring = plan
        .maps()
        .last()
        .ok_or(ZkError::InvalidRelation {
            reason: "missing outer compression map",
        })?
        .ring_dimension();
    let ring_vec = RingVec::from_coeffs_with_ring_dim(coeffs, ring)
        .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    CommittedGroup::new(profile, Commitment::new(ring_vec))
        .map_err(|e| ZkError::Whiteout(Box::new(e)))
}

fn bundle_group_profiles(bundle: &ZkJointBundle) -> [GroupCommitPhaseParams; 3] {
    [
        bundle.producer_catalogs[0]
            .catalog()
            .rows()
            .next()
            .unwrap()
            .profiles()
            .final_group,
        bundle.producer_catalogs[1]
            .catalog()
            .rows()
            .next()
            .unwrap()
            .profiles()
            .final_group,
        bundle.schedule.root.params.own_group().profile,
    ]
}

/// Replay the complete zero-leak application masked IOP covering all four `lead::Advice` leaks.
pub fn replay_app_masked_iop<Io: ZkMaskedIo>(
    geom: ZkAppGeometry,
    group_vars: [usize; 3],
    io: &mut Io,
) -> Result<ZkAppReplayOutput, ZkError> {
    let mut checks = AppCheckCollector::new();

    // 1. Leak 1 closed: eq-weighted Booleanity sumcheck over `CNT` bit-columns (0 leaked popcounts).
    let tau_bool: Vec<E> = (0..geom.bool_bits).map(|_| io.draw_coin()).collect();
    let (_bool_pt, b_eval) = replay_eq_booleanity(geom.bool_bits, &tau_bool, io, &mut checks)?;

    // 2. Leak 2 closed: fixed-capacity padded private `edits` (`{-1,0,+1}`) and `jumps` (`{-2..+2}`).
    let leak2 = replay_private_edits_and_jumps(geom.edit_bits, geom.jump_bits, io, &mut checks)?;

    // 3. Leak 4a closed: fixed-capacity padded private greedy shortlist (exact rounding + lower-ID tie-break).
    let shortlist = replay_private_greedy_shortlist(geom.shortlist_bits, io, &mut checks)?;

    // 4. Leak 3 & 4b closed: teacher-forcing continuity sumcheck over 10-var padded token slots.
    let tau_tf: Vec<E> = (0..10).map(|_| io.draw_coin()).collect();
    let cont = replay_teacher_forcing_continuity(&tau_tf, io, &mut checks)?;

    // 5. Leak 3 closed: 1,024-read LogUp embedding lookup binding hidden `tok_in` to `W_emb`.
    let alpha_emb = io.draw_coin();
    let beta_emb = io.draw_coin();
    let tau_in: Vec<E> = (0..10).map(|_| io.draw_coin()).collect();
    let tau_tab: Vec<E> = (0..18).map(|_| io.draw_coin()).collect();
    let emb = replay_emb_logup(alpha_emb, beta_emb, &tau_in, &tau_tab, io, &mut checks)?;

    // 6. Linear aggregation binding all 4 zero-leak claims into the application summary.
    let mix = io.draw_coin();
    let app_summary = io.next_masked()?;
    let mut expected_summary = b_eval;
    let mut pw = mix;
    expected_summary.add_scaled_assign(&leak2.edit_sign_eval, pw);
    pw *= mix;
    expected_summary.add_scaled_assign(&leak2.jump_v_eval, pw);
    pw *= mix;
    expected_summary.add_scaled_assign(&shortlist.win_id_eval, pw);
    pw *= mix;
    expected_summary.add_scaled_assign(&shortlist.gap_eval, pw);
    pw *= mix;
    expected_summary.add_scaled_assign(&cont.tok_in_shifted_eval, pw);
    pw *= mix;
    expected_summary.add_scaled_assign(&cont.tok_out_eval, pw);
    pw *= mix;
    expected_summary.add_scaled_assign(&emb.weighted_emb_sum, pw);
    checks.assert_eq(&app_summary, &expected_summary);

    // 7. Draw the 3 signed group opening points and receive masked evaluation claims.
    let p0: Vec<E> = (0..group_vars[0]).map(|_| io.draw_coin()).collect();
    let p1: Vec<E> = (0..group_vars[1]).map(|_| io.draw_coin()).collect();
    let p2: Vec<E> = (0..group_vars[2]).map(|_| io.draw_coin()).collect();

    let g0 = io.next_masked()?;
    let g1 = io.next_masked()?;
    let g2 = io.next_masked()?;

    let lin_w = io.draw_coin();
    let lin_target = io.next_masked()?;
    let mut lin_comb = g0.mul_pub(lin_w);
    lin_comb.add_scaled_assign(&g1, lin_w * lin_w);
    lin_comb.add_scaled_assign(&g2, lin_w * lin_w * lin_w);
    checks.assert_eq(&lin_target, &lin_comb);

    Ok(ZkAppReplayOutput {
        points: [p0, p1, p2],
        group_claims: [g0, g1, g2],
        checks,
    })
}

/// Deterministic pad-layout counter for the unified zero-leak application IOP + Akita masked prefix.
pub fn compute_unified_pad_layout(
    bundle: &ZkJointBundle,
    geom: ZkAppGeometry,
) -> Result<PadLayout, ZkError> {
    let seed = bundle.pcs_setup.expanded.descriptor().setup_seed.clone();
    let comp = TwoLevelBinaryCompression::<F, 64, 32, 4>::new(
        seed.seed,
        bundle
            .geometry
            .commitment_len()
            .map_err(|e| ZkError::Whiteout(Box::new(e)))?,
    )
    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;

    struct CountIo {
        view: CommittedPadsView<()>,
        coin_idx: u64,
    }
    impl ZkMaskedIo for CountIo {
        fn next_masked(&mut self) -> Result<Sym, ZkError> {
            let slot = self.view.take(1)?;
            Ok(Sym::masked(E::zero(), PadIndex(slot.start)))
        }
        fn draw_coin(&mut self) -> E {
            self.coin_idx += 1;
            E::new(
                F::from_u64(self.coin_idx * 7 + 3),
                F::from_u64(self.coin_idx * 13 + 5),
            )
        }
    }
    let mut count_io = CountIo {
        view: CommittedPadsView::counting(),
        coin_idx: 1,
    };
    let app_out = replay_app_masked_iop(geom, bundle.vars, &mut count_io)?;
    let mut count_view = count_io.view;

    let profiles = bundle_group_profiles(bundle);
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
    let claims: Vec<_> = app_out
        .points
        .iter()
        .zip(&commitments)
        .map(|(pt, cm)| PolynomialGroupClaims::new(pt.clone(), vec![E::zero()], cm).unwrap())
        .collect();
    let stmt = GroupBatchStatement::new(
        bundle.selection,
        OpeningClaims::from_groups(claims).unwrap(),
    )
    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    let masked_openings: MaskedOpeningClaims<E> =
        app_out.group_claims.iter().map(|s| s.0.clone()).collect();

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
    let (app_aux_count, app_operands) = app_out.checks.shape(base_pads);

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

pub(crate) fn absorb_zk_statement_pub<Tr: FieldTranscript<E>>(
    tr: &mut Tr,
    stmt: &ZkInferenceStatement,
    group_commitments: &[CommittedGroup<F>],
) {
    absorb_zk_statement(tr, stmt, group_commitments);
}

fn absorb_zk_statement<Tr: FieldTranscript<E>>(
    tr: &mut Tr,
    stmt: &ZkInferenceStatement,
    group_commitments: &[CommittedGroup<F>],
) {
    tr.append(&stmt.model_pin);
    tr.append_bytes(&stmt.c_in.bytes);
    tr.append_bytes(&stmt.c_out.bytes);
    tr.append(&u64::from(stmt.padded_dim_log2).to_le_bytes());
    tr.append(&(stmt.app_geometry.bool_bits as u64).to_le_bytes());
    tr.append(&(stmt.app_geometry.edit_bits as u64).to_le_bytes());
    tr.append(&(stmt.app_geometry.jump_bits as u64).to_le_bytes());
    tr.append(&(stmt.app_geometry.shortlist_bits as u64).to_le_bytes());
    for cm in group_commitments {
        for coeff in cm.rows().coeffs() {
            tr.append(&coeff.to_canonical_u64().to_le_bytes());
        }
    }
}

/// Evaluate a signed `i16` slice of length `2^n` as a multilinear polynomial over `E`
/// using factorized `O(2^{n/2})` memory and parallel rayon reduction (exact match with
/// `akita_params::lagrange_weights(&point)` up to `n = 32` without allocating `2^32` weights).
pub fn eval_signed_mle(values: &[i16], point: &[E]) -> E {
    use rayon::prelude::*;
    let n = point.len();
    assert_eq!(values.len(), 1usize << n);
    let mid = n / 2;
    let w_lo = crate::wire::eq(&point[..mid]);
    let w_hi = crate::wire::eq(&point[mid..]);
    let len_lo = w_lo.len();
    values
        .par_chunks_exact(len_lo)
        .zip(w_hi.par_iter())
        .map(|(chunk, &wh)| {
            let mut inner = E::zero();
            for (&w, &v) in w_lo.iter().zip(chunk) {
                if v != 0 {
                    inner += crate::wire::scale(w, i64::from(v));
                }
            }
            wh * inner
        })
        .reduce(E::zero, |a, b| a + b)
}

/// Prove the degree-3 batched sumcheck for `replay_teacher_forcing_continuity`.
#[allow(clippy::too_many_arguments)]
pub fn prove_continuity_sumcheck<FDraw>(
    active: &[u8; T],
    is_last: &[u8; T],
    tok_in: &[u32],
    tok_out: &[u32],
    tau: &[E],
    beta_al: E,
    beta_a: E,
    beta_l: E,
    mut draw_coin: FDraw,
) -> (Vec<[E; 3]>, Vec<E>, [E; 5])
where
    FDraw: FnMut([E; 3]) -> E,
{
    let mut eq_v = crate::wire::eq(tau);
    let mut a_v: Vec<E> = active
        .iter()
        .map(|&b| if b != 0 { E::one() } else { E::zero() })
        .collect();
    let mut l_v: Vec<E> = is_last
        .iter()
        .map(|&b| if b != 0 { E::one() } else { E::zero() })
        .collect();
    let mut al_v: Vec<E> = (0..T).map(|t| a_v[t] * (E::one() - l_v[t])).collect();
    let mut tin_v: Vec<E> = (0..T)
        .map(|t| {
            let v = if t + 1 < T {
                tok_in.get(t + 1).copied().unwrap_or(0)
            } else {
                0
            };
            crate::wire::num(i64::from(v))
        })
        .collect();
    let mut tout_v: Vec<E> = (0..T)
        .map(|t| crate::wire::num(i64::from(tok_out.get(t).copied().unwrap_or(0))))
        .collect();

    let half_inv = crate::wire::num(9223372036854775779);
    let six_inv = crate::wire::num(3074457345618258593);
    let mut msgs = Vec::with_capacity(10);
    let mut pt = Vec::with_capacity(10);
    let mut cur = T;
    for _ in 0..10 {
        let half = cur / 2;
        let mut s = [E::zero(); 4];
        for i in 0..half {
            let interp = |v: &[E], k: usize| {
                let (x0, x1) = (v[2 * i], v[2 * i + 1]);
                match k {
                    0 => x0,
                    1 => x1,
                    2 => x0 + x0 - x1,
                    _ => x1 + x1 - x0,
                }
            };
            for (k, slot) in s.iter_mut().enumerate() {
                let ev = interp(&eq_v, k);
                let av = interp(&a_v, k);
                let lv = interp(&l_v, k);
                let alv = interp(&al_v, k);
                let iv = interp(&tin_v, k);
                let ov = interp(&tout_v, k);
                let term = ev
                    * (alv * (iv - ov)
                        + beta_al * (alv - av * (E::one() - lv))
                        + beta_a * av * (av - E::one())
                        + beta_l * lv * (lv - E::one()));
                *slot += term;
            }
        }
        let c2 = (s[1] + s[2]) * half_inv - s[0];
        let c3 = (s[3] - s[2] + crate::wire::scale(s[0] - s[1], 3)) * six_inv;
        let msg = [s[0], c2, c3];
        let r = draw_coin(msg);
        msgs.push(msg);
        pt.push(r);
        let fold_arr = |v: &mut Vec<E>| {
            for i in 0..half {
                v[i] = v[2 * i] + (v[2 * i + 1] - v[2 * i]) * r;
            }
        };
        fold_arr(&mut eq_v);
        fold_arr(&mut a_v);
        fold_arr(&mut l_v);
        fold_arr(&mut al_v);
        fold_arr(&mut tin_v);
        fold_arr(&mut tout_v);
        cur = half;
    }
    debug_assert_eq!(tin_v[0], eval_shifted_tokens_mle(tok_in, &pt));
    (msgs, pt, [a_v[0], l_v[0], al_v[0], tin_v[0], tout_v[0]])
}

/// Prove a degree-3 LogUp sumcheck for `replay_emb_logup` over `n = 2^bits` entries.
#[allow(clippy::too_many_arguments)]
pub fn prove_logup_side<FDraw>(
    bits: usize,
    alpha: E,
    beta: E,
    tau: &[E],
    gamma: E,
    keys: &[E],
    vals: &[E],
    mults: &[E],
    mut draw_coin: FDraw,
) -> (Vec<[E; 3]>, Vec<E>, [E; 3])
where
    FDraw: FnMut([E; 3]) -> E,
{
    let n = 1usize << bits;
    let mut eq_v = crate::wire::eq(tau);
    // Parallel chunked Montgomery batch inversion (replaces n inversions with n/4096 inversions).
    let mut inv_v: Vec<E> = {
        use rayon::prelude::*;
        let denoms: Vec<E> = (0..n)
            .into_par_iter()
            .map(|i| alpha - keys[i] - beta * vals[i])
            .collect();
        let mut out = vec![E::zero(); n];
        let chunk_sz = 4096usize.min(n).max(1);
        denoms
            .par_chunks(chunk_sz)
            .zip(out.par_chunks_mut(chunk_sz))
            .for_each(|(ds, os)| {
                let mut pref = Vec::with_capacity(ds.len());
                let mut prod = E::one();
                for &d in ds {
                    pref.push(prod);
                    prod *= d;
                }
                let mut inv_prod = prod.inverse().expect("pole");
                for i in (0..ds.len()).rev() {
                    os[i] = inv_prod * pref[i];
                    inv_prod *= ds[i];
                }
            });
        out
    };
    let mut k_v = keys.to_vec();
    let mut v_v = vals.to_vec();
    let mut m_v = mults.to_vec();

    let half_inv = crate::wire::num(9223372036854775779);
    let six_inv = crate::wire::num(3074457345618258593);
    let mut msgs = Vec::with_capacity(bits);
    let mut pt = Vec::with_capacity(bits);
    let mut cur = n;
    for _ in 0..bits {
        let half = cur / 2;
        let s = if half >= 4096 {
            use rayon::prelude::*;
            (0..half)
                .into_par_iter()
                .fold(
                    || [E::zero(); 4],
                    |mut acc, i| {
                        let interp = |v: &[E], k: usize| {
                            let (x0, x1) = (v[2 * i], v[2 * i + 1]);
                            match k {
                                0 => x0,
                                1 => x1,
                                2 => x0 + x0 - x1,
                                _ => x1 + x1 - x0,
                            }
                        };
                        for (k, slot) in acc.iter_mut().enumerate() {
                            let ev = interp(&eq_v, k);
                            let inv = interp(&inv_v, k);
                            let kv = interp(&k_v, k);
                            let vv = interp(&v_v, k);
                            let mv = interp(&m_v, k);
                            *slot +=
                                ev * (inv * (alpha - kv - beta * vv) - E::one()) + gamma * mv * inv;
                        }
                        acc
                    },
                )
                .reduce(
                    || [E::zero(); 4],
                    |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]],
                )
        } else {
            let mut acc = [E::zero(); 4];
            for i in 0..half {
                let interp = |v: &[E], k: usize| {
                    let (x0, x1) = (v[2 * i], v[2 * i + 1]);
                    match k {
                        0 => x0,
                        1 => x1,
                        2 => x0 + x0 - x1,
                        _ => x1 + x1 - x0,
                    }
                };
                for (k, slot) in acc.iter_mut().enumerate() {
                    let ev = interp(&eq_v, k);
                    let inv = interp(&inv_v, k);
                    let kv = interp(&k_v, k);
                    let vv = interp(&v_v, k);
                    let mv = interp(&m_v, k);
                    *slot += ev * (inv * (alpha - kv - beta * vv) - E::one()) + gamma * mv * inv;
                }
            }
            acc
        };
        let c2 = (s[1] + s[2]) * half_inv - s[0];
        let c3 = (s[3] - s[2] + crate::wire::scale(s[0] - s[1], 3)) * six_inv;
        let msg = [s[0], c2, c3];
        let r = draw_coin(msg);
        msgs.push(msg);
        pt.push(r);
        if half >= 4096 {
            use rayon::prelude::*;
            let fold_par = |v: &mut Vec<E>| {
                let next: Vec<E> = v[..cur]
                    .par_chunks_exact(2)
                    .map(|p| p[0] + (p[1] - p[0]) * r)
                    .collect();
                v[..half].copy_from_slice(&next);
            };
            fold_par(&mut eq_v);
            fold_par(&mut inv_v);
            fold_par(&mut k_v);
            fold_par(&mut v_v);
            fold_par(&mut m_v);
        } else {
            let fold_arr = |v: &mut Vec<E>| {
                for i in 0..half {
                    v[i] = v[2 * i] + (v[2 * i + 1] - v[2 * i]) * r;
                }
            };
            fold_arr(&mut eq_v);
            fold_arr(&mut inv_v);
            fold_arr(&mut k_v);
            fold_arr(&mut v_v);
            fold_arr(&mut m_v);
        }
        cur = half;
    }
    (msgs, pt, [inv_v[0], k_v[0], v_v[0]])
}

fn draw_ext<Tr: FieldTranscript<E>>(tr: &mut Tr) -> E {
    tr.challenge().expect("spongefish extension challenge")
}

/// Commit ONLY the static model group (`group 2`, e.g. `2^32` signed weights) once at
/// registration/startup, optionally wrapping it in [`gpu_source::GpuSignedSource`] so
/// `prove_masked_prefix` dispatches `pack` and `fold_csr` directly to the GPU-resident table.
pub fn commit_model_group_with_gpu(
    bundle: &ZkJointBundle,
    backend: &CpuBackend<F, E>,
    model_table: &Arc<Vec<i16>>,
    gpu: Option<&Arc<gpu_source::GpuZkRuntime>>,
) -> Result<(CommittedGroup<F>, CommitmentHandle<F, E>), ZkError> {
    let profiles = bundle_group_profiles(bundle);
    let pre = PrecommittedGroupProfiles::from_profiles(vec![profiles[0], profiles[1]])
        .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    let poly = SignedBlockPoly::shared_i16(Arc::clone(model_table), bundle.vars[2])
        .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    let s2 = if let Some(gpu_rt) = gpu {
        backend
            .import_source(vec![gpu_source::GpuSignedSource {
                group_idx: 2,
                inner: poly,
                gpu: Arc::clone(gpu_rt),
            }])
            .map_err(|e| ZkError::Whiteout(Box::new(e)))?
    } else {
        backend
            .import_source(vec![poly])
            .map_err(|e| ZkError::Whiteout(Box::new(e)))?
    };
    let c2 = backend
        .commit(
            &bundle.joint_catalog,
            &s2,
            GroupContext::scheduler_with_precommitted_groups(&pre),
        )
        .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    Ok((c2.committed_group, c2.private_handle))
}

/// Commit ONLY the static model group (`group 2`, e.g. `2^32` signed weights) once at
/// registration/startup so its `(CommittedGroup, CommitmentHandle)` can be reused across
/// arbitrarily many requests without re-committing the 4B weights.
pub fn commit_model_group(
    bundle: &ZkJointBundle,
    backend: &CpuBackend<F, E>,
    model_table: &Arc<Vec<i16>>,
) -> Result<(CommittedGroup<F>, CommitmentHandle<F, E>), ZkError> {
    commit_model_group_with_gpu(bundle, backend, model_table, None)
}

/// Commit ONLY the per-request witness groups (`lookup_hist` group 0 and `trace` group 1),
/// optionally wrapping them in [`gpu_source::GpuSignedSource`], pairing with an
/// already-committed static `model` group 2.
pub fn commit_request_groups_with_gpu(
    bundle: &ZkJointBundle,
    backend: &CpuBackend<F, E>,
    late_table: &Arc<Vec<i16>>,
    trace_table: &Arc<Vec<i16>>,
    model_committed: (CommittedGroup<F>, CommitmentHandle<F, E>),
    gpu: Option<&Arc<gpu_source::GpuZkRuntime>>,
) -> Result<PrecommittedGroups, ZkError> {
    let p0 = SignedBlockPoly::shared_i16(Arc::clone(late_table), bundle.vars[0])
        .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    let p1 = SignedBlockPoly::shared_i16(Arc::clone(trace_table), bundle.vars[1])
        .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    let (s0, s1) = if let Some(gpu_rt) = gpu {
        let s0 = backend
            .import_source(vec![gpu_source::GpuSignedSource {
                group_idx: 0,
                inner: p0,
                gpu: Arc::clone(gpu_rt),
            }])
            .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
        let s1 = backend
            .import_source(vec![gpu_source::GpuSignedSource {
                group_idx: 1,
                inner: p1,
                gpu: Arc::clone(gpu_rt),
            }])
            .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
        (s0, s1)
    } else {
        let s0 = backend
            .import_source(vec![p0])
            .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
        let s1 = backend
            .import_source(vec![p1])
            .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
        (s0, s1)
    };
    let c0 = backend
        .commit(
            &bundle.producer_catalogs[0],
            &s0,
            GroupContext::scheduler_without_precommitted_groups(),
        )
        .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    let c1 = backend
        .commit(
            &bundle.producer_catalogs[1],
            &s1,
            GroupContext::scheduler_without_precommitted_groups(),
        )
        .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    Ok(PrecommittedGroups {
        commitments: [c0.committed_group, c1.committed_group, model_committed.0],
        handles: [c0.private_handle, c1.private_handle, model_committed.1],
    })
}

/// Commit ONLY the per-request witness groups (`lookup_hist` group 0 and `trace` group 1),
/// pairing them with an already-committed static `model` group 2.
pub fn commit_request_groups(
    bundle: &ZkJointBundle,
    backend: &CpuBackend<F, E>,
    late_table: &Arc<Vec<i16>>,
    trace_table: &Arc<Vec<i16>>,
    model_committed: (CommittedGroup<F>, CommitmentHandle<F, E>),
) -> Result<PrecommittedGroups, ZkError> {
    commit_request_groups_with_gpu(
        bundle,
        backend,
        late_table,
        trace_table,
        model_committed,
        None,
    )
}

/// Commit all 3 signed witness groups (`[lookup_hist, trace, model]`) with LHL hiding salts.
pub fn commit_signed_groups(
    bundle: &ZkJointBundle,
    backend: &CpuBackend<F, E>,
    group_tables: &[Arc<Vec<i16>>; 3],
) -> Result<PrecommittedGroups, ZkError> {
    let model = commit_model_group(bundle, backend, &group_tables[2])?;
    commit_request_groups(bundle, backend, &group_tables[0], &group_tables[1], model)
}

/// End-to-end statistical-ZK prover for the unified Qwen3-4B Whiteout protocol (`Q64Ext2Profile`).
#[allow(clippy::too_many_arguments)]
pub fn prove_zk_inference<R: RngCore + CryptoRng>(
    bundle: &ZkJointBundle,
    pad_layout: &PadLayout,
    pad_params: PadCommitmentParams,
    sigma: SigmaParams,
    harness: &Q64CompletionHarness,
    stmt: &ZkInferenceStatement,
    witness: &ZkAppWitness<'_>,
    group_tables: [Arc<Vec<i16>>; 3],
    rng: &mut R,
) -> Result<(ZkInferenceProof, ZkProveTimings), ZkError> {
    let backend = CpuBackend::<F, E>::new(Arc::clone(&bundle.pcs_setup.expanded))
        .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    let t_cm = std::time::Instant::now();
    let pre = commit_signed_groups(bundle, &backend, &group_tables)?;
    let commit_ms = t_cm.elapsed().as_secs_f64() * 1000.0;
    let (proof, mut timings) = prove_zk_inference_with_committed(
        bundle,
        &backend,
        pre,
        pad_layout,
        pad_params,
        sigma,
        harness,
        stmt,
        witness,
        &group_tables,
        rng,
    )?;
    timings.commit_ms = commit_ms;
    timings.total_ms += commit_ms;
    Ok((proof, timings))
}

/// Prove given already-committed 3 signed groups (allows reusing a cached model commitment).
#[allow(clippy::too_many_arguments)]
pub fn prove_zk_inference_with_committed<R: RngCore + CryptoRng>(
    bundle: &ZkJointBundle,
    backend: &CpuBackend<F, E>,
    committed: PrecommittedGroups,
    pad_layout: &PadLayout,
    pad_params: PadCommitmentParams,
    sigma: SigmaParams,
    harness: &Q64CompletionHarness,
    stmt: &ZkInferenceStatement,
    witness: &ZkAppWitness<'_>,
    group_tables: &[Arc<Vec<i16>>; 3],
    rng: &mut R,
) -> Result<(ZkInferenceProof, ZkProveTimings), ZkError> {
    prove_zk_inference_with_committed_and_gpu(
        bundle,
        backend,
        committed,
        pad_layout,
        pad_params,
        sigma,
        harness,
        stmt,
        witness,
        group_tables,
        None,
        rng,
    )
}

/// Prove given already-committed 3 signed groups with optional [`gpu_source::GpuZkRuntime`]
/// offloading `eval_signed_mle` + Akita root `pack`/`fold_csr` directly onto GPU-resident VRAM.
#[allow(clippy::too_many_arguments)]
pub fn prove_zk_inference_with_committed_and_gpu<R: RngCore + CryptoRng>(
    bundle: &ZkJointBundle,
    backend: &CpuBackend<F, E>,
    committed: PrecommittedGroups,
    pad_layout: &PadLayout,
    pad_params: PadCommitmentParams,
    sigma: SigmaParams,
    harness: &Q64CompletionHarness,
    stmt: &ZkInferenceStatement,
    witness: &ZkAppWitness<'_>,
    group_tables: &[Arc<Vec<i16>>; 3],
    gpu: Option<&Arc<gpu_source::GpuZkRuntime>>,
    rng: &mut R,
) -> Result<(ZkInferenceProof, ZkProveTimings), ZkError> {
    use std::time::Instant;
    let t_total = Instant::now();
    let geom = stmt.app_geometry;
    let seed = bundle.pcs_setup.expanded.descriptor().setup_seed.clone();
    let prover_setup = AkitaZkSetup::<Q64Ext2Profile, _>::new_verifier_only(
        seed,
        pad_params,
        pad_layout,
        Some((bundle.geometry.clone(), bundle.w_k_len)),
        sigma,
        harness.prover_pcs(),
    )
    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;

    let group_commitments: Vec<CommittedGroup<F>> = committed.commitments.to_vec();
    let group_commitment_bytes: Vec<Vec<u8>> = group_commitments
        .iter()
        .map(encode_group_commitment)
        .collect();
    let handles: Vec<CommitmentHandle<F, E>> = committed.handles.to_vec();

    // 1. Initialize unified Spongefish transcript, bind statement + group commitments, commit pads.
    let mut p_tr = new_prover_channel(WHITEOUT_DOMAIN);
    absorb_zk_statement(&mut p_tr, stmt, &group_commitments);

    let t_pad = Instant::now();
    let (mut pads, pad_commitment) =
        commit_pads(prover_setup.pad_setup(), pad_layout, &mut p_tr, rng)?;
    let pad_commit_ms = t_pad.elapsed().as_secs_f64() * 1000.0;

    let mut masked_app_fields: Vec<E> = Vec::new();
    let mut emit_masked =
        |tr: &mut ProverChannel,
         pads: &mut jolt_zk::masking::CommittedPads<E, akita_zk_prover::PadOpening<F, E>>,
         val: E|
         -> Result<Sym, ZkError> {
            let (slots, masked) = pads.mask(&[val])?;
            let m_hat = masked[0];
            akita_transcript::public_extensions::<F, E, _>(tr, ProtocolSiteId::default(), &[m_hat])
                .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
            masked_app_fields.push(m_hat);
            Ok(Sym::masked(m_hat, PadIndex(slots.start)))
        };

    // 2. Execute all four zero-leak application checks with every emitted message masked on-the-fly.
    let t_iop = Instant::now();
    let mut checks = AppCheckCollector::new();

    // 2a. Leak 1 closed: eq-Booleanity on CNT bit-columns.
    let tau_bool: Vec<E> = (0..geom.bool_bits).map(|_| draw_ext(&mut p_tr)).collect();
    let mut bool_goal = Sym::zero();
    let (_b_msgs, b_pt, b_eval_clear) = prove_eq_booleanity(witness.cnt_bits, &tau_bool, |msg| {
        let m0 = emit_masked(&mut p_tr, &mut pads, msg[0]).unwrap();
        let m1 = emit_masked(&mut p_tr, &mut pads, msg[1]).unwrap();
        let m2 = emit_masked(&mut p_tr, &mut pads, msg[2]).unwrap();
        let r = draw_ext(&mut p_tr);
        bool_goal = sym_evaluate_sumcheck(&bool_goal, &[m0, m1, m2], r, 3);
        r
    });
    let b_eval_sym = emit_masked(&mut p_tr, &mut pads, b_eval_clear)?;
    let eq_bool = crate::wire::eq_at(&tau_bool, &b_pt);
    checks.assert_mul(
        b_eval_sym.clone(),
        (&b_eval_sym - &Sym::one()).mul_pub(eq_bool),
        bool_goal,
    );

    // 2b. Leak 2 closed: fixed-capacity padded private `edits` (`{-1,0,+1}`) and `jumps` (`{-2..+2}`).
    let tau_e: Vec<E> = (0..geom.edit_bits).map(|_| draw_ext(&mut p_tr)).collect();
    let beta_e = draw_ext(&mut p_tr);
    let mut goal_e = Sym::zero();
    let (_e_msgs, pt_e, e_fin) =
        prove_private_edits_sumcheck(geom.edit_bits, witness.edits, &tau_e, beta_e, |msg| {
            let m0 = emit_masked(&mut p_tr, &mut pads, msg[0]).unwrap();
            let m1 = emit_masked(&mut p_tr, &mut pads, msg[1]).unwrap();
            let m2 = emit_masked(&mut p_tr, &mut pads, msg[2]).unwrap();
            let r = draw_ext(&mut p_tr);
            goal_e = sym_evaluate_sumcheck(&goal_e, &[m0, m1, m2], r, 3);
            r
        });
    let s_eval_sym = emit_masked(&mut p_tr, &mut pads, e_fin[0])?;
    let s2_eval_sym = emit_masked(&mut p_tr, &mut pads, e_fin[1])?;
    let eq_e = crate::wire::eq_at(&tau_e, &pt_e);
    let mut partner_s = (&s2_eval_sym - &Sym::one()).mul_pub(eq_e * beta_e);
    partner_s.add_scaled_assign(&s_eval_sym, -eq_e);
    let mut rhs_e = goal_e;
    rhs_e.add_scaled_assign(&s2_eval_sym, -eq_e);
    checks.assert_mul(s_eval_sym.clone(), partner_s, rhs_e);

    let tau_j: Vec<E> = (0..geom.jump_bits).map(|_| draw_ext(&mut p_tr)).collect();
    let beta_j = draw_ext(&mut p_tr);
    let beta_j2 = beta_j * beta_j;
    let mut goal_j = Sym::zero();
    let (_j_msgs, pt_j, j_fin) =
        prove_private_jumps_sumcheck(geom.jump_bits, witness.jumps, &tau_j, beta_j, |msg| {
            let m0 = emit_masked(&mut p_tr, &mut pads, msg[0]).unwrap();
            let m1 = emit_masked(&mut p_tr, &mut pads, msg[1]).unwrap();
            let m2 = emit_masked(&mut p_tr, &mut pads, msg[2]).unwrap();
            let r = draw_ext(&mut p_tr);
            goal_j = sym_evaluate_sumcheck(&goal_j, &[m0, m1, m2], r, 3);
            r
        });
    let v_eval_sym = emit_masked(&mut p_tr, &mut pads, j_fin[0])?;
    let v2_eval_sym = emit_masked(&mut p_tr, &mut pads, j_fin[1])?;
    let v4_eval_sym = emit_masked(&mut p_tr, &mut pads, j_fin[2])?;
    let eq_j = crate::wire::eq_at(&tau_j, &pt_j);
    let mut poly_v = v4_eval_sym.clone();
    poly_v.add_scaled_assign(&v2_eval_sym, crate::wire::num(-5));
    poly_v += Sym::num(4);
    let mut partner_v = poly_v.mul_pub(eq_j * beta_j2);
    partner_v.add_scaled_assign(&v_eval_sym, -eq_j);
    let partner_v2 = v2_eval_sym.mul_pub(-(eq_j * beta_j));
    let mut rhs_j = goal_j;
    rhs_j.add_scaled_assign(&v2_eval_sym, -eq_j);
    rhs_j.add_scaled_assign(&v4_eval_sym, -(eq_j * beta_j));
    checks.assert_sum_of_products(
        vec![(v_eval_sym.clone(), partner_v), (v2_eval_sym, partner_v2)],
        rhs_j,
    );

    // 2c. Leak 4a closed: fixed-capacity padded private greedy shortlist + 40-bit non-negative gap.
    let (sl_bits, sl_cols) = pack_shortlist_range_bits(geom.shortlist_bits, witness.shortlists)?;
    let sl_pt: Vec<E> = (0..geom.shortlist_bits)
        .map(|_| draw_ext(&mut p_tr))
        .collect();
    let sl_w = crate::wire::eq(&sl_pt);
    let mut sl_evals = [E::zero(); 9];
    for (row, &w) in sl_cols.iter().zip(&sl_w) {
        for (dst, &val) in sl_evals.iter_mut().zip(row) {
            if val != 0 {
                *dst += crate::wire::scale(w, val);
            }
        }
    }
    let sl_win_id = emit_masked(&mut p_tr, &mut pads, sl_evals[0])?;
    let sl_win_raw = emit_masked(&mut p_tr, &mut pads, sl_evals[1])?;
    let sl_win_rnd = emit_masked(&mut p_tr, &mut pads, sl_evals[2])?;
    let sl_win_rem = emit_masked(&mut p_tr, &mut pads, sl_evals[3])?;
    let sl_cand_id = emit_masked(&mut p_tr, &mut pads, sl_evals[4])?;
    let sl_cand_raw = emit_masked(&mut p_tr, &mut pads, sl_evals[5])?;
    let sl_cand_rnd = emit_masked(&mut p_tr, &mut pads, sl_evals[6])?;
    let sl_cand_rem = emit_masked(&mut p_tr, &mut pads, sl_evals[7])?;
    let sl_gap = emit_masked(&mut p_tr, &mut pads, sl_evals[8])?;

    let mut lhs_win = sl_win_raw;
    lhs_win += Sym::num(crate::zk::zero_leak::ROUND_BIAS);
    let mut rhs_win = sl_win_rnd.scale_i64(crate::model::UNIT);
    rhs_win += &sl_win_rem;
    checks.assert_eq(&lhs_win, &rhs_win);

    let mut lhs_cand = sl_cand_raw;
    lhs_cand += Sym::num(crate::zk::zero_leak::ROUND_BIAS);
    let mut rhs_cand = sl_cand_rnd.scale_i64(crate::model::UNIT);
    rhs_cand += &sl_cand_rem;
    checks.assert_eq(&lhs_cand, &rhs_cand);

    let mut exp_gap = (&sl_win_rnd - &sl_cand_rnd).scale_i64(V as i64);
    exp_gap += &(&sl_cand_id - &sl_win_id);
    checks.assert_eq(&sl_gap, &exp_gap);

    let tau_sl_bits: Vec<E> = (0..geom.shortlist_bits + 7)
        .map(|_| draw_ext(&mut p_tr))
        .collect();
    let mut sl_bits_goal = Sym::zero();
    let (_slb_msgs, slb_pt, slb_eval_clear) = prove_eq_booleanity(&sl_bits, &tau_sl_bits, |msg| {
        let m0 = emit_masked(&mut p_tr, &mut pads, msg[0]).unwrap();
        let m1 = emit_masked(&mut p_tr, &mut pads, msg[1]).unwrap();
        let m2 = emit_masked(&mut p_tr, &mut pads, msg[2]).unwrap();
        let r = draw_ext(&mut p_tr);
        sl_bits_goal = sym_evaluate_sumcheck(&sl_bits_goal, &[m0, m1, m2], r, 3);
        r
    });
    let slb_eval_sym = emit_masked(&mut p_tr, &mut pads, slb_eval_clear)?;
    let eq_slb = crate::wire::eq_at(&tau_sl_bits, &slb_pt);
    checks.assert_mul(
        slb_eval_sym.clone(),
        (&slb_eval_sym - &Sym::one()).mul_pub(eq_slb),
        sl_bits_goal,
    );

    // 2d. Leak 3 & 4b closed: teacher-forcing continuity on hidden `tok_in`/`tok_out`.
    let tau_tf: Vec<E> = (0..10).map(|_| draw_ext(&mut p_tr)).collect();
    let beta_al = draw_ext(&mut p_tr);
    let beta_a = draw_ext(&mut p_tr);
    let beta_l = draw_ext(&mut p_tr);
    let mut tf_goal = Sym::zero();
    let (_tf_msgs, tf_pt, tf_finals) = prove_continuity_sumcheck(
        witness.active,
        witness.is_last,
        witness.tok_in,
        witness.tok_out,
        &tau_tf,
        beta_al,
        beta_a,
        beta_l,
        |msg| {
            let m0 = emit_masked(&mut p_tr, &mut pads, msg[0]).unwrap();
            let m1 = emit_masked(&mut p_tr, &mut pads, msg[1]).unwrap();
            let m2 = emit_masked(&mut p_tr, &mut pads, msg[2]).unwrap();
            let r = draw_ext(&mut p_tr);
            tf_goal = sym_evaluate_sumcheck(&tf_goal, &[m0, m1, m2], r, 3);
            r
        },
    );
    let tf_active = emit_masked(&mut p_tr, &mut pads, tf_finals[0])?;
    let tf_last = emit_masked(&mut p_tr, &mut pads, tf_finals[1])?;
    let tf_al = emit_masked(&mut p_tr, &mut pads, tf_finals[2])?;
    let tf_tin = emit_masked(&mut p_tr, &mut pads, tf_finals[3])?;
    let tf_tout = emit_masked(&mut p_tr, &mut pads, tf_finals[4])?;
    let eq_tf = crate::wire::eq_at(&tau_tf, &tf_pt);
    let a_m1 = &tf_active - &Sym::one();
    let l_m1 = &tf_last - &Sym::one();
    let mut active_partner = l_m1.mul_pub(eq_tf * beta_al);
    active_partner.add_scaled_assign(&a_m1, eq_tf * beta_a);
    let mut tf_rhs = tf_goal;
    tf_rhs.add_scaled_assign(&tf_al, -(eq_tf * beta_al));
    checks.assert_sum_of_products(
        vec![
            (tf_al, (&tf_tin - &tf_tout).mul_pub(eq_tf)),
            (tf_active, active_partner),
            (tf_last, l_m1.mul_pub(eq_tf * beta_l)),
        ],
        tf_rhs,
    );

    // 2e. Leak 3 closed: 1,024-read LogUp embedding lookup binding hidden `tok_in` to `W_emb`.
    let alpha_emb = draw_ext(&mut p_tr);
    let beta_emb = draw_ext(&mut p_tr);
    let tau_in: Vec<E> = (0..10).map(|_| draw_ext(&mut p_tr)).collect();
    let tau_tab: Vec<E> = (0..18).map(|_| draw_ext(&mut p_tr)).collect();

    assert_eq!(witness.emb_table.len(), 1 << 18);
    let mut keys_in = Vec::with_capacity(T);
    let mut vals_in = Vec::with_capacity(T);
    let mut mults_tab = vec![0u64; 1 << 18];
    let mut weighted_emb_sum_clear = E::zero();
    let mut s_logup_clear = E::zero();
    for t in 0..T {
        let tok = witness.tok_in.get(t).copied().unwrap_or(0) as usize;
        assert!(tok < V);
        let k_e = crate::wire::num(tok as i64);
        let v_e = witness.emb_table[tok];
        keys_in.push(k_e);
        vals_in.push(v_e);
        mults_tab[tok] += 1;
        weighted_emb_sum_clear += v_e;
        s_logup_clear += (alpha_emb - k_e - beta_emb * v_e).inverse().unwrap();
    }
    let ones_in = vec![E::one(); T];
    let keys_tab: Vec<E> = (0..1usize << 18)
        .map(|j| crate::wire::num(j as i64))
        .collect();
    let mults_tab_e: Vec<E> = mults_tab
        .iter()
        .map(|&m| E::new(F::from_u64(m), F::zero()))
        .collect();

    let weighted_emb_sym = emit_masked(&mut p_tr, &mut pads, weighted_emb_sum_clear)?;
    let s_logup_sym = emit_masked(&mut p_tr, &mut pads, s_logup_clear)?;

    let gamma_in = draw_ext(&mut p_tr);
    let mut goal_in = s_logup_sym.mul_pub(gamma_in);
    let (_in_msgs, pt_in, in_fin) = prove_logup_side(
        10,
        alpha_emb,
        beta_emb,
        &tau_in,
        gamma_in,
        &keys_in,
        &vals_in,
        &ones_in,
        |msg| {
            let m0 = emit_masked(&mut p_tr, &mut pads, msg[0]).unwrap();
            let m1 = emit_masked(&mut p_tr, &mut pads, msg[1]).unwrap();
            let m2 = emit_masked(&mut p_tr, &mut pads, msg[2]).unwrap();
            let r = draw_ext(&mut p_tr);
            goal_in = sym_evaluate_sumcheck(&goal_in, &[m0, m1, m2], r, 3);
            r
        },
    );
    let inv_in_sym = emit_masked(&mut p_tr, &mut pads, in_fin[0])?;
    let tok_in_sym = emit_masked(&mut p_tr, &mut pads, in_fin[1])?;
    let val_in_sym = emit_masked(&mut p_tr, &mut pads, in_fin[2])?;
    let eq_in = crate::wire::eq_at(&tau_in, &pt_in);
    let mut y_in = Sym::constant(alpha_emb);
    y_in -= &tok_in_sym;
    y_in.add_scaled_assign(&val_in_sym, -beta_emb);
    y_in = y_in.mul_pub(eq_in);
    y_in += Sym::constant(gamma_in);
    let mut rhs_in = goal_in;
    rhs_in += Sym::constant(eq_in);
    checks.assert_mul(inv_in_sym, y_in, rhs_in);

    let gamma_tab = draw_ext(&mut p_tr);
    let mut goal_tab = s_logup_sym.mul_pub(gamma_tab);
    let (_tab_msgs, pt_tab, tab_fin) = prove_logup_side(
        18,
        alpha_emb,
        beta_emb,
        &tau_tab,
        gamma_tab,
        &keys_tab,
        witness.emb_table,
        &mults_tab_e,
        |msg| {
            let m0 = emit_masked(&mut p_tr, &mut pads, msg[0]).unwrap();
            let m1 = emit_masked(&mut p_tr, &mut pads, msg[1]).unwrap();
            let m2 = emit_masked(&mut p_tr, &mut pads, msg[2]).unwrap();
            let r = draw_ext(&mut p_tr);
            goal_tab = sym_evaluate_sumcheck(&goal_tab, &[m0, m1, m2], r, 3);
            r
        },
    );
    let mult_eval_clear = {
        let w = crate::wire::eq(&pt_tab);
        w.iter().zip(&mults_tab).fold(E::zero(), |acc, (&wi, &m)| {
            if m == 0 {
                acc
            } else {
                acc + crate::wire::scale(wi, m as i64)
            }
        })
    };
    let inv_tab_sym = emit_masked(&mut p_tr, &mut pads, tab_fin[0])?;
    let mult_tab_sym = emit_masked(&mut p_tr, &mut pads, mult_eval_clear)?;
    let emb_tab_sym = emit_masked(&mut p_tr, &mut pads, tab_fin[2])?;
    let eq_tab = crate::wire::eq_at(&tau_tab, &pt_tab);
    let j_mle = pt_tab.iter().enumerate().fold(E::zero(), |acc, (b, &r)| {
        acc + crate::wire::scale(r, 1i64 << b)
    });
    let mut y_tab = Sym::constant(alpha_emb - j_mle);
    y_tab.add_scaled_assign(&emb_tab_sym, -beta_emb);
    y_tab = y_tab.mul_pub(eq_tab);
    y_tab.add_scaled_assign(&mult_tab_sym, gamma_tab);
    let mut rhs_tab = goal_tab;
    rhs_tab += Sym::constant(eq_tab);
    checks.assert_mul(inv_tab_sym, y_tab, rhs_tab);

    // 2f. Application summary + 3 signed group opening claims.
    let mix = draw_ext(&mut p_tr);
    let mut app_summary_clear = b_eval_clear;
    let mut pw = mix;
    app_summary_clear += pw * e_fin[0];
    pw *= mix;
    app_summary_clear += pw * j_fin[0];
    pw *= mix;
    app_summary_clear += pw * sl_evals[0];
    pw *= mix;
    app_summary_clear += pw * sl_evals[8];
    pw *= mix;
    app_summary_clear += pw * tf_finals[3];
    pw *= mix;
    app_summary_clear += pw * tf_finals[4];
    pw *= mix;
    app_summary_clear += pw * weighted_emb_sum_clear;

    let app_summary_sym = emit_masked(&mut p_tr, &mut pads, app_summary_clear)?;
    let mut expected_summary = b_eval_sym;
    let mut pw = mix;
    expected_summary.add_scaled_assign(&s_eval_sym, pw);
    pw *= mix;
    expected_summary.add_scaled_assign(&v_eval_sym, pw);
    pw *= mix;
    expected_summary.add_scaled_assign(&sl_win_id, pw);
    pw *= mix;
    expected_summary.add_scaled_assign(&sl_gap, pw);
    pw *= mix;
    expected_summary.add_scaled_assign(&tf_tin, pw);
    pw *= mix;
    expected_summary.add_scaled_assign(&tf_tout, pw);
    pw *= mix;
    expected_summary.add_scaled_assign(&weighted_emb_sym, pw);
    checks.assert_eq(&app_summary_sym, &expected_summary);

    let p0: Vec<E> = (0..bundle.vars[0]).map(|_| draw_ext(&mut p_tr)).collect();
    let p1: Vec<E> = (0..bundle.vars[1]).map(|_| draw_ext(&mut p_tr)).collect();
    let p2: Vec<E> = (0..bundle.vars[2]).map(|_| draw_ext(&mut p_tr)).collect();
    let points = [p0, p1, p2];

    let evals = if let Some(gpu_rt) = gpu {
        let mut ev = [E::zero(); 3];
        for g in 0..3 {
            let gpu_v = gpu_rt
                .eval_mle(g, &points[g])
                .map_err(|_| ZkError::InvalidRelation {
                    reason: "q4_zk_gpu_eval_mle failed",
                })?;
            if gpu_rt.audit {
                let cpu_v = eval_signed_mle(&group_tables[g], &points[g]);
                if gpu_v != cpu_v {
                    return Err(ZkError::InvalidRelation {
                        reason: "GPU eval_mle audit mismatch against CPU reference",
                    });
                }
                eprintln!("gpu_audit_ok eval_mle group={g} vars={}", points[g].len());
            }
            ev[g] = gpu_v;
        }
        ev
    } else {
        [
            eval_signed_mle(&group_tables[0], &points[0]),
            eval_signed_mle(&group_tables[1], &points[1]),
            eval_signed_mle(&group_tables[2], &points[2]),
        ]
    };
    let g0 = emit_masked(&mut p_tr, &mut pads, evals[0])?;
    let g1 = emit_masked(&mut p_tr, &mut pads, evals[1])?;
    let g2 = emit_masked(&mut p_tr, &mut pads, evals[2])?;
    let masked_group_evals = vec![g0.0.constant, g1.0.constant, g2.0.constant];

    let lin_w = draw_ext(&mut p_tr);
    let lin_target_clear =
        lin_w * evals[0] + lin_w * lin_w * evals[1] + lin_w * lin_w * lin_w * evals[2];
    let lin_target_sym = emit_masked(&mut p_tr, &mut pads, lin_target_clear)?;
    let mut lin_comb = g0.mul_pub(lin_w);
    lin_comb.add_scaled_assign(&g1, lin_w * lin_w);
    lin_comb.add_scaled_assign(&g2, lin_w * lin_w * lin_w);
    checks.assert_eq(&lin_target_sym, &lin_comb);

    let app_iop_ms = t_iop.elapsed().as_secs_f64() * 1000.0;

    // 3. Run Akita masked prefix (`prove_masked_prefix`) on the SAME live transcript.
    let t_prefix = Instant::now();
    let claims: Vec<_> = points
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
    let prefix_ids = akita_config::required_setup_prefix_slot_ids_for_schedule(
        &bundle.schedule,
        opening.opening_layout(),
    )
    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    let prefixes = backend
        .import_setup_prefixes(&bundle.pcs_setup.prefix_slots, &prefix_ids)
        .map_err(|e| ZkError::Whiteout(Box::new(e)))?;

    let residual_setup = prover_setup
        .residual_setup()
        .ok_or(ZkError::InvalidRelation {
            reason: "missing residual setup",
        })?;
    let compressor = PreparedCompression(residual_setup.u_res_compression());
    let masked_openings: MaskedOpeningClaims<E> = vec![g0.0, g1.0, g2.0];

    let (residual_opening, akita_aux) = prove_masked_prefix::<ZkWord, _, _>(
        bundle.pcs_setup.expanded.descriptor(),
        &bundle.joint_catalog,
        backend,
        &prefixes,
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
    let masked_prefix_ms = t_prefix.elapsed().as_secs_f64() * 1000.0;

    // 4. Mask combined auxiliary values (app aux first, then Akita prefix aux) and absorb.
    let app_aux = checks.compute_auxiliary(pads.pads())?;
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

    // 5. Lower unified ResidualRelation via exact verifier replay on `masked_prefix_narg`.
    let (relation, lowered_cm) = lower_zk_relation(
        bundle,
        pad_layout,
        &prover_setup,
        stmt,
        &pad_commitment,
        &group_commitments,
        &masked_app_fields,
        &masked_prefix_narg,
        &masked_auxiliary,
        residual_opening
            .stage2_oracle_weights
            .as_deref()
            .unwrap_or_default(),
    )?;
    let residual_cm = residual_commitment_from_opening(&residual_opening);
    if residual_cm != lowered_cm {
        return Err(ZkError::InvalidRelation {
            reason: "prover residual commitment differs from lowered commitment",
        });
    }
    let residual_wit = akita_zk_prover::ResidualWitness::from_residual_opening(residual_opening);

    // 6. Run Whiteout Σ-protocol + two-group clear completion on the SAME live transcript.
    let (akita_zk_proof, zk_timings): (_, AkitaZkProveTimingsNs) = prove_with_timings(
        &prover_setup,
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
    let timings = ZkProveTimings {
        commit_ms: 0.0,
        pad_commit_ms,
        app_iop_ms,
        masked_prefix_ms,
        sigma_ms: zk_timings.sigma_ns as f64 / 1e6,
        completion_ms: comp_ns as f64 / 1e6,
        total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
        sigma_attempts: zk_timings.sigma_attempts,
    };

    Ok((
        ZkInferenceProof {
            pad_commitment,
            group_commitment_bytes,
            masked_app_fields,
            masked_group_evals,
            masked_prefix_narg,
            masked_auxiliary,
            akita_zk_proof,
        },
        timings,
    ))
}

#[allow(clippy::too_many_arguments)]
fn lower_zk_relation<Pcs>(
    bundle: &ZkJointBundle,
    pad_layout: &PadLayout,
    zk_setup: &AkitaZkSetup<Q64Ext2Profile, Pcs>,
    stmt: &ZkInferenceStatement,
    pad_commitment: &AkitaZkPadCommitment<F>,
    group_commitments: &[CommittedGroup<F>],
    masked_app_fields: &[E],
    masked_prefix_narg: &[u8],
    masked_auxiliary: &[E],
    proved_stage2: &[akita_types::Stage2OracleWeights<E>],
) -> Result<(ResidualRelation<E>, akita_zk::ResidualCommitment<F, E>), ZkError> {
    let mut v_tr = new_verifier_channel(WHITEOUT_DOMAIN, masked_prefix_narg);
    lower_zk_relation_on_channel(
        bundle,
        pad_layout,
        zk_setup,
        stmt,
        pad_commitment,
        group_commitments,
        masked_app_fields,
        masked_auxiliary,
        proved_stage2,
        &mut v_tr,
    )
}

#[allow(clippy::too_many_arguments)]
fn lower_zk_relation_on_channel<Pcs>(
    bundle: &ZkJointBundle,
    pad_layout: &PadLayout,
    zk_setup: &AkitaZkSetup<Q64Ext2Profile, Pcs>,
    stmt: &ZkInferenceStatement,
    pad_commitment: &AkitaZkPadCommitment<F>,
    group_commitments: &[CommittedGroup<F>],
    masked_app_fields: &[E],
    masked_auxiliary: &[E],
    proved_stage2: &[akita_types::Stage2OracleWeights<E>],
    v_tr: &mut VerifierChannel<'_>,
) -> Result<(ResidualRelation<E>, akita_zk::ResidualCommitment<F, E>), ZkError> {
    if group_commitments.len() != 3 {
        return Err(ZkError::InvalidRelation {
            reason: "expected 3 Akita group commitments",
        });
    }
    let residual_setup = zk_setup.residual_setup().ok_or(ZkError::InvalidRelation {
        reason: "missing residual setup",
    })?;
    let compressor = residual_setup.u_res_compression();

    absorb_zk_statement(v_tr, stmt, group_commitments);
    let mut pads_view = receive_pad_commitment(
        zk_setup.pad_setup(),
        pad_layout,
        pad_commitment.clone(),
        v_tr,
    )?;

    struct VerifierIo<'a, 'b> {
        v_tr: &'a mut VerifierChannel<'b>,
        pads_view: &'a mut CommittedPadsView<AkitaZkPadCommitment<F>>,
        masked_app_fields: &'a [E],
        cursor: usize,
    }
    impl ZkMaskedIo for VerifierIo<'_, '_> {
        fn next_masked(&mut self) -> Result<Sym, ZkError> {
            let m_hat =
                *self
                    .masked_app_fields
                    .get(self.cursor)
                    .ok_or(ZkError::InvalidRelation {
                        reason: "truncated masked_app_fields",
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
            draw_ext(self.v_tr)
        }
    }
    let mut verifier_io = VerifierIo {
        v_tr,
        pads_view: &mut pads_view,
        masked_app_fields,
        cursor: 0,
    };
    let app_out = replay_app_masked_iop(stmt.app_geometry, bundle.vars, &mut verifier_io)?;
    if verifier_io.cursor != masked_app_fields.len() {
        return Err(ZkError::InvalidRelation {
            reason: "trailing masked_app_fields",
        });
    }

    let claims: Vec<_> = app_out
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
        app_out.group_claims.iter().map(|s| s.0.clone()).collect();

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
        app_out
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

/// Reusable public-key-only verifier setup (amortizes XOF matrix derivation across verifications).
pub type Q64VerifierSetup =
    AkitaZkSetup<Q64Ext2Profile, akita_zk::AkitaCompletionVerifier<CompletionFp64Aux2>>;

/// Build a reusable public-key-only verifier setup for `verify_zk_inference_with_setup`.
pub fn build_verifier_setup(
    bundle: &ZkJointBundle,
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

/// Fast public-key-only verifier using a prebuilt [`Q64VerifierSetup`].
pub fn verify_zk_inference_with_setup(
    bundle: &ZkJointBundle,
    pad_layout: &PadLayout,
    verifier_setup: &Q64VerifierSetup,
    stmt: &ZkInferenceStatement,
    proof: &ZkInferenceProof,
) -> Result<(), ZkError> {
    let profiles = bundle_group_profiles(bundle);
    if proof.group_commitment_bytes.len() != 3 {
        return Err(ZkError::InvalidRelation {
            reason: "expected 3 Akita group commitments",
        });
    }
    let group_commitments: Vec<CommittedGroup<F>> = profiles
        .iter()
        .zip(&proof.group_commitment_bytes)
        .map(|(&p, b)| decode_group_commitment(p, b))
        .collect::<Result<Vec<_>, _>>()?;

    let mut v_tr = new_verifier_channel(WHITEOUT_DOMAIN, &proof.masked_prefix_narg);
    let (relation, residual_cm) = lower_zk_relation_on_channel(
        bundle,
        pad_layout,
        verifier_setup,
        stmt,
        &proof.pad_commitment,
        &group_commitments,
        &proof.masked_app_fields,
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

/// End-to-end statistical-ZK verifier for a [`ZkInferenceProof`] (`Q64Ext2Profile`, public keys only).
#[allow(clippy::too_many_arguments)]
pub fn verify_zk_inference(
    bundle: &ZkJointBundle,
    pad_layout: &PadLayout,
    pad_params: PadCommitmentParams,
    sigma: SigmaParams,
    harness: &Q64CompletionHarness,
    stmt: &ZkInferenceStatement,
    proof: &ZkInferenceProof,
) -> Result<(), ZkError> {
    let verifier_setup = build_verifier_setup(bundle, pad_layout, pad_params, sigma, harness)?;
    verify_zk_inference_with_setup(bundle, pad_layout, &verifier_setup, stmt, proof)
}

/// Convenience helper for checking a candidate greedy shortlist against `greedy_tie_break_gap`.
pub fn verify_greedy_shortlist(win_id: u32, win_raw: i64, candidates: &[(u32, i64)]) -> bool {
    candidates
        .iter()
        .all(|&(cid, craw)| greedy_tie_break_gap(win_id, win_raw, cid, craw).is_some())
}

/// Commit a `(tok_in, tok_out)` pair under shared 256-byte `Q64Ext2Profile` LHL-salted
/// commitments matching `zkarc-akita-commit::Q64Committer` byte-for-byte.
pub fn commit_shared_io_tokens<R: RngCore + CryptoRng>(
    seed: [u8; 32],
    edge_in: u8,
    tok_in: &[u32],
    edge_out: u8,
    tok_out: &[u32],
    padded_dim_log2: u8,
    rng: &mut R,
) -> Result<(TokenCommitment, TokenOpening, TokenCommitment, TokenOpening), akita_error::AkitaError>
{
    let committer = Q64TokenCommitter::new(seed, padded_dim_log2)?;
    let (c_in, o_in) = committer.commit(edge_in, tok_in, padded_dim_log2, rng)?;
    let (c_out, o_out) = committer.commit(edge_out, tok_out, padded_dim_log2, rng)?;
    Ok((c_in, o_in, c_out, o_out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand_chacha::ChaCha20Rng;
    use rand_core::SeedableRng;

    #[test]
    fn greedy_tie_break_exact_boundaries() {
        assert!(greedy_tie_break_gap(500, 10 << 22, 10, 9 << 22).is_some());
        assert!(greedy_tie_break_gap(10, 9 << 22, 500, 10 << 22).is_none());
        assert!(greedy_tie_break_gap(42, 10 << 22, 42, 10 << 22).is_some());
        assert!(greedy_tie_break_gap(42, 10 << 22, 43, 10 << 22).is_some());
        assert!(greedy_tie_break_gap(43, 10 << 22, 42, 10 << 22).is_none());
        assert!(greedy_tie_break_gap(V as u32, 0, 0, 0).is_none());
    }

    #[test]
    fn shared_256b_token_commitments_roundtrip_and_length_hiding() {
        let seed = [0x42u8; 32];
        let mut rng = ChaCha20Rng::from_seed([0x77u8; 32]);
        for dim in [9u8, 10u8] {
            let committer = Q64TokenCommitter::new(seed, dim).unwrap();
            let short = vec![13825u32, 25, 77037];
            let long: Vec<u32> = (0..100).map(|i| (i * 997 + 13) % (V as u32)).collect();
            let (c1, o1) = committer.commit(0, &short, dim, &mut rng).unwrap();
            let (c2, o2) = committer.commit(0, &long, dim, &mut rng).unwrap();
            assert_eq!(c1.bytes.len(), 256);
            assert_eq!(c2.bytes.len(), 256);
            assert_eq!(o1.message_digits.len(), o2.message_digits.len());
            assert_eq!(o1.salt_digits.len(), o2.salt_digits.len());
            committer.verify_opening(&c1, &o1, 0, dim).unwrap();
            committer.verify_opening(&c2, &o2, 0, dim).unwrap();

            let mut bad_c = c1.clone();
            bad_c.bytes[0] ^= 1;
            assert!(committer.verify_opening(&bad_c, &o1, 0, dim).is_err());
            assert!(committer.verify_opening(&c1, &o1, 1, dim).is_err());
        }
    }

    #[test]
    fn whiteout_q64_all_four_leaks_closed_e2e_tamper_and_indistinguishability() {
        std::thread::Builder::new()
            .stack_size(32 << 20)
            .spawn(|| {
                let mut rng = ChaCha20Rng::from_seed([0x5au8; 32]);
                let vars = [13, 13, 13];
                let geom = ZkAppGeometry::COMPACT_TEST;
                let bundle = ZkJointBundle::plan(vars, 3, 128).expect("plan compact 3-group ZK");
                let pad_layout =
                    compute_unified_pad_layout(&bundle, geom).expect("count unified pads");
                let (_plan, pad_params, sigma, harness) =
                    bundle.build_zk_tail(&pad_layout).expect("build zk tail");
                let v_setup =
                    build_verifier_setup(&bundle, &pad_layout, pad_params, sigma.clone(), &harness)
                        .expect("verifier setup");

                let emb_table: Vec<E> = (0..(1 << 18))
                    .map(|j| {
                        E::new(
                            F::from_u64((j as u64 * 17 + 3) % 1_000_003),
                            F::from_u64((j as u64 * 31 + 7) % 1_000_003),
                        )
                    })
                    .collect();

                // Witness A (short spending-policy prompt/response, 3 live edits, 2 live jumps)
                let prompt_a = vec![13825u32, 25, 77037, 518, 1429, 400, 20, 15, 15];
                let resp_a = vec![59911u32, 320, 8203, 2790, 220, 20, 15, 15, 8];
                let mut tok_in_a = prompt_a.clone();
                tok_in_a.extend_from_slice(&resp_a[..resp_a.len() - 1]);
                let mut tok_out_a = vec![0u32; T];
                let mut active_a = [0u8; T];
                let mut is_last_a = [0u8; T];
                let first_a = prompt_a.len() - 1;
                for (i, &r) in resp_a.iter().enumerate() {
                    tok_out_a[first_a + i] = r;
                    active_a[first_a + i] = 1;
                    if i + 1 == resp_a.len() {
                        is_last_a[first_a + i] = 1;
                    }
                }
                let edits_a = vec![
                    PrivateEditEntry { u: 5, j: 12, sign: 1 },
                    PrivateEditEntry { u: 9, j: 44, sign: -1 },
                    PrivateEditEntry { u: 17, j: 100, sign: 1 },
                ];
                let jumps_a = vec![
                    PrivateJumpEntry { u: 3, j: 7, v: -2 },
                    PrivateJumpEntry { u: 11, j: 19, v: 1 },
                ];
                let shortlists_a: Vec<PrivateShortlistEntry> = resp_a
                    .iter()
                    .enumerate()
                    .map(|(i, &win)| PrivateShortlistEntry {
                        pos: (first_a + i) as u16,
                        win_id: win,
                        win_raw: 12 << 22,
                        cand_id: (win + 17) % (V as u32),
                        cand_raw: 10 << 22,
                    })
                    .collect();

                let (c_in_a, o_in_a, c_out_a, o_out_a) = commit_shared_io_tokens(
                    [0x99u8; 32],
                    0,
                    &tok_in_a,
                    1,
                    &tok_out_a[..512],
                    9,
                    &mut rng,
                )
                .unwrap();
                let committer9 = Q64TokenCommitter::new([0x99u8; 32], 9).unwrap();
                committer9.verify_opening(&c_in_a, &o_in_a, 0, 9).unwrap();
                committer9.verify_opening(&c_out_a, &o_out_a, 1, 9).unwrap();

                let stmt_a = ZkInferenceStatement {
                    model_pin: [0x11u8; 32],
                    c_in: c_in_a,
                    c_out: c_out_a,
                    padded_dim_log2: 9,
                    app_geometry: geom,
                };
                let cnt_bits_a: Vec<u8> = (0..(1 << geom.bool_bits)).map(|i| (i & 1) as u8).collect();
                let tables_a: [Arc<Vec<i16>>; 3] = std::array::from_fn(|g| {
                    Arc::new(
                        (0..(1usize << vars[g]))
                            .map(|i| (((i * (g + 3) + 19) % 2000) as i16) - 1000)
                            .collect(),
                    )
                });
                let wit_a = ZkAppWitness {
                    cnt_bits: &cnt_bits_a,
                    edits: &edits_a,
                    jumps: &jumps_a,
                    shortlists: &shortlists_a,
                    tok_in: &tok_in_a,
                    tok_out: &tok_out_a,
                    active: &active_a,
                    is_last: &is_last_a,
                    emb_table: &emb_table,
                };

                let (proof_a, timings_a) = prove_zk_inference(
                    &bundle,
                    &pad_layout,
                    pad_params,
                    sigma.clone(),
                    &harness,
                    &stmt_a,
                    &wit_a,
                    tables_a,
                    &mut rng,
                )
                .expect("prove_zk_inference A");

                // Exact canonical wire serialization roundtrip + byte breakdown
                let bytes_a = proof_a.to_bytes().expect("serialize proof A");
                let decoded_a = ZkInferenceProof::from_bytes(&bytes_a).expect("deserialize proof A");
                let sz_a = proof_a.size_breakdown().expect("size breakdown");

                let t_ver = std::time::Instant::now();
                verify_zk_inference_with_setup(&bundle, &pad_layout, &v_setup, &stmt_a, &decoded_a)
                    .expect("honest verify A must pass");
                let verify_ms = t_ver.elapsed().as_secs_f64() * 1000.0;

                eprintln!(
                    "Whiteout Q64Ext2 (4/4 leaks closed): prove={:.1}ms (cm={:.1} pad={:.1} iop={:.1} pref={:.1} sig={:.1} comp={:.1}, att={}), verify={:.2}ms, wire={} B (pad={} grp={} app={} narg={} aux={} sig={} comp={}), pads={}, ops={}",
                    timings_a.total_ms,
                    timings_a.commit_ms,
                    timings_a.pad_commit_ms,
                    timings_a.app_iop_ms,
                    timings_a.masked_prefix_ms,
                    timings_a.sigma_ms,
                    timings_a.completion_ms,
                    timings_a.sigma_attempts,
                    verify_ms,
                    sz_a.total_bytes,
                    sz_a.pad_commitment_bytes,
                    sz_a.group_commitments_bytes,
                    sz_a.masked_app_fields_bytes,
                    sz_a.masked_prefix_narg_bytes,
                    sz_a.masked_auxiliary_bytes,
                    sz_a.sigma_bytes,
                    sz_a.completion_bytes,
                    pad_layout.num_pads,
                    pad_layout.operand_pads.len(),
                );

                // Witness B (completely different prompt/response lengths, 50 live edits, 15 jumps)
                // -> MUST produce identical wire geometry & pass public-key-only verifier!
                let prompt_b: Vec<u32> = (0..40).map(|i| 1000 + i * 37).collect();
                let resp_b: Vec<u32> = (0..25).map(|i| 2000 + i * 53).collect();
                let mut tok_in_b = prompt_b.clone();
                tok_in_b.extend_from_slice(&resp_b[..resp_b.len() - 1]);
                let mut tok_out_b = vec![0u32; T];
                let mut active_b = [0u8; T];
                let mut is_last_b = [0u8; T];
                let first_b = prompt_b.len() - 1;
                for (i, &r) in resp_b.iter().enumerate() {
                    tok_out_b[first_b + i] = r;
                    active_b[first_b + i] = 1;
                    if i + 1 == resp_b.len() {
                        is_last_b[first_b + i] = 1;
                    }
                }
                let edits_b: Vec<PrivateEditEntry> = (0..50)
                    .map(|i| PrivateEditEntry {
                        u: i * 3,
                        j: (i * 7) as u16,
                        sign: if i % 2 == 0 { 1 } else { -1 },
                    })
                    .collect();
                let jumps_b: Vec<PrivateJumpEntry> = (0..15)
                    .map(|i| PrivateJumpEntry {
                        u: i * 5,
                        j: (i * 11) as u16,
                        v: [-2, -1, 1, 2][(i as usize) % 4],
                    })
                    .collect();
                let shortlists_b: Vec<PrivateShortlistEntry> = resp_b
                    .iter()
                    .enumerate()
                    .map(|(i, &win)| PrivateShortlistEntry {
                        pos: (first_b + i) as u16,
                        win_id: win,
                        win_raw: 25 << 22,
                        cand_id: win + 1,
                        cand_raw: 25 << 22, // tie broken by lower ID!
                    })
                    .collect();
                let (c_in_b, _, c_out_b, _) = commit_shared_io_tokens(
                    [0x99u8; 32],
                    0,
                    &tok_in_b,
                    1,
                    &tok_out_b[..512],
                    9,
                    &mut rng,
                )
                .unwrap();
                let stmt_b = ZkInferenceStatement {
                    model_pin: [0x11u8; 32],
                    c_in: c_in_b,
                    c_out: c_out_b,
                    padded_dim_log2: 9,
                    app_geometry: geom,
                };
                let cnt_bits_b: Vec<u8> = (0..(1 << geom.bool_bits)).map(|i| ((i * 3) & 1) as u8).collect();
                let tables_b: [Arc<Vec<i16>>; 3] = std::array::from_fn(|g| {
                    Arc::new(
                        (0..(1usize << vars[g]))
                            .map(|i| (((i * (g + 7) + 101) % 3000) as i16) - 1500)
                            .collect(),
                    )
                });
                let wit_b = ZkAppWitness {
                    cnt_bits: &cnt_bits_b,
                    edits: &edits_b,
                    jumps: &jumps_b,
                    shortlists: &shortlists_b,
                    tok_in: &tok_in_b,
                    tok_out: &tok_out_b,
                    active: &active_b,
                    is_last: &is_last_b,
                    emb_table: &emb_table,
                };
                let (proof_b, _) = prove_zk_inference(
                    &bundle,
                    &pad_layout,
                    pad_params,
                    sigma,
                    &harness,
                    &stmt_b,
                    &wit_b,
                    tables_b,
                    &mut rng,
                )
                .expect("prove_zk_inference B");
                verify_zk_inference_with_setup(&bundle, &pad_layout, &v_setup, &stmt_b, &proof_b)
                    .expect("honest verify B must pass");

                // Witness indistinguishability of fixed-capacity masked shapes:
                assert_eq!(proof_a.masked_app_fields.len(), proof_b.masked_app_fields.len());
                assert_eq!(proof_a.masked_auxiliary.len(), proof_b.masked_auxiliary.len());
                assert_eq!(proof_a.group_commitment_bytes.len(), proof_b.group_commitment_bytes.len());
                assert_eq!(
                    proof_a.group_commitment_bytes[0].len(),
                    proof_b.group_commitment_bytes[0].len()
                );

                // Negative tamper suite (7 distinct mutations -> ALL MUST fail!)
                let mut bad_app = decoded_a.clone();
                bad_app.masked_app_fields[0] += E::one();
                assert!(verify_zk_inference_with_setup(&bundle, &pad_layout, &v_setup, &stmt_a, &bad_app).is_err());

                let mut bad_stmt_in = stmt_a.clone();
                bad_stmt_in.c_in.bytes[0] ^= 0x80;
                assert!(verify_zk_inference_with_setup(&bundle, &pad_layout, &v_setup, &bad_stmt_in, &decoded_a).is_err());

                let mut bad_stmt_out = stmt_a.clone();
                bad_stmt_out.c_out.bytes[17] ^= 0x01;
                assert!(verify_zk_inference_with_setup(&bundle, &pad_layout, &v_setup, &bad_stmt_out, &decoded_a).is_err());

                let mut bad_pad = decoded_a.clone();
                bad_pad.pad_commitment.payload[0] += F::one();
                assert!(verify_zk_inference_with_setup(&bundle, &pad_layout, &v_setup, &stmt_a, &bad_pad).is_err());

                let mut bad_grp = decoded_a.clone();
                bad_grp.group_commitment_bytes[1][0] ^= 0x04;
                assert!(verify_zk_inference_with_setup(&bundle, &pad_layout, &v_setup, &stmt_a, &bad_grp).is_err());

                let mut bad_sigma = decoded_a.clone();
                bad_sigma.akita_zk_proof.sigma.lift[0] ^= 0x10;
                assert!(verify_zk_inference_with_setup(&bundle, &pad_layout, &v_setup, &stmt_a, &bad_sigma).is_err());

                let mut bad_aux = decoded_a.clone();
                bad_aux.masked_auxiliary[0] += E::one();
                assert!(verify_zk_inference_with_setup(&bundle, &pad_layout, &v_setup, &stmt_a, &bad_aux).is_err());

                // Cross-statement swap (proof A against statement B) -> MUST fail!
                assert!(verify_zk_inference_with_setup(&bundle, &pad_layout, &v_setup, &stmt_b, &decoded_a).is_err());
            })
            .unwrap()
            .join()
            .unwrap();
    }
}
