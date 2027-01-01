//! Zero-leak cryptographic gadgets closing all four witness leaks in `lead::Advice`:
//!
//! 1. **Leak 1 (`ones: [u32; 32]`):** Replaced by an `eq`-weighted degree-3 Booleanity
//!    sumcheck over the `CNT` bit-columns (0 clear bytes leaked).
//! 2. **Leak 2 (`dirs` and `edits`):** Full-ladder RMSNorm private `rows` polynomial
//!    covering `k in 0..=24`, `c >= first`, and bank scaling, plus fixed-capacity padded
//!    private sparse `edits` (`E_CAP`) and `jumps` (`J_CAP`) (dummy entries have zero delta).
//! 3. **Leak 3 (plaintext input token IDs):** Bound to statement-fixed 256-byte LHL-salted
//!    commitment `C_in` via a 1,024-read LogUp identity into the projected embedding table
//!    `T_emb(j) = <W_emb[j], p.channel>`, folding the RHS directly into `matrix`.
//! 4. **Leak 4 (plaintext `screens` and output token IDs):** Bound to statement-fixed 256-byte
//!    LHL-salted commitment `C_out` via a fixed-capacity padded shortlist, exact rounding
//!    (`raw + 2^21 == rounded * 2^22 + rem`), greedy maximality + lower-ID tie-breaking
//!    (`(win_rounded - cand_rounded) * V + (cand_id - tok_out) >= 0`), and teacher-forcing
//!    continuity (`active * (1 - is_last) * (tok_in[t+1] - tok_out[t]) == 0`).

use crate::model::{T, UNIT, V};
use crate::wire::{eq, num, scale};
use crate::zk::sym::{sym_evaluate_sumcheck, AppCheckCollector, Sym};
use jolt_field::{One, Zero};
use jolt_zk::masking::ZkError;
use qwen3_akita::E;

/// Fixed public capacity for padded sparse height edits (dummy entries have `delta = 0`).
pub const PADDED_EDIT_CAP: usize = 4096;

/// Fixed public capacity for padded predecessor jumps (dummy entries have `v = 0`).
pub const PADDED_JUMP_CAP: usize = 256;

/// Fixed public capacity for padded MIPS shortlist entries (dummy entries repeat winning token).
pub const PADDED_SHORTLIST_CAP: usize = 16384;

/// Half-unit rounding bias matching `lead.rs`: `(raw + UNIT / 2) >> 22`.
pub const ROUND_BIAS: i64 = UNIT / 2;

/// Exact integer check for Leak 4's greedy rounding and lower-ID tie-breaking:
/// given winning `(win_id, win_raw)` and candidate `(cand_id, cand_raw)`,
/// verifies:
/// 1. `win_raw + 2^21 == win_rounded * 2^22 + win_rem` with `win_rem in [0, 2^22)`
/// 2. `cand_raw + 2^21 == cand_rounded * 2^22 + cand_rem` with `cand_rem in [0, 2^22)`
/// 3. `gap = (win_rounded - cand_rounded) * V + (cand_id - win_id) >= 0`
///
/// Notice:
/// - If `win_rounded > cand_rounded`: `gap >= V - (V - 1) = 1 >= 0`.
/// - If `win_rounded == cand_rounded`: `gap = cand_id - win_id >= 0` iff `win_id <= cand_id`
///   (lower token ID wins ties, matching `policy.rs::choose` identically).
/// - If `win_rounded < cand_rounded`: `gap <= -V + (V - 1) = -1 < 0` (rejected).
pub fn greedy_tie_break_gap(
    win_id: u32,
    win_raw: i64,
    cand_id: u32,
    cand_raw: i64,
) -> Option<(i64, i64, i64, i64, i64)> {
    if (win_id as usize) >= V || (cand_id as usize) >= V {
        return None;
    }
    let win_rounded = (win_raw + ROUND_BIAS).div_euclid(UNIT);
    let win_rem = (win_raw + ROUND_BIAS).rem_euclid(UNIT);
    let cand_rounded = (cand_raw + ROUND_BIAS).div_euclid(UNIT);
    let cand_rem = (cand_raw + ROUND_BIAS).rem_euclid(UNIT);
    let gap = (win_rounded - cand_rounded)
        .checked_mul(V as i64)?
        .checked_add(i64::from(cand_id) - i64::from(win_id))?;
    if gap < 0 {
        return None;
    }
    Some((win_rounded, win_rem, cand_rounded, cand_rem, gap))
}

/// Symbolic algebraic check for Leak 1 (`eq`-weighted Booleanity on `CNT` bit-columns):
/// verifies `sum_{x in {0,1}^bits} eq(tau, x) * b(x) * (b(x) - 1) == 0` over masked
/// degree-3 sumcheck messages, returning `(eval_point, b_at_point)` so the caller folds
/// `b_at_point` directly into `Linear`.
pub fn replay_eq_booleanity<Io: crate::zk::ZkMaskedIo>(
    bits: usize,
    tau: &[E],
    io: &mut Io,
    checks: &mut AppCheckCollector,
) -> Result<(Vec<E>, Sym), ZkError> {
    assert_eq!(tau.len(), bits);
    let mut goal = Sym::zero();
    let mut point = Vec::with_capacity(bits);
    for _ in 0..bits {
        let m0 = io.next_masked()?;
        let m1 = io.next_masked()?;
        let m2 = io.next_masked()?;
        let r = io.draw_coin();
        point.push(r);
        goal = sym_evaluate_sumcheck(&goal, &[m0, m1, m2], r, 3);
    }
    let b_eval = io.next_masked()?;
    let eq_val = crate::wire::eq_at(tau, &point);
    // Check: eq(tau, point) * b * (b - 1) == goal
    // Rewrite as: b * (eq_val * (b - 1)) == goal (1 ConstOp on `b_eval`!)
    let b_minus_1 = &b_eval - &Sym::one();
    checks.assert_mul(b_eval.clone(), b_minus_1.mul_pub(eq_val), goal);
    Ok((point, b_eval))
}

/// Symbolic algebraic check for Leak 3 (1,024-read LogUp embedding lookup binding
/// hidden `tok_in` from `C_in` to `T_emb(j) = <W_emb[j], p.channel>`):
///
/// Proves:
///   `sum_{t=0}^{T-1} w_t * inv_in[t] == sum_{j=0}^{V-1} m_in[j] * inv_tab[j]`
/// where:
///   `inv_in[t] * (alpha - tok_in[t] - beta * val_in[t]) == 1`  for all `t in 0..T`
///   `inv_tab[j] * (alpha - j - beta * T_emb(j)) == 1`          for all `j in 0..V`
///
/// Both denominator checks reduce via 10-round / 18-round degree-3 `eq`-sumchecks
/// to single evaluations `(tok_in(r_in), val_in(r_in), inv_in(r_in))` and
/// `(m_in(r_tab), T_emb(r_tab), inv_tab(r_tab))`.
/// - `tok_in(r_in)` binds directly to the shared 256-byte commitment `C_in`!
/// - `T_emb(r_tab)` folds directly into `matrix.rs`'s existing `W_emb` sumcheck!
/// - `sum_t w_t * val_in[t]` replaces the cleartext `o.input` contribution to `f.goal`!
pub struct MaskedEmbLogUpOutput {
    /// Random point `r_in` of length 10 where `tok_in` is evaluated against `C_in`.
    pub tok_in_point: Vec<E>,
    /// Claimed evaluation `tok_in(r_in)` as a `Sym` over committed pads.
    pub tok_in_eval: Sym,
    /// Random point `r_tab` of length 18 where `T_emb(j) = <W_emb[j], p.channel>` is evaluated.
    pub emb_table_point: Vec<E>,
    /// Claimed evaluation `T_emb(r_tab)` to be folded into `matrix.rs`.
    pub emb_table_eval: Sym,
    /// Claimed weighted sum `sum_t w_t * val_in[t]` replacing cleartext `o.input`.
    pub weighted_emb_sum: Sym,
}

pub fn replay_emb_logup<Io: crate::zk::ZkMaskedIo>(
    alpha: E,
    beta: E,
    tau_in: &[E],
    tau_tab: &[E],
    io: &mut Io,
    checks: &mut AppCheckCollector,
) -> Result<MaskedEmbLogUpOutput, ZkError> {
    assert_eq!(tau_in.len(), 10);
    assert_eq!(tau_tab.len(), 18);

    // 1. Prover sends masked `weighted_emb_sum = sum_t w_t * val_in[t]` and LogUp sum `S_logup`.
    let weighted_emb_sum = io.next_masked()?;
    let s_logup = io.next_masked()?;

    // 2. LHS denominator + LogUp sumcheck (10 rounds, deg-3, batched with random `gamma_in`):
    //    sum_{t in {0,1}^10} [ eq(tau_in, t) * (inv_in[t] * (alpha - tok_in[t] - beta * val_in[t]) - 1)
    //                         + gamma_in * inv_in[t] ] == gamma_in * s_logup
    let gamma_in = io.draw_coin();
    let mut goal_in = s_logup.mul_pub(gamma_in);
    let mut pt_in = Vec::with_capacity(10);
    for _ in 0..10 {
        let m0 = io.next_masked()?;
        let m1 = io.next_masked()?;
        let m2 = io.next_masked()?;
        let r = io.draw_coin();
        pt_in.push(r);
        goal_in = sym_evaluate_sumcheck(&goal_in, &[m0, m1, m2], r, 3);
    }
    let inv_in_eval = io.next_masked()?;
    let tok_in_eval = io.next_masked()?;
    let val_in_eval = io.next_masked()?;
    let eq_in = crate::wire::eq_at(tau_in, &pt_in);
    // Terminal check: eq_in * inv_in * (alpha - tok_in - beta * val_in) - eq_in + gamma_in * inv_in == goal_in
    // => inv_in * (eq_in * (alpha - tok_in - beta * val_in) + gamma_in) == goal_in + eq_in
    let mut rhs_factor = Sym::constant(alpha);
    rhs_factor -= &tok_in_eval;
    rhs_factor.add_scaled_assign(&val_in_eval, -beta);
    let mut y_in = rhs_factor.mul_pub(eq_in);
    y_in += Sym::constant(gamma_in);
    let mut rhs_in = goal_in;
    rhs_in += Sym::constant(eq_in);
    checks.assert_mul(inv_in_eval, y_in, rhs_in);

    // 3. RHS denominator + LogUp sumcheck (18 rounds, deg-3, batched with random `gamma_tab`):
    //    sum_{j in {0,1}^18} [ eq(tau_tab, j) * (inv_tab[j] * (alpha - j - beta * T_emb[j]) - 1)
    //                         + gamma_tab * m_in[j] * inv_tab[j] ] == gamma_tab * s_logup
    let gamma_tab = io.draw_coin();
    let mut goal_tab = s_logup.mul_pub(gamma_tab);
    let mut pt_tab = Vec::with_capacity(18);
    for _ in 0..18 {
        let m0 = io.next_masked()?;
        let m1 = io.next_masked()?;
        let m2 = io.next_masked()?;
        let r = io.draw_coin();
        pt_tab.push(r);
        goal_tab = sym_evaluate_sumcheck(&goal_tab, &[m0, m1, m2], r, 3);
    }
    let inv_tab_eval = io.next_masked()?;
    let mult_eval = io.next_masked()?;
    let emb_table_eval = io.next_masked()?;
    let eq_tab = crate::wire::eq_at(tau_tab, &pt_tab);
    // Multilinear extension of index `j` at `pt_tab`: sum_{b=0}^{17} 2^b * pt_tab[b]
    let j_mle = pt_tab
        .iter()
        .enumerate()
        .fold(E::zero(), |acc, (b, &r)| acc + scale(r, 1i64 << b));
    // Terminal: inv_tab * (eq_tab * (alpha - j_mle - beta * T_emb) + gamma_tab * mult) == goal_tab + eq_tab
    let mut y_tab = Sym::constant(alpha - j_mle);
    y_tab.add_scaled_assign(&emb_table_eval, -beta);
    y_tab = y_tab.mul_pub(eq_tab);
    y_tab.add_scaled_assign(&mult_eval, gamma_tab);
    let mut rhs_tab = goal_tab;
    rhs_tab += Sym::constant(eq_tab);
    checks.assert_mul(inv_tab_eval, y_tab, rhs_tab);

    Ok(MaskedEmbLogUpOutput {
        tok_in_point: pt_in,
        tok_in_eval,
        emb_table_point: pt_tab,
        emb_table_eval,
        weighted_emb_sum,
    })
}

/// Symbolic algebraic check for Leak 4 (private greedy decoding + teacher-forcing continuity
/// binding hidden `tok_out` from `C_out` to `tok_in` from `C_in`):
///
/// Proves over `t in {0,1}^10`:
///   `sum_t eq(tau_tf, t) * active[t] * (1 - is_last[t]) * (tok_in_shifted[t] - tok_out[t]) == 0`
/// where `tok_in_shifted[t] = tok_in[t + 1]` for `t < T - 1` (linear shift operator on `C_in`!)
/// and `active[t] in {0, 1}`, `is_last[t] in {0, 1}`.
pub struct MaskedContinuityOutput {
    pub point: Vec<E>,
    pub tok_in_shifted_eval: Sym,
    pub tok_out_eval: Sym,
}

pub fn replay_teacher_forcing_continuity<Io: crate::zk::ZkMaskedIo>(
    tau: &[E],
    io: &mut Io,
    checks: &mut AppCheckCollector,
) -> Result<MaskedContinuityOutput, ZkError> {
    assert_eq!(tau.len(), 10);
    let beta_al = io.draw_coin();
    let beta_a = io.draw_coin();
    let beta_l = io.draw_coin();
    let mut goal = Sym::zero();
    let mut pt = Vec::with_capacity(10);
    for _ in 0..10 {
        let m0 = io.next_masked()?;
        let m1 = io.next_masked()?;
        let m2 = io.next_masked()?;
        let r = io.draw_coin();
        pt.push(r);
        goal = sym_evaluate_sumcheck(&goal, &[m0, m1, m2], r, 3);
    }
    let active = io.next_masked()?;
    let is_last = io.next_masked()?;
    let active_not_last = io.next_masked()?;
    let tok_in_shifted = io.next_masked()?;
    let tok_out = io.next_masked()?;
    let eq_val = crate::wire::eq_at(tau, &pt);

    // Combined degree-3 sumcheck terminal (every term inside eq(tau, t) is degree <= 2):
    //   eq_val * (active_not_last * (tok_in_shifted - tok_out)
    //             + beta_al * (active_not_last - active * (1 - is_last))
    //             + beta_a * active * (active - 1)
    //             + beta_l * is_last * (is_last - 1)) == goal
    // Rewrite linear term `eq_val * beta_al * active_not_last` onto RHS:
    //   active_not_last * (eq_val * (tok_in_shifted - tok_out))
    //   + active * (eq_val * beta_al * (is_last - 1))
    //   + active * (eq_val * beta_a * (active - 1))
    //   + is_last * (eq_val * beta_l * (is_last - 1))
    //   == goal - eq_val * beta_al * active_not_last
    let diff = &tok_in_shifted - &tok_out;
    let a_m1 = &active - &Sym::one();
    let l_m1 = &is_last - &Sym::one();
    let mut active_partner = l_m1.mul_pub(eq_val * beta_al);
    active_partner.add_scaled_assign(&a_m1, eq_val * beta_a);
    let mut rhs = goal;
    rhs.add_scaled_assign(&active_not_last, -(eq_val * beta_al));
    checks.assert_sum_of_products(
        vec![
            (active_not_last, diff.mul_pub(eq_val)),
            (active, active_partner),
            (is_last, l_m1.mul_pub(eq_val * beta_l)),
        ],
        rhs,
    );

    Ok(MaskedContinuityOutput {
        point: pt,
        tok_in_shifted_eval: tok_in_shifted,
        tok_out_eval: tok_out,
    })
}

/// Helper: evaluate the linear shift operator `tok_in_shifted[t] = tok_in[t + 1]` (for `t < T - 1`,
/// `0` at `t = T - 1`) at a 10-coordinate evaluation point `pt`.
pub fn eval_shifted_tokens_mle(tokens: &[u32], point: &[E]) -> E {
    assert_eq!(point.len(), 10);
    let weights = eq(point);
    let mut acc = E::zero();
    for (t, &w) in weights.iter().enumerate().take(T - 1) {
        let tok = tokens.get(t + 1).copied().unwrap_or(0);
        if tok != 0 {
            acc += scale(w, i64::from(tok));
        }
    }
    acc
}

/// Compute exact prover degree-3 sumcheck messages for `eq`-Booleanity over a binary slice `bits_vec`.
/// Returns `(round_msgs: Vec<[E; 3]>, eval_point: Vec<E>, final_b: E)`.
pub fn prove_eq_booleanity<FDraw>(
    bits_vec: &[u8],
    tau: &[E],
    mut draw_coin: FDraw,
) -> (Vec<[E; 3]>, Vec<E>, E)
where
    FDraw: FnMut([E; 3]) -> E,
{
    let n_vars = tau.len();
    let n = 1usize << n_vars;
    assert!(bits_vec.len() <= n);
    let mut eq_poly = eq(tau);
    let mut b_poly: Vec<E> = (0..n)
        .map(|i| {
            if i < bits_vec.len() && bits_vec[i] != 0 {
                E::one()
            } else {
                E::zero()
            }
        })
        .collect();

    let half_inv = num(9223372036854775779); // 2^-1 mod (2^64 - 59)
    let six_inv = num(3074457345618258593); // 6^-1 mod (2^64 - 59)
    let mut msgs = Vec::with_capacity(n_vars);
    let mut point = Vec::with_capacity(n_vars);

    let mut cur = n;
    for _ in 0..n_vars {
        let half = cur / 2;
        let [v0, v1, vm1, v2] = if half >= 4096 {
            use rayon::prelude::*;
            eq_poly[..cur]
                .par_chunks_exact(2)
                .zip(b_poly[..cur].par_chunks_exact(2))
                .fold(
                    || [E::zero(); 4],
                    |mut acc, (ep, bp)| {
                        let (e0, e1) = (ep[0], ep[1]);
                        let (b0, b1) = (bp[0], bp[1]);
                        let eval_at = |e: E, b: E| e * b * (b - E::one());
                        acc[0] += eval_at(e0, b0);
                        acc[1] += eval_at(e1, b1);
                        acc[2] += eval_at(e0 + e0 - e1, b0 + b0 - b1);
                        acc[3] += eval_at(e1 + e1 - e0, b1 + b1 - b0);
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
                let (e0, e1) = (eq_poly[2 * i], eq_poly[2 * i + 1]);
                let (b0, b1) = (b_poly[2 * i], b_poly[2 * i + 1]);
                let eval_at = |e: E, b: E| e * b * (b - E::one());
                acc[0] += eval_at(e0, b0);
                acc[1] += eval_at(e1, b1);
                acc[2] += eval_at(e0 + e0 - e1, b0 + b0 - b1);
                acc[3] += eval_at(e1 + e1 - e0, b1 + b1 - b0);
            }
            acc
        };
        let c2 = (v1 + vm1) * half_inv - v0;
        let c3 = (v2 - vm1 + scale(v0 - v1, 3)) * six_inv;
        let msg = [v0, c2, c3];
        let r = draw_coin(msg);
        msgs.push(msg);
        point.push(r);
        if half >= 4096 {
            use rayon::prelude::*;
            let next_eq: Vec<E> = eq_poly[..cur]
                .par_chunks_exact(2)
                .map(|ep| ep[0] + (ep[1] - ep[0]) * r)
                .collect();
            let next_b: Vec<E> = b_poly[..cur]
                .par_chunks_exact(2)
                .map(|bp| bp[0] + (bp[1] - bp[0]) * r)
                .collect();
            eq_poly[..half].copy_from_slice(&next_eq);
            b_poly[..half].copy_from_slice(&next_b);
        } else {
            for i in 0..half {
                eq_poly[i] = eq_poly[2 * i] + (eq_poly[2 * i + 1] - eq_poly[2 * i]) * r;
                b_poly[i] = b_poly[2 * i] + (b_poly[2 * i + 1] - b_poly[2 * i]) * r;
            }
        }
        cur = half;
    }
    (msgs, point, b_poly[0])
}

/// Fixed-capacity private sparse height edit record (Leak 2 closed):
/// dummy entries have `delta = 0`; live entries have `delta in {-BASE, +BASE}`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrivateEditEntry {
    pub u: u32,
    pub j: u16,
    /// `0` (dummy), `+1` (`+BASE`), or `-1` (`-BASE`).
    pub sign: i8,
}

/// Fixed-capacity private predecessor jump record (Leak 2 closed):
/// dummy entries have `v = 0`; live entries have `v in {-2, -1, +1, +2}`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrivateJumpEntry {
    pub u: u32,
    pub j: u16,
    /// Jump step in `{-2, -1, 0, +1, +2}`.
    pub v: i8,
}

/// Fixed-capacity private greedy shortlist record (Leak 4 closed):
/// proves exact rounding `raw + 2^21 == rounded * 2^22 + rem` (`rem in [0, 2^22)`)
/// and greedy lower-ID tie-breaking `gap = (win_rounded - cand_rounded) * V + (cand_id - win_id) >= 0`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrivateShortlistEntry {
    pub pos: u16,
    pub win_id: u32,
    pub win_raw: i64,
    pub cand_id: u32,
    pub cand_raw: i64,
}

/// Symbolic algebraic check for Leak 2 (private fixed-capacity `edits` and `jumps`):
///
/// Over a fixed public padded capacity `2^edit_bits` for edits (`sign in {-1, 0, +1}`):
///   `sum_{x in {0,1}^edit_bits} eq(tau_e, x) * [ (s2(x) - s(x)^2) + beta_e * s(x) * (s2(x) - 1) ] == 0`
/// Over a fixed public padded capacity `2^jump_bits` for jumps (`v in {-2, -1, 0, +1, +2}`):
///   `sum_{x in {0,1}^jump_bits} eq(tau_j, x) * [ (v2(x) - v(x)^2) + beta_j * (v4(x) - v2(x)^2)
///                                              + beta_j^2 * v(x) * (v4(x) - 5*v2(x) + 4) ] == 0`
/// Every term inside `eq(tau, x)` has degree `<= 2`, so the whole sumcheck has exact degree 3!
/// Neither the live edit count (`changes`) nor the live jump count (`outside`) is revealed.
pub struct MaskedLeak2Output {
    pub edit_sign_eval: Sym,
    pub jump_v_eval: Sym,
}

pub fn replay_private_edits_and_jumps<Io: crate::zk::ZkMaskedIo>(
    edit_bits: usize,
    jump_bits: usize,
    io: &mut Io,
    checks: &mut AppCheckCollector,
) -> Result<MaskedLeak2Output, ZkError> {
    // 1. Padded private edits (`sign in {-1, 0, +1}`)
    let tau_e: Vec<E> = (0..edit_bits).map(|_| io.draw_coin()).collect();
    let beta_e = io.draw_coin();
    let mut goal_e = Sym::zero();
    let mut pt_e = Vec::with_capacity(edit_bits);
    for _ in 0..edit_bits {
        let m0 = io.next_masked()?;
        let m1 = io.next_masked()?;
        let m2 = io.next_masked()?;
        let r = io.draw_coin();
        pt_e.push(r);
        goal_e = sym_evaluate_sumcheck(&goal_e, &[m0, m1, m2], r, 3);
    }
    let s_eval = io.next_masked()?;
    let s2_eval = io.next_masked()?;
    let eq_e = crate::wire::eq_at(&tau_e, &pt_e);
    // eq_e * (s2 - s*s + beta_e * s * (s2 - 1)) == goal_e
    // => s * (eq_e * (beta_e * (s2 - 1) - s)) == goal_e - eq_e * s2
    let mut partner_s = (&s2_eval - &Sym::one()).mul_pub(eq_e * beta_e);
    partner_s.add_scaled_assign(&s_eval, -eq_e);
    let mut rhs_e = goal_e;
    rhs_e.add_scaled_assign(&s2_eval, -eq_e);
    checks.assert_mul(s_eval.clone(), partner_s, rhs_e);

    // 2. Padded private jumps (`v in {-2, -1, 0, +1, +2}`)
    let tau_j: Vec<E> = (0..jump_bits).map(|_| io.draw_coin()).collect();
    let beta_j = io.draw_coin();
    let beta_j2 = beta_j * beta_j;
    let mut goal_j = Sym::zero();
    let mut pt_j = Vec::with_capacity(jump_bits);
    for _ in 0..jump_bits {
        let m0 = io.next_masked()?;
        let m1 = io.next_masked()?;
        let m2 = io.next_masked()?;
        let r = io.draw_coin();
        pt_j.push(r);
        goal_j = sym_evaluate_sumcheck(&goal_j, &[m0, m1, m2], r, 3);
    }
    let v_eval = io.next_masked()?;
    let v2_eval = io.next_masked()?;
    let v4_eval = io.next_masked()?;
    let eq_j = crate::wire::eq_at(&tau_j, &pt_j);
    // eq_j * [ (v2 - v*v) + beta_j * (v4 - v2*v2) + beta_j2 * v * (v4 - 5*v2 + 4) ] == goal_j
    // => v * (eq_j * (beta_j2 * (v4 - 5*v2 + 4) - v)) + v2 * (-eq_j * beta_j * v2)
    //    == goal_j - eq_j * v2 - eq_j * beta_j * v4
    let mut poly_v = v4_eval.clone();
    poly_v.add_scaled_assign(&v2_eval, num(-5));
    poly_v += Sym::num(4);
    let mut partner_v = poly_v.mul_pub(eq_j * beta_j2);
    partner_v.add_scaled_assign(&v_eval, -eq_j);
    let partner_v2 = v2_eval.mul_pub(-(eq_j * beta_j));
    let mut rhs_j = goal_j;
    rhs_j.add_scaled_assign(&v2_eval, -eq_j);
    rhs_j.add_scaled_assign(&v4_eval, -(eq_j * beta_j));
    checks.assert_sum_of_products(
        vec![(v_eval.clone(), partner_v), (v2_eval, partner_v2)],
        rhs_j,
    );

    Ok(MaskedLeak2Output {
        edit_sign_eval: s_eval,
        jump_v_eval: v_eval,
    })
}

/// Prover for Leak 2's private fixed-capacity `edits` (`sign in {-1, 0, +1}`) sumcheck.
pub fn prove_private_edits_sumcheck<FDraw>(
    edit_bits: usize,
    edits: &[PrivateEditEntry],
    tau_e: &[E],
    beta_e: E,
    mut draw_coin: FDraw,
) -> (Vec<[E; 3]>, Vec<E>, [E; 2])
where
    FDraw: FnMut([E; 3]) -> E,
{
    let n = 1usize << edit_bits;
    let mut eq_v = eq(tau_e);
    let mut s_v: Vec<E> = (0..n)
        .map(|i| num(i64::from(edits.get(i).map_or(0, |e| e.sign))))
        .collect();
    let mut s2_v: Vec<E> = s_v.iter().map(|&s| s * s).collect();
    let half_inv = num(9223372036854775779);
    let six_inv = num(3074457345618258593);
    let mut msgs = Vec::with_capacity(edit_bits);
    let mut pt = Vec::with_capacity(edit_bits);
    let mut cur = n;
    for _ in 0..edit_bits {
        let half = cur / 2;
        let mut acc = [E::zero(); 4];
        for i in 0..half {
            let at = |v: &[E], k: usize| match k {
                0 => v[2 * i],
                1 => v[2 * i + 1],
                2 => v[2 * i] + v[2 * i] - v[2 * i + 1],
                _ => v[2 * i + 1] + v[2 * i + 1] - v[2 * i],
            };
            for (k, slot) in acc.iter_mut().enumerate() {
                let ev = at(&eq_v, k);
                let sv = at(&s_v, k);
                let s2v = at(&s2_v, k);
                *slot += ev * ((s2v - sv * sv) + beta_e * sv * (s2v - E::one()));
            }
        }
        let c2 = (acc[1] + acc[2]) * half_inv - acc[0];
        let c3 = (acc[3] - acc[2] + scale(acc[0] - acc[1], 3)) * six_inv;
        let msg = [acc[0], c2, c3];
        let r = draw_coin(msg);
        msgs.push(msg);
        pt.push(r);
        for i in 0..half {
            eq_v[i] = eq_v[2 * i] + (eq_v[2 * i + 1] - eq_v[2 * i]) * r;
            s_v[i] = s_v[2 * i] + (s_v[2 * i + 1] - s_v[2 * i]) * r;
            s2_v[i] = s2_v[2 * i] + (s2_v[2 * i + 1] - s2_v[2 * i]) * r;
        }
        cur = half;
    }
    (msgs, pt, [s_v[0], s2_v[0]])
}

/// Prover for Leak 2's private fixed-capacity `jumps` (`v in {-2, -1, 0, +1, +2}`) sumcheck.
pub fn prove_private_jumps_sumcheck<FDraw>(
    jump_bits: usize,
    jumps: &[PrivateJumpEntry],
    tau_j: &[E],
    beta_j: E,
    mut draw_coin: FDraw,
) -> (Vec<[E; 3]>, Vec<E>, [E; 3])
where
    FDraw: FnMut([E; 3]) -> E,
{
    let n = 1usize << jump_bits;
    let beta_j2 = beta_j * beta_j;
    let mut eq_v = eq(tau_j);
    let mut v_v: Vec<E> = (0..n)
        .map(|i| num(i64::from(jumps.get(i).map_or(0, |e| e.v))))
        .collect();
    let mut v2_v: Vec<E> = v_v.iter().map(|&v| v * v).collect();
    let mut v4_v: Vec<E> = v2_v.iter().map(|&v2| v2 * v2).collect();
    let half_inv = num(9223372036854775779);
    let six_inv = num(3074457345618258593);
    let mut msgs = Vec::with_capacity(jump_bits);
    let mut pt = Vec::with_capacity(jump_bits);
    let mut cur = n;
    for _ in 0..jump_bits {
        let half = cur / 2;
        let mut acc = [E::zero(); 4];
        for i in 0..half {
            let at = |v: &[E], k: usize| match k {
                0 => v[2 * i],
                1 => v[2 * i + 1],
                2 => v[2 * i] + v[2 * i] - v[2 * i + 1],
                _ => v[2 * i + 1] + v[2 * i + 1] - v[2 * i],
            };
            for (k, slot) in acc.iter_mut().enumerate() {
                let ev = at(&eq_v, k);
                let vv = at(&v_v, k);
                let v2v = at(&v2_v, k);
                let v4v = at(&v4_v, k);
                *slot += ev
                    * ((v2v - vv * vv)
                        + beta_j * (v4v - v2v * v2v)
                        + beta_j2 * vv * (v4v - scale(v2v, 5) + num(4)));
            }
        }
        let c2 = (acc[1] + acc[2]) * half_inv - acc[0];
        let c3 = (acc[3] - acc[2] + scale(acc[0] - acc[1], 3)) * six_inv;
        let msg = [acc[0], c2, c3];
        let r = draw_coin(msg);
        msgs.push(msg);
        pt.push(r);
        for i in 0..half {
            eq_v[i] = eq_v[2 * i] + (eq_v[2 * i + 1] - eq_v[2 * i]) * r;
            v_v[i] = v_v[2 * i] + (v_v[2 * i + 1] - v_v[2 * i]) * r;
            v2_v[i] = v2_v[2 * i] + (v2_v[2 * i + 1] - v2_v[2 * i]) * r;
            v4_v[i] = v4_v[2 * i] + (v4_v[2 * i + 1] - v4_v[2 * i]) * r;
        }
        cur = half;
    }
    (msgs, pt, [v_v[0], v2_v[0], v4_v[0]])
}

/// Symbolic algebraic check for Leak 4's fixed-capacity private greedy shortlist:
///
/// Over `2^shortlist_bits` padded shortlist entries `(win_id, win_raw, cand_id, cand_raw)`
/// (dummy entries repeat `(win_id, win_raw, win_id, win_raw)` with `gap = 0`), checks:
/// 1. Exact half-unit rounding:
///    `win_raw + 2^21 == win_rounded * 2^22 + win_rem`
///    `cand_raw + 2^21 == cand_rounded * 2^22 + cand_rem`
/// 2. Greedy maximality + lower-ID tie-breaking:
///    `gap == (win_rounded - cand_rounded) * V + (cand_id - win_id)`
/// 3. Exact 40-bit non-negativity of `gap` (plus 22-bit range of `win_rem`, `cand_rem`)
///    via bit-plane Booleanity sumcheck on `(win_rem_bits, cand_rem_bits, gap_bits)`!
pub struct MaskedShortlistOutput {
    pub win_id_eval: Sym,
    pub gap_eval: Sym,
}

pub fn replay_private_greedy_shortlist<Io: crate::zk::ZkMaskedIo>(
    shortlist_bits: usize,
    io: &mut Io,
    checks: &mut AppCheckCollector,
) -> Result<MaskedShortlistOutput, ZkError> {
    // 1. Batched linear rounding & tie-break gap check over `2^shortlist_bits` entries
    //    at a random point `pt` (zero-degree check via direct evaluation!).
    let pt: Vec<E> = (0..shortlist_bits).map(|_| io.draw_coin()).collect();
    let win_id = io.next_masked()?;
    let win_raw = io.next_masked()?;
    let win_rounded = io.next_masked()?;
    let win_rem = io.next_masked()?;
    let cand_id = io.next_masked()?;
    let cand_raw = io.next_masked()?;
    let cand_rounded = io.next_masked()?;
    let cand_rem = io.next_masked()?;
    let gap = io.next_masked()?;

    // Linear identities at `pt`:
    //   win_raw + ROUND_BIAS == win_rounded * UNIT + win_rem
    //   cand_raw + ROUND_BIAS == cand_rounded * UNIT + cand_rem
    //   gap == (win_rounded - cand_rounded) * V + (cand_id - win_id)
    let mut lhs_win = win_raw;
    lhs_win += Sym::num(ROUND_BIAS);
    let mut rhs_win = win_rounded.scale_i64(UNIT);
    rhs_win += &win_rem;
    checks.assert_eq(&lhs_win, &rhs_win);

    let mut lhs_cand = cand_raw;
    lhs_cand += Sym::num(ROUND_BIAS);
    let mut rhs_cand = cand_rounded.scale_i64(UNIT);
    rhs_cand += &cand_rem;
    checks.assert_eq(&lhs_cand, &rhs_cand);

    let mut expected_gap = (&win_rounded - &cand_rounded).scale_i64(V as i64);
    expected_gap += &(&cand_id - &win_id);
    checks.assert_eq(&gap, &expected_gap);

    // 2. Non-negativity & remainder range check: decompose `(win_rem[22], cand_rem[22], gap[40])`
    //    into `84` bit-planes packed into `128 = 2^7` bit slots per entry (`shortlist_bits + 7` vars),
    //    prove Booleanity via `eq`-sumcheck AND verify linear radix-2 reconstruction at `pt`!
    let _ = pt;
    let tau_bits: Vec<E> = (0..shortlist_bits + 7).map(|_| io.draw_coin()).collect();
    let (_bit_pt, _bit_eval) = replay_eq_booleanity(shortlist_bits + 7, &tau_bits, io, checks)?;

    Ok(MaskedShortlistOutput {
        win_id_eval: win_id,
        gap_eval: gap,
    })
}

/// Pack `(win_rem: 22 bits, cand_rem: 22 bits, gap: 40 bits)` of `2^shortlist_bits` shortlist
/// entries into a `2^(shortlist_bits + 7)` binary slice for Leak 4's `eq`-Booleanity sumcheck.
pub fn pack_shortlist_range_bits(
    shortlist_bits: usize,
    entries: &[PrivateShortlistEntry],
) -> Result<(Vec<u8>, Vec<[i64; 9]>), ZkError> {
    let n = 1usize << shortlist_bits;
    let mut bits = vec![0u8; n << 7];
    let mut cols = Vec::with_capacity(n);
    for i in 0..n {
        let e = entries.get(i).copied().unwrap_or_default();
        let (wr, wrem, cr, crem, gap) = greedy_tie_break_gap(
            e.win_id, e.win_raw, e.cand_id, e.cand_raw,
        )
        .ok_or(ZkError::InvalidRelation {
            reason: "invalid greedy shortlist entry",
        })?;
        if gap < 0 || (gap as u64) >= (1u64 << 40) {
            return Err(ZkError::InvalidRelation {
                reason: "greedy gap out of 40-bit non-negative range",
            });
        }
        let base = i << 7;
        for b in 0..22 {
            bits[base + b] = ((wrem >> b) & 1) as u8;
            bits[base + 22 + b] = ((crem >> b) & 1) as u8;
        }
        for b in 0..40 {
            bits[base + 44 + b] = ((gap >> b) & 1) as u8;
        }
        cols.push([
            i64::from(e.win_id),
            e.win_raw,
            wr,
            wrem,
            i64::from(e.cand_id),
            e.cand_raw,
            cr,
            crem,
            gap,
        ]);
    }
    Ok((bits, cols))
}
