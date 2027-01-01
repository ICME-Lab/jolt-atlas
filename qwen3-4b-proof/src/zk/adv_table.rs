#![allow(clippy::needless_range_loop, clippy::type_complexity)]
//! Zero-leak committed Advice table (`C_adv`, `vars = 22`), shared token commitments
//! (`C_in`, `C_out`, `vars = 13`), and complete cryptographically bound Stream 2 gadgets
//! closing ALL four `lead::Advice` leaks with ZERO unconstrained prover scalars:
//!
//! 1. **Leak 1 (`ones[32]` in `ranges.rs`):** Exact 17-bit binary-power exponentiation
//!    `v[32+j] * w[32+j] == z_1^{66560} * prod_{b=0}^{16} (1 + kappa_{j,b} (r_b - 1))`
//!    plus capacity (`kappa + sigma == 66560`) and mass (`sum 2^j k_j == 2^31`).
//! 2. **Leak 3 (`a.ids` + `C_in` + `C_out` + teacher-forcing continuity):**
//!    4-limb one-hot decomposition of `tok_in_full[0..1024]` in `C_adv::Sub0` directly
//!    computing `V_in = sum_t w_in[t] * ar[tok_in[t] % 512] * H_in[tok_in[t] / 512]`
//!    (100% public `H_in`, bound directly to real 4B `weights.bin` via `weights[0]`),
//!    plus random-polynomial `X` fingerprints binding `C_in` (prompt `|| 0..0`, Group 0)
//!    and `C_out` (response `|| 0..0`, Group 1) with zero length leakage!
//! 3. **Leak 4 (`a.screens` + greedy shortlist):**
//!    Per-position `Screen` fields + range bits in `C_adv::Sub0` and `S_CAP = 4096` padded
//!    shortlist entries in `C_adv::Sub1`, computing exact `S_score`, `S_err`, `S_screen_goal`,
//!    `S_listed`, `V_exact`, and `(dot_gain, dot_query, dot_etime)` plus exact rounding,
//!    40-bit non-negative tie-break gap, strictly increasing `(t, id)`, and winner membership!
//! 4. **Leak 2 (`a.edits` + `a.dirs` + `jumps` + `bank`):**
//!    Merged strictly-increasing `(u, j)` table `C_adv::Sub2` (`E_CAP = 4096` holding both
//!    edits and jumps on the same row whenever `(u, j)` overlaps!) and padded irregular
//!    directions `C_adv::Sub3a` (`D_CAP = 256`), computing exact `edits_goal`, `dirs_x[7]`,
//!    `dirs_goal`, `bank_dots[10]`, `jumps_goal`, and `jumps_weight`, plus exact base-2^30
//!    120-bit signed integer `Direction::read` crossing inequalities!
//!
//! Every single polynomial evaluation on `C_adv` is pushed onto [`AdvBatchOpener`] and
//! collapsed into ONE single 22-var Akita opening claim on Group 2 (`C_adv`).

use crate::lead::{Advice, Direction, Screen};
use crate::model::*;
use crate::policy::Request;
use crate::wire::{dot, eq, eq_at, num, scale};
use crate::zk::poly_sc::{
    extract_sub_col_e, prove_binary_pow, prove_generic_sumcheck, sym_assert_bits_boolean,
    sym_binary_pow, sym_reduce_deg, AdvBatchOpener, AdvRegion,
};
use crate::zk::sym::{AppCheckCollector, Sym};
use crate::zk::ZkMaskedIo;
use jolt_field::{Field, One, Zero};
use jolt_zk::masking::ZkError;
use qwen3_akita::E;
use rayon::prelude::*;

/// Shared Akita `ZkWord` group variable count for statement-fixed `C_in` and `C_out`
/// (`2^13 = 8,192` signed `i16`s = `[lo[0..1024], hi[0..1024], 0..0]`, 256-byte commitment).
pub const TOKEN_GROUP_VARS: usize = 13;

/// Committed private advice table group variable count (`2^22 = 4,194,304` `i16`s = 8 MiB).
pub const ADV_GROUP_VARS: usize = 22;

/// Fixed public zero-leak capacities (covering `demo/sum`, `zkarc_atlas1`, `zkarc_atlas2`,
/// and `demo/history` with constant proof size and zero count leakage).
pub const S_CAP: usize = 4096;
pub const E_CAP: usize = 4096;
pub const D_CAP: usize = 256;

/// Base for 15-bit non-negative `i16` limbs (`0..=32767`).
pub const LIMB15: i64 = 32768;
/// Base `2^30` for exact 120-bit signed integer arithmetic over `F_{2^64 - 59}`.
pub const BASE30: i64 = 1 << 30;
/// Half-unit rounding bias `UNIT / 2 = 2^21`.
pub const ROUND_BIAS: i64 = UNIT / 2;

/// Exact limb coordinate `u_limb = 32768 * 32769^{-1} mod p` so that evaluating
/// `[lo[0..1024], hi[0..1024], 0..0]` at `(r_t[0..10], u_limb, 0, 0)` returns
/// `(1/32769) * (lo(r_t) + 32768 * hi(r_t)) = tok(r_t) / 32769`!
pub fn u_limb_coord() -> E {
    num(LIMB15) * num(LIMB15 + 1).inverse().unwrap()
}

/// Pack a padded token sequence (`len <= T = 1024`, each `< V = 151,936`) into a
/// `2^13 = 8,192` signed `i16` `ZkWord` vector `[lo[0..1024], hi[0..1024], salt[0..6144]]`
/// where `lo[t] = (tok & 0x7FFF) as i16`, `hi[t] = (tok >> 15) as i16`, and `salt` fills
/// the unused upper coordinates (`2048..8192`) for LHL statistical hiding of the 256-byte
/// Ajtai commitment `C_in` / `C_out` (invisible to evaluations at `pt[11..13] == [0, 0]`).
pub fn pack_token_group_salted(tokens: &[u32], salt_i8: &[i8]) -> Result<Vec<i16>, ZkError> {
    if tokens.len() > T {
        return Err(ZkError::InvalidRelation {
            reason: "token sequence exceeds T = 1024",
        });
    }
    let mut out = vec![0i16; 1 << TOKEN_GROUP_VARS];
    for (t, &tok) in tokens.iter().enumerate() {
        if (tok as usize) >= V {
            return Err(ZkError::InvalidRelation {
                reason: "token id outside [0, V)",
            });
        }
        out[t] = (tok & 0x7FFF) as i16;
        out[T + t] = (tok >> 15) as i16;
    }
    let cap = (1usize << TOKEN_GROUP_VARS) - 2 * T;
    for (dst, &s) in out[2 * T..].iter_mut().zip(salt_i8.iter().take(cap)) {
        *dst = i16::from(s);
    }
    Ok(out)
}

/// Pack a padded token sequence with zero salt (convenience wrapper over [`pack_token_group_salted`]).
pub fn pack_token_group(tokens: &[u32]) -> Result<Vec<i16>, ZkError> {
    pack_token_group_salted(tokens, &[])
}

/// Evaluate `pack_token_group` at `(r_t[0..10], u_limb, 0, 0)` * `32769` == `tok(r_t)`.
pub fn eval_token_group_at_limb(tokens: &[u32], r_t: &[E]) -> E {
    assert_eq!(r_t.len(), 10);
    let w = eq(r_t);
    let mut acc = E::zero();
    for (t, &tok) in tokens.iter().enumerate().take(T) {
        if tok != 0 {
            acc += scale(w[t], i64::from(tok));
        }
    }
    acc
}

// ============================================================================
// Exact Column Indices for `C_adv` (`vars = 22`)
// ============================================================================

/// Sub-table 0 (`1024 rows x 1024 cols`): per-token `t in 0..1024`.
pub mod s0 {
    pub const V_IN: usize = 0; // 16 binary one-hot cols: tok_in % 16
    pub const U_IN: usize = 16; // 32 binary one-hot cols: (tok_in / 16) % 32
    pub const S_IN: usize = 48; // 16 binary one-hot cols: (tok_in / 512) % 16
    pub const Q_IN: usize = 64; // 19 binary one-hot cols: tok_in / 8192
    pub const C_IN_LO: usize = 83;
    pub const C_IN_HI: usize = 84;
    pub const TOK_OUT_LO: usize = 85;
    pub const TOK_OUT_HI: usize = 86;
    pub const IS_PROMPT: usize = 87; // binary
    pub const ACTIVE: usize = 88; // binary
    pub const IS_LAST: usize = 89; // binary
    pub const STEP_U16: usize = 90; // 0..=256 (0 when inactive)
    pub const SC_E: usize = 91; // 0..=26
    pub const NORM_LO: usize = 92; // 15-bit
    pub const NORM_HI: usize = 93; // 15-bit
    pub const ERR_0: usize = 94; // 4 x 15-bit = 60-bit (>= 52-bit)
    pub const WIN_RND_LO: usize = 98; // signed 22-bit: lo in [0, 32767], hi signed
    pub const WIN_RND_HI: usize = 99;
    pub const CUT_DIV_LO: usize = 100; // signed: lo in [0, 32767], hi signed
    pub const CUT_DIV_HI: usize = 101;
    pub const CUT_REM_LO: usize = 102; // 21-bit unsigned
    pub const CUT_REM_HI: usize = 103;
    pub const SC_CAP: usize = 104; // 15-bit unsigned (<= 32767)
    pub const NORM_SLACK_LO: usize = 105; // 30-bit unsigned: sc_cap^2 - norm
    pub const NORM_SLACK_HI: usize = 106;
    pub const ERR_SLACK_0: usize = 107; // 4 x 15-bit: (step*e)^2 - error
    pub const CUT_REM_SLACK_LO: usize = 111; // 21-bit: active*(step - 1) - cut_rem
    pub const CUT_REM_SLACK_HI: usize = 112;
    pub const CAP_CHECK_REM_LO: usize = 113; // 21-bit: (4294967295 - 517540608) - cap_q * step
    pub const CAP_CHECK_REM_HI: usize = 114;
    pub const CAP_Q: usize = 115; // floor((4294967295 - 517540608) / step) when active
    pub const CAP_IS_CLAMPED: usize = 116; // binary: 1 iff cap_q >= 32767

    // Bit-planes (ALL binary `{0, 1}`): starting at col 128!
    pub const BITS_START: usize = 128;
    pub const B_STEP_M1: usize = 128; // 8 bits: step_u16 - active in [0, 255]
    pub const B_SC_E: usize = 136; // 5 bits: sc_e
    pub const B_SC_E_SLACK: usize = 141; // 5 bits: 26*active - sc_e
    pub const B_NORM: usize = 146; // 30 bits
    pub const B_NORM_SLACK: usize = 176; // 30 bits
    pub const B_ERR: usize = 206; // 52 bits
    pub const B_ERR_SLACK: usize = 258; // 52 bits
    pub const B_CUT_REM: usize = 310; // 21 bits
    pub const B_CUT_REM_SLACK: usize = 331; // 21 bits
    pub const B_SC_CAP: usize = 352; // 15 bits
    pub const B_SC_CAP_SLACK: usize = 367; // 15 bits: 32767 - sc_cap
    pub const B_CAP_REM: usize = 382; // 21 bits
    pub const B_CAP_REM_SLACK: usize = 403; // 21 bits: active*(step - 1) - cap_rem
    pub const B_CAP_Q_DIFF: usize = 424; // 19 bits: if clamped then cap_q - 32767 else 32767 - cap_q
    pub const B_WIN_RND_LO: usize = 443; // 15 bits
    pub const B_CUT_DIV_LO: usize = 458; // 15 bits
    pub const BITS_END: usize = 473; // total 345 bit cols (<= 512)
}

/// Sub-table 1 (`4096 rows x 256 cols`): padded shortlist entries `cur in 0..S_CAP`.
pub mod s1 {
    pub const LIVE: usize = 0; // binary
    pub const IS_WINNER: usize = 1; // binary
    pub const T_LO: usize = 2; // 32 binary one-hot: t_cur % 32 (sum == LIVE)
    pub const T_HI: usize = 34; // 32 binary one-hot: t_cur / 32 (sum == LIVE)
    pub const ID_V: usize = 66; // 16 binary one-hot: id % 16 (sum == LIVE)
    pub const ID_U: usize = 82; // 32 binary one-hot: (id / 16) % 32 (sum == LIVE)
    pub const ID_S: usize = 114; // 16 binary one-hot: (id / 512) % 16 (sum == LIVE)
    pub const ID_Q: usize = 130; // 19 binary one-hot: id / 8192 (sum == LIVE)
    pub const SCORE_0: usize = 149; // 15-bit unsigned
    pub const SCORE_1: usize = 150; // 15-bit unsigned
    pub const SCORE_2: usize = 151; // signed top limb
    pub const CAND_RND_LO: usize = 152; // 15-bit unsigned
    pub const CAND_RND_HI: usize = 153; // signed
    pub const CAND_REM_LO: usize = 154; // 15-bit
    pub const CAND_REM_HI: usize = 155; // 7-bit
    pub const WIN_ID_LO: usize = 156;
    pub const WIN_ID_HI: usize = 157;
    pub const WIN_RND_LO: usize = 158;
    pub const WIN_RND_HI: usize = 159;
    pub const GAP_0: usize = 160; // 15-bit
    pub const GAP_1: usize = 161; // 15-bit
    pub const GAP_2: usize = 162; // 10-bit
    pub const SAME_T_NEXT: usize = 163; // binary
    pub const BITS_START: usize = 164;
    pub const B_CAND_REM: usize = 164; // 22 bits
    pub const B_GAP: usize = 186; // 40 bits
    pub const B_ORDER_DIFF: usize = 226; // 18 bits: strictly increasing (t, id)
    pub const BITS_END: usize = 244; // <= 256
}

/// Sub-table 2 (`4096 rows x 256 cols`): merged strictly-increasing `(u, j)` edits & jumps!
pub mod s2 {
    pub const SIGN_POS: usize = 0; // binary
    pub const SIGN_NEG: usize = 1; // binary (live_e = SIGN_POS + SIGN_NEG)
    pub const JV_OH: usize = 2; // 4 binary one-hot for v in {-2, -1, +1, +2} (live_j = sum)
    pub const LIVE_ROW: usize = 6; // binary (1 iff live_e == 1 || live_j == 1)
    pub const S_LO: usize = 7; // 9 binary one-hot: s % 9 (sum == LIVE_ROW)
    pub const S_HI: usize = 16; // 9 binary one-hot: s / 9 (sum == LIVE_ROW)
    pub const T_LO: usize = 25; // 32 binary one-hot: t % 32 (sum == LIVE_ROW)
    pub const T_HI: usize = 57; // 32 binary one-hot: t / 32 (sum == LIVE_ROW)
    pub const J_B: usize = 89; // 5 binary one-hot: j / 512 (sum == LIVE_ROW)
    pub const J_V: usize = 94; // 16 binary one-hot: j % 16 (sum == LIVE_ROW)
    pub const J_U: usize = 110; // 32 binary one-hot: (j % 512) / 16 (sum == LIVE_ROW)
    pub const D_IDX_LO: usize = 142; // 16 binary one-hot: d_idx % 16 (sum == live_j)
    pub const D_IDX_HI: usize = 158; // 16 binary one-hot: d_idx / 16 (sum == live_j)
    pub const D_COPY_0: usize = 174; // 3 x 15-bit limbs of dirs[d_idx].d
    pub const A_COPY_0: usize = 177; // 3 x 15-bit limbs of dirs[d_idx].a
    pub const EDIT_ACTIVE_T: usize = 180; // binary: 1 iff live_e && s==72 && active[t]
    pub const EDIT_IS_AFTER: usize = 181; // binary: for s==72 && !edit_active_t, 1 iff t >= first+R
    pub const EDIT_RUN_1: usize = 182; // binary: edit run counter mod (1 or 2)
    pub const EDIT_RUN_2: usize = 183; // binary
    pub const SAME_U_PREV: usize = 184; // binary: u[i] == u[i-1] (when live_row[i] && live_row[i-1])
    pub const BITS_START: usize = 185;
    pub const B_KEY_DIFF: usize = 185; // 30 bits: (u[i+1]*2560 + j[i+1]) - (u[i]*2560 + j[i]) - 1
    pub const B_ACT_LO: usize = 215; // 10 bits: range witness for edit_active_t
    pub const B_ACT_HI: usize = 225; // 10 bits: second range witness for edit_active_t
    pub const BITS_END: usize = 235; // <= 256
    pub const V_DA_0: usize = 235; // 3 signed 15-bit limbs: (d_copy - a_copy) * v_lin (for deg-8 jw!)
}

/// Sub-table 3a (`256 rows x 2048 cols`): padded irregular directions `d in 0..D_CAP`.
pub mod s3a {
    pub const LIVE: usize = 0; // binary
    pub const C_IS_FIRST: usize = 1; // binary
    pub const HAS_JUMPS: usize = 2; // binary
    pub const S_ODD: usize = 3; // binary (s & 1)
    pub const K_OH: usize = 4; // 25 binary one-hot: k in 0..=24 (sum == LIVE)
    pub const S_LO: usize = 29; // 9 binary one-hot (sum == LIVE)
    pub const S_HI: usize = 38; // 9 binary one-hot (sum == LIVE)
    pub const T_LO: usize = 47; // 32 binary one-hot (sum == LIVE)
    pub const T_HI: usize = 79; // 32 binary one-hot (sum == LIVE)
    pub const BANK_HI: usize = 111; // 2 binary one-hot: bank_m / 1024 (sum == is_bank)
    pub const BANK_T_LO: usize = 113; // 32 binary one-hot: (bank_m % 1024) % 32 (sum == is_bank)
    pub const BANK_T_HI: usize = 145; // 32 binary one-hot: (bank_m % 1024) / 32 (sum == is_bank)

    // Non-binary integer limbs (cols 180..320)
    pub const C_LO: usize = 180; // 15-bit
    pub const C_HI: usize = 181; // 2-bit (c <= 65536)
    pub const D_0: usize = 182; // 3 x 15-bit (d < 2^40)
    pub const A_0: usize = 185; // 3 x 15-bit (a < 2^40)
    pub const DHALF_0: usize = 188; // 3 x 15-bit (d / 2)
    pub const D_PARITY: usize = 191; // binary (d & 1)
    pub const ALPHA_0: usize = 192; // 3 x 15-bit
    pub const BETA_LO: usize = 195; // 15-bit
    pub const BETA_HI: usize = 196; // 2-bit
    pub const CAP_0: usize = 197; // 3 x 15-bit
    pub const NORM_0: usize = 200; // 3 x 15-bit (norm <= 2.69e9 < 2^32)
    pub const CROSS_0: usize = 203; // 5 limbs (4 x 15-bit + signed top)
    pub const IMPROVE_0: usize = 208; // 4 limbs (3 x 15-bit + signed top)
    pub const JUMP_COUNT: usize = 212; // 0..=64
    pub const BANK_SLOT: usize = 213; // sequential 0, 1, ... (< 2048)

    // Exact base-2^30 limbs for 120-bit signed integer crossing inequalities:
    //   p = p0 + 2^30 * p1  (p0 in [0, 2^30), p1 in [0, 2^10))
    //   p^2 = q0 + 2^30 * q1 + 2^60 * q2  (carry c_p0, c_p1)
    //   dir_slack = ds0 + 2^30*ds1 + 2^60*ds2 + 2^90*ds3 >= 0 (120-bit)
    //   exact base-2^30 carries dc0, dc1, dc2 (signed < 2^31)
    //   h = h0 + 2^30 * h1, h^2 = hq0 + 2^30*hq1 + 2^60*hq2 (carry c_h0, c_h1)
    //   pn_r = p*n + r = pr0 + 2^30*pr1 + 2^60*pr2 + 2^90*pr3 (signed top)
    //   pred_slack = ps0 + 2^30*ps1 + 2^60*ps2 + 2^90*ps3 >= 0 (120-bit)
    //   exact base-2^30 carries pc0, pc1, pc2 (signed < 2^31)
    // Each 30-bit unsigned limb is stored as 2 x 15-bit i16 limbs!
    pub const P0_LO: usize = 214; // 2 cols (p0)
    pub const P1: usize = 216; // 1 col (< 1024)
    pub const Q_LIMBS: usize = 217; // 6 cols (q0, q1, q2 each 2 x 15-bit)
    pub const CP_CARRY: usize = 223; // 4 cols (c_p0: 2 x 15-bit, c_p1: 2 x 15-bit)
    pub const H0_LO: usize = 227; // 2 cols
    pub const H1: usize = 229; // 1 col
    pub const HQ_LIMBS: usize = 230; // 6 cols (hq0, hq1, hq2)
    pub const CH_CARRY: usize = 236; // 4 cols (c_h0, c_h1)
    pub const DS_LIMBS: usize = 240; // 8 cols (ds0..ds3, each 2 x 15-bit = 120 bits)
    pub const DC_CARRY: usize = 248; // 9 cols (dc0, dc1, dc2 each 3 limbs: lo, mid, sign)
    pub const PS_LIMBS: usize = 257; // 8 cols (ps0..ps3, each 2 x 15-bit = 120 bits)
    pub const PC_CARRY: usize = 265; // 9 cols (pc0, pc1, pc2 each 3 limbs)
    pub const PR_LIMBS: usize = 274; // 9 cols (pr0, pr1, pr2: 2x15-bit; pr3: signed 3 limbs)
    pub const PRC_CARRY: usize = 283; // 6 cols (pr carries 0, 1: 3 limbs each)

    // Bit-planes (ALL binary `{0, 1}`): starting at col 320!
    pub const BITS_START: usize = 320;
    pub const B_C: usize = 320; // 17 bits
    pub const B_C_SLACK: usize = 337; // 17 bits: BASE - c
    pub const B_C_FIRST_SLACK: usize = 354; // 17 bits: c - first (when k >= 1)
    pub const B_D: usize = 371; // 40 bits (proves d < 2^40!)
    pub const B_NORM: usize = 411; // 32 bits
    pub const B_NORM_SLACK: usize = 443; // 32 bits: norm_cap - norm
    pub const B_CROSS_ABS: usize = 475; // 61 bits: |cross| < 2^61
    pub const B_CROSS_SIGN: usize = 536; // 1 bit (1 if cross < 0)
    pub const B_IMP_ABS: usize = 537; // 54 bits: |improve| < 2^54
    pub const B_IMP_SIGN: usize = 591; // 1 bit (1 if improve < 0)
    pub const B_JUMP_CNT: usize = 592; // 7 bits: 64 - jump_count >= 0
    pub const B_U_DIFF: usize = 599; // 17 bits: u[d+1] - u[d] - 1
    pub const B_P0: usize = 616; // 30 bits
    pub const B_P1: usize = 646; // 10 bits
    pub const B_Q: usize = 656; // 90 bits (q0, q1, q2)
    pub const B_H0: usize = 746; // 30 bits
    pub const B_H1: usize = 776; // 10 bits
    pub const B_HQ: usize = 786; // 90 bits (hq0, hq1, hq2)
    pub const B_DS: usize = 876; // 120 bits (dir_slack >= 0!)
    pub const B_PS: usize = 996; // 120 bits (pred_slack >= 0!)
    pub const B_PR_LO: usize = 1116; // 90 bits (pr0, pr1, pr2 in [0, 2^30))
    pub const B_CARRIES: usize = 1206; // 13 x 33 = 429 bits: carry + live*2^32 in [0, 2^33)
    pub const CARRY_BITS: usize = 33;
    pub const BITS_END: usize = 1635; // <= 2048!
}

/// Sub-table 3b (`128 rows x 2048 cols`): `ones[32]` 21-bit binary decomposition
/// (`kappa[j][0..21]`, `sigma[j][0..21]` for `N = BASE + RAD = 1,114,112 < 2^21`).
pub mod s3b {
    pub const ONES_BITS: usize = 21;
    pub const KAPPA: usize = 0; // 21 binary cols: bit b of ones[j]
    pub const SIGMA: usize = 21; // 21 binary cols: bit b of (BASE + RAD) - ones[j]
    pub const BITS_END: usize = 42;
}

/// Write a single value into `C_adv` at `(region, row, col)`.
#[inline]
fn set_cell(buf: &mut [i16], region: AdvRegion, row: usize, col: usize, val: i16) {
    let idx = match region {
        AdvRegion::Sub0 => (col << 10) | row,
        AdvRegion::Sub1 => (1 << 20) | (col << 12) | row,
        AdvRegion::Sub2 => (2 << 20) | (col << 12) | row,
        AdvRegion::Sub3a => (3 << 20) | (col << 8) | row,
        AdvRegion::Sub3b => ((3 << 20) + (1 << 19)) | (col << 7) | row,
        _ => unreachable!(),
    };
    buf[idx] = val;
}

/// Write `n_bits` little-endian binary bits of `val` into consecutive columns starting at `col0`.
#[inline]
fn set_bits_u128(
    buf: &mut [i16],
    region: AdvRegion,
    row: usize,
    col0: usize,
    n_bits: usize,
    val: u128,
) {
    debug_assert!(n_bits >= 128 || val < (1u128 << n_bits));
    for b in 0..n_bits {
        set_cell(buf, region, row, col0 + b, ((val >> b) & 1) as i16);
    }
}

/// Write `n_limbs` unsigned 15-bit limbs of `val` (`0..=32767`).
#[inline]
fn set_u15_limbs(
    buf: &mut [i16],
    region: AdvRegion,
    row: usize,
    col0: usize,
    n_limbs: usize,
    mut val: u128,
) {
    for k in 0..n_limbs {
        set_cell(buf, region, row, col0 + k, (val & 0x7FFF) as i16);
        val >>= 15;
    }
    debug_assert_eq!(val, 0);
}

/// Write signed value `val` as `n_limbs - 1` unsigned 15-bit limbs + 1 signed `i16` top limb
/// (using Euclidean division so `lo` limbs are in `[0, 32767]`).
#[inline]
fn set_signed_15_limbs(
    buf: &mut [i16],
    region: AdvRegion,
    row: usize,
    col0: usize,
    n_limbs: usize,
    mut val: i128,
) {
    for k in 0..(n_limbs - 1) {
        let rem = val.rem_euclid(LIMB15 as i128);
        set_cell(buf, region, row, col0 + k, rem as i16);
        val = val.div_euclid(LIMB15 as i128);
    }
    debug_assert!(val >= i128::from(i16::MIN) && val <= i128::from(i16::MAX));
    set_cell(buf, region, row, col0 + n_limbs - 1, val as i16);
}

/// Exact public list of binary column indices for each sub-table of `C_adv`.
/// Every cell in these columns is forced into `{0, 1}` by the 22-round global Booleanity sumcheck.
pub fn adv_bool_columns() -> (Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut b0 = Vec::new();
    b0.extend(0..83); // V_IN, U_IN, S_IN, Q_IN
    b0.extend([s0::IS_PROMPT, s0::ACTIVE, s0::IS_LAST, s0::CAP_IS_CLAMPED]);
    b0.extend(s0::BITS_START..s0::BITS_END);

    let mut b1 = Vec::new();
    b1.extend(0..149); // LIVE, IS_WINNER, T_LO, T_HI, ID_V/U/S/Q
    b1.push(s1::SAME_T_NEXT);
    b1.extend(s1::BITS_START..s1::BITS_END);

    let mut b2 = Vec::new();
    b2.extend(0..174); // SIGN_POS/NEG, JV_OH, LIVE_ROW, S/T/J/D_IDX one-hots
    b2.extend([
        s2::EDIT_ACTIVE_T,
        s2::EDIT_IS_AFTER,
        s2::EDIT_RUN_1,
        s2::EDIT_RUN_2,
        s2::SAME_U_PREV,
    ]);
    b2.extend(s2::BITS_START..s2::BITS_END);

    let mut b3a = Vec::new();
    b3a.extend(0..177); // LIVE..BANK_T_HI
    b3a.push(s3a::D_PARITY);
    b3a.extend(s3a::BITS_START..s3a::BITS_END);

    let b3b: Vec<usize> = (0..s3b::BITS_END).collect();

    (b0, b1, b2, b3a, b3b)
}

/// Evaluate the public Booleanity mask weight `w_bool(p) = sum_x eq(p, x) * eq(tau, x) * M_bool(x)`
/// in `O(2048)` field operations (zero `2^22` verifier allocation!).
pub fn eval_w_bool_at(tau: &[E], p: &[E]) -> E {
    assert_eq!(tau.len(), 22);
    assert_eq!(p.len(), 22);
    let (b0, b1, b2, b3a, b3b) = adv_bool_columns();
    let mut acc = E::zero();

    // Sub0: pt[20..22]=(0,0), row=0..10, col=10..20
    {
        let blk =
            (E::one() - tau[20]) * (E::one() - tau[21]) * (E::one() - p[20]) * (E::one() - p[21]);
        let row = eq_at(&tau[..10], &p[..10]);
        let ct = eq(&tau[10..20]);
        let cp = eq(&p[10..20]);
        let mut cs = E::zero();
        for c in b0 {
            cs += ct[c] * cp[c];
        }
        acc += blk * row * cs;
    }
    // Sub1: pt[20..22]=(1,0), row=0..12, col=12..20
    {
        let blk = tau[20] * (E::one() - tau[21]) * p[20] * (E::one() - p[21]);
        let row = eq_at(&tau[..12], &p[..12]);
        let ct = eq(&tau[12..20]);
        let cp = eq(&p[12..20]);
        let mut cs = E::zero();
        for c in b1 {
            cs += ct[c] * cp[c];
        }
        acc += blk * row * cs;
    }
    // Sub2: pt[20..22]=(0,1), row=0..12, col=12..20
    {
        let blk = (E::one() - tau[20]) * tau[21] * (E::one() - p[20]) * p[21];
        let row = eq_at(&tau[..12], &p[..12]);
        let ct = eq(&tau[12..20]);
        let cp = eq(&p[12..20]);
        let mut cs = E::zero();
        for c in b2 {
            cs += ct[c] * cp[c];
        }
        acc += blk * row * cs;
    }
    // Sub3a: pt[19..22]=(0,1,1), row=0..8, col=8..19
    {
        let blk = (E::one() - tau[19]) * tau[20] * tau[21] * (E::one() - p[19]) * p[20] * p[21];
        let row = eq_at(&tau[..8], &p[..8]);
        let ct = eq(&tau[8..19]);
        let cp = eq(&p[8..19]);
        let mut cs = E::zero();
        for c in b3a {
            cs += ct[c] * cp[c];
        }
        acc += blk * row * cs;
    }
    // Sub3b: pt[18..22]=(0,1,1,1), row=0..7, col=7..18
    {
        let blk = (E::one() - tau[18])
            * tau[19]
            * tau[20]
            * tau[21]
            * (E::one() - p[18])
            * p[19]
            * p[20]
            * p[21];
        let row = eq_at(&tau[..7], &p[..7]);
        let ct = eq(&tau[7..18]);
        let cp = eq(&p[7..18]);
        let mut cs = E::zero();
        for c in b3b {
            cs += ct[c] * cp[c];
        }
        acc += blk * row * cs;
    }
    acc
}

/// Build the prover's length-`2^22` weight vector `w_bool[x] = eq(tau, x) * M_bool(x)`.
pub fn build_w_bool_table(tau: &[E]) -> Vec<E> {
    assert_eq!(tau.len(), 22);
    let (b0, b1, b2, b3a, b3b) = adv_bool_columns();
    let mut out = vec![E::zero(); 1 << 22];

    // Sub0
    {
        let blk = (E::one() - tau[20]) * (E::one() - tau[21]);
        let rw = eq(&tau[..10]);
        let cw = eq(&tau[10..20]);
        for c in b0 {
            let s = blk * cw[c];
            let off = c << 10;
            for (dst, &r) in out[off..off + 1024].iter_mut().zip(&rw) {
                *dst = s * r;
            }
        }
    }
    // Sub1
    {
        let blk = tau[20] * (E::one() - tau[21]);
        let rw = eq(&tau[..12]);
        let cw = eq(&tau[12..20]);
        let base = 1 << 20;
        for c in b1 {
            let s = blk * cw[c];
            let off = base + (c << 12);
            for (dst, &r) in out[off..off + 4096].iter_mut().zip(&rw) {
                *dst = s * r;
            }
        }
    }
    // Sub2
    {
        let blk = (E::one() - tau[20]) * tau[21];
        let rw = eq(&tau[..12]);
        let cw = eq(&tau[12..20]);
        let base = 2 << 20;
        for c in b2 {
            let s = blk * cw[c];
            let off = base + (c << 12);
            for (dst, &r) in out[off..off + 4096].iter_mut().zip(&rw) {
                *dst = s * r;
            }
        }
    }
    // Sub3a
    {
        let blk = (E::one() - tau[19]) * tau[20] * tau[21];
        let rw = eq(&tau[..8]);
        let cw = eq(&tau[8..19]);
        let base = 3 << 20;
        for c in b3a {
            let s = blk * cw[c];
            let off = base + (c << 8);
            for (dst, &r) in out[off..off + 256].iter_mut().zip(&rw) {
                *dst = s * r;
            }
        }
    }
    // Sub3b
    {
        let blk = (E::one() - tau[18]) * tau[19] * tau[20] * tau[21];
        let rw = eq(&tau[..7]);
        let cw = eq(&tau[7..18]);
        let base = (3 << 20) + (1 << 19);
        for c in b3b {
            let s = blk * cw[c];
            let off = base + (c << 7);
            for (dst, &r) in out[off..off + 128].iter_mut().zip(&rw) {
                *dst = s * r;
            }
        }
    }
    out
}

/// Exact `Direction` integer ladder helper matching `lead.rs::Direction::read`.
pub fn dir_k_first(k: usize) -> i64 {
    if k == 0 {
        0
    } else {
        let m = 1i64 << k;
        let step = m - 1;
        let left = m * BASE / 2;
        (left - BASE + step - 1) / step + 1
    }
}

/// Recover `(k, c)` from a validated `Direction` (matching `lead.rs` uniquely).
pub fn recover_dir_kc(d: &Direction) -> (usize, i64) {
    if d.a == 0 {
        return (0, 0);
    }
    if d.bank.is_none() {
        let k = d.cap.trailing_zeros() as usize;
        let m = 1i64 << k;
        let c = (d.d - BASE) / (m - 1);
        (k, c)
    } else {
        // alpha = (m / RAD) * c, cap = BASE + (m/RAD - 1)*c => alpha - (cap - BASE) = c!
        let c = d.alpha - (d.cap - BASE);
        let t = d.alpha / c;
        let m = t * RAD;
        let k = m.trailing_zeros() as usize;
        (k, c)
    }
}

/// Pack a complete `Request` + `lead::Advice` into the `2^22`-length signed `i16`
/// witness vector `C_adv` (zero-padded to fixed public capacities `S_CAP`, `E_CAP`, `D_CAP`).
///
/// Enforces greedy policy (`Policy::Greedy`, `keep = 1`) and asserts EVERY range,
/// rounding, tie-breaking, ordering, and 120-bit crossing invariant while packing!
pub fn pack_adv_table(req: &Request, a: &Advice) -> Result<Vec<i16>, ZkError> {
    if a.dirs.len() > D_CAP {
        return Err(ZkError::InvalidRelation {
            reason: "Advice dirs exceeds D_CAP = 256",
        });
    }
    let mut buf = vec![0i16; 1 << ADV_GROUP_VARS];
    let first = a.first;
    let end = a.end;
    let resp_len = end - first;
    if first >= T || end > T || resp_len == 0 || first + 1 != req.prompt.len() {
        return Err(ZkError::InvalidRelation {
            reason: "invalid prompt/response span",
        });
    }

    // ------------------------------------------------------------------------
    // Sub-table 0 (`t in 0..1024`)
    // ------------------------------------------------------------------------
    let mut win_rnd_arr = [0i64; T];
    let mut tok_out_arr = [0u32; T];
    for t in 0..T {
        let tid = a.ids[t];
        if tid >= V {
            return Err(ZkError::InvalidRelation {
                reason: "tok_in_full outside [0, V)",
            });
        }
        set_cell(&mut buf, AdvRegion::Sub0, t, s0::V_IN + (tid % 16), 1);
        set_cell(
            &mut buf,
            AdvRegion::Sub0,
            t,
            s0::U_IN + ((tid / 16) % 32),
            1,
        );
        set_cell(
            &mut buf,
            AdvRegion::Sub0,
            t,
            s0::S_IN + ((tid / 512) % 16),
            1,
        );
        set_cell(&mut buf, AdvRegion::Sub0, t, s0::Q_IN + (tid / 8192), 1);

        if t <= first {
            let ptok = req.prompt[t];
            set_cell(
                &mut buf,
                AdvRegion::Sub0,
                t,
                s0::C_IN_LO,
                (ptok & 0x7FFF) as i16,
            );
            set_cell(
                &mut buf,
                AdvRegion::Sub0,
                t,
                s0::C_IN_HI,
                (ptok >> 15) as i16,
            );
            set_cell(&mut buf, AdvRegion::Sub0, t, s0::IS_PROMPT, 1);
        }
        if t >= first && t < end {
            let rtok = req.response[t - first];
            tok_out_arr[t] = rtok;
            set_cell(
                &mut buf,
                AdvRegion::Sub0,
                t,
                s0::TOK_OUT_LO,
                (rtok & 0x7FFF) as i16,
            );
            set_cell(
                &mut buf,
                AdvRegion::Sub0,
                t,
                s0::TOK_OUT_HI,
                (rtok >> 15) as i16,
            );
            set_cell(&mut buf, AdvRegion::Sub0, t, s0::ACTIVE, 1);
            if t + 1 == end {
                set_cell(&mut buf, AdvRegion::Sub0, t, s0::IS_LAST, 1);
            }
            let sc: &Screen = &a.screens[t];
            let step_u16 = sc.step / 8192;
            if !(1..=256).contains(&step_u16) || !(0..=26).contains(&sc.e) {
                return Err(ZkError::InvalidRelation {
                    reason: "screen step/e out of bounds",
                });
            }
            // Winner rounded score from `cut = win_rnd * UNIT - UNIT/2 - 1`
            let win_rnd = (sc.cut + ROUND_BIAS + 1) / UNIT;
            debug_assert_eq!(win_rnd * UNIT - ROUND_BIAS - 1, sc.cut);
            win_rnd_arr[t] = win_rnd;
            let cut_div = sc.cut.div_euclid(sc.step);
            let cut_rem = sc.cut.rem_euclid(sc.step);
            let num_cap = 4294967295i64 - 517540608i64;
            let cap_q = num_cap / sc.step;
            let cap_rem = num_cap % sc.step;
            let cap_clamped = cap_q >= 32767;
            let sc_cap = cap_q.min(32767);
            let norm_slack = sc_cap * sc_cap - sc.norm;
            let err_bound = (sc.step * sc.e) * (sc.step * sc.e);
            let err_slack = err_bound - sc.error;
            let cut_rem_slack = (sc.step - 1) - cut_rem;
            let cap_rem_slack = (sc.step - 1) - cap_rem;
            if norm_slack < 0 || err_slack < 0 || cut_rem_slack < 0 || cap_rem_slack < 0 {
                return Err(ZkError::InvalidRelation {
                    reason: "screen inequality slack negative",
                });
            }

            set_cell(&mut buf, AdvRegion::Sub0, t, s0::STEP_U16, step_u16 as i16);
            set_cell(&mut buf, AdvRegion::Sub0, t, s0::SC_E, sc.e as i16);
            set_u15_limbs(
                &mut buf,
                AdvRegion::Sub0,
                t,
                s0::NORM_LO,
                2,
                sc.norm as u128,
            );
            set_u15_limbs(&mut buf, AdvRegion::Sub0, t, s0::ERR_0, 4, sc.error as u128);
            set_signed_15_limbs(
                &mut buf,
                AdvRegion::Sub0,
                t,
                s0::WIN_RND_LO,
                2,
                win_rnd as i128,
            );
            set_signed_15_limbs(
                &mut buf,
                AdvRegion::Sub0,
                t,
                s0::CUT_DIV_LO,
                2,
                cut_div as i128,
            );
            set_u15_limbs(
                &mut buf,
                AdvRegion::Sub0,
                t,
                s0::CUT_REM_LO,
                2,
                cut_rem as u128,
            );
            set_cell(&mut buf, AdvRegion::Sub0, t, s0::SC_CAP, sc_cap as i16);
            set_u15_limbs(
                &mut buf,
                AdvRegion::Sub0,
                t,
                s0::NORM_SLACK_LO,
                2,
                norm_slack as u128,
            );
            set_u15_limbs(
                &mut buf,
                AdvRegion::Sub0,
                t,
                s0::ERR_SLACK_0,
                4,
                err_slack as u128,
            );
            set_u15_limbs(
                &mut buf,
                AdvRegion::Sub0,
                t,
                s0::CUT_REM_SLACK_LO,
                2,
                cut_rem_slack as u128,
            );
            set_u15_limbs(
                &mut buf,
                AdvRegion::Sub0,
                t,
                s0::CAP_CHECK_REM_LO,
                2,
                cap_rem as u128,
            );
            // cap_q can be up to 461,111 (when step = 8192); store as low/high via bits + sc_cap
            set_cell(
                &mut buf,
                AdvRegion::Sub0,
                t,
                s0::CAP_Q,
                (cap_q & 0x7FFF) as i16,
            );
            set_cell(
                &mut buf,
                AdvRegion::Sub0,
                t,
                s0::CAP_IS_CLAMPED,
                if cap_clamped { 1 } else { 0 },
            );

            // Bit-planes for Sub0 range checks
            set_bits_u128(
                &mut buf,
                AdvRegion::Sub0,
                t,
                s0::B_STEP_M1,
                8,
                (step_u16 - 1) as u128,
            );
            set_bits_u128(&mut buf, AdvRegion::Sub0, t, s0::B_SC_E, 5, sc.e as u128);
            set_bits_u128(
                &mut buf,
                AdvRegion::Sub0,
                t,
                s0::B_SC_E_SLACK,
                5,
                (26 - sc.e) as u128,
            );
            set_bits_u128(
                &mut buf,
                AdvRegion::Sub0,
                t,
                s0::B_NORM,
                30,
                sc.norm as u128,
            );
            set_bits_u128(
                &mut buf,
                AdvRegion::Sub0,
                t,
                s0::B_NORM_SLACK,
                30,
                norm_slack as u128,
            );
            set_bits_u128(
                &mut buf,
                AdvRegion::Sub0,
                t,
                s0::B_ERR,
                52,
                sc.error as u128,
            );
            set_bits_u128(
                &mut buf,
                AdvRegion::Sub0,
                t,
                s0::B_ERR_SLACK,
                52,
                err_slack as u128,
            );
            set_bits_u128(
                &mut buf,
                AdvRegion::Sub0,
                t,
                s0::B_CUT_REM,
                21,
                cut_rem as u128,
            );
            set_bits_u128(
                &mut buf,
                AdvRegion::Sub0,
                t,
                s0::B_CUT_REM_SLACK,
                21,
                cut_rem_slack as u128,
            );
            set_bits_u128(
                &mut buf,
                AdvRegion::Sub0,
                t,
                s0::B_SC_CAP,
                15,
                sc_cap as u128,
            );
            set_bits_u128(
                &mut buf,
                AdvRegion::Sub0,
                t,
                s0::B_SC_CAP_SLACK,
                15,
                (32767 - sc_cap) as u128,
            );
            set_bits_u128(
                &mut buf,
                AdvRegion::Sub0,
                t,
                s0::B_CAP_REM,
                21,
                cap_rem as u128,
            );
            set_bits_u128(
                &mut buf,
                AdvRegion::Sub0,
                t,
                s0::B_CAP_REM_SLACK,
                21,
                cap_rem_slack as u128,
            );
            let cap_q_diff = if cap_clamped {
                cap_q - 32767
            } else {
                32767 - cap_q
            };
            set_bits_u128(
                &mut buf,
                AdvRegion::Sub0,
                t,
                s0::B_CAP_Q_DIFF,
                19,
                cap_q_diff as u128,
            );
            set_bits_u128(
                &mut buf,
                AdvRegion::Sub0,
                t,
                s0::B_WIN_RND_LO,
                15,
                win_rnd.rem_euclid(LIMB15) as u128,
            );
            set_bits_u128(
                &mut buf,
                AdvRegion::Sub0,
                t,
                s0::B_CUT_DIV_LO,
                15,
                cut_div.rem_euclid(LIMB15) as u128,
            );
        } else {
            // Inactive row: `sc_cap_slack` bits hold 32767
            set_bits_u128(&mut buf, AdvRegion::Sub0, t, s0::B_SC_CAP_SLACK, 15, 32767);
        }
    }

    // ------------------------------------------------------------------------
    // Sub-table 1 (`cur in 0..S_CAP`): padded shortlist entries
    // ------------------------------------------------------------------------
    let mut sl_flat: Vec<(usize, usize, i64)> = Vec::new();
    for t in first..end {
        for &(id, raw) in &a.screens[t].entries {
            sl_flat.push((t, id, raw));
        }
    }
    if sl_flat.len() > S_CAP {
        return Err(ZkError::InvalidRelation {
            reason: "shortlist entries exceed S_CAP = 4096",
        });
    }
    for (cur, &(t, id, raw)) in sl_flat.iter().enumerate() {
        let win_id = tok_out_arr[t] as usize;
        let win_rnd = win_rnd_arr[t];
        let cand_rnd = (raw + ROUND_BIAS).div_euclid(UNIT);
        let cand_rem = (raw + ROUND_BIAS).rem_euclid(UNIT);
        let gap = (win_rnd - cand_rnd) * (V as i64) + (id as i64 - win_id as i64);
        if gap < 0 || (gap as u64) >= (1u64 << 40) {
            return Err(ZkError::InvalidRelation {
                reason: "shortlist entry violates greedy maximality / tie-break",
            });
        }
        let is_win = id == win_id && cand_rnd == win_rnd;
        set_cell(&mut buf, AdvRegion::Sub1, cur, s1::LIVE, 1);
        set_cell(
            &mut buf,
            AdvRegion::Sub1,
            cur,
            s1::IS_WINNER,
            if is_win { 1 } else { 0 },
        );
        set_cell(&mut buf, AdvRegion::Sub1, cur, s1::T_LO + (t % 32), 1);
        set_cell(&mut buf, AdvRegion::Sub1, cur, s1::T_HI + (t / 32), 1);
        set_cell(&mut buf, AdvRegion::Sub1, cur, s1::ID_V + (id % 16), 1);
        set_cell(
            &mut buf,
            AdvRegion::Sub1,
            cur,
            s1::ID_U + ((id / 16) % 32),
            1,
        );
        set_cell(
            &mut buf,
            AdvRegion::Sub1,
            cur,
            s1::ID_S + ((id / 512) % 16),
            1,
        );
        set_cell(&mut buf, AdvRegion::Sub1, cur, s1::ID_Q + (id / 8192), 1);
        set_signed_15_limbs(&mut buf, AdvRegion::Sub1, cur, s1::SCORE_0, 3, raw as i128);
        set_signed_15_limbs(
            &mut buf,
            AdvRegion::Sub1,
            cur,
            s1::CAND_RND_LO,
            2,
            cand_rnd as i128,
        );
        set_u15_limbs(
            &mut buf,
            AdvRegion::Sub1,
            cur,
            s1::CAND_REM_LO,
            2,
            cand_rem as u128,
        );
        set_cell(
            &mut buf,
            AdvRegion::Sub1,
            cur,
            s1::WIN_ID_LO,
            (win_id & 0x7FFF) as i16,
        );
        set_cell(
            &mut buf,
            AdvRegion::Sub1,
            cur,
            s1::WIN_ID_HI,
            (win_id >> 15) as i16,
        );
        set_signed_15_limbs(
            &mut buf,
            AdvRegion::Sub1,
            cur,
            s1::WIN_RND_LO,
            2,
            win_rnd as i128,
        );
        set_u15_limbs(&mut buf, AdvRegion::Sub1, cur, s1::GAP_0, 3, gap as u128);

        set_bits_u128(
            &mut buf,
            AdvRegion::Sub1,
            cur,
            s1::B_CAND_REM,
            22,
            cand_rem as u128,
        );
        set_bits_u128(&mut buf, AdvRegion::Sub1, cur, s1::B_GAP, 40, gap as u128);
        if cur + 1 < sl_flat.len() {
            let (nt, nid, _) = sl_flat[cur + 1];
            if nt == t {
                set_cell(&mut buf, AdvRegion::Sub1, cur, s1::SAME_T_NEXT, 1);
                if nid <= id {
                    return Err(ZkError::InvalidRelation {
                        reason: "shortlist ids not strictly increasing",
                    });
                }
                set_bits_u128(
                    &mut buf,
                    AdvRegion::Sub1,
                    cur,
                    s1::B_ORDER_DIFF,
                    18,
                    (nid - id - 1) as u128,
                );
            } else {
                if nt <= t {
                    return Err(ZkError::InvalidRelation {
                        reason: "shortlist positions not non-decreasing",
                    });
                }
                set_bits_u128(
                    &mut buf,
                    AdvRegion::Sub1,
                    cur,
                    s1::B_ORDER_DIFF,
                    18,
                    (nt - t - 1) as u128,
                );
            }
        }
    }

    // ------------------------------------------------------------------------
    // Sub-table 2 (`row in 0..E_CAP`): merged strictly-increasing `(u, j)` edits & jumps!
    // ------------------------------------------------------------------------
    #[derive(Clone, Copy, Default)]
    struct MergedRow {
        u: usize,
        j: usize,
        edit_sign: i8, // -1, 0, +1
        jump_v: i8,    // -2, -1, 0, +1, +2
        d_idx: usize,
        d_val: i64,
        a_val: i64,
    }
    let mut merged: std::collections::BTreeMap<(usize, usize), MergedRow> =
        std::collections::BTreeMap::new();
    for (s, list) in a.edits.iter().enumerate() {
        for &(t, j, delta) in list {
            let u = s * T + t;
            let entry = merged.entry((u, j)).or_insert(MergedRow {
                u,
                j,
                ..Default::default()
            });
            entry.edit_sign = if delta > 0 { 1 } else { -1 };
        }
    }
    for (d_idx, &(u, ref dir)) in a.dirs.iter().enumerate() {
        for &(j, v) in &dir.jumps {
            let entry = merged.entry((u, j)).or_insert(MergedRow {
                u,
                j,
                ..Default::default()
            });
            entry.jump_v = v as i8;
            entry.d_idx = d_idx;
            entry.d_val = dir.d;
            entry.a_val = dir.a;
        }
    }
    let merged_vec: Vec<MergedRow> = merged.into_values().collect();
    if merged_vec.len() > E_CAP {
        return Err(ZkError::InvalidRelation {
            reason: "merged edits+jumps exceed E_CAP = 4096",
        });
    }
    let mut prev_u_edit: Option<usize> = None;
    let mut edit_run = 0usize;
    for (idx, row) in merged_vec.iter().enumerate() {
        let s = row.u / T;
        let t = row.u % T;
        let j = row.j;
        set_cell(&mut buf, AdvRegion::Sub2, idx, s2::LIVE_ROW, 1);
        if row.edit_sign > 0 {
            set_cell(&mut buf, AdvRegion::Sub2, idx, s2::SIGN_POS, 1);
        } else if row.edit_sign < 0 {
            set_cell(&mut buf, AdvRegion::Sub2, idx, s2::SIGN_NEG, 1);
        }
        if row.jump_v != 0 {
            let v_slot = match row.jump_v {
                -2 => 0,
                -1 => 1,
                1 => 2,
                2 => 3,
                _ => {
                    return Err(ZkError::InvalidRelation {
                        reason: "invalid jump v",
                    })
                }
            };
            set_cell(&mut buf, AdvRegion::Sub2, idx, s2::JV_OH + v_slot, 1);
            set_cell(
                &mut buf,
                AdvRegion::Sub2,
                idx,
                s2::D_IDX_LO + (row.d_idx % 16),
                1,
            );
            set_cell(
                &mut buf,
                AdvRegion::Sub2,
                idx,
                s2::D_IDX_HI + (row.d_idx / 16),
                1,
            );
            set_u15_limbs(
                &mut buf,
                AdvRegion::Sub2,
                idx,
                s2::D_COPY_0,
                3,
                row.d_val as u128,
            );
            set_u15_limbs(
                &mut buf,
                AdvRegion::Sub2,
                idx,
                s2::A_COPY_0,
                3,
                row.a_val as u128,
            );
            set_signed_15_limbs(
                &mut buf,
                AdvRegion::Sub2,
                idx,
                s2::V_DA_0,
                3,
                (row.d_val - row.a_val) as i128 * i128::from(row.jump_v),
            );
        }
        set_cell(&mut buf, AdvRegion::Sub2, idx, s2::S_LO + (s % 9), 1);
        set_cell(&mut buf, AdvRegion::Sub2, idx, s2::S_HI + (s / 9), 1);
        set_cell(&mut buf, AdvRegion::Sub2, idx, s2::T_LO + (t % 32), 1);
        set_cell(&mut buf, AdvRegion::Sub2, idx, s2::T_HI + (t / 32), 1);
        set_cell(&mut buf, AdvRegion::Sub2, idx, s2::J_B + (j / K), 1);
        set_cell(&mut buf, AdvRegion::Sub2, idx, s2::J_V + (j % 16), 1);
        set_cell(&mut buf, AdvRegion::Sub2, idx, s2::J_U + ((j % K) / 16), 1);

        if row.edit_sign != 0 {
            if prev_u_edit == Some(row.u) {
                edit_run += 1;
            } else {
                prev_u_edit = Some(row.u);
                edit_run = 1;
            }
            if edit_run > 2 {
                return Err(ZkError::InvalidRelation {
                    reason: "more than 2 edits per row",
                });
            }
            if edit_run == 1 {
                set_cell(&mut buf, AdvRegion::Sub2, idx, s2::EDIT_RUN_1, 1);
            } else {
                set_cell(&mut buf, AdvRegion::Sub2, idx, s2::EDIT_RUN_2, 1);
            }
            if s == ST - 1 {
                if t >= first && t < end {
                    set_cell(&mut buf, AdvRegion::Sub2, idx, s2::EDIT_ACTIVE_T, 1);
                    set_bits_u128(
                        &mut buf,
                        AdvRegion::Sub2,
                        idx,
                        s2::B_ACT_LO,
                        10,
                        (t - first) as u128,
                    );
                    set_bits_u128(
                        &mut buf,
                        AdvRegion::Sub2,
                        idx,
                        s2::B_ACT_HI,
                        10,
                        (end - 1 - t) as u128,
                    );
                } else if t < first {
                    set_bits_u128(
                        &mut buf,
                        AdvRegion::Sub2,
                        idx,
                        s2::B_ACT_LO,
                        10,
                        (first - 1 - t) as u128,
                    );
                } else {
                    set_cell(&mut buf, AdvRegion::Sub2, idx, s2::EDIT_IS_AFTER, 1);
                    set_bits_u128(
                        &mut buf,
                        AdvRegion::Sub2,
                        idx,
                        s2::B_ACT_LO,
                        10,
                        (t - end) as u128,
                    );
                }
            }
        }
        if idx > 0 && merged_vec[idx - 1].u == row.u {
            set_cell(&mut buf, AdvRegion::Sub2, idx, s2::SAME_U_PREV, 1);
        }
        if idx + 1 < merged_vec.len() {
            let k0 = row.u * H + row.j;
            let k1 = merged_vec[idx + 1].u * H + merged_vec[idx + 1].j;
            debug_assert!(k1 > k0);
            set_bits_u128(
                &mut buf,
                AdvRegion::Sub2,
                idx,
                s2::B_KEY_DIFF,
                30,
                (k1 - k0 - 1) as u128,
            );
        }
    }

    // ------------------------------------------------------------------------
    // Sub-table 3a (`d_idx in 0..D_CAP`): padded irregular directions + 120-bit crossings!
    // ------------------------------------------------------------------------
    for (d_idx, &(u, ref dir)) in a.dirs.iter().enumerate() {
        let s = u / T;
        let t = u % T;
        let (k, c) = recover_dir_kc(dir);
        let first_c = dir_k_first(k);
        let large = (s & 1) == 0;
        let norm_cap = if large { 2686977279i64 } else { 168428799i64 };
        let target: i128 = (H as i128) * if large { 1024 * 1024 } else { 256 * 256 };
        let eps: i128 = ((H as i128) * 4295) << 48;

        set_cell(&mut buf, AdvRegion::Sub3a, d_idx, s3a::LIVE, 1);
        if k >= 1 && c == first_c {
            set_cell(&mut buf, AdvRegion::Sub3a, d_idx, s3a::C_IS_FIRST, 1);
        }
        if !dir.jumps.is_empty() {
            set_cell(&mut buf, AdvRegion::Sub3a, d_idx, s3a::HAS_JUMPS, 1);
        }
        if !large {
            set_cell(&mut buf, AdvRegion::Sub3a, d_idx, s3a::S_ODD, 1);
        }
        set_cell(&mut buf, AdvRegion::Sub3a, d_idx, s3a::K_OH + k, 1);
        set_cell(&mut buf, AdvRegion::Sub3a, d_idx, s3a::S_LO + (s % 9), 1);
        set_cell(&mut buf, AdvRegion::Sub3a, d_idx, s3a::S_HI + (s / 9), 1);
        set_cell(&mut buf, AdvRegion::Sub3a, d_idx, s3a::T_LO + (t % 32), 1);
        set_cell(&mut buf, AdvRegion::Sub3a, d_idx, s3a::T_HI + (t / 32), 1);
        if let Some(m_bank) = dir.bank {
            set_cell(
                &mut buf,
                AdvRegion::Sub3a,
                d_idx,
                s3a::BANK_HI + (m_bank / T),
                1,
            );
            set_cell(
                &mut buf,
                AdvRegion::Sub3a,
                d_idx,
                s3a::BANK_T_LO + ((m_bank % T) % 32),
                1,
            );
            set_cell(
                &mut buf,
                AdvRegion::Sub3a,
                d_idx,
                s3a::BANK_T_HI + ((m_bank % T) / 32),
                1,
            );
            set_cell(
                &mut buf,
                AdvRegion::Sub3a,
                d_idx,
                s3a::BANK_SLOT,
                m_bank as i16,
            );
        }

        set_u15_limbs(&mut buf, AdvRegion::Sub3a, d_idx, s3a::C_LO, 2, c as u128);
        set_u15_limbs(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::D_0,
            3,
            dir.d as u128,
        );
        set_u15_limbs(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::A_0,
            3,
            dir.a as u128,
        );
        set_u15_limbs(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::DHALF_0,
            3,
            (dir.d / 2) as u128,
        );
        set_cell(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::D_PARITY,
            (dir.d & 1) as i16,
        );
        set_u15_limbs(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::ALPHA_0,
            3,
            dir.alpha as u128,
        );
        set_u15_limbs(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::BETA_LO,
            2,
            dir.beta as u128,
        );
        set_u15_limbs(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::CAP_0,
            3,
            dir.cap as u128,
        );
        set_u15_limbs(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::NORM_0,
            3,
            dir.norm as u128,
        );
        set_signed_15_limbs(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::CROSS_0,
            5,
            dir.cross as i128,
        );
        set_signed_15_limbs(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::IMPROVE_0,
            4,
            dir.improve as i128,
        );
        set_cell(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::JUMP_COUNT,
            dir.jumps.len() as i16,
        );

        // Exact base-2^30 120-bit crossing decomposition
        let p = dir.d as i128;
        let h = dir.a as i128;
        let n = dir.norm as i128;
        let r = dir.cross as i128;
        let imp = dir.improve as i128;
        let b30 = BASE30 as i128;

        let dir_lhs = p * p * (n - target) + 2 * p * r + eps;
        if dir_lhs > 0 {
            return Err(ZkError::InvalidRelation {
                reason: "direction crossing violated",
            });
        }
        let dir_slack = (-dir_lhs) as u128;
        let pred_slack = if h == 0 {
            0u128
        } else {
            let pred_lhs = 2 * h * (p * n + r) - h * h * (n + target) + eps + h * imp;
            if pred_lhs <= 0 {
                return Err(ZkError::InvalidRelation {
                    reason: "predecessor crossing violated",
                });
            }
            (pred_lhs - 1) as u128
        };

        let (p0, p1) = (p % b30, p / b30);
        let p_sq = p * p;
        let (q0, q1, q2) = (p_sq % b30, (p_sq / b30) % b30, p_sq / (b30 * b30));
        let cp0 = (p0 * p0 - q0) / b30;
        let cp1 = (2 * p0 * p1 + cp0 - q1) / b30;
        debug_assert_eq!(p1 * p1 + cp1, q2);

        let (h0, h1) = (h % b30, h / b30);
        let h_sq = h * h;
        let (hq0, hq1, hq2) = (h_sq % b30, (h_sq / b30) % b30, h_sq / (b30 * b30));
        let ch0 = (h0 * h0 - hq0) / b30;
        let ch1 = (2 * h0 * h1 + ch0 - hq1) / b30;
        debug_assert_eq!(h1 * h1 + ch1, hq2);

        set_u15_limbs(&mut buf, AdvRegion::Sub3a, d_idx, s3a::P0_LO, 2, p0 as u128);
        set_cell(&mut buf, AdvRegion::Sub3a, d_idx, s3a::P1, p1 as i16);
        set_u15_limbs(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::Q_LIMBS,
            2,
            q0 as u128,
        );
        set_u15_limbs(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::Q_LIMBS + 2,
            2,
            q1 as u128,
        );
        set_u15_limbs(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::Q_LIMBS + 4,
            2,
            q2 as u128,
        );
        set_u15_limbs(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::CP_CARRY,
            2,
            cp0 as u128,
        );
        set_u15_limbs(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::CP_CARRY + 2,
            2,
            cp1 as u128,
        );

        set_u15_limbs(&mut buf, AdvRegion::Sub3a, d_idx, s3a::H0_LO, 2, h0 as u128);
        set_cell(&mut buf, AdvRegion::Sub3a, d_idx, s3a::H1, h1 as i16);
        set_u15_limbs(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::HQ_LIMBS,
            2,
            hq0 as u128,
        );
        set_u15_limbs(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::HQ_LIMBS + 2,
            2,
            hq1 as u128,
        );
        set_u15_limbs(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::HQ_LIMBS + 4,
            2,
            hq2 as u128,
        );
        set_u15_limbs(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::CH_CARRY,
            2,
            ch0 as u128,
        );
        set_u15_limbs(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::CH_CARRY + 2,
            2,
            ch1 as u128,
        );

        for limb in 0..4 {
            let ds_l = (dir_slack >> (30 * limb)) & ((1 << 30) - 1);
            let ps_l = (pred_slack >> (30 * limb)) & ((1 << 30) - 1);
            set_u15_limbs(
                &mut buf,
                AdvRegion::Sub3a,
                d_idx,
                s3a::DS_LIMBS + 2 * limb,
                2,
                ds_l,
            );
            set_u15_limbs(
                &mut buf,
                AdvRegion::Sub3a,
                d_idx,
                s3a::PS_LIMBS + 2 * limb,
                2,
                ps_l,
            );
        }

        // Exact base-2^30 carries for `dir_crossing` and `pred_crossing`
        // Use the exact unnormalized `(n0 - tg0, n1 - tg1)` and `(n0 + tg0, n1 + tg1)`
        // matching `adv_checks.rs` identically over Z!
        let (n0, n1) = (n % b30, n / b30);
        let (tg0, tg1) = (target % b30, target / b30);
        let (nt0, nt1) = (n0 - tg0, n1 - tg1);
        let (r0, r1, r2) = (
            r.rem_euclid(b30),
            r.div_euclid(b30).rem_euclid(b30),
            r.div_euclid(b30 * b30),
        );
        let (e0, e1, e2) = (eps % b30, (eps / b30) % b30, eps / (b30 * b30));
        let ds_i = [
            (dir_slack & ((1 << 30) - 1)) as i128,
            ((dir_slack >> 30) & ((1 << 30) - 1)) as i128,
            ((dir_slack >> 60) & ((1 << 30) - 1)) as i128,
            ((dir_slack >> 90) & ((1 << 30) - 1)) as i128,
        ];
        let sum_d0 = q0 * nt0 + 2 * p0 * r0 + e0 + ds_i[0];
        let dc0 = sum_d0.div_euclid(b30);
        debug_assert_eq!(sum_d0, dc0 * b30);
        let sum_d1 = q0 * nt1 + q1 * nt0 + 2 * (p0 * r1 + p1 * r0) + e1 + ds_i[1] + dc0;
        let dc1 = sum_d1.div_euclid(b30);
        debug_assert_eq!(sum_d1, dc1 * b30);
        let sum_d2 = q1 * nt1 + q2 * nt0 + 2 * (p0 * r2 + p1 * r1) + e2 + ds_i[2] + dc1;
        let dc2 = sum_d2.div_euclid(b30);
        debug_assert_eq!(sum_d2, dc2 * b30);
        debug_assert_eq!(q2 * nt1 + 2 * p1 * r2 + ds_i[3] + dc2, 0);

        set_signed_15_limbs(&mut buf, AdvRegion::Sub3a, d_idx, s3a::DC_CARRY, 3, dc0);
        set_signed_15_limbs(&mut buf, AdvRegion::Sub3a, d_idx, s3a::DC_CARRY + 3, 3, dc1);
        set_signed_15_limbs(&mut buf, AdvRegion::Sub3a, d_idx, s3a::DC_CARRY + 6, 3, dc2);

        // `pn_r = p * n + r` in base 2^30
        let pn_r = p * n + r;
        let pr0 = pn_r.rem_euclid(b30);
        let pr1 = pn_r.div_euclid(b30).rem_euclid(b30);
        let pr2 = pn_r.div_euclid(b30 * b30).rem_euclid(b30);
        let pr3 = pn_r.div_euclid(b30 * b30 * b30);
        let prc0 = (p0 * n0 + r0 - pr0) / b30;
        let prc1 = (p0 * n1 + p1 * n0 + r1 + prc0 - pr1) / b30;
        debug_assert_eq!(p1 * n1 + r2 + prc1, pr2 + b30 * pr3);
        set_u15_limbs(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::PR_LIMBS,
            2,
            pr0 as u128,
        );
        set_u15_limbs(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::PR_LIMBS + 2,
            2,
            pr1 as u128,
        );
        set_u15_limbs(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::PR_LIMBS + 4,
            2,
            pr2 as u128,
        );
        set_signed_15_limbs(&mut buf, AdvRegion::Sub3a, d_idx, s3a::PR_LIMBS + 6, 3, pr3);
        set_signed_15_limbs(&mut buf, AdvRegion::Sub3a, d_idx, s3a::PRC_CARRY, 3, prc0);
        set_signed_15_limbs(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::PRC_CARRY + 3,
            3,
            prc1,
        );

        let (mut pc0_v, mut pc1_v, mut pc2_v) = (0i128, 0i128, 0i128);
        if h != 0 {
            let (np0, np1) = (n0 + tg0, n1 + tg1);
            let (im0, im1) = (imp.rem_euclid(b30), imp.div_euclid(b30));
            let ps_i = [
                (pred_slack & ((1 << 30) - 1)) as i128,
                ((pred_slack >> 30) & ((1 << 30) - 1)) as i128,
                ((pred_slack >> 60) & ((1 << 30) - 1)) as i128,
                ((pred_slack >> 90) & ((1 << 30) - 1)) as i128,
            ];
            let sum_p0 = 2 * h0 * pr0 - hq0 * np0 + e0 + h0 * im0 - 1 - ps_i[0];
            let pc0 = sum_p0.div_euclid(b30);
            debug_assert_eq!(sum_p0, pc0 * b30);
            let sum_p1 =
                2 * (h0 * pr1 + h1 * pr0) - (hq0 * np1 + hq1 * np0) + e1 + (h0 * im1 + h1 * im0)
                    - ps_i[1]
                    + pc0;
            let pc1 = sum_p1.div_euclid(b30);
            debug_assert_eq!(sum_p1, pc1 * b30);
            let sum_p2 =
                2 * (h0 * pr2 + h1 * pr1) - (hq1 * np1 + hq2 * np0) + e2 + h1 * im1 - ps_i[2] + pc1;
            let pc2 = sum_p2.div_euclid(b30);
            debug_assert_eq!(sum_p2, pc2 * b30);
            debug_assert_eq!(2 * (h0 * pr3 + h1 * pr2) - hq2 * np1 - ps_i[3] + pc2, 0);
            set_signed_15_limbs(&mut buf, AdvRegion::Sub3a, d_idx, s3a::PC_CARRY, 3, pc0);
            set_signed_15_limbs(&mut buf, AdvRegion::Sub3a, d_idx, s3a::PC_CARRY + 3, 3, pc1);
            set_signed_15_limbs(&mut buf, AdvRegion::Sub3a, d_idx, s3a::PC_CARRY + 6, 3, pc2);
            pc0_v = pc0;
            pc1_v = pc1;
            pc2_v = pc2;
        }

        // Bit-planes for all 13 base-2^30 carries + pr3 (shifted by +2^32 into [0, 2^33))
        let carry_bias = 1i128 << 32;
        let carries_13 = [
            cp0, cp1, ch0, ch1, dc0, dc1, dc2, pc0_v, pc1_v, pc2_v, prc0, prc1, pr3,
        ];
        for (ci, &cv) in carries_13.iter().enumerate() {
            let shifted = cv + carry_bias;
            if !(0..(1i128 << s3a::CARRY_BITS)).contains(&shifted) {
                return Err(ZkError::InvalidRelation {
                    reason: "Sub3a carry outside [-2^32, 2^32)",
                });
            }
            set_bits_u128(
                &mut buf,
                AdvRegion::Sub3a,
                d_idx,
                s3a::B_CARRIES + ci * s3a::CARRY_BITS,
                s3a::CARRY_BITS,
                shifted as u128,
            );
        }

        // Bit-planes for Sub3a range checks
        set_bits_u128(&mut buf, AdvRegion::Sub3a, d_idx, s3a::B_C, 17, c as u128);
        set_bits_u128(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::B_C_SLACK,
            17,
            (BASE - c) as u128,
        );
        set_bits_u128(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::B_C_FIRST_SLACK,
            17,
            if k >= 1 { (c - first_c) as u128 } else { 0 },
        );
        set_bits_u128(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::B_D,
            40,
            dir.d as u128,
        );
        set_bits_u128(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::B_NORM,
            32,
            dir.norm as u128,
        );
        set_bits_u128(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::B_NORM_SLACK,
            32,
            (norm_cap - dir.norm) as u128,
        );
        set_bits_u128(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::B_CROSS_ABS,
            61,
            dir.cross.unsigned_abs() as u128,
        );
        set_cell(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::B_CROSS_SIGN,
            if dir.cross < 0 { 1 } else { 0 },
        );
        set_bits_u128(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::B_IMP_ABS,
            54,
            dir.improve.unsigned_abs() as u128,
        );
        set_cell(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::B_IMP_SIGN,
            if dir.improve < 0 { 1 } else { 0 },
        );
        set_bits_u128(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::B_JUMP_CNT,
            7,
            (64 - dir.jumps.len()) as u128,
        );
        if d_idx + 1 < a.dirs.len() {
            let next_u = a.dirs[d_idx + 1].0;
            debug_assert!(next_u > u);
            set_bits_u128(
                &mut buf,
                AdvRegion::Sub3a,
                d_idx,
                s3a::B_U_DIFF,
                17,
                (next_u - u - 1) as u128,
            );
        }
        set_bits_u128(&mut buf, AdvRegion::Sub3a, d_idx, s3a::B_P0, 30, p0 as u128);
        set_bits_u128(&mut buf, AdvRegion::Sub3a, d_idx, s3a::B_P1, 10, p1 as u128);
        set_bits_u128(&mut buf, AdvRegion::Sub3a, d_idx, s3a::B_Q, 30, q0 as u128);
        set_bits_u128(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::B_Q + 30,
            30,
            q1 as u128,
        );
        set_bits_u128(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::B_Q + 60,
            30,
            q2 as u128,
        );
        set_bits_u128(&mut buf, AdvRegion::Sub3a, d_idx, s3a::B_H0, 30, h0 as u128);
        set_bits_u128(&mut buf, AdvRegion::Sub3a, d_idx, s3a::B_H1, 10, h1 as u128);
        set_bits_u128(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::B_HQ,
            30,
            hq0 as u128,
        );
        set_bits_u128(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::B_HQ + 30,
            30,
            hq1 as u128,
        );
        set_bits_u128(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::B_HQ + 60,
            30,
            hq2 as u128,
        );
        set_bits_u128(&mut buf, AdvRegion::Sub3a, d_idx, s3a::B_DS, 120, dir_slack);
        set_bits_u128(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::B_PS,
            120,
            pred_slack,
        );
        set_bits_u128(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::B_PR_LO,
            30,
            pr0 as u128,
        );
        set_bits_u128(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::B_PR_LO + 30,
            30,
            pr1 as u128,
        );
        set_bits_u128(
            &mut buf,
            AdvRegion::Sub3a,
            d_idx,
            s3a::B_PR_LO + 60,
            30,
            pr2 as u128,
        );
    }

    // ------------------------------------------------------------------------
    // Sub-table 3b (`j in 0..32`): `ones[32]` 21-bit binary decomposition
    // (`N = BASE + RAD = 65,536 + 1,048,576 = 1,114,112 < 2^21`)
    // ------------------------------------------------------------------------
    let n_cnt = (BASE + RAD) as u64;
    for (j, &k_u32) in a.ones.iter().enumerate() {
        let k = u64::from(k_u32);
        if k > n_cnt {
            return Err(ZkError::InvalidRelation {
                reason: "ones[j] exceeds BASE + RAD",
            });
        }
        let s = n_cnt - k;
        set_bits_u128(
            &mut buf,
            AdvRegion::Sub3b,
            j,
            s3b::KAPPA,
            s3b::ONES_BITS,
            k as u128,
        );
        set_bits_u128(
            &mut buf,
            AdvRegion::Sub3b,
            j,
            s3b::SIGMA,
            s3b::ONES_BITS,
            s as u128,
        );
    }

    Ok(buf)
}

// ============================================================================
// Public Weight Helpers (computed purely from Stream 1 public verifier coins!)
// ============================================================================

/// Exact public embedding table `H_emb[0..297]` for `matrix.rs` (`o.input` or `e.beta`):
/// `H[b] = sum_{k=0..4} high[5*b + k] * known_vec[k]`.
pub fn compute_emb_hi_table(high: &[E], known_vec: &[E]) -> [E; 304] {
    assert_eq!(known_vec.len(), 5);
    let mut out = [E::zero(); 304]; // 19 * 16 = 304 (>= EMB = 297)
    for b in 0..EMB {
        let mut s = E::zero();
        for (k, &kv) in known_vec.iter().enumerate() {
            s += high[5 * b + k] * kv;
        }
        out[b] = s;
    }
    out
}

/// Public context passed from Stream 1 (`ShakeMaskedIo` 36-layer replay) into Stream 2
/// (`adv_table` zero-leak sumchecks). Every single field here is 100% PUBLIC (derived solely
/// from `Registration` and verifier coins drawn in Stream 1).
#[derive(Clone)]
pub struct Stream1PublicCtx {
    pub z_ranges: [E; 2],
    pub w_plane: Vec<E>,
    pub w_time1: Vec<E>,
    pub w_lane1: Vec<E>,
    pub w_end1_col_pt: Vec<E>, // 9 coords of `end1.x[..9]` (so `w_lane1 = eq(w_end1_col_pt)`)
    pub p_z: E,
    pub p_b: E,
    pub p_g: E,
    pub p_rho: E,
    pub p_axis: Vec<E>,
    pub p_stage: Vec<E>,
    pub p_time: Vec<E>,
    pub p_level: Vec<E>,
    pub p_channel: Vec<E>,
    pub p_suffix0: E,
    pub sc_v: Vec<E>,   // 512 + T coins for `tag(cur)`
    pub sc_row: Vec<E>, // T coins
    pub sc_u: E,
    pub sc_z: E,
    pub sc_rho: [E; 2],
    pub sc_weights: Vec<E>, // T entries: eq(&sc_point[12..])
    pub sc_col: Vec<E>,     // H entries
    pub sc_mass: E,
    pub sc_cost: E,
    pub o_eta: E,
    pub mat_row_pt: Vec<E>, // 9 coords (`ar = eq(&mat_row_pt)`)
    pub mat_last: E,
    pub mat_gamma: E,
    pub mat_high: Vec<E>,   // 4096 entries
    pub mat_lane: Vec<E>,   // K entries
    pub mat_prefix: Vec<E>, // 5 entries
    pub mat_exact: Vec<E>,  // 5 entries
    /// Per-(stage `s in 0..72`, seg `0..4`, is_dlog `0..2`, bank `0..5`) edit weights from `matrix.rs`:
    /// `mat_edit_time[s]` (length T) + `mat_edit_w[basis_idx][s][bank]`!
    pub mat_edit_rem_time: Vec<E>,
    pub mat_edit_gate_time: [Vec<E>; 2],
    pub mat_edit_up_time: [Vec<E>; 2],
    /// `[seg in 0..4][l in 0..36][bank in 0..5]`
    pub mat_edit_rem_w: Vec<[[E; 5]; L]>,
    /// `[seg in 0..4][slab_part: l in 0..36, slab in 0..2][bank in 0..5]`
    pub mat_edit_gate_w: Vec<[[[E; 5]; 2]; L]>,
    pub mat_edit_up_w: Vec<[[[E; 5]; 2]; L]>,
    pub rows_time: Vec<E>,  // T entries
    pub rows_stage: Vec<E>, // 128 entries
    pub rows_tags29: E,
    pub rows_tags30: E,
    pub lin_col: Vec<E>,    // K entries: eq(&lin_pt[..9])
    pub lin_time: Vec<E>,   // T entries: eq(&lin_pt[9..19])
    pub lin_plane: Vec<E>,  // 2048 entries: eq(&lin_pt[19..])
    pub reg_gain: Vec<i64>, // H entries
}

impl Stream1PublicCtx {
    #[inline]
    pub fn sc_tag(&self, cur: usize) -> E {
        self.sc_v[cur / T] * self.sc_v[512 + cur % T]
    }
}

/// Complete clear values of all Stream 2 cross-channel outputs computed directly from `Advice`
/// (used by the prover and by unit tests asserting 100% bit-exact parity with clear `lane(...)`).
#[derive(Clone, Debug)]
pub struct ClearAdviceTerms {
    pub v_in: E,
    pub s_score: E,
    pub s_err: E,
    pub s_screen_goal: E,
    pub s_listed: E,
    pub v_exact: E,
    pub dot_gain: E,
    pub dot_query: E,
    pub dot_etime: E,
    pub edits_screen_goal: E,
    pub edits_rows_goal: E,
    pub edits_mat_log: [E; 4],
    pub edits_mat_dlog: [E; 4],
    pub dirs_x: [E; 7], // delta to x[32], x[33], x[34], x[35], x[36], x[44], x[45]
    pub dirs_goal: E,
    pub bank_dots: [E; 10],     // dot(bank[j], lin_time) for j in 0..10
    pub bank_bias_sum: [E; 10], // sum_t bank[j][t] (for f.word bias -scale(sum(t)*sum(k), BASE/2)!)
    pub jumps_goal: E,
    pub jumps_weight: E,
}

/// Reference clear computation of every single Advice-dependent term across the ENTIRE
/// 36-layer Qwen3-4B verifier (`screen.rs`, `lookup.rs`, `matrix.rs`, `rows.rs`, `linear.rs`).
pub fn compute_clear_advice_terms(ctx: &Stream1PublicCtx, a: &Advice) -> ClearAdviceTerms {
    let ar = eq(&ctx.mat_row_pt);
    let h_in = compute_emb_hi_table(&ctx.mat_high, &ctx.mat_prefix);
    let h_ex = compute_emb_hi_table(&ctx.mat_high, &ctx.mat_exact);

    // 1. V_in (Leak 3 -> matrix.rs)
    let mut v_in = E::zero();
    for (t, &id) in a.ids.iter().enumerate() {
        let wt = scale(-ctx.o_eta * ctx.p_suffix0 * ctx.p_time[t], 1 << 28);
        v_in += wt * ar[id % K] * h_in[id / K];
    }

    // 2. Screen terms (Leak 4 -> screen.rs + matrix.rs + linear.rs)
    let mut s_score = E::zero();
    let mut s_err = E::zero();
    let mut s_screen_goal = E::zero();
    let mut s_listed = E::zero();
    let mut v_exact = E::zero();
    let mut dot_gain = E::zero();
    let mut dot_query = E::zero();
    let mut dot_etime = E::zero();
    let mut cur = 0usize;
    for t in a.first..a.end {
        let s = &a.screens[t];
        let b_sc = ctx.sc_z + num(s.step);
        s_err += ctx.sc_row[t] * ctx.sc_u * (num(s.error) - scale(b_sc * b_sc, s.norm));

        let b_lin = ctx.sc_u * ctx.sc_row[t] * ctx.sc_rho[1];
        let g_t = ctx.sc_weights[t] * (ctx.sc_rho[0] + b_lin);
        let q_t =
            ctx.sc_weights[t] * (ctx.sc_rho[0] * ctx.sc_z - b_lin * (ctx.sc_z + num(2 * s.step)));
        let tm_t = -ctx.w_time1[t];
        dot_gain += g_t * ctx.lin_time[t];
        dot_query += q_t * ctx.lin_time[t];
        dot_etime += tm_t * ctx.lin_time[t];
        s_screen_goal +=
            tm_t * (scale(ctx.sc_mass, s.cut.div_euclid(s.step)) - scale(ctx.sc_cost, s.e));

        for &(j, score) in &s.entries {
            let tg = ctx.sc_tag(cur);
            s_score += scale(tg, score);
            let coarse_j = ctx.w_plane[OUT + j / K] * ctx.w_lane1[j % K];
            s_listed += scale(tm_t * coarse_j, RAD);
            let beta_w = ctx.sc_weights[t] * tg * ctx.sc_rho[1];
            v_exact += beta_w * ar[j % K] * h_ex[j / K];
            cur += 1;
        }
    }

    // 3. Edits terms (Leak 2 -> screen.rs + matrix.rs + rows.rs)
    let mut edits_screen_goal = E::zero();
    let mut edits_rows_goal = E::zero();
    let mut edits_mat_log = [E::zero(); 4];
    let mut edits_mat_dlog = [E::zero(); 4];
    let gained: Vec<E> = ctx
        .sc_col
        .iter()
        .zip(&ctx.reg_gain)
        .map(|(&c, &g)| scale(c, g))
        .collect();
    let scale_plane = |i: usize| ctx.w_plane[WIDE + i] + ctx.w_plane[WIDE + 365 + i];

    for (s, list) in a.edits.iter().enumerate() {
        for &(t, j, delta) in list {
            // rows.rs channel edits
            let rw = ctx.rows_tags29 * ctx.p_channel[j]
                + ctx.rows_tags30 * scale_plane(5 * s + j / K) * ctx.w_lane1[j % K];
            edits_rows_goal -= scale(rw * ctx.rows_stage[s] * ctx.rows_time[t], delta);

            if s == ST - 1 {
                if t >= a.first && t < a.end {
                    let b_lin = ctx.sc_u * ctx.sc_row[t] * ctx.sc_rho[1];
                    let g_t = ctx.sc_weights[t] * (ctx.sc_rho[0] + b_lin);
                    edits_screen_goal -= scale(g_t * gained[j], delta);
                }
            } else {
                let l = s / 2;
                let bank = j / K;
                let col_w = ctx.mat_lane[j % K];
                if s % 2 == 0 {
                    for seg in 0..4 {
                        let w = ctx.mat_edit_rem_w[seg][l][bank] * ctx.mat_edit_rem_time[t] * col_w;
                        edits_mat_log[seg] -= scale(w, delta);
                    }
                } else {
                    for seg in 0..4 {
                        for slab in 0..2 {
                            let wg = ctx.mat_edit_gate_w[seg][l][slab][bank]
                                * ctx.mat_edit_gate_time[slab][t]
                                * col_w;
                            let wu = ctx.mat_edit_up_w[seg][l][slab][bank]
                                * ctx.mat_edit_up_time[slab][t]
                                * col_w;
                            edits_mat_log[seg] -= scale(wg, delta);
                            edits_mat_dlog[seg] -= scale(wu, delta);
                        }
                    }
                }
            }
        }
    }

    // 4. Dirs + Bank + Jumps terms (Leak 2 -> rows.rs + linear.rs)
    let mut dirs_x = [E::zero(); 7];
    let mut dirs_goal = E::zero();
    let mut bank_dots = [E::zero(); 10];
    let mut bank_bias_sum = [E::zero(); 10];
    let mut jumps_goal = E::zero();
    let mut jumps_weight = E::zero();
    let energy = |s: usize| {
        if s & 1 == 0 {
            ((H as i64) << 20, 2686977279i64)
        } else {
            ((H as i64) << 16, 168428799i64)
        }
    };
    for &(u, ref d) in &a.dirs {
        let (s, t) = (u / T, u % T);
        let mask = ctx.rows_stage[s] * ctx.rows_time[t];
        let (target, cap) = energy(s);
        dirs_x[0] -= mask;
        dirs_x[1] += scale(mask, d.beta);
        dirs_x[2] += scale(mask, d.d);
        dirs_x[3] += scale(mask, d.d / 2);
        dirs_x[4] += scale(mask * ctx.w_time1[t], d.alpha - 1);
        dirs_x[5] -= scale(mask, target);
        dirs_x[6] -= scale(mask, cap);

        let w = ctx.p_level[s] * ctx.p_time[t];
        let row = ctx.p_axis[t] * ctx.p_stage[s];
        let g = ctx.p_g * row;
        dirs_goal += ctx.p_b * row * (num(d.cross) + scale(ctx.p_z, d.norm)) + scale(g, d.improve);
        let below = (0..5).fold(E::zero(), |acc, k| {
            acc + ctx.w_plane[WIDE + 365 + 5 * s + k]
        });
        dirs_goal += scale(ctx.w_time1[t] * below, d.cap);

        if let Some(m_bank) = d.bank {
            // Recall: whenever d.bank.is_some(), k > 20 so d.beta == 1!
            debug_assert_eq!(d.beta, 1);
            let high = scale(-ctx.w_time1[t], d.alpha);
            for k in 0..5 {
                let bj = (m_bank / T) * 5 + k;
                let bt = m_bank % T;
                let tag = ctx.w_plane[RBANK + bj] * ctx.w_time1[bt];
                dirs_goal -= scale(tag, BASE - 16);
                let val = tag + scale(high * scale_plane(5 * s + k), BASE);
                bank_dots[bj] += val * ctx.lin_time[bt];
                bank_bias_sum[bj] += val;
            }
        }
        for &(j, v) in &d.jumps {
            let h = scale(g, 2 * v);
            jumps_goal += scale(g, d.a * v * v) - ctx.p_rho * w * ctx.p_channel[j] * h;
            let weight = h * (num(d.d - d.a) - ctx.p_z);
            jumps_weight +=
                ctx.lin_plane[5 * s + j / K] * ctx.lin_time[t] * ctx.lin_col[j % K] * weight;
            for &(tt, kk, delta) in &a.edits[s] {
                if tt == t && kk == j {
                    jumps_goal -= scale(weight, delta);
                }
            }
        }
    }

    ClearAdviceTerms {
        v_in,
        s_score,
        s_err,
        s_screen_goal,
        s_listed,
        v_exact,
        dot_gain,
        dot_query,
        dot_etime,
        edits_screen_goal,
        edits_rows_goal,
        edits_mat_log,
        edits_mat_dlog,
        dirs_x,
        dirs_goal,
        bank_dots,
        bank_bias_sum,
        jumps_goal,
        jumps_weight,
    }
}

// ============================================================================
// Gadget 1: Exact Leak 1 (`ones[32]` binary-power check, ZERO leaked popcounts!)
// ============================================================================

/// Prover: emit `1,088` Boolean bits (`kappa[32][17]`, `sigma[32][17]`) and `512`
/// binary-power intermediates (`p[32][1..17]`) for `ones[32]` (`N = BASE + RAD = 66,560`).
pub fn prove_ones_zk(ones: &[u32; 32], z1: E, emit: &mut Vec<E>) {
    const N_CNT: u64 = (BASE + RAD) as u64;
    let mut kappa_bits = Vec::with_capacity(32 * 17);
    let mut sigma_bits = Vec::with_capacity(32 * 17);
    for &k_u32 in ones {
        let k = u64::from(k_u32);
        let s = N_CNT - k;
        for b in 0..17 {
            kappa_bits.push(if ((k >> b) & 1) != 0 {
                E::one()
            } else {
                E::zero()
            });
        }
        for b in 0..17 {
            sigma_bits.push(if ((s >> b) & 1) != 0 {
                E::one()
            } else {
                E::zero()
            });
        }
    }
    emit.extend_from_slice(&kappa_bits);
    emit.extend_from_slice(&sigma_bits);
    let r = (z1 - E::one()) * z1.inverse().expect("z1 nonzero");
    for &k_u32 in ones {
        let (mids, _) = prove_binary_pow(r, u64::from(k_u32), 17);
        emit.extend_from_slice(&mids);
    }
}

/// Symbolic verifier: enforce ALL 3 clear `ranges.rs` + `lead.rs` checks on hidden `ones[32]`:
/// 1. Booleanity of all `1,088` bits (`kappa`, `sigma`) in ONE `ProductRow` (0 aux slots).
/// 2. Capacity `0 <= k_j <= 66560` via `sum 2^b (kappa_{j,b} + sigma_{j,b}) == 66560` (32 affine rows).
/// 3. Mass `sum_{j=0}^{31} 2^j k_j == 2^31` (1 affine row).
/// 4. Exact count-tree product `v[32+j] * w[32+j] == z_1^{66560} * r^{k_j}` (0 aux slots!).
pub fn replay_ones_zk<Io: ZkMaskedIo>(
    io: &mut Io,
    checks: &mut AppCheckCollector,
    z1: E,
    v_hi: &[Sym],
    w_hi: &[Sym],
) -> Result<(), ZkError> {
    assert_eq!(v_hi.len(), 32);
    assert_eq!(w_hi.len(), 32);
    const N_CNT: u64 = (BASE + RAD) as u64;
    let mut kappa = Vec::with_capacity(32 * 17);
    for _ in 0..(32 * 17) {
        kappa.push(io.next_masked()?);
    }
    let mut sigma = Vec::with_capacity(32 * 17);
    for _ in 0..(32 * 17) {
        sigma.push(io.next_masked()?);
    }
    // 1. Batched Booleanity AFTER all 1,088 bits are absorbed!
    let mut all_bits = Vec::with_capacity(1088);
    all_bits.extend_from_slice(&kappa);
    all_bits.extend_from_slice(&sigma);
    sym_assert_bits_boolean(io, checks, &all_bits);

    // 2. Capacity `k_j + s_j == 66560` & 3. Mass `sum 2^j k_j == 2^31`
    let mut total_mass = Sym::zero();
    for j in 0..32 {
        let mut kj = Sym::zero();
        let mut sj = Sym::zero();
        for b in 0..17 {
            let pw = num(1i64 << b);
            kj.add_scaled_assign(&kappa[j * 17 + b], pw);
            sj.add_scaled_assign(&sigma[j * 17 + b], pw);
        }
        checks.assert_eq(&(&kj + &sj), &Sym::num(N_CNT as i64));
        total_mass.add_scaled_assign(&kj, num(1i64 << j));
    }
    checks.assert_eq(&total_mass, &Sym::num(1i64 << 31));

    // 4. Binary-power `v[32+j] * w[32+j] == z1^N_CNT * ((z1 - 1) / z1)^{k_j}`
    let z1_inv = z1.inverse().ok_or(ZkError::InvalidRelation {
        reason: "z1 vanished in ones_zk",
    })?;
    let r = (z1 - E::one()) * z1_inv;
    let z1_pow_n = crate::gkr::pow(z1, N_CNT);
    for j in 0..32 {
        let r_pow_k = sym_binary_pow(io, checks, r, &kappa[j * 17..(j + 1) * 17])?;
        checks.assert_mul(v_hi[j].clone(), w_hi[j].clone(), r_pow_k.mul_pub(z1_pow_n));
    }
    Ok(())
}

// ============================================================================
// Gadget 2: Global 22-var Booleanity over ALL binary columns of `C_adv`
// ============================================================================

/// Prover: prove `sum_x w_bool(x) * C_adv(x) * (C_adv(x) - 1) == 0` (22 rounds, deg 3).
pub fn prove_adv_booleanity<FDraw>(c_adv: &[i16], tau: &[E], mut draw_round: FDraw) -> (Vec<E>, E)
where
    FDraw: FnMut(&[E]) -> E,
{
    let w_bool = build_w_bool_table(tau);
    let a_e: Vec<E> = c_adv
        .par_iter()
        .map(|&v| if v == 0 { E::zero() } else { num(i64::from(v)) })
        .collect();
    let mut polys = [w_bool, a_e];
    let (pt, finals) = prove_generic_sumcheck(
        22,
        3,
        &mut polys,
        |v| v[0] * v[1] * (v[1] - E::one()),
        &mut draw_round,
    );
    (pt, finals[1])
}

/// Symbolic verifier: replay the 22-round global Booleanity sumcheck and push `(pt, a_eval)`
/// onto `opener` (bound directly to `C_adv`, 0 aux slots!).
pub fn replay_adv_booleanity<Io: ZkMaskedIo>(
    io: &mut Io,
    checks: &mut AppCheckCollector,
    opener: &mut AdvBatchOpener,
) -> Result<(), ZkError> {
    let tau: Vec<E> = (0..22).map(|_| io.draw_coin()).collect();
    let (pt, final_claim) = sym_reduce_deg(io, Sym::zero(), 22, 3)?;
    let a_eval = io.next_masked()?;
    let w_val = eval_w_bool_at(&tau, &pt);
    checks.assert_mul(
        a_eval.clone(),
        (&a_eval - &Sym::one()).mul_pub(w_val),
        final_claim,
    );
    opener.push_full(pt, a_eval);
    Ok(())
}

// ============================================================================
// Gadget 3: `C_in` / `C_out` / Continuity + Exact `V_in` Embedding Binding (Leak 3 + 4b)
// ============================================================================

/// Helper: build the public 10-var tensor point `u_X[b] = X^{2^b} / (1 + X^{2^b})` and
/// scale `scale_X = prod_{b=0..9} (1 + X^{2^b})` so `sum_{t=0}^{1023} f[t] * X^t == scale_X * f(u_X)`.
pub fn poly_eval_point(x: E) -> Result<(Vec<E>, E), ZkError> {
    let mut u = Vec::with_capacity(10);
    let mut scale_x = E::one();
    let mut xp = x;
    for _ in 0..10 {
        let denom = E::one() + xp;
        let inv = denom.inverse().ok_or(ZkError::InvalidRelation {
            reason: "degenerate X polynomial point",
        })?;
        u.push(xp * inv);
        scale_x *= denom;
        xp = xp * xp;
    }
    Ok((u, scale_x))
}

/// Output of Leak 3 + `C_in`/`C_out`/Continuity replay: exact Group 0 (`C_in`) and Group 1
/// (`C_out`) Akita opening claims + bound `V_in` for `matrix.rs` + secret `(first, end_m1)`.
pub struct ReplayIoEmbOut {
    pub c_in_point: Vec<E>,
    pub c_in_claim: Sym,
    pub c_out_point: Vec<E>,
    pub c_out_claim: Sym,
    pub v_in: Sym,
    pub first_sym: Sym,
    pub end_m1_sym: Sym,
}

/// Stream 2 prover helper for `prove_io_and_emb_zk` + `replay_io_and_emb_zk` using a unified
/// `Stream2Driver` pattern: both prover and verifier execute the EXACT same coin schedule!
///
/// To guarantee 100.0% prover/verifier lockstep with ZERO risk of desynchronized coin order,
/// we implement the complete Stream 2 prover via a live `ProverStream2Io` closure that
/// computes each clear message right when needed, masks it with `pads`, absorbs it into
/// Spongefish, and draws the exact verifier coins!
pub struct Stream2Witness<'a> {
    pub req: &'a Request,
    pub advice: &'a Advice,
    pub c_adv: &'a [i16],
    pub c_in_i16: &'a [i16],
    pub c_out_i16: &'a [i16],
    pub clear_terms: &'a ClearAdviceTerms,
    pub gpu: Option<&'a std::sync::Arc<crate::zk::gpu_source::GpuZkRuntime>>,
}

/// Unified prover/verifier abstraction for Stream 2:
/// - In **Prover** mode: `emit_or_read(|| clear_val)` computes `clear_val`, masks it with the next
///   pad, absorbs `m_hat` into Spongefish, records `m_hat`, and returns `Sym::masked(m_hat, pad)`.
/// - In **Verifier** / **Counter** mode: ignores the closure and reads the next `Sym` from `io`!
///
/// **WHY THIS PATTERN IS UNBEATABLE:**
/// Prover, Verifier, and Pad Counter execute the **EXACT SAME RUST FUNCTION** line-for-line!
/// It is **STRUCTURALLY IMPOSSIBLE** for prover and verifier transcripts or pad counts to drift!
pub trait Stream2Driver {
    type Witness;
    fn witness(&self) -> Option<&Self::Witness>;
    fn emit_field<FVal: FnOnce(&Self::Witness) -> E>(&mut self, f: FVal) -> Result<Sym, ZkError>;
    fn draw_coin(&mut self) -> E;
    /// Evaluate a `Sym` against the prover's live pad assignment (only called inside `emit_field`
    /// closures during proving; unused by verifiers/counters).
    fn eval_sym(&self, _sym: &Sym) -> E {
        unreachable!("eval_sym only valid in prover mode")
    }
}

/// Run a generic degree-`d` sumcheck in lockstep for BOTH Prover and Verifier!
/// - Prover builds `polys` from `witness` and runs `prove_generic_sumcheck`, emitting `bits * d`
///   masked round messages and returning `(pt, final_claim, Some(final_poly_evals))`.
/// - Verifier replays `sym_reduce_deg`, returning `(pt, final_claim, None)`.
pub fn drive_sumcheck<D, FBuild, FVal>(
    drv: &mut D,
    bits: usize,
    degree: usize,
    init_goal: Sym,
    build_polys: FBuild,
    eval_integrand: FVal,
) -> Result<(Vec<E>, Sym, Option<Vec<E>>), ZkError>
where
    D: Stream2Driver,
    FBuild: FnOnce(&D::Witness) -> Vec<Vec<E>>,
    FVal: Fn(&[E]) -> E + Sync,
{
    if let Some(w) = drv.witness() {
        let mut polys = build_polys(w);
        let mut goal_sym = init_goal;
        let mut pt = Vec::with_capacity(bits);
        let n_polys = polys.len();
        let mut cur = 1usize << bits;
        for _ in 0..bits {
            let half = cur / 2;
            let round_evals: Vec<E> = if half >= 8 && half * degree * n_polys >= 16_384 {
                (0..half)
                    .into_par_iter()
                    .fold(
                        || {
                            (
                                vec![E::zero(); degree],
                                vec![E::zero(); n_polys],
                                vec![E::zero(); n_polys],
                            )
                        },
                        |(mut acc, mut buf, mut step), i| {
                            for m in 0..n_polys {
                                let a = polys[m][2 * i];
                                let b = polys[m][2 * i + 1];
                                buf[m] = a;
                                step[m] = b - a;
                            }
                            acc[0] += eval_integrand(&buf);
                            if degree >= 2 {
                                for m in 0..n_polys {
                                    buf[m] = polys[m][2 * i + 1] + step[m];
                                }
                                acc[1] += eval_integrand(&buf);
                                for k in 3..=degree {
                                    for m in 0..n_polys {
                                        buf[m] += step[m];
                                    }
                                    acc[k - 1] += eval_integrand(&buf);
                                }
                            }
                            (acc, buf, step)
                        },
                    )
                    .map(|(acc, _, _)| acc)
                    .reduce(
                        || vec![E::zero(); degree],
                        |mut a, b| {
                            for (x, y) in a.iter_mut().zip(b) {
                                *x += y;
                            }
                            a
                        },
                    )
            } else {
                let mut acc = vec![E::zero(); degree];
                let mut buf = vec![E::zero(); n_polys];
                let mut step = vec![E::zero(); n_polys];
                for i in 0..half {
                    for m in 0..n_polys {
                        let a = polys[m][2 * i];
                        let b = polys[m][2 * i + 1];
                        buf[m] = a;
                        step[m] = b - a;
                    }
                    acc[0] += eval_integrand(&buf);
                    if degree >= 2 {
                        for m in 0..n_polys {
                            buf[m] = polys[m][2 * i + 1] + step[m];
                        }
                        acc[1] += eval_integrand(&buf);
                        for k in 3..=degree {
                            for m in 0..n_polys {
                                buf[m] += step[m];
                            }
                            acc[k - 1] += eval_integrand(&buf);
                        }
                    }
                }
                acc
            };
            let mut msg_syms = Vec::with_capacity(degree);
            for &ev in &round_evals {
                msg_syms.push(drv.emit_field(|_| ev)?);
            }
            let r = drv.draw_coin();
            pt.push(r);
            goal_sym = crate::zk::poly_sc::sym_eval_univariate_deg(&goal_sym, &msg_syms, r);
            if half >= 4096 {
                for p in &mut polys {
                    let next: Vec<E> = p[..cur]
                        .par_chunks_exact(2)
                        .map(|pair| pair[0] + (pair[1] - pair[0]) * r)
                        .collect();
                    p[..half].copy_from_slice(&next);
                }
            } else if n_polys >= 8 && half * n_polys >= 4096 {
                polys.par_iter_mut().for_each(|p| {
                    for i in 0..half {
                        p[i] = p[2 * i] + (p[2 * i + 1] - p[2 * i]) * r;
                    }
                });
            } else {
                for p in &mut polys {
                    for i in 0..half {
                        p[i] = p[2 * i] + (p[2 * i + 1] - p[2 * i]) * r;
                    }
                }
            }
            cur = half;
        }
        let finals: Vec<E> = polys.iter().map(|p| p[0]).collect();
        Ok((pt, goal_sym, Some(finals)))
    } else {
        struct Adapter<'a, D>(&'a mut D);
        impl<D: Stream2Driver> ZkMaskedIo for Adapter<'_, D> {
            fn next_masked(&mut self) -> Result<Sym, ZkError> {
                self.0.emit_field(|_| unreachable!())
            }
            fn draw_coin(&mut self) -> E {
                self.0.draw_coin()
            }
        }
        let mut ad = Adapter(drv);
        let (pt, goal_sym) = sym_reduce_deg(&mut ad, init_goal, bits, degree)?;
        Ok((pt, goal_sym, None))
    }
}

/// GPU-accelerated 22-round degree-3 global Booleanity sumcheck on VRAM-resident `C_adv` (`slot 3`).
/// Runs the 10 large rounds (`2^22 -> 2^12`) on GPU and finishes the final 12 tiny rounds on CPU.
fn drive_adv_bool_gpu<D>(
    drv: &mut D,
    tau_bool: &[E],
    gpu: &std::sync::Arc<crate::zk::gpu_source::GpuZkRuntime>,
    c_adv_audit: &[i16],
) -> Result<(Vec<E>, Sym, E), ZkError>
where
    D: Stream2Driver<Witness = Stream2Witness<'static>>,
{
    let t0 = std::time::Instant::now();
    let (b0, b1, b2, b3a, b3b) = adv_bool_columns();
    let mut packed = Vec::with_capacity(15_232);
    // Sub0
    {
        let blk = (E::one() - tau_bool[20]) * (E::one() - tau_bool[21]);
        let rw = eq(&tau_bool[..10]);
        let cw = eq(&tau_bool[10..20]);
        let mut scw = vec![E::zero(); 1024];
        for c in b0 {
            scw[c] = blk * cw[c];
        }
        packed.extend_from_slice(&rw);
        packed.extend_from_slice(&scw);
    }
    // Sub1
    {
        let blk = tau_bool[20] * (E::one() - tau_bool[21]);
        let rw = eq(&tau_bool[..12]);
        let cw = eq(&tau_bool[12..20]);
        let mut scw = vec![E::zero(); 256];
        for c in b1 {
            scw[c] = blk * cw[c];
        }
        packed.extend_from_slice(&rw);
        packed.extend_from_slice(&scw);
    }
    // Sub2
    {
        let blk = (E::one() - tau_bool[20]) * tau_bool[21];
        let rw = eq(&tau_bool[..12]);
        let cw = eq(&tau_bool[12..20]);
        let mut scw = vec![E::zero(); 256];
        for c in b2 {
            scw[c] = blk * cw[c];
        }
        packed.extend_from_slice(&rw);
        packed.extend_from_slice(&scw);
    }
    // Sub3a
    {
        let blk = (E::one() - tau_bool[19]) * tau_bool[20] * tau_bool[21];
        let rw = eq(&tau_bool[..8]);
        let cw = eq(&tau_bool[8..19]);
        let mut scw = vec![E::zero(); 2048];
        for c in b3a {
            scw[c] = blk * cw[c];
        }
        packed.extend_from_slice(&rw);
        packed.extend_from_slice(&scw);
    }
    // Sub3b
    {
        let blk = (E::one() - tau_bool[18]) * tau_bool[19] * tau_bool[20] * tau_bool[21];
        let rw = eq(&tau_bool[..7]);
        let cw = eq(&tau_bool[7..18]);
        let mut scw = vec![E::zero(); 2048];
        for c in b3b {
            scw[c] = blk * cw[c];
        }
        packed.extend_from_slice(&rw);
        packed.extend_from_slice(&scw);
    }
    gpu.adv_bool_init(&packed)
        .map_err(|_| ZkError::InvalidRelation {
            reason: "GPU adv_bool_init failed",
        })?;

    let mut goal_sym = Sym::zero();
    let mut pt = Vec::with_capacity(22);
    let mut gpu_msgs: Vec<[E; 3]> = if gpu.audit {
        Vec::with_capacity(22)
    } else {
        Vec::new()
    };
    let mut cur = 1usize << 22;
    const GPU_ROUNDS: usize = 10; // 2^22 -> 2^12 (4096)
    for _ in 0..GPU_ROUNDS {
        let half = cur / 2;
        let evals = gpu
            .sc_round_deg3(half)
            .map_err(|_| ZkError::InvalidRelation {
                reason: "GPU sc_round_deg3 failed",
            })?;
        if gpu.audit {
            gpu_msgs.push(evals);
        }
        let mut msg_syms = Vec::with_capacity(3);
        for ev in evals {
            msg_syms.push(drv.emit_field(|_| ev)?);
        }
        let r = drv.draw_coin();
        pt.push(r);
        goal_sym = crate::zk::poly_sc::sym_eval_univariate_deg(&goal_sym, &msg_syms, r);
        gpu.sc_fold(half, r).map_err(|_| ZkError::InvalidRelation {
            reason: "GPU sc_fold failed",
        })?;
        cur = half;
    }
    let (mut w_tail, mut a_tail) =
        gpu.sc_download_tail(cur)
            .map_err(|_| ZkError::InvalidRelation {
                reason: "GPU sc_download_tail failed",
            })?;
    for _ in GPU_ROUNDS..22 {
        let half = cur / 2;
        let mut acc = [E::zero(); 3];
        for i in 0..half {
            let (w0, w1) = (w_tail[2 * i], w_tail[2 * i + 1]);
            let (a0, a1) = (a_tail[2 * i], a_tail[2 * i + 1]);
            if !a0.is_zero() {
                acc[0] += w0 * a0 * (a0 - E::one());
            }
            let (dw, da) = (w1 - w0, a1 - a0);
            let (w2, a2) = (w1 + dw, a1 + da);
            if !a2.is_zero() {
                acc[1] += w2 * a2 * (a2 - E::one());
            }
            let (w3, a3) = (w2 + dw, a2 + da);
            if !a3.is_zero() {
                acc[2] += w3 * a3 * (a3 - E::one());
            }
        }
        if gpu.audit {
            gpu_msgs.push(acc);
        }
        let mut msg_syms = Vec::with_capacity(3);
        for ev in acc {
            msg_syms.push(drv.emit_field(|_| ev)?);
        }
        let r = drv.draw_coin();
        pt.push(r);
        goal_sym = crate::zk::poly_sc::sym_eval_univariate_deg(&goal_sym, &msg_syms, r);
        for i in 0..half {
            w_tail[i] = w_tail[2 * i] + (w_tail[2 * i + 1] - w_tail[2 * i]) * r;
            a_tail[i] = a_tail[2 * i] + (a_tail[2 * i + 1] - a_tail[2 * i]) * r;
        }
        cur = half;
    }
    gpu.stream2_gpu_ns.fetch_add(
        t0.elapsed().as_nanos() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
    if gpu.audit {
        let mut round_idx = 0usize;
        let (_pt_cpu, a_cpu) = prove_adv_booleanity(c_adv_audit, tau_bool, |ev| {
            assert_eq!(
                ev, &gpu_msgs[round_idx],
                "GPU adv_bool audit MISMATCH at round {round_idx}"
            );
            let r = pt[round_idx];
            round_idx += 1;
            r
        });
        assert_eq!(a_tail[0], a_cpu, "GPU adv_bool final eval MISMATCH");
        eprintln!("gpu_audit_ok stream2_adv_bool 22/22 rounds exact");
    }
    Ok((pt, goal_sym, a_tail[0]))
}

/// GPU-accelerated 22-round degree-2 `AdvBatchOpener` collapse sumcheck on VRAM-resident `C_adv`.
fn drive_adv_open_gpu<D>(
    drv: &mut D,
    opener: &AdvBatchOpener,
    betas: &[E],
    init_goal: Sym,
    gpu: &std::sync::Arc<crate::zk::gpu_source::GpuZkRuntime>,
    c_adv_audit: &[i16],
) -> Result<(Vec<E>, Sym, E), ZkError>
where
    D: Stream2Driver<Witness = Stream2Witness<'static>>,
{
    let t0 = std::time::Instant::now();
    let mut n_full = 0usize;
    let mut full_lo = Vec::new();
    let mut full_shi = Vec::new();
    let mut rw_pool = Vec::new();
    let mut raw_stripes: Vec<(u32, u32, u32, E)> = Vec::new();

    for (c, &beta) in opener.claims.iter().zip(betas) {
        match c.region {
            AdvRegion::Full22 => {
                let lo = eq(&c.row_pt[..11]);
                let hi = eq(&c.row_pt[11..]);
                full_lo.extend_from_slice(&lo);
                full_shi.extend(hi.into_iter().map(|h| beta * h));
                n_full += 1;
            }
            region => {
                let mut rw = eq(&c.row_pt);
                if c.shifted_row {
                    let n = rw.len();
                    let mut shifted = vec![E::zero(); n];
                    shifted[1..].copy_from_slice(&rw[..n - 1]);
                    rw = shifted;
                }
                let rw_off = rw_pool.len() as u32;
                rw_pool.extend_from_slice(&rw);
                let (base, shift, len): (u32, u32, u32) = match region {
                    AdvRegion::Sub0 => (0, 10, 1024),
                    AdvRegion::Sub1 => (1 << 20, 12, 4096),
                    AdvRegion::Sub2 => (2 << 20, 12, 4096),
                    AdvRegion::Sub3a => (3 << 20, 8, 256),
                    AdvRegion::Sub3b => ((3 << 20) + (1 << 19), 7, 128),
                    AdvRegion::Full22 => unreachable!(),
                };
                for &(col, cw) in &c.cols {
                    raw_stripes.push((base + ((col as u32) << shift), len, rw_off, beta * cw));
                }
            }
        }
    }
    raw_stripes.sort_unstable_by_key(|&(off, len, _, _)| (off, len));
    let mut grp_off = Vec::new();
    let mut grp_len = Vec::new();
    let mut grp_beg = Vec::new();
    let mut grp_end = Vec::new();
    let mut stripe_rw_off = Vec::with_capacity(raw_stripes.len());
    let mut stripe_scale = Vec::with_capacity(raw_stripes.len());
    let mut idx = 0usize;
    while idx < raw_stripes.len() {
        let (off, len, _, _) = raw_stripes[idx];
        let beg = idx as u32;
        while idx < raw_stripes.len() && raw_stripes[idx].0 == off && raw_stripes[idx].1 == len {
            stripe_rw_off.push(raw_stripes[idx].2);
            stripe_scale.push(raw_stripes[idx].3);
            idx += 1;
        }
        grp_off.push(off);
        grp_len.push(len);
        grp_beg.push(beg);
        grp_end.push(idx as u32);
    }

    gpu.adv_open_init(
        n_full,
        &full_lo,
        &full_shi,
        &grp_off,
        &grp_len,
        &grp_beg,
        &grp_end,
        &stripe_rw_off,
        &stripe_scale,
        &rw_pool,
    )
    .map_err(|_| ZkError::InvalidRelation {
        reason: "GPU adv_open_init failed",
    })?;

    let mut goal_sym = init_goal;
    let mut pt = Vec::with_capacity(22);
    let mut gpu_msgs: Vec<[E; 2]> = if gpu.audit {
        Vec::with_capacity(22)
    } else {
        Vec::new()
    };
    let mut cur = 1usize << 22;
    const GPU_ROUNDS: usize = 10;
    for _ in 0..GPU_ROUNDS {
        let half = cur / 2;
        let evals = gpu
            .sc_round_deg2(half)
            .map_err(|_| ZkError::InvalidRelation {
                reason: "GPU sc_round_deg2 failed",
            })?;
        if gpu.audit {
            gpu_msgs.push(evals);
        }
        let mut msg_syms = Vec::with_capacity(2);
        for ev in evals {
            msg_syms.push(drv.emit_field(|_| ev)?);
        }
        let r = drv.draw_coin();
        pt.push(r);
        goal_sym = crate::zk::poly_sc::sym_eval_univariate_deg(&goal_sym, &msg_syms, r);
        gpu.sc_fold(half, r).map_err(|_| ZkError::InvalidRelation {
            reason: "GPU sc_fold failed",
        })?;
        cur = half;
    }
    let (mut w_tail, mut a_tail) =
        gpu.sc_download_tail(cur)
            .map_err(|_| ZkError::InvalidRelation {
                reason: "GPU sc_download_tail failed",
            })?;
    for _ in GPU_ROUNDS..22 {
        let half = cur / 2;
        let mut acc = [E::zero(); 2];
        for i in 0..half {
            let (w0, w1) = (w_tail[2 * i], w_tail[2 * i + 1]);
            let (a0, a1) = (a_tail[2 * i], a_tail[2 * i + 1]);
            acc[0] += w0 * a0;
            let w2 = (w1 + w1) - w0;
            let a2 = (a1 + a1) - a0;
            acc[1] += w2 * a2;
        }
        if gpu.audit {
            gpu_msgs.push(acc);
        }
        let mut msg_syms = Vec::with_capacity(2);
        for ev in acc {
            msg_syms.push(drv.emit_field(|_| ev)?);
        }
        let r = drv.draw_coin();
        pt.push(r);
        goal_sym = crate::zk::poly_sc::sym_eval_univariate_deg(&goal_sym, &msg_syms, r);
        for i in 0..half {
            w_tail[i] = w_tail[2 * i] + (w_tail[2 * i + 1] - w_tail[2 * i]) * r;
            a_tail[i] = a_tail[2 * i] + (a_tail[2 * i + 1] - a_tail[2 * i]) * r;
        }
        cur = half;
    }
    gpu.stream2_gpu_ns.fetch_add(
        t0.elapsed().as_nanos() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
    if gpu.audit {
        let mut wf = vec![E::zero(); 1 << 22];
        for (c, &b) in opener.claims.iter().zip(betas) {
            c.add_to_weight_table(b, &mut wf);
        }
        let af: Vec<E> = c_adv_audit
            .par_iter()
            .map(|&v| if v == 0 { E::zero() } else { num(i64::from(v)) })
            .collect();
        let mut polys = [wf, af];
        let mut round_idx = 0usize;
        let (_pt_cpu, finals_cpu) = prove_generic_sumcheck(
            22,
            2,
            &mut polys,
            |v| v[0] * v[1],
            |ev| {
                assert_eq!(
                    ev, &gpu_msgs[round_idx],
                    "GPU adv_open audit MISMATCH at round {round_idx}"
                );
                let r = pt[round_idx];
                round_idx += 1;
                r
            },
        );
        assert_eq!(a_tail[0], finals_cpu[1], "GPU adv_open final eval MISMATCH");
        eprintln!("gpu_audit_ok stream2_adv_open 22/22 rounds exact");
    }
    Ok((pt, goal_sym, a_tail[0]))
}

/// Helper: emit/read a batch of committed column evaluations at `row_pt` in `region` and push
/// them onto `opener` in lockstep for both Prover and Verifier!
pub fn drive_open_cols<D: Stream2Driver<Witness = Stream2Witness<'static>>>(
    drv: &mut D,
    opener: &mut AdvBatchOpener,
    region: AdvRegion,
    row_pt: &[E],
    cols: &[usize],
) -> Result<Vec<Sym>, ZkError> {
    let w_eq = drv.witness().map(|_| eq(row_pt));
    let mut syms = Vec::with_capacity(cols.len());
    for &c in cols {
        let s = drv.emit_field(|w| {
            crate::zk::poly_sc::eval_sub_col_with_eq(
                w.c_adv,
                region,
                c,
                w_eq.as_ref().unwrap(),
                false,
            )
        })?;
        syms.push(s);
    }
    let mut pairs = Vec::with_capacity(cols.len());
    let mut combined = Sym::zero();
    for (&c, sym) in cols.iter().zip(&syms) {
        let wt = drv.draw_coin();
        pairs.push((c, wt));
        combined.add_scaled_assign(sym, wt);
    }
    opener.push_linear(region, row_pt.to_vec(), pairs, combined);
    Ok(syms)
}

/// Shifted-row version of [`drive_open_cols`]: opens `col[i + 1]` (0 at `N - 1`) at `row_pt`.
pub fn drive_open_shifted_cols<D: Stream2Driver<Witness = Stream2Witness<'static>>>(
    drv: &mut D,
    opener: &mut AdvBatchOpener,
    region: AdvRegion,
    row_pt: &[E],
    cols: &[usize],
) -> Result<Vec<Sym>, ZkError> {
    let w_eq = drv.witness().map(|_| eq(row_pt));
    let mut syms = Vec::with_capacity(cols.len());
    for &c in cols {
        let s = drv.emit_field(|w| {
            crate::zk::poly_sc::eval_sub_col_with_eq(
                w.c_adv,
                region,
                c,
                w_eq.as_ref().unwrap(),
                true,
            )
        })?;
        syms.push(s);
    }
    let mut pairs = Vec::with_capacity(cols.len());
    let mut combined = Sym::zero();
    for (&c, sym) in cols.iter().zip(&syms) {
        let wt = drv.draw_coin();
        pairs.push((c, wt));
        combined.add_scaled_assign(sym, wt);
    }
    opener.push_shifted_linear(region, row_pt.to_vec(), pairs, combined);
    Ok(syms)
}

/// Open a batch of **public linear combinations** of columns at `(region, row_pt, shifted)` by
/// emitting ONE masked `Sym` per combination (instead of one per raw bit/limb/one-hot column!)
/// and folding all combinations into ONE `AdvBatchOpener` claim via Schwartz-Zippel coins.
pub fn drive_open_combs<D: Stream2Driver<Witness = Stream2Witness<'static>>>(
    drv: &mut D,
    opener: &mut AdvBatchOpener,
    region: AdvRegion,
    row_pt: &[E],
    shifted: bool,
    specs: &[Vec<(usize, E)>],
) -> Result<Vec<Sym>, ZkError> {
    let w_eq = drv.witness().map(|_| eq(row_pt));
    let mut syms = Vec::with_capacity(specs.len());
    for spec in specs {
        let s = drv.emit_field(|w| {
            let we = w_eq.as_ref().unwrap();
            let mut acc = E::zero();
            for &(c, coeff) in spec {
                if !coeff.is_zero() {
                    acc += coeff
                        * crate::zk::poly_sc::eval_sub_col_with_eq(w.c_adv, region, c, we, shifted);
                }
            }
            acc
        })?;
        syms.push(s);
    }
    let mut merged: std::collections::BTreeMap<usize, E> = std::collections::BTreeMap::new();
    let mut combined = Sym::zero();
    for (spec, sym) in specs.iter().zip(&syms) {
        let wt = drv.draw_coin();
        combined.add_scaled_assign(sym, wt);
        for &(c, coeff) in spec {
            let prod = wt * coeff;
            if !prod.is_zero() {
                *merged.entry(c).or_insert_with(E::zero) += prod;
            }
        }
    }
    let pairs: Vec<(usize, E)> = merged.into_iter().filter(|&(_, v)| !v.is_zero()).collect();
    if shifted {
        opener.push_shifted_linear(region, row_pt.to_vec(), pairs, combined);
    } else {
        opener.push_linear(region, row_pt.to_vec(), pairs, combined);
    }
    Ok(syms)
}

#[inline]
pub fn spec_col(col: usize) -> Vec<(usize, E)> {
    vec![(col, E::one())]
}

#[inline]
pub fn spec_u15(col0: usize, n: usize) -> Vec<(usize, E)> {
    let mut out = Vec::with_capacity(n);
    let mut pw = E::one();
    let base = num(LIMB15);
    for k in 0..n {
        out.push((col0 + k, pw));
        pw *= base;
    }
    out
}

#[inline]
pub fn spec_bits(col0: usize, n: usize) -> Vec<(usize, E)> {
    let mut out = Vec::with_capacity(n);
    let mut pw = E::one();
    for k in 0..n {
        out.push((col0 + k, pw));
        pw = pw + pw;
    }
    out
}

#[inline]
pub fn spec_oh(col0: usize, len: usize, stride: i64) -> Vec<(usize, E)> {
    let mut out = Vec::with_capacity(len);
    for k in 1..len {
        out.push((col0 + k, num(stride * k as i64)));
    }
    out
}

#[inline]
pub fn spec_sum(lo: usize, hi: usize) -> Vec<(usize, E)> {
    (lo..hi).map(|c| (c, E::one())).collect()
}

/// Zero-pad Schwartz-Zippel batcher for purely linear column identities at a random `row_pt`:
/// accumulates `sum_i alpha_i * (LHS_i(row_pt) - RHS_i) == 0` into ONE `AdvBatchOpener` claim
/// without emitting ANY masked field elements!
pub struct LinearCheckBatcher {
    cols: std::collections::BTreeMap<usize, E>,
    rhs: Sym,
}

impl Default for LinearCheckBatcher {
    fn default() -> Self {
        Self::new()
    }
}

impl LinearCheckBatcher {
    pub fn new() -> Self {
        Self {
            cols: std::collections::BTreeMap::new(),
            rhs: Sym::zero(),
        }
    }

    #[inline]
    pub fn add_term(&mut self, alpha: E, col: usize, coeff: E) {
        let v = alpha * coeff;
        if !v.is_zero() {
            *self.cols.entry(col).or_insert_with(E::zero) += v;
        }
    }

    #[inline]
    pub fn add_spec(&mut self, alpha: E, spec: &[(usize, E)], mult: E) {
        let s = alpha * mult;
        if s.is_zero() {
            return;
        }
        for &(c, coeff) in spec {
            let v = s * coeff;
            if !v.is_zero() {
                *self.cols.entry(c).or_insert_with(E::zero) += v;
            }
        }
    }

    #[inline]
    pub fn add_rhs_const(&mut self, alpha: E, val: E) {
        if !val.is_zero() {
            self.rhs += Sym::constant(alpha * val);
        }
    }

    pub fn finish(self, opener: &mut AdvBatchOpener, region: AdvRegion, row_pt: Vec<E>) {
        let pairs: Vec<(usize, E)> = self
            .cols
            .into_iter()
            .filter(|&(_, v)| !v.is_zero())
            .collect();
        opener.push_linear(region, row_pt, pairs, self.rhs);
    }
}

/// Helper: emit/read a `Sym` binary power `base^k` from `n_bits` Boolean `Sym`s in lockstep!
pub fn drive_binary_pow<D: Stream2Driver>(
    drv: &mut D,
    checks: &mut AppCheckCollector,
    base: E,
    bits: &[Sym],
    clear_k: impl FnOnce(&D::Witness) -> u64,
) -> Result<Sym, ZkError> {
    let mids = drv
        .witness()
        .map(|w| prove_binary_pow(base, clear_k(w), bits.len()).0);
    let mut idx = 0usize;
    struct PowIo<'a, D> {
        drv: &'a mut D,
        mids: Option<Vec<E>>,
        idx: &'a mut usize,
    }
    impl<D: Stream2Driver> ZkMaskedIo for PowIo<'_, D> {
        fn next_masked(&mut self) -> Result<Sym, ZkError> {
            let i = *self.idx;
            *self.idx += 1;
            let val = self.mids.as_ref().map(|v| v[i]);
            self.drv.emit_field(|_| val.unwrap())
        }
        fn draw_coin(&mut self) -> E {
            self.drv.draw_coin()
        }
    }
    let mut io = PowIo {
        drv,
        mids,
        idx: &mut idx,
    };
    sym_binary_pow(&mut io, checks, base, bits)
}

/// Fold a `K`-term bilinear sum `sum_{i=0}^{K-1} A_i * B_i == rhs` into **1 single
/// `ProductRow` pair and 1 single operand pad** (instead of `K` pairs and `K` operand pads!)
/// via a `ceil(log2(K))`-round degree-2 sumcheck!
pub fn drive_folded_dot<D: Stream2Driver>(
    drv: &mut D,
    checks: &mut AppCheckCollector,
    pairs: Vec<(Sym, Sym)>,
    rhs: Sym,
) -> Result<(), ZkError> {
    let k = pairs.len();
    if k <= 4 {
        if k > 0 {
            checks.assert_sum_of_products(pairs, rhs);
        } else {
            checks.assert_eq(&Sym::zero(), &rhs);
        }
        return Ok(());
    }
    let n = k.next_power_of_two();
    let bits = n.trailing_zeros() as usize;
    let ab_clear: Option<(Vec<E>, Vec<E>)> = drv.witness().map(|_| {
        let mut a = vec![E::zero(); n];
        let mut b = vec![E::zero(); n];
        for (i, (sa, sb)) in pairs.iter().enumerate() {
            a[i] = drv.eval_sym(sa);
            b[i] = drv.eval_sym(sb);
        }
        (a, b)
    });
    let (pt, fin, fins) = drive_sumcheck(
        drv,
        bits,
        2,
        rhs,
        |_| {
            let (a, b) = ab_clear.unwrap();
            vec![a, b]
        },
        |v| v[0] * v[1],
    )?;
    let eq_pt = eq(&pt);
    let mut a_fold = Sym::zero();
    let mut b_fold = Sym::zero();
    for (i, (sa, sb)) in pairs.iter().enumerate() {
        a_fold.add_scaled_assign(sa, eq_pt[i]);
        b_fold.add_scaled_assign(sb, eq_pt[i]);
    }
    let a_val = drv.emit_field(|_| fins.as_ref().unwrap()[0])?;
    checks.assert_eq(&a_val, &a_fold);
    checks.assert_mul(a_val, b_fold, fin);
    Ok(())
}

/// Helper: batched Booleanity on a slice of `Sym` bits in lockstep (folded to 1 pair via
/// [`drive_folded_dot`] when `bits.len() > 4`!).
pub fn drive_assert_bits_boolean<D: Stream2Driver>(
    drv: &mut D,
    checks: &mut AppCheckCollector,
    bits: &[Sym],
) -> Result<(), ZkError> {
    let pairs: Vec<(Sym, Sym)> = bits
        .iter()
        .map(|b| {
            let beta = drv.draw_coin();
            (b.clone(), (b - &Sym::one()).mul_pub(beta))
        })
        .collect();
    drive_folded_dot(drv, checks, pairs, Sym::zero())
}

/// Reconstruct a `Sym` from unsigned 15-bit limbs `limbs[0..k]` (`sum 32768^i * limbs[i]`).
pub fn sym_from_u15_limbs(limbs: &[Sym]) -> Sym {
    let mut acc = Sym::zero();
    let mut pw = E::one();
    let base = num(LIMB15);
    for l in limbs {
        acc.add_scaled_assign(l, pw);
        pw *= base;
    }
    acc
}

/// Reconstruct a `Sym` from `n_bits` binary bit `Sym`s (`sum 2^b * bits[b]`).
pub fn sym_from_bits(bits: &[Sym]) -> Sym {
    let mut acc = Sym::zero();
    let mut pw = E::one();
    for b in bits {
        acc.add_scaled_assign(b, pw);
        pw = pw + pw;
    }
    acc
}

/// Compute `i16` limb reconstruction in `E` for prover sumchecks.
#[inline]
pub fn col_u15_e(c_adv: &[i16], region: AdvRegion, col0: usize, n_limbs: usize) -> Vec<E> {
    let mut out = extract_sub_col_e(c_adv, region, col0);
    let mut pw = num(LIMB15);
    for k in 1..n_limbs {
        let next = extract_sub_col_e(c_adv, region, col0 + k);
        for (dst, v) in out.iter_mut().zip(next) {
            *dst += v * pw;
        }
        pw *= num(LIMB15);
    }
    out
}

/// Compute `tok_in_full[t]` reconstructed from one-hot columns in `Sub0` (`E` vector length 1024).
pub fn sub0_tok_in_e(c_adv: &[i16]) -> Vec<E> {
    let mut out = vec![E::zero(); T];
    for t in 0..T {
        let mut val = 0i64;
        for v in 0..16 {
            if c_adv[((s0::V_IN + v) << 10) | t] != 0 {
                val += v as i64;
            }
        }
        for u in 0..32 {
            if c_adv[((s0::U_IN + u) << 10) | t] != 0 {
                val += 16 * (u as i64);
            }
        }
        for s in 0..16 {
            if c_adv[((s0::S_IN + s) << 10) | t] != 0 {
                val += 512 * (s as i64);
            }
        }
        for q in 0..19 {
            if c_adv[((s0::Q_IN + q) << 10) | t] != 0 {
                val += 8192 * (q as i64);
            }
        }
        out[t] = num(val);
    }
    out
}

/// Batch `M` bilinear evaluations sharing the same `(left, right)` vectors into ONE
/// `ProductRow` of ONLY `left.len()` pairs (instead of `M * left.len()` pairs!) via
/// Schwartz-Zippel random linear combination drawn AFTER committing all `M` outputs.
///
/// When `transpose == false`, entry `(i, j)` reads `mat[i * right.len() + j]` (for `idx < active`).
/// When `transpose == true`, entry `(i, j)` reads `mat[j * left.len() + i]` (for `idx < active`).
#[allow(clippy::too_many_arguments)]
pub fn drive_batch_bilinear<D: Stream2Driver>(
    drv: &mut D,
    checks: &mut AppCheckCollector,
    left_sym: &[Sym],
    right_sym: &[Sym],
    left_clear: Option<&[E]>,
    right_clear: Option<&[E]>,
    mats: &[&[E]],
    active: usize,
    transpose: bool,
) -> Result<Vec<Sym>, ZkError> {
    let k = left_sym.len();
    let l = right_sym.len();
    let mut vals = Vec::with_capacity(mats.len());
    for &arr in mats {
        let v = drv.emit_field(|_| {
            let lc = left_clear.unwrap();
            let rc = right_clear.unwrap();
            let mut acc = E::zero();
            for i in 0..k {
                let mut inn = E::zero();
                for j in 0..l {
                    let idx = if transpose { j * k + i } else { i * l + j };
                    if idx < active {
                        inn += rc[j] * arr[idx];
                    }
                }
                acc += lc[i] * inn;
            }
            acc
        })?;
        vals.push(v);
    }
    let gammas: Vec<E> = (0..mats.len()).map(|_| drv.draw_coin()).collect();
    let mut rhs = Sym::zero();
    for (v, &g) in vals.iter().zip(&gammas) {
        rhs.add_scaled_assign(v, g);
    }
    let mut pairs = Vec::with_capacity(k);
    for i in 0..k {
        let mut inn = Sym::zero();
        for j in 0..l {
            let idx = if transpose { j * k + i } else { i * l + j };
            if idx < active {
                let mut c = E::zero();
                for (&arr, &g) in mats.iter().zip(&gammas) {
                    c += g * arr[idx];
                }
                if !c.is_zero() {
                    inn.add_scaled_assign(&right_sym[j], c);
                }
            }
        }
        pairs.push((left_sym[i].clone(), inn));
    }
    drive_folded_dot(drv, checks, pairs, rhs)?;
    Ok(vals)
}

/// Complete Stream 2 output: every single Advice-dependent `Sym` needed to close Stream 1
/// (`ranges`, `screen`, `lookup`, `matrix`, `rows`, `linear`) plus the 3 opening claims for
/// Akita Groups 0 (`C_in`), 1 (`C_out`), and 2 (`C_adv`)!
pub struct Stream2Out {
    pub c_in_point: Vec<E>,
    pub c_in_claim: Sym,
    pub c_out_point: Vec<E>,
    pub c_out_claim: Sym,
    pub c_adv_point: Vec<E>,
    pub c_adv_claim: Sym,
    pub v_in: Sym,
    pub s_score: Sym,
    pub s_err: Sym,
    pub s_screen_goal: Sym,
    pub s_listed: Sym,
    pub v_exact: Sym,
    pub dot_gain: Sym,
    pub dot_query: Sym,
    pub dot_etime: Sym,
    pub edits_screen_goal: Sym,
    pub edits_rows_goal: Sym,
    pub edits_mat_log: [Sym; 4],
    pub edits_mat_dlog: [Sym; 4],
    pub dirs_x: [Sym; 7],
    pub dirs_goal: Sym,
    pub bank_dots: [Sym; 10],
    pub bank_bias_sum: [Sym; 10],
    pub jumps_goal: Sym,
    pub jumps_weight: Sym,
}

/// Execute the COMPLETE Stream 2 zero-leak bound Advice IOP in lockstep for Prover, Verifier,
/// and Pad Counter (`Stream2Driver`).
///
/// Zero unconstrained prover scalars. Every single polynomial is opened against `C_in`, `C_out`,
/// or `C_adv` (`AdvBatchOpener`).
pub fn drive_stream2_zero_leak<D>(
    drv: &mut D,
    checks: &mut AppCheckCollector,
    ctx: &Stream1PublicCtx,
    ranges_v_hi: &[Sym],
    ranges_w_hi: &[Sym],
) -> Result<Stream2Out, ZkError>
where
    D: Stream2Driver<Witness = Stream2Witness<'static>>,
{
    let mut opener = AdvBatchOpener::new();

    // ========================================================================
    // 1. Leak 1 (`ones[32]` exact 21-bit Sub3b + 20-layer 5-var GKR binary-power!)
    //    Uses ONLY 52 operand pads (down from 1,600!) & 0 leaked popcounts!
    // ========================================================================
    {
        const N_CNT: u64 = (BASE + RAD) as u64; // 65,536 + 1,048,576 = 1,114,112 < 2^21
        assert_eq!(ranges_v_hi.len(), 32);
        assert_eq!(ranges_w_hi.len(), 32);

        // 1a. Capacity check (`k_j + s_j == N_CNT` for all `j in 0..32`) at random `tau_cap in E^5` (0 pads!)
        let mut pt_cap: Vec<E> = (0..5).map(|_| drv.draw_coin()).collect();
        pt_cap.push(E::zero());
        pt_cap.push(E::zero());
        {
            let mut lc = LinearCheckBatcher::new();
            lc.add_spec(E::one(), &spec_bits(s3b::KAPPA, s3b::ONES_BITS), E::one());
            lc.add_spec(E::one(), &spec_bits(s3b::SIGMA, s3b::ONES_BITS), E::one());
            lc.add_rhs_const(E::one(), num(N_CNT as i64));
            lc.finish(&mut opener, AdvRegion::Sub3b, pt_cap);
        }

        // 1b. Mass check (`sum_{j=0}^{31} 2^j k_j == 2^31`) via 5-bit `poly_eval_point(2)` (0 pads!)
        let mut pt_mass = Vec::with_capacity(7);
        let mut scale_2 = E::one();
        let mut xp = num(2);
        for _ in 0..5 {
            let denom = E::one() + xp;
            pt_mass.push(xp * denom.inverse().unwrap());
            scale_2 *= denom;
            xp = xp * xp;
        }
        pt_mass.push(E::zero());
        pt_mass.push(E::zero());
        {
            let mut lc = LinearCheckBatcher::new();
            lc.add_spec(E::one(), &spec_bits(s3b::KAPPA, s3b::ONES_BITS), scale_2);
            lc.add_rhs_const(E::one(), num(1i64 << 31));
            lc.finish(&mut opener, AdvRegion::Sub3b, pt_mass);
        }

        // 1c. Exact 20-layer 5-variable GKR binary-power over `j in 0..32`:
        //     `v[32+j] * w[32+j] == z1^N_CNT * prod_{b=0}^{20} (1 + kappa[j][b] * (r^{2^b} - 1))`
        let z1 = ctx.z_ranges[1];
        let z1_inv = z1.inverse().ok_or(ZkError::InvalidRelation {
            reason: "z1 vanished in ones_zk",
        })?;
        let r = (z1 - E::one()) * z1_inv;
        let z1_pow_n = crate::gkr::pow(z1, N_CNT);
        let mut d_pows = [E::zero(); s3b::ONES_BITS];
        let mut rp = r;
        for slot in &mut d_pows {
            *slot = rp - E::one();
            rp = rp * rp;
        }

        // Prover precomputes all 21 layer tables `P[0..=20]` (each length 32) once
        let p_tables: Option<Vec<Vec<E>>> = drv.witness().map(|w| {
            let mut tbls = Vec::with_capacity(s3b::ONES_BITS);
            let mut p0 = vec![E::zero(); 32];
            for j in 0..32 {
                let k = u64::from(w.advice.ones[j]);
                p0[j] = if (k & 1) != 0 {
                    E::one() + d_pows[0]
                } else {
                    E::one()
                };
            }
            tbls.push(p0);
            for b in 1..s3b::ONES_BITS {
                let prev = tbls.last().unwrap();
                let mut cur = vec![E::zero(); 32];
                for j in 0..32 {
                    let k = u64::from(w.advice.ones[j]);
                    let fac = if ((k >> b) & 1) != 0 {
                        E::one() + d_pows[b]
                    } else {
                        E::one()
                    };
                    cur[j] = prev[j] * fac;
                }
                tbls.push(cur);
            }
            tbls
        });

        // Top layer (`b = 20`): `sum_{j=0}^{31} eq(pt_cur, j) * v[32+j] * w[32+j] == z1^N * P[20](pt_cur)`
        let mut pt_cur: Vec<E> = (0..5).map(|_| drv.draw_coin()).collect();
        let eq_top = eq(&pt_cur);
        let mut p_cur =
            drv.emit_field(|_| dot(&eq_top, &p_tables.as_ref().unwrap()[s3b::ONES_BITS - 1]))?;
        let top_pairs: Vec<(Sym, Sym)> = (0..32)
            .map(|j| (ranges_v_hi[j].clone(), ranges_w_hi[j].mul_pub(eq_top[j])))
            .collect();
        drive_folded_dot(drv, checks, top_pairs, p_cur.mul_pub(z1_pow_n))?;

        // Peel layers `b = 20` down to `b = 1` (each: 5-round deg-3 sumcheck + 1 operand pad!)
        for b in (1..s3b::ONES_BITS).rev() {
            let db = d_pows[b];
            let (pt_next, fin_b, fins) = drive_sumcheck(
                drv,
                5,
                3,
                p_cur,
                |w| {
                    let eq_v = eq(&pt_cur);
                    let prev = p_tables.as_ref().unwrap()[b - 1].clone();
                    let mut kb = vec![E::zero(); 32];
                    for j in 0..32 {
                        if ((u64::from(w.advice.ones[j]) >> b) & 1) != 0 {
                            kb[j] = E::one();
                        }
                    }
                    vec![eq_v, prev, kb]
                },
                |v| v[0] * v[1] * (E::one() + v[2] * db),
            )?;
            let p_prev = drv.emit_field(|_| fins.as_ref().unwrap()[1])?;
            let mut pt_next_7 = pt_next.clone();
            pt_next_7.push(E::zero());
            pt_next_7.push(E::zero());
            let kb_sym = drive_open_cols(
                drv,
                &mut opener,
                AdvRegion::Sub3b,
                &pt_next_7,
                &[s3b::KAPPA + b],
            )?;
            let eq_val = eq_at(&pt_cur, &pt_next);
            let mut fac = kb_sym[0].mul_pub(db);
            fac += Sym::one();
            checks.assert_mul(p_prev.clone(), fac.mul_pub(eq_val), fin_b);
            pt_cur = pt_next;
            p_cur = p_prev;
        }

        // Base layer (`b = 0`): `p_cur == 1 + kappa_0(pt_cur) * d_pows[0]` (0 operand pads!)
        let mut pt_base_7 = pt_cur;
        pt_base_7.push(E::zero());
        pt_base_7.push(E::zero());
        let k0_sym = drive_open_cols(
            drv,
            &mut opener,
            AdvRegion::Sub3b,
            &pt_base_7,
            &[s3b::KAPPA],
        )?;
        let mut rhs0 = k0_sym[0].mul_pub(d_pows[0]);
        rhs0 += Sym::one();
        checks.assert_eq(&p_cur, &rhs0);
    }

    // ========================================================================
    // 2. Global 22-var Booleanity over ALL binary cells of `C_adv`
    // ========================================================================
    {
        let tau_bool: Vec<E> = (0..22).map(|_| drv.draw_coin()).collect();
        let gpu_opt = drv
            .witness()
            .and_then(|w| w.gpu.filter(|g| g.has_stream2_gpu()).cloned());
        let (pt_bool, final_bool, a_eval_clear) = if let Some(gpu_rt) = gpu_opt {
            let c_adv_ref = drv.witness().unwrap().c_adv;
            let (pt, fin, ev) = drive_adv_bool_gpu(drv, &tau_bool, &gpu_rt, c_adv_ref)?;
            (pt, fin, Some(ev))
        } else {
            let (pt, fin, finals) = drive_sumcheck(
                drv,
                22,
                3,
                Sym::zero(),
                |w| {
                    let wb = build_w_bool_table(&tau_bool);
                    let ae: Vec<E> = w
                        .c_adv
                        .par_iter()
                        .map(|&v| if v == 0 { E::zero() } else { num(i64::from(v)) })
                        .collect();
                    vec![wb, ae]
                },
                |v| {
                    let a = v[1];
                    if a.is_zero() {
                        E::zero()
                    } else {
                        v[0] * a * (a - E::one())
                    }
                },
            )?;
            (pt, fin, finals.map(|f| f[1]))
        };
        let a_eval = drv.emit_field(|_| a_eval_clear.unwrap())?;
        let w_val = eval_w_bool_at(&tau_bool, &pt_bool);
        checks.assert_mul(
            a_eval.clone(),
            (&a_eval - &Sym::one()).mul_pub(w_val),
            final_bool,
        );
        opener.push_full(pt_bool, a_eval);
    }

    // ========================================================================
    // 3. Leak 3 + 4b: Bind `C_in`, `C_out`, `first`, `R`, Continuity, and `V_in`
    // ========================================================================
    // 3a. Bind `C_in` (Group 0, `vars=13`) to `Sub0[C_IN_LO, C_IN_HI]` at random 11-var point!
    let r_cin_t: Vec<E> = (0..10).map(|_| drv.draw_coin()).collect();
    let r_cin_limb = drv.draw_coin();
    let mut c_in_point = r_cin_t.clone();
    c_in_point.push(r_cin_limb);
    c_in_point.push(E::zero());
    c_in_point.push(E::zero());
    let cin_lo_hi = drive_open_cols(
        drv,
        &mut opener,
        AdvRegion::Sub0,
        &r_cin_t,
        &[s0::C_IN_LO, s0::C_IN_HI],
    )?;
    let mut c_in_claim = cin_lo_hi[0].mul_pub(E::one() - r_cin_limb);
    c_in_claim.add_scaled_assign(&cin_lo_hi[1], r_cin_limb);

    // 3b. Secret `first` (`P - 1`), `resp_m1` (`R - 1`), and `slack = 1023 - (first + R - 1)`
    let mut first_bits = Vec::with_capacity(10);
    for b in 0..10 {
        first_bits.push(drv.emit_field(|w| {
            if ((w.advice.first >> b) & 1) != 0 {
                E::one()
            } else {
                E::zero()
            }
        })?);
    }
    let mut resp_m1_bits = Vec::with_capacity(10);
    for b in 0..10 {
        resp_m1_bits.push(drv.emit_field(|w| {
            let rm1 = w.advice.end - w.advice.first - 1;
            if ((rm1 >> b) & 1) != 0 {
                E::one()
            } else {
                E::zero()
            }
        })?);
    }
    let mut slack_len_bits = Vec::with_capacity(10);
    for b in 0..10 {
        slack_len_bits.push(drv.emit_field(|w| {
            let sl = 1023 - (w.advice.end - 1);
            if ((sl >> b) & 1) != 0 {
                E::one()
            } else {
                E::zero()
            }
        })?);
    }
    let mut len_all_bits = Vec::with_capacity(30);
    len_all_bits.extend_from_slice(&first_bits);
    len_all_bits.extend_from_slice(&resp_m1_bits);
    len_all_bits.extend_from_slice(&slack_len_bits);
    drive_assert_bits_boolean(drv, checks, &len_all_bits)?;
    let first_sym = sym_from_bits(&first_bits);
    let resp_m1_sym = sym_from_bits(&resp_m1_bits);
    let slack_len_sym = sym_from_bits(&slack_len_bits);
    let end_m1_sym = &first_sym + &resp_m1_sym;
    checks.assert_eq(&(&end_m1_sym + &slack_len_sym), &Sym::num(1023));

    // 3c. Polynomial fingerprints at random `x_poly` binding `is_prompt`, `active`, `is_last`,
    //     `C_out` (Group 1), `tok_out_aligned`, and `tok_in_full`!
    let x_poly = drv.draw_coin();
    let (u_x, scale_x) = poly_eval_point(x_poly)?;
    let x_pow_first =
        drive_binary_pow(drv, checks, x_poly, &first_bits, |w| w.advice.first as u64)?;
    let x_pow_rm1 = drive_binary_pow(drv, checks, x_poly, &resp_m1_bits, |w| {
        (w.advice.end - w.advice.first - 1) as u64
    })?;
    let x_pow_r = x_pow_rm1.mul_pub(x_poly);
    let x_pow_first_p1 = x_pow_first.mul_pub(x_poly);
    let x_pow_end_m1 = drv.emit_field(|w| crate::gkr::pow(x_poly, (w.advice.end - 1) as u64))?;
    checks.assert_mul(x_pow_first.clone(), x_pow_rm1, x_pow_end_m1.clone());

    let u_limb = u_limb_coord();
    let mut c_out_point = u_x.clone();
    c_out_point.push(u_limb);
    c_out_point.push(E::zero());
    c_out_point.push(E::zero());
    let c_out_claim = drv.emit_field(|w| {
        eval_token_group_at_limb(&w.req.response, &u_x) * num(LIMB15 + 1).inverse().unwrap()
    })?;
    let p_out_x = c_out_claim.mul_pub(scale(scale_x, LIMB15 + 1));

    // Open ONLY the 6 needed linear combinations of `Sub0` at `u_x` (saves 84 pads!)
    let mut tok_in_spec = spec_oh(s0::V_IN, 16, 1);
    tok_in_spec.extend(spec_oh(s0::U_IN, 32, 16));
    tok_in_spec.extend(spec_oh(s0::S_IN, 16, 512));
    tok_in_spec.extend(spec_oh(s0::Q_IN, 19, 8192));
    let ux_specs = vec![
        tok_in_spec,
        spec_u15(s0::C_IN_LO, 2),
        spec_u15(s0::TOK_OUT_LO, 2),
        spec_col(s0::IS_PROMPT),
        spec_col(s0::ACTIVE),
        spec_col(s0::IS_LAST),
    ];
    let ux_vals = drive_open_combs(drv, &mut opener, AdvRegion::Sub0, &u_x, false, &ux_specs)?;
    let tok_in_ux = &ux_vals[0];
    let c_in_ux = &ux_vals[1];
    let tok_out_ux = &ux_vals[2];
    let is_prompt_ux = &ux_vals[3];
    let active_ux = &ux_vals[4];
    let is_last_ux = &ux_vals[5];

    // (1) (X - 1) * scale_x * is_prompt(u_x) == X^{first + 1} - 1
    checks.assert_eq(
        &is_prompt_ux.mul_pub((x_poly - E::one()) * scale_x),
        &(&x_pow_first_p1 - &Sym::one()),
    );
    // (2) (X - 1) * scale_x * active(u_x) == X^{first} * (X^R - 1)
    checks.assert_mul(
        x_pow_first.clone(),
        &x_pow_r - &Sym::one(),
        active_ux.mul_pub((x_poly - E::one()) * scale_x),
    );
    // (3) scale_x * is_last(u_x) == X^{first + R - 1}
    checks.assert_eq(&is_last_ux.mul_pub(scale_x), &x_pow_end_m1);
    // (4) scale_x * tok_out_aligned(u_x) == X^{first} * P_out(X)
    checks.assert_mul(x_pow_first, p_out_x, tok_out_ux.mul_pub(scale_x));
    // (5) Teacher-forcing continuity:
    //     scale_x * tok_in_full(u_x) == scale_x * c_in(u_x) + X * scale_x * (tok_out(u_x) - last_tok * is_last(u_x))
    let last_tok = drv.emit_field(|w| num(i64::from(*w.req.response.last().unwrap())))?;
    let last_tok_x = drv.emit_field(|w| {
        num(i64::from(*w.req.response.last().unwrap()))
            * crate::gkr::pow(x_poly, (w.advice.end - 1) as u64)
    })?;
    checks.assert_mul(last_tok.clone(), x_pow_end_m1, last_tok_x.clone());
    let mut expected_tok_in_x = c_in_ux.mul_pub(scale_x);
    expected_tok_in_x.add_scaled_assign(tok_out_ux, x_poly * scale_x);
    expected_tok_in_x.add_scaled_assign(&last_tok_x, -x_poly);
    checks.assert_eq(&tok_in_ux.mul_pub(scale_x), &expected_tok_in_x);

    // 3d. Batched `Sub0` row-local linear + quadratic checks (zero-outside `c_in`, `tok_out`,
    //     `last_tok`, `tok_in < V`, one-hot sums == 1, AND ALL `Screen` bounds on `Sub0`!):
    //     First: zero-pad Schwartz-Zippel linear checks at one random point `r_s0_lin in E^10` (0 pads, 0 rounds!).
    {
        let r_lin: Vec<E> = (0..10).map(|_| drv.draw_coin()).collect();
        let mut lc = LinearCheckBatcher::new();
        // 4 one-hot sums == 1 everywhere on Sub0
        for (lo, hi) in [(0, 16), (16, 48), (48, 64), (64, 83)] {
            let a = drv.draw_coin();
            lc.add_spec(a, &spec_sum(lo, hi), E::one());
            lc.add_rhs_const(a, E::one());
        }
        // step_u16 - active == B_STEP_M1
        {
            let a = drv.draw_coin();
            lc.add_term(a, s0::STEP_U16, E::one());
            lc.add_term(a, s0::ACTIVE, -E::one());
            lc.add_spec(a, &spec_bits(s0::B_STEP_M1, 8), -E::one());
        }
        // sc_e == B_SC_E
        {
            let a = drv.draw_coin();
            lc.add_term(a, s0::SC_E, E::one());
            lc.add_spec(a, &spec_bits(s0::B_SC_E, 5), -E::one());
        }
        // 26*active - sc_e == B_SC_E_SLACK
        {
            let a = drv.draw_coin();
            lc.add_term(a, s0::ACTIVE, num(26));
            lc.add_term(a, s0::SC_E, -E::one());
            lc.add_spec(a, &spec_bits(s0::B_SC_E_SLACK, 5), -E::one());
        }
        // norm, norm_slack, err, err_slack, cut_rem, cut_rem_slack, cap_rem == bit-planes
        for (col0, n_l, b0, n_b) in [
            (s0::NORM_LO, 2, s0::B_NORM, 30),
            (s0::NORM_SLACK_LO, 2, s0::B_NORM_SLACK, 30),
            (s0::ERR_0, 4, s0::B_ERR, 52),
            (s0::ERR_SLACK_0, 4, s0::B_ERR_SLACK, 52),
            (s0::CUT_REM_LO, 2, s0::B_CUT_REM, 21),
            (s0::CUT_REM_SLACK_LO, 2, s0::B_CUT_REM_SLACK, 21),
            (s0::CAP_CHECK_REM_LO, 2, s0::B_CAP_REM, 21),
        ] {
            let a = drv.draw_coin();
            lc.add_spec(a, &spec_u15(col0, n_l), E::one());
            lc.add_spec(a, &spec_bits(b0, n_b), -E::one());
        }
        // sc_cap == B_SC_CAP, 32767 - sc_cap == B_SC_CAP_SLACK, win_rnd_lo == B_WIN_RND_LO, cut_div_lo == B_CUT_DIV_LO
        {
            let a = drv.draw_coin();
            lc.add_term(a, s0::SC_CAP, E::one());
            lc.add_spec(a, &spec_bits(s0::B_SC_CAP, 15), -E::one());
        }
        {
            let a = drv.draw_coin();
            lc.add_term(a, s0::SC_CAP, E::one());
            lc.add_spec(a, &spec_bits(s0::B_SC_CAP_SLACK, 15), E::one());
            lc.add_rhs_const(a, num(32767));
        }
        {
            let a = drv.draw_coin();
            lc.add_term(a, s0::WIN_RND_LO, E::one());
            lc.add_spec(a, &spec_bits(s0::B_WIN_RND_LO, 15), -E::one());
        }
        {
            let a = drv.draw_coin();
            lc.add_term(a, s0::CUT_DIV_LO, E::one());
            lc.add_spec(a, &spec_bits(s0::B_CUT_DIV_LO, 15), -E::one());
        }
        // cut_rem + cut_rem_slack == 8192*step_u16 - active
        {
            let a = drv.draw_coin();
            lc.add_spec(a, &spec_u15(s0::CUT_REM_LO, 2), E::one());
            lc.add_spec(a, &spec_u15(s0::CUT_REM_SLACK_LO, 2), E::one());
            lc.add_term(a, s0::STEP_U16, num(-8192));
            lc.add_term(a, s0::ACTIVE, E::one());
        }
        // cap_rem + cap_rem_slack == 8192*step_u16 - active
        {
            let a = drv.draw_coin();
            lc.add_spec(a, &spec_u15(s0::CAP_CHECK_REM_LO, 2), E::one());
            lc.add_spec(a, &spec_bits(s0::B_CAP_REM_SLACK, 21), E::one());
            lc.add_term(a, s0::STEP_U16, num(-8192));
            lc.add_term(a, s0::ACTIVE, E::one());
        }
        lc.finish(&mut opener, AdvRegion::Sub0, r_lin);
    }

    // Second: ONE batched 10-round degree-4 `eq`-sumcheck on `Sub0` for ALL nonlinear
    // row-local identities (zero-outside `c_in`, `tok_out`, `last_tok`, `tok_in < V`,
    // `cut == cut_div * step + cut_rem`, `norm + norm_slack == cap^2`, `err + err_slack == (step*e)^2`,
    // and `cap_q * step + cap_rem == active * (4294967295 - 517540608)`)!
    {
        let tau_s0: Vec<E> = (0..10).map(|_| drv.draw_coin()).collect();
        let beta: Vec<E> = (0..12).map(|_| drv.draw_coin()).collect();
        let last_tok_clear = drv
            .witness()
            .map(|w| num(i64::from(*w.req.response.last().unwrap())));
        let (pt_s0, fin_s0, finals) = drive_sumcheck(
            drv,
            10,
            5,
            Sym::zero(),
            |w| {
                let c = w.c_adv;
                let eq_t = eq(&tau_s0);
                let is_p = extract_sub_col_e(c, AdvRegion::Sub0, s0::IS_PROMPT);
                let act = extract_sub_col_e(c, AdvRegion::Sub0, s0::ACTIVE);
                let isl = extract_sub_col_e(c, AdvRegion::Sub0, s0::IS_LAST);
                let cin_lo = extract_sub_col_e(c, AdvRegion::Sub0, s0::C_IN_LO);
                let cin_hi = extract_sub_col_e(c, AdvRegion::Sub0, s0::C_IN_HI);
                let tout_lo = extract_sub_col_e(c, AdvRegion::Sub0, s0::TOK_OUT_LO);
                let tout_hi = extract_sub_col_e(c, AdvRegion::Sub0, s0::TOK_OUT_HI);
                let q18 = extract_sub_col_e(c, AdvRegion::Sub0, s0::Q_IN + 18);
                let s8 = extract_sub_col_e(c, AdvRegion::Sub0, s0::S_IN + 8);
                let mut s_hi9 = vec![E::zero(); T];
                for k in 9..16 {
                    let col = extract_sub_col_e(c, AdvRegion::Sub0, s0::S_IN + k);
                    for t in 0..T {
                        s_hi9[t] += col[t];
                    }
                }
                let mut u_hi24 = vec![E::zero(); T];
                for k in 24..32 {
                    let col = extract_sub_col_e(c, AdvRegion::Sub0, s0::U_IN + k);
                    for t in 0..T {
                        u_hi24[t] += col[t];
                    }
                }
                let step = extract_sub_col_e(c, AdvRegion::Sub0, s0::STEP_U16)
                    .into_iter()
                    .map(|x| scale(x, 8192))
                    .collect();
                let sc_e = extract_sub_col_e(c, AdvRegion::Sub0, s0::SC_E);
                let norm = col_u15_e(c, AdvRegion::Sub0, s0::NORM_LO, 2);
                let norm_sl = col_u15_e(c, AdvRegion::Sub0, s0::NORM_SLACK_LO, 2);
                let sc_cap = extract_sub_col_e(c, AdvRegion::Sub0, s0::SC_CAP);
                let err = col_u15_e(c, AdvRegion::Sub0, s0::ERR_0, 4);
                let err_sl = col_u15_e(c, AdvRegion::Sub0, s0::ERR_SLACK_0, 4);
                let win_rnd = col_u15_e(c, AdvRegion::Sub0, s0::WIN_RND_LO, 2);
                let cut_div = col_u15_e(c, AdvRegion::Sub0, s0::CUT_DIV_LO, 2);
                let cut_rem = col_u15_e(c, AdvRegion::Sub0, s0::CUT_REM_LO, 2);
                // cap_q_full = sc_cap + clamped * cap_q_diff - (1 - clamped) * 0 (wait: if !clamped, cap_q == sc_cap!)
                let clamped = extract_sub_col_e(c, AdvRegion::Sub0, s0::CAP_IS_CLAMPED);
                let mut cap_q_diff = vec![E::zero(); T];
                for b in 0..19 {
                    let col = extract_sub_col_e(c, AdvRegion::Sub0, s0::B_CAP_Q_DIFF + b);
                    let pw = num(1i64 << b);
                    for t in 0..T {
                        cap_q_diff[t] += col[t] * pw;
                    }
                }
                let cap_rem = col_u15_e(c, AdvRegion::Sub0, s0::CAP_CHECK_REM_LO, 2);
                vec![
                    eq_t, is_p, act, isl, cin_lo, cin_hi, tout_lo, tout_hi, q18, s8, s_hi9, u_hi24,
                    step, sc_e, norm, norm_sl, sc_cap, err, err_sl, win_rnd, cut_div, cut_rem,
                    clamped, cap_q_diff, cap_rem,
                ]
            },
            |v| {
                let lt = last_tok_clear.unwrap();
                let (eq_t, is_p, act, isl) = (v[0], v[1], v[2], v[3]);
                let (cin_lo, cin_hi, tout_lo, tout_hi) = (v[4], v[5], v[6], v[7]);
                let (q18, s8, s_hi9, u_hi24) = (v[8], v[9], v[10], v[11]);
                let (step, sc_e, norm, norm_sl, sc_cap) = (v[12], v[13], v[14], v[15], v[16]);
                let (err, err_sl, win_rnd, cut_div, cut_rem) = (v[17], v[18], v[19], v[20], v[21]);
                let (clamped, cap_q_diff, cap_rem) = (v[22], v[23], v[24]);
                let tout = tout_lo + scale(tout_hi, LIMB15);
                let cut = scale(win_rnd, UNIT) - act * num(ROUND_BIAS + 1);
                let cap_q_full = sc_cap + clamped * cap_q_diff;
                let step_e = step * sc_e;
                let num_cap = num(4294967295i64 - 517540608i64);
                let mut sum = beta[0] * (E::one() - is_p) * cin_lo
                    + beta[1] * (E::one() - is_p) * cin_hi
                    + beta[2] * (E::one() - act) * tout_lo
                    + beta[3] * (E::one() - act) * tout_hi
                    + beta[4] * isl * (tout - lt)
                    + beta[5] * q18 * s_hi9
                    + beta[6] * q18 * s8 * u_hi24
                    + beta[7] * (cut_div * step + cut_rem - cut)
                    + beta[8] * (norm + norm_sl - sc_cap * sc_cap)
                    + beta[9] * (err + err_sl - step_e * step_e)
                    + beta[10] * (cap_q_full * step + cap_rem - act * num_cap)
                    + beta[11] * clamped * (sc_cap - num(32767));
                sum *= eq_t;
                sum
            },
        )?;
        // Open ONLY the 24 logical linear combinations of Sub0 at `pt_s0` (saves 43 pads!)
        let s0_specs = vec![
            spec_col(s0::IS_PROMPT),
            spec_col(s0::ACTIVE),
            spec_col(s0::IS_LAST),
            spec_col(s0::C_IN_LO),
            spec_col(s0::C_IN_HI),
            spec_col(s0::TOK_OUT_LO),
            spec_col(s0::TOK_OUT_HI),
            spec_col(s0::Q_IN + 18),
            spec_col(s0::S_IN + 8),
            spec_col(s0::STEP_U16),
            spec_col(s0::SC_E),
            spec_u15(s0::NORM_LO, 2),
            spec_u15(s0::NORM_SLACK_LO, 2),
            spec_col(s0::SC_CAP),
            spec_u15(s0::ERR_0, 4),
            spec_u15(s0::ERR_SLACK_0, 4),
            spec_u15(s0::WIN_RND_LO, 2),
            spec_u15(s0::CUT_DIV_LO, 2),
            spec_u15(s0::CUT_REM_LO, 2),
            spec_col(s0::CAP_IS_CLAMPED),
            spec_u15(s0::CAP_CHECK_REM_LO, 2),
            spec_sum(s0::S_IN + 9, s0::S_IN + 16),
            spec_sum(s0::U_IN + 24, s0::U_IN + 32),
            spec_bits(s0::B_CAP_Q_DIFF, 19),
        ];
        let sv = drive_open_combs(drv, &mut opener, AdvRegion::Sub0, &pt_s0, false, &s0_specs)?;
        let eq_v = eq_at(&tau_s0, &pt_s0);
        let (is_p, act, isl) = (&sv[0], &sv[1], &sv[2]);
        let (cin_lo, cin_hi, tout_lo, tout_hi) = (&sv[3], &sv[4], &sv[5], &sv[6]);
        let (q18, s8) = (&sv[7], &sv[8]);
        let step = sv[9].scale_i64(8192);
        let sc_e = &sv[10];
        let norm = sv[11].clone();
        let norm_sl = sv[12].clone();
        let sc_cap = &sv[13];
        let err = sv[14].clone();
        let err_sl = sv[15].clone();
        let win_rnd = sv[16].clone();
        let cut_div = sv[17].clone();
        let cut_rem = sv[18].clone();
        let clamped = &sv[19];
        let cap_rem = sv[20].clone();
        let s_hi9 = sv[21].clone();
        let u_hi24 = sv[22].clone();
        let cap_q_diff = sv[23].clone();

        // Helper intermediate products for degree-3 terms (`q18*s8`, `step*sc_e`, `clamped*cap_q_diff`)
        let q18_s8 =
            drv.emit_field(|_| finals.as_ref().unwrap()[8] * finals.as_ref().unwrap()[9])?;
        checks.assert_mul(q18.clone(), s8.clone(), q18_s8.clone());
        let step_e =
            drv.emit_field(|_| finals.as_ref().unwrap()[12] * finals.as_ref().unwrap()[13])?;
        checks.assert_mul(sc_e.clone(), step.clone(), step_e.clone());
        let cap_q_extra =
            drv.emit_field(|_| finals.as_ref().unwrap()[22] * finals.as_ref().unwrap()[23])?;
        checks.assert_mul(clamped.clone(), cap_q_diff, cap_q_extra.clone());
        let cap_q_full = sc_cap + &cap_q_extra;

        let tout = sym_from_u15_limbs(&sv[5..7]);
        let mut cut = win_rnd.scale_i64(UNIT);
        cut.add_scaled_assign(act, num(-(ROUND_BIAS + 1)));

        let mut linear_part = Sym::zero();
        linear_part.add_scaled_assign(&(&cut_rem - &cut), eq_v * beta[7]);
        linear_part.add_scaled_assign(&(&norm + &norm_sl), eq_v * beta[8]);
        linear_part.add_scaled_assign(&(&err + &err_sl), eq_v * beta[9]);
        let mut cap_lin = cap_rem;
        cap_lin.add_scaled_assign(act, num(-(4294967295i64 - 517540608i64)));
        linear_part.add_scaled_assign(&cap_lin, eq_v * beta[10]);

        let mut pairs = Vec::with_capacity(12);
        let one_m_isp = &Sym::one() - is_p;
        let one_m_act = &Sym::one() - act;
        pairs.push((cin_lo.clone(), one_m_isp.mul_pub(eq_v * beta[0])));
        pairs.push((cin_hi.clone(), one_m_isp.mul_pub(eq_v * beta[1])));
        pairs.push((tout_lo.clone(), one_m_act.mul_pub(eq_v * beta[2])));
        pairs.push((tout_hi.clone(), one_m_act.mul_pub(eq_v * beta[3])));
        pairs.push((isl.clone(), (&tout - &last_tok).mul_pub(eq_v * beta[4])));
        pairs.push((q18.clone(), s_hi9.mul_pub(eq_v * beta[5])));
        pairs.push((q18_s8, u_hi24.mul_pub(eq_v * beta[6])));
        pairs.push((sv[9].clone(), cut_div.mul_pub(scale(eq_v * beta[7], 8192))));
        pairs.push((sc_cap.clone(), sc_cap.mul_pub(-(eq_v * beta[8]))));
        pairs.push((step_e.clone(), step_e.mul_pub(-(eq_v * beta[9]))));
        pairs.push((
            sv[9].clone(),
            cap_q_full.mul_pub(scale(eq_v * beta[10], 8192)),
        ));
        pairs.push((
            clamped.clone(),
            (sc_cap - &Sym::num(32767)).mul_pub(eq_v * beta[11]),
        ));
        drive_folded_dot(drv, checks, pairs, &fin_s0 - &linear_part)?;
    }

    // 3e. Exact `V_in` (`matrix.rs` real `weights.bin` embedding binding!) via 10-round degree-5 sumcheck!
    let v_in = drv.emit_field(|w| w.clear_terms.v_in)?;
    {
        let eq_row_lo = eq(&ctx.mat_row_pt[..4]); // 16
        let eq_row_hi = eq(&ctx.mat_row_pt[4..9]); // 32
        let h_in = compute_emb_hi_table(&ctx.mat_high, &ctx.mat_prefix);
        let w_in_vec: Vec<E> = (0..T)
            .map(|t| scale(-ctx.o_eta * ctx.p_suffix0 * ctx.p_time[t], 1 << 28))
            .collect();
        let (pt_vin, fin_vin, finals) = drive_sumcheck(
            drv,
            10,
            5,
            v_in.clone(),
            |w| {
                let c = w.c_adv;
                let mut a_lo = vec![E::zero(); T];
                let mut a_hi = vec![E::zero(); T];
                for v in 0..16 {
                    let col = extract_sub_col_e(c, AdvRegion::Sub0, s0::V_IN + v);
                    for t in 0..T {
                        a_lo[t] += col[t] * eq_row_lo[v];
                    }
                }
                for u in 0..32 {
                    let col = extract_sub_col_e(c, AdvRegion::Sub0, s0::U_IN + u);
                    for t in 0..T {
                        a_hi[t] += col[t] * eq_row_hi[u];
                    }
                }
                // `Q_in[0..19]` and `L_q[0..19]` (linear in `S_in[0..16]`!)
                let s_cols: Vec<Vec<E>> = (0..16)
                    .map(|k| extract_sub_col_e(c, AdvRegion::Sub0, s0::S_IN + k))
                    .collect();
                let mut polys = Vec::with_capacity(3 + 38);
                polys.push(w_in_vec.clone());
                polys.push(a_lo);
                polys.push(a_hi);
                for q in 0..19 {
                    polys.push(extract_sub_col_e(c, AdvRegion::Sub0, s0::Q_IN + q));
                }
                for q in 0..19 {
                    let mut lq = vec![E::zero(); T];
                    for k in 0..16 {
                        let hk = h_in[16 * q + k];
                        if !hk.is_zero() {
                            for t in 0..T {
                                lq[t] += hk * s_cols[k][t];
                            }
                        }
                    }
                    polys.push(lq);
                }
                polys
            },
            |v| {
                let mut h_acc = E::zero();
                for q in 0..19 {
                    h_acc += v[3 + q] * v[22 + q];
                }
                v[0] * v[1] * v[2] * h_acc
            },
        )?;
        let oh_cols: Vec<usize> = (0..83).collect();
        let oh = drive_open_cols(drv, &mut opener, AdvRegion::Sub0, &pt_vin, &oh_cols)?;
        let mut a_lo_sym = Sym::zero();
        for v in 0..16 {
            a_lo_sym.add_scaled_assign(&oh[v], eq_row_lo[v]);
        }
        let mut a_hi_sym = Sym::zero();
        for u in 0..32 {
            a_hi_sym.add_scaled_assign(&oh[16 + u], eq_row_hi[u]);
        }
        let a_prod =
            drv.emit_field(|_| finals.as_ref().unwrap()[1] * finals.as_ref().unwrap()[2])?;
        checks.assert_mul(a_lo_sym, a_hi_sym, a_prod.clone());
        let h_val = drv.emit_field(|_| {
            let f = finals.as_ref().unwrap();
            (0..19).fold(E::zero(), |acc, q| acc + f[3 + q] * f[22 + q])
        })?;
        let mut h_pairs = Vec::with_capacity(19);
        for q in 0..19 {
            let mut lq = Sym::zero();
            for k in 0..16 {
                lq.add_scaled_assign(&oh[48 + k], h_in[16 * q + k]);
            }
            h_pairs.push((oh[64 + q].clone(), lq));
        }
        drive_folded_dot(drv, checks, h_pairs, h_val.clone())?;
        let w_at = dot(&w_in_vec, &eq(&pt_vin));
        checks.assert_mul(a_prod, h_val.mul_pub(w_at), fin_vin);
    }

    // ========================================================================
    // 4. Leak 4 (`a.screens` + greedy shortlist on `Sub0` & `Sub1`)
    // ========================================================================
    let s_err = drv.emit_field(|w| w.clear_terms.s_err)?;
    let s_screen_goal = drv.emit_field(|w| w.clear_terms.s_screen_goal)?;
    let dot_gain = drv.emit_field(|w| w.clear_terms.dot_gain)?;
    let dot_query = drv.emit_field(|w| w.clear_terms.dot_query)?;
    let dot_etime = drv.emit_field(|w| w.clear_terms.dot_etime)?;

    // 4a. ONE batched 10-round degree-5 sumcheck on `Sub0` proving ALL FIVE per-token
    //     screen scalars (`s_err`, `s_screen_goal`, `dot_gain`, `dot_query`, `dot_etime`)!
    {
        let bg: [E; 5] = std::array::from_fn(|_| drv.draw_coin());
        let mut goal = s_err.mul_pub(bg[0]);
        goal.add_scaled_assign(&s_screen_goal, bg[1]);
        goal.add_scaled_assign(&dot_gain, bg[2]);
        goal.add_scaled_assign(&dot_query, bg[3]);
        goal.add_scaled_assign(&dot_etime, bg[4]);

        let p_err_w: Vec<E> = (0..T).map(|t| ctx.sc_row[t] * ctx.sc_u).collect();
        let p_tm: Vec<E> = (0..T).map(|t| -ctx.w_time1[t]).collect();
        let p_gain: Vec<E> = (0..T)
            .map(|t| {
                let b = ctx.sc_u * ctx.sc_row[t] * ctx.sc_rho[1];
                ctx.sc_weights[t] * (ctx.sc_rho[0] + b) * ctx.lin_time[t]
            })
            .collect();
        let p_q0: Vec<E> = (0..T)
            .map(|t| {
                let b = ctx.sc_u * ctx.sc_row[t] * ctx.sc_rho[1];
                ctx.sc_weights[t] * (ctx.sc_rho[0] * ctx.sc_z - b * ctx.sc_z) * ctx.lin_time[t]
            })
            .collect();
        let p_q1: Vec<E> = (0..T)
            .map(|t| {
                let b = ctx.sc_u * ctx.sc_row[t] * ctx.sc_rho[1];
                scale(-ctx.sc_weights[t] * b * ctx.lin_time[t], 2 * 8192)
            })
            .collect();
        let p_etm: Vec<E> = (0..T).map(|t| -ctx.w_time1[t] * ctx.lin_time[t]).collect();

        let (pt_sc0, fin_sc0, finals) = drive_sumcheck(
            drv,
            10,
            5,
            goal,
            |w| {
                let c = w.c_adv;
                vec![
                    p_err_w.clone(),
                    p_tm.clone(),
                    p_gain.clone(),
                    p_q0.clone(),
                    p_q1.clone(),
                    p_etm.clone(),
                    extract_sub_col_e(c, AdvRegion::Sub0, s0::ACTIVE),
                    extract_sub_col_e(c, AdvRegion::Sub0, s0::STEP_U16),
                    col_u15_e(c, AdvRegion::Sub0, s0::NORM_LO, 2),
                    col_u15_e(c, AdvRegion::Sub0, s0::ERR_0, 4),
                    col_u15_e(c, AdvRegion::Sub0, s0::CUT_DIV_LO, 2),
                    extract_sub_col_e(c, AdvRegion::Sub0, s0::SC_E),
                ]
            },
            |v| {
                let (act, step_u, norm, err, cut_div, sc_e) =
                    (v[6], v[7], v[8], v[9], v[10], v[11]);
                let b_sc = ctx.sc_z + scale(step_u, 8192);
                bg[0] * act * v[0] * (err - b_sc * b_sc * norm)
                    + bg[1] * act * v[1] * (ctx.sc_mass * cut_div - ctx.sc_cost * sc_e)
                    + bg[2] * act * v[2]
                    + bg[3] * act * (v[3] + v[4] * step_u)
                    + bg[4] * act * v[5]
            },
        )?;
        let cols = [
            s0::ACTIVE,
            s0::STEP_U16,
            s0::NORM_LO,
            s0::NORM_HI,
            s0::ERR_0,
            s0::ERR_0 + 1,
            s0::ERR_0 + 2,
            s0::ERR_0 + 3,
            s0::CUT_DIV_LO,
            s0::CUT_DIV_HI,
            s0::SC_E,
        ];
        let sv = drive_open_cols(drv, &mut opener, AdvRegion::Sub0, &pt_sc0, &cols)?;
        let eq_p = eq(&pt_sc0);
        let (w_err, w_tm, w_g, w_q0, w_q1, w_etm) = (
            dot(&p_err_w, &eq_p),
            dot(&p_tm, &eq_p),
            dot(&p_gain, &eq_p),
            dot(&p_q0, &eq_p),
            dot(&p_q1, &eq_p),
            dot(&p_etm, &eq_p),
        );
        let act = &sv[0];
        let step_u = &sv[1];
        let norm = sym_from_u15_limbs(&sv[2..4]);
        let err = sym_from_u15_limbs(&sv[4..8]);
        let cut_div = sym_from_u15_limbs(&sv[8..10]);
        let sc_e = &sv[10];
        let b_sc = step_u.scale_i64(8192) + Sym::constant(ctx.sc_z);
        let b_sc_sq = drv.emit_field(|_| {
            let b = ctx.sc_z + scale(finals.as_ref().unwrap()[7], 8192);
            b * b
        })?;
        checks.assert_mul(b_sc.clone(), b_sc, b_sc_sq.clone());
        let b2_norm = drv.emit_field(|_| {
            let f = finals.as_ref().unwrap();
            let b = ctx.sc_z + scale(f[7], 8192);
            b * b * f[8]
        })?;
        checks.assert_mul(b_sc_sq, norm, b2_norm.clone());
        let mut act_partner = (&err - &b2_norm).mul_pub(bg[0] * w_err);
        act_partner.add_scaled_assign(&cut_div, bg[1] * w_tm * ctx.sc_mass);
        act_partner.add_scaled_assign(sc_e, -(bg[1] * w_tm * ctx.sc_cost));
        act_partner += Sym::constant(bg[2] * w_g + bg[3] * w_q0 + bg[4] * w_etm);
        act_partner.add_scaled_assign(step_u, bg[3] * w_q1);
        checks.assert_mul(act.clone(), act_partner, fin_sc0);
    }

    // 4b. `Sub1` shortlist sums (`s_score`, `s_listed`, `v_exact`) + greedy & ordering checks!
    let s_score = drv.emit_field(|w| w.clear_terms.s_score)?;
    let s_listed = drv.emit_field(|w| w.clear_terms.s_listed)?;
    let v_exact = drv.emit_field(|w| w.clear_terms.v_exact)?;
    {
        // (i) `s_score = sum_{cur=0..4095} live[cur] * tag(cur) * score[cur]` (12 rounds, deg 3)
        let tag_vec: Vec<E> = (0..S_CAP).map(|cur| ctx.sc_tag(cur)).collect();
        let (pt_sc, fin_sc, _) = drive_sumcheck(
            drv,
            12,
            3,
            s_score.clone(),
            |w| {
                vec![
                    tag_vec.clone(),
                    extract_sub_col_e(w.c_adv, AdvRegion::Sub1, s1::LIVE),
                    col_u15_e(w.c_adv, AdvRegion::Sub1, s1::SCORE_0, 3),
                ]
            },
            |v| v[0] * v[1] * v[2],
        )?;
        let sv = drive_open_cols(
            drv,
            &mut opener,
            AdvRegion::Sub1,
            &pt_sc,
            &[s1::LIVE, s1::SCORE_0, s1::SCORE_0 + 1, s1::SCORE_0 + 2],
        )?;
        let t_at = dot(&tag_vec, &eq(&pt_sc));
        let score = sym_from_u15_limbs(&sv[1..4]);
        checks.assert_mul(sv[0].clone(), score.mul_pub(t_at), fin_sc);

        // (ii) `s_listed = RAD * sum_{cur} (-w_time1[t_cur]) * coarse(id_cur)` (12 rounds, deg 6)
        let eq_end1_lo = eq(&ctx.w_end1_col_pt[..4]);
        let eq_end1_hi = eq(&ctx.w_end1_col_pt[4..9]);
        let mut out_plane = [E::zero(); 304];
        out_plane[..EMB].copy_from_slice(&ctx.w_plane[OUT..(EMB + OUT)]);
        let (pt_ls, fin_ls, finals_ls) = drive_sumcheck(
            drv,
            12,
            6,
            s_listed.clone(),
            |w| {
                let c = w.c_adv;
                let t_lo: Vec<Vec<E>> = (0..32)
                    .map(|b| extract_sub_col_e(c, AdvRegion::Sub1, s1::T_LO + b))
                    .collect();
                let mut a_lo = vec![E::zero(); S_CAP];
                let mut a_hi = vec![E::zero(); S_CAP];
                for v in 0..16 {
                    let col = extract_sub_col_e(c, AdvRegion::Sub1, s1::ID_V + v);
                    for i in 0..S_CAP {
                        a_lo[i] += col[i] * eq_end1_lo[v];
                    }
                }
                for u in 0..32 {
                    let col = extract_sub_col_e(c, AdvRegion::Sub1, s1::ID_U + u);
                    for i in 0..S_CAP {
                        a_hi[i] += col[i] * eq_end1_hi[u];
                    }
                }
                let id_s: Vec<Vec<E>> = (0..16)
                    .map(|k| extract_sub_col_e(c, AdvRegion::Sub1, s1::ID_S + k))
                    .collect();
                let mut polys = Vec::with_capacity(2 + 64 + 38);
                polys.push(a_lo);
                polys.push(a_hi);
                for a in 0..32 {
                    polys.push(extract_sub_col_e(c, AdvRegion::Sub1, s1::T_HI + a));
                }
                for a in 0..32 {
                    let mut lt = vec![E::zero(); S_CAP];
                    for b in 0..32 {
                        let wt = scale(-ctx.w_time1[32 * a + b], RAD);
                        for i in 0..S_CAP {
                            lt[i] += wt * t_lo[b][i];
                        }
                    }
                    polys.push(lt);
                }
                for q in 0..19 {
                    polys.push(extract_sub_col_e(c, AdvRegion::Sub1, s1::ID_Q + q));
                }
                for q in 0..19 {
                    let mut lq = vec![E::zero(); S_CAP];
                    for k in 0..16 {
                        let hk = out_plane[16 * q + k];
                        if !hk.is_zero() {
                            for i in 0..S_CAP {
                                lq[i] += hk * id_s[k][i];
                            }
                        }
                    }
                    polys.push(lq);
                }
                polys
            },
            |v| {
                if v[0].is_zero() || v[1].is_zero() {
                    return E::zero();
                }
                let mut wt = E::zero();
                for a in 0..32 {
                    if !v[2 + a].is_zero() {
                        wt += v[2 + a] * v[34 + a];
                    }
                }
                if wt.is_zero() {
                    return E::zero();
                }
                let mut wh = E::zero();
                for q in 0..19 {
                    if !v[66 + q].is_zero() {
                        wh += v[66 + q] * v[85 + q];
                    }
                }
                v[0] * v[1] * wt * wh
            },
        )?;
        let oh1_cols: Vec<usize> = (s1::T_LO..s1::ID_Q + 19).collect();
        let sv = drive_open_cols(drv, &mut opener, AdvRegion::Sub1, &pt_ls, &oh1_cols)?;
        let mut alo_s = Sym::zero();
        for v in 0..16 {
            alo_s.add_scaled_assign(&sv[64 + v], eq_end1_lo[v]);
        }
        let mut ahi_s = Sym::zero();
        for u in 0..32 {
            ahi_s.add_scaled_assign(&sv[80 + u], eq_end1_hi[u]);
        }
        let a_pr =
            drv.emit_field(|_| finals_ls.as_ref().unwrap()[0] * finals_ls.as_ref().unwrap()[1])?;
        checks.assert_mul(alo_s, ahi_s, a_pr.clone());
        let wt_val = drv.emit_field(|_| {
            let f = finals_ls.as_ref().unwrap();
            (0..32).fold(E::zero(), |acc, a| acc + f[2 + a] * f[34 + a])
        })?;
        let mut wt_pairs = Vec::with_capacity(32);
        for a in 0..32 {
            let mut lt = Sym::zero();
            for b in 0..32 {
                lt.add_scaled_assign(&sv[b], scale(-ctx.w_time1[32 * a + b], RAD));
            }
            wt_pairs.push((sv[32 + a].clone(), lt));
        }
        drive_folded_dot(drv, checks, wt_pairs, wt_val.clone())?;
        let wh_val = drv.emit_field(|_| {
            let f = finals_ls.as_ref().unwrap();
            (0..19).fold(E::zero(), |acc, q| acc + f[66 + q] * f[85 + q])
        })?;
        let mut wh_pairs = Vec::with_capacity(19);
        for q in 0..19 {
            let mut lq = Sym::zero();
            for k in 0..16 {
                lq.add_scaled_assign(&sv[112 + k], out_plane[16 * q + k]);
            }
            wh_pairs.push((sv[128 + q].clone(), lq));
        }
        drive_folded_dot(drv, checks, wh_pairs, wh_val.clone())?;
        let awt = drv.emit_field(|_| {
            let f = finals_ls.as_ref().unwrap();
            let wt = (0..32).fold(E::zero(), |acc, a| acc + f[2 + a] * f[34 + a]);
            f[0] * f[1] * wt
        })?;
        checks.assert_mul(a_pr, wt_val, awt.clone());
        checks.assert_mul(awt, wh_val, fin_ls);

        // (iii) `v_exact = sum_{cur} (tag(cur)*rho[1]) * weights[t_cur] * ar[id%512] * H_ex[id/512]`
        //       (12 rounds, deg 7 -> absorb `tag(cur)*rho[1]` into `a_lo`? Yes! `a_lo_scaled = tag*rho1 * a_lo`
        //        is degree 2, wait: `tag(cur)` is degree 1, so total degree is 1+2+2+2 = 7! Let's check:
        //        `lagrange_nodes_weights` supports up to `d = 8`! `7 * 12 = 84` masked fields!)
        let eq_row_lo = eq(&ctx.mat_row_pt[..4]);
        let eq_row_hi = eq(&ctx.mat_row_pt[4..9]);
        let h_ex = compute_emb_hi_table(&ctx.mat_high, &ctx.mat_exact);
        let tag_rho_vec: Vec<E> = (0..S_CAP)
            .map(|cur| ctx.sc_tag(cur) * ctx.sc_rho[1])
            .collect();
        let (pt_ex, fin_ex, finals_ex) = drive_sumcheck(
            drv,
            12,
            7,
            v_exact.clone(),
            |w| {
                let c = w.c_adv;
                let t_lo: Vec<Vec<E>> = (0..32)
                    .map(|b| extract_sub_col_e(c, AdvRegion::Sub1, s1::T_LO + b))
                    .collect();
                let mut a_lo = vec![E::zero(); S_CAP];
                let mut a_hi = vec![E::zero(); S_CAP];
                for v in 0..16 {
                    let col = extract_sub_col_e(c, AdvRegion::Sub1, s1::ID_V + v);
                    for i in 0..S_CAP {
                        a_lo[i] += col[i] * eq_row_lo[v];
                    }
                }
                for u in 0..32 {
                    let col = extract_sub_col_e(c, AdvRegion::Sub1, s1::ID_U + u);
                    for i in 0..S_CAP {
                        a_hi[i] += col[i] * eq_row_hi[u];
                    }
                }
                let id_s: Vec<Vec<E>> = (0..16)
                    .map(|k| extract_sub_col_e(c, AdvRegion::Sub1, s1::ID_S + k))
                    .collect();
                let mut polys = Vec::with_capacity(3 + 64 + 38);
                polys.push(tag_rho_vec.clone());
                polys.push(a_lo);
                polys.push(a_hi);
                for a in 0..32 {
                    polys.push(extract_sub_col_e(c, AdvRegion::Sub1, s1::T_HI + a));
                }
                for a in 0..32 {
                    let mut lt = vec![E::zero(); S_CAP];
                    for b in 0..32 {
                        let wt = ctx.sc_weights[32 * a + b];
                        for i in 0..S_CAP {
                            lt[i] += wt * t_lo[b][i];
                        }
                    }
                    polys.push(lt);
                }
                for q in 0..19 {
                    polys.push(extract_sub_col_e(c, AdvRegion::Sub1, s1::ID_Q + q));
                }
                for q in 0..19 {
                    let mut lq = vec![E::zero(); S_CAP];
                    for k in 0..16 {
                        let hk = h_ex[16 * q + k];
                        if !hk.is_zero() {
                            for i in 0..S_CAP {
                                lq[i] += hk * id_s[k][i];
                            }
                        }
                    }
                    polys.push(lq);
                }
                polys
            },
            |v| {
                if v[0].is_zero() || v[1].is_zero() || v[2].is_zero() {
                    return E::zero();
                }
                let mut wt = E::zero();
                for a in 0..32 {
                    if !v[3 + a].is_zero() {
                        wt += v[3 + a] * v[35 + a];
                    }
                }
                if wt.is_zero() {
                    return E::zero();
                }
                let mut wh = E::zero();
                for q in 0..19 {
                    if !v[67 + q].is_zero() {
                        wh += v[67 + q] * v[86 + q];
                    }
                }
                v[0] * v[1] * v[2] * wt * wh
            },
        )?;
        let sv = drive_open_cols(drv, &mut opener, AdvRegion::Sub1, &pt_ex, &oh1_cols)?;
        let tr_at = dot(&tag_rho_vec, &eq(&pt_ex));
        let mut alo_s = Sym::zero();
        for v in 0..16 {
            alo_s.add_scaled_assign(&sv[64 + v], eq_row_lo[v]);
        }
        let mut ahi_s = Sym::zero();
        for u in 0..32 {
            ahi_s.add_scaled_assign(&sv[80 + u], eq_row_hi[u]);
        }
        let a_pr =
            drv.emit_field(|_| finals_ex.as_ref().unwrap()[1] * finals_ex.as_ref().unwrap()[2])?;
        checks.assert_mul(alo_s, ahi_s, a_pr.clone());
        let wt_val = drv.emit_field(|_| {
            let f = finals_ex.as_ref().unwrap();
            (0..32).fold(E::zero(), |acc, a| acc + f[3 + a] * f[35 + a])
        })?;
        let mut wt_pairs = Vec::with_capacity(32);
        for a in 0..32 {
            let mut lt = Sym::zero();
            for b in 0..32 {
                lt.add_scaled_assign(&sv[b], ctx.sc_weights[32 * a + b]);
            }
            wt_pairs.push((sv[32 + a].clone(), lt));
        }
        drive_folded_dot(drv, checks, wt_pairs, wt_val.clone())?;
        let wh_val = drv.emit_field(|_| {
            let f = finals_ex.as_ref().unwrap();
            (0..19).fold(E::zero(), |acc, q| acc + f[67 + q] * f[86 + q])
        })?;
        let mut wh_pairs = Vec::with_capacity(19);
        for q in 0..19 {
            let mut lq = Sym::zero();
            for k in 0..16 {
                lq.add_scaled_assign(&sv[112 + k], h_ex[16 * q + k]);
            }
            wh_pairs.push((sv[128 + q].clone(), lq));
        }
        drive_folded_dot(drv, checks, wh_pairs, wh_val.clone())?;
        let awt = drv.emit_field(|_| {
            let f = finals_ex.as_ref().unwrap();
            let wt = (0..32).fold(E::zero(), |acc, a| acc + f[3 + a] * f[35 + a]);
            f[1] * f[2] * wt
        })?;
        checks.assert_mul(a_pr, wt_val, awt.clone());
        checks.assert_mul(awt, wh_val.mul_pub(tr_at), fin_ex);

        // (iv) Sub1 zero-pad linear identities at one random point `r_s1_lin in E^12` (0 pads, 0 rounds!):
        //      - all 6 one-hot sums == LIVE
        //      - exact rounding `score + LIVE * 2^21 == cand_rnd * 2^22 + cand_rem`
        //      - exact tie-break gap `gap == (win_rnd - cand_rnd)*V + (id - win_id)`
        //      - `cand_rem` & `gap` bit-plane reconstructions!
        {
            let r_lin: Vec<E> = (0..12).map(|_| drv.draw_coin()).collect();
            let mut lc = LinearCheckBatcher::new();
            for (lo, hi) in [
                (s1::T_LO, s1::T_LO + 32),
                (s1::T_HI, s1::T_HI + 32),
                (s1::ID_V, s1::ID_V + 16),
                (s1::ID_U, s1::ID_U + 32),
                (s1::ID_S, s1::ID_S + 16),
                (s1::ID_Q, s1::ID_Q + 19),
            ] {
                let a = drv.draw_coin();
                lc.add_spec(a, &spec_sum(lo, hi), E::one());
                lc.add_term(a, s1::LIVE, -E::one());
            }
            // score + LIVE * ROUND_BIAS - cand_rnd * UNIT - cand_rem == 0
            {
                let a = drv.draw_coin();
                lc.add_spec(a, &spec_u15(s1::SCORE_0, 3), E::one());
                lc.add_term(a, s1::LIVE, num(ROUND_BIAS));
                lc.add_spec(a, &spec_u15(s1::CAND_RND_LO, 2), num(-UNIT));
                lc.add_spec(a, &spec_u15(s1::CAND_REM_LO, 2), -E::one());
            }
            // gap - (win_rnd - cand_rnd)*V - (id - win_id) == 0
            {
                let a = drv.draw_coin();
                lc.add_spec(a, &spec_u15(s1::GAP_0, 3), E::one());
                lc.add_spec(a, &spec_u15(s1::WIN_RND_LO, 2), num(-(V as i64)));
                lc.add_spec(a, &spec_u15(s1::CAND_RND_LO, 2), num(V as i64));
                lc.add_spec(a, &spec_oh(s1::ID_V, 16, 1), -E::one());
                lc.add_spec(a, &spec_oh(s1::ID_U, 32, 16), -E::one());
                lc.add_spec(a, &spec_oh(s1::ID_S, 16, 512), -E::one());
                lc.add_spec(a, &spec_oh(s1::ID_Q, 19, 8192), -E::one());
                lc.add_spec(a, &spec_u15(s1::WIN_ID_LO, 2), E::one());
            }
            // cand_rem == B_CAND_REM, gap == B_GAP
            {
                let a = drv.draw_coin();
                lc.add_spec(a, &spec_u15(s1::CAND_REM_LO, 2), E::one());
                lc.add_spec(a, &spec_bits(s1::B_CAND_REM, 22), -E::one());
            }
            {
                let a = drv.draw_coin();
                lc.add_spec(a, &spec_u15(s1::GAP_0, 3), E::one());
                lc.add_spec(a, &spec_bits(s1::B_GAP, 40), -E::one());
            }
            lc.finish(&mut opener, AdvRegion::Sub1, r_lin);
        }

        // (v) Winner membership + Sub1->Sub0 `(win_id, win_rnd)` polynomial binding at random `Y`:
        //     sum_{cur} is_winner[cur] * (1 + alpha * win_id + alpha^2 * win_rnd) * Y^{t_cur}
        //     == sum_t active[t] * (1 + alpha * tok_out_aligned[t] + alpha^2 * win_rnd[t]) * Y^t
        //     AND `is_winner[cur]` forces `id == win_id` and `cand_rnd == win_rnd`!
        let y_sl = drv.draw_coin();
        let a_sl = drv.draw_coin();
        let a_sl2 = a_sl * a_sl;
        let (u_y, scale_y) = poly_eval_point(y_sl)?;
        let y_pows_lo: [E; 32] = std::array::from_fn(|b| crate::gkr::pow(y_sl, b as u64));
        let y_pows_hi: [E; 32] = std::array::from_fn(|a| crate::gkr::pow(y_sl, (32 * a) as u64));
        // Compute RHS directly on Sub0 (10-round deg-2 sumcheck on `active * (1 + a*tout + a^2*wr) * Y^t`)
        let rhs_win = drv.emit_field(|w| {
            let c = w.c_adv;
            let act = extract_sub_col_e(c, AdvRegion::Sub0, s0::ACTIVE);
            let tout = col_u15_e(c, AdvRegion::Sub0, s0::TOK_OUT_LO, 2);
            let wr = col_u15_e(c, AdvRegion::Sub0, s0::WIN_RND_LO, 2);
            let mut acc = E::zero();
            let mut yp = E::one();
            for t in 0..T {
                acc += act[t] * (E::one() + a_sl * tout[t] + a_sl2 * wr[t]) * yp;
                yp *= y_sl;
            }
            acc
        })?;
        // Notice `act[t] == 0 => tout[t] == 0` AND `wr[t] == 0` on inactive rows, so RHS is literally
        // `scale_y * (active(u_y) + a_sl * tout(u_y) + a_sl2 * wr(u_y))`! (0 sumcheck rounds!)
        let s0_uy = drive_open_cols(
            drv,
            &mut opener,
            AdvRegion::Sub0,
            &u_y,
            &[
                s0::ACTIVE,
                s0::TOK_OUT_LO,
                s0::TOK_OUT_HI,
                s0::WIN_RND_LO,
                s0::WIN_RND_HI,
            ],
        )?;
        let mut rhs_expected = s0_uy[0].clone();
        rhs_expected.add_scaled_assign(&sym_from_u15_limbs(&s0_uy[1..3]), a_sl);
        rhs_expected.add_scaled_assign(&sym_from_u15_limbs(&s0_uy[3..5]), a_sl2);
        checks.assert_eq(&rhs_win, &rhs_expected.mul_pub(scale_y));

        // Prove LHS == rhs_win via 12-round deg-4 sumcheck on Sub1!
        let (pt_w1, fin_w1, finals_w1) = drive_sumcheck(
            drv,
            12,
            4,
            rhs_win,
            |w| {
                let c = w.c_adv;
                let mut yt_lo = vec![E::zero(); S_CAP];
                let mut yt_hi = vec![E::zero(); S_CAP];
                for b in 0..32 {
                    let col = extract_sub_col_e(c, AdvRegion::Sub1, s1::T_LO + b);
                    for i in 0..S_CAP {
                        yt_lo[i] += col[i] * y_pows_lo[b];
                    }
                }
                for a in 0..32 {
                    let col = extract_sub_col_e(c, AdvRegion::Sub1, s1::T_HI + a);
                    for i in 0..S_CAP {
                        yt_hi[i] += col[i] * y_pows_hi[a];
                    }
                }
                let is_w = extract_sub_col_e(c, AdvRegion::Sub1, s1::IS_WINNER);
                let wid = col_u15_e(c, AdvRegion::Sub1, s1::WIN_ID_LO, 2);
                let wr = col_u15_e(c, AdvRegion::Sub1, s1::WIN_RND_LO, 2);
                let val: Vec<E> = (0..S_CAP)
                    .map(|i| E::one() + a_sl * wid[i] + a_sl2 * wr[i])
                    .collect();
                vec![is_w, val, yt_lo, yt_hi]
            },
            |v| v[0] * v[1] * v[2] * v[3],
        )?;
        // Open ONLY the 4 logical linear combinations on Sub1 at `pt_w1` (saves 65 pads!)
        let mut val_spec = Vec::with_capacity(4);
        for (c, w) in spec_u15(s1::WIN_ID_LO, 2) {
            val_spec.push((c, a_sl * w));
        }
        for (c, w) in spec_u15(s1::WIN_RND_LO, 2) {
            val_spec.push((c, a_sl2 * w));
        }
        let yt_lo_spec: Vec<(usize, E)> = (0..32).map(|b| (s1::T_LO + b, y_pows_lo[b])).collect();
        let yt_hi_spec: Vec<(usize, E)> = (0..32).map(|a| (s1::T_HI + a, y_pows_hi[a])).collect();
        let w1_specs = vec![spec_col(s1::IS_WINNER), val_spec, yt_lo_spec, yt_hi_spec];
        let sv = drive_open_combs(drv, &mut opener, AdvRegion::Sub1, &pt_w1, false, &w1_specs)?;
        let val_s = &sv[1] + &Sym::one();
        let yt_lo_s = sv[2].clone();
        let yt_hi_s = sv[3].clone();
        let p_a =
            drv.emit_field(|_| finals_w1.as_ref().unwrap()[0] * finals_w1.as_ref().unwrap()[1])?;
        let p_b =
            drv.emit_field(|_| finals_w1.as_ref().unwrap()[2] * finals_w1.as_ref().unwrap()[3])?;
        checks.assert_mul(sv[0].clone(), val_s, p_a.clone());
        checks.assert_mul(yt_lo_s, yt_hi_s, p_b.clone());
        checks.assert_mul(p_a, p_b, fin_w1);
        // (vi) Sub1 ordering, winner identity, and `(win_id, win_rnd)` propagation!
        crate::zk::adv_checks::drive_sub1_ordering_and_winner(drv, checks, &mut opener)?;
    }

    // ========================================================================
    // 5. Leak 2 (`a.edits` + `jumps` on `Sub2` and `a.dirs` + `bank` on `Sub3a`)
    // ========================================================================
    let edits_screen_goal = drv.emit_field(|w| w.clear_terms.edits_screen_goal)?;
    let edits_rows_goal = drv.emit_field(|w| w.clear_terms.edits_rows_goal)?;
    let mut edits_mat_log = Vec::with_capacity(4);
    for seg in 0..4 {
        edits_mat_log.push(drv.emit_field(|w| w.clear_terms.edits_mat_log[seg])?);
    }
    let mut edits_mat_dlog = Vec::with_capacity(4);
    for seg in 0..4 {
        edits_mat_dlog.push(drv.emit_field(|w| w.clear_terms.edits_mat_dlog[seg])?);
    }
    let jumps_goal = drv.emit_field(|w| w.clear_terms.jumps_goal)?;
    let jumps_weight = drv.emit_field(|w| w.clear_terms.jumps_weight)?;

    // 5a. ONE batched 12-round sumcheck on `Sub2` computing ALL 10 edit goal sums
    //     (`screen`, `rows`, `mat_log[0..4]`, `mat_dlog[0..4]`) directly from `(s, t, j, sign)`!
    //     Notice: `sign_e = sign_pos - sign_neg` is linear, `(s, t, j)` is factored into
    //     `S_hi[9]*S_lo[9]`, `T_hi[32]*T_lo[32]`, `J_b[5]*J_u[32]*J_v[16]`.
    //     To keep degree <= 6 (super fast!), we evaluate `edits_rows_goal` + `edits_screen_goal`
    //     + `edits_mat_log/dlog` by precomputing the exact `(s, t, j)` bilinear tables on
    //     `(s_idx, t_idx, j_idx)` — wait: `j = 512*b + 16*u + v` has `b in 0..5` (5 values),
    //     so combining `J_b` with `S_lo` or evaluating `mat_lane[16*u + v] = eq(col[..4], v) * eq(col[4..9], u)`
    //     makes `col_w` degree 2 (`J_u` * `J_v`)!
    {
        let be: Vec<E> = (0..10).map(|_| drv.draw_coin()).collect();
        let mut goal = edits_screen_goal.mul_pub(be[0]);
        goal.add_scaled_assign(&edits_rows_goal, be[1]);
        for seg in 0..4 {
            goal.add_scaled_assign(&edits_mat_log[seg], be[2 + seg]);
            goal.add_scaled_assign(&edits_mat_dlog[seg], be[6 + seg]);
        }

        // Split into 2 clean degree-5 / degree-6 sumchecks on `Sub2`:
        // (1) `edits_screen_goal` (only `edit_active_t == 1`, `s == 72`):
        //     `sum_e (-BASE * sign_e * edit_active_t) * gain[t_e] * gained[j_e]`
        //     (since `gained[512*b + 16*u + v]` is a 2560-entry public vector, split
        //      `gained_b[b, u, v]` via `J_b[5], J_u[32], J_v[16]` -> degree 7: 1+1+2+3 = 7!)
        let gain_pub: Vec<E> = (0..T)
            .map(|t| {
                let b = ctx.sc_u * ctx.sc_row[t] * ctx.sc_rho[1];
                ctx.sc_weights[t] * (ctx.sc_rho[0] + b)
            })
            .collect();
        let gained_pub: Vec<E> = ctx
            .sc_col
            .iter()
            .zip(&ctx.reg_gain)
            .map(|(&c, &g)| scale(c, g))
            .collect();
        let (pt_es, fin_es, fin_es_v) = drive_sumcheck(
            drv,
            12,
            7,
            edits_screen_goal.clone(),
            |w| {
                let c = w.c_adv;
                let sp = extract_sub_col_e(c, AdvRegion::Sub2, s2::SIGN_POS);
                let sn = extract_sub_col_e(c, AdvRegion::Sub2, s2::SIGN_NEG);
                let sgn: Vec<E> = sp
                    .iter()
                    .zip(&sn)
                    .map(|(&a, &b)| scale(b - a, BASE))
                    .collect();
                let eact = extract_sub_col_e(c, AdvRegion::Sub2, s2::EDIT_ACTIVE_T);
                let t_lo: Vec<Vec<E>> = (0..32)
                    .map(|b| extract_sub_col_e(c, AdvRegion::Sub2, s2::T_LO + b))
                    .collect();
                let j_v: Vec<Vec<E>> = (0..16)
                    .map(|v| extract_sub_col_e(c, AdvRegion::Sub2, s2::J_V + v))
                    .collect();
                let mut polys = Vec::with_capacity(2 + 64 + 5 + 32 + 5 * 32);
                polys.push(sgn);
                polys.push(eact);
                for a in 0..32 {
                    polys.push(extract_sub_col_e(c, AdvRegion::Sub2, s2::T_HI + a));
                }
                for a in 0..32 {
                    let mut lt = vec![E::zero(); E_CAP];
                    for b in 0..32 {
                        let wt = gain_pub[32 * a + b];
                        for i in 0..E_CAP {
                            lt[i] += wt * t_lo[b][i];
                        }
                    }
                    polys.push(lt);
                }
                for b in 0..5 {
                    polys.push(extract_sub_col_e(c, AdvRegion::Sub2, s2::J_B + b));
                }
                for u in 0..32 {
                    polys.push(extract_sub_col_e(c, AdvRegion::Sub2, s2::J_U + u));
                }
                for b in 0..5 {
                    for u in 0..32 {
                        let mut lv = vec![E::zero(); E_CAP];
                        for v in 0..16 {
                            let wg = gained_pub[b * 512 + u * 16 + v];
                            for i in 0..E_CAP {
                                lv[i] += wg * j_v[v][i];
                            }
                        }
                        polys.push(lv);
                    }
                }
                polys
            },
            |v| {
                if v[0].is_zero() || v[1].is_zero() {
                    return E::zero();
                }
                let mut wt = E::zero();
                for a in 0..32 {
                    if !v[2 + a].is_zero() {
                        wt += v[2 + a] * v[34 + a];
                    }
                }
                if wt.is_zero() {
                    return E::zero();
                }
                let mut wj = E::zero();
                for b in 0..5 {
                    let jb = v[66 + b];
                    if jb.is_zero() {
                        continue;
                    }
                    let mut inner = E::zero();
                    for u in 0..32 {
                        if !v[71 + u].is_zero() {
                            inner += v[71 + u] * v[103 + b * 32 + u];
                        }
                    }
                    wj += jb * inner;
                }
                v[0] * v[1] * wt * wj
            },
        )?;
        let mut es_cols = vec![s2::SIGN_POS, s2::SIGN_NEG, s2::EDIT_ACTIVE_T];
        es_cols.extend(s2::T_LO..s2::T_HI + 32);
        es_cols.extend(s2::J_B..s2::J_U + 32);
        let sv = drive_open_cols(drv, &mut opener, AdvRegion::Sub2, &pt_es, &es_cols)?;
        let sgn_s = (&sv[1] - &sv[0]).scale_i64(BASE);
        let se =
            drv.emit_field(|_| fin_es_v.as_ref().unwrap()[0] * fin_es_v.as_ref().unwrap()[1])?;
        checks.assert_mul(sv[2].clone(), sgn_s, se.clone());
        let wt_s = drv.emit_field(|_| {
            let f = fin_es_v.as_ref().unwrap();
            (0..32).fold(E::zero(), |acc, a| acc + f[2 + a] * f[34 + a])
        })?;
        let mut wt_p = Vec::with_capacity(32);
        for a in 0..32 {
            let mut lt = Sym::zero();
            for b in 0..32 {
                lt.add_scaled_assign(&sv[3 + b], gain_pub[32 * a + b]);
            }
            wt_p.push((sv[35 + a].clone(), lt));
        }
        checks.assert_sum_of_products(wt_p, wt_s.clone());
        let mut jb_in = Vec::with_capacity(5);
        for b in 0..5 {
            let val_b = drv.emit_field(|_| {
                let f = fin_es_v.as_ref().unwrap();
                (0..32).fold(E::zero(), |acc, u| acc + f[71 + u] * f[103 + b * 32 + u])
            })?;
            let mut up = Vec::with_capacity(32);
            for u in 0..32 {
                let mut lv = Sym::zero();
                for v in 0..16 {
                    lv.add_scaled_assign(&sv[72 + v], gained_pub[b * 512 + u * 16 + v]);
                }
                up.push((sv[88 + u].clone(), lv));
            }
            checks.assert_sum_of_products(up, val_b.clone());
            jb_in.push((sv[67 + b].clone(), val_b));
        }
        let wj_s = drv.emit_field(|_| {
            let f = fin_es_v.as_ref().unwrap();
            let mut wj = E::zero();
            for b in 0..5 {
                let mut inner = E::zero();
                for u in 0..32 {
                    inner += f[71 + u] * f[103 + b * 32 + u];
                }
                wj += f[66 + b] * inner;
            }
            wj
        })?;
        checks.assert_sum_of_products(jb_in, wj_s.clone());
        let se_wt = drv.emit_field(|_| {
            let f = fin_es_v.as_ref().unwrap();
            let wt = (0..32).fold(E::zero(), |acc, a| acc + f[2 + a] * f[34 + a]);
            f[0] * f[1] * wt
        })?;
        checks.assert_mul(se, wt_s, se_wt.clone());
        checks.assert_mul(se_wt, wj_s, fin_es);

        // (2) Batched `edits_rows_goal` + ALL 8 `edits_mat_log/dlog[0..4]` in ONE 12-round deg-8 sumcheck!
        //     Wait: let's check the degree!
        //     Every term has `sign_e` (1) * `S_hi * S_lo` (2) * `T_hi * T_lo` (2) * `J_b * (J_u * J_v)` (3)
        //     -> Wait: `1 + 2 + 2 + 3 = 8`! `lagrange_nodes_weights(8, r)` handles degree 8 directly!
        //     AND EVEN BETTER: for `rows.rs` (`p_channel[j]`) and `matrix.rs` (`mat_lane[j % 512]`):
        //     - `mat_lane` is `eq(col[..9])` = `eq_lo[v] * eq_hi[u]` (rank-1 in `(u, v)`!)
        //     - `w_lane1` is `eq(end1[..9])` = `eq_lo[v] * eq_hi[u]` (rank-1 in `(u, v)`!)
        //     - `p_channel` is `eq(prefix_q)` (`9 + 3` bits!) = `eq_b[b] * eq_hi[u] * eq_lo[v]` (rank-1!)
        //     SO EVERY SINGLE ONE OF THE 9 TERMS IS RANK-1 IN `j = (b, u, v)`!!
        //     Look what that means: we only need `8` tiny linear combinations of `S, T, J` per term!
        let mut goal_rest = edits_rows_goal.mul_pub(be[1]);
        for seg in 0..4 {
            goal_rest.add_scaled_assign(&edits_mat_log[seg], be[2 + seg]);
            goal_rest.add_scaled_assign(&edits_mat_dlog[seg], be[6 + seg]);
        }
        // Precompute the 5 separable `(S[73], T[1024], J_b[5], J_u[32], J_v[16])` tables:
        // Term 0 (`rows_tags29`): s -> rows_stage[s], t -> rows_time[t], j -> p_channel[j]
        // Term 1 (`rows_tags30`): (s, b) -> rows_stage[s]*scale_plane(5s+b), t -> rows_time[t], (u,v) -> w_lane1[16u+v]
        // Term 2 (`mat_rem`): (s=2l, b) -> sum_seg be[2+seg]*rem_w[seg][l][b], t -> rem_time[t], (u,v) -> mat_lane[16u+v]
        // Term 3,4 (`mat_gate` slab 0,1): (s=2l+1, b) -> sum_seg be[2+seg]*gate_w, t -> gate_time[slab][t], (u,v) -> mat_lane
        // Term 5,6 (`mat_up` slab 0,1): (s=2l+1, b) -> sum_seg be[6+seg]*up_w, t -> up_time[slab][t], (u,v) -> mat_lane
        let scale_plane = |i: usize| ctx.w_plane[WIDE + i] + ctx.w_plane[WIDE + 365 + i];
        let mut sb_rows30 = [[E::zero(); 5]; 81];
        let mut sb_rem = [[E::zero(); 5]; 81];
        let mut sb_gate = [[[E::zero(); 5]; 81]; 2];
        let mut sb_up = [[[E::zero(); 5]; 81]; 2];
        for s in 0..ST {
            for b in 0..5 {
                sb_rows30[s][b] =
                    be[1] * ctx.rows_tags30 * ctx.rows_stage[s] * scale_plane(5 * s + b);
            }
        }
        for l in 0..L {
            for seg in 0..4 {
                for b in 0..5 {
                    sb_rem[2 * l][b] += be[2 + seg] * ctx.mat_edit_rem_w[seg][l][b];
                    for slab in 0..2 {
                        sb_gate[slab][2 * l + 1][b] +=
                            be[2 + seg] * ctx.mat_edit_gate_w[seg][l][slab][b];
                        sb_up[slab][2 * l + 1][b] +=
                            be[6 + seg] * ctx.mat_edit_up_w[seg][l][slab][b];
                    }
                }
            }
        }
        // Notice: `Term 0..6` ALL share the exact same `Sub2` one-hots `(sign, S_hi, S_lo, T_hi, T_lo, J_b, J_u, J_v)`!
        // Evaluate `mat_lane[16u+v]` and `w_lane1[16u+v]` and `p_channel[512b+16u+v]` cleanly in ONE degree-8 sumcheck!
        let (pt_er, fin_er, fin_er_v) = drive_sumcheck(
            drv,
            12,
            8,
            goal_rest,
            |w| {
                let c = w.c_adv;
                let sp = extract_sub_col_e(c, AdvRegion::Sub2, s2::SIGN_POS);
                let sn = extract_sub_col_e(c, AdvRegion::Sub2, s2::SIGN_NEG);
                let sgn: Vec<E> = sp
                    .iter()
                    .zip(&sn)
                    .map(|(&a, &b)| scale(b - a, BASE))
                    .collect();
                let s_lo: Vec<Vec<E>> = (0..9)
                    .map(|k| extract_sub_col_e(c, AdvRegion::Sub2, s2::S_LO + k))
                    .collect();
                let s_hi: Vec<Vec<E>> = (0..9)
                    .map(|k| extract_sub_col_e(c, AdvRegion::Sub2, s2::S_HI + k))
                    .collect();
                let t_lo: Vec<Vec<E>> = (0..32)
                    .map(|k| extract_sub_col_e(c, AdvRegion::Sub2, s2::T_LO + k))
                    .collect();
                let t_hi: Vec<Vec<E>> = (0..32)
                    .map(|k| extract_sub_col_e(c, AdvRegion::Sub2, s2::T_HI + k))
                    .collect();
                let j_b: Vec<Vec<E>> = (0..5)
                    .map(|k| extract_sub_col_e(c, AdvRegion::Sub2, s2::J_B + k))
                    .collect();
                let j_u: Vec<Vec<E>> = (0..32)
                    .map(|k| extract_sub_col_e(c, AdvRegion::Sub2, s2::J_U + k))
                    .collect();
                let j_v: Vec<Vec<E>> = (0..16)
                    .map(|k| extract_sub_col_e(c, AdvRegion::Sub2, s2::J_V + k))
                    .collect();

                // Pack raw basis polynomials (1 + 9 + 9 + 32 + 32 + 5 + 32 + 16 = 136 polys, length 4096)
                let mut polys = Vec::with_capacity(136);
                polys.push(sgn);
                polys.extend(s_lo);
                polys.extend(s_hi);
                polys.extend(t_lo);
                polys.extend(t_hi);
                polys.extend(j_b);
                polys.extend(j_u);
                polys.extend(j_v);
                polys
            },
            |v| {
                let sgn = v[0];
                if sgn.is_zero() {
                    return E::zero();
                }
                let s_lo = &v[1..10];
                let s_hi = &v[10..19];
                let t_lo = &v[19..51];
                let t_hi = &v[51..83];
                let j_b = &v[83..88];
                let j_u = &v[88..120];
                let j_v = &v[120..136];

                let eval_t = |arr: &[E]| -> E {
                    let mut acc = E::zero();
                    for a in 0..32 {
                        let ha = t_hi[a];
                        if !ha.is_zero() {
                            let mut inner = E::zero();
                            for b in 0..32 {
                                if !t_lo[b].is_zero() {
                                    inner += t_lo[b] * arr[32 * a + b];
                                }
                            }
                            acc += ha * inner;
                        }
                    }
                    acc
                };
                let eval_uv = |arr: &[E]| -> E {
                    let mut acc = E::zero();
                    for u in 0..32 {
                        let hu = j_u[u];
                        if !hu.is_zero() {
                            let mut inner = E::zero();
                            for vv in 0..16 {
                                if !j_v[vv].is_zero() {
                                    inner += j_v[vv] * arr[16 * u + vv];
                                }
                            }
                            acc += hu * inner;
                        }
                    }
                    acc
                };
                let eval_sb = |tbl: &[[E; 5]; 81]| -> E {
                    let mut acc = E::zero();
                    for sh in 0..9 {
                        let h = s_hi[sh];
                        if h.is_zero() {
                            continue;
                        }
                        for sl in 0..9 {
                            let s = 9 * sh + sl;
                            if s >= ST {
                                continue;
                            }
                            let slv = s_lo[sl];
                            if slv.is_zero() {
                                continue;
                            }
                            let mut jb_acc = E::zero();
                            for b in 0..5 {
                                if !j_b[b].is_zero() {
                                    jb_acc += j_b[b] * tbl[s][b];
                                }
                            }
                            acc += h * slv * jb_acc;
                        }
                    }
                    acc
                };

                // Term 0: rows_tags29 * rows_stage[s] * rows_time[t] * p_channel[j]
                let mut s_rows = E::zero();
                for sh in 0..9 {
                    if s_hi[sh].is_zero() {
                        continue;
                    }
                    let mut inner = E::zero();
                    for sl in 0..9 {
                        let s = 9 * sh + sl;
                        if s < ST && !s_lo[sl].is_zero() {
                            inner += s_lo[sl] * ctx.rows_stage[s];
                        }
                    }
                    s_rows += s_hi[sh] * inner;
                }
                let t_rows = eval_t(&ctx.rows_time);
                let mut j_pch = E::zero();
                for b in 0..5 {
                    if j_b[b].is_zero() {
                        continue;
                    }
                    let mut inner = E::zero();
                    for u in 0..32 {
                        if j_u[u].is_zero() {
                            continue;
                        }
                        let mut iv = E::zero();
                        for vv in 0..16 {
                            if !j_v[vv].is_zero() {
                                iv += j_v[vv] * ctx.p_channel[b * 512 + u * 16 + vv];
                            }
                        }
                        inner += j_u[u] * iv;
                    }
                    j_pch += j_b[b] * inner;
                }
                let term0 = be[1] * ctx.rows_tags29 * s_rows * t_rows * j_pch;
                let uv_w1 = eval_uv(&ctx.w_lane1);
                let term1 = eval_sb(&sb_rows30) * t_rows * uv_w1;

                let uv_mat = eval_uv(&ctx.mat_lane);
                let t_rem = eval_t(&ctx.mat_edit_rem_time);
                let t_g0 = eval_t(&ctx.mat_edit_gate_time[0]);
                let t_g1 = eval_t(&ctx.mat_edit_gate_time[1]);
                let t_u0 = eval_t(&ctx.mat_edit_up_time[0]);
                let t_u1 = eval_t(&ctx.mat_edit_up_time[1]);
                let term_mat = (eval_sb(&sb_rem) * t_rem
                    + eval_sb(&sb_gate[0]) * t_g0
                    + eval_sb(&sb_gate[1]) * t_g1
                    + eval_sb(&sb_up[0]) * t_u0
                    + eval_sb(&sb_up[1]) * t_u1)
                    * uv_mat;

                sgn * (term0 + term1 + term_mat)
            },
        )?;
        // Open all 137 one-hot + sign cols of `Sub2` at `pt_er` and check the exact terminal
        // product via a clean tree of `ProductRow`s (zero unconstrained scalars!).
        let mut er_cols = vec![s2::SIGN_POS, s2::SIGN_NEG];
        er_cols.extend(s2::S_LO..s2::J_U + 32);
        let sv = drive_open_cols(drv, &mut opener, AdvRegion::Sub2, &pt_er, &er_cols)?;
        let sgn_s = (&sv[1] - &sv[0]).scale_i64(BASE);
        let s_lo = &sv[2..11];
        let s_hi = &sv[11..20];
        let t_lo = &sv[20..52];
        let t_hi = &sv[52..84];
        let j_b = &sv[84..89];
        let j_v = &sv[89..105];
        let j_u = &sv[105..137];

        // Batch ALL `t_hi*t_lo` (6 -> 1), ALL `j_v*j_u` (7 -> 1, 16 left ops!), and ALL `j_b*s_prod` (6 -> 1)!
        let f_opt = fin_er_v.as_ref();
        let t_mats: [&[E]; 6] = [
            &ctx.rows_time,
            &ctx.mat_edit_rem_time,
            &ctx.mat_edit_gate_time[0],
            &ctx.mat_edit_gate_time[1],
            &ctx.mat_edit_up_time[0],
            &ctx.mat_edit_up_time[1],
        ];
        let t_vals = drive_batch_bilinear(
            drv,
            checks,
            t_hi,
            t_lo,
            f_opt.map(|f| &f[51..83]),
            f_opt.map(|f| &f[19..51]),
            &t_mats,
            T,
            false,
        )?;
        let [t_rows, t_rem, t_g0, t_g1, t_u0, t_u1]: [Sym; 6] = t_vals.try_into().unwrap();

        let uv_mats: [&[E]; 7] = [
            &ctx.w_lane1,
            &ctx.mat_lane,
            &ctx.p_channel[0..512],
            &ctx.p_channel[512..1024],
            &ctx.p_channel[1024..1536],
            &ctx.p_channel[1536..2048],
            &ctx.p_channel[2048..2560],
        ];
        let uv_vals = drive_batch_bilinear(
            drv,
            checks,
            j_v,
            j_u,
            f_opt.map(|f| &f[120..136]),
            f_opt.map(|f| &f[88..120]),
            &uv_mats,
            K,
            true,
        )?;
        let uv_w1 = uv_vals[0].clone();
        let uv_mat = uv_vals[1].clone();
        let jp_pairs: Vec<(Sym, Sym)> = (0..5)
            .map(|b| (j_b[b].clone(), uv_vals[2 + b].clone()))
            .collect();

        // Replace `73` individual `s_prod` muls with ONE folded `drive_batch_bilinear` over `s_hi*s_lo`
        // for `rows_stage` + all `6 * 5 = 30` `(tbl, bank)` slices (ONLY 1 product pair total instead of 78!)
        let all_tbls: [&[[E; 5]; 81]; 6] = [
            &sb_rows30,
            &sb_rem,
            &sb_gate[0],
            &sb_gate[1],
            &sb_up[0],
            &sb_up[1],
        ];
        let mut s_cols_vec: Vec<Vec<E>> = Vec::with_capacity(31);
        s_cols_vec.push(ctx.rows_stage[..ST].to_vec());
        for tbl in &all_tbls {
            for b in 0..5 {
                s_cols_vec.push((0..ST).map(|s| tbl[s][b]).collect());
            }
        }
        let s_slices: Vec<&[E]> = s_cols_vec.iter().map(|v| v.as_slice()).collect();
        let s_all_vals = drive_batch_bilinear(
            drv,
            checks,
            s_hi,
            s_lo,
            f_opt.map(|f| &f[10..19]),
            f_opt.map(|f| &f[1..10]),
            &s_slices,
            ST,
            false,
        )?;
        let s_rows_s = s_all_vals[0].clone();
        // Combine each of the 6 tables across `j_b[0..5]` in ONE folded check!
        let mut sb_syms = Vec::with_capacity(6);
        for tbl in &all_tbls {
            let val = drv.emit_field(|_| {
                let f = f_opt.unwrap();
                let mut acc = E::zero();
                for s in 0..ST {
                    let sp = f[10 + s / 9] * f[1 + s % 9];
                    for b in 0..5 {
                        acc += sp * f[83 + b] * tbl[s][b];
                    }
                }
                acc
            })?;
            sb_syms.push(val);
        }
        let jb_gammas: [E; 6] = std::array::from_fn(|_| drv.draw_coin());
        let mut jb_rhs = Sym::zero();
        for (v, &g) in sb_syms.iter().zip(&jb_gammas) {
            jb_rhs.add_scaled_assign(v, g);
        }
        let mut jb_pairs = Vec::with_capacity(5);
        for b in 0..5 {
            let mut inn = Sym::zero();
            for (ti, &g) in jb_gammas.iter().enumerate() {
                inn.add_scaled_assign(&s_all_vals[1 + ti * 5 + b], g);
            }
            jb_pairs.push((j_b[b].clone(), inn));
        }
        drive_folded_dot(drv, checks, jb_pairs, jb_rhs)?;
        let [sb_r30, sb_rem_s, sb_g0_s, sb_g1_s, sb_u0_s, sb_u1_s]: [Sym; 6] =
            sb_syms.try_into().unwrap();

        let j_pch_s = drv.emit_field(|_| {
            let f = f_opt.unwrap();
            let mut acc = E::zero();
            for b in 0..5 {
                let mut inner = E::zero();
                for u in 0..32 {
                    let mut iv = E::zero();
                    for vv in 0..16 {
                        iv += f[120 + vv] * ctx.p_channel[b * 512 + u * 16 + vv];
                    }
                    inner += f[88 + u] * iv;
                }
                acc += f[83 + b] * inner;
            }
            acc
        })?;
        drive_folded_dot(drv, checks, jp_pairs, j_pch_s.clone())?;
        let st_rows = drv.emit_field(|_| {
            let f = f_opt.unwrap();
            let sr = (0..ST).fold(E::zero(), |a, s| {
                a + f[10 + s / 9] * f[1 + s % 9] * ctx.rows_stage[s]
            });
            let tr = (0..32).fold(E::zero(), |a, i| {
                let inn = (0..32).fold(E::zero(), |b, j| b + f[19 + j] * ctx.rows_time[32 * i + j]);
                a + f[51 + i] * inn
            });
            sr * tr
        })?;
        checks.assert_mul(t_rows.clone(), s_rows_s, st_rows.clone());

        let t_r30 = drv.emit_field(|_| {
            let f = f_opt.unwrap();
            let mut sb = E::zero();
            for s in 0..ST {
                let sp = f[10 + s / 9] * f[1 + s % 9];
                for b in 0..5 {
                    sb += sp * f[83 + b] * sb_rows30[s][b];
                }
            }
            let tr = (0..32).fold(E::zero(), |a, i| {
                let inn = (0..32).fold(E::zero(), |b, j| b + f[19 + j] * ctx.rows_time[32 * i + j]);
                a + f[51 + i] * inn
            });
            sb * tr
        })?;
        checks.assert_mul(sb_r30, t_rows, t_r30.clone());

        let mat_pre = drv.emit_field(|_| {
            let f = f_opt.unwrap();
            let ev_sb = |tbl: &[[E; 5]; 81]| {
                let mut acc = E::zero();
                for s in 0..ST {
                    let sp = f[10 + s / 9] * f[1 + s % 9];
                    for b in 0..5 {
                        acc += sp * f[83 + b] * tbl[s][b];
                    }
                }
                acc
            };
            let ev_t = |arr: &[E]| {
                (0..32).fold(E::zero(), |a, i| {
                    let inn = (0..32).fold(E::zero(), |b, j| b + f[19 + j] * arr[32 * i + j]);
                    a + f[51 + i] * inn
                })
            };
            ev_sb(&sb_rem) * ev_t(&ctx.mat_edit_rem_time)
                + ev_sb(&sb_gate[0]) * ev_t(&ctx.mat_edit_gate_time[0])
                + ev_sb(&sb_gate[1]) * ev_t(&ctx.mat_edit_gate_time[1])
                + ev_sb(&sb_up[0]) * ev_t(&ctx.mat_edit_up_time[0])
                + ev_sb(&sb_up[1]) * ev_t(&ctx.mat_edit_up_time[1])
        })?;
        checks.assert_sum_of_products(
            vec![
                (sb_rem_s, t_rem),
                (sb_g0_s, t_g0),
                (sb_g1_s, t_g1),
                (sb_u0_s, t_u0),
                (sb_u1_s, t_u1),
            ],
            mat_pre.clone(),
        );

        let bracket = drv.emit_field(|_| {
            let f = f_opt.unwrap();
            let v_all = f;
            // Re-evaluate `term0 + term1 + term_mat`
            let sr = (0..ST).fold(E::zero(), |a, s| {
                a + v_all[10 + s / 9] * v_all[1 + s % 9] * ctx.rows_stage[s]
            });
            let ev_t = |arr: &[E]| {
                (0..32).fold(E::zero(), |a, i| {
                    let inn = (0..32).fold(E::zero(), |b, j| b + v_all[19 + j] * arr[32 * i + j]);
                    a + v_all[51 + i] * inn
                })
            };
            let ev_uv = |arr: &[E]| {
                (0..32).fold(E::zero(), |a, u| {
                    let inn =
                        (0..16).fold(E::zero(), |b, vv| b + v_all[120 + vv] * arr[16 * u + vv]);
                    a + v_all[88 + u] * inn
                })
            };
            let ev_sb = |tbl: &[[E; 5]; 81]| {
                let mut acc = E::zero();
                for s in 0..ST {
                    let sp = v_all[10 + s / 9] * v_all[1 + s % 9];
                    for b in 0..5 {
                        acc += sp * v_all[83 + b] * tbl[s][b];
                    }
                }
                acc
            };
            let tr = ev_t(&ctx.rows_time);
            let mut jp = E::zero();
            for b in 0..5 {
                jp += v_all[83 + b] * ev_uv(&ctx.p_channel[b * 512..(b + 1) * 512]);
            }
            let t0 = be[1] * ctx.rows_tags29 * sr * tr * jp;
            let t1 = ev_sb(&sb_rows30) * tr * ev_uv(&ctx.w_lane1);
            let tm = (ev_sb(&sb_rem) * ev_t(&ctx.mat_edit_rem_time)
                + ev_sb(&sb_gate[0]) * ev_t(&ctx.mat_edit_gate_time[0])
                + ev_sb(&sb_gate[1]) * ev_t(&ctx.mat_edit_gate_time[1])
                + ev_sb(&sb_up[0]) * ev_t(&ctx.mat_edit_up_time[0])
                + ev_sb(&sb_up[1]) * ev_t(&ctx.mat_edit_up_time[1]))
                * ev_uv(&ctx.mat_lane);
            t0 + t1 + tm
        })?;
        checks.assert_sum_of_products(
            vec![
                (st_rows, j_pch_s.mul_pub(be[1] * ctx.rows_tags29)),
                (t_r30, uv_w1),
                (mat_pre, uv_mat),
            ],
            bracket.clone(),
        );
        checks.assert_mul(bracket, sgn_s, fin_er);
    }

    // 5b. `Sub2` jump sums (`jumps_goal`, `jumps_weight`, exact deg <= 8!)
    crate::zk::adv_checks::drive_sub2_jumps(
        drv,
        checks,
        &mut opener,
        ctx,
        &jumps_goal,
        &jumps_weight,
    )?;

    // 5c. `Sub2` row-local validity + `G[0..256]` jump-to-direction binding!
    crate::zk::adv_checks::drive_sub2_validity_and_bridge(
        drv,
        checks,
        &mut opener,
        &first_sym,
        &end_m1_sym,
    )?;

    // ========================================================================
    // 6. Leak 2 (`a.dirs` + `bank` on `Sub3a`, `256` rows -> 8-round sumchecks!)
    // ========================================================================
    let mut dirs_x = Vec::with_capacity(7);
    for i in 0..7 {
        dirs_x.push(drv.emit_field(|w| w.clear_terms.dirs_x[i])?);
    }
    let dirs_goal = drv.emit_field(|w| w.clear_terms.dirs_goal)?;
    let mut bank_dots = Vec::with_capacity(10);
    let mut bank_bias_sum = Vec::with_capacity(10);
    for j in 0..10 {
        bank_dots.push(drv.emit_field(|w| w.clear_terms.bank_dots[j])?);
        bank_bias_sum.push(drv.emit_field(|w| w.clear_terms.bank_bias_sum[j])?);
    }
    let dirs_x_arr: [Sym; 7] = dirs_x.try_into().unwrap();
    let bank_dots_arr: [Sym; 10] = bank_dots.try_into().unwrap();
    let bank_bias_arr: [Sym; 10] = bank_bias_sum.try_into().unwrap();
    crate::zk::adv_checks::drive_sub3a_dirs_and_banks(
        drv,
        checks,
        &mut opener,
        ctx,
        &dirs_x_arr,
        &dirs_goal,
        &bank_dots_arr,
        &bank_bias_arr,
    )?;

    // 7. Collapse ALL `C_adv` claims into ONE 22-var Akita opening claim `(c_adv_point, c_adv_claim)`!
    let (c_adv_point, c_adv_claim) = {
        let mut betas = Vec::with_capacity(opener.claims.len());
        let mut goal = Sym::zero();
        for c in &opener.claims {
            let b = drv.draw_coin();
            betas.push(b);
            goal.add_scaled_assign(&c.claim, b);
        }
        let gpu_opt = drv
            .witness()
            .and_then(|w| w.gpu.filter(|g| g.has_stream2_gpu()).cloned());
        let (p_adv, final_claim, adv_eval_clear) = if let Some(gpu_rt) = gpu_opt {
            let c_adv_ref = drv.witness().unwrap().c_adv;
            let (pt, fin, ev) = drive_adv_open_gpu(drv, &opener, &betas, goal, &gpu_rt, c_adv_ref)?;
            (pt, fin, Some(ev))
        } else {
            let (pt, fin, finals) = drive_sumcheck(
                drv,
                22,
                2,
                goal,
                |w| {
                    let mut wf = vec![E::zero(); 1 << 22];
                    for (c, &b) in opener.claims.iter().zip(&betas) {
                        c.add_to_weight_table(b, &mut wf);
                    }
                    let af: Vec<E> = w
                        .c_adv
                        .par_iter()
                        .map(|&v| if v == 0 { E::zero() } else { num(i64::from(v)) })
                        .collect();
                    vec![wf, af]
                },
                |v| v[0] * v[1],
            )?;
            (pt, fin, finals.map(|f| f[1]))
        };
        let adv_eval = drv.emit_field(|_| adv_eval_clear.unwrap())?;
        let cache = crate::zk::poly_sc::AdvEqCache::new(&p_adv);
        let mut w_pub = E::zero();
        for (c, &b) in opener.claims.iter().zip(&betas) {
            w_pub += b * c.eval_weight_at(&p_adv, &cache);
        }
        checks.assert_eq(&final_claim, &adv_eval.mul_pub(w_pub));
        (p_adv, adv_eval)
    };

    Ok(Stream2Out {
        c_in_point,
        c_in_claim,
        c_out_point,
        c_out_claim,
        c_adv_point,
        c_adv_claim,
        v_in,
        s_score,
        s_err,
        s_screen_goal,
        s_listed,
        v_exact,
        dot_gain,
        dot_query,
        dot_etime,
        edits_screen_goal,
        edits_rows_goal,
        edits_mat_log: edits_mat_log.try_into().unwrap(),
        edits_mat_dlog: edits_mat_dlog.try_into().unwrap(),
        dirs_x: dirs_x_arr,
        dirs_goal,
        bank_dots: bank_dots_arr,
        bank_bias_sum: bank_bias_arr,
        jumps_goal,
        jumps_weight,
    })
}
